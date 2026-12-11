"""Evaluation metrics, calibration diagnostics, and stratified error analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


def group_softmax(logits: np.ndarray, group_sizes: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable per-pass softmax over contiguous candidate groups."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    probs = np.empty_like(scaled, dtype=np.float64)
    offset = 0
    for sz in group_sizes:
        s = int(sz)
        sl = scaled[offset : offset + s]
        m = np.max(sl)
        ex = np.exp(sl - m)
        probs[offset : offset + s] = ex / np.sum(ex)
        offset += s
    return probs


def compute_group_sizes(pass_uids: pd.Series | np.ndarray) -> np.ndarray:
    """Compute contiguous group lengths for a DataFrame sorted/grouped by pass_uid."""
    arr = np.asarray(pass_uids)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.int64)
    # Identify boundaries where pass_uid changes
    changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(arr)]))
    return (ends - starts).astype(np.int64)


def fit_temperature(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_group_sizes: np.ndarray,
) -> float:
    """Fit a scalar softmax temperature on validation logits to minimize NLL."""
    from scipy.optimize import minimize_scalar

    y = np.asarray(val_targets, dtype=np.float64)

    def nll(temp: float) -> float:
        p = group_softmax(val_logits, val_group_sizes, temperature=temp)
        p_true = np.clip(p[y == 1.0], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


@dataclass(frozen=True)
class EvalMetrics:
    """Standard offline evaluation suite for candidate pass prediction."""

    n_passes: int
    mean_candidates: float
    top1_acc: float
    top3_acc: float
    mrr: float
    log_loss: float
    brier_score: float
    ece: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_passes": self.n_passes,
            "mean_candidates": round(self.mean_candidates, 2),
            "top1_acc": round(self.top1_acc, 4),
            "top3_acc": round(self.top3_acc, 4),
            "mrr": round(self.mrr, 4),
            "log_loss": round(self.log_loss, 4),
            "brier_score": round(self.brier_score, 4),
            "ece": round(self.ece, 4),
        }


def compute_calibration_bins(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    ece = 0.0
    n_total = len(p)

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        ece += (cnt / n_total) * abs(acc - conf)
        bins.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": cnt,
                "mean_pred": round(conf, 4),
                "empirical_freq": round(acc, 4),
            }
        )
    return float(ece), bins


def evaluate_predictions(
    probs: np.ndarray,
    targets: np.ndarray,
    group_sizes: np.ndarray,
) -> EvalMetrics:
    """Evaluate per-pass candidate probabilities against ground-truth receiver targets."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    n_passes = len(group_sizes)
    if n_passes == 0:
        raise ValueError("Cannot evaluate empty prediction set")

    top1_hits = 0
    top3_hits = 0
    rr_sum = 0.0
    nll_sum = 0.0
    brier_sum = 0.0

    offset = 0
    for sz in group_sizes:
        s = int(sz)
        pg = p[offset : offset + s]
        yg = y[offset : offset + s]
        offset += s

        true_idx = int(np.argmax(yg))
        # Deterministic descending order
        order = np.argsort(-pg, kind="mergesort")
        rank = int(np.flatnonzero(order == true_idx)[0]) + 1  # 1-indexed

        if rank == 1:
            top1_hits += 1
        if rank <= 3:
            top3_hits += 1
        rr_sum += 1.0 / rank
        nll_sum += -float(np.log(np.clip(pg[true_idx], 1e-12, 1.0)))
        brier_sum += float(np.sum((pg - yg) ** 2))

    ece, _ = compute_calibration_bins(p, y, n_bins=10)
    return EvalMetrics(
        n_passes=n_passes,
        mean_candidates=float(len(p) / n_passes),
        top1_acc=top1_hits / n_passes,
        top3_acc=top3_hits / n_passes,
        mrr=rr_sum / n_passes,
        log_loss=nll_sum / n_passes,
        brier_score=brier_sum / n_passes,
        ece=ece,
    )


def stratified_distance_analysis(
    df: pd.DataFrame,
    probs: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Break down pass prediction metrics by actual pass distance bucket."""
    tmp = df[["pass_uid", "target", "pass_dist"]].copy()
    tmp["prob"] = probs

    # Actual pass distance per pass_uid (from target == 1 row)
    true_dists = tmp.loc[tmp["target"] == 1, ["pass_uid", "pass_dist"]].set_index("pass_uid")["pass_dist"]
    tmp["actual_pass_dist"] = tmp["pass_uid"].map(true_dists)

    buckets = [
        ("short (<12m)", tmp["actual_pass_dist"] < 12.0),
        ("medium (12-25m)", (tmp["actual_pass_dist"] >= 12.0) & (tmp["actual_pass_dist"] < 25.0)),
        ("long (>=25m)", tmp["actual_pass_dist"] >= 25.0),
    ]
    results: dict[str, dict[str, float | int]] = {}
    for label, mask in buckets:
        sub = tmp.loc[mask]
        if len(sub) == 0:
            continue
        gs = compute_group_sizes(sub["pass_uid"])
        m = evaluate_predictions(sub["prob"].to_numpy(), sub["target"].to_numpy(), gs)
        results[label] = m.to_dict()
    return results


def format_benchmark_table(rows: Mapping[str, EvalMetrics]) -> str:
    """Format a Markdown benchmark comparison table."""
    header = (
        "| Model | Passes | Avg Cands | Top-1 Acc | Top-3 Acc | MRR | Log-Loss | Brier | ECE |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for name, m in rows.items():
        lines.append(
            f"| {name} | {m.n_passes:,} | {m.mean_candidates:.2f} | "
            f"{m.top1_acc * 100:.2f}% | {m.top3_acc * 100:.2f}% | "
            f"{m.mrr:.4f} | {m.log_loss:.4f} | {m.brier_score:.4f} | {m.ece:.4f} |"
        )
    return "\n".join(lines)
