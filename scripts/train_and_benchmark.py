"""CLI: Train LightGBM & Set-Attention models, run offline benchmarks, and save artifacts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soccer_pass.features import FEATURE_NAMES
from soccer_pass.model import (
    HeuristicPassBaseline,
    LGBMConfig,
    LGBMNextPassModel,
    NearestTeammateBaseline,
    NeuralConfig,
    PassPredictor,
    SetAttentionPassModel,
    compute_calibration_bins,
    compute_group_sizes,
    evaluate_predictions,
    fit_temperature,
    format_benchmark_table,
    group_softmax,
    stratified_distance_analysis,
)

FEAT_COLS = list(FEATURE_NAMES)


def _extract_xyg(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = df[FEAT_COLS].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)
    g = compute_group_sizes(df["pass_uid"])
    return X, y, g


def _combine_regimes(df_full: pd.DataFrame, df_fov: pd.DataFrame) -> pd.DataFrame:
    a = df_full.copy()
    a["pass_uid"] = "full__" + a["pass_uid"].astype(str)
    b = df_fov.copy()
    b["pass_uid"] = "fov__" + b["pass_uid"].astype(str)
    return pd.concat([a, b], ignore_index=True)


def _tune_ensemble_weight(
    p_lgb_val: np.ndarray,
    p_nn_val: np.ndarray,
    y_val: np.ndarray,
    g_val: np.ndarray,
) -> tuple[float, float]:
    """Grid-search log-linear pooling weight w in [0, 1] and temperature strictly on validation."""
    best_w = 0.5
    best_t = 1.0
    best_nll = float("inf")
    log_lgb = np.log(np.clip(p_lgb_val, 1e-12, 1.0))
    log_nn = np.log(np.clip(p_nn_val, 1e-12, 1.0))

    for w in np.linspace(0.0, 1.0, 21):
        logits = w * log_lgb + (1.0 - w) * log_nn
        t = fit_temperature(logits, y_val, g_val)
        p = group_softmax(logits, g_val, temperature=t)
        nll = float(-np.mean(np.log(np.clip(p[y_val == 1.0], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_w = float(w)
            best_t = float(t)
    return best_w, best_t


def _ensemble_proba(
    p_lgb: np.ndarray,
    p_nn: np.ndarray,
    group_sizes: np.ndarray,
    weight_lgbm: float,
    temperature: float,
) -> np.ndarray:
    logits = weight_lgbm * np.log(np.clip(p_lgb, 1e-12, 1.0)) + (1.0 - weight_lgbm) * np.log(
        np.clip(p_nn, 1e-12, 1.0)
    )
    return group_softmax(logits, group_sizes, temperature=temperature)


def _plot_feature_importance(importances: list[tuple[str, float]], out_path: Path, top_n: int = 20) -> None:
    top = importances[:top_n][::-1]
    names = [t[0] for t in top]
    vals = [t[1] * 100.0 for t in top]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 7), dpi=160)
    fig.patch.set_facecolor("#0B1220")
    ax.set_facecolor("#0F172A")

    colors = ["#22D3EE" if i >= top_n - 5 else "#38BDF8" for i in range(len(vals))]
    bars = ax.barh(names, vals, color=colors, edgecolor="#0B1220", height=0.72)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, color="#E2E8F0")

    ax.set_xlabel("Share of Total Split Gain (%)", color="#CBD5E1", fontsize=10)
    ax.set_title("LightGBM Pass Ranker — Top-20 Feature Importances (Gain)", color="#F8FAFC", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", color="#1E293B", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.set_xlim(0, max(vals) * 1.18)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_calibration(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    title: str,
) -> None:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=160)
    fig.patch.set_facecolor("#0B1220")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0F172A")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")

    palette = {
        "Heuristic Baseline": "#94A3B8",
        "LightGBM (Mixed-Vis)": "#22D3EE",
        "Set-Attention NN": "#A78BFA",
        "Ensemble (LGBM + SetAttn)": "#34D399",
    }

    ax1.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.2, label="Perfect calibration")
    for label, (probs, y) in curves.items():
        ece, bins = compute_calibration_bins(probs, y, n_bins=10)
        xs = [b["mean_pred"] for b in bins if b["count"] >= 15]
        ys = [b["empirical_freq"] for b in bins if b["count"] >= 15]
        ax1.plot(
            xs,
            ys,
            "o-",
            linewidth=2.0,
            markersize=5,
            color=palette.get(label, "#FBBF24"),
            label=f"{label} (ECE={ece:.4f})",
        )
    ax1.set_xlabel("Predicted Pass Probability", color="#CBD5E1")
    ax1.set_ylabel("Empirical Pass Frequency", color="#CBD5E1")
    ax1.set_title(title, color="#F8FAFC", fontweight="bold")
    ax1.grid(color="#1E293B", linestyle="--", alpha=0.8)
    ax1.legend(facecolor="#0B1220", edgecolor="#334155", fontsize=8.5)
    ax1.set_xlim(0, 0.9)
    ax1.set_ylim(0, 0.9)

    # Right panel: distribution of predicted probabilities for actual chosen targets
    for label, (probs, y) in curves.items():
        if label in ("Heuristic Baseline", "Ensemble (LGBM + SetAttn)"):
            p_true = probs[y == 1.0]
            ax2.hist(
                p_true,
                bins=25,
                range=(0.0, 1.0),
                density=True,
                alpha=0.45,
                color=palette.get(label, "#22D3EE"),
                label=label,
            )
    ax2.axvline(0.15, color="#F59E0B", linestyle="--", linewidth=1.6, label="Creative Pass (<15%)")
    ax2.set_xlabel("Predicted Probability Assigned to Actual Receiver", color="#CBD5E1")
    ax2.set_ylabel("Density", color="#CBD5E1")
    ax2.set_title("Confidence on Actual Receivers (Held-Out Test)", color="#F8FAFC", fontweight="bold")
    ax2.grid(color="#1E293B", linestyle="--", alpha=0.8)
    ax2.legend(facecolor="#0B1220", edgecolor="#334155", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pass-prediction models and benchmark on held-out matches.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    df_full = pd.read_parquet(args.data_dir / "candidates_full.parquet")
    df_fov = pd.read_parquet(args.data_dir / "candidates_fov.parquet")
    split_meta = json.loads((args.data_dir / "split_metadata.json").read_text(encoding="utf-8"))

    # Partition strictly by match-level split
    tr_full, va_full, te_full = (df_full[df_full["split"] == s] for s in ("train", "val", "test"))
    tr_fov, va_fov, te_fov = (df_fov[df_fov["split"] == s] for s in ("train", "val", "test"))

    tr_mix = _combine_regimes(tr_full, tr_fov)
    va_mix = _combine_regimes(va_full, va_fov)

    Xtr_f, ytr_f, gtr_f = _extract_xyg(tr_full)
    Xva_f, yva_f, gva_f = _extract_xyg(va_full)
    Xte_f, yte_f, gte_f = _extract_xyg(te_full)

    Xva_v, yva_v, gva_v = _extract_xyg(va_fov)
    Xte_v, yte_v, gte_v = _extract_xyg(te_fov)

    Xtr_m, ytr_m, gtr_m = _extract_xyg(tr_mix)
    Xva_m, yva_m, gva_m = _extract_xyg(va_mix)

    print(
        f"Loaded datasets — Full train/val/test passes: "
        f"{len(gtr_f):,}/{len(gva_f):,}/{len(gte_f):,} | "
        f"FOV test passes: {len(gte_v):,}"
    )

    # 1. Baselines (calibrated on validation)
    nearest_full = NearestTeammateBaseline()
    nearest_full.fit_calibration(Xva_f, yva_f, gva_f)
    nearest_fov = NearestTeammateBaseline()
    nearest_fov.fit_calibration(Xva_v, yva_v, gva_v)

    heur_full = HeuristicPassBaseline()
    heur_full.fit_calibration(Xva_f, yva_f, gva_f)
    heur_fov = HeuristicPassBaseline()
    heur_fov.fit_calibration(Xva_v, yva_v, gva_v)

    # 2. LightGBM (Full-Pitch Only)
    print("\n[1/3] Training LightGBM (Full-Pitch Only)...")
    t1 = time.perf_counter()
    lgbm_full = LGBMNextPassModel.train(
        Xtr_f,
        ytr_f,
        gtr_f,
        Xva_f,
        yva_f,
        gva_f,
        config=LGBMConfig(),
        metadata={"training_regime": "full_pitch", "splits": split_meta["splits"]},
    )
    print(f"  Done in {time.perf_counter() - t1:.1f}s (best_iter={lgbm_full.best_iteration}, T={lgbm_full.temperature:.3f})")

    # 3. LightGBM (Mixed-Visibility: Full + Broadcast-FOV, strictly train matches only)
    print("[2/3] Training LightGBM (Mixed-Visibility: Full + Broadcast-FOV)...")
    t2 = time.perf_counter()
    lgbm_mix = LGBMNextPassModel.train(
        Xtr_m,
        ytr_m,
        gtr_m,
        Xva_m,
        yva_m,
        gva_m,
        config=LGBMConfig(),
        metadata={"training_regime": "mixed_visibility", "splits": split_meta["splits"]},
    )
    print(f"  Done in {time.perf_counter() - t2:.1f}s (best_iter={lgbm_mix.best_iteration}, T={lgbm_mix.temperature:.3f})")

    # 4. Compact Neural Set-Attention Transformer (Mixed-Visibility)
    print("[3/3] Training Compact Set-Attention Neural Network (Mixed-Visibility)...")
    t3 = time.perf_counter()
    nn_mix = SetAttentionPassModel.train(
        Xtr_m,
        ytr_m,
        gtr_m,
        Xva_m,
        yva_m,
        gva_m,
        config=NeuralConfig(),
        metadata={"training_regime": "mixed_visibility", "splits": split_meta["splits"]},
    )
    print(f"  Done in {time.perf_counter() - t3:.1f}s (T={nn_mix.temperature:.3f})")

    # 5. Tune Ensemble weight & temperature strictly on validation matches
    p_lgb_va_m = lgbm_mix.predict_proba(Xva_m, gva_m)
    p_nn_va_m = nn_mix.predict_proba(Xva_m, gva_m)
    w_lgb, ens_temp = _tune_ensemble_weight(p_lgb_va_m, p_nn_va_m, yva_m, gva_m)
    print(f"\nValidation-tuned Ensemble: weight_lgbm={w_lgb:.2f}, weight_neural={1.0 - w_lgb:.2f}, T={ens_temp:.3f}")

    # 6. Evaluate ALL models on Held-Out Test Matches (Full-Pitch & Broadcast-FOV)
    preds_full = {
        "Nearest Teammate": nearest_full.predict_proba(Xte_f, gte_f),
        "Heuristic Baseline": heur_full.predict_proba(Xte_f, gte_f),
        "LightGBM (Full-Pitch)": lgbm_full.predict_proba(Xte_f, gte_f),
        "LightGBM (Mixed-Vis)": lgbm_mix.predict_proba(Xte_f, gte_f),
        "Set-Attention NN": nn_mix.predict_proba(Xte_f, gte_f),
    }
    preds_full["Ensemble (LGBM + SetAttn)"] = _ensemble_proba(
        preds_full["LightGBM (Mixed-Vis)"],
        preds_full["Set-Attention NN"],
        gte_f,
        w_lgb,
        ens_temp,
    )

    preds_fov = {
        "Nearest Teammate": nearest_fov.predict_proba(Xte_v, gte_v),
        "Heuristic Baseline": heur_fov.predict_proba(Xte_v, gte_v),
        "LightGBM (Full-Pitch)": lgbm_full.predict_proba(Xte_v, gte_v),
        "LightGBM (Mixed-Vis)": lgbm_mix.predict_proba(Xte_v, gte_v),
        "Set-Attention NN": nn_mix.predict_proba(Xte_v, gte_v),
    }
    preds_fov["Ensemble (LGBM + SetAttn)"] = _ensemble_proba(
        preds_fov["LightGBM (Mixed-Vis)"],
        preds_fov["Set-Attention NN"],
        gte_v,
        w_lgb,
        ens_temp,
    )

    metrics_full = {k: evaluate_predictions(p, yte_f, gte_f) for k, p in preds_full.items()}
    metrics_fov = {k: evaluate_predictions(p, yte_v, gte_v) for k, p in preds_fov.items()}

    print("\n================ HELD-OUT TEST BENCHMARK (FULL PITCH, 3 UNSEEN MATCHES) ================")
    print(format_benchmark_table(metrics_full))
    print("\n================ HELD-OUT TEST BENCHMARK (BROADCAST FOV, PART B REGIME) ================")
    print(format_benchmark_table(metrics_fov))

    # 7. Save model artifacts cleanly
    models_dir = args.models_dir
    prod_dir = models_dir / "pass_predictor"
    lgbm_dir = prod_dir / "lgbm"
    nn_dir = prod_dir / "set_attention"

    lgbm_mix.save(lgbm_dir)
    nn_mix.save(nn_dir)
    # Also save standalone LightGBM copy at artifacts/models/lgbm_only for ultra-low-latency option
    lgbm_mix.save(models_dir / "lgbm_only")

    ens_meta = {
        "model_type": "ensemble_lgbm_set_attention",
        "lgbm_subdir": "lgbm",
        "neural_subdir": "set_attention",
        "weight_lgbm": w_lgb,
        "temperature": ens_temp,
        "feature_names": list(FEATURE_NAMES),
        "pre_pass_lead_frames": split_meta["pre_pass_lead_frames"],
        "splits": split_meta["splits"],
        "test_metrics_full": metrics_full["Ensemble (LGBM + SetAttn)"].to_dict(),
        "test_metrics_fov": metrics_fov["Ensemble (LGBM + SetAttn)"].to_dict(),
    }
    (prod_dir / "metadata.json").write_text(json.dumps(ens_meta, indent=2), encoding="utf-8")

    # Sanity-check loading saved artifact via PassPredictor
    loaded_pred = PassPredictor.load(prod_dir)
    assert loaded_pred.model_type == "ensemble_lgbm_set_attention"
    print(f"\nSaved production model artifact -> {prod_dir}")

    # 8. Feature importances, stratified analysis, creative pass rate, and plots
    importances = lgbm_mix.feature_importances("gain")
    strat_full = stratified_distance_analysis(te_full, preds_full["Ensemble (LGBM + SetAttn)"])
    strat_fov = stratified_distance_analysis(te_fov, preds_fov["Ensemble (LGBM + SetAttn)"])

    # Creative pass statistics (<15% predicted probability among completed passes)
    te_succ_mask = (te_full["target"] == 1) & (te_full["outcome"] == "successful")
    p_ens_full = preds_full["Ensemble (LGBM + SetAttn)"]
    p_succ = p_ens_full[te_succ_mask.to_numpy()]
    creative_rate = float(np.mean(p_succ < 0.15))

    reports_dir = args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    _plot_feature_importance(importances, reports_dir / "feature_importance.png", top_n=20)
    _plot_calibration(
        {
            "Heuristic Baseline": (preds_full["Heuristic Baseline"], yte_f),
            "LightGBM (Mixed-Vis)": (preds_full["LightGBM (Mixed-Vis)"], yte_f),
            "Set-Attention NN": (preds_full["Set-Attention NN"], yte_f),
            "Ensemble (LGBM + SetAttn)": (preds_full["Ensemble (LGBM + SetAttn)"], yte_f),
        },
        reports_dir / "calibration_reliability.png",
        title="Calibration Reliability Diagram (Held-Out Test Matches)",
    )

    summary = {
        "splits": split_meta["splits"],
        "pre_pass_lead_seconds": split_meta["pre_pass_lead_seconds"],
        "ensemble_params": {"weight_lgbm": w_lgb, "temperature": ens_temp},
        "test_full": {k: m.to_dict() for k, m in metrics_full.items()},
        "test_fov": {k: m.to_dict() for k, m in metrics_fov.items()},
        "stratified_distance_full": strat_full,
        "stratified_distance_fov": strat_fov,
        "completed_pass_creative_rate_lt15pct": round(creative_rate, 4),
        "top20_feature_importances_gain": [
            {"feature": name, "gain_share": round(val, 4)} for name, val in importances[:20]
        ],
    }
    (reports_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Offline Pass-Prediction Benchmark Summary",
        "",
        f"- **Matches:** 19 closed SkillCorner A-League 2024/25 matches (chronological split: 13 train / 3 val / 3 unseen test: `{', '.join(split_meta['splits']['test'])}`)",
        f"- **Decision Snapshot:** `{split_meta['pre_pass_lead_seconds']:.2f}s` ({split_meta['pre_pass_lead_frames']} frames) before pass release, strictly causal velocities",
        f"- **Production Model:** Log-linear Ensemble (`{w_lgb:.2f}` LightGBM + `{1.0 - w_lgb:.2f}` Set-Attention NN, `T={ens_temp:.3f}`)",
        "",
        "## Held-Out Test Matches — Full Pitch (All 10 Teammates)",
        "",
        format_benchmark_table(metrics_full),
        "",
        "## Held-Out Test Matches — Broadcast Camera FOV (Variable Visible Players, Part B Regime)",
        "",
        format_benchmark_table(metrics_fov),
        "",
        "## Stratified Accuracy by Pass Distance (Ensemble, Full Pitch)",
        "",
        "| Distance Bucket | Passes | Top-1 Acc | Top-3 Acc | Log-Loss | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bucket, vals in strat_full.items():
        md_lines.append(
            f"| {bucket} | {vals['n_passes']:,} | {vals['top1_acc'] * 100:.2f}% | "
            f"{vals['top3_acc'] * 100:.2f}% | {vals['log_loss']:.4f} | {vals['brier_score']:.4f} |"
        )
    md_lines += [
        "",
        f"- **Unexpected / Creative Completed Passes (`p < 15%`):** `{creative_rate * 100:.1f}%` of completed held-out test passes",
        "",
        "## Top-10 LightGBM Features (Gain Share)",
        "",
        "| Rank | Feature | Gain Share |",
        "|---:|---|---:|",
    ]
    for idx, (fname, gval) in enumerate(importances[:10], start=1):
        md_lines.append(f"| {idx} | `{fname}` | {gval * 100:.2f}% |")

    (reports_dir / "benchmark_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved reports & plots -> {reports_dir} (total elapsed: {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
