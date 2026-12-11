"""LightGBM candidate-ranking model trained with exact grouped softmax cross-entropy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from soccer_pass.features import FEATURE_NAMES
from soccer_pass.model.evaluate import fit_temperature, group_softmax


def _grouped_softmax_objective(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-pass softmax cross-entropy gradient & diagonal Hessian for LightGBM."""
    labels = dataset.get_label()
    groups = dataset.get_group()
    probs = group_softmax(preds, groups, temperature=1.0)
    grad = probs - labels
    hess = np.maximum(probs * (1.0 - probs), 1e-5)
    return grad, hess


def _grouped_softmax_eval(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
    """Validation metric: per-pass multiclass negative log-likelihood (lower is better)."""
    labels = dataset.get_label()
    groups = dataset.get_group()
    probs = group_softmax(preds, groups, temperature=1.0)
    p_true = np.clip(probs[labels == 1.0], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    return "softmax_nll", nll, False


@dataclass
class LGBMConfig:
    """Hyperparameters for the LightGBM grouped-softmax pass ranker."""

    learning_rate: float = 0.035
    num_leaves: int = 31
    max_depth: int = 6
    min_child_samples: int = 60
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    num_boost_round: int = 1500
    early_stopping_rounds: int = 75
    seed: int = 42


@dataclass
class LGBMNextPassModel:
    """LightGBM per-pass softmax model with validation-calibrated temperature."""

    booster: lgb.Booster
    feature_names: tuple[str, ...] = FEATURE_NAMES
    temperature: float = 1.0
    best_iteration: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def train(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_groups: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        val_groups: np.ndarray,
        *,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        config: LGBMConfig | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LGBMNextPassModel:
        cfg = config or LGBMConfig()
        dtrain = lgb.Dataset(
            X_train,
            label=y_train,
            group=train_groups,
            feature_name=list(feature_names),
            free_raw_data=False,
        )
        dval = lgb.Dataset(
            X_val,
            label=y_val,
            group=val_groups,
            feature_name=list(feature_names),
            reference=dtrain,
            free_raw_data=False,
        )

        params: dict[str, Any] = {
            "objective": _grouped_softmax_objective,
            "metric": "None",
            "boosting_type": "gbdt",
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "max_depth": cfg.max_depth,
            "min_child_samples": cfg.min_child_samples,
            "subsample": cfg.subsample,
            "subsample_freq": cfg.subsample_freq,
            "colsample_bytree": cfg.colsample_bytree,
            "reg_alpha": cfg.reg_alpha,
            "reg_lambda": cfg.reg_lambda,
            "seed": cfg.seed,
            "verbose": -1,
            "n_jobs": -1,
        }

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=cfg.num_boost_round,
            valid_sets=[dval],
            valid_names=["val"],
            feval=_grouped_softmax_eval,
            callbacks=[
                lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds, verbose=False),
            ],
        )

        best_iter = booster.best_iteration if booster.best_iteration > 0 else cfg.num_boost_round
        val_logits = booster.predict(X_val, num_iteration=best_iter)
        temp = fit_temperature(val_logits, y_val, val_groups)

        return cls(
            booster=booster,
            feature_names=tuple(feature_names),
            temperature=temp,
            best_iteration=best_iter,
            metadata=dict(metadata or {}),
        )

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.booster.predict(X, num_iteration=self.best_iteration or None),
            dtype=np.float64,
        )

    def predict_proba(self, X: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X)
        return group_softmax(logits, group_sizes, temperature=self.temperature)

    def predict_single_frame_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated softmax probabilities for one frame's (N, F) candidates."""
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        logits = self.predict_logits(X)
        return group_softmax(logits, np.array([len(X)], dtype=np.int64), temperature=self.temperature)

    def feature_importances(self, importance_type: str = "gain") -> list[tuple[str, float]]:
        vals = self.booster.feature_importance(
            importance_type=importance_type,
            iteration=self.best_iteration or None,
        )
        total = float(np.sum(vals)) or 1.0
        pairs = [(name, float(v) / total) for name, v in zip(self.feature_names, vals)]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs

    def save(self, artifact_dir: Path) -> Path:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        model_file = artifact_dir / "lgbm_booster.txt"
        self.booster.save_model(str(model_file), num_iteration=self.best_iteration or None)

        meta = {
            "model_type": "lgbm_grouped_softmax",
            "model_file": model_file.name,
            "feature_names": list(self.feature_names),
            "temperature": self.temperature,
            "best_iteration": self.best_iteration,
            "metadata": self.metadata,
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return artifact_dir

    @classmethod
    def load(cls, artifact_dir: Path) -> LGBMNextPassModel:
        artifact_dir = Path(artifact_dir)
        meta = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
        booster = lgb.Booster(model_file=str(artifact_dir / meta["model_file"]))
        return cls(
            booster=booster,
            feature_names=tuple(meta["feature_names"]),
            temperature=float(meta["temperature"]),
            best_iteration=int(meta.get("best_iteration", 0)),
            metadata=meta.get("metadata", {}),
        )
