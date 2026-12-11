"""Stateless inference API (Part A <-> Part B seam).

Exposes:
    predict_pass_options(frame_state) -> dict[PlayerId, float]

which loads the saved pass-prediction artifact (cached by path) and returns a
calibrated probability distribution over the carrier's visible teammates.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from soccer_pass.features import FEATURE_NAMES, extract_candidate_features
from soccer_pass.model.evaluate import group_softmax
from soccer_pass.model.lgbm_model import LGBMNextPassModel
from soccer_pass.model.neural_model import SetAttentionPassModel
from soccer_pass.schema import FrameState, PlayerId

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "models" / "pass_predictor"


class PassPredictor:
    """Unified wrapper supporting LightGBM, Set-Attention, or Ensemble artifacts."""

    def __init__(
        self,
        *,
        model_type: str,
        lgbm_model: LGBMNextPassModel | None = None,
        neural_model: SetAttentionPassModel | None = None,
        ensemble_weight_lgbm: float = 0.5,
        ensemble_temperature: float = 1.0,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        metadata: dict | None = None,
    ) -> None:
        self.model_type = model_type
        self.lgbm_model = lgbm_model
        self.neural_model = neural_model
        self.ensemble_weight_lgbm = float(ensemble_weight_lgbm)
        self.ensemble_temperature = float(ensemble_temperature)
        self.feature_names = tuple(feature_names)
        self.metadata = metadata or {}

        if self.feature_names != FEATURE_NAMES:
            raise ValueError(
                "Saved model feature_names do not match current extractor FEATURE_NAMES"
            )

    @classmethod
    def load(cls, model_dir: str | Path = DEFAULT_MODEL_DIR) -> PassPredictor:
        model_dir = Path(model_dir)
        meta_path = model_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No model metadata found at {meta_path}. Run training first."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mtype = meta["model_type"]

        if mtype == "lgbm_grouped_softmax":
            return cls(
                model_type=mtype,
                lgbm_model=LGBMNextPassModel.load(model_dir),
                feature_names=tuple(meta["feature_names"]),
                metadata=meta,
            )
        if mtype == "set_attention_transformer":
            return cls(
                model_type=mtype,
                neural_model=SetAttentionPassModel.load(model_dir),
                feature_names=tuple(meta["feature_names"]),
                metadata=meta,
            )
        if mtype == "ensemble_lgbm_set_attention":
            lgbm_dir = model_dir / meta["lgbm_subdir"]
            nn_dir = model_dir / meta["neural_subdir"]
            return cls(
                model_type=mtype,
                lgbm_model=LGBMNextPassModel.load(lgbm_dir),
                neural_model=SetAttentionPassModel.load(nn_dir),
                ensemble_weight_lgbm=float(meta["weight_lgbm"]),
                ensemble_temperature=float(meta["temperature"]),
                feature_names=tuple(meta["feature_names"]),
                metadata=meta,
            )
        raise ValueError(f"Unsupported model_type in metadata: {mtype!r}")

    def predict(
        self,
        frame_state: FrameState,
        *,
        detected_only: bool = False,
    ) -> dict[PlayerId, float]:
        """Predict calibrated next-pass probabilities over candidate teammates."""
        cand_ids, X = extract_candidate_features(frame_state, detected_only=detected_only)
        if not cand_ids:
            return {}
        if len(cand_ids) == 1:
            return {cand_ids[0]: 1.0}

        if self.model_type == "lgbm_grouped_softmax":
            assert self.lgbm_model is not None
            probs = self.lgbm_model.predict_single_frame_proba(X)
        elif self.model_type == "set_attention_transformer":
            assert self.neural_model is not None
            probs = self.neural_model.predict_single_frame_proba(X)
        elif self.model_type == "ensemble_lgbm_set_attention":
            assert self.lgbm_model is not None and self.neural_model is not None
            w = self.ensemble_weight_lgbm
            # Combine temperature-calibrated log-probabilities (log-linear pooling)
            p_lgb = np.clip(self.lgbm_model.predict_single_frame_proba(X), 1e-12, 1.0)
            p_nn = np.clip(self.neural_model.predict_single_frame_proba(X), 1e-12, 1.0)
            logits = w * np.log(p_lgb) + (1.0 - w) * np.log(p_nn)
            probs = group_softmax(
                logits,
                np.array([len(cand_ids)], dtype=np.int64),
                temperature=self.ensemble_temperature,
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        # Return sorted descending by probability for convenient downstream inspection
        pairs = sorted(
            ((cid, float(prob)) for cid, prob in zip(cand_ids, probs)),
            key=lambda item: item[1],
            reverse=True,
        )
        return dict(pairs)


@lru_cache(maxsize=4)
def _cached_predictor(resolved_model_dir: str) -> PassPredictor:
    return PassPredictor.load(Path(resolved_model_dir))


def predict_pass_options(
    frame_state: FrameState,
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    detected_only: bool = False,
) -> dict[PlayerId, float]:
    """Stateless inference entry point shared between Part A and Part B.

    Args:
        frame_state: Canonical 105m x 68m FrameState (either L->R or R->L;
            automatically normalized internally).
        model_dir: Path to a saved PassPredictor artifact directory.
        detected_only: If True, only consider players with `is_detected=True`
            (useful for simulating single-camera broadcast visibility).

    Returns:
        Dictionary mapping each candidate teammate's `player_id` to a calibrated
        pass probability summing to 1.0 (empty dict if no carrier/teammates).
    """
    predictor = _cached_predictor(str(Path(model_dir).resolve()))
    return predictor.predict(frame_state, detected_only=detected_only)
