"""Baselines, trained pass-ranking models, evaluation, and stateless inference API."""

from soccer_pass.model.baseline import HeuristicPassBaseline, NearestTeammateBaseline
from soccer_pass.model.evaluate import (
    EvalMetrics,
    compute_calibration_bins,
    compute_group_sizes,
    evaluate_predictions,
    fit_temperature,
    format_benchmark_table,
    group_softmax,
    stratified_distance_analysis,
)
from soccer_pass.model.inference import DEFAULT_MODEL_DIR, PassPredictor, predict_pass_options
from soccer_pass.model.lgbm_model import LGBMConfig, LGBMNextPassModel
from soccer_pass.model.neural_model import NeuralConfig, SetAttentionPassModel

__all__ = [
    "DEFAULT_MODEL_DIR",
    "EvalMetrics",
    "HeuristicPassBaseline",
    "LGBMConfig",
    "LGBMNextPassModel",
    "NearestTeammateBaseline",
    "NeuralConfig",
    "PassPredictor",
    "SetAttentionPassModel",
    "compute_calibration_bins",
    "compute_group_sizes",
    "evaluate_predictions",
    "fit_temperature",
    "format_benchmark_table",
    "group_softmax",
    "predict_pass_options",
    "stratified_distance_analysis",
]
