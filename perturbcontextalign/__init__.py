"""Compatibility namespace for the PerturbContextEval evaluation framework."""

__version__ = "0.1.0"

from .data import Dataset, MatrixData, load_matrix
from .encoders import (
    TextEncoder, CallableEncoder, PrecomputedEncoder,
    register_encoder, create_encoder, available_encoders, encode_conditions,
)
from .runner import EvaluationReport, evaluate, run_config, register_evaluator

__all__ = [
    "Dataset", "MatrixData", "load_matrix", "EvaluationReport", "evaluate", "run_config",
    "TextEncoder", "CallableEncoder", "PrecomputedEncoder", "register_encoder",
    "create_encoder", "available_encoders", "encode_conditions", "register_evaluator", "__version__",
]
