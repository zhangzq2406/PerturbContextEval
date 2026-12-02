"""PerturbContextEval: evaluation of perturbation-context representations.

The retained implementation also remains available as ``perturbcontextalign``.
Both namespaces share classes, registries and numerical kernels.
"""
from importlib import import_module as _import_module
import sys as _sys

import perturbcontextalign as _implementation
from perturbcontextalign import *
from perturbcontextalign import __all__, __version__

# Module identity preserves encoder/evaluator registration, exception types,
# dataclass identity and patching across the current and compatibility names.
for _name in (
    "data", "encoders", "evaluation", "metrics", "runner", "_kernels",
    "_kernels.alignment", "_kernels.landmark", "_kernels.op3",
    "_kernels.prediction", "_kernels.primary",
):
    _module = _import_module("perturbcontextalign." + _name)
    _sys.modules[__name__ + "." + _name] = _module
    if "." not in _name:
        globals()[_name] = _module

del _name, _module
