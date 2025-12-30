"""
Nano Muon package exposing training and inference utilities with lazy imports.

Modules that depend on CUDA-heavy libraries (like `torch`) are loaded on demand so that
lightweight helpers such as dataset staging can run without GPU libraries present.
"""

from __future__ import annotations

from typing import Any, Dict

__all__ = [
    "load_config",
    "GPTLanguageModel",
    "ensure_artifacts",
    "Tokenizer",
    "ensure_dataset",
    "prepare_datasets",
    "run_experiment",
    "TrainingResult",
    "load_model_for_inference",
    "generate_text",
]


_EXPORTS: Dict[str, str] = {
    "load_config": "nano_muon.config",
    "GPTLanguageModel": "nano_muon.model",
    "ensure_artifacts": "nano_muon.data",
    "Tokenizer": "nano_muon.data",
    "ensure_dataset": "nano_muon.data",
    "prepare_datasets": "nano_muon.data",
    "run_experiment": "nano_muon.training",
    "TrainingResult": "nano_muon.training",
    "load_model_for_inference": "nano_muon.inference",
    "generate_text": "nano_muon.inference",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'nano_muon' has no attribute '{name}'")
    module = __import__(module_name, fromlist=[name])
    attr = getattr(module, name)
    globals()[name] = attr
    return attr


def __dir__() -> list[str]:
    return sorted(set(globals().keys()).union(__all__))
