from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import yaml


@dataclass(frozen=True)
class DataConfig:
    vocab_file: str
    dataset_file: str
    ascii_only: bool
    train_split: float
    vocab_url: str | None = None
    dataset_url: str | None = None
    hf_dataset: str | None = None
    hf_split: str | None = None
    hf_revision: str | None = None
    hf_text_field: str = "text"
    hf_limit: int | None = None
    hf_cache_dir: str | None = None


@dataclass(frozen=True)
class ModelConfig:
    block_size: int
    n_embd: int
    n_head: int
    n_layer: int
    dropout: float


@dataclass(frozen=True)
class MuonOptimizerConfig:
    lr: float
    momentum: float
    weight_decay: float


@dataclass(frozen=True)
class AdamOptimizerConfig:
    lr: float
    betas: Tuple[float, float]
    eps: float
    weight_decay: float


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int
    max_iters: int
    eval_interval: int
    eval_iters: int
    log_interval: int
    seed: int
    device_preference: Sequence[str]
    muon: MuonOptimizerConfig
    adam: AdamOptimizerConfig
    checkpoint_dir: str
    results_dir: str
    plot_path: str
    metrics_path: str


@dataclass(frozen=True)
class InferenceConfig:
    prompt: str
    max_new_tokens: int
    checkpoint_path: str


@dataclass(frozen=True)
class Config:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    inference: InferenceConfig


def _as_tuple(values: Sequence[Any], expected_len: int, desc: str) -> Tuple[Any, ...]:
    if len(values) != expected_len:
        raise ValueError(f"{desc} must have length {expected_len}, received {len(values)}")
    return tuple(values)


def _load_yaml(path: Path) -> Dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    try:
        payload = yaml.safe_load(raw)
    except yaml.YAMLError as exc:  # pragma: no cover
        raise ValueError(f"Failed to parse configuration at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration at {path} must define a mapping at the top level.")
    return payload


def load_config(path: str | Path) -> Config:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    payload = _load_yaml(cfg_path)

    data_cfg = DataConfig(**payload["data"])
    model_cfg = ModelConfig(**payload["model"])

    muon_raw = payload["training"]["muon"]
    adam_raw = payload["training"]["adam"]

    muon_cfg = MuonOptimizerConfig(**muon_raw)
    adam_cfg = AdamOptimizerConfig(
        lr=adam_raw["lr"],
        betas=_as_tuple(adam_raw["betas"], 2, "Adam betas"),
        eps=adam_raw["eps"],
        weight_decay=adam_raw["weight_decay"],
    )

    training_cfg = TrainingConfig(
        batch_size=payload["training"]["batch_size"],
        max_iters=payload["training"]["max_iters"],
        eval_interval=payload["training"]["eval_interval"],
        eval_iters=payload["training"]["eval_iters"],
        log_interval=payload["training"]["log_interval"],
        seed=payload["training"]["seed"],
        device_preference=tuple(payload["training"]["device_preference"]),
        muon=muon_cfg,
        adam=adam_cfg,
        checkpoint_dir=payload["training"]["checkpoint_dir"],
        results_dir=payload["training"]["results_dir"],
        plot_path=payload["training"]["plot_path"],
        metrics_path=payload["training"]["metrics_path"],
    )

    inference_cfg = InferenceConfig(**payload["inference"])

    return Config(
        data=data_cfg,
        model=model_cfg,
        training=training_cfg,
        inference=inference_cfg,
    )
