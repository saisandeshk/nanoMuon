from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch

from .config import Config, ModelConfig
from .data import Tokenizer
from .model import GPTLanguageModel


def _load_checkpoint(path: Path, device: torch.device) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {path}")
    return torch.load(path, map_location=device)


def _instantiate_model(model_config_dict: dict, vocab_size: int) -> GPTLanguageModel:
    model_cfg = ModelConfig(**model_config_dict)
    return GPTLanguageModel(model_cfg, vocab_size)


def load_model_for_inference(cfg: Config, base_dir: Path, device: torch.device) -> Tuple[GPTLanguageModel, Tokenizer]:
    checkpoint_path = base_dir / cfg.inference.checkpoint_path
    payload = _load_checkpoint(checkpoint_path, device)

    tokenizer_chars = payload["tokenizer_chars"]
    tokenizer = Tokenizer(tokenizer_chars)

    model = _instantiate_model(payload["model_config"], tokenizer.vocab_size)
    model.load_state_dict(payload["model_state"])
    model = model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate_text(
    model: GPTLanguageModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    prompt_tokens = tokenizer.encode(prompt)
    if prompt_tokens.numel() == 0:
        raise ValueError("Prompt did not contain any known vocabulary characters.")
    prompt_tokens = prompt_tokens.unsqueeze(0).to(device)
    generated = model.generate(prompt_tokens, max_new_tokens=max_new_tokens)
    return tokenizer.decode(generated[0].to("cpu"))
