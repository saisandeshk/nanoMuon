from __future__ import annotations

import argparse
from pathlib import Path

import torch

from nano_muon import (
    generate_text,
    load_config,
    load_model_for_inference,
    prepare_datasets,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="nanoMuon inference helper.")
    parser.add_argument(
        "--config",
        default="config/nano_muon.yaml",
        help="Path to the YAML config file. Relative paths resolve from the project root.",
    )
    parser.add_argument(
        "--prompt",
        help="Override the prompt specified in the config file.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Override the max_new_tokens value from the config.",
    )
    return parser.parse_args()


def _select_device(preference: tuple[str, ...]) -> torch.device:
    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    for option in preference:
        if option == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if option == "mps" and mps_available:
            return torch.device("mps")
        if option == "cpu":
            return torch.device("cpu")

    available = []
    if torch.cuda.is_available():
        available.append("cuda")
    if mps_available:
        available.append("mps")
    available.append("cpu")
    raise RuntimeError(
        "No preferred devices are available."
        f" Requested order: {preference}."
        f" Available: {tuple(available)}."
    )


def main() -> None:
    args = _parse_args()
    base_dir = Path(__file__).parent

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = base_dir / config_path

    cfg = load_config(config_path)
    print(f"Using config: {config_path}")

    # Ensure tokenizer vocabulary is available.
    _, _, tokenizer = prepare_datasets(base_dir, cfg.data)

    device = _select_device(tuple(cfg.training.device_preference))
    model, tokenizer = load_model_for_inference(cfg, base_dir, device)

    output = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt or cfg.inference.prompt,
        max_new_tokens=args.max_new_tokens or cfg.inference.max_new_tokens,
        device=device,
    )

    print("=== nanoMuon Inference ===")
    print(output)


if __name__ == "__main__":
    main()
