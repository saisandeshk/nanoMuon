from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import List

from nano_muon import (
    GPTLanguageModel,
    TrainingResult,
    ensure_artifacts,
    load_config,
    prepare_datasets,
    run_experiment,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train nanoMuon with AdamW and Muon optimizers.")
    parser.add_argument(
        "--config",
        default="config/nano_muon.yaml",
        help="Path to the YAML config file. Relative paths resolve from the project root.",
    )
    return parser.parse_args()


def _plot_results(results: List[TrainingResult], plot_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "matplotlib is required to plot loss curves. "
            "Install it with `uv pip install matplotlib`."
        ) from exc

    plt.figure(figsize=(8, 4.5))
    for result in results:
        plt.plot(result.eval_steps, result.val_losses, label=f"{result.label} val")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Validation Loss: AdamW vs Muon")
    plt.legend()
    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()


def _write_metrics(results: List[TrainingResult], metrics_path: Path) -> None:
    payload = []
    for item in results:
        payload.append(
            {
                "label": item.label,
                "eval_steps": item.eval_steps,
                "train_losses": item.train_losses,
                "val_losses": item.val_losses,
                "checkpoint_path": str(item.checkpoint_path),
            }
        )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    base_dir = Path(__file__).parent
    args = _parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = base_dir / config_path

    cfg = load_config(config_path)
    print(f"Using config: {config_path}")

    ensure_artifacts(base_dir, cfg.training)

    train_data, val_data, tokenizer = prepare_datasets(base_dir, cfg.data)
    base_model = GPTLanguageModel(cfg.model, tokenizer.vocab_size)
    base_state_dict = base_model.state_dict()

    results: List[TrainingResult] = []

    for label, use_muon in (("adam", False), ("muon", True)):
        result = run_experiment(
            label=label,
            cfg=cfg,
            train_data=train_data,
            val_data=val_data,
            tokenizer=tokenizer,
            base_state_dict=base_state_dict,
            base_dir=base_dir,
            use_muon=use_muon,
            log_fn=print,
        )
        results.append(result)

    _write_metrics(results, base_dir / cfg.training.metrics_path)
    _plot_results(results, base_dir / cfg.training.plot_path)

    print("Training complete. Metrics and plots written to artifacts directory.")


if __name__ == "__main__":
    main()
