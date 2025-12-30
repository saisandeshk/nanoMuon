from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from Muon.muon import SingleDeviceMuonWithAuxAdam

from .config import Config, ModelConfig, TrainingConfig
from .data import Tokenizer
from .model import GPTLanguageModel

LogFn = Callable[[str], None]


@dataclass
class TrainingResult:
    label: str
    eval_steps: List[int]
    train_losses: List[float]
    val_losses: List[float]
    checkpoint_path: Path


def _select_device(preference: Sequence[str]) -> torch.device:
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
        f" Requested order: {tuple(preference)}."
        f" Available: {tuple(available)}."
    )


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover
        torch.cuda.manual_seed_all(seed)


def _make_batcher(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: TrainingConfig,
    block_size: int,
    device: torch.device,
) -> Callable[[str], Tuple[torch.Tensor, torch.Tensor]]:
    if train_data.ndim != 1 or val_data.ndim != 1:
        raise ValueError("Training and validation tensors must be 1D sequences.")
    if len(train_data) <= block_size or len(val_data) <= block_size:
        raise ValueError("Dataset is too small for the configured block size.")

    def get_batch(split: str) -> Tuple[torch.Tensor, torch.Tensor]:
        source = train_data if split == "train" else val_data
        if len(source) <= block_size + 1:
            raise ValueError("Sequence length insufficient for batching.")
        ix = torch.randint(0, len(source) - block_size - 1, (cfg.batch_size,))
        x = torch.stack([source[i : i + block_size] for i in ix])
        y = torch.stack([source[i + 1 : i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    return get_batch


def _partition_parameters(model: GPTLanguageModel) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter]]:
    muon_params: List[torch.nn.Parameter] = []
    adam_params: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embed" not in name and "lm_head" not in name:
            muon_params.append(param)
        else:
            adam_params.append(param)
    muon_params.sort(key=lambda p: p.numel(), reverse=True)
    return muon_params, adam_params


def _create_optimizer(model: GPTLanguageModel, training_cfg: TrainingConfig, use_muon: bool) -> torch.optim.Optimizer:
    if use_muon:
        muon_params, adam_params = _partition_parameters(model)
        param_groups = []
        if muon_params:
            param_groups.append(
                dict(
                    params=muon_params,
                    lr=training_cfg.muon.lr,
                    momentum=training_cfg.muon.momentum,
                    weight_decay=training_cfg.muon.weight_decay,
                    use_muon=True,
                )
            )
        if adam_params:
            param_groups.append(
                dict(
                    params=adam_params,
                    lr=training_cfg.adam.lr,
                    betas=training_cfg.adam.betas,
                    eps=training_cfg.adam.eps,
                    weight_decay=training_cfg.adam.weight_decay,
                    use_muon=False,
                )
            )
        return SingleDeviceMuonWithAuxAdam(param_groups)

    return torch.optim.AdamW(
        model.parameters(),
        lr=training_cfg.adam.lr,
        betas=training_cfg.adam.betas,
        eps=training_cfg.adam.eps,
        weight_decay=training_cfg.adam.weight_decay,
    )


@torch.no_grad()
def _estimate_loss(
    model: GPTLanguageModel,
    get_batch: Callable[[str], Tuple[torch.Tensor, torch.Tensor]],
    eval_iters: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters, device=device)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            if loss is None:
                raise RuntimeError("Loss computation failed during evaluation.")
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


def run_experiment(
    label: str,
    cfg: Config,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    tokenizer: Tokenizer,
    base_state_dict: Dict[str, torch.Tensor],
    base_dir: Path,
    *,
    use_muon: bool,
    log_fn: Optional[LogFn] = None,
) -> TrainingResult:
    training_cfg = cfg.training
    model_cfg = cfg.model

    device = _select_device(training_cfg.device_preference)
    if log_fn:
        log_fn(f"[{label}] using device: {device}")

    _seed_everything(training_cfg.seed)

    model = GPTLanguageModel(model_cfg, tokenizer.vocab_size)
    model.load_state_dict(base_state_dict)
    model = model.to(device)

    optimizer = _create_optimizer(model, training_cfg, use_muon)
    get_batch = _make_batcher(train_data, val_data, training_cfg, model_cfg.block_size, device)

    eval_steps: List[int] = []
    train_losses: List[float] = []
    val_losses: List[float] = []

    for step in range(training_cfg.max_iters + 1):
        if step % training_cfg.eval_interval == 0:
            stats = _estimate_loss(model, get_batch, training_cfg.eval_iters, device)
            eval_steps.append(step)
            train_losses.append(stats["train"])
            val_losses.append(stats["val"])
            if log_fn:
                log_fn(
                    f"[{label}] step={step:04d} train_loss={stats['train']:.4f} val_loss={stats['val']:.4f}"
                )

        if step == training_cfg.max_iters:
            break

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        if loss is None:
            raise RuntimeError("Loss computation returned None during training.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    checkpoint_name = f"nano_{label}.pt"
    checkpoint_path = base_dir / cfg.training.checkpoint_dir / checkpoint_name
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu")
    torch.save(
        {
            "model_state": model_cpu.state_dict(),
            "model_config": asdict(model_cfg),
            "tokenizer_chars": list(tokenizer.characters),
        },
        checkpoint_path,
    )

    return TrainingResult(
        label=label,
        eval_steps=eval_steps,
        train_losses=train_losses,
        val_losses=val_losses,
        checkpoint_path=checkpoint_path,
    )
