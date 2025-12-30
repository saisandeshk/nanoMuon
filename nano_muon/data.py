from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import json
import io
import os
import time

import requests

try:  # pragma: no cover - allow dataset staging without torch dependencies
    import torch  # type: ignore
except (ImportError, OSError):
    torch = None  # type: ignore

from .config import DataConfig, TrainingConfig


class Tokenizer:
    def __init__(self, characters: Iterable[str]):
        chars = sorted(set(characters))
        if not chars:
            raise ValueError("Tokenizer requires at least one character.")
        self._char_to_idx = {c: i for i, c in enumerate(chars)}
        self._idx_to_char = {i: c for c, i in self._char_to_idx.items()}

    @property
    def vocab_size(self) -> int:
        return len(self._char_to_idx)

    @property
    def characters(self) -> Tuple[str, ...]:
        ordered = sorted(self._char_to_idx.items(), key=lambda kv: kv[1])
        return tuple(char for char, _ in ordered)

    def encode(self, text: str):
        if torch is None:
            raise RuntimeError("PyTorch is required to encode text; install it with GPU support if desired.")
        indices = [self._char_to_idx[c] for c in text if c in self._char_to_idx]
        return torch.tensor(indices, dtype=torch.long)

    def decode(self, tokens) -> str:
        if torch is None:
            raise RuntimeError("PyTorch is required to decode tokens; install it with GPU support if desired.")
        return "".join(self._idx_to_char[int(i)] for i in tokens.tolist())


def ensure_artifacts(base_dir: Path, training_cfg: TrainingConfig) -> None:
    (base_dir / training_cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    (base_dir / training_cfg.results_dir).mkdir(parents=True, exist_ok=True)
    Path(base_dir / training_cfg.plot_path).parent.mkdir(parents=True, exist_ok=True)


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=30) as response:
        response.raise_for_status()
        with target.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)


def _materialize_hf_dataset(cfg: DataConfig, target: Path) -> None:
    if cfg.hf_dataset is None:
        raise ValueError("hf_dataset must be provided to materialize a Hugging Face dataset.")
    if cfg.hf_limit is None:
        raise ValueError("hf_limit must be set when materializing a Hugging Face dataset.")

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "The `huggingface_hub` package is required to materialize Hugging Face datasets. "
            "Install it with `uv pip install huggingface-hub`."
        ) from exc

    try:
        import zstandard as zstd  # type: ignore
    except ImportError:  # pragma: no cover
        zstd = None  # type: ignore

    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:  # pragma: no cover
        pq = None  # type: ignore

    api = HfApi()
    repo_id = cfg.hf_dataset
    revision = cfg.hf_revision or "main"
    split_prefix = cfg.hf_split or "train"
    text_field = cfg.hf_text_field or "text"
    limit = cfg.hf_limit
    cache_dir = cfg.hf_cache_dir
    token = os.environ.get("HF_TOKEN")

    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
    shards = [
        f
        for f in files
        if f.startswith(split_prefix)
        and (f.endswith(".jsonl.zst") or f.endswith(".parquet"))
    ]
    shards.sort()
    if not shards:
        raise RuntimeError(
            f"No supported shards (.jsonl.zst or .parquet) found under split '{split_prefix}' in {repo_id}."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("", encoding="utf-8")
    processed = 0
    for shard in shards:
        try:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=shard,
                repo_type="dataset",
                revision=revision,
                token=token,
                local_dir=cache_dir,
            )
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Failed to download shard from Hugging Face Hub. If you see HTTP 429, set the "
                "HF_TOKEN environment variable with an access token."
            ) from exc

        if shard.endswith(".jsonl.zst"):
            if zstd is None:
                raise RuntimeError(
                    "Encountered .jsonl.zst shard but the `zstandard` package is not installed. "
                    "Install it with `uv pip install zstandard`."
                )
            with open(local_path, "rb") as compressed:
                reader = zstd.ZstdDecompressor().stream_reader(compressed)
                text_reader = io.TextIOWrapper(reader, encoding="utf-8")
                with target.open("a", encoding="utf-8") as out_f:
                    for line in text_reader:
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        text = payload.get(text_field)
                        if not isinstance(text, str):
                            continue
                        out_f.write(text)
                        out_f.write("\n")
                        processed += 1
                        if processed >= limit:
                            return
        elif shard.endswith(".parquet"):
            if pq is None:
                raise RuntimeError(
                    "Encountered .parquet shard but `pyarrow` is not installed. "
                    "Install it with `uv pip install pyarrow`."
                )
            parquet = pq.ParquetFile(local_path)
            with target.open("a", encoding="utf-8") as out_f:
                for batch in parquet.iter_batches(columns=[text_field], batch_size=1024):
                    column = batch.column(0)
                    for value in column.to_pylist():
                        if isinstance(value, bytes):
                            try:
                                value = value.decode("utf-8")
                            except Exception:
                                continue
                        if not isinstance(value, str):
                            continue
                        out_f.write(value)
                        out_f.write("\n")
                        processed += 1
                        if processed >= limit:
                            return
        else:
            continue
        # be kind to the Hub if no token provided
        if token is None:
            time.sleep(0.25)

    if processed == 0:
        raise RuntimeError("Hugging Face dataset materialization produced no records.")


def ensure_dataset(base_dir: Path, data_cfg: DataConfig) -> Tuple[Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = base_dir / data_cfg.vocab_file
    if not vocab_path.exists():
        if data_cfg.vocab_url is None:
            raise FileNotFoundError(f"Vocabulary file missing and no vocab_url provided: {vocab_path}")
        _download(data_cfg.vocab_url, vocab_path)

    dataset_path = base_dir / data_cfg.dataset_file
    if not dataset_path.exists():
        if data_cfg.dataset_url:
            _download(data_cfg.dataset_url, dataset_path)
        elif data_cfg.hf_dataset is not None:
            _materialize_hf_dataset(data_cfg, dataset_path)
        else:
            raise FileNotFoundError(
                f"Dataset file missing and neither dataset_url nor hf_dataset provided: {dataset_path}"
            )

    return dataset_path, vocab_path


def _normalize(text: str, ascii_only: bool) -> str:
    if ascii_only:
        return "".join(c for c in text if ord(c) < 128)
    return text


def prepare_datasets(base_dir: Path, data_cfg: DataConfig) -> Tuple["torch.Tensor", "torch.Tensor", Tokenizer]:
    if torch is None:
        raise RuntimeError("PyTorch is required to prepare datasets.")
    dataset_path, vocab_path = ensure_dataset(base_dir, data_cfg)

    vocab_text = vocab_path.read_text(encoding="utf-8")
    vocab_text = _normalize(vocab_text, data_cfg.ascii_only)
    tokenizer = Tokenizer(vocab_text)

    data_text = dataset_path.read_text(encoding="utf-8")
    data_text = _normalize(data_text, data_cfg.ascii_only)

    data_tensor = tokenizer.encode(data_text)
    splitter = int(len(data_tensor) * data_cfg.train_split)
    train_data = data_tensor[:splitter]
    val_data = data_tensor[splitter:]
    return train_data, val_data, tokenizer
