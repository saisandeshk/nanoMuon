# Change: Introduce nanoMuon training and inference pipeline with Muon optimizer comparison
- Why: Provide Muon-backed NanoGPT training/inference utilities with baseline comparison and configuration.
- Patch:
```diff
--- /dev/null
+++ b/nano_muon/__init__.py
@@
+"""
+Nano Muon package exposing training and inference utilities.
+"""
+
+from .config import load_config
+from .model import GPTLanguageModel
+from .data import ensure_artifacts, ensure_dataset, prepare_datasets, Tokenizer
+from .training import (
+    run_experiment,
+    TrainingResult,
+)
+from .inference import load_model_for_inference, generate_text
+
+__all__ = [
+    "load_config",
+    "GPTLanguageModel",
+    "ensure_artifacts",
+    "Tokenizer",
+    "ensure_dataset",
+    "prepare_datasets",
+    "run_experiment",
+    "TrainingResult",
+    "load_model_for_inference",
+    "generate_text",
+]
```
```diff
--- /dev/null
+++ b/nano_muon/config.py
@@
+from __future__ import annotations
+
+import json
+from dataclasses import dataclass
+from pathlib import Path
+from typing import Any, Dict, List, Sequence, Tuple
+
+
+@dataclass(frozen=True)
+class DataConfig:
+    vocab_url: str
+    vocab_file: str
+    dataset_url: str
+    dataset_file: str
+    ascii_only: bool
+    train_split: float
+
+
+@dataclass(frozen=True)
+class ModelConfig:
+    block_size: int
+    n_embd: int
+    n_head: int
+    n_layer: int
+    dropout: float
+
+...
```
```diff
--- /dev/null
+++ b/nanoMuon-train.py
@@
+from nano_muon import (
+    GPTLanguageModel,
+    TrainingResult,
+    ensure_artifacts,
+    load_config,
+    prepare_datasets,
+    run_experiment,
+)
+
+...
```
- Validate:
  - `uv pip sync requirements.txt`
  - `uv run python train.py`

# Change: Relax requirements versions per GPU install needs
- Why: Allow dynamic selection of CUDA-compatible wheels by removing version pins and explicit URLs.
- Patch:
```diff
--- a/requirements.txt
+++ b/requirements.txt
@@
-torch @ https://download.pytorch.org/whl/cu121/torch-2.3.0%2Bcu121-cp310-cp310-linux_x86_64.whl
-nvidia-cudnn-cu12==8.9.7.29
-matplotlib==3.8.4
-requests==2.32.3
-typing_extensions==4.12.2
-urllib3==2.2.2
-idna==3.7
-charset-normalizer==3.3.2
-certifi==2024.7.4
-numpy==1.26.4
-sympy==1.12
-mpmath==1.3.0
-packaging==24.1
-Pillow==10.4.0
-pyparsing==3.1.2
-cycler==0.12.1
-python-dateutil==2.9.0.post0
-kiwisolver==1.4.5
-six==1.16.0
+torch
+matplotlib
+requests
+typing_extensions
+urllib3
+idna
+charset-normalizer
+certifi
+numpy
+sympy
+mpmath
+packaging
+Pillow
+pyparsing
+cycler
+python-dateutil
+kiwisolver
+six
```
- Validate:
  - `uv pip sync requirements.txt`
  - `uv run python train.py`

# Change: Add RTX 3090 scale config for nanoMuon
- Why: Provide a higher-capacity training profile that keeps Muon in its intended regime while fitting a 24GB RTX 3090.
- Patch:
```diff
--- /dev/null
+++ b/config/nano_muon_rtx3090.yaml
@@
+{
+  "data": {
+    "vocab_url": "https://github.com/Infatoshi/fcc-intro-to-llms/raw/refs/heads/main/vocab.txt",
+    "vocab_file": "vocab.txt",
+    "dataset_url": null,
+    "dataset_file": "datasets/slimpajama_train.txt",
+    "ascii_only": true,
+    "train_split": 0.995,
+    "hf_dataset": "cerebras/SlimPajama-627B",
+    "hf_split": "train",
+    "hf_text_field": "text",
+    "hf_limit": 200000,
+    "hf_cache_dir": "datasets/hf_cache"
+  },
+  "model": {
+    "block_size": 512,
+    "n_embd": 768,
+    "n_head": 12,
+    "n_layer": 16,
+    "dropout": 0.1
+  },
+  "training": {
+    "batch_size": 12,
+    "max_iters": 60000,
+    "eval_interval": 200,
+    "eval_iters": 40,
+    "log_interval": 50,
+    "seed": 1337,
+    "device_preference": ["cuda"],
+    "muon": {
+      "lr": 0.01,
+      "momentum": 0.97,
+      "weight_decay": 0.01
+    },
+    "adam": {
+      "lr": 0.0002,
+      "betas": [0.9, 0.98],
+      "eps": 1e-8,
+      "weight_decay": 0.01
+    },
+    "checkpoint_dir": "artifacts/checkpoints",
+    "results_dir": "artifacts/results",
+    "plot_path": "artifacts/plots/nano_muon_vs_adam_rtx3090.png",
+    "metrics_path": "artifacts/results/nano_muon_metrics_rtx3090.json"
+  },
+  "inference": {
+    "prompt": "Once upon a time",
+    "max_new_tokens": 120,
+    "checkpoint_path": "artifacts/checkpoints/nano_muon_rtx3090.pt"
+  }
+}
```
- Validate:
  - `cp config/nano_muon_rtx3090.yaml config/nano_muon.yaml && uv run python train.py` (24GB RTX 3090, CUDA 12.1+ stack; restore original config afterward)

# Change: Make nano_muon package exports lazy to avoid torch import when staging data
- Why: Allow dataset materialization commands to run without CUDA libraries present.
- Patch:
```diff
--- a/nano_muon/__init__.py
+++ b/nano_muon/__init__.py
@@
-"""
-Nano Muon package exposing training and inference utilities.
-"""
-
-from .config import load_config
-from .model import GPTLanguageModel
-from .data import ensure_artifacts, ensure_dataset, prepare_datasets, Tokenizer
-from .training import (
-    run_experiment,
-    TrainingResult,
-)
-from .inference import load_model_for_inference, generate_text
-
-__all__ = [
-    "load_config",
-    "GPTLanguageModel",
-    "ensure_artifacts",
-    "Tokenizer",
-    "ensure_dataset",
-    "prepare_datasets",
-    "run_experiment",
-    "TrainingResult",
-    "load_model_for_inference",
-    "generate_text",
-]
+"""
+Nano Muon package exposing training and inference utilities with lazy imports.
+
+Modules that depend on CUDA-heavy libraries (like `torch`) are loaded on demand so that
+lightweight helpers such as dataset staging can run without GPU libraries present.
+"""
+
+from __future__ import annotations
+
+from typing import Any, Dict
+
+__all__ = [
+    "load_config",
+    "GPTLanguageModel",
+    "ensure_artifacts",
+    "Tokenizer",
+    "ensure_dataset",
+    "prepare_datasets",
+    "run_experiment",
+    "TrainingResult",
+    "load_model_for_inference",
+    "generate_text",
+]
+
+
+_EXPORTS: Dict[str, str] = {
+    "load_config": "nano_muon.config",
+    "GPTLanguageModel": "nano_muon.model",
+    "ensure_artifacts": "nano_muon.data",
+    "Tokenizer": "nano_muon.data",
+    "ensure_dataset": "nano_muon.data",
+    "prepare_datasets": "nano_muon.data",
+    "run_experiment": "nano_muon.training",
+    "TrainingResult": "nano_muon.training",
+    "load_model_for_inference": "nano_muon.inference",
+    "generate_text": "nano_muon.inference",
+}
+
+
+def __getattr__(name: str) -> Any:
+    module_name = _EXPORTS.get(name)
+    if module_name is None:
+        raise AttributeError(f"module 'nano_muon' has no attribute '{name}'")
+    module = __import__(module_name, fromlist=[name])
+    attr = getattr(module, name)
+    globals()[name] = attr
+    return attr
+
+
+def __dir__() -> list[str]:
+    return sorted(set(globals().keys()).union(__all__))
```
- Validate:
  - `uv run python -c "import nano_muon; nano_muon.ensure_artifacts(__import__('pathlib').Path('.'), nano_muon.load_config('config/nano_muon.yaml').training)"`

# Change: Stage SlimPajama shards via Hugging Face Hub
- Why: Download a large-scale corpus without the `datasets` streamer, enabling Muon to train on 200k SlimPajama samples while keeping dependencies GPU-friendly.
- Patch:
```diff
--- a/nano_muon/config.py
+++ b/nano_muon/config.py
@@
-    hf_dataset: str | None = None
-    hf_split: str | None = None
-    hf_text_field: str = "text"
-    hf_limit: int | None = None
-    hf_cache_dir: str | None = None
-    hf_trust_remote_code: bool = False
+    hf_dataset: str | None = None
+    hf_split: str | None = None
+    hf_revision: str | None = None
+    hf_text_field: str = "text"
+    hf_limit: int | None = None
+    hf_cache_dir: str | None = None
@@
-def _materialize_hf_dataset(cfg: DataConfig, target: Path) -> None:
-    try:
-        from datasets import load_dataset  # type: ignore
-    except ImportError as exc:  # pragma: no cover
-        raise RuntimeError(
-            "The `datasets` package is required to materialize Hugging Face datasets. "
-            "Install it with `uv pip install datasets`."
-        ) from exc
-    if cfg.hf_dataset is None:
-        raise ValueError("hf_dataset must be provided to materialize a Hugging Face dataset.")
-    split = cfg.hf_split or "train"
-    dataset = load_dataset(
-        cfg.hf_dataset,
-        split=split,
-        streaming=True,
-        cache_dir=cfg.hf_cache_dir,
-        trust_remote_code=cfg.hf_trust_remote_code,
-    )
-    target.parent.mkdir(parents=True, exist_ok=True)
-    count = 0
-    with target.open("w", encoding="utf-8") as fh:
-        for row in dataset:
-            text_field = cfg.hf_text_field or "text"
-            if text_field not in row:
-                raise KeyError(f"Text field '{text_field}' not found in dataset row.")
-            text = row[text_field]
-            if not isinstance(text, str):
-                raise TypeError(f"Expected text field '{text_field}' to be str, received {type(text)}")
-            fh.write(text)
-            fh.write("\n")
-            count += 1
-            if cfg.hf_limit is not None and count >= cfg.hf_limit:
-                break
-    if count == 0:
-        raise RuntimeError("Hugging Face dataset materialization produced no records.")
+def _materialize_hf_dataset(cfg: DataConfig, target: Path) -> None:
+    if cfg.hf_dataset is None:
+        raise ValueError("hf_dataset must be provided to materialize a Hugging Face dataset.")
+    if cfg.hf_limit is None:
+        raise ValueError("hf_limit must be set when materializing a Hugging Face dataset.")
+
+    from huggingface_hub import HfApi, hf_hub_download
+    import zstandard as zstd
+
+    api = HfApi()
+    repo_id = cfg.hf_dataset
+    revision = cfg.hf_revision or "main"
+    split_prefix = cfg.hf_split or "train"
+    text_field = cfg.hf_text_field or "text"
+    limit = cfg.hf_limit
+    cache_dir = cfg.hf_cache_dir
+    token = os.environ.get("HF_TOKEN")
+
+    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
+    shards = [f for f in files if f.startswith(split_prefix) and f.endswith(".jsonl.zst")]
+    shards.sort()
+    if not shards:
+        raise RuntimeError(f"No .jsonl.zst shards found under split '{split_prefix}' in {repo_id}.")
+
+    target.parent.mkdir(parents=True, exist_ok=True)
+    target.write_text("", encoding="utf-8")
+    processed = 0
+    for shard in shards:
+        local_path = hf_hub_download(
+            repo_id=repo_id,
+            filename=shard,
+            repo_type="dataset",
+            revision=revision,
+            token=token,
+            local_dir=cache_dir,
+        )
+
+        with open(local_path, "rb") as compressed:
+            reader = zstd.ZstdDecompressor().stream_reader(compressed)
+            text_reader = io.TextIOWrapper(reader, encoding="utf-8")
+            with target.open("a", encoding="utf-8") as out_f:
+                for line in text_reader:
+                    try:
+                        payload = json.loads(line)
+                    except json.JSONDecodeError:
+                        continue
+                    text = payload.get(text_field)
+                    if not isinstance(text, str):
+                        continue
+                    out_f.write(text)
+                    out_f.write("\n")
+                    processed += 1
+                    if processed >= limit:
+                        return
+        if token is None:
+            time.sleep(0.25)
+
+    if processed == 0:
+        raise RuntimeError("Hugging Face dataset materialization produced no records.")
```
```diff
--- a/requirements.txt
+++ b/requirements.txt
@@
-requests
-datasets
-zstandard
-fsspec
-pandas
-pytz
-pyarrow
-huggingface-hub
-tqdm
-pyyaml
-filelock
-multiprocess
-dill
-httpx
-xxhash
-typing_extensions
-urllib3
-idna
-charset-normalizer
-certifi
-numpy
-sympy
-mpmath
-packaging
-Pillow
-pyparsing
-cycler
-python-dateutil
-kiwisolver
-six
+requests
+huggingface-hub
+zstandard
+xxhash
+httpx
+filelock
+pyyaml
+tqdm
+typing_extensions
+urllib3
+idna
+charset-normalizer
+certifi
+numpy
+sympy
+mpmath
+packaging
+Pillow
+pyparsing
+cycler
+python-dateutil
+kiwisolver
+six
```
- Validate:
  - `uv pip sync requirements.txt`
  - `uv run python -c "from nano_muon.config import load_config; from nano_muon.data import ensure_dataset; from pathlib import Path; cfg = load_config('config/nano_muon_rtx3090.yaml'); ensure_dataset(Path('.'), cfg.data)"`

# Change: Rename nanoMuon CLI entry points and drop legacy NanoGPT scripts
- Why: Standardize script names to `train.py`/`inf.py` and remove unused NanoGPT wrappers.
- Patch:
```diff
--- a/nanoMuon-train.py
+++ b/train.py
@@
-from __future__ import annotations
-
-import json
-from pathlib import Path
-from typing import List
+from __future__ import annotations
+
+import json
+from pathlib import Path
+from typing import List

# Change: Switch large-scale corpus to FineWeb EDU and add Parquet ingestion
- Why: Use `karpathy/fineweb-edu-100B-shuffle` shards and extend the dataset materializer to handle `.parquet` files alongside `.jsonl.zst`.
- Patch:
```diff
--- a/config/nano_muon_rtx3090.yaml
+++ b/config/nano_muon_rtx3090.yaml
@@
-    "dataset_file": "datasets/slimpajama_train.txt",
-    "hf_dataset": "cerebras/SlimPajama-627B",
-    "hf_split": "train",
+    "dataset_file": "datasets/fineweb_edu_train.txt",
+    "hf_dataset": "karpathy/fineweb-edu-100B-shuffle",
+    "hf_split": "shard_",
@@
     "hf_limit": 200000,
     "hf_cache_dir": "datasets/hf_cache"
--- a/config/nano_muon.yaml
+++ b/config/nano_muon.yaml
@@
-    "dataset_file": "datasets/slimpajama_train.txt",
-    "hf_dataset": "cerebras/SlimPajama-627B",
-    "hf_split": "train",
+    "dataset_file": "datasets/fineweb_edu_train.txt",
+    "hf_dataset": "karpathy/fineweb-edu-100B-shuffle",
+    "hf_split": "shard_",
--- a/nano_muon/data.py
+++ b/nano_muon/data.py
@@
-import json
-import io
-import os
-import time
-
-import requests
-
-try:  # pragma: no cover - allow dataset staging without torch dependencies
-    import torch  # type: ignore
-except (ImportError, OSError):
-    torch = None  # type: ignore
+import json
+import io
+import os
+import time
+
+import requests
+
+try:  # pragma: no cover - allow dataset staging without torch dependencies
+    import torch  # type: ignore
+except (ImportError, OSError):
+    torch = None  # type: ignore
@@
-    try:
-        from huggingface_hub import HfApi, hf_hub_download
-    except ImportError as exc:  # pragma: no cover
-        raise RuntimeError(
-            "The `huggingface_hub` package is required to materialize Hugging Face datasets. "
-            "Install it with `uv pip install huggingface-hub zstandard`."
-        ) from exc
-
-    try:
-        import zstandard as zstd  # type: ignore
-    except ImportError as exc:  # pragma: no cover
-        raise RuntimeError(
-            "The `zstandard` package is required to decompress SlimPajama shards. "
-            "Install it with `uv pip install zstandard`."
-        ) from exc
+    try:
+        from huggingface_hub import HfApi, hf_hub_download
+    except ImportError as exc:  # pragma: no cover
+        raise RuntimeError(
+            "The `huggingface_hub` package is required to materialize Hugging Face datasets. "
+            "Install it with `uv pip install huggingface-hub`."
+        ) from exc
+
+    try:
+        import zstandard as zstd  # type: ignore
+    except ImportError:  # pragma: no cover
+        zstd = None  # type: ignore
+
+    try:
+        import pyarrow.parquet as pq  # type: ignore
+    except ImportError:  # pragma: no cover
+        pq = None  # type: ignore
@@
-    shards = [f for f in files if f.startswith(split_prefix) and f.endswith(".jsonl.zst")]
+    shards = [
+        f
+        for f in files
+        if f.startswith(split_prefix)
+        and (f.endswith(".jsonl.zst") or f.endswith(".parquet"))
+    ]
@@
-        with open(local_path, "rb") as compressed:
-            reader = zstd.ZstdDecompressor().stream_reader(compressed)
-            text_reader = io.TextIOWrapper(reader, encoding="utf-8")
-            with target.open("a", encoding="utf-8") as out_f:
-                for line in text_reader:
-                    try:
-                        payload = json.loads(line)
-                    except json.JSONDecodeError:
-                        continue
-                    text = payload.get(text_field)
-                    if not isinstance(text, str):
-                        continue
-                    out_f.write(text)
-                    out_f.write("\n")
-                    processed += 1
-                    if processed >= limit:
-                        return
+        if shard.endswith(".jsonl.zst"):
+            if zstd is None:
+                raise RuntimeError(
+                    "Encountered .jsonl.zst shard but the `zstandard` package is not installed. "
+                    "Install it with `uv pip install zstandard`."
+                )
+            with open(local_path, "rb") as compressed:
+                reader = zstd.ZstdDecompressor().stream_reader(compressed)
+                text_reader = io.TextIOWrapper(reader, encoding="utf-8")
+                with target.open("a", encoding="utf-8") as out_f:
+                    for line in text_reader:
+                        try:
+                            payload = json.loads(line)
+                        except json.JSONDecodeError:
+                            continue
+                        text = payload.get(text_field)
+                        if not isinstance(text, str):
+                            continue
+                        out_f.write(text)
+                        out_f.write("\n")
+                        processed += 1
+                        if processed >= limit:
+                            return
+        elif shard.endswith(".parquet"):
+            if pq is None:
+                raise RuntimeError(
+                    "Encountered .parquet shard but `pyarrow` is not installed. "
+                    "Install it with `uv pip install pyarrow`."
+                )
+            parquet = pq.ParquetFile(local_path)
+            with target.open("a", encoding="utf-8") as out_f:
+                for batch in parquet.iter_batches(columns=[text_field], batch_size=1024):
+                    column = batch.column(0)
+                    for value in column.to_pylist():
+                        if isinstance(value, bytes):
+                            try:
+                                value = value.decode("utf-8")
+                            except Exception:
+                                continue
+                        if not isinstance(value, str):
+                            continue
+                        out_f.write(value)
+                        out_f.write("\n")
+                        processed += 1
+                        if processed >= limit:
+                            return
+        else:
+            continue
+--- a/requirements.txt
+++ b/requirements.txt
@@
 zstandard
+pyarrow
 xxhash
 httpx
 filelock
 pyyaml
```
- Validate:
  - `uv pip sync requirements.txt`
  - `uv run python -c "from nano_muon.config import load_config; from nano_muon.data import ensure_dataset; from pathlib import Path; cfg = load_config('config/nano_muon_rtx3090.yaml'); ensure_dataset(Path('.'), cfg.data)"`
-from nano_muon import (
-    GPTLanguageModel,
-    TrainingResult,
-    ensure_artifacts,
-    load_config,
-    prepare_datasets,
-    run_experiment,
-)
+from nano_muon import (
+    GPTLanguageModel,
+    TrainingResult,
+    ensure_artifacts,
+    load_config,
+    prepare_datasets,
+    run_experiment,
+)
```
```diff
--- a/nanoMuon-inf.py
+++ b/inf.py
@@
-from __future__ import annotations
-
-from pathlib import Path
-
-import torch
+from __future__ import annotations
+
+from pathlib import Path
+
+import torch
-from nano_muon import (
-    generate_text,
-    load_config,
-    load_model_for_inference,
-    prepare_datasets,
-)
+from nano_muon import (
+    generate_text,
+    load_config,
+    load_model_for_inference,
+    prepare_datasets,
+)
```
```diff
--- a/nanogpt-train.py
+++ /dev/null
@@ -1,0 +0,0 @@
```
```diff
--- a/nanogpt-inf.py
+++ /dev/null
@@ -1,0 +0,0 @@
```
- Validate:
  - `uv run python train.py`
  - `uv run python inf.py --prompt "Once upon a time"`

# Change: Switch configs to YAML and add tiny preset
- Why: Align configuration handling with the YAML-first policy and provide a CPU-friendly preset without regressing the existing GPU setups.
- Patch:
```diff
--- a/nano_muon/config.py
+++ b/nano_muon/config.py
@@
-from dataclasses import dataclass
-from pathlib import Path
-from typing import Any, Dict, List, Sequence, Tuple
-
-import json
+from dataclasses import dataclass
+from pathlib import Path
+from typing import Any, Dict, Sequence, Tuple
+
+import yaml
@@
-def _load_json_like(path: Path) -> Dict[str, Any]:
-    raw = path.read_text(encoding="utf-8")
-    try:
-        # JSON is a valid subset of YAML; this keeps dependencies minimal.
-        return json.loads(raw)
-    except json.JSONDecodeError as exc:  # pragma: no cover
-        raise ValueError(f"Failed to parse configuration at {path}: {exc}") from exc
+def _load_yaml(path: Path) -> Dict[str, Any]:
+    raw = path.read_text(encoding="utf-8")
+    try:
+        payload = yaml.safe_load(raw)
+    except yaml.YAMLError as exc:  # pragma: no cover
+        raise ValueError(f"Failed to parse configuration at {path}: {exc}") from exc
+    if not isinstance(payload, dict):
+        raise ValueError(f"Configuration at {path} must define a mapping at the top level.")
+    return payload
@@
-    payload = _load_json_like(cfg_path)
+    payload = _load_yaml(cfg_path)
```
```diff
--- a/config/nano_muon.yaml
+++ b/config/nano_muon.yaml
@@
-{
-  "data": {
-    "vocab_url": "https://github.com/Infatoshi/fcc-intro-to-llms/raw/refs/heads/main/vocab.txt",
-    "vocab_file": "vocab.txt",
-    "dataset_url": null,
-    "dataset_file": "datasets/fineweb_edu_train.txt",
-    "ascii_only": true,
-    "train_split": 0.995,
-    "hf_dataset": "karpathy/fineweb-edu-100B-shuffle",
-    "hf_split": "shard_",
-    "hf_text_field": "text",
-    "hf_limit": 200000,
-    "hf_cache_dir": "datasets/hf_cache"
-  },
-  "model": {
-    "block_size": 512,
-    "n_embd": 768,
-    "n_head": 12,
-    "n_layer": 16,
-    "dropout": 0.1
-  },
-  "training": {
-    "batch_size": 12,
-    "max_iters": 60000,
-    "eval_interval": 200,
-    "eval_iters": 40,
-    "log_interval": 50,
-    "seed": 1337,
-    "device_preference": ["cuda"],
-    "muon": {
-      "lr": 0.01,
-      "momentum": 0.97,
-      "weight_decay": 0.01
-    },
-    "adam": {
-      "lr": 0.0002,
-      "betas": [0.9, 0.98],
-      "eps": 1e-8,
-      "weight_decay": 0.01
-    },
-    "checkpoint_dir": "artifacts/checkpoints",
-    "results_dir": "artifacts/results",
-    "plot_path": "artifacts/plots/nano_muon_vs_adam_rtx3090.png",
-    "metrics_path": "artifacts/results/nano_muon_metrics_rtx3090.json"
-  },
-  "inference": {
-    "prompt": "Once upon a time",
-    "max_new_tokens": 120,
-    "checkpoint_path": "artifacts/checkpoints/nano_muon_rtx3090.pt"
-  }
-}
+data:
+  vocab_url: https://github.com/Infatoshi/fcc-intro-to-llms/raw/refs/heads/main/vocab.txt
+  vocab_file: vocab.txt
+  dataset_url: null
+  dataset_file: datasets/fineweb_edu_train.txt
+  ascii_only: true
+  train_split: 0.995
+  hf_dataset: karpathy/fineweb-edu-100B-shuffle
+  hf_split: shard_
+  hf_revision: null
+  hf_text_field: text
+  hf_limit: 200000
+  hf_cache_dir: datasets/hf_cache
+model:
+  block_size: 512
+  n_embd: 768
+  n_head: 12
+  n_layer: 16
+  dropout: 0.1
+training:
+  batch_size: 12
+  max_iters: 60000
+  eval_interval: 200
+  eval_iters: 40
+  log_interval: 50
+  seed: 1337
+  device_preference:
+    - cuda
+  muon:
+    lr: 0.01
+    momentum: 0.97
+    weight_decay: 0.01
+  adam:
+    lr: 0.0002
+    betas:
+      - 0.9
+      - 0.98
+    eps: 1.0e-08
+    weight_decay: 0.01
+  checkpoint_dir: artifacts/checkpoints
+  results_dir: artifacts/results
+  plot_path: artifacts/plots/nano_muon_vs_adam_rtx3090.png
+  metrics_path: artifacts/results/nano_muon_metrics_rtx3090.json
+inference:
+  prompt: "Once upon a time"
+  max_new_tokens: 120
+  checkpoint_path: artifacts/checkpoints/nano_muon_rtx3090.pt
```
```diff
--- a/config/nano_muon_rtx3090.yaml
+++ b/config/nano_muon_rtx3090.yaml
@@
-{
-  "data": {
-    "vocab_url": "https://github.com/Infatoshi/fcc-intro-to-llms/raw/refs/heads/main/vocab.txt",
-    "vocab_file": "vocab.txt",
-    "dataset_url": null,
-    "dataset_file": "datasets/fineweb_edu_train.txt",
-    "ascii_only": true,
-    "train_split": 0.995,
-    "hf_dataset": "karpathy/fineweb-edu-100B-shuffle",
-    "hf_split": "shard_",
-    "hf_text_field": "text",
-    "hf_limit": 200000,
-    "hf_cache_dir": "datasets/hf_cache"
-  },
-  "model": {
-    "block_size": 512,
-    "n_embd": 768,
-    "n_head": 12,
-    "n_layer": 16,
-    "dropout": 0.1
-  },
-  "training": {
-    "batch_size": 12,
-    "max_iters": 60000,
-    "eval_interval": 100,
-    "eval_iters": 10,
-    "log_interval": 50,
-    "seed": 1337,
-    "device_preference": ["cuda"],
-    "muon": {
-      "lr": 0.01,
-      "momentum": 0.97,
-      "weight_decay": 0.01
-    },
-    "adam": {
-      "lr": 0.0002,
-      "betas": [0.9, 0.98],
-      "eps": 1e-8,
-      "weight_decay": 0.01
-    },
-    "checkpoint_dir": "artifacts/checkpoints",
-    "results_dir": "artifacts/results",
-    "plot_path": "artifacts/plots/nano_muon_vs_adam_rtx3090.png",
-    "metrics_path": "artifacts/results/nano_muon_metrics_rtx3090.json"
-  },
-  "inference": {
-    "prompt": "Once upon a time",
-    "max_new_tokens": 120,
-    "checkpoint_path": "artifacts/checkpoints/nano_muon_rtx3090.pt"
-  }
-}
+data:
+  vocab_url: https://github.com/Infatoshi/fcc-intro-to-llms/raw/refs/heads/main/vocab.txt
+  vocab_file: vocab.txt
+  dataset_url: null
+  dataset_file: datasets/fineweb_edu_train.txt
+  ascii_only: true
+  train_split: 0.995
+  hf_dataset: karpathy/fineweb-edu-100B-shuffle
+  hf_split: shard_
+  hf_revision: null
+  hf_text_field: text
+  hf_limit: 200000
+  hf_cache_dir: datasets/hf_cache
+model:
+  block_size: 512
+  n_embd: 768
+  n_head: 12
+  n_layer: 16
+  dropout: 0.1
+training:
+  batch_size: 12
+  max_iters: 60000
+  eval_interval: 100
+  eval_iters: 10
+  log_interval: 50
+  seed: 1337
+  device_preference:
+    - cuda
+  muon:
+    lr: 0.01
+    momentum: 0.97
+    weight_decay: 0.01
+  adam:
+    lr: 0.0002
+    betas:
+      - 0.9
+      - 0.98
+    eps: 1.0e-08
+    weight_decay: 0.01
+  checkpoint_dir: artifacts/checkpoints
+  results_dir: artifacts/results
+  plot_path: artifacts/plots/nano_muon_vs_adam_rtx3090.png
+  metrics_path: artifacts/results/nano_muon_metrics_rtx3090.json
+inference:
+  prompt: "Once upon a time"
+  max_new_tokens: 120
+  checkpoint_path: artifacts/checkpoints/nano_muon_rtx3090.pt
```
```diff
--- /dev/null
+++ b/config/nano_muon_tiny.yaml
@@
+data:
+  vocab_url: null
+  vocab_file: vocab.txt
+  dataset_url: null
+  dataset_file: datasets/wizard_of_oz.txt
+  ascii_only: true
+  train_split: 0.9
+  hf_dataset: null
+  hf_split: null
+  hf_revision: null
+  hf_text_field: text
+  hf_limit: null
+  hf_cache_dir: null
+model:
+  block_size: 128
+  n_embd: 256
+  n_head: 8
+  n_layer: 4
+  dropout: 0.2
+training:
+  batch_size: 4
+  max_iters: 400
+  eval_interval: 50
+  eval_iters: 10
+  log_interval: 25
+  seed: 1337
+  device_preference:
+    - cuda
+    - cpu
+  muon:
+    lr: 0.01
+    momentum: 0.97
+    weight_decay: 0.01
+  adam:
+    lr: 0.0003
+    betas:
+      - 0.9
+      - 0.95
+    eps: 1.0e-08
+    weight_decay: 0.01
+  checkpoint_dir: artifacts/checkpoints
+  results_dir: artifacts/results
+  plot_path: artifacts/plots/nano_muon_vs_adam_tiny.png
+  metrics_path: artifacts/results/nano_muon_metrics_tiny.json
+inference:
+  prompt: "Once upon a time"
+  max_new_tokens: 80
+  checkpoint_path: artifacts/checkpoints/nano_muon_tiny.pt
```
- Validate:
  - `uv run python - <<'PY'
from nano_muon import load_config
cfg = load_config('config/nano_muon.yaml')
print(cfg.model.n_layer, cfg.training.adam.betas)
PY`
  - `uv run python - <<'PY'
from nano_muon import load_config
cfg = load_config('config/nano_muon_tiny.yaml')
print('device preference', cfg.training.device_preference)
PY`

# Change: Clean repo layout and improve CLI ergonomics
- Why: Remove transient artifacts, document the project, allow CPU/MPS fallbacks, and provide flexible config selection for training and inference.
- Patch:
  - file move: `paper.md` -> `docs/kimi_k2.md` (content unchanged)
  - file move: `wizard_of_oz.txt` -> `datasets/wizard_of_oz.txt` (content unchanged)
```diff
--- /dev/null
+++ b/.gitignore
@@
+__pycache__/
+*.pyc
+artifacts/
+datasets/
+!datasets/README.md
+!datasets/*.txt
+!datasets/*.md
+!datasets/.gitkeep
+*.pt
+.mypy_cache/
+.pytest_cache/
+.DS_Store
```
```diff
--- /dev/null
+++ b/datasets/README.md
@@
+# Datasets
+
+This folder holds local datasets for quick experiments. The default configuration expects a staged dataset at `datasets/fineweb_edu_train.txt`; the `nano_muon_tiny.yaml` config uses the bundled `wizard_of_oz.txt` sample for CPU-friendly experimentation.
```
```diff
--- /dev/null
+++ b/README.md
@@
+# nanoMuon
+
+nanoMuon is a nanoGPT-style educational project that compares AdamW against the Muon optimizer on character-level language modeling workloads. The code is trimmed for clarity while keeping the full training and inference flow, making it easy to inspect, modify, and extend.
+
+## Highlights
+- YAML-based configuration for data staging, model hyperparameters, and inference options.
+- Switchable optimizers: run the same experiment with AdamW or the Muon-with-aux-Adam variant.
+- CPU-friendly quickstart via `config/nano_muon_tiny.yaml`, with GPU-heavy presets retained for larger runs.
+- Minimal dataset tooling that can download public corpora or use the bundled Wizard of Oz sample.
+
+## Environment Setup
+Use [`uv`](https://github.com/astral-sh/uv) to manage Python tooling:
+
+```sh
+uv pip sync requirements.txt
+```
+
+The Muon optimizer expects a CUDA-enabled PyTorch build for serious training. For CPU-only exploration, use the tiny configuration; the training loop now falls back to CPU or Apple Silicon MPS when CUDA is unavailable.
+
+## Running Experiments
+
+Train both optimizers with a chosen configuration (defaults to `config/nano_muon.yaml`):
+
+```sh
+uv run python train.py --config config/nano_muon_tiny.yaml
+```
+
+Generate text from a saved checkpoint:
+
+```sh
+uv run python inf.py --config config/nano_muon_tiny.yaml --prompt "Once upon a time"
+```
+
+No checkpoint is bundled. After training, checkpoints land under `artifacts/checkpoints/` as specified in the YAML file.
+
+## Configuration Files
+Each YAML configuration holds four sections:
+
+- `data`: where to find or download the vocabulary and dataset. `hf_dataset`/`hf_*` fields trigger Hugging Face staging; otherwise `dataset_file` is expected locally.
+- `model`: transformer depth, width, and dropout settings.
+- `training`: optimizer hyperparameters, evaluation cadence, device preference order, and artifact locations.
+- `inference`: default prompt, generation length, and the checkpoint to load.
+
+Example configs:
+
+- `config/nano_muon.yaml`: baseline comparison aimed at a single high-memory GPU.
+- `config/nano_muon_rtx3090.yaml`: faster evaluation cadence tuned for 24 GB GPUs.
+- `config/nano_muon_tiny.yaml`: CPU-friendly experiment that trains on the bundled Wizard of Oz sample.
+
+## Repository Layout
+
+- `nano_muon/`: library code split into configuration, data staging, model definition, training, and inference helpers.
+- `train.py`, `inf.py`: thin CLI adapters that load YAML configs and call the library.
+- `datasets/`: local datasets. `wizard_of_oz.txt` provides a small built-in corpus.
+- `config/`: YAML configurations for different hardware targets.
+- `Muon/`: vendored Muon optimizer implementation for comparison runs.
+- `docs/`: supporting references, including notes on the Kimi K2 paper.
+
+## Next Steps
+- Stage a larger dataset with `hf_dataset` in the config to reproduce the Muon vs Adam comparison at scale.
+- Adjust the YAML to explore different model sizes or evaluation cadences.
+- Add new CLI adapters (for example, evaluation metrics) that call into the existing library surface.
```
```diff
--- a/nano_muon/training.py
+++ b/nano_muon/training.py
@@
-def _select_device(preference: Sequence[str]) -> torch.device:
-    if not torch.cuda.is_available():
-        raise RuntimeError("CUDA device required for nanoMuon training; no GPU detected.")
-    return torch.device("cuda")
+def _select_device(preference: Sequence[str]) -> torch.device:
+    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
+
+    for option in preference:
+        if option == "cuda" and torch.cuda.is_available():
+            return torch.device("cuda")
+        if option == "mps" and mps_available:
+            return torch.device("mps")
+        if option == "cpu":
+            return torch.device("cpu")
+
+    available = []
+    if torch.cuda.is_available():
+        available.append("cuda")
+    if mps_available:
+        available.append("mps")
+    available.append("cpu")
+    raise RuntimeError(
+        "No preferred devices are available."
+        f" Requested order: {tuple(preference)}."
+        f" Available: {tuple(available)}."
+    )
```
```diff
--- a/nano_muon/data.py
+++ b/nano_muon/data.py
@@
-        if torch is None:
-            raise RuntimeError("PyTorch is required to encode text; install torch with CUDA support.")
+        if torch is None:
+            raise RuntimeError("PyTorch is required to encode text; install it with GPU support if desired.")
@@
-        if torch is None:
-            raise RuntimeError("PyTorch is required to decode tokens; install torch with CUDA support.")
+        if torch is None:
+            raise RuntimeError("PyTorch is required to decode tokens; install it with GPU support if desired.")
@@
-    if torch is None:
-        raise RuntimeError("PyTorch with CUDA support is required to prepare datasets.")
+    if torch is None:
+        raise RuntimeError("PyTorch is required to prepare datasets.")
```
```diff
--- a/train.py
+++ b/train.py
@@
-import json
-from pathlib import Path
-from typing import List
+import json
+import argparse
+from pathlib import Path
+from typing import List
@@
-def main() -> None:
-    base_dir = Path(__file__).parent
-    cfg = load_config(base_dir / "config/nano_muon.yaml")
+def main() -> None:
+    base_dir = Path(__file__).parent
+    args = _parse_args()
+    config_path = Path(args.config)
+    if not config_path.is_absolute():
+        config_path = base_dir / config_path
+
+    cfg = load_config(config_path)
+    print(f"Using config: {config_path}")
```
```diff
--- a/inf.py
+++ b/inf.py
@@
-from pathlib import Path
-
-import torch
+import argparse
+from pathlib import Path
+
+import torch
@@
-def _select_device(preference: tuple[str, ...]) -> torch.device:
-    if not torch.cuda.is_available():
-        raise RuntimeError("CUDA device required for nanoMuon inference; no GPU detected.")
-    return torch.device("cuda")
+def _parse_args() -> argparse.Namespace:
+    parser = argparse.ArgumentParser(description="nanoMuon inference helper.")
+    parser.add_argument(
+        "--config",
+        default="config/nano_muon.yaml",
+        help="Path to the YAML config file. Relative paths resolve from the project root.",
+    )
+    parser.add_argument(
+        "--prompt",
+        help="Override the prompt specified in the config file.",
+    )
+    parser.add_argument(
+        "--max-new-tokens",
+        type=int,
+        help="Override the max_new_tokens value from the config.",
+    )
+    return parser.parse_args()
+
+
+def _select_device(preference: tuple[str, ...]) -> torch.device:
+    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
+
+    for option in preference:
+        if option == "cuda" and torch.cuda.is_available():
+            return torch.device("cuda")
+        if option == "mps" and mps_available:
+            return torch.device("mps")
+        if option == "cpu":
+            return torch.device("cpu")
+
+    available = []
+    if torch.cuda.is_available():
+        available.append("cuda")
+    if mps_available:
+        available.append("mps")
+    available.append("cpu")
+    raise RuntimeError(
+        "No preferred devices are available."
+        f" Requested order: {preference}."
+        f" Available: {tuple(available)}."
+    )
@@
-def main() -> None:
-    base_dir = Path(__file__).parent
-    cfg = load_config(base_dir / "config/nano_muon.yaml")
+def main() -> None:
+    args = _parse_args()
+    base_dir = Path(__file__).parent
+
+    config_path = Path(args.config)
+    if not config_path.is_absolute():
+        config_path = base_dir / config_path
+
+    cfg = load_config(config_path)
+    print(f"Using config: {config_path}")
@@
-    output = generate_text(
-        model=model,
-        tokenizer=tokenizer,
-        prompt=cfg.inference.prompt,
-        max_new_tokens=cfg.inference.max_new_tokens,
-        device=device,
-    )
+    output = generate_text(
+        model=model,
+        tokenizer=tokenizer,
+        prompt=args.prompt or cfg.inference.prompt,
+        max_new_tokens=args.max_new_tokens or cfg.inference.max_new_tokens,
+        device=device,
+    )
```
- Validate:
  - `uv run python - <<'PY'
from nano_muon.training import _select_device
print(_select_device(('cpu',)))
PY`
  - `uv run python - <<'PY'
from nano_muon import load_config, prepare_datasets
from pathlib import Path
cfg = load_config('config/nano_muon_tiny.yaml')
train_data, val_data, tokenizer = prepare_datasets(Path('.'), cfg.data)
print(train_data.shape, val_data.shape, tokenizer.vocab_size)
PY`

```diff
--- a/train.py
+++ b/train.py
@@
+def _parse_args() -> argparse.Namespace:
+    parser = argparse.ArgumentParser(description="Train nanoMuon with AdamW and Muon optimizers.")
+    parser.add_argument(
+        "--config",
+        default="config/nano_muon.yaml",
+        help="Path to the YAML config file. Relative paths resolve from the project root.",
+    )
+    return parser.parse_args()
```

# Change: Document end-to-end setup for GitHub release
- Why: Provide a single source of truth for prerequisites, configuration semantics, dataset staging, and troubleshooting so newcomers can run nanoMuon without reading the source.
- Patch:
```diff
--- a/README.md
+++ b/README.md
@@
-# nanoMuon
-
-nanoMuon is a nanoGPT-style educational project that compares AdamW against the Muon optimizer on character-level language modeling workloads. The code is trimmed for clarity while keeping the full training and inference flow, making it easy to inspect, modify, and extend.
-
-## Highlights
-- YAML-based configuration for data staging, model hyperparameters, and inference options.
-- Switchable optimizers: run the same experiment with AdamW or the Muon-with-aux-Adam variant.
-- CPU-friendly quickstart via `config/nano_muon_tiny.yaml`, with GPU-heavy presets retained for larger runs.
-- Minimal dataset tooling that can download public corpora or use the bundled Wizard of Oz sample.
-
-## Environment Setup
-Use [`uv`](https://github.com/astral-sh/uv) to manage Python tooling:
-
-```sh
-uv pip sync requirements.txt
-```
-
-The Muon optimizer expects a CUDA-enabled PyTorch build for serious training. For CPU-only exploration, use the tiny configuration; the training loop now falls back to CPU or Apple Silicon MPS when CUDA is unavailable.
-
-## Running Experiments
-
-Train both optimizers with a chosen configuration (defaults to `config/nano_muon.yaml`):
-
-```sh
-uv run python train.py --config config/nano_muon_tiny.yaml
-```
-
-Generate text from a saved checkpoint:
-
-```sh
-uv run python inf.py --config config/nano_muon_tiny.yaml --prompt "Once upon a time"
-```
-
-No checkpoint is bundled. After training, checkpoints land under `artifacts/checkpoints/` as specified in the YAML file.
-
-## Configuration Files
-Each YAML configuration holds four sections:
-
-- `data`: where to find or download the vocabulary and dataset. `hf_dataset`/`hf_*` fields trigger Hugging Face staging; otherwise `dataset_file` is expected locally.
-- `model`: transformer depth, width, and dropout settings.
-- `training`: optimizer hyperparameters, evaluation cadence, device preference order, and artifact locations.
-- `inference`: default prompt, generation length, and the checkpoint to load.
-
-Example configs:
-
-- `config/nano_muon.yaml`: baseline comparison aimed at a single high-memory GPU.
-- `config/nano_muon_rtx3090.yaml`: faster evaluation cadence tuned for 24 GB GPUs.
-- `config/nano_muon_tiny.yaml`: CPU-friendly experiment that trains on the bundled Wizard of Oz sample.
-
-## Repository Layout
-
-- `nano_muon/`: library code split into configuration, data staging, model definition, training, and inference helpers.
-- `train.py`, `inf.py`: thin CLI adapters that load YAML configs and call the library.
-- `datasets/`: local datasets. `wizard_of_oz.txt` provides a small built-in corpus.
-- `config/`: YAML configurations for different hardware targets.
-- `Muon/`: vendored Muon optimizer implementation for comparison runs.
-- `docs/`: supporting references, including notes on the Kimi K2 paper.
-
-## Next Steps
-- Stage a larger dataset with `hf_dataset` in the config to reproduce the Muon vs Adam comparison at scale.
-- Adjust the YAML to explore different model sizes or evaluation cadences.
-- Add new CLI adapters (for example, evaluation metrics) that call into the existing library surface.
+# nanoMuon
+
+nanoMuon is a nanoGPT-inspired teaching project that compares AdamW with the Muon optimizer on character-level language modeling tasks. The focus is educational clarity: the code is split into small, well-documented modules, while still offering end-to-end training and inference flows that mirror real projects.
+
+## Prerequisites
+- Python 3.10+ with [`uv`](https://github.com/astral-sh/uv) for environment management.
+- PyTorch 2.0+ (install a CUDA build for Muon experiments on NVIDIA GPUs). CPU and Apple MPS runs work for the tiny preset but will not be competitive for the large configs.
+- Optional: [Hugging Face CLI token](https://huggingface.co/settings/tokens) if you want to stage datasets that require authentication or hit download limits.
+
+## Installation
+```sh
+uv pip sync requirements.txt
+```
+This installs torch, matplotlib, Hugging Face utilities, and the other runtime dependencies. Install a CUDA wheel separately if your default wheel is CPU-only.
+
+## Directory Layout
+- `nano_muon/`: library modules for configuration loading, data staging, model definition, training, and inference.
+- `train.py`, `inf.py`: thin CLI adapters that read YAML configs and call into the library.
+- `config/`: YAML configuration profiles for different hardware targets.
+- `datasets/`: local dataset staging area (contains `wizard_of_oz.txt` for the tiny demo).
+- `Muon/`: vendored Muon optimizer implementation.
+- `docs/`: supplemental reading (currently a Kimi K2 paper summary).
+
+## Configuration Profiles
+Configurations live in YAML documents under `config/` and share the same schema:
+
+| Section | Key | Meaning |
+| --- | --- | --- |
+| `data` | `vocab_url` | Remote URL used if the vocabulary file is missing. |
+|  | `vocab_file` | Relative path to the local character vocabulary file. |
+|  | `dataset_url` | Optional URL to download the training corpus. |
+|  | `dataset_file` | Local dataset path to read; must exist after staging. |
+|  | `ascii_only` | Drop non-ASCII characters when `true`. |
+|  | `train_split` | Fraction of the tokens reserved for training (rest for validation). |
+|  | `hf_dataset`/`hf_*` | Hugging Face dataset info; set these (and leave `dataset_url` null) to materialize shards automatically. |
+| `model` | `block_size`, `n_embd`, `n_head`, `n_layer`, `dropout` | Transformer hyperparameters. |
+| `training` | `batch_size`, `max_iters`, `eval_interval`, `eval_iters`, `log_interval` | Training loop controls. |
+|  | `seed` | RNG seed for reproducibility. |
+|  | `device_preference` | Ordered list of devices to try (`cuda`, `mps`, `cpu`). |
+|  | `muon` | Learning rate, momentum, weight decay for Muon params. |
+|  | `adam` | AdamW hyperparameters for embedding/head weights. |
+|  | `checkpoint_dir`, `results_dir`, `plot_path`, `metrics_path` | Relative output locations. |
+| `inference` | `prompt`, `max_new_tokens`, `checkpoint_path` | Defaults used by the inference CLI. |
+
+Available presets:
+- `config/nano_muon.yaml`: Baseline configuration for a high-memory GPU (Mu vs Adam comparison).
+- `config/nano_muon_rtx3090.yaml`: Faster evaluation cadence tuned for ~24 GB GPUs.
+- `config/nano_muon_tiny.yaml`: CPU/MPS-friendly experiment using the bundled Wizard of Oz text.
+
+## Dataset Staging
+1. Place or download your dataset to the file listed in `dataset_file` (e.g., `datasets/fineweb_edu_train.txt`).
+2. If `dataset_url` is set, the first run downloads the corpus and caches it locally.
+3. If `hf_dataset` is provided, install `huggingface-hub`, optionally set `HF_TOKEN`, and let the loader fetch shards into `hf_cache_dir`.
+4. The `datasets/README.md` file contains a short reminder of the layout.
+
+Tokenizer characters are sourced from `vocab_file`. Both train and inference CLI commands will create directories listed under `checkpoint_dir` and `results_dir` on demand.
+
+## Running Training
+```sh
+# Tiny CPU-friendly demo
+uv run python train.py --config config/nano_muon_tiny.yaml
+
+# Full comparison (requires a capable GPU)
+uv run python train.py --config config/nano_muon.yaml
+```
+The script prints the config file in use, logs evaluation losses at the configured interval, saves checkpoints to `checkpoint_dir`, and writes metrics JSON plus a loss-curve plot to `results_dir`/`plot_path`.
+
+## Running Inference
+```sh
+uv run python inf.py --config config/nano_muon_tiny.yaml --prompt "Once upon a time" --max-new-tokens 120
+```
+The CLI ensures the tokenizer and dataset exist, loads the checkpoint specified in the config (or the override you passed), and prints the generated text. Provide a custom prompt or token count via flags as shown above.
+
+## Testing and Validation
+Formal unit tests are not included yet. To sanity-check the setup:
+- Load each configuration with `uv run python - <<'PY' ...` to confirm parsing works.
+- Run the tiny training preset end-to-end on CPU to confirm Muon/Adam comparison completes without GPU.
+- Inspect generated plots/metrics under `artifacts/` to verify loss curves behave as expected.
+
+## Troubleshooting
+- **No GPU detected**: the code falls back to the next device in `device_preference`; ensure the list includes `cpu` or `mps` if you lack CUDA hardware.
+- **Slow CPU runs**: expect long runtimes for large configs; use `nano_muon_tiny.yaml` instead.
+- **Dataset download errors**: set `HF_TOKEN` for rate-limited Hugging Face datasets or pre-download `dataset_file` manually.
+- **Missing dependencies**: rerun `uv pip sync requirements.txt` and make sure your PyTorch build matches the desired backend (CUDA/MPS/CPU).
+
+## Next Steps
+- Add automated tests (e.g., smoke tests for training and inference adapters).
+- Experiment with new YAML configs to chart Muon performance on other corpora.
+- Extend the CLI with evaluation-only commands or checkpoint inspection helpers.
```
```diff
--- a/datasets/README.md
+++ b/datasets/README.md
@@
-# Datasets
-
-This folder holds local datasets for quick experiments. The default configuration expects a staged dataset at `datasets/fineweb_edu_train.txt`; the `nano_muon_tiny.yaml` config uses the bundled `wizard_of_oz.txt` sample for CPU-friendly experimentation.
+# Datasets
+
+This directory is where nanoMuon expects local corpora and vocabulary files. Nothing is committed by default beyond the bundled `wizard_of_oz.txt` sample used by `config/nano_muon_tiny.yaml`.
+
+## Staging Options
+1. **Manual copy**: drop a text file at the path referenced by `dataset_file` in your YAML config.
+2. **HTTP download**: set `dataset_url`; the data loader will fetch the file on first use.
+3. **Hugging Face dataset**: provide `hf_dataset`, optional `hf_revision`, and `hf_split`/`hf_limit`. Install `huggingface-hub`, optionally export `HF_TOKEN`, and the loader will populate `hf_cache_dir` and concatenate the shards into `dataset_file`.
+
+The vocabulary file (`vocab_file`) should live alongside the dataset. Both training and inference CLIs ensure the directories exist, so you can run them immediately after staging the data.
```
- Validate:
  - `uv run python - <<'PY'
from nano_muon import load_config
cfg = load_config('config/nano_muon.yaml')
print(cfg.model.n_layer, cfg.training.adam.betas)
PY`
  - `uv run python - <<'PY'
from nano_muon.training import _select_device
print(_select_device(('cpu',)))
PY`
