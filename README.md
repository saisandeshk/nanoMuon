# nanoMuon

nanoMuon is a nanoGPT-inspired teaching project that compares AdamW with the Muon optimizer on character-level language modeling tasks. The focus is educational clarity: the code is split into small, well-documented modules, while still offering end-to-end training and inference flows that mirror real projects.

## Prerequisites
- Python 3.10+ with [`uv`](https://github.com/astral-sh/uv) for environment management.
- PyTorch 2.0+ (install a CUDA build for Muon experiments on NVIDIA GPUs). CPU and Apple MPS runs work for the tiny preset but will not be competitive for the large configs.
- Optional: [Hugging Face CLI token](https://huggingface.co/settings/tokens) if you want to stage datasets that require authentication or hit download limits.

## Installation
```sh
uv pip sync requirements.txt
```
This installs torch, matplotlib, Hugging Face utilities, and the other runtime dependencies. Install a CUDA wheel separately if your default wheel is CPU-only.

## Directory Layout
- `nano_muon/`: library modules for configuration loading, data staging, model definition, training, and inference.
- `train.py`, `inf.py`: thin CLI adapters that read YAML configs and call into the library.
- `config/`: YAML configuration profiles for different hardware targets.
- `datasets/`: local dataset staging area (contains `wizard_of_oz.txt` for the tiny demo).
- `Muon/`: vendored Muon optimizer implementation.
- `docs/`: supplemental reading (currently a Kimi K2 paper summary).

## Configuration Profiles
Configurations live in YAML documents under `config/` and share the same schema:

| Section | Key | Meaning |
| --- | --- | --- |
| `data` | `vocab_url` | Remote URL used if the vocabulary file is missing. |
|  | `vocab_file` | Relative path to the local character vocabulary file. |
|  | `dataset_url` | Optional URL to download the training corpus. |
|  | `dataset_file` | Local dataset path to read; must exist after staging. |
|  | `ascii_only` | Drop non-ASCII characters when `true`. |
|  | `train_split` | Fraction of the tokens reserved for training (rest for validation). |
|  | `hf_dataset`/`hf_*` | Hugging Face dataset info; set these (and leave `dataset_url` null) to materialize shards automatically. |
| `model` | `block_size`, `n_embd`, `n_head`, `n_layer`, `dropout` | Transformer hyperparameters. |
| `training` | `batch_size`, `max_iters`, `eval_interval`, `eval_iters`, `log_interval` | Training loop controls. |
|  | `seed` | RNG seed for reproducibility. |
|  | `device_preference` | Ordered list of devices to try (`cuda`, `mps`, `cpu`). |
|  | `muon` | Learning rate, momentum, weight decay for Muon params. |
|  | `adam` | AdamW hyperparameters for embedding/head weights. |
|  | `checkpoint_dir`, `results_dir`, `plot_path`, `metrics_path` | Relative output locations. |
| `inference` | `prompt`, `max_new_tokens`, `checkpoint_path` | Defaults used by the inference CLI. |

Available presets:
- `config/nano_muon.yaml`: Baseline configuration for a high-memory GPU (Mu vs Adam comparison).
- `config/nano_muon_rtx3090.yaml`: Faster evaluation cadence tuned for ~24 GB GPUs.
- `config/nano_muon_tiny.yaml`: CPU/MPS-friendly experiment using the bundled Wizard of Oz text.

## Dataset Staging
1. Place or download your dataset to the file listed in `dataset_file` (e.g., `datasets/fineweb_edu_train.txt`).
2. If `dataset_url` is set, the first run downloads the corpus and caches it locally.
3. If `hf_dataset` is provided, install `huggingface-hub`, optionally set `HF_TOKEN`, and let the loader fetch shards into `hf_cache_dir`.
4. The `datasets/README.md` file contains a short reminder of the layout.

Tokenizer characters are sourced from `vocab_file`. Both train and inference CLI commands will create directories listed under `checkpoint_dir` and `results_dir` on demand.

## Running Training
```sh
# Tiny CPU-friendly demo
uv run python train.py --config config/nano_muon_tiny.yaml

# Full comparison (requires a capable GPU)
uv run python train.py --config config/nano_muon.yaml
```
The script prints the config file in use, logs evaluation losses at the configured interval, saves checkpoints to `checkpoint_dir`, and writes metrics JSON plus a loss-curve plot to `results_dir`/`plot_path`.

## Running Inference
```sh
uv run python inf.py --config config/nano_muon_tiny.yaml --prompt "Once upon a time" --max-new-tokens 120
```
The CLI ensures the tokenizer and dataset exist, loads the checkpoint specified in the config (or the override you passed), and prints the generated text. Provide a custom prompt or token count via flags as shown above.

## Testing and Validation
Formal unit tests are not included yet. To sanity-check the setup:
- Load each configuration with `uv run python - <<'PY' ...` to confirm parsing works.
- Run the tiny training preset end-to-end on CPU to confirm Muon/Adam comparison completes without GPU.
- Inspect generated plots/metrics under `artifacts/` to verify loss curves behave as expected.

## Troubleshooting
- **No GPU detected**: the code falls back to the next device in `device_preference`; ensure the list includes `cpu` or `mps` if you lack CUDA hardware.
- **Slow CPU runs**: expect long runtimes for large configs; use `nano_muon_tiny.yaml` instead.
- **Dataset download errors**: set `HF_TOKEN` for rate-limited Hugging Face datasets or pre-download `dataset_file` manually.
- **Missing dependencies**: rerun `uv pip sync requirements.txt` and make sure your PyTorch build matches the desired backend (CUDA/MPS/CPU).

## Next Steps
- Add automated tests (e.g., smoke tests for training and inference adapters).
- Experiment with new YAML configs to chart Muon performance on other corpora.
- Extend the CLI with evaluation-only commands or checkpoint inspection helpers.
