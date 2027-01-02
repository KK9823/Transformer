# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A GPT-style transformer written from scratch in PyTorch, with a character-level or BPE tokenizer. There are two front ends over the same code in `utils/`, and they share the same saved models and datasets:
- `main.py`: a terminal menu.
- `gui.py`: a Gradio 6 app with Generate, Chat, Train, Models and Data tabs.

When you add a feature, add it to both front ends.

## Commands

- Install: `pip install -r requirements.txt`. This installs the CPU-only version of PyTorch. For CUDA on this machine (RTX 4060, driver supports up to CUDA 12.7), use `pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu126`.
- Run the terminal menu: `python main.py`
- Run the GUI: `python gui.py` (opens in a browser)
- The virtual environment is `.venv` (Python 3.13).
- Run everything from the repo root. `MODELS_DIR = "saved_models"` and `data/raw`, `data/processed`, `data/datasets` are relative paths.

There is no test suite, linter or build step. To check a change, write a throwaway script in the scratchpad:
- Run it against a temporary copy of the repo, or point `model_store.MODELS_DIR` and `datasets.RAW_DIR`/`PROCESSED_DIR`/`DATASETS_DIR` at temp folders.
- Never test against the real `saved_models/` and `data/`. They hold the user's trained models, which took hours to train.
- To check the GUI, drive it with `gradio_client`. Dropdown choices are per session, so call the refresh endpoint (e.g. `/refresh_train_lists`) before an endpoint that reads a dropdown.

## Architecture

**Tokenizer** (`utils/CharTokenizer.py`)
- The vocab is a sorted list of the characters in the data.
- `<|endoftext|>` is mapped by `prepare_text` to one private-use character, `EOT_CHAR = "\U000F0000"`. It is one token and it marks story boundaries.
- `codepoints()` turns text into tensors in bulk. Don't loop over big text in Python.

**BPE tokenizer** (`utils/BPETokenizer.py`, written from scratch)
- Byte-level like GPT-2: ids 0-255 are bytes, 256 is `<|endoftext|>`, 257+ are merges in the order learned. `SPLIT` pre-splits text into words/numbers/punctuation/spaces, and merges never cross those pieces.
- `train()` updates pair counts incrementally (with a heap), so it is fast in Python. Merges are learned from about `config.bpe_sample_chars` of the text, spread over all of it. Encoding caches each word's ids.
- `utils/tokenizers.py` `load_tokenizer()` reads either kind of `vocab.json` (a list of chars means char; `{"type": "bpe", ...}` means BPE). `kind_of(info)` reads `"tokenizer"` from a dataset's or model's info.json. If it's missing, the kind is `"char"`, so old models and datasets work unchanged.
- Dataset info has `tokens` (the length of data.bin) next to `characters`. Use `datasets.token_count(info)`, because old datasets only have `characters`.
- A BPE loss is per token. `model_store.format_loss` also shows it per character so it can be compared with char models.
- Not supported yet: fine-tuning with BPE (`finetune_problem` refuses it).

**Datasets** (`utils/datasets.py`, stored in `data/datasets/<name>/`)
- Each dataset folder has:
  - `data.bin`: token ids as uint8/int16/int32, memory-mapped so they don't need to fit in RAM. TinyStories is about 1.9 GB.
  - `boundaries.pt`: positions where stories end.
  - `vocab.json`, `info.json`.
- Datasets are built in streamed pieces from files in `data/processed`. Punctuation cleanup is optional.
- `utils/GetBatch.py` `split_positions` makes a seeded 90/10 train/val split in chunks of about 10k chars. Chunk edges are moved to story boundaries, so no story is split between train and val.
- Valid window starts are stored as ranges (the `Windows` class), not as a list, because a list would be enormous.

**Models** (`models/` for the network, `utils/model_store.py` for storage in `saved_models/<name>/`)
- Each model folder has:
  - `info.json`: everything about the model: `hyperparameters`, `training`, `dataset`, `progress`, `history` (loss curve), and optionally `finetunes` and `copied_from`.
  - `vocab.json`: a copy of the dataset's vocab, so the model works even if the dataset is deleted.
  - `latest.pt`: weights, optimizer state and scaler, used to resume training.
  - `best.pt`: the weights with the lowest val loss, used for generation.
- A model's settings are frozen into its `info.json` when it's created. `config.py` only supplies defaults for new models.
- Writes go through `_atomic_write`. `copy_model` cleans up after itself if it is interrupted.

**Training** (`utils/training.py` `train(name, log, should_stop, on_step, on_eval)`)
- One loop serves both front ends. The terminal uses the default hooks and Ctrl+C. The GUI runs it in a background thread (`TrainingRun` in `gui.py`, one run at a time) and passes hooks for logging, stopping and the live charts.
- The model is evaluated and `latest.pt` saved every `eval_interval` steps. `best.pt` is saved whenever val loss improves.
- Uses AMP (bf16 when the GPU supports it) on CUDA only.
- Learning rate: warmup, then cosine decay to `min_lr`, counted from `lr_start_step`. `lr_start_step` is 0 for normal models.

**Fine-tuning**
- `start_finetune` points a model at a different dataset by rewriting its `info.json`. `train()` then continues as usual.
- The dataset's characters must be a subset of the model's. `train()` builds a `remap` tensor from dataset ids to model ids when the two vocabs differ.
- `start_finetune` also:
  - resets the learning rate schedule;
  - resets the best val loss;
  - sets `progress["baseline_pending"]` so that one eval runs before the first step;
  - adds an entry to `info["finetunes"]`.
- `finetune_problem()` returns a message explaining why a model can't be fine-tuned on a dataset. Both front ends use it for validation.

**Chat** (`utils/chat.py`)
- The model only continues stories, so a chat is written as a story:
  - an opening line;
  - then turns like `Name said, "..."` (or `asked` when the turn ends with `?`);
  - then the model's reply is generated after `{bot} said, "` and stops at the closing quote.
- `utils/dialogues.py` converts TinyDialogues `.txt` and SODA `.parquet` files from `data/raw` into this same format in `data/processed`, so models can be fine-tuned for chat.
- The converter can drop conversations that use characters a chosen model doesn't know. pyarrow is imported lazily, only for SODA.

**GUI conventions** (`gui.py`)
- Long jobs (training, dataset builds, conversions) run in threads, and generators yield progress to the page.
- Dropdowns are refreshed with the `dropdown()`/`initial()` helpers on tab select and on `demo.load`.
- Errors are raised as `gr.Error`.

## Conventions

- Code comments and user-facing text use plain, simple English, as in the existing code. Keep the README in sync when behaviour changes. The README is the user-facing documentation.
- Git: commits so far go to `main`. The user has asked for feature branches before and then merged them into `main` and deleted them.
- Not in git: `saved_models/`, `data/datasets/`, and everything in `data/raw/` and `data/processed/` except the 5 example ebooks.
