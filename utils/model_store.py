# Saved models. Each model has its own folder saved_models/<name>/ containing:
#   info.json    hyperparameters, training settings, which dataset and tokenizer ("char" or "bpe") it uses, progress
#   vocab.json   copy of the dataset's tokenizer, so the model still works if the dataset is changed or deleted
#   latest.pt    most recent weights + optimizer state (used to continue training)
#   best.pt      weights with the lowest validation loss so far (used for generating text)

import json
import os
import shutil
import time
from datetime import datetime

import torch

import config
from models.transformer import Transformer
from utils.tokenizers import KINDS, kind_of, load_tokenizer

MODELS_DIR = "saved_models"


def get_device():
    if config.device != "auto":
        return config.device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_dir(name):
    return os.path.join(MODELS_DIR, name)


def model_exists(name):
    return os.path.exists(os.path.join(model_dir(name), "info.json"))


def path(name, filename):
    return os.path.join(model_dir(name), filename)


def build_model(hyperparameters, vocab_size):
    return Transformer(
        vocab_size,
        hyperparameters["d_model"],
        hyperparameters["n_heads"],
        hyperparameters["n_layers"],
        hyperparameters["block_size"],
        hyperparameters["dropout"],
    )


def count_parameters(hyperparameters, vocab_size):
    # Build the model on the "meta" device: shapes only, no memory used, so it's instant
    with torch.device("meta"):
        model = build_model(hyperparameters, vocab_size)
    return sum(p.numel() for p in model.parameters())


def create_model(name, dataset_info, hyperparameters, training):
    os.makedirs(model_dir(name))
    from utils.datasets import dataset_dir
    shutil.copy(os.path.join(dataset_dir(dataset_info["name"]), "vocab.json"), path(name, "vocab.json"))

    info = {
        "name": name,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": dataset_info,
        "tokenizer": kind_of(dataset_info),
        "hyperparameters": hyperparameters,
        "parameters": count_parameters(hyperparameters, dataset_info["vocab_size"]),
        # lr_decay_steps: the learning rate schedule ends here, even if max_steps is raised later
        "training": {**training, "lr_decay_steps": training["max_steps"]},
        "progress": {
            "steps_trained": 0,
            "best_val_loss": None,
            "best_step": None,
            "last_train_loss": None,
            "last_val_loss": None,
        },
        "history": [],  # [step, train loss, val loss] at every evaluation
    }
    save_info(info)
    return info


def load_info(name):
    with open(path(name, "info.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def save_info(info):
    def write(p):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
    _atomic_write(path(info["name"], "info.json"), write)


def list_models():
    if not os.path.isdir(MODELS_DIR):
        return []
    return [load_info(n) for n in sorted(os.listdir(MODELS_DIR)) if model_exists(n)]


def load_vocab(name):
    return load_tokenizer(path(name, "vocab.json"))


def has_weights(name):
    return os.path.exists(path(name, "best.pt")) or os.path.exists(path(name, "latest.pt"))


def _atomic_write(target, write):
    # Write to a temp file first, then swap it in.
    # If the program is stopped halfway through saving, the old file is still intact.
    tmp = target + ".tmp"
    write(tmp)
    # On Windows the swap fails while another program (or the GUI loading the model, or OneDrive syncing)
    # has the file open for a moment, so try again a few times before giving up
    for attempt in range(50):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.1)


def save_checkpoint(name, model, optimizer, scaler, steps_trained):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "steps_trained": steps_trained,
    }
    _atomic_write(path(name, "latest.pt"), lambda p: torch.save(state, p))


def save_best(name, model):
    _atomic_write(path(name, "best.pt"), lambda p: torch.save(model.state_dict(), p))


def load_checkpoint(name, device):
    return torch.load(path(name, "latest.pt"), map_location=device)


def load_for_generation(name, device):
    """Returns (model, tokenizer, which file was used)."""
    info = load_info(name)
    tokenizer = load_vocab(name)
    model = build_model(info["hyperparameters"], tokenizer.vocab_size())

    if os.path.exists(path(name, "best.pt")):
        model.load_state_dict(torch.load(path(name, "best.pt"), map_location=device))
        used = "best.pt"
    else:
        model.load_state_dict(load_checkpoint(name, device)["model"])
        used = "latest.pt"

    model.to(device)
    model.eval()
    return model, tokenizer, used


def copy_model(name, new_name):
    """Copy a model (weights, optimizer state, progress and history) under a new name.
    The copy is independent: training or deleting one doesn't affect the other."""
    info = load_info(name)
    os.makedirs(model_dir(new_name))  # fails if the folder already exists, so nothing is overwritten
    try:
        for filename in ("vocab.json", "latest.pt", "best.pt"):
            if os.path.exists(path(name, filename)):
                shutil.copy(path(name, filename), path(new_name, filename))
        # info.json holds the model's name, which decides where training saves, so it must be changed.
        # It is written last: the copy only shows up in the lists once it is complete
        info["name"] = new_name
        info["created"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        info["copied_from"] = name
        save_info(info)
    except BaseException:  # also Ctrl+C: don't leave half a copy behind
        shutil.rmtree(model_dir(new_name), ignore_errors=True)
        raise
    return info


def delete_model(name):
    shutil.rmtree(model_dir(name))


def chars_per_token(info):
    """About how many characters one token is, from the model's dataset (1 for a char model)."""
    ds = info["dataset"]
    return ds["characters"] / ds["tokens"] if ds.get("tokens") else 1.0


def context_text(info):
    """How much text the model sees at once, e.g. "512 characters" or "256 tokens (about 1,000 characters)"."""
    block = info["hyperparameters"]["block_size"]
    if kind_of(info) == "char":
        return f"{block:,} characters"
    return f"{block:,} tokens (about {round(block * chars_per_token(info), -1):,.0f} characters)"


def format_loss(info, loss):
    """A loss as text. A BPE model's loss is per token, so it is also shown per character
    (loss per token / characters per token), which can be compared with a char model's loss."""
    if loss is None:
        return "-"
    if kind_of(info) == "char":
        return f"{loss:.4f}"
    return f"{loss:.4f} ({loss / chars_per_token(info):.4f} per character)"


def format_params(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K"


def describe(info):
    """Full details of a model as text."""
    hp, tr, pr, ds = info["hyperparameters"], info["training"], info["progress"], info["dataset"]
    best = (f"{format_loss(info, pr['best_val_loss'])} (at step {pr['best_step']:,})"
            if pr["best_val_loss"] is not None else "-")
    last = (f"train {format_loss(info, pr['last_train_loss'])} | val {format_loss(info, pr['last_val_loss'])}"
            if pr["last_val_loss"] is not None else "-")
    tokens = f", {ds['tokens']:,} tokens" if kind_of(info) == "bpe" else ""
    files = [f for f in ("latest.pt", "best.pt") if os.path.exists(path(info["name"], f))]

    copied = f", copied from {info['copied_from']}" if "copied_from" in info else ""

    lines = [
        f"Model: {info['name']}   (created {info['created']}{copied})",
        f"  Parameters:      {info['parameters']:,}",
        f"  Tokenizer:       {KINDS[kind_of(info)]}, sees {context_text(info)} at once",
        f"  Dataset:         {ds['name']}  ({ds['characters']:,} chars{tokens}, vocab {ds['vocab_size']})",
        f"                   files: {', '.join(ds['files'])}",
        *[f"  Fine-tuned:      on {ft['dataset']} from step {ft['start_step']:,} ({ft['steps']:,} steps, "
          f"learning rate {ft['learning_rate']:g}), before that on {ft['from_dataset']}"
          for ft in info.get("finetunes", [])],
        "  Hyperparameters: " + ", ".join(f"{k}={v}" for k, v in hp.items()),
        "  Training:        " + ", ".join(f"{k}={v}" for k, v in tr.items()),
        f"  Progress:        {pr['steps_trained']:,} / {tr['max_steps']:,} steps",
        f"  Best val loss:   {best}",
        f"  Last eval:       {last}",
        f"  Saved files:     {', '.join(files) if files else 'none yet'}",
    ]
    return "\n".join(lines)
