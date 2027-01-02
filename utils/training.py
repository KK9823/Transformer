import math
import os
import time
from datetime import datetime

import torch
import torch.nn.functional as F

import config
from utils import model_store
from utils.CharTokenizer import EOT, EOT_CHAR
from utils.datasets import (dataset_exists, load_dataset_boundaries, load_dataset_data, load_dataset_info,
                            load_dataset_vocab, token_count)
from utils.tokenizers import kind_of
from utils.GetBatch import get_batch, split_positions


def get_lr(step, tr):
    """Linear warmup, then cosine decay from learning_rate down to min_lr at lr_decay_steps.
    After lr_decay_steps (if training is extended) it stays at min_lr.
    A fine-tuned model starts a new schedule at lr_start_step (the step fine-tuning started at)."""
    start = tr.get("lr_start_step", 0)
    step, decay_steps = step - start, tr["lr_decay_steps"] - start
    if step < tr["warmup_steps"]:
        return tr["learning_rate"] * (step + 1) / tr["warmup_steps"]
    progress = (step - tr["warmup_steps"]) / max(1, decay_steps - tr["warmup_steps"])
    progress = min(progress, 1.0)
    return tr["min_lr"] + 0.5 * (1 + math.cos(math.pi * progress)) * (tr["learning_rate"] - tr["min_lr"])


# ---------- Fine-tuning ----------

def show_chars(chars):
    """Chars as readable text (new lines, tabs and the end-of-story token can't be printed as they are)."""
    names = {"\n": "\\n", "\t": "\\t", " ": "(space)", EOT_CHAR: EOT}
    return " ".join(names.get(ch, ch) for ch in chars)


def unknown_dataset_chars(name, dataset_name):
    """Chars in the dataset that the model doesn't know (the model can't learn new ones)."""
    tokenizer = model_store.load_vocab(name)
    return [ch for ch in load_dataset_vocab(dataset_name).chars if ch not in tokenizer.stoi]


def finetune_problem(name, dataset_name):
    """Why the model can't be fine-tuned on the dataset, or None if it can."""
    if not model_store.model_exists(name):
        return f"There is no model called '{name}'."
    if not os.path.exists(model_store.path(name, "latest.pt")):
        return f"'{name}' hasn't been trained yet, so there is nothing to fine-tune. Train it first."
    if not dataset_exists(dataset_name):
        return f"There is no dataset called '{dataset_name}'."
    info = model_store.load_info(name)
    if info["dataset"]["name"] == dataset_name:
        return f"'{name}' is already trained on '{dataset_name}'. Use 'Continue training' instead."
    if kind_of(info) == "bpe" or kind_of(load_dataset_info(dataset_name)) == "bpe":
        return "Fine-tuning with BPE models or datasets isn't supported yet. Both must use characters."
    unknown = unknown_dataset_chars(name, dataset_name)
    if unknown:
        shown = show_chars(unknown[:30]) + (" ..." if len(unknown) > 30 else "")
        return (f"'{dataset_name}' has {len(unknown)} characters '{name}' doesn't know: {shown}. "
                "Remove them from the text and build the dataset again (converting conversations with "
                "'only keep conversations this model can read' does this for you).")
    return None


def steps_per_pass(name, dataset_name):
    """About how many steps it takes to see all of the dataset's training text once."""
    info = model_store.load_info(name)
    tr, hp = info["training"], info["hyperparameters"]
    return max(1, round(token_count(load_dataset_info(dataset_name)) * 0.9 / (tr["batch_size"] * hp["block_size"])))


def start_finetune(name, dataset_name, steps, learning_rate, warmup_steps=None):
    """Set a model up to be fine-tuned on another dataset (then call train(name) to do it).
    The weights and optimizer state are kept and a new learning rate schedule starts.
    The best val loss is reset, because a loss on the new data can't be compared with the old one.
    The old dataset is remembered in info["finetunes"]."""
    problem = finetune_problem(name, dataset_name)
    if problem:
        raise ValueError(problem)
    info = model_store.load_info(name)
    tr, progress = info["training"], info["progress"]
    start = progress["steps_trained"]
    warmup = config.FINETUNE["warmup_steps"] if warmup_steps is None else warmup_steps

    info.setdefault("finetunes", []).append({
        "dataset": dataset_name,
        "from_dataset": info["dataset"]["name"],
        "start_step": start,
        "steps": steps,
        "learning_rate": learning_rate,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    info["dataset"] = load_dataset_info(dataset_name)
    tr.update(learning_rate=learning_rate, min_lr=learning_rate / 10, warmup_steps=min(warmup, steps // 2),
              lr_start_step=start, lr_decay_steps=start + steps, max_steps=start + steps)
    progress.update(best_val_loss=None, best_step=None, last_train_loss=None, last_val_loss=None,
                    baseline_pending=True)  # measure the loss on the new data before the first step
    model_store.save_info(info)
    return info


# ---------- Training ----------

def train(name, log=print, should_stop=None, on_step=None, on_eval=None):
    """Train (or continue training) a saved model until its max_steps, or until Ctrl+C.
    latest.pt is saved every eval_interval steps and when stopped, best.pt whenever val loss improves.

    Optional hooks (used by the GUI, the terminal menu uses the defaults):
      log(message)            where messages go (print by default)
      should_stop()           checked every step; when it returns True, training saves and stops
      on_step(steps, max)     called after every step
      on_eval(steps, train_loss, val_loss)  called after every evaluation"""
    info = model_store.load_info(name)
    hp, tr, progress = info["hyperparameters"], info["training"], info["progress"]
    dataset_name = info["dataset"]["name"]

    # The dataset may only use chars the model knows (its own dataset, or one it is fine-tuned on)
    if not dataset_exists(dataset_name):
        log(f"The dataset '{dataset_name}' this model was trained on no longer exists, so it can't be trained.")
        return
    tokenizer = model_store.load_vocab(name)
    dataset_vocab = load_dataset_vocab(dataset_name)
    if tokenizer.kind != dataset_vocab.kind or (tokenizer.kind == "bpe" and tokenizer.merges != dataset_vocab.merges):
        log(f"The dataset '{dataset_name}' doesn't use the same tokenizer as this model, so it can't be trained on it. "
            "(Was the dataset rebuilt?)")
        return
    unknown = [] if tokenizer.kind == "bpe" else [ch for ch in dataset_vocab.chars if ch not in tokenizer.stoi]
    if unknown:
        log(f"The dataset '{dataset_name}' has characters this model doesn't know ({show_chars(unknown[:30])}), "
            "so it can't be trained on it. (Was the dataset rebuilt with different text?)")
        return
    # Another dataset numbers its chars differently: remap[dataset id] = the model's id for that char
    remap = None
    if tokenizer.kind == "char" and dataset_vocab.chars != tokenizer.chars:
        remap = torch.tensor([tokenizer.stoi[ch] for ch in dataset_vocab.chars])

    device = model_store.get_device()
    data = load_dataset_data(dataset_name)
    vocab_size = tokenizer.vocab_size()

    # Mixed precision (only on Nvidia GPUs): bfloat16 if the GPU supports it, otherwise float16.
    # float16 needs a GradScaler so small gradients don't round to zero.
    device_type = device.split(":")[0]
    use_amp = config.use_amp and device_type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(device_type, enabled=use_amp and amp_dtype == torch.float16)

    def autocast():
        return torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp)

    def compute_loss(logits, y):
        return F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))

    model = model_store.build_model(hp, vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["learning_rate"])

    start_step = 0
    if os.path.exists(model_store.path(name, "latest.pt")):
        checkpoint = model_store.load_checkpoint(name, device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_step = checkpoint["steps_trained"]

    # Separate the data into training and evaluation
    # The text is split into chunks of whole stories so that no story is split between training and
    # validation, and no validation text ever appears in a training window
    # (the split is seeded, so it is the same every time, including when resuming)
    train_positions, val_positions = split_positions(len(data), hp["block_size"], load_dataset_boundaries(dataset_name))
    if len(train_positions) == 0 or len(val_positions) == 0:
        log("The dataset is too small to split into training and validation for this block_size.")
        return

    def batch(positions):
        x, y = get_batch(data, positions, hp["block_size"], tr["batch_size"])
        if remap is not None:
            x, y = remap[x], remap[y]
        return x.to(device), y.to(device)

    # Average the loss over eval_iters batches (one batch is too noisy to compare)
    @torch.no_grad()
    def estimate_loss(positions):
        model.eval()  # turn off dropout for evaluation
        total = 0.0
        for _ in range(tr["eval_iters"]):
            x, y = batch(positions)
            with autocast():
                total += compute_loss(model(x), y).item()
        model.train()
        return total / tr["eval_iters"]

    def save():
        model_store.save_checkpoint(name, model, optimizer, scaler, steps_trained)
        progress["steps_trained"] = steps_trained
        model_store.save_info(info)

    def evaluate(label="eval"):
        train_loss = estimate_loss(train_positions)
        val_loss = estimate_loss(val_positions)
        progress["last_train_loss"], progress["last_val_loss"] = train_loss, val_loss

        message = f"step {steps_trained:,} | {label}: train loss {train_loss:.4f} | val loss {val_loss:.4f}"
        if progress["best_val_loss"] is None or val_loss < progress["best_val_loss"]:
            model_store.save_best(name, model)
            progress["best_val_loss"], progress["best_step"] = val_loss, steps_trained
            message += " | new best, saved best.pt"
        log(message)
        # Every evaluation is kept, so the whole loss curve can be shown later (gui.py)
        info.setdefault("history", []).append([steps_trained, round(train_loss, 4), round(val_loss, 4)])
        save()
        if on_eval is not None:
            on_eval(steps_trained, train_loss, val_loss)

    log(f"\nTraining '{name}' on {device}{' (mixed precision)' if use_amp else ''}, "
          f"step {start_step:,} -> {tr['max_steps']:,}. Press Ctrl+C (or Stop in the GUI) to stop and save.\n")

    if start_step >= tr["max_steps"]:
        log(f"'{name}' has already been trained for its {tr['max_steps']:,} steps.")
        return

    steps_trained = start_step
    if progress.pop("baseline_pending", False):
        # Fine-tuning: the loss on the new data before any fine-tuning, to compare the later losses with
        evaluate("before fine-tuning")
    model.train()
    last_time, last_step = time.time(), start_step
    try:
        for step in range(start_step, tr["max_steps"]):
            # Set the learning rate for this step
            lr = get_lr(step, tr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if should_stop is not None and should_stop():
                raise KeyboardInterrupt  # same as Ctrl+C: save and stop

            x, y = batch(train_positions)

            with autocast():
                loss = compute_loss(model(x), y)

            optimizer.zero_grad()
            scaler.scale(loss).backward()

            # Gradient clipping: stops one bad batch from making a huge update
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])

            scaler.step(optimizer)
            scaler.update()
            steps_trained = step + 1
            if on_step is not None:
                on_step(steps_trained, tr["max_steps"])

            if step % 50 == 0:
                now = time.time()
                speed = (now - last_time) / max(1, steps_trained - last_step)
                last_time, last_step = now, steps_trained
                log(f"step {step:,} | train loss {loss.item():.4f} | lr {lr:.2e} | {speed * 1000:.0f} ms/step")

            # Evaluate and save every eval_interval steps, and at the very end
            if steps_trained % tr["eval_interval"] == 0 or steps_trained == tr["max_steps"]:
                evaluate()

    except KeyboardInterrupt:
        log("\nStopped. Saving...")
        save()
        log(f"Saved '{name}' at step {steps_trained:,}. Use 'Continue training' to pick up from here.")
        return

    log(f"\nTraining finished. '{name}' trained for {steps_trained:,} steps, "
          f"best val loss {progress['best_val_loss']:.4f} at step {progress['best_step']:,}.")
