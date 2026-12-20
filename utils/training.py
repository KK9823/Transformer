import math
import os
import time

import torch
import torch.nn.functional as F

import config
from utils import model_store
from utils.datasets import dataset_exists, load_dataset_boundaries, load_dataset_data, load_dataset_vocab
from utils.GetBatch import get_batch, split_positions


def get_lr(step, tr):
    """Linear warmup, then cosine decay from learning_rate down to min_lr at lr_decay_steps.
    After lr_decay_steps (if training is extended) it stays at min_lr."""
    if step < tr["warmup_steps"]:
        return tr["learning_rate"] * (step + 1) / tr["warmup_steps"]
    progress = (step - tr["warmup_steps"]) / max(1, tr["lr_decay_steps"] - tr["warmup_steps"])
    progress = min(progress, 1.0)
    return tr["min_lr"] + 0.5 * (1 + math.cos(math.pi * progress)) * (tr["learning_rate"] - tr["min_lr"])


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

    # The model can only be trained on its own dataset with the exact same vocab
    if not dataset_exists(dataset_name):
        log(f"The dataset '{dataset_name}' this model was trained on no longer exists, so it can't be trained.")
        return
    tokenizer = model_store.load_vocab(name)
    if load_dataset_vocab(dataset_name).chars != tokenizer.chars:
        log(f"The dataset '{dataset_name}' was rebuilt with different characters, so this model can't continue on it.")
        return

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

    # Average the loss over eval_iters batches (one batch is too noisy to compare)
    @torch.no_grad()
    def estimate_loss(positions):
        model.eval()  # turn off dropout for evaluation
        total = 0.0
        for _ in range(tr["eval_iters"]):
            x, y = get_batch(data, positions, hp["block_size"], tr["batch_size"])
            with autocast():
                total += compute_loss(model(x.to(device)), y.to(device)).item()
        model.train()
        return total / tr["eval_iters"]

    def save():
        model_store.save_checkpoint(name, model, optimizer, scaler, steps_trained)
        progress["steps_trained"] = steps_trained
        model_store.save_info(info)

    log(f"\nTraining '{name}' on {device}{' (mixed precision)' if use_amp else ''}, "
          f"step {start_step:,} -> {tr['max_steps']:,}. Press Ctrl+C (or Stop in the GUI) to stop and save.\n")

    if start_step >= tr["max_steps"]:
        log(f"'{name}' has already been trained for its {tr['max_steps']:,} steps.")
        return

    steps_trained = start_step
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

            x, y = get_batch(data, train_positions, hp["block_size"], tr["batch_size"])
            x, y = x.to(device), y.to(device)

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
                train_loss = estimate_loss(train_positions)
                val_loss = estimate_loss(val_positions)
                progress["last_train_loss"], progress["last_val_loss"] = train_loss, val_loss

                message = f"step {steps_trained:,} | eval: train loss {train_loss:.4f} | val loss {val_loss:.4f}"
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

    except KeyboardInterrupt:
        log("\nStopped. Saving...")
        save()
        log(f"Saved '{name}' at step {steps_trained:,}. Use 'Continue training' to pick up from here.")
        return

    log(f"\nTraining finished. '{name}' trained for {steps_trained:,} steps, "
          f"best val loss {progress['best_val_loss']:.4f} at step {progress['best_step']:,}.")
