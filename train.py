import math

import torch
import torch.nn.functional

from models.transformer import Transformer
from utils.CharTokenizer import load_tokenizer
from utils.GetBatch import get_batch, split_positions
import config

# Load the data
data = torch.load("data/data.pt")

# Vocab size comes from the saved vocab (data/vocab.json) so it always matches the data
vocab_size = load_tokenizer().vocab_size()
if int(data.max()) >= vocab_size:
    raise ValueError("data/data.pt contains ids outside the vocab. Re-run TokenizeAndSplit.py.")

def compute_loss(logits, y):
    logits = logits.reshape(-1, vocab_size)
    targets = y.reshape(-1)
    return torch.nn.functional.cross_entropy(logits, targets)

# Learning rate schedule: linear warmup, then cosine decay from learning_rate down to min_lr
def get_lr(step):
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    return config.min_lr + 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))) * (config.learning_rate - config.min_lr)

# Mixed precision (only on Nvidia GPUs): bfloat16 if the GPU supports it, otherwise float16.
# float16 needs a GradScaler so small gradients don't round to zero.
device_type = config.device.split(":")[0]
use_amp = config.use_amp and device_type == "cuda"
amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler(device_type, enabled=use_amp and amp_dtype == torch.float16)

def autocast():
    return torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp)

# Average the loss over eval_iters batches (one batch is too noisy to compare runs)
@torch.no_grad()
def estimate_loss(positions):
    model.eval()  # turn off dropout for evaluation
    total = 0.0
    for _ in range(config.eval_iters):
        x, y = get_batch(data, positions, config.block_size, config.batch_size)
        x, y = x.to(config.device), y.to(config.device)
        with autocast():
            total += compute_loss(model(x), y).item()
    model.train()
    return total / config.eval_iters

option = input("Load an existing model?: ")

# Create the model
model = Transformer(
    vocab_size,
    config.d_model,
    config.n_heads,
    config.n_layers,
    config.block_size,
    config.dropout
)
model.to(config.device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

if option.lower() == "no" or option.lower() == "n":
    start_step = 0

else:
    name = input("Enter model name to load (exclude .pt): ")
    checkpoint = torch.load(f"{name}.pt", map_location=config.device)

    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    if 'scaler' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler'])

    start_step = checkpoint['step']

# Separate the data into training and evaluation
# The text is split into chunks so that no validation text ever appears in a training window
# (the split is seeded, so it is the same every time, including when resuming)
train_positions, val_positions = split_positions(len(data), config.block_size)

step = start_step
try:
    for step in range(start_step, config.max_steps):

        # Set the learning rate for this step
        lr = get_lr(step)
        for group in optimizer.param_groups:
            group['lr'] = lr

        x,y = get_batch(data, train_positions, config.block_size, config.batch_size)
        x = x.to(config.device)
        y = y.to(config.device)

        with autocast():
            logits = model(x)
            loss = compute_loss(logits, y)

        optimizer.zero_grad()
        scaler.scale(loss).backward()

        # Gradient clipping: stops one bad batch from making a huge update
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        if step % 50 == 0:
            print(f"step {step} | train loss {loss.item():.4f} | lr {lr:.2e}")

        if step % config.eval_interval == 0:
            train_loss = estimate_loss(train_positions)
            val_loss = estimate_loss(val_positions)
            print(f"step {step} | eval: train loss {train_loss:.4f} | val loss {val_loss:.4f}")

except KeyboardInterrupt:
    # Only save a checkpoint, model.pt is left untouched
    print("Interrupted. Saving the model...")
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
        'step': step,
    }, f"checkpoint_{step}.pt")
    print(f"Model Saved as checkpoint_{step}.pt")

else:
    # Only runs if training finished without being interrupted
    torch.save(model.state_dict(), "model.pt")
    print("Training finished. Model saved as model.pt")
