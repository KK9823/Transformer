# Default settings.
# Every model saves its own copy of its settings when it is created (saved_models/<name>/info.json),
# so changing this file only affects models you create afterwards.

# Model size presets, chosen when you create a model ("custom" lets you enter each value yourself)
PRESETS = {
    "small":  {"block_size": 128, "d_model": 128, "n_heads": 4, "n_layers": 4, "dropout": 0.1},
    "medium": {"block_size": 128, "d_model": 512, "n_heads": 4, "n_layers": 4, "dropout": 0.1},
    "large":  {"block_size": 256, "d_model": 512, "n_heads": 8, "n_layers": 8, "dropout": 0.1},
}
DEFAULT_PRESET = "medium"

# What each model hyperparameter means (shown when choosing "custom")
HYPERPARAMETER_HELP = {
    "block_size": "How many characters (or BPE tokens) the model processes at one time",
    "d_model":    "Each character is turned into a d_model dimensional vector",
    "n_heads":    "Number of attention heads (d_model must be divisible by n_heads)",
    "n_layers":   "Amount of times the transformer block is run",
    "dropout":    "Random dropout while training (0 to turn off)",
}

# Training defaults
TRAINING = {
    "batch_size": 64,           # batch size for training
    "learning_rate": 6e-4,      # peak learning rate (how much gradients change the model in training)
    "min_lr": 6e-5,             # learning rate at the end of training (it decays from learning_rate to this)
    "warmup_steps": 500,        # learning rate ramps up from 0 to learning_rate over this many steps
    "grad_clip": 1.0,           # gradients are scaled down if their total size is bigger than this
    "max_steps": 50_000,        # How many steps in total the model will be trained
    "eval_interval": 200,       # The model is evaluated (and saved) every eval_interval steps
    "eval_iters": 20,           # How many batches are averaged for each evaluation
}

# Fine-tuning: training an already trained model further on another dataset (e.g. conversations for chat mode).
# A lower learning rate than normal training, so the model adjusts instead of forgetting what it learned.
# It warms up, then slowly decays to learning_rate / 10 over the fine-tuning steps.
FINETUNE = {
    "learning_rate": 1e-4,
    "warmup_steps": 100,
    "max_steps": 3000,
}

# BPE tokenizer (tokens are pieces of words instead of single characters), picked when building a dataset
bpe_vocab_size = 4096           # how many tokens: 256 bytes + <|endoftext|> + the learned merges
bpe_sample_chars = 20_000_000   # how much of the text the merges are learned from (spread over all of it)

use_amp = True                  # Mixed precision on Nvidia GPUs (faster, less memory). Ignored on cpu/mps

# Generation
temperature = 0.8               # < 1 = more predictable output, > 1 = more random
top_k = None                    # e.g. 20 to only sample from the 20 most likely chars, None to disable
default_length = 300            # Default amount of characters to generate

# Chat mode (defaults, you can change them each time you start a chat)
chat_user_name = "Tom"          # your character
chat_bot_name = "Lily"          # the model's character
chat_opening = "{user} and {bot} were talking."  # the same opening as converted conversations (utils/dialogues.py)
chat_temperature = 0.5         # lower than for stories, so replies stay closer to what was said
chat_top_k = 20                # only pick from the 20 most likely chars (None to turn off)
chat_max_reply = 200            # Longest reply in characters

# "auto" picks an Nvidia GPU ("cuda"), then Apple Silicon ("mps"), then "cpu".
# You can also set one of those directly.
device = "auto"
