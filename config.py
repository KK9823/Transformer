# Model Hyperparameters
# (vocab_size is no longer set here, it is read from data/vocab.json, created by TokenizeAndSplit.py)
block_size = 128            # How many characters the model processes at one time
d_model = 512               # Each character is turned into a d_model dimensional vector
n_heads = 4                 # Number of heads (d_model must be divisible by n_heads)
n_layers = 4                # Amount of times the transformer block is run
dropout = 0.1               # random dropout

# Training
batch_size = 64             # batch size for training
learning_rate = 6e-4        # peak learning rate (how much gradients change the model in training)
min_lr = 6e-5               # learning rate at the end of training (it decays from learning_rate to this)
warmup_steps = 500          # learning rate ramps up from 0 to learning_rate over this many steps
grad_clip = 1.0             # gradients are scaled down if their total size is bigger than this
max_steps = 50_000          # How many steps in total the model will be trained
eval_interval = 200         # The model will be evaluated every eval_interval
eval_iters = 20             # How many batches are averaged for each evaluation
use_amp = True              # Mixed precision on Nvidia GPUs (faster, less memory). Ignored on cpu/mps

# Generation (main.py)
temperature = 0.8           # < 1 = more predictable output, > 1 = more random
top_k = None                # e.g. 20 to only sample from the 20 most likely chars, None to disable

# Use "cuda" for Nvidia gpu, "mps" for Apple Silicon, or "cpu" for CPU
device = "cuda"
