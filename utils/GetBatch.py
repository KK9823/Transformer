import torch

# Takes the data source and then generates a random batch from the source
# Returns: x - input batch (batch_size, block_size)
#          y - expected output batch (batch_size, block_size)
# (data is stored compactly as uint8/int16, so it is converted to long here for the model)
def get_batch(data, positions, block_size, batch_size):
    ix = positions[torch.randint(0, len(positions), (batch_size,))]
    x = torch.stack([data[i:i+block_size] for i in ix]).long()
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).long()
    return x, y


# Split the possible start positions into training and validation without overlap.
# The text is cut into chunks of chunk_size chars and val_frac of the chunks go to validation.
# A window (data[i : i+block_size+1]) is only kept if every char in it belongs to the same set,
# so no validation text is ever seen during training.
# The fixed seed means the split is the same every run (including when resuming a checkpoint).
def split_positions(n, block_size, chunk_size=10_000, val_frac=0.1, seed=1337):
    generator = torch.Generator().manual_seed(seed)

    n_chunks = (n + chunk_size - 1) // chunk_size
    n_val = max(1, int(val_frac * n_chunks))
    is_val_chunk = torch.zeros(n_chunks, dtype=torch.bool)
    is_val_chunk[torch.randperm(n_chunks, generator=generator)[:n_val]] = True

    starts = torch.arange(0, n - block_size - 1)
    start_is_val = is_val_chunk[starts // chunk_size]
    end_is_val = is_val_chunk[(starts + block_size) // chunk_size]

    # Drop windows that cross between a training chunk and a validation chunk
    same_set = start_is_val == end_is_val
    train_positions = starts[same_set & ~start_is_val]
    val_positions = starts[same_set & start_is_val]
    return train_positions, val_positions
