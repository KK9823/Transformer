import torch


class Windows:
    """All the places a training window can start, stored as ranges instead of one huge list
    (a list of every start position would need ~15 GB for a 1.9 GB dataset).
    A window starting at i uses data[i : i+block_size+1] (input + the next char as the target)."""

    def __init__(self, range_starts, range_counts):
        self.starts = range_starts                  # first valid window start of each range
        self.cum = torch.cumsum(range_counts, 0)    # running total of window starts
        self.total = int(self.cum[-1]) if len(self.cum) else 0

    def __len__(self):
        return self.total

    def sample(self, n):
        # Pick n windows uniformly: choose a random number below total, find which range it falls in
        r = torch.randint(0, self.total, (n,))
        k = torch.searchsorted(self.cum, r, right=True)
        before = torch.where(k > 0, self.cum[k - 1], torch.zeros_like(r))
        return self.starts[k] + (r - before)


# Generates a random batch from the data
# Returns: x - input batch (batch_size, block_size)
#          y - expected output batch (batch_size, block_size)
# (data is stored compactly as uint8/int16/int32, so it is converted to long here for the model)
def get_batch(data, windows, block_size, batch_size):
    ix = windows.sample(batch_size).tolist()
    x = torch.stack([data[i:i+block_size] for i in ix]).long()
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).long()
    return x, y


def split_positions(n, block_size, boundaries=None, chunk_size=10_000, val_frac=0.1, seed=1337):
    """Split the data into training and validation windows without overlap.

    The text is cut into chunks of about chunk_size chars and val_frac of the chunks go to validation.
    boundaries: positions where a story ends (just after its end-of-story token). Chunk edges are moved
    to the next story boundary, so every story is entirely in training or entirely in validation.
    (Long texts without boundaries, like a whole book, are still cut every chunk_size chars.)

    A window is only kept if every char in it belongs to the same set, so no validation text is ever
    seen during training. Windows may cross from one story into the next inside the same set.
    The fixed seed means the split is the same every run (including when resuming).
    Returns (train_windows, val_windows)."""
    # 1. Chunk edges: every chunk_size chars, moved forward to the next story boundary if there is one nearby
    targets = torch.arange(chunk_size, n, chunk_size)
    if boundaries is not None and len(boundaries) > 0:
        idx = torch.searchsorted(boundaries, targets)
        has_next = idx < len(boundaries)
        next_boundary = boundaries[idx.clamp(max=len(boundaries) - 1)]
        use_boundary = has_next & (next_boundary - targets < chunk_size) & (next_boundary < n)
        targets = torch.where(use_boundary, next_boundary, targets)
    edges = torch.cat([torch.tensor([0]), torch.unique(targets), torch.tensor([n])])

    # 2. Randomly pick which chunks are validation (seeded)
    n_chunks = len(edges) - 1
    generator = torch.Generator().manual_seed(seed)
    n_val = max(1, int(val_frac * n_chunks))
    is_val = torch.zeros(n_chunks, dtype=torch.bool)
    is_val[torch.randperm(n_chunks, generator=generator)[:n_val]] = True

    # 3. Merge neighbouring chunks of the same set into runs, a window must fit completely inside one run
    change = torch.nonzero(is_val[1:] != is_val[:-1]).flatten() + 1
    run_first = torch.cat([torch.tensor([0]), change])
    run_starts = edges[run_first]
    run_ends = edges[torch.cat([change, torch.tensor([n_chunks])])]
    run_is_val = is_val[run_first]
    counts = (run_ends - run_starts - block_size).clamp(min=0)  # window starts i with i + block_size < run end

    return (Windows(run_starts[~run_is_val], counts[~run_is_val]),
            Windows(run_starts[run_is_val], counts[run_is_val]))
