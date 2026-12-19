import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import Embeddings
from .transformer_block import TransformerBlock


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, block_size, dropout=0.0):
        super().__init__()

        # Combined token + positional embeddings
        self.emb = Embeddings(vocab_size, d_model, block_size, dropout)

        # Stack of transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])

        # Final layer norm
        self.ln_f = nn.LayerNorm(d_model)

        # Output projection to vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Weight tying: the output layer reuses the token embedding matrix
        # (the vector that represents a char going in is also used to score it coming out)
        self.lm_head.weight = self.emb.token_embedding.weight

        # Small random starting weights (GPT-2 style) so the initial predictions are close to uniform
        self.apply(self._init_weights)

        # Store config (in case its needed later?)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.block_size = block_size

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """
        idx: (batch, block) — integer token IDs
        returns: logits of shape (batch, block, vocab_size)
        """

        # 1. Embeddings (token + positional)
        # x: (batch, block, d_model)
        x = self.emb(idx)

        # 2. Transformer blocks
        for block in self.blocks:
            x = block(x)

        # 3. Final layer norm
        x = self.ln_f(x)

        # 4. Output logits
        logits = self.lm_head(x)  # (batch, block, vocab_size)

        return logits

    @torch.no_grad()  # no gradients needed when generating, saves memory and time
    def generate(self, idx, length, temperature=1.0, top_k=None, stop_token=None):
        """
        idx: (batch, prompt length) — the prompt as token IDs
        Appends up to `length` sampled tokens and returns the whole sequence.
        temperature < 1 makes the output more predictable, > 1 more random.
        top_k: if set, only sample from the k most likely next chars.
        stop_token: a token id (or list of ids). If set, stop early once one of them is generated
                    (e.g. the end-of-story token).
        """
        if stop_token is not None:
            stop_token = torch.tensor(stop_token if isinstance(stop_token, (list, tuple)) else [stop_token],
                                      device=idx.device)
        for _ in range(length):
            # If sequence is longer than block_size, crop it
            idx_cond = idx[:, -self.block_size:]

            # Logits for the last position, scaled by temperature
            logits = self(idx_cond)[:, -1, :] / temperature  # (batch, vocab_size)

            # Remove everything outside the top k choices
            if top_k is not None:
                kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth_best, float('-inf'))

            # Convert to probabilities and sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            idx = torch.cat([idx, next_token], dim=1)

            if stop_token is not None and torch.isin(next_token, stop_token).all():
                break

        return idx
