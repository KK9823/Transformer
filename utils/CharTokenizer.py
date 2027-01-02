import json

import torch

# "<|endoftext|>" marks the end of a story (used by TinyStories, and added between files when building a dataset).
# It is stored as ONE special token, represented internally by a private-use character that never appears in text.
EOT = "<|endoftext|>"
EOT_CHAR = "\U000F0000"


def prepare_text(text):
    """Turn every <|endoftext|> into the single end-of-story character."""
    return text.replace(EOT_CHAR, "").replace(EOT, EOT_CHAR)


def codepoints(text):
    """The unicode number of every char in text, as a tensor (much faster than a Python loop on big text)."""
    return torch.frombuffer(bytearray(text.encode("utf-32-le")), dtype=torch.int32)


class CharTokenizer:
    kind = "char"

    def __init__(self, text=None, chars=None):
        # Either build the vocab from raw text, or use a saved list of chars
        if chars is None:
            chars = sorted(list(set(prepare_text(text))))
        self.chars = list(chars)

        # Map the individual characters into integers
        # (Also make another dict that goes the other way around)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

        # id of the end-of-story token (None if the vocab doesn't have one)
        self.eot_id = self.stoi.get(EOT_CHAR)

        # Lookup table from unicode number -> id, used by encode_tensor
        self._lookup = None

    def encode(self, s):
        return [self.stoi[ch] for ch in prepare_text(s)]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids).replace(EOT_CHAR, EOT)

    def unknown_chars(self, s):
        """Chars in s that the tokenizer doesn't know."""
        return sorted(set(ch for ch in prepare_text(s) if ch not in self.stoi))

    def encode_tensor(self, text, dtype):
        """Fast encode for big texts (text must already be passed through prepare_text)."""
        if self._lookup is None:
            cps = [ord(ch) for ch in self.chars]
            self._lookup = torch.zeros(max(cps) + 1, dtype=torch.int64)
            self._lookup[torch.tensor(cps)] = torch.arange(len(cps))
        return self._lookup[codepoints(text).long()].to(dtype)

    def vocab_size(self):
        return len(self.stoi)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chars, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(chars=json.load(f))
