import json


class CharTokenizer:
    def __init__(self, text=None, chars=None):
        # Either build the vocab from raw text, or use a saved list of chars
        if chars is None:
            chars = sorted(list(set(text)))
        self.chars = list(chars)

        # Map the individual characters into integers
        # (Also make another dict that goes the other way around)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    def encode(self, s):
        return [self.stoi[ch] for ch in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def vocab_size(self):
        return len(self.stoi)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chars, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(chars=json.load(f))
