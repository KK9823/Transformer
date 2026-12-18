import json
import os

VOCAB_PATH = "data/vocab.json"
TEXT_PATH = "data/combined.txt"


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

    def save(self, path=VOCAB_PATH):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chars, f, ensure_ascii=False)

    @classmethod
    def load(cls, path=VOCAB_PATH):
        with open(path, "r", encoding="utf-8") as f:
            return cls(chars=json.load(f))


def load_tokenizer():
    # Use the saved vocab so the char -> id mapping always matches what the model was trained on.
    # Fall back to rebuilding from combined.txt (and saving it) if vocab.json doesn't exist yet.
    if os.path.exists(VOCAB_PATH):
        return CharTokenizer.load(VOCAB_PATH)

    print(f"{VOCAB_PATH} not found, building vocab from {TEXT_PATH}")
    with open(TEXT_PATH, "r", encoding="utf-8") as f:
        tokenizer = CharTokenizer(f.read())
    tokenizer.save(VOCAB_PATH)
    return tokenizer
