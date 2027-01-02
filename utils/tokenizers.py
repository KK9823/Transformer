# The two kinds of tokenizer, and loading whichever one a vocab.json holds.
#   char  one token per character (utils/CharTokenizer.py). vocab.json is a list of the chars
#   bpe   tokens are pieces of words (utils/BPETokenizer.py). vocab.json is {"type": "bpe", "merges": ...}
# Datasets and models built before BPE existed have no "tokenizer" in their info.json: they are char.

import json

from utils.BPETokenizer import BPETokenizer
from utils.CharTokenizer import CharTokenizer

KINDS = {"char": "characters", "bpe": "BPE (word pieces)"}


def kind_of(info):
    """The tokenizer a dataset's or model's info.json says it uses."""
    return info.get("tokenizer", "char")


def load_tokenizer(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and data.get("type") == "bpe":
        return BPETokenizer.from_json(data)
    return CharTokenizer(chars=data)
