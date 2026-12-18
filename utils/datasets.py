# Everything to do with training data:
#   data/raw/          ebooks downloaded from Project Gutenberg
#   data/processed/    cleaned text files (only the text that should be trained on)
#   data/datasets/     named datasets built from processed files, each in its own folder:
#       text.txt       all chosen files combined
#       data.pt        the text as token ids
#       vocab.json     the chars in the text (char -> id mapping)
#       info.json      which files it was built from, size, etc.

import json
import os
import re
import shutil
from datetime import datetime

import torch

from utils.CharTokenizer import CharTokenizer

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
DATASETS_DIR = "data/datasets"


def is_valid_name(name):
    # Names become folder names, so keep them simple
    return bool(re.fullmatch(r"[A-Za-z0-9_\-]{1,50}", name))


def _list_txt(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.endswith(".txt"))


def list_raw_files():
    return _list_txt(RAW_DIR)


def list_processed_files():
    return _list_txt(PROCESSED_DIR)


def clean_gutenberg_file(filename):
    """Keep only the text between the Project Gutenberg '*** START' and '*** END' lines.
    Writes data/processed/<name>_processed.txt and returns its path.
    Note: most books still have a table of contents etc. after the start (or before the end),
    you will have to remove those lines manually."""
    path = os.path.join(RAW_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    start = next((i for i, line in enumerate(lines) if line.startswith("*** START")), None)
    end = next((i for i, line in enumerate(lines) if line.startswith("*** END")), None)
    if start is None or end is None or end <= start:
        raise ValueError(f"Could not find the '*** START' and '*** END' marker lines in {path}. "
                         "Is it a Project Gutenberg file? Otherwise clean it manually and put it in data/processed.")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, f"{filename[:-4]}_processed.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[start + 1:end]))
    return out_path


def dataset_dir(name):
    return os.path.join(DATASETS_DIR, name)


def dataset_exists(name):
    return os.path.exists(os.path.join(dataset_dir(name), "info.json"))


def build_dataset(name, files):
    """Combine the chosen processed files into a new dataset and tokenize it."""
    texts = []
    for filename in files:
        with open(os.path.join(PROCESSED_DIR, filename), "r", encoding="utf-8") as f:
            texts.append(f.read())
    text = "\n\n".join(texts) + "\n\n"

    tokenizer = CharTokenizer(text)
    # Store the ids in the smallest type that fits (uint8 holds up to 256 different chars)
    # get_batch converts them back to long for the model
    dtype = torch.uint8 if tokenizer.vocab_size() <= 256 else torch.int16
    data = torch.tensor(tokenizer.encode(text), dtype=dtype)

    folder = dataset_dir(name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "text.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    torch.save(data, os.path.join(folder, "data.pt"))
    tokenizer.save(os.path.join(folder, "vocab.json"))

    info = {
        "name": name,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "files": list(files),
        "characters": len(text),
        "vocab_size": tokenizer.vocab_size(),
    }
    with open(os.path.join(folder, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def load_dataset_info(name):
    with open(os.path.join(dataset_dir(name), "info.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def list_datasets():
    if not os.path.isdir(DATASETS_DIR):
        return []
    return [load_dataset_info(n) for n in sorted(os.listdir(DATASETS_DIR)) if dataset_exists(n)]


def load_dataset_data(name):
    return torch.load(os.path.join(dataset_dir(name), "data.pt"))


def load_dataset_vocab(name):
    return CharTokenizer.load(os.path.join(dataset_dir(name), "vocab.json"))


def delete_dataset(name):
    shutil.rmtree(dataset_dir(name))
