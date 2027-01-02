# Everything to do with training data:
#   data/raw/          ebooks downloaded from Project Gutenberg
#   data/processed/    cleaned text files (only the text that should be trained on)
#   data/datasets/     named datasets built from processed files, each in its own folder:
#       data.bin       the text as token ids (raw bytes, read with memory mapping so big datasets don't fill RAM)
#       boundaries.pt  positions where each story/file ends (just after its end-of-story token)
#       vocab.json     the tokenizer: the chars in the text (char -> id), or the learned merges for BPE
#       info.json      which files it was built from, size, etc.
# Files are joined with an end-of-story token (<|endoftext|>) between them.

import ctypes
import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime

import torch

import config
from utils.BPETokenizer import BPETokenizer, count_words
from utils.CharTokenizer import CharTokenizer, EOT_CHAR, prepare_text, codepoints
from utils.tokenizers import KINDS, load_tokenizer

PIECE_SIZE = 16 * 2**20  # big files are read about 16 MB at a time


# ---------- Punctuation cleanup ----------
# Text often mixes "fancy" punctuation (curly quotes, long dashes) with the plain keyboard versions.
# The model would have to learn both, so everything is turned into the plain ASCII version.
# Letters with accents (é, ñ, ...) are kept.

PUNCTUATION = {
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',   # “ ” „ « »
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u00b4": "'", "\u2032": "'",   # ‘ ’ ‚ ´ ′
    "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2012": "-", "\u2212": "-",   # – — ― ‒ −
    "\u2026": "...",                                                               # …
    "\u00a0": " ", "\u2009": " ", "\u200a": " ", "\u2002": " ", "\u2003": " ",   # unusual spaces
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00ad": "",        # invisible characters
    "\u200e": "", "\u202a": "", "\ufe0f": "",
    "\u2010": "-", "\u2011": "-", "\u2005": " ", "\u3000": " ",                    # more hyphens and spaces
    "\u2028": "\n", "\u2029": "\n",                                               # line/paragraph separators
    "\ufb01": "fi", "\ufb02": "fl", "\uff0c": ",",                                # ligatures, full-width comma
    # Windows-1252 quotes/dashes that were read as the wrong encoding (Latin-1)
    "\u0091": "'", "\u0092": "'", "\u0093": '"', "\u0094": '"', "\u0096": "-", "\u0097": "-", "\u0085": "...",
}
# "Mojibake": punctuation that was saved as UTF-8 but read back with the wrong encoding (Windows-1252),
# e.g. ’ turns into â€™. Built from the punctuation above, plus the case where the last byte got lost.
MOJIBAKE = {}
for _ch in [c for c in PUNCTUATION if len(c.encode("utf-8")) > 1]:
    try:
        MOJIBAKE[_ch.encode("utf-8").decode("cp1252")] = _ch
    except UnicodeDecodeError:
        pass  # this char can't turn into mojibake this way
MOJIBAKE["\u00e2\u20ac\u009d"] = "\u201d"  # ” (its last byte isn't a Windows-1252 character)
MOJIBAKE["\u00e2\u20ac"] = "\u201d"         # a mojibake ” that lost its last byte


def clean_punctuation(text):
    if text.isascii():  # instant check, nothing to clean in plain ASCII text
        return text
    # Longest patterns first, so â€™ is fixed before the shorter â€
    for bad in sorted(MOJIBAKE, key=len, reverse=True):
        if bad in text:
            text = text.replace(bad, MOJIBAKE[bad])
    for bad, good in PUNCTUATION.items():
        if bad in text:
            text = text.replace(bad, good)
    return text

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


def _text_pieces(files, clean):
    """Yield the combined text of all files piece by piece (prepared, so <|endoftext|> is one char).
    An end-of-story token is added after each file unless it already ends with one.
    clean: also run clean_punctuation on the text."""
    for filename in files:
        last = ""
        with open(os.path.join(PROCESSED_DIR, filename), "r", encoding="utf-8") as f:
            while True:
                lines = f.readlines(PIECE_SIZE)  # whole lines only, so <|endoftext|> is never cut in half
                if not lines:
                    break
                if clean:
                    # Line by line: most lines are plain ASCII and are skipped instantly
                    lines = [clean_punctuation(line) for line in lines]
                last = prepare_text("".join(lines))
                yield last
        if not last:
            continue
        newline = "" if last.endswith("\n") else "\n"
        ending = newline if last.rstrip().endswith(EOT_CHAR) else newline + EOT_CHAR + "\n"
        if ending:  # an empty piece would break the scan (a file that already ends with <|endoftext|> and a new line)
            yield ending


def build_dataset(name, files, clean=True, progress=print, tokenizer="char", vocab_size=None):
    """Combine the chosen processed files into a new dataset (see _build_dataset).
    tokenizer: "char" (one token per character) or "bpe" (pieces of words, vocab_size tokens,
    config.bpe_vocab_size by default).
    If the build is stopped or fails, its half-written temporary folder is removed."""
    if tokenizer not in KINDS:
        raise ValueError(f"Unknown tokenizer '{tokenizer}', use one of: {', '.join(KINDS)}")
    if tokenizer == "bpe":
        vocab_size = config.bpe_vocab_size if vocab_size is None else int(vocab_size)
        if not 257 <= vocab_size <= 65_536:
            raise ValueError("The BPE vocab size must be from 257 to 65,536.")
    try:
        return _build_dataset(name, files, clean, progress, tokenizer, vocab_size)
    except BaseException:
        shutil.rmtree(dataset_dir(name) + ".building", ignore_errors=True)
        raise


def _build_dataset(name, files, clean, progress, kind, vocab_size):
    """Combine the chosen processed files into a new dataset and tokenize it.
    Works in pieces, so even multi-GB files don't need to fit in memory.
    clean: turn fancy punctuation into plain ASCII (see clean_punctuation). The files themselves aren't changed."""
    # Pass 1: the total length, and either every char used (char) or word counts to learn merges from (bpe).
    # BPE learns from about config.bpe_sample_chars of the text: the start of every piece, so the
    # sample is spread over all the files
    seen = set()
    word_counts = Counter()
    total_bytes = sum(os.path.getsize(os.path.join(PROCESSED_DIR, f)) for f in files)
    sample_frac = min(1.0, config.bpe_sample_chars / max(1, total_bytes))
    length = 0
    for piece in _text_pieces(files, clean):
        if kind == "bpe":
            sample = piece if sample_frac == 1 else piece[:int(len(piece) * sample_frac)]
            if len(sample) < len(piece) and "\n" in sample:
                sample = sample[:sample.rindex("\n") + 1]  # don't cut a word in half
            count_words(sample, word_counts)
        else:
            seen.update(torch.unique(codepoints(piece)).tolist())
        length += len(piece)
        progress(f"  scanning... {length / 1e6:,.0f}M chars", end="\r")
    progress("")
    if kind == "bpe":
        tokenizer = BPETokenizer.train(word_counts, vocab_size, progress)
    else:
        tokenizer = CharTokenizer(chars=sorted(chr(c) for c in seen))

    # Store the ids in the smallest type that fits (uint8 holds up to 256 different tokens)
    # get_batch converts them back to long for the model
    dtype = DTYPES[_dtype_name(tokenizer.vocab_size())]

    # Build in a temporary folder that is only renamed at the end,
    # so a build that is stopped halfway doesn't leave a broken dataset behind
    folder = dataset_dir(name) + ".building"
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)

    # Pass 2: encode and write the ids straight to data.bin, and note where each story ends
    boundaries = []
    offset = 0  # tokens written so far
    done = 0    # chars encoded so far
    with open(os.path.join(folder, "data.bin"), "wb") as f:
        for piece in _text_pieces(files, clean):
            ids = tokenizer.encode_tensor(piece, dtype)
            f.write(ctypes.string_at(ids.data_ptr(), ids.numel() * ids.element_size()))
            if tokenizer.eot_id is not None:
                boundaries.append(torch.nonzero(ids == tokenizer.eot_id).flatten() + offset + 1)
            offset += len(ids)
            done += len(piece)
            progress(f"  encoding... {done / length:.0%}", end="\r")
    progress("")

    boundaries = torch.cat(boundaries) if boundaries else torch.zeros(0, dtype=torch.int64)
    torch.save(boundaries, os.path.join(folder, "boundaries.pt"))
    tokenizer.save(os.path.join(folder, "vocab.json"))

    info = {
        "name": name,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "files": list(files),
        "characters": length,
        "tokenizer": kind,
        "tokens": offset,  # the same as characters for a char dataset
        "stories": len(boundaries),
        "vocab_size": tokenizer.vocab_size(),
        "punctuation_cleaned": clean,
        "dtype": _dtype_name(tokenizer.vocab_size()),
    }
    with open(os.path.join(folder, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    if os.path.isdir(dataset_dir(name)) and not dataset_exists(name):
        shutil.rmtree(dataset_dir(name))  # leftovers of a broken dataset (no info.json) with this name
    os.rename(folder, dataset_dir(name))
    return info


DTYPES = {"uint8": torch.uint8, "int16": torch.int16, "int32": torch.int32}


def _dtype_name(vocab_size):
    return "uint8" if vocab_size <= 256 else "int16" if vocab_size <= 32_768 else "int32"


def token_count(info):
    """How many tokens a dataset has (datasets from before BPE only saved the number of characters)."""
    return info.get("tokens", info["characters"])


def load_dataset_info(name):
    with open(os.path.join(dataset_dir(name), "info.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def list_datasets():
    if not os.path.isdir(DATASETS_DIR):
        return []
    return [load_dataset_info(n) for n in sorted(os.listdir(DATASETS_DIR))
            if dataset_exists(n) and not n.endswith(".building")]


def load_dataset_data(name):
    """The token ids as a tensor. It is memory mapped: read from disk as needed instead of loaded into RAM."""
    folder = dataset_dir(name)
    info = load_dataset_info(name)
    if os.path.exists(os.path.join(folder, "data.bin")):
        return torch.from_file(os.path.join(folder, "data.bin"), shared=False, size=token_count(info),
                               dtype=DTYPES[info["dtype"]])
    # Datasets built before data.bin was used
    return torch.load(os.path.join(folder, "data.pt"), mmap=True)


def load_dataset_boundaries(name):
    """Positions where stories end, or None for older datasets without them."""
    path = os.path.join(dataset_dir(name), "boundaries.pt")
    return torch.load(path) if os.path.exists(path) else None


def load_dataset_vocab(name):
    return load_tokenizer(os.path.join(dataset_dir(name), "vocab.json"))


def delete_dataset(name):
    shutil.rmtree(dataset_dir(name))
