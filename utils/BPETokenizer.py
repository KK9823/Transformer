# BPE (byte pair encoding) tokenizer: tokens are pieces of words instead of single characters.
#
# It starts with the 256 possible bytes (so any text can be written, no character is ever unknown)
# and learns "merges" from the training text: the pair of tokens that appears most often next to each
# other becomes a new token, again and again until the vocab is full. Common words end up as one token
# (" the", " Lily", " said"), rare words are written with several pieces (" pup" + "py").
#
# Ids:  0-255  the bytes of the text (UTF-8)
#       256    the end-of-story token <|endoftext|>
#       257+   one per merge, in the order they were learned

import heapq
import json
import re
from array import array
from collections import Counter, defaultdict

import torch

from utils.CharTokenizer import EOT, EOT_CHAR, prepare_text

EOT_ID = 256
FIRST_MERGE_ID = 257

# Before merging, text is split into words (with the space in front of them), numbers, runs of
# punctuation and spaces. Merges never cross these pieces, so " the" can become one token but "e." can't.
# (The same idea as GPT-2. Every character matches one of the parts, so no text is lost.)
SPLIT = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


def _merge(ids, pair, new_id):
    """ids with every (pair[0], pair[1]) next to each other replaced by new_id."""
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def count_words(text, counts):
    """Add the words of (prepared) text to counts, a Counter. Used to learn the merges."""
    for part in text.split(EOT_CHAR):
        counts.update(SPLIT.findall(part))


class BPETokenizer:
    kind = "bpe"

    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        # (a, b) -> the id of the merged token. Lower ids were learned earlier and are merged first
        self.ranks = {pair: FIRST_MERGE_ID + i for i, pair in enumerate(self.merges)}
        self.eot_id = EOT_ID

        # The bytes every token stands for, used to decode
        self.token_bytes = [bytes([i]) for i in range(256)] + [EOT.encode("utf-8")]
        for a, b in self.merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])

        self._cache = {}  # word -> ids, most words come up again and again

    # ---------- Learning the merges ----------

    @classmethod
    def train(cls, word_counts, vocab_size, progress=print):
        """Learn merges from word_counts (a Counter of words, see count_words) until there are vocab_size tokens.
        Instead of counting every pair again after each merge, only the words that contain the merged
        pair are updated, so it is fast enough in Python."""
        n_merges = max(0, vocab_size - FIRST_MERGE_ID)
        words = [list(w.encode("utf-8")) for w in word_counts]
        counts = list(word_counts.values())

        pair_counts = defaultdict(int)  # (a, b) -> how often it appears in the text
        where = defaultdict(set)        # (a, b) -> which words contain it
        for i, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += counts[i]
                where[pair].add(i)

        # The most common pair is found with a heap. When a count changes, the new count is pushed
        # and the old entry is skipped when it comes up (it no longer matches pair_counts)
        heap = [(-c, pair) for pair, c in pair_counts.items()]
        heapq.heapify(heap)

        merges = []
        while len(merges) < n_merges and heap:
            count, pair = heapq.heappop(heap)
            if -count != pair_counts.get(pair, 0) or count == 0:
                continue  # an old entry
            new_id = FIRST_MERGE_ID + len(merges)
            merges.append(pair)

            changed = set()
            for i in where.pop(pair):
                old = words[i]
                new = _merge(old, pair, new_id)
                old_pairs, new_pairs = list(zip(old, old[1:])), list(zip(new, new[1:]))
                for p in old_pairs:
                    pair_counts[p] -= counts[i]
                for p in new_pairs:
                    pair_counts[p] += counts[i]
                for p in set(old_pairs) - set(new_pairs):
                    if p != pair:
                        where[p].discard(i)
                for p in new_pairs:
                    where[p].add(i)
                changed.update(old_pairs)
                changed.update(new_pairs)
                words[i] = new
            pair_counts.pop(pair, None)
            for p in changed:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                elif p in pair_counts:
                    del pair_counts[p]

            if len(merges) % 200 == 0:
                progress(f"  learning merges... {len(merges):,} / {n_merges:,}", end="\r")
        progress("")
        return cls(merges)

    # ---------- Encoding and decoding ----------

    def _encode_word(self, word):
        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            # Of the pairs in the word, merge the one that was learned first
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, self.ranks[pair])
        return ids

    def _encode_prepared(self, text, out):
        """Append the ids of text (already passed through prepare_text) to out."""
        cache = self._cache
        if len(cache) > 500_000:  # texts with lots of different words (numbers, names) shouldn't fill the memory
            cache.clear()
        for n, part in enumerate(text.split(EOT_CHAR)):
            if n:
                out.append(EOT_ID)
            for word in SPLIT.findall(part):
                ids = cache.get(word)
                if ids is None:
                    ids = cache[word] = self._encode_word(word)
                out.extend(ids)
        return out

    def encode(self, s):
        return self._encode_prepared(prepare_text(s), [])

    def encode_tensor(self, text, dtype):
        """Encode big texts (text must already be passed through prepare_text)."""
        ids = self._encode_prepared(text, array("i"))
        return torch.frombuffer(ids, dtype=torch.int32).to(dtype) if ids else torch.zeros(0, dtype=dtype)

    def decode(self, ids):
        # A token can be half of a character (e.g. the first byte of an emoji), shown as � until the rest follows
        return b"".join(self.token_bytes[i] for i in ids).decode("utf-8", errors="replace")

    def unknown_chars(self, s):
        """Any text can be written with bytes, so no character is unknown."""
        return []

    def vocab_size(self):
        return len(self.token_bytes)

    # ---------- Saving ----------

    def save(self, path):
        data = {
            "type": "bpe",
            "merges": [list(m) for m in self.merges],
            # Only for reading: what each learned token is (not used when loading)
            "tokens": [self.decode([i]) for i in range(FIRST_MERGE_ID, self.vocab_size())],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def from_json(cls, data):
        return cls(data["merges"])


def learn_from_text(text, vocab_size, progress=print):
    """A tokenizer learned from one (prepared) text. Handy for small texts and tests."""
    counts = Counter()
    count_words(text, counts)
    return BPETokenizer.train(counts, vocab_size, progress)
