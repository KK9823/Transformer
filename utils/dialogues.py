# Turn conversation datasets into the story format chat mode uses (see utils/chat.py), so a model can be
# fine-tuned on them. Each conversation becomes a short story: an opening line, then one line per turn:
#
#   Lily and Mom were talking.
#   Mom asked, "Do you want to paint with me?"
#   Lily said, "Yes! Can I use the blue one?"
#   <|endoftext|>
#
# Supported inputs (put them in data/raw):
#   TinyDialogues  tinydialogue_*.txt, one conversation per line:  **Mom**: "Hi!" \n\n **Child**: "Hello!" <|endoftext|>
#                  https://huggingface.co/datasets/styfeng/TinyDialogues
#                  (the files for each child age, 2/5/10/15, are in individual_age_data.zip)
#   SODA           *.parquet with narrative, dialogue and speakers columns (needs: pip install pyarrow)
#                  https://huggingface.co/datasets/allenai/soda

import os
import random
import re
from collections import Counter

from utils.chat import Conversation
from utils.CharTokenizer import EOT
from utils import datasets
from utils.datasets import clean_punctuation

# TinyDialogues speakers are roles ("Child", "Babysitter", "Friend 1"). They get names instead, like the
# characters in a story. These roles are kept, because stories call them that too ("Mom said, ...").
KEEP_ROLES = {"mom", "dad", "mommy", "daddy", "grandma", "grandpa", "mother", "father"}
NAMES = ["Lily", "Tom", "Ben", "Sue", "Max", "Mia", "Tim", "Anna", "Sam", "Lucy", "Jack", "Emma", "Leo", "Zoe",
         "Jake", "Amy", "Bob", "Sara", "Joe", "Ellie", "Kate", "Finn", "Ruby", "Dan", "Molly", "Alex", "Rose",
         "Jim", "Ella", "Mark"]

# **Speaker**: text   (an optional stage direction may come before the colon: **Child** (whispering): ...)
TD_TURN = re.compile(r"\*\*([^*]+)\*\*\s*(?:\*?\([^)]*\)\*?\s*)?:\s*(.*)", re.S)
TD_TURN_SEP = re.compile(r"\s*(?:\\n\s*)+")      # turns are separated by a written \n\n (not real new lines)
STAGE_DIRECTIONS = re.compile(r"\*[^*]*\*|\([^)]*\)")  # *giggles*, (pointing at the dog)


def _one_line(text):
    """A cleaned line of text: plain punctuation, no " (it would end the quote early), no new lines."""
    return " ".join(clean_punctuation(text).replace('"', "'").split())


def is_dialogue_file(filename):
    if filename.endswith(".parquet"):
        return True
    if not filename.endswith(".txt"):
        return False
    with open(os.path.join(datasets.RAW_DIR, filename), "r", encoding="utf-8", errors="replace") as f:
        return f.read(200).lstrip("\ufeff \n").startswith("**")


def list_dialogue_files():
    if not os.path.isdir(datasets.RAW_DIR):
        return []
    return sorted(f for f in os.listdir(datasets.RAW_DIR) if is_dialogue_file(f))


def default_output_name(filename):
    stem = os.path.splitext(filename)[0]
    if filename.endswith(".parquet") and "soda" not in stem.lower():
        stem = "soda_" + stem  # SODA's files are just called train/valid/test
    return stem + "_chat"


# ---------- Reading each format: yields (opening line or None, [(speaker, text), ...]) or None if unusable ----------

def _tinydialogues(path):
    with open(path, "r", encoding="utf-8") as f:
        for number, line in enumerate(f):
            line = line.replace(EOT, "").strip()
            if not line:
                continue
            turns = []
            for part in TD_TURN_SEP.split(line):
                match = TD_TURN.fullmatch(part.strip())
                if not match:
                    continue  # narration like "(The child goes to the fridge.)" or "---"
                speaker = re.sub(r"\s*\(.*", "", match.group(1)).strip()
                if "&" in speaker:
                    continue  # two people talking at once ("Child & Dad")
                text = clean_punctuation(match.group(2))
                text = STAGE_DIRECTIONS.sub(" ", text)
                quoted = re.findall(r'"([^"]+)"', text)
                if quoted:  # **Child** "Look!" she said. "A dog!" -> only what is said
                    text = " ".join(quoted)
                text = _one_line(text)
                if speaker and text:
                    turns.append((speaker, text))
            yield None, _name_speakers(turns, random.Random(number))


def _name_speakers(turns, rng):
    """Replace roles like "Child" or "Friend 2" with names (the same name for the same role all the way through)."""
    roles = list(dict.fromkeys(s.lower() for s, _ in turns if s.lower() not in KEEP_ROLES))
    names = dict(zip(roles, rng.sample(NAMES, len(roles)))) if len(roles) <= len(NAMES) else {}
    if len(names) < len(roles):
        return []
    return [(names.get(s.lower(), s.title()), t) for s, t in turns]


def _soda(path):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ValueError("Reading SODA's .parquet files needs pyarrow: pip install pyarrow") from None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=10_000, columns=["narrative", "dialogue", "speakers"]):
        for row in batch.to_pylist():
            dialogue, speakers = row["dialogue"] or [], row["speakers"] or []
            if len(dialogue) != len(speakers):
                yield None, []  # broken row
                continue
            turns = [(_one_line(s), _one_line(t)) for s, t in zip(speakers, dialogue)]
            yield _one_line(row["narrative"] or ""), [(s, t) for s, t in turns if s and t]


def _opening(turns):
    speakers = list(dict.fromkeys(s for s, _ in turns))
    names = speakers[0] if len(speakers) == 1 else ", ".join(speakers[:-1]) + " and " + speakers[-1]
    return f"{names} were talking."


# ---------- Converting ----------

def convert(filename, output_name, tokenizer=None, progress=print):
    """Convert a conversation file from data/raw into data/processed/<output_name>.txt.
    tokenizer: if given (a model's vocab), conversations with characters it doesn't know are left out,
    so a dataset built from the file can be used to fine-tune that model.
    Returns a dict of counts. The file is written under a temporary name first, so a stopped
    conversion doesn't leave half a file behind."""
    path = os.path.join(datasets.RAW_DIR, filename)
    conversations = _soda(path) if filename.endswith(".parquet") else _tinydialogues(path)
    out_path = os.path.join(datasets.PROCESSED_DIR, output_name + ".txt")
    stats = {"kept": 0, "too_short": 0, "unknown_chars": 0, "characters": 0, "path": out_path}
    unknown = Counter()

    os.makedirs(datasets.PROCESSED_DIR, exist_ok=True)
    tmp = out_path + ".converting"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for n, (opening, turns) in enumerate(conversations, 1):
                if len(turns) < 2 or len({s for s, _ in turns}) < 2:
                    stats["too_short"] += 1
                    continue
                conversation = Conversation(None, None, opening or _opening(turns))
                conversation.turns = turns
                story = conversation.story()
                if tokenizer is not None:
                    missing = tokenizer.unknown_chars(story)
                    if missing:
                        stats["unknown_chars"] += 1
                        unknown.update(missing)
                        continue
                f.write(story + "\n" + EOT + "\n")
                stats["kept"] += 1
                stats["characters"] += len(story) + len(EOT) + 2
                if n % 20_000 == 0:
                    progress(f"  {n:,} conversations read, {stats['kept']:,} kept...", end="\r")
        if stats["kept"] == 0:
            reason = (f"they all use characters the model doesn't know (most often: "
                      f"{' '.join(ch for ch, _ in unknown.most_common(10))})" if unknown else
                      "none have at least 2 speakers and 2 turns")
            raise ValueError(f"No conversations could be used, {reason}. Nothing was written.")
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    progress("")
    stats["top_unknown"] = [ch for ch, _ in unknown.most_common(10)]
    return stats


def summary(stats):
    """The result of convert() as text."""
    text = (f"Wrote {stats['kept']:,} conversations ({stats['characters'] / 1e6:.1f}M characters) to "
            f"{stats['path']}.")
    if stats["too_short"]:
        text += f" Left out {stats['too_short']:,} with fewer than 2 speakers or turns."
    if stats["unknown_chars"]:
        text += (f" Left out {stats['unknown_chars']:,} with characters the model doesn't know "
                 f"(most often: {' '.join(stats['top_unknown'])}).")
    return text
