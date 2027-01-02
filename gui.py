# The graphical interface: run "python gui.py" and it opens in your browser.
# It can do everything the terminal menu (main.py) can, and both use the same saved models and datasets.
# Training runs in the background, so you can generate text or chat while a model trains.

import codecs
import os
import shutil
import threading
import traceback
from collections import deque

import gradio as gr
import pandas as pd
import torch

import config
from utils import datasets, dialogues, model_store
from utils.chat import Conversation, clean_message, generate_reply
from utils.tokenizers import KINDS, kind_of
from utils.training import finetune_problem, start_finetune, steps_per_pass, train

DEVICE = model_store.get_device()

# Custom size settings: ints are shown without decimals, floats with them
HP_FIELDS = list(config.PRESETS[config.DEFAULT_PRESET].items())
TRAINING_FIELDS = [(k, v) for k, v in config.TRAINING.items() if k != "max_steps"]


# ---------- Helpers ----------

def dropdown(choices, current=None):
    """Update a dropdown's choices, keeping the current pick if it still exists."""
    values = [c[1] if isinstance(c, tuple) else c for c in choices]
    value = current if current in values else (values[0] if values else None)
    return gr.update(choices=choices, value=value)


def initial(choices):
    """Starting choices and value for a dropdown (the lists are refreshed when the page opens or a tab is picked)."""
    values = [c[1] if isinstance(c, tuple) else c for c in choices]
    return {"choices": choices, "value": values[0] if values else None}


def trained_models():
    return [m for m in model_store.list_models() if model_store.has_weights(m["name"])]


def chat_choices():
    return [m["name"] for m in trained_models()]


def model_names():
    return [m["name"] for m in model_store.list_models()]


def dataset_names():
    return [d["name"] for d in datasets.list_datasets()]


def model_summary(name):
    if not name or not model_store.model_exists(name):
        return ""
    info = model_store.load_info(name)
    pr = info["progress"]
    return (f"{model_store.format_params(info['parameters'])} params, {pr['steps_trained']:,} steps on "
            f"`{info['dataset']['name']}`, best val loss {model_store.format_loss(info, pr['best_val_loss'])}. "
            f"Remembers the last {model_store.context_text(info)}.")


# Loaded models are kept in memory so each generation doesn't reload them from disk.
# If training saves a new best.pt, the model is reloaded the next time it is used.
_loaded = {}
_loaded_lock = threading.Lock()


def load_model(name):
    """Returns (model, tokenizer, which file was used)."""
    if not name:
        raise gr.Error("Pick a model first.")
    if not model_store.model_exists(name) or not model_store.has_weights(name):
        raise gr.Error(f"'{name}' has no trained weights. Train it first.")
    weights = model_store.path(name, "best.pt")
    if not os.path.exists(weights):
        weights = model_store.path(name, "latest.pt")
    key = (weights, os.path.getmtime(weights))
    with _loaded_lock:
        if name in _loaded and _loaded[name][0] == key:
            return _loaded[name][1]
        loaded = model_store.load_for_generation(name, DEVICE)
        _loaded[name] = (key, loaded)
        while len(_loaded) > 3:  # don't keep too many models in memory
            _loaded.pop(next(iter(_loaded)))
        return loaded


def forget_model(name):
    with _loaded_lock:
        _loaded.pop(name, None)


def check_known(text, tokenizer, what):
    """Clean text for the chat story and make sure the model knows every char in it."""
    text = clean_message(text or "")
    if not text:
        raise gr.Error(f"{what} can't be empty.")
    unknown = tokenizer.unknown_chars(text)
    if unknown:
        raise gr.Error(f"{what}: the model doesn't know these characters: {' '.join(unknown)}")
    return text


# ---------- Training in the background ----------

class TrainingRun:
    """One training run at a time, in a background thread. The Train tab polls it every second."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.stop_event = threading.Event()
        self.name = None
        self.lines = deque(maxlen=500)
        self.evals = []  # (step, train loss, val loss)
        self.step = 0
        self.max_steps = 0
        self.log_version = 0   # bumped on every change, so the page only redraws what changed
        self.eval_version = 0

    def is_running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, name):
        if self.is_running():
            raise gr.Error(f"'{self.name}' is already training. Stop it first.")
        info = model_store.load_info(name)
        with self.lock:
            self.name = name
            self.lines.clear()
            self.evals = [tuple(h) for h in info.get("history", [])]  # earlier runs of this model
            self.step = info["progress"]["steps_trained"]
            self.max_steps = info["training"]["max_steps"]
            self.stop_event.clear()
            self.log_version += 1
            self.eval_version += 1
        self.thread = threading.Thread(target=self._run, args=(name,), daemon=True)
        self.thread.start()

    def _run(self, name):
        try:
            train(name, log=self.log, should_stop=self.stop_event.is_set,
                  on_step=self._on_step, on_eval=self._on_eval)
        except Exception as e:
            traceback.print_exc()
            self.log(f"\nTraining crashed: {type(e).__name__}: {e}")
        finally:
            with self.lock:
                self.log_version += 1

    def log(self, message=""):
        with self.lock:
            self.lines.extend(str(message).split("\n"))
            self.log_version += 1

    def _on_step(self, steps, max_steps):
        self.step, self.max_steps = steps, max_steps

    def _on_eval(self, steps, train_loss, val_loss):
        with self.lock:
            self.evals.append((steps, train_loss, val_loss))
            self.eval_version += 1

    def stop(self):
        if self.is_running():
            self.stop_event.set()

    def shutdown(self):
        """Called when the GUI closes: save and stop a running training."""
        if self.is_running():
            print(f"Stopping training of '{self.name}' and saving...")
            self.stop_event.set()
            self.thread.join()

    def status(self):
        if self.name is None:
            return "No model is training. Start one above."
        pct = f" ({self.step / self.max_steps:.1%})" if self.max_steps else ""
        progress = f"step {self.step:,} / {self.max_steps:,}{pct}"
        if self.is_running():
            if self.stop_event.is_set():
                return f"**Stopping `{self.name}`**, saving at {progress}..."
            return f"**Training `{self.name}`** on {DEVICE}: {progress}"
        return f"Not training. Last run: `{self.name}`, {progress}."

    def using(self, model_name=None, dataset_name=None):
        """Whether the running training uses this model or dataset (so it can't be deleted)."""
        if not self.is_running():
            return False
        if model_name is not None:
            return model_name == self.name
        return model_store.load_info(self.name)["dataset"]["name"] == dataset_name


trainer = TrainingRun()


def loss_frame(history):
    """[(step, train loss, val loss), ...] as a table the line chart can draw (one line per split)."""
    rows = [r for s, t, v in history for r in ((s, t, "train"), (s, v, "val"))]
    return pd.DataFrame(rows, columns=["step", "loss", "split"])


def poll_training(seen):
    """Timer tick: redraw only the parts of the training panel that changed."""
    log_version, eval_version, status = seen
    with trainer.lock:
        new_status = trainer.status()
        log = "\n".join(trainer.lines) if trainer.log_version != log_version else gr.skip()
        if trainer.eval_version != eval_version:
            plot = loss_frame(trainer.evals)
        else:
            plot = gr.skip()
        seen = (trainer.log_version, trainer.eval_version, new_status)
    can_stop = trainer.is_running() and not trainer.stop_event.is_set()
    return (seen, new_status if new_status != status else gr.skip(), log, plot,
            gr.update(interactive=can_stop))


def stop_training():
    trainer.stop()
    gr.Info("Stopping: the model is saved after the current step.")


# ---------- Generate ----------

def generate_choices():
    return [(f"{m['name']}  ({m['progress']['steps_trained']:,} steps, {m['dataset']['name']})", m["name"])
            for m in trained_models()]


def generate(name, prompt, length, temperature, top_k):
    model, tokenizer, _ = load_model(name)
    if not prompt:
        raise gr.Error("Type a prompt for the model to continue.")
    unknown = tokenizer.unknown_chars(prompt)
    if unknown:
        raise gr.Error(f"These characters aren't in the training data, please remove them: {' '.join(unknown)}")

    # One token at a time so the text appears as it is written
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(DEVICE)
    new_ids = []
    for i in range(int(length)):
        idx = model.generate(idx, 1, temperature=temperature, top_k=int(top_k) or None)
        token = idx[0, -1].item()
        if token == tokenizer.eot_id:
            yield prompt + tokenizer.decode(new_ids).rstrip() + "\n\n[The model ended the story here]"
            return
        new_ids.append(token)
        if i % 5 == 0:
            yield prompt + tokenizer.decode(new_ids)
    yield prompt + tokenizer.decode(new_ids)


# ---------- Chat ----------

def chat_messages(conversation):
    if conversation is None:
        return []
    return [{"role": "user" if speaker == conversation.user_name else "assistant", "content": text}
            for speaker, text in conversation.turns]


def chat_view(state):
    """(chatbot, story text) for the current conversation."""
    if state is None:
        return gr.update(value=[], label="Chat"), ""
    conv = state["conv"]
    return (gr.update(value=chat_messages(conv), label=f"You are {conv.user_name}, the model is {conv.bot_name}"),
            conv.story())


def start_chat(name, user_name, bot_name, opening):
    _, tokenizer, _ = load_model(name)
    if tokenizer.unknown_chars('"'):
        raise gr.Error("This model's training data has no \" quotes, so it can't write dialogue.")
    user_name = check_known(user_name, tokenizer, "Your character's name")
    bot_name = check_known(bot_name, tokenizer, "The model's character's name")
    if user_name == bot_name:
        raise gr.Error("The two characters need different names.")
    opening = (opening or "").replace("{user}", user_name).replace("{bot}", bot_name)
    opening = check_known(opening, tokenizer, "The opening line")
    return {"model": name, "conv": Conversation(user_name, bot_name, opening)}


def new_chat(name, user_name, bot_name, opening):
    state = start_chat(name, user_name, bot_name, opening)
    return state, *chat_view(state)


def reply(state, temperature, top_k, max_reply):
    model, tokenizer, _ = load_model(state["model"])
    conv = state["conv"]
    text = generate_reply(model, tokenizer, conv, DEVICE, temperature=temperature,
                          top_k=int(top_k) or None, max_reply=int(max_reply))
    conv.turns.append((conv.bot_name, text))


def send_message(message, state, name, user_name, bot_name, opening, temperature, top_k, max_reply):
    # Start a chat automatically if there isn't one yet, or if another model was picked
    if state is None or state["model"] != name:
        state = start_chat(name, user_name, bot_name, opening)
    _, tokenizer, _ = load_model(name)
    message = clean_message(message or "")
    if not message:
        yield state, *chat_view(state), ""
        return
    unknown = tokenizer.unknown_chars(message)
    if unknown:
        raise gr.Error(f"The model doesn't know these characters, please remove them: {' '.join(unknown)}")

    state["conv"].turns.append((state["conv"].user_name, message))
    yield state, *chat_view(state), ""  # show your message straight away
    reply(state, temperature, top_k, max_reply)
    yield state, *chat_view(state), ""


def retry_reply(state, temperature, top_k, max_reply):
    if state is None or not state["conv"].turns or state["conv"].turns[-1][0] != state["conv"].bot_name:
        gr.Warning("Nothing to retry yet.")
        return state, *chat_view(state)
    state["conv"].turns.pop()
    reply(state, temperature, top_k, max_reply)
    return state, *chat_view(state)


def reset_chat(state):
    if state is not None:
        state["conv"].turns.clear()
    return state, *chat_view(state)


# ---------- Train ----------

def dataset_choices():
    return [(f"{d['name']}  ({d['characters']:,} chars, {len(d['files'])} files, {KINDS[kind_of(d)]})", d["name"])
            for d in datasets.list_datasets()]


def dataset_vocab_size(name):
    if not name or not datasets.dataset_exists(name):
        return None
    return datasets.load_dataset_info(name)["vocab_size"]


def preset_choices(dataset_name, current=None):
    vocab = dataset_vocab_size(dataset_name)
    choices = []
    for preset, hp in config.PRESETS.items():
        params = f"  (~{model_store.format_params(model_store.count_parameters(hp, vocab))} params)" if vocab else ""
        choices.append((preset + params, preset))
    choices.append(("custom  (set every value yourself)", "custom"))
    return gr.update(choices=choices, value=current or config.DEFAULT_PRESET)


def read_settings(preset, values):
    """The hyperparameters and training settings from the form. Raises gr.Error if they don't make sense."""
    if preset != "custom":
        return dict(config.PRESETS[preset]), dict(config.TRAINING)
    if any(v is None for v in values):
        raise gr.Error("Fill in every custom setting.")
    n = len(HP_FIELDS)
    hp = {k: type(default)(v) for (k, default), v in zip(HP_FIELDS, values[:n])}
    training = dict(config.TRAINING)
    training.update({k: type(default)(v) for (k, default), v in zip(TRAINING_FIELDS, values[n:])})
    if not (hp["d_model"] > 0 and hp["n_heads"] > 0 and hp["d_model"] % hp["n_heads"] == 0
            and hp["block_size"] > 0 and hp["n_layers"] > 0 and 0 <= hp["dropout"] < 1):
        raise gr.Error("d_model must be divisible by n_heads, sizes must be above 0 and dropout from 0 to below 1.")
    if any(training[k] <= 0 for k in ("batch_size", "learning_rate", "eval_interval", "eval_iters")) \
            or any(v < 0 for v in training.values()):
        raise gr.Error("No setting can be negative, and batch_size, learning_rate, eval_interval "
                       "and eval_iters must be above 0.")
    return hp, training


def settings_summary(dataset_name, preset, *values):
    vocab = dataset_vocab_size(dataset_name)
    try:
        hp, _ = read_settings(preset, values)
    except gr.Error as e:
        return f"⚠️ {e.message}"
    params = f"**~{model_store.count_parameters(hp, vocab):,} parameters**: " if vocab else ""
    return params + ", ".join(f"{k}={v}" for k, v in hp.items())


def create_and_train(dataset_name, name, preset, max_steps, *values):
    if trainer.is_running():
        raise gr.Error(f"'{trainer.name}' is already training. Stop it first.")
    if not dataset_name or not datasets.dataset_exists(dataset_name):
        raise gr.Error("Pick a dataset. (No datasets? Build one in the Data tab.)")
    name = (name or "").strip()
    if not datasets.is_valid_name(name):
        raise gr.Error("Give the model a name: only letters, numbers, - and _ (max 50 characters).")
    if model_store.model_exists(name):
        raise gr.Error(f"A model called '{name}' already exists.")
    if not max_steps or max_steps < 1:
        raise gr.Error("Train for at least 1 step.")
    hp, training = read_settings(preset, values)
    training["max_steps"] = int(max_steps)

    model_store.create_model(name, datasets.load_dataset_info(dataset_name), hp, training)
    trainer.start(name)
    return f"Created '{name}' and started training.", dropdown(continue_choices(), name)


def continue_choices():
    return [(f"{m['name']}  ({m['progress']['steps_trained']:,} / {m['training']['max_steps']:,} steps)", m["name"])
            for m in model_store.list_models()]


def is_finished(info):
    return info["progress"]["steps_trained"] >= info["training"]["max_steps"]


def continue_info(name):
    if not name or not model_store.model_exists(name):
        return "", gr.update(visible=False)
    info = model_store.load_info(name)
    steps, total = info["progress"]["steps_trained"], info["training"]["max_steps"]
    if is_finished(info):
        return (f"`{name}` has finished its {total:,} steps. Extra steps are trained at the final "
                f"(lowest) learning rate.", gr.update(visible=True))
    return f"Continues `{name}` from step {steps:,} to {total:,}.", gr.update(visible=False)


def continue_training(name, extra_steps):
    if trainer.is_running():
        raise gr.Error(f"'{trainer.name}' is already training. Stop it first.")
    if not name or not model_store.model_exists(name):
        raise gr.Error("Pick a model.")
    info = model_store.load_info(name)
    if is_finished(info):
        if not extra_steps or extra_steps < 1:
            raise gr.Error("Enter how many extra steps to train.")
        info["training"]["max_steps"] += int(extra_steps)
        model_store.save_info(info)
    trainer.start(name)
    return f"Continuing '{name}'.", dropdown(continue_choices(), name), *continue_info(name)


def refresh_train_lists(dataset, model, ft_model, ft_dataset):
    return (dropdown(dataset_choices(), dataset), dropdown(continue_choices(), model),
            dropdown(finetune_choices(), ft_model), dropdown(dataset_choices(), ft_dataset))


# ---------- Fine-tune ----------

def finetune_choices():
    return [(f"{m['name']}  ({m['progress']['steps_trained']:,} steps, {m['dataset']['name']})", m["name"])
            for m in model_store.list_models() if os.path.exists(model_store.path(m["name"], "latest.pt"))]


def finetune_info(name, dataset_name):
    if not name or not dataset_name:
        return ""
    problem = finetune_problem(name, dataset_name)
    if problem:
        return f"⚠️ {problem}"
    return (f"Going through all of `{dataset_name}` once takes about **{steps_per_pass(name, dataset_name):,} "
            "steps**. The loss on the new data is measured before the first step, so you can compare.")


def finetune(name, dataset_name, as_copy, copy_name, steps, learning_rate):
    if trainer.is_running():
        raise gr.Error(f"'{trainer.name}' is already training. Stop it first.")
    if not name or not dataset_name:
        raise gr.Error("Pick a model and a dataset.")
    problem = finetune_problem(name, dataset_name)
    if problem:
        raise gr.Error(problem)
    if not steps or steps < 1:
        raise gr.Error("Fine-tune for at least 1 step.")
    if not learning_rate or learning_rate <= 0:
        raise gr.Error("The learning rate must be above 0.")

    target = name
    if as_copy:
        target = (copy_name or "").strip()
        if not datasets.is_valid_name(target):
            raise gr.Error("Give the copy a name: only letters, numbers, - and _ (max 50 characters).")
        if model_store.model_exists(target):
            raise gr.Error(f"A model called '{target}' already exists.")
        model_store.copy_model(name, target)
    start_finetune(target, dataset_name, int(steps), float(learning_rate))
    trainer.start(target)
    message = f"Fine-tuning '{target}' on '{dataset_name}'" + (f" (a copy of '{name}')." if as_copy else ".")
    return (message, dropdown(continue_choices(), target), dropdown(finetune_choices(), target), "",
            finetune_info(target, dataset_name))


# ---------- Models ----------

def models_table():
    rows = [[m["name"], m["dataset"]["name"], kind_of(m), model_store.format_params(m["parameters"]),
             f"{m['progress']['steps_trained']:,} / {m['training']['max_steps']:,}",
             model_store.format_loss(m, m["progress"]["best_val_loss"])]
            for m in model_store.list_models()]
    return pd.DataFrame(rows, columns=["Name", "Dataset", "Tokenizer", "Params", "Steps", "Best val loss"])


def model_details(name):
    """(details text, loss history chart) for a model."""
    if not name or not model_store.model_exists(name):
        return "", loss_frame([])
    info = model_store.load_info(name)
    return model_store.describe(info), loss_frame(info.get("history", []))


def refresh_models_tab(current):
    names = model_names()
    current = current if current in names else (names[0] if names else None)
    return (models_table(), gr.update(choices=names, value=current), *model_details(current),
            gr.update(visible=False))


def copy_model(name, new_name):
    if not name or not model_store.model_exists(name):
        raise gr.Error("Pick a model.")
    # Training could save halfway through the copy, which would mix files from different steps
    if trainer.using(model_name=name):
        raise gr.Error(f"'{name}' is training right now. Stop it first.")
    new_name = (new_name or "").strip()
    if not datasets.is_valid_name(new_name):
        raise gr.Error("Give the copy a name: only letters, numbers, - and _ (max 50 characters).")
    if model_store.model_exists(new_name):
        raise gr.Error(f"A model called '{new_name}' already exists.")
    try:
        model_store.copy_model(name, new_name)
    except OSError as e:
        raise gr.Error(f"Copying failed: {e}")
    gr.Info(f"Copied '{name}' to '{new_name}'.")
    return "", *refresh_models_tab(new_name)


def ask_delete_model(name):
    if not name:
        raise gr.Error("Pick a model.")
    if trainer.using(model_name=name):
        raise gr.Error(f"'{name}' is training right now. Stop it first.")
    return gr.update(visible=True), f"Permanently delete **{name}** and all its checkpoints?"


def delete_model(name):
    if trainer.using(model_name=name):
        raise gr.Error(f"'{name}' is training right now. Stop it first.")
    model_store.delete_model(name)
    forget_model(name)
    gr.Info(f"Deleted '{name}'.")
    return refresh_models_tab(None)


# ---------- Data ----------

def is_utf8(path):
    """Whether a file is UTF-8 text (read in pieces, so big files don't fill the memory)."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with open(path, "rb") as f:
            while piece := f.read(datasets.PIECE_SIZE):
                decoder.decode(piece)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def upload_files(paths, target, overwrite, raw, processed, dataset, conversations):
    """Copy uploaded .txt files into data/raw or data/processed."""
    if not paths:
        raise gr.Error("Choose one or more .txt files first.")
    folder = datasets.RAW_DIR if target == "raw" else datasets.PROCESSED_DIR
    names = [os.path.basename(p) for p in paths]
    not_txt = [n for n in names if not n.lower().endswith((".txt", ".parquet"))]
    if not_txt:
        raise gr.Error(f"Only .txt (and SODA .parquet) files can be used: {', '.join(not_txt)}")
    # .TXT -> .txt, so the file lists find them
    names = [os.path.splitext(n)[0] + os.path.splitext(n)[1].lower() for n in names]
    if target != "raw" and any(n.endswith(".parquet") for n in names):
        raise gr.Error(f".parquet files (SODA) go in {datasets.RAW_DIR}, they are converted from there.")
    existing = [n for n in names if os.path.exists(os.path.join(folder, n))]
    if existing and not overwrite:
        raise gr.Error(f"Already in {folder}: {', '.join(existing)}. Tick 'Overwrite' to replace them.")
    not_utf8 = [n for p, n in zip(paths, names) if n.endswith(".txt") and not is_utf8(p)]
    if not_utf8:
        raise gr.Error(f"Not UTF-8 text: {', '.join(not_utf8)}. Save them as UTF-8 "
                       "(for Project Gutenberg books, download the \"Plain Text UTF-8\" version).")

    os.makedirs(folder, exist_ok=True)
    for p, n in zip(paths, names):
        shutil.copyfile(p, os.path.join(folder, n))
    it = "it" if len(names) == 1 else "them"
    next_step = f"clean {it} below" if target == "raw" else f"build a dataset with {it} below"
    message = f"Added {', '.join(f'`{n}`' for n in names)} to `{folder}`. Now {next_step}."
    return message, gr.update(value=None), *refresh_data_tab(raw, processed, dataset, conversations)


def gutenberg_files():
    """The .txt files in data/raw, except conversation files (those are converted, not cleaned)."""
    return [f for f in datasets.list_raw_files() if not dialogues.is_dialogue_file(f)]


def processed_choices():
    return [(f"{f}  ({os.path.getsize(os.path.join(datasets.PROCESSED_DIR, f)) / 1e6:.2f} MB)", f)
            for f in datasets.list_processed_files()]


def clean_raw_file(filename, overwrite):
    if not filename:
        raise gr.Error(f"Pick a file. (Put Project Gutenberg .txt files in {datasets.RAW_DIR})")
    out_path = os.path.join(datasets.PROCESSED_DIR, f"{filename[:-4]}_processed.txt")
    if os.path.exists(out_path) and not overwrite:
        raise gr.Error(f"{out_path} already exists (and may have manual edits). Tick 'Overwrite' to replace it.")
    try:
        out_path = datasets.clean_gutenberg_file(filename)
    except ValueError as e:
        raise gr.Error(str(e))
    return (f"Written to `{out_path}`. Tip: open it and remove anything that isn't the story "
            "(table of contents, notes, etc.) before building a dataset."), gr.update(choices=processed_choices())


def convert_dialogues(filename, output, model_name, overwrite):
    if not filename:
        raise gr.Error(f"Pick a file. (Put TinyDialogues .txt or SODA .parquet files in {datasets.RAW_DIR})")
    output = (output or "").strip() or dialogues.default_output_name(filename)
    if not datasets.is_valid_name(output):
        raise gr.Error("Name the new file: only letters, numbers, - and _ (max 50 characters).")
    out_path = os.path.join(datasets.PROCESSED_DIR, output + ".txt")
    if os.path.exists(out_path) and not overwrite:
        raise gr.Error(f"{out_path} already exists. Tick 'Overwrite' to replace it.")
    tokenizer = model_store.load_vocab(model_name) if model_name else None

    # Convert in a thread so the progress can be shown while it works
    latest = {"message": "starting"}
    result = {}

    def progress(message="", end="\n"):
        if message.strip():
            latest["message"] = message.strip()

    def work():
        try:
            result["stats"] = dialogues.convert(filename, output, tokenizer, progress=progress)
        except Exception as e:
            result["error"] = e

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    while thread.is_alive():
        yield f"Converting `{filename}`: {latest['message']}", gr.skip()
        thread.join(0.5)
    if "error" in result:
        raise gr.Error(f"Converting failed: {result['error']}")
    yield (dialogues.summary(result["stats"]) + " Now build a dataset with it below, then fine-tune a model "
           "on it in the Train tab."), gr.update(choices=processed_choices())


def conversion_choices():
    return [("(no model: keep every character)", "")] + [(n, n) for n in model_names()]


def build_dataset(files, name, clean, kind, vocab_size):
    if not files:
        raise gr.Error("Pick at least one file.")
    name = (name or "").strip()
    if not datasets.is_valid_name(name):
        raise gr.Error("Give the dataset a name: only letters, numbers, - and _ (max 50 characters).")
    if datasets.dataset_exists(name):
        raise gr.Error(f"A dataset called '{name}' already exists.")
    if kind == "bpe" and not (vocab_size and 257 <= vocab_size <= 65_536):
        raise gr.Error("The BPE vocab size must be from 257 to 65,536.")

    # Build in a thread so the progress can be shown while it works
    latest = {"message": "starting"}
    result = {}

    def progress(message="", end="\n"):
        if message.strip():
            latest["message"] = message.strip()

    def work():
        try:
            result["info"] = datasets.build_dataset(name, files, clean=clean, progress=progress, tokenizer=kind,
                                                    vocab_size=vocab_size if kind == "bpe" else None)
        except Exception as e:
            result["error"] = e

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    while thread.is_alive():
        yield f"Building '{name}' (big files can take a few minutes): {latest['message']}", gr.skip()
        thread.join(0.5)

    if "error" in result:
        raise gr.Error(f"Building failed: {result['error']}")
    info = result["info"]
    tokens = (f" ({info['tokens']:,} tokens, {info['characters'] / info['tokens']:.2f} characters per token)"
              if kind == "bpe" else "")
    yield (f"Built dataset **{name}**: {info['characters']:,} characters{tokens}, {info['stories']:,} stories/files, "
           f"vocab size {info['vocab_size']}."), datasets_table()


def datasets_table():
    models = model_store.list_models()
    rows = [[d["name"], kind_of(d), f"{d['characters']:,}", f"{datasets.token_count(d):,}",
             f"{d['stories']:,}" if "stories" in d else "-", d["vocab_size"],
             sum(m["dataset"]["name"] == d["name"] for m in models),
             ", ".join(f.removesuffix(".txt").removesuffix("_processed") for f in d["files"])]
            for d in datasets.list_datasets()]
    return pd.DataFrame(rows, columns=["Name", "Tokenizer", "Characters", "Tokens", "Stories", "Vocab", "Models", "Files"])


def refresh_data_tab(raw, processed, dataset, conversations):
    files = datasets.list_processed_files()
    return (dropdown(gutenberg_files(), raw),
            gr.update(choices=processed_choices(), value=[f for f in (processed or []) if f in files]),
            datasets_table(), dropdown(dataset_names(), dataset), gr.update(visible=False),
            dropdown(dialogues.list_dialogue_files(), conversations))


def ask_delete_dataset(name):
    if not name:
        raise gr.Error("Pick a dataset.")
    if trainer.using(dataset_name=name):
        raise gr.Error(f"A model is training on '{name}' right now. Stop it first.")
    users = [m["name"] for m in model_store.list_models() if m["dataset"]["name"] == name]
    warning = (f"These models were trained on it: {', '.join(users)}. They can still generate text, "
               "but can't be trained further without it.\n\n") if users else ""
    return gr.update(visible=True), (f"{warning}Delete dataset **{name}**? "
                                     f"(the files in {datasets.PROCESSED_DIR} are kept)")


def delete_dataset(name, raw, processed, conversations):
    if trainer.using(dataset_name=name):
        raise gr.Error(f"A model is training on '{name}' right now. Stop it first.")
    datasets.delete_dataset(name)
    gr.Info(f"Deleted '{name}'.")
    return refresh_data_tab(raw, processed, None, conversations)


# ---------- The page ----------

def build_ui():
    with gr.Blocks(title="Character-level Transformer") as demo:
        gr.Markdown(f"# Character-level Transformer\nDevice: **{DEVICE}**")
        if not datasets.list_datasets():
            gr.Markdown("First time? Go to the **Data** tab to build a dataset, then **Train** a model.")

        # ----- Generate -----
        with gr.Tab("Generate") as generate_tab:
            gr.Markdown("The model continues whatever you type.")
            with gr.Row():
                with gr.Column(scale=1):
                    gen_model = gr.Dropdown(label="Model", **initial(generate_choices()))
                    gen_info = gr.Markdown()
                    gen_length = gr.Slider(1, 3000, value=config.default_length, step=1,
                                           label="Length (characters, or tokens for a BPE model)")
                    gen_temperature = gr.Slider(0.1, 2.0, value=config.temperature, step=0.05, label="Temperature",
                                                info="Below 1 is more predictable, above 1 more random")
                    gen_top_k = gr.Slider(0, 100, value=config.top_k or 0, step=1, label="Top k",
                                          info="Only pick from the k most likely characters or tokens (0 = off)")
                with gr.Column(scale=2):
                    gen_prompt = gr.Textbox(label="Prompt", lines=3, placeholder="Once upon a time")
                    with gr.Row():
                        gen_button = gr.Button("Generate", variant="primary")
                        gen_stop = gr.Button("Stop")
                    gen_output = gr.Textbox(label="Output", lines=16, buttons=["copy"])

            gen_event = gr.on([gen_button.click, gen_prompt.submit], generate,
                              [gen_model, gen_prompt, gen_length, gen_temperature, gen_top_k], gen_output)
            gen_stop.click(None, cancels=[gen_event])
            gen_model.change(model_summary, gen_model, gen_info)
            generate_tab.select(lambda cur: dropdown(generate_choices(), cur), gen_model, gen_model)

        # ----- Chat -----
        with gr.Tab("Chat") as chat_tab:
            gr.Markdown("Talk to a character in a story. Works best with a model trained on stories with "
                        "lots of dialogue (like TinyStories) and a big block_size.")
            chat_state = gr.State(None)
            with gr.Row():
                with gr.Column(scale=1):
                    chat_model = gr.Dropdown(label="Model", **initial(chat_choices()))
                    chat_info = gr.Markdown()
                    chat_user = gr.Textbox(label="Your character's name", value=config.chat_user_name)
                    chat_bot = gr.Textbox(label="The model's character's name", value=config.chat_bot_name)
                    chat_opening = gr.Textbox(label="Opening line", lines=2,
                                              value=config.chat_opening, info="{user} and {bot} become the names")
                    chat_start = gr.Button("Start new chat", variant="primary")
                    with gr.Accordion("Generation settings", open=False):
                        chat_temperature = gr.Slider(0.1, 2.0, value=config.chat_temperature, step=0.05,
                                                     label="Temperature")
                        chat_top_k = gr.Slider(0, 100, value=config.chat_top_k or 0, step=1, label="Top k (0 = off)")
                        chat_max_reply = gr.Slider(10, 500, value=config.chat_max_reply, step=10,
                                                   label="Longest reply (characters, or tokens for a BPE model)")
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="Chat", height=420)
                    with gr.Row():
                        chat_message = gr.Textbox(show_label=False, placeholder="Say something...", scale=5)
                        chat_send = gr.Button("Send", variant="primary", scale=1)
                    with gr.Row():
                        chat_retry = gr.Button("Retry last reply")
                        chat_reset = gr.Button("Start over")
                    with gr.Accordion("The story the model sees", open=False):
                        chat_story = gr.Textbox(show_label=False, lines=8, interactive=False)

            setup = [chat_model, chat_user, chat_bot, chat_opening]
            gen_settings = [chat_temperature, chat_top_k, chat_max_reply]
            view = [chatbot, chat_story]
            chat_start.click(new_chat, setup, [chat_state, *view])
            gr.on([chat_send.click, chat_message.submit], send_message,
                  [chat_message, chat_state, *setup, *gen_settings], [chat_state, *view, chat_message])
            chat_retry.click(retry_reply, [chat_state, *gen_settings], [chat_state, *view])
            chat_reset.click(reset_chat, chat_state, [chat_state, *view])
            chat_model.change(model_summary, chat_model, chat_info)
            chat_tab.select(lambda cur: dropdown(chat_choices(), cur),
                            chat_model, chat_model)

        # ----- Train -----
        with gr.Tab("Train") as train_tab:
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Train a new model")
                    new_dataset = gr.Dropdown(label="Dataset", **initial(dataset_choices()))
                    new_name = gr.Textbox(label="Name", placeholder="letters, numbers, - and _")
                    new_preset = gr.Radio(label="Size", choices=preset_choices(None)["choices"],
                                          value=config.DEFAULT_PRESET)
                    new_steps = gr.Number(label="Steps to train", value=config.TRAINING["max_steps"],
                                          precision=0, minimum=1)
                    with gr.Group(visible=False) as custom_group:
                        hp_inputs = [gr.Number(label=k, value=v, precision=None if isinstance(v, float) else 0,
                                               info=config.HYPERPARAMETER_HELP.get(k))
                                     for k, v in HP_FIELDS]
                        training_inputs = [gr.Number(label=k, value=v, precision=None if isinstance(v, float) else 0)
                                           for k, v in TRAINING_FIELDS]
                    new_summary = gr.Markdown()
                    new_button = gr.Button("Create and start training", variant="primary")
                    new_message = gr.Markdown()
                with gr.Column():
                    gr.Markdown("### Continue training")
                    cont_model = gr.Dropdown(label="Model", **initial(continue_choices()))
                    cont_info = gr.Markdown()
                    cont_extra = gr.Number(label="Extra steps", value=5000, precision=0, minimum=1, visible=False)
                    cont_button = gr.Button("Continue training", variant="primary")
                    cont_message = gr.Markdown()

            gr.Markdown("### Fine-tune a model on another dataset\nTrain an already trained model further on "
                        "other text, e.g. conversations so it chats better (convert them in the Data tab). "
                        "The dataset can only use characters the model already knows.")
            with gr.Row():
                with gr.Column():
                    ft_model = gr.Dropdown(label="Model", **initial(finetune_choices()))
                    ft_dataset = gr.Dropdown(label="Dataset to fine-tune on", **initial(dataset_choices()))
                    ft_info = gr.Markdown()
                with gr.Column():
                    ft_copy = gr.Checkbox(label="Fine-tune a copy (the original model stays as it is)", value=True)
                    ft_copy_name = gr.Textbox(label="Name for the copy", placeholder="letters, numbers, - and _")
                    with gr.Row():
                        ft_steps = gr.Number(label="Steps", value=config.FINETUNE["max_steps"], precision=0,
                                             minimum=1)
                        ft_lr = gr.Number(label="Learning rate", value=config.FINETUNE["learning_rate"],
                                          info="Lower than normal training, so it doesn't forget what it learned")
                    ft_button = gr.Button("Start fine-tuning", variant="primary")
                    ft_message = gr.Markdown()

            gr.Markdown("### Progress")
            with gr.Row():
                train_status = gr.Markdown(trainer.status())
                train_stop = gr.Button("Stop and save", variant="stop", interactive=False, scale=0)
            with gr.Row():
                train_plot = gr.LinePlot(loss_frame([]), x="step", y="loss",
                                         color="split", title="Loss at each evaluation", height=320)
                train_log = gr.Textbox(label="Log", lines=14, max_lines=14, autoscroll=True, interactive=False)
            gr.Markdown("If val loss goes up while train loss keeps going down, the model is overfitting. "
                        "best.pt (used for generating) is only saved when val loss improves.")

            custom_values = [*hp_inputs, *training_inputs]
            new_preset.change(lambda p: gr.update(visible=p == "custom"), new_preset, custom_group)
            gr.on([new_dataset.change, new_preset.change, *[c.change for c in custom_values]], settings_summary,
                  [new_dataset, new_preset, *custom_values], new_summary)
            new_dataset.change(preset_choices, [new_dataset, new_preset], new_preset)
            new_button.click(create_and_train, [new_dataset, new_name, new_preset, new_steps, *custom_values],
                             [new_message, cont_model])
            cont_model.change(continue_info, cont_model, [cont_info, cont_extra])
            cont_button.click(continue_training, [cont_model, cont_extra],
                              [cont_message, cont_model, cont_info, cont_extra])
            train_stop.click(stop_training)
            gr.on([ft_model.change, ft_dataset.change], finetune_info, [ft_model, ft_dataset], ft_info)
            ft_copy.change(lambda c: gr.update(visible=c), ft_copy, ft_copy_name)
            ft_button.click(finetune, [ft_model, ft_dataset, ft_copy, ft_copy_name, ft_steps, ft_lr],
                            [ft_message, cont_model, ft_model, ft_copy_name, ft_info])

            seen = gr.State((-1, -1, None))
            gr.Timer(1.0).tick(poll_training, seen, [seen, train_status, train_log, train_plot, train_stop])
            train_lists = [new_dataset, cont_model, ft_model, ft_dataset]
            train_tab.select(refresh_train_lists, train_lists, train_lists)

        # ----- Models -----
        with gr.Tab("Models") as models_tab:
            models_df = gr.Dataframe(label="Models", interactive=False)
            models_pick = gr.Dropdown(label="Details for", **initial(model_names()))
            models_details = gr.Code(label="Details", language=None, interactive=False)
            models_plot = gr.LinePlot(loss_frame([]), x="step", y="loss", color="split", height=300,
                                      title="Loss at each evaluation",
                                      caption="Models trained before loss history was saved start with "
                                              "an empty chart, it fills in when they are trained again.")
            with gr.Row(equal_height=True):
                models_copy_name = gr.Textbox(label="Name for the copy", placeholder="letters, numbers, - and _",
                                              scale=3)
                models_copy = gr.Button("Copy this model", scale=1)
            models_delete = gr.Button("Delete this model", variant="stop")
            with gr.Group(visible=False) as models_confirm:
                models_confirm_text = gr.Markdown()
                with gr.Row():
                    models_yes = gr.Button("Yes, delete it", variant="stop")
                    models_no = gr.Button("Cancel")

            models_outputs = [models_df, models_pick, models_details, models_plot, models_confirm]
            models_pick.change(model_details, models_pick, [models_details, models_plot])
            gr.on([models_copy.click, models_copy_name.submit], copy_model, [models_pick, models_copy_name],
                  [models_copy_name, *models_outputs])
            models_delete.click(ask_delete_model, models_pick, [models_confirm, models_confirm_text])
            models_no.click(lambda: gr.update(visible=False), None, models_confirm)
            models_yes.click(delete_model, models_pick, models_outputs)
            models_tab.select(refresh_models_tab, models_pick, models_outputs)

        # ----- Data -----
        with gr.Tab("Data") as data_tab:
            gr.Markdown("### Add text files\nUpload .txt files from your computer (or copy them into the "
                        "folders yourself).")
            upload = gr.File(label="Text files", file_count="multiple", file_types=[".txt", ".parquet"])
            with gr.Row():
                upload_target = gr.Radio(label="Put them in", value="raw", choices=[
                    (f"{datasets.RAW_DIR} (Project Gutenberg books, cleaned in step 1)", "raw"),
                    (f"{datasets.PROCESSED_DIR} (text that's already clean)", "processed")], scale=3)
                upload_overwrite = gr.Checkbox(label="Overwrite files with the same name", value=False, scale=1)
            upload_button = gr.Button("Add files")
            upload_message = gr.Markdown()

            gr.Markdown(f"### 1. Clean a Project Gutenberg file\nDownload the \"Plain Text UTF-8\" version of a "
                        f"book into `{datasets.RAW_DIR}`. Cleaning keeps only the book text and writes it to "
                        f"`{datasets.PROCESSED_DIR}`.")
            with gr.Row():
                raw_file = gr.Dropdown(label="File", scale=3, **initial(gutenberg_files()))
                raw_overwrite = gr.Checkbox(label="Overwrite if it already exists", value=False, scale=1)
            raw_button = gr.Button("Clean")
            raw_message = gr.Markdown()

            gr.Markdown(f"### Or: convert conversations into chat stories\nTurns TinyDialogues (.txt) or SODA "
                        f"(.parquet) files from `{datasets.RAW_DIR}` into stories in the format chat mode uses "
                        f"(`Lily said, \"...\"`), written to `{datasets.PROCESSED_DIR}`. Get them from "
                        "[TinyDialogues](https://huggingface.co/datasets/styfeng/TinyDialogues) (the files for "
                        "each child age are in individual_age_data.zip; age 5 is closest to TinyStories) or "
                        "[SODA](https://huggingface.co/datasets/allenai/soda).")
            with gr.Row():
                conv_file = gr.Dropdown(label="File", scale=2, **initial(dialogues.list_dialogue_files()))
                conv_output = gr.Textbox(label="Name of the new file", scale=2,
                                         placeholder="Empty: the file's name + _chat")
            with gr.Row():
                conv_model = gr.Dropdown(label="Only keep conversations with characters this model knows",
                                         info="Pick the model you will fine-tune, otherwise it can't use them",
                                         scale=3, **initial(conversion_choices()))
                conv_overwrite = gr.Checkbox(label="Overwrite if it already exists", value=False, scale=1)
            conv_button = gr.Button("Convert")
            conv_message = gr.Markdown()

            gr.Markdown(f"### 2. Build a dataset\nCombine files from `{datasets.PROCESSED_DIR}` "
                        "(your own cleaned text files work too).")
            build_files = gr.CheckboxGroup(label="Files", choices=processed_choices())
            build_all = gr.Button("Select all", size="sm")
            build_name = gr.Textbox(label="Dataset name", placeholder="letters, numbers, - and _")
            build_clean = gr.Checkbox(label="Clean up punctuation (recommended)", value=True,
                                      info="Curly quotes and long dashes become plain \" ' -, garbled characters "
                                           "like \u00e2\u20ac\u2122 are fixed. Your files aren't changed.")
            with gr.Row():
                build_kind = gr.Radio([(label, kind) for kind, label in KINDS.items()], value="char",
                                      label="Tokenizer",
                                      info="BPE tokens are pieces of words learned from the text: sequences get "
                                           "about 4x shorter, so a model sees more text at once")
                build_vocab = gr.Number(label="BPE vocab size", value=config.bpe_vocab_size, precision=0,
                                        minimum=257, maximum=65_536, visible=False)
            build_kind.change(lambda k: gr.update(visible=k == "bpe"), build_kind, build_vocab)
            build_button = gr.Button("Build dataset", variant="primary")
            build_message = gr.Markdown()

            gr.Markdown("### Datasets")
            data_df = gr.Dataframe(interactive=False)
            data_pick = gr.Dropdown(label="Dataset", **initial(dataset_names()))
            data_delete = gr.Button("Delete this dataset", variant="stop")
            with gr.Group(visible=False) as data_confirm:
                data_confirm_text = gr.Markdown()
                with gr.Row():
                    data_yes = gr.Button("Yes, delete it", variant="stop")
                    data_no = gr.Button("Cancel")

            data_outputs = [raw_file, build_files, data_df, data_pick, data_confirm, conv_file]
            data_inputs = [raw_file, build_files, data_pick, conv_file]
            upload_button.click(upload_files, [upload, upload_target, upload_overwrite, *data_inputs],
                                [upload_message, upload, *data_outputs])
            conv_file.change(lambda f: dialogues.default_output_name(f) if f else "", conv_file, conv_output)
            conv_button.click(convert_dialogues, [conv_file, conv_output, conv_model, conv_overwrite],
                              [conv_message, build_files])
            raw_button.click(clean_raw_file, [raw_file, raw_overwrite], [raw_message, build_files])
            build_all.click(lambda: gr.update(value=datasets.list_processed_files()), None, build_files)
            build_button.click(build_dataset, [build_files, build_name, build_clean, build_kind, build_vocab],
                               [build_message, data_df]) \
                .then(refresh_data_tab, data_inputs, data_outputs)
            data_delete.click(ask_delete_dataset, data_pick, [data_confirm, data_confirm_text])
            data_no.click(lambda: gr.update(visible=False), None, data_confirm)
            data_yes.click(delete_dataset, [data_pick, raw_file, build_files, conv_file], data_outputs)
            data_tab.select(lambda *cur: (*refresh_data_tab(*cur[:-1]), dropdown(conversion_choices(), cur[-1])),
                            [*data_inputs, conv_model], [*data_outputs, conv_model])

        # Fill in every list when the page opens
        demo.load(lambda cur: dropdown(generate_choices(), cur), gen_model, gen_model)
        demo.load(lambda cur: dropdown(chat_choices(), cur),
                  chat_model, chat_model)
        demo.load(refresh_train_lists, train_lists, train_lists)
        demo.load(refresh_models_tab, models_pick, models_outputs)
        demo.load(refresh_data_tab, data_inputs, data_outputs)
    return demo


if __name__ == "__main__":
    try:
        build_ui().launch(inbrowser=True)
    finally:
        trainer.shutdown()  # Ctrl+C in the terminal: save a running training before quitting
