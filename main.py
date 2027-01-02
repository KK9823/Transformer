# The main interface: run "python main.py" and pick what to do from the menu.

import os

import torch

import config
from utils import datasets, dialogues, model_store
from utils.chat import Conversation, clean_message, generate_reply
from utils.prompts import ask, ask_number, ask_yes_no, choose, choose_many, print_table
from utils.tokenizers import KINDS, kind_of
from utils.training import finetune_problem, start_finetune, steps_per_pass, train


# ---------- Generate ----------

def generate_text():
    models = [m for m in model_store.list_models() if model_store.has_weights(m["name"])]
    if not models:
        print("No trained models yet. Train one first ('Train a new model').")
        return

    i = choose("Pick a model", [f"{m['name']}  ({m['progress']['steps_trained']:,} steps, dataset: {m['dataset']['name']})"
                                for m in models])
    if i is None:
        return
    name = models[i]["name"]
    device = model_store.get_device()
    model, tokenizer, used = model_store.load_for_generation(name, device)
    print(f"\nLoaded '{name}' ({used}) on {device}. "
          f"temperature={config.temperature}, top_k={config.top_k} (change in config.py)")
    print("The model continues whatever you type. Press Enter on an empty prompt to go back.\n")

    while True:
        prompt = input("Enter prompt: ")
        if not prompt:
            return

        # The model only knows the chars it was trained on
        unknown = tokenizer.unknown_chars(prompt)
        if unknown:
            print(f"These characters aren't in the training data, please remove them: {' '.join(unknown)}")
            continue

        unit = "tokens" if tokenizer.kind == "bpe" else "characters"
        length = ask_number(f"Length of the output ({unit})", config.default_length, min_value=1)
        idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
        idx = model.generate(idx, length, temperature=config.temperature, top_k=config.top_k,
                             stop_token=tokenizer.eot_id)
        ids = idx[0].tolist()

        # Stop at the end-of-story token if the model finished the story
        if tokenizer.eot_id is not None and ids[-1] == tokenizer.eot_id:
            print("\n" + tokenizer.decode(ids[:-1]).rstrip() + "\n[The model ended the story here]\n")
        else:
            print("\n" + tokenizer.decode(ids) + "\n")


# ---------- Chat ----------

CHAT_HELP = "Commands: /story shows the story the model sees, /retry gets a new reply, /reset starts over, Enter quits"


def ask_known(prompt, default, tokenizer):
    """Ask for text that only uses chars the model knows."""
    while True:
        text = clean_message(ask(prompt, default))
        unknown = tokenizer.unknown_chars(text)
        if not text:
            print("  It can't be empty.")
        elif unknown:
            print(f"  The model doesn't know these characters: {' '.join(unknown)}")
        else:
            return text


def chat():
    models = [m for m in model_store.list_models() if model_store.has_weights(m["name"])]
    if not models:
        print("No trained models yet. Train one first ('Train a new model').")
        return

    print("Chat works best with a model trained on stories with lots of dialogue (like TinyStories).")
    i = choose("Pick a model", [f"{m['name']}  (dataset: {m['dataset']['name']})" for m in models])
    if i is None:
        return
    name = models[i]["name"]
    device = model_store.get_device()
    model, tokenizer, used = model_store.load_for_generation(name, device)
    if tokenizer.unknown_chars('"'):
        print("This model's training data has no \" quotes, so it can't write dialogue.")
        return

    print("\nSet up the story (Enter keeps the value in [brackets]):")
    user_name = ask_known("  Your character's name", config.chat_user_name, tokenizer)
    bot_name = ask_known("  The model's character's name", config.chat_bot_name, tokenizer)
    opening = ask_known("  Opening line", config.chat_opening.format(user=user_name, bot=bot_name), tokenizer)
    conversation = Conversation(user_name, bot_name, opening)

    print(f"\nLoaded '{name}' ({used}) on {device}. It remembers about the last {model_store.context_text(models[i])}.")
    print(CHAT_HELP + "\n")

    while True:
        message = input(f"{user_name}: ").strip()
        if not message:
            return
        command = message.lower()

        if command == "/story":
            print("\n" + conversation.story() + "\n")
            continue
        if command == "/reset":
            conversation.turns.clear()
            print("Started over.\n")
            continue
        if command == "/retry":
            if not conversation.turns or conversation.turns[-1][0] != bot_name:
                print("Nothing to retry yet.")
                continue
            conversation.turns.pop()
        elif command.startswith("/"):
            print(CHAT_HELP)
            continue
        else:
            message = clean_message(message)
            unknown = tokenizer.unknown_chars(message)
            if unknown:
                print(f"The model doesn't know these characters, please remove them: {' '.join(unknown)}")
                continue
            conversation.turns.append((user_name, message))

        reply = generate_reply(model, tokenizer, conversation, device)
        conversation.turns.append((bot_name, reply))
        print(f"{bot_name}: {reply}")


# ---------- Train a new model ----------

def ask_new_name(kind, exists):
    while True:
        name = ask(f"Name for the new {kind} (letters, numbers, - and _; Enter to go back)")
        if not name:
            return None
        if not datasets.is_valid_name(name):
            print("  Only letters, numbers, - and _ please (max 50 characters).")
        elif exists(name):
            print(f"  A {kind} called '{name}' already exists.")
        else:
            return name


def ask_values(defaults, help_text=None):
    """Ask for each value in a dict, keeping its type (int or float). Enter keeps the default."""
    values = {}
    for key, default in defaults.items():
        hint = f" - {help_text[key]}" if help_text and key in help_text else ""
        cast = float if isinstance(default, float) else int
        values[key] = ask_number(f"  {key}{hint}", default, cast=cast, min_value=0)
    return values


def train_new_model():
    all_datasets = datasets.list_datasets()
    if not all_datasets:
        print("No datasets yet. Build one first ('Manage data').")
        return

    i = choose("Which dataset should the model train on?",
               [f"{d['name']}  ({d['characters']:,} chars, {len(d['files'])} files, {KINDS[kind_of(d)]})"
                for d in all_datasets])
    if i is None:
        return
    dataset_info = all_datasets[i]

    name = ask_new_name("model", model_store.model_exists)
    if name is None:
        return

    # Model size
    presets = list(config.PRESETS.items())
    options = []
    for preset_name, hp in presets:
        params = model_store.format_params(model_store.count_parameters(hp, dataset_info["vocab_size"]))
        default = "  (default)" if preset_name == config.DEFAULT_PRESET else ""
        options.append(f"{preset_name:<7} ~{params} params: " + ", ".join(f"{k}={v}" for k, v in hp.items()) + default)
    options.append("custom  enter every setting yourself")
    i = choose("Model size", options)
    if i is None:
        return
    custom = i == len(presets)

    if custom:
        print("Model hyperparameters (Enter keeps the value in [brackets]):")
        while True:
            hp = ask_values(config.PRESETS[config.DEFAULT_PRESET], config.HYPERPARAMETER_HELP)
            if hp["d_model"] > 0 and hp["n_heads"] > 0 and hp["d_model"] % hp["n_heads"] == 0 \
                    and hp["block_size"] > 0 and hp["n_layers"] > 0 and hp["dropout"] < 1:
                break
            print("  d_model must be divisible by n_heads, sizes must be above 0 and dropout below 1. Try again.")
        print("Training settings:")
        while True:
            training = ask_values(config.TRAINING)
            if all(training[k] > 0 for k in ("batch_size", "learning_rate", "max_steps", "eval_interval", "eval_iters")):
                break
            print("  batch_size, learning_rate, max_steps, eval_interval and eval_iters must be above 0. Try again.")
    else:
        hp = dict(presets[i][1])
        training = dict(config.TRAINING)
        training["max_steps"] = ask_number("How many steps to train for", training["max_steps"], min_value=1)

    params = model_store.count_parameters(hp, dataset_info["vocab_size"])
    print(f"\n'{name}': {params:,} parameters, dataset '{dataset_info['name']}', {training['max_steps']:,} steps")
    if not ask_yes_no("Create the model and start training?", default=True):
        return

    model_store.create_model(name, dataset_info, hp, training)
    train(name)


# ---------- Continue training ----------

def continue_training():
    models = model_store.list_models()
    if not models:
        print("No models yet. Train one first ('Train a new model').")
        return

    i = choose("Which model?", [f"{m['name']}  ({m['progress']['steps_trained']:,} / {m['training']['max_steps']:,} steps)"
                                for m in models])
    if i is None:
        return
    info = models[i]

    if info["progress"]["steps_trained"] >= info["training"]["max_steps"]:
        print(f"'{info['name']}' has finished its {info['training']['max_steps']:,} steps.")
        print("Extra steps are trained at the final (lowest) learning rate.")
        extra = ask_number("How many extra steps? (0 to go back)", 5000, min_value=0)
        if extra == 0:
            return
        info["training"]["max_steps"] += extra
        model_store.save_info(info)

    train(info["name"])


# ---------- Fine-tune ----------

def fine_tune():
    models = [m for m in model_store.list_models() if os.path.exists(model_store.path(m["name"], "latest.pt"))]
    if not models:
        print("No trained models yet. Train one first ('Train a new model').")
        return
    print("Fine-tuning trains a model further on another dataset, e.g. conversations so it chats better.")
    print("The dataset can only use characters the model already knows.")
    i = choose("Fine-tune which model?", [f"{m['name']}  ({m['progress']['steps_trained']:,} steps, dataset: {m['dataset']['name']})"
                                          for m in models])
    if i is None:
        return
    name = models[i]["name"]

    others = [d for d in datasets.list_datasets() if d["name"] != models[i]["dataset"]["name"]]
    if not others:
        print("There is no other dataset yet. Build the one to fine-tune on first ('Manage data').")
        return
    i = choose("Fine-tune it on which dataset?", [f"{d['name']}  ({d['characters']:,} chars)" for d in others])
    if i is None:
        return
    dataset_name = others[i]["name"]
    problem = finetune_problem(name, dataset_name)
    if problem:
        print(problem)
        return

    target = name
    if ask_yes_no(f"Fine-tune a copy, so '{name}' itself stays as it is?", default=True):
        target = ask_new_name("model", model_store.model_exists)
        if target is None:
            return

    print(f"Going through all of '{dataset_name}' once takes about {steps_per_pass(name, dataset_name):,} steps.")
    steps = ask_number("How many steps to fine-tune for", config.FINETUNE["max_steps"], min_value=1)
    lr = ask_number("Learning rate (lower than normal training, so it doesn't forget what it learned)",
                    config.FINETUNE["learning_rate"], cast=float, min_value=1e-9)
    what = f"a copy of '{name}' called '{target}'" if target != name else f"'{name}'"
    if not ask_yes_no(f"Fine-tune {what} on '{dataset_name}' for {steps:,} steps?", default=True):
        return

    if target != name:
        print("Copying...")
        model_store.copy_model(name, target)
    start_finetune(target, dataset_name, steps, lr)
    train(target)


# ---------- View / copy / delete models ----------

def view_models():
    models = model_store.list_models()
    if not models:
        print("No models yet. Train one first ('Train a new model').")
        return

    print()
    print_table(
        ["Name", "Dataset", "Tokenizer", "Params", "Steps", "Best val loss"],
        [[m["name"], m["dataset"]["name"], kind_of(m), model_store.format_params(m["parameters"]),
          f"{m['progress']['steps_trained']:,} / {m['training']['max_steps']:,}",
          model_store.format_loss(m, m["progress"]["best_val_loss"])]
         for m in models])
    print()

    while True:
        i = choose("Show details for", [m["name"] for m in models])
        if i is None:
            return
        print("\n" + model_store.describe(models[i]) + "\n")


def copy_model():
    models = model_store.list_models()
    if not models:
        print("No models to copy.")
        return
    i = choose("Copy which model?", [f"{m['name']}  ({m['progress']['steps_trained']:,} steps, dataset: {m['dataset']['name']})"
                                     for m in models])
    if i is None:
        return
    name = models[i]["name"]
    new_name = ask_new_name("model", model_store.model_exists)
    if new_name is None:
        return
    print("Copying...")
    try:
        model_store.copy_model(name, new_name)
    except OSError as e:
        print(f"Copying failed: {e}")
        return
    print(f"Copied '{name}' to '{new_name}'.")


def delete_model():
    models = model_store.list_models()
    if not models:
        print("No models to delete.")
        return
    i = choose("Delete which model?", [m["name"] for m in models])
    if i is None:
        return
    name = models[i]["name"]
    if ask_yes_no(f"Permanently delete '{name}' and all its checkpoints?", default=False):
        model_store.delete_model(name)
        print(f"Deleted '{name}'.")


# ---------- Manage data ----------

def clean_raw_file():
    files = [f for f in datasets.list_raw_files() if not dialogues.is_dialogue_file(f)]  # those are converted
    if not files:
        print(f"No .txt files in {datasets.RAW_DIR}. Download a Project Gutenberg ebook (Plain Text UTF-8) and put it there.")
        return
    i = choose("Which file to clean?", files)
    if i is None:
        return

    out_path = os.path.join(datasets.PROCESSED_DIR, f"{files[i][:-4]}_processed.txt")
    if os.path.exists(out_path) and not ask_yes_no(
            f"{out_path} already exists (and may have manual edits). Overwrite it?", default=False):
        return
    try:
        out_path = datasets.clean_gutenberg_file(files[i])
    except ValueError as e:
        print(e)
        return
    print(f"Written to {out_path}")
    print("Tip: open it and remove anything that isn't the story (table of contents, notes, etc.) before building a dataset.")


def convert_dialogues():
    files = dialogues.list_dialogue_files()
    if not files:
        print(f"No conversation files in {datasets.RAW_DIR}. Put TinyDialogues .txt files or SODA .parquet files there:")
        print("  TinyDialogues: https://huggingface.co/datasets/styfeng/TinyDialogues (one file per child age "
              "in individual_age_data.zip, age 5 is closest to TinyStories)")
        print("  SODA: https://huggingface.co/datasets/allenai/soda (needs: pip install pyarrow)")
        return
    i = choose("Which file to convert?", files)
    if i is None:
        return
    filename = files[i]

    while True:
        output = ask("Name of the new file in data/processed", dialogues.default_output_name(filename))
        if datasets.is_valid_name(output):
            break
        print("  Only letters, numbers, - and _ please (max 50 characters).")
    out_path = os.path.join(datasets.PROCESSED_DIR, output + ".txt")
    if os.path.exists(out_path) and not ask_yes_no(f"{out_path} already exists. Overwrite it?", default=False):
        return

    tokenizer = None
    models = model_store.list_models()
    if models and ask_yes_no("Only keep conversations with characters a model knows? "
                             "(needed to fine-tune that model on them)", default=True):
        j = choose("Which model will you fine-tune?", [m["name"] for m in models])
        if j is None:
            return
        tokenizer = model_store.load_vocab(models[j]["name"])

    print("Converting (big files can take a few minutes)...")
    try:
        stats = dialogues.convert(filename, output, tokenizer, progress=print)
    except ValueError as e:
        print(e)
        return
    print(dialogues.summary(stats))
    print("Next: build a dataset from it ('Build a dataset from processed files'), then 'Fine-tune a model'.")


def build_dataset():
    files = datasets.list_processed_files()
    if not files:
        print(f"No .txt files in {datasets.PROCESSED_DIR}. Clean a raw file first, or put your own text files there.")
        return

    sizes = [os.path.getsize(os.path.join(datasets.PROCESSED_DIR, f)) for f in files]
    chosen = choose_many("Which files should be in the dataset?",
                         [f"{f}  ({s / 1e6:.2f} MB)" for f, s in zip(files, sizes)])
    if chosen is None:
        return

    name = ask_new_name("dataset", datasets.dataset_exists)
    if name is None:
        return

    clean = ask_yes_no("Clean up punctuation? (curly quotes and long dashes become plain \" ' -, "
                       "garbled characters like \u00e2\u20ac\u2122 are fixed; your files aren't changed)", default=True)

    kind = choose("How should the text be split into tokens?",
                  ["characters  one token per character (like the models so far)",
                   "BPE         tokens are pieces of words, learned from the text (shorter sequences, "
                   "so the model sees more text at once)"])
    if kind is None:
        return
    kind = ["char", "bpe"][kind]
    vocab_size = None
    if kind == "bpe":
        vocab_size = ask_number("How many tokens (vocab size)", config.bpe_vocab_size, min_value=257, max_value=65_536)

    print("Building (big files can take a few minutes)...")
    info = datasets.build_dataset(name, [files[i] for i in chosen], clean=clean, tokenizer=kind, vocab_size=vocab_size)
    tokens = f" ({info['tokens']:,} tokens, {info['characters'] / info['tokens']:.2f} characters per token)" \
        if kind == "bpe" else ""
    print(f"Built dataset '{name}': {info['characters']:,} characters{tokens}, {info['stories']:,} stories/files, "
          f"vocab size {info['vocab_size']}.")


def view_datasets():
    all_datasets = datasets.list_datasets()
    if not all_datasets:
        print("No datasets yet.")
        return
    models = model_store.list_models()
    print()
    print_table(
        ["Name", "Tokenizer", "Characters", "Tokens", "Stories", "Vocab", "Models", "Files"],
        [[d["name"], kind_of(d), f"{d['characters']:,}", f"{datasets.token_count(d):,}",
          f"{d['stories']:,}" if "stories" in d else "-", d["vocab_size"],
          sum(m["dataset"]["name"] == d["name"] for m in models),
          ", ".join(f.removesuffix(".txt").removesuffix("_processed") for f in d["files"])]
         for d in all_datasets])
    print()


def delete_dataset():
    all_datasets = datasets.list_datasets()
    if not all_datasets:
        print("No datasets to delete.")
        return
    i = choose("Delete which dataset?", [d["name"] for d in all_datasets])
    if i is None:
        return
    name = all_datasets[i]["name"]

    users = [m["name"] for m in model_store.list_models() if m["dataset"]["name"] == name]
    if users:
        print(f"These models were trained on '{name}': {', '.join(users)}")
        print("They can still generate text, but can't be trained further without it.")
    if ask_yes_no(f"Delete dataset '{name}'? (the files in {datasets.PROCESSED_DIR} are kept)", default=False):
        datasets.delete_dataset(name)
        print(f"Deleted '{name}'.")


def manage_data():
    actions = [
        ("Clean a Project Gutenberg file (data/raw -> data/processed)", clean_raw_file),
        ("Convert conversations (TinyDialogues or SODA) into chat stories (data/raw -> data/processed)",
         convert_dialogues),
        ("Build a dataset from processed files", build_dataset),
        ("View datasets", view_datasets),
        ("Delete a dataset", delete_dataset),
    ]
    while True:
        print("\n--- Manage data ---")
        i = choose("Choose an option", [label for label, _ in actions])
        if i is None:
            return
        actions[i][1]()


# ---------- Main menu ----------

MENU = [
    ("Generate text with a model", generate_text),
    ("Chat with a model", chat),
    ("Train a new model", train_new_model),
    ("Continue training a model", continue_training),
    ("Fine-tune a model on another dataset (e.g. conversations for chat)", fine_tune),
    ("View models", view_models),
    ("Manage data (clean files, build datasets)", manage_data),
    ("Copy a model", copy_model),
    ("Delete a model", delete_model),
]


def main():
    print("Character-level Transformer")
    print(f"Device: {model_store.get_device()}")
    if not datasets.list_datasets():
        print("\nFirst time? Go to 'Manage data' to build a dataset, then 'Train a new model'.")

    while True:
        print("\n=== Main menu ===")
        for n, (label, _) in enumerate(MENU, 1):
            print(f"  {n}. {label}")
        print("  0. Quit")
        choice = input("Choose an option: ").strip()

        if choice == "0":
            return
        if not (choice.isdigit() and 1 <= int(choice) <= len(MENU)):
            print("Please enter one of the numbers above.")
            continue

        try:
            MENU[int(choice) - 1][1]()
        except KeyboardInterrupt:
            # Ctrl+C inside an option goes back to the menu (training handles it itself and saves first)
            print("\nCancelled.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
    print("\nBye!")
