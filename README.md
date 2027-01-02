Transformer project in progress...

A transformer (GPT-style) language model built from scratch with PyTorch. It reads text one character at a time, or in BPE tokens (pieces of words), see "Tokenizers" below.

Steps
- Gather and process training data (Done)
- Work on tokenizing the characters (Done)
- Embedding + Positional Layer (Done)
- Attention Layer (Done)
- Feed forward network + transformer block (Done)
- Transformer class (Done)
- Write training scripts and start training the model (Done)
- One menu for everything, named models and datasets (Done)
- Start Tweaking Hyperparameters for better performance (In progress)
- BPE tokenizer: tokens are pieces of words instead of characters (In progress: datasets, training and generation work, fine-tuning doesn't yet)

How to use
- Everything is done from one script: run "python main.py" and pick an option from the menu
  - In any menu, press Enter on an empty answer to go back. Ctrl+C cancels what you are doing (or quits from the main menu)
- Main menu options
  1. Generate text with a model: pick a trained model, then type a prompt that the model will continue (Ex: "Once upon a time", "I woke up and found", etc.) and how many characters (or tokens, for a BPE model) to generate
  2. Chat with a model: talk to a character in a story (see "Chat mode" below)
  3. Train a new model: pick a dataset, give the model a name, pick a size and start training
  4. Continue training a model: carry on from where a model stopped, or train a finished model for extra steps
  5. Fine-tune a model on another dataset: train an already trained model further on other text, e.g. conversations so it chats better (see "Fine-tuning for chat" below)
  6. View models: a table of all your models, and the full details (dataset, hyperparameters, training progress) of each one
  7. Manage data: clean Project Gutenberg files, convert conversation datasets and build/view/delete datasets
  8. Copy a model: make an independent copy under a new name (Ex: to train the copy further while keeping the original)
  9. Delete a model

Installing
- pip install -r requirements.txt (PyTorch, Gradio for the GUI, pandas, pyarrow for reading SODA files)
- For an Nvidia GPU, pip installs the CPU-only version of PyTorch by default. After installing the requirements, replace it with the CUDA version:
  - pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu126
  - cu126 (CUDA 12.6) works with Nvidia drivers that support CUDA 12.6 or newer. Run nvidia-smi to see which CUDA version your driver supports (top right). Newer builds such as cu130 need a newer driver, see pytorch.org for the full list
  - Check it worked: python -c "import torch; print(torch.__version__, torch.cuda.is_available())" should print a version ending in +cu126 and True
  - On Windows, if the install fails with "filename too long", turn on long paths (run in an admin PowerShell, then retry): New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
  - If a retry then fails with "no RECORD file was found for torch", delete the leftover torch-...dist-info folder in .venv/Lib/site-packages and try again

Graphical interface (GUI)
- Run "python gui.py" and it opens in your browser
- It can do everything the menu can, in 5 tabs: Generate, Chat, Train, Models and Data. Both use the same saved models and datasets
- Temperature, top k and length are sliders (the defaults come from config.py)
- The Data tab can also upload .txt files into data/raw or data/processed (and SODA .parquet files into data/raw), and convert conversation datasets
- The Train tab can also fine-tune a model on another dataset
- The Models tab shows a chart of each model's train and val loss over its whole training, and can copy or delete models (a model can't be copied while it is training)
- Training runs in the background with a live log and loss chart, so you can generate or chat while a model trains. "Stop and save" works like Ctrl+C. Only one model can train at a time
- Ctrl+C in the terminal closes the GUI (a running training is saved first)

First time setup
- Datasets and trained models aren't stored in git, so you have to build a dataset first
- Run main.py, choose "Manage data" > "Build a dataset from processed files", enter "all" and give it a name (Ex: classics)
- Then go back and choose "Train a new model"

Training
- When creating a model you pick a size preset (small, medium or large, with the amount of parameters shown) or "custom" to enter every hyperparameter and training setting yourself
  - The presets and default settings are in config.py. Changing config.py only affects models you create afterwards, because each model saves its own settings
- You can stop training at any time with a keyboard interrupt (Ctrl+C or press the red square if its in pycharm because that counts as a keyboard interrupt). The model is saved and you go back to the menu. Use "Continue training a model" to pick up from where it stopped
- Every eval_interval steps it prints the train and val loss (averaged over eval_iters batches) and saves the model. If val loss goes up while train loss keeps going down, the model is overfitting
- Training uses a learning rate warmup (warmup_steps) and then slowly lowers it to min_lr by max_steps. If you train a finished model for extra steps, those steps use min_lr
- The device is picked automatically (device = "auto" in config.py): an Nvidia GPU if PyTorch can use one, then Apple Silicon, then the CPU. Training on a CPU is very slow
  - If you have an Nvidia GPU but it says "Device: cpu", you have the CPU-only version of PyTorch installed. Install the CUDA version (see Installing above)

How models are stored
- Each model has its own folder: saved_models/<name>/
  - info.json: the hyperparameters, training settings, the dataset it was trained on (and which files were in it) and training progress (steps, best val loss) and the loss history (train and val loss at every evaluation, used for the charts in the GUI)
  - vocab.json: the model's tokenizer: the characters it knows, or the learned BPE merges (a copy from the dataset, so the model still works if the dataset is changed or deleted)
  - info.json also says which tokenizer the model uses ("tokenizer": "char" or "bpe"). Models made before BPE existed don't have it and are char models
  - latest.pt: the most recent weights and optimizer state, used to continue training
  - best.pt: the weights with the lowest val loss so far, used for generating text. Because of this, overfitting late in training can't ruin your model
- A model can only continue training on the dataset it was created with. If that dataset is deleted (or rebuilt with different characters) the model can still generate text but can't be trained further

Tokenizers
- When you build a dataset you pick how its text is split into tokens. A model uses the tokenizer of the dataset it was created with
  - characters: one token per character (every model before BPE). The vocab is every character in the text, usually 100-200
  - BPE (byte pair encoding): tokens are pieces of words. It starts with the 256 bytes of UTF-8 text and learns the pairs that come up most often ("h"+"e", " t"+"he" ...) until the vocab is full (4096 by default, bpe_vocab_size in config.py). Common words become one token (" Lily", " said"), rare ones are written with a few pieces (" pup"+"py"). No character is ever unknown
- Why BPE: each token carries about 4 characters of TinyStories (about 3 for old books), so the same block_size lets the model see about 4 times more text, and it doesn't have to spend its capacity on spelling. Training on the same amount of text needs about 4 times fewer steps. The output layer is bigger (one score per token), so each step is a bit slower and uses more GPU memory
- The merges are learned from about 20 MB of the text (bpe_sample_chars in config.py), taken from all over it. For TinyStories that takes a second, encoding all 1.9 GB takes a few minutes
- For a BPE model, block_size, the generation length and the chat reply length are counted in tokens instead of characters
- Loss: a BPE model's loss is per token, so it is much higher than a char model's. The model details also show it per character (loss per token / characters per token), which can be compared with a char model's loss
- Not yet: fine-tuning a BPE model, or fine-tuning on a BPE dataset. A model also can't switch tokenizers, you have to create a new model
- To see what the learned tokens are, open the dataset's vocab.json: "tokens" lists them in the order they were learned

How do I change the training data?
- If you are getting ebooks from project gutenberg, download the "Plain Text UTF-8" version and put it into data/raw (or upload it in the GUI's Data tab)
  - Then in main.py choose "Manage data" > "Clean a Project Gutenberg file". It keeps only the book text and writes it to data/processed
  - Most books still have a table of contents and stuff after the start (or before the end too). Open the file in data/processed and remove those lines manually
- Otherwise, clean the file yourself so that it only contains the text that should be used to train, and put it into data/processed
- Then choose "Manage data" > "Build a dataset from processed files", pick which files to include and name the dataset
  - Each dataset is saved in data/datasets/<name>/ (data.bin, boundaries.pt, vocab.json, info.json)
  - You can have as many datasets as you want, and pick one each time you create a model
  - It asks whether to clean up punctuation (recommended): curly quotes and long dashes (“ ” ‘ ’ – — …) become the plain keyboard versions (" ' - ...), invisible characters are removed, and garbled characters like â€™ are fixed. Otherwise the model has to learn two versions of every quote. Your files in data/processed aren't changed
  - It also asks which tokenizer to use: characters or BPE (see "Tokenizers" above)
  - Big files (like TinyStories, ~1.9 GB) work too. Building is done in pieces and training reads the data from disk as needed, so they don't have to fit in RAM. Building TinyStories takes about 2 minutes

Chat mode
- The model only knows how to continue stories, so a chat is written as a story where two characters talk. Your messages become one character's lines and the model writes the other character's replies:
    Tom and Lily were talking.
    Tom asked, "Do you want to play?"
    Lily said, "   <- the model continues from here, and its reply ends at the closing quote
- When you start a chat you pick both characters' names and the opening line (Enter keeps the defaults from config.py)
- The default opening, "{user} and {bot} were talking.", is the same one converted conversations start with, so a fine-tuned model recognises it. A story-style opening pulls the model back into telling a story
- Chat uses its own temperature (0.5) and top k (20) from config.py, lower than for generating stories, so replies stay closer to the conversation. In the GUI they are sliders
- Commands while chatting: /story shows the story text the model sees, /retry gets a new reply to your last message, /reset starts over, Enter on an empty message goes back to the menu
- It works best with a model trained on stories with lots of dialogue, like TinyStories
- The model only sees its last block_size characters, so with block_size 128 it forgets everything except the last line or two. For chatting, create a model with "custom" size and a bigger block_size (e.g. 512)
- It is still a story model: it answers like a character in a children's story, not like an assistant. It doesn't know facts and doesn't follow instructions

Fine-tuning for chat
- Chat mode writes the conversation as a story (see "Chat mode" above), so a model chats better after it is fine-tuned on conversations written the same way
- 1. Get conversations and put them in data/raw (or upload them in the GUI's Data tab)
  - TinyDialogues (https://huggingface.co/datasets/styfeng/TinyDialogues): conversations with children, written with simple words. individual_age_data.zip has a file for each child age (tinydialogue_age-2_train.txt, age-5, age-10, age-15). Age 5 is the closest to TinyStories: 96% of its words are among the ~3,000 most common TinyStories words, age 10 has 92%
  - SODA (https://huggingface.co/datasets/allenai/soda): 1.2 million everyday conversations between named people, each with a short story about them. The words are harder (87%). train.parquet is big (~690 MB), valid.parquet (~80 MB, 146k conversations) is a good start
- 2. "Manage data" > "Convert conversations": each conversation becomes a short story in data/processed:
    Lily and Mom were talking.
    Mom asked, "Do you want to paint with me?"
    Lily said, "Yes! Can I use the blue one?"
  - TinyDialogues speakers are roles like "Child" or "Babysitter", they get names instead (Mom, Dad, Grandma and Grandpa are kept). Stage directions like *giggles* and narration lines are left out. SODA's story becomes the opening line
  - Pick the model you will fine-tune: conversations with characters it doesn't know (emoji, rare symbols) are left out. A model can't learn new characters, so the dataset may only use the ones it already has
- 3. Build a dataset from the converted file
- 4. "Fine-tune a model": pick the model and the dataset. By default it fine-tunes a copy, so the original stays as it is
  - It uses a lower learning rate than normal training (config.FINETUNE) so the model adjusts instead of forgetting everything it learned. It warms up and then decays to a tenth of it
  - The loss on the new data is measured before the first step, so you can see how much it improves. The best val loss starts over, because a loss on new data can't be compared with the old one
  - It shows how many steps one pass over the dataset takes. A few passes is usually enough, more and it starts to memorize the conversations (val loss goes up)
- Fine-tuning doesn't change how much the model remembers: a model with block_size 128 still only sees about the last line or two of the chat. For longer memory, train a new model with a bigger block_size first

Stories and <|endoftext|>
- "<|endoftext|>" marks the end of a story (TinyStories uses it between every story). It is turned into one special end-of-story token instead of 13 separate characters
- When files are combined into a dataset, an end-of-story token is also put between files
- The data is split into training (90%) and validation (10%) in chunks of whole stories, so a story is never split between the two. Long texts without any <|endoftext|> inside (like a whole book) are cut into ~10,000 character chunks instead
- Training windows can run from the end of one story into the next one (with the end-of-story token between them), so the model learns how stories end and new ones start
- When generating, the model stops by itself if it ends the story (it prints "[The model ended the story here]"). You can also type <|endoftext|> in a prompt to start a fresh story

Project layout
- main.py: the menu
- config.py: size presets and default settings
- models/: the transformer (embeddings, attention, transformer block, full model)
- utils/: tokenizer, batching, datasets, conversation converter, saving/loading models, training and fine-tuning, chat, menu prompts
- data/raw, data/processed: the ebooks, before and after cleaning

Credits:
- Project Gutenberg for ebook files (training data)
- Books
  - Winds of rebellion : In the dungeon of the prison ship by Ernest Haycox
  - Pride and Prejudice by Jane Austen
  - Moby Dick; Or, The Whale by Herman Melville
  - The Odyssey by Homer
  - A Room with a View by E. M. Forster
- TinyDialogues dataset by Steven Y. Feng, Noah D. Goodman and Michael C. Frank ("Is Child-Directed Speech Effective Training Data for Language Models?", 2024), MIT license
- SODA dataset by Hyunwoo Kim et al. ("SODA: Million-scale Dialogue Distillation with Social Commonsense Contextualization", 2023), CC BY 4.0
- TinyStories dataset by Ronen Eldan and Yuanzhi Li ("TinyStories: How Small Can Language Models Be and Still Speak Coherent English?", 2023)
