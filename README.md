Transformer project in progress...

A character-level transformer (GPT-style) language model built from scratch with PyTorch.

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

How to use
- Everything is done from one script: run "python main.py" and pick an option from the menu
  - In any menu, press Enter on an empty answer to go back. Ctrl+C cancels what you are doing (or quits from the main menu)
- Main menu options
  1. Generate text with a model: pick a trained model, then type a prompt that the model will continue (Ex: "Once upon a time", "I woke up and found", etc.) and how many characters to generate
  2. Chat with a model: talk to a character in a story (see "Chat mode" below)
  3. Train a new model: pick a dataset, give the model a name, pick a size and start training
  4. Continue training a model: carry on from where a model stopped, or train a finished model for extra steps
  5. View models: a table of all your models, and the full details (dataset, hyperparameters, training progress) of each one
  6. Manage data: clean Project Gutenberg files and build/view/delete datasets
  7. Delete a model

Installing
- pip install -r requirements.txt (PyTorch, Gradio for the GUI, pandas)
- For an Nvidia GPU, install the CUDA version of PyTorch from pytorch.org first, pip installs the CPU-only version by default

Graphical interface (GUI)
- Run "python gui.py" and it opens in your browser
- It can do everything the menu can, in 5 tabs: Generate, Chat, Train, Models and Data. Both use the same saved models and datasets
- Temperature, top k and length are sliders (the defaults come from config.py)
- The Data tab can also upload .txt files into data/raw or data/processed
- The Models tab shows a chart of each model's train and val loss over its whole training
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
  - If you have an Nvidia GPU but it says "Device: cpu", you have the CPU-only version of PyTorch installed. Install the CUDA version from pytorch.org

How models are stored
- Each model has its own folder: saved_models/<name>/
  - info.json: the hyperparameters, training settings, the dataset it was trained on (and which files were in it) and training progress (steps, best val loss) and the loss history (train and val loss at every evaluation, used for the charts in the GUI)
  - vocab.json: the characters the model knows (a copy from the dataset, so the model still works if the dataset is changed or deleted)
  - latest.pt: the most recent weights and optimizer state, used to continue training
  - best.pt: the weights with the lowest val loss so far, used for generating text. Because of this, overfitting late in training can't ruin your model
- A model can only continue training on the dataset it was created with. If that dataset is deleted (or rebuilt with different characters) the model can still generate text but can't be trained further

How do I change the training data?
- If you are getting ebooks from project gutenberg, download the "Plain Text UTF-8" version and put it into data/raw (or upload it in the GUI's Data tab)
  - Then in main.py choose "Manage data" > "Clean a Project Gutenberg file". It keeps only the book text and writes it to data/processed
  - Most books still have a table of contents and stuff after the start (or before the end too). Open the file in data/processed and remove those lines manually
- Otherwise, clean the file yourself so that it only contains the text that should be used to train, and put it into data/processed
- Then choose "Manage data" > "Build a dataset from processed files", pick which files to include and name the dataset
  - Each dataset is saved in data/datasets/<name>/ (data.bin, boundaries.pt, vocab.json, info.json)
  - You can have as many datasets as you want, and pick one each time you create a model
  - It asks whether to clean up punctuation (recommended): curly quotes and long dashes (“ ” ‘ ’ – — …) become the plain keyboard versions (" ' - ...), invisible characters are removed, and garbled characters like â€™ are fixed. Otherwise the model has to learn two versions of every quote. Your files in data/processed aren't changed
  - Big files (like TinyStories, ~1.9 GB) work too. Building is done in pieces and training reads the data from disk as needed, so they don't have to fit in RAM. Building TinyStories takes about 2 minutes

Chat mode
- The model only knows how to continue stories, so a chat is written as a story where two characters talk. Your messages become one character's lines and the model writes the other character's replies:
    Tom and Lily were best friends. One day, they were playing in the park.
    Tom asked, "Do you want to play?"
    Lily said, "   <- the model continues from here, and its reply ends at the closing quote
- When you start a chat you pick both characters' names and the opening line (Enter keeps the defaults from config.py)
- Commands while chatting: /story shows the story text the model sees, /retry gets a new reply to your last message, /reset starts over, Enter on an empty message goes back to the menu
- It works best with a model trained on stories with lots of dialogue, like TinyStories
- The model only sees its last block_size characters, so with block_size 128 it forgets everything except the last line or two. For chatting, create a model with "custom" size and a bigger block_size (e.g. 512)
- It is still a story model: it answers like a character in a children's story, not like an assistant. It doesn't know facts and doesn't follow instructions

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
- utils/: tokenizer, batching, datasets, saving/loading models, training loop, menu prompts
- data/raw, data/processed: the ebooks, before and after cleaning

Credits:
- Project Gutenberg for ebook files (training data)
- Books
  - Winds of rebellion : In the dungeon of the prison ship by Ernest Haycox
  - Pride and Prejudice by Jane Austen
  - Moby Dick; Or, The Whale by Herman Melville
  - The Odyssey by Homer
  - A Room with a View by E. M. Forster
- TinyStories dataset by Ronen Eldan and Yuanzhi Li ("TinyStories: How Small Can Language Models Be and Still Speak Coherent English?", 2023)
