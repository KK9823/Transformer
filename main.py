import torch

from models.transformer import Transformer
from utils.CharTokenizer import load_tokenizer
import config

# Load the saved vocab (data/vocab.json) so the char -> id mapping matches training
tokenizer = load_tokenizer()


model = Transformer(
    tokenizer.vocab_size(),
    config.d_model,
    config.n_heads,
    config.n_layers,
    config.block_size
)

model.load_state_dict(torch.load("model.pt", map_location=config.device))
model.eval()
model.to(config.device)

while True:
    prompt = input("Enter prompt: ")
    if not prompt:
        print("The prompt can't be empty.")
        continue

    # The model only knows the chars it was trained on
    unknown = sorted(set(ch for ch in prompt if ch not in tokenizer.stoi))
    if unknown:
        print(f"These characters aren't in the training data, please remove them: {' '.join(unknown)}")
        continue

    try:
        length = int(input("Enter length of the output (characters): "))
    except ValueError:
        print("Please enter a whole number.")
        continue
    if length < 1:
        print("Please enter a number greater than 0.")
        continue

    # idx : (1, prompt length)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(config.device)

    idx = model.generate(idx, length, temperature=config.temperature, top_k=config.top_k)

    output_text = tokenizer.decode(idx[0].tolist())
    print(output_text)
