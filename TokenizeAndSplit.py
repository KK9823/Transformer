from utils.CharTokenizer import CharTokenizer
import torch

with open("data/combined.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Tokenize the text
tokenizer = CharTokenizer(text)
tokenizer.save("data/vocab.json")                  # Save the vocab so training and generation use the same mapping
print(f"Vocab size: {tokenizer.vocab_size()}")
ids = tokenizer.encode(text)

# Store the ids in the smallest type that fits (uint8 holds up to 256 different chars)
# This makes data.pt 8x smaller than int64; get_batch converts back to long for the model
dtype = torch.uint8 if tokenizer.vocab_size() <= 256 else torch.int16
data = torch.tensor(ids, dtype=dtype)

torch.save(data, "data/data.pt")
print(f"Saved {len(data):,} tokens to data/data.pt")
