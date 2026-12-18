# Run this script to clean raw .txt files downloaded from gutenberg.org
# Note: Most files will usually have table of contents and stuff even after the start (or before the end too)
#       You will have to get rid of those lines manually

import os
import sys

print("Do not need to include the raw/ and .txt. Just enter the name of the file only")
filename = input("Enter filename to clean: ")

if filename.endswith(".txt"):
    filename = filename[:-4]

if filename.startswith("raw/"):
    filename = filename[4:]

path = f"data/raw/{filename}.txt"
if not os.path.exists(path):
    sys.exit(f"Could not find {path}")

with open(path, "r", encoding="utf-8") as f:
    lines = f.read().splitlines()

# Find the Project Gutenberg start and end markers
start = next((i for i, line in enumerate(lines) if line.startswith("*** START")), None)
end = next((i for i, line in enumerate(lines) if line.startswith("*** END")), None)

if start is None or end is None or end <= start:
    sys.exit(f"Could not find the '*** START' and '*** END' marker lines in {path}. "
             "Is it a Project Gutenberg file? Otherwise clean it manually and put it in data/processed.")

lines = lines[start + 1:end]  # Keep only what's between the markers

with open(f"data/processed/{filename}_processed.txt", "w", encoding="utf-8") as outfile:
    outfile.write("\n".join(lines))

print(f"Written to data/processed/{filename}_processed.txt")
