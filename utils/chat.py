# Chat mode: the model only knows how to continue stories, so a conversation is written as a story
# where two characters talk. Your messages are one character's lines and the model writes the other's:
#
#   Tom and Lily were best friends. One day, they were playing in the park.
#   Tom asked, "Do you want to play?"
#   Lily said, "                 <- the model continues from here, the reply ends at the closing quote

import torch

import config
from utils.CharTokenizer import EOT
from utils.datasets import clean_punctuation

SENTENCE_ENDS = ".!?"


class Conversation:
    def __init__(self, user_name, bot_name, opening):
        self.user_name = user_name
        self.bot_name = bot_name
        self.opening = opening
        self.turns = []  # list of (speaker name, what they said)

    @staticmethod
    def line(speaker, text):
        verb = "asked" if text.rstrip().endswith("?") else "said"
        return f'{speaker} {verb}, "{text}"'

    def story(self):
        """The whole conversation as story text."""
        return "\n".join([self.opening] + [self.line(s, t) for s, t in self.turns])

    def prompt(self, max_length, measure=len):
        """The text given to the model: the opening and as many of the most recent turns as fit in
        max_length (the model's block_size), followed by the start of the reply. Older turns are dropped
        whole instead of being cut in the middle.
        measure(text): the length of a line in tokens (len, so characters, for a char model)."""
        reply_start = f'{self.bot_name} said, "'
        lines = [self.line(s, t) for s, t in self.turns]

        kept = []
        used = measure(reply_start)
        for line in reversed(lines):
            if used + measure(line) + 1 > max_length and kept:
                break
            kept.insert(0, line)
            used += measure(line) + 1

        # Keep the opening too if there is room, it tells the model who is talking
        if used + measure(self.opening) + 1 <= max_length:
            kept.insert(0, self.opening)
        return "\n".join(kept + [reply_start])


def clean_message(text):
    """Make a typed message fit the story format."""
    text = clean_punctuation(text).strip()
    return text.replace('"', "'")  # a " would end the quote early


def chat_stop_tokens(tokenizer):
    """The reply ends at a closing quote, a new line or the end of the story.
    With BPE a quote can be part of a bigger token (like !"), so every token that contains one stops it."""
    return [i for i in range(tokenizer.vocab_size())
            if i == tokenizer.eot_id or '"' in tokenizer.decode([i]) or "\n" in tokenizer.decode([i])]


def generate_reply(model, tokenizer, conversation, device, attempts=3,
                   temperature=None, top_k=None, max_reply=None):
    """The model's next line. If it gives an empty reply (closes the quote straight away), try again.
    temperature, top_k and max_reply default to the chat values in config.py."""
    settings = (config.chat_temperature if temperature is None else temperature,
                config.chat_top_k if top_k is None else top_k,
                config.chat_max_reply if max_reply is None else max_reply)
    for _ in range(attempts):
        reply = _sample_reply(model, tokenizer, conversation, device, *settings)
        if reply:
            return reply
    return "..."


def _sample_reply(model, tokenizer, conversation, device, temperature, top_k, max_reply):
    measure = len if tokenizer.kind == "char" else (lambda text: len(tokenizer.encode(text)))
    prompt = conversation.prompt(model.block_size, measure)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
    out = model.generate(idx, max_reply, temperature=temperature, top_k=top_k,
                         stop_token=chat_stop_tokens(tokenizer))
    text = tokenizer.decode(out[0, idx.size(1):].tolist())
    # The reply is the text up to the first quote, new line or end of the story
    ends = [i for i in (text.find('"'), text.find("\n"), text.find(EOT)) if i >= 0]
    end = min(ends) if ends else len(text)
    finished = end < len(text) and text[end] == '"'
    reply = text[:end]

    if finished:
        reply = reply.rstrip()
        # Stories often write "Let's go," said Tom. so the line can end with a comma
        if reply.endswith(","):
            reply = reply[:-1] + "."
    else:
        # The model didn't close the quote: cut the reply after its last full sentence
        reply = reply.strip()
        last_end = max(reply.rfind(ch) for ch in SENTENCE_ENDS)
        if last_end > 0:
            reply = reply[:last_end + 1]

    return reply.strip()
