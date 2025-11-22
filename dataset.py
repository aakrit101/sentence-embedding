import torch
from torch.utils.data import Dataset
import spacy

# ---------------------------------------
# Load SpaCy (SAFE FOR LARGE WIKI FILES)
# ---------------------------------------

# Increase max allowed text length (default = 1,000,000)
# Your wiki file is ~10,780,000 chars → must raise limit.
nlp = spacy.load(
    "en_core_web_sm",
    disable=["ner", "parser", "tagger", "tok2vec", "lemmatizer"]
)
nlp.max_length = 20_000_000  # allow up to 20 million characters

# Enable ONLY sentence boundary detection
nlp.enable_pipe("senter")


# ---------------------------------------
# Sentence Splitter (Memory Safe)
# ---------------------------------------

def split_into_sentences(text):
    """
    Wikipedia files are VERY large.
    Instead of passing the whole file at once,
    we split by newline to reduce memory pressure.
    """
    sentences = []

    # Split text in chunks to avoid SpaCy memory spike
    for chunk in text.split("\n"):
        chunk = chunk.strip()
        if len(chunk) < 5:
            continue

        doc = nlp(chunk)
        for sent in doc.sents:
            s = sent.text.strip()
            if len(s) > 5:
                sentences.append(s)

    return sentences


# ---------------------------------------
# Dataset Class
# ---------------------------------------

class SentenceDataset(Dataset):
    def __init__(self, texts, tokenizer, block_size=256):
        self.texts = texts
        self.tokenizer = tokenizer
        self.block_size = block_size

        self.pad_id = tokenizer.special_tokens.get("<pad>")
        if self.pad_id is None:
            raise ValueError("Tokenizer missing <pad> token!")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        ids = self.tokenizer.encode(text)

        # Avoid empty sequences
        if len(ids) == 0:
            ids = [self.pad_id]

        # Truncate
        ids = ids[:self.block_size]

        # Pad
        pad_len = self.block_size - len(ids)
        input_ids = ids + [self.pad_id] * pad_len

        # Attention mask
        attention_mask = [1] * len(ids) + [0] * pad_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
