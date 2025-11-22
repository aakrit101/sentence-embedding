## Helper functions
import json
import unicodedata

def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids)-1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


class Tokenizer:
    def __init__(self):
        self.merges = []            # ordered list of pairs: [(p0,p1), ...]
        self.merges_to_id = {}      # pair -> new token id
        self.vocab = {}             # id -> bytes
        self.special_tokens = {}    # will be added AFTER training

    # -------------------------------------------------------------
    # Build vocab from merges + special tokens
    # -------------------------------------------------------------
    def _build_vocab(self):
        vocab = {i: bytes([i]) for i in range(256)}    # base 256 byte tokens
        
        # build merged tokens
        for (a, b), idx in self.merges_to_id.items():
            vocab[idx] = vocab[a] + vocab[b]

        # add special tokens
        for tok, idx in self.special_tokens.items():
            vocab[idx] = tok.encode("utf-8")

        return vocab

    # -------------------------------------------------------------
    # Train tokenizer on raw TEXT STRING, NOT file
    # -------------------------------------------------------------
    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)

        merges = []
        merges_to_id = {}
        vocab = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break

            # most frequent pair
            pair = max(stats, key=stats.get)
            new_id = 256 + i

            ids = merge(ids, pair, new_id)
            merges.append(pair)
            merges_to_id[pair] = new_id

            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]

            if verbose and i % 500 == 0:
                print(f"Merge {i}: {pair}")

        # Save merges
        self.merges = merges
        self.merges_to_id = merges_to_id

        # -------------------------------------------------
        # Add special tokens AFTER all merges
        # -------------------------------------------------
        pad_id = 256 + num_merges
        cls_id = 256 + num_merges + 1

        self.special_tokens = {
            "<pad>": pad_id,
            "<cls>": cls_id
        }

        vocab[pad_id] = b"<pad>"
        vocab[cls_id] = b"<cls>"

        self.vocab = vocab

    # -------------------------------------------------------------
    # Encode text → token ids
    # -------------------------------------------------------------
    def encode(self, text):
        ids = list(text.encode("utf-8"))

        # apply merges in the trained order
        for pair in self.merges:
            if pair in self.merges_to_id:
                new_id = self.merges_to_id[pair]
                ids = merge(ids, pair, new_id)

        return ids

    # -------------------------------------------------------------
    # Decode token ids → text
    # -------------------------------------------------------------
    def decode(self, ids):
        byte_seq = b"".join(self.vocab[i] for i in ids)
        return byte_seq.decode("utf-8", errors="replace")

    # -------------------------------------------------------------
    # Save tokenizer state
    # -------------------------------------------------------------
    def save(self, path):
        data = {
            "merges": self.merges,
            "merges_to_id": {str(k): v for k, v in self.merges_to_id.items()},
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    # -------------------------------------------------------------
    # Load tokenizer state
    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # merges were saved as lists → convert back to tuples
        self.merges = [tuple(pair) for pair in data["merges"]]

        # convert merges_to_id keys back to tuples
        merges_to_id = {}
        for k, v in data["merges_to_id"].items():
            a, b = k.strip("() ").split(",")
            merges_to_id[(int(a), int(b))] = v

        self.merges_to_id = merges_to_id
        self.special_tokens = data["special_tokens"]

        # rebuild vocab
        self.vocab = self._build_vocab()

