import torch
import sys
import os
import time
import math

# Add project root
sys.path.append(os.path.abspath(".."))

from tokenizer.tokenizer import Tokenizer
from dataset import split_into_sentences, SentenceDataset
from models.sentenceembedding import Embedding, EmbeddingConfig
from torch.utils.data import DataLoader


# =========================================================
# Device
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}\n")

torch.manual_seed(1337)
if device == "cuda":
    torch.cuda.manual_seed(1337)


# =========================================================
# Load Tokenizer
# =========================================================
tokenizer = Tokenizer()
tokenizer.load("../tokenizer.json")

vocab_size = len(tokenizer.vocab)
print(f"Tokenizer loaded. vocab_size = {vocab_size}")


# =========================================================
# Load Dataset
# =========================================================
mode = "train"   # change to "eval" or "test" later

dataset_paths = {
    "train": "../datasets/wiki.train.tokens",
    "eval":  "../datasets/wiki.valid.tokens",
    "test":  "../datasets/wiki.test.tokens",
}

def load_dataset(path, tokenizer, block_size=256):
    print(f"Loading dataset: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    sents = split_into_sentences(text)
    print(f"Loaded {len(sents)} sentences")
    return SentenceDataset(sents, tokenizer, block_size)


if mode not in dataset_paths:
    raise ValueError("Mode must be train/eval/test")

block_size = 256
batch_size = 32

dataset = load_dataset(dataset_paths[mode], tokenizer, block_size)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=(mode == "train"),
    num_workers=2
)

print("\n=== DATASET READY ===\n")


# =========================================================
# Model Initialization
# =========================================================
torch.set_float32_matmul_precision("high")

config = EmbeddingConfig()
config.vocab_size = vocab_size

model = Embedding(config).to(device)

# TRY compile — if failure, it falls back automatically
try:
    model = torch.compile(model, backend="aot_eager", mode="reduce-overhead")
    print("torch.compile enabled.")
except Exception as e:
    print("torch.compile FAILED. Running without compile.\n", e)

print(f"Model initialized with vocab_size={config.vocab_size}")
print(f"Total trainable params: {model.get_num_parameters():,}\n")


# =========================================================
# Optimizer + Scheduler
# =========================================================
optimizer = model.configure_optimizers(
    weight_decay=0.1,
    learning_rate=6e-4,
    device=device,
)

max_lr = 6e-4
min_lr = 6e-5
warmup_steps = 500
max_steps = 10000


def get_lr(it):
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    if it > max_steps:
        return min_lr

    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


# =========================================================
# Contrastive Loss (SimCSE)
# =========================================================
def contrastive_loss(emb):
    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    sim = emb @ emb.T  # (B, B)
    labels = torch.arange(sim.size(0), device=device)
    loss = torch.nn.functional.cross_entropy(sim / 0.1, labels)
    return loss


# =========================================================
# Training Loop
# =========================================================
grad_accum = 4
step = 0

print("\n==== STARTING TRAINING =====\n")

loader_iter = iter(loader)

while step < max_steps:
    t0 = time.time()
    optimizer.zero_grad()
    loss_acc = 0.0

    for _ in range(grad_accum):

        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            emb = model(input_ids, attention_mask)
            loss = contrastive_loss(emb)

        loss = loss / grad_accum
        loss_acc += loss.item()
        loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    lr = get_lr(step)
    for g in optimizer.param_groups:
        g["lr"] = lr

    optimizer.step()

    dt = (time.time() - t0) * 1000
    print(f"step {step:05d} | loss={loss_acc:.4f} | lr={lr:.6f} | {dt:.1f}ms")

    step += 1


# =========================================================
# Save Model
# =========================================================
torch.save(model.state_dict(), "embed_model.pt")
print("\n======== TRAINING COMPLETE ========")
print("Saved model to embed_model.pt")
