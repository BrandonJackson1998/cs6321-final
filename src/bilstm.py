"""BiLSTM decade classifier (PyTorch), with GloVe or randomly initialized embeddings.

Architecture: embedding (100d) -> 1-layer BiLSTM (128 per direction)
-> concat(max-pool, mean-pool) over time -> dropout -> linear (14 decades).
Early stopping on validation accuracy.

Usage:
  python src/bilstm.py                  # GloVe init, full text
  python src/bilstm.py --embeddings random
  python src/bilstm.py --column style_only   # any column from variants_*.csv
"""
import argparse
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from evaluate import score
from text_utils import tokenize
from train_utils import ROOT, finish, fit, get_device, load_splits, seed_everything

GLOVE = ROOT / "data/raw/glove/glove.6B.100d.txt"
PAD, UNK = 0, 1
MAX_LEN = 90


def build_vocab(docs, min_count=2):
    counts = Counter(t for toks in docs for t in toks)
    itos = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_count)
    return {w: i for i, w in enumerate(itos)}


def encode(docs, stoi):
    X = np.zeros((len(docs), MAX_LEN), dtype=np.int64)
    for i, toks in enumerate(docs):
        ids = [stoi.get(t, UNK) for t in toks[:MAX_LEN]]
        X[i, :len(ids)] = ids
    return torch.from_numpy(X)


def glove_matrix(stoi, dim=100, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(0, 0.1, (len(stoi), dim)).astype(np.float32)
    E[PAD] = 0
    found = 0
    with open(GLOVE, encoding="utf8") as f:
        for line in f:
            w, *vec = line.rstrip().split(" ")
            if w in stoi:
                E[stoi[w]] = np.asarray(vec, dtype=np.float32)
                found += 1
    return torch.from_numpy(E), found


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, emb=None, dim=100, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        if emb is not None:
            self.emb.weight.data.copy_(emb)
        self.lstm = nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, n_classes)

    def forward(self, x):
        mask = (x != PAD).unsqueeze(-1)
        # Pack so the backward direction starts at each sequence's last real token
        # instead of reading the trailing padding first.
        lengths = mask.squeeze(-1).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.emb(x)), lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        h_max = h.masked_fill(~mask, -1e9).max(1).values
        h_mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.out(self.drop(torch.cat([h_max, h_mean], dim=1)))


def predict(model, X, device, bs=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + bs].to(device)).argmax(1).cpu() for i in range(0, len(X), bs)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", choices=["glove", "random"], default="glove")
    ap.add_argument("--column", default="text")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_everything(args.seed)
    device = get_device()

    train, val, test, decades = load_splits(args.column)
    labels = np.array(decades)
    d2i = {d: i for i, d in enumerate(decades)}
    tok = {s: [tokenize(t) for t in df[args.column]] for s, df in (("train", train), ("val", val), ("test", test))}
    stoi = build_vocab(tok["train"])
    Xtr, Xva, Xte = (encode(tok[s], stoi) for s in ("train", "val", "test"))
    ytr = torch.tensor(train["decade"].map(d2i).values)

    emb, found = (None, 0)
    if args.embeddings == "glove":
        emb, found = glove_matrix(stoi)
        print(f"GloVe coverage: {found:,}/{len(stoi):,} vocab words ({found / len(stoi):.1%})")

    model = BiLSTMClassifier(len(stoi), len(decades), emb).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} vocab={len(stoi):,} params={n_params:,}")

    history, seconds = fit(
        model, loader, opt,
        batch_loss=lambda m, b: F.cross_entropy(m(b[0].to(device)), b[1].to(device)),
        val_accuracy=lambda m: score(val["decade"], labels[predict(m, Xva, device)])["accuracy"],
        epochs=args.epochs, patience=args.patience)

    name = f"bilstm_{args.embeddings}" + ("" if args.column == "text" else f"_{args.column}")
    metrics = {"model": name, "column": args.column, "embeddings": args.embeddings, "params": n_params,
               "glove_coverage": round(found / len(stoi), 4) if found else None,
               "train_seconds": seconds, "history": history}
    finish(name, metrics, labels, val, test, predict(model, Xva, device), predict(model, Xte, device), decades)


if __name__ == "__main__":
    main()
