"""Transformer encoder decade classifier, built from scratch (no nn.Transformer*).

Pieces implemented by hand:
  - scaled dot-product attention with a padding mask
  - multi-head self-attention (Q, K, V projections, split/merge heads)
  - sinusoidal positional encoding
  - pre-norm encoder block: x + MHA(LN(x)), x + FFN(LN(x))
  - [CLS] token pooling -> linear classifier

Embeddings can start from GloVe (100d, projected to d_model) or random.

Usage:
  python src/transformer.py
  python src/transformer.py --embeddings random --layers 2 --d-model 128 --heads 4
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from bilstm import MAX_LEN, PAD, build_vocab, encode, glove_matrix, predict
from evaluate import score
from text_utils import tokenize
from train_utils import finish, fit, get_device, load_splits, seed_everything


def scaled_dot_product_attention(q, k, v, key_padding_mask):
    """q, k, v: [B, H, T, d_head]; key_padding_mask: [B, T] True where padding."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))          # [B, H, T, T]
    scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.d_head).permute(2, 0, 3, 1, 4)  # each [B, H, T, dh]
        out, weights = scaled_dot_product_attention(q, k, v, pad_mask)
        out = out.transpose(1, 2).reshape(B, T, D)                      # merge heads
        return self.drop(self.proj(out)), weights


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d_ff, d_model), nn.Dropout(dropout))

    def forward(self, x, pad_mask):
        a, weights = self.attn(self.ln1(x), pad_mask)
        x = x + a
        return x + self.ff(self.ln2(x)), weights


def sinusoidal_positions(T, d):
    pos = torch.arange(T).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, emb=None, emb_dim=100, d_model=128, n_heads=4,
                 n_layers=2, d_ff=256, dropout=0.2, max_len=MAX_LEN + 1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        if emb is not None:
            self.emb.weight.data.copy_(emb)
        self.in_proj = nn.Linear(emb_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.register_buffer("pos", sinusoidal_positions(max_len, d_model), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_classes)

    def forward(self, x, return_attention=False):
        B, T = x.shape
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), x == PAD], dim=1)
        h = torch.cat([self.cls.expand(B, -1, -1), self.in_proj(self.emb(x))], dim=1)
        h = self.drop(h + self.pos[: T + 1])
        attn = []
        for block in self.blocks:
            h, w = block(h, pad)
            attn.append(w)
        logits = self.out(self.ln(h[:, 0]))
        return (logits, attn) if return_attention else logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", choices=["glove", "random"], default="glove")
    ap.add_argument("--column", default="text")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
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
    emb = glove_matrix(stoi)[0] if args.embeddings == "glove" else None

    model = TransformerClassifier(len(stoi), len(decades), emb, d_model=args.d_model,
                                  n_heads=args.heads, n_layers=args.layers).to(device)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=64, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps, warmup = args.epochs * len(loader), len(loader)  # 1 epoch warmup, then cosine
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} vocab={len(stoi):,} params={n_params:,} layers={args.layers} heads={args.heads}")

    history, seconds = fit(
        model, loader, opt, sched=sched,
        batch_loss=lambda m, b: F.cross_entropy(m(b[0].to(device)), b[1].to(device), label_smoothing=0.1),
        val_accuracy=lambda m: score(val["decade"], labels[predict(m, Xva, device)])["accuracy"],
        epochs=args.epochs, patience=args.patience)

    name = f"transformer_{args.embeddings}" + ("" if args.column == "text" else f"_{args.column}")
    metrics = {"model": name, "column": args.column, "embeddings": args.embeddings, "params": n_params,
               "config": {"layers": args.layers, "heads": args.heads, "d_model": args.d_model, "lr": args.lr},
               "train_seconds": seconds, "history": history}
    out = finish(name, metrics, labels, val, test, predict(model, Xva, device), predict(model, Xte, device), decades)
    torch.save({"state_dict": model.state_dict(), "stoi": stoi, "decades": decades, "args": vars(args)}, out / "model.pt")


if __name__ == "__main__":
    main()
