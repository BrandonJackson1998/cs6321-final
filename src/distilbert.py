"""Reference model: fine-tune pretrained DistilBERT (distilbert-base-uncased).

Not built from scratch. It's the "industry" upper bound the hand-built models
are compared against. Same splits, same masked text, same evaluation.

Usage: python src/distilbert.py [--epochs 3] [--column text]
"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from evaluate import score
from train_utils import finish, fit, get_device, load_splits, seed_everything

CHECKPOINT = "distilbert-base-uncased"


def make_loader(tokenizer, texts, labels, max_len, batch_size, shuffle):
    """Tokenize once; pad each batch only to its own longest sequence (dynamic padding).

    Most paragraphs are about 70 wordpieces, so this is much cheaper than padding everything to max_len.
    """
    enc = tokenizer(list(texts), truncation=True, max_length=max_len)
    feats = [{"input_ids": i, "attention_mask": a, "labels": int(y)}
             for i, a, y in zip(enc["input_ids"], enc["attention_mask"], labels)]
    collate = DataCollatorWithPadding(tokenizer)
    return DataLoader(feats, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=lambda b: (lambda d: (d["input_ids"], d["attention_mask"], d["labels"]))(collate(b)))


def predict(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for ids, mask, _ in loader:
            out.append(model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.argmax(1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--column", default="text")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_everything(args.seed)
    device = get_device()

    train, val, test, decades = load_splits(args.column)
    labels = np.array(decades)
    d2i = {d: i for i, d in enumerate(decades)}
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    tr, va, te = (make_loader(tokenizer, df[args.column], df["decade"].map(d2i), args.max_len,
                              args.batch_size if df is train else 128, shuffle=df is train)
                  for df in (train, val, test))

    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=len(decades)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(tr)
    warmup = int(0.1 * total)  # linear warmup, then linear decay
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total - s) / (total - warmup)))
    print(f"device={device} params={sum(p.numel() for p in model.parameters()):,} steps={total}")

    history, seconds = fit(
        model, tr, opt, sched=sched, log_every=100,
        batch_loss=lambda m, b: m(input_ids=b[0].to(device), attention_mask=b[1].to(device), labels=b[2].to(device)).loss,
        val_accuracy=lambda m: score(val["decade"], labels[predict(m, va, device)])["accuracy"],
        epochs=args.epochs, patience=args.epochs)  # short run: keep best epoch, no early stop

    name = "distilbert" + ("" if args.column == "text" else f"_{args.column}")
    metrics = {"model": name, "checkpoint": CHECKPOINT, "column": args.column,
               "config": {k: v for k, v in vars(args).items() if k != "column"},
               "train_seconds": seconds, "history": history}
    finish(name, metrics, labels, val, test, predict(model, va, device), predict(model, te, device), decades)


if __name__ == "__main__":
    main()
