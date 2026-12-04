"""Shared helpers for the neural models (BiLSTM, transformer, DistilBERT)."""
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import score

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int):
    """Seed Python, NumPy and torch (CPU/MPS/CUDA). MPS kernels are still not bit-for-bit deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds MPS and CUDA devices


def load_splits(column: str = "text"):
    """train/val/test DataFrames. Non-default columns come from variants_*.csv."""
    prefix = "" if column == "text" else "variants_"
    splits = [pd.read_csv(PROC / f"{prefix}{s}.csv") for s in ("train", "val", "test")]
    for df in splits:
        df[column] = df[column].fillna("").astype(str)
    decades = sorted(splits[0]["decade"].unique())
    return (*splits, decades)


def fit(model, loader, opt, batch_loss, val_accuracy, epochs, patience, sched=None, log_every=None):
    """Generic training loop with gradient clipping and early stopping on val accuracy.

    batch_loss(model, batch) -> scalar loss tensor
    val_accuracy(model) -> float
    Returns (history, seconds); the model is left holding its best weights.
    """
    best_acc, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for step, batch in enumerate(loader, 1):
            opt.zero_grad()
            loss = batch_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            bs = len(batch[-1])
            total, n = total + loss.item() * bs, n + bs
            if log_every and step % log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(loader)} loss={loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        val_acc = val_accuracy(model)
        history.append({"epoch": epoch, "train_loss": round(total / n, 4), "val_acc": val_acc})
        print(f"epoch {epoch:2d} loss={total / n:.4f} val_acc={val_acc:.4f}", flush=True)
        if val_acc > best_acc:
            best_acc, bad = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return history, round(time.time() - t0, 1)


def finish(name, metrics, labels, val, test, val_pred, test_pred, decades):
    """Score, save metrics/confusion matrix/predictions, print a summary."""
    import json

    from evaluate import save_results
    metrics = {**metrics, "val": score(val["decade"], labels[val_pred]), "test": score(test["decade"], labels[test_pred])}
    out = save_results(name, metrics, test["decade"], labels[test_pred], decades)
    pd.DataFrame({"id": test["id"], "decade": test["decade"], "pred": labels[test_pred]}).to_csv(out / "test_predictions.csv", index=False)
    print(json.dumps({k: metrics[k] for k in ("model", "train_seconds", "val", "test") if k in metrics}, indent=2))
    return out
