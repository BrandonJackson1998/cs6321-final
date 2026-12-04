"""Is accuracy limited by training data? Grow the training set, keep val/test fixed.

Training paragraphs come from data/processed/eligible.parquet (same 40-word window,
excluding val/test). 7,000/decade is the most every decade can supply (the 2010s has 7,100). Trains TF-IDF + LR (fast) and, with
--bilstm, the BiLSTM at each size.

Outputs: outputs/learning_curve/{results.json, learning_curve.png}
Usage:   python src/learning_curve.py [--sizes 500 1000 2000 5000 7000] [--bilstm]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from bilstm import BiLSTMClassifier, build_vocab, encode, glove_matrix, predict  # noqa: E402
from evaluate import OUTPUTS, score  # noqa: E402
from text_utils import tfidf_vectorizer, tokenize  # noqa: E402
from train_utils import PROC, fit, get_device, load_splits, seed_everything  # noqa: E402


def training_pool():
    """Eligible paragraphs not in val/test (written by make_splits.py), shuffled once."""
    return pd.read_parquet(PROC / "eligible.parquet").sample(frac=1, random_state=0)


def run_lr(tr, val, test):
    vec = tfidf_vectorizer()
    Xtr = vec.fit_transform(tr["text"])
    best = None
    for C in (1, 2, 5, 10):
        m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, tr["decade"])
        acc = score(val["decade"], m.predict(vec.transform(val["text"])))["accuracy"]
        if best is None or acc > best[0]:
            best = (acc, m)
    return score(test["decade"], best[1].predict(vec.transform(test["text"])))


def run_bilstm(tr, val, test, decades, device):
    seed_everything(42)
    labels, d2i = np.array(decades), {d: i for i, d in enumerate(decades)}
    tok = {k: [tokenize(t) for t in df["text"]] for k, df in (("tr", tr), ("va", val), ("te", test))}
    stoi = build_vocab(tok["tr"])
    Xtr, Xva, Xte = encode(tok["tr"], stoi), encode(tok["va"], stoi), encode(tok["te"], stoi)
    model = BiLSTMClassifier(len(stoi), len(decades), glove_matrix(stoi)[0]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(Xtr, torch.tensor(tr["decade"].map(d2i).values)), batch_size=64, shuffle=True)
    fit(model, loader, opt,
        batch_loss=lambda m, b: F.cross_entropy(m(b[0].to(device)), b[1].to(device)),
        val_accuracy=lambda m: score(val["decade"], labels[predict(m, Xva, device)])["accuracy"],
        epochs=15, patience=3)
    return score(test["decade"], labels[predict(model, Xte, device)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000, 5000, 7000])
    ap.add_argument("--bilstm", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw the chart from results.json")
    args = ap.parse_args()
    out = OUTPUTS / "learning_curve"
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        return plot(json.loads((out / "results.json").read_text()), out)

    _, val, test, decades = load_splits()
    pool = training_pool()
    print("available per decade:", pool.groupby("decade").size().min())
    device = get_device()
    results = []
    for n in args.sizes:
        tr = pool.groupby("decade").head(n)  # nested: each size contains the smaller ones
        row = {"per_decade": n, "train_size": len(tr), "tfidf_lr": run_lr(tr, val, test)}
        if args.bilstm:
            row["bilstm_glove"] = run_bilstm(tr, val, test, decades, device)
        results.append(row)
        print(json.dumps({k: (v["accuracy"] if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    plot(results, out)


def plot(results, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    sizes = [r["per_decade"] for r in results]
    for key, label in (("tfidf_lr", "TF-IDF + LR"), ("bilstm_glove", "BiLSTM + GloVe")):
        if key in results[0]:
            accs = [r[key]["accuracy"] for r in results]
            ax.plot(sizes, accs, marker="o", label=label)
            for x, y in zip(sizes, accs):
                ax.annotate(f"{y:.0%}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.axvline(5000, ls=":", color="gray")
    ax.text(5000, ax.get_ylim()[0], "  main experiments", color="gray", fontsize=8, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Training paragraphs per decade (log scale)")
    ax.set_ylabel("Test accuracy (same 2,800 test paragraphs)")
    ax.set_title("More data → better decade guesses")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)


if __name__ == "__main__":
    main()
