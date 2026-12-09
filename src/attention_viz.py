"""Lecture 11: what does the from-scratch transformer look at?

Loads outputs/transformer_glove/model.pt (written by transformer.py) and uses the
[CLS] token's attention (last layer, averaged over heads), which is the vector the
classifier reads from.

  1. Heatmaps for one correctly classified test paragraph per era.
  2. Per decade, the tokens [CLS] attends to most on average (min 20 occurrences).

Outputs: outputs/attention/{examples.png, top_attended_tokens.json}
Usage:   python src/attention_viz.py [--ids 73001 73602 74210 75406]
"""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bilstm import MAX_LEN, encode  # noqa: E402
from evaluate import OUTPUTS  # noqa: E402
from text_utils import tokenize  # noqa: E402
from train_utils import load_splits  # noqa: E402
from transformer import TransformerClassifier  # noqa: E402


def cls_attention(model, X, bs=256):
    """[n, T] attention from [CLS] to each real token (last layer, mean over heads)."""
    model.eval()
    rows, preds = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            logits, attn = model(X[i:i + bs], return_attention=True)
            rows.append(attn[-1][:, :, 0, 1:].mean(1))  # [B, T]; drop the CLS->CLS column
            preds.append(logits.argmax(1))
    return torch.cat(rows).numpy(), torch.cat(preds).numpy()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*", default=None,
                    help="test-paragraph ids for the example heatmaps (default: first correct one per era)")
    args = ap.parse_args()
    ckpt = torch.load(OUTPUTS / "transformer_glove/model.pt", map_location="cpu", weights_only=False)
    a, stoi, decades = ckpt["args"], ckpt["stoi"], ckpt["decades"]
    model = TransformerClassifier(len(stoi), len(decades), d_model=a["d_model"], n_heads=a["heads"], n_layers=a["layers"])
    model.load_state_dict(ckpt["state_dict"])

    _, _, test, _ = load_splits()
    toks = [tokenize(t)[:MAX_LEN] for t in test["text"]]
    X = encode(toks, stoi)
    A, pred = cls_attention(model, X)
    labels = np.array(decades)
    correct = labels[pred] == test["decade"].values
    out = OUTPUTS / "attention"
    out.mkdir(parents=True, exist_ok=True)

    # 1) Example heatmaps: one correct paragraph from each era (first 25 tokens for readability).
    if args.ids:
        picks = [int(np.where(test["id"].values == i)[0][0]) for i in args.ids]
    else:
        picks = [next(i for i in np.where(correct & (test["decade"].values == d))[0]) for d in (1860, 1890, 1950, 2010)]
    fig, axes = plt.subplots(len(picks), 1, figsize=(14, 1.6 * len(picks)))
    for ax, i in zip(axes, picks):
        n = min(len(toks[i]), 25)
        w = A[i, :n] / A[i, :n].max()
        ax.imshow(w[None, :], cmap="Reds", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(n), toks[i][:n], rotation=60, ha="right", fontsize=8)
        ax.set_yticks([])
        ax.set_title(f"True {test['decade'].iloc[i]}s, predicted {labels[pred[i]]}s", fontsize=9, loc="left")
    fig.suptitle("Transformer [CLS] attention (last layer, mean of heads): darker = more attention")
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=150)
    plt.close(fig)

    # 2) Most-attended tokens per decade (average attention share, min 20 occurrences).
    top = {}
    for d in decades:
        sums, counts = defaultdict(float), defaultdict(int)
        for i in np.where(test["decade"].values == d)[0]:
            n = len(toks[i])
            share = A[i, :n] / A[i, :n].sum()
            for t, s in zip(toks[i], share * n):  # x n: 1.0 = average attention
                sums[t] += s
                counts[t] += 1
        ranked = sorted((sums[t] / counts[t], t) for t in counts if counts[t] >= 20)[::-1]
        top[int(d)] = [(t, round(float(v), 2)) for v, t in ranked[:10]]
        print(f"{d}s: {', '.join(t for t, _ in top[int(d)])}")
    (out / "top_attended_tokens.json").write_text(json.dumps(top, indent=2))


if __name__ == "__main__":
    main()
