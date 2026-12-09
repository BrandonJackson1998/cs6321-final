"""Presentation-sized charts (large fonts, ~4:3) built from saved results. No retraining.

Reads outputs/*/metrics.json, outputs/tolerance_summary.csv, outputs/year_error/,
outputs/learning_curve/results.json, outputs/style_vs_topic/results.json and the
transformer checkpoint (for attention). Writes outputs/slides/*.png.

Usage: python src/slide_charts.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import OUTPUTS  # noqa: E402

OUT = OUTPUTS / "slides"
TEAL, GOLD, GRAY, RED, GREEN, INK = "#1f6f78", "#d5973f", "#9aa5a8", "#b5473a", "#3d8b4f", "#18313b"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "axes.edgecolor": "#7a8b8e",
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fffdf8",
                     "axes.facecolor": "#fffdf8", "savefig.facecolor": "#fffdf8"})
SIZE = (8, 6)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)


def model_accuracy():
    tol = pd.read_csv(OUTPUTS / "tolerance_summary.csv", index_col=0)
    models = [("distilbert", "DistilBERT (fine-tuned)"), ("tfidf_lr", "TF-IDF + LR"), ("bilstm_glove", "BiLSTM + GloVe"),
              ("ngram_lm", "N-gram LM"), ("transformer_glove", "Transformer (scratch)"),
              ("distilbert_frozen_lr", "DistilBERT (frozen) + LR"), ("chance", "Random guess")]
    y = np.arange(len(models))[::-1]
    exact = [tol.loc[m, "within_0"] for m, _ in models]
    w1 = [tol.loc[m, "within_1"] for m, _ in models]
    fig, ax = plt.subplots(figsize=SIZE)
    b1 = ax.barh(y + 0.2, w1, 0.4, color=GOLD, label="Within ±1 decade")
    b0 = ax.barh(y - 0.2, exact, 0.4, color=TEAL, label="Exact decade")
    for bars in (b0, b1):
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in bars.datavalues], padding=4, fontsize=13)
    ax.set_yticks(y, [n for _, n in models])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Test accuracy (2,800 paragraphs, 14 decades)")
    save(fig, "model_accuracy.png")


def boundary():
    b = pd.read_csv(OUTPUTS / "year_error/boundary_distilbert.csv", index_col=0)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(b.index, b["exact"], marker="o", lw=3, color=TEAL, label="Exact decade")
    ax.plot(b.index, b["to_previous_decade"], marker="s", lw=3, color=GOLD, label="Guessed previous decade")
    ax.plot(b.index, b["to_next_decade"], marker="^", lw=3, color=RED, label="Guessed next decade")
    ax.set_xticks(range(10), [f"…{i}" for i in range(10)])
    ax.set_xlabel("Last digit of the true year")
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, .2, .4, .6], ["0%", "20%", "40%", "60%"])
    ax.annotate("1950 → '1940s'", (0, b.loc[0, "to_previous_decade"]), xytext=(0.6, 0.36), fontsize=13,
                arrowprops=dict(arrowstyle="->", color=GOLD), color=GOLD)
    ax.annotate("1959 → '1960s'", (9, b.loc[9, "to_next_decade"]), xytext=(6.2, 0.36), fontsize=13,
                arrowprops=dict(arrowstyle="->", color=RED), color=RED)
    ax.legend(loc="upper center", frameon=False, ncol=3, fontsize=11.5, bbox_to_anchor=(0.5, 1.02), handlelength=1.5)
    ax.set_title("DistilBERT: decade edges blur")
    save(fig, "boundary_effect.png")


def style_vs_topic():
    sv = json.loads((OUTPUTS / "style_vs_topic/results.json").read_text())
    r = {f.parent.name: json.loads(f.read_text())["test"]["accuracy"] for f in OUTPUTS.glob("*/metrics.json")}
    variants = [("text", "Full\ntext"), ("no_dateline", "Dateline\nremoved"), ("ner_masked", "Names\nmasked"),
                ("style_only", "Style\nonly"), ("topic_only", "Topic\nonly")]
    series = [("TF-IDF + LR", [sv[v]["test"]["accuracy"] for v, _ in variants], GRAY),
              ("BiLSTM", [r["bilstm_glove" if v == "text" else f"bilstm_glove_{v}"] for v, _ in variants], TEAL),
              ("DistilBERT", [r["distilbert" if v == "text" else f"distilbert_{v}"] for v, _ in variants], GOLD)]
    x = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=SIZE)
    for k, (name, vals, c) in enumerate(series):
        bars = ax.bar(x + (k - 1) * 0.27, vals, 0.27, color=c, label=name)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in vals], fontsize=10, padding=2)
    ax.axhline(1 / 14, ls="--", color=INK, lw=1)
    ax.text(4.45, 1 / 14 + 0.01, "chance", fontsize=11, ha="right")
    ax.set_xticks(x, [n for _, n in variants])
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, .2, .4, .6], ["0%", "20%", "40%", "60%"])
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title("Retrained on altered versions of the text")
    save(fig, "style_vs_topic.png")


def learning_curve():
    lc = json.loads((OUTPUTS / "learning_curve/results.json").read_text())
    n = [x["per_decade"] for x in lc]
    fig, ax = plt.subplots(figsize=SIZE)
    for key, name, c in (("tfidf_lr", "TF-IDF + LR", GRAY), ("bilstm_glove", "BiLSTM + GloVe", TEAL)):
        v = [x[key]["accuracy"] for x in lc]
        ax.plot(n, v, marker="o", lw=3, color=c, label=name)
        ax.annotate(f"{v[-1]:.0%}", (n[-1], v[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=c)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{k:,}" for k in n])
    ax.minorticks_off()
    ax.set_yticks([.3, .35, .4, .45, .5], ["30%", "35%", "40%", "45%", "50%"])
    ax.set_xlabel("Training paragraphs per decade (log scale)")
    ax.set_ylabel("Test accuracy (same test set)")
    ax.set_title("More data keeps helping")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "learning_curve.png")


def attention():
    import torch

    from bilstm import MAX_LEN, encode
    from text_utils import tokenize
    from train_utils import load_splits
    from transformer import TransformerClassifier
    ckpt = torch.load(OUTPUTS / "transformer_glove/model.pt", map_location="cpu", weights_only=False)
    a, stoi, decades = ckpt["args"], ckpt["stoi"], ckpt["decades"]
    model = TransformerClassifier(len(stoi), len(decades), d_model=a["d_model"], n_heads=a["heads"], n_layers=a["layers"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _, _, test, _ = load_splits()
    ids, n_tok = [73001, 74210, 75406], 15
    fig, axes = plt.subplots(len(ids), 1, figsize=SIZE)
    for ax, i in zip(axes, ids):
        row = test[test["id"] == i].iloc[0]
        toks = tokenize(row["text"])[:MAX_LEN]
        with torch.no_grad():
            logits, attn = model(encode([toks], stoi), return_attention=True)
        w_all = attn[-1][0, :, 0, 1:].mean(0).numpy()[:len(toks)]
        start = int(min(max(0, w_all.argmax() - n_tok // 2), max(0, len(toks) - n_tok)))  # window around the peak
        w = w_all[start:start + n_tok] / w_all.max()
        ax.imshow(w[None, :], cmap="Oranges", aspect="auto", vmin=0, vmax=1)
        shown = toks[start:start + n_tok]
        ax.set_xticks(range(len(shown)), [("… " if start and j == 0 else "") + t for j, t in enumerate(shown)],
                      rotation=55, ha="right", fontsize=12)
        ax.set_yticks([])
        pred = decades[int(logits.argmax())]
        ax.set_title(f"{row['decade']}s paragraph → predicted {pred}s", fontsize=14, loc="left")
    fig.suptitle("Where the transformer's [CLS] token looks (darker = more)", fontsize=16)
    save(fig, "attention.png")


# Labels verified by reading each topic's highest-scoring paragraphs (outputs/lda/topic_examples.md).
LDA_LABELS = {"T5": "Local city news", "T7": "Transportation (ships & trains)", "T3": "Courts & trials", "T0": "Committees & market reports*",
              "T9": "Business & markets", "T4": "Diplomacy & government", "T6": "Sports + reviews*", "T8": "Earnings tables (format)",
              "T1": "Arts, letters, weddings*", "T2": "Death notices"}


def lda_heatmap():
    share = pd.read_csv(OUTPUTS / "lda/topic_share_by_decade.csv", index_col=0)
    lift = share.div(share.mean(axis=0), axis=1).T
    lift = lift.iloc[share.values.argmax(0).argsort()]
    words = json.loads((OUTPUTS / "lda/topics.json").read_text())
    top = {f"T{k}": v["most_frequent"][:5] if isinstance(v, dict) else v[:5] for k, v in words.items()}
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    im = ax.imshow(lift.values, cmap="RdBu_r", vmin=0.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(lift.shape[1]), [c.replace("s", "") for c in lift.columns], rotation=60, fontsize=13)
    # Two-color labels: topic name (dark) above its top-5 words (gray), drawn left of the axis.
    from matplotlib.transforms import blended_transform_factory
    ax.set_yticks(range(len(lift)), [""] * len(lift))
    left = blended_transform_factory(ax.transAxes, ax.transData)
    for i, t in enumerate(lift.index):
        ax.text(-0.015, i - 0.17, LDA_LABELS.get(t, t), transform=left, ha="right", va="center", fontsize=13.5, color=INK)
        ax.text(-0.015, i + 0.22, ", ".join(top[t]), transform=left, ha="right", va="center", fontsize=12, color="#7f8c8f")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("share vs. topic average", fontsize=12)
    ax.set_title("Global LDA topics by decade (red = more than usual)", fontsize=17)
    ax.text(0, len(lift) + 1.05, "Names are my reading of each topic's top paragraphs; * = mixed topic",
            fontsize=10.5, color="#5d6f73")
    save(fig, "lda_heatmap.png")


def confusion():
    p = pd.read_csv(OUTPUTS / "distilbert/test_predictions.csv")
    cm = pd.crosstab(p["decade"], p["pred"], normalize="index")
    decades = sorted(p["decade"].unique())
    cm = cm.reindex(index=decades, columns=decades, fill_value=0)
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=0.8)
    names = [f"{d}s" for d in decades]
    ax.set_xticks(range(len(decades)), names, rotation=60, fontsize=10)
    ax.set_yticks(range(len(decades)), names, fontsize=10)
    for i in range(len(decades)):
        for j in range(len(decades)):
            v = cm.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.45 else (INK if v >= 0.005 else "#b9c4c6"))
    ax.set_xlabel("Predicted decade")
    ax.set_ylabel("True decade")
    ax.set_title("DistilBERT confusion matrix (each row sums to 1.00)", fontsize=14)
    save(fig, "confusion.png")


def tolerance():
    tol = pd.read_csv(OUTPUTS / "tolerance_summary.csv", index_col=0)
    ks = ["within_0", "within_1", "within_2", "within_3"]
    fig, ax = plt.subplots(figsize=SIZE)
    for m, name, c, style in (("distilbert", "DistilBERT (fine-tuned)", GOLD, "-"), ("bilstm_glove", "BiLSTM + GloVe", TEAL, "-"),
                              ("tfidf_lr", "TF-IDF + LR", GRAY, "-"), ("chance", "Random guess", INK, "--")):
        v = tol.loc[m, ks].values
        ax.plot(range(4), v, marker="o", lw=3, ls=style, color=c, label=name)
        dy = {"bilstm_glove": 4, "tfidf_lr": -9}.get(m, 0)
        ax.annotate(f"{v[-1]:.0%}", (3, v[-1]), xytext=(8, dy), textcoords="offset points", va="center", color=c, fontsize=13)
    ax.set_xticks(range(4), ["exact", "±1 decade", "±2 decades", "±3 decades"])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Test accuracy")
    ax.legend(frameon=False, loc="lower right", fontsize=13)
    ax.set_title("Accuracy as the tolerance widens")
    save(fig, "tolerance.png")


def ablation():
    r = json.loads((OUTPUTS / "preprocessing_ablation/results.json").read_text())
    labels = {"as_is": "As used (all tokens)", "no_punct": "No punctuation", "no_stop": "No stopwords", "stem": "Porter stemming",
              "lemma": "spaCy lemmas", "full_l1": "Full L1 pipeline"}
    keys = list(labels)
    acc = [r[k]["test"]["accuracy"] for k in keys]
    base = acc[0]
    fig, ax = plt.subplots(figsize=SIZE)
    colors = [TEAL] + [GREEN if a >= base else RED for a in acc[1:]]
    bars = ax.barh(range(len(keys))[::-1], acc, color=colors)
    ax.bar_label(bars, labels=[f"{a:.1%}" if k == "as_is" else f"{a:.1%}  ({100 * (a - base):+.1f})" for k, a in zip(keys, acc)],
                 padding=4, fontsize=13)
    ax.set_yticks(range(len(keys))[::-1], [labels[k] for k in keys])
    ax.axvline(base, ls=":", color=INK)
    ax.set_xlim(0.40, 0.50)
    ax.set_xticks([.40, .42, .44, .46, .48, .50], ["40%", "42%", "44%", "46%", "48%", "50%"])
    ax.set_xlabel("TF-IDF + LR test accuracy (axis starts at 40%)")
    ax.set_title("Textbook cleanup removes style signal")
    save(fig, "ablation.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (model_accuracy, boundary, style_vs_topic, learning_curve, attention, lda_heatmap, confusion, tolerance, ablation):
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
