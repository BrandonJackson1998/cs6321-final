"""Collect every outputs/*/metrics.json into one table + slide-ready charts.

Outputs: outputs/results_summary.csv, outputs/model_comparison.png,
         outputs/tolerance_summary.csv + outputs/tolerance_curve.png (exact / within 1 / 2 / 3 decades),
         outputs/style_vs_topic_all_models.png (when variant runs exist)
Usage:   python src/compare_models.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import OUTPUTS  # noqa: E402

MAIN = {  # display order and names for the full-text models
    "ngram_lm": "N-gram LM (trigram)",
    "tfidf_knn": "TF-IDF cosine kNN",
    "tfidf_lr": "TF-IDF + LR",
    "bilstm_random": "BiLSTM (random emb.)",
    "bilstm_glove": "BiLSTM + GloVe",
    "transformer_glove": "Transformer (scratch)",
    "distilbert_frozen_knn": "DistilBERT frozen + kNN",
    "distilbert_frozen_lr": "DistilBERT frozen + LR",
    "distilbert": "DistilBERT fine-tuned",
}
VARIANTS = {"": "Full text", "_no_dateline": "Dateline removed", "_ner_masked": "Names masked",
            "_style_only": "Style only", "_topic_only": "Topic only"}
FAMILIES = {"bilstm_glove": "BiLSTM + GloVe", "distilbert": "DistilBERT"}
TOLERANCES = (0, 1, 2, 3)  # decades


def tolerance_table():
    """Accuracy within k decades (k = 0..3) for every model that saved test predictions.

    Distance uses real years (1890s -> 1930s = 4 decades). The 'chance' row is the
    expected score of guessing uniformly at random among the 14 decades.
    """
    rows = {}
    for f in sorted(OUTPUTS.glob("*/test_predictions.csv")):
        p = pd.read_csv(f)
        off = (p["decade"] - p["pred"]).abs() / 10
        rows[f.parent.name] = {f"within_{k}": round(float((off <= k).mean()), 4) for k in TOLERANCES}
    if not rows:
        return pd.DataFrame()
    p = pd.read_csv(next(iter(OUTPUTS.glob("*/test_predictions.csv"))))
    labels = np.array(sorted(p["decade"].unique()))
    off = np.abs(p["decade"].values[:, None] - labels[None, :]) / 10
    rows["chance"] = {f"within_{k}": round(float((off <= k).mean()), 4) for k in TOLERANCES}
    return pd.DataFrame(rows).T


def main():
    rows = []
    for f in sorted(OUTPUTS.glob("*/metrics.json")):
        j = json.loads(f.read_text())
        rows.append({"model": j["model"], **j["test"], "train_seconds": j.get("train_seconds")})
    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(OUTPUTS / "results_summary.csv")
    print(df.to_string())

    tol = tolerance_table()
    if len(tol):
        tol.to_csv(OUTPUTS / "tolerance_summary.csv")
        print("\nAccuracy within k decades:\n" + tol.to_string())
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m in [m for m in MAIN if m in tol.index] + ["chance"]:
            style = dict(ls="--", color="black") if m == "chance" else {}
            ax.plot(TOLERANCES, tol.loc[m].values, marker="o", label=MAIN.get(m, "Random guess"), **style)
        ax.set_xticks(TOLERANCES, ["exact", "±1 decade", "±2 decades", "±3 decades"])
        ax.set_ylabel("Test accuracy")
        ax.set_ylim(0, 1)
        ax.set_title("How close are the guesses?")
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(OUTPUTS / "tolerance_curve.png", dpi=150)
        plt.close(fig)

    main_df = df.loc[[m for m in MAIN if m in df.index]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(main_df) + 1.5))
    names = [MAIN[m] for m in main_df.index]
    colors = ["#8c8c8c" if m.startswith("distilbert") else "#4c72b0" for m in main_df.index]
    for ax, col, title, fmt in ((axes[0], "accuracy", "Test accuracy (higher is better)", "{:.1%}"),
                                (axes[1], "mean_decades_off", "Mean decades off (lower is better)", "{:.2f}")):
        bars = ax.barh(names, main_df[col], color=colors)
        ax.bar_label(bars, labels=[fmt.format(v) for v in main_df[col]], padding=3)
        ax.set_title(title)
        ax.invert_yaxis()
        ax.set_xlim(0, main_df[col].max() * 1.2)
    axes[0].axvline(1 / 14, ls="--", color="gray")
    axes[0].text(1 / 14, -0.55, " chance", color="gray", va="bottom", fontsize=8)
    fig.suptitle("Guessing the decade of a NYT lead paragraph (blue = built from scratch, gray = pretrained DistilBERT)")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "model_comparison.png", dpi=150)

    have = {fam: [v for v in VARIANTS if f"{fam}{v}" in df.index] for fam in FAMILIES}
    if any(len(v) > 1 for v in have.values()):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        width = 0.8 / len(FAMILIES)
        x = np.arange(len(VARIANTS))
        for i, (fam, label) in enumerate(FAMILIES.items()):
            vals = [df.loc[f"{fam}{v}", "accuracy"] if f"{fam}{v}" in df.index else np.nan for v in VARIANTS]
            bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=label)
            ax.bar_label(bars, labels=["" if np.isnan(v) else f"{v:.1%}" for v in vals], fontsize=8)
        ax.set_xticks(x, list(VARIANTS.values()))
        ax.axhline(1 / 14, ls="--", color="gray", label="Chance")
        ax.set_ylabel("Test accuracy")
        ax.set_title("Style vs. topic: what do the models rely on?")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUTS / "style_vs_topic_all_models.png", dpi=150)


if __name__ == "__main__":
    main()
