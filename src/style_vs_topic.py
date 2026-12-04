"""Style vs. topic: retrain TF-IDF + LR on each text variant and compare.

If accuracy barely drops with entities masked, the model isn't relying on
names/events. If style-only stays well above chance, writing style alone
carries the decade signal.

Usage: python src/text_variants.py && python src/style_vs_topic.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from evaluate import OUTPUTS, score  # noqa: E402
from text_utils import tfidf_vectorizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
VARIANTS = {
    "text": "Full text",
    "no_dateline": "Dateline removed",
    "ner_masked": "Names/places masked",
    "style_only": "Style only",
    "topic_only": "Topic only (nouns)",
}


def run(col, train, val, test):
    vec = tfidf_vectorizer()  # same tokenizer as the baseline; POS tags / <person> stay distinct tokens
    Xtr = vec.fit_transform(train[col].fillna(""))
    Xva, Xte = vec.transform(val[col].fillna("")), vec.transform(test[col].fillna(""))
    best = None  # (val accuracy, C, model), C tuned on validation
    for C in (1, 2, 5):
        m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, train["decade"])
        acc = score(val["decade"], m.predict(Xva))["accuracy"]
        if best is None or acc > best[0]:
            best = (acc, C, m)
    _, C, model = best
    vocab = vec.get_feature_names_out()
    top = {int(d): [vocab[i] for i in model.coef_[k].argsort()[::-1][:12]] for k, d in enumerate(model.classes_)}
    return {"C": C, "test": score(test["decade"], model.predict(Xte))}, top


def main():
    train, val, test = (pd.read_csv(PROC / f"variants_{s}.csv") for s in ("train", "val", "test"))
    out = OUTPUTS / "style_vs_topic"
    out.mkdir(parents=True, exist_ok=True)
    results, tops = {}, {}
    for col, name in VARIANTS.items():
        results[col], tops[col] = run(col, train, val, test)
        m = results[col]["test"]
        print(f"{name:22s} acc={m['accuracy']:.3f}  f1={m['macro_f1']:.3f}  off={m['mean_decades_off']:.2f}  within1={m['within_1_decade']:.3f}")
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "top_features.json").write_text(json.dumps(tops, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    accs = [results[c]["test"]["accuracy"] for c in VARIANTS]
    names = [n.replace(" (", "\n(").replace(" masked", "\nmasked").replace(" removed", "\nremoved") for n in VARIANTS.values()]
    bars = ax.bar(names, accs, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b2"][: len(accs)])
    ax.axhline(1 / train["decade"].nunique(), ls="--", color="gray", label="Chance (7.1%)")
    ax.bar_label(bars, labels=[f"{a:.1%}" for a in accs])
    ax.set_ylabel("Test accuracy")
    ax.set_title("What does TF-IDF + LR rely on? Style vs. topic")
    ax.set_ylim(0, max(accs) * 1.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "style_vs_topic.png", dpi=150)

    for col in ("style_only", "topic_only"):
        print(f"\nTop {VARIANTS[col]} features:")
        for d, words in tops[col].items():
            print(f"  {d}s: {', '.join(words[:8])}")


if __name__ == "__main__":
    main()
