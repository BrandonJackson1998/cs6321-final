"""Baseline: TF-IDF (uni+bigrams over the shared tokenizer, punctuation kept) + multinomial LR.

Tunes C on the validation set, reports test metrics, saves the confusion matrix
and the top-weighted words per decade (first look at style vs. topic).

Usage: python src/baseline_tfidf_lr.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from evaluate import save_results, score
from text_utils import tfidf_vectorizer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
MODEL = "tfidf_lr"


def main():
    train, val, test = (pd.read_csv(PROC / f"{s}.csv") for s in ("train", "val", "test"))
    vec = tfidf_vectorizer()
    Xtr = vec.fit_transform(train["text"])
    Xva, Xte = vec.transform(val["text"]), vec.transform(test["text"])

    best = None
    for C in (0.5, 1, 2, 5, 10):
        m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, train["decade"])
        acc = score(val["decade"], m.predict(Xva))["accuracy"]
        print(f"C={C:<4} val acc={acc:.4f}")
        if best is None or acc > best[0]:
            best = (acc, C, m)
    _, C, model = best

    pred = model.predict(Xte)
    metrics = {"model": MODEL, "C": C, "vocab_size": len(vec.vocabulary_),
               "val": score(val["decade"], model.predict(Xva)),
               "test": score(test["decade"], pred)}
    labels = sorted(train["decade"].unique())
    out = save_results(MODEL, metrics, test["decade"], pred, labels)

    vocab = vec.get_feature_names_out()
    top = {int(d): [vocab[i] for i in model.coef_[k].argsort()[::-1][:20]]
           for k, d in enumerate(model.classes_)}
    (out / "top_features.json").write_text(json.dumps(top, indent=2))
    pd.DataFrame({"id": test["id"], "decade": test["decade"], "pred": pred}).to_csv(out / "test_predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))
    for d, words in top.items():
        print(f"{d}s: {', '.join(words[:12])}")


if __name__ == "__main__":
    main()
