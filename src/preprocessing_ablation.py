"""Lecture 1 preprocessing ablation: what happens to TF-IDF + LR when we apply the
"standard" cleaning steps (stopword removal, stemming, lemmatization, dropping punctuation)?

If removing stopwords / punctuation hurts, that's direct evidence the decade
signal lives in function words and formatting (style), not just content words.

Outputs: outputs/preprocessing_ablation/{results.json, ablation.png}
Usage:   python src/preprocessing_ablation.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nltk  # noqa: E402
import spacy  # noqa: E402
from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import PorterStemmer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from evaluate import OUTPUTS, score  # noqa: E402
from text_utils import tfidf_vectorizer, tokenize  # noqa: E402
from train_utils import load_splits  # noqa: E402

nltk.download("stopwords", quiet=True)
STOP = set(stopwords.words("english"))
STEM = PorterStemmer()


def is_word(t):
    return t[0].isalpha()


VARIANTS = {
    "as_is": ("As used (all tokens)", lambda toks, lem: toks),
    "no_punct": ("Punctuation removed", lambda toks, lem: [t for t in toks if is_word(t) or t.startswith("<")]),
    "no_stop": ("Stopwords removed", lambda toks, lem: [t for t in toks if t not in STOP]),
    "stem": ("Porter stemming", lambda toks, lem: [STEM.stem(t) if is_word(t) else t for t in toks]),
    "lemma": ("spaCy lemmatization", lambda toks, lem: lem),
    "full_l1": ("Full L1 pipeline (no punct, no stop, lemma)",
                lambda toks, lem: [t for t in lem if (is_word(t) or t.startswith("<")) and t not in STOP]),
}


def lemma_tokens(texts):
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return [tokenize(" ".join(t.lemma_ if t.text not in {"NUM", "MONTH", "URL"} else t.text for t in d))
            for d in nlp.pipe(texts, batch_size=512, n_process=4)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="redraw the chart from results.json")
    if ap.parse_args().plot_only:
        out = OUTPUTS / "preprocessing_ablation"
        return plot(json.loads((out / "results.json").read_text()), out)
    train, val, test, _ = load_splits()
    splits = {"train": train, "val": val, "test": test}
    toks = {k: [tokenize(t) for t in df["text"]] for k, df in splits.items()}
    lemmas = {k: lemma_tokens(df["text"]) for k, df in splits.items()}
    out = OUTPUTS / "preprocessing_ablation"
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for key, (label, fn) in VARIANTS.items():
        docs = {k: [fn(t, l) for t, l in zip(toks[k], lemmas[k])] for k in splits}
        vec = tfidf_vectorizer(tokenizer=None, analyzer=lambda d: d + [f"{a} {b}" for a, b in zip(d, d[1:])],
                               ngram_range=(1, 1))
        Xtr = vec.fit_transform(docs["train"])
        best = None
        for C in (1, 2, 5):
            m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, train["decade"])
            acc = score(val["decade"], m.predict(vec.transform(docs["val"])))["accuracy"]
            if best is None or acc > best[0]:
                best = (acc, m)
        results[key] = {"label": label, "vocab": len(vec.vocabulary_),
                        "test": score(test["decade"], best[1].predict(vec.transform(docs["test"])))}
        print(f"{label:45s} acc={results[key]['test']['accuracy']:.3f}  vocab={results[key]['vocab']:,}", flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    plot(results, out)


def plot(results, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [v["label"] for v in results.values()]
    accs = [v["test"]["accuracy"] for v in results.values()]
    base = accs[0]
    bars = ax.barh(labels, accs, color=["#4c72b0"] + ["#55a868" if a >= base else "#c44e52" for a in accs[1:]])
    ax.bar_label(bars, labels=[f"{a:.1%}" for a in accs], padding=3)
    ax.invert_yaxis()
    ax.set_xlim(0, max(accs) * 1.2)
    ax.set_xlabel("Test accuracy (TF-IDF + LR)")
    ax.set_title("Lecture 1 cleanup: removing punctuation/stopwords hurts (red), stemming helps (green)")
    ax.axvline(base, ls=":", color="gray")
    fig.tight_layout()
    fig.savefig(out / "ablation.png", dpi=150)


if __name__ == "__main__":
    main()
