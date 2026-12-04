"""Optional extension: LDA topic trends across decades (gensim).

1. Lemmatize all masked paragraphs with spaCy (nouns/verbs/adjectives, no stopwords).
2. Choose the number of topics K by c_v coherence.
3. Chart each topic's share of the news in each decade (heatmap).
4. Topic-only classifier: logistic regression on each paragraph's topic mixture.
   This gives another measure of how much decade signal is pure "what it's about".

Topics are fit once on training text from all decades (global topics), then each
decade's share of every topic is measured. Topic names are NOT produced by LDA:
`topic_examples.md` lists each topic's top words and highest-scoring paragraphs so
labels can be checked by reading real examples.

Outputs: outputs/lda/{coherence.png, topic_heatmap.png, topics.json, topic_examples.md,
         topic_share_by_decade.csv, metrics.json}
Usage:   python src/lda_topics.py [--k 10 15 20 25]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import spacy  # noqa: E402
from gensim.corpora import Dictionary  # noqa: E402
from gensim.models import LdaModel  # noqa: E402
from gensim.models.coherencemodel import CoherenceModel  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from evaluate import OUTPUTS, score  # noqa: E402
from train_utils import PROC, load_splits  # noqa: E402

KEEP_POS = {"NOUN", "PROPN", "VERB", "ADJ"}
DROP = {"num", "month", "mr", "mrs", "miss", "say", "year", "day", "today", "yesterday", "week", "time"}


def lemmatize(texts):
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    out = []
    for doc in nlp.pipe(texts, batch_size=256, n_process=4):
        out.append([t.lemma_.lower() for t in doc
                    if t.pos_ in KEEP_POS and t.is_alpha and not t.is_stop and len(t) > 2
                    and t.lemma_.lower() not in DROP])
    return out


def cached_lemmas(df):
    """Lemmas for df (train+val+test concatenated), cached by id in data/processed/lda_lemmas.json."""
    path = PROC / "lda_lemmas.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    missing = [i for i in df["id"].astype(str) if i not in cache]
    if missing:
        sub = df[df["id"].astype(str).isin(set(missing))]
        cache.update(dict(zip(sub["id"].astype(str), lemmatize(sub["text"]))))
        path.write_text(json.dumps(cache))
    return [cache[str(i)] for i in df["id"]]


def relevant_words(lda, dictionary, topic, topn=10, lam=0.6):
    """Sievert & Shirley (2014) relevance: lam*log p(w|t) + (1-lam)*log(p(w|t)/p(w)).

    lam=1 is the usual "most frequent words"; lam=0.6 (their recommended value)
    down-weights words that are common in every topic (home, family, new...).
    """
    phi = lda.get_topics()[topic]
    pw = np.array([dictionary.cfs.get(i, 1) for i in range(len(dictionary))], dtype=float)
    pw /= pw.sum()
    rel = lam * np.log(phi) + (1 - lam) * np.log(phi / pw)
    return [dictionary[i] for i in np.argsort(-rel)[:topn]]


def doc_topics(lda, corpus, k):
    M = np.zeros((len(corpus), k))
    for i, bow in enumerate(corpus):
        for t, p in lda.get_document_topics(bow, minimum_probability=0):
            M[i, t] = p
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[10, 15, 20, 25])
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--fit-docs", type=int, default=20000, help="random training subset used to fit LDA / pick k")
    args = ap.parse_args()
    out = OUTPUTS / "lda"
    out.mkdir(parents=True, exist_ok=True)

    train, val, test, decades = load_splits()
    df = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")], ignore_index=True)
    texts = cached_lemmas(df)
    # Vocabulary, LDA fit and k selection use training docs only; val/test are
    # only transformed (keeps the topic-mixture classifier's test score honest).
    tr_idx = np.where(df["split"] == "train")[0]
    tr_texts = [texts[i] for i in tr_idx]
    dictionary = Dictionary(tr_texts)
    dictionary.filter_extremes(no_below=10, no_above=0.3)
    corpus = [dictionary.doc2bow(t) for t in texts]
    fit_idx = np.random.default_rng(42).choice(tr_idx, size=min(args.fit_docs, len(tr_idx)), replace=False)
    tr_corpus, tr_texts = [corpus[i] for i in fit_idx], [texts[i] for i in fit_idx]
    print(f"docs={len(corpus):,} (train {len(tr_idx):,}) vocab={len(dictionary):,}")
    coherence, models = [], {}
    for k in args.k:
        lda = LdaModel(tr_corpus, id2word=dictionary, num_topics=k, passes=args.passes, random_state=42, alpha="auto")
        c = CoherenceModel(model=lda, texts=tr_texts, dictionary=dictionary, coherence="c_v").get_coherence()
        coherence.append(c)
        models[k] = lda
        print(f"k={k:3d}  c_v coherence={c:.4f}", flush=True)
    best_k = args.k[int(np.argmax(coherence))]
    lda = models[best_k]
    print(f"best k = {best_k}")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(args.k, coherence, marker="o")
    ax.set_xlabel("Number of topics (k)")
    ax.set_ylabel("c_v coherence")
    ax.set_title("LDA: choosing k")
    fig.tight_layout()
    fig.savefig(out / "coherence.png", dpi=150)
    plt.close(fig)

    topics = {t: [w for w, _ in lda.show_topic(t, topn=10)] for t in range(best_k)}
    distinctive = {t: relevant_words(lda, dictionary, t) for t in range(best_k)}
    M = doc_topics(lda, corpus, best_k)
    share = pd.DataFrame(M, columns=[f"T{t}" for t in range(best_k)]).groupby(df["decade"].values).mean()
    share.index = [f"{d}s" for d in share.index]
    share.round(4).to_csv(out / "topic_share_by_decade.csv")
    (out / "topics.json").write_text(json.dumps({t: {"most_frequent": topics[t], "most_distinctive": distinctive[t]}
                                                 for t in range(best_k)}, indent=2))

    # Highest-scoring training paragraphs per topic (for checking human labels).
    lines = ["# LDA topics: top words and the paragraphs that score highest on each", "",
             "LDA only outputs word lists; any topic *name* is a human interpretation. Read the examples to check it.",
             "*Frequent* = highest p(word | topic). *Distinctive* = Sievert & Shirley relevance (lambda = 0.6),",
             "which down-weights words that are common in every topic.", ""]
    is_train = (df["split"] == "train").values
    for t in range(best_k):
        top_docs = np.argsort(-np.where(is_train, M[:, t], -1))[:6]
        decades_of_top = pd.Series(df["decade"].values[np.argsort(-np.where(is_train, M[:, t], -1))[:200]]).value_counts().head(3)
        lines += [f"## T{t}", f"**Frequent:** {', '.join(topics[t])}  ", f"**Distinctive:** {', '.join(distinctive[t])}  ",
                  f"Top-200 paragraphs come mostly from: {', '.join(f'{d}s ({n})' for d, n in decades_of_top.items())}", ""]
        lines += [f"- ({df['decade'].iloc[i]}s, {M[i, t]:.0%}) {df['text'].iloc[i][:220]}" for i in top_docs]
        lines.append("")
    (out / "topic_examples.md").write_text("\n".join(lines))

    # Heatmap: rows = topics (sorted by the decade where they peak), columns = decades.
    order = share.values.argmax(0).argsort()
    lift = share.div(share.mean(axis=0), axis=1).T.iloc[order]  # share relative to the topic's average
    fig, ax = plt.subplots(figsize=(12, 0.45 * best_k + 1.5))
    im = ax.imshow(lift.values, cmap="RdBu_r", vmin=0.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(share.index)), share.index, rotation=45, ha="right")
    ax.set_yticks(range(best_k), [f"T{t}: {', '.join(distinctive[t][:5])}" for t in lift.index.str[1:].astype(int)], fontsize=8)
    ax.set_title("LDA topic share by decade (labels = most distinctive words; red = over-represented)")
    fig.colorbar(im, ax=ax, fraction=0.03, label="share / average")
    fig.tight_layout()
    fig.savefig(out / "topic_heatmap.png", dpi=150)
    plt.close(fig)

    # Topic-mixture classifier (train on train docs, C tuned on val over a wide grid).
    # Topic proportions are standardized; raw proportions are tiny and LR underfit.
    split = df["split"].values
    scaler = StandardScaler().fit(M[split == "train"])
    Z = scaler.transform(M)
    best = None
    for C in (0.01, 0.1, 1, 10, 100, 1000):
        m = LogisticRegression(C=C, max_iter=5000).fit(Z[split == "train"], df["decade"][split == "train"])
        acc = score(df["decade"][split == "val"], m.predict(Z[split == "val"]))["accuracy"]
        if best is None or acc > best[0]:
            best = (acc, C, m)
    _, C, clf = best
    metrics = {"model": "lda_topics_lr", "k": best_k, "coherence": dict(zip(map(str, args.k), map(float, coherence))),
               "C": C, "test": score(df["decade"][split == "test"], clf.predict(Z[split == "test"]))}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    for t in lift.index:
        peak = share[t].idxmax()
        print(f"{t} (peaks {peak}): frequent = {', '.join(topics[int(t[1:])][:6])} | distinctive = {', '.join(distinctive[int(t[1:])][:6])}")


if __name__ == "__main__":
    main()
