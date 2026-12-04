"""Per-decade LDA: what did each era talk about, in its own terms?

Complements lda_topics.py (one global model, topics compared across decades). Here
each decade gets its own LDA model fit on that decade's training paragraphs, so
topics are specific to the era. They are NOT comparable across decades: topic 3 of
the 1880s has nothing to do with topic 3 of the 1990s.

For each decade: k chosen by c_v coherence from --k; topics reported with their
most frequent and most distinctive (Sievert & Shirley relevance) words, their share
of the decade, and the 2 highest-scoring paragraphs.

Outputs: outputs/lda_by_decade/{topics_by_decade.md, topics_by_decade.json}
Usage:   python src/lda_by_decade.py [--k 6 8 10]
"""
import argparse
import json

import numpy as np
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.models.coherencemodel import CoherenceModel

from evaluate import OUTPUTS
from lda_topics import cached_lemmas, doc_topics, relevant_words
from train_utils import load_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[6, 8, 10])
    ap.add_argument("--passes", type=int, default=10)
    args = ap.parse_args()
    out = OUTPUTS / "lda_by_decade"
    out.mkdir(parents=True, exist_ok=True)

    train, val, test, decades = load_splits()
    import pandas as pd
    df = pd.concat([train, val, test], ignore_index=True)
    lemmas = cached_lemmas(df)  # shared cache with lda_topics.py
    train_lemmas = lemmas[: len(train)]

    lines = ["# Per-decade LDA topics", "",
             "Each decade has its own LDA model (fit on its 5,000 training paragraphs). Topics are era-specific and",
             "not comparable across decades. *Distinctive* words use Sievert & Shirley relevance (lambda = 0.6).", ""]
    results = {}
    for d in decades:
        idx = np.where(train["decade"].values == d)[0]
        texts = [train_lemmas[i] for i in idx]
        dictionary = Dictionary(texts)
        dictionary.filter_extremes(no_below=5, no_above=0.3)
        corpus = [dictionary.doc2bow(t) for t in texts]
        best = None
        for k in args.k:
            lda = LdaModel(corpus, id2word=dictionary, num_topics=k, passes=args.passes, random_state=42, alpha="auto")
            c = CoherenceModel(model=lda, texts=texts, dictionary=dictionary, coherence="c_v").get_coherence()
            if best is None or c > best[0]:
                best = (c, k, lda)
        c, k, lda = best
        M = doc_topics(lda, corpus, k)
        share = M.mean(0)
        order = np.argsort(-share)
        results[int(d)] = []
        lines += [f"## {d}s (k = {k}, coherence {c:.3f})", ""]
        for t in order:
            freq = [w for w, _ in lda.show_topic(int(t), topn=8)]
            dist = relevant_words(lda, dictionary, int(t), topn=8)
            ex = [train["text"].iloc[idx[i]][:200] for i in np.argsort(-M[:, t])[:2]]
            results[int(d)].append({"topic": int(t), "share": round(float(share[t]), 4),
                                    "most_frequent": freq, "most_distinctive": dist, "examples": ex})
            lines += [f"**{share[t]:.0%} of the decade.** Distinctive: {', '.join(dist)}  ",
                      f"Frequent: {', '.join(freq)}  "] + [f"> {e}…  " for e in ex] + [""]
        print(f"{d}s k={k} c_v={c:.3f} | top topic: {', '.join(results[int(d)][0]['most_distinctive'][:6])}", flush=True)
    (out / "topics_by_decade.md").write_text("\n".join(lines))
    (out / "topics_by_decade.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
