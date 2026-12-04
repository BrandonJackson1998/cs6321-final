"""Lecture 4 deep-dive: n-gram order and smoothing, plus text sampled from each decade's LM.

For each LM type we report:
  * validation perplexity of each decade's LM on its *own* decade's text (lower = better LM)
  * classification accuracy (assign the decade whose LM is least surprised)

LM types: unigram, add-1 (Laplace) bigram, interpolated bigram, interpolated trigram.
Lecture 4 says to choose interpolation weights that maximize held-out probability. We
compare that with the weights that maximize classification accuracy (ngram_lm.py), then
sample paragraphs from each decade's trigram LM (a "write like the 1880s" slide).

Outputs: outputs/ngram_analysis/{results.json, samples.md}
Usage:   python src/ngram_analysis.py
"""
import json
from collections import Counter
from itertools import product

import numpy as np

from evaluate import OUTPUTS, score
from ngram_lm import PerplexityScorer, TrigramLM
from text_utils import tokenize
from train_utils import load_splits

# Interpolation weights (uni, bi, tri). Trigram uses ngram_lm.py's val-tuned weights if present.
# Generation uses trigram-heavy weights: interpolating in a 30% unigram (best for perplexity)
# injects random frequent words into samples. Unseen contexts still back off.
SAMPLE_LAMBDAS = (0.02, 0.18, 0.8)
TYPES = {"unigram": (1.0, 0.0, 0.0), "bigram_interp": (0.3, 0.7, 0.0), "trigram_interp": None}  # trigram = accuracy-tuned


def laplace_bigram_components(lm: TrigramLM, docs):
    """Per-token add-1 bigram probabilities: (c(v,w) + 1) / (c(v) + V)."""
    out = []
    for toks in docs:
        seq = lm._seq(toks)
        out.append(np.array([(lm.bi[(v, w)] + 1) / (lm.bi_ctx[v] + lm.V) for v, w in zip(seq[1:], seq[2:])]))
    return out


def own_decade_perplexity(pp, decades, labels):
    """Mean over decades of: median perplexity of decade d's LM on decade d's text."""
    return float(np.mean([np.median(pp[labels == d, j]) for j, d in enumerate(decades)]))


def main():
    train, val, test, decades = load_splits()
    labels = np.array(decades)
    tok = {k: [tokenize(t) for t in df["text"]] for k, df in (("train", train), ("val", val), ("test", test))}
    counts = Counter(t for d in tok["train"] for t in d)
    vocab = {w for w, c in counts.items() if c >= 2}
    models = {d: TrigramLM([tok["train"][i] for i in np.where(train["decade"] == d)[0]], vocab) for d in decades}

    tuned = OUTPUTS / "ngram_lm/metrics.json"
    TYPES["trigram_interp"] = tuple(json.loads(tuned.read_text())["lambdas_uni_bi_tri"]) if tuned.exists() else (0.6, 0.2, 0.2)

    results = {}
    scorers = {k: PerplexityScorer(models, tok[k]) for k in ("val", "test")}
    for name, lam in TYPES.items():
        pp_val, pp_test = scorers["val"].perplexities(lam), scorers["test"].perplexities(lam)
        results[name] = {"lambdas": lam, "val_perplexity_own_decade": round(own_decade_perplexity(pp_val, decades, val["decade"].values), 1),
                         "val_acc": score(val["decade"], labels[pp_val.argmin(1)])["accuracy"],
                         "test": score(test["decade"], labels[pp_test.argmin(1)])}

    # Add-1 bigram (Lecture 4 Laplace smoothing).
    for split, df in (("val", val), ("test", test)):
        pp = np.empty((len(df), len(decades)))
        for j, lm in enumerate(models.values()):
            pp[:, j] = [np.exp(-np.log(p).mean()) for p in laplace_bigram_components(lm, tok[split])]
        if split == "val":
            ppv = pp
        else:
            results["bigram_add1"] = {"val_perplexity_own_decade": round(own_decade_perplexity(ppv, decades, val["decade"].values), 1),
                                      "val_acc": score(val["decade"], labels[ppv.argmin(1)])["accuracy"],
                                      "test": score(test["decade"], labels[pp.argmin(1)])}

    # Lecture 4: tune lambdas to maximize held-out probability (minimize own-decade val perplexity).
    grid = [(l1, l2, round(1 - l1 - l2, 2)) for l1, l2 in product((0.02, 0.05, 0.1, 0.2, 0.3), (0.1, 0.2, 0.3, 0.4, 0.5))
            if l1 + l2 < 1]
    pp_by_lam = {lam: own_decade_perplexity(scorers["val"].perplexities(lam), decades, val["decade"].values) for lam in grid}
    lm_lam = min(pp_by_lam, key=pp_by_lam.get)
    pp_val, pp_test = scorers["val"].perplexities(lm_lam), scorers["test"].perplexities(lm_lam)
    results["trigram_pp_tuned"] = {"lambdas": lm_lam, "val_perplexity_own_decade": round(pp_by_lam[lm_lam], 1),
                                   "val_acc": score(val["decade"], labels[pp_val.argmin(1)])["accuracy"],
                                   "test": score(test["decade"], labels[pp_test.argmin(1)])}

    print(f"{'LM':18s} {'lambdas':>18s} {'own-decade val PP':>18s} {'val acc':>8s} {'test acc':>9s}")
    for name in ("unigram", "bigram_add1", "bigram_interp", "trigram_interp", "trigram_pp_tuned"):
        r = results[name]
        lam = str(tuple(r["lambdas"])) if "lambdas" in r else "add-1"
        print(f"{name:18s} {lam:>18s} {r['val_perplexity_own_decade']:18.1f} {r['val_acc']:8.3f} {r['test']['accuracy']:9.3f}")

    out = OUTPUTS / "ngram_analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))

    rng = np.random.default_rng(7)
    lines = ["# Paragraphs sampled from each decade's trigram LM", "",
             f"Trigram-heavy weights {SAMPLE_LAMBDAS} (uni, bi, tri) with backoff, temperature 0.7; <num>/<month> are the masks.", ""]
    for d, lm in models.items():
        lines.append(f"## {d}s")
        for _ in range(2):
            lines.append("- " + " ".join(lm.sample(SAMPLE_LAMBDAS, rng, max_len=40, temperature=0.7)))
        lines.append("")
    (out / "samples.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
