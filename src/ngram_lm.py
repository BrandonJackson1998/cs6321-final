"""N-gram language model classifier: one LM per decade, pick the least surprised.

Each decade gets its own interpolated trigram LM (built from counts, no
libraries). A paragraph is assigned to the decade whose LM gives it the
lowest perplexity. Interpolation weights and n are tuned on the validation set.

    P(w | u, v) = l3 * P_ML(w | u, v) + l2 * P_ML(w | v) + l1 * P_addk(w)

Usage: python src/ngram_lm.py
"""
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import save_results, score
from text_utils import tokenize  # noqa: F401  (re-exported for older imports)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
MODEL = "ngram_lm"
BOS, EOS, UNK = "<s>", "</s>", "<unk>"
class TrigramLM:
    """Interpolated trigram LM from counts.

    Unseen contexts back off to the next-lower order (instead of contributing
    zero), so P(. | u, v) always sums to 1 over the vocabulary.
    """

    def __init__(self, docs: list[list[str]], vocab: set[str], k: float = 0.1):
        self.vocab, self.k = vocab, k
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        self.bi_ctx, self.tri_ctx = Counter(), Counter()
        for toks in docs:
            seq = self._seq(toks)
            for u, v, w in zip(seq, seq[1:], seq[2:]):
                self.uni[w] += 1
                self.bi[(v, w)] += 1
                self.bi_ctx[v] += 1
                self.tri[(u, v, w)] += 1
                self.tri_ctx[(u, v)] += 1
        self.n_tokens = sum(self.uni.values())
        self.V = len(vocab) + 2  # vocab + UNK + EOS (BOS is never predicted)

    def _seq(self, toks):
        return [BOS, BOS] + [t if t in self.vocab else UNK for t in toks] + [EOS]

    def components(self, toks: list[str]) -> np.ndarray:
        """[n_tokens, 3] array of (unigram, bigram, trigram) probabilities per token."""
        seq = self._seq(toks)
        rows = []
        for u, v, w in zip(seq, seq[1:], seq[2:]):
            p1 = (self.uni[w] + self.k) / (self.n_tokens + self.k * self.V)
            c2 = self.bi_ctx[v]
            p2 = self.bi[(v, w)] / c2 if c2 else p1
            c3 = self.tri_ctx[(u, v)]
            p3 = self.tri[(u, v, w)] / c3 if c3 else p2
            rows.append((p1, p2, p3))
        return np.asarray(rows)

    def prob(self, w: str, u: str, v: str, lambdas) -> float:
        """P(w | u, v), used by tests to check the distribution sums to 1."""
        l1, l2, l3 = lambdas
        p1 = (self.uni[w] + self.k) / (self.n_tokens + self.k * self.V)
        p2 = self.bi[(v, w)] / self.bi_ctx[v] if self.bi_ctx[v] else p1
        p3 = self.tri[(u, v, w)] / self.tri_ctx[(u, v)] if self.tri_ctx[(u, v)] else p2
        return l1 * p1 + l2 * p2 + l3 * p3


    # ---- generation (Lecture 4 "sampling") ------------------------------------
    def _build_sampler(self):
        self._words = sorted(self.vocab) + [UNK, EOS]
        idx = {w: i for i, w in enumerate(self._words)}
        self._uni_vec = np.array([(self.uni[w] + self.k) / (self.n_tokens + self.k * self.V) for w in self._words])
        self._next_bi, self._next_tri = {}, {}
        for (v, w), c in self.bi.items():
            self._next_bi.setdefault(v, ([], []))
            self._next_bi[v][0].append(idx[w]); self._next_bi[v][1].append(c)
        for (u, v, w), c in self.tri.items():
            self._next_tri.setdefault((u, v), ([], []))
            self._next_tri[(u, v)][0].append(idx[w]); self._next_tri[(u, v)][1].append(c)

    def _ml_vec(self, table, ctx, fallback):
        if ctx not in table:
            return fallback
        ids, counts = table[ctx]
        vec = np.zeros(len(self._words))
        vec[ids] = counts
        return vec / vec.sum()

    def sample(self, lambdas, rng, max_len=40, temperature=1.0):
        """Generate one paragraph token by token from the interpolated distribution."""
        if not hasattr(self, "_words"):
            self._build_sampler()
        l1, l2, l3 = lambdas
        unk = len(self._words) - 2
        u, v, out = BOS, BOS, []
        for _ in range(max_len):
            p_bi = self._ml_vec(self._next_bi, v, self._uni_vec)
            p_tri = self._ml_vec(self._next_tri, (u, v), p_bi)
            p = l1 * self._uni_vec + l2 * p_bi + l3 * p_tri
            p[unk] = 0  # don't generate <unk>
            p = p ** (1 / temperature)
            w = self._words[rng.choice(len(p), p=p / p.sum())]
            if w == EOS:
                break
            out.append(w)
            u, v = v, w
        return out


class PerplexityScorer:
    """Caches per-token component probabilities for every (doc, LM) pair once,
    so scoring a new set of interpolation weights is a single vectorized pass."""

    def __init__(self, models: dict, docs: list[list[str]]):
        lengths = np.array([len(t) + 1 for t in docs])  # + EOS
        self.doc_idx = np.repeat(np.arange(len(docs)), lengths)
        self.lengths = lengths
        self.comps = [np.concatenate([lm.components(t) for t in docs]) for lm in models.values()]

    def perplexities(self, lambdas) -> np.ndarray:
        """Matrix [n_docs, n_decades] of perplexities."""
        lam = np.asarray(lambdas)
        out = np.empty((len(self.lengths), len(self.comps)))
        for j, P in enumerate(self.comps):
            logp = np.bincount(self.doc_idx, weights=np.log(P @ lam), minlength=len(self.lengths))
            out[:, j] = np.exp(-logp / self.lengths)
        return out


def main():
    train, val, test = (pd.read_csv(PROC / f"{s}.csv") for s in ("train", "val", "test"))
    tok = {name: [tokenize(t) for t in df["text"]] for name, df in
           (("train", train), ("val", val), ("test", test))}

    # Shared vocabulary: words seen >= 2 times in training (others -> <unk>).
    counts = Counter(t for toks in tok["train"] for t in toks)
    vocab = {w for w, c in counts.items() if c >= 2}
    decades = sorted(train["decade"].unique())
    models = {d: TrigramLM([tok["train"][i] for i in np.where(train["decade"] == d)[0]], vocab)
              for d in decades}
    labels = np.array(decades)

    # Tune interpolation weights on validation (l3 = 0 means a bigram model).
    grid = [(l1, l2, round(1 - l1 - l2, 2)) for l1, l2 in product((0.1, 0.3, 0.5, 0.6, 0.7, 0.8), (0.1, 0.2, 0.3, 0.5, 0.7))
            if l1 + l2 <= 1.0]
    val_scorer, test_scorer = PerplexityScorer(models, tok["val"]), PerplexityScorer(models, tok["test"])
    results = []
    for lam in grid:
        pred = labels[val_scorer.perplexities(lam).argmin(1)]
        acc = score(val["decade"], pred)["accuracy"]
        results.append((acc, lam))
        print(f"lambdas (uni, bi, tri)={lam}  val acc={acc:.4f}")
    best_acc, best = max(results)

    val_pred = labels[val_scorer.perplexities(best).argmin(1)]
    pp_test = test_scorer.perplexities(best)
    pred = labels[pp_test.argmin(1)]
    metrics = {"model": MODEL, "lambdas_uni_bi_tri": best, "vocab_size": len(vocab),
               "val": score(val["decade"], val_pred), "test": score(test["decade"], pred)}
    out = save_results(MODEL, metrics, test["decade"], pred, decades)
    pd.DataFrame({"id": test["id"], "decade": test["decade"], "pred": pred}).to_csv(out / "test_predictions.csv", index=False)

    # Language drift: median perplexity of each decade's test text under each decade's LM.
    drift = pd.DataFrame(pp_test, columns=[f"{d}s LM" for d in decades])
    drift["true"] = [f"{d}s text" for d in test["decade"]]
    drift.groupby("true").median().reindex([f"{d}s text" for d in decades]).round(0).to_csv(out / "perplexity_matrix.csv")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
