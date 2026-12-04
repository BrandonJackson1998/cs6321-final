import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ngram_lm import BOS, EOS, UNK, PerplexityScorer, TrigramLM, tokenize  # noqa: E402

DOCS = [tokenize("the senate met to day upon the bill ."), tokenize("the house met to day .")]
VOCAB = {w for d in DOCS for w in d}
LAMBDAS = (0.5, 0.3, 0.2)


def test_tokenize_keeps_contractions_and_punctuation():
    assert tokenize("He didn't go -- NUM men, MONTH.") == ["he", "didn't", "go", "-", "-", "<num>", "men", ",", "<month>", "."]


def test_tokenize_placeholders_do_not_collide_with_words():
    assert tokenize("last month MONTH NUM, ENTPERSON met a person at URL") == \
        ["last", "month", "<month>", "<num>", ",", "<person>", "met", "a", "person", "at", "<url>"]


def test_distribution_sums_to_one_for_seen_and_unseen_contexts():
    lm = TrigramLM(DOCS, VOCAB)
    outcomes = sorted(VOCAB) + [UNK, EOS]
    for u, v in [(BOS, BOS), ("the", "senate"), ("bill", "senate"), (UNK, UNK)]:  # seen, seen, unseen, unseen
        total = sum(lm.prob(w, u, v, LAMBDAS) for w in outcomes)
        assert math.isclose(total, 1.0, rel_tol=1e-9), (u, v, total)


def test_components_match_prob():
    lm = TrigramLM(DOCS, VOCAB)
    toks = tokenize("the senate met .")
    comps = lm.components(toks)
    assert comps.shape == (len(toks) + 1, 3)
    seq = [BOS, BOS] + toks + [EOS]
    expected = [lm.prob(w, u, v, LAMBDAS) for u, v, w in zip(seq, seq[1:], seq[2:])]
    assert np.allclose(comps @ np.array(LAMBDAS), expected)


def test_scorer_prefers_matching_lm():
    old = TrigramLM([tokenize("to day upon the morrow , the steamer arrived .")] * 3, VOCAB | {"morrow", "steamer", "arrived", ","})
    new = TrigramLM([tokenize("the company said on tuesday that it would .")] * 3, VOCAB | {"company", "said", "tuesday", "it", "would", "on", "that"})
    pp = PerplexityScorer({"old": old, "new": new}, [tokenize("to day the steamer arrived ."), tokenize("the company said it would .")]).perplexities(LAMBDAS)
    assert pp[0, 0] < pp[0, 1] and pp[1, 1] < pp[1, 0]


def test_sample_only_uses_vocab_and_stops():
    lm = TrigramLM(DOCS * 5, VOCAB)
    rng = np.random.default_rng(0)
    for _ in range(5):
        out = lm.sample((0.1, 0.3, 0.6), rng, max_len=30)
        assert len(out) <= 30 and set(out) <= VOCAB
