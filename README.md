# Reading the Decades

**CS-6321 Natural Language Processing: Final Project (Brandon Jackson, Fall 2026)**

Can an NLP model tell when a *New York Times* article was written, just from its first paragraph?
Given a 40-word lead paragraph with every date clue removed, predict the decade it was published
(14 decades: 1850s–1890s and 1930s–2010s). Then ask *what* the models learn: writing style, or the
historical events and topics of each era?

## Headline results (test set, 2,800 paragraphs, 200 per decade)

| Model | Exact decade | Within ±1 decade | Median error (years) | Within 10 years | Course topic |
|---|---|---|---|---|---|
| *Random guessing* | *7.1%* | *19.4%* | — | — | |
| N-gram LM per decade (lowest perplexity) | 44.9% | 75.2% | 5.5 | 64.2% | L4 |
| TF-IDF + logistic regression | 47.2% | 75.4% | 5.5 | 65.1% | L3–L5 |
| **BiLSTM + GloVe** (ties TF-IDF on exact; best from-scratch model on ±1 and years off) | 47.1% | 77.7% | 5.5 | 66.6% | L7–L10 |
| Transformer built from scratch | 44.0% | 74.7% | 6.5 | 62.1% | L11–L12 |
| **DistilBERT fine-tuned** (pretrained reference) | 52.6% | 83.8% | 4.5 | 73.2% | L13 |

Exact-decade accuracy undersells the models because decade boundaries are artificial: a 1959
paragraph and a 1961 paragraph read alike. Years ending in 0 are most often guessed as the *previous*
decade, and years ending in 9 as the *next* one (see [Error in years](#how-wrong-is-wrong-error-in-years)).

## Data

[NYT Article Lead Paragraphs, 1851–2017](https://www.kaggle.com/datasets/parsonsandrew1/nytimes-article-lead-paragraphs-18512017)
(Kaggle, collected from the official NYT Archive API, non-commercial use).

| | |
|---|---|
| Raw | 8,005,181 dated lead paragraphs, 2.8 GB TSV |
| Gap | The archive is missing 1906–1930 (1900–1904 exist; `--include-1900s` adds them as a 15th class) |
| Used | 14 decades; per decade **5,000 train / 200 val / 200 test** = 75,600 paragraphs |
| Window | Every paragraph has ≥ 40 words after cleaning and is cut to **exactly 40 words** |

### Preprocessing and leakage control (`src/text_utils.py`, `src/make_splits.py`)
The task is to date the *language*, so everything that reveals the date some other way is removed:

| Leak | Example | Fix |
|---|---|---|
| Numbers / years | `1923`, `$1,000`, `23d Regiment`, `11am` | → `NUM` |
| Month names | `Jan. 29`, `Sept 3`, `September`, `OCTOBER` | → `MONTH` (all-caps `MAY`/`MARCH` only before a number: they're usually verbs) |
| Web-era markup (1990s+) | `<b>…</b>`, `&#8217;`, `&amp;`, `http://www.nytimes.com/…` | BeautifulSoup + `html.unescape` (Lecture 2); URLs → `URL` |
| Accents / non-ASCII (only in 2000s+ text) | `café`, `»`, `£` | NFKD → ASCII (Lecture 2 accent removal) |
| Digital typography | curly quotes `“ ”`, em dash `—`, `…` | → ASCII `" -- ...` |
| Archive encoding (1980s–2000s) | `''junk bonds''` | → `"junk bonds"` |
| Archive prefix (1980s) | `LEAD: The Israeli Navy...` | stripped |
| **Paragraph length** | 1960s ≈ 35 words vs 1990s ≈ 95. A word-count-only classifier scored 16% (2.3× chance) | fixed 40-word window |
| Duplicates | repeated notices | dropped (exact, before and after cleaning) |

Checks: no digits, markup or non-ASCII characters remain; zero train/val/test text overlap; only 5 of
2,800 test paragraphs share an opening template with a training paragraph (a recurring daily casualty
notice and two list columns). Case is preserved for spaCy NER; every model uses **one shared
tokenizer** (`text_utils.tokenize`: lowercase words + punctuation, with `<num>` / `<month>` /
`<url>` / `<person>` placeholders that can't collide with real words).

## Models

| Model | Script | What's built by hand |
|---|---|---|
| N-gram LM classifier | `src/ngram_lm.py` | Interpolated trigram LM from counts, backoff for unseen contexts, perplexity scorer (λ tuned on val) |
| TF-IDF + LR | `src/baseline_tfidf_lr.py` | Uni+bigrams over the shared tokenizer |
| TF-IDF cosine kNN | `src/retrieval_knn.py` | Similarity-weighted top-k vote (retrieval, L3/L14) |
| BiLSTM | `src/bilstm.py` | GloVe 100d vs random embeddings, packed sequences, max+mean pooling |
| Transformer encoder | `src/transformer.py` | Scaled dot-product + multi-head self-attention, sinusoidal positions, pre-norm blocks, [CLS] head (4 layers, 8 heads, d=256, picked on **val**) |
| DistilBERT, frozen | `src/retrieval_knn.py` | Mean-pooled frozen embeddings → kNN and LR (L13: features vs. fine-tuning) |
| DistilBERT, fine-tuned | `src/distilbert.py` | Pretrained reference (not built from scratch), dynamic padding |

Every model is scored by `src/evaluate.py`: accuracy, macro-F1, mean decades off (using real years,
so 1890s→1930s counts as 4), and within-1-decade accuracy; `src/compare_models.py` adds
within-k (k = 0–3) for every model, and `src/year_error_analysis.py` measures error in years.

### All results (test set)

| Model | Accuracy | Macro-F1 | Mean decades off | ±1 | ±2 | ±3 | Median yrs off | Train time |
|---|---|---|---|---|---|---|---|---|
| N-gram LM per decade (lowest perplexity) | 44.9% | 0.451 | 1.13 | 75.2% | 87.3% | 92.7% | 5.5 | — |
| TF-IDF cosine kNN (k=50) | 41.7% | 0.414 | 1.67 | 68.0% | 80.5% | 85.6% | 7.5 | — |
| TF-IDF + logistic regression | 47.2% | 0.470 | 1.23 | 75.4% | 86.7% | 91.0% | 5.5 | — |
| BiLSTM, random embeddings | 45.6% | 0.454 | 1.15 | 77.5% | 88.4% | 92.1% | 5.5 | 8 min |
| **BiLSTM + GloVe** (ties TF-IDF on exact; best from-scratch model on ±1 and years off) | 47.1% | 0.466 | 1.07 | 77.7% | 88.5% | 92.8% | 5.5 | 4 min |
| Transformer built from scratch | 44.0% | 0.433 | 1.24 | 74.7% | 86.2% | 90.8% | 6.5 | 9 min |
| DistilBERT frozen + kNN | 36.0% | 0.356 | 1.55 | 66.2% | 80.4% | 87.6% | 8.5 | — |
| DistilBERT frozen + LR | 42.7% | 0.425 | 1.22 | 73.0% | 86.2% | 91.6% | 6.5 | — |
| **DistilBERT fine-tuned** (pretrained reference) | 52.6% | 0.528 | 0.79 | 83.8% | 93.8% | 96.3% | 4.5 | 17 min |
| *LDA topic mixture + LR (k=10)* | 13.9% | 0.118 | 4.39 | 31.3% | | | | |
| *Random guessing* | 7.1% | | | 19.4% | 29.6% | 37.8% | | |

Transformer size was picked on **validation** accuracy (4 layers, 8 heads, d=256; 6.0M parameters).
Charts: `outputs/model_comparison.png`, `outputs/tolerance_curve.png`, confusion matrices in `outputs/<model>/`.

Single seed (42); differences of about 1 point may be within seed noise.

## Style vs. topic (main analysis question)

`src/text_variants.py` builds four versions of every paragraph with spaCy. Each model is retrained on each one:

| Text version | TF-IDF + LR | BiLSTM + GloVe | DistilBERT |
|---|---|---|---|
| Full text | 47.2% | 47.1% | 52.6% |
| Dateline removed (`WASHINGTON, MONTH NUM.--`) | 42.8% | 43.3% | 49.1% |
| Names/places masked (NER → `<person>`, `<gpe>`…) | 44.5% | 44.1% | 49.7% |
| Style only (content words → POS tags) | 36.2% | 38.7% | 41.6% |
| Topic only (nouns only) | 42.8% | 41.7% | 41.6% |

Chart: `outputs/style_vs_topic_all_models.png`.

Findings:
- **Both style and topic carry signal.** Every stripped-down version stays at 5–6× chance, and none matches the full text.
- **Names and events matter less than the paper's formatting.** Masking every person, place and organization costs 2.7–3.0 points. Removing *just the opening dateline* costs 3.5–4.4 points. Datelines open 20–50% of paragraphs in the 1870s–1970s and almost none before or after, and their punctuation changes by era.
- **Sequence models read style; bag-of-words reads topic.** On topic-only text all three models score about the same (≈42%). On style-only text accuracy climbs with model power: TF-IDF 36.2% → BiLSTM 38.7% → DistilBERT 41.6%.
- **Pretraining only helps on real language.** DistilBERT beats the BiLSTM by 5.5 points on full text but ties it on topic-only text, because chopped-up text isn't English anymore.
- **Fine-tuning matters more than the pretrained features.** Frozen DistilBERT embeddings + LR score 42.7%, below plain TF-IDF. Fine-tuning adds about 10 points (L13: "pretraining learns; fine-tuning adapts").

### Lecture 1 preprocessing ablation (`src/preprocessing_ablation.py`, TF-IDF + LR)

| Preprocessing | Accuracy |
|---|---|
| As used (all tokens) | 47.2% |
| Punctuation removed | 43.9% |
| Stopwords removed | 45.9% |
| Porter stemming | 47.9% |
| spaCy lemmatization | 47.8% |
| Full L1 pipeline (no punctuation, no stopwords, lemmas) | 44.3% |

The "standard" cleanup removes exactly the signal that dates a text: punctuation and function words
are style. Merging word forms (stemming, lemmas) helps slightly.

### LDA topic models (optional extension, Lecture 6)
**Global topics (`src/lda_topics.py`).** One gensim LDA model on spaCy lemmas from all decades' training text
(k = 10 chosen by c_v coherence 0.487 from {10, 15, 20, 25}), then each decade's share of every topic
(`outputs/lda/topic_heatmap.png`). LDA outputs only word lists, so the labels below come from **reading
each topic's highest-scoring paragraphs** (`outputs/lda/topic_examples.md`):

| Topic | Verified from top paragraphs | Peaks |
|---|---|---|
| T2 die, late, daughter, son, wife | Paid death notices | 1990s–2010s (≈1.7× average by the 2010s) |
| T5 street, morning, church, police | Local city news (assaults, fires, church events) | 1850s–1880s |
| T7 island, arrive, railroad, line | Transportation: ships and trains (accidents, arrivals) | 1850s–1880s |
| T3 court, judge, supreme, trial | Courts | 1870s–1880s |
| T9 company, bank, stock, market | Business and economy | 1930s–1950s |
| T4 united, president, government, war | International diplomacy | 1940s–1950s |
| T8 net, share, earn, loss | "COMPANY REPORTS" earnings tables (a column *format*) | 1980s |
| T0 / T1 / T6 | Mixed: committees + 1860s market reports ("produce" = farm commodities: flour, grain); letters/arts/weddings; sports + reviews | — |

Top words can mislead: "daughter" appears in 1,533 paragraphs but only 32% are death notices (most are
wedding announcements). LDA groups words that co-occur, and daughter + son + wife together is 93% death notices.
A classifier on the 10-topic mixture alone scores only **13.9%**. Broad subjects recur in every era, so the
decade signal is in specific words and phrasing, not in what the news covers.

**Per-decade topics (`src/lda_by_decade.py`).** A separate LDA per decade (k from {6, 8, 10} by coherence)
shows each era in its own terms (`outputs/lda_by_decade/topics_by_decade.md`, verified table:
`docs/slides/per_decade_topics.html`): letters to the editor (1850s), government resolutions (1860s), police court (1880s),
party conventions (1890s), stock and commodity markets (1930s), wartime diplomacy (1940s), Eisenhower-era politics (1950s),
presidential campaigns and world leaders (1980s), wedding announcements (1990s), Bush-era government and business (2000s), and
death notices (2010s). Names were checked against each topic's two highest-scoring paragraphs. Per-decade topics are not comparable across decades; the global model is.

### N-gram order and smoothing (`src/ngram_analysis.py`, Lecture 4)

| LM | λ (uni, bi, tri) | Own-decade val perplexity | Test accuracy |
|---|---|---|---|
| Unigram | (1, 0, 0) | 742 | 38.8% |
| Bigram, add-1 (Laplace) | — | 5,583 | 43.4% |
| Bigram, interpolated | (0.3, 0.7, 0) | 323 | 42.8% |
| Trigram, λ tuned for **accuracy** | (0.7, 0.1, 0.2) | 311 | 44.9% |
| Trigram, λ tuned for **perplexity** (L4) | (0.3, 0.4, 0.3) | **289** | 44.1% |

Add-1 is a terrible language model but still a decent classifier; the best LM (lowest perplexity) is
not the best classifier. Sampled paragraphs from every decade's LM: `outputs/ngram_analysis/samples.md`.

### Attention (`src/attention_viz.py`, Lecture 11)
The transformer's [CLS] attention concentrates on era markers: "yesterday" (1800s), "today"
(1930s–80s), "said" (1980s+), datelines, dashes and parentheses. See `outputs/attention/examples.png`.

## Why accuracy is "only" about 50%, and how it improves

1. **It's data-limited.** Accuracy rises steadily with training data on the *same* test set and hasn't
   flattened at 7,000 paragraphs per decade, the most the 2010s can supply under the 40-word window
   (`outputs/learning_curve/learning_curve.png`):

| Training paragraphs per decade | TF-IDF + LR | BiLSTM + GloVe |
|---|---|---|
| 500 | 34.8% | 32.9% |
| 1,000 | 38.0% | 36.1% |
| 2,000 | 42.5% | 38.8% |
| 5,000 | 47.0% | 45.8% |
| 7,000 | 49.1% | 47.8% |

   The BiLSTM needs more data than TF-IDF to catch up. On a different random 5,000-per-decade sample it
   scored 45.8% vs 47.1% in the main run, so seed and sample noise is about ±1.5 points.
2. **It's a hard 14-way task.** Neighboring decades share vocabulary and style, and many paragraphs (sports
   results, notices, lists) are nearly timeless. Most misses are one decade off: DistilBERT is within ±1
   decade 83.8% of the time and within ±2 decades 93.8% of the time (chance: 19.4% / 29.6%).
3. **The clues are intentionally gone.** Dates, numbers, length and formatting artifacts were removed, and each
   paragraph is only 40 words.

Ways to push it higher: more training data (8M paragraphs exist), larger pretrained models (RoBERTa/DeBERTa),
an ordinal-aware loss or year regression, ensembling, and multiple seeds.

## How wrong is wrong? Error in years

Models predict a decade, but every paragraph keeps its exact year, so `src/year_error_analysis.py`
measures the distance from the true year to the midpoint of the predicted decade (no retraining). A 1999
paragraph guessed as "2000s" counts as about 5.5 years off, not "a decade wrong".

Fine-tuned DistilBERT: **median error 4.5 years**, mean 8.67 years, **73.2% within 10 years**, 90.0% within 20 years
(all models: `outputs/year_error/year_error_summary.csv`).

**Decade edges blur.** Accuracy by the last digit of the true year (DistilBERT; `outputs/year_error/boundary_effect.png`):

| Year ends in … | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Exact decade right | 47% | 52% | 51% | 54% | 56% | 55% | 58% | 53% | 53% | 47% |
| Guessed previous decade | 28% | 26% | 19% | 16% | 12% | 10% | 10% | 9% | 9% | 11% |
| Guessed next decade | 9% | 8% | 10% | 13% | 17% | 18% | 18% | 20% | 21% | 28% |

Years ending in 0 drift back to the previous decade (28%), and years ending in 9 drift forward (28%).
Mid-decade years are most accurate. The models learn a smooth timeline, and decade boundaries are
artificial cut-offs, which is why within ±1 decade is the fairer headline number.

## Presentation
`docs/slides/Reading_the_Decades_Jackson.html` is a self-contained deck (open in a browser: **F** fullscreen,
**→/←** navigate, **R** reveal, **N** speaker notes; Print → Save as PDF for a one-slide-per-page PDF).
Speaker script with timings: `docs/slides/presentation_script.md`. Rebuild: `python src/slide_charts.py && python docs/slides/build_slides.py`.

## Setup and reproduction

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
.venv/bin/python src/download_data.py   # Kaggle token in ~/.kaggle/access_token
.venv/bin/python src/prepare_data.py    # one pass over 8M rows (~45 s): year stats + 30k pool per decade
scripts/run_all.sh                      # everything else (~3.5 h on Apple MPS, mostly DistilBERT)
scripts/run_all.sh --from distilbert.py # resume from a step
.venv/bin/python -m pytest -q tests     # unit tests: masking, tokenizer, LM normalization, attention, BiLSTM padding
```

GloVe: download `glove.6B.zip` from https://huggingface.co/stanfordnlp/glove (Stanford's server was
unreachable) and extract `glove.6B.100d.txt` into `data/raw/glove/`.

## Layout
```
src/            data pipeline, models, analyses (each script has a usage docstring)
tests/          unit tests
scripts/        run_all.sh
docs/           proposal, presentation blueprint, slides/ (HTML deck, speaker script, build script)
data/           raw + processed data (git-ignored, rebuilt by the scripts)
outputs/        metrics.json, confusion matrices, predictions and charts per experiment
```
