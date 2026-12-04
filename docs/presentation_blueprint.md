# Presentation Blueprint: Reading the Decades

> **Status:** blueprint only. Waiting on the presentation rubric before building slides.
> Present **Dec 9** (live, in class). All numbers below are from the final run (2026-12-04,
> `scripts/run_all.sh`); the source of truth is `outputs/results_summary.csv`,
> `outputs/tolerance_summary.csv` and `outputs/year_error/year_error_summary.csv`.
> Every chart listed already exists in `outputs/`.

## Story in one sentence
*With every date clue removed, models can still place a 40-word NYT paragraph within about 5 years
(median), and they do it mostly by reading **how** the paper wrote, not **who** or **what** it wrote about.*

---

## Suggested slide flow (adjust to the rubric)

| # | Slide | Key content | Visual |
|---|---|---|---|
| 1 | Title | Reading the Decades: Guessing When a NYT Article Was Written | — |
| 2 | **Hook: you guess** | 2–3 masked paragraphs, class guesses the decade, then reveal (see "Demo paragraphs") | text on slide |
| 3 | Problem & motivation | Language drifts. Can NLP date text with no explicit clues? Style vs. topic question (Dr. Venugopal's) | — |
| 4 | Data | 8M NYT lead paragraphs 1851–2017; 14 decades × (5,000 train + 200 val + 200 test); 1906–1930 missing; fixed 40-word window | `data/processed/year_stats.csv` (optional bar chart) |
| 5 | **Leakage: what we had to remove** | Dates/numbers/months, *and* surprises: length (16% from word count alone!), HTML/URLs/accents (web era only), curly quotes, `''` quotes, `LEAD:` prefix, `23d`/`11am`, `Sept 3` | table from README |
| 6 | Models (course concepts) | N-gram LM (L4), TF-IDF+LR (L3–5), kNN retrieval (L3/L14), BiLSTM+GloVe (L7–10), transformer from scratch (L11–12), DistilBERT frozen vs. fine-tuned (L13) | architecture icons |
| 7 | **Results** | DistilBERT 52.6% exact / 83.8% ±1; from-scratch models 44–47% exact / 75–78% ±1; chance 7.1% / 19.4% | `outputs/model_comparison.png` |
| 8 | **How close are the guesses?** | Accuracy at ±0/1/2/3 decades; DistilBERT median error **4.5 years**, 73% within 10 years, 90% within 20 | `outputs/tolerance_curve.png` |
| 9 | **Decade edges blur** | Years ending in 0 → previous decade 28%; ending in 9 → next decade 28%; mid-decade best | `outputs/year_error/boundary_effect.png` |
| 10 | **Style vs. topic** (professor's question) | Dateline > names; sequence models read style; pretraining only helps on real English | `outputs/style_vs_topic_all_models.png` |
| 11 | L1 preprocessing backfires | Removing punctuation −3.3, stopwords −1.3, full L1 pipeline −2.9; stemming +0.7 | `outputs/preprocessing_ablation/ablation.png` |
| 12 | What the models look at | Top TF-IDF words per decade + transformer attention ("yesterday" 1800s, "today" 1930s–80s, "said" 1980s+) | `outputs/attention/examples.png`, `outputs/tfidf_lr/top_features.json` |
| 13 | N-gram LMs (L4) | Add-1 has perplexity 5,583 yet classifies at 43%; best LM ≠ best classifier; fun samples per decade | `outputs/ngram_analysis/samples.md` |
| 14 | LDA (optional extension) | Global topics + per-decade topics; labels verified from top paragraphs; "daughter" alone is only 32% death notices; topics alone 13.9% | `outputs/lda/topic_heatmap.png`, `outputs/lda_by_decade/topics_by_decade.md` |
| 15 | **Why ~50%, and how it improves** | Data-limited (35% → 49% from 500 → 7,000/decade, still rising); hard 14-way task; clues intentionally gone | `outputs/learning_curve/learning_curve.png` |
| 16 | Takeaways | 3 bullets (below) | — |
| 17 | Limitations & future work | Single seed (±1.5 pts noise); NYT only; per-era embeddings (prof: future work); year regression; bigger models | — |

---

## Final numbers (test set, n = 2,800)

| Model | Exact | ±1 decade | ±2 | Median yrs off | Within 10 yrs |
|---|---|---|---|---|---|
| Random guessing | 7.1% | 19.4% | 29.6% | — | — |
| N-gram LM (trigram) | 44.9% | 75.2% | 87.3% | 5.5 | 64.2% |
| TF-IDF cosine kNN | 41.7% | 68.0% | 80.5% | 7.5 | 58.2% |
| TF-IDF + LR | 47.2% | 75.4% | 86.7% | 5.5 | 65.1% |
| BiLSTM, random emb. | 45.6% | 77.5% | 88.4% | 5.5 | 64.8% |
| BiLSTM + GloVe | 47.1% | 77.7% | 88.5% | 5.5 | 66.6% |
| Transformer from scratch | 44.0% | 74.7% | 86.3% | 6.5 | 62.1% |
| DistilBERT frozen + kNN | 36.0% | 66.2% | 80.4% | 8.5 | 53.7% |
| DistilBERT frozen + LR | 42.7% | 73.0% | 86.3% | 6.5 | 60.5% |
| **DistilBERT fine-tuned** | **52.6%** | **83.8%** | **93.8%** | **4.5** | **73.2%** |

Style vs. topic (test accuracy):

| Version | TF-IDF + LR | BiLSTM | DistilBERT |
|---|---|---|---|
| Full text | 47.2% | 47.1% | 52.6% |
| Dateline removed | 42.8% | 43.3% | 49.1% |
| Names masked (NER) | 44.5% | 44.1% | 49.7% |
| Style only | 36.2% | 38.7% | 41.6% |
| Topic only | 42.8% | 41.7% | 41.6% |

---

## Key discoveries to remember

### Data & leakage (every one of these was a real leak we found and fixed)
- **Length leak:** a classifier that sees *only the word count* scored **16%** (2.3× chance) when we capped at
  60 words, because 69% of 1990s paragraphs hit the cap vs 3% of 1950s. Fix: exactly 40 words for everyone.
- **Web-era artifacts:** HTML tags, `&#8217;` entities, URLs and accented characters appear *only* in 1990s+
  text. Fixed with BeautifulSoup + NFKD→ASCII, the same steps as the Lecture 2 preprocessing code.
- **Typography / archive encoding:** curly quotes and em dashes (2000s+), `''double-apostrophe''` quotes
  (1980s–2000s), `LEAD:` prefix (1980s).
- **Sneaky numbers & months:** `23d Regiment`, `11am`, `76ers`; `Sept 3` without a period (334 rows); all-caps
  `MAY` in 1800s headings is usually the verb ("DISCOVERIES MAY SUPERSEDE STEAM").
- Remaining legit era signals the models *do* use: `<url>`, "blog", "obama" (2010s). These are real changes, not encoding leaks.
- Contamination check: 0 text overlap between splits; 5/2,800 test paragraphs share a recurring template
  (daily casualty notice) with training. DistilBERT was pretrained on books + Wikipedia, not the NYT archive.

### Results
- **DistilBERT (pretrained) is best:** 52.6% exact, 83.8% within one decade, **median 4.5 years off**.
- **From scratch, TF-IDF and the BiLSTM tie on exact (≈47%).** The BiLSTM is better on closeness (±1: 77.7%
  vs 75.4%). The from-scratch transformer (44.0%) doesn't beat the BiLSTM: transformers need more data.
- **GloVe** adds about 1.5 points over random embeddings (92% vocabulary coverage, even for 1800s words).
- **Fine-tuning > frozen features:** frozen DistilBERT + LR is 42.7%, *below* TF-IDF; fine-tuning adds about 10 points (L13).
- **Retrieval (kNN)** works (41.7%) but a trained classifier beats it (L14 connection).
- Transformer config chosen on **validation** (never tune on test). Single seed: about ±1.5 points of noise.

### Style vs. topic (answer to Dr. Venugopal's question)
1. **Formatting > names.** Removing just the opening dateline costs 3.5–4.4 points. Masking every
   person/place/org costs 2.7–3.0. The models aren't mainly memorizing historical figures or events.
2. **Sequence models read style.** Style-only accuracy climbs 36.2% → 38.7% → 41.6% (LR → BiLSTM → DistilBERT),
   while topic-only stays flat (about 42%).
3. **Pretraining only helps on real English.** DistilBERT's +5.5 lead over the BiLSTM disappears on topic-only text.
4. **L1 preprocessing backfires:** removing punctuation (−3.3) and stopwords (−1.3) removes exactly the style
   signal. Stemming/lemmas help a little (+0.5–0.7).
5. **LDA topics alone: 13.9%.** Broad subjects recur in every era; the signal is in specific words and phrasing.
6. **LDA labels need checking against real paragraphs.** The top words for the death-notice topic (daughter, son,
   wife, home) mislead on their own: "daughter" is 32% death notices and mostly weddings. Co-occurrence is what
   defines the topic (daughter + son + wife = 93% death notices). Three of the ten global topics are mixtures, and
   one (T8) is a 1980s earnings-*table format*, not a subject.
7. **Per-decade LDA** tells the era story: Congress/conventions (1860s), railroads (1880s–90s), stock prices
   (1930s), foreign affairs + unions (1940s), Eisenhower/Nixon, the Soviet Union (1970s–80s), Obama (2000s), and
   online death notices (1990s/2010s).

### "How wrong is wrong?" (the user's idea, a strong slide)
- Models predict decades, but each paragraph keeps its exact year, so the error is measured in years (true year vs
  predicted decade midpoint). DistilBERT: **median 4.5 years**, 73% within 10 years, 90% within 20.
- **Boundary effect:** years ending in 0 are guessed as the previous decade 28% of the time; years ending in 9 as
  the next decade 28%; mid-decade years (…4–…6) are most accurate (55–58%). Decades are artificial cut-offs.
- So **within ±1 decade is the fair headline**, and exact-decade is the strict score we still report.

### Why accuracy is about 50% (and how to improve)
- **Data-limited:** TF-IDF 34.8% → 38.0% → 42.5% → 47.0% → 49.1% and BiLSTM 32.9% → 36.1% → 38.8% → 45.8% → 47.8% at
  500 / 1k / 2k / 5k / 7k paragraphs per decade. Still rising. (7k is the max the 2010s supplies under the 40-word window.)
- Hard task (adjacent decades overlap; timeless paragraphs) + clues deliberately removed + only 40 words.
- Improve with: more data, bigger pretrained models, an ordinal/year-regression loss, ensembling, multiple seeds.
- (An earlier pipeline with 60-word paragraphs reached 54% at 10k/decade, but it had the length leak, so don't quote it.)

### Gotchas (for the code/demo)
- `scripts/run_all.sh` reruns everything (~3.5 h on Apple MPS, mostly DistilBERT ×5 at about 20 min each).
  `--from <script>` resumes. Run `caffeinate` so the Mac doesn't sleep.
- GloVe comes from the Hugging Face mirror `stanfordnlp/glove` (Stanford's server was unreachable).
- DistilBERT numbers are a *reference*, not "our model" (not built from scratch).
- Course-alignment review (lectures + class code) done 2026-12-03; fixes applied (see README).

---

## Demo paragraphs (pick 2–3 for the hook slide)
Pull from `data/processed/test.csv` where DistilBERT was right (or wrong, which makes a fun reveal):
```python
import pandas as pd
t = pd.read_csv("data/processed/test.csv"); p = pd.read_csv("outputs/distilbert/test_predictions.csv")
d = t.merge(p, on=["id", "decade"]); d[d.decade == d.pred].groupby("decade").sample(1, random_state=1)[["year", "decade", "text"]]
```
Good candidates have style clues ("to-day", "upon", "said on Tuesday") but no obvious names.
Generated "fake" paragraphs per decade for a second fun slide: `outputs/ngram_analysis/samples.md`.

## Takeaways (closing slide)
1. With all date clues removed, models place a 40-word paragraph within about **5 years (median)**, and
   **84% within one decade** (chance: 19%).
2. They learn **writing style and the paper's formatting conventions** more than historical names and events.
3. Pretraining + fine-tuning wins on natural text; from scratch, simple TF-IDF ties a BiLSTM, and more data
   still helps everyone.
