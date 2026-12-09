# Presentation Blueprint: Reading the Decades

> **Status:** slides built (see `docs/slides/`).
> **Dec 9, 6:00–7:15 PM, Smith 109 (Zoom backup). 15 min total = 11 min talk + 4 min Q&A.** All numbers below are from the final run (2026-12-04,
> `scripts/run_all.sh`); the source of truth is `outputs/results_summary.csv`,
> `outputs/tolerance_summary.csv` and `outputs/year_error/year_error_summary.csv`.
> Every chart listed already exists in `outputs/`.

## Story in one sentence
*With every date clue removed, models can still place a 40-word NYT paragraph within about 5 years
(median), and they do it mostly by reading **how** the paper wrote, not **who** or **what** it wrote about.*

---

## Slide plan (built)
Deck: `docs/slides/Reading_the_Decades_Jackson.html` (17 slides, no backups). Timings, talking points and Q&A prep
(decade vs year, filtering names, "is it leakage?") are in `docs/slides/presentation_script.md`.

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
   signal. Stemming/lemmas help a little (+0.6–0.8).
5. **LDA topics alone: 13.9%.** Broad subjects recur in every era; the signal is in specific words and phrasing.
6. **LDA labels need checking against real paragraphs.** The top words for the death-notice topic (daughter, son,
   wife, home) mislead on their own: "daughter" is 32% death notices and mostly weddings. Co-occurrence is what
   defines the topic (daughter + son + wife = 93% death notices). Three of the ten global topics are mixtures, and
   one (T8) is a 1980s earnings-*table format*, not a subject.
7. **Per-decade LDA** (verified against example paragraphs): government resolutions (1860s), police court (1880s), stock
   markets (1930s), post-war diplomacy (1940s), Eisenhower (1950s), presidential campaigns (1980s), weddings (1990s), Bush-era
   government (2000s), death notices (2010s). An earlier draft said "unions 1940s", "Soviet Union" and "Obama", but the example
   paragraphs didn't support those, so they were corrected.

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
