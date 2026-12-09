# Speaker Script: Reading the Decades (11:00 talk + 4:00 Q&A)

Open `docs/slides/Reading_the_Decades_Jackson.html` → **F** fullscreen · **→/←** move · **R** reveal ·
**N** show notes on screen. Rubric section in brackets.

| # | Slide | Clock | Time | Rubric |
|---|---|---|---|---|
| 1 | Title | 0:00 | 0:15 | Goal |
| 2 | Guess the decade | 0:15 | 0:35 | Goal |
| 3 | Goal | 0:50 | 0:30 | Goal |
| 4 | Dataset | 1:20 | 0:40 | Dataset |
| 5 | Leak hunting | 2:00 | 0:40 | Dataset |
| 6 | Models | 2:40 | 1:00 | Technical |
| 7 | N-gram LMs | 3:40 | 0:35 | Technical |
| 8 | Implementation + attention | 4:15 | 1:00 | Technical |
| 9 | Results | 5:15 | 0:50 | Results |
| 10 | Confusion matrix | 6:05 | 0:30 | Results |
| 11 | How close (±k decades) | 6:35 | 0:25 | Results |
| 12 | Error in years / decade edges | 7:00 | 0:45 | Results |
| 13 | Style vs topic | 7:45 | 0:50 | Results |
| 14 | Lecture 1 preprocessing | 8:35 | 0:25 | Results |
| 15 | LDA topics | 9:00 | 0:35 | Results |
| 16 | Why ~50% + challenges | 9:35 | 0:40 | Challenges |
| 17 | Conclusion | 10:15 | 0:45 | Conclusion |
| 18 | Questions? | 11:00 | 4:00 | Q&A |

If running long: shorten 11 and 14 to one sentence each (they back up 8 and 12).

---

### 1 · Title (0:15)
"Hi, I'm Brandon Jackson. My project is *Reading the Decades*: guessing when a New York Times article was
written, from its language alone."

### 2 · Guess the decade (0:35)
"A real NYT paragraph, numbers and months removed. When was it written? 1800s, 1900s, 2000s?" → **R** →
"1870, and DistilBERT got it right. Clues: all-caps surnames (house style), 'yesterday', a prize-fight in court.
Can a model learn this?"

### 3 · Goal (0:30)
"Given 40 words of a NYT lead paragraph, predict one of 14 decades. Two questions: how do the course's model
families compare, and, from Dr. Venugopal's feedback, do they read *style* or just recognize *events*?
I expected well above chance, with mistakes landing in neighboring decades."

### 4 · Dataset (0:40)
"8 million dated lead paragraphs, 1851–2017, one publication, so changes reflect time. 1906–1930 is missing,
so 14 decades. 5,000 train, 200 validation, 200 test per decade. One fixed test set; tuning on validation only."

### 5 · Leak hunting (0:40)
"Most of the prep was leak hunting. The surprise: *length*. Word count alone scored 16%, twice chance, so every
paragraph is exactly 40 words. Web markup, accents and curly quotes only exist in modern text, so they're normalized."

### 6 · Models (1:00)
"One task, five generations of NLP: n-gram LMs, TF-IDF with logistic regression and cosine retrieval, a BiLSTM
with GloVe, a transformer built from scratch, and DistilBERT as a pretrained reference, frozen and fine-tuned.
Same data, splits and metrics, so the results show what each idea buys."

### 7 · N-gram LMs (0:35)
"One language model per decade; predict the decade whose model is least surprised. Add-1 smoothing is 18× worse
as a language model but still classifies at 43%. The best LM isn't the best classifier. And each decade's model
writes in its own era's voice."

### 8 · Implementation (1:00)
"The transformer is hand-written: scaled dot-product attention, 8 heads, padding mask, sinusoidal positions,
[CLS] head, size picked on validation. Its attention locks onto 'New-York' with the old hyphen in the 1860s,
'today' in the 1950s, 'Updated' in the 2010s. Metrics: exact, within one decade, and error in years."

### 9 · Results (0:50)
"Random is 7%. Models score 44–53% exact, 75–84% within one decade. Fine-tuned DistilBERT is best; frozen
DistilBERT is *worse* than TF-IDF, so fine-tuning adds about 10 points. TF-IDF ties the BiLSTM; my
from-scratch transformer needs more data."

### 10 · Confusion matrix (0:30)
"Each row sums to one. Three blocks along the diagonal: the 1800s, mid-century and modern eras. 83% of
mistakes stay inside the right era."

### 11 · How close (0:25)
"Widen the tolerance and every model climbs far above random: within two decades, 87–94% vs 30%."

### 12 · Error in years (0:45)
"Each paragraph keeps its year, so I measured error in years: median 4.5. Years ending in 0 drift to the
previous decade, years ending in 9 to the next. Decades are artificial cut-offs, so ±1 is the fair headline."

### 13 · Style vs topic (0:50)
"Retraining on altered text: removing the opening dateline costs up to 4.4 points, more than masking every
name. Style-only improves with model power; topic-only stays flat at about 42%. They read *how* the paper wrote."

### 14 · Lecture 1 preprocessing (0:25)
"The textbook cleanup hurts here. Removing punctuation costs 3.3 points, stopwords 1.3. They're the style signal."

### 15 · LDA (0:35)
"We ran LDA two ways to see if anything popped up. The global model shows long-term trends: local city news fading
after the 1800s, death notices rising from the 1990s. The per-decade models show each decade's own themes, as expected:
stock markets in the 1930s, post-war diplomacy in the 1940s, weddings in the 1990s. But the topic mix alone predicts
only 14%, because broad subjects recur in every era."

### 16 · Why ~50% (0:40)
"It's data-limited: 35% to 49% as training grows, still rising. 14 overlapping classes, timeless paragraphs,
clues removed on purpose. Challenges: leaks kept appearing, and a single seed means ±1.5 points of noise."

### 17 · Conclusion (0:45)
"Leak-controlled pipeline, five model families plus a reference, and an answer to the style question. Lessons:
leaks hide in formatting, strong baselines are hard to beat, check topics against examples, choose the metric that
fits. Next: more data, predict the year, bigger models, per-era embeddings."

---

## Q&A prep

**Why predict the decade instead of the year?**
- Decade was the approved task. 14 balanced classes with 5,000 examples each fits every course model (per-class LMs,
  cross-entropy, confusion matrices). Per year it would be about 500 examples, some years far fewer, and about 140 separate n-gram LMs.
- Year prediction would give finer answers, no decade-boundary artifact, and error naturally in years.
- Costs: squared-error regression hedges toward the middle ("about 1930") when unsure; the 1906–1930 gap breaks the
  timeline; harder to compare with the classifiers.
- What I did: measured error in years after the fact (median 4.5) and showed the boundary effect. Year regression or an
  ordinal loss is a next step.

**Are you filtering presidents and wars?**
- Not in the main results. Models see names; only numbers, months and formatting artifacts are masked.
- The "names masked" experiment replaces people, places, organizations, nationalities and named events with tags
  ("Lincoln", "Vietnam", "Soviet", "World War II"). Generic words like "war" or "rebel" stay. It's a test, not a filter.

**Would names be leakage?**
- No. Leakage is a label signal for the wrong reason, one a reader of the original printed page wouldn't use: explicit
  dates, archive encoding (curly quotes, URLs, `LEAD:`), truncation length. Names and events are real evidence a
  historian would use, so the main results keep them. Masking them measures how much is history knowledge (~3 points).
- Gray area: datelines and NYT house style are genuine era signals but specific to this newspaper. Not leakage, but they
  limit how well results transfer to other papers.

**How did you name the LDA topics? Some word lists look odd.**
- LDA only outputs word lists; I named topics by reading each topic's highest-scoring paragraphs.
- "New" and "york" show up everywhere because nearly every NYT paragraph mentions New York (the phrase is split into two words).
- "Market reports" = 1860s "receipts of produce" lists, where *produce* means farm commodities (flour, wheat, barley), not fruit.
- "Transportation": steamships running aground, train collisions ("Long Island", "Long Branch line", "arrive", "line").
- Three topics are mixtures (marked *); "assembly" and "cleveland" in the earnings-table topic are leftovers I can't explain.
- Next refinement: join phrases (gensim Phrases) and add a newspaper-specific stopword list.

**Other likely questions**
- *Data leakage / contamination?* 0 split overlap; leak table; DistilBERT was pretrained on books + Wikipedia, not the NYT archive.
- *Why does the from-scratch transformer lose?* 70k examples is small for attention from scratch; pretraining fixes it.
- *Why is TF-IDF so strong?* Era vocabulary is very distinctive; sequence models only pull ahead on style-only text.
- *Would more data help?* Yes: the learning curve is still rising at the most data the 2010s can supply.
- *Hardest decades?* 1960s and 1990s (42%); easiest 2010s (74%) and 1890s (67%).
