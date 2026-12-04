# CS-6321 Final Project Proposal: Brandon Jackson

## Project Title
**Reading the Decades: Guessing When a *New York Times* Article Was Written**

## Problem Statement & Motivation
English changes over time. Words, spelling, tone, and topics shift from one era to the next, so a careful reader can often tell roughly when a news article was written without seeing the date. I want to see if NLP models can do the same: **given the first paragraph of a NYT article (with all dates and numbers removed), predict the decade it was published.** I'm also interested in *what* changed: which words, topics, and writing styles mark each era. This lets me compare the methods from class, from simple n-gram models to transformers, on one problem.

## Dataset
**NYT Article Lead Paragraphs, 1851–2017** (Kaggle: `parsonsandrew1/nytimes-article-lead-paragraphs-18512017`). The dataset has about 8 million dated first paragraphs from NYT articles, collected from the official NYT Archive API. It is a free download for non-commercial use. Articles from 1905–1930 are missing, so I'll use 14 decades (1850s–1890s and 1930s–2010s) and sample about 2,000 paragraphs per decade (about 28k total). To keep the task fair, I'll remove all years, numbers, and month names before training.

## Methodology
**Part 1: Guess the decade.** I'll build and compare four models:
1. **N-gram language models** (one per decade): choose the decade whose model finds the text least surprising (lowest perplexity)
2. **TF-IDF + logistic regression**: a simple baseline that also shows which words mark each decade
3. **BiLSTM** with GloVe word embeddings
4. **Small transformer** built from scratch with self-attention, with fine-tuned **DistilBERT** as a reference point

I'll measure accuracy and how many decades off each guess is (guessing 1940s for a 1950s article is close).

**Part 2: What changed over time.**
- **LDA topic modeling** to chart which topics rise and fall by decade
- **Word embeddings per era** to see how word meanings shift (e.g., *broadcast*, *network*)

## Expected Deliverables & Timeline
**Deliverables:** GitHub repository (data pipeline + all models), a model comparison, topic and word-change charts, and presentation slides.

| Week | Goals |
|---|---|
| **Week 1** (Nov 17–23) | Submit proposal. Download data, sample by decade, clean and mask dates, explore the data |
| **Week 2** (Nov 24–30) | Build the n-gram and logistic regression models. Run LDA topic trends |
| **Week 3** (Dec 1–7) | Build the BiLSTM and transformer, fine-tune DistilBERT. Train per-era embeddings. Compare all models |
| **Week 4** (Dec 8–9) | Finish charts and slides. **Present Dec 9** and submit the GitHub repository |
