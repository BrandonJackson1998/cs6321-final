"""Build style-vs-topic versions of every paragraph with spaCy (cached to disk).

  ner_masked  named entities (people, places, orgs, events...) -> their label,
              e.g. "President Lincoln" -> "ENTPERSON". Dates/times are NOT masked
              here because words like "to-day" / "yesterday" are style.
  style_only  content words (NOUN, PROPN, VERB, ADJ, ADV) -> their POS tag;
              function words, punctuation and sentence shape are kept.
  topic_only  only nouns and proper nouns (what the paragraph is about).
  no_dateline full text with the leading dateline ("WASHINGTON, MONTH NUM.--")
              removed, separating NYT house formatting from writing style.

Output: data/processed/variants_{train,val,test}.csv
Usage:  python src/text_variants.py
"""
from pathlib import Path

import pandas as pd
import spacy

from text_utils import strip_dateline

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"

ENTITY_TYPES = {"PERSON", "ORG", "GPE", "NORP", "LOC", "FAC", "EVENT", "PRODUCT", "WORK_OF_ART", "LAW", "LANGUAGE"}
CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
MASK_TOKENS = {"NUM", "MONTH", "URL"}  # placeholders from text_utils; keep as-is


def variants(doc) -> tuple[str, str, str]:
    ner, style, topic = [], [], []
    for tok in doc:
        if tok.ent_type_ in ENTITY_TYPES:
            if tok.ent_iob_ == "B":
                ner.append(f"ENT{tok.ent_type_}")  # tokenizer maps ENTPERSON -> <person>
        else:
            ner.append(tok.text)
        if tok.text in MASK_TOKENS:
            style.append(tok.text)
        elif tok.pos_ in CONTENT_POS:
            style.append(tok.pos_)
            if tok.pos_ in {"NOUN", "PROPN"}:
                topic.append(tok.text)
        else:
            style.append(tok.text)
    return " ".join(ner), " ".join(style), " ".join(topic) or "EMPTY"


def main():
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    for split in ("train", "val", "test"):
        df = pd.read_csv(PROC / f"{split}.csv")
        rows = [variants(d) for d in nlp.pipe(df["text"], batch_size=256, n_process=4)]
        out = pd.DataFrame(rows, columns=["ner_masked", "style_only", "topic_only"])
        out.insert(0, "id", df["id"].values)
        out.insert(1, "decade", df["decade"].values)
        out.insert(2, "text", df["text"].values)
        out["no_dateline"] = df["text"].map(strip_dateline).values
        out.to_csv(PROC / f"variants_{split}.csv", index=False)
        print(f"{split}: {len(out):,} rows")
    ex = out.iloc[0]
    for col in ("text", "ner_masked", "style_only", "topic_only"):
        print(f"\n{col}: {ex[col][:200]}")


if __name__ == "__main__":
    main()
