"""Build train/val/test from the per-decade pool with a fixed-length text window.

Every paragraph is cleaned/masked (text_utils.clean), must have at least
WINDOW_WORDS words *after* cleaning, and is cut to exactly WINDOW_WORDS. That
removes length as a clue (under the old "cap at 60 words" rule a word-count-only
classifier scored 16%, 2.3x chance).

Per decade: --eval-per-decade paragraphs each for val and test (fixed, so all
experiments share one test set), and --train-per-decade for training.

Outputs (data/processed/): train.csv, val.csv, test.csv with columns
  id, year, decade, text_raw (original), text (model-ready)
  eligible.parquet: every eligible paragraph not in val/test (for learning_curve.py)

Usage: python src/make_splits.py [--train-per-decade 5000] [--eval-per-decade 200] [--include-1900s]
"""
import argparse
from pathlib import Path

import pandas as pd

from text_utils import WINDOW_WORDS, clean, word_count

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"

# The archive is missing 1906-1930. The 1900s only cover 1900-1904 and the
# 1920s have a handful of rows, so by default we use the 14 complete decades.
DECADES = [1850, 1860, 1870, 1880, 1890, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010]


def eligible_pool(decades, window=WINDOW_WORDS):
    """All pool paragraphs with >= window words after cleaning, cut to exactly `window` words."""
    pool = pd.read_parquet(PROC / "pool.parquet")
    pool = pool[pool["decade"].isin(decades)].copy()
    full = pool["text_raw"].map(lambda t: clean(t, max_words=None))
    pool = pool[full.map(word_count) >= window].copy()
    pool["text"] = full[pool.index].map(lambda t: " ".join(t.split()[:window]))
    # Cleaning can merge near-duplicates (e.g. same notice, different date): drop all copies.
    return pool.drop_duplicates("text", keep=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-decade", type=int, default=5000)
    ap.add_argument("--eval-per-decade", type=int, default=200)
    ap.add_argument("--include-1900s", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    decades = sorted(DECADES + ([1900] if args.include_1900s else []))
    pool = eligible_pool(decades)
    need = args.train_per_decade + 2 * args.eval_per_decade
    counts = pool.groupby("decade").size()
    print("eligible per decade:", counts.to_dict())
    if (counts < need).any():
        raise SystemExit(f"Need {need} per decade; short: {counts[counts < need].to_dict()}")

    shuffled = pool.sample(frac=1, random_state=args.seed)
    rank = shuffled.groupby("decade").cumcount()
    e = args.eval_per_decade
    parts = {"val": shuffled[rank < e], "test": shuffled[(rank >= e) & (rank < 2 * e)],
             "train": shuffled[(rank >= 2 * e) & (rank < 2 * e + args.train_per_decade)]}
    held_out = pd.concat([parts["val"], parts["test"]]).index
    pool.drop(index=held_out)[["year", "decade", "text_raw", "text"]].to_parquet(PROC / "eligible.parquet")

    next_id = 0
    for name in ("train", "val", "test"):
        df = parts[name].sort_values(["decade", "year"]).reset_index(drop=True)
        df.insert(0, "id", range(next_id, next_id + len(df)))
        next_id += len(df)
        df[["id", "year", "decade", "text_raw", "text"]].to_csv(PROC / f"{name}.csv", index=False)
        print(f"{name:5s} {len(df):7,} rows")
    print(f"decades ({len(decades)}): {decades}; window = {WINDOW_WORDS} words")


if __name__ == "__main__":
    main()
