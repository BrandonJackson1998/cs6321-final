"""Stream the raw NYT file once, collect stats, and build a random pool per decade.

Outputs (data/processed/):
  year_stats.csv   rows per year: total, >= MIN_WORDS, mean words
  pool.parquet     up to POOL_PER_DECADE random paragraphs per decade
                   (raw text, >= MIN_WORDS), used by make_splits.py

Usage: python src/prepare_data.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/nytimes_lead_paragraphs_Sep-1851-July-2017.csv"
OUT = ROOT / "data/processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-words", type=int, default=20)
    ap.add_argument("--pool-per-decade", type=int, default=30000)
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    pools: dict[int, pd.DataFrame] = {}
    year_rows = []

    reader = pd.read_csv(
        RAW, sep="\t", dtype=str, chunksize=args.chunksize,
        on_bad_lines="skip", engine="c",
    )
    for chunk in tqdm(reader, desc="chunks", unit="chunk"):
        chunk = chunk.dropna(subset=["DATE", "LEAD_PARAGRAPH"])
        chunk["year"] = pd.to_numeric(chunk["DATE"].str[:4], errors="coerce")
        chunk = chunk.dropna(subset=["year"])
        chunk["year"] = chunk["year"].astype(int)
        text = chunk["LEAD_PARAGRAPH"].str.strip()
        chunk["n_words"] = text.str.split().str.len()

        chunk["long"] = chunk["n_words"] >= args.min_words
        year_rows.append(chunk.groupby("year").agg(
            total=("n_words", "size"), long=("long", "sum"), words_sum=("n_words", "sum")))

        keep = chunk[chunk["n_words"] >= args.min_words].copy()
        keep["text_raw"] = text[keep.index]
        keep["decade"] = keep["year"] // 10 * 10
        keep["r"] = rng.random(len(keep))
        for dec, part in keep.groupby("decade"):
            part = part[["year", "decade", "text_raw", "n_words", "r"]]
            merged = pd.concat([pools.get(dec), part]) if dec in pools else part
            pools[dec] = merged.nsmallest(args.pool_per_decade, "r")

    ys = pd.concat(year_rows).groupby(level=0).sum()
    ys["mean_words"] = (ys["words_sum"] / ys["total"]).round(1)
    ys = ys.drop(columns="words_sum").rename_axis("year").reset_index()
    ys.to_csv(OUT / "year_stats.csv", index=False)

    pool = pd.concat(pools.values()).drop(columns="r").reset_index(drop=True)
    before = len(pool)
    pool = pool.drop_duplicates("text_raw", keep=False)  # same text in 2+ places -> drop all copies
    pool.to_parquet(OUT / "pool.parquet", index=False)
    print(f"year_stats: {len(ys)} years, {ys['total'].sum():,} paragraphs")
    print(f"pool: {len(pool):,} rows ({before - len(pool):,} duplicates dropped)")
    print(pool.groupby("decade").size().to_string())


if __name__ == "__main__":
    main()
