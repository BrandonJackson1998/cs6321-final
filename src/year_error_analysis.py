"""How wrong is "wrong"? Error in years, and the decade-boundary effect.

Models predict a decade (the training target). Every test paragraph also has its
exact year, so from the saved predictions we can measure:

  * error in years: |true year - midpoint of the predicted decade| (e.g. "1960s" -> 1964.5).
    A 1999 paragraph guessed as "2000s" is about 5.5 years off, not "a whole decade wrong".
  * the boundary effect: accuracy by position within the decade (years ending 0..9), and
    how often edge years spill into the neighboring decade.

No retraining: reads outputs/<model>/test_predictions.csv + data/processed/test.csv.

Outputs: outputs/year_error/{year_error_summary.csv, boundary_<model>.csv, boundary_effect.png}
Usage:   python src/year_error_analysis.py [--model distilbert]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import OUTPUTS  # noqa: E402
from train_utils import PROC  # noqa: E402

SKIP_SUFFIXES = ("_no_dateline", "_ner_masked", "_style_only", "_topic_only")


def load(model, test):
    p = pd.read_csv(OUTPUTS / model / "test_predictions.csv")
    p = p.merge(test[["id", "decade", "year"]], on=["id", "decade"])
    p["year_error"] = (p["pred"] + 4.5 - p["year"]).abs()
    p["pos"] = p["year"] % 10
    return p


def boundary_table(p):
    return pd.DataFrame({
        "n": p.groupby("pos").size(),
        "exact": (p["pred"] == p["decade"]).groupby(p["pos"]).mean(),
        "to_previous_decade": (p["pred"] == p["decade"] - 10).groupby(p["pos"]).mean(),
        "to_next_decade": (p["pred"] == p["decade"] + 10).groupby(p["pos"]).mean(),
    }).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert", help="model used for the boundary chart")
    args = ap.parse_args()
    out = OUTPUTS / "year_error"
    out.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(PROC / "test.csv")

    rows = {}
    for f in sorted(OUTPUTS.glob("*/test_predictions.csv")):
        model = f.parent.name
        p = load(model, test)
        rows[model] = {"mean_year_error": round(p["year_error"].mean(), 2),
                       "median_year_error": round(p["year_error"].median(), 2),
                       "within_10_years": round((p["year_error"] <= 10).mean(), 4),
                       "within_20_years": round((p["year_error"] <= 20).mean(), 4)}
        if not model.endswith(SKIP_SUFFIXES):
            boundary_table(p).to_csv(out / f"boundary_{model}.csv")
    summary = pd.DataFrame(rows).T.sort_values("median_year_error")
    summary.to_csv(out / "year_error_summary.csv")
    print(summary.to_string())

    model = args.model if (OUTPUTS / args.model / "test_predictions.csv").exists() else summary.index[0]
    b = boundary_table(load(model, test))
    print(f"\nBoundary effect ({model}):\n{b.T.to_string()}")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(b.index, b["exact"], marker="o", label="Exact decade correct")
    ax.plot(b.index, b["to_previous_decade"], marker="s", label="Guessed previous decade")
    ax.plot(b.index, b["to_next_decade"], marker="^", label="Guessed next decade")
    ax.set_xticks(range(10), [f"...{i}" for i in range(10)])
    ax.set_xlabel("Last digit of the true year (1950 -> ...0, 1959 -> ...9)")
    ax.set_ylabel("Share of test paragraphs")
    ax.set_ylim(0, 1)
    ax.set_title(f"Decade edges blur ({model}): early years drift back, late years drift forward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "boundary_effect.png", dpi=150)


if __name__ == "__main__":
    main()
