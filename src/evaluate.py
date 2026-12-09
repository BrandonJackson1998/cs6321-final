"""Shared evaluation so every model is scored the same way."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def score(y_true, y_pred) -> dict:
    """Accuracy, macro-F1, and how far off guesses are.

    `decades_off` uses actual years / 10, so 1890s -> 1930s counts as 4 decades
    off even though they're neighboring classes (1905-1930 is missing).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    off = np.abs(y_true - y_pred) / 10
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "mean_decades_off": round(float(off.mean()), 3),
        "within_1_decade": round(float((off <= 1).mean()), 4),
        "n": int(len(y_true)),
    }


def save_results(model_name: str, metrics: dict, y_true, y_pred, labels) -> Path:
    out = OUTPUTS / model_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    names = [f"{d}s" for d in labels]
    ax.set_xticks(range(len(labels)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("Predicted decade")
    ax.set_ylabel("True decade")
    ax.set_title(f"{model_name}: accuracy {metrics['test']['accuracy']:.1%}\n"
                 "rows = true decade (each row sums to 1.00)", fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if cm[i, j] > 0.5 else ("black" if cm[i, j] >= 0.005 else "#b0b0b0"))
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return out
