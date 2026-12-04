import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import score  # noqa: E402


def test_perfect_predictions():
    m = score([1850, 1930, 2010], [1850, 1930, 2010])
    assert m["accuracy"] == 1.0 and m["mean_decades_off"] == 0.0 and m["within_1_decade"] == 1.0


def test_decades_off_uses_real_years_across_the_gap():
    # 1890s -> 1930s are neighboring classes but 4 decades apart (1905-1930 missing).
    m = score([1890, 1940], [1930, 1950])
    assert m["mean_decades_off"] == 2.5  # (4 + 1) / 2
    assert m["within_1_decade"] == 0.5
    assert m["accuracy"] == 0.0
