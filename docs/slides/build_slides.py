"""Build a single self-contained slide deck (charts inlined as base64) for presenting/uploading.

Source:  docs/slides/slides.html (references charts in outputs/ by relative path)
Output:  docs/slides/Reading_the_Decades_Jackson.html

Usage:   python src/slide_charts.py && python docs/slides/build_slides.py
Present: open the output in a browser, press F for fullscreen, → / ← to move, R to reveal, N for notes.
PDF:     browser Print → "Save as PDF" (the deck sets a 13.333 x 7.5 in page, one slide per page).
"""
import base64
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "slides.html", HERE / "Reading_the_Decades_Jackson.html"


def inline(match):
    path = (HERE / match.group(1)).resolve()
    data = base64.b64encode(path.read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'


def main():
    html = SRC.read_text()
    html, n = re.subn(r'src="([^"]+\.png)"', inline, html)
    OUT.write_text(html)
    print(f"Inlined {n} images -> {OUT.name} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
