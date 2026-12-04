"""Text normalization and leakage masking shared by every model.

Three kinds of leakage are removed before any model sees the text:
  1. Explicit time clues: digits (years, dates, prices) and month names.
  2. Archive/typography artifacts tied to an era rather than to language:
     HTML tags, HTML entities (&#8217;, &amp;) and URLs (1990s+ web text),
     accented / non-ASCII characters (only the 2000s+ archive has them),
     curly quotes, em/en dashes, ellipsis characters, non-breaking spaces,
     the ''double-apostrophe'' quote encoding (1980s-2000s) and the "LEAD:"
     prefix (1980s). Without this a model could date text by its encoding
     instead of its language.
  3. Length: every paragraph used has at least WINDOW_WORDS words and is cut to
     exactly WINDOW_WORDS (see make_splits.py). Average length differs by decade
     (about 35 words in the 1960s vs about 95 in the 1990s), and a word-count-only
     classifier scored 16% (2.3x chance) under the earlier "cap at 60" rule.

Case is preserved here (NER needs it); models lowercase on their own.
"""
import html
import re
import unicodedata
import warnings

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

NUM_TOKEN = "NUM"
MONTH_TOKEN = "MONTH"
URL_TOKEN = "URL"
WINDOW_WORDS = 40

_TYPOGRAPHY = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "--", "—": "--", "―": "--", "−": "-",
    "…": "...", " ": " ", " ": " ", "​": "",
}
_TYPO_RE = re.compile("|".join(map(re.escape, _TYPOGRAPHY)))

_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
)
# Abbreviations ("Jan", "Sept") are masked when followed by a period or comma or when
# next to a number ("Sept NUM", "NUM Sept"); a bare "Mar" / "Jun" elsewhere is left alone.
_MONTH_ABBR = r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
_ABBR = _MONTH_ABBR.title()
# "May" / "March" are also common words; we only mask them when capitalized,
# and lowercase "may"/"march" stay untouched.
_MONTH_RE = re.compile(
    rf"\b(?:(?:{_MONTHS.title()})\b|(?:{_ABBR})(?:\.|\b(?=,| {NUM_TOKEN}\b))|(?<={NUM_TOKEN} )(?:{_ABBR})\b)",
)
# ALL-CAPS months (headings, datelines). "MAY" and "MARCH" are usually the verb
# in all-caps headings ("DISCOVERIES MAY SUPERSEDE STEAM"), so those two are
# only masked when a number follows ("MAY NUM").
_UNAMBIGUOUS_UPPER = "|".join(m for m in _MONTHS.upper().split("|") if m not in {"MAY", "MARCH"})
_MONTH_UPPER_RE = re.compile(rf"\b(?:{_UNAMBIGUOUS_UPPER})\b|\b(?:MAY|MARCH)\b(?= {NUM_TOKEN}\b)")
# Any run of digits, including separators (1,000 / 3.5 / 10:30) and ordinal or
# plural suffixes (1960s / 4th / old-style 23d). No word boundary: digits glued
# to letters ("11am", "6mo", "76ers") must be masked too.
_NUM_RE = re.compile(r"\d(?:[\d,.:/]*\d)?(?:st|nd|rd|th|s|d)?")
_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+|\b[\w.-]+\.(?:com|org|net|gov|edu)(?:/\S*)?\b", re.I)
_TAG_HINT_RE = re.compile(r"<[a-zA-Z/!][^>]*>")
_LEAD_RE = re.compile(r"^\s*LEAD:\s*")
_DOUBLE_APOS_RE = re.compile(r"''")


def strip_markup(text: str) -> str:
    """Decode HTML entities and remove tags (Lecture 2: BeautifulSoup), mask URLs."""
    text = html.unescape(text)
    if _TAG_HINT_RE.search(text):
        text = BeautifulSoup(text, "html.parser").get_text()
    return _URL_RE.sub(URL_TOKEN, text)


def to_ascii(text: str) -> str:
    """Strip accents (Lecture 2 accent removal: NFKD, then drop non-ASCII)."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalize(text: str) -> str:
    """Markup, unicode, typography and archive-prefix normalization; collapse whitespace."""
    text = strip_markup(text)
    text = unicodedata.normalize("NFKC", text)
    text = _TYPO_RE.sub(lambda m: _TYPOGRAPHY[m.group(0)], text)
    text = to_ascii(text)
    text = _DOUBLE_APOS_RE.sub('"', text)
    text = _LEAD_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def mask_time_clues(text: str) -> str:
    """Replace digits and month names with placeholder tokens."""
    text = _NUM_RE.sub(NUM_TOKEN, text)
    text = _MONTH_RE.sub(MONTH_TOKEN, text)
    text = _MONTH_UPPER_RE.sub(MONTH_TOKEN, text)
    return text


def truncate(text: str, max_words: int = WINDOW_WORDS) -> str:
    return " ".join(text.split()[:max_words])


def clean(text: str, max_words: int | None = WINDOW_WORDS) -> str:
    """Full pipeline used to build the model-ready `text` column (None = no truncation)."""
    text = mask_time_clues(normalize(text))
    return truncate(text, max_words) if max_words else text


# Datelines: "WASHINGTON, MONTH NUM.--", "SPRINGFIELD, Mass., MONTH. NUM.--",
# "LOS ANGELES, MONTH NUM (AP) --", "ALBANY, MONTH NUM A new...", and the
# date-less modern form "BAGHDAD, Iraq --". The format is NYT house style that
# changes by era, so stripping it separates formatting from writing style.
_PLACE = r"[A-Z][A-Z.'&-]*(?: [A-Z][A-Z.'&-]*)*(?:, (?:[A-Z][A-Za-z.]*)(?: [A-Z][A-Za-z.]*)*)*"
# Date-less form must have ", State" so headings ("PATENT LEATHER.--") and
# death notices ("GOLDMAN--William.") are not mistaken for datelines.
_PLACE_STATE = r"[A-Z][A-Z.'&-]*(?: [A-Z][A-Z.'&-]*)*(?:, (?:[A-Z][A-Za-z.]*)(?: [A-Z][A-Za-z.]*)*)+"
_DATELINE_RE = re.compile(
    rf"^{_PLACE},? (?:{MONTH_TOKEN}\.? ?{NUM_TOKEN}\.?|{MONTH_TOKEN}\.?)"
    r"(?: ?\((?:AP|UPI|Reuters|Special|Associated Press|United Press)[^)]*\)\.?)? ?(?:-+ ?)?"
    rf"|^{_PLACE_STATE} ?(?:\((?:AP|UPI|Reuters)\))? ?-- ?"
)


def strip_dateline(text: str) -> str:
    """Remove a leading dateline (expects text already passed through clean())."""
    out = _DATELINE_RE.sub("", text, count=1)
    return out if out else text


# One tokenizer for every model (TF-IDF, n-gram LM, BiLSTM, transformer):
# lowercase words (keeping contractions) + single punctuation marks. Placeholders
# (NUM, MONTH, URL) and NER labels (ENTPERSON, ...) are matched case-sensitively
# first and mapped to <num>, <month>, <url>, <person>, so they never collide
# with real words like "month" or "person".
_PLACEHOLDERS = {NUM_TOKEN: "<num>", MONTH_TOKEN: "<month>", URL_TOKEN: "<url>"}
_TOKEN_RE = re.compile(r"\b(?:NUM|MONTH|URL)\b|\bENT[A-Z_]+\b|[A-Za-z]+(?:'[A-Za-z]+)?|[^\sA-Za-z]")


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN_RE.findall(text):
        if tok in _PLACEHOLDERS:
            out.append(_PLACEHOLDERS[tok])
        elif tok.startswith("ENT") and tok.isupper() and len(tok) > 3:
            out.append(f"<{tok[3:].lower()}>")
        else:
            out.append(tok.lower())
    return out


def tfidf_vectorizer(**kwargs):
    """TF-IDF over the shared tokenizer (uni+bigrams, sublinear tf), used by every TF-IDF experiment."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    params = dict(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return TfidfVectorizer(**{**params, **kwargs})


def word_count(text: str) -> int:
    return len(text.split())
