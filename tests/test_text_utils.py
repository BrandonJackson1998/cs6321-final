import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from text_utils import clean, mask_time_clues, normalize, strip_dateline, to_ascii, truncate  # noqa: E402


def test_masks_years_and_numbers():
    assert mask_time_clues("In 1923 he paid $1,000 for 3.5 acres") == "In NUM he paid $NUM for NUM acres"


def test_masks_decades_and_ordinals():
    assert mask_time_clues("the 1960s and the 21st running") == "the NUM and the NUM running"


def test_masks_month_names_and_abbreviations():
    assert mask_time_clues("WASHINGTON, Jan. 29.--In September") == "WASHINGTON, MONTH NUM.--In MONTH"
    assert mask_time_clues("Sept. 3 and DECEMBER") == "MONTH NUM and MONTH"


def test_masks_month_abbreviations_without_period():
    assert mask_time_clues("On Wednesday, Sept 3, at Tarrytown") == "On Wednesday, MONTH NUM, at Tarrytown"
    assert mask_time_clues("on the 14 Sept, SARAH") == "on the NUM MONTH, SARAH"
    assert mask_time_clues("Arrived, Dec, 5, brig") == "Arrived, MONTH, NUM, brig"
    assert mask_time_clues("Mar Vista and Jun Lee") == "Mar Vista and Jun Lee"


def test_masks_digits_glued_to_letters():
    assert mask_time_clues("the 23d Regiment at 11am, 6mo notes, the 76ers") == "the NUM Regiment at NUMam, NUMmo notes, the NUMers"


def test_all_caps_may_march_only_masked_before_a_number():
    assert mask_time_clues("DISCOVERIES MAY SUPERSEDE STEAM") == "DISCOVERIES MAY SUPERSEDE STEAM"
    assert mask_time_clues("TROOPS MARCH ON") == "TROOPS MARCH ON"
    assert mask_time_clues("MAY 3 and MARCH 9, OCTOBER") == "MONTH NUM and MONTH NUM, MONTH"


def test_keeps_lowercase_may_and_march():
    assert mask_time_clues("he may march on") == "he may march on"


def test_does_not_mask_inside_words():
    assert mask_time_clues("Mayor Janet decided") == "Mayor Janet decided"


def test_normalizes_typography():
    assert normalize("“Hello”—it’s… fine") == '"Hello"--it\'s... fine'


def test_normalizes_double_apostrophe_quotes():
    assert normalize("prices of ''junk bonds'' fell") == 'prices of "junk bonds" fell'


def test_strips_lead_prefix():
    assert normalize("LEAD: The Israeli Navy today") == "The Israeli Navy today"


def test_strips_html_tags_and_entities():
    assert normalize("<b>David Pierce </b>and<b> Feinstein</b>&#8217;s show &amp; more") == "David Pierce and Feinstein's show & more"
    assert normalize("from <br> the Department") == "from the Department"


def test_masks_urls():
    assert normalize("Read more at http://www.nytimes.com/x/y.html today") == "Read more at URL today"
    assert normalize("visit nytimes.com/business now") == "visit URL now"


def test_removes_accents_and_non_ascii():
    assert to_ascii("café Señor Zoë") == "cafe Senor Zoe"
    assert normalize("prix »fixe« £5") == "prix fixe 5"


def test_leaves_plain_comparisons_alone():
    assert normalize("if a < b and c > d") == "if a < b and c > d"


def test_truncate():
    assert truncate("a b c d e", 3) == "a b c"


def test_clean_end_to_end():
    out = clean("LEAD:  BERLIN, Oct. 3, 1946 — The ''new'' tariff", max_words=None)
    assert out == 'BERLIN, MONTH NUM, NUM -- The "new" tariff'


def test_strip_dateline_variants():
    assert strip_dateline("WASHINGTON, MONTH NUM.--The Senate met") == "The Senate met"
    assert strip_dateline("SPRINGFIELD, Mass., MONTH. NUM.--President Smith") == "President Smith"
    assert strip_dateline("LOS ANGELES, MONTH NUM (AP) -- The Houston Astros") == "The Houston Astros"
    assert strip_dateline("NEW PALTZ, N.Y., MONTH NUM --Arrows of sunlight") == "Arrows of sunlight"
    assert strip_dateline("ALBANY, MONTH NUM A new defense program") == "A new defense program"
    assert strip_dateline("BAGHDAD, Iraq -- Car bombs exploded") == "Car bombs exploded"


def test_strip_dateline_leaves_normal_text():
    for s in ("The Senate met yesterday.", "Mr. HARRIS, of Kentucky, reported", "MAJOR LEAGUE BASEBALL American League",
              "GOLDMAN--William. On MONTH NUM", "PREPARING PATENT LEATHER.--The process"):
        assert strip_dateline(s) == s
