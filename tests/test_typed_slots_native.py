"""Number words, dates and durations come from numtag and chronologia."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import typed_slots as ts  # noqa: E402

NUMBERS = {
    "en-US": ("3", "three", "15", "fifteen", "42", "forty-two"),
    "pt-PT": ("3", "três", "15", "quinze", "42", "quarenta e dois"),
    "de-DE": ("3", "drei", "15", "fünfzehn", "42", "zweiundvierzig"),
    # Luxembourgish has its own words, not the German ones
    "lb": ("3", "dräi", "15", "fofzéng", "42", "zweeavéierzeg"),
}

DATES = {
    "pt-PT": ("sexta-feira, quinze de março de dois mil e vinte e quatro",
              "quinta-feira, quatro de julho de dois mil e vinte e quatro",
              "sexta-feira, vinte e dois de novembro de dois mil e vinte e quatro"),
    "de-DE": ("Freitag, fünfzehnter März zweitausendvierundzwanzig",
              "Donnerstag, vierter Juli zweitausendvierundzwanzig",
              "Freitag, zweiundzwanzigster November zweitausendvierundzwanzig"),
    "fr-FR": ("vendredi quinze mars deux mille vingt-quatre",
              "jeudi quatre juillet deux mille vingt-quatre",
              "vendredi vingt-deux novembre deux mille vingt-quatre"),
    "es-ES": ("viernes, quince de marzo de dos mil veinticuatro",
              "jueves, cuatro de julio de dos mil veinticuatro",
              "viernes, veintidós de noviembre de dos mil veinticuatro"),
}

# 300, 3600 and 5400 seconds. The plural of "minut" after a
# number from 5 is the genitive in Czech; Unicode CLDR units has the forms.
DURATIONS = {
    "en-US": ("five minutes", "one hour", "one hour thirty minutes"),
    "de-DE": ("fünf Minuten", "eine Stunde", "eine Stunde dreißig Minuten"),
    "pt-PT": ("cinco minutos", "uma hora", "uma hora trinta minutos"),
    "cs-CZ": ("pět minut", "jedna hodina", "jedna hodina třicet minut"),
    "ro-RO": ("cinci minute", "o oră", "o oră treizeci de minute"),
    "nl-NL": ("vijf minuten", "één uur", "één uur dertig minuten"),
}

# (language, noun gender, value) -> number word before the noun
WORDS = [
    ("es", "m", 1, "un"), ("es", "m", 42, "cuarenta y dos"), ("es", "f", 1, "una"),
    ("pt", "f", 2, "duas"), ("pt", "m", 2, "dois"), ("pt", "f", 42, "quarenta e duas"),
    ("ca", "f", 2, "dues"), ("ca", "m", 1, "un"),
]


@pytest.fixture(autouse=True)
def _fresh_cache():
    ts.values_for.cache_clear()
    yield
    ts.values_for.cache_clear()


@pytest.mark.parametrize("lang", NUMBERS)
def test_numbers(lang):
    assert ts.values_for("number", lang) == NUMBERS[lang]


@pytest.mark.parametrize("lang", DATES)
def test_dates(lang):
    assert ts.values_for("date", lang) == DATES[lang]


@pytest.mark.parametrize("lang", DURATIONS)
def test_durations(lang):
    assert ts.values_for("duration", lang) == DURATIONS[lang]


def test_a_language_with_no_writer_has_no_date_and_no_duration():
    assert ts.values_for("date", "ja-JP") == ()
    assert ts.values_for("duration", "ja-JP") == ()


@pytest.mark.parametrize("base,gender,value,word", WORDS)
def test_agreeing_number_word(base, gender, value, word):
    assert ts._number_word(value, base, gender) == word
