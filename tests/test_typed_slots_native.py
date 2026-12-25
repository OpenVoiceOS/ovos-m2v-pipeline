"""Number words and dates come from numtag and chronologia.

Expected values are the output of ovos-number-parser 24.7.0a1 and
ovos-date-parser 22.0.1a9 for the same anchors, computed before the switch.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import typed_slots as ts  # noqa: E402

NUMBERS = {
    "en-US": ("3", "three", "15", "fifteen", "42", "forty-two"),
    "pt-PT": ("3", "três", "15", "quinze", "42", "quarenta e dois"),
    "de-DE": ("3", "drei", "15", "fünfzehn", "42", "zweiundvierzig"),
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


@pytest.mark.parametrize("base,gender,value,word", WORDS)
def test_agreeing_number_word(base, gender, value, word):
    assert ts._number_word(value, base, gender) == word
