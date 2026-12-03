"""The mode picks the matcher, and the store names a label's languages."""
from pathlib import Path

from ovos_m2v_pipeline import PrototypeIntentStore
from ovos_m2v_pipeline.matching import ClassifierMatcher, PrototypeMatcher
from tests.test_pipeline import _make_pipeline, _make_prototype_pipeline

ARTIFACT = Path(__file__).parent / "fixtures" / "artifact" / "prototypes.npz"


def test_classifier_mode_holds_a_classifier_matcher():
    assert type(_make_pipeline()._matcher) is ClassifierMatcher


def test_prototype_mode_holds_a_prototype_matcher():
    assert type(_make_prototype_pipeline()._matcher) is PrototypeMatcher


def test_langs_for_names_the_registered_languages():
    store = PrototypeIntentStore.load(str(ARTIFACT))
    assert store.langs_for("alarm.set") == {"en-US", "es-ES", "pt-PT"}
    assert store.langs_for("joke.tell") == {"en-US", "es-ES"}
    assert store.langs_for("no.such.label") == frozenset()
