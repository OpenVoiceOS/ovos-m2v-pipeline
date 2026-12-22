"""A prototype artifact built by ``PrototypeIntentStore.save`` and ``export``
loads unchanged and gives the same top-1 label for fixed utterances.

``fixtures/artifact/`` holds 60 prototypes for 8 labels, encoded with the
hashed character-trigram encoder of ``test_match_snapshot`` (no download).
"""
from pathlib import Path

import pytest

from ovos_m2v_pipeline import PrototypeIntentStore
from tests.test_match_snapshot import encode

ARTIFACT = Path(__file__).parent / "fixtures" / "artifact"

LABELS = ["alarm.set", "joke.tell", "lights.off", "lights.on", "music.play",
          "time.ask", "timer.set", "weather.query"]

INTERNAL_LABELS = [
    "alarm.set\x00en-US", "alarm.set\x00es-ES", "alarm.set\x00pt-PT",
    "joke.tell\x00en-US", "joke.tell\x00es-ES",
    "lights.off\x00en-US", "lights.off\x00es-ES",
    "lights.on\x00en-US", "lights.on\x00pt-PT",
    "music.play\x00en-US", "music.play\x00pt-PT",
    "time.ask\x00en-US", "time.ask\x00es-ES", "time.ask\x00pt-PT",
    "timer.set\x00en-US", "timer.set\x00es-ES", "timer.set\x00pt-PT",
    "weather.query\x00en-US", "weather.query\x00es-ES", "weather.query\x00pt-PT",
]

TOP1 = [
    ("en-US", "is it going to rain", "weather.query"),
    ("en-US", "set timer ten minutes", "timer.set"),
    ("en-US", "wake me up at six", "alarm.set"),
    ("en-US", "play my playlist", "music.play"),
    ("en-US", "turn the kitchen lights on", "lights.on"),
    ("en-US", "lights off in the bedroom", "lights.off"),
    ("en-US", "tell me something funny", "joke.tell"),
    ("en-US", "what time is it now", "time.ask"),
    ("pt-PT", "vai chover hoje", "weather.query"),
    ("pt-PT", "temporizador de cinco minutos", "timer.set"),
    ("pt-PT", "acorda-me às seis", "alarm.set"),
    ("pt-PT", "toca jazz", "music.play"),
    ("pt-PT", "que horas são agora", "time.ask"),
    ("pt-PT", "abre a porta da garagem", "music.play"),
    ("es-ES", "va a llover hoy", "weather.query"),
    ("es-ES", "temporizador de veinte minutos", "timer.set"),
    ("es-ES", "alarma a las siete", "alarm.set"),
    ("es-ES", "apaga las luces del salón", "lights.off"),
    ("es-ES", "cuéntame algo gracioso", "joke.tell"),
    ("es-ES", "dime la hora", "time.ask"),
]


def _top1(store, lang, utterance):
    scores = store.scores(encode([utterance])[0], lang=lang)
    return max(scores.items(), key=lambda item: (item[1], item[0]))[0]


def test_fixture_has_twenty_fixed_utterances():
    assert len(TOP1) == 20


def test_load_gives_the_saved_labels_and_top1():
    store = PrototypeIntentStore.load(str(ARTIFACT / "prototypes.npz"))
    assert len(store) == 60
    assert sorted(str(l) for l in store.unique_labels) == LABELS
    assert sorted(set(str(l) for l in store._labels)) == INTERNAL_LABELS
    assert sorted(store._langs_by_label["alarm.set"]) == ["en-US", "es-ES", "pt-PT"]
    assert [_top1(store, lang, text) for lang, text, _ in TOP1] == [t[2] for t in TOP1]


def test_load_prebuilt_gives_the_exported_labels_and_top1():
    store, cache_keys, reason = PrototypeIntentStore.load_prebuilt(
        ARTIFACT, model_id="fixture-encoder", model2vec_version="0.0.0")
    assert reason == "ok"
    assert cache_keys == {}
    assert len(store) == 60
    assert sorted(str(l) for l in store.unique_labels) == LABELS
    assert sorted(set(str(l) for l in store._labels)) == INTERNAL_LABELS
    assert [_top1(store, lang, text) for lang, text, _ in TOP1] == [t[2] for t in TOP1]


@pytest.mark.parametrize("model_id, version", [("other-model", "0.0.0"),
                                               ("fixture-encoder", "9.9.9")])
def test_load_prebuilt_refuses_a_different_model(model_id, version):
    store, _, reason = PrototypeIntentStore.load_prebuilt(
        ARTIFACT, model_id=model_id, model2vec_version=version)
    assert store is None
    assert "mismatch" in reason
