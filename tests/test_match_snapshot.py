"""Golden match snapshot: the top-3 (label, score) per utterance.

A hashed character-trigram encoder stands in for the model, so the test needs
no download and its scores are stable across machines. Set
``M2V_WRITE_SNAPSHOT=1`` to rewrite ``fixtures/match_snapshot.json``.
"""
import hashlib
import json
import os
from itertools import islice
from pathlib import Path

import numpy as np

from tests.test_pipeline import _make_prototype_pipeline

SNAPSHOT = Path(__file__).parent / "fixtures" / "match_snapshot.json"
DIM = 64

INTENTS = {
    "en-US": {
        "weather.query": ["what is the weather today", "will it rain tomorrow", "how hot is it outside"],
        "timer.set": ["set a timer for ten minutes", "start a five minute timer", "count down twenty minutes"],
        "alarm.set": ["wake me up at seven", "set an alarm for six thirty", "alarm for tomorrow morning"],
        "music.play": ["play some jazz", "put on my favourite playlist", "play the next song"],
        "lights.on": ["turn on the kitchen light", "switch the lights on", "light up the living room"],
        "lights.off": ["turn off the lights", "switch off the bedroom light", "kill the lamps"],
        "joke.tell": ["tell me a joke", "say something funny", "make me laugh"],
        "time.ask": ["what time is it", "tell me the current time", "do you know the time"],
    },
    "pt-PT": {
        "weather.query": ["qual é a previsão do tempo", "vai chover amanhã", "está calor lá fora"],
        "timer.set": ["põe um temporizador de dez minutos", "inicia um cronómetro de cinco minutos", "conta vinte minutos"],
        "alarm.set": ["acorda-me às sete", "define um alarme para as seis e meia", "alarme para amanhã de manhã"],
        "music.play": ["toca um pouco de jazz", "põe a minha lista favorita", "toca a próxima música"],
        "lights.on": ["acende a luz da cozinha", "liga as luzes", "ilumina a sala"],
        "time.ask": ["que horas são", "diz-me a hora atual", "sabes as horas"],
    },
    "es-ES": {
        "weather.query": ["qué tiempo hace hoy", "va a llover mañana", "hace calor fuera"],
        "timer.set": ["pon un temporizador de diez minutos", "inicia un cronómetro de cinco minutos", "cuenta veinte minutos"],
        "alarm.set": ["despiértame a las siete", "pon una alarma a las seis y media", "alarma para mañana por la mañana"],
        "lights.off": ["apaga las luces", "apaga la luz del dormitorio", "desconecta las lámparas"],
        "joke.tell": ["cuéntame un chiste", "di algo gracioso", "hazme reír"],
        "time.ask": ["qué hora es", "dime la hora actual", "sabes qué hora es"],
    },
}

QUERIES = {
    "en-US": [
        "is it going to rain", "weather forecast for today", "set timer ten minutes",
        "timer for twenty minutes please", "wake me up at six", "set the alarm for seven",
        "play jazz music", "play my playlist", "turn the kitchen lights on",
        "switch on the light", "turn off the lamp", "lights off in the bedroom",
        "tell me something funny", "I want a joke", "what time is it now",
        "current time please", "banana smoothie recipe", "open the garage door",
        "is it cold outside", "start a timer", "play something relaxing", "make a funny joke",
    ],
    "pt-PT": [
        "vai chover hoje", "como está o tempo", "temporizador de cinco minutos",
        "acorda-me às seis", "define um alarme para as sete", "toca jazz",
        "põe música", "acende as luzes da sala", "que horas são agora",
        "diz-me as horas", "abre a porta da garagem", "receita de bolo de chocolate",
    ],
    "es-ES": [
        "va a llover hoy", "qué tiempo hará mañana", "temporizador de veinte minutos",
        "despiértame a las seis", "alarma a las siete", "apaga la luz",
        "apaga las luces del salón", "cuéntame algo gracioso", "quiero un chiste",
        "qué hora es ahora", "dime la hora", "abre la puerta del garaje",
    ],
    "fr-FR": ["quel temps fait-il", "mets une minuterie de dix minutes"],
    "de-DE": ["wie spät ist es", "schalte das licht aus"],
}


def encode(sentences, **kw):
    out = np.zeros((len(sentences), DIM), dtype=np.float32)
    for i, s in enumerate(sentences):
        padded = f"  {s.lower()}  "
        for j in range(len(padded) - 2):
            digest = hashlib.md5(padded[j:j + 3].encode()).digest()
            out[i, int.from_bytes(digest[:4], "little") % DIM] += 1.0
        norm = np.linalg.norm(out[i])
        if norm:
            out[i] /= norm
    return out


class _Model:
    def encode(self, sentences, **kw):
        return encode(sentences)


def _build_pipeline():
    from ovos_m2v_pipeline import PrototypeIntentStore
    pipeline = _make_prototype_pipeline(proto_store=PrototypeIntentStore())
    pipeline.model.encode.side_effect = lambda sents, **kw: encode(sents)
    for lang, intents in INTENTS.items():
        for label, sentences in intents.items():
            pipeline.prototype_store.add(_Model(), label, sentences, lang=lang)
    return pipeline


def build_snapshot():
    pipeline = _build_pipeline()
    snapshot = {}
    for lang, queries in QUERIES.items():
        for query in queries:
            top = islice(pipeline._matcher.candidates(query, lang=lang), 3)
            snapshot[f"{lang}|{query}"] = [[label, round(float(score), 4)]
                                           for _skill, label, score in top]
    return snapshot


def test_match_snapshot_is_unchanged():
    snapshot = build_snapshot()
    if os.environ.get("M2V_WRITE_SNAPSHOT") == "1":
        SNAPSHOT.write_text(json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n")
    assert snapshot == json.loads(SNAPSHOT.read_text())


def test_snapshot_covers_enough_utterances_and_intents():
    expected = json.loads(SNAPSHOT.read_text())
    assert len(expected) == sum(len(q) for q in QUERIES.values()) == 50
    assert sum(len(i) for i in INTENTS.values()) == 20
