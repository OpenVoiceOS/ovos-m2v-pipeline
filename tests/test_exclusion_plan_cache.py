"""The cached exclusion phrases and dialect winners follow every write.

After each registration change, the cached result equals a fresh compute on
a pipeline or store that saw only the surviving registrations, and equals the
value worked out by hand from OVOS-INTENT-2 §4.3 and §4.5.
"""
from unittest.mock import MagicMock

import numpy as np
import pytest
from ovos_bus_client.message import Message
from ovos_spec_tools import SpecMessage

from ovos_m2v_pipeline.store import PrototypeIntentStore
from tests.test_intent4 import _make_prototype_pipeline

SKILL = "gadget.skill"
LABEL = f"{SKILL}:set_level"
QUERIES = [("please reset level now", "en-US"), ("please reset level now", "pt-PT"),
           ("redefinir nivel agora", "pt-PT"), ("redefinir nivel agora", "pt-BR"),
           ("please reset level now", None), ("redefinir nivel agora", None)]


def _register(p, lang, blacklist, required=()):
    p._handle_intent4_register_template(Message(
        SpecMessage.INTENT_REGISTER_TEMPLATE.value,
        data={"skill_id": SKILL, "intent_name": "set_level", "lang": lang,
              "samples": ["set the level"], "blacklist": list(blacklist),
              "required_keywords": list(required)},
        context={"skill_id": SKILL}))


def _deregister(p, lang):
    p._handle_intent4_deregister_intent(Message(
        SpecMessage.INTENT_DEREGISTER.value,
        data={"skill_id": SKILL, "intent_name": "set_level", "lang": lang},
        context={"skill_id": SKILL}))


def _sets(p):
    return {q: p._exclusion_sets(*q) for q in QUERIES}


def _fresh(registrations):
    p = _make_prototype_pipeline()
    for args in registrations:
        _register(p, *args)
    return p


def test_new_blacklist_phrase_replaces_the_cached_one():
    p = _fresh([("en-US", ["reset level"], ["level"])])
    assert p._exclusion_sets("please reset level now", "en-US") == ([LABEL], [])
    _register(p, "en-US", ["banana"], ["level"])
    assert p._exclusion_sets("please reset level now", "en-US") == ([], [])
    assert p._exclusion_sets("a banana level", "en-US") == ([LABEL], [])
    assert _sets(p) == _sets(_fresh([("en-US", ["banana"], ["level"])]))


def test_new_required_keyword_replaces_the_cached_one():
    p = _fresh([("en-US", [], ["level"])])
    assert p._exclusion_sets("set the volume", "en-US") == ([], [LABEL])
    _register(p, "en-US", [], ["volume"])
    assert p._exclusion_sets("set the volume", "en-US") == ([], [])
    assert _sets(p) == _sets(_fresh([("en-US", [], ["volume"])]))


def test_lang_scoped_deregister_drops_that_langs_phrases():
    both = [("en-US", ["reset level"]), ("pt-PT", ["redefinir nivel"])]
    p = _fresh(both)
    assert _sets(p) == _sets(_fresh(both))
    assert p._exclusion_sets("redefinir nivel agora", "pt-PT") == ([LABEL], [])
    _deregister(p, "pt-PT")
    assert p._exclusion_sets("redefinir nivel agora", "pt-PT") == ([], [])
    assert p._exclusion_sets("please reset level now", "en-US") == ([LABEL], [])
    assert _sets(p) == _sets(_fresh(both[:1]))


def test_full_deregister_drops_the_label_from_the_cached_plan():
    p = _fresh([("en-US", ["reset level"])])
    assert p._exclusion_sets("please reset level now", "en-US") == ([LABEL], [])
    _deregister(p, None)
    assert p._exclusion_sets("please reset level now", "en-US") == ([], [])


def test_dialect_winner_follows_a_new_registration_language():
    p = _fresh([("pt-PT", ["redefinir nivel"])])
    assert p._exclusion_sets("redefinir nivel agora", "pt-BR") == ([LABEL], [])
    _register(p, "pt-BR", ["agora"])
    assert p._exclusion_sets("redefinir nivel agora", "pt-BR") == ([LABEL], [])
    assert p._exclusion_sets("redefinir nivel", "pt-BR") == ([], [])
    assert _sets(p) == _sets(_fresh([("pt-PT", ["redefinir nivel"]), ("pt-BR", ["agora"])]))


VECTORS = {"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0]}
MODEL = MagicMock()
MODEL.encode.side_effect = lambda sents, **kw: np.array(
    [VECTORS[s] for s in sents], dtype=np.float32)


def _store_with(adds):
    store = PrototypeIntentStore()
    for label, lang, sentence in adds:
        store.add(MODEL, label, [sentence], lang=lang)
    return store


def test_store_winner_cache_follows_adds_and_removes():
    first = ("s:x", "pt-PT", "a")
    second = ("s:x", "pt-BR", "b")
    query = np.array(VECTORS["b"], dtype=np.float32)
    store = _store_with([first])
    # pt-PT is the only language of s:x, so it wins for a pt-BR query
    assert store.scores(query, lang="pt-BR") == _store_with([first]).scores(query, lang="pt-BR")
    store.add(MODEL, *second[:1], [second[2]], lang=second[1])
    after_add = store.scores(query, lang="pt-BR")
    assert after_add == _store_with([first, second]).scores(query, lang="pt-BR")
    assert after_add["s:x"] > 0.99
    store.remove("s:x", lang="pt-BR")
    assert store.scores(query, lang="pt-BR") == _store_with([first]).scores(query, lang="pt-BR")


def test_rejected_phrases_leave_the_record_and_the_cache_unchanged():
    p = _fresh([("en-US", ["reset level"], ["level"])])
    before = _sets(p)
    for bad in ({"blacklist": ["banana"], "required_keywords": 5},
                {"blacklist": 5, "required_keywords": ["banana"]}):
        message = Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": SKILL, "intent_name": "set_level", "lang": "en-US",
                  "samples": ["set the level"], **bad},
            context={"skill_id": SKILL})
        with pytest.raises(TypeError):
            p._handle_intent4_register_template(message)
        assert p._labels[LABEL].blacklist == {"en-US": ["reset level"]}
        assert p._labels[LABEL].required == {"en-US": ["level"]}
        assert _sets(p) == before
