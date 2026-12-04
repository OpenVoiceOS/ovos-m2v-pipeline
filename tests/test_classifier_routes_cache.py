"""``ClassifierMatcher`` computes the class mask and the rename map once per
set of inputs, and a change to any input is seen by the next match."""
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ovos_bus_client.message import Message
from ovos_spec_tools import SpecMessage

from tests.test_pipeline import _make_pipeline, _setup_model

OLD = "ovos-skill-speedtest.openvoiceos:SpeedtestIntent"
NEW = "ovos-skill-speedtest.openvoiceos:speedtest_intent"
A, B, C = "skill.a:alpha", "skill.b:beta", "skill.c:gamma"


def _top(pipeline, message=None):
    return [(label, round(score, 2)) for _, label, score
            in pipeline._matcher.candidates("hello", message, "en-US")]


def _pipeline(intents, classes=(A, B, C), probs=(0.5, 0.3, 0.2)):
    p = _make_pipeline(intents=intents, renormalize=False)
    _setup_model(p, list(classes), list(probs))
    return p


def _session(pipeline_ids):
    return Message("x", context={"session": {"session_id": "s1",
                                             "pipeline": pipeline_ids}})


def test_the_mask_is_computed_once_for_repeated_matches():
    p = _pipeline({A, B})
    with patch.object(np, "isin", wraps=np.isin) as isin:
        first = _top(p)
        second = _top(p)
    assert first == second == [(A, 0.5), (B, 0.3)]
    assert isin.call_count == 1


def test_a_registration_after_a_match_is_matched():
    p = _pipeline({A})
    assert _top(p) == [(A, 0.5)]
    p._handle_intent4_register_template(Message(
        SpecMessage.INTENT_REGISTER_TEMPLATE.value,
        data={"skill_id": "skill.b", "intent_name": "beta", "lang": "en-US",
              "samples": ["hello there"]},
        context={"skill_id": "skill.b"}))
    assert B in p.intents
    assert _top(p) == [(A, 0.5), (B, 0.3)]


def test_a_deregistration_after_a_match_is_dropped():
    p = _pipeline({A, B})
    assert _top(p) == [(A, 0.5), (B, 0.3)]
    p._handle_intent4_deregister_intent(Message(
        SpecMessage.INTENT_DEREGISTER.value,
        data={"skill_id": "skill.b", "intent_name": "beta"},
        context={"skill_id": "skill.b"}))
    assert _top(p) == [(A, 0.5)]


def test_an_intent_added_before_a_failed_registration_step_is_matched():
    p = _pipeline({A})
    assert _top(p) == [(A, 0.5)]
    message = Message(
        SpecMessage.INTENT_REGISTER_TEMPLATE.value,
        data={"skill_id": "skill.b", "intent_name": "beta", "lang": "en-US",
              "samples": ["hello there"]},
        context={"skill_id": "skill.b"})
    with patch.object(type(p), "_store_context_gate", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            p._handle_intent4_register_template(message)
    assert B in p.intents
    assert _top(p) == [(A, 0.5), (B, 0.3)]


def test_replacing_the_intent_set_is_seen():
    p = _pipeline({A})
    assert _top(p) == [(A, 0.5)]
    p.intents = {C}
    assert _top(p) == [(C, 0.2)]


def test_replacing_the_model_classes_is_seen():
    p = _pipeline({A, B, C})
    assert _top(p) == [(A, 0.5), (B, 0.3), (C, 0.2)]
    _setup_model(p, [C, B], [0.6, 0.4])
    assert _top(p) == [(C, 0.6), (B, 0.4)]


def test_replacing_the_model_is_seen():
    p = _pipeline({A, B})
    assert _top(p) == [(A, 0.5), (B, 0.3)]
    other = MagicMock()
    other.classes_ = np.array([B, A])
    other.predict_proba.return_value = np.array([[0.9, 0.1]])
    p.model = other
    assert _top(p) == [(B, 0.9), (A, 0.1)]


def test_special_labels_follow_the_session_pipeline():
    p = _pipeline(set(), classes=("stop:stop", "ocp:play"), probs=(0.6, 0.4))
    with_stop = _session(["ovos-stop-pipeline-plugin-high"])
    with_ocp = _session(["ovos-ocp-pipeline-plugin-high"])
    assert _top(p, with_stop) == [("mycroft.stop", 0.6)]
    assert _top(p, with_ocp) == [("ovos.common_play.play_search", 0.4)]
    assert _top(p, with_stop) == [("mycroft.stop", 0.6)]


def test_a_rename_applies_once_the_new_name_registers():
    p = _pipeline(set(), classes=(OLD, A), probs=(0.7, 0.3))
    assert _top(p) == []
    p.intents.add(NEW)
    assert _top(p) == [(NEW, 0.7)]
    p.intents.add(OLD)
    assert _top(p) == [(OLD, 0.7)]


def test_a_user_label_map_entry_for_the_old_label_disables_the_rename():
    p = _pipeline({NEW}, classes=(OLD, A), probs=(0.7, 0.3))
    assert _top(p) == [(NEW, 0.7)]
    p.config["label_map"] = {OLD: "skill.x:other"}
    assert _top(p) == []


def test_a_detach_during_a_match_leaves_no_wrong_cache_entry():
    p = _pipeline({A, B})

    class DetachAfterFirstRead:
        """Intents that a bus thread shrinks right after the matcher reads them."""

        def __iter__(self):
            p.intents = {A}
            return iter({A, B})

        def __contains__(self, label):
            return label in {A, B}

    p.intents = DetachAfterFirstRead()
    _top(p)
    p.intents = {A, B}
    assert _top(p) == [(A, 0.5), (B, 0.3)]
