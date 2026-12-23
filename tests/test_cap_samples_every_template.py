"""Above MAX_ENTITY_EXPANSIONS the store holds a sample of a label's
expansions. The sample covers every template, keeps the expansions that hold no
slot, and does not depend on the topic that carried the registration."""
import numpy as np
import pytest
from ovos_bus_client.message import Message

from ovos_m2v_pipeline import MAX_ENTITY_EXPANSIONS
from tests.test_intent4 import _make_prototype_pipeline

SKILL = "clock.skill"
INTENT = "what_time_is_it"
LABEL = f"{SKILL}:{INTENT}"
PLACES = [f"place{i}" for i in range(100)]
# 30 templates of 101 expansions each: 3030 sentences
SAMPLES = [f"phrase{i} the time [in {{location}}]" for i in range(30)]


def make_pipeline(topic, config=None):
    """A pipeline that holds SAMPLES, registered on *topic*."""
    pipeline = _make_prototype_pipeline({"prototype_cache": False, **(config or {})})
    pipeline.model.encode.side_effect = (
        lambda sents, **kw: np.array([[1.0, len(s) % 7, len(s) % 11, 3.0] for s in sents],
                                     dtype=np.float32))
    context = {"skill_id": SKILL}
    pipeline._handle_intent4_register_entity(Message(
        "ovos.entity.register",
        {"skill_id": SKILL, "entity_name": "location", "lang": "en-US",
         "samples": PLACES}, context))
    data = {"skill_id": SKILL, "lang": "en-US", "samples": SAMPLES}
    if topic == "ovos.intent.register.template":
        pipeline._handle_intent4_register_template(
            Message(topic, {**data, "intent_name": INTENT}, context))
    else:
        pipeline._handle_register_padatious(
            Message(topic, {**data, "name": f"{SKILL}:{INTENT}.intent"}, context))
    return pipeline


def register(topic):
    """The sentences the store embeds for SAMPLES registered on *topic*."""
    return list(make_pipeline(topic).model.encode.call_args[0][0])


def score(pipeline, utterance, lang="en-US"):
    return {label: s for _, label, s, _ in pipeline._match(utterance, lang=lang)}.get(LABEL)


TOPICS = ["ovos.intent.register.template", "padatious:register_intent"]
XFAIL = pytest.mark.xfail(strict=True, raises=AssertionError,
                          reason="ovos-m2v-pipeline#385")


@pytest.mark.parametrize("topic", TOPICS)
def test_the_cap_holds(topic):
    assert len(register(topic)) <= MAX_ENTITY_EXPANSIONS


@XFAIL
def test_every_template_keeps_filled_sentences():
    stored = register("ovos.intent.register.template")
    missing = [i for i in range(30)
               if not any(s.startswith(f"phrase{i} the time in ") for s in stored)]
    assert missing == []


@pytest.mark.parametrize("topic", [pytest.param(t, marks=XFAIL) for t in TOPICS])
def test_expansions_without_a_slot_are_kept(topic):
    stored = register(topic)
    assert [i for i in range(30) if f"phrase{i} the time" not in stored] == []


@XFAIL
def test_both_topics_store_the_same_sentences():
    assert sorted(register(TOPICS[0])) == sorted(register(TOPICS[1]))


def left_out(topic):
    stored = set(register(topic))
    return [s for i in range(30) for p in PLACES
            if (s := f"phrase{i} the time in {p}") not in stored]


@pytest.mark.parametrize("topic", [pytest.param(t, marks=XFAIL) for t in TOPICS])
def test_a_sentence_left_out_of_the_sample_scores_one(topic):
    pipeline = make_pipeline(topic)
    missed = [s for s in left_out(topic) if score(pipeline, s) != 1.0]
    assert missed == []


def test_a_sentence_of_no_template_does_not_score_one():
    pipeline = make_pipeline(TOPICS[1])
    assert score(pipeline, "phrase1 the time in nowhere at all") != 1.0
