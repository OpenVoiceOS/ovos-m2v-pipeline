"""A deregistered label leaves no entry in any per-label structure.

The check walks every attribute of the pipeline for the label, so a structure
added later is covered without a change here.
"""
import pytest
from ovos_bus_client.message import Message
from ovos_spec_tools import SpecMessage

from tests.test_intent4 import _make_prototype_pipeline

SKILL = "gadget.skill"
OTHER = "other.skill"
NAME = "set_level"
LABEL = f"{SKILL}:{NAME}"
OTHER_LABEL = f"{OTHER}:keep"
LANG = "en-US"
SKIPPED_ATTRS = {"bus", "config", "model", "_low_prototype", "label_map",
                 "valid_labels", "ignore_labels"}

LEGACY_DETACH_BLACKLIST_REASON = (
    "#135: the legacy detach leaves the blacklist and required entries behind")


def _holds(value, label, skill_id=None) -> bool:
    """Whether *label* (or *skill_id* as an exact dict key) occurs in *value*."""
    if isinstance(value, str):
        return value == label
    if isinstance(value, dict):
        if skill_id is not None and skill_id in value:
            return True
        return any(_holds(k, label, skill_id) or _holds(v, label, skill_id)
                   for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_holds(v, label, skill_id) for v in value)
    return False


def holders(pipeline, label, skill_id=None) -> list:
    """Names of the pipeline attributes and store fields that hold *label*."""
    found = [name for name, value in vars(pipeline).items()
             if name not in SKIPPED_ATTRS and name != "prototype_store"
             and _holds(value, label, skill_id)]
    store = pipeline.prototype_store
    found += [f"prototype_store.{name}" for name, value in vars(store).items()
              if name != "cache" and _holds(value, label)]
    return found


def _register(p, skill_id, name, lang=LANG):
    p._handle_intent4_register_template(Message(
        SpecMessage.INTENT_REGISTER_TEMPLATE.value,
        data={"skill_id": skill_id, "intent_name": name, "lang": lang,
              "samples": ["set the level to {number:amount}", "level {number:amount}"],
              "blacklist": ["reset the level"],
              "required_keywords": ["level"],
              "requires_context": ["room"],
              "excludes_context": ["night"]},
        context={"skill_id": skill_id}))
    p._handle_intent4_disable(Message(
        SpecMessage.INTENT_DISABLE.value,
        data={"skill_id": skill_id, "intent_name": name, "lang": lang},
        context={"skill_id": skill_id}))


@pytest.fixture
def pipeline():
    p = _make_prototype_pipeline()
    p._handle_intent4_register_entity(Message(
        SpecMessage.ENTITY_REGISTER.value,
        data={"skill_id": SKILL, "entity_name": "room", "lang": LANG,
              "samples": ["kitchen"]},
        context={"skill_id": SKILL}))
    _register(p, SKILL, NAME)
    _register(p, OTHER, "keep")
    assert holders(p, LABEL), "the registration left no trace to remove"
    return p


def _intent4_deregister(p, **extra):
    p._handle_intent4_deregister_intent(Message(
        SpecMessage.INTENT_DEREGISTER.value,
        data={"skill_id": SKILL, "intent_name": NAME, **extra},
        context={"skill_id": SKILL}))


def _intent4_deregister_lang(p):
    _intent4_deregister(p, lang=LANG)


def _intent4_deregister_all_langs(p):
    _intent4_deregister(p)


def _intent4_deregister_skill(p):
    p._handle_intent4_deregister_skill(Message(
        SpecMessage.SKILL_DEREGISTER.value,
        data={"skill_id": SKILL}, context={"skill_id": SKILL}))


def _legacy_detach_intent(p):
    p._handle_detach_intent(Message("detach_intent", data={"intent_name": LABEL}))


def _legacy_detach_skill(p):
    p._handle_detach_skill(Message("detach_skill", data={"skill_id": SKILL}))


LABEL_PATHS = [
    pytest.param(_intent4_deregister_lang, id="intent4-lang-scoped"),
    pytest.param(_intent4_deregister_all_langs, id="intent4-all-langs"),
    pytest.param(_legacy_detach_intent, id="legacy-detach-intent",
                 marks=pytest.mark.xfail(strict=True, reason=LEGACY_DETACH_BLACKLIST_REASON)),
]
SKILL_PATHS = [
    pytest.param(_intent4_deregister_skill, id="intent4-deregister-skill"),
    pytest.param(_legacy_detach_skill, id="legacy-detach-skill",
                 marks=pytest.mark.xfail(strict=True, reason=LEGACY_DETACH_BLACKLIST_REASON)),
]


@pytest.mark.parametrize("remove", LABEL_PATHS)
def test_label_removal_leaves_no_entry(pipeline, remove):
    remove(pipeline)
    assert holders(pipeline, LABEL) == []
    assert holders(pipeline, OTHER_LABEL), "the other skill's label must stay"


@pytest.mark.parametrize("remove", SKILL_PATHS)
def test_skill_removal_leaves_no_entry(pipeline, remove):
    remove(pipeline)
    assert holders(pipeline, LABEL, skill_id=SKILL) == []
    assert holders(pipeline, OTHER_LABEL), "the other skill's label must stay"


@pytest.mark.xfail(strict=True, reason=LEGACY_DETACH_BLACKLIST_REASON)
def test_legacy_detach_intent_cleans_blacklist_and_required(pipeline):
    """#135: the legacy detach must clean the blacklist and required entries."""
    _legacy_detach_intent(pipeline)
    assert pipeline.excluded_keywords.keys() == {OTHER_LABEL}
    assert pipeline.required_keywords.keys() == {OTHER_LABEL}

