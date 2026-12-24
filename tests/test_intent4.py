"""Unit tests for OVOS-INTENT-4 template/entity registration adoption.

m2v is a TEMPLATE-style engine (it matches on example utterances), so it
consumes `ovos.intent.register.template` (§6) and `ovos.entity.register`
(§7) in addition to the legacy `padatious:register_intent` topics. It does
NOT consume `ovos.intent.register.keyword` (§11).
"""
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from ovos_bus_client.message import Message
from ovos_spec_tools import SpecMessage
from ovos_spec_tools.intent_topics import RESERVED_INTENT_NAMES
from ovos_spec_tools.context import context_slot_candidates
from ovos_spec_tools.expansion import iter_expand


def _make_prototype_pipeline(config=None):
    """Prototype-mode pipeline with a mocked StaticModel + FakeBus."""
    config = config or {}
    config.setdefault("model", "fake-embed-model")
    config["mode"] = "prototype"

    mock_embed_model = MagicMock()
    # identity rows so each sample becomes a distinct unit prototype
    mock_embed_model.encode.side_effect = lambda sents, **kw: np.eye(len(sents), 4, dtype=np.float32)

    fake_m2v = MagicMock()
    fake_m2v.StaticModel.from_pretrained.return_value = mock_embed_model

    with patch("ovos_m2v_pipeline.model.StaticModelPipeline"), \
         patch("ovos_m2v_pipeline.Configuration", return_value={}), \
         patch.dict(sys.modules, {"model2vec": fake_m2v}):
        from ovos_m2v_pipeline import Model2VecIntentPipeline
        from ovos_utils.fakebus import FakeBus
        pipeline = Model2VecIntentPipeline(bus=FakeBus(), config=config)
    pipeline.model = mock_embed_model
    return pipeline


def _make_classifier_pipeline(config=None):
    """Classifier-mode pipeline with a mocked StaticModelPipeline + FakeBus."""
    config = config or {}
    config.setdefault("model", "fake-model")

    mock_model = MagicMock()
    mock_model.classes_ = np.array([])
    mock_model.predict_proba.return_value = np.array([[]])

    with patch("ovos_m2v_pipeline.model.StaticModelPipeline") as MockSMP, \
         patch("ovos_m2v_pipeline.Configuration", return_value={}):
        MockSMP.from_pretrained.return_value = mock_model
        from ovos_m2v_pipeline import Model2VecIntentPipeline
        from ovos_utils.fakebus import FakeBus
        pipeline = Model2VecIntentPipeline(bus=FakeBus(), config=config)
    pipeline.model = mock_model
    return pipeline


class TestIntent4Subscriptions(unittest.TestCase):
    """The INTENT-4 topics are subscribed (and the keyword topic is NOT)."""

    def _registered_topics(self, pipeline):
        # FakeBus stores handlers in .ee (EventEmitter); fall back to events dict
        try:
            return set(pipeline.bus.ee._events.keys())
        except AttributeError:
            return set(getattr(pipeline.bus, "events", {}).keys())

    def test_prototype_mode_subscribes_template_not_keyword(self):
        p = _make_prototype_pipeline()
        topics = self._registered_topics(p)
        self.assertIn(SpecMessage.INTENT_REGISTER_TEMPLATE.value, topics)
        self.assertIn(SpecMessage.ENTITY_REGISTER.value, topics)
        self.assertIn(SpecMessage.INTENT_DEREGISTER.value, topics)
        self.assertIn(SpecMessage.SKILL_DEREGISTER.value, topics)
        self.assertNotIn(SpecMessage.INTENT_REGISTER_KEYWORD.value, topics)

    def test_classifier_mode_subscribes_template_not_keyword(self):
        p = _make_classifier_pipeline()
        topics = self._registered_topics(p)
        self.assertIn(SpecMessage.INTENT_REGISTER_TEMPLATE.value, topics)
        self.assertNotIn(SpecMessage.INTENT_REGISTER_KEYWORD.value, topics)

    def test_legacy_topics_still_subscribed(self):
        p = _make_prototype_pipeline()
        topics = self._registered_topics(p)
        self.assertIn("padatious:register_intent", topics)
        self.assertIn("detach_intent", topics)
        self.assertIn("detach_skill", topics)


class TestIntent4TemplateRegistration(unittest.TestCase):
    def _register(self, p, skill_id="music.skill", intent_name="play_music",
                  samples=None, lang="en-US"):
        msg = Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={
                "skill_id": skill_id,
                "intent_name": intent_name,
                "lang": lang,
                "samples": samples if samples is not None else ["play music", "put on a song"],
            },
            context={"skill_id": skill_id},
        )
        p._handle_intent4_register_template(msg)

    def test_register_accepted_and_label_tracked(self):
        p = _make_prototype_pipeline()
        self._register(p)
        self.assertIn("music.skill:play_music", p.intents)
        self.assertIn("music.skill:play_music", p.prototype_store.unique_labels)

    def test_registered_intent_matches_utterance(self):
        """Register via the template topic, then match an utterance.

        The mock encoder maps the Nth registered sample to basis vector e_N.
        With max_over_all the query that equals one prototype yields cosine 1.0.
        """
        p = _make_prototype_pipeline()
        # encode returns deterministic basis vectors; register a single sample
        self._register(p, samples=["play music"])
        # query embedding identical to the stored prototype -> cosine 1.0
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        results = list(p._match("play music"))
        self.assertEqual(len(results), 1)
        skill_id, label, score, slots = results[0]
        self.assertEqual(label, "music.skill:play_music")
        self.assertEqual(skill_id, "music.skill")
        self.assertAlmostEqual(score, 1.0, places=4)
        self.assertEqual(slots, {})

    def test_bracket_templates_expanded(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["(play|put on) the music"])
        # two expanded variants -> two prototypes for the label
        n = (p.prototype_store.labels == "music.skill:play_music").sum()
        self.assertEqual(n, 2)

    def test_replacement_on_re_register(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["one"])
        self._register(p, samples=["two"])  # same triple -> replaces (§8.1)
        self.assertEqual((p.prototype_store.labels == "music.skill:play_music").sum(), 1)

    def test_missing_samples_rejected(self):
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            self._register(p, samples=[])
        self.assertNotIn("music.skill:play_music", p.intents)
        warn.assert_called()

    def test_missing_identity_rejected(self):
        p = _make_prototype_pipeline()
        msg = Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                      data={"intent_name": "x", "samples": ["hi"]})
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(msg)
        warn.assert_called()
        self.assertEqual(len(p.prototype_store), 0)

    def test_ignored_label_skipped(self):
        p = _make_prototype_pipeline()
        p.ignore_labels = ["music.skill:play_music"]
        self._register(p)
        self.assertEqual(len(p.prototype_store), 0)

    def test_classifier_mode_tracks_label_only(self):
        p = _make_classifier_pipeline()
        msg = Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                      data={"skill_id": "music.skill", "intent_name": "play_music",
                            "lang": "en-US", "samples": ["play music"]},
                      context={"skill_id": "music.skill"})
        p._handle_intent4_register_template(msg)
        self.assertIn("music.skill:play_music", p.intents)
        self.assertIsNone(p.prototype_store)


class TestIntent4FrozenClassifierWarning(unittest.TestCase):
    """The frozen classifier warns (once per skill) that it accepted an
    INTENT-4 template registration it can never match; the prototype matcher
    never warns, since it actually consumes the registration."""

    def _msg(self, skill_id="music.skill", intent_name="play_music"):
        return Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": skill_id, "intent_name": intent_name,
                  "lang": "en-US", "samples": ["play music"]},
            context={"skill_id": skill_id},
        )

    def test_classifier_mode_warns_once_per_skill(self):
        p = _make_classifier_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(self._msg(intent_name="play_music"))
            p._handle_intent4_register_template(self._msg(intent_name="stop_music"))
            p._handle_intent4_register_template(self._msg(skill_id="other.skill"))
        self.assertEqual(warn.call_count, 2)
        first_msg = warn.call_args_list[0].args[0]
        self.assertIn("frozen classifier", first_msg)
        self.assertIn("ovos-m2v-prototype-pipeline", first_msg)
        self.assertIn("music.skill", first_msg)

    def test_prototype_mode_never_warns(self):
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(self._msg())
        warn.assert_not_called()


class TestIntent4EntityRegistration(unittest.TestCase):
    def test_entity_fills_template_slots(self):
        p = _make_prototype_pipeline()
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "music.skill", "entity_name": "engine",
                  "lang": "en-US", "samples": ["spotify", "youtube"]},
            context={"skill_id": "music.skill"}))
        self.assertIn("engine", p.entities["music.skill"]["en-US"])
        # register a template that references {engine}
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": "play_on",
                  "lang": "en-US", "samples": ["play on {engine}"]},
            context={"skill_id": "music.skill"},
        ))
        n = (p.prototype_store.labels == "music.skill:play_on").sum()
        # two entity values -> two filled prototypes
        self.assertEqual(n, 2)

    def test_entity_missing_samples_rejected(self):
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_entity(Message(
                SpecMessage.ENTITY_REGISTER.value,
                data={"skill_id": "s", "entity_name": "engine", "samples": []},
            context={"skill_id": "s"}))
        self.assertEqual(p.entities, {})
        warn.assert_called()

    def test_unregistered_slot_left_literal(self):
        p = _make_prototype_pipeline()
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": "play_on",
                  "lang": "en-US", "samples": ["play on {engine}"]},
            context={"skill_id": "music.skill"},
        ))
        # no entity registered -> single literal prototype, still accepted
        self.assertIn("music.skill:play_on", p.intents)


class TestIntent4Deregistration(unittest.TestCase):
    def _register(self, p, skill_id="music.skill", intent_name="play_music"):
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": skill_id, "intent_name": intent_name,
                  "lang": "en-US", "samples": ["play music"]},
            context={"skill_id": skill_id},
        ))

    def test_deregister_intent(self):
        p = _make_prototype_pipeline()
        self._register(p)
        p._handle_intent4_deregister_intent(Message(
            SpecMessage.INTENT_DEREGISTER.value,
            data={"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            context={"skill_id": "music.skill"},
        ))
        self.assertNotIn("music.skill:play_music", p.intents)
        self.assertNotIn("music.skill:play_music", p.prototype_store.unique_labels)

    def _register_lang(self, p, lang, sample, blacklist, required):
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music",
                  "lang": lang, "samples": [sample], "blacklist": [blacklist],
                  "required_keywords": [required]},
            context={"skill_id": "music.skill"},
        ))

    def _deregister(self, p, **lang):
        p._handle_intent4_deregister_intent(Message(
            SpecMessage.INTENT_DEREGISTER.value,
            data={"skill_id": "music.skill", "intent_name": "play_music", **lang},
            context={"skill_id": "music.skill"},
        ))

    def test_deregister_one_lang_keeps_the_other(self):
        """§8.2: the target is the (skill_id, intent_name, lang) triple."""
        p = _make_prototype_pipeline()
        self._register_lang(p, "en-US", "play music", "stop", "music")
        self._register_lang(p, "de-DE", "musik spielen", "halt", "musik")
        self._deregister(p, lang="en-US")
        self.assertEqual(p.prototype_store._langs_by_label,
                         {"music.skill:play_music": {"de-DE"}})
        self.assertIn("music.skill:play_music", p.intents)
        self.assertEqual(p.excluded_keywords,
                         {"music.skill:play_music": {"de-DE": ["halt"]}})
        self.assertEqual(p.required_keywords,
                         {"music.skill:play_music": {"de-DE": ["musik"]}})

    def test_deregister_last_lang_removes_label(self):
        p = _make_prototype_pipeline()
        self._register_lang(p, "en-US", "play music", "stop", "music")
        self._deregister(p, lang="en-US")
        self.assertNotIn("music.skill:play_music", p.intents)
        self.assertEqual(p.prototype_store.unique_labels.tolist(), [])
        self.assertEqual(p.excluded_keywords, {})
        self.assertEqual(p.required_keywords, {})

    def test_deregister_without_lang_removes_every_lang(self):
        p = _make_prototype_pipeline()
        self._register_lang(p, "en-US", "play music", "stop", "music")
        self._register_lang(p, "de-DE", "musik spielen", "halt", "musik")
        self._deregister(p)
        self.assertNotIn("music.skill:play_music", p.intents)
        self.assertEqual(p.prototype_store._langs_by_label, {})
        self.assertEqual(p.excluded_keywords, {})
        self.assertEqual(p.required_keywords, {})

    def test_classifier_deregister_one_lang_keeps_the_other(self):
        p = _make_classifier_pipeline()
        self._register_lang(p, "en-US", "play music", "stop", "music")
        self._register_lang(p, "de-DE", "musik spielen", "halt", "musik")
        self._deregister(p, lang="en-US")
        self.assertIn("music.skill:play_music", p.intents)
        self.assertEqual(p.excluded_keywords,
                         {"music.skill:play_music": {"de-DE": ["halt"]}})

    def test_deregister_skill_removes_all(self):
        p = _make_prototype_pipeline()
        self._register(p, intent_name="a")
        self._register(p, intent_name="b")
        self._register(p, skill_id="other.skill", intent_name="c")
        p._handle_intent4_deregister_skill(Message(
            SpecMessage.SKILL_DEREGISTER.value, data={"skill_id": "music.skill"},
            context={"skill_id": "music.skill"},
        ))
        self.assertNotIn("music.skill:a", p.intents)
        self.assertNotIn("music.skill:b", p.intents)
        self.assertIn("other.skill:c", p.intents)

    def test_deregister_entity(self):
        p = _make_prototype_pipeline()
        p.entities["music.skill"] = {"en-US": {"engine": ["spotify"]}}
        p._handle_intent4_deregister_entity(Message(
            SpecMessage.ENTITY_DEREGISTER.value,
            data={"skill_id": "music.skill", "entity_name": "engine", "lang": "en-US"},
            context={"skill_id": "music.skill"}))
        self.assertNotIn("engine", p.entities["music.skill"]["en-US"])

    @staticmethod
    def _session_message(topic, session_id, **data):
        from ovos_bus_client.session import Session
        return Message(topic, data=data,
                       context={"skill_id": "music.skill",
                                "session": Session(session_id=session_id).serialize()})

    def _control(self, p, topic, session_id):
        p._handle_intent4_disable(self._session_message(
            topic, session_id, skill_id="music.skill",
            intent_name="play_music", lang="en-US")) \
            if topic == SpecMessage.INTENT_DISABLE.value else \
            p._handle_intent4_enable(self._session_message(
                topic, session_id, skill_id="music.skill",
                intent_name="play_music", lang="en-US"))

    def _matches(self, p, session_id):
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        msg = self._session_message("recognizer_loop:utterance", session_id)
        return [label for _, label, _, _ in p._match("play music", msg)]

    def test_disable_is_session_scoped(self):
        # OVOS-INTENT-4 §8.5: disable affects only the session it arrived under
        p = _make_prototype_pipeline()
        self._register(p)
        self._control(p, SpecMessage.INTENT_DISABLE.value, "session-a")
        self.assertEqual(self._matches(p, "session-a"), [])
        self.assertEqual(self._matches(p, "session-b"), ["music.skill:play_music"])
        self.assertIn("music.skill:play_music", p.intents)
        self.assertIn("music.skill:play_music", p.prototype_store.unique_labels)

    def test_enable_rearms_without_reregistration(self):
        p = _make_prototype_pipeline()
        self._register(p)
        self._control(p, SpecMessage.INTENT_DISABLE.value, "session-a")
        self.assertEqual(self._matches(p, "session-a"), [])
        self._control(p, SpecMessage.INTENT_ENABLE.value, "session-a")
        self.assertEqual(self._matches(p, "session-a"), ["music.skill:play_music"])

    def test_reregistration_preserves_disabled_state(self):
        # §8.1: replacement preserves enabled/disabled state
        p = _make_prototype_pipeline()
        self._register(p)
        self._control(p, SpecMessage.INTENT_DISABLE.value, "session-a")
        self._register(p)
        self.assertEqual(self._matches(p, "session-a"), [])

    def test_deregistration_resets_disabled_state(self):
        p = _make_prototype_pipeline()
        self._register(p)
        self._control(p, SpecMessage.INTENT_DISABLE.value, "session-a")
        p._handle_intent4_deregister_intent(Message(
            SpecMessage.INTENT_DEREGISTER.value,
            data={"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            context={"skill_id": "music.skill"}))
        self._register(p)
        self.assertEqual(self._matches(p, "session-a"), ["music.skill:play_music"])

    def test_disable_unregistered_is_noop(self):
        p = _make_prototype_pipeline()
        self._control(p, SpecMessage.INTENT_DISABLE.value, "session-a")
        self.assertEqual(p._disabled, {})

    def test_default_session_disable_is_device_wide(self):
        # Miro's ruling: a disable under the default session reaches the
        # satellites that inherit the default registration (§11.2)
        p = _make_prototype_pipeline()
        self._register(p)
        p._handle_intent4_disable(Message(
            SpecMessage.INTENT_DISABLE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music",
                  "lang": "en-US"},
            context={"skill_id": "music.skill"}))
        self.assertEqual(self._matches(p, "a-satellite"), [])
        self.assertIn("music.skill:play_music", p.intents)

    def test_named_session_disable_does_not_reach_the_default(self):
        p = _make_prototype_pipeline()
        self._register(p)
        self._control(p, SpecMessage.INTENT_DISABLE.value, "session-a")
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        default_matches = [label for _, label, _, _ in p._match("play music", None)]
        self.assertEqual(default_matches, ["music.skill:play_music"])

    def test_classifier_mode_disable_is_session_scoped(self):
        p = _make_classifier_pipeline()
        self._register(p)
        self._control(p, SpecMessage.INTENT_DISABLE.value, "session-a")
        self.assertIn("music.skill:play_music", p.intents)
        self.assertEqual(p._session_disabled(self._session_message(
            "recognizer_loop:utterance", "session-a")), {"music.skill:play_music"})
        self.assertEqual(p._session_disabled(self._session_message(
            "recognizer_loop:utterance", "session-b")), frozenset())

class TestIntent4ContextGating(unittest.TestCase):
    """OVOS-CONTEXT-1 §6/§6.1 requires_context / excludes_context gating."""

    def _register(self, p, requires=None, excludes=None,
                  skill_id="music.skill", intent_name="play_music"):
        data = {"skill_id": skill_id, "intent_name": intent_name,
                "lang": "en-US", "samples": ["play music"]}
        if requires is not None:
            data["requires_context"] = requires
        if excludes is not None:
            data["excludes_context"] = excludes
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value, data=data,
            context={"skill_id": skill_id}))

    def _match_with_context(self, p, intent_context):
        # query embedding identical to the single stored prototype -> cosine 1.0
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        sess = MagicMock()
        sess.intent_context = intent_context
        with patch("ovos_m2v_pipeline.matching.SessionManager.get", return_value=sess):
            return list(p._match("play music"))

    def test_gate_stored_on_register(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"], excludes=[{"key": "busy", "scope": "shared"}])
        self.assertIn("music.skill:play_music", p._context_gates)
        requires, excludes = p._context_gates["music.skill:play_music"]
        self.assertEqual(requires, ["mode"])
        self.assertEqual(excludes, [{"key": "busy", "scope": "shared"}])

    def test_requires_context_present_matches(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"])
        # private key resolves to "<skill_id>:mode"
        results = self._match_with_context(p, {"music.skill:mode": {"value": "party"}})
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][1], "music.skill:play_music")

    def test_requires_context_absent_dropped(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"])
        results = self._match_with_context(p, {})
        self.assertEqual(results, [])

    def test_excludes_context_present_dropped(self):
        p = _make_prototype_pipeline()
        self._register(p, excludes=["busy"])
        results = self._match_with_context(p, {"music.skill:busy": {"value": True}})
        self.assertEqual(results, [])

    def test_excludes_context_absent_matches(self):
        p = _make_prototype_pipeline()
        self._register(p, excludes=["busy"])
        results = self._match_with_context(p, {})
        self.assertEqual(len(results), 1)

    def test_ungated_intent_always_matches(self):
        p = _make_prototype_pipeline()
        self._register(p)  # no requires/excludes
        self.assertNotIn("music.skill:play_music", p._context_gates)
        results = self._match_with_context(p, {})
        self.assertEqual(len(results), 1)

    def test_gate_cleared_on_deregister(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"])
        p._handle_intent4_deregister_intent(Message(
            SpecMessage.INTENT_DEREGISTER.value,
            data={"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            context={"skill_id": "music.skill"}))
        self.assertNotIn("music.skill:play_music", p._context_gates)

    def test_gate_cleared_on_skill_deregister(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"])
        p._handle_intent4_deregister_skill(Message(
            SpecMessage.SKILL_DEREGISTER.value, data={"skill_id": "music.skill"},
            context={"skill_id": "music.skill"}))
        self.assertNotIn("music.skill:play_music", p._context_gates)


class TestContext1SlotFill(unittest.TestCase):
    """OVOS-CONTEXT-1 §7 context-supplied slots.

    m2v is a label classifier and never extracts a slot value from the
    utterance, so any declared template slot is filled solely from live intent
    context (the "how tall is he" -> ``{person}`` = "Bob" continuous-
    conversation case of spec §3.2). Per the uniform §7 model the fill is
    independent of ``requires_context`` — a declared slot fills from a live
    entry regardless of any gate declaration.
    """

    def _register(self, p, requires=None, samples=None,
                  skill_id="bio.skill", intent_name="height_query"):
        data = {"skill_id": skill_id, "intent_name": intent_name,
                "lang": "en-US",
                "samples": samples if samples is not None else ["how tall is {person}"]}
        if requires is not None:
            data["requires_context"] = requires
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value, data=data,
            context={"skill_id": skill_id}))

    def _match_with_context(self, p, intent_context, utterance="how tall is he"):
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        sess = MagicMock()
        sess.intent_context = intent_context
        sess.blacklisted_intents = []
        sess.blacklisted_skills = []
        with patch("ovos_m2v_pipeline.matching.SessionManager.get", return_value=sess):
            return p.match_high([utterance], "en-US", Message("recognizer_loop:utterance"))

    def test_declared_slot_names_stored_on_register(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=[{"key": "person", "scope": "shared"}])
        self.assertEqual(p._intent_slots.get("bio.skill:height_query"), ["person"])

    def test_slot_names_parsed_before_entity_expansion(self):
        # entity registered for {person}; the stored slot name is still the
        # placeholder, parsed from the original sample, not an expanded value.
        p = _make_prototype_pipeline()
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "bio.skill", "entity_name": "person",
                  "lang": "en-US", "samples": ["Alice"]},
            context={"skill_id": "bio.skill"}))
        self._register(p, requires=[{"key": "person", "scope": "shared"}])
        self.assertEqual(p._intent_slots.get("bio.skill:height_query"), ["person"])

    def test_no_slot_no_entry(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["what time is it"],
                       requires=[{"key": "person", "scope": "shared"}])
        self.assertNotIn("bio.skill:height_query", p._intent_slots)

    def test_context_value_fills_slot_without_requires_context(self):
        # uniform §7: no requires_context declared, yet the declared {person}
        # slot fills from the live shared context entry.
        p = _make_prototype_pipeline()
        self._register(p)  # {person} slot declared, no gate
        self.assertNotIn("bio.skill:height_query", p._context_gates)
        match = self._match_with_context(p, {"person": {"value": "Bob"}})
        self.assertIsNotNone(match)
        self.assertEqual(match.match_data.get("person"), "Bob")

    def test_context_value_fills_slot_with_gate(self):
        # the fill also applies when a requires_context gate is present and
        # satisfied — gate and fill are independent.
        p = _make_prototype_pipeline()
        self._register(p, requires=[{"key": "person", "scope": "shared"}])
        match = self._match_with_context(p, {"person": {"value": "Bob"}})
        self.assertIsNotNone(match)
        self.assertEqual(match.match_data.get("person"), "Bob")

    def test_absent_context_slot_absent(self):
        p = _make_prototype_pipeline()
        self._register(p)  # {person} slot declared, no context entry
        match = self._match_with_context(p, {})
        self.assertIsNotNone(match)
        self.assertNotIn("person", match.match_data)

    def test_flag_only_context_does_not_fill(self):
        p = _make_prototype_pipeline()
        self._register(p)
        match = self._match_with_context(p, {"person": {"value": None}})
        # a null-valued (flag) entry supplies no value to fill the slot
        self.assertIsNotNone(match)
        self.assertNotIn("person", match.match_data)

    def test_slots_cleared_on_deregister(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=[{"key": "person", "scope": "shared"}])
        p._handle_intent4_deregister_intent(Message(
            SpecMessage.INTENT_DEREGISTER.value,
            data={"skill_id": "bio.skill", "intent_name": "height_query",
                  "lang": "en-US"},
            context={"skill_id": "bio.skill"}))
        self.assertNotIn("bio.skill:height_query", p._intent_slots)

    def test_slots_cleared_on_skill_deregister(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=[{"key": "person", "scope": "shared"}])
        p._handle_intent4_deregister_skill(Message(
            SpecMessage.SKILL_DEREGISTER.value, data={"skill_id": "bio.skill"},
            context={"skill_id": "bio.skill"}))
        self.assertNotIn("bio.skill:height_query", p._intent_slots)


class TestIntent4Blacklist(unittest.TestCase):
    """OVOS-INTENT-4 §6.1 template blacklist + session-level blacklists.

    m2v was the only matcher engine that ignored these; the filter mirrors
    padacioso's word-boundary ``_filter`` and adapt/padatious' session
    ``blacklisted_intents`` / ``blacklisted_skills`` gating.
    """

    def _register(self, p, skill_id="music.skill", intent_name="play_music",
                  samples=None, blacklist=None, lang="en-US"):
        data = {
            "skill_id": skill_id,
            "intent_name": intent_name,
            "lang": lang,
            "samples": samples if samples is not None else ["play music"],
        }
        if blacklist is not None:
            data["blacklist"] = blacklist
        p._handle_intent4_register_template(
            Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                    data=data, context={"skill_id": skill_id}))

    @staticmethod
    def _pin_query_vector(p):
        # query embedding identical to the stored prototype -> cosine 1.0
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]],
                                               dtype=np.float32)

    def _session_message(self, **session_kwargs):
        from ovos_bus_client.session import Session
        sess = Session(session_id="s")
        for k, v in session_kwargs.items():
            setattr(sess, k, v)
        return Message("recognizer_loop:utterance",
                       context={"session": sess.serialize()})

    def test_blacklist_stored_on_register(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["play music"], blacklist=["trailer"])
        self.assertEqual(p.excluded_keywords["music.skill:play_music"],
                         {"en-US": ["trailer"]})

    def test_blacklist_suppresses_match(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["play music"], blacklist=["trailer"])
        self._pin_query_vector(p)
        # (a) blacklisted phrase present -> no match (§6.1)
        self.assertEqual(list(p._match("play the trailer")), [])
        # (a) clean utterance still matches
        results = list(p._match("play music"))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][1], "music.skill:play_music")

    def test_blacklist_phrase_occurs_in_unspaced_text(self):
        # OVOS-INTENT-2 §4.3: each Han character is a word, so a phrase
        # occurs inside an unspaced utterance and next to Latin text
        p = _make_prototype_pipeline()
        self._register(p, samples=["播放音乐"], blacklist=["预告片", "trailer"],
                       lang="zh-CN")
        self._pin_query_vector(p)
        self.assertEqual(len(list(p._match("播放音乐", lang="zh-CN"))), 1)
        self.assertEqual(list(p._match("播放预告片的音乐", lang="zh-CN")), [])
        self.assertEqual(list(p._match("播放trailer音乐", lang="zh-CN")), [])

    def test_session_blacklisted_intent_dropped(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["play music"])
        self._pin_query_vector(p)
        # control: no blacklist -> matches
        self.assertEqual(len(list(p._match("play music"))), 1)
        # (b) intent blacklisted in session -> dropped
        msg = self._session_message(
            blacklisted_intents=["music.skill:play_music"])
        self.assertEqual(list(p._match("play music", msg)), [])

    def test_session_blacklisted_skill_dropped(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["play music"])
        self._pin_query_vector(p)
        # (b) skill blacklisted in session -> dropped
        msg = self._session_message(blacklisted_skills=["music.skill"])
        self.assertEqual(list(p._match("play music", msg)), [])

    def test_deregister_intent_drops_blacklist(self):
        p = _make_prototype_pipeline()
        self._register(p, samples=["play music"], blacklist=["trailer"])
        p._handle_intent4_deregister_intent(Message(
            SpecMessage.INTENT_DEREGISTER.value,
            data={"skill_id": "music.skill", "intent_name": "play_music",
                  "lang": "en-US"},
            context={"skill_id": "music.skill"}))
        self.assertNotIn("music.skill:play_music", p.excluded_keywords)


class TestBlacklistSuppression(unittest.TestCase):
    """OVOS-INTENT-2 §4.3: "If any phrase from the set occurs in the user's
    utterance, that intent is suppressed — a hard, score-independent
    rejection, not a confidence penalty. A `.blacklist` does not affect any
    other intent."

    Every case runs in both modes and at every confidence tier.
    """

    MUSIC = "music.skill:play_music"
    VIDEO = "video.skill:play_video"

    def _register(self, p, label, lang, blacklist=None):
        skill_id, intent_name = label.split(":")
        data = {"skill_id": skill_id, "intent_name": intent_name,
                "lang": lang, "samples": ["play music"]}
        if blacklist is not None:
            data["blacklist"] = blacklist
        p._handle_intent4_register_template(
            Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                    data=data, context={"skill_id": skill_id}))

    def _pipelines(self):
        """A prototype and a classifier pipeline, each scoring MUSIC and VIDEO
        above every tier threshold for any utterance. The classifier answers
        its own low tier; the default low tier is a prototype pipeline, which
        the prototype mode covers."""
        proto = _make_prototype_pipeline()
        classifier = _make_classifier_pipeline({"low_tier": "classifier"})
        classifier.model.classes_ = np.array([self.MUSIC, self.VIDEO])
        classifier.model.predict_proba.return_value = np.array([[0.95, 0.05]])
        for p in (proto, classifier):
            self._register(p, self.MUSIC, "en-US", ["trailer", "music video"])
            self._register(p, self.MUSIC, "es-ES", ["avance"])
            self._register(p, self.VIDEO, "en-US")
            self._register(p, self.VIDEO, "es-ES")
        # every query embeds onto the stored prototypes: cosine 1.0
        proto.model.encode.side_effect = None
        proto.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]],
                                                   dtype=np.float32)
        return {"prototype": proto, "classifier": classifier}

    def _tiers(self, p, utterance, lang):
        """The label each tier answers with, or None."""
        msg = Message("recognizer_loop:utterance",
                      {"utterances": [utterance], "lang": lang})
        out = {}
        for tier in ("high", "medium", "low"):
            match = getattr(p, f"match_{tier}")([utterance], lang, msg)
            out[tier] = match.match_type if match else None
        return out

    def _candidates(self, p, utterance, lang):
        return [label for _, label, _, _ in p._match(utterance, None, lang)]

    def test_phrase_suppresses_the_intent_at_every_tier(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertEqual(self._tiers(p, "play some music", "en-US"),
                                 {t: self.MUSIC for t in ("high", "medium", "low")})
                self.assertNotIn(self.MUSIC,
                                 self._candidates(p, "play the trailer", "en-US"))
                tiers = self._tiers(p, "play the trailer", "en-US")
                self.assertNotIn(self.MUSIC, tiers.values(), tiers)

    def test_multi_word_phrase_is_a_contiguous_token_run(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertNotIn(self.MUSIC, self._candidates(
                    p, "show me that music video", "en-US"))
                # the same words, not adjacent, do not form the phrase
                self.assertIn(self.MUSIC, self._candidates(
                    p, "play music from the video", "en-US"))

    def test_punctuation_does_not_hide_a_phrase(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                for utterance in ("play the trailer.", "play the trailer, please",
                                  "Play the TRAILER!", "a music-video please"):
                    self.assertNotIn(self.MUSIC,
                                     self._candidates(p, utterance, "en-US"),
                                     utterance)

    def test_a_phrase_inside_a_word_does_not_occur(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self._register(p, self.MUSIC, "en-US", ["art"])
                self.assertNotIn(self.MUSIC,
                                 self._candidates(p, "play some art", "en-US"))
                self.assertEqual(self._tiers(p, "start the music", "en-US"),
                                 {t: self.MUSIC for t in ("high", "medium", "low")})

    def test_other_intents_are_unaffected(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertIn(self.VIDEO,
                              self._candidates(p, "play the trailer", "en-US"))
                self.assertEqual(p._excluded_labels("play the trailer", "en-US"),
                                 [self.MUSIC])

    def test_each_language_keeps_its_own_phrases(self):
        """A later es-ES registration must not replace the en-US phrases."""
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertNotIn(self.MUSIC,
                                 self._candidates(p, "play the trailer", "en-US"))
                self.assertNotIn(self.MUSIC,
                                 self._candidates(p, "pon el avance", "es-ES"))

    def test_a_phrase_does_not_cross_languages(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertIn(self.MUSIC,
                              self._candidates(p, "pon el trailer", "es-ES"))
                self.assertIn(self.MUSIC,
                              self._candidates(p, "play the avance", "en-US"))

    def test_a_dialect_uses_its_closest_registration(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertNotIn(self.MUSIC,
                                 self._candidates(p, "play the trailer", "en-GB"))
                self.assertNotIn(self.MUSIC,
                                 self._candidates(p, "pon el avance", "es-MX"))

    def test_a_language_without_phrases_borrows_none(self):
        """pt-PT registers no blacklist, so pt-BR resolves to pt-PT, which
        suppresses nothing, never to another language's phrases."""
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self._register(p, self.MUSIC, "pt-PT")
                self.assertIn(self.MUSIC,
                              self._candidates(p, "toca o trailer", "pt-BR"))

    def test_re_registering_a_language_replaces_its_phrases(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self._register(p, self.MUSIC, "en-US")
                self.assertIn(self.MUSIC,
                              self._candidates(p, "play the trailer", "en-US"))
                self.assertNotIn(self.MUSIC,
                                 self._candidates(p, "pon el avance", "es-ES"))


class TestBlacklistConcurrentRegistration(unittest.TestCase):
    """Bus handlers run on a thread pool, so skills register intents while
    utterances are matched. Matching must never fail because a registration
    changed the blacklist store under it."""

    def _register(self, p, skill_id, intent_name, lang="en-US", blacklist=None):
        data = {"skill_id": skill_id, "intent_name": intent_name,
                "lang": lang, "samples": ["play music"]}
        if blacklist is not None:
            data["blacklist"] = blacklist
        p._handle_intent4_register_template(
            Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                    data=data, context={"skill_id": skill_id}))

    def test_matching_while_skills_register(self):
        import threading
        p = _make_prototype_pipeline()
        self._register(p, "music.skill", "play_music", blacklist=["trailer"])
        for k in range(300):
            self._register(p, f"s{k}.skill", f"i{k}")
        errors = []
        suppressed = []
        done = threading.Event()

        def match():
            while not done.is_set():
                try:
                    suppressed.append(
                        p._excluded_labels("play the trailer now", "en-US"))
                except RuntimeError as exc:
                    errors.append(exc)

        matcher = threading.Thread(target=match)
        matcher.start()
        try:
            langs = iter(["es-ES", "pt-PT", "fr-FR", "de-DE", "it-IT",
                          "nl-NL", "ca-ES", "gl-ES", "pl-PL", "sv-SE"])
            for k in range(300, 900):
                self._register(p, f"s{k}.skill", f"i{k}")
                if k % 100 == 0:
                    # a new language of the blacklisted intent itself
                    self._register(p, "music.skill", "play_music",
                                   lang=next(langs), blacklist=["avance"])
        finally:
            done.set()
            matcher.join()
        self.assertEqual(errors, [])
        self.assertTrue(suppressed)
        self.assertEqual(p._excluded_labels("play the trailer now", "en-US"),
                         ["music.skill:play_music"])


class TestRequiredKeywords(unittest.TestCase):
    """OVOS-INTENT-3 §5.6: "The engine **MUST NOT** report a match for the
    intent when no keyword of the set occurs. Like `.blacklist` suppression,
    this is a hard, score-independent rejection, and every engine that scores
    the intent applies it."

    Both intents score above every tier threshold for any utterance, and the
    tie goes to LIFESPAN, so only the required keywords decide. Every case
    runs in both modes.
    """

    LIFESPAN = "confucius.skill:confucius_lifespan"
    QUOTE = "confucius.skill:confucius_quote"
    TIERS = ("high", "medium", "low")

    def _register(self, p, label, lang, required=None):
        skill_id, intent_name = label.split(":")
        data = {"skill_id": skill_id, "intent_name": intent_name,
                "lang": lang, "samples": ["when was confucius born"]}
        if required is not None:
            data["required_keywords"] = required
        p._handle_intent4_register_template(
            Message(SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                    data=data, context={"skill_id": skill_id}))

    def _pipelines(self):
        proto = _make_prototype_pipeline()
        classifier = _make_classifier_pipeline({"low_tier": "classifier"})
        classifier.model.classes_ = np.array([self.LIFESPAN, self.QUOTE])
        classifier.model.predict_proba.return_value = np.array([[0.95, 0.05]])
        for p in (proto, classifier):
            self._register(p, self.LIFESPAN, "en-US", ["confucius", "kong fuzi"])
            self._register(p, self.LIFESPAN, "de-DE", ["konfuzius", "kong fuzi"])
            self._register(p, self.QUOTE, "en-US")
            self._register(p, self.QUOTE, "de-DE", [])
        proto.model.encode.side_effect = None
        proto.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]],
                                                   dtype=np.float32)
        return {"prototype": proto, "classifier": classifier}

    def _tiers(self, p, utterance, lang):
        msg = Message("recognizer_loop:utterance",
                      {"utterances": [utterance], "lang": lang})
        out = {}
        for tier in self.TIERS:
            match = getattr(p, f"match_{tier}")([utterance], lang, msg)
            out[tier] = match.match_type if match else None
        return out

    def _candidates(self, p, utterance, lang):
        return [label for _, label, _, _ in p._match(utterance, None, lang)]

    def test_named_person_matches_and_another_person_does_not(self):
        cases = {"en-US": ("when was confucius born", "when was einstein born"),
                 "de-DE": ("wann wurde konfuzius geboren",
                           "wann wurde einstein geboren")}
        for mode, p in self._pipelines().items():
            for lang, (named, other) in cases.items():
                with self.subTest(mode=mode, lang=lang):
                    self.assertEqual(self._tiers(p, named, lang),
                                     {t: self.LIFESPAN for t in self.TIERS})
                    self.assertEqual(self._candidates(p, other, lang), [self.QUOTE])
                    self.assertNotIn(self.LIFESPAN,
                                     self._tiers(p, other, lang).values())

    def test_multi_word_keyword_is_a_contiguous_token_run(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertEqual(self._candidates(p, "when was Kong Fuzi born?", "en-US"),
                                 [self.LIFESPAN, self.QUOTE])
                self.assertEqual(self._candidates(p, "kong said fuzi was born", "en-US"),
                                 [self.QUOTE])

    def test_punctuation_does_not_hide_a_keyword(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                for utterance in ("When was CONFUCIUS born?", "confucius, when was he born",
                                  "was it confucius' birth"):
                    self.assertEqual(self._candidates(p, utterance, "en-US"),
                                     [self.LIFESPAN, self.QUOTE], utterance)

    def test_a_keyword_inside_a_word_does_not_occur(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                for utterance in ("when was neoconfucius born",
                                  "when were the confuciuses born",
                                  "when was kong fuzian born"):
                    self.assertEqual(self._candidates(p, utterance, "en-US"),
                                     [self.QUOTE], utterance)

    def test_a_keyword_does_not_cross_languages(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertEqual(self._candidates(p, "when was konfuzius born", "en-US"),
                                 [self.QUOTE])
                self.assertEqual(self._candidates(p, "wann wurde confucius geboren", "de-DE"),
                                 [self.QUOTE])

    def test_a_keyword_occurs_in_unspaced_text(self):
        """OVOS-INTENT-2 §4.3: each Han character is a word, so a Han
        keyword occurs inside an unspaced utterance and a Latin keyword
        occurs next to Han text."""
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self._register(p, self.LIFESPAN, "zh-CN", ["孔子", "confucius"])
                self._register(p, self.QUOTE, "zh-CN")
                for utterance in ("孔子是哪年出生的", "confucius是哪年出生的"):
                    self.assertEqual(self._candidates(p, utterance, "zh-CN"),
                                     [self.LIFESPAN, self.QUOTE], utterance)
                self.assertEqual(self._candidates(p, "爱因斯坦是哪年出生的", "zh-CN"),
                                 [self.QUOTE])

    def test_a_language_without_required_keywords_has_no_requirement(self):
        """fr-FR registers no `.required`, so a French utterance naming
        nobody still matches, and never borrows the en-US or de-DE set."""
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self._register(p, self.LIFESPAN, "fr-FR")
                self.assertEqual(self._tiers(p, "quand est né einstein", "fr-FR"),
                                 {t: self.LIFESPAN for t in self.TIERS})

    def test_a_dialect_uses_its_closest_registration(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self.assertEqual(self._candidates(p, "when was einstein born", "en-GB"),
                                 [self.QUOTE])
                self.assertEqual(self._candidates(p, "when was confucius born", "en-GB"),
                                 [self.LIFESPAN, self.QUOTE])
                self.assertEqual(self._candidates(p, "wann starb mozart", "de-AT"),
                                 [self.QUOTE])

    def test_an_intent_without_required_keywords_is_unchanged(self):
        """QUOTE registers no `required_keywords` in en-US and an empty list
        in de-DE: neither is a requirement, so it answers every utterance."""
        for mode, p in self._pipelines().items():
            for lang, utterance in (("en-US", "tell me something wise"),
                                    ("de-DE", "sag mir etwas weises")):
                with self.subTest(mode=mode, lang=lang):
                    self.assertIn(self.QUOTE, self._candidates(p, utterance, lang))

    def test_re_registering_a_language_replaces_its_keywords(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                self._register(p, self.LIFESPAN, "en-US", ["laozi"])
                self.assertEqual(self._candidates(p, "when was confucius born", "en-US"),
                                 [self.QUOTE])
                self.assertEqual(self._candidates(p, "when was laozi born", "en-US"),
                                 [self.LIFESPAN, self.QUOTE])
                self._register(p, self.LIFESPAN, "en-US")
                self.assertEqual(self._candidates(p, "when was einstein born", "en-US"),
                                 [self.LIFESPAN, self.QUOTE])
                # the de-DE set is untouched by the en-US registrations
                self.assertEqual(self._candidates(p, "wann starb mozart", "de-DE"),
                                 [self.QUOTE])

    def test_deregistration_drops_the_keywords(self):
        for mode, p in self._pipelines().items():
            with self.subTest(mode=mode):
                p._handle_intent4_deregister_intent(Message(
                    SpecMessage.INTENT_DEREGISTER.value,
                    data={"skill_id": "confucius.skill",
                          "intent_name": "confucius_lifespan"},
                    context={"skill_id": "confucius.skill"}))
                self.assertNotIn(self.LIFESPAN, p.required_keywords)
                self._register(p, self.LIFESPAN, "en-US")
                self.assertEqual(self._candidates(p, "when was einstein born", "en-US"),
                                 [self.LIFESPAN, self.QUOTE])


class TestPadatiousContextGating(unittest.TestCase):
    """OVOS-CONTEXT-1 §6/§6.1 gating for the legacy ``padatious:register_intent``
    wire contract, mirroring ``TestIntent4ContextGating``. §6's tolerated
    ``requires_context`` / ``excludes_context`` extra fields on the padatious
    payload must be honoured the same as on the INTENT-4 template payload."""

    def _register(self, p, requires=None, excludes=None,
                  skill_id="music.skill", intent_name="play_music"):
        data = {"name": f"{skill_id}:{intent_name}.intent",
                "samples": ["play music"]}
        if requires is not None:
            data["requires_context"] = requires
        if excludes is not None:
            data["excludes_context"] = excludes
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        p._handle_register_padatious(Message("padatious:register_intent", data=data,
                                             context={"skill_id": skill_id}))

    def _match_with_context(self, p, intent_context):
        p.model.encode.side_effect = None
        p.model.encode.return_value = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        sess = MagicMock()
        sess.intent_context = intent_context
        with patch("ovos_m2v_pipeline.matching.SessionManager.get", return_value=sess):
            return list(p._match("play music"))

    def test_gate_stored_on_register(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"], excludes=[{"key": "busy", "scope": "shared"}])
        self.assertIn("music.skill:play_music", p._context_gates)
        requires, excludes = p._context_gates["music.skill:play_music"]
        self.assertEqual(requires, ["mode"])
        self.assertEqual(excludes, [{"key": "busy", "scope": "shared"}])

    def test_requires_context_absent_dropped(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["confirming_milk"])
        results = self._match_with_context(p, {})
        self.assertEqual(results, [])

    def test_requires_context_flag_present_matches(self):
        # OVOS-CONTEXT-1 §3.2 confirmation-branch flag shape, verbatim:
        # `{ "value": null, "turns_remaining": 1 }` under the private key
        # `<skill_id>:confirming_milk`.
        p = _make_prototype_pipeline()
        self._register(p, requires=["confirming_milk"])
        results = self._match_with_context(
            p, {"music.skill:confirming_milk": {"value": None, "turns_remaining": 1}})
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][1], "music.skill:play_music")

    def test_requires_context_flag_dead_when_turns_exhausted(self):
        # Same flag shape but `turns_remaining: 0` -> not live per §2 -> gate fails.
        p = _make_prototype_pipeline()
        self._register(p, requires=["confirming_milk"])
        results = self._match_with_context(
            p, {"music.skill:confirming_milk": {"value": None, "turns_remaining": 0}})
        self.assertEqual(results, [])

    def test_excludes_context_present_dropped(self):
        p = _make_prototype_pipeline()
        self._register(p, excludes=["busy"])
        results = self._match_with_context(p, {"music.skill:busy": {"value": None}})
        self.assertEqual(results, [])

    def test_excludes_context_absent_matches(self):
        p = _make_prototype_pipeline()
        self._register(p, excludes=["busy"])
        results = self._match_with_context(p, {})
        self.assertEqual(len(results), 1)

    def test_ungated_sibling_matches_while_gated_excluded(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"], intent_name="play_music")
        self._register(p, intent_name="stop_music")
        results = self._match_with_context(p, {})
        labels = [r[1] for r in results]
        self.assertNotIn("music.skill:play_music", labels)
        self.assertIn("music.skill:stop_music", labels)

    def test_reregistration_replaces_gate(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"])
        self._register(p, requires=None, excludes=["busy"])
        requires, excludes = p._context_gates["music.skill:play_music"]
        self.assertEqual(requires, [])
        self.assertEqual(excludes, ["busy"])

    def test_gate_cleared_on_detach(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"])
        p._handle_detach_intent(Message(
            "detach_intent", data={"intent_name": "music.skill:play_music.intent"}))
        self.assertNotIn("music.skill:play_music", p._context_gates)

    def test_gate_cleared_on_detach_skill(self):
        p = _make_prototype_pipeline()
        self._register(p, requires=["mode"])
        p._handle_detach_skill(Message(
            "detach_skill", data={"skill_id": "music.skill"},
            context={"skill_id": "music.skill"}))
        self.assertNotIn("music.skill:play_music", p._context_gates)

    def test_context_gate_not_part_of_cache_key(self):
        """The gate is enforced at match time and does not change the
        embeddings, so changing requires_context alone must not re-encode
        (re-hit the prototype cache instead)."""
        cache = MagicMock()
        cache.load.return_value = None
        p = _make_prototype_pipeline()
        p.cache = cache
        p._prototype_cache_enabled = True
        p.prototype_store.cache = cache

        self._register(p, requires=None)
        self.assertEqual(cache.load.call_count, 1)
        key_without_gate = cache.load.call_args[0][1]

        self._register(p, requires=["mode"])
        # the templates are unchanged, so the registration is recognised
        # before the cache is even read; the new gate is still recorded
        self.assertEqual(cache.load.call_count, 1)
        self.assertEqual(p._context_gates["music.skill:play_music"][0], ["mode"])

        # and a cold store keys it the same way
        p._forget(lambda label: label == "music.skill:play_music")
        self._register(p, requires=["mode"])
        self.assertEqual(cache.load.call_count, 2)
        key_with_gate = cache.load.call_args[0][1]
        self.assertEqual(key_without_gate, key_with_gate)


class TestPadatiousLegacyEntityExpansion(unittest.TestCase):
    """Legacy ``padatious:register_intent`` templates that reference a
    ``{slot}`` placeholder must be filled through the same
    ``_expand_entities`` machinery as OVOS-INTENT-4 templates, using
    whatever entities have been registered (currently only via the
    INTENT-4 ``ovos.entity.register`` topic -- the legacy wire itself
    delivers no entity value messages to this plugin). Before the fix the
    legacy path never called ``_expand_entities`` at all, so the literal
    ``"{color}"`` token was embedded as a prototype."""

    def test_entity_fills_legacy_template_slots(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "paint.skill", "entity_name": "color",
                  "lang": "en-US", "samples": ["red", "blue"]},
            context={"skill_id": "paint.skill"}))
        self.assertIn("color", p.entities["paint.skill"]["en-US"])

        encoded_sentences = []
        p.model.encode.side_effect = lambda sents, **kw: (
            encoded_sentences.extend(sents),
            np.eye(len(sents), 4, dtype=np.float32))[1]

        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "paint.skill:paint_it", "lang": "en-US",
                  "samples": ["I like {color}"]},
            context={"skill_id": "paint.skill"}))

        labels = p.prototype_store.labels
        self.assertIn("paint.skill:paint_it", p.intents)
        # two entity values -> two filled prototypes, no literal placeholder
        n = (labels == "paint.skill:paint_it").sum()
        self.assertEqual(n, 2)
        self.assertEqual(sorted(encoded_sentences), ["i like blue", "i like red"])

    def test_legacy_registration_cache_key_includes_entity_values(self):
        """The cache key computed by the legacy handler itself (not just
        ``_prototype_cache_key`` called directly) changes once the
        referenced entity is registered, so a stale unexpanded cache
        entry is invalidated rather than reused."""
        p = _make_prototype_pipeline()
        p._prototype_cache_enabled = True
        cache = MagicMock()
        cache.load.return_value = None
        p.cache = cache
        p.prototype_store.cache = cache

        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "paint.skill:paint_it", "lang": "en-US",
                  "samples": ["I like {color}"]},
            context={"skill_id": "paint.skill"}))
        key_without_entity = cache.load.call_args[0][1]

        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "paint.skill", "entity_name": "color",
                  "lang": "en-US", "samples": ["red", "blue"]},
            context={"skill_id": "paint.skill"}))
        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "paint.skill:paint_it", "lang": "en-US",
                  "samples": ["I like {color}"]},
            context={"skill_id": "paint.skill"}))
        key_with_entity = cache.load.call_args[0][1]

        self.assertNotEqual(key_without_entity, key_with_entity)

    def test_legacy_cache_key_distinguishes_entities_and_lang(self):
        """The legacy handler's own cache key must fold BOTH the referenced
        entity values and the registration language into the hash: a
        change to either one, with the other held fixed, has to produce a
        different key or a stale cache entry for the wrong entity set /
        the wrong language gets reused."""
        p = _make_prototype_pipeline()
        p._prototype_cache_enabled = True
        cache = MagicMock()
        cache.load.return_value = None
        p.cache = cache
        p.prototype_store.cache = cache

        def register(lang):
            p._handle_register_padatious(Message(
                "padatious:register_intent",
                data={"name": "paint.skill:paint_it", "lang": lang,
                      "samples": ["I like {color}"]},
                context={"skill_id": "paint.skill"}))
            return cache.load.call_args[0][1]

        key_en_no_entity = register("en-US")

        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "paint.skill", "entity_name": "color",
                  "lang": "en-US", "samples": ["red", "blue"]},
            context={"skill_id": "paint.skill"}))
        key_en_with_entity = register("en-US")
        key_pt_with_entity = register("pt-PT")

        # entity values changed, lang fixed
        self.assertNotEqual(key_en_no_entity, key_en_with_entity)
        # lang changed, entity values fixed
        self.assertNotEqual(key_en_with_entity, key_pt_with_entity)


class TestTypedSlotPrefixAndExpansionOrder(unittest.TestCase):
    """OVOS-INTENT-1 §3.4 lets a slot placeholder carry a type prefix
    (``{type:name}``); §4.1 requires an engine that does not implement
    typed slots to treat it exactly like the untyped ``{name}`` form. m2v
    is such an engine. ``iter_expand`` already normalizes a typed
    placeholder for the encoded text, so the load-bearing effect of
    stripping the prefix on the raw samples is ``entity_values`` (and
    through it the prototype cache key): computed from the RAW, unexpanded
    samples via a slot regex that never matches the colon, so a typed
    placeholder's referenced entity is invisible to both without the
    strip."""

    def _cache_key_entity_values(self, p):
        captured = {}
        orig = p._prototype_cache_key
        def spy(raw_samples, entity_values, lang=None):
            captured["entity_values"] = entity_values
            return orig(raw_samples, entity_values, lang=lang)
        p._prototype_cache_key = spy
        return captured

    def test_typed_slot_entity_values_on_intent4_wire(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "alarm.skill", "entity_name": "amount",
                  "lang": "en-US", "samples": ["5", "10"]},
            context={"skill_id": "alarm.skill"}))
        captured = self._cache_key_entity_values(p)

        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "alarm.skill", "intent_name": "set_timer",
                  "lang": "en-US",
                  "samples": ["set a timer for {number:amount} minutes"]},
            context={"skill_id": "alarm.skill"}))

        self.assertIn("alarm.skill:set_timer", p.intents)
        self.assertEqual({k: sorted(v) for k, v in captured["entity_values"].items()},
                         {"amount": ["10", "5"]})

    def test_typed_slot_entity_values_on_legacy_wire(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "alarm.skill", "entity_name": "amount",
                  "lang": "en-US", "samples": ["5", "10"]},
            context={"skill_id": "alarm.skill"}))
        captured = self._cache_key_entity_values(p)

        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "alarm.skill:set_timer", "lang": "en-US",
                  "samples": ["set a timer for {number:amount} minutes"]},
            context={"skill_id": "alarm.skill"}))

        self.assertIn("alarm.skill:set_timer", p.intents)
        self.assertEqual({k: sorted(v) for k, v in captured["entity_values"].items()},
                         {"amount": ["10", "5"]})


class TestTypedSlotContextFill(unittest.TestCase):
    """OVOS-CONTEXT-1 §7: a typed placeholder (``{number:amount}``) must be
    declared under its bare name, same as an untyped ``{amount}``, or the
    slot can never be filled from live context on either wire."""

    def test_intent_slots_declared_on_intent4_wire(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "alarm.skill", "intent_name": "set_timer",
                  "lang": "en-US",
                  "samples": ["set a timer for {number:amount} minutes"]},
            context={"skill_id": "alarm.skill"}))
        self.assertEqual(p._intent_slots.get("alarm.skill:set_timer"), ["amount"])

    def test_intent_slots_declared_on_legacy_wire(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "alarm.skill:set_timer", "lang": "en-US",
                  "samples": ["set a timer for {number:amount} minutes"]},
            context={"skill_id": "alarm.skill"}))
        self.assertEqual(p._intent_slots.get("alarm.skill:set_timer"), ["amount"])

    def test_context_slot_candidates_on_intent4_wire(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "alarm.skill", "intent_name": "set_timer",
                  "lang": "en-US",
                  "samples": ["set a timer for {number:amount} minutes"]},
            context={"skill_id": "alarm.skill"}))
        slot_names = p._intent_slots.get("alarm.skill:set_timer")
        slots = context_slot_candidates({"amount": {"value": "5"}}, slot_names,
                                        owner_id="alarm.skill")
        self.assertEqual(slots.get("amount"), "5")

    def test_context_slot_candidates_on_legacy_wire(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "alarm.skill:set_timer", "lang": "en-US",
                  "samples": ["set a timer for {number:amount} minutes"]},
            context={"skill_id": "alarm.skill"}))
        slot_names = p._intent_slots.get("alarm.skill:set_timer")
        slots = context_slot_candidates({"amount": {"value": "5"}}, slot_names,
                                        owner_id="alarm.skill")
        self.assertEqual(slots.get("amount"), "5")


class TestSkillIdFromPayload(unittest.TestCase):
    """The registration acts on ``message.data["skill_id"]``, the payload.
    ``message.context["skill_id"]`` is provenance: it only fills in when
    the payload names no skill, and a difference between the two is a
    cross-skill registration, allowed and logged."""

    def test_register_template_differing_payload_acts_on_payload(self):
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(Message(
                SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                data={"skill_id": "target.skill", "intent_name": "play_music",
                      "lang": "en-US", "samples": ["play music"]},
                context={"skill_id": "admin.skill"}))
        self.assertIn("target.skill:play_music", p.intents)
        self.assertNotIn("admin.skill:play_music", p.intents)
        warn.assert_not_called()

    def test_register_template_missing_context_uses_payload(self):
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(Message(
                SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                data={"skill_id": "music.skill", "intent_name": "play_music",
                      "lang": "en-US", "samples": ["play music"]}))
        self.assertIn("music.skill:play_music", p.intents)
        warn.assert_not_called()

    def test_register_template_no_skill_id_anywhere_dropped(self):
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(Message(
                SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                data={"intent_name": "play_music", "lang": "en-US",
                      "samples": ["play music"]}))
        self.assertEqual(p.intents, set())
        warn.assert_called()
        self.assertIn("missing skill_id", warn.call_args_list[0].args[0])

    def test_register_template_absent_payload_is_not_the_senders(self):
        # §3.2: the context is provenance and is never substituted for the
        # target, so a payload with no skill_id is malformed (§6.3), not a
        # registration owned by whoever emitted it.
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(Message(
                SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                data={"intent_name": "play_music", "lang": "en-US",
                      "samples": ["play music"]},
                context={"skill_id": "some.sender"}))
        self.assertEqual(p.intents, set())
        self.assertNotIn("some.sender:play_music", p.intents)
        warn.assert_called()
        self.assertIn("missing skill_id", warn.call_args_list[0].args[0])

    def test_register_entity_absent_payload_is_not_the_senders(self):
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_entity(Message(
                SpecMessage.ENTITY_REGISTER.value,
                data={"entity_name": "color", "lang": "en-US",
                      "samples": ["blue"]},
                context={"skill_id": "some.sender"}))
        self.assertEqual(p.entities, {})
        warn.assert_called()

    def test_register_padatious_differing_payload_acts_on_payload(self):
        p = _make_prototype_pipeline()
        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "target.skill:greet.intent",
                  "skill_id": "target.skill", "samples": ["hi"]},
            context={"skill_id": "admin.skill"}))
        self.assertIn("target.skill:greet", p.intents)

    def test_register_padatious_missing_context_uses_payload(self):
        p = _make_prototype_pipeline()
        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"name": "music.skill:greet.intent", "skill_id": "music.skill",
                  "samples": ["hi"]}))
        self.assertIn("music.skill:greet", p.intents)

    def test_register_padatious_absent_payload_uses_context(self):
        # the legacy wire carries the sender only in the context
        p = _make_prototype_pipeline()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_register_padatious(Message(
                "padatious:register_intent",
                data={"name": "greet.intent", "samples": ["hi"]},
                context={"skill_id": "music.skill"}))
        self.assertIn("greet", p.intents)
        warn.assert_not_called()

    def test_deregister_skill_differing_payload_acts_on_payload(self):
        p = _make_prototype_pipeline()
        for sid in ("music.skill", "other.skill"):
            p._handle_intent4_register_template(Message(
                SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                data={"skill_id": sid, "intent_name": "play_music",
                      "lang": "en-US", "samples": ["play music"]},
                context={"skill_id": sid}))
        p._handle_intent4_deregister_skill(Message(
            SpecMessage.SKILL_DEREGISTER.value,
            data={"skill_id": "other.skill"},
            context={"skill_id": "admin.skill"}))
        self.assertIn("music.skill:play_music", p.intents)
        self.assertNotIn("other.skill:play_music", p.intents)

    def test_deregister_skill_absent_payload_spares_the_senders_intents(self):
        # §3.2: the sender's identity is provenance, so a deregister that
        # names no target removes nothing rather than the emitter's own.
        p = _make_prototype_pipeline()
        for sid in ("music.skill", "admin.skill"):
            p._handle_intent4_register_template(Message(
                SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                data={"skill_id": sid, "intent_name": "play_music",
                      "lang": "en-US", "samples": [f"play music for {sid}"]},
                context={"skill_id": sid}))
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_deregister_skill(Message(
                SpecMessage.SKILL_DEREGISTER.value, data={},
                context={"skill_id": "admin.skill"}))
        self.assertIn("admin.skill:play_music", p.intents)
        self.assertIn("music.skill:play_music", p.intents)
        warn.assert_called()

    def test_deregister_intent_absent_payload_spares_the_senders_intents(self):
        p = _make_prototype_pipeline()
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "admin.skill", "intent_name": "play_music",
                  "lang": "en-US", "samples": ["play music"]},
            context={"skill_id": "admin.skill"}))
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_deregister_intent(Message(
                SpecMessage.INTENT_DEREGISTER.value,
                data={"intent_name": "play_music"},
                context={"skill_id": "admin.skill"}))
        self.assertIn("admin.skill:play_music", p.intents)
        warn.assert_called()

    def test_deregister_entity_absent_payload_spares_the_senders_entities(self):
        p = _make_prototype_pipeline()
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "admin.skill", "entity_name": "color",
                  "lang": "en-US", "samples": ["blue"]},
            context={"skill_id": "admin.skill"}))
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_deregister_entity(Message(
                SpecMessage.ENTITY_DEREGISTER.value,
                data={"entity_name": "color"},
                context={"skill_id": "admin.skill"}))
        self.assertEqual(p.entities,
                         {"admin.skill": {"en-US": {"color": ["blue"]}}})
        warn.assert_called()

    def test_deregister_skill_no_skill_id_anywhere_dropped(self):
        p = _make_prototype_pipeline()
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music",
                  "lang": "en-US", "samples": ["play music"]},
            context={"skill_id": "music.skill"}))
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_deregister_skill(Message(
                SpecMessage.SKILL_DEREGISTER.value, data={}))
        self.assertIn("music.skill:play_music", p.intents)
        warn.assert_called()

    def test_disable_is_cross_skill_by_design(self):
        """§8.5 exemption: ovos.intent.disable's payload skill_id names the
        TARGET, not the sender; a source (context) that differs from the
        target must still suppress the target's intent."""
        p = _make_prototype_pipeline()
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music",
                  "lang": "en-US", "samples": ["play music"]},
            context={"skill_id": "music.skill"}))
        self.assertIn("music.skill:play_music", p.intents)
        p._handle_intent4_disable(Message(
            SpecMessage.INTENT_DISABLE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            context={"skill_id": "admin.skill"}))
        # no session on the message -> the default session's scope
        self.assertEqual(p._disabled, {"default": {"music.skill:play_music"}})

    def test_enable_is_cross_skill_by_design(self):
        p = _make_prototype_pipeline()
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music",
                  "lang": "en-US", "samples": ["play music"]},
            context={"skill_id": "music.skill"}))
        p._handle_intent4_disable(Message(
            SpecMessage.INTENT_DISABLE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            context={"skill_id": "music.skill"}))
        self.assertEqual(p._disabled, {"default": {"music.skill:play_music"}})
        p._handle_intent4_enable(Message(
            SpecMessage.INTENT_ENABLE.value,
            data={"skill_id": "music.skill", "intent_name": "play_music", "lang": "en-US"},
            context={"skill_id": "admin.skill"}))
        self.assertEqual(p._disabled, {})


if __name__ == "__main__":
    unittest.main()


class TestIntent4MalformedRegistration(unittest.TestCase):
    """OVOS-INTENT-4 §5.3 / §6.3: a reserved ``intent_name`` and a
    ``required_slots`` entry no sample declares are rejected, not indexed."""

    def _register(self, p, intent_name, samples, **extra):
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": intent_name,
                  "lang": "en-US", "samples": samples, **extra},
            context={"skill_id": "music.skill"},
        ))

    def test_reserved_intent_name_rejected(self):
        # iterate the spec's own registry rather than a copy of it, so a
        # name reserved upstream is covered here without a code change.
        # `response` and `fallback` are the two names ovos-spec-tools
        # 1.11.2a1 exists to add: assert them by name, or loosening the
        # floor back to a three-name release would leave this green while
        # enforcement silently narrowed.
        self.assertIn("response", RESERVED_INTENT_NAMES)
        self.assertIn("fallback", RESERVED_INTENT_NAMES)
        for mode in (_make_prototype_pipeline, _make_classifier_pipeline):
            p = mode()
            for name in sorted(RESERVED_INTENT_NAMES):
                self._register(p, name, ["stop the music"])
                self.assertNotIn(f"music.skill:{name}", p.intents, name)
            if p.prototype_store is not None:
                self.assertEqual(len(p.prototype_store), 0)

    def test_required_slot_not_declared_rejected(self):
        p = _make_prototype_pipeline()
        self._register(p, "play_song", ["play {song}"], required_slots=["artist"])
        self.assertNotIn("music.skill:play_song", p.intents)
        self.assertNotIn("music.skill:play_song", p.prototype_store.unique_labels)

    def test_required_slot_declared_accepted(self):
        p = _make_prototype_pipeline()
        self._register(p, "play_song", ["play {song} by {artist}"],
                       required_slots=["artist"])
        self.assertIn("music.skill:play_song", p.intents)

    def test_required_slot_declared_with_type_prefix_accepted(self):
        p = _make_prototype_pipeline()
        self._register(p, "set_volume", ["set volume to {number:level}"],
                       required_slots=["level"])
        self.assertIn("music.skill:set_volume", p.intents)

class TestIntent4PartialExpansionDiscarded(unittest.TestCase):
    """OVOS-INTENT-4 §6.3: a template that raises part-way through expansion
    contributes nothing.

    ``iter_expand`` is a generator. It yields before it validates, so
    ``'[maybe]'`` yields ``'maybe'`` and then raises. Collecting straight into
    the sample list keeps whatever arrived before the exception, and the
    registration is then built from text the WARN line says was skipped."""

    MALFORMED = ["(open the door", "[maybe]"]

    def setUp(self):
        # the prototype cache defaults to the real XDG data path, where a
        # centroid written by one run is reused by the next one without the
        # encoder. Point it somewhere private so these assertions describe
        # this registration and not a leftover.
        self._cache = tempfile.mkdtemp(prefix="m2v-proto-test-")
        self.addCleanup(shutil.rmtree, self._cache, True)

    def _pipeline(self):
        return _make_prototype_pipeline({"prototype_cache_dir": self._cache})

    def _spec_register(self, p, samples):
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "music.skill", "intent_name": "play_song",
                  "lang": "en-US", "samples": samples},
            context={"skill_id": "music.skill"},
        ))

    def _legacy_register(self, p, samples):
        p._handle_register_padatious(Message(
            "padatious:register_intent",
            data={"skill_id": "music.skill", "name": "play_song",
                  "lang": "en-US", "samples": samples},
            context={"skill_id": "music.skill"},
        ))

    def test_iter_expand_yields_before_it_raises(self):
        # the premise the rest of the class rests on, asserted rather than
        # assumed: a caller that collects lazily inherits the partial output.
        produced = []
        with self.assertRaises(Exception):
            for value in iter_expand("[maybe]"):
                produced.append(value)
        self.assertEqual(produced, ["maybe"])

    def test_spec_template_all_samples_malformed_not_indexed(self):
        p = self._pipeline()
        self._spec_register(p, self.MALFORMED)
        self.assertNotIn("music.skill:play_song", p.intents)
        self.assertNotIn("music.skill:play_song",
                         set(p.prototype_store.unique_labels))
        self.assertEqual(len(p.prototype_store), 0)

    def test_spec_template_partial_expansion_never_reaches_the_encoder(self):
        p = self._pipeline()
        p.model.encode.reset_mock()
        self._spec_register(p, self.MALFORMED)
        encoded = [text for call in p.model.encode.call_args_list
                   for text in call.args[0]]
        self.assertEqual(encoded, [])

    def test_legacy_template_all_samples_malformed_not_indexed(self):
        p = self._pipeline()
        self._legacy_register(p, self.MALFORMED)
        self.assertNotIn("music.skill:play_song", p.intents)
        self.assertEqual(len(p.prototype_store), 0)

    def _register_entity(self, p, samples):
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "music.skill", "entity_name": "engine",
                  "lang": "en-US", "samples": samples},
            context={"skill_id": "music.skill"},
        ))

    def test_entity_all_samples_malformed_not_stored(self):
        # §7.2: zero valid entries is malformed. Entity values feed slot
        # filling, so a kept partial spreads past the registration itself.
        p = self._pipeline()
        self._register_entity(p, ["[maybe]"])
        # reach through the language key: the entity store is keyed
        # skill_id -> lang -> name since INTENT-4 §8.1, so asserting against
        # the skill level alone would pass whatever the registration did.
        self.assertNotIn(
            "engine", p.entities.get("music.skill", {}).get("en-US", {}))

    def test_entity_partial_expansion_not_kept_beside_a_valid_entry(self):
        p = self._pipeline()
        self._register_entity(p, ["[maybe]", "spotify"])
        values = p.entities["music.skill"]["en-US"]["engine"]
        self.assertEqual(sorted(values), ["spotify"])

    def test_valid_sample_beside_a_malformed_one_survives(self):
        # the malformed template contributes nothing; the valid one still
        # registers, so the fix rejects the partial output and not the batch.
        p = self._pipeline()
        self._spec_register(p, ["[maybe]", "play some music"])
        self.assertIn("music.skill:play_song", p.intents)
        encoded = [text for call in p.model.encode.call_args_list
                   for text in call.args[0]]
        self.assertEqual(encoded, ["play some music"])


class TestIntent4EntityScope(unittest.TestCase):
    """OVOS-INTENT-4 §7 / §8.3: entities belong to the registering skill."""

    def _entity(self, p, skill_id, name="engine", samples=("spotify", "youtube")):
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": skill_id, "entity_name": name, "lang": "en-US",
                  "samples": list(samples)},
            context={"skill_id": skill_id}))

    def _template(self, p, skill_id, intent_name="play_on", sample="play on {engine}"):
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": skill_id, "intent_name": intent_name,
                  "lang": "en-US", "samples": [sample]},
            context={"skill_id": skill_id}))

    def test_entity_fills_only_its_own_skill(self):
        p = _make_prototype_pipeline()
        self._entity(p, "music.skill")
        self._template(p, "music.skill")
        self._template(p, "other.skill")
        self.assertEqual((p.prototype_store.labels == "music.skill:play_on").sum(), 2)
        # other.skill has no {engine}: the placeholder stays literal, one prototype
        self.assertEqual((p.prototype_store.labels == "other.skill:play_on").sum(), 1)

    def test_deregister_entity_is_skill_scoped(self):
        p = _make_prototype_pipeline()
        self._entity(p, "a.skill", name="color", samples=("red",))
        self._entity(p, "b.skill", name="color", samples=("blue",))
        p._handle_intent4_deregister_entity(Message(
            SpecMessage.ENTITY_DEREGISTER.value,
            data={"skill_id": "a.skill", "entity_name": "color", "lang": "en-US"},
            context={"skill_id": "a.skill"}))
        self.assertNotIn("color", p.entities.get("a.skill", {}).get("en-US", {}))
        self.assertEqual(p.entities["b.skill"]["en-US"]["color"], ["blue"])

    def test_skill_deregister_drops_its_entities_only(self):
        p = _make_prototype_pipeline()
        self._entity(p, "a.skill")
        self._entity(p, "b.skill")
        p._handle_intent4_deregister_skill(Message(
            SpecMessage.SKILL_DEREGISTER.value, data={"skill_id": "a.skill"},
            context={"skill_id": "a.skill"}))
        self.assertNotIn("a.skill", p.entities)
        self.assertIn("engine", p.entities["b.skill"]["en-US"])


class TestTemplateRegistrationWithoutLang(unittest.TestCase):
    """A template registration that names no ``lang`` must not embed the
    literal ``{slot}`` as a prototype.

    The entity topic already refuses a missing ``lang`` and WARNs (§7.1
    required, §7.2 silent about it). The two template topics did neither:
    they indexed the registration and called ``_expand_entities`` with
    ``lang=None``, which answers ``{}``, so ``"I like {color}"`` was embedded
    whole. That is the outcome
    ``TestPadatiousLegacyEntityExpansion`` exists to prevent, and nothing
    told the skill author. §6.3 is silent about a missing ``lang`` exactly as
    §7.2 is, so the same ruling covers both topics.
    """

    def _pipeline_with_entity(self):
        p = _make_prototype_pipeline({"prototype_cache": False})
        p._handle_intent4_register_entity(Message(
            SpecMessage.ENTITY_REGISTER.value,
            data={"skill_id": "paint.skill", "entity_name": "color",
                  "lang": "en-US", "samples": ["red", "blue"]},
            context={"skill_id": "paint.skill"}))
        self.assertIn("color", p.entities["paint.skill"]["en-US"])
        encoded = []
        p.model.encode.side_effect = lambda sents, **kw: (
            encoded.extend(sents),
            np.eye(len(sents), 4, dtype=np.float32))[1]
        return p, encoded

    def test_intent4_template_without_lang_is_skipped_and_warns(self):
        p, encoded = self._pipeline_with_entity()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_intent4_register_template(Message(
                SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                data={"skill_id": "paint.skill", "intent_name": "paint_it",
                      "samples": ["I like {color}"]},
                context={"skill_id": "paint.skill"}))
        self.assertNotIn("I like {color}", encoded)
        self.assertNotIn("paint.skill:paint_it", p.intents)
        warn.assert_called()
        self.assertTrue(
            any("lang" in str(c) for c in warn.call_args_list),
            f"no WARN naming lang: {warn.call_args_list}")

    def test_legacy_template_without_lang_is_skipped_and_warns(self):
        p, encoded = self._pipeline_with_entity()
        with patch("ovos_m2v_pipeline.LOG.warning") as warn:
            p._handle_register_padatious(Message(
                "padatious:register_intent",
                data={"name": "paint.skill:paint_it",
                      "samples": ["I like {color}"]},
                context={"skill_id": "paint.skill"}))
        self.assertNotIn("I like {color}", encoded)
        self.assertNotIn("paint.skill:paint_it", p.intents)
        warn.assert_called()
        self.assertTrue(
            any("lang" in str(c) for c in warn.call_args_list),
            f"no WARN naming lang: {warn.call_args_list}")

    def test_a_template_naming_lang_still_fills_its_slots(self):
        """The positive control: the refusal is about the missing field, not
        about slot filling, which must be untouched."""
        p, encoded = self._pipeline_with_entity()
        p._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": "paint.skill", "intent_name": "paint_it",
                  "lang": "en-US", "samples": ["I like {color}"]},
            context={"skill_id": "paint.skill"}))
        self.assertIn("paint.skill:paint_it", p.intents)
        self.assertEqual(sorted(encoded), ["i like blue", "i like red"])
