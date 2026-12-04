"""A literal template line (no OVOS-INTENT-1 syntax) expands to itself. Its
normalised text is stored once. Above MAX_ENTITY_EXPANSIONS the store samples
the other lines but keeps the literal lines."""
import os
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np
from ovos_bus_client.message import Message

from ovos_m2v_pipeline import MAX_ENTITY_EXPANSIONS, PrototypeIntentStore
from tests.test_intent4 import _make_prototype_pipeline

SKILL = "clock.skill"
INTENT = "what_time_is_it"
LABEL = f"{SKILL}:{INTENT}"
LITERALS_START = ["hello there", "good morning"]
LITERALS_MIDDLE = ["what time is it"]
LITERALS_END = ["tell me the time", "time please"]
LITERALS = LITERALS_START + LITERALS_MIDDLE + LITERALS_END


def alternatives(prefix, count):
    return "(" + "|".join(f"{prefix}{i}" for i in range(count)) + ")"


# 2004 entries. An even stride over them drops index 250: the middle literal.
SAMPLES = (LITERALS_START + [alternatives("a", 248)] + LITERALS_MIDDLE
           + [alternatives("b", 1751)] + LITERALS_END)

# The intent4 loop stops at the cap, so the end literals are appended after
# it. 2002 entries. An even stride over them drops index 500: the middle literal.
INTENT4_SAMPLES = (LITERALS_START + [alternatives("a", 498)] + LITERALS_MIDDLE
                   + [alternatives("b", 1751)] + LITERALS_END)


def legacy_samples_message(samples):
    return Message("padatious:register_intent",
                   {"name": f"{LABEL}.intent", "samples": list(samples), "lang": "en-US"},
                   {"skill_id": SKILL})


def legacy_file_message(path):
    return Message("padatious:register_intent",
                   {"name": f"{LABEL}.intent", "file_name": path, "lang": "en-US"},
                   {"skill_id": SKILL})


def template_message(samples):
    return Message("ovos.intent.register.template",
                   {"skill_id": SKILL, "intent_name": INTENT, "lang": "en-US",
                    "samples": list(samples)},
                   {"skill_id": SKILL})


class _LiteralKeptBase(unittest.TestCase):
    def setUp(self):
        self.p = _make_prototype_pipeline({"prototype_cache": False})
        self.p.model.encode.side_effect = (
            lambda sents, **kw: np.ones((len(sents), 4), dtype=np.float32))

    def stored(self):
        """Sentences the store embedded for the registered label."""
        self.p.model.encode.assert_called()
        return list(self.p.model.encode.call_args[0][0])

    def assert_literals_stored(self, sents):
        for line in LITERALS:
            self.assertEqual(sents.count(line), 1, f"{line!r} stored {sents.count(line)} times")
        self.assertLessEqual(len(sents), MAX_ENTITY_EXPANSIONS)


class TestPadatiousSamples(_LiteralKeptBase):
    def test_literal_lines_survive_sampling(self):
        self.p._handle_register_padatious(legacy_samples_message(SAMPLES))
        self.assert_literals_stored(self.stored())


class TestIntent4Template(_LiteralKeptBase):
    def test_literal_lines_after_the_cap_survive(self):
        self.p._handle_intent4_register_template(template_message(INTENT4_SAMPLES))
        self.assert_literals_stored(self.stored())


class TestIntentFile(_LiteralKeptBase):
    def test_literal_lines_survive_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"{INTENT}.intent")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(SAMPLES) + "\n")
            self.p._handle_register_padatious(legacy_file_message(path))
        self.assert_literals_stored(self.stored())


class TestLiteralOnlyBound(_LiteralKeptBase):
    def test_2500_literal_lines_store_at_most_the_cap_padatious(self):
        lines = [f"say line {i} now" for i in range(2500)]
        self.p._handle_register_padatious(legacy_samples_message(lines))
        self.assertEqual(len(self.stored()), MAX_ENTITY_EXPANSIONS)

    def test_2500_literal_lines_store_at_most_the_cap_template(self):
        lines = [f"say line {i} now" for i in range(2500)]
        self.p._handle_intent4_register_template(template_message(lines))
        self.assertEqual(len(self.stored()), MAX_ENTITY_EXPANSIONS)


class TestPunctuatedLiteral(_LiteralKeptBase):
    def test_padatious_literal_with_punctuation_is_stored_once_normalised(self):
        self.p._handle_register_padatious(
            legacy_samples_message(["What time is it?", "turn on the lights"]))
        sents = self.stored()
        self.assertEqual(sents.count("what time is it"), 1)
        self.assertNotIn("What time is it?", sents)

    def test_template_literal_with_punctuation_is_stored_once_normalised(self):
        self.p._handle_intent4_register_template(
            template_message(["What time is it?", "turn on the lights"]))
        sents = self.stored()
        self.assertEqual(sents.count("what time is it"), 1)
        self.assertNotIn("What time is it?", sents)


class TestUnderCapKeepIsInert(unittest.TestCase):
    def test_same_rows_with_and_without_keep(self):
        sentences = ["hello there", "what time is it", "turn on the lights", "hello there"]
        results = []
        for keep in (None, ["hello there", "what time is it"]):
            model = MagicMock()
            model.encode.side_effect = lambda sents, **kw: np.eye(len(sents), 4, dtype=np.float32)
            n = PrototypeIntentStore().add(model, LABEL, sentences, keep=keep)
            results.append((n, list(model.encode.call_args[0][0])))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0][1], sentences)


class TestPrebuiltBuildFromSkillDir(unittest.TestCase):
    def test_literal_lines_survive_sampling(self):
        from pathlib import Path
        from unittest.mock import patch
        from ovos_m2v_pipeline.cli import _build_from_skill_dir
        encoded = []
        model = MagicMock()
        model.encode.side_effect = lambda sents, **kw: (
            encoded.extend(sents), np.ones((len(sents), 4), dtype=np.float32))[1]
        with tempfile.TemporaryDirectory() as skill_dir:
            locale = Path(skill_dir, "locale", "en-US")
            locale.mkdir(parents=True)
            (locale / f"{INTENT}.intent").write_text("\n".join(SAMPLES) + "\n")
            with patch("model2vec.StaticModel.from_pretrained", return_value=model):
                _build_from_skill_dir(Path(skill_dir), SKILL, "some/model", None,
                                      None, "max_over_all")
        for line in LITERALS:
            self.assertEqual(encoded.count(line), 1, f"{line!r} stored {encoded.count(line)} times")
        self.assertLessEqual(len(encoded), MAX_ENTITY_EXPANSIONS)
