"""A literal template line (no OVOS-INTENT-1 syntax) expands to itself and is
stored once, even when the same registration expands past
MAX_ENTITY_EXPANSIONS and the rest of its samples are sampled down."""
import os
import tempfile
import unittest

import numpy as np
from ovos_bus_client.message import Message

from ovos_m2v_pipeline import MAX_ENTITY_EXPANSIONS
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


# 2 + 248 + 1 + 1751 + 2 = 2004 samples. An even stride over 2004 samples into
# 2000 slots drops index 250, which is the middle literal.
SAMPLES = (LITERALS_START + [alternatives("a", 248)] + LITERALS_MIDDLE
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
        self.assertLessEqual(len(sents), MAX_ENTITY_EXPANSIONS + len(LITERALS))


class TestPadatiousSamples(_LiteralKeptBase):
    def test_literal_lines_survive_sampling(self):
        self.p._handle_register_padatious(legacy_samples_message(SAMPLES))
        self.assert_literals_stored(self.stored())


class TestIntent4Template(_LiteralKeptBase):
    def test_literal_lines_after_the_cap_survive(self):
        self.p._handle_intent4_register_template(template_message(SAMPLES))
        self.assert_literals_stored(self.stored())


class TestIntentFile(_LiteralKeptBase):
    def test_literal_lines_survive_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"{INTENT}.intent")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(SAMPLES) + "\n")
            self.p._handle_register_padatious(legacy_file_message(path))
        self.assert_literals_stored(self.stored())
