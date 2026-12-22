"""Time ``_match`` over 1000 utterances with 200 labels that carry a blacklist,
required keywords, a context gate and typed slots.

Run from the repository root: ``python -m tests.bench.bench_match_records``.
Prints the median of 5 runs, in milliseconds.
"""
import statistics
import time
from unittest.mock import MagicMock, patch

from ovos_bus_client.message import Message
from ovos_spec_tools import SpecMessage

from tests.test_match_snapshot import INTENTS, QUERIES, _Model, encode
from tests.test_pipeline import _make_prototype_pipeline

LABELS = 200
UTTERANCES = 1000
RUNS = 5


def build():
    pipeline = _make_prototype_pipeline({"prototype_cache": False})
    pipeline.model.encode.side_effect = lambda sents, **kw: encode(sents)
    samples = [s for intents in INTENTS["en-US"].values() for s in intents]
    for i in range(LABELS):
        pipeline._handle_intent4_register_template(Message(
            SpecMessage.INTENT_REGISTER_TEMPLATE.value,
            data={"skill_id": f"skill{i % 20}.test", "intent_name": f"intent{i}",
                  "lang": "en-US",
                  "samples": [f"{s} {{number:n}}" for s in samples[i % 10:i % 10 + 3]],
                  "blacklist": [f"never{i}", "banana smoothie"],
                  "required_keywords": [samples[i % 10].split()[0]],
                  "requires_context": ["room"] if i % 3 == 0 else []},
            context={"skill_id": f"skill{i % 20}.test"}))
    return pipeline


def main():
    pipeline = build()
    queries = (QUERIES["en-US"] * UTTERANCES)[:UTTERANCES]
    session = MagicMock(intent_context={}, blacklisted_intents=[], blacklisted_skills=[])
    timings = []
    with patch("ovos_m2v_pipeline.matching.SessionManager.get", return_value=session):
        for _ in range(RUNS):
            start = time.perf_counter()
            for query in queries:
                list(pipeline._match(query, None, "en-US"))
            timings.append((time.perf_counter() - start) * 1000)
    print(f"{UTTERANCES} utterances, {LABELS} labels: median {statistics.median(timings):.1f} ms "
          f"(runs: {', '.join(f'{t:.0f}' for t in timings)})")


if __name__ == "__main__":
    main()
