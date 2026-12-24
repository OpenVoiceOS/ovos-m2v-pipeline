from typing import List
from itertools import islice
from ovos_spec_tools.expansion import iter_expand
from ovos_utils.log import LOG
from ovos_m2v_pipeline.slots import MAX_ENTITY_EXPANSIONS

def _parse_intent_file(path: str, ctx: str = "") -> List[str]:
    """Return expanded, non-empty, non-comment lines from a Padatious ``.intent`` file.

    Template syntax (``(a|b)``, ``[optional]``) is expanded via
    ``ovos_spec_tools.expansion.expand`` so that every concrete
    utterance variant is represented as a separate prototype.

    A line that is not parsable as OVOS-INTENT-1 grammar is logged and
    skipped so that a single bad template never discards the rest of the
    file (OVOS-INTENT-4 §6.3); *ctx* carries the §5.3 identifier fields
    for those warnings.
    """
    try:
        sentences: List[str] = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.lstrip().startswith("#"):
                    try:
                        # lazy + bounded: a combinatorial template must
                        # not materialize its full product just to be
                        # sampled down at store ingest. iter_expand yields
                        # before it validates, so collect into a local list
                        # and keep it only once the template expands whole.
                        produced = list(islice(iter_expand(line),
                                               MAX_ENTITY_EXPANSIONS))
                    except Exception as exc:
                        LOG.warning(f"skipping malformed template {line!r}: "
                                    f"{exc} {ctx}")
                    else:
                        sentences.extend(produced)
        return sentences
    except OSError as exc:
        LOG.warning(f"Could not read intent file '{path}': {exc}")
        return []


def _raw_intent_lines(path: str) -> List[str]:
    """Return the raw, pre-expansion non-comment lines of a Padatious
    ``.intent`` file, for prototype-cache key hashing (see
    ``ovos_m2v_pipeline.cache.compute_cache_key``).

    Unlike ``_parse_intent_file`` this never expands OVOS-INTENT-1 template
    syntax: the cache key is over the raw templates, not their expansion. A
    read failure yields an empty list -- callers treat that as "skip caching
    for this registration", never as a reason to reject it.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            return [line.strip() for line in fh
                    if line.strip() and not line.strip().startswith("#")]
    except OSError:
        return []
