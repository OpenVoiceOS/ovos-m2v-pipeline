from typing import List
from ovos_utils.log import LOG
from ovos_m2v_pipeline.slots import expand_templates

def _parse_intent_file(path: str, ctx: str = "") -> List[str]:
    """Return expanded, non-empty, non-comment lines from a Padatious
    ``.intent`` file; see ``expand_templates`` for the bound and for a line
    that does not parse."""
    try:
        with open(path, encoding="utf-8") as fh:
            lines = [line.strip() for line in fh]
    except OSError as exc:
        LOG.warning(f"Could not read intent file '{path}': {exc}")
        return []
    return expand_templates((l for l in lines if l and not l.startswith("#")), ctx)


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
