"""Shared ``{slot}`` template expansion (OVOS-INTENT-4 §7).

Pulled out of ``Model2VecIntentPipeline._expand_entities`` so the training
corpus builder (``train/build_dataset.py``) fills slots exactly the way the
runtime prototype pipeline does, from the same function, instead of carrying
a second implementation that can silently drift from it.
"""
import itertools
import re
import unicodedata
from typing import Dict, Iterable, List

from ovos_spec_tools.expansion import iter_expand
from ovos_utils.log import LOG

#: Regex matching ``{slot}`` placeholders in OVOS-INTENT-1 template samples.
SLOT_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

#: Upper bound on entity-filled samples generated per template. The
#: cartesian product over registered entity values is unbounded input
#: (auto-registered .entity files can carry thousands of values each);
#: everything past this bound is a deterministic evenly-strided sample of
#: the combination space.
MAX_ENTITY_EXPANSIONS = 2000

#: Characters that give a template line OVOS-INTENT-1 syntax.
_TEMPLATE_SYNTAX = frozenset("()[]{}|")


def is_literal_line(line: str) -> bool:
    """True for a non-empty, non-comment template line without template
    syntax. Its only expansion is its stripped text."""
    text = line.strip()
    return bool(text) and not text.startswith("#") and _TEMPLATE_SYNTAX.isdisjoint(text)

def evenly(items: list, cap: int) -> list:
    """*items* reduced to at most *cap* entries, spread evenly."""
    if len(items) <= cap:
        return items
    if cap <= 0:
        return []
    step = (len(items) - 1) / max(cap - 1, 1)
    return [items[round(j * step)] for j in range(cap)]


def expand_templates(samples: Iterable[str], ctx: str = "") -> List[str]:
    """The bracket expansions of *samples*, at most ``MAX_ENTITY_EXPANSIONS``
    of each template, with every ``{slot}`` left in place.

    A template that is not parsable as OVOS-INTENT-1 grammar is logged with
    *ctx* and skipped whole (OVOS-INTENT-4 §6.3).
    """
    out: List[str] = []
    for sample in samples:
        try:
            # iter_expand yields before it validates, so a template's
            # expansions count only once they are all produced
            produced = list(itertools.islice(iter_expand(sample),
                                             MAX_ENTITY_EXPANSIONS))
        except Exception as exc:
            LOG.warning(f"skipping malformed template {sample!r}: {exc} {ctx}")
        else:
            out.extend(produced)
    return out


#: ``(template, total_combinations)`` pairs recorded by :func:`expand_entities`
#: with ``record_oversample=True`` since the last :func:`reset_oversample_stats`
#: call. A bulk caller that fills thousands of templates from large entity sets
#: (the corpus builder) hits the per-call bound on most of them; that caller
#: opts in and reads this list to log one summary instead of one WARNING per
#: call. A default call records nothing, so a long-lived runtime holds no list.
_oversampled: List[tuple] = []


def oversample_stats() -> List[tuple]:
    """Return the oversampling events recorded since the last
    :func:`reset_oversample_stats` call."""
    return list(_oversampled)


def reset_oversample_stats() -> None:
    """Clear the recorded oversampling events, e.g. before a fresh corpus
    build."""
    _oversampled.clear()


def expand_entities(samples: Iterable[str],
                    entities: Dict[str, List[str]],
                    record_oversample: bool = False) -> List[str]:
    """Fill ``{slot}`` placeholders in template *samples* with registered
    entity values (OVOS-INTENT-4 §7). Samples without placeholders, or whose
    entity is unregistered, are passed through with the placeholder left
    literal (entities are an optional hint, §7).
    """
    samples = list(samples)
    if not entities:
        return samples
    out: List[str] = []
    for tmpl in samples:
        slots = SLOT_RE.findall(tmpl)
        if not slots:
            out.append(tmpl)
            continue
        slot_values: List[List[str]] = []
        for slot in slots:
            vals = entities.get(slot.lower())
            slot_values.append(vals if vals else ["{" + slot + "}"])
        # the cartesian product over large value sets explodes: two
        # ~2000-value entities in one template is ~4M strings, all
        # materialized and embedded on every registration — enough to
        # swap out and OOM-kill a capped service. Engines own bounding
        # unbounded entity data: take a deterministic, evenly-strided
        # sample of the combination space instead.
        sizes = [len(v) for v in slot_values]
        total = 1
        for n in sizes:
            total *= n
        if total > MAX_ENTITY_EXPANSIONS:
            msg = (f"template {tmpl!r} expands to {total} combinations; "
                   f"sampling {MAX_ENTITY_EXPANSIONS} evenly")
            if record_oversample:
                # Routine at bulk-fill scale (a corpus builder calling this
                # once per template row against large `.entity` files) --
                # WARNING here would drown itself; the caller summarizes
                # from `oversample_stats()` instead.
                LOG.debug(msg)
                _oversampled.append((tmpl, total))
            else:
                # A live registration: the truncation is news, and nothing
                # reads `oversample_stats()` here, so log it and keep no state.
                LOG.warning(msg)
            step = (total - 1) / (MAX_ENTITY_EXPANSIONS - 1)
            indices = {round(i * step) for i in range(MAX_ENTITY_EXPANSIONS)}
            combos = []
            for idx in sorted(indices):
                combo = []
                rem = idx
                for n in reversed(sizes):
                    combo.append(rem % n)
                    rem //= n
                combos.append(tuple(slot_values[d][c] for d, c in
                                    enumerate(reversed(combo))))
        else:
            combos = itertools.product(*slot_values)
        for combo in combos:
            filled = tmpl
            for slot, val in zip(slots, combo):
                filled = filled.replace("{" + slot + "}", val, 1)
            out.append(filled.strip())
    return out


def word_sequence(text: str) -> str:
    """*text* as lowercase word tokens joined by single spaces.

    Every Unicode punctuation or symbol character, the apostrophe and the
    hyphen included, ends a word: ``don't`` gives ``don t`` and
    ``music-video`` gives ``music video``. OVOS-INTENT-1 §2 places this
    normalization upstream; applying it here keeps raw ASR text comparable.

    A blacklist phrase and an utterance both pass through here, so a phrase
    occurs in an utterance exactly when ``f" {phrase} "`` is a substring of
    ``f" {utterance} "``: a contiguous run of whole tokens (OVOS-INTENT-2 §4.3).
    """
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c
                   for c in text.lower())
    return " ".join(text.split())


def drop_free_slots(samples: Iterable[str]) -> List[str]:
    """The prototype text of each sample from :func:`expand_entities`.

    A slot with no entity values is free text (OVOS-INTENT-4 §7), so the
    placeholder ``expand_entities`` leaves in place is not a word anybody
    says. It is removed: ``"say {sentence}"`` is embedded as ``"say"``. A
    sample that holds nothing but free slots leaves no words to embed and
    is left out.

    The text is put in :func:`word_sequence` form, the form the query is
    scored in, so a template line written with capitals or punctuation
    embeds the same as the utterance that says it.

    The corpus builder keeps calling ``expand_entities`` alone, because it
    drops a row by the placeholder that is still in it.
    """
    out: List[str] = []
    for sample in samples:
        text = word_sequence(SLOT_RE.sub(" ", sample))
        if text:
            out.append(text)
    return out


def literal_keep(samples: Iterable[str]) -> List[str]:
    """The prototype text of each literal line in *samples*, as
    :func:`drop_free_slots` stores it."""
    return drop_free_slots(s for s in samples if is_literal_line(s))


def cap_keep(samples: Iterable[str], expanded: Iterable[str]) -> List[str]:
    """The sentences the store keeps when a registration exceeds
    ``MAX_ENTITY_EXPANSIONS``.

    These are the literal lines of *samples*, then the entries of *expanded*
    (see :func:`expand_templates`) that hold no slot. The second group gets
    the rows the literal lines leave, at most half of the cap, so
    entity-filled sentences keep a share.
    """
    literals = dict.fromkeys(literal_keep(samples))
    slot_free = dict.fromkeys(drop_free_slots(
        s for s in expanded if not SLOT_RE.search(s)))
    others = [s for s in slot_free if s not in literals]
    room = min(MAX_ENTITY_EXPANSIONS // 2, MAX_ENTITY_EXPANSIONS - len(literals))
    return list(literals) + evenly(others, room)
