import numpy as np
from typing import Any, List, Optional, Dict, Iterable, Tuple
from ovos_bus_client.message import Message
from ovos_bus_client.session import DEFAULT_SESSION_ID, SessionManager
from ovos_plugin_manager.templates.pipeline import IntentHandlerMatch
from ovos_spec_tools import split_unspaced
from ovos_spec_tools.context import gate_satisfied, context_slot_candidates
from ovos_spec_tools.language import closest_lang
from ovos_utils.log import LOG
from ovos_m2v_pipeline.renames import RENAMED_LABELS
from ovos_m2v_pipeline.slots import word_sequence as _word_sequence

# Labels that bypass the registered-intent check and are always matched
_SPECIAL_LABELS = {"ocp:play", "common_query:common_query", "stop:stop"}

#: Default ``conf_high`` / ``conf_medium`` / ``conf_low`` per mode. The two
#: modes score on different scales: classifier mode returns a softmax
#: probability, prototype mode a raw cosine similarity between L2-normalised
#: sentence embeddings. On the cosine scale almost every utterance sits
#: above 0.15 against *some* stored prototype, so the classifier's thresholds
#: make the prototype stage claim utterances it holds no prototype for.
#: The prototype tiers belong to the cosine scale of the default model,
#: ``OpenVoiceOS/ovos-m2v-intents-multilingual`` (int8, d7d35650f2); another
#: model or revision needs its own ``conf_*`` keys. An explicit key overrides
#: these in either mode.
DEFAULT_CONF: Dict[str, Dict[str, float]] = {
    "classifier": {"conf_high": 0.7, "conf_medium": 0.5, "conf_low": 0.15},
    "prototype": {"conf_high": 0.85, "conf_medium": 0.7, "conf_low": 0.56},
}

# Map each special label to a substring that must appear in `session.pipeline`
# entries for the label to be considered. Without the matching downstream
# pipeline in the session there is no service to route the intent to.
_SPECIAL_LABEL_PIPELINES = {
    "ocp:play": "ovos-ocp-pipeline-plugin",
    "common_query:common_query": "ovos-common-query-pipeline-plugin",
    "stop:stop": "ovos-stop-pipeline-plugin",
}


class MatchingMixin:
    """Special-label gating, exclusions and the confidence tiers."""

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------

    def _apply_special_label_map(self, label: str) -> Tuple[str, str]:
        """Return ``(skill_id, canonical_label)`` after applying ``self.label_map``.

        ``self.label_map`` entries are either the built-in ``(skill_id,
        canonical_label)`` tuples, or a ``skill_id:intent`` string (from a
        model manifest or user config). A string target that does not
        contain a colon does not name a `skill_id:intent` topic; it is used
        as-is (with a warning) rather than inventing one.
        """
        target = self.label_map.get(label)
        if target is None:
            return label.split(":")[0], label
        if isinstance(target, (list, tuple)) and len(target) == 2:
            skill_id, canonical_label = target
            return skill_id, canonical_label
        if isinstance(target, str):
            if ":" not in target:
                if label not in self._label_map_warned:
                    self._label_map_warned.add(label)
                    LOG.warning(f"Model2Vec: label_map target '{target}' for "
                                f"'{label}' is not in 'skill_id:intent' form; "
                                f"using as-is")
                return target, target
            return target.split(":")[0], target
        if label not in self._label_map_warned:
            self._label_map_warned.add(label)
            LOG.warning(f"Model2Vec: unsupported label_map target for "
                        f"'{label}': {target!r}; using as-is")
        return label.split(":")[0], label

    def _exclusion_plan(self, lang: Optional[str]) -> Tuple[list, list]:
        """``(blacklist, required)`` items for *lang*: ``(label, padded
        phrases)`` for each label with a phrase that applies.

        A label's phrases come from the registration language closest to
        *lang*, chosen as the prototype store chooses a label's partition,
        plus any registration that named no language. With no *lang*, the
        phrases of every language apply. Cached per *lang* until a write to
        `_labels` replaces the cache.
        """
        plans = self._exclusion_plans
        plan = plans.get(lang)
        if plan is None:
            blacklist, required = [], []
            # bus handlers register on other threads while this runs: read copies
            for label, record in list(self._labels.items()):
                for items, padded in ((blacklist, record.blacklist_padded),
                                      (required, record.required_padded)):
                    by_lang = dict(padded)
                    phrases = list(by_lang.get(None, ()))
                    tagged = sorted(t for t in by_lang if t is not None)
                    if lang is None:
                        phrases += [p for t in tagged for p in by_lang[t]]
                    elif tagged:
                        closest = closest_lang(lang, tagged)
                        if closest is not None:
                            phrases += by_lang[closest]
                    if phrases:
                        items.append((label, phrases))
            plan = plans[lang] = (blacklist, required)
        return plan

    def _exclusion_sets(self, utterance: str, lang: Optional[str] = None) -> Tuple[list, list]:
        """``(excluded, unanchored)`` labels for *utterance*.

        OVOS-INTENT-2 §4.3: *excluded* labels have a blacklist phrase whose
        words occur in the utterance as a contiguous sequence of whole words,
        compared in ``_word_sequence`` form with each character of an
        unspaced script (Han, kana, Thai and the others ``split_unspaced``
        names) as a word of its own. OVOS-INTENT-2 §4.5: *unanchored* labels
        have required keywords, none of which occurs by the same rule.
        """
        words = f" {split_unspaced(_word_sequence(utterance))} "
        blacklist, required = self._exclusion_plan(lang)
        excluded = [label for label, phrases in blacklist
                    if any(p in words for p in phrases)]
        unanchored = [label for label, phrases in required
                      if not any(p in words for p in phrases)]
        return excluded, unanchored

    def _excluded_labels(self, utterance: str, lang: Optional[str] = None) -> List[str]:
        return self._exclusion_sets(utterance, lang)[0]

    def _session_disabled(self, message: Optional[Message]) -> frozenset:
        """Labels disabled (§8.5) for the caller's session.

        A disable that arrived under the default session is device-wide.
        The default session holds the registrations every other session
        inherits (§11.2), so suppressing a label there suppresses it for
        a satellite running on its own session id too. A disable under a
        named session stays inside that session.
        """
        if not self._disabled:
            return frozenset()
        inherited = frozenset(self._disabled.get(DEFAULT_SESSION_ID, ()))
        try:
            session_id = SessionManager.get(message).session_id
        except Exception:
            return inherited
        return inherited | frozenset(self._disabled.get(session_id, ()))

    def _session_blacklists(self, message: Optional[Message]) -> Tuple[frozenset, frozenset]:
        """``(blacklisted_intents, blacklisted_skills)`` for the caller's session.

        Mirrors adapt/padatious: candidates whose intent label or skill_id is
        blacklisted in the session are dropped at match time.
        """
        if message is None:
            return frozenset(), frozenset()
        try:
            sess = SessionManager.get(message)
        except Exception:
            return frozenset(), frozenset()
        return (frozenset(sess.blacklisted_intents or []),
                frozenset(sess.blacklisted_skills or []))

    def _match(self, utterance: str,
               message: Optional[Message] = None,
               lang: Optional[str] = None) -> Iterable[Tuple[str, str, float, Dict[str, Any]]]:
        """Yield ``(skill_id, label, score, slots)`` tuples sorted by score
        descending, where ``slots`` carries the OVOS-CONTEXT-1 §7
        context-supplied slot values for the label (empty when none apply).

        Candidates suppressed by a §6.1 template ``blacklist`` phrase, those
        none of whose §6.1 ``required_keywords`` occurs, or those dropped by the
        session's ``blacklisted_intents`` / ``blacklisted_skills``, are dropped.

        Args:
            utterance: The utterance to match.
            message: The incoming bus message (used to read session.pipeline for
                     special-label gating, plus the session blacklists).
            lang: The utterance's BCP-47 tag. In prototype mode, restricts
                  candidates to the language partition of the store closest
                  to it (see ``PrototypeIntentStore.scores``); unused in
                  classifier mode, where the model is trained language-agnostic.
        """
        if not self._ensure_model():
            # cold start still warming up in the background (see
            # `_ensure_model`) -- no match for THIS utterance, matching
            # resumes automatically once the deferred load completes.
            return
        matcher = self._matcher
        candidates = matcher.candidates(matcher.query_form(utterance), message, lang)
        # OVOS-CONTEXT-1 §6/§6.1 context gate + OVOS-INTENT-4 §6.1 blacklist +
        # session blacklists — applied together so a candidate must survive all
        # three to be yielded. Surviving candidates additionally receive their
        # OVOS-CONTEXT-1 §7 context-supplied slots.
        #
        # The OVOS-INTENT-4 per-slot entity `.blacklist` remains a no-op for
        # m2v: this is a semantic *label* classifier and never extracts a slot
        # value from the utterance, so there is no utterance-supplied value to
        # exclude. Registered entities feed `_expand_entities` at registration
        # time to widen a label's prototypes; they are not extracted at match.
        #
        # §7 does apply: an m2v template may DECLARE a `{slot}`. Because the
        # utterance never fills that slot, live intent context is the only
        # source — so any declared slot with a live non-null context entry fills
        # directly (there is no utterance-produced value to override, §7). The
        # fill is independent of `requires_context`: the gate flags gate the
        # match, they do not scope the fill.
        intent_context = (SessionManager.get(message).intent_context or {}) \
            if any(r.gate or r.slots for r in list(self._labels.values())) else {}
        excluded, unanchored = self._exclusion_sets(utterance, lang)
        blacklisted_intents, blacklisted_skills = self._session_blacklists(message)
        disabled = self._session_disabled(message)
        for skill_id, label, score in candidates:
            if label in disabled:
                LOG.debug(f"discarding match: {label} - disabled in session (§8.5)")
                continue
            # `ignore_intents` (deny-list) applied post-mapping against the
            # canonical label so it works uniformly across classifier and
            # prototype mode, and covers special (OCP/stop/query) labels once
            # mapped. `valid_labels` is checked earlier, against the raw model
            # label, in the matcher's `candidates` (see there for
            # why).
            if label in self.ignore_labels:
                LOG.debug(f"discarding match: {label} - in ignore_intents")
                continue
            record = self._labels.get(label)
            gate = record.gate if record else None
            if gate is not None:
                requires, excludes = gate
                if not gate_satisfied(intent_context, requires, excludes, owner_id=skill_id):
                    LOG.debug(f"discarding '{label}': CONTEXT-1 gate not satisfied")
                    continue
            if label in excluded:
                LOG.debug(f"discarding match: {label} - utterance hits its "
                          f"OVOS-INTENT-2 §4.3 blacklist")
                continue
            if label in unanchored:
                LOG.debug(f"discarding match: {label} - no keyword of its "
                          f"OVOS-INTENT-2 §4.5 .required occurs")
                continue
            if label in blacklisted_intents or skill_id in blacklisted_skills:
                LOG.debug(f"discarding match: {label} - blacklisted in session")
                continue
            slots: Dict[str, Any] = {}
            if record and record.slots:
                slots = context_slot_candidates(intent_context, record.slots,
                                                owner_id=skill_id)
            # OVOS-INTENT-1 §5.6: the map fills what context left empty
            slots = self._fill_typed_slots(label, utterance, message, slots)
            yield skill_id, label, score, slots

    def _renamed_labels_to_route(self, intents=None) -> Dict[str, str]:
        """``RENAMED_LABELS`` entries to apply for the intents registered now.

        An entry applies when the skill registers the new name and not the old
        one. A skill that still registers the old name keeps it, and a user
        ``label_map`` entry for the old label takes precedence over the rename.
        """
        if intents is None:
            intents = self.intents
        user_map = self.config.get("label_map") or {}
        return {old: new for old, new in RENAMED_LABELS.items()
                if new in intents and old not in intents
                and old not in user_map}

    # ------------------------------------------------------------------
    # Confidence-tier API
    # ------------------------------------------------------------------

    def _min_conf(self, key: str) -> float:
        """The threshold for *key* (``conf_high`` / ``conf_medium`` /
        ``conf_low``): the configured value, else the default for this
        mode's score scale (see ``DEFAULT_CONF``)."""
        defaults = DEFAULT_CONF.get(self._mode, DEFAULT_CONF["classifier"])
        value = self.config.get(key)
        return float(value) if value is not None else defaults[key]

    def _match_tier(self, utterances: List[str], lang: str, message: Message, key: str) -> Optional[IntentHandlerMatch]:
        if not utterances:
            return None
        min_conf = self._min_conf(key)
        LOG.debug(f"Matching intents via Model2Vec ({key}: {min_conf}) - {utterances[0]}")
        for skill_id, label, prob, slots in self._match(utterances[0], message, lang):
            if prob < min_conf:
                LOG.debug(f"discarding match: {label} - confidence < {min_conf} ({key})")
                return None
            match = IntentHandlerMatch(
                match_type=label,
                match_data={"utterance": utterances[0], "confidence": prob, **slots},
                skill_id=skill_id or "ovos-m2v-pipeline",
                utterance=utterances[0]
            )
            LOG.debug(f"Match candidate: {match}")
            return match
        return None

    def match_high(self, utterances: List[str], lang: str, message: Message) -> Optional[IntentHandlerMatch]:
        """Match the first utterance at the conf_high threshold."""
        return self._match_tier(utterances, lang, message, "conf_high")

    def match_medium(self, utterances: List[str], lang: str, message: Message) -> Optional[IntentHandlerMatch]:
        """Match the first utterance at the conf_medium threshold."""
        return self._match_tier(utterances, lang, message, "conf_medium")

    def match_low(self, utterances: List[str], lang: str, message: Message) -> Optional[IntentHandlerMatch]:
        """Match the first utterance at the conf_low threshold, or delegate to the low prototype store."""
        if not utterances:
            return None
        if self._low_prototype is not None:
            return self._low_prototype.match_low(utterances, lang, message)
        return self._match_tier(utterances, lang, message, "conf_low")


class ClassifierMatcher:
    """Softmax probabilities of the trained head, kept to the registered intents."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        #: ``(key, classes_, mask, classes, renamed)`` of the last call
        self._routes_cache = None

    def _routes(self, special: set):
        """``(mask, classes, renamed)``: the model classes that may match.

        Cached against the inputs themselves: registered intents, special
        labels, the user ``label_map`` keys, the model's ``classes_`` array.
        """
        pipeline = self.pipeline
        classes_ = pipeline.model.classes_
        # one snapshot for the key and the mask: a bus thread may change intents
        intents = frozenset(pipeline.intents)
        key = (intents, frozenset(special),
               frozenset(pipeline.config.get("label_map") or ()))
        cached = self._routes_cache
        if cached is not None and cached[0] == key and cached[1] is classes_:
            return cached[2:]
        # A model trained before a skill renamed an intent file still emits the
        # old label. Keep it when the skill registers the new name (and not the
        # old one), so the renamed intent stays reachable.
        renamed = pipeline._renamed_labels_to_route(intents)
        mask = np.isin(classes_, [*intents, *special, *renamed])
        routes = (mask, classes_[mask], renamed)
        self._routes_cache = (key, classes_, *routes)
        return routes

    @staticmethod
    def query_form(utterance: str) -> str:
        """The head scores the utterance as given."""
        return utterance

    def candidates(self, utterance: str, message: Optional[Message] = None,
                   lang: Optional[str] = None) -> Iterable[Tuple[str, str, float]]:
        pipeline = self.pipeline
        inputs = [utterance]
        probs_ = pipeline.model.predict_proba(inputs)
        # Include special-case labels gated by the session's active pipelines.
        special = pipeline._allowed_special_labels(message)
        mask, classes, renamed = self._routes(special)
        if not mask.any():
            LOG.warning("No model classes match registered intents")
            return
        probs = probs_[:, mask]
        # Renormalize probs over the surviving subset
        if pipeline.config.get("renormalize"):
            row_sum = probs.sum(axis=1, keepdims=True)
            probs = np.where(row_sum > 0, probs / row_sum, probs)

        for prob_row in probs:
            class_probs = sorted(zip(classes, prob_row), key=lambda x: x[1], reverse=True)
            for label, prob in class_probs:
                LOG.debug(f"Match candidate: {label} - prob: {prob}")

                # `valid_labels` describes the model's raw label vocabulary
                # (labels.json), so it is checked BEFORE the special-label map
                # below rewrites e.g. "ocp:play" to "ovos.common_play.play_search"
                # — otherwise a manifest listing the raw training labels would
                # silently discard every OCP/stop/common_query match.
                if pipeline.valid_labels is not None and label not in pipeline.valid_labels:
                    LOG.debug(f"discarding match: {label} - not in valid_labels")
                    continue

                # old model label of a renamed intent -> the name registered now
                label = renamed.get(label, label)

                # HACK: special case for OCP, it isnt a regular intent
                skill_id, label = pipeline._apply_special_label_map(label)

                yield skill_id, label, float(prob)


class PrototypeMatcher:
    """Cosine nearest neighbour against the prototype store."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    @staticmethod
    def query_form(utterance: str) -> str:
        """Prototypes are embedded in ``word_sequence`` form and the stock
        transformer chain does not lowercase, so the query takes that form."""
        return _word_sequence(utterance)

    def candidates(self, utterance: str, message: Optional[Message] = None,
                   lang: Optional[str] = None) -> Iterable[Tuple[str, str, float]]:
        """Special labels are forwarded only when their downstream pipeline is
        in the caller's session. *lang* restricts candidates to the store
        partition closest to it (``PrototypeIntentStore.scores``), so that
        prototypes of one language do not compete in another.
        """
        pipeline = self.pipeline
        emb = pipeline.model.encode([utterance], use_multiprocessing=False)[0]
        label_scores = pipeline.prototype_store.scores(emb, lang=lang, text=utterance)
        special = pipeline._allowed_special_labels(message)
        # the label as secondary key keeps ties deterministic: registration
        # order (a bus-executor race) must never decide the winner
        for label, score in sorted(label_scores.items(),
                                   key=lambda x: (-x[1], x[0])):
            LOG.debug(f"Match candidate: {label} - cosine: {score:.4f}")
            if label in pipeline.ignore_labels:
                continue
            if label in _SPECIAL_LABELS and label not in special:
                LOG.debug(f"discarding special label: {label} - not in session pipeline")
                continue
            # `valid_labels` is a classifier-only allow-list from the model
            # manifest; the prototype store holds only registered labels.
            skill_id, label = pipeline._apply_special_label_map(label)
            yield skill_id, label, score
