import re
from typing import Any, List, Optional, Dict, Iterable
from ovos_bus_client.message import Message
from ovos_bus_client.session import SessionManager
from ovos_spec_tools import SpecMessage
from ovos_spec_tools.intent_topics import RESERVED_INTENT_NAMES
from ovos_spec_tools.language import standardize_lang
from itertools import islice
from ovos_spec_tools.expansion import iter_expand, strip_type_prefixes
from ovos_spec_tools import (
    MalformedTypedSlots,
    declared_slot_types,
    drop_unregistered_typed_slots,
    validate_typed_slots,
)
from ovos_utils.log import LOG
from ovos_m2v_pipeline.slots import (
    SLOT_RE as _SLOT_RE,
    MAX_ENTITY_EXPANSIONS,
    drop_free_slots,
    word_sequence as _word_sequence,
    expand_entities,
)
from ovos_m2v_pipeline.registration import _RegistrationRejected, RegistrationMixin

class Intent4Mixin:
    """OVOS-INTENT-4 handlers, entities, slot types and context gates."""

    # ------------------------------------------------------------------
    # OVOS-INTENT-4 registration (template method) — consumed in addition
    # to the legacy topics. m2v is a template-style engine (it matches on
    # example utterances), so it subscribes to `ovos.intent.register.template`
    # (§6) and `ovos.entity.register` (§7), plus the shared deregister /
    # enable / disable topics (§8). It deliberately does NOT consume
    # `ovos.intent.register.keyword` (§11 — keyword engines only).
    # ------------------------------------------------------------------

    def _wire_intent4_handlers(self) -> None:
        """Subscribe to the OVOS-INTENT-4 registration topics (§4)."""
        self.bus.on(SpecMessage.INTENT_REGISTER_TEMPLATE.value,
                    self._handle_intent4_register_template)
        self.bus.on(SpecMessage.ENTITY_REGISTER.value,
                    self._handle_intent4_register_entity)
        self.bus.on(SpecMessage.INTENT_DEREGISTER.value,
                    self._handle_intent4_deregister_intent)
        self.bus.on(SpecMessage.ENTITY_DEREGISTER.value,
                    self._handle_intent4_deregister_entity)
        self.bus.on(SpecMessage.SKILL_DEREGISTER.value,
                    self._handle_intent4_deregister_skill)
        self.bus.on(SpecMessage.INTENT_ENABLE.value,
                    self._handle_intent4_enable)
        self.bus.on(SpecMessage.INTENT_DISABLE.value,
                    self._handle_intent4_disable)

    @staticmethod
    def _intent4_label(message: Message) -> str:
        """Build the internal ``<skill_id>:<intent_name>`` label from §3.2 fields."""
        skill_id = RegistrationMixin._spec_skill_id(message, message.msg_type)
        intent_name = message.data.get("intent_name", "")
        if not skill_id or not intent_name:
            return ""
        return f"{skill_id}:{intent_name}"

    @staticmethod
    def _intent4_control_label(message: Message) -> str:
        """Build the ``<skill_id>:<intent_name>`` label for ``ovos.intent.enable``
        / ``ovos.intent.disable`` (§8.5).

        Enable and disable take the same shape as the rest of §§5-8 and are
        not an exception to it: ``message.data["skill_id"]`` names the
        **target** intent's skill, while ``message.context["skill_id"]``
        names the **source** requesting the control action, and the two MAY
        differ (cross-skill control, e.g. an admin UI or a conflict-resolving
        skill suppressing another skill's intent, is the point of §8.5).
        """
        target_skill_id = message.data.get("skill_id", "")
        intent_name = message.data.get("intent_name", "")
        if not target_skill_id or not intent_name:
            return ""
        source_skill_id = message.context.get("skill_id", "")
        if source_skill_id and source_skill_id != target_skill_id:
            LOG.debug(f"{message.msg_type}: cross-skill control "
                      f"source={source_skill_id!r} target={target_skill_id!r} "
                      f"(OVOS-INTENT-4 §3.2/§8.5 exemption)")
        return f"{target_skill_id}:{intent_name}"

    def _intent4_warn(self, topic: str, message: Message, reason: str) -> None:
        """Log a malformed-registration rejection at WARN (§5.3 / §6.3 / §7.2)."""
        LOG.warning(
            f"rejecting {topic} registration: {reason} "
            f"[skill_id={message.data.get('skill_id')!r} "
            f"name={message.data.get('intent_name') or message.data.get('entity_name')!r} "
            f"lang={message.data.get('lang')!r}]"
        )

    def _expand_entities(self, samples: List[str], skill_id: str,
                         lang: Optional[str]) -> List[str]:
        """Fill ``{slot}`` placeholders in template *samples* with registered
        entity values (OVOS-INTENT-4 §7). Samples without placeholders, or whose
        entity is unregistered, are passed through with the placeholder left
        literal (entities are an optional hint, §7).

        Delegates to :func:`ovos_m2v_pipeline.slots.expand_entities`, the
        single implementation shared with ``train/build_dataset.py`` so the
        training corpus and the runtime prototype encoder fill slots the
        same way.
        """
        return expand_entities(samples, self._entities_for(skill_id, lang))

    def _entities_for(self, skill_id: str, lang: Optional[str]) -> Dict[str, List[str]]:
        """One skill's entities in one language, empty when either is unknown."""
        return self.entities.get(skill_id, {}).get(standardize_lang(lang), {}) if lang else {}

    def _entity_values(self, skill_id: str, slots: Iterable[str],
                       lang: Optional[str]) -> Dict[str, List[str]]:
        """The owning skill's registered values, in the registration language."""
        own = self._entities_for(skill_id, lang)
        return {slot: own[slot.lower()] for slot in slots if slot.lower() in own}

    def _handle_intent4_register_template(self, message: Message) -> None:
        """Register a template intent (§6): bracket-expand + entity-fill the
        ``samples`` and embed them as prototypes (prototype mode) or track the
        label name (classifier mode)."""
        topic = SpecMessage.INTENT_REGISTER_TEMPLATE.value
        reg_lang = message.data.get("lang")
        label = self._intent4_label(message)
        if not label:
            self._intent4_warn(topic, message, "missing skill_id or intent_name")
            return
        if label in self.ignore_labels:
            return
        intent_name = message.data.get("intent_name", "")
        if intent_name in RESERVED_INTENT_NAMES:  # §5.3: reserved by another spec
            self._intent4_warn(topic, message,
                               f"intent_name {intent_name!r} is reserved "
                               "(OVOS-PIPELINE-1 §7.3)")
            return
        samples = message.data.get("samples")
        if not samples:  # missing or empty -> malformed (§6.3)
            self._intent4_warn(topic, message, "samples missing or empty")
            return
        samples = [strip_type_prefixes(s) for s in samples]
        required = message.data.get("required_slots") or []
        declared = {slot for s in samples for slot in _SLOT_RE.findall(s)}
        undeclared = [r for r in required if r not in declared]
        if undeclared:  # §6.3: required_slots must name declared slots
            self._intent4_warn(topic, message,
                               f"required_slots {undeclared!r} not declared "
                               "by any sample template")
            return
        # §6.3 is silent about a missing ``lang`` exactly as §7.2 is, and the
        # ruling behind the entity half covers this one. Without it
        # ``_expand_entities`` runs with ``lang=None``, ``_entities_for``
        # answers ``{}``, and an entity slot is dropped as a free slot
        # instead of filled from its values. Deriving the value from the
        # session would invent what the producer omitted, so the registration
        # is skipped and the WARN names the field, as on the entity topic.
        # Only a template that declares a slot is affected: with nothing to
        # fill, the language is not read on this path and a registration that
        # omits it is unchanged.
        if declared and not reg_lang:
            self._intent4_warn(topic, message, "missing lang")
            return

        # OVOS-INTENT-2 §4.3 suppression phrases, scoped to this intent and
        # this language; re-registering the pair replaces them (§8.1)
        # and the OVOS-INTENT-2 §4.5 required keywords, kept the same way
        lang_key = standardize_lang(reg_lang) if reg_lang else None
        for store, field in ((self.excluded_keywords, "blacklist"),
                             (self.required_keywords, "required_keywords")):
            phrases = [_word_sequence(p) for p in message.data.get(field) or []
                       if isinstance(p, str)]
            store.setdefault(label, {})[lang_key] = [p for p in phrases if p]

        # Classifier mode is frozen: only gate the (already trained) label.
        if self.prototype_store is None:
            skill_id = self._spec_skill_id(message, topic)
            if skill_id and skill_id not in self._intent4_frozen_warned:
                self._intent4_frozen_warned.add(skill_id)
                LOG.warning(
                    "Model2VecIntentPipeline is a frozen classifier and cannot "
                    "match registered skill intents; use "
                    "ovos-m2v-prototype-pipeline-* to match INTENT-4 "
                    f"registrations from {skill_id}"
                )
            self.intents.add(label)
            self._store_context_gate(label, message)
            LOG.debug(f"Model2Vec: tracking INTENT-4 template label '{label}'")
            return

        skill_id = label.split(":", 1)[0]
        applied = self._claim_registration(label, reg_lang, samples, skill_id)
        if applied is None:
            # see the same check in _handle_register_padatious
            self.intents.add(label)
            self._store_context_gate(label, message)
            return
        self._apply_claimed(applied, self._intent4_template_prototypes,
                            message, label, samples, skill_id, reg_lang)

    def _intent4_template_prototypes(self, message: Message, label: str,
                                     samples: List[str], skill_id: str,
                                     reg_lang: Optional[str]) -> None:
        """The expansion and prototype half of
        ``_handle_intent4_register_template``."""
        topic = SpecMessage.INTENT_REGISTER_TEMPLATE.value
        # Entities registered so far are the only ones visible here: the
        # prototypes built below are embedded once, at registration time,
        # and the store keeps no link back to `self.entities` to re-embed
        # from later, so this is a one-shot fill just like the legacy-wire
        # path (neither re-expands on a later `ovos.entity.register`).
        expanded: List[str] = []
        for s in self._expand_entities(list(samples), skill_id, reg_lang):
            if len(expanded) >= MAX_ENTITY_EXPANSIONS:
                break
            try:
                produced = list(islice(
                    iter_expand(s),
                    MAX_ENTITY_EXPANSIONS - len(expanded)))
            except Exception as exc:
                # skip the unparsable template whole, keep the valid ones
                # (§6.3). iter_expand yields before it validates, so a
                # partial run must not reach `expanded`.
                LOG.warning(
                    f"skipping malformed template {s!r}: {exc} "
                    f"[skill_id={message.data.get('skill_id')!r} "
                    f"name={message.data.get('intent_name')!r} "
                    f"lang={message.data.get('lang')!r} topic={topic}]")
            else:
                expanded.extend(produced)
        expanded = drop_free_slots(expanded)
        if not expanded:  # zero non-empty expansions -> malformed (§6.3)
            self._intent4_warn(topic, message, "samples expand to zero non-empty templates")
            raise _RegistrationRejected()
        # entity values referenced by this template's slots: part of the
        # cache key because they feed `_expand_entities` above.
        # compute_cache_key() sorts them before hashing, so the key does not
        # depend on the order the producer stored them in.
        slots = {slot for s in samples for slot in _SLOT_RE.findall(s)}
        entity_values = self._entity_values(skill_id, slots, reg_lang)
        cache_key = self._prototype_cache_key(list(samples), entity_values, lang=reg_lang)
        if (cache_key is not None
                and self._prebuilt_validated
                and self._prebuilt_cache_keys.get(label) == cache_key
                and self._install_prebuilt_label(label, reg_lang)):
            # See the matching shortcut in _handle_register_padatious.
            self.intents.add(label)
            self._store_context_gate(label, message)
            LOG.debug(f"prototype '{label}': using prebuilt centroids, "
                      f"encoder not called")
            return
        n = self._add_prototypes(label, expanded, self._prototype_k, cache_key,
                                 lang=reg_lang)
        self.intents.add(label)
        self._store_context_gate(label, message)
        LOG.debug(f"Prototype store: added {n} prototype(s) for INTENT-4 template '{label}'")

    def _store_context_gate(self, label: str, message: Message) -> None:
        """Record OVOS-CONTEXT-1 §6/§6.1 ``requires_context`` /
        ``excludes_context`` declarations for ``label`` (if any) so they can be
        enforced at match time, plus the label's declared slot names so
        OVOS-CONTEXT-1 §7 can fill them from live context. Absent declarations
        clear any stale entry."""
        requires = message.data.get("requires_context")
        excludes = message.data.get("excludes_context")
        if requires or excludes:
            self._context_gates[label] = (requires or [], excludes or [])
        else:
            self._context_gates.pop(label, None)

        # Parse declared slot names from the ORIGINAL samples, before entity
        # expansion rewrites the ``{slot}`` placeholders into concrete
        # values. Type prefixes (OVOS-INTENT-1 §3.4, e.g. ``{number:amount}``)
        # are stripped first, same as the registration handlers, or
        # `_SLOT_RE` (which never matches the colon) misses the slot
        # entirely and OVOS-CONTEXT-1 §7 has nothing to fill.
        slot_names: List[str] = []
        for sample in message.data.get("samples") or []:
            for slot in _SLOT_RE.findall(strip_type_prefixes(sample)):
                if slot not in slot_names:
                    slot_names.append(slot)
        if slot_names:
            self._intent_slots[label] = slot_names
        else:
            self._intent_slots.pop(label, None)
        self._store_slot_types(label, message.data.get("samples") or [],
                               message.data.get("slot_types"))

    def _store_slot_types(self, label: str, samples: List[str],
                          payload_types: Any) -> None:
        """Record the OVOS-INTENT-1 §5.6 declaration for ``label``: the
        ``{type:name}`` prefixes of the original samples, plus a
        ``slot_types`` payload when the emitter already stripped them.
        Also the relative position of every declared slot in the samples
        that name it, for the nearest-entry rule of `_fill_typed_slots`."""
        declared: Dict[str, str] = {}
        try:
            declared.update(declared_slot_types(samples))
        except Exception as exc:  # a malformed prefix is the loader's problem
            LOG.warning(f"ignoring the typed-slot declaration of '{label}': {exc}")
        if isinstance(payload_types, dict):
            declared.update({str(k): str(v) for k, v in payload_types.items()})
        if not declared:
            self._forget_slot_types(label)
            return
        positions: Dict[str, List[float]] = {}
        anchors: Dict[str, set] = {}
        for sample in samples:
            bare = strip_type_prefixes(sample)
            for m in _SLOT_RE.finditer(bare):
                if m.group(1) in declared and len(bare) > 0:
                    positions.setdefault(m.group(1), []).append(m.start() / len(bare))
                    # the literal word right before the slot, the anchor
                    # `_fill_typed_slots` looks for in the utterance
                    words = bare[:m.start()].split()
                    if words and "{" not in words[-1] and "}" not in words[-1]:
                        anchors.setdefault(m.group(1), set()).add(words[-1].lower())
        self._intent_slot_types[label] = declared
        self._intent_slot_positions[label] = {
            slot: sum(v) / len(v) for slot, v in positions.items()}
        self._intent_slot_anchors[label] = anchors

    def _forget_slot_types(self, label: str) -> None:
        self._intent_slot_types.pop(label, None)
        self._intent_slot_positions.pop(label, None)
        self._intent_slot_anchors.pop(label, None)

    def _forget_slot_types_skill(self, skill_id: str) -> None:
        for label in [l for l in self._intent_slot_types if l.startswith(skill_id + ":")]:
            self._forget_slot_types(label)

    def _fill_typed_slots(self, label: str, utterance: str,
                          message: Optional[Message],
                          slots: Dict[str, Any]) -> Dict[str, Any]:
        """OVOS-INTENT-1 §5.6: fill a declared typed slot from the map.

        "An engine MAY use the map to constrain where ``{type:name}``
        matches — preferring or requiring a span the map lists for that
        type — and MAY report the corresponding normalized value
        alongside the match." This engine never extracts a value from the
        utterance, so the map is its only utterance-supplied source. One
        entry of the slot's type fills the slot with its surface. Of
        several, the entry that follows the template's literal word before
        the slot ("to" in ``set the brightness to {number:b}``) fills it;
        when no literal precedes the slot in any template, or none of the
        entries follow one in this utterance, the entry whose relative
        position in the utterance is nearest the slot's position in its
        templates fills it. No entry of that type, or no entry whose span
        holds on this utterance (``utterance[start:end] == surface``): the
        slot stays unfilled.
        A slot already filled (OVOS-CONTEXT-1 §7 context) is kept.
        ``Match.slots[name]`` is the surface string (PIPELINE-1 §4.3).
        """
        declared = self._intent_slot_types.get(label)
        if not declared or message is None:
            return slots
        raw = message.data.get("typed_slots")
        if not isinstance(raw, dict) or not raw:
            return slots
        try:
            typed = drop_unregistered_typed_slots(raw)
            validate_typed_slots(typed)
        except MalformedTypedSlots as exc:
            LOG.warning(f"ignoring a malformed typed_slots map (INTENT-1 5.6): {exc}")
            return slots
        positions = self._intent_slot_positions.get(label, {})
        anchors = self._intent_slot_anchors.get(label, {})
        length = max(1, len(utterance))
        filled = dict(slots)
        # an entry fills at most one slot: two slots of one type that
        # share an anchor word must not collapse onto the same reading
        consumed: set = set()
        for slot, slot_type in declared.items():
            if filled.get(slot) is not None:
                continue
            entries = [e for e in typed.get(slot_type, [])
                       if id(e) not in consumed
                       and utterance[e["span"][0]:e["span"][1]] == e["surface"]]
            if not entries:
                continue
            want = positions.get(slot)
            chosen = None
            if len(entries) == 1:
                chosen = entries[0]
            else:
                chosen = self._entry_after_anchor(
                    entries, utterance, anchors.get(slot, set()), want)
                if chosen is None and want is not None:
                    chosen = min(entries,
                                 key=lambda e: abs(e["span"][0] / length - want))
            if chosen is None:
                continue
            consumed.add(id(chosen))
            filled[slot] = chosen["surface"]
        return filled

    @staticmethod
    def _entry_after_anchor(entries: List[dict], utterance: str,
                            anchors: set, want: Optional[float] = None
                            ) -> Optional[dict]:
        """The entry that starts right after an anchor word.

        An anchor is a literal word a template puts before the slot. The
        utterance is scanned word by word on the original text; an entry
        whose span starts at the first non-space after an anchor is one
        the template would have bound there. When the anchor word occurs
        more than once with an entry after it, the occurrence whose entry
        sits nearest ``want`` (the slot's relative position in its
        templates) wins, so "go to five before you set the brightness to
        twenty five" reads the second "to" for a late slot. With no
        ``want`` the earliest occurrence wins. The longest entry at one
        start is taken. ``None`` when no entry follows an anchor.
        """
        if not anchors or not entries:
            return None
        length = max(1, len(utterance))
        by_start: Dict[int, List[dict]] = {}
        for e in entries:
            by_start.setdefault(e["span"][0], []).append(e)
        candidates: List[dict] = []
        for m in re.finditer(r"\S+", utterance):
            if m.group(0).lower() not in anchors:
                continue
            after = m.end()
            while after < len(utterance) and utterance[after].isspace():
                after += 1
            if after in by_start:
                candidates.append(max(by_start[after], key=lambda e: e["span"][1]))
        if not candidates:
            return None
        if want is None:
            return candidates[0]
        return min(candidates, key=lambda e: abs(e["span"][0] / length - want))

    def _handle_intent4_register_entity(self, message: Message) -> None:
        """Register an entity value-set hint (§7). No-op in classifier mode."""
        topic = SpecMessage.ENTITY_REGISTER.value
        name: str = message.data.get("entity_name", "")
        samples = message.data.get("samples")
        skill_id = self._spec_skill_id(message, topic)
        lang = message.data.get("lang")
        if not name or not skill_id:
            self._intent4_warn(topic, message, "missing skill_id or entity_name")
            return
        # §7.1 marks lang required and §8.1 makes it part of the entity's
        # identity. Deriving it from the session, or from the closest
        # registered language, would invent the value the producer omitted,
        # so the registration is skipped and the WARN names the field.
        if not lang:
            self._intent4_warn(topic, message, "missing lang")
            return
        if not samples:  # missing or empty -> malformed (§7.2)
            self._intent4_warn(topic, message, "samples missing or empty")
            return
        if self.prototype_store is None:
            return  # classifier model is frozen; no slot-fill to perform
        values: set = set()
        for s in samples:
            if len(values) >= MAX_ENTITY_EXPANSIONS:
                break
            try:
                produced = {v for v in (x.strip() for x in
                                        islice(iter_expand(s),
                                               MAX_ENTITY_EXPANSIONS)) if v}
            except Exception as exc:
                # skip the unparsable entry whole, keep the valid ones
                # (§7.2). iter_expand yields before it validates, so a
                # partial run must not reach `values`.
                LOG.warning(
                    f"skipping malformed entity sample {s!r}: {exc} "
                    f"[skill_id={message.data.get('skill_id')!r} "
                    f"name={name!r} "
                    f"lang={message.data.get('lang')!r} topic={topic}]")
            else:
                values |= produced
        if not values:  # zero valid entries -> malformed (§7.2)
            self._intent4_warn(topic, message, "no valid entity sample remains")
            return
        (self.entities.setdefault(skill_id, {})
             .setdefault(standardize_lang(lang), {})[name.lower()]) = sorted(values)
        LOG.debug(f"Model2Vec: registered INTENT-4 entity '{name}' ({len(values)} values)")

    def _handle_intent4_deregister_intent(self, message: Message) -> None:
        """Remove one ``(skill_id, intent_name, lang)`` intent, or every
        language of the pair when ``lang`` is omitted (§8.2)."""
        label = self._intent4_label(message)
        if not label:
            self._intent4_warn(message.msg_type, message,
                               "missing skill_id or intent_name")
            return
        lang = message.data.get("lang")
        lang = standardize_lang(lang) if lang else None
        if self.prototype_store is not None:
            self.prototype_store.remove(label, lang)
            self._forget_pending(label, lang)
        if lang:
            for store in (self.excluded_keywords, self.required_keywords):
                by_lang = store.get(label, {})
                by_lang.pop(lang, None)
                if not by_lang:
                    store.pop(label, None)
            if self._label_langs(label):
                LOG.debug(f"Model2Vec: deregistered INTENT-4 intent '{label}' [{lang}]")
                return
        self.intents.discard(label)
        self._context_gates.pop(label, None)
        self._intent_slots.pop(label, None)
        self._forget_slot_types(label)
        self.excluded_keywords.pop(label, None)
        self.required_keywords.pop(label, None)
        self._forget_disabled(label)
        LOG.debug(f"Model2Vec: deregistered INTENT-4 intent '{label}'")

    def _handle_intent4_deregister_entity(self, message: Message) -> None:
        """Remove one entity (§8.3). No-op in classifier mode."""
        name: str = message.data.get("entity_name", "")
        skill_id = self._spec_skill_id(message, message.msg_type)
        if not name or not skill_id:
            self._intent4_warn(message.msg_type, message,
                               "missing skill_id or entity_name")
            return
        lang = message.data.get("lang")
        by_lang = self.entities.get(skill_id, {})
        # §8.3 states the rule for entities in its own words: "If `lang` is
        # omitted, every language registered for that (skill_id, entity_name)
        # pair is removed." No analogy to the intent clause is needed.
        targets = [standardize_lang(lang)] if lang else list(by_lang)
        for one in targets:
            by_lang.get(one, {}).pop(name.lower(), None)
        LOG.debug(f"Model2Vec: deregistered INTENT-4 entity '{skill_id}:{name}'")

    def _handle_intent4_deregister_skill(self, message: Message) -> None:
        """Remove every intent and entity owned by a skill (§8.4)."""
        skill_id: str = self._spec_skill_id(message, message.msg_type)
        if not skill_id:
            self._intent4_warn(message.msg_type, message, "missing skill_id")
            return
        if self.prototype_store is not None:
            self.prototype_store.remove_skill(skill_id)
            self._forget_pending_skill(skill_id)
        self.intents = {i for i in self.intents if not i.startswith(skill_id + ":")}
        self._context_gates = {l: g for l, g in self._context_gates.items()
                               if not l.startswith(skill_id + ":")}
        self._intent_slots = {l: s for l, s in self._intent_slots.items()
                              if not l.startswith(skill_id + ":")}
        self._forget_slot_types_skill(skill_id)
        self.excluded_keywords = {i: kw for i, kw in self.excluded_keywords.items()
                                  if not i.startswith(skill_id + ":")}
        self.required_keywords = {i: kw for i, kw in self.required_keywords.items()
                                  if not i.startswith(skill_id + ":")}
        self._forget_disabled_skill(skill_id)
        self.entities.pop(skill_id, None)
        LOG.debug(f"Model2Vec: deregistered all INTENT-4 registrations for skill '{skill_id}'")

    def _handle_intent4_disable(self, message: Message) -> None:
        """Exclude an intent from match candidacy without losing its
        definition (§8.5), for the session the message arrived under."""
        label = self._intent4_control_label(message)
        if not label or not self._is_registered(label):
            return  # not registered: nothing to change (§8.5)
        session_id = SessionManager.get(message).session_id
        self._disabled.setdefault(session_id, set()).add(label)
        LOG.debug(f"Model2Vec: disabled INTENT-4 intent '{label}' for session '{session_id}'")

    def _handle_intent4_enable(self, message: Message) -> None:
        """Re-arm a disabled intent (§8.5) for the session the message
        arrived under. The prototypes were never dropped, so matching
        resumes at once."""
        label = self._intent4_control_label(message)
        if not label:
            return
        session_id = SessionManager.get(message).session_id
        disabled = self._disabled.get(session_id)
        if disabled:
            disabled.discard(label)
            if not disabled:
                del self._disabled[session_id]
        LOG.debug(f"Model2Vec: enabled INTENT-4 intent '{label}' for session '{session_id}'")

    def _label_langs(self, label: str) -> set:
        """Languages that still hold a registration of *label*."""
        langs = set(self.excluded_keywords.get(label, {}))
        langs |= set(self.required_keywords.get(label, {}))
        if self.prototype_store is not None:
            langs |= self.prototype_store._langs_by_label.get(label, set())
            langs |= {standardize_lang(p[4]) for p in self._pending_additions
                      if p[0] == label and p[4]}
        langs.discard(None)
        return langs

    def _is_registered(self, label: str) -> bool:
        if label in self.intents:
            return True
        return (self.prototype_store is not None
                and label in self.prototype_store.unique_labels)

    def _forget_disabled(self, label: str) -> None:
        """Drop a deregistered label from every session's disabled set:
        deregistering resets enabled/disabled state (§8.1, §8.5)."""
        for session_id in list(self._disabled):
            self._disabled[session_id].discard(label)
            if not self._disabled[session_id]:
                del self._disabled[session_id]

    def _forget_disabled_skill(self, skill_id: str) -> None:
        for label in {l for s in self._disabled.values() for l in s
                      if l.startswith(skill_id + ":")}:
            self._forget_disabled(label)
