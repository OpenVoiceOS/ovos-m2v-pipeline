import threading
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Dict, Tuple
from ovos_bus_client.message import Message
from ovos_bus_client.session import SessionManager
from ovos_spec_tools import split_unspaced
from ovos_spec_tools.language import standardize_lang
from itertools import islice
from ovos_spec_tools.expansion import iter_expand, strip_type_prefixes
from ovos_utils.log import LOG
from ovos_m2v_pipeline.cache import compute_cache_key
from ovos_m2v_pipeline.slots import (
    SLOT_RE as _SLOT_RE,
    MAX_ENTITY_EXPANSIONS,
    drop_free_slots,
    literal_keep,
)
from ovos_m2v_pipeline.intent_files import _parse_intent_file, _raw_intent_lines
from ovos_m2v_pipeline.matching import _SPECIAL_LABELS, _SPECIAL_LABEL_PIPELINES

#: how long a copy of a registration waits for an identical copy that another
#: bus handler thread is applying; past it the copy is applied again
_REGISTRATION_WAIT_S = 5.0

#: quiet time after the last (de)registration before the manifests are read
_SYNC_DELAY_S = 3.0


class _RegistrationRejected(Exception):
    """A template registration was rejected (and already logged)."""


def _padded(phrases: List[str]) -> Tuple[str, ...]:
    return tuple(f" {split_unspaced(p)} " for p in phrases)


@dataclass
class LabelRecord:
    """What the pipeline keeps for one registered label."""
    #: OVOS-INTENT-2 §4.3 suppression phrases by registration language
    #: (``None`` when it named none), each in ``_word_sequence`` form. A
    #: registration with no phrases still records its language, so an
    #: utterance in that language never borrows a sibling dialect's phrases.
    blacklist: Dict[Optional[str], List[str]] = field(default_factory=dict)
    #: OVOS-INTENT-2 §4.5 required keywords, stored as ``blacklist``
    required: Dict[Optional[str], List[str]] = field(default_factory=dict)
    #: OVOS-CONTEXT-1 §6/§6.1 ``(requires_context, excludes_context)``
    gate: Optional[Tuple[list, list]] = None
    #: declared slot names (OVOS-CONTEXT-1 §7), read from the original samples
    slots: List[str] = field(default_factory=list)
    #: OVOS-INTENT-1 §5.6 declared slot types, ``{slot: type}``
    slot_types: Dict[str, str] = field(default_factory=dict)
    #: relative position (0..1) of each declared slot in its templates
    slot_positions: Dict[str, float] = field(default_factory=dict)
    #: slot -> the literal words a template puts right before it
    slot_anchors: Dict[str, set] = field(default_factory=dict)
    #: ``blacklist`` / ``required`` phrases as the occurrence test reads them:
    #: unspaced scripts split into characters, padded with one space each side
    blacklist_padded: Dict[Optional[str], Tuple[str, ...]] = field(default_factory=dict)
    required_padded: Dict[Optional[str], Tuple[str, ...]] = field(default_factory=dict)

    def set_blacklist(self, lang: Optional[str], phrases: List[str]) -> None:
        self.blacklist[lang] = phrases
        self.blacklist_padded[lang] = _padded(phrases)

    def set_required(self, lang: Optional[str], phrases: List[str]) -> None:
        self.required[lang] = phrases
        self.required_padded[lang] = _padded(phrases)

    def drop_lang(self, lang: str) -> None:
        for by_lang in (self.blacklist, self.required,
                        self.blacklist_padded, self.required_padded):
            by_lang.pop(lang, None)


class RegistrationMixin:
    """Registration bookkeeping and the legacy adapt/padatious sync."""

    def _claim_registration(self, label: str, lang: Optional[str],
                            raw_samples: List[str], skill_id: str):
        """Claim a template registration before doing its work.

        Returns None when a registration with exactly this content for this
        (label, lang) was already applied and its rows are in the store, or
        buffered for the deferred model load; otherwise a token to hand to
        ``_settle_registration`` or ``_release_registration``. The content is
        the raw templates plus the entity values their slots fill from, the
        same inputs the prototype cache key is built from.
        """
        if self.prototype_store is None:
            return (None, None)
        slots = {slot for s in raw_samples for slot in _SLOT_RE.findall(s)}
        values = self._entity_values(skill_id, slots, lang)
        content = (tuple(raw_samples),
                   tuple(sorted((k, tuple(sorted(v))) for k, v in values.items())))
        return self._claim(label, lang, content)

    def _claim(self, label: str, lang: Optional[str], content):
        """The ledger half of ``_claim_registration``. A *content* that equals
        no other (a fresh ``object()``) claims a write without ever being
        skipped."""
        if self.prototype_store is None:
            return (None, None)
        key = (label, standardize_lang(lang) if lang else None)
        with self._applied_lock:
            # An identical copy that another handler thread is applying can
            # still fail, and then nobody would write: wait for it to settle
            # instead of skipping on its word.
            self._applied_lock.wait_for(
                lambda: self._applied_registrations.get(key) != (content, "applying"),
                timeout=_REGISTRATION_WAIT_S)
            if (self._applied_registrations.get(key) == (content, "applied")
                    and self._registration_held(label, lang)):
                LOG.debug(f"prototype '{label}' [{lang}]: already registered "
                          f"with the same templates")
                return None
            self._applied_registrations[key] = (content, "applying")
            self._registrations_in_flight[key] = (
                self._registrations_in_flight.get(key, 0) + 1)
        return (key, content)

    def _apply_claimed(self, token, work, *args) -> None:
        """Run *work* for a claim from ``_claim_registration``, then settle the
        claim, or release it when the work was rejected or raised."""
        try:
            work(*args)
        except _RegistrationRejected:
            self._release_registration(token)
        except BaseException:
            self._release_registration(token)
            raise
        else:
            self._settle_registration(token)

    def _registration_held(self, label: str, lang: Optional[str]) -> bool:
        """Whether an applied registration of *label* in *lang* is still
        there: in the prototype store, or in the deferred-load buffer, which
        is where every registration goes while the model is not loaded. A
        store emptied or replaced behind the handlers' back must be refilled."""
        return self.model is None or self.prototype_store.holds(label, lang)

    def _settle_registration(self, token) -> None:
        """Mark a claim from ``_claim_registration`` as applied.

        Two registrations of the same (label, lang) with different content can
        overlap, and their store writes land in either order. The ledger then
        cannot say which content the store holds, so it records "applied"
        only when this was the last write in flight; otherwise the entry is
        dropped and the next registration is applied again.
        """
        key, content = token or (None, None)
        if key is None:
            return
        with self._applied_lock:
            others = self._finish_in_flight(key)
            if others == 0 and self._applied_registrations.get(key) == (content, "applying"):
                self._applied_registrations[key] = (content, "applied")
            else:
                self._applied_registrations.pop(key, None)
            self._applied_lock.notify_all()

    def _release_registration(self, token) -> None:
        """Drop a claim from ``_claim_registration`` whose work did not land."""
        key, content = token or (None, None)
        if key is None:
            return
        with self._applied_lock:
            self._finish_in_flight(key)
            state = self._applied_registrations.get(key)
            if state is not None and state[0] == content:
                del self._applied_registrations[key]
            self._applied_lock.notify_all()

    def _finish_in_flight(self, key) -> int:
        """Count one claim of *key* as finished; return how many remain."""
        remaining = self._registrations_in_flight[key] - 1
        if remaining:
            self._registrations_in_flight[key] = remaining
        else:
            del self._registrations_in_flight[key]
        return remaining

    def _forget(self, match: Callable[[str], bool], lang: Optional[str] = None) -> None:
        """Drop what the pipeline keeps for every label that *match* accepts.

        With *lang*, drop only that language's ledger entries, buffered
        additions and phrases, and the rest of a label only once no language
        of it is left. The prototype store is the caller's to update.
        """
        lang = standardize_lang(lang) if lang else None
        with self._applied_lock:
            for key in [k for k in self._applied_registrations
                        if match(k[0]) and (lang is None or k[1] == lang)]:
                del self._applied_registrations[key]
            self._applied_lock.notify_all()
        self._pending_additions = [
            p for p in self._pending_additions
            if not (match(p[0]) and (lang is None or (p[4] and standardize_lang(p[4]) == lang)))]
        if lang:
            for label, record in list(self._labels.items()):
                if match(label):
                    record.drop_lang(lang)
            gone = lambda label: match(label) and not self._label_langs(label)
        else:
            gone = match
        for label in [l for l in list(self.intents) if gone(l)]:
            self.intents.discard(label)
        for label in [l for l in list(self._labels) if gone(l)]:
            self._labels.pop(label, None)
        for session_id, disabled in list(self._disabled.items()):
            disabled.difference_update([l for l in list(disabled) if gone(l)])
            if not disabled:
                self._disabled.pop(session_id, None)
        self._exclusion_plans = {}

    @property
    def excluded_keywords(self) -> Dict[str, Dict[Optional[str], List[str]]]:
        return {l: r.blacklist for l, r in self._labels.items() if r.blacklist}

    @property
    def required_keywords(self) -> Dict[str, Dict[Optional[str], List[str]]]:
        return {l: r.required for l, r in self._labels.items() if r.required}

    @property
    def _context_gates(self) -> Dict[str, Tuple[list, list]]:
        return {l: r.gate for l, r in self._labels.items() if r.gate}

    @property
    def _intent_slots(self) -> Dict[str, List[str]]:
        return {l: r.slots for l, r in self._labels.items() if r.slots}

    @property
    def _intent_slot_types(self) -> Dict[str, Dict[str, str]]:
        return {l: r.slot_types for l, r in self._labels.items() if r.slot_types}

    @property
    def _intent_slot_anchors(self) -> Dict[str, Dict[str, set]]:
        return {l: r.slot_anchors for l, r in self._labels.items() if r.slot_types}

    def _initial_intent_sync(self) -> None:
        """Query adapt + padatious manifests once at startup.

        Skills loaded *before* this pipeline never emit `register_intent`, so
        without this pull they would stay invisible until the next
        `mycroft.ready` / register / detach event.
        """
        timeout = self.config.get("timeout", 1)
        adapt: List[str] = []
        padatious: List[str] = []
        try:
            adapt = self._get_adapt_intents(timeout)
        except RuntimeError:
            LOG.debug("Model2Vec: adapt manifest not available at startup")
        try:
            padatious = self._get_padatious_intents(timeout)
        except RuntimeError:
            LOG.debug("Model2Vec: padatious manifest not available at startup")
        if adapt or padatious:
            # a set, as everywhere else: the registration handlers call
            # self.intents.add / .discard on it
            self.intents = set(adapt + padatious)
            LOG.debug(f"Model2Vec seeded {len(self.intents)} intents on startup")

    # ------------------------------------------------------------------
    # Classifier-mode intent synchronisation
    # ------------------------------------------------------------------

    def _get_adapt_intents(self, timeout: int = 1) -> List[str]:
        """
        Retrieves Adapt intent names from the message bus, excluding ignored labels.

        Args:
            timeout: Maximum time in seconds to wait for the response.

        Returns:
            A list of Adapt intent names excluding ignored labels.

        Raises:
            RuntimeError: If no response is received from the bus.
        """
        msg = Message("intent.service.adapt.manifest.get")
        res = self.bus.wait_for_response(msg, "intent.service.adapt.manifest", timeout=timeout)
        if not res:
            raise RuntimeError("Failed to retrieve intent names")
        return [i["name"] for i in res.data["intents"] if i["name"] not in self.ignore_labels]

    def _get_padatious_intents(self, timeout: int = 1) -> List[str]:
        """
        Retrieves Padatious intent names from the message bus, excluding ignored labels.

        Args:
            timeout: Maximum time in seconds to wait for the response.

        Returns:
            A list of Padatious intent names not present in the ignore list.

        Raises:
            RuntimeError: If no response is received from the bus.
        """
        msg = Message("intent.service.padatious.manifest.get")
        res = self.bus.wait_for_response(msg, "intent.service.padatious.manifest", timeout=timeout)
        if not res:
            raise RuntimeError("Failed to retrieve intent names")
        return [i for i in res.data["intents"] if i not in self.ignore_labels]

    def handle_sync_intents(self, message: Message) -> None:
        """Add the name of a registration at once, and read the manifests when
        no more (de)registrations come."""
        with self._sync_lock:
            self._handle_register_adapt(message)
            self._sync_timer.cancel()
            self._sync_timer = threading.Timer(_SYNC_DELAY_S, self._sync_intents)
            self._sync_timer.daemon = True
            self._sync_timer.start()

    def _sync_intents(self) -> None:
        """Replace the intent names with the names in the manifests."""
        timeout = self.config.get("timeout", 1)
        try:
            intents = self._get_adapt_intents(timeout) + self._get_padatious_intents(timeout)
        except RuntimeError:
            return
        with self._sync_lock:
            # a (de)registration during the query made these manifests old
            if self._sync_timer is threading.current_thread():
                self.intents = set(intents)
                LOG.debug(f"Model2Vec registered intents: {len(self.intents)}")

    def _allowed_special_labels(self, message: Optional[Message]) -> set:
        """Return the special labels enabled by the caller's session pipeline.

        `ocp:play`, `common_query:common_query`, and `stop:stop` are only
        meaningful when their respective downstream pipelines are present in
        ``session.pipeline``.  If we cannot determine the session (no message
        or no session in context) we fall back to all special labels so the
        plugin keeps working in headless / test contexts.
        """
        if message is None:
            return set(_SPECIAL_LABELS)
        try:
            sess = SessionManager.get(message)
            sess_pipeline = list(sess.pipeline or [])
        except Exception:
            return set(_SPECIAL_LABELS)
        if not sess_pipeline:
            return set(_SPECIAL_LABELS)
        allowed = set()
        for label, needle in _SPECIAL_LABEL_PIPELINES.items():
            if any(needle in p for p in sess_pipeline):
                allowed.add(label)
        return allowed

    # ------------------------------------------------------------------
    # Prototype-mode intent registration
    # ------------------------------------------------------------------

    def _prototype_cache_key(
        self, raw_samples: List[str],
        entity_values: Optional[Dict[str, List[str]]] = None,
        lang: Optional[str] = None,
    ) -> Optional[str]:
        """Hash a registration's inputs into a prototype-cache key, or
        ``None`` when caching is disabled / there is nothing to hash.

        Never raises: a hashing failure just disables caching for this one
        registration (``add()`` still runs the normal encode path), it is
        never a reason to reject the registration itself.

        Computed whenever there are samples to hash, independently of
        ``prototype_cache`` (the on-disk cache is only consulted/written by
        ``PrototypeIntentStore.add()`` when ``self.cache`` is set): a
        loaded prebuilt artifact's cache keys (``self._prebuilt_cache_keys``)
        are compared against this same key regardless of whether the live
        on-disk cache is enabled.
        """
        if not raw_samples:
            return None
        try:
            return compute_cache_key(
                self._model_id, self._model2vec_version,
                {"k": self._prototype_k,
                 "strategy": self._prototype_strategy.value,
                 "max_expansions": MAX_ENTITY_EXPANSIONS,
                 "free_slots": "dropped",
                 "text": "word_sequence"},
                raw_samples, entity_values, lang=lang,
            )
        except Exception as exc:
            LOG.warning(f"prototype cache: failed to compute cache key, "
                        f"registration will re-encode: {exc}")
            return None

    @staticmethod
    def _spec_skill_id(message: Message, topic: str) -> str:
        """The skill a §§5-8 message acts on: the payload, never the context.

        ``message.data["skill_id"]`` names the target and is a required
        field. ``message.context["skill_id"]`` names the source that
        emitted the message and is provenance only, so it is never
        substituted for a missing target: doing so would hand the
        registration to whoever emitted it. A payload that differs from
        the context is a cross-skill registration, which is allowed (an
        operator scripting on a skill's behalf) and is logged so
        provenance stays visible. An absent payload identity resolves to
        "" and the caller rejects the message as malformed.
        """
        skill_id = message.data.get("skill_id", "")
        ctx_id = message.context.get("skill_id", "")
        if skill_id and ctx_id and skill_id != ctx_id:
            LOG.info(f"{topic}: registration for {skill_id!r} sent by "
                     f"{ctx_id!r} (message.context['skill_id'])")
        return skill_id

    @staticmethod
    def _legacy_skill_id(message: Message, topic: str) -> str:
        """The skill a legacy-wire message acts on.

        The legacy topics carry no required payload identity, so the
        context is the only source when the payload omits one.
        """
        data_id = message.data.get("skill_id", "")
        ctx_id = message.context.get("skill_id", "")
        if not data_id and not ctx_id:
            LOG.warning(f"{topic}: no skill_id in message.data or "
                        f"message.context; dropping")
        return data_id or ctx_id

    def _handle_ready_prototype(self, message: Message) -> None:
        LOG.info(
            f"Model2Vec prototype store ready: {len(self.prototype_store)} prototypes "
            f"for {len(self.prototype_store.unique_labels)} labels"
        )

    def _handle_register_padatious(self, message: Message) -> None:
        """Build prototypes from a Padatious ``.intent`` file or inline samples.

        ``message.data["samples"]`` (pre-expanded list) is preferred when
        present; otherwise the file at ``message.data["file_name"]`` is read
        and its template syntax is expanded lazily via ``iter_expand``.
        """
        name: str = message.data.get("name", "")
        if name.endswith(".intent"):
            # ovos-workshop dual-registers one intent on both wire contracts
            # (legacy name suffixed ".intent", spec name suffixless); fold to
            # one canonical label or the store holds every prototype twice
            name = name[:-len(".intent")]
        # ignore_labels entries may be written in either wire form
        if not name or name in self.ignore_labels                 or f"{name}.intent" in self.ignore_labels:
            return

        skill_id = self._legacy_skill_id(message, message.msg_type)
        if not skill_id:
            return
        ctx = (f"[skill_id={skill_id!r} name={name!r} "
               f"lang={message.data.get('lang')!r} topic={message.msg_type}]")

        inline = [strip_type_prefixes(s) for s in message.data.get("samples") or []]
        reg_lang = message.data.get("lang")
        if inline:
            applied = self._claim_registration(name, reg_lang, inline, skill_id)
            if applied is None:
                # the other wire contract's copy of this registration was
                # applied: only the per-label metadata is new
                self.intents.add(name)
                self._store_context_gate(name, message)
                return
        else:
            # A file's templates are not known before it is read. The claim
            # matches no other registration, and it replaces the ledger entry
            # so a later copy of the label's earlier templates is applied.
            applied = self._claim(name, reg_lang, object())
        self._apply_claimed(applied, self._padatious_prototypes,
                            message, name, skill_id, ctx, inline, reg_lang)

    def _padatious_prototypes(self, message: Message, name: str, skill_id: str,
                              ctx: str, inline: List[str],
                              reg_lang: Optional[str]) -> None:
        """The expansion and prototype half of ``_handle_register_padatious``."""
        if inline:
            raw_samples: List[str] = list(inline)
            literals = literal_keep(inline)
            sentences: List[str] = []
            for s in inline:
                try:
                    produced = list(islice(iter_expand(s),
                                           MAX_ENTITY_EXPANSIONS))
                except Exception as exc:
                    LOG.warning(f"skipping malformed template {s!r}: {exc} {ctx}")
                else:
                    sentences.extend(produced)
        else:
            file_name: str = message.data.get("file_name", "")
            raw_samples = ([strip_type_prefixes(s) for s in _raw_intent_lines(file_name)]
                           if file_name else [])
            literals = literal_keep(raw_samples)
            sentences = ([strip_type_prefixes(s) for s in _parse_intent_file(file_name, ctx)]
                        if file_name else [])

        if not sentences:
            # zero valid templates -> the whole registration is malformed
            LOG.warning(f"rejecting registration: no valid template remains {ctx}")
            raise _RegistrationRejected()
        # fill any ``{slot}`` placeholders (OVOS-INTENT-4 §7 entity hints, also
        # used ad-hoc by some legacy skills) the same way the INTENT-4 template
        # path does. Prototypes are embedded once, at registration time, and
        # the store keeps no link back to `self.entities` to re-embed from --
        # entities registered so far are the only ones visible, so this is a
        # one-shot fill just like the INTENT-4 path (neither re-expands on
        # later entity registration).
        slots = {slot for s in raw_samples for slot in _SLOT_RE.findall(s)}
        # The same rule as the INTENT-4 template topic: with no ``lang`` the
        # entity fill runs against ``{}`` and an entity slot is embedded as
        # if it were free, the outcome ``TestPadatiousLegacyEntityExpansion``
        # exists to prevent. Only a registration that declares a slot is affected.
        if slots and not reg_lang:
            LOG.warning(f"rejecting registration: missing lang {ctx}")
            raise _RegistrationRejected()
        sentences = drop_free_slots(
            self._expand_entities(sentences, skill_id, reg_lang))
        entity_values = self._entity_values(skill_id, slots, reg_lang)
        cache_key = self._prototype_cache_key(raw_samples, entity_values, lang=reg_lang)
        if (cache_key is not None
                and self._prebuilt_validated
                and self._prebuilt_cache_keys.get(name) == cache_key
                and self._install_prebuilt_label(name, reg_lang)):
            # A prebuilt artifact already carries centroids for this exact
            # registration (same model, same model2vec version, same raw
            # templates/entities -- the identical condition that would make
            # the on-disk PrototypeCache a hit). Skip the encoder entirely.
            self.intents.add(name)
            self._store_context_gate(name, message)
            LOG.debug(f"prototype '{name}': using prebuilt centroids, "
                      f"encoder not called")
            return
        try:
            n = self._add_prototypes(name, sentences, self._prototype_k, cache_key,
                                     lang=reg_lang, keep=literals)
        except Exception as exc:
            LOG.error(f"Failed to add prototypes for Padatious intent "
                      f"'{name}': {exc}")
            raise _RegistrationRejected() from exc
        self.intents.add(name)
        self._store_context_gate(name, message)
        LOG.debug(f"Prototype store: added {n} prototype(s) for '{name}'")

    def _handle_register_adapt(self, message: Message) -> None:
        """Track the name of a legacy registration."""
        name: str = message.data.get("name", "")
        if name and name not in self.ignore_labels:
            self.intents.add(name)

    def _handle_detach_intent(self, message: Message) -> None:
        name: str = message.data.get("intent_name", "")
        if name.endswith(".intent"):
            # mirror the registration-side dealiasing
            name = name[:-len(".intent")]
        if name:
            self.prototype_store.remove(name)
            self._forget(lambda label: label == name)
            LOG.debug(f"Prototype store: removed prototypes for '{name}'")

    def _handle_detach_skill(self, message: Message) -> None:
        skill_id: str = self._legacy_skill_id(message, message.msg_type)
        if skill_id:
            self.prototype_store.remove_skill(skill_id)
            self._forget(lambda label: label.startswith(skill_id + ":"))
            self.entities.pop(skill_id, None)
            LOG.debug(f"Prototype store: removed prototypes for skill '{skill_id}'")
