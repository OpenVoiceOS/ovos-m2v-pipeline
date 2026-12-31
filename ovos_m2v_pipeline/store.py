import hashlib
import threading
from pathlib import Path
import numpy as np
from typing import List, Optional, Union, Dict, Tuple
from ovos_spec_tools.language import closest_lang, standardize_lang
from ovos_utils.log import LOG
from ovos_m2v_pipeline.cache import PrototypeCache
from ovos_m2v_pipeline.strategies import PrototypeStrategy, select_anchors, score_labels
from ovos_m2v_pipeline.slots import MAX_ENTITY_EXPANSIONS, evenly


class PrototypeIntentStore:
    """Mutable store of L2-normalised prototype embeddings per intent label.

    Inference is cosine nearest-neighbour: for each label the highest cosine
    similarity across its prototypes is used as the match score.

    The store starts empty and is populated incrementally at runtime as skills
    register their Padatious intents (which carry example utterances).

    Typical usage
    -------------
    Build from lists (offline / testing)::

        store = PrototypeIntentStore()
        store.add(model, "skill:intent", ["example 1", "example 2"], k=5)

    Persist and reload (optional)::

        store.save("prototypes.npz")
        store = PrototypeIntentStore.load("prototypes.npz")
    """

    def __init__(
        self,
        embeddings: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        *,
        strategy: PrototypeStrategy = PrototypeStrategy.MAX_OVER_ALL,
        top_k: int = 3,
        tau: float = 0.1,
        cache: Optional[PrototypeCache] = None,
    ) -> None:
        # Bus registration handlers run concurrently on an executor thread
        # pool; this lock keeps the parallel embeddings/labels arrays in sync.
        self._lock = threading.RLock()
        self.strategy: PrototypeStrategy = PrototypeStrategy(strategy)
        self.top_k: int = top_k
        self.tau: float = tau
        #: optional boot-time persistence for add()'s encode step; see
        #: ``ovos_m2v_pipeline.cache.PrototypeCache``. ``None`` disables it.
        self.cache: Optional[PrototypeCache] = cache
        if embeddings is not None and len(embeddings):
            embeddings = np.atleast_2d(embeddings)
            labels_arr = np.asarray(labels, dtype=object)
            if len(embeddings) != len(labels_arr):
                raise ValueError(
                    f"embeddings and labels must have the same length, "
                    f"got {len(embeddings)} vs {len(labels_arr)}"
                )
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            # Re-normalising a float32 unit row moves some of them by an ulp,
            # which would change the digest of rows restored from disk.
            unit = np.abs(norms - 1.0) <= 1e-5
            self._embeddings: np.ndarray = np.where(
                (norms > 0) & ~unit, embeddings / norms, embeddings
            ).astype(np.float32)
            self._labels: np.ndarray = labels_arr
        else:
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            self._labels = np.array([], dtype=object)
        #: chunks appended by add() and stacked lazily: one vstack per add
        #: copies the whole store every registration (quadratic build cost,
        #: measured as a 1.2GB array reallocated per skill on real installs)
        self._pending: List[tuple] = []
        self._label_set = set(np.unique(self._labels)) if len(self._labels) else set()
        #: internal label -> digest of the anchor rows it currently holds. An
        #: identical re-registration (same label, same language, same rows) is
        #: then recognised in O(1) and skipped instead of re-folding the whole
        #: store; see ``_add_anchors``.
        self._label_digests: Dict[str, str] = {}
        #: internal label -> sorted hashes of every sentence it was registered
        #: with, for the labels that exceed ``MAX_ENTITY_EXPANSIONS``. A
        #: sentence that sampling left out still matches when it is said word
        #: for word, at 8 bytes a sentence instead of an embedding row.
        #: Replaced on every change, never mutated: ``scores()`` reads it.
        self._sentence_hashes: Dict[str, np.ndarray] = {}
        #: rows handed to the constructor (``load()``, a prebuilt artifact)
        #: have no digest yet. They are hashed together, from the stored
        #: rows, the first time a restored label is registered again, so a
        #: store that is never re-registered never pays for the hashing.
        self._restored_undigested: bool = bool(len(self._labels))
        #: bare label / registration language per consolidated row, plus a
        #: factorization of the bare labels into small integer codes -- all
        #: computed once here (and refreshed by ``_consolidate``), never in
        #: ``scores()``, so a query never re-parses the composite label of
        #: every stored entry. See ``_recompute_derived`` for how these three
        #: stay in lock-step with ``self._labels``.
        self._orig_labels: np.ndarray = np.array([], dtype=object)
        self._entry_langs: np.ndarray = np.array([], dtype=object)
        self._entry_lang_is_none: np.ndarray = np.array([], dtype=bool)
        self._orig_codes: np.ndarray = np.array([], dtype=np.intp)
        self._unique_orig_labels: np.ndarray = np.array([], dtype=object)
        self._recompute_derived()
        #: bare label -> set of BCP-47 tags it was registered under (never
        #: contains ``None``); rebuilt from ``self._label_set`` on every
        #: mutation so ``scores()`` only ever reads it.
        self._langs_by_label: Dict[str, set] = {}
        #: ``(langs_by_label, {query lang: {label: closest registered lang}})``
        self._winner_cache: tuple = (None, {})
        self._rebuild_langs_by_label()

    def _consolidate(self) -> None:
        """Fold pending chunks into the contiguous arrays.

        ``np.vstack([self._embeddings] + chunks)`` (the previous
        implementation) allocates one brand-new array the size of the
        *entire* resulting store while every existing chunk is still
        alive -- a transient ~2x peak over the final store size. On a
        capped service that single allocation is what stalls: live
        registrations finish (they only append to ``_pending``), and the
        first read afterwards -- ``scores()``, on the bus dispatch thread
        handling the next utterance -- is the one that needs the doubled
        memory and never gets it, wedging dispatch (observed: an ovos-core
        install pinned at its 2G cgroup cap, 100% CPU, no further intents
        matched, 25+ minutes after the last registration completed).

        Instead, allocate the final-size array exactly once and copy each
        source (the old store, then each pending chunk) into it in turn,
        dropping every source as soon as it is copied. Peak transient
        overhead is then bounded by the final array itself plus at most
        one still-alive source (<= ``MAX_ENTITY_EXPANSIONS`` rows), not by
        the size of the whole backlog.

        A ``MemoryError`` here is a hard failure, not something to retry:
        it is logged and the store is left exactly as it was (nothing
        pending is dropped), so a live install keeps matching whatever it
        already consolidated instead of spinning.
        """
        if not self._pending:
            return
        total_new = sum(len(lbls) for _, lbls in self._pending)
        dim = self._pending[0][0].shape[1]
        old_n = len(self._labels)
        try:
            target_emb = np.empty((old_n + total_new, dim), dtype=np.float32)
            target_lbl = np.empty(old_n + total_new, dtype=object)
        except MemoryError:
            LOG.error(
                f"prototype store: out of memory consolidating {total_new} "
                f"pending prototype(s) onto {old_n} existing; keeping the "
                f"store as-is and leaving the batch pending"
            )
            return
        if old_n:
            target_emb[:old_n] = self._embeddings
            target_lbl[:old_n] = self._labels
        self._embeddings = None  # drop the old array before copying chunks in
        self._labels = None
        offset = old_n
        pending, self._pending = self._pending, []
        # Sort chunks by label (descending, so popping from the end below
        # yields ascending order) before folding them in: concurrent bus
        # registrations append to _pending in whatever order their handler
        # threads happened to finish, and without this the store's array
        # order -- and therefore anything downstream that iterates it --
        # would vary across otherwise-identical boots.
        pending.sort(key=lambda cl: tuple(cl[1]), reverse=True)
        while pending:
            # pop (not iterate): each source chunk is dereferenced right
            # after its data is copied in, so at most one chunk plus the
            # target array is resident at a time -- never the whole backlog
            chunk, chunk_labels = pending.pop()
            n = len(chunk_labels)
            target_emb[offset:offset + n] = chunk
            target_lbl[offset:offset + n] = chunk_labels
            offset += n
        self._embeddings = target_emb
        self._labels = target_lbl
        self._recompute_derived()

    def _recompute_derived(self) -> None:
        """Rebuild ``_orig_labels``/``_entry_langs``/``_orig_codes`` from
        ``self._labels``.

        Decomposing every composite label is only ever done here -- a
        mutation-time event (``__init__``, ``_consolidate``, ``remove``,
        ``remove_skill``) -- never from ``scores()``, which runs on the bus
        dispatch thread for every live utterance and must not re-parse the
        whole store on each call. ``_orig_codes``/``_unique_orig_labels`` is
        a factorization of the bare labels: it lets ``scores()`` resolve a
        per-query language winner per label with one small dict pass (over
        the handful of unique labels) and a vectorised numpy gather over the
        (much larger) row count, instead of a Python-level loop per row.
        """
        n = len(self._labels)
        if not n:
            self._orig_labels = np.array([], dtype=object)
            self._entry_langs = np.array([], dtype=object)
            self._entry_lang_is_none = np.array([], dtype=bool)
            self._orig_codes = np.array([], dtype=np.intp)
            self._unique_orig_labels = np.array([], dtype=object)
            return
        decomposed = [self._decompose(str(l)) for l in self._labels]
        self._orig_labels = np.array([d[0] for d in decomposed], dtype=object)
        self._entry_langs = np.array([d[1] for d in decomposed], dtype=object)
        self._entry_lang_is_none = np.array([d[1] is None for d in decomposed], dtype=bool)
        self._unique_orig_labels, self._orig_codes = np.unique(
            self._orig_labels, return_inverse=True)

    def _rebuild_langs_by_label(self) -> None:
        """Rebuild ``_langs_by_label`` (bare label -> set of registered BCP-47
        tags) from ``self._label_set``.

        Runs once per mutation (``add``/``remove``/``remove_skill``), over
        the store's *unique* labels, not its rows -- ``scores()`` only ever
        reads the result.
        """
        langs_by_label: Dict[str, set] = {}
        for composite in self._label_set:
            orig, entry_lang = self._decompose(composite)
            if entry_lang is not None:
                langs_by_label.setdefault(orig, set()).add(entry_lang)
        self._langs_by_label = langs_by_label

    # ------------------------------------------------------------------
    # Public read-only views
    # ------------------------------------------------------------------

    @property
    def embeddings(self) -> np.ndarray:
        with self._lock:
            self._consolidate()
            return self._embeddings

    @property
    def labels(self) -> np.ndarray:
        """The bare (un-partitioned) label of every stored prototype, in the
        same order as :attr:`embeddings`.

        A label registered with a language (see :meth:`add`) is stored
        internally as a composite ``label\\x00lang`` key so per-language
        partitions never collide; this view decomposes it back to the bare
        label a caller registered, so ``labels`` / ``unique_labels`` are a
        stable public surface independent of that internal partitioning.
        """
        with self._lock:
            self._consolidate()
            if not len(self._labels):
                return self._labels
            return np.array(
                [self._decompose(str(l))[0] for l in self._labels], dtype=object
            )

    def langs_for(self, label: str) -> frozenset:
        """The BCP-47 tags *label* is registered in."""
        return frozenset(self._langs_by_label.get(label, ()))

    def holds(self, label: str, lang: Optional[str] = None) -> bool:
        """Whether the store has prototypes for *label* registered in
        *lang* (``None`` for a registration without a language), counting
        the chunks not yet consolidated."""
        internal = self._compose(label, lang)
        with self._lock:
            return internal in self._label_set

    @property
    def unique_labels(self) -> np.ndarray:
        return np.unique(self.labels)

    def __len__(self) -> int:
        """The number of prototypes, consolidated and pending.

        Read under the lock: ``_consolidate()`` sets ``_labels`` to None
        while it copies the pending chunks in, and replaces ``_pending``,
        so an unlocked read from another thread (the ready log, a bus
        handler) can see the store half-way through a fold.
        """
        with self._lock:
            return len(self._labels) + sum(len(l) for _, l in self._pending)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    #: separator between a bare label (``skill_id:intent_name``) and its
    #: registration language in the internal, per-language-partitioned
    #: label the store actually keys on -- an embedded NUL, which cannot
    #: occur in a bus-registered label or BCP-47 tag, so decomposition is
    #: unambiguous.
    _LANG_SEP = "\x00"

    @classmethod
    def _compose(cls, label: str, lang: Optional[str]) -> str:
        """Build the internal per-language label stored/matched against.

        ``lang=None`` returns *label* unchanged: callers that never pass a
        language (offline ``build()``, direct tests) get the pre-partition
        behaviour of one shared label space, exactly as before.
        """
        if lang is None:
            return label
        return f"{label}{cls._LANG_SEP}{standardize_lang(lang)}"

    @classmethod
    def _decompose(cls, internal_label: str) -> Tuple[str, Optional[str]]:
        """Split an internal label back into ``(label, lang)``; ``lang`` is
        ``None`` for a label that was never partitioned by language."""
        if cls._LANG_SEP in internal_label:
            label, _, lang = internal_label.partition(cls._LANG_SEP)
            return label, lang
        return internal_label, None

    @classmethod
    def _readable(cls, internal_label: str) -> str:
        """*internal_label* as something a person can read in a log line.

        The separator is a NUL, chosen because it cannot occur in a label or
        a BCP-47 tag. That makes decomposition unambiguous and the raw key
        unreadable: logged as-is it renders as
        ``'skill:intent\\x00en-US'``, and every such line asks whoever is
        reading it to decode an implementation detail.
        """
        label, lang = cls._decompose(internal_label)
        return f"{label!r} [{lang}]" if lang else repr(label)

    @staticmethod
    def _anchor_digest(anchors: np.ndarray) -> str:
        """Content digest of a label's anchor rows (shape, dtype and bytes)."""
        arr = np.ascontiguousarray(anchors)
        h = hashlib.sha256()
        h.update(f"{arr.dtype.str}{arr.shape}".encode("ascii"))
        h.update(arr.tobytes())
        return h.hexdigest()

    def _digest_restored_rows(self) -> None:
        """Fill ``_label_digests`` for the labels the constructor restored.

        Only consolidated rows can lack a digest (every ``add()`` records
        one), so one stable grouping pass over ``self._labels`` gives each
        such label its rows in stored order, which is the order ``add()``
        wrote them in. Caller holds ``self._lock``.
        """
        self._restored_undigested = False
        if not len(self._labels):
            return
        order = np.argsort(self._labels.astype(str), kind="stable")
        sorted_labels = self._labels[order]
        starts = np.flatnonzero(
            np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
        ends = np.r_[starts[1:], len(order)]
        for start, end in zip(starts, ends):
            label = sorted_labels[start]
            if label in self._label_digests:
                continue
            self._label_digests[label] = self._anchor_digest(
                self._embeddings[order[start:end]])

    def _hash_sentences(self, sentences: List[str], k: Optional[int]) -> Optional[np.ndarray]:
        """The ``_sentence_hashes`` entry for *sentences*, or ``None`` when
        every sentence has a row of its own, or when the strategy or *k* does
        not promise that a registered sentence scores 1.0."""
        if (len(sentences) <= MAX_ENTITY_EXPANSIONS or k is not None
                or self.strategy is not PrototypeStrategy.MAX_OVER_ALL):
            return None
        return np.unique(np.fromiter((hash(s) for s in sentences), dtype=np.int64))

    def _add_anchors(self, label: str, anchors: np.ndarray,
                     hashes: Optional[np.ndarray] = None) -> int:
        """Insert already-computed, already-normalised anchor embeddings for
        *label*, replacing any existing prototypes for that label. *hashes*
        is the label's ``_sentence_hashes`` entry.

        Shared by ``add()``'s normal encode path and its cache-hit path: both
        end up with a set of anchors to store, they only differ in how those
        anchors were obtained (encode + select_anchors vs. a disk read).
        """
        n_added = len(anchors)
        digest = self._anchor_digest(anchors)
        with self._lock:
            kept = {l: h for l, h in self._sentence_hashes.items() if l != label}
            self._sentence_hashes = kept if hashes is None else {**kept, label: hashes}
            if (self._restored_undigested and label in self._label_set
                    and label not in self._label_digests):
                self._digest_restored_rows()
            if label in self._label_set and self._label_digests.get(label) == digest:
                # Replacing rows copies the whole store, so a repeat of the
                # same registration (every intent arrives on two topics) must
                # not take that path.
                LOG.debug(f"prototype store: {self._readable(label)} "
                          f"re-registered unchanged, keeping its "
                          f"{n_added} prototypes")
                return n_added
            if label in self._label_set:
                # re-registration: drop the label's rows from BOTH the
                # consolidated store and any not-yet-folded pending
                # chunk(s), independently of each other. _consolidate()
                # can fail (MemoryError) and leave _pending untouched --
                # if this branch relied on it to clear a label's old
                # pending chunk, a re-registration during/after a failed
                # consolidate would leave the OLD chunk sitting alongside
                # the new one, and scores() (which reads consolidated +
                # pending) would keep matching retired phrasing forever.
                self._consolidate()
                if len(self._labels):
                    mask = self._labels != label
                    self._embeddings = self._embeddings[mask]
                    self._labels = self._labels[mask]
                    self._recompute_derived()
                self._pending = [(c, l) for c, l in self._pending
                                  if not len(l) or l[0] != label]
                self._label_set.discard(label)
                self._label_digests.pop(label, None)
            if n_added == 0:
                self._rebuild_langs_by_label()
                return 0
            self._pending.append(
                (anchors, np.array([label] * n_added, dtype=object)))
            self._label_set.add(label)
            self._label_digests[label] = digest
            self._add_lang_of(label)
            # DEBUG: a boot makes ~1,500 of these. No store-wide total, since
            # summing every pending chunk on each one is quadratic.
            LOG.debug(f"prototype store: +{n_added} prototypes for "
                      f"{self._readable(label)} ({len(self._label_set)} labels)")
        return n_added

    def _add_lang_of(self, label: str) -> None:
        """Record *label*'s registration language in ``_langs_by_label``.

        Copy on write, like ``_rebuild_langs_by_label``: ``scores()`` reads
        the mapping without the lock, so it is replaced, never mutated. A
        registration adds one entry; rebuilding the mapping from every label
        on each one made a boot's registrations quadratic in the label count.
        """
        orig, entry_lang = self._decompose(label)
        if entry_lang is None or entry_lang in self._langs_by_label.get(orig, ()):
            return
        langs_by_label = dict(self._langs_by_label)
        langs_by_label[orig] = set(langs_by_label.get(orig, ())) | {entry_lang}
        self._langs_by_label = langs_by_label

    def add(
        self,
        model,
        label: str,
        sentences: List[str],
        k: Optional[int] = None,
        random_state: int = 42,
        *,
        cache_key: Optional[str] = None,
        lang: Optional[str] = None,
        keep: Optional[List[str]] = None,
    ) -> int:
        """Embed *sentences* and add/replace prototypes for *label*.

        ``keep`` lists normalised sentences that survive sampling. It has no
        effect while *sentences* fit under ``MAX_ENTITY_EXPANSIONS``. Above
        the cap, the kept sentences (each once, in caller order) are sampled
        down to the cap first, and the other sentences fill the remaining
        budget. The result never holds more than ``MAX_ENTITY_EXPANSIONS``
        sentences.

        ``k`` caps how many anchors the subsampling / clustering strategies
        keep; ``None`` (the default) keeps every sample so exact training
        samples always score a perfect match.

        ``cache_key`` is a hash of this registration's inputs (model id,
        model2vec version, anchor-selection parameters, raw pre-expansion
        samples -- see ``ovos_m2v_pipeline.cache.compute_cache_key``). When
        given and ``self.cache`` is set: a matching cached entry is loaded
        from disk and used in place of encoding (``model.encode()`` is never
        called); a miss falls through to the normal encode path and the
        result is persisted under *cache_key* afterwards. Callers that don't
        care about persistence (tests, offline ``build()``) simply omit it.

        ``lang`` is the registration's BCP-47 tag. When given, *label*'s
        prototypes are stored in that language's own partition (see
        :meth:`_compose`) so that ``scores(..., lang=...)`` never lets a
        different language's prototypes compete for the same query; the
        on-disk cache entry (when caching is enabled) is likewise kept
        per-language, distinct from a pre-partition cache entry for the same
        *label*. ``None`` (the default) keeps the pre-partition behaviour of
        one shared, language-agnostic label space.

        Returns the number of prototypes actually added.
        """
        if not sentences:
            return 0
        internal_label = self._compose(label, lang)
        hashes = self._hash_sentences(sentences, k)
        if self.cache is not None and cache_key is not None:
            # Prefer the live model's declared output dimension (e.g.
            # model2vec.StaticModel.dim); fall back to whatever dimension
            # the store itself already holds (existing labels or a pending
            # chunk) when the model doesn't expose one. Either way, a
            # cached entry whose dimension disagrees with what is actually
            # in play is a stale entry (e.g. the artifact behind an
            # unchanged model id was retrained in place at a different
            # dimension) -- loading it as a hit would poison the live
            # store with wrong-shape vectors that later crash
            # _consolidate()/scores() for every label, not just this one.
            expected_dim = getattr(model, "dim", None)
            if not isinstance(expected_dim, int):
                expected_dim = None
            if expected_dim is None:
                with self._lock:
                    if len(self._labels):
                        expected_dim = self._embeddings.shape[1]
                    elif self._pending:
                        expected_dim = self._pending[-1][0].shape[1]
            cached = self.cache.load(label, cache_key, lang=lang, expected_dim=expected_dim)
            if cached is not None:
                embeddings, _labels = cached
                return self._add_anchors(internal_label, embeddings, hashes)
        if len(sentences) > MAX_ENTITY_EXPANSIONS:
            # single choke point: whatever path materialized the samples
            # (entity slot-filling, padatious template expansion, inline
            # payloads), the store never ingests an unbounded batch — the
            # 2000-cap applied only on one expansion path let a real
            # deployment build a million-prototype store and OOM its cgroup
            kept_set = set(keep or ())
            kept_at, seen = [], set()
            for i, s in enumerate(sentences):
                if s in kept_set and s not in seen:
                    seen.add(s)
                    kept_at.append(i)
            kept_sel = evenly(kept_at, MAX_ENTITY_EXPANSIONS)
            rest_at = [i for i, s in enumerate(sentences) if s not in kept_set]
            rest_sel = evenly(rest_at, MAX_ENTITY_EXPANSIONS - len(kept_sel))
            LOG.warning(f"label {label!r}: {len(sentences)} samples exceed "
                        f"the ingest bound; sampling {len(kept_sel) + len(rest_sel)} "
                        f"({len(kept_sel)} kept)")
            sentences = [sentences[i] for i in sorted(kept_sel + rest_sel)]
        # Embed every sample first; the strategy decides which / how many
        # to keep as anchors at storage time. Embedding happens outside the
        # lock: it is the expensive step and touches no shared state.
        # use_multiprocessing=False: model2vec otherwise spawns
        # os.cpu_count() loky workers for batches over its threshold —
        # observed as 24 subprocesses inside a 2G service cgroup, deep swap
        # and an OOM-kill during skill loading. Static-model encoding is
        # in-process numpy; a long-lived service never wants that fan-out.
        embs = np.atleast_2d(
            model.encode(list(sentences),
                         use_multiprocessing=False)).astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = np.where(norms > 0, embs / norms, embs)
        anchors = select_anchors(
            embs, self.strategy, k=k, random_state=random_state,
        ).astype(np.float32)
        n_added = self._add_anchors(internal_label, anchors, hashes)
        if self.cache is not None and cache_key is not None and n_added:
            self.cache.save(
                label, cache_key, anchors,
                np.array([label] * n_added, dtype=object),
                lang=lang,
            )
        return n_added

    def remove(self, label: str, lang: Optional[str] = None) -> None:
        """Remove the prototypes for *label* in *lang*, or in every language
        partition when *lang* is None (and the on-disk cache entries, if
        caching is enabled -- otherwise a later restart would resurrect
        them from the stale cache)."""
        lang = standardize_lang(lang) if lang else None
        if self.cache is not None:
            self.cache.remove(label, lang)
        with self._lock:
            if lang:
                matching = {self._compose(label, lang)} & self._label_set
            else:
                matching = {l for l in self._label_set
                            if l == label or l.startswith(label + self._LANG_SEP)}
            if not matching:
                return
            self._consolidate()
            if len(self._labels):
                mask = ~np.isin(self._labels, list(matching))
                self._embeddings = self._embeddings[mask]
                self._labels = self._labels[mask]
                self._recompute_derived()
            # strip any not-yet-folded pending chunk(s) too: _consolidate()
            # may have failed (MemoryError) and left _pending untouched
            self._pending = [(c, l) for c, l in self._pending
                              if not len(l) or l[0] not in matching]
            self._label_set -= matching
            self._sentence_hashes = {l: h for l, h in self._sentence_hashes.items()
                                     if l not in matching}
            for gone in matching:
                self._label_digests.pop(gone, None)
            self._rebuild_langs_by_label()

    def remove_skill(self, skill_id: str) -> None:
        """Remove all prototypes whose label starts with ``<skill_id>:``
        (and their on-disk cache entries, if caching is enabled)."""
        if self.cache is not None:
            self.cache.remove_skill(skill_id)
        with self._lock:
            if not len(self):
                return
            self._consolidate()
            prefix = skill_id + ":"
            if len(self._labels):
                mask = np.array([not str(lbl).startswith(prefix) for lbl in self._labels])
                self._embeddings = self._embeddings[mask]
                self._labels = self._labels[mask]
                self._recompute_derived()
            # strip any not-yet-folded pending chunk(s) too: _consolidate()
            # may have failed (MemoryError) and left _pending untouched
            self._pending = [(c, l) for c, l in self._pending
                              if not len(l) or not str(l[0]).startswith(prefix)]
            remaining = (set(np.unique(self._labels)) if len(self._labels) else set())
            remaining |= {l[0] for _, l in self._pending if len(l)}
            self._label_set = remaining
            self._sentence_hashes = {l: h for l, h in self._sentence_hashes.items()
                                     if l in remaining}
            self._label_digests = {k: d for k, d in self._label_digests.items()
                                   if k in remaining}
            self._rebuild_langs_by_label()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def scores(self, query_embedding: np.ndarray,
               lang: Optional[str] = None,
               text: Optional[str] = None) -> Dict[str, float]:
        """Return the max cosine similarity per label.

        Deliberately does *not* call ``_consolidate()``: this runs on the
        bus dispatch thread for every live utterance, and a label's
        prototypes are always fully contained in either the consolidated
        store or exactly one pending chunk (``add()``/``remove()`` fold a
        label's old rows away before a re-registration appends its new
        ones), so scoring each pending chunk separately and merging the
        per-label results is equivalent to scoring the consolidated whole
        -- without ever needing the consolidation copy. Forcing that copy
        here is what wedged live matching behind a registration burst: the
        first utterance after a burst paid for the whole backlog's
        transient allocation on the dispatch thread.

        Parameters
        ----------
        query_embedding:
            Raw (unnormalised) embedding vector of shape ``(dim,)``.
        lang:
            The querying utterance's BCP-47 tag. When given, each bare label
            is resolved independently: among only the languages *that label*
            was registered under (see :meth:`add`), the one closest to
            *lang* (via ``ovos_spec_tools.language.closest_lang``, same
            dialect-fallback distance OVOS-INTENT-2 §2.2 uses elsewhere) is
            kept, so a label with a single registered dialect always keeps
            it and never loses to an unrelated label's dialect tie-break.
            Never-partitioned prototypes (``add()`` called without a
            ``lang``) are always scored. ``None`` (the default) disables the
            filter entirely, scoring every prototype regardless of the
            language it was registered under, matching the pre-partition
            behaviour.
        text:
            The utterance as registered sentences are stored (see
            ``ovos_m2v_pipeline.slots.word_sequence``). A label whose
            registration holds this sentence scores 1.0, also when the
            sentence was left out of the sample the store keeps.
        """
        with self._lock:
            if not len(self):
                return {}
            consolidated = None
            if len(self._labels):
                consolidated = (
                    self._embeddings, self._orig_labels, self._entry_langs,
                    self._entry_lang_is_none, self._orig_codes,
                    self._unique_orig_labels,
                )
            pending = list(self._pending)
            langs_by_label = self._langs_by_label
            sentence_hashes = self._sentence_hashes
        q = query_embedding.astype(np.float32)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm

        # Per-label dialect winners: one `closest_lang` call per *unique*
        # bare label already registered with a language (`langs_by_label` is
        # maintained incrementally by add()/remove()/remove_skill(), never
        # rebuilt here), not one per stored row.
        allowed_lang_by_label: Dict[str, str] = {}
        if lang is not None and langs_by_label:
            # `langs_by_label` is replaced on every change, so the cache
            # belongs to one mapping and dies with it
            cached_for, winners = self._winner_cache
            if cached_for is not langs_by_label:
                winners = {}
                self._winner_cache = (langs_by_label, winners)
            allowed_lang_by_label = winners.get(lang)
            if allowed_lang_by_label is None:
                allowed_lang_by_label = winners[lang] = {
                    label: closest_lang(lang, sorted(entry_langs))
                    for label, entry_langs in langs_by_label.items()
                }

        out: Dict[str, float] = {}

        if consolidated is not None:
            (embeddings, orig_labels, entry_langs, entry_lang_is_none,
             orig_codes, unique_orig_labels) = consolidated
            if lang is not None and allowed_lang_by_label:
                # Vectorised: gather each row's per-label winner via its
                # (mutation-time-computed) label code, no per-row Python loop.
                winner_by_code = np.array(
                    [allowed_lang_by_label.get(l) for l in unique_orig_labels],
                    dtype=object,
                )
                keep = entry_lang_is_none | (entry_langs == winner_by_code[orig_codes])
                embeddings, orig_labels = embeddings[keep], orig_labels[keep]
            if len(orig_labels):
                for lbl, score in score_labels(
                    q, embeddings, orig_labels,
                    self.strategy, top_k=self.top_k, tau=self.tau,
                ).items():
                    if lbl not in out or score > out[lbl]:
                        out[lbl] = score

        # Pending (not-yet-consolidated) chunks: each chunk was appended by
        # a single add() call, so every row in it shares one bare label and
        # one registration language -- decomposing the first row decides the
        # whole chunk, no per-row work either.
        for chunk_embeddings, chunk_labels in pending:
            if not len(chunk_labels):
                continue
            first = str(chunk_labels[0])
            if self._LANG_SEP in first:
                orig, entry_lang = self._decompose(first)
            else:
                # unpartitioned chunk: the composite IS the bare label
                # already (see _compose), nothing to decompose or rebuild.
                orig, entry_lang = first, None
            if (lang is not None and entry_lang is not None
                    and entry_lang != allowed_lang_by_label.get(orig)):
                continue
            orig_labels = (chunk_labels if entry_lang is None
                            else np.full(len(chunk_labels), orig, dtype=object))
            for lbl, score in score_labels(
                q, chunk_embeddings, orig_labels,
                self.strategy, top_k=self.top_k, tau=self.tau,
            ).items():
                if lbl not in out or score > out[lbl]:
                    out[lbl] = score

        if text is not None:
            said = hash(text)
            for label, hashes in sentence_hashes.items():
                orig, entry_lang = self._decompose(label)
                if (lang is not None and entry_lang is not None
                        and entry_lang != allowed_lang_by_label.get(orig)):
                    continue
                at = np.searchsorted(hashes, said)
                if at < len(hashes) and hashes[at] == said:
                    out[orig] = 1.0
        return out

    # ------------------------------------------------------------------
    # Bulk construction helpers (offline / testing)
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        model,
        sentences: List[str],
        labels: List[str],
        k: Optional[int] = None,
        random_state: int = 42,
        *,
        strategy: PrototypeStrategy = PrototypeStrategy.MAX_OVER_ALL,
        top_k: int = 3,
        tau: float = 0.1,
    ) -> "PrototypeIntentStore":
        """Build a store from parallel *sentences* / *labels* lists."""
        store = cls(strategy=strategy, top_k=top_k, tau=tau)
        label_to_sentences: Dict[str, List[str]] = {}
        for sent, lbl in zip(sentences, labels):
            label_to_sentences.setdefault(lbl, []).append(sent)
        for lbl, sents in label_to_sentences.items():
            store.add(model, lbl, sents, k=k, random_state=random_state)
        return store

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save to a NumPy ``.npz`` archive."""
        with self._lock:
            self._consolidate()
            np.savez(path, embeddings=self._embeddings, labels=self._labels.astype(str))
        LOG.info(
            f"Saved {len(self)} prototypes "
            f"for {len(self.unique_labels)} labels -> {path}"
        )

    @classmethod
    def load(
        cls,
        path: str,
        *,
        strategy: PrototypeStrategy = PrototypeStrategy.MAX_OVER_ALL,
        top_k: int = 3,
        tau: float = 0.1,
    ) -> "PrototypeIntentStore":
        """Load from a NumPy ``.npz`` archive."""
        data = np.load(path, allow_pickle=False)
        return cls(
            data["embeddings"].astype(np.float32), data["labels"],
            strategy=strategy, top_k=top_k, tau=tau,
        )

    # ------------------------------------------------------------------
    # Prebuilt artifact export/import (see ovos_m2v_pipeline.prebuilt)
    # ------------------------------------------------------------------

    def export(
        self,
        out_dir: Union[str, Path],
        *,
        model_id: str,
        model2vec_version: str,
        cache_keys: Optional[Dict[str, str]] = None,
        plugin_version: str = "",
    ) -> Path:
        """Export the store as a prebuilt, shareable artifact directory.

        See ``ovos_m2v_pipeline.prebuilt.export_store`` for the artifact
        layout and manifest fields. *cache_keys* maps each stored label to
        the cache key its registration would compute live (see
        ``compute_cache_key``), so a prebuilt entry is invalidated by the
        exact same conditions as the on-disk registration cache.
        """
        from ovos_m2v_pipeline.prebuilt import export_store
        return export_store(
            self, out_dir, model_id=model_id,
            model2vec_version=model2vec_version,
            cache_keys=cache_keys, plugin_version=plugin_version,
        )

    @classmethod
    def load_prebuilt(
        cls,
        path: Union[str, Path],
        *,
        model_id: str,
        model2vec_version: str,
        strategy: PrototypeStrategy = PrototypeStrategy.MAX_OVER_ALL,
        top_k: int = 3,
        tau: float = 0.1,
    ) -> Tuple[Optional["PrototypeIntentStore"], Dict[str, str], str]:
        """Load a prebuilt artifact, verifying it against the live model.

        Returns ``(store_or_None, cache_keys, reason)``. ``store`` is
        ``None`` when the artifact's manifest disagrees with the running
        model (id, model2vec version, or embedding dimension) -- the
        caller falls back to encoding from scratch in that case. *reason*
        is a human-readable string for logging, always set (also on
        success, e.g. "ok").
        """
        from ovos_m2v_pipeline.prebuilt import load_prebuilt_store
        return load_prebuilt_store(
            path, model_id=model_id, model2vec_version=model2vec_version,
            strategy=strategy, top_k=top_k, tau=tau,
        )
