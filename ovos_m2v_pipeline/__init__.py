import threading
from pathlib import Path
from typing import Any, List, Optional, Union, Dict, Tuple, Set
from ovos_bus_client.client import MessageBusClient
from ovos_config.config import Configuration
from ovos_plugin_manager.templates.pipeline import ConfidenceMatcherPipeline
from ovos_config.locations import get_xdg_data_save_path
from ovos_utils.fakebus import FakeBus
from ovos_utils.log import LOG
from ovos_m2v_pipeline.cache import PrototypeCache, compute_cache_key  # noqa: F401
from ovos_m2v_pipeline.renames import RENAMED_LABELS  # noqa: F401
from ovos_m2v_pipeline.strategies import (  # noqa: F401
    PrototypeStrategy,
    score_labels,
    select_anchors,
)
from ovos_m2v_pipeline.slots import (  # noqa: F401
    MAX_ENTITY_EXPANSIONS,
    drop_free_slots,
    expand_entities,
)
from ovos_m2v_pipeline.model import (  # noqa: F401
    DEFAULT_MODELS,
    DEFAULT_MULTILINGUAL,
    INT8_DEFAULT_REPOS,
    ModelMixin,
    _load_labels_manifest,
    _resolve_model_id,
    clear_shared_models,
    load_shared_model,
    shared_model_stats,
)
from ovos_m2v_pipeline.store import PrototypeIntentStore
from ovos_m2v_pipeline.registration import RegistrationMixin
from ovos_m2v_pipeline.intent4 import Intent4Mixin
from ovos_m2v_pipeline.matching import DEFAULT_CONF, MatchingMixin  # noqa: F401


# Default ``label_map`` layer: model label -> (skill_id, canonical_label).
# These are the built-in OCP / common-query / stop remaps that predate the
# `label_map` config option; they stay wired unconditionally unless a model
# manifest or user config overrides the same key. Values are ``(skill_id,
# canonical_label)`` tuples (rather than a single ``skill_id:label`` string)
# because the canonical labels here do not live in the `skill_id:intent`
# namespace themselves.
_SPECIAL_LABEL_MAP: Dict[str, Tuple[str, str]] = {
    "ocp:play": ("ovos.common_play", "ovos.common_play.play_search"),
    "common_query:common_query": ("common_query.openvoiceos", "common_query.question"),
    "stop:stop": ("stop.openvoiceos", "mycroft.stop"),
}


class Model2VecIntentPipeline(ModelMixin, RegistrationMixin, Intent4Mixin,
                              MatchingMixin, ConfidenceMatcherPipeline):
    """A pipeline that integrates Model2Vec with OVOS for intent matching.

    Two operating modes are supported via ``config["mode"]``:

    ``"classifier"`` (default)
        Loads a ``StaticModelPipeline`` (embedding model + trained linear
        classifier head).  Scores are softmax probabilities.

    ``"prototype"``
        Loads a bare ``StaticModel`` (embeddings only, **no training step**).
        At runtime, builds a ``PrototypeIntentStore`` from the example
        utterances supplied by Padatious intent registrations.  Scores are
        cosine similarities.

        Padatious ``.intent`` files are read directly when
        ``padatious:register_intent`` fires; the file path is taken from
        ``message.data["file_name"]``.  Adapt intents are tracked by label
        name only and are not matched in prototype mode.

    The two score scales are not comparable, so the confidence tiers default
    differently per mode (``DEFAULT_CONF``): 0.7 / 0.5 / 0.15 for a softmax
    probability, 0.85 / 0.7 / 0.56 for a cosine. A configured ``conf_high``,
    ``conf_medium`` or ``conf_low`` overrides the default in either mode.

    ``revision`` : str, optional (default: ``None``)
        Git revision (commit SHA, branch, or tag) to pin the Hugging Face
        Hub model to, passed through to ``from_pretrained``. Unset loads
        whatever revision the Hub currently resolves as latest.

    ``subfolder`` : str, optional (default: ``"int8"`` for the repos in
        `INT8_DEFAULT_REPOS` with no ``revision`` set, else ``None``)
        Folder of the ``model`` repo (or local directory) holding the model
        to load, e.g. ``"int8"`` or ``"fp16"`` for the smaller copies a repo
        ships beside the default one; ``""`` is the root. Only that folder's
        model files are downloaded; unset, only the files at the repo root are.
        A ``models`` entry of the form ``{"model": ..., "subfolder": ...}``
        sets the folder for its language and takes precedence over this key.

    ``low_tier`` : str, default ``"prototype"`` (classifier mode only)
        Which engine answers ``ovos-m2v-pipeline-low``. ``"prototype"``:
        the ``-high`` and ``-medium`` tiers run the trained classifier and
        the ``-low`` tier runs prototype mode, built at boot from the
        loaded skills' own templates, on the same embedding model. This
        is the default-pipeline layout: a skill the model was trained on
        is answered by the head, any other skill by its templates, one
        model in memory. ``"classifier"``: the ``-low`` tier runs the head
        at ``conf_low``, as before. The prototype stage reads
        ``low_prototype`` (a dict of prototype-mode keys, ``ignore_intents``
        included; the classifier's ``ignore_intents`` are always denied).

    The embedding model is loaded once per process and per resolved model
    path (``load_shared_model``): every instance that names the same model,
    in either mode, holds the one ``StaticModel`` object.

    Configuration keys (prototype mode)
    ------------------------------------
    ``prototype_k`` : int, optional (default: unlimited)
        Maximum number of prototype embeddings kept per label (used by the
        strategies that subsample / cluster — see ``prototype_strategy``).
        Unset (the default) keeps every registered sample as an anchor so
        that an exact training sample always scores a perfect match;
        set an integer to cap memory at the cost of recall.
    ``prototype_strategy`` : str, default ``"max_over_all"``
        One of the ``PrototypeStrategy`` values
        (``mean_centroid`` / ``medoid`` / ``max_over_all`` / ``top_k_mean`` /
        ``farthest_point`` / ``kmeans_centers`` / ``softmax_weighted``).
    ``prototype_top_k`` : int, default 3
        K for ``top_k_mean``.
    ``prototype_tau`` : float, default 0.1
        Softmax temperature for ``softmax_weighted``.
    """

    def __init__(self, bus: Optional[Union[MessageBusClient, FakeBus]] = None,
                 config: Optional[Dict] = None):
        config = config or Configuration().get('intents', {}).get("ovos_m2v_pipeline") or dict()
        super().__init__(bus, config)
        lang = Configuration().get("lang", "en-us")
        model_path = _resolve_model_id(self.config, lang)
        subfolder = self.config.get("subfolder")
        if isinstance(model_path, dict):
            # a `models` entry naming its own folder, such as one language's cut of a repo
            if model_path.get("subfolder") is not None:
                subfolder = model_path["subfolder"]
            model_path = model_path.get("model")
        if not model_path:
            raise FileNotFoundError("'model' not set in configuration for ovos_m2v_pipeline")
        #: `subfolder` came from `INT8_DEFAULT_REPOS`, not from the config
        self._int8_default: bool = (subfolder is None and self.config.get("revision") is None
                                    and model_path in INT8_DEFAULT_REPOS)
        if self._int8_default:
            subfolder = "int8"
        #: the folder to load, without surrounding slashes; `None` for the root
        self._subfolder: Optional[str] = (subfolder or "").strip("/") or None

        self.intents: set = set()
        self.ignore_labels: List[str] = self.config.get("ignore_intents") or []
        #: Merged `label_map` layers: built-in defaults < model manifest
        #: (`labels.json`, when the loaded model ships one) < user config.
        #: Consumed by `_apply_special_label_map` to turn a raw model label
        #: into `(skill_id, canonical_label)`.
        manifest = _load_labels_manifest(model_path, self._subfolder)
        if not manifest and self._int8_default:
            # int8/labels.json is the root's, and only the root may be cached yet
            manifest = _load_labels_manifest(model_path, None)
        manifest_map = {k: v for k, v in manifest.items() if k != "valid_labels"}
        user_map = self.config.get("label_map") or {}
        self.label_map: Dict[str, Any] = {**_SPECIAL_LABEL_MAP, **manifest_map, **user_map}
        #: Allow-list of raw model labels eligible to match in classifier mode
        #: (`_match_classifier`), checked BEFORE `label_map` resolution
        #: (pre-mapping): a manifest's `valid_labels` describes the model's
        #: label vocabulary, not the post-map bus topics. `None` disables the
        #: allow-list check. Not consulted in prototype mode
        #: (`_match_prototype`): the prototype store is itself the allow-list,
        #: since it only ever holds runtime-registered labels.
        self.valid_labels: Optional[List[str]] = self.config.get("valid_labels")
        if self.valid_labels is None:
            manifest_valid = manifest.get("valid_labels")
            if isinstance(manifest_valid, list):
                self.valid_labels = manifest_valid
        self._syncing = False
        #: OVOS-INTENT-4 §7 entity value sets, keyed by the owning skill_id
        #: (§8.3 targets (skill_id, entity_name, lang)): one skill's entity
        #: never fills or removes another skill's.
        # skill_id -> lang -> entity name -> values. INTENT-4 §8.1 keys an
        # entity on (session_id, skill_id, entity_name, lang), so one
        # language's values never stand in for another's.
        self.entities: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
        #: OVOS-INTENT-4 §8.5 disabled labels, keyed by the session_id the
        #: disable arrived under: the definition stays registered, the label
        #: is only excluded from match candidacy for that session.
        self._disabled: Dict[str, Set[str]] = {}
        #: OVOS-CONTEXT-1 §6/§6.1 gating declarations per registered label,
        #: keyed by label -> (requires_context, excludes_context). Each list
        #: holds bare-string keys or ``{"key", "scope"}`` mappings and is
        #: evaluated at match time via ``gate_satisfied``.
        self._context_gates: Dict[str, Tuple[list, list]] = {}
        #: Suppression phrases (OVOS-INTENT-2 §4.3, delivered as the
        #: OVOS-INTENT-4 §6.1 ``blacklist``), keyed by intent label, then by
        #: the registration's language (``None`` when it named none). Each
        #: phrase is stored in ``_word_sequence`` form. A registration with no
        #: phrases still records its language, so an utterance in that
        #: language never borrows a sibling dialect's phrases.
        self.excluded_keywords: Dict[str, Dict[Optional[str], List[str]]] = {}
        #: Required keywords (OVOS-INTENT-2 §4.5, delivered as the
        #: OVOS-INTENT-4 §6.1 ``required_keywords``), stored exactly as
        #: ``excluded_keywords``. An intent whose keyword set for the
        #: utterance language is not empty matches only when one occurs.
        self.required_keywords: Dict[str, Dict[Optional[str], List[str]]] = {}
        #: Declared slot names per registered label (OVOS-CONTEXT-1 §7),
        #: parsed from the label's original template samples before entity
        #: expansion rewrites ``{slot}`` placeholders into concrete values.
        #: Used to fill declared slots from live intent context independently
        #: of ``requires_context`` (which gates the match, not the fill).
        self._intent_slots: Dict[str, List[str]] = {}
        #: OVOS-INTENT-1 §5.6 declared slot types per label, ``{slot: type}``,
        #: read from the ``{type:name}`` prefixes of the original samples and
        #: from a ``slot_types`` payload (ovos-workshop strips the prefix
        #: and sends the declaration beside the bare samples).
        self._intent_slot_types: Dict[str, Dict[str, str]] = {}
        #: Relative position (0..1) of each declared slot in its templates,
        #: averaged over the samples that name it; picks the nearest map
        #: entry when several entries share the slot's type.
        self._intent_slot_positions: Dict[str, Dict[str, float]] = {}
        # slot -> the literal words a template puts right before it
        self._intent_slot_anchors: Dict[str, Dict[str, set]] = {}
        #: skill_ids that already triggered the frozen-classifier INTENT-4
        #: warning (see ``_handle_intent4_register_template``), so the
        #: warning logs once per skill rather than once per template.
        self._intent4_frozen_warned: set = set()
        #: model labels for which the colon-less `label_map` target warning
        #: has already been logged, so it logs once per label rather than
        #: once per match (mirrors `_intent4_frozen_warned`).
        self._label_map_warned: set = set()

        mode = self.config.get("mode", "classifier")
        self._mode = mode
        self._model_path = model_path
        #: guards `self.model` (assigned exactly once, by `_load_model_now`)
        #: and `self._pending_additions` (mutated from bus-handler threads
        #: before the model exists, and drained once it does).
        self._model_lock = threading.RLock()
        self.model = None
        self._model_load_thread: Optional[threading.Thread] = None
        self._warmup_logged = False
        #: consecutive failed load attempts, and the monotonic time (if any)
        #: before which a new attempt should not be started -- see
        #: `_MODEL_LOAD_RETRY_BASE_S` / `_MODEL_LOAD_RETRY_CAP_S`.
        self._model_load_failures: int = 0
        self._model_load_retry_at: Optional[float] = None
        #: registrations that arrived before the model finished loading:
        #: (label, sentences, k, cache_key, lang) tuples, encoded exactly
        #: once by `_flush_pending_additions` when the deferred load
        #: completes.
        self._pending_additions: List[Tuple[str, List[str], Optional[int], Optional[str], Optional[str]]] = []
        # The content of the last registration applied per (label, lang), so
        # the second copy of a dual-emitted intent (ovos-workshop sends every
        # intent on the legacy topic and on OVOS-INTENT-4 with the same
        # samples) is recognised before it is expanded, keyed, read from the
        # prototype cache and compared. Removal paths drop the entries (see
        # _forget_pending / _forget_pending_skill).
        self._applied_registrations: Dict[Tuple[str, Optional[str]], Tuple[Any, str]] = {}
        # guards the ledger; notified whenever an entry stops being "applying"
        self._applied_lock = threading.Condition()
        # claims of one (label, lang) whose store write is not finished yet
        self._registrations_in_flight: Dict[Tuple[str, Optional[str]], int] = {}
        #: how long a match call waits for a cold-start model load before
        #: giving up on THIS utterance and warming up in the background.
        self._model_load_budget: float = float(self.config.get("model_load_budget", 0.5))
        preload = bool(self.config.get("preload_model", False))

        if mode == "prototype":
            self._prototype_k: Optional[int] = self.config.get("prototype_k")
            self._prototype_strategy: PrototypeStrategy = PrototypeStrategy(
                self.config.get("prototype_strategy",
                                PrototypeStrategy.MAX_OVER_ALL.value)
            )
            self._prototype_top_k: int = self.config.get("prototype_top_k", 3)
            self._prototype_tau: float = self.config.get("prototype_tau", 0.1)

            #: boot-time persistence for add()'s encode step (see
            #: ovos_m2v_pipeline.cache): each registration's inputs (model
            #: id, model2vec version, anchor-selection params, raw samples)
            #: hash to a cache key, so an unchanged registration across
            #: restarts loads its embeddings from disk instead of
            #: re-encoding. `prototype_cache: false` disables it outright.
            self._model_id = f"{model_path}/{self._subfolder}" if self._subfolder else model_path
            import model2vec
            self._model2vec_version = getattr(model2vec, "__version__", "")
            self._prototype_cache_enabled: bool = bool(
                self.config.get("prototype_cache", True))
            cache = None
            if self._prototype_cache_enabled:
                cache_dir = self.config.get("prototype_cache_dir") or str(
                    Path(get_xdg_data_save_path()) / "m2v_prototypes")
                cache = PrototypeCache(Path(cache_dir))

            self.prototype_store: Optional[PrototypeIntentStore] = PrototypeIntentStore(
                strategy=self._prototype_strategy,
                top_k=self._prototype_top_k,
                tau=self._prototype_tau,
                cache=cache,
            )

            #: label -> cache key recorded by a loaded prebuilt artifact (see
            #: ``prebuilt_prototypes`` below); a live registration whose own
            #: computed cache key matches skips the encoder entirely, since
            #: the artifact already carries that label's centroids.
            self._prebuilt_cache_keys: Dict[str, str] = {}
            #: True from construction until `_validate_prebuilt_dim` has run
            #: against the real, loaded model -- see that method. A
            #: registration's prebuilt-cache-key fast path is only trusted
            #: once this is True, so registrations that arrive before the
            #: model loads buffer and re-encode normally instead of risking
            #: a dimension-mismatched artifact.
            self._prebuilt_validated: bool = False
            #: True while a prebuilt store is loaded but not yet validated
            #: against the real model dimension (see `_validate_prebuilt_dim`).
            self._prebuilt_active: bool = False
            #: the artifact loaded from `prebuilt_prototypes`, held aside --
            #: never installed as `self.prototype_store` directly. The live
            #: store is the registration allow-list (see `_match_prototype`)
            #: and must start exactly as empty as it would with no prebuilt
            #: artifact at all; `_install_prebuilt_label` copies one label's
            #: rows across only once a live registration actually earns them.
            self._prebuilt_store: Optional[PrototypeIntentStore] = None
            prebuilt_path = self.config.get("prebuilt_prototypes")
            if prebuilt_path:
                from ovos_m2v_pipeline.prebuilt import load_prebuilt_store
                prebuilt_store, prebuilt_keys, reason = load_prebuilt_store(
                    prebuilt_path, model_id=self._model_id,
                    model2vec_version=self._model2vec_version,
                    strategy=self._prototype_strategy,
                    top_k=self._prototype_top_k, tau=self._prototype_tau,
                )
                if prebuilt_store is not None:
                    self._prebuilt_store = prebuilt_store
                    self._prebuilt_cache_keys = prebuilt_keys
                    self._prebuilt_active = True
                    LOG.info(f"prebuilt prototypes loaded from "
                             f"'{prebuilt_path}': {reason}")
                else:
                    LOG.warning(f"prebuilt prototypes at '{prebuilt_path}' "
                                f"not used: {reason}")

            self.bus.on("mycroft.ready", self._handle_ready_prototype)
            # Legacy registration topics (kept alongside OVOS-INTENT-4).
            self.bus.on("padatious:register_intent", self._handle_register_padatious)
            self.bus.on("register_intent", self._handle_register_adapt)
            self.bus.on("detach_intent", self._handle_detach_intent)
            self.bus.on("detach_skill", self._handle_detach_skill)
            # OVOS-INTENT-4 registration topics. m2v matches on example
            # utterances, so it is a TEMPLATE-style engine: it consumes
            # `ovos.intent.register.template` (§6) and NOT
            # `ovos.intent.register.keyword` (§11).
            self._wire_intent4_handlers()

            LOG.info(
                f"Registered Model2VecIntents pipeline (prototype mode) "
                f"with model: '{model_path}' (model load deferred until first use)"
            )
        else:
            self.prototype_store = None
            #: the prototype stage behind `match_low` (see `low_tier`)
            self._low_prototype: Optional["Model2VecPrototypePipeline"] = None
            low_tier = self.config.get("low_tier", "prototype")
            if low_tier not in ("prototype", "classifier"):
                raise ValueError(f"low_tier must be 'prototype' or "
                                 f"'classifier', not {low_tier!r}")
            if low_tier == "prototype":
                proto_cfg: Dict[str, Any] = dict(self.config.get("low_prototype") or {})
                discarded = proto_cfg.get("model")
                proto_cfg["model"] = self._model_path_config()
                if discarded and discarded != proto_cfg["model"]:
                    # the point of this stage is the model the head already
                    # holds; a second model here would load a second time
                    LOG.warning(
                        f"low_prototype.model {discarded!r} is discarded: the "
                        f"-low prototype stage always runs on this plugin's "
                        f"own model, {proto_cfg['model']!r}. Give the "
                        f"standalone ovos-m2v-prototype-pipeline its own "
                        f"model to run a different one.")
                if "revision" in self.config and "revision" not in proto_cfg:
                    proto_cfg["revision"] = self.config["revision"]
                discarded = proto_cfg.pop("subfolder", None)
                if discarded is not None and (discarded.strip("/") or None) != self._subfolder:
                    LOG.warning(
                        f"low_prototype.subfolder {discarded!r} is discarded: the "
                        f"-low prototype stage always loads this plugin's own "
                        f"folder, {self._subfolder or ''!r}.")
                if not self._int8_default:
                    # left unset, the stage takes the same int8 default and its offline fallback
                    proto_cfg["subfolder"] = self._subfolder or ""
                proto_cfg["ignore_intents"] = sorted(
                    set(proto_cfg.get("ignore_intents") or []) | set(self.ignore_labels))
                self._low_prototype = Model2VecPrototypePipeline(self.bus, proto_cfg)

            # Register event handlers for intent synchronization
            self.bus.on("mycroft.ready", self.handle_sync_intents)
            self.bus.on("padatious:register_intent", self.handle_sync_intents)
            self.bus.on("register_intent", self.handle_sync_intents)
            self.bus.on("detach_intent", self.handle_sync_intents)
            self.bus.on("detach_skill", self.handle_sync_intents)
            # OVOS-INTENT-4 registration topics. In classifier mode the model
            # is frozen, so registrations only (de)gate which trained classes
            # are eligible — exactly like the legacy manifest sync above.
            self._wire_intent4_handlers()

            LOG.info(
                f"Registered Model2VecIntents pipeline with model: '{model_path}' "
                f"(model load deferred until first use)"
            )

            # Seed the intent allowlist from skills loaded before this pipeline.
            # Bus events keep it in sync for skills that load/unload later.
            self._initial_intent_sync()

        if preload:
            self._ensure_model(background_ok=False)


class Model2VecPrototypePipeline(Model2VecIntentPipeline):
    """Prototype-mode Model2Vec pipeline exposed as a standalone OVOS plugin.

    Identical to ``Model2VecIntentPipeline`` with ``mode`` forced to
    ``"prototype"``.  Configuration is read from
    ``intents.ovos-m2v-prototype-pipeline``, the section
    ``OVOSPipelineFactory`` passes, and falls back to
    ``intents.ovos_m2v_prototype_pipeline`` when that section is empty, so
    it can coexist with the classifier plugin in the same OVOS instance.
    A section with neither ``model`` nor ``models`` takes ``model``,
    ``models``, ``revision`` and ``subfolder`` from the classifier plugin's
    section, so both plugins run on the one trained model already in memory.

    Example ``mycroft.conf``::

        "intents": {
            "ovos-m2v-pipeline": {
                "model": "OpenVoiceOS/ovos-m2v-intents-multilingual"
            },
            "ovos-m2v-prototype-pipeline": {
                "prototype_k": 5
            }
        }

    When both plugins run, put each classifier tier BEFORE the prototype
    tier of the same name in the pipeline (``ovos-m2v-pipeline-high``,
    ``ovos-m2v-prototype-pipeline-high``, ``ovos-m2v-pipeline-medium``,
    ``ovos-m2v-prototype-pipeline-medium``, ...). The prototype store holds
    only the labels registered at runtime; for an utterance whose label the
    classifier was trained on, the nearest prototype is always some other
    label, and a prototype stage placed first claims it before the
    classifier can answer (T-1621: 7 of 117 alerts handler tests and 6 of
    53 volume golden rows lost with the prototype tiers first). Deny-list
    the classifier's trained labels in this plugin's ``ignore_intents`` so
    each label is served by one engine.
    """

    def __init__(
        self,
        bus: Optional[Union[MessageBusClient, FakeBus]] = None,
        config: Optional[Dict] = None,
    ) -> None:
        # OVOSPipelineFactory passes ``intents.ovos-m2v-prototype-pipeline``,
        # or an empty dict when that section is absent
        intents = Configuration().get("intents", {})
        config = dict(config or intents.get("ovos_m2v_prototype_pipeline") or {})
        if "model" not in config and "models" not in config:
            # one model in memory: embed with the classifier plugin's model
            classifier = intents.get("ovos-m2v-pipeline") or intents.get("ovos_m2v_pipeline") or {}
            for key in ("model", "models", "revision", "subfolder"):
                if key in classifier:
                    config.setdefault(key, classifier[key])
        config["mode"] = "prototype"
        super().__init__(bus, config)
