import json
import threading
import time
from importlib.util import find_spec
from pathlib import Path
import numpy as np
from typing import Any, List, Optional, Union, Dict
from model2vec.inference import StaticModelPipeline
from model2vec.inference.mlp import Activation, Layer, MLPHead
from model2vec.persistence.datamodels import FOLDER_LAYOUTS
from safetensors.numpy import load_file
from ovos_utils.log import LOG

#: retry backoff for a deferred model load that raised: starts at 30s
#: and doubles on each consecutive failure, capped at 15 minutes, so a
#: transient network blip retries soon while a persistently broken
#: model id (bad repo, no network at all) does not re-attempt the load
#: on every single utterance.
_MODEL_LOAD_RETRY_BASE_S = 30.0
_MODEL_LOAD_RETRY_CAP_S = 15 * 60.0

#: Bound on the single "is the cached snapshot still current" Hub call in
#: `_resolve_model_revision`. A blackholed or slow Hub must not block boot
#: for the minutes that `huggingface_hub`'s own per-file connect/backoff
#: would otherwise take -- this is a single request, so the whole probe
#: costs at most this long.
_HUB_REVISION_PROBE_TIMEOUT_S = 5.0

#: Built-in per-language default model, keyed by primary lang subtag
#: (e.g. ``"en"`` from ``"en-US"``). Empty: `DEFAULT_MULTILINGUAL` is the
#: default for every language. `OpenVoiceOS/ovos-m2v-intents-en` is an
#: English-only alternative, selectable via `config["models"]`.
DEFAULT_MODELS: Dict[str, str] = {}

#: Default model for every language without a `DEFAULT_MODELS` entry
#: (and without a `config["models"]` override) -- i.e. every language.
DEFAULT_MULTILINGUAL = "OpenVoiceOS/ovos-m2v-intents-multilingual"

#: Repos whose current revision ships an ``int8/`` copy that scores as its
#: float32 root. Unless `config["subfolder"]` is set (``""`` loads the root)
#: or a `config["revision"]` pins a commit, these load from ``int8/``; a
#: cached snapshot without that folder, used offline, loads its root.
INT8_DEFAULT_REPOS = frozenset({DEFAULT_MULTILINGUAL, "OpenVoiceOS/ovos-m2v-intents-en"})

#: The files of one model folder: every layout model2vec loads (its own and
#: the sentence-transformers ones), plus the classifier head and the label
#: manifest. A Hub repo can carry several models (the default at the root,
#: smaller copies such as ``fp16/`` and ``int8/`` in subfolders), and a
#: download fetches only the chosen folder. Explicit names, because an
#: fnmatch ``*`` also matches ``/``.
_MODEL_FILES = tuple(sorted(
    {path.as_posix() for layout in FOLDER_LAYOUTS
     for path in (layout.config, layout.embeddings, layout.tokenizer)}
    | {"head.safetensors", "pipeline.skops", "labels.json", "modules.json",
       "README.md"}))


def _model_allow_patterns(subfolder: Optional[str]) -> List[str]:
    """``allow_patterns`` restricting a snapshot to one model folder."""
    if not subfolder:
        return list(_MODEL_FILES)
    return [f"{subfolder}/{name}" for name in _MODEL_FILES]

#: One embedding model per resolved model path for the whole process. Every
#: plugin instance that names the same model (the classifier plugin, its
#: `-low` prototype stage, the standalone prototype plugin, an ovoscope
#: dual boot) shares the one `StaticModel` object; the classifier head is
#: the only thing a classifier holds beside it. The key is the path
#: `_resolve_model_revision` returns, so a repo id pinned to another
#: revision, another ``subfolder``, or a different local directory, is a
#: different entry.
#: Each entry is ``{"pipeline": StaticModelPipeline | None,
#: "embedding": StaticModel}``.
_SHARED_MODELS: Dict[str, Dict[str, Any]] = {}
_SHARED_MODELS_LOCK = threading.Lock()
#: how many embedding matrices were loaded from disk and kept; a second
#: consumer of a cached path adds nothing to this
_SHARED_MODEL_LOADS: int = 0


def load_shared_model(model_path: str, mode: str) -> Any:
    """Return the process-wide model object for ``model_path`` in ``mode``.

    ``"classifier"`` returns the ``StaticModelPipeline`` (embedding plus
    head); ``"prototype"`` returns the bare ``StaticModel``. Both answers
    for one path hold the same embedding object: when the prototype path
    loaded first, the classifier reads only its head from disk and wraps
    the embedding already in memory; when the classifier loaded first,
    the prototype answer is its ``.model``. A load that fails caches
    nothing, so the caller's retry accounting stays as it is.
    """
    global _SHARED_MODEL_LOADS
    with _SHARED_MODELS_LOCK:
        entry = _SHARED_MODELS.get(model_path)
        if mode == "prototype":
            if entry is not None:
                return entry["embedding"]
            from model2vec import StaticModel
            embedding = StaticModel.from_pretrained(model_path)
            _SHARED_MODELS[model_path] = {"pipeline": None, "embedding": embedding}
            _SHARED_MODEL_LOADS += 1
            LOG.info(f"Loaded embedding model '{model_path}' "
                     f"({_SHARED_MODEL_LOADS} in memory)")
            return embedding
        if entry is not None and entry["pipeline"] is not None:
            return entry["pipeline"]
        if entry is not None:
            pipeline = _classifier_on(entry["embedding"], model_path)
            entry["pipeline"] = pipeline
            LOG.info(f"Loaded classifier head of '{model_path}' onto the "
                     f"embedding in memory")
        else:
            pipeline = _load_whole_classifier(model_path)
            _SHARED_MODELS[model_path] = {"pipeline": pipeline,
                                          "embedding": pipeline.model}
            _SHARED_MODEL_LOADS += 1
            LOG.info(f"Loaded classifier model '{model_path}' "
                     f"({_SHARED_MODEL_LOADS} in memory)")
        return pipeline


def _load_whole_classifier(model_path: str) -> StaticModelPipeline:
    """Load embedding and head together. A legacy ``pipeline.skops`` head
    without the ``legacy`` extra raises an ``ImportError`` that names it."""
    try:
        return StaticModelPipeline.from_pretrained(model_path)
    except ImportError as e:
        missing = [dist for dist, module in (("scikit-learn", "sklearn"), ("skops", "skops"))
                   if find_spec(module) is None]
        if not missing or not (Path(model_path) / "pipeline.skops").is_file():
            raise
        raise ImportError(
            f"The classifier head of '{model_path}' is in the legacy "
            f"`pipeline.skops` format, which needs {' and '.join(missing)}. "
            f"Install the extra: `pip install \"ovos-m2v-pipeline[legacy]\"`, "
            f"or use a model that has a `head.safetensors` file.") from e


def _classifier_on(embedding: Any, model_path: str) -> StaticModelPipeline:
    """Read the classifier head of ``model_path`` and put it on ``embedding``.

    ``StaticModelPipeline.from_pretrained`` always loads a second embedding
    with the tokenizer, which doubles peak memory. The head layout is the
    one model2vec's own ``_load_pipeline`` reads: ``head.safetensors`` plus
    ``head_config`` in ``config.json``. A legacy ``pipeline.skops`` head, or
    a path that is not a local directory, has no head-only reader: it loads
    whole and its own embedding is dropped for the shared one.
    """
    head_path = Path(model_path) / "head.safetensors"
    if not head_path.is_file():
        pipeline = _load_whole_classifier(model_path)
        pipeline.model = embedding
        return pipeline
    head_config = embedding.config.get("head_config", {})
    tensors = load_file(head_path)
    layers = [Layer(weight=tensors[f"head.{i}.weight"], bias=tensors[f"head.{i}.bias"])
              for i in range(head_config.get("n_layers", 0))]
    classes = head_config.get("classes")
    head = MLPHead(layers=layers,
                   activation=Activation(head_config.get("activation", Activation.IDENTITY.value)),
                   classes=np.asarray(classes) if classes is not None else None)
    return StaticModelPipeline(embedding, head)


def shared_model_stats() -> Dict[str, int]:
    """``{"models": cached paths, "loads": embeddings loaded and kept}``."""
    with _SHARED_MODELS_LOCK:
        return {"models": len(_SHARED_MODELS), "loads": _SHARED_MODEL_LOADS}


def clear_shared_models() -> None:
    """Forget every cached model. For tests; a running service never needs it."""
    global _SHARED_MODEL_LOADS
    with _SHARED_MODELS_LOCK:
        _SHARED_MODELS.clear()
        _SHARED_MODEL_LOADS = 0


def _resolve_model_id(config: Dict, lang: str) -> Union[str, Dict[str, str]]:
    """Resolve the Model2Vec repo id to load for *lang*.

    Resolution order (highest priority first):

    1. ``config["model"]`` -- an explicit single-model override, unchanged
       from before this per-language roster existed.
    2. ``config["models"]`` -- a ``{locale_or_lang: repo_id}`` map, matched
       first against the full locale (``"pt-BR"``) then against the primary
       subtag (``"pt"``); keys are matched case-insensitively. A value may
       also be ``{"model": repo_id, "subfolder": folder}``, returned as is.
    3. `DEFAULT_MODELS`, matched against the primary subtag.
    4. `DEFAULT_MULTILINGUAL`.

    There is no fallback to the deprecated
    ``Jarbas/ovos-model2vec-intents-distiluse-base-multilingual-cased-v2``
    default: callers that relied on it must now set ``config["model"]``
    explicitly.
    """
    if "model" in config:
        # Explicitly set (including an explicit empty string, which the
        # caller treats as "no model configured" and raises on): never
        # overridden by a per-language default.
        return config["model"]

    lang = (lang or "en-US").lower()
    primary = lang.split("-")[0]

    models_cfg = {str(k).lower(): v for k, v in (config.get("models") or {}).items()}
    if lang in models_cfg:
        return models_cfg[lang]
    if primary in models_cfg:
        return models_cfg[primary]

    if primary in DEFAULT_MODELS:
        return DEFAULT_MODELS[primary]
    return DEFAULT_MULTILINGUAL


def _load_labels_manifest(model_path: str,
                          subfolder: Optional[str] = None) -> Dict[str, Any]:
    """Load the optional ``labels.json`` a trained model ships alongside it.

    A classifier's label head is frozen at train time, so which bus intents
    its labels denote is a property of the model, not the plugin. When a
    model directory (local path or the local HF hub cache) carries a
    ``labels.json`` manifest, it is used as the *model* layer of the
    ``label_map`` / ``valid_labels`` config, between the built-in defaults
    and the user's own config.

    ``labels.json`` has the same shape as the ``label_map`` config value
    (model label -> ``skill_id:intent`` string), plus an optional
    ``"valid_labels"`` list key. It is read from the folder the model loads
    from: ``subfolder`` of the repo or directory when set.

    This is called from ``__init__``, on the critical path of constructing
    the pipeline, so it must never touch the network: for a hub id it only
    consults the local HF cache (``local_files_only=True``), riding the
    same cache the model's own weights were already fetched into. A model
    not yet cached locally, or one with no manifest, is silently treated as
    having none - it is not a reason to fetch anything here.

    Never raises: a missing, corrupt, or unreadable manifest is logged
    (debug for "not present locally", warning for "present but unreadable")
    and ignored, and matching falls back to the built-in defaults / user
    config.
    """
    try:
        local_dir = Path(model_path)
        if local_dir.exists():
            manifest_path = local_dir / (subfolder or "") / "labels.json"
            if not manifest_path.exists():
                return {}
            raw = manifest_path.read_text(encoding="utf-8")
        else:
            import huggingface_hub

            try:
                cached = huggingface_hub.hf_hub_download(
                    model_path, "labels.json", subfolder=subfolder,
                    local_files_only=True
                )
            except (huggingface_hub.errors.LocalEntryNotFoundError,
                     huggingface_hub.errors.EntryNotFoundError,
                     OSError, ValueError):
                # No manifest in the local cache (model not yet cached, no
                # labels.json shipped, or repo id unknown offline) - never
                # reach out to the network to find out; the manifest is
                # optional and, once the model itself is fetched by whatever
                # downloads it, labels.json rides the same cache entry.
                LOG.debug(f"Model2Vec: no local labels.json cached for "
                          f"'{model_path}'")
                return {}
            raw = Path(cached).read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError) as e:
        LOG.warning(f"Model2Vec: failed to load labels.json manifest for "
                    f"'{model_path}': {e}")
        return {}
    if not isinstance(data, dict):
        LOG.warning(f"Model2Vec: labels.json manifest for '{model_path}' is "
                    f"not a JSON object, ignoring")
        return {}
    return data


class ModelMixin:
    """Model resolution, snapshot lookup and lazy load."""

    def _cached_snapshot_if_current(self, repo_id: str) -> Optional[str]:
        """Return the cached snapshot for ``repo_id`` if it is confirmed
        current, else ``None``.

        A pinned commit hash is content-addressed and immutable, so
        ``snapshot_download`` already resolves it from cache with no Hub
        contact at all -- this helper is only useful with no revision
        pinned. Confirming a bare repo id's cached snapshot is still the
        newest one otherwise costs a full ``snapshot_download`` etag round
        trip per file, and on an unreachable Hub, huggingface_hub's own
        per-file connect/backoff on top of that -- minutes, not seconds.
        Instead this does one cheap ``HfApi.model_info`` call, bounded by
        ``_HUB_REVISION_PROBE_TIMEOUT_S``, and compares its ``sha`` against
        the cached snapshot's commit. Any failure (nothing cached yet, the
        probe times out, the Hub is unreachable) returns ``None`` or the
        cache as-is -- never blocks on the Hub.
        """
        import huggingface_hub
        import huggingface_hub.utils
        allow_patterns = _model_allow_patterns(self._subfolder)
        try:
            cached = huggingface_hub.snapshot_download(
                repo_id, repo_type="model", local_files_only=True,
                allow_patterns=allow_patterns)
        except huggingface_hub.utils.LocalEntryNotFoundError:
            return None  # nothing cached yet; a real download is unavoidable
        cached_commit = Path(cached).name
        try:
            info = huggingface_hub.HfApi().model_info(
                repo_id, timeout=_HUB_REVISION_PROBE_TIMEOUT_S)
        except Exception:
            # huggingface_hub's HTTP backend (requests, httpx, ...) and its
            # exception types have moved before and will again; a probe
            # that exists purely to avoid blocking boot must never itself
            # become a way to block boot, so any failure here -- timeout,
            # connection error, malformed response -- falls back to the
            # cache exactly like an unreachable Hub does everywhere else
            # in this method.
            LOG.warning(f"Hub unreachable confirming '{repo_id}' is "
                        f"current; using cached snapshot '{cached}'")
            return cached
        if info.sha != cached_commit:
            return None
        # A snapshot directory exists as soon as ONE file of the revision is
        # cached -- e.g. a lone ``hf_hub_download(repo, "config.json")`` from
        # ovoscope.m2v_model_labels. Its name still matches the Hub sha, so
        # without this check the weights are never fetched and every load
        # fails with "Could not find expected model files".
        missing = self._missing_snapshot_files(cached, info, allow_patterns)
        if missing:
            LOG.info(f"Cached snapshot '{cached}' of '{repo_id}' is "
                     f"incomplete (missing {missing}); downloading")
            return None
        return cached

    @staticmethod
    def _missing_snapshot_files(snapshot: str, info,
                                allow_patterns: Optional[List[str]] = None) -> List[str]:
        """Files the Hub lists for ``info``'s revision, among those
        ``allow_patterns`` selects, that are not under ``snapshot``. An
        ``info`` without a usable file list yields ``[]``: the sha match
        alone then decides, as before."""
        from huggingface_hub.utils import filter_repo_objects
        try:
            names = list(filter_repo_objects(
                [s.rfilename for s in info.siblings],
                allow_patterns=allow_patterns))
        except (AttributeError, TypeError):
            return []
        return [n for n in names if not (Path(snapshot) / n).exists()]

    def _model_path_config(self) -> str:
        """The model as the constructor resolved it: a repo id or a path."""
        return self._model_path

    def _resolve_model_revision(self, model_path: str) -> str:
        """Resolve ``config["revision"]`` to a path ``from_pretrained`` accepts.

        model2vec's ``from_pretrained`` does not talk to the Hub itself: it
        resolves a repo id via ``maybe_get_cached_model_path``, which -- with
        no revision pinned -- just returns the newest snapshot already on
        disk BY MTIME, never checking whether the Hub has since moved on. A
        stale local snapshot (e.g. from before a model was relabelled) is
        then loaded forever, silently, with no way to tell from the logs.

        So every repo-id load, pinned or not, is resolved through
        ``huggingface_hub.snapshot_download`` ourselves and the resulting
        local path handed to ``from_pretrained`` instead of the repo id:
        pinned, it downloads that exact revision; unset, it is first
        checked against the Hub with one bounded, cheap call
        (``_cached_snapshot_if_current``) and only actually re-downloaded
        when that call says the cache is stale. Every download is limited to
        the model files of the configured ``subfolder`` (the repo root when
        unset), and the returned path is that folder. A local path (already
        on disk) skips the Hub and is joined with ``subfolder``. If the Hub
        can't be reached (offline, network error) this falls back to
        whatever snapshot is already cached, logging which one.
        """
        if Path(model_path).exists():
            subfolder = self._subfolder

            return str(Path(model_path) / subfolder) if subfolder else model_path
        revision = self.config.get("revision")
        subfolder = self._subfolder
        allow_patterns = _model_allow_patterns(subfolder)
        import huggingface_hub
        import huggingface_hub.constants
        import huggingface_hub.utils
        import requests
        pin = f" @ {revision}" if revision else ""
        if huggingface_hub.constants.HF_HUB_OFFLINE:
            resolved = self._cached_snapshot(model_path, revision)
            LOG.warning(f"HF_HUB_OFFLINE is set; using cached snapshot "
                        f"'{resolved}' for '{model_path}'{pin} without "
                        f"checking the Hub")
            return self._snapshot_folder(model_path, resolved)
        if revision is None:
            current = self._cached_snapshot_if_current(model_path)
            if current is not None:
                LOG.info(f"Resolved Model2Vec model '{model_path}' to "
                         f"cached snapshot '{current}' (Hub confirmed "
                         f"current)")
                return self._snapshot_folder(model_path, current)
        try:
            resolved = huggingface_hub.snapshot_download(
                model_path, repo_type="model", revision=revision,
                allow_patterns=allow_patterns)
        except (huggingface_hub.utils.HfHubHTTPError,
                huggingface_hub.utils.HFValidationError,
                ConnectionError, requests.exceptions.RequestException):
            resolved = self._cached_snapshot(model_path, revision)
            LOG.warning(f"Hub unreachable resolving '{model_path}'{pin}; "
                        f"using cached snapshot '{resolved}'")
        LOG.info(f"Resolved Model2Vec model '{model_path}' to snapshot "
                 f"'{resolved}'")
        return self._snapshot_folder(model_path, resolved)

    def _cached_snapshot(self, model_path: str, revision: Optional[str]) -> str:
        """The cached snapshot of ``model_path``, without the Hub. With the
        default ``int8`` folder missing from the cache, the cached root."""
        import huggingface_hub
        try:
            return huggingface_hub.snapshot_download(
                model_path, repo_type="model", revision=revision, local_files_only=True,
                allow_patterns=_model_allow_patterns(self._subfolder))
        except huggingface_hub.errors.LocalEntryNotFoundError:
            if not (self._int8_default and self._subfolder):
                raise
        snapshot = huggingface_hub.snapshot_download(
            model_path, repo_type="model", revision=revision, local_files_only=True,
            allow_patterns=_model_allow_patterns(None))
        self._use_root(model_path, snapshot)
        return snapshot

    def _use_root(self, model_path: str, snapshot: str) -> None:
        LOG.warning(f"Snapshot '{snapshot}' of '{model_path}' has no "
                    f"'{self._subfolder}/' copy cached; loading its root")
        self._subfolder = None
        self._model_id = model_path

    def _snapshot_folder(self, model_path: str, snapshot: str) -> str:
        """The folder of ``snapshot`` to load. A default ``int8`` folder that
        a cached snapshot lacks (cached before the folder was published,
        then resolved offline) falls back to the root."""
        if not self._subfolder:
            return snapshot
        folder = Path(snapshot) / self._subfolder
        if self._int8_default and not (folder / "model.safetensors").exists():
            self._use_root(model_path, snapshot)
            return snapshot
        return str(folder)

    def _load_model_now(self) -> None:
        """Load ``self.model`` and drain any buffered prototype registrations.

        Runs either synchronously (``preload_model: true``, or a caller with
        ``background_ok=False``) or on a background thread kicked off by
        ``_ensure_model``; either way at most one load is in flight at a
        time thanks to ``_model_load_thread`` being created/cleared under
        ``_model_lock``.

        On failure, clears ``_model_load_thread`` so a later ``_ensure_model``
        call can start a fresh attempt (never retried automatically here --
        a broken model id must not spin the loader on every utterance) and
        schedules that retry no sooner than the current backoff window
        (``_MODEL_LOAD_RETRY_BASE_S``, doubling, capped at
        ``_MODEL_LOAD_RETRY_CAP_S``). A dev-eager-load-at-construction repo
        raised loudly at boot and stayed dead until a restart fixed the
        config; this instead keeps retrying on its own once the underlying
        cause (e.g. a network blip) clears.
        """
        start = time.monotonic()
        try:
            # Resolving the revision does its own network round trip; a bad
            # revision or a transient hub failure must hit the same
            # failure-accounting path as a `from_pretrained` failure below.
            model_path = self._resolve_model_revision(self._model_path)
            model = load_shared_model(model_path, self._mode)
            # `_ensure_model` checks `self.model is not None` before it
            # ever looks at `_model_load_thread`, so the thread handle
            # must not be cleared until `self.model` is visible under the
            # same lock acquisition -- otherwise a concurrent caller can
            # land in the gap between the two and observe "no thread in
            # flight, no model loaded", spawning a second loader for the
            # load that just succeeded.
            with self._model_lock:
                self.model = model
                self._model_load_failures = 0
                self._model_load_retry_at = None
                self._model_load_thread = None
                if self.prototype_store is not None:
                    self._validate_prebuilt_dim()
                    self._flush_pending_additions()
        except Exception:
            with self._model_lock:
                self._model_load_failures += 1
                backoff = min(
                    _MODEL_LOAD_RETRY_BASE_S * (2 ** (self._model_load_failures - 1)),
                    _MODEL_LOAD_RETRY_CAP_S,
                )
                self._model_load_retry_at = time.monotonic() + backoff
                self._warmup_logged = False
            LOG.exception(f"failed to load deferred Model2Vec model "
                          f"'{self._model_path}' (attempt {self._model_load_failures}); "
                          f"retrying in {backoff:.0f}s")
            return
        finally:
            # Safety net for a `BaseException` that skips the `except`
            # above: `self._model_load_thread` must never survive this
            # call. On the success path it is already `None` by the time
            # this runs (cleared above in the same locked block as the
            # `self.model` assignment), so this is a no-op there.
            with self._model_lock:
                self._model_load_thread = None
        LOG.info(f"Model2Vec model '{self._model_path}' loaded in "
                 f"{time.monotonic() - start:.2f}s (deferred load)")

    def _ensure_model(self, background_ok: bool = True) -> bool:
        """Make sure ``self.model`` is loaded, returning ``True`` once it is.

        The first caller (construction with ``preload_model``, or the first
        match) starts the load thread; every other caller just waits on it.
        When ``background_ok`` and the load has not finished within
        ``model_load_budget`` seconds, returns ``False`` so the caller can
        skip this one utterance instead of blocking the bus thread
        indefinitely — the load keeps running in the background and later
        calls pick up the now-ready model.

        A load that previously failed is not retried on every call: while
        inside the current backoff window (see ``_load_model_now``) this
        returns ``False`` immediately without spawning a new thread; once
        the window elapses, the next caller starts a fresh attempt.
        """
        if self.model is not None:
            return True
        with self._model_lock:
            if self.model is not None:
                return True
            if self._model_load_thread is None:
                retry_at = self._model_load_retry_at
                if retry_at is not None and time.monotonic() < retry_at:
                    # still backing off after a previous failure
                    return False
                self._model_load_thread = threading.Thread(
                    target=self._load_model_now,
                    name="m2v-deferred-model-load", daemon=True)
                self._model_load_thread.start()
            thread = self._model_load_thread
        if not background_ok:
            thread.join()
            return self.model is not None
        thread.join(timeout=self._model_load_budget)
        if self.model is None:
            if not self._warmup_logged:
                self._warmup_logged = True
                LOG.info("Model2Vec model is still warming up; skipping this "
                         "utterance, matching resumes once it is ready")
            return False
        return True

    def _validate_prebuilt_dim(self) -> None:
        """Confirm a loaded prebuilt artifact's embedding dimension matches
        the real, now-loaded model.

        ``load_prebuilt_store`` runs at construction time, before the model
        (loaded on a background thread by ``_load_model_now``) exists to
        compare against -- it can only check the artifact's own internal
        manifest/npz consistency. A model retrained in place under the same
        id and ``model2vec`` version can still change its output dimension,
        and ``PrototypeIntentStore.scores`` has no dimension guard of its
        own: every match against a mismatched store raises. Mirrors the
        guard ``PrototypeCache.load(expected_dim=...)`` already applies to
        the on-disk cache.

        Must be called with ``self._model_lock`` held and ``self.model``
        set, before any buffered or new registration can use
        ``self._prebuilt_cache_keys`` (see the fast-path checks in
        ``_handle_register_padatious`` / the INTENT-4 template handler).
        """
        if not self._prebuilt_active:
            return
        self._prebuilt_active = False
        expected_dim = getattr(self.model, "dim", None)
        if isinstance(expected_dim, int) and self._prebuilt_store is not None:
            embeddings = self._prebuilt_store.embeddings
            store_dim = embeddings.shape[1] if embeddings.ndim == 2 and len(embeddings) else 0
            if store_dim and expected_dim != store_dim:
                LOG.warning(
                    f"prebuilt prototypes discarded: embedding dimension "
                    f"mismatch (prebuilt {store_dim}, running model "
                    f"{expected_dim}); every registration will re-encode"
                )
                self._prebuilt_store = None
                self._prebuilt_cache_keys = {}
        self._prebuilt_validated = True

    def _install_prebuilt_label(self, label: str, lang: Optional[str]) -> int:
        """Copy a held-aside prebuilt artifact's rows for *label*/*lang* into
        the live store, in place of encoding.

        Returns the number of prototype rows installed. ``0`` means the
        artifact holds nothing under this exact internal (label, lang)
        partition -- e.g. a stale label that no longer has a matching
        registration, or a mismatched language -- and the caller must fall
        back to the normal encode path. The caller is responsible for
        already having confirmed the registration's own cache key matches
        the artifact's recorded key for *label*; this only extracts rows,
        it never itself decides whether they still apply.
        """
        if self._prebuilt_store is None:
            return 0
        internal_label = self.prototype_store._compose(label, lang)
        embeddings = self._prebuilt_store.embeddings
        if not len(embeddings):
            return 0
        mask = self._prebuilt_store._labels == internal_label
        if not mask.any():
            return 0
        return self.prototype_store._add_anchors(internal_label, embeddings[mask])

    def _flush_pending_additions(self) -> None:
        """Encode every registration buffered while the model was loading.

        Must be called with ``self._model_lock`` held and ``self.model`` set
        (see ``_load_model_now``); each entry is encoded exactly once.
        """
        pending, self._pending_additions = self._pending_additions, []
        for label, sentences, k, cache_key, lang, keep in pending:
            try:
                self.prototype_store.add(self.model, label, sentences, k=k,
                                         cache_key=cache_key, lang=lang, keep=keep)
            except Exception as exc:
                LOG.error(f"deferred prototype add failed for '{label}': {exc}")

    def _add_prototypes(self, label: str, sentences: List[str],
                        k: Optional[int], cache_key: Optional[str],
                        lang: Optional[str] = None,
                        keep: Optional[List[str]] = None) -> int:
        """Encode *sentences* now if the model is loaded, otherwise buffer
        the raw registration for ``_flush_pending_additions`` to encode once
        the deferred load completes."""
        with self._model_lock:
            if self.model is None:
                self._pending_additions.append((label, list(sentences), k, cache_key, lang, keep))
                return len(sentences)
            return self.prototype_store.add(self.model, label, sentences, k=k,
                                            cache_key=cache_key, lang=lang, keep=keep)
