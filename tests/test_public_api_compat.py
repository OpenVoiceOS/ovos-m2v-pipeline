"""The package root keeps every public name that ``dir(ovos_m2v_pipeline)``
listed before the module split, and the three entry points keep resolving.

ovoscope and ovos-intent-benchmark import ``PrototypeIntentStore`` from the
package root, so the root is a public contract.
"""
import importlib
from pathlib import Path

import pytest

# Names the package defines or re-exports from its own submodules.
PACKAGE_NAMES = [
    "DEFAULT_CONF", "DEFAULT_MODELS", "DEFAULT_MULTILINGUAL",
    "INT8_DEFAULT_REPOS", "MAX_ENTITY_EXPANSIONS", "Model2VecIntentPipeline",
    "Model2VecPrototypePipeline", "PrototypeCache", "PrototypeIntentStore",
    "PrototypeStrategy", "RENAMED_LABELS", "cache", "clear_shared_models",
    "compute_cache_key", "drop_free_slots", "expand_entities",
    "load_shared_model", "renames", "score_labels", "select_anchors",
    "shared_model_stats", "slots", "strategies",
]

# Third-party, stdlib and typing names that the module imported for its own use.
INCIDENTAL_IMPORTS = [
    "Activation", "Any", "ConfidenceMatcherPipeline", "Configuration",
    "DEFAULT_SESSION_ID", "Dict", "FOLDER_LAYOUTS", "FakeBus",
    "IntentHandlerMatch", "Iterable", "LOG", "Layer", "List", "MLPHead",
    "MalformedTypedSlots", "Message", "MessageBusClient", "Optional", "Path",
    "RESERVED_INTENT_NAMES", "SessionManager", "Set", "SpecMessage",
    "StaticModelPipeline", "Tuple", "Union", "closest_lang",
    "context_slot_candidates", "declared_slot_types",
    "drop_unregistered_typed_slots", "gate_satisfied",
    "get_xdg_data_save_path", "hashlib", "islice", "iter_expand", "itertools",
    "json", "load_file", "np", "re", "split_unspaced", "standardize_lang",
    "strip_type_prefixes", "threading", "time", "validate_typed_slots",
]


@pytest.mark.parametrize("name", PACKAGE_NAMES)
def test_public_name_imports_from_root(name):
    ns = {}
    exec(f"from ovos_m2v_pipeline import {name}", ns)
    assert name in ns


def test_frozen_names_are_unique_and_present():
    import ovos_m2v_pipeline
    public = {n for n in dir(ovos_m2v_pipeline) if not n.startswith("_")}
    frozen = set(PACKAGE_NAMES)
    assert frozen <= public
    assert len(PACKAGE_NAMES) == len(frozen)
    assert len(INCIDENTAL_IMPORTS) == len(set(INCIDENTAL_IMPORTS))


ENTRY_POINTS = [
    ("ovos-m2v-pipeline", "ovos_m2v_pipeline:Model2VecIntentPipeline"),
    ("ovos-m2v-prototype-pipeline",
     "ovos_m2v_pipeline:Model2VecPrototypePipeline"),
    ("ovos-m2v-embeddings-plugin",
     "ovos_m2v_pipeline.embeddings:Model2VecEmbeddings"),
]


@pytest.mark.parametrize("name,target", ENTRY_POINTS)
def test_pyproject_declares_entry_point(name, target):
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert f'{name} = "{target}"' in pyproject


@pytest.mark.parametrize("name,target", ENTRY_POINTS)
def test_entry_point_resolves(name, target):
    module, attr = target.split(":")
    assert getattr(importlib.import_module(module), attr).__name__ == attr
