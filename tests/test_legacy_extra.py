"""A legacy `pipeline.skops` head needs the `legacy` extra; a current
`head.safetensors` head does not.

The models are small real ones on disk, so model2vec's own load path runs.
``sys.modules[name] = None`` makes Python treat a package as not installed.
"""
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import skops.io
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

from ovos_m2v_pipeline import clear_shared_models, load_shared_model
from tests.test_factory_shared_model import CLASSES, _save_tiny_classifier

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
NO_EXTRA = {"sklearn": None, "skops": None, "skops.io": None}


def _save_tiny_legacy_classifier(path: str) -> None:
    """The tiny classifier with its head in the `pipeline.skops` format."""
    _save_tiny_classifier(path)
    head = MLPClassifier(hidden_layer_sizes=(4,), max_iter=5, random_state=0)
    head.fit([[0.0] * 8, [1.0] * 8], CLASSES)
    skops.io.dump(make_pipeline(head), Path(path) / "pipeline.skops")
    (Path(path) / "head.safetensors").unlink()


class TestDeclaredDependencies(unittest.TestCase):

    def test_only_the_extra_asks_for_the_legacy_readers(self):
        project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
        self.assertEqual(project["optional-dependencies"]["legacy"],
                         ["scikit-learn", "skops"])
        base = " ".join(project["dependencies"])
        self.assertNotIn("scikit-learn", base)
        self.assertNotIn("skops", base)


class TestLegacyExtra(unittest.TestCase):

    def setUp(self):
        clear_shared_models()
        self.addCleanup(clear_shared_models)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name

    def assert_names_the_extra(self):
        with patch.dict(sys.modules, NO_EXTRA), \
             self.assertRaises(ImportError) as caught:
            load_shared_model(self.path, "classifier")
        message = str(caught.exception)
        self.assertIn(self.path, message)
        self.assertIn("scikit-learn and skops", message)
        self.assertIn('pip install "ovos-m2v-pipeline[legacy]"', message)

    def test_legacy_head_without_the_extra_names_it(self):
        _save_tiny_legacy_classifier(self.path)
        self.assert_names_the_extra()

    def test_legacy_head_on_a_shared_embedding_names_it(self):
        _save_tiny_legacy_classifier(self.path)
        load_shared_model(self.path, "prototype")
        self.assert_names_the_extra()

    def test_legacy_head_with_the_extra_loads(self):
        _save_tiny_legacy_classifier(self.path)
        model = load_shared_model(self.path, "classifier")
        self.assertEqual(list(model.classes_), CLASSES)

    def test_current_head_loads_without_the_extra(self):
        _save_tiny_classifier(self.path)
        with patch.dict(sys.modules, NO_EXTRA):
            model = load_shared_model(self.path, "classifier")
            self.assertIn(model.predict(["turn on the lights"])[0], CLASSES)

    def test_other_import_errors_stay_as_they_are(self):
        error = ImportError("libfoo.so is missing")
        with patch("ovos_m2v_pipeline.model.StaticModelPipeline.from_pretrained",
                   side_effect=error), \
             self.assertRaises(ImportError) as caught:
            load_shared_model(self.path, "classifier")
        self.assertIs(caught.exception, error)


if __name__ == "__main__":
    unittest.main()
