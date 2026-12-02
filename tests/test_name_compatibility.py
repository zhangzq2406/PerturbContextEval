"""Current package entry points preserve the established evaluation API."""
from pathlib import Path
import importlib
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import perturbcontexteval as current
import perturbcontextalign as compatibility

ROOT = Path(__file__).resolve().parents[1]


class NamingCompatibilityTests(unittest.TestCase):
    def test_public_objects_are_shared(self):
        self.assertEqual(current.__version__, compatibility.__version__)
        self.assertEqual(current.__all__, compatibility.__all__)
        for name in compatibility.__all__:
            self.assertIs(getattr(current, name), getattr(compatibility, name), name)

    def test_submodule_and_kernel_identity(self):
        for name in ["data", "encoders", "evaluation", "metrics", "runner", "_kernels",
                     "_kernels.alignment", "_kernels.landmark", "_kernels.op3",
                     "_kernels.prediction", "_kernels.primary"]:
            self.assertIs(importlib.import_module("perturbcontexteval." + name),
                          importlib.import_module("perturbcontextalign." + name), name)

    def test_encoder_registry_is_shared(self):
        name = "name_compatibility_test_encoder"
        factory = lambda: current.CallableEncoder(lambda texts: np.ones((len(texts), 2)))
        try:
            current.register_encoder(name, factory)
            self.assertIn(name, compatibility.available_encoders())
            self.assertEqual(compatibility.create_encoder(name).encode(["text"]).shape, (1, 2))
        finally:
            compatibility.encoders._REGISTRY.pop(name, None)

    def test_evaluator_registry_is_shared(self):
        name = "name_compatibility_test_evaluator"
        function = lambda dataset, task, seed: {"status": "ok", "metrics": {"count": 1}}
        try:
            current.register_evaluator(name, function)
            self.assertIs(compatibility.runner._CUSTOM[name], function)
        finally:
            compatibility.runner._CUSTOM.pop(name, None)

    def test_module_cli_names(self):
        for namespace in ["perturbcontexteval", "perturbcontextalign"]:
            result = subprocess.run([sys.executable, "-m", namespace, "--help"],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("usage: " + namespace, result.stdout)

    def test_namespace_fixture_outputs_are_identical(self):
        config = ROOT / "examples/synthetic_implementation_fixture/config.json"
        with tempfile.TemporaryDirectory() as tmp:
            new_out, old_out = Path(tmp) / "new", Path(tmp) / "compatibility"
            current.run_config(config, new_out)
            compatibility.run_config(config, old_out)
            for name in ["results.tsv", "report.json", "report.html", "manifest.json"]:
                self.assertEqual((new_out / name).read_bytes(), (old_out / name).read_bytes(), name)
            manifest = json.loads((new_out / "manifest.json").read_text())
            self.assertIn("perturbcontexteval", manifest["software"])
            self.assertNotIn("perturbcontextalign", manifest["software"])


if __name__ == "__main__":
    unittest.main()
