"""Metadata/text/cache invariants only; no checkpoints, GPU, X or responses."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_encoding", ROOT / "code/prepare_encode_kaggle_clean_views.py")
encoding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encoding)


class KaggleEncodingTests(unittest.TestCase):
    def fixtures(self):
        atoms = pd.DataFrame({"atomic_row": ["0", "1", "2"], "atomic_id": ["a", "b", "c"],
                              "sm_lincs_id": ["LSM-1", "LSM-1", "LSM-2"], "sm_name": ["Drug A", "Drug A", "Drug B"],
                              "dose_uM": ["1.0", "1.0", "0.1"], "timepoint_hr": ["24", "24", "24"]})
        compounds = atoms[["sm_lincs_id", "sm_name", "dose_uM", "timepoint_hr"]].drop_duplicates()
        return atoms, compounds, {"expected_atom_count": 3, "expected_text_count": 2}

    def test_decimal_exact_units(self):
        self.assertEqual(encoding.dose_nm("1.0"), "1000")
        self.assertEqual(encoding.dose_nm("0.1"), "100")
        self.assertEqual(encoding.dose_nm("0.000123456789"), "0.123456789")

    def test_invalid_doses_rejected(self):
        for value in ["NaN", "Infinity", "0", "-1", "not a number"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                encoding.dose_nm(value)

    def test_exact_template_hash_and_no_name_normalization(self):
        text, digest, uid = encoding.make_prompt("Drug A (salt)", "0.1", "24.0")
        self.assertEqual(text, "Drug A (salt); dose: 100 nM; duration: 24 h.")
        self.assertEqual(digest, hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertEqual(uid, "text:" + digest)
        self.assertNotEqual(uid, encoding.make_prompt("drug a (salt)", "0.1", "24")[2])

    def test_wrong_time_and_missing_names_rejected(self):
        for name, duration in [("Drug", "48"), ("", "24"), ("Drug\nA", "24")]:
            with self.subTest(name=name, duration=duration), self.assertRaises(ValueError):
                encoding.make_prompt(name, "1", duration)

    def test_registry_keeps_atomic_axis_and_source_units(self):
        atoms, compounds, config = self.fixtures()
        texts, registry = encoding.build_registry(atoms.iloc[::-1], compounds, config)
        self.assertEqual(registry.atomic_id.tolist(), ["a", "b", "c"])
        self.assertEqual(registry.dose_uM.tolist(), ["1.0", "1.0", "0.1"])
        self.assertEqual(registry.dose_nM.tolist(), ["1000", "1000", "100"])
        self.assertEqual(len(texts), 2)
        self.assertEqual(sorted(texts.n_registry_rows), [1, 2])
        self.assertEqual(registry.text_id.iloc[0], registry.text_id.iloc[1])
        self.assertEqual(texts.text_id.tolist(), sorted(texts.text_id))

    def test_registry_rejects_ambiguous_or_changed_metadata(self):
        atoms, compounds, config = self.fixtures()
        for variant in ["duplicate", "name", "axis"]:
            changed = atoms.copy()
            if variant == "duplicate":
                changed.loc[1, "atomic_id"] = "a"
            elif variant == "name":
                changed.loc[0, "sm_name"] = "different"
            else:
                changed.loc[0, "atomic_row"] = "5"
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                encoding.build_registry(changed, compounds, config)

    def test_actual_metadata_hash_gate_and_counts(self):
        config = json.loads(encoding.DEFAULT_CONFIG.read_text())
        metadata_manifest = Path(config["metadata_root"])/"output_manifest.json"
        if "${" in str(metadata_manifest) or not metadata_manifest.is_file():
            self.skipTest("Requires the historical external metadata manifest; synthetic file-tamper checks still run")
        texts, registry, sources = encoding.verify_metadata(config)
        self.assertEqual((len(texts), len(registry)), (137, 816))
        self.assertEqual(set(texts.dose_nM), {"100", "1000"})
        self.assertEqual(set(texts.timepoint_hr), {"24"})
        self.assertEqual(texts.sm_lincs_id.nunique(), 137)
        self.assertFalse(any("response" in c or "donor" in c or "cell_type" in c for c in registry.columns))
        self.assertGreater(len(sources), 2)

    def test_changed_metadata_manifest_rejected(self):
        config = json.loads(encoding.DEFAULT_CONFIG.read_text())
        metadata_manifest = Path(config["metadata_root"])/"output_manifest.json"
        if "${" in str(metadata_manifest) or not metadata_manifest.is_file():
            self.skipTest("Requires the historical external metadata manifest; synthetic file-tamper checks still run")
        config["metadata_output_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            encoding.verify_metadata(config)

    def test_file_integrity_detects_tamper(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.txt"
            path.write_text("original")
            digest = encoding.sha256(path)
            encoding.verify_file(path, digest)
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                encoding.verify_file(path, digest)

    def test_pooling_mean_vs_cls_and_padding(self):
        hidden = torch.tensor([[[2., 4.], [6., 8.], [100., 200.]]])
        mask = torch.tensor([[1, 1, 0]])
        self.assertTrue(torch.equal(encoding.v2.pool_hidden(hidden, mask, "mean"), torch.tensor([[4., 6.]])))
        self.assertTrue(torch.equal(encoding.v2.pool_hidden(hidden, mask, "cls"), torch.tensor([[2., 4.]])))
        with self.assertRaises(ValueError):
            encoding.v2.pool_hidden(hidden, mask, "unsupported")

    def test_destination_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output"
            encoding.new_destination(path)
            with self.assertRaises(FileExistsError):
                encoding.new_destination(path)

    def test_npz_float_bits_ids_and_no_overwrite(self):
        frame = pd.DataFrame({"text_id": ["text:a", "text:b"], "prompt_sha256": ["a", "b"]})
        x = np.eye(2, dtype=np.float32)
        x[0, 1] = np.float32(-0.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.npz"
            encoding.v1.save_vectors(path, frame, x)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(set(saved.files), {"X", "text_id", "prompt_sha256"})
                self.assertTrue(np.array_equal(x.view(np.uint32), saved["X"].view(np.uint32)))
            with self.assertRaises(FileExistsError):
                encoding.v1.save_vectors(path, frame, x)

    def test_legacy_helpers_are_unchanged(self):
        config = json.loads(encoding.DEFAULT_CONFIG.read_text())
        if any("${" in group["helper_path"] or not Path(group["helper_path"]).is_file()
               for group in config["legacy_groups"]):
            self.skipTest("Requires the exact historical helper/cache workspace; public source bindings have separate regression checks")
        for group in config["legacy_groups"]:
            encoding.verify_file(group["helper_path"], group["helper_sha256"])
            encoding.verify_file(group["config_path"], group["config_sha256"])


if __name__ == "__main__":
    unittest.main()
