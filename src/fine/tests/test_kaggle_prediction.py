"""Synthetic prediction/scoring tests; no scientific predictions or raw X."""
import ast
import copy
import importlib.util
import inspect
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kaggle_prediction", ROOT / "code/run_kaggle_prediction.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture():
    rng = np.random.default_rng(12345)
    rows = []
    for donor in range(3):
        for drug in range(21):
            dose = "0.1" if drug == 20 else "1.0"
            rows.append({"atomic_row": str(len(rows)), "atomic_id": f"atom_{donor}_{drug:02d}",
                         "sm_lincs_id": f"LSM-{drug:02d}", "sm_name": f"Compound-{drug:02d}",
                         "cell_type": "synthetic_type", "donor_id": f"donor_{donor}", "context_id": f"context_{donor}",
                         "dose_uM": dose, "dose_key": runner.decimal_text(dose), "timepoint_hr": "24", "time_key": "24"})
    metadata = pd.DataFrame(rows)
    source, query = np.arange(42), np.arange(42, 63)
    y = rng.normal(size=(42, 4)).astype(np.float32)
    prompts = np.asarray([r["sm_name"] + "; dose: " + r["dose_key"] + " uM; duration: 24 h." for r in rows])
    embeddings = {key: np.tile(rng.normal(size=(21, 8)), (3, 1)) for key in runner.MODEL_PREFIXES}
    fingerprints = np.tile(rng.integers(0, 2, (21, 2048), dtype=np.uint8), (3, 1))
    state = np.repeat(np.asarray([[1., 2., 3., 4.], [2., 3., 5., 7.], [9., 2., 1., 5.]], np.float64), 21, axis=0)
    config = {"alpha": 10, "n_landmarks": 256, "seed": 20260914}
    return metadata, source, query, y, prompts, embeddings, fingerprints, state, config


class KagglePredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        with threadpool_limits(limits=1):
            cls.result = runner.fit_predict_fold(*cls.data)

    def test_method_registry_22(self):
        self.assertEqual(len(runner.METHODS), 22)
        self.assertEqual(len(set(runner.METHODS)), 22)
        self.assertEqual(runner.METHODS[:4], ["zero", "source_mean", "source_median", "same_drug_source_mean"])

    def test_small_source_uses_all_landmarks_and_keeps_entities(self):
        meta, source = self.data[:2]
        landmarks = runner.choose_landmarks(meta, source, 256, 20260914)
        self.assertEqual(set(landmarks), set(source))
        self.assertEqual(meta.iloc[landmarks].sm_lincs_id.nunique(), 21)
        self.assertTrue(np.array_equal(landmarks, runner.choose_landmarks(meta, source, 256, 20260914)))
        with self.assertRaisesRegex(ValueError, "budget"):
            runner.choose_landmarks(meta, source, 20, 20260914)

    def test_same_drug_exact_two_source_donors(self):
        meta, source, query, y = self.data[:4]
        result, pairs = runner.same_drug_prediction(meta, source, query, y)
        self.assertTrue(np.array_equal(result, (y[:21].astype(float) + y[21:42]) / 2))
        self.assertEqual(len(pairs), 42)
        self.assertTrue((pairs.weight == 0.5).all())
        changed = meta.copy()
        changed.loc[query[0], "dose_key"] = "123"
        with self.assertRaisesRegex(ValueError, "exactly two"):
            runner.same_drug_prediction(changed, source, query, y)

    def test_fold_rejects_donor_leakage_and_exposure_mismatch(self):
        meta, source, query, y = self.data[:4]
        changed = meta.copy()
        changed.loc[query, "donor_id"] = "donor_0"
        with self.assertRaises(ValueError):
            runner.validate_fold(changed, source, query, y)
        changed = meta.copy()
        changed.loc[query[0], "dose_key"] = "2"
        with self.assertRaises(ValueError):
            runner.validate_fold(changed, source, query, y)

    def test_source_atoms_not_deduplicated_before_fit(self):
        predictions, fitted, archive, audit = self.result[:4]
        self.assertEqual(predictions.shape, (22, 21, 4))
        self.assertEqual(len(audit["source_atomic_id"]), 42)
        self.assertEqual(archive["features__identity_exposure"][archive["source_rows"]].shape[0], 42)
        self.assertEqual(audit["models"]["identity_exposure"]["source_exact_unique_rows"], 21)
        self.assertEqual(fitted["identity_exposure__coef"].shape, (42, 4))

    def test_source_only_ridge_parameters_reconstruct(self):
        predictions, fitted, archive = self.result[:3]
        for method in runner.METHODS[4:]:
            unique = archive["predict_unique__" + method]
            inverse = archive["predict_inverse__" + method]
            expected = ((unique - fitted[method + "__feature_mean"]) / fitted[method + "__feature_scale"] @
                        fitted[method + "__coef"] + fitted[method + "__target_mean"])[inverse].astype(np.float32)
            self.assertTrue(np.array_equal(expected.view(np.uint32), predictions[runner.METHODS.index(method)].view(np.uint32)))

    def test_prediction_unique_once_broadcast(self):
        class Recorder:
            def predict(self, values):
                self.values = values.copy()
                return np.arange(len(values), dtype=float)[:, None]
        model = Recorder()
        query = np.asarray([[1., 2.], [1., 2.], [3., 4.], [1., 2.]])
        prediction, unique, inverse = runner.predict_unique(model, query)
        self.assertEqual(len(model.values), 2)
        self.assertEqual(prediction[0, 0], prediction[1, 0])
        self.assertEqual(prediction[0, 0], prediction[3, 0])
        self.assertTrue(np.array_equal(unique[inverse], query))

    def test_duplicate_kernel_inputs_exact_broadcast(self):
        values = np.asarray([[1., 2.], [1., 2.], [3., 7.], [1., 2.]])
        kernel = runner.unique_cosine_kernel(values, [0, 2])
        self.assertTrue(np.array_equal(kernel[0], kernel[1]))
        self.assertTrue(np.array_equal(kernel[0], kernel[3]))

    def test_state_is_direct_provided_scale_not_log(self):
        archive = self.result[2]
        state = self.data[7]
        expected = runner.cosine_similarity(state, state[archive["landmark_rows"]])
        np.testing.assert_allclose(archive["state_A_cosine"], expected, atol=1e-15, rtol=0)
        log_kernel = runner.cosine_similarity(np.log1p(state), np.log1p(state[archive["landmark_rows"]]))
        self.assertGreater(np.max(np.abs(log_kernel - expected)), 0.01)

    def test_target_A_changes_no_metadata_only_prediction(self):
        data = list(self.data)
        data[7] = data[7].copy()
        data[7][data[2]] = [100., 1., 1., 1.]
        with threadpool_limits(limits=1):
            changed = runner.fit_predict_fold(*data)[0]
        original = self.result[0]
        for method in runner.METHODS:
            if not method.endswith("__control_state"):
                self.assertTrue(np.array_equal(original[runner.METHODS.index(method)], changed[runner.METHODS.index(method)]))

    def test_tfidf_vocabulary_fit_source_unique_only(self):
        texts = np.asarray(["alpha gamma", "alpha gamma", "beta gamma", "forbiddennewword gamma"])
        kernel, info = runner.tfidf_kernel(texts, [0, 1, 2], [0, 2])
        self.assertEqual(info["source_texts"], ["alpha gamma", "beta gamma"])
        self.assertNotIn("forbiddennewword", info["feature_names"])
        self.assertTrue(np.array_equal(kernel[0], kernel[1]))

    def test_morgan_numeric_dose_and_int64_accumulation(self):
        fp = np.ones((3, 2048), np.uint8)
        expected = np.asarray([[1., 0.5], [1., 0.5], [0.5, 1.]])
        np.testing.assert_array_equal(runner.morgan_kernel(fp, ["1", "1.00", "0.1"], np.asarray([0, 2])), expected)

    def scores(self):
        meta = self.data[0].iloc[self.data[2]].reset_index(drop=True)
        predictions = self.result[0].copy()
        truth = np.arange(21 * 4).reshape(21, 4).astype(np.float32) / 10
        panel = pd.DataFrame({"rank": range(1, 5), "source_feature_row": range(4), "source_gene_id": ["g0", "g1", "g2", "g3"], "gene_symbol": ["g0", "g1", "g2", "g3"]})
        return runner.score_fold(predictions, truth, meta, panel, "synthetic_task", 20)

    def test_constant_prediction_rho_NA_order_half(self):
        condition, gene, summary, _ = self.scores()
        zero = gene[(gene.method == "zero") & (gene.dose_key == "1")]
        self.assertTrue(zero.spearman.isna().all())
        self.assertTrue((zero.pair_order_accuracy == 0.5).all())
        self.assertTrue((zero.n_pairs == 190).all())
        self.assertTrue(condition[condition.method == "zero"].spearman.isna().all())

    def test_single_compound_dose_kept_as_unsupported_gene(self):
        _, gene, summary, exposure = self.scores()
        small = gene[gene.dose_key == "0.1"]
        self.assertEqual(len(small), 22 * 4)
        self.assertTrue((small.n_unique_compounds == 1).all())
        self.assertTrue((~small.eligible_min_n).all())
        self.assertTrue(small.spearman.isna().all() and small.pair_order_accuracy.isna().all())
        self.assertTrue((small.n_pairs == 0).all())
        self.assertEqual(len(summary), 22)
        self.assertTrue((summary.n_query_atoms == 21).all())
        self.assertTrue((summary.gene_n_compounds == 20).all())
        self.assertEqual(len(exposure), 44)

    def test_paired_direction_and_missingness(self):
        condition, gene, _, _ = self.scores()
        base = condition[condition.method == "same_drug_source_mean"].reset_index(drop=True)
        zero = condition[condition.method == "zero"].reset_index(drop=True)
        np.testing.assert_allclose(zero.mae_improvement_vs_same_drug, base.mae - zero.mae)
        self.assertTrue(zero.spearman_improvement_vs_same_drug.isna().all())
        self.assertTrue((~zero.spearman_paired_valid).all())
        base_gene = gene[(gene.method == "same_drug_source_mean") & (gene.dose_key == "1")]
        self.assertTrue((base_gene.order_improvement_vs_same_drug == 0).all())

    def test_state_gain_schema_and_pairing(self):
        condition, gene, _, _ = self.scores()
        cp, gp, summary = runner.state_gain_tables(condition, gene, "synthetic_task")
        self.assertEqual(len(cp), 9 * 21)
        self.assertEqual(len(gp), 9 * 2 * 4)
        self.assertEqual(len(summary), 9)
        self.assertEqual(set(summary.error_gain_direction), {"direct_minus_state"})
        self.assertTrue(gp.loc[gp.dose_key == "0.1", "spearman_state_gain"].isna().all())

    def test_equal_donor_then_equal_type_macro(self):
        rows = []
        for cell_type, values in [("A", [1, 2, 3]), ("B", [10, 20, 30])]:
            for i, value in enumerate(values):
                rows.append({"task_id": cell_type + str(i), "cell_type": cell_type, "method": "zero", "track": "shared_reference",
                             **{name: float(value) for name in runner.METRIC_COLUMNS}})
        types, macro = runner.aggregate_summaries(pd.DataFrame(rows))
        self.assertEqual(types.mae_mean.tolist(), [2., 20.])
        self.assertEqual(macro.mae_mean.iloc[0], 11.)
        self.assertEqual(macro.mae_mean__valid_types.iloc[0], 2)

    def test_pending_or_wrong_binding_gate_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.json"
            runner.write_json(path, {"status": "PASS", "bindings": [{"path": "correct", "sha": "x"}]})
            gate = {"path": str(path), "sha256": runner.sha256(path), "required_status": "PASS",
                    "bindings": [{"keys": ["bindings", 0, "path"], "expected": "correct"}]}
            runner.verify_gate(gate)
            for variant in ["wrongpath", "unbound", "pending"]:
                changed = copy.deepcopy(gate)
                if variant == "wrongpath":
                    changed["bindings"][0]["expected"] = "wrong"
                elif variant == "unbound":
                    changed["bindings"] = []
                else:
                    changed["sha256"] = "PENDING"
                with self.subTest(variant=variant), self.assertRaises(ValueError):
                    runner.verify_gate(changed)

    def test_actual_independent_gate_hashes_only(self):
        config = json.loads((ROOT / "configs/kaggle_prediction.json").read_text())
        if any("${" in gate["path"] or not Path(gate["path"]).is_file()
               for gate in config["independent_gates"].values()):
            self.skipTest("Historical external independent-QA files are not in the compact release; synthetic gate-rejection checks still run")
        for gate in config["independent_gates"].values():
            runner.verify_gate(gate)

    def test_no_overwrite_and_full_seal_requirement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "predictions.npz"
            runner.save_npz(path, predictions=np.zeros((2, 2)))
            with self.assertRaises(FileExistsError):
                runner.save_npz(path, predictions=np.ones((2, 2)))
            with self.assertRaises(ValueError):
                runner.seal_predictions(root, [], "x")
            records = []
            for i in range(6):
                item = root / f"prediction{i}.npz"
                runner.save_npz(item, predictions=np.zeros((2, 2)))
                records.append({"task_id": str(i), "path": str(item), "sha256": runner.sha256(item)})
            runner.seal_predictions(root, records, "x")
            seal = json.loads((root / "predictions_sealed.json").read_text())
            self.assertEqual(seal["status"], "ALL_SIX_FOLDS_FROZEN_BEFORE_SCORING")

    def test_execution_requires_explicit_flag(self):
        with self.assertRaisesRegex(ValueError, "explicit --execute"):
            runner.run(ROOT / "configs/kaggle_prediction.json")

    def test_no_sciplex_import_and_no_query_y_fit_parameter(self):
        tree = ast.parse(Path(runner.__file__).read_text())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        self.assertFalse(any("sciplex" in (name or "").lower() for name in imports))
        self.assertNotIn("query_y", inspect.signature(runner.fit_predict_fold).parameters)
        self.assertNotIn("truth", inspect.signature(runner.fit_predict_fold).parameters)
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                self.assertNotEqual(node.slice.value, "state_B")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
