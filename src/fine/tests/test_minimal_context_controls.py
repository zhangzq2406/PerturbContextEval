"""Bounded synthetic tests: no real target effects or benchmark scores are read."""
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import run_sciplex_minimal_context_controls as controls


class MinimalContextControlsTests(unittest.TestCase):
    def setUp(self):
        self.metadata = pd.DataFrame([
            {"atomic_id": f"atom:{drug}-{dose}-{line}", "source_entity_key": f"drug:{drug}",
             "dose_value": dose, "dose_unit": "nM", "time": 24, "cell_line": line}
            for drug in range(6) for dose in [10, 100] for line in ["A", "B", "C"]])
        self.train = np.flatnonzero(self.metadata.cell_line.ne("C"))
        self.test = np.flatnonzero(self.metadata.cell_line.eq("C"))
        self.config = dict(seed=20260914, alpha=10, n_landmarks=8,
            encoders=[dict(model_key=key, method_prefix=prefix) for key, prefix in controls.core.MODEL_PREFIXES.items()])
        rng = np.random.default_rng(9227)
        self.y = rng.normal(size=(len(self.train), 7)).astype(np.float32)
        # Very similar contexts exercise state conditioning and near-collinearity.
        state = 1.0 + 0.001 * rng.normal(size=(3, 7))
        self.state = state[pd.Index(["A", "B", "C"]).get_indexer(self.metadata.cell_line)]
        self.random = controls.e01.random_field_features(self.metadata, "entity_exposure", 20260914, 512)
        self.embeddings = {(key, "entity_exposure"): rng.normal(size=(len(self.metadata), 9)).astype(np.float32)
                           for key in controls.core.MODEL_PREFIXES}
        self.panel = pd.DataFrame({"source_feature_row": range(7), "original_ensembl_id": [f"g{i}" for i in range(7)],
                                   "gene_symbol": [f"G{i}" for i in range(7)]})

    def fit(self):
        with threadpool_limits(limits=1):
            return controls.fit_controls(self.metadata, self.train, self.test, self.y,
                self.embeddings, self.state, self.random, self.config)

    def test_registry_and_exact_immutable_scorer_body(self):
        methods = controls.method_order(self.config)
        self.assertEqual(len(methods), 16)
        self.assertEqual(len(set(methods)), 16)
        self.assertEqual(methods[0], controls.REFERENCE)
        self.assertEqual(controls.assert_scorer_body_identical()["status"], "PASS")
        self.assertEqual(len(controls.planned_pairs(self.config)), 14)
        self.assertNotIn("truth", inspect.signature(controls.fit_controls).parameters)
        self.assertNotIn("test_y", inspect.signature(controls.fit_controls).parameters)

    def test_swap_both_source_atoms_and_landmarks_preserves_source_kernel(self):
        swapped, mapping = controls.source_state_swap(self.metadata, self.train, self.test, self.state)
        self.assertEqual(mapping, {"A": "B", "B": "A", "C": "C"})
        np.testing.assert_array_equal(swapped[self.test], self.state[self.test])
        landmarks = controls.core.legacy.choose_landmarks(self.metadata, self.train, 8, 20260914)
        correct = controls.cosine_similarity(self.state, self.state[landmarks])
        changed = controls.cosine_similarity(swapped, swapped[landmarks])
        np.testing.assert_allclose(correct[self.train], changed[self.train], atol=2e-12, rtol=0)
        self.assertGreater(float(np.max(np.abs(correct[self.test] - changed[self.test]))), 0)
        invalid = self.state.copy()
        invalid[self.test[1], 0] += 1e-5
        with self.assertRaisesRegex(ValueError, "exactly constant"):
            controls.source_state_swap(self.metadata, self.train, self.test, invalid)

    def test_constant_target_broadcast_and_na_gene_correlations(self):
        prediction, audit, _, _ = self.fit()
        control = prediction[controls.method_order(self.config)[1:].index(controls.CONTROL)]
        np.testing.assert_array_equal(control.view(np.uint32), np.broadcast_to(control[0].view(np.uint32), control.shape))
        self.assertTrue(audit["target_state_unique_predict_then_broadcast"])
        truth = np.random.default_rng(255).normal(size=control.shape)
        methods = [controls.REFERENCE, controls.CONTROL]
        baseline = np.zeros_like(control)
        _, gene, summary = controls.score_subset(np.stack([baseline, control]), truth,
            self.metadata.iloc[self.test].reset_index(drop=True), self.panel, "primary", 2, methods=methods)
        subset = gene[gene.method.eq(controls.CONTROL)]
        self.assertTrue(subset.spearman.isna().all())
        self.assertFalse(subset.spearman_valid.any())
        self.assertTrue(subset.pair_order_accuracy.eq(0.5).all())
        self.assertEqual(summary.loc[summary.method.eq(controls.CONTROL), "gene_score_valid_n"].item(), 0)

    def test_fixed_kernel_formulas_and_source_only_parameters(self):
        before = self.y.copy(), self.state.copy(), self.random.copy()
        prediction, audit, params, features = self.fit()
        landmarks = np.asarray(audit["landmark_rows"])
        self.assertTrue(set(landmarks) <= set(self.train))
        prefix = "bge_entity_exposure"
        x = self.embeddings[("bge_m3", "entity_exposure")]
        kp = controls.cosine_similarity(x, x[landmarks])
        np.testing.assert_array_equal(features[prefix + "__uniform_additive__control_state__features"],
                                      (kp + features["state_kernel_correct"]) / 2)
        np.testing.assert_array_equal(features[prefix + "__source_mapping_swap__control_state__features"],
                                      kp * features["state_kernel_source_swapped"])
        method = prefix + "__uniform_additive__control_state"
        np.testing.assert_array_equal(params[method]["feature_mean"], features[method + "__features"][self.train].mean(axis=0))
        for old, new in zip(before, [self.y, self.state, self.random]):
            np.testing.assert_array_equal(old, new)
        self.assertEqual(prediction.shape, (15, 12, 7))
        self.assertTrue(np.isfinite(prediction).all())

    def test_subset_matches_full_core_exactly_on_synthetic_data(self):
        rng = np.random.default_rng(7718)
        methods = controls.core.METHODS
        prediction = rng.normal(size=(len(methods), len(self.test), len(self.panel))).astype(np.float32)
        truth = rng.normal(size=prediction.shape[1:])
        metadata = self.metadata.iloc[self.test].reset_index(drop=True)
        selected = [controls.REFERENCE, "bge_entity_exposure", "bge_entity_exposure__control_state"]
        full = controls.core.score_fold(prediction, truth, metadata, self.panel, "primary", 2, methods=methods)
        subset = controls.score_subset(prediction[[methods.index(name) for name in selected]], truth,
            metadata, self.panel, "primary", 2, methods=selected)
        for entire, limited in zip(full, subset):
            expected = entire[entire.method.isin(selected)].reset_index(drop=True)
            pd.testing.assert_frame_equal(expected, limited, check_exact=True)

    def test_paired_deltas_join_ids_before_aggregation(self):
        minimal = {"encoders": self.config["encoders"]}
        records = []
        for _, method, reference in controls.planned_pairs(minimal):
            for name in [method, reference]:
                for i, error in enumerate([0.2, 0.8]):
                    records.append(dict(atomic_id=f"a{i}", source_entity_key=f"d{i}", cell_line="C", dose_value=10,
                        time=24, cohort="primary", method=name, mae=error, rmse=error + 0.1, spearman=error))
        frame = pd.DataFrame(records).drop_duplicates(["atomic_id", "method"])
        old = frame[frame.method.str.endswith("_entity_exposure__control_state") & ~frame.method.eq(controls.RANDOM + controls.STATE)]
        new = frame[~frame.index.isin(old.index)]
        paired = controls.paired_query_deltas(new.iloc[::-1], old, minimal)
        self.assertEqual(len(paired), 28)
        self.assertTrue(paired.mae_improvement.eq(0).all())
        self.assertTrue(paired.spearman_paired_valid.all())


if __name__ == "__main__":
    unittest.main()
