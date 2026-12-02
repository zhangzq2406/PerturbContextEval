"""Protocol regression and failure-mode checks against audited legacy code.

Small deterministic arrays exercise software contracts. They are not new
biological experiments and do not augment the published benchmark results.
"""
from pathlib import Path
import ast
import hashlib
import importlib.util
import json
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

from perturbcontextalign.evaluation import (
    readout_metrics, readout_oof_metrics, retrieval_metrics, alignment_metrics, utility_metrics,
)
from perturbcontextalign import metrics

ROOT = Path(__file__).resolve().parents[1]


def module(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location('_oracle_' + path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def extracted(relative, names, constants=None):
    source = (ROOT / relative).read_text()
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'np': np, 'rankdata': rankdata, **(constants or {})}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), relative, 'exec'), namespace)
    return namespace


LEGACY_ALIGNMENT = module('src/fine/code/effect_alignment_metrics.py')
LEGACY_PREDICTION = module('src/fine/code/prediction_metrics.py')
LEGACY_RIDGE = module('src/fine/code/landmark_decoder.py')
LEGACY_RETRIEVAL = extracted('src/fine/code/run_information_fidelity.py', {'expected_tie_retrieval'}, {'require': lambda condition, message: None if condition else (_ for _ in ()).throw(ValueError(message))})
LEGACY_PRIMARY = extracted('src/context_retention/context_retention_pipeline.py', {'rank_from_scores', 'l2_dense'}, {'RETRIEVAL_SCORE_DECIMALS': 8})
LEGACY_OP3 = extracted('src/context_insight/op3_shrinkage.py', {'require', 'finite_mean', 'gene_spearman', 'condition_mae', 'score'})


class KernelSourceIdentity(unittest.TestCase):
    def test_vendored_scientific_modules_are_original_bytes(self):
        for old, new in [
            ('src/fine/code/effect_alignment_metrics.py', 'alignment.py'),
            ('src/fine/code/prediction_metrics.py', 'prediction.py'),
            ('src/fine/code/landmark_decoder.py', 'landmark.py'),
        ]:
            self.assertEqual((ROOT / old).read_bytes(), (ROOT / 'perturbcontextalign/_kernels' / new).read_bytes())

    def test_extracted_functions_retain_exact_ast(self):
        for old, new, names in [
            ('src/context_insight/op3_shrinkage.py', 'op3.py', ['require', 'finite_mean', 'gene_spearman', 'condition_mae', 'score']),
            ('src/context_retention/context_retention_pipeline.py', 'primary.py', ['l2_dense', 'rank_from_scores']),
        ]:
            original = {node.name: ast.dump(node, include_attributes=False) for node in ast.parse((ROOT / old).read_text()).body if isinstance(node, ast.FunctionDef)}
            current = {node.name: ast.dump(node, include_attributes=False) for node in ast.parse((ROOT / 'perturbcontextalign/_kernels' / new).read_text()).body if isinstance(node, ast.FunctionDef)}
            for name in names:
                self.assertEqual(original[name], current[name])


class AlignmentProtocol(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(110)
        self.x = rng.normal(size=(15, 5))
        self.y = rng.normal(size=(15, 8))
        self.x[1] = self.x[0]  # Representation ties remain genuine ties.

    def test_exact_original_geometry_and_query_scores(self):
        sx = LEGACY_ALIGNMENT.cosine_matrix(self.x)
        sy = LEGACY_ALIGNMENT.cosine_matrix(self.y)
        rel, idcg, random, status, unique = LEGACY_ALIGNMENT.prepare_truth(sy)
        ndcg = LEGACY_ALIGNMENT.score_neighbors(sx, rel, idcg)
        result = alignment_metrics(self.x, self.y)
        upper = np.triu_indices(len(self.x), 1)
        self.assertEqual(result['metrics']['rsa'], LEGACY_ALIGNMENT.rank_correlation(sy[upper], sx[upper]))
        np.testing.assert_array_equal(result['details']['ndcg'], ndcg)
        np.testing.assert_array_equal(result['details']['random_ndcg'], random)
        np.testing.assert_array_equal(result['details']['excess_ndcg'], ndcg - random)
        self.assertEqual(result['details']['query_status'], status.tolist())
        self.assertEqual(result['metrics']['excess_ndcg_at_k'], float((ndcg - random).mean()))

    def test_similarity_input_equals_vector_input(self):
        a = alignment_metrics(self.x, self.y)
        b = alignment_metrics(representation_similarity=metrics.cosine_matrix(self.x), response_similarity=metrics.cosine_matrix(self.y))
        self.assertEqual(a, b)

    def test_constant_representation_preserves_negative_or_zero_excess(self):
        result = alignment_metrics(np.ones_like(self.x), self.y)
        self.assertIsNone(result['metrics']['rsa'])
        self.assertEqual(result['metric_status']['rsa'], 'undefined')
        np.testing.assert_allclose(result['details']['excess_ndcg'], 0, atol=2e-16)

    def test_negative_rsa_and_excess_are_preserved(self):
        vectors = np.random.default_rng(5).normal(size=(15, 200))
        similarity = metrics.cosine_matrix(vectors)
        opposite = 2 * np.eye(15) - similarity
        # Both are valid Gram matrices (diag=1, positive eigenvalues); all
        # off-diagonal orderings are reversed, giving genuinely negative RSA.
        self.assertGreater(np.linalg.eigvalsh(opposite).min(), 0)
        result = alignment_metrics(representation_similarity=similarity, response_similarity=opposite)
        self.assertAlmostEqual(result['metrics']['rsa'], -1.)
        self.assertLess(result['metrics']['excess_ndcg_at_k'], 0)

    def test_small_groups_keep_rsa_and_mark_neighbors_inapplicable(self):
        result = alignment_metrics(self.x[:11], self.y[:11])
        self.assertEqual(result['counts']['n_conditions'], 11)
        self.assertIsNotNone(result['metrics']['rsa'])
        self.assertEqual(result['metric_status']['ndcg_at_k'], 'inapplicable')
        self.assertEqual(result['details']['query_status'], ['INSUFFICIENT_CANDIDATES'] * 11)

    def test_uninformative_response_geometry_is_not_zero_alignment(self):
        truth = np.eye(15)
        result = alignment_metrics(self.x, response_similarity=truth)
        self.assertIsNone(result['metrics']['rsa'])
        self.assertIsNone(result['metrics']['ndcg_at_k'])
        self.assertEqual(result['metric_status']['ndcg_at_k'], 'undefined')
        self.assertEqual(result['details']['query_status'], ['UNINFORMATIVE_TRUTH'] * 15)
        json.dumps(result, allow_nan=False)

    def test_groups_are_separate_not_macro_pooled(self):
        result = alignment_metrics(self.x, self.y, groups=['first'] * 7 + ['second'] * 8)
        self.assertEqual(result['metrics'], {})
        self.assertEqual(result['counts']['n_groups'], 2)
        children = result['details']['groups']
        self.assertEqual(sum(row['result']['counts']['n_conditions'] for row in children), 15)
        self.assertEqual(children[0]['result'], alignment_metrics(self.x[:7], self.y[:7]))

    def test_dense_budget_fails_before_cosine_and_can_be_explicitly_disabled(self):
        with mock.patch('perturbcontextalign.evaluation.cosine_matrix', side_effect=AssertionError('cosine must not be allocated')):
            with self.assertRaisesRegex(ValueError, 'estimated working set'):
                alignment_metrics(self.x, self.y, max_dense_bytes=1)
        default = alignment_metrics(self.x, self.y)
        disabled = alignment_metrics(self.x, self.y, max_dense_bytes=None)
        self.assertEqual(default['metrics'], disabled['metrics'])
        self.assertIsNone(disabled['details']['dense_memory']['budget_bytes'])
        self.assertGreater(default['details']['dense_memory']['estimated_bytes'], 0)

    def test_grouped_raw_arrays_never_build_full_cohort_cosines(self):
        rng = np.random.default_rng(40)
        x, y = rng.normal(size=(24, 5)), rng.normal(size=(24, 6))
        groups = ['a'] * 8 + ['b'] * 8 + ['c'] * 8
        with self.assertRaises(ValueError):
            alignment_metrics(x, y, max_dense_bytes=20000)
        with mock.patch('perturbcontextalign.evaluation.cosine_matrix', wraps=metrics.cosine_matrix) as cosine:
            grouped = alignment_metrics(x, y, groups=groups, max_dense_bytes=20000)
        self.assertEqual(cosine.call_count, 6)
        self.assertTrue(all(call.args[0].shape[0] == 8 for call in cosine.call_args_list))
        self.assertFalse(grouped['details']['dense_memory']['whole_cohort_cosine_materialized'])
        self.assertGreater(grouped['details']['dense_memory']['estimated_ungrouped_bytes'], 20000)
        self.assertLess(grouped['details']['dense_memory']['max_group_estimated_bytes'], 20000)
        self.assertEqual(sum(child['result']['counts']['n_conditions'] for child in grouped['details']['groups']), 24)

    def test_precomputed_group_budget_checks_before_block_copy(self):
        sx, sy = metrics.cosine_matrix(self.x), metrics.cosine_matrix(self.y)
        with mock.patch('perturbcontextalign.evaluation.np.ix_', side_effect=AssertionError('block must not be copied')):
            with self.assertRaisesRegex(ValueError, 'group estimated working set'):
                alignment_metrics(representation_similarity=sx, response_similarity=sy,
                                  groups=['a'] * 7 + ['b'] * 8, max_dense_bytes=1)

    def test_parent_group_status_reflects_unavailable_children(self):
        result = alignment_metrics(self.x[:4], self.y[:4], groups=['a', 'a', 'b', 'b'])
        self.assertEqual(result['status'], 'undefined')
        self.assertEqual(result['metrics'], {})
        self.assertTrue(all(child['result']['status'] == 'undefined' for child in result['details']['groups']))

    def test_dense_budget_requires_positive_integer_or_none(self):
        for invalid in [True, 0, -1, 100.5]:
            with self.assertRaises(ValueError):
                alignment_metrics(self.x, self.y, max_dense_bytes=invalid)

    def test_bad_geometry_is_an_error(self):
        for kwargs in [
            {'X': self.x, 'responses': np.zeros_like(self.y)},
            {'X': self.x, 'responses': self.y[:-1]},
            {'X': self.x.astype(complex), 'responses': self.y},
            {'X': self.x, 'responses': self.y, 'k': 0},
            {'X': self.x, 'responses': self.y, 'k': True},
        ]:
            with self.assertRaises(ValueError):
                alignment_metrics(**kwargs)


class RetrievalProtocol(unittest.TestCase):
    def test_fine_expected_ties_match_original(self):
        query = np.array([[1., 0.], [0., 0.], [-1., 0.]])
        candidates = np.array([[1., 0.], [1., 0.], [-1., 0.], [0., 1.]])
        targets = np.array([1, 2, 2])
        result = retrieval_metrics(query, candidates, targets)
        oracle = LEGACY_RETRIEVAL['expected_tie_retrieval'](LEGACY_RIDGE.cosine_similarity(query, candidates), targets)
        self.assertEqual(result['metrics']['mrr'], float(oracle['expected_mrr'].mean()))
        self.assertEqual(result['metrics']['hit_at_1'], float(oracle['expected_hit1'].mean()))
        np.testing.assert_array_equal(result['details']['n_tied'], oracle['n_tied'])
        self.assertEqual(result['details']['expected_hit1'][1], .25)

    def test_primary_multiple_positive_rounded_lex_ties(self):
        q = np.array([[1., 0.]], dtype=np.float32)
        first = np.array([.012345676, .012345677, .012345676], dtype=np.float32)
        c = np.c_[first, np.sqrt(1 - first**2)].astype(np.float32)
        labels, ids = np.array(['A', 'A', 'B']), np.array(['z', 'a', '0'])
        result = retrieval_metrics(q, c, protocol='primary_lexrounded', query_labels=['A'], candidate_labels=labels, candidate_ids=ids, pre_normalized=True)
        rank, score, uid = LEGACY_PRIMARY['rank_from_scores'](c @ q[0], np.array([0, 1]), ids)
        self.assertEqual(result['details']['ranks'], [rank])
        self.assertEqual(result['details']['first_positive_id'], [uid])
        self.assertEqual(result['metrics']['mrr'], 1 / rank)
        self.assertEqual(result['details']['positive_n'], [2])
        order = [2, 0, 1]
        permuted = retrieval_metrics(q, c[order], protocol='primary_lexrounded', query_labels=['A'], candidate_labels=labels[order], candidate_ids=ids[order], pre_normalized=True)
        self.assertEqual(result['metrics'], permuted['metrics'])

    def test_primary_normalization_matches_original_helper(self):
        q, c = np.array([[4., 0.], [0., 3.]]), np.array([[2., 0.], [0., 9.]])
        result = retrieval_metrics(q, c, protocol='primary_lexrounded', query_labels=['a', 'b'], candidate_labels=['a', 'b'], candidate_ids=['one', 'two'])
        same = retrieval_metrics(LEGACY_PRIMARY['l2_dense'](q), LEGACY_PRIMARY['l2_dense'](c), protocol='primary_lexrounded', query_labels=['a', 'b'], candidate_labels=['a', 'b'], candidate_ids=['one', 'two'], pre_normalized=True)
        self.assertEqual(result['metrics'], same['metrics'])

    def test_retrieval_errors_instead_of_dropping_queries(self):
        for call in [
            lambda: retrieval_metrics([[1, 0]], [[1, 0]], [2]),
            lambda: retrieval_metrics([[1, 0]], [[1, 0]], [True]),
            lambda: retrieval_metrics([[1, 0]], [[1, 0]], protocol='primary_lexrounded', query_labels=['missing'], candidate_labels=['a'], candidate_ids=['id']),
            lambda: retrieval_metrics([[1, 0]], [[1, 0], [1, 0]], protocol='primary_lexrounded', query_labels=['a'], candidate_labels=['a', 'a'], candidate_ids=['id', 'id']),
        ]:
            with self.assertRaises(ValueError): call()

    def test_primary_unrepresentable_norms_fail_before_ranking(self):
        settings = dict(protocol='primary_lexrounded', query_labels=['a'],
                        candidate_labels=['a'], candidate_ids=['one'])
        for extreme in (1e30, 1e-30, 1e-50):
            for query, candidate in (([[extreme, 0]], [[1., 0]]),
                                     ([[1., 0]], [[extreme, 0]])):
                with self.subTest(extreme=extreme, query=query):
                    with mock.patch('perturbcontextalign.evaluation.l2_dense',
                                    side_effect=AssertionError('must validate before normalization')):
                        with self.assertRaisesRegex(ValueError, 'norms.*float32'):
                            retrieval_metrics(query, candidate, **settings)
        zeros = retrieval_metrics([[0., 0]], [[0., 0]], **settings)
        self.assertEqual(zeros['metrics']['hit_at_1'], 1.)


class ReadoutAndUtility(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(51)
        self.x = rng.normal(size=(20, 6))
        self.y = rng.normal(size=(20, 7))
        self.labels = np.array(['a', 'b'] * 10)
        self.train, self.test, self.landmarks = np.arange(12), np.arange(12, 20), np.array([0, 2, 4, 7, 10])
        self.alpha = 7.

    def test_fine_readout_exact_original_ridge_protocol(self):
        result = readout_metrics(self.x, self.labels, self.train, self.test, alpha=self.alpha, landmark_indices=self.landmarks)
        kernel = LEGACY_RIDGE.cosine_similarity(self.x, self.x[self.landmarks])
        truth = np.array([0 if x == 'a' else 1 for x in self.labels])
        model = LEGACY_RIDGE.LandmarkRidge(self.alpha).fit(kernel[self.train], np.eye(2)[truth[self.train]])
        scores = model.predict(kernel[self.test])
        np.testing.assert_array_equal(result['details']['scores'], scores)
        self.assertEqual(result['metrics']['macro_f1'], f1_score(truth[self.test], scores.argmax(axis=1), average='macro', zero_division=0))
        self.assertEqual(result['details']['fit_audit']['coefficient_float64_sha256'], hashlib.sha256(model.coef_.tobytes()).hexdigest())

    def test_primary_knn_matches_original_dense_classifier(self):
        result = readout_metrics(self.x, self.labels, self.train, self.test, protocol='primary_knn')
        x = self.x.astype(np.float32)
        model = KNeighborsClassifier(n_neighbors=5, metric='cosine', algorithm='brute', weights='uniform', n_jobs=-1)
        model.fit(x[self.train], self.labels[self.train]); pred = model.predict(x[self.test])
        self.assertEqual(result['details']['prediction'], pred.tolist())
        self.assertEqual(result['metrics']['balanced_accuracy'], balanced_accuracy_score(self.labels[self.test], pred))
        self.assertEqual(result['metrics']['macro_f1'], f1_score(self.labels[self.test], pred, average='macro'))

    def test_oof_pools_predictions_before_scoring(self):
        # Unequal fold sizes expose the difference from mean per-fold F1.
        test_sets = [np.arange(3), np.arange(3, 11), np.arange(11, 20)]
        folds = [{'train_indices': np.setdiff1d(np.arange(20), test), 'test_indices': test} for test in test_sets]
        result = readout_oof_metrics(self.x, self.labels, folds, protocol='primary_knn')
        oracle = np.empty(20, dtype=self.labels.dtype)
        fold_f1 = []
        for fold in folds:
            train, test = fold['train_indices'], fold['test_indices']
            model = KNeighborsClassifier(n_neighbors=5, metric='cosine', algorithm='brute', weights='uniform', n_jobs=-1)
            model.fit(self.x[train].astype(np.float32), self.labels[train])
            oracle[test] = model.predict(self.x[test].astype(np.float32))
            fold_f1.append(f1_score(self.labels[test], oracle[test], average='macro', zero_division=0))
        self.assertEqual(result['details']['oof_prediction'], oracle.tolist())
        self.assertEqual(result['metrics']['macro_f1'], f1_score(self.labels, oracle, average='macro', zero_division=0))
        self.assertNotAlmostEqual(result['metrics']['macro_f1'], float(np.mean(fold_f1)))
        self.assertEqual(result['counts']['n_unassigned'], 0)

    def test_oof_rejects_test_reuse_and_requires_coverage(self):
        one = {'train_indices': self.train, 'test_indices': self.test}
        with self.assertRaises(ValueError):
            readout_oof_metrics(self.x, self.labels, [one, one], alpha=1)
        with self.assertRaises(ValueError):
            readout_oof_metrics(self.x, self.labels, [one], alpha=1)
        partial = readout_oof_metrics(self.x, self.labels, [one], alpha=1, require_full_coverage=False)
        self.assertEqual(partial['counts']['n_unassigned'], len(self.train))
        self.assertEqual(partial['counts']['n_test'], len(self.test))

    def test_constant_readout_target_is_inapplicable(self):
        result = readout_metrics(self.x, ['same'] * 20, self.train, self.test, alpha=1)
        self.assertEqual(result['status'], 'inapplicable')
        self.assertTrue(all(value is None for value in result['metrics'].values()))

    def test_missing_labels_and_boolean_alpha_are_not_categories_or_penalties(self):
        for missing in [None, np.nan, pd.NA, pd.NaT]:
            labels = self.labels.astype(object); labels[0] = missing
            with self.assertRaises(ValueError):
                readout_metrics(self.x, labels, self.train, self.test, alpha=1)
        with self.assertRaises(ValueError):
            readout_metrics(self.x, self.labels, self.train, self.test, alpha=True)

    def test_split_and_landmark_leakage_are_fatal(self):
        for kwargs in [
            {'train_indices': [0, 1], 'test_indices': [1, 2]},
            {'train_indices': [0, 1], 'test_indices': [2, 3], 'landmark_indices': [0, 2]},
            {'train_indices': [0, 0], 'test_indices': [2, 3]},
            {'train_indices': [0, 1], 'test_indices': [2, 3], 'group_labels': ['shared'] * 20},
        ]:
            with self.assertRaises(ValueError): readout_metrics(self.x, self.labels, alpha=1, **kwargs)

    def test_utility_matches_legacy_float32_prediction_and_float64_scores(self):
        result = utility_metrics(self.x, self.y, [f'drug{i}' for i in range(20)], self.train, self.test, alpha=self.alpha, landmark_indices=self.landmarks, context_labels=['fixed'] * 20, minimum_perturbations=2)
        kernel = LEGACY_RIDGE.cosine_similarity(self.x, self.x[self.landmarks])
        model = LEGACY_RIDGE.LandmarkRidge(self.alpha).fit(kernel[self.train], self.y[self.train])
        p = model.predict(kernel[self.test]).astype(np.float32).astype(np.float64)
        unit = LEGACY_PREDICTION.condition_metrics(p, self.y[self.test])
        summary, _ = LEGACY_OP3['score'](p, self.y[self.test])
        self.assertEqual(result['metrics']['mae'], float(unit['mae'].mean()))
        self.assertEqual(result['metrics']['rmse'], float(unit['rmse'].mean()))
        self.assertEqual(result['metrics']['drug_order'], summary['gene_spearman_mean'])
        self.assertEqual(result['metrics']['response_amplitude_ratio'], summary['sd_ratio_of_gene_means'])

    def test_target_truth_does_not_fit_model_or_standardization(self):
        first = utility_metrics(self.x, self.y, np.arange(20), self.train, self.test, alpha=1, context_labels=['fixed'] * 20, minimum_perturbations=2)
        changed = self.y.copy(); changed[self.test] += 1234.
        second = utility_metrics(self.x, changed, np.arange(20), self.train, self.test, alpha=1, context_labels=['fixed'] * 20, minimum_perturbations=2)
        self.assertEqual(first['details']['fit_audit'], second['details']['fit_audit'])
        self.assertNotEqual(first['metrics']['mae'], second['metrics']['mae'])

    def test_missing_context_and_duplicate_perturbations_do_not_pool_drug_order(self):
        no_context = utility_metrics(self.x, self.y, np.arange(20), self.train, self.test, alpha=1, minimum_perturbations=2)
        repeated = utility_metrics(self.x, self.y, ['same'] * 20, self.train, self.test, alpha=1, context_labels=['fixed'] * 20, minimum_perturbations=2)
        for result in [no_context, repeated]:
            self.assertIsNotNone(result['metrics']['mae'])
            self.assertIsNone(result['metrics']['drug_order'])
            self.assertEqual(result['metric_status']['drug_order'], 'inapplicable')

    def test_multiple_contexts_emit_separate_scores(self):
        contexts = ['training'] * 12 + ['contextA'] * 4 + ['contextB'] * 4
        result = utility_metrics(self.x, self.y, np.arange(20), self.train, self.test, alpha=1, context_labels=contexts, minimum_perturbations=2)
        self.assertIsNone(result['metrics']['drug_order'])
        self.assertEqual(len(result['details']['groups']), 2)
        self.assertTrue(all(row['result']['metrics']['drug_order'] is not None for row in result['details']['groups']))

    def test_constant_prediction_preserves_undefined_order_and_zero_amplitude(self):
        x = np.ones_like(self.x)
        result = utility_metrics(x, self.y, np.arange(20), self.train, self.test, alpha=1, context_labels=['fixed'] * 20, minimum_perturbations=2)
        self.assertIsNone(result['metrics']['drug_order'])
        self.assertEqual(result['metric_status']['drug_order'], 'undefined')
        self.assertEqual(result['metrics']['response_amplitude_ratio'], 0.)
        json.dumps(result, allow_nan=False)

    def test_default_twenty_perturbation_eligibility_and_explicit_override(self):
        rng = np.random.default_rng(60)
        x, y = rng.normal(size=(40, 6)), rng.normal(size=(40, 7))
        train, test19, test20 = np.arange(20), np.arange(20, 39), np.arange(20, 40)
        kwargs = dict(alpha=1, landmark_indices=np.arange(5), context_labels=['fixed'] * 40)
        below = utility_metrics(x, y, np.arange(40), train, test19, **kwargs)
        eligible = utility_metrics(x, y, np.arange(40), train, test20, **kwargs)
        overridden = utility_metrics(x, y, np.arange(40), train, test19, minimum_perturbations=2, **kwargs)
        self.assertIsNotNone(below['metrics']['mae'])
        self.assertEqual(below['metric_status']['drug_order'], 'inapplicable')
        self.assertEqual(below['metric_status']['response_amplitude_ratio'], 'inapplicable')
        self.assertEqual(below['details']['ordering_reason'], 'INSUFFICIENT_PERTURBATIONS')
        self.assertEqual(below['counts']['minimum_perturbations'], 20)
        self.assertIsNotNone(eligible['metrics']['drug_order'])
        self.assertIsNotNone(eligible['metrics']['response_amplitude_ratio'])
        self.assertIsNotNone(overridden['metrics']['drug_order'])
        self.assertEqual(overridden['details']['minimum_perturbations'], 2)
        self.assertEqual(below['metrics']['mae'], overridden['metrics']['mae'])

    def test_perturbation_minimum_requires_integer_at_least_two(self):
        for invalid in [True, 0, 1, 2.5]:
            with self.assertRaises(ValueError):
                utility_metrics(self.x, self.y, np.arange(20), self.train, self.test,
                                alpha=1, minimum_perturbations=invalid)

    def test_nonfinite_predictions_are_not_filtered(self):
        y = self.y.copy(); y[self.test[0], 0] = np.nan
        with self.assertRaises(ValueError): utility_metrics(self.x, y, np.arange(20), self.train, self.test, alpha=1, minimum_perturbations=2)


if __name__ == '__main__':
    unittest.main()
