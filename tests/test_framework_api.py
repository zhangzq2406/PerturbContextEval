"""Public input/dispatch boundaries; no biological experiment is generated."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from perturbcontextalign import (
    Dataset, MatrixData, CallableEncoder, PrecomputedEncoder,
    create_encoder, encode_conditions, evaluate, register_encoder, register_evaluator, run_config,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'examples/synthetic_implementation_fixture/config.json'


class DataIdentityTests(unittest.TestCase):
    def setUp(self):
        self.meta = pd.DataFrame({'condition_id': ['001', '002', '003'],
                                  'perturbation_id': ['a', 'b', 'c']})
        self.values = np.array([[1., 2.], [-3., 4.], [5., -6.]])

    def test_vectors_reordered_by_ids_not_row_position(self):
        order = [2, 0, 1]
        data = Dataset('test', self.meta,
                       {'view': MatrixData(self.values[order], self.meta.condition_id.to_numpy()[order])})
        np.testing.assert_array_equal(data.embeddings['view'], self.values)
        self.assertTrue(data.alignment['representations']['view']['reordered'])
        self.assertEqual(data.condition_ids.tolist(), ['001', '002', '003'])
        self.assertIn('matrix_sha256', data.input_provenance['representations']['view'])

    def test_square_similarity_reorders_both_axes(self):
        similarity = np.array([[1., -.2, .3], [-.2, 1., .4], [.3, .4, 1.]])
        order = [2, 0, 1]
        matrix = MatrixData(similarity[np.ix_(order, order)],
                            self.meta.condition_id.to_numpy()[order], kind='similarity')
        data = Dataset('test', self.meta, {'view': matrix})
        np.testing.assert_array_equal(data.representation_similarities['view'], similarity)

    def test_duplicate_or_missing_ids_fail_without_dropping_rows(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            MatrixData(self.values, ['001', '001', '003'])
        with self.assertRaisesRegex(ValueError, 'missing.*extra'):
            Dataset('test', self.meta, {'view': MatrixData(self.values, ['001', '002', '004'])})
        with self.assertRaises(TypeError):
            Dataset('test', self.meta, {'view': self.values})

    def test_nonfinite_complex_and_undeclared_response_scale_rejected(self):
        with self.assertRaisesRegex(ValueError, 'finite numeric'):
            MatrixData([[np.nan], [1.], [2.]], self.meta.condition_id)
        with self.assertRaisesRegex(ValueError, 'finite numeric'):
            MatrixData(self.values.astype(complex), self.meta.condition_id)
        with self.assertRaisesRegex(ValueError, 'response_scale'):
            Dataset('test', self.meta, {'view': MatrixData(self.values, self.meta.condition_id)},
                    responses=MatrixData(self.values, self.meta.condition_id))

    def test_representation_names_cannot_collide_after_string_conversion(self):
        matrix = MatrixData(self.values, self.meta.condition_id)
        with self.assertRaisesRegex(ValueError, 'nonempty strings'):
            Dataset('test', self.meta, {1: matrix, '1': matrix})

    def test_metadata_and_working_arrays_cannot_drift_after_validation(self):
        data = Dataset('test', self.meta, {'view': MatrixData(self.values, self.meta.condition_id)})
        data.conditions = data.conditions.iloc[::-1].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, 'changed after validation'):
            evaluate(data, [{'type': 'alignment', 'representation': 'view'}])
        data = Dataset('test', self.meta, {'view': MatrixData(self.values, self.meta.condition_id)})
        data.conditions['new_context'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'metadata table'):
            evaluate(data, [{'type': 'alignment', 'representation': 'view'}])
        data = Dataset('test', self.meta, {'view': MatrixData(self.values, self.meta.condition_id)})
        with self.assertRaises(ValueError):
            data.embeddings['view'][0, 0] = 99
        data.embeddings['view'].setflags(write=True)
        data.embeddings['view'][0, 0] = 99
        with self.assertRaisesRegex(ValueError, 'working matrices'):
            evaluate(data, [{'type': 'alignment', 'representation': 'view'}])

    def test_tabular_input_preserves_leading_zero_ids_and_negative_values(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.meta.to_csv(folder/'conditions.tsv', sep='\t', index=False)
            pd.DataFrame({'condition_id': ['003', '001', '002'],
                          'feature_a': [5., 1., -3.], 'feature_b': [-6., 2., 4.]}).to_csv(
                              folder/'vectors.tsv', sep='\t', index=False)
            spec = {'name': 'tabular', 'conditions': {'path': 'conditions.tsv'},
                    'representations': {'view': {'path': 'vectors.tsv'}}}
            data = Dataset.from_config(spec, folder)
            np.testing.assert_array_equal(data.embeddings['view'], self.values)
            self.assertEqual(data.condition_ids.tolist(), self.meta.condition_id.tolist())


class ProtocolBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.data = Dataset.from_config(FIXTURE)
        self.config = json.loads(FIXTURE.read_text())

    def test_example_runs_all_layers_and_separate_primary_fine_protocols(self):
        report = evaluate(self.data, self.config['tasks'], seed=23)
        self.assertEqual(len(report.tasks), 7)
        protocols = {row['protocol'] for row in report.results}
        self.assertTrue({'primary_knn', 'fine_landmark_ridge', 'primary_lexrounded',
                         'fine_expected_ties', 'fine_cosine_geometry', 'fine_fixed_ridge'} <= protocols)
        self.assertTrue({'information_retention', 'response_correspondence', 'predictive_utility'} <=
                        {row['layer'] for row in report.results})
        utility = next(t for t in report.tasks if t['configuration']['type'] == 'utility')
        audit = utility['audit']
        self.assertTrue(set(audit['landmark_ids']).issubset(audit['train_ids']))
        self.assertFalse(set(audit['train_ids']) & set(audit['test_ids']))
        self.assertEqual(utility['result']['metric_status']['drug_order'], 'inapplicable')
        group_rows = [row for row in report.results if row['task_type'] == 'utility' and row['group'] != 'all']
        self.assertTrue(any(row['metric'] == 'drug_order' for row in group_rows))

    def test_missing_responses_or_split_is_inapplicable_not_fitted(self):
        no_responses = Dataset('no-responses', self.data.conditions, self.data.representations)
        utility = copy.deepcopy(self.config['tasks'][-1])
        report = evaluate(no_responses, [utility])
        self.assertEqual(report.tasks[0]['result']['status'], 'inapplicable')
        self.assertTrue(all(row['value'] is None for row in report.results))
        utility.pop('split')
        report = evaluate(self.data, [utility])
        self.assertEqual(report.tasks[0]['result']['status'], 'inapplicable')
        self.assertNotIn('fit_audit', report.tasks[0]['result']['details'])

    def test_overlapping_conditions_and_heldout_landmarks_fail(self):
        task = copy.deepcopy(self.config['tasks'][0])
        task['split'] = {'train_ids': ['fixture_00_d1'], 'test_ids': ['fixture_00_d1']}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            evaluate(self.data, [task])
        task['split'] = {'column': 'split'}
        task.pop('max_landmarks')
        task['landmark_ids'] = ['fixture_11_d1']
        with self.assertRaisesRegex(ValueError, 'training'):
            evaluate(self.data, [task])

    def test_readout_group_overlap_is_rejected(self):
        task = copy.deepcopy(self.config['tasks'][0])
        task['group_columns'] = ['cell_context']
        with self.assertRaisesRegex(ValueError, 'groups overlap'):
            evaluate(self.data, [task])

    def test_primary_knn_cannot_hide_unused_ridge_parameters(self):
        task = copy.deepcopy(self.config['tasks'][1])
        task['max_landmarks'] = 3
        with self.assertRaisesRegex(ValueError, 'does not use ridge landmarks'):
            evaluate(self.data, [task])
        task.pop('max_landmarks')
        task['alpha'] = 10
        with self.assertRaises(ValueError):
            evaluate(self.data, [task])

    def test_retrieval_protocols_have_explicit_positive_contracts(self):
        primary = copy.deepcopy(self.config['tasks'][3])
        primary['protocol'] = 'fine_expected_ties'
        with self.assertRaisesRegex(ValueError, 'unique target labels'):
            evaluate(self.data, [primary])
        task = copy.deepcopy(self.config['tasks'][2])
        task['candidate_representation'] = 'identity'
        with self.assertRaisesRegex(ValueError, 'self retrieval'):
            evaluate(self.data, [task])

    def test_precomputed_geometry_alignment_and_utility_applicability(self):
        from perturbcontextalign.metrics import cosine_matrix
        ids = self.data.condition_ids
        data = Dataset('geometry', self.data.conditions,
                       {'complete': MatrixData(cosine_matrix(self.data.embeddings['complete']), ids, kind='similarity')},
                       response_similarity=MatrixData(cosine_matrix(self.data.response_values), ids, kind='similarity'))
        report = evaluate(data, [self.config['tasks'][4], self.config['tasks'][-1]])
        self.assertEqual(report.tasks[0]['result']['status'], 'ok')
        self.assertEqual(report.tasks[1]['result']['status'], 'inapplicable')

    def test_explicit_readout_folds_produce_pooled_oof_with_id_audit(self):
        folds = []
        ids = self.data.condition_ids.tolist()
        for block in range(3):
            test = ids[block * 8:(block + 1) * 8]
            folds.append({'train_ids': [name for name in ids if name not in test], 'test_ids': test})
        task = {'type': 'readout', 'representation': 'complete', 'target': 'dose',
                'protocol': 'primary_knn', 'n_neighbors': 3, 'folds': folds,
                'group_columns': ['perturbation_id']}
        report = evaluate(self.data, [task])
        result = report.tasks[0]['result']
        self.assertEqual(result['counts']['n_test'], 24)
        self.assertEqual(result['counts']['n_unassigned'], 0)
        self.assertEqual(len(report.tasks[0]['audit']['folds']), 3)
        covered = []
        for fold in report.tasks[0]['audit']['folds']:
            self.assertFalse(set(fold['train_ids']) & set(fold['test_ids']))
            covered.extend(fold['test_ids'])
        self.assertEqual(set(covered), set(ids))
        task['split'] = {'column': 'split'}
        with self.assertRaisesRegex(ValueError, 'folds or one split'):
            evaluate(self.data, [task])

    def test_boolean_metric_parameters_are_not_silently_cast_to_integers(self):
        task = copy.deepcopy(self.config['tasks'][4]); task['k'] = True
        with self.assertRaisesRegex(ValueError, 'k must be an integer'):
            evaluate(self.data, [task])

    def test_unknown_options_and_protocols_are_rejected(self):
        task = copy.deepcopy(self.config['tasks'][4]); task['max_dense_byts'] = 1
        with self.assertRaisesRegex(ValueError, 'unknown alignment task fields'):
            evaluate(self.data, [task])
        task.pop('max_dense_byts'); task['protocol'] = 'fine_cosine_geometery'
        with self.assertRaisesRegex(ValueError, 'unknown alignment protocol'):
            evaluate(self.data, [task])
        config = copy.deepcopy(self.config); config['dataset']['response_sacle'] = 'typo'
        with self.assertRaisesRegex(ValueError, 'unknown dataset specification fields'):
            Dataset.from_config(config, FIXTURE.parent)

    def test_dense_budget_fails_explicitly_without_sampling(self):
        task = copy.deepcopy(self.config['tasks'][4]); task['max_dense_bytes'] = 1
        with self.assertRaises((ValueError, MemoryError)):
            evaluate(self.data, [task])

    def test_default_prediction_eligibility_preserves_19_vs_20_boundary(self):
        rng = np.random.default_rng(52)
        ids = np.asarray([f'threshold_{i}' for i in range(25)])
        meta = pd.DataFrame({'condition_id': ids, 'perturbation_id': ids, 'context': 'one'})
        data = Dataset('threshold_implementation_fixture', meta,
                       {'view': MatrixData(rng.normal(size=(25, 4)), ids)},
                       responses=MatrixData(rng.normal(size=(25, 3)), ids),
                       response_scale='synthetic_test_only')
        task = {'type': 'utility', 'representation': 'view', 'alpha': 1,
                'split': {'train_ids': ids[:5].tolist(), 'test_ids': ids[5:24].tolist()},
                'context_columns': ['context']}
        short = evaluate(data, [task])
        self.assertEqual(short.tasks[0]['result']['metric_status']['drug_order'], 'inapplicable')
        self.assertIsNotNone(short.tasks[0]['result']['metrics']['mae'])
        row = next(row for row in short.results if row['metric'] == 'drug_order' and row['group'] == 'all')
        self.assertTrue(row['reason'])
        task['split']['test_ids'] = ids[5:].tolist()
        enough = evaluate(data, [task])
        self.assertEqual(enough.tasks[0]['result']['metric_status']['drug_order'], 'ok')

    def test_strict_json_null_states_html_escaping_and_no_overwrite(self):
        constant = self.data.conditions.copy()
        constant['constant'] = 'one'
        data = Dataset('<script>unsafe</script>', constant, self.data.representations)
        task = copy.deepcopy(self.config['tasks'][0]); task['target'] = 'constant'
        report = evaluate(data, [task])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'report'
            report.write(out)
            payload = json.loads((out/'report.json').read_text(), parse_constant=lambda value: self.fail(value))
            self.assertTrue(all(r['value'] is None for r in payload['results']))
            self.assertNotIn('<script>unsafe</script>', (out/'report.html').read_text())
            self.assertIn('&lt;script&gt;', (out/'report.html').read_text())
            with self.assertRaises(FileExistsError):
                report.write(out)


class ExtensionAndCliTests(unittest.TestCase):
    def test_encoder_protocol_registry_and_missing_vectors(self):
        register_encoder('unit-test-callback', lambda: CallableEncoder(lambda texts: np.ones((len(texts), 2))))
        self.assertEqual(create_encoder('unit-test-callback').encode(['x', 'y']).shape, (2, 2))
        with self.assertRaisesRegex(ValueError, 'already registered'):
            register_encoder('unit-test-callback', lambda: None)
        with self.assertRaisesRegex(ValueError, 'no precomputed vector'):
            PrecomputedEncoder({'x': [1, 2]}).encode(['y'])
        with self.assertRaisesRegex(ValueError, 'one nonempty vector'):
            CallableEncoder(lambda texts: [[1, 2]]).encode(['x', 'y'])

    def test_encoding_explicit_text_view_binds_the_same_condition_ids(self):
        conditions = pd.DataFrame({'condition_id': ['c2', 'c1'],
                                   'description': ['second', 'first'], 'unused_donor': ['a', 'b']})
        adapter = PrecomputedEncoder({'first': [1, 0], 'second': [0, 1]})
        matrix = encode_conditions(conditions, adapter, text_column='description',
                                   provenance={'model_revision': 'test-lookup'})
        self.assertEqual(matrix.condition_ids.tolist(), ['c2', 'c1'])
        np.testing.assert_array_equal(matrix.values, [[0, 1], [1, 0]])
        self.assertEqual(matrix.provenance['text_column'], 'description')
        self.assertEqual(matrix.provenance['model_revision'], 'test-lookup')
        self.assertNotIn('unused_donor', matrix.provenance)

    def test_normalizing_large_finite_encoder_vectors_fails_explicitly(self):
        for value in [1e30, 1e300, 1e-50]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'float32'):
                CallableEncoder(lambda texts: np.full((len(texts), 2), value), normalize=True).encode(['x'])

    def test_minimal_import_does_not_import_optional_model_stacks(self):
        script = '''import builtins\noriginal=builtins.__import__\ndef guarded(name,*a,**k):\n    if name.split('.')[0] in {'torch','transformers','sentence_transformers'}: raise RuntimeError(name)\n    return original(name,*a,**k)\nbuiltins.__import__=guarded\nimport perturbcontextalign\nassert 'precomputed' in perturbcontextalign.available_encoders()\n'''
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_custom_evaluator_records_separate_metrics(self):
        register_evaluator('unit-test-custom', lambda dataset, task, seed: {
            'status': 'ok', 'metrics': {'condition_count': len(dataset.condition_ids)},
            'counts': {}, 'details': {'seed': seed}})
        report = evaluate(Dataset.from_config(FIXTURE), [{'type': 'unit-test-custom'}], seed=7)
        self.assertEqual(report.results[0]['value'], 24)
        self.assertEqual(report.results[0]['layer'], 'custom')

    def test_cli_resolves_inputs_relative_to_config_from_other_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'result'
            result = subprocess.run([sys.executable, '-m', 'perturbcontextalign', 'evaluate',
                                     str(FIXTURE), '--output', str(out)],
                                    cwd=directory, env={**os.environ, 'PYTHONPATH': str(ROOT)},
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['tasks'], 7)
            self.assertEqual({p.name for p in out.iterdir()},
                             {'report.json', 'report.html', 'results.tsv', 'manifest.json'})
            self.assertEqual(json.loads((out/'manifest.json').read_text())['omitted_condition_rows'], 0)


if __name__ == '__main__':
    unittest.main()
