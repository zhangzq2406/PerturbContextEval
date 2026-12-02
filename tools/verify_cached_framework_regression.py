"""Numerical regression on existing archived outputs; no new experiment.

The original arrays are read-only and stay outside the public release. The
report records cache hashes and estimation protocols, not private data paths.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perturbcontextalign.evaluation import alignment_metrics
from perturbcontextalign.metrics import LandmarkRidge, condition_metrics, gene_metrics, response_score

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--op3-archive', type=Path, required=True, help='Existing R3 archive with geometry/ and results/')
parser.add_argument('--sciplex-fold', type=Path, required=True, help='Existing e08 target56/MCF7 cache directory')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
R3, E08, OUT = args.op3_archive.resolve(), args.sciplex_fold.resolve(), args.output.resolve()
if OUT.exists():
    raise FileExistsError('Choose a new output directory')
OUT.mkdir(parents=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_function_module(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

reference = pd.read_csv(R3 / 'results/l2_task_metrics.tsv', sep='\t')
query_ref = pd.read_csv(R3 / 'results/l2_query_metrics.tsv', sep='\t')
records = []
for file in sorted((R3 / 'geometry').glob('kt_*.npz')):
    task = file.stem
    with np.load(file, allow_pickle=False) as cache:
        n = len(cache['atomic_id'])
        for key in sorted(k for k in cache.files if k.startswith('repr__')):
            model = key.removeprefix('repr__')
            result = alignment_metrics(representation_similarity=cache[key],
                response_similarity=cache['truth_cosine'], k=10, minimum_group_n=12)
            row = reference.loc[(reference.task_id == task) & (reference.model_key == model)]
            assert len(row) == 1
            row = row.iloc[0]
            pairs = {'rsa': 'rsa', 'ndcg_at_k': 'ndcg_mean',
                     'random_ndcg_at_k': 'random_ndcg_mean',
                     'excess_ndcg_at_k': 'excess_ndcg_mean'}
            errors = {}
            for new, old in pairs.items():
                errors[new] = abs(result['metrics'][new] - float(row[old]))
                assert errors[new] <= 2e-14, (task, model, new, errors[new])
            expected = query_ref.loc[(query_ref.task_id == task) & (query_ref.model_key == model)].sort_values('query_position')
            assert expected.atomic_id.tolist() == cache['atomic_id'].tolist()
            details = result['details']
            # The public protocol retains every query and its status. Locate
            # the per-query vectors by the documented metric detail keys.
            new_queries = details.get('ndcg', details.get('query_ndcg_at_k'))
            if new_queries is None:
                new_queries = details.get('query_ndcg')
            assert new_queries is not None, list(details)
            query_error = float(np.max(np.abs(np.asarray(new_queries, float)-expected.ndcg.to_numpy())))
            assert query_error <= 2e-14
            records.append({'dataset': 'OP3', 'task_id': task, 'model': model,
                'n_conditions': n, 'max_summary_absolute_error': max(errors.values()),
                'max_query_ndcg_absolute_error': query_error,
                'cache_sha256': sha(file), 'status': 'PASS'})
assert len(records) == 36
pd.DataFrame(records).to_csv(OUT / 'op3_geometry_regression.tsv', sep='\t', index=False)

# The e08 cache stores already constructed landmark features. Fit them
# directly; never treat them as raw embeddings and apply cosine a second time.
with np.load(E08 / 'kernels/bge_m3__C.npz', allow_pickle=False) as z:
    train_x, test_x = z['source_features'], z['query_features']
    train_id, test_id = z['source_atomic_id'], z['query_atomic_id']
with np.load(E08 / 'source_response.npz', allow_pickle=False) as z:
    assert np.array_equal(train_id, z['atomic_id'])
    train_y = z['source_y']
with np.load(E08 / 'truth.npz', allow_pickle=False) as z:
    assert np.array_equal(test_id, z['atomic_id'])
    truth = z['truth'].astype(np.float64)
with np.load(E08 / 'predictions.npz', allow_pickle=False) as z:
    assert np.array_equal(test_id, z['atomic_id'])
    index = z['method'].tolist().index('bge_m3__C')
    original_prediction = z['predictions'][index].astype(np.float64)
    all_methods = z['method'].astype(str)
    all_predictions = z['predictions'].astype(np.float64)
ridge = LandmarkRidge(alpha=10).fit(train_x, train_y)
new_prediction = ridge.predict(test_x)
with np.load(E08 / 'parameters/bge_m3__C.npz', allow_pickle=False) as z:
    parameter_errors = {name: float(np.max(np.abs(getattr(ridge, attr)-z[name])))
        for name, attr in [('feature_mean','feature_mean_'),('feature_scale','feature_scale_'),
                           ('target_mean','target_mean_'),('coef','coef_')]}
    assert max(parameter_errors.values()) < 2e-9, parameter_errors
np.testing.assert_allclose(new_prediction, original_prediction, rtol=2e-6, atol=2e-7)

old_prediction_module = load_function_module(ROOT / 'src/fine/code/prediction_metrics.py', 'frozen_prediction_metrics')
scoring = []
metadata = pd.read_csv(E08 / 'query_atoms.tsv', sep='\t')
assert metadata.atomic_id.tolist() == test_id.tolist()
for method, prediction in zip(all_methods, all_predictions):
    for dose in sorted(metadata.dose_value.unique()):
        keep = metadata.dose_value.to_numpy() == dose
        pred, target = prediction[keep], truth[keep]
        current_condition, frozen_condition = condition_metrics(pred, target), old_prediction_module.condition_metrics(pred, target)
        current_gene, frozen_gene = gene_metrics(pred, target), old_prediction_module.gene_metrics(pred, target)
        for name in frozen_condition:
            np.testing.assert_allclose(current_condition[name], frozen_condition[name], rtol=0, atol=0, equal_nan=True)
        for name in frozen_gene:
            np.testing.assert_allclose(current_gene[name], frozen_gene[name], rtol=0, atol=0, equal_nan=True)
        summary, _ = response_score(pred, target)
        scoring.append({'dataset': 'sci-Plex 3', 'method': method, 'dose_nM': int(dose),
                        'n_drugs': int(keep.sum()), 'n_genes': target.shape[1],
                        'mae_mean': summary['mae_mean'],
                        'gene_spearman_mean': summary['gene_spearman_mean'],
                        'sd_ratio_of_gene_means': summary['sd_ratio_of_gene_means'],
                        'status': 'PASS'})
pd.DataFrame(scoring).to_csv(OUT / 'sciplex_cached_prediction_scoring.tsv', sep='\t', index=False)

report = {'status': 'PASS', 'scope': 'Regression on already frozen OP3 geometry and sci-Plex prediction/response caches; no new dataset, embedding extraction, model search or scientific experiment',
    'OP3': {'task_model_cases': len(records), 'query_cases': int(sum(r['n_conditions'] for r in records)),
            'protocol': 'fractional top-10 relevance; exact tie-block DCG; expected-uniform random correction; min group n=12',
            'max_summary_absolute_error': max(r['max_summary_absolute_error'] for r in records),
            'max_query_ndcg_absolute_error': max(r['max_query_ndcg_absolute_error'] for r in records),
            'reference_sha256': sha(R3 / 'results/l2_task_metrics.tsv')},
    'sciPlex': {'prepared_landmark_ridge': {'alpha': 10, 'source_conditions': len(train_x), 'test_conditions': len(test_x),
                   'features': train_x.shape[1], 'genes': train_y.shape[1],
                   'parameter_max_absolute_errors': parameter_errors,
                   'max_prediction_absolute_error_vs_archived_float32': float(np.max(np.abs(new_prediction-original_prediction))),
                   'allclose_rtol': 2e-6, 'allclose_atol': 2e-7,
                   'source_feature_sha256': sha(E08 / 'kernels/bge_m3__C.npz'),
                   'parameter_sha256': sha(E08 / 'parameters/bge_m3__C.npz')},
                'cached_scoring_cases': len(scoring), 'prediction_metric_kernel_parity': 'exact including undefined values',
                'prediction_cache_sha256': sha(E08 / 'predictions.npz')},
    'not_a_new_biological_result': True, 'raw_cache_arrays_redistributed': False}
(OUT / 'regression_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
print(json.dumps(report, indent=2, allow_nan=False))
