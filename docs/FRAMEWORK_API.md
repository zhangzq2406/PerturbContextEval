# Python API and task configuration

```python
from perturbcontexteval import Dataset, MatrixData, evaluate, run_config

dataset = Dataset.from_arrays(
    name="study_cohort", conditions=condition_table,
    representations={"encoder": MatrixData(X, embedding_condition_ids)},
    responses=MatrixData(Y, response_condition_ids, feature_ids=gene_ids),
    response_scale="producer_defined_matched_control_change",
)
report = evaluate(dataset, tasks, seed=0)
report.write("new_report_directory")
```

`Dataset.from_config(path)` reads the CLI's ID-checked inputs. `run_config(path, output_dir)` evaluates and writes a report. `encode_conditions` binds one explicitly chosen text column and encoder output to condition IDs. `register_encoder` accepts factories implementing `encode(texts)`; `register_evaluator` accepts Python callbacks `(dataset, task_config, seed)` returning `status`, `metrics`, `metric_status`, `counts` and `details`. Custom metrics retain a separate layer. Callers declare procedure/model revisions in provenance. JSON does not import arbitrary Python modules.

## Example configuration

```json
{
  "schema_version": "1",
  "seed": 0,
  "dataset": {
    "name": "study_cohort",
    "conditions": {"path": "conditions.tsv"},
    "representations": {"full": {"path": "embeddings.npz"}},
    "responses": {"path": "responses.npz", "array_key": "Y", "scale": "mean_difference"}
  },
  "tasks": [
    {"type": "alignment", "name": "global", "representation": "full", "k": 10},
    {"type": "utility", "name": "held_out", "representation": "full",
     "split": {"column": "split"}, "alpha": 10, "max_landmarks": 512,
     "context_columns": ["cell_type", "dose", "duration"]}
  ]
}
```

Raw preprocessing and train/test partitions are explicit producer choices. Configurations retain protocol, source/test/unused IDs, landmarks and seed.

| Task | Main fields | Protocol |
|---|---|---|
| `readout` | `representation`, `target`, `split` or `folds`, optional `group_columns` | `primary_knn` with `n_neighbors`; or `fine_landmark_ridge` with `alpha` and optional landmarks |
| `retrieval` | `query_representation`, `candidate_representation`, optional `query_ids`/`candidate_ids`, `target_column` | `primary_lexrounded` supports multiple positives; `fine_expected_ties` requires one candidate per target |
| `alignment` | `representation`, `k`, `minimum_group_n`, optional `group_columns`/`max_dense_bytes` | `fine_cosine_geometry` |
| `utility` | `representation`, `split`, `alpha`, optional landmarks, `perturbation_column`, `context_columns`, `minimum_perturbations` | `fine_fixed_ridge` |

Readout and retrieval default to `fine_*`. Primary retrieval rounds float32 cosine scores to eight decimals and resolves ties by candidate ID. `pre_normalized=true` is a primary-only option for previously normalized caches. Matched retrieval averages single-target ranks over exact ties. Same-view self retrieval requires `allow_self_retrieval=true`.

Primary readout uses cosine/brute/uniform KNN, without ridge landmarks. The matched probe uses the declared metadata class inventory and source-only target/feature fitting. Unknown test classes are retained and reported. The broad study's upstream signature deduplication, query cap and cohort eligibility are explicit caller inputs rather than hidden automatic resampling.

Utility reports MAE/RMSE. DrugOrder and amplitude additionally require a fixed context/exposure, unique perturbations and the minimum cohort size (default 20). Multi-context tests retain global errors plus independent context records. The tiny implementation example explicitly overrides the minimum to 2; it is not biological benchmark evidence.

## Outputs

- `results.tsv`: dataset/task/representation/protocol/group/metric/value/status records.
- `report.json`: results, configurations, counts, per-query/fold/group details and fit audits.
- `manifest.json`: input file and working-array hashes, ID matching, response scale, actual splits/landmarks, configuration hash, seed and software versions.
- `report.html`: escaped human-readable metric and reproducibility tables.

Existing output directories are never overwritten. Reports are written after all requested tasks finish successfully. The outputs keep scientific properties separate and do not assign a universal representation ranking.
