# Condition-level input contract

## Identity and scope

One row describes one declared perturbation condition. Supply a unique, nonempty string `condition_id`. Conditions may share a drug or gene identity across contexts, doses or durations; their condition IDs remain distinct. Extra metadata columns can describe those factors and hold train/test labels.

Matrices identify every row explicitly and cover exactly the table's condition-ID set. The adapter reorders by IDs, records reordering and rejects duplicates, missing IDs or extra IDs. There is no implicit intersection, truncation or row filtering. Values retain input precision until an explicitly named scientific evaluator applies its original numeric convention.

Validated working arrays and ID vectors are read-only. Evaluation checks the metadata and working-array fingerprints. To change a cohort, metadata field, response scale or matrix, construct a new `Dataset`; editing a validated object cannot silently reuse its old alignment.

## Conditions

```json
"conditions": {"path": "conditions.tsv", "id_column": "condition_id"}
```

CSV and TSV are supported. Relative paths resolve from the configuration file. IDs are read as strings, preserving leading zeros. Empty target/group labels are rejected when a task uses them. Eligibility decisions belong to the declared cohort and original producer.

## Vectors

```json
"representations": {
  "encoder_full": {"path": "embeddings.npz", "array_key": "X", "ids_key": "condition_ids"}
}
```

NPZ files contain non-pickled numeric matrices and one-dimensional explicit ID vectors. Default keys are `X` and `condition_ids`. Values must be real and finite. A CSV/TSV matrix instead has an explicit `condition_id` column and numeric feature columns. Optional `feature_columns` explicitly selects named columns; the selection is retained in provenance.

For measured responses:

```json
"responses": {
  "path": "responses.npz", "array_key": "Y", "ids_key": "condition_ids",
  "feature_ids_key": "gene_ids", "scale": "matched_control_mean_difference"
}
```

The condition-by-gene/feature response is defined by its producer. Scale is mandatory for response vectors. Top-level `response_scale` is an alternative; conflicting declarations fail. Producer-specific normalization, matched controls, gene selection and pseudobulk construction remain explicit upstream choices. Optional `provenance` objects record source revisions and transformations.

## Cached cosine geometry

```json
"representations": {
  "encoder_full": {"path": "text_geometry.npz", "array_key": "similarity",
                   "kind": "similarity", "measure": "cosine"}
},
"response_similarity": {"path": "response_geometry.npz", "array_key": "similarity",
                        "measure": "cosine"}
```

Both axes use the same explicit ID order. Matrices are finite, square, symmetric cosine similarities. ID reordering applies to both axes. Distances are not converted silently. Cached geometry supports alignment; vector-based tasks remain inapplicable when their vectors are unavailable. Supply response vectors or response geometry, not both.

Alignment constructs dense pairwise geometry. `max_dense_bytes` defaults to 512 MiB; exceeding the conservative estimate fails without sampling. Explicit `null` disables the limit. Within-context evaluation slices the cohort before constructing each group's geometry. Large cohorts require an intentional memory budget and grouping choice.

## Splits and landmarks

```json
"split": {"column": "split", "train": "train", "test": "test"}
```

or

```json
"split": {"train_ids": ["a", "b"], "test_ids": ["c"]}
```

Train/test sets are nonempty and disjoint. Other rows are recorded as unused for that task. Readout `group_columns` can require group separation. Utility `context_columns` identify the fixed-context cohorts for biological ordering and amplitude.

Fixed-ridge tasks require positive `alpha`. `landmark_ids` must lie in training rows. Alternatively, `max_landmarks` selects a seeded subset from ID-sorted training rows and records the selected IDs. Small cohorts default to all training rows; more than 4,096 training rows require an explicit landmark setting. Transform fitting and coefficients use source rows only.

Out-of-fold readout uses `folds` instead of `split`, with one explicit split object per fold. Held-out IDs cannot repeat; complete coverage is required unless `require_full_coverage=false`. F1, accuracy and balanced accuracy use pooled out-of-fold predictions. Fold F1 values are not averaged.

## Applicability

- `ok`: the metric is defined on the declared cohort.
- `undefined`: the statistic is mathematically undefined, such as constant pairwise geometry.
- `inapplicable`: required inputs, a varying field, a split or an eligible cohort are absent.

Undefined/inapplicable values become JSON `null`. Negative scores remain negative. Nonfinite matrices, overlapping splits, unknown configuration options and unsupported protocols fail explicitly. No cross-dataset composite score is constructed.
