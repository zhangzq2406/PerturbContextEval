# Evaluation protocols and scientific-kernel provenance

The framework separates three questions: information retention, response
correspondence and predictive utility. A task names its protocol explicitly.
Results from different protocols, contexts or response scales are not combined
into a composite score. The existing nine-dataset and matched analyses remain
the scientific evidence; framework contract tests are software checks.

## Retained kernels

The following files are copied byte-for-byte into `perturbcontextalign/_kernels/`:

| Original audited source | Package module |
|---|---|
| `src/fine/code/effect_alignment_metrics.py` | `_kernels/alignment.py` |
| `src/fine/code/landmark_decoder.py` | `_kernels/landmark.py` |
| `src/fine/code/prediction_metrics.py` | `_kernels/prediction.py` |

Five unmodified functions from `src/context_insight/op3_shrinkage.py` implement
the amplitude/ordering diagnostics in `_kernels/op3.py`. The original
`l2_dense` and `rank_from_scores` functions from
`src/context_retention/context_retention_pipeline.py` are retained in
`_kernels/primary.py`, together with the original eight-decimal retrieval
rounding constant. Source hashes and extraction scopes are recorded in
`metric_kernel_sources.json`. Tests compare whole-file bytes or function ASTs
with the retained scientific sources. The root MIT licence applies.

## Information retention

### `primary_knn` readout

This is the original broad-cohort classifier: dense feature values are cast to
float32 and supplied to scikit-learn's cosine/brute, uniformly weighted
K-nearest-neighbor classifier. The default is five neighbors, limited by the
number of source training conditions. No feature statistics are fitted on test
rows. The input adapter supplies the eligible cohort and explicit train/test
folds; the evaluator does not infer the original study's eligibility or folds.

### `fine_landmark_ridge` readout

This is the matched-analysis decoder. Cosine similarities to declared source
landmarks become features. Ridge coefficients, feature means/population SDs
and target means fit source training rows only. The target is a one-hot encoding
of the declared metadata class inventory. Alpha must be explicitly fixed by
configuration. Score ties choose the first lexicographic class through NumPy
argmax; their counts are reported. The training-majority reference is fitted
separately within each source fold. A constant target field is inapplicable.

`readout_metrics` evaluates a supplied partition. For classification across
multiple folds, `readout_oof_metrics` pools the actual out-of-fold predictions
and calculates Macro-F1 and balanced accuracy once. It never substitutes the
mean of per-fold F1 scores. Test conditions cannot recur across folds; full
coverage is required unless the caller explicitly permits and reports an
unassigned cohort. Optional grouping labels enforce source/test group
separation. Original scientific results used their own declared cohort and
fold definitions, which must accompany an exact replay.

### Retrieval protocols

`fine_expected_ties` uses the matched closed candidate inventory with one
declared target per query. MRR and Hit@1 are expectations over a uniform ordering
within exact cosine-score ties. Zero vectors are retained as ties.

`primary_lexrounded` uses float32 dot scores of L2-normalized rows, score
rounding to eight decimal places, then ascending candidate ID to break ties.
Candidate labels may identify multiple positives; the rank is that of the
first positive under this ordering. All candidate IDs must be unique. Raw
vectors are normalized once with the retained float32 helper. Set
`pre_normalized=true` for already normalized frozen caches, avoiding an extra
normalization. Unit or zero norms are then validated. The original broad study
selected one representative query per semantic signature and applied its
declared deterministic query cap upstream. This generic evaluator scores every
supplied query; it does not silently reproduce that sampling step. Query and
candidate cohorts must therefore be declared for an exact study replay.

## Response correspondence: `fine_cosine_geometry`

Representation and response features are converted to cosine similarity
matrices; alternatively both modalities can supply precomputed cosine
similarities. Already constructed landmark features or distances must not be
mislabelled as embeddings/similarities. Each evaluated precomputed square block
is checked for finite values, symmetric shape and cosine bounds, allowing `1e-6`
floating-point bound noise without clipping or averaging the supplied values.

RSA is the average-rank Spearman correlation of the two upper triangles,
excluding self-pairs. Constant or insufficient pair geometry is undefined.
The local measure follows the retained fractional top-k relevance, expected
tie-ordered DCG and uniform-random NDCG reference. Default k is ten and default
minimum group size is twelve. There must be more than k nonself candidates.
Queries with a completely tied truth geometry remain in the report with an
`UNINFORMATIVE_TRUTH` status; their score is undefined. Means report the valid
query denominator explicitly. Negative RSA and excess NDCG remain negative.

Supplied group keys generate separate within-group records, retaining all
input conditions and group-specific denominators. Vectors are sliced by group
before cosine matrices are built; precomputed similarities are sliced to the
requested within-group blocks. Cross-group pairs are outside that declared
estimand. No cross-group macro is inferred. The grouped task status follows its
children: any available child gives `ok`; otherwise `undefined` takes precedence
over `inapplicable`. A zero response vector fails this cosine protocol, as in the matched
producer; eligibility must be resolved and documented upstream. No response row
is silently removed. These descriptive scores do not produce causal claims or
inferential p-values, and pair/query counts are not independent study counts.

Dense geometry has a conservative quadratic working-set estimate of
`128*n*n + 96*n + 8192` bytes, covering similarities, relevance, upper-triangle
indices/values, ranks and temporary arrays. The default `max_dense_bytes` is
512 MiB. It fails before dense cosine construction or a precomputed group-block
copy. Each group is checked separately, so grouped vector evaluation does not
first build an all-condition matrix. The estimate and budget are reported;
existing inputs and condition-by-feature storage are outside the estimate.
This is a resource guard, not a measured process-memory guarantee. A caller can
declare a larger positive integer budget or explicitly set `None` to disable
the guard. No automatic sampling, cohort truncation or change of metric occurs.

## Predictive utility: `fine_fixed_ridge`

Cosine-landmark features and the original fixed-alpha ridge decoder fit source
conditions only. Alpha and any landmark subset are provided before evaluation;
every landmark must be a source training row. Feature population SDs below
`1e-8` use scale one, following the original kernel. Prediction output is stored
at the original float32 precision and then scored in float64.

MAE and RMSE are averages of per-condition gene errors. DrugOrder is mean
per-gene Spearman across perturbations, not pairwise-order accuracy. The
amplitude diagnostic is
`mean(per-gene prediction SD) / mean(per-gene measured-response SD)`, using
population SD, not the average of gene-wise ratios. Exact constant vectors have
SD zero; undefined rank correlations remain undefined.

DrugOrder and amplitude require one row per perturbation in a fixed context
and exposure. The high-level default `minimum_perturbations=20` preserves the
benchmark eligibility threshold. An explicit integer override of at least two
is supported and recorded; small software fixtures use an explicit value of
two. The lower-level mathematical kernels remain unchanged. A caller must
supply context labels establishing the fixed-context contract.
Missing context labels or repeated perturbations leave these scores
inapplicable while error metrics remain available. A cohort below the configured
perturbation minimum also leaves both scores inapplicable; all conditions still
contribute to MAE/RMSE. Multiple context labels
produce separate local records and no pooled ordering/amplitude score. No
target response mean, scale, model coefficient or hyperparameter is fitted.
Source-only shrinkage and mechanism-control experiments retain their dedicated
audited producers under `src/`; the generic ridge task does not automatically
rerun these historical analyses.

## API and missingness

The pure functions in `perturbcontextalign.evaluation` accept aligned arrays.
Semantic condition and gene identity/order is established by the data adapter,
not inferred from equal shapes. Nonfinite inputs, invalid splits and test-row
landmarks fail validation. Results contain `metrics`, per-metric status,
denominators and details. Mathematical undefined values become JSON `null`,
not zero; inapplicable tasks have an explicit reason. Per-condition, per-query
and per-gene records retain undefined units rather than discarding them.
