# PerturbContextEval

**A unified framework for evaluating text representations of perturbation context**

PerturbContextEval evaluates condition-level text representations through three complementary layers: condition information retention, correspondence with measured perturbation responses, and utility in a fixed predictor. Version **0.1.0** provides an installable Python API, explicit input contracts, a task runner and reproducibility reports. The accompanying study retains its previously frozen six-encoder, nine-dataset results.

## Install and run

Use Python 3.10 or newer. The tested numerical environment is pinned in `requirements-demo-tested.txt`.

```bash
pip install .
perturbcontexteval --version
perturbcontexteval evaluate examples/synthetic_implementation_fixture/config.json --output /tmp/perturbcontexteval_example
```

Choose a new output directory. The example is a **synthetic software fixture**, not an experimental dataset or an extra benchmark result. It checks explicit ID matching, source/test isolation, distinct readout/retrieval protocols, response geometry and predictive utility. Its small utility cohorts use an explicit eligibility override for implementation checks; the study default is 20 unique perturbations per fixed context.

The command writes `results.tsv`, `report.json`, `report.html` and `manifest.json`. Each metric retains its task, representation, protocol, cohort and applicability status. The report provides a multidimensional diagnostic profile, with no combined overall rank.

## Inputs and applicable tasks

| Input | Supported evaluation |
|---|---|
| Condition table and vector representations | Field readout with declared source/test partitions; retrieval with declared queries, candidates and positives |
| The above plus measured response vectors or precomputed cosine response geometry | Global or within-context RSA and tie-aware excess NDCG |
| Vector representations, measured response vectors and a declared source/test partition | Fixed-alpha cosine-landmark ridge prediction; error, eligible drug ordering and response amplitude |

All matrices carry explicit condition IDs. The adapter reorders by IDs and rejects duplicates, missing or extra rows. Response vectors require a declared scale and should already follow the dataset producer's control and preprocessing rules. AnnData/H5AD preprocessing is retained in the original scientific producers; the framework's common boundary is the resulting condition table and matrices. See [the input contract](docs/FRAMEWORK_INPUTS.md).

## Distinct scientific protocols

- Readout: `primary_knn` retains the broad-study cosine KNN protocol; `fine_landmark_ridge` retains the matched-analysis cosine-landmark ridge probe.
- Retrieval: `primary_lexrounded` retains multiple positives and the eight-decimal score/ID tie convention; `fine_expected_ties` retains the matched single-target expected exact-tie ranks.
- Response correspondence: `fine_cosine_geometry` reports RSA and neighbor correspondence relative to the expected uniform-random reference. Context groups receive independent records.
- Predictive utility: `fine_fixed_ridge` fits its transforms, landmarks and coefficients on declared training conditions. DrugOrder and amplitude use one fixed context/exposure and one row per perturbation, with a default minimum of 20 perturbations.

Readout can use explicit folds; the runner pools out-of-fold predictions before computing F1. It does not average fold F1 scores. Alpha, cohort construction and task splits are declared in the configuration. Missing required inputs yield `inapplicable`; invalid identity mappings, overlapping partitions and unsupported options fail explicitly. See [API and configuration examples](docs/FRAMEWORK_API.md) and [metric provenance](docs/metric_provenance.md).

## Bring another representation

Precomputed vectors or cosine geometries can come from any compatible encoder. Python users can also register an encoder callback and bind its output directly to condition IDs:

```python
from perturbcontexteval import CallableEncoder, Dataset, encode_conditions, evaluate

encoder = CallableEncoder(my_embedding_function)
vectors = encode_conditions(conditions, encoder, text_column="description",
                            provenance={"checkpoint_revision": "my_frozen_revision"})
dataset = Dataset.from_arrays(name="my_dataset", conditions=conditions,
                              representations={"my_encoder": vectors})
report = evaluate(dataset, tasks, seed=0)
report.write("new_report_directory")
```

The caller chooses the text fields; expression values, donor identities or test outcomes are never appended implicitly. `register_encoder`, `create_encoder` and `register_evaluator` expose extension points. Optional sentence-transformers and Hugging Face adapters use local model files and explicit pooling options. Install `.[encoders]` for those dependencies. This release's implementation checks do not download weights or claim a new six-model extraction run.

## Validation scopes

1. **Implementation checks:** the synthetic example and new tests exercise input identity, applicability, leakage guards, protocols, reports and installation.
2. **Existing-cache regression:** already frozen OP3 geometry and sci-Plex prediction/response caches test numerical agreement with the retained scientific calculations. The public report in `docs/qa_framework/existing_cache_regression.json` contains hashes and comparisons, not the original cache arrays. These are regressions on existing outputs, not new biological experiments or a new raw-data run of all nine datasets.
3. **Frozen study results:** the 43-table Figshare companion supports the manuscript figures. `tools/verify_figure_source_tables.py` checks those tables and their panel mapping. The older `review_demo.py`, 214-identity checker and summary replay require the separate full review data archive: 77 source files, supporting records and the numerical-reference manuscript.

```bash
python -m unittest discover -s tests -v
python tools/verify_figure_source_tables.py --data-root ../PerturbContextEval_Figshare
```

The current figure reconstruction command is documented in `figure_assets/README.md`. It is a separate workflow from scientific evaluation. Detailed validation records and limitations are in [FRAMEWORK_VALIDATION.md](docs/FRAMEWORK_VALIDATION.md).

## Repository contents and rights

`perturbcontexteval/` is the primary installable namespace; `perturbcontextalign/` retains the validated implementation and compatibility API. `src/`, `configs/`, `inputs/`, `provenance/` and the original scientific tools retain the frozen producers and bindings. Earlier release metadata and reports keep their dated scope. Raw third-party expression arrays and pretrained weights remain external inputs.

Software is MIT licensed (`LICENSE`). Author-created tables, figures and documentation retain CC BY 4.0, subject to third-party rights. Fonts retain their own licences and are not bundled. Citation metadata are in `CITATION.cff`; correspondence: Leyi Wei, <weileyi@mpu.edu.mo>.

This is a locally prepared release. Public repository versions and deposition identifiers are recorded after upload; no remote publication is implied.

The current Figure 1 overview uses the confirmed original three-column layout with the heading **Evaluation matrix** and four equally spaced evaluation sections. Its source and frozen exports are synchronized through `figure_assets/rebuild_current.py`; numerical results are unchanged.

## Naming and compatibility

The framework name is **PerturbContextEval**. Its distribution, primary Python import and command are `perturbcontexteval`. The previous `perturbcontextalign` import and command remain available for existing scripts; both imports share classes, encoder/evaluator registries and numerical kernels. See [the naming note](docs/NAME_CHANGE_20261129.md). Dated validation records keep the name under which they were produced. The existing GitHub URL in citation/project metadata remains the actual legacy repository address; a renamed or versioned public release link will be recorded after upload.
