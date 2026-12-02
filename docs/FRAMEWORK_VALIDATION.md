# Framework validation scopes

## Implementation

`examples/synthetic_implementation_fixture/` is a deterministic artificial fixture with intentionally permuted matrix rows. It covers the three evaluation layers and report generation. Its values are not biological measurements or an additional benchmark dataset. Utility eligibility is explicitly lowered for this small implementation fixture.

`tests/test_framework_api.py` covers identity mismatch/duplicates, square-matrix alignment, nonfinite values, response scales, source/test and landmark separation, applicability, protocol/configuration validation, validated-object integrity, encoder interfaces, JSON/HTML output and CLI behavior. Metric-kernel tests compare the reused formulas/protocols with retained scientific implementations, including pooled out-of-fold F1, ties and undefined statistics. Original public tests remain unchanged.

An installed wheel is checked separately from source-tree execution, without dependency downloads and from a working directory outside the repository. Observed commands are recorded in `qa_framework/api_implementation_report.json` after validation.

## Existing cached outputs

`qa_framework/existing_cache_regression.json` records regressions on already frozen OP3 geometry and sci-Plex prediction/response outputs. Source cache arrays and weights are not added to the public package. These comparisons test numerical agreement and source-only fitting; they are not new biological experiments or a raw-data rerun of all nine datasets.

## Frozen manuscript evidence

The scientific results retain the previous six-encoder/nine-dataset study. The compact Figshare companion contains the 43 directly referenced result tables. `tools/verify_figure_source_tables.py` checks that set and its panel mapping; it does not evaluate new embeddings.

The older `review_demo.py` and 214-identity checker require the separate full review-data archive: 77 source files, supporting records and an immutable numerical-reference supplement. Their PASS reports and timings retain that historical input scope and cannot be reproduced using only the 43-table subset.

Optional local transformer adapters expose the established masked-mean/CLS or checkpoint-defined sentence-transformers pooling forms. Adapter availability does not establish a new pretrained-checkpoint extraction run. Full scientific reruns still require original resources, registries, preprocessing and model identities.

## Current name and compatibility checks

The current distribution and primary API/CLI use `perturbcontexteval`. `tests/test_name_compatibility.py` checks shared classes and submodules, cross-namespace registries, module CLI names and exact fixture-output equivalence. The original implementation tests continue to exercise the retained `perturbcontextalign` compatibility API. Earlier reports in `qa_framework/` remain dated records under their original name. The new name/install verification is recorded in `qa_framework/name_change_validation.json`.
