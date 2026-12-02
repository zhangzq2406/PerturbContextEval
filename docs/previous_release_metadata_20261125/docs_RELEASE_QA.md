# Release QA, 2026-11-13

The accepted Chinese manuscript has 21 pages; its English translation has 22. Both contain figures 1, 2, S1--S5: seven complete pages, 29 lettered panels and one whole schematic. The current map has 30 display units; historical maps and QA are dated separately.

## Verified results and software

- 217 numerical, reporting and integrity assertions passed; the public manuscript-result replay runs 214 checks from deposited tables.
- All 77 original source_data files remain byte-identical. Three damaged vocabulary metadata files were restored and two exact original paired summaries were recovered.
- Public suite: 32 passed. Fine fixtures: 65 passed, 4 skipped because external historical integration inputs are absent. Matched fixtures: 16 passed. Independently implemented formula checks: 29 passed.
- Ten native/public source/config bindings and 11 binding regression tests passed. Unknown bytes, modified numerical parameters, undeclared paths and JSON type changes are rejected. Actual current hashes and native historical hashes remain distinct.
- Matched-summary replay: 1,470 rows, zero maximum absolute difference. Baseline macro replay differs by at most 1.39e-17.
- Seven reconstructed complete figures match accepted rendered pixels at 144 dpi. Full PDFs are byte-identical across the two manuscript editions and the Figshare/code frozen copies.
- A separate 38-check panel review verified corrected crops, all axis text and source-map/index consistency. Figure S1e includes the additional Macro-F1 source table.
- All 24 display formulas, 141 supplementary inline math strings and six tables' numeric sequences agree between languages. Citation keys, labels and figure paths are retained. Manuscripts were compiled and rendered.

Reports and exact table-line evidence are in `docs/qa_20261113/` and the companion Figshare `records/current_release_20261113/`. `CODE_AUDIT_20261113.md` documents implementation scope and fixes. Package manifests validate the actual delivered bytes. The final archive/extraction smoke check is separately recorded at delivery.

Raw third-party arrays, model weights and complete historical GPU environments remain external. These checks do not claim a new raw-data experimental rerun. No remote GitHub or Figshare upload occurred.
