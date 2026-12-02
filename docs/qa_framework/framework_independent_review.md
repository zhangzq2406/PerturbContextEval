# Independent framework review

**PASS — no blocking issue remains in the reviewed implementation or the seven manuscript API claims.**

The review covers the reusable condition-level interface around the existing frozen evidence. It does not count software fixtures as biological results or claim that the new CLI reprocessed all nine raw datasets.

## Direct independent checks

- Ten small boundary-probe groups passed: identifier/name safety, post-validation mutation, normalization range, option/protocol rejection, 19/20-drug eligibility with explicit overrides, grouped memory budgeting, unavailable-group status, adapter contracts and strict report output.
- An isolated Python import from an external working directory resolved to the installed venv site-packages. All 14 package modules matched source, wheel and installed bytes.
- The installed console ran the existing synthetic seven-task fixture and produced 38 metric rows across the six advertised protocols and four strict report files.
- Wheel SHA-256: `279646a268fdee2ea2263451cf641e4343ed982b8c2111c64be12935a8a0ac99`.

## Manuscript capability mapping

| Claim | Observed implementation/evidence | Status |
|---|---|---|
| Configuration-driven Python and CLI interface | Python API and configuration CLI; installed console and four outputs | PASS |
| Explicit identifiers align annotations, embeddings and responses | ID permutation, both similarity axes, duplicate/coverage checks and integrity fingerprints | PASS |
| Precomputed vectors and encoder adapters share the input contract | Precomputed/callback matrices bind to the same IDs; optional adapters are explicit local-only code | PASS |
| Primary KNN/identifier-ordered retrieval and fine landmark-ridge/expected-tie retrieval retain separate definitions | Distinct KNN/ridge and rounded-ID/expected-tie backends, retained kernels and parity checks | PASS |
| Response geometry supports alignment; prediction requires vectors and an explicit split | Geometry alignment, vector/split prediction requirements, source-only fit checks and archived ridge regression | PASS |
| Ordering/amplitude diagnostics use a declared single-context unique-drug cohort | Single-context unique-drug checks, default 20 threshold, 19/20 boundary and explicit fixture override | PASS |
| Reports retain metrics, applicability, settings, identifiers and hashes | TSV/JSON/HTML/manifest keep metrics, states, reasons, settings, IDs and hashes | PASS |

The SI sentence now correctly distinguishes task configuration from the output path supplied at execution.

## Resolved findings

- Representation-name collisions after string conversion: Only nonempty string keys accepted; integer 1 versus string 1 collision input rejected.
- Metadata and aligned working arrays could drift after Dataset construction: Read-only arrays, mapping proxies and validation fingerprints reject row order, context, scale or working-array changes before evaluation.
- Finite encoder inputs could overflow normalization or become false zeros at float32 cast: Unsafe float32 cast/norm range, including source-nonzero rows becoming all zero, is rejected while ordinary retained normalization is preserved.
- Primary retrieval inputs could become false ties through norm overflow/underflow or all-zero cast loss: Wrapper checks source-nonzero cast loss and norm representability before the unchanged archived helper; normal and genuine-zero tie cases pass.
- Unknown configuration fields or unsupported protocols could be ignored or hidden by applicability: Unknown fields are rejected and built-in protocol validation occurs before missing-input returns.
- Ordering eligibility differed from manuscript default: High-level minimum_perturbations defaults to 20, records explicit overrides, and retains error metrics below the threshold.
- Dense alignment allocation and precomputed grouped copies could precede a budget check: Conservative explicit working-set budget is checked before cosine construction or grouped square-block copies; raw vectors are grouped first, without sampling.
- Grouped all-unavailable results could report an available parent: Parent state derives from child states; all-undefined parent is independently verified.
- Missing ordering reasons in flat/HTML outputs: Per-metric/order reasons are included in flat records and the HTML reason column.
- SPDX licence string advertised an unsupported setuptools lower bound: Build requirement raised to setuptools>=77 and actual wheel metadata contains License-Expression: MIT.
- SI implied that output directory was a JSON configuration field: SI now states that task settings come from configuration and output path is supplied at execution.

## Evidence and limits

The earlier independent protection report is reused: 162 retained legacy files, 18 quantitative exports, three complete kernels and the listed extracted functions retained their required identities. This final pass did not repeat that audit.

The final API report records 93 passing source tests. Existing-cache regressions cover 36 OP3 task–encoder geometries (4,860 queries), 68 sci-Plex cached scoring cases and archived source-only ridge fitting. These team-run checks were inspected, not rerun by the independent reviewer.

Optional pretrained-model inference and fresh cross-platform dependency resolution were not tested. The wheel test reused installed numerical dependencies. Raw preprocessing, study cohort construction and specialized controls remain explicit producer workflows; the generic interface does not silently reproduce those analyses.

Detailed machine-readable findings and all seven claim mappings are in `framework_independent_review.json`; direct execution evidence is in `independent_boundary_probes.json` and `independent_wheel_probe.json`.

The final revision-2 wheel and independent range probes additionally cover `1e-50`: a nonzero source row that would cast entirely to float32 zero is rejected by both the encoder normalization path and primary retrieval wrapper. The installed/source/wheel byte checks and seven-task fixture were repeated only for this final wheel; no document or scientific regression audit was repeated.
