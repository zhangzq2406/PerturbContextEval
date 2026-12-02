# Results audit against the accepted Chinese manuscript (2026-11-13)

Status: PASS at the available frozen-output layer. 217 numerical, reporting and integrity assertions passed, with no failed assertion. These are audit assertions, not independent biological replicates or a count of new experiments.

## What was checked

- All main-text numeric headlines: five field-readout Macro-F1 values and winning encoders; P1/P2/P3 retrieval winners; sci-Plex dose accuracy and identity Hit@1; exposure additions (+57.8/+54.9 percentage points, +0.0113/+0.0100 excess NDCG; 15/36 RSA increases); seven reported dataset-average RSA values, two NDCG gains, and one-hot/best-encoder comparisons.
- Denominators from supplied authority tables: 186,319 text instances, 5,882 valid intervention conditions, 9,054 response units; 918 fixed-condition groups and 55,284 background pairs; identity-conditioning direction counts 6/11 and 5/7.
- All numeric cells of Supplementary Table S5 (nine datasets x three columns) and all 42 metric cells of Table S6 (14 methods x three metrics), including NA for constant DrugOrder.
- Context-residual cohort (187 drugs, 561 conditions, 2,099 genes), all 18 positive contrasts, three-contrast mean reproduction, energy-share formula, 500 mismatch permutations and their 95th percentiles, 100 subsets of 150 drugs, SapBERT observed/additive values and reported energy-share ranges.
- Knowledge-text scope: eight datasets, 7,188 final eligible units, 26 excluded units; six mechanism encoders with 20 length-balanced mismatch outputs each, and correct-mechanism mean RSA/NDCG above the mismatch mean in all six.
- OP3: six tasks, 810 target conditions, six source-selected lambdas (0.10 for NK; floating-point 0.1499999999999999 = 0.15 for CD4 T), reciprocal-source score averaging and grid minimum. Recomputed all 84 task-level MAEs from condition metrics; all 84 DrugOrder values and all 84 amplitude ratios from gene metrics; all 14 macro rows by equal donor-within-cell-type then equal cell-type averaging. Reproduced MAE reduction, unchanged DrugOrder, amplitude compression and six/five task win counts.
- Held-out predictions: six encoders x two settings x 15 observations; both settings have negative mean improvement versus Zero for every encoder. Measured-state tables contain all 81 observations and preserve the three negative BiomedBERT sci-Plex results.

Detailed PASS/FAIL records, tolerances, source table paths and one-based data-line locations are in `results_audit.json` and `claim_evidence.tsv`. Row locations count the header as line 1. Round-to-display comparisons use half the displayed last decimal; exact aggregate reproduction uses at most 1e-10 absolute tolerance (1e-12 for task/macro metric arrays).

## Integrity and internal/external agreement

Before any package revision, all 607 top-level Figshare SHA256 entries and all 136 internal SHA256 entries matched. The source inventory is preserved in `results_input_checksum_validation.json`.

All 77 original `source_data/` files remain byte-for-byte identical to their members in the supplied Figshare ZIP after the metadata repairs. Individual input/current SHA256 values are in `results_source_data_preservation.json`. All 52 TSV copies shared between the internal workflow sources and external source data match byte-for-byte. Among 22 original diagnostic TSV files, numerical outputs match; the two input-manifest files differ only because public path prefixes were sanitized. No actual numerical source table was corrected or synthesized.

The raw authority has some larger pre-QC condition counts (e.g. Replogle K562 2,057; RPE1 2,393; sci-Plex 941). These are not contradictions with the paper's 2,021/2,204/938 valid conditions: the latter match the eligible-response summary. Both layers remain retained.

## Corrections actually made

1. Three Figshare `records/fine/matched_prediction/results/mechanism57/{A549,K562,MCF7}/feature_audit.json` files contained a packaging replacement error: the TF-IDF token `sar302503` was changed to `samatched_prediction02503`. Restored 18 vocabulary leaves after comparing every differing JSON field against original local producer JSON. After targeted string restoration, each full file is byte-identical to its original producer file. This fixes metadata, not model output.
2. Added original `paired_dose_summary.tsv` and `paired_fold_summary.tsv` to the same public result directory so the code package's derived-summary check has its required lightweight inputs. Both added files match the pre-existing `output_manifest.json` byte count and SHA256 exactly; they contain no private paths. No producer rerun was performed.

All five changed or added files, before/after hashes, original evidence hashes and per-field changes are recorded in `results_repairs_ledger.json`. Original supplied archives and the nested internal original-results ZIP were left unchanged. Root-agent revisions separately synchronize figure numbering, display assets and manuscript packaging.

The recursive Figshare JSON SHA256-leaf scan found no malformed nonempty SHA256 string. Six empty SHA256 fields in the historical PHASE_AB metadata-only records are retained as unavailable, rather than guessed.

## Scope limits

This is a frozen-derived-output audit. Raw expression H5ADs, original response/embedding/prediction NPZ arrays, complete model weights and all producer environments are not contained in the supplied ZIPs. We did not rerun encoders or raw-array experimental analyses and do not claim full experimental reproduction. The checked task-level/gene-level/condition-level tables and producer manifests establish the numerical consistency available from these inputs; raw-data identities and historical target-access chronology require the original archived run evidence. Existing post hoc labels remain necessary.
