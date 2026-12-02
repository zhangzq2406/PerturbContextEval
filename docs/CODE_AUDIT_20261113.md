# Code audit against the accepted manuscript (2026-11-13)

The audit used the accepted 2026-11-12 Chinese main text and Supplementary Methods S1–S5. Public scripts, configurations, retained numerical helpers and released summary derivations were checked. No encoder inference, raw-expression experiment, predictor refit or change to an experimental result was performed.

## Corrections

1. Restored 17 corrupted SHA256 fields in nine files. A previous broad text substitution had inserted `matched_prediction` into hexadecimal values. Each restored value is supported by an uncorrupted deposited provenance record, an exact local historical record, or the checksum of the actual helper file. Values were not guessed from the damaged string alone.
2. Repaired stale imports left by public filename changes, including the accidental self-import of the six-encoder sci-Plex runner as its own legacy reference. The reference runner and six-encoder runner are distinct modules.
3. Fixed `tools/configure.py` to expand path tokens in dictionary keys as well as values. This matters for the `immutable_helpers` mapping. Expansion now rejects key collisions.
4. Recovered the omitted matched-prediction design review, output schema and exact historical producer source used by the summary verifier. The public review has three local directory prefixes tokenized; its current checksum and the original historical checksum are recorded separately. The historical native producer snapshot remains byte-exact.
5. Restored four small historical fixture sources and adapted public imports/config filenames. Four integration checks that require external historical metadata/cache files are explicitly skipped when those files are absent; their synthetic tamper, pairing and leakage checks still run.
6. Updated the derivation verifier to the current Figshare record layout. Its two missing original summary tables were recovered into the companion data package with exact output-manifest checksums.
7. Added strict native/public bindings for six helper sources and four configurations. Original cache audit hashes continue to identify native historical sources. Current public adapters have separate pinned byte checksums, and a declared path-token expansion is accepted only when all other JSON keys and values match exactly. Frozen arrays, models, result tables and cache-audit identities are never remapped by this mechanism. The final JSON comparison is recursive and type-strict: integer-to-float and boolean-to-integer substitutions are rejected in both encoder configurations, with four dedicated regression cases.

## Scientific contracts checked

- R1 uses the documented nine-dataset text-instance total, grouped folds, fixed seed, classification/retrieval caps, pooling settings and four context views.
- Broad measured effects use the donor+batch/donor control hierarchy, the documented support thresholds, normalized linear means and pseudocount-1 log2 ratios. Broad OP3 effects and fine OP3 mean differences remain separate definitions.
- Landmark ridge uses source-only column means/population standard deviations, scale 1 for standard deviations below `1e-8`, an unpenalized source response mean and fixed alpha 10. All source observations remain in the fit.
- Fine NDCG handles self-exclusion, fractional truth-cutoff ties, predicted ties and undefined truth explicitly. DrugOrder uses average-rank gene-wise correlations and retains undefined constant predictions as NA.
- OP3 primary scoring retains 136 NK and 134 CD4 T drugs per donor task at 1 uM/24 h. The original nonprimary training condition remains in the frozen predictor.
- Source calibration uses the fixed 0–1 grid in steps of 0.05, equal bidirectional source MAE and the smallest exact minimizer. SameDrug predictions are promoted from float32 before scaling. Positive-scalar ranks and the ratio of mean gene standard deviations are checked separately from MAE.
- Matched mechanism/native/fusion kernels and paired aggregation follow the manuscript's distinct 57-drug and 56-drug cohorts and source-only fixed-decoder definitions.

## Executed validation

| Check | Outcome |
|---|---|
| Public unit/regression suite | 32 passed after the independent type-contract review |
| Restored fine fixtures | 69 run: 65 passed, 4 external historical integration checks skipped |
| Matched-prediction fixtures | 16 passed |
| Independently implemented formula fixtures | 29 checks passed |
| Public fine module imports | 11 modules imported without opening models or response arrays |
| Native/public helper and config bindings | All 10 passed |
| Matched runner config, review, decoder and scorer gates | Passed without reading external scientific data |
| Matched paired-dose to paired-fold derivation | 1,470 rows; maximum absolute error 0 |
| OP3 baseline task to macro derivation | Maximum absolute error 1.3877787807814457e-17 |

The table-level derivation command is:

```bash
python tools/verify_summary_derivations.py \
  --figshare-root /path/to/PerturbContextAlign_Figshare \
  --report /path/to/new_summary_report.json
```

Lightweight software checks use `python -m unittest discover -s tests -v`. The recovered fine fixtures additionally require the scientific Python dependencies and can be run with `python -m unittest discover -s src/fine/tests -v`. Matched fixtures use `python -m unittest discover -s src/fine/extensions/matched_prediction -v`.

## Input availability

Full raw-to-result reconstruction still requires the original third-party expression datasets, frozen condition/gene registries, pretrained snapshots and the cache artifacts declared by the relevant configuration. Those inputs were not manufactured from summary tables. The executed checks establish the stated source, fixture and summary identities; they do not constitute a new raw-data or GPU reproduction run.
