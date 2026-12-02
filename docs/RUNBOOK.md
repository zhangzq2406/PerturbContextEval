> Scope note for 2026.11.28-v11-compact: the following full-analysis/full-data instructions or measurements retain their original input scope. The compact Figshare deposit has only 43 direct figure-source files, with no supporting records or manuscript table reference; it cannot run the historical full-data demo or 214-identity/summary replay. Use the root README for current commands.

# PerturbContextEval analysis runbook

## 1. Install the lightweight verification environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the broader scientific stack:

```bash
pip install -r requirements-analysis.txt
```

The analysis requirements are not a complete historical GPU lockfile. Pretrained model weights must be obtained separately.

## 2. Run repository tests

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s src/fine/tests -v
python -m unittest discover -s src/fine/extensions/matched_prediction -v
```

These tests do not open the full expression datasets or rerun encoders.

## 3. Verify companion public source data

After downloading the Figshare source-data archive:

```bash
python tools/verify_current_bundle.py \
  --figshare-root /path/to/PerturbContextEval_Figshare
```

Verify frozen summary derivations:

```bash
python tools/verify_summary_derivations.py \
  --figshare-root /path/to/PerturbContextEval_Figshare \
  --report /tmp/summary_derivations.json
```

The derivation-report path should not already exist.

Check manuscript values and OP3 aggregation with `python tools/verify_manuscript_results.py --figshare-root /path/to/PerturbContextEval_Figshare --report /tmp/manuscript_results.json`. The default reads the accepted Chinese source ZIP in the companion manuscript/source folder.

## 4. Inspect external-input readiness

```bash
python tools/preflight_inputs.py /path/to/resolved_config.json
```

This is a path/readiness check, not a full scientific validation gate.

## 5. Broad R1/R2 analyses

The broad scripts expect a reconstructed study-root layout with the required external datasets and frozen metadata. Inspect command-line help before running:

```bash
python src/context_retention/context_retention_pipeline.py --help
python src/response_correspondence/response_geometry/run_measured_response_effect_directh5.py --help
python src/response_correspondence/alignment/run_primary_paper_closure.py --help
```

Use the released R2 nuisance-control configuration and the method boundaries in `docs/METHODS_AND_SCOPE.md`.

## 6. Fine-grained analyses

`src/fine/` contains the retained sci-Plex/OP3 analysis code and configurations. Configure paths into a new writable workspace rather than editing frozen inputs in place. `tools/configure.py` can resolve environment-tokenized JSON files into a new destination.

## 7. Table-only OP3 concordance

```bash
python src/downstream/task_concordance/run_op3_task_level_concordance.py \
  --input /path/to/l2_l3_task_join.tsv \
  --outdir /path/to/output/op3_concordance
```

This recomputes descriptive within-task encoder concordance from frozen task-level results and does not refit predictors.

## 8. Length-balanced mechanism mappings

```bash
python src/robustness/mechanism_length_balanced_control/generate_length_balanced_derangements.py \
  --mechanism-corpus inputs/mechanism_controls/mechanism_length_balanced/mechanism_corpus_public.tsv \
  --outdir /path/to/output/length_balanced_mapping
```

For the frozen manuscript mapping, `length_balanced_permutation_manifest.tsv` has SHA256:

```text
3cfd507b621a739980c405844c2e3331ac3a8cedf105c86c078e664dcbbee375
```

Running the full mechanism-control encoder/prediction workflow is a scientific computation and requires the external fine-analysis/matched-prediction inputs, model snapshots, and frozen response arrays.

## Current context-insight experiments and figure building

Read `src/context_insight/README.md` for the cache-dependent two-experiment run. Run `python src/context_insight/run_all.py --help` for arguments. Read `figure_assets/README.md` for the separate table-only rebuild. Install `requirements-figures.txt` for plotting; historical CPU/GPU environments are not reconstructed by this unpinned figure dependency file.

## Current source bindings

`docs/CODE_AUDIT_20261113.md` records restored inputs, imports and path expansion. `provenance/public_source_bindings.json` separates byte-exact native historical identities from the public adapters. Named path fields may be resolved through `tools/configure.py`; numerical parameters and unknown source hashes are rejected. Historical cache audits continue to reference the native identities.
