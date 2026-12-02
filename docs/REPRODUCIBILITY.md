# Reproducibility boundaries

The public release separates three levels of reproducibility.

## 1. Released-table verification

The code repository and companion Figshare archive support verification of deposited source tables, summary derivations, fixed mappings, and selected producer identities.

## 2. Lightweight software verification

`tests/` and the verification utilities exercise packaging invariants and selected numerical/software contracts without opening the full expression datasets or rerunning large encoders.

## 3. Full scientific rerun

A complete raw-to-result rerun additionally requires:

- third-party single-cell datasets in their documented representations;
- pretrained encoder weights/model snapshots from their original providers;
- large intermediate effect/prediction caches where the original workflow expects them;
- a compatible scientific software environment.

The repository does not claim that the lightweight dependency files reproduce every historical CPU/GPU runtime exactly. Where an exact historical process-level binding is unavailable, that limitation is left explicit rather than reconstructed retrospectively.

## Included lightweight identities

- R2 dataset/effect configuration: `inputs/frozen/result2/configs/`
- Fine-stage model snapshot records: `inputs/frozen/fine_models/`
- Phase A/B lightweight freeze manifest: `inputs/frozen/phase_ab/`
- Final length-balanced mechanism-control mapping metadata: `inputs/mechanism_controls/mechanism_length_balanced/`

See `manifests/INPUT_AVAILABILITY.tsv` for the current inclusion boundary.

## Current additions

Current figure rebuilding reads released full-precision tables and frozen input PDFs only. The two additional scientific diagnostics were completed on local original caches; reproducing them requires the original relative cache tree and the files described in `src/context_insight/README.md`. Public source tables are not substitutes for those arrays.

Public provenance files replace private path prefixes with `<PROJECT_ROOT>`, `<WORKSPACE_ROOT>` and `<PYTHON_EXECUTABLE>`. `PUBLIC_PATH_TRANSFORMS.tsv` records original and public-file hashes. Scientific numeric fields and hashes identifying the original input arrays are unchanged. Package SHA256 files refer to the delivered public bytes.

## 2026-11-13 reconciliation

The latest source map has seven complete figures: 1, 2, S1--S5. Current table replay is supported by restored paired summaries and the exact matched native producer. The code audit reports public, synthetic fine/matched and independently implemented formula checks separately. Native historical helper/config hashes and public adapter hashes have distinct fields and strict bindings; path resolution does not authorize changing numerical parameters or array identities. The metadata repairs restore damaged checksums and a drug synonym to their exact recorded values. Full details are in `CODE_AUDIT_20261113.md` and the current release records.
