# PerturbContextAlign — v12 compact public release

**Benchmarking pretrained text representations of single-cell perturbation context**

Release `2026.11.28-v12-compact` accompanies the current Brief Communication (main text 8 pages, Supplementary Information 16 pages). Scientific implementations and frozen lightweight inputs are unchanged. The companion Figshare archive contains only the 43 files directly referenced by the current figure-source map. The GitHub package separately retains seven approved v11 figure triplets and their self-contained Arial/Helvetica reconstruction sources.

This local release is prepared for upload. Public identifiers can be added after deposition; no remote version or live DOI is asserted by these files.

This title-only v12 synchronization preserves all scientific implementations, source tables and approved v11 artwork/reconstruction inputs.

## Contents

- `src/`, `configs/`, `inputs/`, `provenance/`: unchanged scientific implementations, configuration templates, lightweight inputs and source bindings.
- `tests/`: 32 public implementation checks.
- `tools/verify_figure_source_tables.py`: standard-library-only integrity and coverage checker for the 43-table companion.
- `manifests/FIGURE_SOURCE_MAP.tsv`: 30 display units: one whole Figure 1 and 29 lettered panels.
- `figure_assets/frozen/`: seven approved v11 PDF/SVG/PNG triplets (GitHub only).
- `figure_assets/rebuild_current.py`: independent reconstruction and accepted-page render comparison.
- `RELEASE_VERSION.json`, `CITATION.cff`, `FILE_MANIFEST.tsv`, `SHA256SUMS.txt`: version, citation and integrity metadata.

## Check the compact figure-source archive

Extract the two packages beside one another, as `PerturbContextAlign/` and `PerturbContextAlign_Figshare/`. Python's standard library is sufficient:

```bash
cd PerturbContextAlign
python tools/verify_figure_source_tables.py --data-root ../PerturbContextAlign_Figshare
```

This checks the 43 unique current source-map files, 30 display units, producer-path existence, file sizes and SHA256 hashes against `manifests/TABLE_CATALOG.tsv`. It checks release integrity and mapping, without recomputing biological results.

The compact companion has no supporting `records/`, manuscript/table-reference source, figures, audits, history or logs. It does not contain the preceding full release's 77-table validation inputs.

## Run the public software tests

Use Python 3.11 and the tested numerical dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-demo-tested.txt
python -m unittest discover -s tests -v
```

The 32 implementation tests are independent of the compact data archive. The unchanged `review_demo.py`, summary replay and 214-identity manuscript checker are retained for the preceding full data/review archive. They require additional tables, supporting records and the immutable full-draft table reference, so they cannot run against this 43-table companion. Earlier full-data verification and timings are explicitly historical evidence under `docs/qa_v11/` and `Demo_environment_and_timing.md`.

## Rebuild the approved v11 figures

Install `requirements-figures.txt` and system Arial/Arial Bold. Tested versions are in `requirements-figures-tested.txt`; no font binaries are distributed.

```bash
python figure_assets/rebuild_current.py --outdir /tmp/perturbcontextalign_v11_compact_figures
```

This independent workflow uses bundled GitHub figure inputs, not the compact Figshare archive. It runs the complete final font stage in a new output copy and compares all seven PDF renders with the accepted v11 pages at 144 dpi. The previous full public release executed this exact unchanged workflow successfully; all seven renders matched. This compact pass verifies artwork/source hashes without repeating that workflow. Inherited raster plot regions remain raster; native SVG lettering uses vector glyph paths.

## Scientific reruns and rights

Full scientific reruns require the original third-party datasets, frozen registries, arrays and model resources specified by each producer. The compact Figshare archive is a figure-source deposit, not a full numerical replay or raw-data environment. `docs/RUNBOOK.md`, `docs/METHODS_AND_SCOPE.md` and `manifests/INPUT_AVAILABILITY.tsv` distinguish those scopes.

Software is MIT licensed (`LICENSE`). Author-created tables, figures and documentation use CC BY 4.0, subject to retained third-party rights. Original data/models and installed fonts retain their original terms. Citation metadata are in `CITATION.cff`; correspondence: Leyi Wei, <weileyi@mpu.edu.mo>.

Current scope and observed checks are documented in `docs/PUBLIC_RELEASE_V11.md`, `docs/MANUSCRIPT_RELEASE_ALIGNMENT.md` and `docs/RELEASE_QA.md`. Previous full-data reports retain their dates and input scope.
