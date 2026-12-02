# PerturbContextAlign: NCS Brief Communication review software

This is the locally audited scientific implementation aligned to the author-approved English draft of 2026-11-13, accompanying its Brief Communication condensation. The editorial shortening changes no scientific source table, encoder or prediction rule. The public remote repository has not been used as evidence of this exact version; the attachment's checksums identify the reviewed bytes.

## CPU example

Use Python 3.11 and unzip Supplementary Software 1 and Supplementary Data 1 beside one another.

```bash
cd PerturbContextAlign
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-demo-tested.txt
python review_demo.py --data-root ../PerturbContextAlign_Review_Data --outdir ../review_demo_output
```

The example runs 32 public software tests, replays the original matched and baseline summary aggregations, and checks 214 manuscript numerical identities from frozen source tables. Expected output is `PASS` and three logs plus JSON reports. It uses a CPU and requires no model weights, raw H5AD/NPZ arrays or GPU. Measured environment and timings are in the package's Demo_environment_and_timing.md; fresh package-install timing is distinguished from example runtime.

`requirements-demo-tested.txt` pins the measured demonstration stack. The preceding `requirements.txt` pins and broader `requirements-analysis.txt` are retained as separate historical/scientific scopes. Exact full raw-data reruns additionally require the external datasets, frozen registries and encoder/model resources declared by each producer.

## Other available checks

```bash
python -m unittest discover -s src/fine/tests -v
python -m unittest discover -s src/fine/extensions/matched_prediction -v
python figure_assets/rebuild_current.py --outdir /tmp/perturbcontextalign_figures
```

The fine suite has four integration checks requiring absent historical metadata/cache files, explicitly skipped when unavailable; synthetic checks still run. Plot reconstruction additionally requires requirements-figures.txt and matching system fonts (Arial for the schematic, DejaVu Sans for plots).

## Data and paper mapping

Supplementary Data 1 is a compact review-data archive, not the earlier full Figshare display bundle. It preserves all 77 original source_data files and the public provenance needed for numerical replay. The nine-dataset main and in-depth analyses have distinct response scales and random references; see the supplied Methods and full Supplementary Methods. The reference supplement in the data archive provides the immutable numerical table authority for the validator.

The complete Figshare-display `verify_current_bundle.py` expects its original full display/manuscript tree and is not the compact-data demo command. Use `review_demo.py` for the attached review materials.

MIT license: see LICENSE. Scientific code is under src/; current plotting sources and author-approved PDFs are under figure_assets/. Original/public source identities and strict path-only configuration bindings are retained under provenance/. Public archive links will be supplied by the authors; no unverified DOI is asserted here.

## Figure layout update (2026-11-25)

The current main and supplementary panel numbering follows the author-approved Results reorganization. All 77 numerical source-data files and scientific analysis implementations retain their preceding bytes. Current maps are in `manifests/FIGURE_SOURCE_MAP.tsv`; previous maps and release metadata are explicitly historical. The immutable reference supplement remains a numerical table-checking input, not the current manuscript.
