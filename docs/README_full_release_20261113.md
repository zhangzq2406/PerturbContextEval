> Historical full-release documentation dated 2026-11-13. Its page counts, font workflow and DOI status are not current v11 release claims. Use the repository root README and PUBLIC_RELEASE_V11.md for the current package.

# PerturbContextAlign

**Text embeddings encode perturbation context but incompletely reflect cellular responses**

Release aligned with the accepted Chinese manuscript and its English translation on 2026-11-13.

PerturbContextAlign evaluates how six frozen text encoders retain perturbation-condition information, align with measured transcriptomic responses and support a fixed perturbation predictor.

## Study contract

The nine quantitative datasets are Norman 2019, Replogle 2022 K562-essential and RPE1-essential, Tian 2021 CRISPRa and CRISPRi, sci-Plex 3, McFarland 2020, OP3 and ComboSciPlex. The six encoders are BGE-M3, Qwen3-Embedding-0.6B, SapBERT, BiomedBERT, MedCPT Article and MedCPT Query.

Four condition-text views contain identity alone (P1), identity plus biological context (P2), identity plus experimental conditions (P3), or all fields (P4). Technical fields are used for information retention and excluded from response-alignment analyses. Donor identity and measured expression are excluded from text.

Analyses cover condition readout/retrieval, global and local response alignment, cross-context response differences, drug mechanism controls and fixed-predictor transfer. OP3 amplitude shrinkage selects coefficients from source donors; its evaluation is post hoc. MAE, DrugOrder and across-drug amplitude are evaluated separately.

## Package contents

- `src/`: scientific analysis implementations and fixed prediction methods.
- `configs/`, `inputs/`, `provenance/`: public configuration templates, lightweight frozen inputs and provenance bindings.
- `figure_assets/frozen/`: the seven accepted complete figure PDFs.
- `figure_assets/current_release/`: current drawing/composition sources and frozen inputs.
- `tools/`: configuration, summary replay and package/result checks.
- `tests/` and `src/fine/tests/`: release and synthetic implementation checks.
- `manifests/FIGURE_SOURCE_MAP.tsv`: current panel-to-result mapping. Legacy maps and layouts are explicitly dated.

The manuscript contains 2 main and 5 supplementary figures. Figure 1 is one whole schematic, followed by 29 lettered panels: 30 display units in total. Figure S5 contains a--f on one page, with methods on the x-axis and performance on the y-axis for panels c--f. S4c/d axes and labels are black.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
pip install -r requirements-figures.txt
```

For package-only tests, the smaller `requirements.txt` is sufficient.

## Run the checks

Extract the companion Figshare package, then run:

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s src/fine/tests -v
python tools/verify_summary_derivations.py --figshare-root /path/to/PerturbContextAlign_Figshare --report /tmp/summary_derivations.json
python tools/verify_manuscript_results.py --figshare-root /path/to/PerturbContextAlign_Figshare --report /tmp/manuscript_results.json
python tools/verify_current_bundle.py --figshare-root /path/to/PerturbContextAlign_Figshare
```

The manuscript-result check reads the accepted Chinese source ZIP in the companion `manuscript/source/` directory. Alternatively pass `--manuscript-supplement /path/to/supplement.tex`.

## Rebuild the current figures

```bash
python figure_assets/rebuild_current.py --outdir /tmp/perturbcontextalign_figures
```

This regenerates the seven current pages, keeps accepted `frozen/` assets unchanged, and checks rendered identity at 144 dpi. Python, PyMuPDF, Matplotlib and system-installed DejaVu Sans are required; Arial is used by the schematic when available. Font binaries are not distributed. Earlier drawing sources remain under `compact_update/` for provenance; their former `build_compact.py` entry point now dispatches to the current layout.

## Scientific reruns

`tools/configure.py` resolves the named resource roots into public runtime configurations. See `docs/RUNBOOK.md`, `docs/METHODS_AND_SCOPE.md` and `docs/CODE_AUDIT_20261113.md`. Raw H5AD/NPZ arrays, model weights and complete historical GPU environments are external inputs. Frozen table aggregation, synthetic implementation checks and current figure reconstruction can run from the released lightweight inputs; a raw-data rerun requires the corresponding original resources. The code and result audit records distinguish these scopes.

## Manuscripts and source data

The companion Figshare package contains both language versions, their complete source ZIPs, figure-linked data and provenance. Chinese: 6 main + 15 supplement = 21 pages. English: 6 main + 16 supplement = 22 pages.

Source data: [Figshare 10.6084/m9.figshare.34071051](https://doi.org/10.6084/m9.figshare.34071051).
Repository: [PerturbContextAlign](https://github.com/zhangzq2406/PerturbContextAlign).
These are local release files; this operation does not update either remote service.

## Citation and license

Zhang Z, Qiao J, Zhuang Z, Zhu Y, Zhu H, Su C, Wei L. *Text embeddings encode perturbation context but incompletely reflect cellular responses*. Manuscript in preparation, 2026. Machine-readable citation metadata are in `CITATION.cff`.

Software: MIT (`LICENSE`). Third-party datasets, models and annotations retain their original terms. Correspondence: Leyi Wei, [weileyi@mpu.edu.mo](mailto:weileyi@mpu.edu.mo).
