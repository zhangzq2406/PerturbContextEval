# Current framework figures — v13

`frozen/` contains seven approved PDF/SVG/PNG triplets. Figure 1 is the confirmed whole, unlettered framework overview with the Evaluation matrix heading and four equally spaced evaluation sections; Figure 2 and S1–S5 preserve the v12 quantitative figure bytes and 29 Arial Bold panel letters. S5 remains one page and S4 axis lettering is black.

From the repository root, with `requirements-figures.txt` and installed Arial/Arial Bold:

```bash
python figure_assets/rebuild_current.py --outdir /tmp/perturbcontexteval_v13_figures
```

The entry creates a new output tree, redraws Figure 1 with `framework_v13/draw_framework_overview.py`, and runs the inherited quantitative font-composition replay. It compares all seven PDF renders to the accepted pages at 144 dpi without replacing accepted files. The current workflow is checked against the accepted overview and the unchanged six quantitative figures at 144 dpi. No model inference or scientific experiment is run.

The schematic has no observed numerical values. It uses vector text/shapes and records node alignment and glyph sizes. Quantitative plots retain their inherited mixed vector/raster structure. Original raster plots are not newly editable vector text.

The `font_unification_v11/` directory preserves the preceding font-stage inputs and provenance; the current entry replaces its temporary Figure 1 baseline with the confirmed Evaluation matrix overview. `Results_Reorganization_20261125/`, `current_release/`, `compact_update/` and `figure1_update/` retain dated historical drawing stages. The current 43-table public Figshare deposit contains numerical source tables, not these display assets.

Font binaries are not distributed. Existing author/third-party rights remain as stated in the repository README and licence files.
