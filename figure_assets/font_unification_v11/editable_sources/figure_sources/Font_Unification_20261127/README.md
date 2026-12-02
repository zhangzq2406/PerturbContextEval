# Final Arial/Helvetica display-font stage

This is the final display-font stage **after the approved v10 figure composition**. The submission figures in `editable_sources/figures/` are the final types for this package. The frozen analysis Data/Software review ZIPs were not changed; running their older plotting scripts alone does not apply this additional font stage.

The stage changes lettering only. It does not rerun an analysis, alter a value, reorder a method or change a scientific mark. Figure 1 already uses Arial and its PDF/SVG/PNG are copied byte-for-byte. The other six figure triplets are exported at their approved physical dimensions and PNG canvas sizes.

## Inputs and fonts

All inputs are within this package. The approved v10 figure snapshots are in `audit/arial_unification_v11/baseline_figures/`; the intermediate native-letter conversion is in `native_stage_figures/` next to them. This directory contains the selected native panel PDFs, exact registration manifests, current text-only bitmap inputs, and the independent 93-value heatmap reference. Original 20261011 paths in provenance fields describe history; the replay scripts read package-relative input paths.

Install Python with PyMuPDF, Pillow, NumPy, OpenCV, Matplotlib and Shapely. Arial and Arial Bold must already be installed. They are resolved with Matplotlib's font manager, and the actual font family is checked. Missing Arial stops the scripts; DejaVu fallback is forbidden. Font files are not distributed.

## Replay

From the package root, using the Python environment containing the dependencies:

```bash
python editable_sources/figure_sources/Font_Unification_20261127/rebuild_final_fonts.py
```

The script performs four bounded operations:

1. Convert 197 native PDF spans to Arial/Arial Bold at the original baselines, sizes, directions and colours. Preserve original paths, image streams and text-free renderings in this phase.
2. Restore 17 visible scientific bitmap panels from registered native font-glyph differences; preserve the current bitmap outside each glyph mask. An ink-presence check excludes source annotations absent from the approved current figure.
3. Restore seven separate legend/tick strips (19 known strings), one repeat panel (16 known strings), and three heatmaps (93 numeric cells and 121 total text items). The current glyph ROIs determine placement. Every literal is verified against its native PDF source. Arial uses natural proportions. Current black/white heatmap text polarity is preserved.
4. Install the same-sized bitmaps into the existing PDF image resources, retaining every clip, image transform and later native overlay. Export PDF/SVG/PNG without changing the canvas size.

The canonical scientific base for bitmap installation is the PDF renderer's current decoded RGB, rather than a differently decoded JPEG. Only the glyph masks are composited onto this base. Each mask's exterior is asserted bit-identical. Original encoded and decoded stream SHA256 values are recorded in `raster_installation.json`.

Heatmap replay checks generated PNG/mask file hashes against the visually approved output hashes before installation. It stops if installed-font/render-library differences change the reviewed glyphs. The obsolete repeat-panel global-affine attempt is explicitly `FAILED_SUPERSEDED` and is never read by the installer.

## Validation and limits

The final inventory and mutually exclusive bitmap partition are in `audit/arial_unification_v11/figure_font_changes.json` and `final_raster_coverage.json`. There are 28 visible unique bitmap resources: 17 registered native panels, seven legend/tick strips, three heatmaps and one repeat panel. Twelve wholly clipped inherited resources are outside the visible figure. Identical visible resources occur more than once in nested PDF objects; the installer updates all 59 matching occurrences without changing any placement.

All 29 panel letters use Arial Bold. S4 axis lettering stays black. S5 keeps six panels on one page and both holdout legend labels. Actual native PDF spans use Arial/Helvetica. Recovered bitmap letters are Arial rendered from verified native strings; the inherited bitmap regions have not been converted into editable vector text. SVGs retain this mixed vector/raster structure, with native lettering exported as vector glyph paths.

Final PDF font and collision audits, plus 2× physical-size PNG renders, are in `audit/arial_unification_v11/final_figure_qa/`. All seven text audits pass. Native image-bbox warnings were visually reviewed. S4's 18 raw collision flags are the same axis-aligned bounding-box false positives present in v10: all 36 direction-aware text quads are disjoint. `S4_oriented_text_collision_review.json` preserves the adjudication; raw detector output is retained.

After a replay, rerun the figure skill's PDF text/collision audits and inspect the final figures before manuscript compilation. The helper `validate_final_figure_fonts.py` asserts the 28-hash visible-set equality, actual native font inventory, 29 panel letters, identical image placements/transforms, original nontext paths, and the S4 oriented-quad test.
