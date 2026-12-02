# Current figure reconstruction

The 2026-11-13 release has seven complete figures (1, 2, S1--S5), 29 lettered panels and one whole schematic.

Run `python figure_assets/rebuild_current.py --outdir /tmp/perturbcontextalign_figures` from the repository root after installing `requirements-figures.txt`. Current sources are under `current_release/`; accepted outputs are under `frozen/`. The script writes separate reconstructed outputs and verifies their rendered identity against all seven accepted pages at 144 dpi.

Figure 1 uses the approved three-column overview without panel letters. S5 is a single two-column, three-row page; method comparisons use methods on x and performance on y. S4c/d axes and text are black. All other panel letters are embedded black lowercase bold characters. The source tables under `current_release/figure_sources/s5_frozen_data/` retain all original observations and negative values.

The numerical producers remain under `src/`. Rebuilding figures does not run models or modify frozen scientific results. `compact_update/` and `figure1_update/` retain older layout sources; they are historical and do not define current figure numbers. The `compact_update/code/build_compact.py` compatibility entry point dispatches to the current rebuild.

Fonts are resolved from the local system. DejaVu Sans is required; the schematic uses Arial when available and otherwise falls back to DejaVu Sans. Pixel-identical schematic verification requires the matching Arial font; a font mismatch is reported as a failed render-identity check. No font binaries are included. PDF is the accepted vector format; PNG/SVG derivatives and panel crops in the Figshare companion are exported from accepted PDFs.

Artwork update, 2026-11-17: the B1 badge is removed and Benchmark 1 is placed above its border to match Benchmark 2. The current drawing source and accepted Figure 1 PDF are synchronized; numerical producers and data are unchanged.
