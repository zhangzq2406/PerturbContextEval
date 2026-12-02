# S1a–c raster font recovery

**PASS.** Three current heatmap image resources were restored to verified Arial glyphs without changing data or the image placement/grid geometry. No master PDF was edited by this subtask; the figure-font agent performs global resource reassembly.

## Provenance

The earlier20260929 v4 figure uses Arial but has a different field inventory and no numeric cell annotations, so it was rejected as evidence for the current raster fonts. Native20261011 Figure1b supplies the exact current text/number ground truth but uses LiberationSans and has different row/column geometry; a whole-panel affine substitution was therefore rejected. WPS.dps lists Arial/Arial Unicode MS in its font table, which does not establish the font of embedded raster text.

## Bounded recovery

The current three images contain54+27+12=93 numeric cells and121 total text items (numeric cells, methods, headers and titles). All93 source strings were independently checked against root's visual transcription of the unchanged current raster, retaining two- and three-decimal formatting. The121 text-item multiset exactly equals the native source inventory after excluding its obsolete panel letter and four separate legend names.

Current cell boundaries and the existing glyph boxes determine placement. Arial.ttf is resolved through the installed font manager with fallback disabled and its actual family name checked as Arial. Font pixel sizes match the visible original text heights within each title/header/method/numeric class, using natural Arial proportions. Existing black/white text polarity is taken from the current pixels, not inferred from the older native version.

Each old glyph footprint is cleared using its current flat background color; an8-pixel anti-alias/JPEG-fringe allowance is recorded. New Arial glyphs are placed at the same current row/header/cell centers (method names retain right alignment). All original pixels outside the union of old/new glyph masks are bit-identical, including cell geometry, grid boundaries and divider lines. No values, categories, row/column order, color scale or statistical operation was changed.

All three final PNGs were inspected at original size after the final mask allowance. All values and labels are clear, with no clipping, overlap or old-glyph residue.

## Outputs and replay

The output PNGs andmask PNGs are named by original raw-pixel SHA256 underheatmap_font_recovery/. The same folder includes the three original before-PNGs, native sourceFigure1b PDF, the121-item mapping/93-cell ledger and recover_three_heatmap_fonts.py. The script resolves inputs relative to its own directory and uses the adjacent independent current-raster reference; it runs without statistical/model reconstruction. Exact coordinates, font sizes, colors, masks and output hashes are inheatmap_font_recovery.json.
