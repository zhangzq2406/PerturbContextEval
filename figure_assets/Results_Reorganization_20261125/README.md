# Current figure reconstruction sources (2026-11-25)

These scripts and copied inputs reproduce the approved Results-oriented layout. Run `python figure_assets/rebuild_current.py --outdir NEW_FOLDER` from the software root. All 29 lettered panels remain. Source images are reused except the frozen-table mechanism panel; no experiment, encoder inference or new analysis pipeline runs.

The `inputs/` PDFs are frozen pre-reorganization composition inputs, not the current numbered display outputs. `inputs/original/` preserves original archived PDFs. Current display copies are in `../frozen/` and `../main/figures/` / `../supplement/figures/`. The preceding `../current_release/` is retained unchanged as historical source provenance and is not invoked by the current rebuild command.

Reconstruction requires Python 3.11, requirements-figures.txt and the matching system fonts (DejaVu Sans and the figure's existing embedded text). `scripts/audit_panel_alignment.py` is bundled. PDF text and most original plot images are mixed vector/raster assets, not a promise of entirely editable vector plots.
