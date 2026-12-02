# Current public release QA

The package contains analysis code, current figure plotting/assembly code and
small frozen plotting assets. Scientific producers remain under `src/`; graphics
imports are confined to `figure_assets/`. No NPZ/H5AD, model weights, private
workstation paths, raw local-result ZIP or historical development logs are added.

Current manuscript inventory: 2 main figures, 6 supplementary figures, 30 panels.
`manifests/FIGURE_SOURCE_MAP.tsv` maps all 30 panels. The older mapping is retained
under `LEGACY_FIGURE_SOURCE_MAP.tsv` only as provenance.

New Figure 2a/b report centered context-shift correspondence and within-space
energy composition. Figure 2c/d report the source-only OP3 shrinkage control and
task-specific MAE gains. The three sci-Plex contrasts and six OP3 tasks are
descriptive summaries, not independent-study replicates.

Checks cover syntax compilation, existing repository tests, current map paths,
the figure-rebuild CLI, source table identities, public path transformation
records, figure/page inventory and regenerated package checksums. A successful
public-package check does not establish full raw-to-result reproduction.
