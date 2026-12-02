# Manuscript and figures synchronization

This source-code package was reconciled against the final checked manuscript.

- Main manuscript: 7 PDF pages.
- Supplement: 20 PDF pages, containing five supplementary-method sections.
- Combined manuscript: 27 PDF pages.
- Accepted illustrations: Figures 1, 2, S1, S2, S3, S4, S5, S6, with 30 panels.
- The frozen figures in `figure_assets/frozen/` are exact copies of those in the
  companion Figshare archive and in the final checked manuscript source.
- Existing analysis modules `src/context_insight/` already contain the four
  diagnostic scripts supplied separately. Identical duplicate modules were
  deliberately not re-added.
- A manuscript PDF merger is available as `tools/rebuild_merged_pdf.py`.
- Fonts are intentionally not distributed. Optional figure rebuilds require a
  locally installed Liberation Sans font and an appropriate rendering environment.

The supplied historic configurations, source analyses, public provenance
anchors, and scientific results were not altered. Full raw-data reruns need
original datasets, response/embedding caches, and pretrained model weights.

The historical summary-derivation verifier is not self-contained: its pinned native producer file and historical paths are not present. This is a documented reproducibility limitation, not a passed summary replay.
