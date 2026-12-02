# Figure rebuilding

The accepted manuscript has 2 main figures, 6 supplementary figures and 30 panels.
Scientific producers are kept in `src/`; plotting and vector assembly are kept
here. Install `requirements-figures.txt` before running these commands.

## Current Figure 2, S3–S6

```bash
python figure_assets/compact_update/code/build_compact.py
```

The default output is the self-contained `figure_assets/compact_update` tree.
The rebuilt figure PDFs are also copied to `figure_assets/main/figures` and
`figure_assets/supplement/figures`. Full-precision source tables, the unchanged
legacy input PDFs and font binaries are not redistributed; use an installed Liberation Sans font. This
operation does not read raw expression/prediction arrays or run experiments.

Figure 2c includes the best constant MAE guide while leaving its DrugOrder undefined.

Figure 2b uses 100% horizontal stacked bars: the drug-dependent residual share F
and shared-shift share 1−F for each model and each of three background pairs.
They are fractions within each representation/response space. They do not measure
biological explained variance or compare raw amplitude between spaces.

## Confirmed Figure 1c

```bash
python figure_assets/figure1_update/figure_update/rebuild_figure1c.py \
  --project-root figure_assets/figure1_update
```

This preserves the confirmed vector-based Figure 1c reconstruction and its
original reference PDF. The generated CSV contains plotting coordinates
recovered from vector marks. It is distinct from the full-precision experimental
source table `exposure_paired_changes.tsv` in the companion data package.

## Other figures

The complete accepted Figure 1, S1 and S2 PDFs are supplied as frozen assets in
`frozen/`. Figure S4/S6 are assembled from unchanged legacy panel PDFs included
under `compact_update/input/legacy_panels`. The release does not claim that all
historical legacy plotting producers are recovered; the scientific analysis
code and full-precision retained source tables remain available.

Install Liberation Sans separately on the machine running the drawing scripts. No font binaries are redistributed. The original font license notice is retained for provenance.
