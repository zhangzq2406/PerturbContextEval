# Two context-insight diagnostics

These scripts were used for the actual local cache experiments. The release step
only redraws their frozen outputs; it does not rerun or refit a text encoder.

```bash
python src/context_insight/run_all.py --help
python src/context_insight/run_all.py \
  --project-root /path/to/Perturbation_data \
  --outdir /path/to/Perturbation_data/deep_analysis/context_insight_run
```

The output directory must be new and located under the supplied project's
`deep_analysis` directory. The scripts expect the original relative cache tree
`analysis/benchmark_context_v2_20260914/`. This is a cache-dependent scientific
rerun, not a command that can run from the public summary tables alone.

OP3 requires the six task directories under `predictions/kaggle_prediction_v1`,
including source/query metadata, the fixed gene panel, source pairing, frozen
source targets, frozen predictions and target truth NPZ files. The coefficient
is selected from source donors, then all six coefficients/predictions are sealed
before the first target-truth read. This read order is a logical safeguard, not
an access-control or previously blind-validation claim.

sci-Plex requires frozen normalized text embeddings and row registries, atomic
effect/replicate caches, control partitions, support tables and the original
fine-analysis configurations. `sciplex_cache.py` checks the effect definition,
drug/context cohort and gene-axis identities. The documented files are not
redistributed here. No model weights or raw NPZ/H5AD files are included.

The published results are post hoc diagnostics within one study per experiment.
OP3 folds share sources. The three sci-Plex contrasts share drugs/backgrounds.
Neither constitutes independent replicate studies.
