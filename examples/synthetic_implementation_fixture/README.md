# Synthetic implementation fixture

This small deterministic fixture exercises ID alignment, train/test separation, two information protocols, global/within-context geometry and fixed-ridge utility. It has 24 artificial conditions, 6 embedding dimensions and 10 artificial response features. Its numbers are generated for software checks; they are not experimental measurements, an extra benchmark dataset, or evidence for a biological claim.

The embedding and response files intentionally store their condition rows in different orders. The condition-ID adapter must reorder both correctly. Training and test drugs are disjoint; dose labels occur in both partitions. The two utility context groups retain one condition per test drug, while the global cohort has dose repeats and must not receive a pooled DrugOrder score.

From the repository root, after installation:

```bash
perturbcontexteval evaluate examples/synthetic_implementation_fixture/config.json --output /tmp/perturbcontexteval_fixture_report
```

Choose a new output directory. The configuration records an explicit fixed alpha, source-only landmark cap and random seed. No model is downloaded or encoded. Scientific validation of the paper remains the previously frozen six-encoder/nine-dataset result set and separately documented legacy-kernel/cache regressions.

The utility task explicitly sets `minimum_perturbations=2` only to exercise the small software fixture. The evaluator default is 20 unique perturbations per fixed-context cohort, matching the study eligibility threshold. Scores from this artificial four-drug subgroup are not benchmark evidence.
