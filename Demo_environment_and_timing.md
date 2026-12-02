> Scope note for 2026.11.28-v11-compact: the following full-analysis/full-data instructions or measurements retain their original input scope. The compact Figshare deposit has only 43 direct figure-source files, with no supporting records or manuscript table reference; it cannot run the historical full-data demo or 214-identity/summary replay. Use the root README for current commands.

# Measured demonstration environment and timings

Measurement date: 2026-11-15. Scientific source snapshot: 2026.11.13; review wrapper: 2026-11-15. This is one measured installation and demonstration, not a hardware minimum or an estimate for raw-data experiments.

- OS: Ubuntu 24.04.5 LTS, Linux 7.0.0-43-generic, x86_64, glibc 2.39.
- Python: 3.11.14.
- Imported dependencies in a newly created isolated virtual environment: NumPy 2.2.6; pandas 2.2.3; SciPy 1.15.3; scikit-learn 1.5.1.
- Host CPU: Intel(R) Core(TM) i5-14600KF; 20 logical CPUs; 62.6 GiB host memory. OMP_NUM_THREADS and OPENBLAS_NUM_THREADS were set to 1. The example uses no GPU, raw expression arrays or model weights. The host memory is not a minimum requirement.
- Virtual-environment creation: 1.51 s.
- Installation with `python -m pip install -r requirements-demo-tested.txt`: 122.99 s, exit 0. Pip used a mixture of cached distributions and downloads; this timing includes dependency resolution and installation, excluding Python installation. The installation log recorded 6 cached-distribution and 14 download messages.
- `python review_demo.py --data-root ../PerturbContextAlign_Review_Data --outdir ../review_demo_output`: 1.39 s total wall time, exit 0.

The demo passed 32 public tests, replayed 1,470 matched-summary rows and baseline macro summaries, and passed 214 manuscript-value checks. Baseline macro replay differed by at most 1.4e-17 (floating-point rounding); matched-summary replay had zero maximum absolute difference. The reference supplement is `../PerturbContextAlign_Review_Data/manuscript_reference/supplement.tex`. Sample JSON/log outputs are in `demo_expected_output/`.

For a fresh run from two sibling extracted folders:

```bash
cd PerturbContextAlign
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo-tested.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python review_demo.py \
  --data-root ../PerturbContextAlign_Review_Data --outdir ../review_demo_output
```

Choose an output directory that does not already exist. Complete raw-to-result reconstruction additionally needs third-party expression data, registries and pretrained resources listed in the analysis configurations. Its runtime was not measured by this demo. The broader analysis/figure dependency files describe separate scopes from `requirements-demo-tested.txt`.
