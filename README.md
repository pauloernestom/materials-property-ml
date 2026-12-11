# Materials Property ML

v0.1.0 — composition-only experimental bandgap regression with pymatgen, matminer, scikit-learn and PyTorch.

## Installation
```bash
python -m pip install -e ".[dev]"
pytest -v
jupyter nbconvert --to notebook --execute --output-dir=/tmp notebooks/*.ipynb
python examples/public_benchmark.py
```
The actual benchmark downloads the public Matbench matbench_expt_gap dataset through matminer. See https://matbench.materialsproject.org/ and https://doi.org/10.1038/s41524-020-00406-3. This is a custom chemical-system grouped evaluation, NOT an official Matbench leaderboard submission. The optional Matbench package is not required or exercised by the benchmark; its legacy dependency compatibility is unverified.

## Method
MAGPIE elemental statistics from fractional compositions; chemical-system groups are sorted element sets. Five outer GroupKFold splits, with a separate group-disjoint calibration split inside each training fold. Median imputation and standardization are fitted only on the fit partition. Fixed hyperparameters; no test-driven tuning. Dummy median, random forest, histogram gradient boosting and CPU PyTorch MLP. MAE and RMSE in eV, unweighted fold averages. No structural or measurement-condition descriptors.

Uncertainty: split conformal radius from the maximum absolute residual per calibration chemical system, using the finite-sample corrected quantile. Infinite radius if too few calibration groups. Report row coverage and simultaneous group coverage. Nominal 90% coverage assumes exchangeable groups; deterministic grouped folds and distribution shift do not guarantee coverage. Intervals are not epistemic uncertainty estimates.

## Validation
Synthetic tests and notebooks are separate from the actual public dataset benchmark. CI runs both Python 3.10 and 3.12 tests and notebooks, and a separate full public-data benchmark with CSV artifact. Results pending until the job completes. No metrics are invented.

## Limitations
Composition-only models cannot distinguish polymorphs or experimental conditions. Chemical-system separation prevents identical compositions crossing partitions but does not guarantee independence across related chemical families or source publications. No external validation, hyperparameter search or GPU benchmark. Predictions are not constrained to nonnegative gaps.

Maintainer: Paulo Ernesto Marchezi, PhD. See LICENSE.
