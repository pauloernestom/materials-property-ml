# Materials Property ML

v0.1.1 — composition-only experimental bandgap regression with pymatgen, matminer, scikit-learn and PyTorch.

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
Synthetic tests and notebooks are separate from the actual public dataset benchmark. CI runs both Python 3.10 and 3.12 tests and notebooks, and a separate full public-data benchmark with CSV artifact. All three CI jobs passed; see verified results below.

## Limitations
Composition-only models cannot distinguish polymorphs or experimental conditions. Chemical-system separation prevents identical compositions crossing partitions but does not guarantee independence across related chemical families or source publications. No external validation, hyperparameter search or GPU benchmark. Predictions are not constrained to nonnegative gaps.

Maintainer: Paulo Ernesto Marchezi, PhD. See LICENSE.

## Historical v0.1.0 verified benchmark — 2026-12-11

[CI run #5](https://github.com/pauloernestom/materials-property-ml/actions/runs/48792387077): five tests passed on each of Python 3.10 and 3.12; both notebooks executed on each; full public benchmark completed and CSV artifact uploaded. CI reports 4,604 rows and 3,705 chemical systems.

Local workstation results supplied by the maintainer (mean ± sample SD across five folds):

| Model | MAE (eV) | RMSE (eV) | Row coverage | Group coverage | Radius (eV) |
|---|---:|---:|---:|---:|---:|
| Dummy | 0.9760 ± 0.0363 | 1.7424 ± 0.0713 | 91.68% | 90.31% | 3.1560 |
| RF | 0.4884 ± 0.0324 | 0.8671 ± 0.0703 | 91.57% | 90.20% | 1.4824 |
| HGB | 0.4837 ± 0.0413 | 0.8749 ± 0.0831 | 91.40% | 89.93% | 1.4284 |
| MLP | 1.7880 ± 2.5504 | 35.5362 ± 77.2555 | 91.53% | 90.04% | 1.6554 |

CI independently reproduces tree and dummy metrics to reported precision. CI MLP MAE 3.149177 eV and RMSE 76.878177 eV differ from local results; local fold index 3 RMSE is 173.734993 eV. This is a serious unresolved prediction instability, not a passing scientific model benchmark. No folds excluded. Aggregate files do not establish root cause. Investigate per-row predictions, feature scaling and environment reproducibility before promoting MLP. CI success establishes execution, not model reliability.

Local 500-row subset mean MAE/RMSE (eV): dummy 0.9629/1.7894, RF 0.6950/1.1488, HGB 0.7231/1.1544, MLP 0.8072/1.2179. Single subset comparison, not a formal learning curve. All metrics use custom grouped splits, not official Matbench leaderboard splits.

## v0.1.1 stability upgrade

The original benchmark script and legacy MLP remain available unchanged. The new script evaluates both MLP variants on identical outer folds and calibration splits. StableMLP uses group-disjoint internal early stopping, fit-only median imputation, IQR filtering, robust scaling and fixed ±8 feature clipping, AdamW, dropout, Huber loss, gradient clipping and best-checkpoint restoration. No target or prediction clipping. These are preselected safeguards, not proof of the original failure's cause. Because the original test results motivated this revision, the repeated benchmark is developmental rather than an independent final test.

Run `python examples/stability_benchmark.py` (CPU) or append `--device cuda` (optional, requires CUDA-enabled PyTorch). Outputs in outputs/v011: per-row OOF predictions, worst predictions, legacy extreme-feature diagnostics, fold metrics, parity/residual PNGs and grouped learning curves (25%, 50%, 100% of fit groups). The curves reuse held-out folds for descriptive evaluation, not tuning. CPU same-seed reproducibility test included; CUDA reproducibility not guaranteed. CI executes the full benchmark and uploads outputs. Runtime verified; see below.

## v0.1.1 verified results — 2026-12-11

[CI run #13](https://github.com/pauloernestom/materials-property-ml/actions/runs/48797247586): six tests passed on Python 3.10 (2.43 s) and 3.12 (3.60 s); both notebooks executed in each environment. Full CPU benchmark passed. [Diagnostic artifact](https://github.com/pauloernestom/materials-property-ml/actions/runs/48797247586/artifacts/16529017621) downloaded and CSVs inspected: 16 files, 23,020 OOF predictions, 4,604 per model, 3,705 chemical systems.

| Model | MAE mean ± SD (eV) | RMSE mean ± SD (eV) | Row coverage | Group coverage | Radius (eV) |
|---|---:|---:|---:|---:|---:|
| Dummy | 0.9760 ± 0.0363 | 1.7424 ± 0.0713 | 91.68% | 90.31% | 3.1560 |
| RF | 0.4884 ± 0.0324 | 0.8671 ± 0.0703 | 91.57% | 90.20% | 1.4824 |
| HGB | 0.4837 ± 0.0413 | 0.8749 ± 0.0831 | 91.40% | 89.93% | 1.4284 |
| Legacy MLP | 1.7880 ± 2.5504 | 35.5362 ± 77.2555 | 91.53% | 90.04% | 1.6554 |
| Stable MLP | 0.5634 ± 0.0306 | 0.9983 ± 0.0841 | 91.70% | 90.10% | 1.6237 |

Root-cause evidence: row 1374, Fe9Co7 (Co-Fe), fold 3, experimental gap 0 eV. Legacy prediction 5272.426758 eV; MAGPIE minimum GSmagmom standardized value 262580.62595, training scale approximately 0.000006, raw descriptor 1.548471. Stable prediction -0.068351 eV, maximum absolute pre-clipping robust-scaled retained feature 3.5. This supports extreme scaling/extrapolation as the mechanism; individual safeguards have not been ablated. Fold 3 RMSE fell from 173.7350 to 0.9384 eV. Maximum absolute error across all rows fell from 5272.4268 to 9.8736 eV. Mean MAE decreased 68.49%, RMSE 97.19% relative to same-run legacy MLP. HGB remains best MAE and RF best RMSE. Negative predictions remain possible; no output clipping.

Stable MLP learning curve (fraction of development groups, mean ± SD MAE): 25% 0.6919 ± 0.0425 eV; 50% 0.6478 ± 0.0213 eV; 100% 0.5634 ± 0.0306 eV. These are descriptive repeated-fold results, not independent validation. CPU same-seed synthetic regression test passed; CUDA and multi-seed public benchmark remain unverified. No failed CI jobs required code changes. Artifact expires 2027-03-11; download for archival use.
