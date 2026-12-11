# Materials Property ML

> **Status: planned / documentation only.** No implementation or validated results are claimed yet.

## Objective

Predict inorganic semiconductor bandgaps from composition and structural descriptors.

## Planned technology stack

matminer, scikit-learn, PyTorch, pandas.

## Initial scientific case study

Use a documented public benchmark such as Matbench with its applicable data terms.

## Development roadmap

- [ ] **M1:** Audit dataset and missing values.
- [ ] **M2:** create composition descriptors.
- [ ] **M3:** establish baseline regressors.
- [ ] **M4:** compare neural models.
- [ ] **M5:** evaluate grouped splits and uncertainty.

## Scientific validation and acceptance criteria

Prevent leakage through grouped or benchmark splits; report MAE, RMSE and baseline comparisons; distinguish computed from experimental targets.

## Proposed repository structure

```text
src/          # reusable implementation
notebooks/    # executable examples and explanations
tests/        # numerical and software regression tests
data/         # small synthetic or licensed inputs and provenance
examples/     # reproducible workflows
docs/         # methodology and validation notes
```

## Reproducibility

The first implementation milestone will establish installation instructions, dependency versions, example inputs and test commands. Notebooks will support VS Code/Jupyter. Record units, random seeds where applicable, numerical settings and data provenance. Do not commit credentials, confidential research data or large generated outputs.

## Planned deliverables

A documented runnable workflow, automated tests, a reproducible case study and a versioned release with clearly stated scientific limitations.

## Maintainer

Paulo Ernesto Marchezi, PhD — [scientific computing portfolio](https://github.com/pauloernestom).

See the repository LICENSE for licensing terms.
