# NNSD Validation Datasets

These datasets support numerical correctness,
real-world validation and performance characterization.

| Dataset | Task | Inputs | Outputs |
|---|---|---:|---:|
| MNIST | Multiclass classification | 784 | 10 |
| Tox21 | Binary classification | 2048 | 1 |
| California Housing | Regression | 8 | 1 |
| Superconductivity | Regression | 81 | 1 |

## Installation

From the repository root:

    ./validation/install_datasets.sh

Default installation directory:

    /opt/neural/data

Dataset archives contain source or prepared input data,
not trained models or generated validation results.

Dataset licenses are independent of the NNSD license.

## Sources

MNIST:
https://yann.lecun.com/exdb/mnist/

Tox21:
https://tripod.nih.gov/tox21/challenge/

California Housing:
Pace and Barry, Sparse Spatial Autoregressions, 1997.
Distributed through scikit-learn.

Superconductivity:
Hamidieh, K. (2018).
UCI Machine Learning Repository.
https://doi.org/10.24432/C53P47
License: CC BY 4.0.

## Reproducibility

SHA256SUMS records the packaged dataset checksums.
Training, validation and test partitions are generated
by the validation harness.

Normalization must be derived from training data only.
