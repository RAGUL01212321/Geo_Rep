# Representation Stiffness Experiments

This repository contains experiments on neural-network representations, parameter sensitivity, and stiff/sloppy directions.

## Experiment index

| Folder | Experiment | Main outputs |
|---|---|---|
| `experiments/01_mnist_layer_perturbation` | MNIST representation extraction and layer-wise parameter perturbations | Hidden-state, output, and loss changes |
| `experiments/02_jacobian_sloppiness` | Jacobian sensitivity and singular-value analysis | Jacobian spectra and sensitivity results |
| `experiments/03_stiff_sloppy_directions` | Comparison of stiff and sloppy SVD directions | Perturbation curves and stiff/sloppy comparisons |
| `experiments/04_perturbation_scaling` | Perturbation-magnitude scaling study | Scaling curves, sensitivity, and sloppiness results |
| `experiments/05_function_approximation` | Neural-network approximation of `y = x^2` | Training and representation experiments |
| `experiments/06_depth_comparison` | Perturbation propagation across depths 2–5 | Depth-wise CSV summaries and plots |

The MNIST files required by the experiments are in `data/mnist/`.

Each experiment folder contains the relevant code and generated CSV/PNG results.
