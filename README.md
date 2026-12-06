# Particle Trajectory Classification and Variable Grouping

## Project overview

This project classifies four motion regimes of simulated 2D particle trajectories (normal diffusion, subdiffusion, superdiffusion and directed motion) from multivariate time series computed from the particle coordinates. It then studies how grouping these variables into two views affects a multi-view 1D CNN made of view-specific encoders and a shared encoder.

The project starts directly from trajectory coordinates: it does not involve microscopy videos, particle detection or tracking.

## Dataset

Trajectories are simulated with the [`andi-datasets`](https://github.com/andichallenge/andi_datasets) library (version 2.1.13) of the Anomalous Diffusion (AnDi) challenge, using its theoretical fractional Brownian motion (FBM) model. For FBM, the mean squared displacement grows as MSD(t) ∝ t^α, where α is the anomalous diffusion exponent.

The four classes are defined for this project and are **not** official classes of the AnDi benchmark.

| Class | Construction | Parameters |
|---|---|---|
| Normal diffusion | FBM with α = 1 (Brownian motion) | α = 1 |
| Subdiffusion | FBM, negatively correlated displacements | α ∈ {0.3, 0.4, 0.5, 0.6, 0.7} |
| Superdiffusion | FBM, positively correlated displacements | α ∈ {1.3, 1.4, 1.5, 1.6, 1.7} |
| Directed motion | Brownian motion plus a constant drift | drift of 0.1 to 0.3 displacement standard deviations per frame, random direction |

- 4000 trajectories (1000 per class) of 100 frames, generated with a fixed seed (42).
- The interval 0.7 < α < 1.3 is excluded because, with 100 frames, trajectories with α close to 1 cannot be reliably distinguished from Brownian motion.
- `andi-datasets` simulates FBM on the time interval [0, 1], so the step size depends directly on α. Each trajectory is divided by the standard deviation of its displacements, as in the AnDi challenge, so that the classifier cannot rely on the absolute scale of the motion.

As a sanity check, the slope of the ensemble-averaged MSD in log-log scale is 1.01 for normal diffusion, 0.56 for subdiffusion, 1.59 for superdiffusion and 1.33 for directed motion.

![One trajectory per class](results/figures/trajectory_examples.png)

## Methodology

1. **Variable extraction.** Eight interpretable time series are computed from x(t) and y(t) and aligned on the common time steps t = 2, …, 99 (length 98):

| Variable | Definition |
|---|---|
| `rel_x`, `rel_y` | position relative to the starting point |
| `dx`, `dy` | displacement during one frame |
| `speed` | norm of the displacement |
| `tangential_acc` | change of speed between two frames |
| `dist_origin` | distance to the starting point |
| `cos_turn` | cosine of the angle between two consecutive displacements |

2. **Preprocessing.** Stratified split at the trajectory level (70 % training, 15 % validation, 15 % test), standardization with a `StandardScaler` fitted on the training set only, and conversion to tensors of shape (trajectories, variables, time steps).
3. **Variable grouping.** The same eight variables are split into two views with three strategies (see below).
4. **Training.** The same model and settings are used for every strategy: `CrossEntropyLoss`, Adam (learning rate 0.001), batch size 64, at most 30 epochs, early stopping on the validation loss with a patience of 5 epochs.
5. **Evaluation.** Accuracy, macro F1-score and confusion matrix on the test set.

## Model architecture

| Component | Layers | Input | Output |
|---|---|---|---|
| View encoder k | Conv1d(C_k, 32, kernel 5) → ReLU → Conv1d(32, 64, kernel 5) → ReLU → global average pooling | (B, C_k, 98) | (B, 64) |
| Concatenation | | 2 × (B, 64) | (B, 128) |
| Shared encoder | Linear(128, 64) → ReLU | (B, 128) | (B, 64) |
| Classifier | Linear(64, 4) | (B, 64) | (B, 4) |

B is the batch size and C_k the number of variables in view k. The model has 30,468 trainable parameters for every strategy.

## Variable grouping strategies

The three strategies use the same eight variables and two views.

| Strategy | Rule | View 1 | View 2 |
|---|---|---|---|
| Physical type | position variables vs. displacement and motion variables | `rel_x`, `rel_y`, `dist_origin` | `dx`, `dy`, `speed`, `tangential_acc`, `cos_turn` |
| Random | random permutation (seed 42), same view sizes as the physical grouping | `dx`, `dy`, `speed` | `rel_x`, `rel_y`, `tangential_acc`, `dist_origin`, `cos_turn` |
| Correlation | Pearson correlation on the training set, average-linkage hierarchical clustering on 1 − \|r\|, cut into two clusters | `rel_y`, `dy` | `rel_x`, `dx`, `speed`, `tangential_acc`, `dist_origin`, `cos_turn` |

The variables form four weakly correlated pairs (`speed`/`tangential_acc`: r = 0.68; `rel_x`/`dx`, `rel_y`/`dy` and `dist_origin`/`cos_turn`: r = 0.21), and all other correlations are close to zero. The last merges of the clustering therefore occur between almost uncorrelated groups (distances 0.97 to 0.99), which explains the unbalanced 2/6 split of the correlation grouping.

![Correlation heatmap](results/figures/correlation_heatmap.png)

## Experimental results

Test results (600 trajectories, 150 per class) of the reference run, executed on Kaggle (Python 3.13, CPU session). The model is small enough to run without a GPU; the notebook uses CUDA automatically when it is available. A local run with the pinned `requirements.txt` (Python 3.10) produces the same data and test scores within about 0.2 points.

| Strategy | Best epoch | Test accuracy | Test macro F1 |
|---|---|---|---|
| Physical type | 28 | 0.813 | 0.809 |
| Random | 28 | 0.812 | 0.809 |
| Correlation | 28 | 0.827 | 0.823 |

![Training curves](results/figures/training_curves.png)

![Confusion matrices](results/figures/confusion_matrices.png)

- Subdiffusion and superdiffusion are almost always recognized (at least 142 of 150 test trajectories per class for every strategy).
- Most errors are confusions between directed motion and normal diffusion: 53 to 61 directed trajectories are predicted as normal, and 27 or 28 normal trajectories as directed. For the weakest drifts, the distance travelled because of the drift over 98 frames is of the same order as the Brownian spread, so these trajectories are probably ambiguous by construction.
- The three groupings give very close scores. The correlation grouping is 1.3 to 1.5 points above the others (8 or 9 more correct test trajectories out of 600). With a single training run per strategy and a standard error of about 1.6 points, this difference is not significant.
- Every grouping keeps the eight variables, and the shared encoder receives both view representations, so the grouping only changes which variables are combined in the first convolutions. In this setting, it has no clear effect on performance.
- Training and validation curves stay close (no visible overfitting). The validation loss was still decreasing slowly at the 30-epoch limit, and early stopping was not triggered.

Main limitations: simulated FBM trajectories without localization noise, a fixed length of 100 frames, an excluded interval of α around 1, and a single training run per strategy.

## Installation and usage

```bash
git clone https://github.com/HaoudarNouhaila/particle-trajectory-classification.git
cd particle-trajectory-classification
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/trajectory_classification.ipynb
```

The notebook runs in about two minutes on a CPU. It writes its figures to `results/figures/` and the comparison table to `results/comparison.csv`.

To run it on Kaggle, set your username in the `id` field of `kernel-metadata.json` (private notebook, GPU and internet enabled), then run:

```bash
kaggle kernels push -p .
kaggle kernels status <username>/particle-trajectory-classification
kaggle kernels output <username>/particle-trajectory-classification -p kaggle_output
```

On Kaggle, the first cell installs `andi-datasets` without its dependencies, to keep the preinstalled numpy version.

```
particle-trajectory-classification/
├── notebooks/trajectory_classification.ipynb
├── results/
│   ├── figures/
│   └── comparison.csv
├── requirements.txt
├── kernel-metadata.json
└── README.md
```

## References

1. G. Muñoz-Gil, G. Volpe, M. A. Garcia-March et al., *Objective comparison of methods to decode anomalous diffusion*, Nature Communications 12, 6253 (2021). https://doi.org/10.1038/s41467-021-26320-w
2. G. Muñoz-Gil, B. Requena, G. Volpe, M. A. Garcia-March and C. Manzo, *AnDiChallenge/ANDI_datasets: Challenge 2020 release (v1.0)*, Zenodo (2021). https://doi.org/10.5281/zenodo.4775311. Library documentation: https://andichallenge.github.io/andi_datasets/
3. B. B. Mandelbrot and J. W. Van Ness, *Fractional Brownian motions, fractional noises and applications*, SIAM Review 10(4), 422–437 (1968). https://doi.org/10.1137/1010093
4. R. Metzler, J.-H. Jeon, A. G. Cherstvy and E. Barkai, *Anomalous diffusion models and their properties: non-stationarity, non-ergodicity, and ageing at the centenary of single particle tracking*, Physical Chemistry Chemical Physics 16, 24128–24164 (2014). https://doi.org/10.1039/C4CP03465A
5. M. J. Saxton and K. Jacobson, *Single-particle tracking: applications to membrane dynamics*, Annual Review of Biophysics and Biomolecular Structure 26, 373–399 (1997). https://doi.org/10.1146/annurev.biophys.26.1.373
6. C. Xu, D. Tao and C. Xu, *A survey on multi-view learning*, arXiv:1304.5634 (2013). https://arxiv.org/abs/1304.5634

The `andi-datasets` library is distributed under the MIT license and relies on the [`stochastic`](https://github.com/crflynn/stochastic) library (MIT license) for FBM simulation.

## Author

Nouhaila Haoudar ([HaoudarNouhaila](https://github.com/HaoudarNouhaila))
