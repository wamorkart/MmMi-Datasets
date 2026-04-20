# HEP Multimodal Benchmark with Controllable Mutual Information

**Paper:** arXiv:2510.21686 — *Multimodal Datasets with Controllable Mutual Information*
(Hashmani, Merz, Qu, Pettee, Cranmer — UW-Madison / Flatiron Institute)

**Branch:** `benchmark/hep-multimodal-mi-2510-21686`

---

## 1. Project Overview

This project implements a benchmark system for evaluating mutual information (MI) estimators
using high-energy physics (HEP) multimodal data. Following the methodology of arXiv:2510.21686,
the framework generates synthetic bimodal datasets with **analytically known MI** by combining:

1. Structured Gaussian latents with controlled correlation
2. Invertible normalizing flows trained on real HEP data
3. MI preservation via the data-processing inequality

The HEP adaptation maps to two particle physics detector modalities:

- **Modality 1 (Tracker):** JetNet gluon jets — 30 particles x 3 features = **90-dimensional**
  (Source: Zenodo 6975118, 177,252 gluon jets)
- **Modality 2 (Calorimeter):** CaloChallenge Dataset 1 photon showers — **368 voxels**
  (Source: Zenodo 8099322, 242,000 photon showers at 15 discrete energies from 256 MeV to 4 TeV)

---

## 2. Three-Stage Data Generation Pipeline

```
Stage 1 (Proto-latents):   u ~ N(0, I)   decomposed into (u_shared, u_noise1, u_noise2)
Stage 2 (Structured):      z = A * u     structured Gaussian latents with Sigma = A A^T
Stage 3 (Observables):     x = f(z)      realistic data via invertible flows
```

### 2.1 Structural Equations

Following Eq. 3-5 of the paper:

```
theta    = eta * u_shared[0]                                    (scalar target)
z1_i     = rho_shared1 * u_shared[0] / sqrt(dim_z1) + rho_noise1 * u_noise1_i
z2_j     = rho_shared2 * u_shared[0] / sqrt(dim_z2) + rho_noise2 * u_noise2_j
```

The `1/sqrt(dim_z)` normalization ensures the shared variance contribution scales
consistently (homogeneous template, cf. Section 3.2 of the paper).

### 2.2 Mixing Matrix

The linear mixing matrix `A` is constructed in `src/benchmark/latents.py:build_mixing_matrix()`:

- **Shape:** (1 + 90 + 368) x (2 + 90 + 368) = 459 x 460
- **Row 0:** theta equation — `A[0, :dim_shared] = 1.0`
- **Rows 1-90:** z1 equations — `A[1+i, 0] = rho_shared1/sqrt(90)`, `A[1+i, dim_shared+i] = rho_noise1`
- **Rows 91-458:** z2 equations — `A[1+dim_z1+j, 0] = rho_shared2/sqrt(368)`, `A[1+dim_z1+j, dim_shared+dim_z1+j] = rho_noise2`

### 2.3 Analytic MI Computation

For multivariate Gaussians with covariance `Sigma = A A^T`:

```
I(Z1; Z2) = 0.5 * (log|Sigma_11| + log|Sigma_22| - log|Sigma_joint|)
```

where `Sigma_11`, `Sigma_22` are marginal covariances and `Sigma_joint` is the
joint covariance of `(Z1, Z2)`. Implemented via `slogdet` for numerical stability.

**MI preservation property:** Since the flows `f` are invertible (bijective),
`I(X1; X2) = I(Z1; Z2)` by the data-processing equality (Eq. 8 of the paper).

---

## 3. Flow-Based Transforms (z -> x)

### 3.1 Architecture: VelocityMLP

Adapted from the paper's UNet (designed for CIFAR-10 images) to a time-conditioned
MLP appropriate for 1D physics feature vectors. Implemented in `src/benchmark/velocity_net.py`.

```
SinusoidalTimeEmbedding (dim=128)
    |
TimeProjection MLP: Linear(128,128) -> SiLU -> Linear(128,128)
    |
InputProjection: Linear(data_dim, 256)
    |
[ResidualBlock] x 6:
    LayerNorm -> Linear(256,256) -> SiLU
    Scale-shift time conditioning: h' = LayerNorm(h) * (1 + scale) + shift
    Dropout(0.1) -> Linear(256,256) -> SiLU
    Residual connection
    |
OutputNorm: LayerNorm(256)
    |
OutputProjection: Linear(256, data_dim)
```

**Time conditioning:** Sinusoidal positional encoding with
`freq_k = exp(-log(10000) * k/64)` for k=0..63, producing 128-dim embeddings.
Scale and shift are projected from the time embedding via `Linear(128, 2*256)`.

### 3.2 Training Configuration

| Parameter | Value |
|-----------|-------|
| Flow path type | Conditional Optimal Transport (CondOTProbPath) |
| Loss | MSE: `\|\|v_pred(x_t, t) - (x_1 - x_0)\|\|^2` |
| Optimizer | AdamW (lr=1e-3) |
| LR schedule | CosineAnnealingLR (T_max=100) |
| Batch size | 512 |
| Epochs | 100 |
| Validation split | 10% |
| ODE solver | Midpoint method, step_size=0.01 |
| Random seed | 42 |

### 3.3 Data Preprocessing

- **Tracker (JetNet):** Per-feature standardization (zero mean, unit variance).
  Zero-padded particles (inactive) are handled by computing statistics only on
  active particles and keeping padded entries at zero. Preprocessing parameters
  (mean, std) saved for inverse transforms.

- **Calorimeter (CaloChallenge):** `log1p` transform (necessary due to 6+ orders
  of magnitude dynamic range), then per-feature standardization. Transform
  parameters saved in the model checkpoint.

### 3.4 Comparison to Paper

| Parameter | Paper (CIFAR-10) | Our Adaptation |
|-----------|------------------|----------------|
| Architecture | UNet (128 channels, 4 res blocks, attention) | MLP (6 res blocks, scale-shift) |
| Optimizer betas | (0.9, 0.95) | (0.9, 0.999) default |
| Learning rate | 1e-4 | 1e-3 |
| Batch size | 64 | 512 |
| Epochs | 3000 (checkpoint ~699) | 100 |
| Dropout | 0.3 | 0.1 |
| ODE solver | Midpoint, step_size=0.01 | Midpoint, step_size=0.01 |
| Path type | CondOT | CondOT |
| Loss | MSE velocity | MSE velocity |

The architectural change (UNet -> MLP) is intentional: UNet spatial convolutions
are designed for 2D images and don't apply to 1D feature vectors. The training
recipe differences (higher LR, larger batch, fewer epochs) are adapted for the
simpler MLP architecture and smaller data dimensions.

### 3.5 Flow Validation

- **Round-trip test:** `x -> z -> x` reconstruction RMSE < 0.01 on standardized data
- **MI preservation control:** Low-dimensional test (dim_z1=dim_z2=5) confirms
  latent-space and observable-space MI estimates agree within 15%

---

## 4. Benchmark Dataset Suite

Generated by `GenerateBenchmarkSuite` law task. 10 datasets at different `rho_shared`
values, each with 10,000 samples. Saved as `.npz` files with keys:
`x1`, `x2`, `z1`, `z2`, `theta`.

### 4.1 MI Sweep Configuration

| Parameter | Value |
|-----------|-------|
| n_samples | 10,000 per dataset |
| dim_shared | 2 (shared proto-latent causes) |
| dim_z1 | 90 (tracker) |
| dim_z2 | 368 (calorimeter) |
| rho_noise1, rho_noise2 | 1.0 |
| eta (target coupling) | 1.0 |
| seed | 42 + dataset_index |

### 4.2 Ground Truth MI Values

| rho_shared | I(Z1; Z2) [nats] | I(theta; Z1) [nats] | I(theta; Z2) [nats] |
|------------|-------------------|----------------------|----------------------|
| 0.01       | 5.00e-09          | 2.50e-05             | 2.50e-05             |
| 0.05       | 3.11e-06          | 6.24e-04             | 6.24e-04             |
| 0.1        | 4.90e-05          | 2.48e-03             | 2.48e-03             |
| 0.2        | 7.40e-04          | 9.71e-03             | 9.71e-03             |
| 0.3        | 3.42e-03          | 2.11e-02             | 2.11e-02             |
| 0.5        | 2.04e-02          | 5.27e-02             | 5.27e-02             |
| 0.7        | 5.72e-02          | 8.98e-02             | 8.98e-02             |
| 0.9        | 1.12e-01          | 1.27e-01             | 1.27e-01             |
| 1.0        | 1.44e-01          | 1.44e-01             | 1.44e-01             |
| 1.5        | 3.26e-01          | 2.12e-01             | 2.12e-01             |

**MI range:** >7 orders of magnitude (5.0e-9 to 0.326 nats).
At rho=1.0, I(Z1;Z2) = I(theta;Z1) = I(theta;Z2), meaning all information
about theta is shared between modalities.

---

## 5. Neural MI Estimators

Implemented in `src/benchmark/mi_estimators.py`. Five variational lower-bound
estimators, all sharing the same critic network architecture.

### 5.1 Critic Network

```
Input: concat(x, y)  ->  Linear(d_x + d_y, 256)
    -> [LayerNorm -> ReLU] -> Linear(256, 256)
    -> [LayerNorm -> ReLU] -> Linear(256, 128)
    -> [LayerNorm -> ReLU] -> Linear(128, 1)  -> T(x,y)
```

For evaluation tasks, smaller critics are used: hidden_dims=[64, 32].

### 5.2 Estimator Loss Functions

**DV (Donsker-Varadhan):**
```
MI = E_p[T(x,y)] - log E_q[exp(T(x, y_shuffled))]
```

**InfoNCE (Contrastive):**
```
Scores: s_ij = T(x_i, y_j) for all i,j
Loss = CrossEntropy(S, labels=identity)
MI = log(batch_size) - Loss
```

**MINE (with EMA baseline, alpha=0.01):**
```
Same as DV but with exponential moving average for stable gradients:
ema = (1-alpha) * ema + alpha * mean(exp(T_marginal))
```

**NWJ (Nguyen-Wainwright-Jordan / f-GAN KL):**
```
MI = E_p[T] - E_q[exp(T - 1)]
```

**SMILE (Smoothed MI, tau=5.0):**
```
T_clipped = clamp(T_marginal, max=tau)
MI = E_p[T] - logsumexp(T_clipped) / batch_size
```

### 5.3 Training Configuration

| Parameter | Value |
|-----------|-------|
| Hidden dims | [64, 32] |
| Epochs | 300 |
| Batch size | 256 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| LR schedule | CosineAnnealingLR |
| Gradient clipping | norm=1.0 |
| Evaluation | 10 random batches averaged |

### 5.4 Dimensionality Reduction

Both observable-space and latent-space evaluations use PCA to project high-dimensional
data (90 + 368 = 458 dims) into a tractable space:

| Evaluation | PCA dim per modality | Total input dim |
|------------|---------------------|-----------------|
| MI (observable) | 2 | 4 |
| MI (latent) | 2 | 4 |
| Regression | 3 | 3 (single) / 6 (joint) |

PCA is fit on the highest-rho dataset (most shared signal) and applied consistently
across all datasets in the sweep. Post-PCA standardization (zero mean, unit variance)
is applied.

---

## 6. Results

### 6.1 MI Estimator Evaluation — Observable Space (M-009)

Estimators run on PCA-reduced observables `(x1, x2)` across the 10-point MI sweep.

| Estimator | Correlation | RMSE [nats] |
|-----------|-------------|-------------|
| NWJ       | 0.9973      | 0.0647      |
| InfoNCE   | 0.9908      | 0.0566      |
| DV        | 0.9906      | 0.0618      |
| MINE      | 0.9906      | 0.0604      |
| SMILE     | 0.9836      | 0.0591      |

All estimators achieve correlation > 0.98 with ground truth. NWJ has highest
correlation; InfoNCE has lowest RMSE. Systematic positive bias at low MI (~0.03
nats floor from finite-sample noise) and underestimation at high MI.

### 6.2 MI Estimator Evaluation — Latent Space (M-009.5)

Same estimators on PCA-reduced latents `(z1, z2)` — no flow approximation error.

| Estimator | Correlation | RMSE [nats] |
|-----------|-------------|-------------|
| MINE      | 0.9994      | 0.0303      |
| SMILE     | 0.9991      | 0.0290      |
| NWJ       | 0.9990      | 0.0290      |
| InfoNCE   | 0.9989      | 0.0516      |
| DV        | 0.0973      | 0.1075      |

MINE, NWJ, and SMILE achieve correlation > 0.999 with RMSE ~0.03 nats — roughly
2x tighter than observable space. DV fails due to training instability at the
highest MI point. InfoNCE slightly overestimates but maintains excellent rank order.

**Key finding:** Latent-space RMSE (~0.03 nats) vs observable-space RMSE (~0.06 nats)
quantifies the cost of the flow transform on MI estimation accuracy.

### 6.3 Downstream Regression (M-010)

MLP regressors predict theta from x1 only, x2 only, or (x1, x2) jointly.
5-fold cross-validation, PCA dim=3 per modality.

| rho_shared | I(Z1;Z2) | X1 Only | X2 Only | Joint |
|------------|----------|---------|---------|-------|
| 0.01       | 5.0e-09  | 1.441   | 1.439   | 1.484 |
| 0.05       | 3.1e-06  | 1.424   | 1.416   | 1.458 |
| 0.1        | 4.9e-05  | 1.436   | 1.424   | 1.469 |
| 0.2        | 7.4e-04  | 1.414   | 1.400   | 1.441 |
| 0.3        | 3.4e-03  | 1.399   | 1.378   | 1.410 |
| 0.5        | 2.0e-02  | 1.388   | 1.336   | 1.362 |
| 0.7        | 5.7e-02  | 1.405   | 1.324   | 1.333 |
| 0.9        | 1.1e-01  | 1.340   | 1.249   | 1.256 |
| 1.0        | 1.4e-01  | 1.339   | 1.228   | 1.236 |
| 1.5        | 3.3e-01  | 1.272   | 1.165   | 1.169 |

**Observations:**
- RMSE decreases from ~1.44 to ~1.17 as MI increases (Spearman rho < -0.5)
- X2 (calorimeter, 368-dim) outperforms X1 (tracker, 90-dim) at high MI
- Joint regression matches or outperforms best single-modality (within 5% tolerance)
- At low MI (rho <= 0.1), all modes converge — the shared signal is too weak

---

## 7. Regressor Architecture

Implemented in `src/benchmark/regression.py`.

```
RegressorMLP:
    Linear(input_dim, 128) -> ReLU
    Linear(128, 64) -> ReLU
    Linear(64, 1)  -> theta_pred
```

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=1e-3, weight_decay=1e-4) |
| LR schedule | CosineAnnealingLR (T_max=200) |
| Batch size | 256 |
| Epochs | 200 |
| Cross-validation | 5-fold |
| Loss | MSE |

---

## 8. Task DAG (law/luigi)

```
DownloadJetNet --------+
                       +---> PreprocessData (tracker) ---+
                       |                                 |
DownloadCaloChallenge--+---> TrainFlow (tracker) --------+---> GenerateBenchmarkSuite --+
                       |                                 |                              |
                       +---> TrainFlow (calorimeter) ----+     ValidateFlows            |
                                                               ValidateCaloFlow         |
                                                                                        |
                              +-- EvaluateMIEstimators (observable, M-009) <-------------+
                              +-- EvaluateMILatent (latent, M-009.5) <-------------------+
                              +-- EvaluateRegression (downstream, M-010) <---------------+
```

All tasks extend `BaseTask` from `src/base.py` and use `law` (luigi-based)
workflow management with `--local-scheduler`.

---

## 9. Output Files

```
out/version_dev/
+-- DownloadJetNet/
|   +-- jetnet_gluon.npz              (177,252 jets, shape 30x3)
+-- DownloadCaloChallenge/
|   +-- calochallenge_photons.npz     (242,000 showers, shape 368)
+-- PreprocessData_tracker/
|   +-- preprocessed.npz              (standardized tracker data + mean/std)
+-- TrainFlow_tracker/
|   +-- flow_tracker.pt               (model checkpoint)
|   +-- history_tracker.json          (loss curves)
+-- TrainFlow_calo/
|   +-- flow_calo.pt                  (model checkpoint + calo_mean/calo_std)
|   +-- history_calo.json
+-- GenerateBenchmarkSuite/
|   +-- suite_summary.json            (metadata for all 10 datasets)
|   +-- benchmark_rho_*.npz           (10 files: x1, x2, z1, z2, theta)
|   +-- benchmark_rho_*_meta.json     (per-dataset MI values and config)
+-- EvaluateMIEstimators/
|   +-- evaluation_results.json       (5 estimators x 10 datasets)
|   +-- results_table.json
|   +-- mi_estimated_vs_true.pdf      (scatter plot)
+-- EvaluateMILatent/
|   +-- latent_mi_results.json        (5 estimators x 10 datasets, latent space)
|   +-- latent_mi_estimated_vs_true.pdf
+-- EvaluateRegression/
|   +-- regression_results.json       (3 modes x 10 datasets x 5 folds)
|   +-- rmse_vs_mi.pdf               (RMSE vs MI curve)
```

---

## 10. Milestone Summary

| ID | Title | Status |
|----|-------|--------|
| M-001 | Paper specification extraction | Approved |
| M-002 | Download and explore JetNet data | Approved |
| M-003 | Download and explore CaloChallenge data | Approved |
| M-004 | Preprocess and standardize JetNet | Approved |
| M-005 | Train flow on JetNet (tracker) | Approved |
| M-006 | Train flow on CaloChallenge (calorimeter) | Approved |
| M-007 | Validate flow invertibility and MI preservation | Approved |
| M-008 | Generate benchmark dataset suite (MI sweep) | Approved |
| M-009 | MI estimator evaluation (observable space) | Approved |
| M-009.5 | MI estimation in proto-latent space | Passing |
| M-010 | Downstream regression evaluation | Passing |

---

## 11. Test Suite

| Test File | Tests | Coverage |
|-----------|-------|----------|
| `test_preprocess.py` | Data loading, standardization, inverse transforms | M-002 to M-004 |
| `test_train_flow_calo.py` | Calo flow training convergence, generation quality | M-006 |
| `test_validate_flows.py` | Round-trip RMSE, MI preservation control | M-007 |
| `test_benchmark_suite.py` | MI monotonicity, dataset shapes, NaN checks | M-008 |
| `test_mi_estimators.py` | Critic network, loss functions, training convergence, evaluation | M-009 |
| `test_mi_latent.py` | Latent z1/z2 presence, latent MI evaluation quality | M-009.5 |
| `test_regression.py` | Regressor MLP, cross-validation, RMSE trends, joint performance | M-010 |

---

## 12. Comparison to Paper (arXiv:2510.21686)

| Aspect | Paper (CIFAR-10) | HEP Adaptation |
|--------|------------------|----------------|
| Data modalities | Car/Frog images (32x32x3) | JetNet jets (90-dim) + CaloChallenge showers (368-dim) |
| Flow architecture | UNet (128 ch, attention) | VelocityMLP (256 hidden, 6 res blocks) |
| MI estimators | DV, JS, InfoNCE, MINE, NWJ, SMILE | DV, InfoNCE, MINE, NWJ, SMILE |
| Best estimator corr. | NWJ: 0.996 | NWJ: 0.997 |
| MI range | 0.028 - 1.39 nats | 5.0e-9 - 0.326 nats |
| Downstream task | CNN classifier | MLP regressor |
| Latent-space eval | Not reported separately | MINE/NWJ/SMILE: corr > 0.999 |

The HEP adaptation achieves comparable estimator performance with more challenging
physics data. The latent-space evaluation (M-009.5) is an addition not in the
original paper, providing a cleaner validation of MI controllability.

---

## 13. Dependencies

Listed in `environment.yml`:
- Python 3.14
- PyTorch 2.11 (CUDA)
- law, luigi (workflow management)
- flow-matching, torchdiffeq (flow training and ODE solving)
- scikit-learn (PCA)
- scipy (KSG estimator, statistical tests)
- matplotlib (plotting)
- h5py, numpy (data I/O)
