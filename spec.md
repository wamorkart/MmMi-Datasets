# Methodology Specification: arXiv:2510.21686

**Paper:** "Multimodal Datasets with Controllable Mutual Information"
**Authors:** Hashmani, Merz, Qu, Pettee, Cranmer (University of Wisconsin–Madison / Flatiron Institute)

---

## 1. Framework Overview

The framework generates multimodal datasets with analytically known mutual information (MI)
via a three-step pipeline:

```
u ~ N(0, I)  →  z = A · u  →  x_i = f_i(z_i)
(proto-latents)  (structured     (realistic
                  Gaussian        observables)
                  latents)
```

**Key property:** Because each f_i is a continuous bijective map (normalizing flow),
MI is preserved: I(X_i; X_j) = I(Z_i; Z_j) (Eq. 8).

---

## 2. Step 1: Proto-Latent Generation (u → z)

### 2.1 Proto-latent variables

- **Shared proto-latents:** ũ ∈ R^{N_θ} — common causes inducing correlation between
  the target θ and modalities x_i.
- **Private proto-latents:** û_j ∈ R^d, j = 1, ..., N_u — unique to each modality.
- All proto-latents are i.i.d. standard normal: u ~ N(0, I).

### 2.2 Structural equations (Eq. 1–2)

The latent vector is:

```
z = (z_θ, z_1, ..., z_{N_z})^T = A · (ũ, û_1, ..., û_{N_u})^T     (Eq. 1)
```

where:
- z_θ ∈ R: scalar target quantity of interest
- z_i ∈ R^d: latent variables for modality i
- A: mixing matrix encoding the causal structure

**Simple bimodal causal model (Fig. 1a, Eq. 2):**

```
z_θ = η · ũ_1
z_1 = ρ̃_11 · ũ_1 · 1_d + ρ̂_11 · û_1
z_2 = ρ̃_12 · ũ_1 · 1_d + ρ̂_22 · û_2
```

Hyperparameters: η, ρ̃_ki, ρ̂_ji ∈ R.

### 2.3 General structural equations with templates (Eq. 9, 12)

```
z_θ = Σ_{k=1}^{N_θ} η_k · ũ_k

z_i = Σ_{k=1}^{N_θ} ρ̃_ik · ũ_k · T_ik  +  Σ_{j=1}^{N_u} ρ̂_ij · û_j     (Eq. 12)
```

where T_ik ∈ R^d is a **template** controlling how information about ũ_k is
distributed across the components of z_i.

**Template examples:**
- Homogeneous: T_ik = (1/d) · 1_d — uniform information distribution
- Concentrated: T_ik = e_m (one-hot) — all information in one component

### 2.4 Scalable multimodal model (Section 4.3, Eq. 11)

For N_z modalities with decay parameters α, β ≥ 1:

```
z_θ = η · ũ_1
z_i = β^{-i} · ρ̃ · ũ_1 · 1_d + Σ_{j=1}^{N_u} α^{-|i-j|} · ρ̂ · û_j     (Eq. 11)
```

- Large α → correlation between modalities decays fast with |i − j|
- Large β → only first few modalities have significant MI with θ

---

## 3. Step 2: Analytic Mutual Information (Eq. 3–7, Appendix B)

### 3.1 Covariance matrix (Eq. 3)

Since z = A · u and u ~ N(0, I):

```
Σ = Cov(Z, Z) = A · A^T     (Eq. 3)
```

### 3.2 Block structure (Eq. 4)

Partition Σ into blocks corresponding to z_θ, z_1, z_2:

```
Σ = | Σ_θθ  Σ_θ1  Σ_θ2 |
    | Σ_1θ  Σ_11  Σ_12 |
    | Σ_2θ  Σ_21  Σ_22 |

Γ_ij = | Σ_ii  Σ_ij |     (reduced 2-block matrix)
       | Σ_ji  Σ_jj |
```

### 3.3 MI formula for multivariate Gaussians (Eq. 5)

```
I(θ; Z_1) = (1/2) · ln( |Σ_θθ| · |Σ_11| / |Γ_θ1| )     (Eq. 5a)

I(Z_1; Z_2) = (1/2) · ln( |Σ_11| · |Σ_22| / |Γ_12| )    (Eq. 5b)
```

where |·| denotes the matrix determinant.

### 3.4 Closed-form MI for the simple bimodal model (Eq. 6–7)

```
I(θ; Z_1) = -(1/2) · log(1 - d · ρ̃²_11 / (ρ̂²_11 + d · ρ̃²_11))     (Eq. 6)

I(Z_1; Z_2) = -(1/2) · log(1 - d² · ρ̃²_11 · ρ̃²_12 /
              [(ρ̂²_11 + d · ρ̃²_11) · (ρ̂²_22 + d · ρ̃²_12)])          (Eq. 7)
```

### 3.5 General analytic formulae (Appendix B, Eq. 13–23)

For the general bimodal structural equations (Eq. 13):

```
z_θ = Σ_{k=1}^{N_θ} η_k · ũ_k
z_i = Σ_{k=1}^{N_θ} ρ̃_ik · ũ_k · 1_d + Σ_{j=1}^{N_u} ρ̂_ij · û_j
```

Define the following scalars:

```
a = Σ_k η²_k                                            (variance of z_θ)

r_1 = Σ_k η_k · ρ̃_1k       r_2 = Σ_k η_k · ρ̃_2k     (cross terms θ–modality)

o = Σ_k ρ̃²_1k              q = Σ_k ρ̃²_2k             (shared variance within modality)

p = Σ_k ρ̃_1k · ρ̃_2k                                   (shared cross-modality term)

b = o + Σ_j ρ̂²_1j          c = q + Σ_j ρ̂²_2j         (total variance per modality)

f = p + Σ_j ρ̂_1j · ρ̂_2j                               (total cross-modality term)
```

The covariance matrix has the structure (Eq. 14):

```
Σ = | a          r_1 · 1^T        r_2 · 1^T        |
    | r_1 · 1    (b-o)·I_d + o·J_d   (f-p)·I_d + p·J_d |
    | r_2 · 1    (f-p)·I_d + p·J_d   (c-q)·I_d + q·J_d |
```

where I_d is the d×d identity and J_d is the d×d all-ones matrix.

**Block determinants (Eq. 16–20):**

```
|Σ_11| = (b - o)^{d-1} · [b + (d-1) · o]                        (Eq. 16)

|Σ_22| = (c - q)^{d-1} · [c + (d-1) · q]                        (Eq. 17)

|Γ_θ1| = (b - o)^{d-1} · [a · (b + (d-1)·o) - d · r²_1]        (Eq. 19)

|Γ_12| = [(b-o)(c-q) - (f-p)²]^{d-1}
       · [(b+(d-1)o)(c+(d-1)q) - (f+(d-1)p)²]                   (Eq. 20)
```

**Closed-form MI (Eq. 21–23):**

```
I(θ; Z_1) = -(1/2) · log(1 - d·r²_1 / [a · (b + (d-1)·o)])     (Eq. 21)

I(θ; Z_2) = -(1/2) · log(1 - d·r²_2 / [a · (c + (d-1)·q)])     (Eq. 22)

I(Z_1; Z_2) = (d-1)/2 · log((b-o)(c-q) / [(b-o)(c-q) - (f-p)²])
            + (1/2) · log([(b+(d-1)o)(c+(d-1)q)]
                        / [(b+(d-1)o)(c+(d-1)q) - (f+(d-1)p)²])  (Eq. 23)
```

---

## 4. Step 3: Flow-Based Transform (z → x)

### 4.1 MI preservation property (Eq. 8)

Each modality block z_i is independently transformed by a pretrained invertible flow:

```
x_i = f_i(z_i)
```

Because f_i is a continuous bijection:

```
I(X_i; X_j) = I(Z_i; Z_j)     (Eq. 8)
```

This follows from the data-processing inequality (equality holds for invertible transforms).

### 4.2 Flow architecture

**Paper uses:** Continuous-time normalizing flows via flow matching, pretrained on CIFAR-10
class-conditional distributions.

**Our adaptation:** Continuous-time normalizing flows via flow matching (same as paper),
with an MLP velocity network adapted for 1D HEP vectors:
- Modality 1 (tracker): JetNet gluon jets (dim = 90)
- Modality 2 (calorimeter): CaloChallenge photon showers (dim = 368)

Flow matching produces an invertible ODE-based transform, preserving MI.
Reference implementation: https://github.com/RKHashmani/MmMi-Datasets

### 4.3 Flow training details (our choices)

- **Architecture:** VelocityMLP with 6 residual blocks, hidden_dim=256,
  sinusoidal time embedding, scale-shift conditioning (adapted from paper's UNet
  for 1D data)
- **Library:** flow-matching (Meta), torchdiffeq
- **Path:** CondOTProbPath (conditional optimal transport)
- **Loss:** MSE between predicted velocity v(x_t, t) and target velocity u_t = x_1 - x_0
- **Training:** AdamW optimizer, lr=1e-3, cosine LR schedule, 100 epochs, batch_size=512
- **Validation:** 10% held-out for loss monitoring
- **Sampling:** ODESolver with midpoint method, step_size=0.01

---

## 5. MI Estimator Benchmark Protocol (Section 4.1, Table 1)

### 5.1 Dataset generation

Generate 10 datasets by sweeping ρ_shared to produce MI values from ~0.03 to ~1.4 nats
(paper range: I(X_1; X_2) ∈ [0.0284, 1.39]).

Each dataset: 10,000 paired samples (x_1, x_2) with known analytic MI.

### 5.2 Estimators to benchmark

| Estimator | Reference | Key idea |
|-----------|-----------|----------|
| DV        | Donsker & Varadhan (1983) | f-divergence variational bound |
| InfoNCE   | van den Oord et al. (2018) | Contrastive lower bound on MI |
| MINE      | Belghazi et al. (2018) | Neural MI estimation via DV bound |
| NWJ       | Nguyen, Wainwright & Jordan (2010) | f-divergence with different baseline |
| SMILE     | Song & Ermon (2020) | Smoothed MI lower bound (clip param τ) |

### 5.3 Evaluation metrics

- **Correlation:** Pearson correlation between estimated and true MI across the 10 datasets
- **RMSE:** Root mean square error between estimated and true MI

**Paper results (Table 1):**

| Estimator | Correlation | RMSE   |
|-----------|------------|--------|
| DV        | 0.995      | 0.1094 |
| JS        | 0.993      | 0.3049 |
| InfoNCE   | 0.991      | 0.1981 |
| MINE      | 0.993      | 0.0983 |
| NWJ       | 0.996      | 0.0851 |
| SMILE-1   | 0.998      | 0.0935 |
| SMILE-5   | 0.993      | 0.0974 |
| SMILE-inf | 0.993      | 0.0969 |

---

## 6. Downstream Regression Evaluation (Section 4.1, Fig. 4)

### 6.1 Task

Regress target θ from modality data X_1 (and/or X_2) as a function of I(θ; X_1).

### 6.2 Protocol

- Use the same 10 datasets from the MI sweep
- I(θ; X_1) ranges from ~0.134 to ~1.73 (paper values)
- Train a shallow network (paper: CNN for CIFAR images; our adaptation: MLP for HEP features)
- Select best model after training for 500 epochs
- 5-fold cross-validation, report mean ± std RMSE

### 6.3 Expected result

- RMSE of θ̂ decreases monotonically as I(θ; X_1) increases (Fig. 4)
- Joint (X_1, X_2) regression outperforms single-modality at all MI levels
- Prediction error distributions are unbiased (centered at 0)

---

## 7. Our HEP Adaptation Details

### 7.1 Modality mapping

| Paper (CIFAR-10)        | Our adaptation (HEP)                    |
|------------------------|-----------------------------------------|
| Car images (d=3072)    | JetNet gluon jets (d=90)                |
| Frog images (d=3072)   | CaloChallenge photon showers (d=368)    |
| Class-conditional flow | Modality-specific flow                  |

### 7.2 Simple bimodal causal model

We use the causal model from Fig. 1(a) / Eq. 2 with:
- N_θ = 1 shared proto-latent (ũ_1)
- N_u = 2 private proto-latents (û_1, û_2)
- z_θ ∈ R^1: scalar target
- z_1 ∈ R^{90}: tracker latent
- z_2 ∈ R^{368}: calorimeter latent

Structural equations:
```
z_θ = η · ũ_1
z_1 = ρ̃ · ũ_1 · 1_{90} + ρ̂_1 · û_1        (û_1 ∈ R^{90})
z_2 = ρ̃ · ũ_1 · 1_{368} + ρ̂_2 · û_2       (û_2 ∈ R^{368})
```

MI sweep: vary ρ̃ (shared coupling) across 10 values while keeping ρ̂_1, ρ̂_2 fixed.

### 7.3 Preprocessing

- **JetNet:** Zero-padded particles handled → standardize (μ=0, σ=1)
- **CaloChallenge:** log1p transform → standardize (μ=0, σ=1)

### 7.4 MI sweep parameter values

ρ_shared ∈ {0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5}

with ρ̂_1 = ρ̂_2 = 1.0, η = 1.0.

---

## 8. Test Targets Summary

| Component | Test targets |
|-----------|-------------|
| Proto-latent generation | z is Gaussian, Σ = AA^T matches analytic formula |
| Analytic MI | Numerical MI matches closed-form (Eq. 21–23) within 1e-10 |
| Flow training (tracker) | NLL converges; FPD/KPD within 2× baseline |
| Flow training (calo) | NLL converges; KS test p > 0.01 per layer |
| Flow invertibility | Round-trip RMSE < 0.01 |
| MI preservation | Latent vs observable MI agree within 15% (low-dim test) |
| Benchmark suite | 10 datasets, monotonic MI, ≥1 order of magnitude range |
| MI estimators | ≥1 estimator: correlation > 0.95, RMSE < 0.2 nats |
| Regression | RMSE monotonically decreasing with MI; joint > single |
