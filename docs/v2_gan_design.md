# v2 GAN Integration Design

## Overview

v2 adds a neural-network-based generation path alongside the v1 Gaussian copula.
The `ModelSpec.mode` field dispatches `simulate()` to the appropriate path:

| mode          | description                                                  |
|---------------|--------------------------------------------------------------|
| `"copula"`    | v1 Gaussian copula (default, CPU, fast)                      |
| `"passthrough"` | Raw data bootstrap baseline                                |
| `"gan"` *(v2)* | GAN-based generator (higher fidelity, heavier to train)     |

The v1 spec fields remain valid under `"gan"` mode as a fallback and for
property comparison.

---

## Motivation and Limitations of v1

The v1 copula model:
- Captures marginal distributions exactly (empirical CDF)
- Captures pairwise factor correlations (Gaussian copula)
- Captures temporal autocorrelation per factor (AR(1))

What it **cannot** capture:
- **Non-linear** factor dependencies (copula is Gaussian ↔ rank correlations only)
- **Regime changes**: quiet vs. crisis correlation regimes
- **Cross-factor temporal dynamics**: e.g. when momentum is high, value tends to mean-revert faster
- **Tail dependence**: joint extremes are underestimated in a Gaussian copula
- **Interaction between cross-sectional dispersion and factor level**

The v2 GAN directly learns the joint distribution without parametric assumptions.

---

## Proposed Architecture

### Option A: CTGAN on Cross-Sectional Slices (simpler)

Treat each date's cross-section as a "table row" (a 2000-dimensional vector of
factor values).  Use [CTGAN](https://github.com/sdv-dev/CTGAN) or
[CopulaGAN](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/copulaganstatistical-model)
from the `sdv` library.

```
Input: (n_dates, n_factors)  — one row per date, columns = per-stock factor statistics
                               (e.g. cross-sectional mean, std, IQR per factor)
```

**Temporal dynamics**: after generating cross-sectional statistics, the per-stock
rank structure is still drawn from the v1 rank-residual model (copula hybrid).

**Pros**: leverages battle-tested `sdv` library; pure CPU training feasible for
100-column inputs.

**Cons**: doesn't model inter-stock dynamics; still uses v1 for within-cross-section ranks.

### Option B: TimeGAN (full temporal model)

[TimeGAN](https://proceedings.neurips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html)
explicitly models temporal dependencies via an embedding + supervisor + generator + discriminator
with a recurrent backbone.

```
Input shape: (n_stocks, n_dates, n_factors)
Output:      (n_stocks_new, n_dates_new, n_factors)
```

**Pros**: captures non-linear cross-factor temporal dynamics end-to-end.

**Cons**: requires PyTorch; training is slow on CPU for large panels; hyperparameter
sensitive; evaluation is hard.

### Option C: CorrGAN (correlation-matrix focused)

[CorrGAN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3620208) generates
realistic correlation matrices from a GAN trained on historical Gram matrices.
Combine with v1 marginals for a hybrid:

1. Train CorrGAN on rolling 12-month factor correlation matrices → generates
   realistic time-varying Σ(t).
2. At each simulated date, use Σ(t) from CorrGAN instead of the static v1 Σ.
3. Keep v1 marginals, AR(1) dynamics, and rank-residual model.

This is the **recommended v2 approach** for the datagan use case:
- Minimal departure from v1 (only the correlation part changes)
- CPU-feasible (GAN input = flattened upper triangle of 100×100 matrix = 4950 values)
- Models time-varying correlation regimes directly

---

## Recommended v2 Roadmap

### Phase 2a: CorrGAN hybrid

**New file**: `datagan/corrgan.py`

```python
@dataclass
class CorrGANSpec:
    window_size: int              # rolling window in months for historical corr matrices
    latent_dim: int               # GAN latent space dimension (e.g. 64)
    generator_weights: list       # serialised generator network weights
    input_scaler_mean: list[float]
    input_scaler_std: list[float]

def fit_corrgan(
    df: pd.DataFrame,
    float_cols: list[str],
    window_size: int = 12,
    latent_dim: int = 64,
    n_epochs: int = 500,
    random_state: int | None = None,
) -> CorrGANSpec: ...

def sample_correlation_path(
    spec: CorrGANSpec,
    n_dates: int,
    *,
    rng: np.random.Generator,
) -> np.ndarray:  # shape (n_dates, n_factors, n_factors)
    ...
```

`ModelSpec` gains:
```python
corrgan: CorrGANSpec | None = None   # populated for mode="gan"
```

`simulate()` with `mode="gan"`:
- Calls `sample_correlation_path()` → time-varying Σ(t)
- For each date t, draws rank-residuals from N(0, Σ(t)) instead of static Σ
- All other steps identical to v1 copula path

**Dependencies to add**:
```
torch>=2.0           # lightweight, CPU-only wheels available
```

### Phase 2b: Full TimeGAN (optional, GPU-accelerated)

For users with GPU access and very large panels (4000 stocks × 300 dates × 100 factors).
Uses the `ydata-synthetic` library or a custom implementation.

---

## ModelSpec Changes for v2

```python
@dataclass
class ModelSpec:
    ...
    # v2 additions
    mode: Literal["copula", "passthrough", "gan"] = "copula"
    corrgan: CorrGANSpec | None = None
    gan_weights_path: str | None = None   # already present as stub in v1
```

The `to_dict` / `from_dict` serialization will need to handle `CorrGANSpec`'s
weight tensors — store as nested Python lists (same pattern as Cholesky factor).

---

## Training Data Requirements

| Approach     | Min dates | Min stocks | Training time (CPU) |
|--------------|-----------|------------|---------------------|
| CorrGAN      | 60        | any        | ~5 min (100 factors) |
| CTGAN        | 500       | 50+        | ~30 min              |
| TimeGAN      | 200       | 200+       | hours (GPU preferred) |

---

## Evaluation Metrics (v2 additions)

Beyond the v1 KS / IQR / ACF tests, v2 should be evaluated on:

- **Tail dependence coefficient**: P(F_X(X) > u | F_Y(Y) > u) as u → 1
- **Correlation regime detection**: compare clustering of rolling Σ matrices
  (train vs. synthetic) using k-means on upper-triangular vectors
- **Maximum mean discrepancy (MMD)**: non-parametric test for joint distribution
  similarity, implemented via kernel trick on daily cross-sections
- **Discriminative score**: train a classifier to distinguish real vs. synthetic
  cross-sections; AUC should be close to 0.5 for good synthesis
- **Predictive score**: train a forecaster on synthetic data, test on real;
  compare to a forecaster trained on real data (train/test split)
