# Underwater-IRS-Mamba

Channel Prediction and IRS Reflection Configuration for Underwater Acoustic Communications using Mamba.

## Overview

This project implements an experiment framework for studying **Mamba-based channel prediction** in underwater IRS-aided acoustic communication systems. It:

1. Generates time-varying cascaded IRS channel data via a geometry-based multipath model with moving AUV.
2. Trains several predictors (LSTM, GRU, Transformer, Mamba) to forecast the channel `K` steps ahead from a history of `L` slots.
3. Designs IRS reflection phases from the predicted CSI via phase conjugation.
4. Evaluates NMSE, phase error, aligned gain, and achievable rate.

## System Model

- **Single transmitter**, **single underwater IRS** (N reflecting elements), **single AUV receiver**.
- The cascaded channel for element `n` at slot `t` is: `c_{n,t} = h_{r,n,t} * g_{n}`.
- The Tx→IRS path `g_n` is static (geometry-based).
- The IRS→AUV path `h_{r,n,t}` is time-varying with multiple paths, AUV movement, and small-scale fading.
- IRS phase design uses phase conjugation: `theta_n = -angle(c_hat_n)`.
- The effective channel after IRS reflection: `h_eff = sum_n c_{true,n} * exp(j * theta_n)`.

## Channel Models

### `trajectory_multipath` (default)
Geometry-based channel with:
- Tx at [0,0,0], IRS at [50,0,-20], AUV moving along [auv_speed, 0.2*auv_speed, 0]
- Multiple paths (LOS, surface reflection, bottom reflection)
- Small-scale fading as slow Gauss-Markov AR(1) process (controlled by `rho_small_scale`)
- Per-time-slot power normalization to remove amplitude drift

### `gauss_markov`
Simple AR(1) model: `c_t = rho * c_{t-1} + sqrt(1 - rho^2) * e_t`

## Installation

```bash
pip install -r requirements.txt
```

### Optional: Official Mamba (mamba-ssm)

```bash
pip install mamba-ssm
```

If `mamba-ssm` is not installed, the project automatically falls back to a built-in `SimpleMambaBlock`.

## Quick Start

**Before running, clean old artifacts:**

```bash
rm -f data/*.npz results/checkpoints/*.pt results/logs/*.json results/figures/*.png
```

Then run the full pipeline:

```bash
python run_all.py
```

This will run sanity check, train all models, evaluate them, and run horizon experiments. Results are saved under `results/`.

## Individual Steps

### Sanity check

```bash
python sanity_check.py --config configs/default.yaml
```

Verifies data integrity, shape correctness, NMSE consistency, temporal correlation, and prints physical parameters (wavelength, phase change per slot).

### Train a single model

```bash
python train.py --model lstm   --config configs/default.yaml
python train.py --model gru    --config configs/default.yaml
python train.py --model transformer --config configs/default.yaml
python train.py --model mamba  --config configs/default.yaml
```

### Phase-aware loss

When `use_phase_loss: true` is set in the config, training adds an auxiliary loss:

```
phase_diff = angle(c_hat * conj(c_true))
phase_loss = mean(1 - cos(phase_diff))
total_loss = MSE + phase_loss_weight * phase_loss
```

This encourages predictions whose phases are useful for IRS phase conjugation, making channel prediction more suitable for beamforming applications. Control the trade-off with `phase_loss_weight` (default 0.1).

### Evaluate all methods

```bash
python evaluate.py --config configs/default.yaml
```

Outputs NMSE, NMSE (dB), phase error (degrees), **aligned gain**, and Rate vs SNR.

**Aligned gain**: `mean(|sum(c_true * exp(-1j * angle(c_hat)))|^2)` — directly measures IRS beamforming effectiveness. Higher is better. Perfect CSI achieves `(sum_n |c_true_n|)^2`.

### Horizon experiments

```bash
python experiments/exp_nmse_vs_horizon.py --config configs/default.yaml
python experiments/exp_rate_vs_horizon.py --config configs/default.yaml
```

Study NMSE and Rate as prediction horizon K varies over [1, 5, 10, 20, 30].

## Configuration

Key parameters in `configs/default.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| N | 16 | IRS elements |
| L | 16 | Input sequence length |
| T | 8000 | Total time slots |
| prediction_horizon | 10 | K steps ahead prediction |
| fc | 5000 | Carrier frequency (Hz) |
| c_water | 1500 | Sound speed (m/s) |
| Ts | 0.02 | Sampling interval (s) |
| auv_speed | 0.5 | AUV speed (m/s) |
| rho_small_scale | 0.95 | Small-scale fading correlation |
| num_paths | 3 | Multipath components |
| use_phase_loss | true | Enable phase-aware loss |
| phase_loss_weight | 0.1 | Phase loss weight in total loss |
| batch_size | 64 | Training batch size |
| epochs | 30 | Max training epochs |
| hidden_dim | 64 | RNN hidden dimension |
| d_model | 64 | Transformer/Mamba latent dimension |
| num_layers | 2 | Number of layers |
| nhead | 4 | Transformer attention heads |

## Output

- `results/checkpoints/` — trained model weights (`.pt`).
- `results/logs/evaluation_results.json` — NMSE, NMSE dB, PhaseErr, AlignedGain, Rate vs SNR for each method.
- `results/logs/nmse_vs_horizon.json` — NMSE vs prediction horizon K.
- `results/logs/rate_vs_horizon.json` — Rate vs prediction horizon K.
- `results/figures/` — NMSE bar plot, Rate vs SNR curves, NMSE/Rate vs horizon plots.

## Extensions

- Realistic underwater path loss (Thorp / Urick models).
- Multipath delay spread.
- 3-D AUV trajectory.
- Direct (non-IRS) link.
- Discrete-phase IRS constraints.
- Active / STAR-RIS configurations.
