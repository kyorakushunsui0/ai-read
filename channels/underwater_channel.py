"""
Channel models for underwater IRS cascaded channel generation.

Models:
    - gauss_markov:       AR(1) process  c_t = rho*c_{t-1} + sqrt(1-rho^2)*e_t
    - trajectory_multipath:  Geometry-based multipath with moving AUV
"""

import numpy as np


# ---------------------------------------------------------------------------
# Gauss-Markov (simple AR(1))
# ---------------------------------------------------------------------------

def generate_gauss_markov_channel(
    T: int,
    N: int,
    rho: float = 0.9,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a time-varying cascaded IRS channel matrix via AR(1) process.

    c_t = rho * c_{t-1} + sqrt(1 - rho^2) * e_t,   e_t ~ CN(0, 1)

    Args:
        T: number of time slots.
        N: number of IRS reflecting elements.
        rho: temporal correlation coefficient (0 < rho < 1).
        seed: random seed.

    Returns:
        c: complex-valued channel matrix of shape (T, N).
    """
    rng = np.random.default_rng(seed)

    c_prev = (rng.normal(0, 1, N) + 1j * rng.normal(0, 1, N)) / np.sqrt(2)
    channels = np.zeros((T, N), dtype=complex)
    channels[0] = c_prev

    scale = np.sqrt(1 - rho ** 2) / np.sqrt(2)

    for t in range(1, T):
        e_t = rng.normal(0, 1, N) + 1j * rng.normal(0, 1, N)
        e_t *= scale
        channels[t] = rho * channels[t - 1] + e_t

    return channels


# ---------------------------------------------------------------------------
# Trajectory-based multipath (more realistic underwater IRS channel)
# ---------------------------------------------------------------------------

def generate_trajectory_multipath_channel(config: dict) -> np.ndarray:
    """
    Generate cascaded IRS channel using geometry-based multipath model.

    Scenario:
        - Tx fixed at [0, 0, 0]
        - IRS fixed, centre at [50, 0, -20], elements along x-axis
        - AUV moves along a linear trajectory
        - IRS->AUV link has multiple paths (line-of-sight + reflections)

    Cascaded channel:  c_{n,t} = h_{r,n,t} * g_n
    where g_n is the static Tx->IRS path and h_{r,n,t} is the time-varying
    IRS->AUV multipath channel.

    Args:
        config: dict with keys:
            N, T, fc, c_water, Ts, auv_speed, num_paths, rho_small_scale, seed

    Returns:
        c: complex channel matrix of shape (T, N), normalised to unit avg power.
    """
    N = config.get("N", 16)
    T = config.get("T", 6000)
    fc = config.get("fc", 10000)
    c_water = config.get("c_water", 1500)
    Ts = config.get("Ts", 0.1)
    auv_speed = config.get("auv_speed", 2.0)
    num_paths = config.get("num_paths", 3)
    rho_small_scale = config.get("rho_small_scale", 0.95)
    seed = config.get("seed", 42)

    rng = np.random.default_rng(seed)
    wavelength = c_water / fc
    d_element = wavelength / 2.0

    # ---- positions ----
    tx_pos = np.array([0.0, 0.0, 0.0])
    irs_center = np.array([50.0, 0.0, -20.0])
    auv_init = np.array([80.0, -30.0, -30.0])
    auv_velocity = np.array([auv_speed, 0.2 * auv_speed, 0.0])

    # IRS element positions (along x-axis, centred)
    irs_positions = np.zeros((N, 3))
    for n in range(N):
        offset_x = (n - (N - 1) / 2.0) * d_element
        irs_positions[n] = irs_center + np.array([offset_x, 0.0, 0.0])

    # ---- static Tx->IRS channel ----
    d_gn = np.linalg.norm(irs_positions - tx_pos, axis=1)  # (N,)
    amplitude_gn = 1.0 / (d_gn + 1.0)
    phase_gn = -2.0 * np.pi * fc * d_gn / c_water
    g = amplitude_gn * np.exp(1j * phase_gn)  # (N,)

    # ---- path delay offsets (metres) ----
    path_offsets = np.array([0.0, 5.0, 10.0])[:num_paths]  # LOS, surface, bottom

    # ---- small-scale fading alpha_{p,n}(t): slow Gauss-Markov ----
    alpha = np.zeros((T, num_paths, N), dtype=complex)
    alpha[0] = (rng.normal(0, 1, (num_paths, N))
                + 1j * rng.normal(0, 1, (num_paths, N))) / np.sqrt(2)

    scale = np.sqrt(1.0 - rho_small_scale ** 2) / np.sqrt(2)
    for t in range(1, T):
        innov = (rng.normal(0, 1, (num_paths, N))
                 + 1j * rng.normal(0, 1, (num_paths, N))) * scale
        alpha[t] = rho_small_scale * alpha[t - 1] + innov

    # ---- generate time-varying channel ----
    c = np.zeros((T, N), dtype=complex)

    for t in range(T):
        auv_pos = auv_init + auv_velocity * Ts * t           # (3,)
        d_rn = np.linalg.norm(irs_positions - auv_pos, axis=1)  # (N,)

        h_r = np.zeros(N, dtype=complex)
        for p in range(num_paths):
            d_p = d_rn + path_offsets[p]                      # (N,)
            amplitude_p = 1.0 / (d_p + 1.0)                   # (N,)
            phase_p = -2.0 * np.pi * fc * d_p / c_water       # (N,)
            h_r += alpha[t, p, :] * amplitude_p * np.exp(1j * phase_p)

        c[t] = h_r * g

    # ---- normalise per time slot to unit average power ----
    # Per-slot norm keeps the phase dynamics intact while removing the
    # amplitude drift from AUV movement, so that train/val/test splits
    # are comparable and NMSE values are interpretable across time.
    slot_power = np.mean(np.abs(c) ** 2, axis=1, keepdims=True)  # (T, 1)
    slot_power = np.maximum(slot_power, 1e-12)
    c = c / np.sqrt(slot_power)

    return c
