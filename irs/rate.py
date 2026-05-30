"""
Effective channel and achievable rate computation for the IRS-aided system.

The effective channel with N IRS elements and phase vector exp(j*theta_n) is:

    h_eff = sum_{n=1}^{N} c_{true,n} * beta * exp(j*theta_n)

Achievable rate (assuming Gaussian signalling):

    Rate = log2(1 + P * |h_eff|^2 / sigma2)

where P = 10^(SNR_dB / 10) and sigma2 = 1.
"""

import numpy as np
import torch


def compute_effective_channel(c_true_complex, phase_vector, beta: float = 1.0):
    """
    Compute the effective scalar channel after IRS reflection.

    Args:
        c_true_complex: true cascaded channel (..., N), complex.
        phase_vector: IRS phase shifts exp(j*theta_n), same shape.
        beta: reflection amplitude (0 < beta <= 1). Default 1 (ideal).

    Returns:
        h_eff: effective complex channel, shape (...).
    """
    if isinstance(c_true_complex, torch.Tensor):
        h_eff = torch.sum(c_true_complex * beta * phase_vector, dim=-1)
    else:
        h_eff = np.sum(c_true_complex * beta * phase_vector, axis=-1)
    return h_eff


def compute_rate_batch(
    c_true_complex: np.ndarray,
    phase_vector: np.ndarray,
    snr_db: float,
    beta: float = 1.0,
) -> np.ndarray:
    """
    Compute achievable rate for a batch of samples at a given SNR.

    Args:
        c_true_complex: (batch, N) complex array.
        phase_vector:   (batch, N) complex array.
        snr_db:         SNR in dB (scalar).
        beta:           IRS amplitude coefficient.

    Returns:
        rate: (batch,) float array, rate in bps/Hz.
    """
    h_eff = compute_effective_channel(c_true_complex, phase_vector, beta)  # (batch,)
    P = 10 ** (snr_db / 10.0)
    sigma2 = 1.0
    snr_linear = P * (np.abs(h_eff) ** 2) / sigma2
    rate = np.log2(1 + snr_linear)
    return rate


def compute_average_rate(
    c_true_complex: np.ndarray,
    phase_vector: np.ndarray,
    snr_db: float,
    beta: float = 1.0,
) -> float:
    """Average achievable rate over a batch."""
    rates = compute_rate_batch(c_true_complex, phase_vector, snr_db, beta)
    return float(np.mean(rates))
