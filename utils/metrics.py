"""Evaluation metrics for channel prediction."""

import numpy as np
import torch

from utils.complex_utils import real_imag_to_complex


def mse_loss_value(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Mean squared error (on the 2N real-valued representation)."""
    return float(torch.nn.functional.mse_loss(y_pred, y_true).item())


def nmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Normalized Mean Squared Error in the complex domain.

    NMSE = ||Y_hat - Y||^2 / ||Y||^2

    Args:
        y_pred: (batch, 2N) float array.
        y_true: (batch, 2N) float array.

    Returns:
        Scalar NMSE (averaged over the batch).
    """
    y_pred_c = real_imag_to_complex(y_pred)
    y_true_c = real_imag_to_complex(y_true)

    num = np.sum(np.abs(y_pred_c - y_true_c) ** 2)
    den = np.sum(np.abs(y_true_c) ** 2)
    return float(num / den) if den > 0 else float("inf")


def nmse_db(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """NMSE in dB: 10 * log10(NMSE)."""
    val = nmse(y_pred, y_true)
    if val <= 0:
        return float("-inf")
    return float(10 * np.log10(val))


def phase_error_rad(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Mean absolute phase error in radians.

    phase_error = mean(|angle(c_hat * conj(c_true))|)

    A value near 0 means the predicted phase is close to the true phase.
    A value near pi means the prediction is anti-correlated.
    """
    y_pred_c = real_imag_to_complex(y_pred)
    y_true_c = real_imag_to_complex(y_true)
    # angle(c_hat * conj(c_true)) = angle(c_hat) - angle(c_true)
    diff = np.angle(y_pred_c * np.conj(y_true_c))
    return float(np.mean(np.abs(diff)))


def phase_error_deg(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Mean absolute phase error in degrees."""
    return float(np.degrees(phase_error_rad(y_pred, y_true)))


def aligned_gain(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Aligned gain: mean(|sum(c_true * exp(-1j * angle(c_hat)), dim=1)|^2).

    This directly measures IRS beamforming effectiveness —
    how well the predicted phases align the true channel elements coherently.

    Args:
        y_pred: (batch, 2N) float array (predicted CSI).
        y_true: (batch, 2N) float array (true CSI).

    Returns:
        Scalar aligned gain (higher is better). Max = (sum_n |c_true_n|)^2.
    """
    c_true = real_imag_to_complex(y_true)
    c_hat = real_imag_to_complex(y_pred)
    pv = np.exp(-1j * np.angle(c_hat))
    h_eff = np.sum(c_true * pv, axis=1)
    return float(np.mean(np.abs(h_eff) ** 2))


def phase_loss_fn(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Phase-aware loss: mean(1 - cos(angle_diff)).

    Used as an auxiliary training objective to encourage predictions
    whose phases are useful for IRS phase conjugation.
    """
    y_pred_c = real_imag_to_complex(y_pred)
    y_true_c = real_imag_to_complex(y_true)
    phase_diff = np.angle(y_pred_c * np.conj(y_true_c))
    return float(np.mean(1.0 - np.cos(phase_diff)))
