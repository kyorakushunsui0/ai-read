"""
IRS reflection phase design from predicted (or true) cascaded CSI.

Strategy (phase conjugation):
    theta_n = -angle(c_hat_n)

This makes every reflected path add coherently at the receiver.
"""

import torch
import numpy as np


def design_phase_from_predicted_csi(c_hat_complex):
    """
    Compute IRS phase vector via phase conjugation.

    Args:
        c_hat_complex: complex channel, shape (..., N).
                       Either a numpy array or a torch tensor.

    Returns:
        theta: phase angles in radians, shape (..., N).
        phase_vector: exp(j * theta), same shape as c_hat_complex.
    """
    if isinstance(c_hat_complex, torch.Tensor):
        theta = -torch.angle(c_hat_complex)
        phase_vector = torch.exp(1j * theta)
    else:
        theta = -np.angle(c_hat_complex)
        phase_vector = np.exp(1j * theta)

    return theta, phase_vector
