"""
Underwater acoustic path loss models (placeholder for future extension).

Currently implements the Thorp model for absorption loss.
"""

import numpy as np


def thorp_pathloss(d: float, fc: float) -> float:
    """
    Thorp absorption model for underwater acoustics.

    Args:
        d: distance in meters.
        fc: carrier frequency in Hz.

    Returns:
        path_loss: linear path loss (>= 1).
    """
    f_khz = fc / 1000.0
    d_km = d / 1000.0

    # Absorption coefficient (dB/km) — Thorp's formula
    alpha_db_per_km = (
        0.11 * (f_khz ** 2) / (1 + f_khz ** 2)
        + 44 * (f_khz ** 2) / (4100 + f_khz ** 2)
        + 2.75e-4 * f_khz ** 2
        + 0.003
    )

    # Spreading loss (spherical) + absorption
    spreading_loss = 20 * np.log10(d) if d > 0 else 0.0
    absorption_loss = alpha_db_per_km * d_km

    total_loss_db = spreading_loss + absorption_loss
    return 10 ** (total_loss_db / 10.0)
