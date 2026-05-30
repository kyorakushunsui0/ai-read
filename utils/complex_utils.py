"""Conversions between real/imag stacked representation and complex numbers."""

import numpy as np
import torch


def real_imag_to_complex(x):
    """
    Convert (..., 2N) real array/tensor to (..., N) complex.

    First half = real, second half = imag.
    """
    if isinstance(x, torch.Tensor):
        N = x.shape[-1] // 2
        real = x[..., :N]
        imag = x[..., N:]
        return torch.complex(real, imag)
    else:
        N = x.shape[-1] // 2
        real = x[..., :N]
        imag = x[..., N:]
        return real + 1j * imag


def complex_to_real_imag(c):
    """
    Convert (..., N) complex array/tensor to (..., 2N) real.

    First half = real, second half = imag.
    """
    if isinstance(c, torch.Tensor):
        return torch.cat([c.real, c.imag], dim=-1)
    else:
        return np.concatenate([c.real, c.imag], axis=-1)
