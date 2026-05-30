"""
Mamba-based channel predictor.

Tries to import the official ``mamba_ssm`` package first.
If unavailable, falls back to a simplified ``SimpleMambaBlock`` so the
project remains fully runnable without extra dependencies.

Input:  (batch, L, 2N)
Output: (batch, 2N)
"""

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Try official Mamba, otherwise use simple fallback
# ---------------------------------------------------------------------------
_HAS_MAMBA = False
try:
    from mamba_ssm import Mamba as _OfficialMamba  # noqa: F401
    _HAS_MAMBA = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Simple fallback Mamba block
# ---------------------------------------------------------------------------
class SimpleMambaBlock(nn.Module):
    """
    A lightweight sequence-modelling block inspired by the Mamba architecture.

    Structure:
        LayerNorm → Linear(expand) → SiLU gate + DepthwiseConv1d → Linear(project)
        → residual connection.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        d_inner = d_model * expand
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2)  # split into value + gate
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner,  # depthwise
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(d_inner, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        residual = x
        x = self.norm(x)

        # Linear projection → value + gate
        proj = self.in_proj(x)                     # (B, L, d_inner*2)
        u, gate = proj.chunk(2, dim=-1)            # each (B, L, d_inner)

        # Depthwise conv1d (operates over seq dim, needs (B, C, L))
        u = u.transpose(1, 2)                      # (B, d_inner, L)
        u = self.conv1d(u)                         # (B, d_inner, L + d_conv - 1)
        u = u[..., : x.size(1)]                    # trim to original length
        u = u.transpose(1, 2)                      # back to (B, L, d_inner)

        # Activation + gate
        u = self.act(u)
        gate = self.act(gate)
        u = u * gate

        # Output projection + residual
        u = self.out_proj(u)                       # (B, L, d_model)
        return u + residual


# ---------------------------------------------------------------------------
# Mamba predictor
# ---------------------------------------------------------------------------
class MambaPredictor(nn.Module):
    """
    Stacked Mamba (or SimpleMambaBlock) predictor for channel forecasting.

    Args:
        input_dim: input feature dimension (2N).
        d_model: internal model dimension.
        num_layers: number of Mamba / SimpleMambaBlock layers.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        num_layers: int = 2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)

        if _HAS_MAMBA:
            self.layers = nn.ModuleList([
                _OfficialMamba(d_model=d_model) for _ in range(num_layers)
            ])
        else:
            self.layers = nn.ModuleList([
                SimpleMambaBlock(d_model=d_model) for _ in range(num_layers)
            ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, L, 2N)
        x = self.input_proj(x)          # (batch, L, d_model)

        for layer in self.layers:
            x = layer(x)                # (batch, L, d_model)

        x = self.norm(x)
        last = x[:, -1, :]              # (batch, d_model)
        return self.head(last)          # (batch, 2N)
