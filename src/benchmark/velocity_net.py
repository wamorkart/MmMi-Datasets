"""
MLP velocity network for flow matching on 1D HEP data.

Adapted from the paper's approach (arXiv:2510.21686) which uses a UNet for
image data. For 1D particle physics vectors (JetNet dim=90, CaloChallenge
dim=368), a time-conditioned MLP is more appropriate than a UNet.

The network predicts v(x_t, t) — the velocity field at interpolated point
x_t and time t. Training minimizes MSE between predicted and target velocity
from the conditional OT path.
"""

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding for the time variable, following
    the standard diffusion/flow-matching convention."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResidualBlock(nn.Module):
    """Residual MLP block with time conditioning via scale-shift."""

    def __init__(self, dim, time_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.time_proj = nn.Linear(time_dim, 2 * dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        h = self.norm1(x)
        h = self.act(self.linear1(h))
        # Scale-shift conditioning on time
        scale, shift = self.time_proj(t_emb).chunk(2, dim=-1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.dropout(self.act(self.linear2(h)))
        return x + h


class VelocityMLP(nn.Module):
    """
    Time-conditioned MLP that predicts the velocity field v(x_t, t).

    Architecture:
        - Sinusoidal time embedding -> MLP projection
        - Input projection (data_dim -> hidden_dim)
        - N residual blocks with time conditioning
        - Output projection (hidden_dim -> data_dim)

    Parameters
    ----------
    data_dim : int
        Dimensionality of the data (90 for JetNet, 368 for CaloChallenge).
    hidden_dim : int
        Hidden dimension of the MLP blocks.
    n_blocks : int
        Number of residual blocks.
    time_dim : int
        Dimension of the time embedding.
    dropout : float
        Dropout rate.
    """

    def __init__(self, data_dim, hidden_dim=256, n_blocks=6, time_dim=128, dropout=0.1):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.input_proj = nn.Linear(data_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, time_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, data_dim)

    def forward(self, x, t, **kwargs):
        """
        Parameters
        ----------
        x : (batch, data_dim) — noisy interpolated sample x_t
        t : (batch,) — time in [0, 1]

        Returns
        -------
        v : (batch, data_dim) — predicted velocity
        """
        t_emb = self.time_embed(t)
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, t_emb)
        h = self.output_norm(h)
        return self.output_proj(h)
