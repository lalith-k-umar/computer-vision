"""
STTR_trans.py  —  Mamba-based Spatio-Temporal Transformer Replacement
======================================================================
Replaces the original two-stream (time + space) TransformerEncoderLayer
blocks with:
  • Causal MambaEncoderLayer  for the temporal axis  (time flows forward)
  • Bidirectional MambaEncoderLayer for the spatial axis (symmetric agents)

Public API is identical to the original:
    STTR_trans(x: Tensor[N, B, T, C]) → Tensor[N, B, T, C]
"""

import torch
import torch.nn as nn
from models.mamba_modules import MambaEncoderLayer
from models.position_encoding import PositionEmbeddingAbsoluteLearned_1D


class mamba_block(nn.Module):
    """
    Single spatio-temporal Mamba block.

    Replaces ``trans_block`` from the original code.

    Two independent Mamba passes:
      1. Temporal pass — causal Mamba over T frames, for each (N, B) pair
      2. Spatial pass  — bidirectional Mamba over N agents, for each (B, T) pair

    Outputs are cross-injected (same as the original bidirectional fusion):
      tempST = time_mamba(x + spatial_residual)
      tempTS = space_mamba(x + temporal_residual)
      memory = tempST + tempTS

    Args:
        d_model         : feature dimension
        d_state         : SSM state size (replaces nhead)
        d_conv          : local conv kernel width
        expand          : inner-dim expansion factor
        dim_feedforward : FFN hidden dimension
        dropout         : dropout rate
    """

    def __init__(self, d_model: int = 128, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dim_feedforward: int = 512, dropout: float = 0.1):
        super().__init__()

        # ── Temporal encoder: causal (unidirectional, time → future)
        self.time_mamba = MambaEncoderLayer(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            bidirectional=False,          # causal
        )

        # ── Spatial encoder: bidirectional (no ordering among agents)
        self.position_mamba = MambaEncoderLayer(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            bidirectional=True,           # symmetric over agent positions
        )

        # Learned positional embeddings (still useful as extra inductive bias)
        self.time_embed_layer = PositionEmbeddingAbsoluteLearned_1D(50, d_model)
        self.position_embed_layer = PositionEmbeddingAbsoluteLearned_1D(50, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, B, T, C)
        returns: (N, B, T, C)
        """
        N, B, T, C = x.shape
        device = x.device

        # ── 1. Temporal pass: reshape to (N*B, T, C) — sequence over time
        time_ids = torch.arange(1, T + 1, device=device).unsqueeze(0).expand(N * B, -1)
        time_seq = self.time_embed_layer(time_ids)           # (N*B, T, C)
        temp_T = x.reshape(N * B, T, C) + time_seq
        temp_T = self.time_mamba(
            temp_T.transpose(0, 1)                           # (T, N*B, C)
        ).transpose(0, 1).view(N, B, T, C)                   # (N, B, T, C)

        # ── 2. Spatial pass: reshape to (B*T, N, C) — sequence over agents
        spatial_ids = torch.arange(1, N + 1, device=device).unsqueeze(0).expand(B * T, -1)
        spatial_seq = self.position_embed_layer(spatial_ids)  # (B*T, N, C)
        temp_S = x.permute(1, 2, 0, 3).contiguous().view(B * T, N, C) + spatial_seq
        temp_S = self.position_mamba(
            temp_S.transpose(0, 1)                            # (N, B*T, C)
        ).transpose(0, 1).view(B, T, N, C).permute(2, 0, 1, 3).contiguous()  # (N, B, T, C)

        # ── 3. Cross-inject (fuse spatial info into time and temporal info into space)
        # tempST: time_mamba( x + temp_S )
        x_plus_S = (x + temp_S).reshape(N * B, T, C)
        tempST = self.time_mamba(
            x_plus_S.transpose(0, 1)
        ).transpose(0, 1).view(N, B, T, C)

        # tempTS: space_mamba( x + temp_T )
        x_plus_T = (x + temp_T).permute(1, 2, 0, 3).contiguous().view(B * T, N, C)
        tempTS = self.position_mamba(
            x_plus_T.transpose(0, 1)
        ).transpose(0, 1).view(B, T, N, C).permute(2, 0, 1, 3).contiguous()

        # ── 4. Fuse and return (N, B, T, C)
        memory = tempST + tempTS
        return memory


class STTR_trans(nn.Module):
    """
    Stacked Mamba spatio-temporal encoder.

    Replaces the original STTR_trans that stacked ``trans_block`` instances.
    Public API is identical.

    Args:
        d_model           : feature dimension
        d_state           : SSM state size
        d_conv            : local conv kernel width
        expand            : inner-dim expansion factor
        num_encoder_layers: number of stacked mamba_block layers
        num_decoder_layers: kept for API compatibility (not used)
        dim_feedforward   : FFN hidden dim
        dropout           : dropout rate
        activation        : kept for API compatibility (always gelu internally)
        nhead             : kept for API compatibility (ignored)
    """

    def __init__(self, d_model: int = 256, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2,
                 num_encoder_layers: int = 6, num_decoder_layers: int = 1,
                 dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: str = "gelu",
                 nhead: int = 8):           # kept for backward compat
        super().__init__()
        self.num_layers = num_encoder_layers
        self.blocks = nn.ModuleList([
            mamba_block(d_model, d_state, d_conv, expand, dim_feedforward, dropout)
            for _ in range(self.num_layers)
        ])
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, B, T, C) — N agents, B batch, T time frames, C features
        returns: (N, B, T, C)
        """
        memory = x
        for block in self.blocks:
            memory = block(memory)
        memory = self.dropout(memory)
        return memory
