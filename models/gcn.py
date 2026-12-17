"""
gcn.py  —  Graph Convolution Networks with Mamba-backed adjacency attention
============================================================================
The single TransformerEncoderLayer inside ``Geo_gcn_withT`` (used as an
attention layer over the flattened N×N adjacency matrix) has been replaced
with a bidirectional ``MambaEncoderLayer`` from models/mamba_modules.py.

All other GCN classes (Geo_gcn, norm_data, embed, cnn1x1,
compute_similarity) are unchanged.
"""

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
import math

# ── Core change: Mamba instead of TransformerEncoderLayer
from models.mamba_modules import MambaEncoderLayer


class Geo_gcn(nn.Module):
    r"""Applies a spatial graph convolution (no time dimension).

    Args:
        in_channels  : input feature channels
        out_channels : output feature channels
    """

    def __init__(self, in_channels, out_channels):
        super(Geo_gcn, self).__init__()
        self.weight = Parameter(torch.FloatTensor(in_channels, out_channels))
        self.reset_parameters()
        self.softmax = nn.Softmax(dim=-1)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, x):
        N, B, D = x.shape
        s1 = x.permute(1, 0, 2).contiguous()   # (B, N, D)
        s2 = x.permute(1, 2, 0).contiguous()   # (B, D, N)
        x  = x.permute(1, 0, 2)                # (B, N, D)
        s3 = s1.matmul(s2)                     # (B, N, N)
        s  = self.softmax(s3)
        x  = s.matmul(x)
        x  = torch.matmul(x, self.weight)
        return x


class Geo_gcn_withT(nn.Module):
    r"""Spatio-temporal GCN with a Mamba-based adjacency attention over time.

    The adjacency attention (previously a TransformerEncoderLayer operating
    over the flattened N×N matrix per time step) is now a bidirectional
    MambaEncoderLayer.  The adjacency matrix entries are symmetric → bidir
    Mamba is the correct choice.

    Args:
        in_channels  : input feature channels
        out_channels : output feature channels
        d_model      : sequence feature dim fed to the Mamba layer
                       (= N*N, the flattened adjacency entries per time step
                        in the original code)
        n_head       : kept for API compatibility; ignored by Mamba
    """

    def __init__(self, in_channels, out_channels, d_model, n_head):
        super(Geo_gcn_withT, self).__init__()

        # Replace TransformerEncoderLayer with bidirectional MambaEncoderLayer.
        # d_model here is the flattened adjacency size (N*N per time step),
        # matching the original usage in BiCausal_strategy1.py:
        #   self.IM = Geo_gcn_withT(hidden_dim, hidden_dim, (N+1)*(N+1), N+1)
        self.A_trans = MambaEncoderLayer(
            d_model=d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            bidirectional=True,         # adjacency is symmetric
        )

        self.weight = Parameter(torch.FloatTensor(in_channels, out_channels))
        self.reset_parameters()
        self.softmax = nn.Softmax(dim=-1)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, x):
        # x: (B, N, T, D)
        B, N, T, D = x.shape
        s1 = x.permute(0, 2, 1, 3).contiguous()   # (B, T, N, D)
        s2 = x.permute(0, 2, 3, 1).contiguous()   # (B, T, D, N)
        x  = x.permute(0, 2, 1, 3)                # (B, T, N, D)
        s3 = s1.matmul(s2)                         # (B, T, N, N)

        # Flatten adjacency entries into a sequence over (B*T) "batches":
        #   s shape before A_trans: (N*N, B*T, 1) — each adj cell is a 1D token
        # But d_model of A_trans = N*N, so the sequence length should be 1 and
        # the "features" dimension carries all N*N entries at once.
        # Correct interpretation:
        #   sequence length S = 1  (one adjacency matrix per time step)
        #   batch            = B*T
        #   feature dim      = N*N
        s_flat = self.softmax(s3).reshape(B * T, -1)          # (B*T, N*N)
        # MambaEncoderLayer: (S, B, d) with S=1, B=B*T, d=N*N
        s_seq  = s_flat.unsqueeze(0)                          # (1, B*T, N*N)
        s_seq  = self.A_trans(s_seq).squeeze(0)               # (B*T, N*N)
        s = self.softmax(s_seq.reshape(B, T, N, N))           # (B, T, N, N)

        x = s.matmul(x)
        x = torch.matmul(x, self.weight)
        return x


# ===========================================================================
# Unchanged auxiliary classes
# ===========================================================================

class norm_data(nn.Module):
    def __init__(self, dim=64, node_n=19):
        super(norm_data, self).__init__()
        self.bn = nn.BatchNorm1d(dim * node_n)

    def forward(self, x):
        bs, c, num_joints, step = x.size()
        x = x.view(bs, -1, step)
        x = self.bn(x)
        x = x.view(bs, -1, num_joints, step).contiguous()
        return x


class embed(nn.Module):
    def __init__(self, dim=4, dim1=128, node_n=19, norm=True, bias=False):
        super(embed, self).__init__()
        if norm:
            self.cnn = nn.Sequential(
                norm_data(dim, node_n),
                cnn1x1(dim, 64, bias=bias),
                nn.ReLU(),
                cnn1x1(64, dim1, bias=bias),
                nn.ReLU(),
            )
        else:
            self.cnn = nn.Sequential(
                cnn1x1(dim, 64, bias=bias),
                nn.ReLU(),
                cnn1x1(64, dim1, bias=bias),
                nn.ReLU(),
            )

    def forward(self, x):
        return self.cnn(x)


class cnn1x1(nn.Module):
    def __init__(self, dim1=4, dim2=4, bias=True):
        super(cnn1x1, self).__init__()
        self.cnn = nn.Conv2d(dim1, dim2, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.cnn(x)


class compute_similarity(nn.Module):
    def __init__(self, dim1, dim2, bias=False):
        super(compute_similarity, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.s1 = cnn1x1(self.dim1, self.dim2, bias=bias)
        self.s2 = cnn1x1(self.dim1, self.dim2, bias=bias)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        s1 = self.s1(x).permute(0, 3, 2, 1).contiguous()
        s2 = self.s2(x).permute(0, 3, 1, 2).contiguous()
        s3 = s1.matmul(s2)
        return self.softmax(s3)
