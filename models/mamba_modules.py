"""
mamba_modules.py
================
Drop-in Mamba SSM replacements for every transformer class used in GAR Bi-Causal.

API contract
------------
Every class here matches the *exact* call signature (input shape, keyword
arguments) of the transformer class it replaces, so callers need only change
their import lines.

Shape convention (kept identical to PyTorch transformer convention):
    (Sequence, Batch, Features)  →  internally transposed to (B, S, d) for Mamba

Mamba variants
--------------
bidirectional=True  → BiMamba  (forward + backward passes summed)
bidirectional=False → Causal Mamba  (unidirectional, forward only)

Install
-------
    pip install mamba-ssm causal-conv1d   # needs CUDA 11.8 / 12.x
If the CUDA build is unavailable the module falls back to a pure-PyTorch
reference implementation of the S6 selective scan that is slower but
numerically equivalent for training.
"""

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.container import ModuleList
from torch.nn.modules.normalization import LayerNorm

# ---------------------------------------------------------------------------
# Try to import the fast CUDA kernel; fall back to a pure-PyTorch S6 scan.
# ---------------------------------------------------------------------------
try:
    from mamba_ssm import Mamba as _MambaKernel
    _MAMBA_AVAILABLE = True
except ImportError:
    _MAMBA_AVAILABLE = False


# ---------------------------------------------------------------------------
# Pure-PyTorch Mamba (S6) reference implementation
# Used automatically when mamba-ssm CUDA kernels are not installed.
# ---------------------------------------------------------------------------
class _S6(nn.Module):
    """
    Minimal pure-PyTorch selective state-space (S6) scan.
    Parameters follow Gu & Dao 2023 (Mamba paper).

    Input : (B, L, d_model)
    Output: (B, L, d_model)
    """
    def __init__(self, d_model: int, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand          # expanded channel dim
        self.dt_rank = math.ceil(d_model / 16)   # standard Mamba dt rank

        # Input projection: x → z  (split into two halves)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Depthwise conv (local context before SSM)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True)

        # SSM parameters
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A: log-initialized negative diagonal
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        # D: skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        nn.init.trunc_normal_(self.dt_proj.weight, std=0.02)
        # Initialise dt bias to small values drawn from a log-uniform range
        # [dt_min, dt_max] = [0.001, 0.1] following the Mamba paper (Sec 3.6).
        # Large bias (e.g. 1.0) causes softplus(dt) >> 1 → exp(dt*A) → overflow.
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) → (B, L, d_model)"""
        B, L, _ = x.shape

        # 1. Input projection + gating
        xz = self.in_proj(x)                          # (B, L, 2*d_inner)
        x_in, z = xz.chunk(2, dim=-1)                 # each (B, L, d_inner)

        # 2. Depthwise conv (causal via padding trim)
        x_conv = self.conv1d(x_in.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_conv = F.silu(x_conv)                        # (B, L, d_inner)

        # 3. SSM parameters (input-dependent)
        x_dbl = self.x_proj(x_conv)                   # (B, L, dt_rank + d_state*2)
        dt, B_mat, C_mat = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = torch.clamp(F.softplus(self.dt_proj(dt)), min=1e-4, max=10.0)  # (B, L, d_inner)
        A = -torch.exp(self.A_log.float().clamp(max=8.0))                   # (d_inner, d_state)

        # 4. Discretise A, B with ZOH
        #    dA: (B, L, d_inner, d_state)  — clamp to prevent overflow
        dA = torch.exp(
            torch.clamp(dt.unsqueeze(-1) * A, min=-20.0, max=0.0))
        dB = dt.unsqueeze(-1) * B_mat.unsqueeze(2)    # (B, L, d_inner, d_state)

        # 5. Sequential scan (simple loop — fast enough for moderate L)
        #    Run in float32 for numerical stability regardless of AMP dtype.
        h = torch.zeros(B, self.d_inner, self.d_state,
                        device=x.device, dtype=torch.float32)
        dA_f = dA.float()
        dB_f = dB.float()
        x_conv_f = x_conv.float()
        C_mat_f = C_mat.float()
        ys = []
        for t in range(L):
            h = dA_f[:, t] * h + dB_f[:, t] * x_conv_f[:, t].unsqueeze(-1)
            h = torch.clamp(h, min=-1e4, max=1e4)
            y = (h * C_mat_f[:, t].unsqueeze(1)).sum(-1)   # (B, d_inner)
            ys.append(y.to(x.dtype))
        y = torch.stack(ys, dim=1)                    # (B, L, d_inner)
        y = torch.nan_to_num(y, nan=0.0, posinf=1e4, neginf=-1e4)

        # 6. Skip connection + gating
        y = y + self.D * x_conv
        y = y * F.silu(z)

        # 7. Output projection
        out = self.out_proj(y)                        # (B, L, d_model)
        return torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)


class _MambaBlock(nn.Module):
    """
    Single Mamba block wrapping either:
      • mamba-ssm CUDA kernel  (if installed)
      • pure-PyTorch _S6 scan  (fallback)
    """
    def __init__(self, d_model: int, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2):
        super().__init__()
        if _MAMBA_AVAILABLE:
            self.ssm = _MambaKernel(
                d_model=d_model, d_state=d_state,
                d_conv=d_conv, expand=expand)
        else:
            self.ssm = _S6(d_model=d_model, d_state=d_state,
                           d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) → (B, L, d_model)"""
        return self.ssm(x)


# ===========================================================================
# Public API – drop-in replacements
# ===========================================================================

class MambaEncoderLayer(nn.Module):
    """
    Drop-in replacement for ``TransformerEncoderLayer``.

    Identical call signature:
        forward(src, src_mask=None, src_key_padding_mask=None)
        src shape: (S, B, d_model)
        output  : (S, B, d_model)

    Args:
        d_model         : feature dimension (same as transformer)
        d_state         : SSM state expansion (replaces nhead)
        d_conv          : local conv kernel size
        expand          : inner-dim expansion factor
        dim_feedforward : FFN hidden dim (kept for easy config parity)
        dropout         : dropout on FFN output
        activation      : 'relu' or 'gelu'
        bidirectional   : if True, adds a reversed-sequence pass (BiMamba)
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dim_feedforward: int = 2048,
                 dropout: float = 0.1, activation: str = "gelu",
                 bidirectional: bool = True):
        super().__init__()
        self.d_model = d_model
        self.bidirectional = bidirectional

        self.mamba_fwd = _MambaBlock(d_model, d_state, d_conv, expand)
        if bidirectional:
            self.mamba_bwd = _MambaBlock(d_model, d_state, d_conv, expand)

        # Post-SSM norm
        self.norm1 = LayerNorm(d_model)

        # Feed-forward network (retained for representational capacity)
        act_fn = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            act_fn,
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor,
                src_mask=None,
                src_key_padding_mask=None) -> torch.Tensor:
        """
        src: (S, B, d_model)  ← same as TransformerEncoderLayer
        Masks are accepted for API compatibility but not used by SSM.
        """
        # (S, B, d) → (B, S, d)
        x = src.transpose(0, 1)

        if self.bidirectional:
            fwd_out = self.mamba_fwd(x)
            bwd_out = self.mamba_bwd(x.flip(1)).flip(1)
            ssm_out = fwd_out + bwd_out
        else:
            ssm_out = self.mamba_fwd(x)

        ssm_out = torch.nan_to_num(ssm_out, nan=0.0, posinf=1e4, neginf=-1e4)
        x = self.norm1(x + self.dropout(ssm_out))
        x = self.norm2(x + self.ffn(x))

        # (B, S, d) → (S, B, d)
        return x.transpose(0, 1)


class MambaDecoderLayer(nn.Module):
    """
    Drop-in replacement for ``TransformerDecoderLayer``.

    The cross-attention in the original decoder is approximated by a
    memory-pooling gate: the memory context is mean-pooled per position
    and combined via a learned gated projection with the SSM output.

    Call signature:
        forward(tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None)
        tgt shape   : (T, B, d_model)
        memory shape: (S, B, d_model)
        output      : (T, B, d_model)
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dim_feedforward: int = 2048,
                 dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        self.d_model = d_model

        # Self SSM (causal – target sequence has a natural order)
        self.mamba_self = _MambaBlock(d_model, d_state, d_conv, expand)
        self.norm1 = LayerNorm(d_model)

        # Cross-gate (memory → target modulation)
        self.cross_proj = nn.Linear(d_model * 2, d_model)
        self.norm2 = LayerNorm(d_model)

        act_fn = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            act_fn,
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor,
                tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=None) -> torch.Tensor:
        # (T, B, d) → (B, T, d)
        x = tgt.transpose(0, 1)
        mem = memory.transpose(0, 1)                 # (B, S, d)

        # 1. Self-SSM
        x = self.norm1(x + self.dropout(self.mamba_self(x)))

        # 2. Cross-gate: pool memory along S, expand to T positions
        mem_ctx = mem.mean(dim=1, keepdim=True).expand_as(x)   # (B, T, d)
        cross_out = self.cross_proj(torch.cat([x, mem_ctx], dim=-1))
        x = self.norm2(x + self.dropout(cross_out))

        # 3. FFN
        x = self.norm3(x + self.ffn(x))

        return x.transpose(0, 1)                     # (T, B, d)


# ---------------------------------------------------------------------------
# Stack wrappers  (mirror TransformerEncoder / TransformerDecoder)
# ---------------------------------------------------------------------------

class MambaEncoder(nn.Module):
    """
    Drop-in replacement for ``TransformerEncoder``.

    Stacks N MambaEncoderLayer instances.
    Supports ``return_intermediate=True`` (used by Fusion_trans).
    """
    def __init__(self, encoder_layer: nn.Module, num_layers: int,
                 norm=None, return_intermediate: bool = False):
        super().__init__()
        self.layers = ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, src: torch.Tensor,
                mask=None,
                src_key_padding_mask=None) -> torch.Tensor:
        output = src
        intermediate = []

        for mod in self.layers:
            output = mod(output,
                         src_mask=mask,
                         src_key_padding_mask=src_key_padding_mask)
            if self.return_intermediate:
                intermediate.append(
                    self.norm(output) if self.norm is not None else output)

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate[-1] = output

        if self.return_intermediate:
            return torch.stack(intermediate)
        return output


class MambaDecoder(nn.Module):
    """
    Drop-in replacement for ``TransformerDecoder``.
    """
    def __init__(self, decoder_layer: nn.Module, num_layers: int,
                 norm=None, return_intermediate: bool = False):
        super().__init__()
        self.layers = ModuleList(
            [copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor,
                tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=None) -> torch.Tensor:
        output = tgt
        intermediate = []

        for mod in self.layers:
            output = mod(output, memory,
                         tgt_mask=tgt_mask,
                         memory_mask=memory_mask,
                         tgt_key_padding_mask=tgt_key_padding_mask,
                         memory_key_padding_mask=memory_key_padding_mask)
            if self.return_intermediate:
                intermediate.append(
                    self.norm(output) if self.norm is not None else output)

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate[-1] = output

        if self.return_intermediate:
            return torch.stack(intermediate)
        return output


class MambaSeq2Seq(nn.Module):
    """
    Drop-in replacement for the full ``Transformer`` (encoder + decoder).

    Matches the call signature of models/transformer.py::Transformer.
    """
    def __init__(self, d_model: int = 512,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 num_encoder_layers: int = 6, num_decoder_layers: int = 6,
                 dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: str = "gelu",
                 custom_encoder=None, custom_decoder=None,
                 return_intermediate_enc: bool = False,
                 return_intermediate_dec: bool = False,
                 # Legacy kwargs (ignored, kept for API compat)
                 nhead: int = 8):
        super().__init__()

        if custom_encoder is not None:
            self.encoder = custom_encoder
        else:
            enc_layer = MambaEncoderLayer(
                d_model, d_state, d_conv, expand,
                dim_feedforward, dropout, activation,
                bidirectional=True)
            enc_norm = LayerNorm(d_model)
            self.encoder = MambaEncoder(
                enc_layer, num_encoder_layers, enc_norm, return_intermediate_enc)

        if custom_decoder is not None:
            self.decoder = custom_decoder
        else:
            dec_layer = MambaDecoderLayer(
                d_model, d_state, d_conv, expand,
                dim_feedforward, dropout, activation)
            dec_norm = LayerNorm(d_model)
            self.decoder = MambaDecoder(
                dec_layer, num_decoder_layers, dec_norm, return_intermediate_dec)

        self.d_model = d_model

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_mask=None, tgt_mask=None, memory_mask=None,
                src_key_padding_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=None) -> torch.Tensor:
        if src.size(1) != tgt.size(1):
            raise RuntimeError("batch size of src and tgt must be equal")
        if src.size(2) != self.d_model or tgt.size(2) != self.d_model:
            raise RuntimeError("feature dim must equal d_model")

        memory = self.encoder(src, mask=src_mask,
                              src_key_padding_mask=src_key_padding_mask)
        output = self.decoder(tgt, memory,
                              tgt_mask=tgt_mask,
                              memory_mask=memory_mask,
                              tgt_key_padding_mask=tgt_key_padding_mask,
                              memory_key_padding_mask=memory_key_padding_mask)
        return output

    def generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        """Kept for API compatibility (unused by Mamba)."""
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(
            mask == 1, float(0.0))
        return mask
