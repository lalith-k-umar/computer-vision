"""
unified_modules.py
==================
Modular building blocks for the Unified Relationship Map Bi-Causal architecture:
1. UnifiedRelationshipMap: Shared scaled dot-product attention across all 13 nodes (12 players + 1 ball)
   with diagonal self-loop masking and independent teammate Softmax normalization.
2. GeometryAwareHOIExtractor: Continuous 2D Euclidean distance and Sigmoid compatibility network
   solving the single-ball softmax degeneracy.
3. LightweightTemporalModule: 1D Depthwise Separable Temporal Convolution capturing motion over T frames.
4. BidirectionalCrossGating: Information-theoretic evidence exchange between HR and HOI.
5. PredictionHeadsAndFusion: Aligned with trainer.py contract for 4 group heads and individual person actions.
6. compute_symmetric_kl_loss: Stable bidirectional symmetric KL divergence.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnifiedRelationshipMap(nn.Module):
    """
    Module 1: Unified Relationship Map
    Computes shared scaled dot-product affinity across all 13 entities (12 players + 1 ball),
    masks diagonal self-loops for players, normalizes HR independently, and passes value messages.
    """
    def __init__(self, d_model=256, n_heads=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, person_feats, object_feats):
        """
        Args:
            person_feats: (B, N, T, D) or (B, T, N, D)
            object_feats: (B, No, T, D) or (B, T, No, D)
        Returns:
            f_hr:         (B, T, N, D)  — Value-projected Human Relations features
            hr_map:       (B, T, N, N)  — Normalized person-person interaction weights
            hoi_raw_sim:  (B, T, N, No) — Raw feature affinity logits between players and ball
            v_person:     (B, T, N, D)  — Projected person value features
            v_object:     (B, T, No, D) — Projected object value features
        """
        device = person_feats.device

        # Standardize to (B, T, N, D) and (B, T, No, D)
        if person_feats.dim() == 4 and person_feats.shape[2] == 10:  # (B, N, T, D)
            p = person_feats.permute(0, 2, 1, 3).contiguous()
        else:
            p = person_feats
        
        if object_feats.dim() == 4 and object_feats.shape[2] == 10:  # (B, No, T, D)
            o = object_feats.permute(0, 2, 1, 3).contiguous()
        else:
            o = object_feats

        B, T, N, D = p.shape
        No = o.shape[2]
        total_nodes = N + No

        # Concatenate 12 players and 1 ball -> (B, T, 13, D)
        V = torch.cat([p, o], dim=2)

        # Q, K, V Linear Projections
        V_flat = V.view(B * T, total_nodes, D)
        Q = self.q_proj(V_flat).view(B * T, total_nodes, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(V_flat).view(B * T, total_nodes, self.n_heads, self.head_dim).transpose(1, 2)
        V_val = self.v_proj(V_flat).view(B, T, total_nodes, D)

        v_person = V_val[:, :, :N, :]      # (B, T, N, D)
        v_object = V_val[:, :, N:, :]      # (B, T, No, D)

        # Pairwise Scaled Dot-Product Affinity: (B, T, 13, 13)
        scores = torch.matmul(Q, K.transpose(-1, -2)) * self.scale
        scores = scores.view(B, T, self.n_heads, total_nodes, total_nodes).mean(dim=2)

        # HR Sub-Matrix with Diagonal Masking (Suppresses self-loops: player i -> player i)
        s_pp = scores[:, :, :N, :N].clone()
        diag_mask = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        s_pp = s_pp.masked_fill(diag_mask, float('-inf'))

        # Row-wise Softmax across the other 11 teammates
        hr_map = F.softmax(s_pp, dim=-1)
        hr_map = torch.nan_to_num(hr_map, nan=0.0)
        hr_map = self.dropout(hr_map)

        # Raw HOI Affinity Logits (Person to Object)
        hoi_raw_sim = scores[:, :, :N, N:total_nodes]  # (B, T, N, No)

        # Value-projected Message Passing
        f_hr = self.out_proj(torch.matmul(hr_map, v_person))  # (B, T, N, D)

        return f_hr, hr_map, hoi_raw_sim, v_person, v_object


class GeometryAwareHOIExtractor(nn.Module):
    """
    Module 2: Geometry-Aware HOI Extractor
    Calculates player-ball interaction strength using continuous 2D relative geometry
    and appearance similarity, passing through Sigmoid activation to solve 1-ball degeneracy.
    """
    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()
        # Input features: p_i (D) + o (D) + Δx (1) + Δy (1) + r (1) + raw_sim (1) = 2D + 4
        self.compat_net = nn.Sequential(
            nn.Linear(d_model * 2 + 4, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, person_feats, object_feats, person_coords, object_coords, hoi_raw_sim):
        """
        Args:
            person_feats:  (B, T, N, D)
            object_feats:  (B, T, No, D)
            person_coords: (B, T, N, 2)  continuous normalized coordinates in [0, 1]
            object_coords: (B, T, No, 2) continuous normalized coordinates in [0, 1]
            hoi_raw_sim:   (B, T, N, No) raw dot-product affinity logits from Module 1
        Returns:
            f_hoi:         (B, T, N, D)  — Final HOI representations
            hoi_weights:   (B, T, N, No) — Interaction probabilities in [0, 1]
        """
        B, T, N, D = person_feats.shape
        No = object_feats.shape[2]

        # Expand tensors across pairwise (N, No) dimensions
        p_exp = person_feats.unsqueeze(3).expand(-1, -1, -1, No, -1)   # (B, T, N, No, D)
        o_exp = object_feats.unsqueeze(2).expand(-1, -1, N, -1, -1)   # (B, T, N, No, D)

        p_xy = person_coords.unsqueeze(3).expand(-1, -1, -1, No, -1)  # (B, T, N, No, 2)
        o_xy = object_coords.unsqueeze(2).expand(-1, -1, N, -1, -1)  # (B, T, N, No, 2)

        # Continuous 2D Relative Geometry
        delta_xy = o_xy - p_xy                                       # (B, T, N, No, 2)
        dist = torch.norm(delta_xy, dim=-1, keepdim=True)            # (B, T, N, No, 1) - Euclidean distance
        sim = hoi_raw_sim.unsqueeze(-1)                              # (B, T, N, No, 1) - Feature similarity

        # Predict Interaction Probability via Sigmoid (Independent for each player-ball pair)
        compat_input = torch.cat([p_exp, o_exp, delta_xy, dist, sim], dim=-1)  # (B, T, N, No, 2D + 4)
        hoi_weights = self.compat_net(compat_input).squeeze(-1)                 # (B, T, N, No) in [0, 1]

        # Modulate object features by interaction probabilities
        o_weighted = torch.matmul(hoi_weights, object_feats)                    # (B, T, N, D)

        # Combine player's own representation with weighted ball interaction
        f_hoi = self.out_proj(torch.cat([person_feats, o_weighted], dim=-1))   # (B, T, N, D)

        return f_hoi, hoi_weights


class LightweightTemporalModule(nn.Module):
    """
    Module 3: Lightweight Temporal Module
    Replaces heavy dual-path Spatio-Temporal Transformers with a multi-scale
    1D Depthwise Separable Temporal Convolution + Attention Pooling over actors.
    """
    def __init__(self, d_model=256, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv1d = nn.Sequential(
            # Depthwise conv: captures motion trajectory per feature channel across t-1, t, t+1
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model),
            # Pointwise conv: mixes channel representations
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.conv1d_dilated = nn.Sequential(
            # Dilated depthwise conv (dilation=2) for wider temporal motion context
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size - 1, dilation=2, groups=d_model),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        # Attention pooling over N players so key actors (spiker/setter) are not diluted by 1/N
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, features):
        """
        Args:
            features: Tensor of shape (B, T, N, D)
        Returns:
            clip_feat: (B, D)    — Global clip-level feature (attention-pooled over players)
            node_feat: (B, N, D)  — Per-player feature (pooled over time per player)
        """
        B, T, N, D = features.shape

        # Reshape to (B * N, D, T) for 1D convolution along time T
        x = features.permute(0, 2, 3, 1).contiguous().view(B * N, D, T)

        # Multi-scale Depthwise Separable Temporal Convolution with Residual Skips
        x = x + self.conv1d(x)
        x = x + self.conv1d_dilated(x)

        # Reshape back to (B, N, D, T)
        x = x.view(B, N, D, T)

        # Per-player representation (mean over time T): (B, N, D)
        node_feat = x.mean(dim=-1)

        # Global clip representation (attention-weighted over players N): (B, D)
        attn_weights = F.softmax(self.attn_pool(node_feat), dim=1)  # (B, N, 1)
        clip_feat = (attn_weights * node_feat).sum(dim=1)            # (B, D)

        return clip_feat, node_feat


class BidirectionalCrossGating(nn.Module):
    """
    Module 4a: Bidirectional Cross-Gating
    Lightweight cross-gating channel exchanging evidence between
    Human Relations (HR) and Human-Object Interactions (HOI).
    """
    def __init__(self, d_model=256):
        super().__init__()
        self.gate_hr = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.gate_hoi = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.norm_hr = nn.LayerNorm(d_model)
        self.norm_hoi = nn.LayerNorm(d_model)

    def forward(self, z_hr, z_hoi):
        """
        z_hr:  (B, D) — clip-level HR representation from Module 3
        z_hoi: (B, D) — clip-level HOI representation from Module 3
        """
        concat_feats = torch.cat([z_hr, z_hoi], dim=-1)  # (B, 2D)

        g_hr = self.gate_hr(concat_feats)                # (B, D) gate in [0, 1]
        g_hoi = self.gate_hoi(concat_feats)              # (B, D) gate in [0, 1]

        z_prime_hr = self.norm_hr(z_hr + g_hr * z_hoi)   # HR enriched by HOI
        z_prime_hoi = self.norm_hoi(z_hoi + g_hoi * z_hr) # HOI enriched by HR

        return z_prime_hr, z_prime_hoi, g_hr, g_hoi


class PredictionHeadsAndFusion(nn.Module):
    """
    Module 4b: Prediction Heads & Subgroup Fusion
    Computes all 4 group prediction heads and the individual player action head,
    conforming strictly to trainer.py indexing contracts.
    """
    def __init__(self, d_model=256, num_classes=8, num_person_classes=10):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes

        # 4 Group Activity Heads
        self.classifier_hr = nn.Linear(d_model, num_classes)
        self.classifier_hoi = nn.Linear(d_model, num_classes)
        self.classifier_group = nn.Linear(d_model, num_classes)
        self.classifier_gi = nn.Linear(d_model, num_classes)

        # Composite Fusion: combines z'_HR + z'_HOI + z_K (Kinematic Subgroup feature)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        # Person Action Classifier
        self.person_classifier = nn.Linear(d_model, num_person_classes)

    def forward(self, z_prime_hr, z_prime_hoi, z_k, node_hr, node_hoi):
        """
        Args:
            z_prime_hr:  (B, D)
            z_prime_hoi: (B, D)
            z_k:         (B, D) — Kinematic Subgroups (Left vs Right court)
            node_hr:     (B, N, D)
            node_hoi:    (B, N, D)
        """
        B, N, D = node_hr.shape

        # 1. Composite Final Group Fusion
        z_composite = self.fusion_mlp(torch.cat([z_prime_hr, z_prime_hoi, z_k], dim=-1))  # (B, D)

        # 2. Normalize representations
        norm_hr = F.normalize(z_prime_hr, dim=-1)
        norm_hoi = F.normalize(z_prime_hoi, dim=-1)
        norm_group = F.normalize(z_composite, dim=-1)
        norm_gi = F.normalize(z_prime_hr + z_prime_hoi, dim=-1)

        # 3. Four Group Logits (Aligned to trainer.py indexing contract)
        logit_relation = self.classifier_hr(norm_hr)       # Index 0: HR prediction (prec1c)
        logit_inter = self.classifier_hoi(norm_hoi)        # Index 1: HOI prediction (prec1i)
        logit_group = self.classifier_group(norm_group)    # Index 2: Primary Top-1 output! (prec1)
        logit_gi = self.classifier_gi(norm_gi)             # Index 3: Joint Group-Interaction (prec1gi)

        group_logits = [logit_relation, logit_inter, logit_group, logit_gi]

        # 4. Individual Player Action Logits: (B * N, num_person_classes)
        person_nodes = (node_hr + node_hoi) / 2.0
        logit_person = self.person_classifier(person_nodes.view(B * N, D))

        return group_logits, logit_person, norm_group, norm_hr, norm_hoi, norm_gi


def compute_symmetric_kl_loss(logit_hr, logit_hoi):
    """
    Numerically stable Symmetric KL Divergence:
    D_KL(P_hr || P_hoi) + D_KL(P_hoi || P_hr)
    """
    p_hr = F.softmax(logit_hr, dim=-1)
    p_hoi = F.softmax(logit_hoi, dim=-1)
    log_p_hr = F.log_softmax(logit_hr, dim=-1)
    log_p_hoi = F.log_softmax(logit_hoi, dim=-1)

    kl_hr_hoi = F.kl_div(log_p_hoi, p_hr, reduction='batchmean')
    kl_hoi_hr = F.kl_div(log_p_hr, p_hoi, reduction='batchmean')
    return kl_hr_hoi + kl_hoi_hr
