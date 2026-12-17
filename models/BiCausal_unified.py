"""
BiCausal_unified.py
===================
Unified Relationship Map Architecture (v2) for Group Activity Recognition.
Replaces independent, redundant Human Relations (HR) and Human-Object Interactions (HOI)
transformer branches with a shared Person-Object Relationship Engine.

Key Architectural Innovations & Upgrades:
1. Skeleton Joint GCN + 2D Learned Fourier Coordinates + 1D Time Positional Encoding.
2. Unified Person-Object Relationship Engine (Multi-head attention across 13 entities).
3. Diagonal Self-Edge Suppression (i = j -> -inf) & Independent Teammate Normalization.
4. Geometry-Aware Continuous 2D Distance & Sigmoid HOI Compatibility (resolves 1-ball degeneracy).
5. Multi-Scale Depthwise-Separable 1D Temporal Conv + Attention Pooling over Actors.
6. Asymmetric Left/Right Court Kinematic Subgroup Encoding (preserves L vs R court identity).
7. Information-Theoretic Bidirectional Cross-Gating & Symmetric KL Regularization.
8. Full Device Agnosticism (CPU & CUDA compatible, zero hardcoded .cuda() calls).
9. Strict trainer.py Contract Compatibility (4 group heads, person action head, prototype clustering).
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.misc import GraphConvolution, get_joint_graph
from models.position_encoding import (
    PositionEmbeddingAbsoluteLearned_1D,
    LearnedFourierFeatureTransform,
)
from models.unified_modules import (
    UnifiedRelationshipMap,
    GeometryAwareHOIExtractor,
    LightweightTemporalModule,
    BidirectionalCrossGating,
    PredictionHeadsAndFusion,
    compute_symmetric_kl_loss,
)


class BiCausalUnified(nn.Module):
    """
    End-to-End Unified Bi-Causal Model for Group Activity Recognition.
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.hidden_dim = getattr(args, 'hidden_dim', 512)
        self.trans_layers = getattr(args, 'trans_layers', 2)
        self.n_heads = getattr(args, 'n_heads', 8)
        self.num_classes = getattr(args, 'num_classes', 8)
        self.num_person_classes = getattr(args, 'num_person_action_classes', 10)
        self.nmb_prototypes = getattr(args, 'nmb_prototypes', 500)
        self.group_person_frame_idx = getattr(args, 'group_person_frame_idx', 5)
        self.image_h = getattr(args, 'image_h', 720)
        self.image_w = getattr(args, 'image_w', 1280)
        self.dropout_rate = getattr(args, 'projection_dropout', 0.2)
        self.J = getattr(args, 'J', 17)
        self.emb_dim = getattr(args, 'joint_initial_feat_dim', 8)
        self.num_gcn_layers = getattr(args, 'num_gcn_layers', 3)
        self.max_times_embed = getattr(args, 'max_times_embed', 100)

        # ------------------------------------------------------------------
        # 1. Skeleton Joint GCN + Fourier Spatial + Time Encoders
        # ------------------------------------------------------------------
        self.joint_class_embed_layer = nn.Embedding(self.J, self.emb_dim)
        gcn_layers = [
            GraphConvolution(
                in_features=self.emb_dim,
                out_features=self.emb_dim,
                dropout=0,
                act=F.relu,
                use_bias=True,
            )
            for _ in range(self.num_gcn_layers)
        ]
        self.joint_class_gcn_layers = nn.Sequential(*gcn_layers)

        joint_graph_path = getattr(args, 'joint_graph_path', 'models/joint_graph.txt')
        if not os.path.exists(joint_graph_path):
            joint_graph_path = os.path.join(os.path.dirname(__file__), 'joint_graph.txt')
        self.register_buffer('adj', get_joint_graph(num_nodes=self.J, joint_graph_path=joint_graph_path))

        self.time_embed_layer = PositionEmbeddingAbsoluteLearned_1D(self.max_times_embed, self.emb_dim)
        self.coords_embed_layer = LearnedFourierFeatureTransform(2, self.emb_dim // 2)

        # Per-joint features: non-coord pose/motion (8) + time (emb_dim) + fourier coords (emb_dim) + GCN joint class (emb_dim)
        per_joint_dim = 8 + self.emb_dim * 3
        self.person_in_dim = self.J * per_joint_dim
        self.person_encoder = nn.Sequential(
            nn.Linear(self.person_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )

        # Ball trajectory input: normalized features (4) + time (emb_dim) + fourier coords (emb_dim)
        self.ball_in_dim = 4 + self.emb_dim * 2
        self.ball_encoder = nn.Sequential(
            nn.Linear(self.ball_in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )

        # Asymmetric Kinematic Subgroup Projection (concatenates [Left Team, Right Team])
        self.subgroup_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )

        # ------------------------------------------------------------------
        # 2. Multi-Stage Progressive Unified Layers
        # ------------------------------------------------------------------
        self.rel_maps = nn.ModuleList([
            UnifiedRelationshipMap(d_model=self.hidden_dim, n_heads=self.n_heads, dropout=self.dropout_rate)
            for _ in range(self.trans_layers)
        ])

        self.hoi_extractors = nn.ModuleList([
            GeometryAwareHOIExtractor(d_model=self.hidden_dim, dropout=self.dropout_rate)
            for _ in range(self.trans_layers)
        ])

        self.temporal_hrs = nn.ModuleList([
            LightweightTemporalModule(d_model=self.hidden_dim, kernel_size=3, dropout=self.dropout_rate)
            for _ in range(self.trans_layers)
        ])

        self.temporal_hois = nn.ModuleList([
            LightweightTemporalModule(d_model=self.hidden_dim, kernel_size=3, dropout=self.dropout_rate)
            for _ in range(self.trans_layers)
        ])

        self.cross_gatings = nn.ModuleList([
            BidirectionalCrossGating(d_model=self.hidden_dim)
            for _ in range(self.trans_layers)
        ])

        self.prediction_heads = nn.ModuleList([
            PredictionHeadsAndFusion(
                d_model=self.hidden_dim,
                num_classes=self.num_classes,
                num_person_classes=self.num_person_classes,
            )
            for _ in range(self.trans_layers)
        ])

        # ------------------------------------------------------------------
        # 3. Contrastive Prototype Clustering Head
        # ------------------------------------------------------------------
        self.prototypes = nn.Linear(self.hidden_dim, self.nmb_prototypes, bias=False)

    def forward(self, joint_feats, ball_feats_thisbatch):
        """
        Args:
            joint_feats:          (B, N, J, T, 11)
            ball_feats_thisbatch: (B, T, 6)
        Returns:
            pred_logits:          List of length trans_layers, each [relation, inter, group, gi]
            pred_logits_person:   List of length trans_layers, each (B * N, num_person_classes)
            scores:               List of 4 prototype tensors: [scores_r, scores_i, scores_g, scores_gi]
            norm_group:           (B, D) Normalized group feature tensor (Pdata)
        """
        device = joint_feats.device
        B, N, J, T, _ = joint_feats.shape
        D = self.hidden_dim

        # ------------------------------------------------------------------
        # 1. Coordinate Extraction & Continuous Normalization (Device Agnostic)
        # ------------------------------------------------------------------
        raw_joint_coords = joint_feats[:, :, :, :, -2:].float()  # (B, N, J, T, 2)
        joint_coords_norm = torch.stack([
            raw_joint_coords[:, :, :, :, 0] / float(self.image_w),
            raw_joint_coords[:, :, :, :, 1] / float(self.image_h),
        ], dim=-1)  # (B, N, J, T, 2) in [0, 1]

        # Hip center coordinates (joints 11 and 12) for geometry-aware HOI and L/R court sorting
        person_hip_coords = (raw_joint_coords[:, :, 11, :, :] + raw_joint_coords[:, :, 12, :, :]) / 2.0  # (B, N, T, 2)
        person_coords_norm = torch.stack([
            person_hip_coords[:, :, :, 0] / float(self.image_w),
            person_hip_coords[:, :, :, 1] / float(self.image_h),
        ], dim=-1).permute(0, 2, 1, 3).contiguous()  # (B, T, N, 2)

        ball_coords = ball_feats_thisbatch[:, :, -2:].float()  # (B, T, 2)
        ball_coords_norm_2d = torch.stack([
            ball_coords[:, :, 0] / float(self.image_w),
            ball_coords[:, :, 1] / float(self.image_h),
        ], dim=-1)  # (B, T, 2)
        ball_coords_norm = ball_coords_norm_2d.unsqueeze(2).contiguous()  # (B, T, 1, 2)

        # ------------------------------------------------------------------
        # 2. Fourier Spatial + 1D Time + Skeleton Joint GCN Encoding
        # ------------------------------------------------------------------
        # 2a. Learned 2D Fourier features directly on normalized [0, 1] coordinates
        joint_xy_in = joint_coords_norm.permute(0, 4, 1, 2, 3).reshape(B, 2, N * J, T)
        joint_coords_emb = self.coords_embed_layer(joint_xy_in).view(B, self.emb_dim, N, J, T).permute(0, 2, 3, 4, 1)

        ball_xy_in = ball_coords_norm_2d.permute(0, 2, 1).unsqueeze(2)  # (B, 2, 1, T)
        ball_coords_emb = self.coords_embed_layer(ball_xy_in).squeeze(2).permute(0, 2, 1)  # (B, T, emb_dim)

        # 2b. 1D Time positional encoding
        time_ids = torch.arange(1, T + 1, device=device).view(1, 1, 1, T).expand(B, N, J, T)
        time_seq = self.time_embed_layer(time_ids)  # (B, N, J, T, emb_dim)
        ball_time_seq = time_seq[:, 0, 0, :, :]     # (B, T, emb_dim)

        # 2c. Joint Skeleton Graph Convolution across J=17 body joints
        joint_class_ids = joint_feats[:, :, :, :, -3].long().clamp(0, self.J - 1)
        joint_classes_emb = self.joint_class_embed_layer(joint_class_ids)  # (B, N, J, T, emb_dim)
        gcn_in = joint_classes_emb.transpose(2, 3).contiguous().view(B * N * T, J, self.emb_dim)
        adj_batch = self.adj.unsqueeze(0).expand(B * N * T, -1, -1)
        joint_classes_encode = self.joint_class_gcn_layers((gcn_in, adj_batch))[0]
        joint_classes_encode = joint_classes_encode.view(B, N, T, J, self.emb_dim).transpose(2, 3)

        # 2d. Composite person & ball representations (excluding raw unscaled pixel coords)
        pose_motion_feats = joint_feats[:, :, :, :, :-3].float()  # (B, N, J, T, 8)
        composite_joints = torch.cat(
            [pose_motion_feats, time_seq, joint_coords_emb, joint_classes_encode],
            dim=-1,
        )  # (B, N, J, T, 8 + 3 * emb_dim)

        person_flat = composite_joints.permute(0, 1, 3, 2, 4).contiguous().view(B, N, T, -1)
        person_feats = self.person_encoder(person_flat)  # (B, N, T, D)

        ball_motion_feats = ball_feats_thisbatch[:, :, :-2].float()  # (B, T, 4)
        composite_ball = torch.cat([ball_motion_feats, ball_time_seq, ball_coords_emb], dim=-1)
        ball_feats = self.ball_encoder(composite_ball).unsqueeze(1)  # (B, 1, T, D)

        # ------------------------------------------------------------------
        # 3. Asymmetric Kinematic Subgroup Tracking (Left vs. Right Court)
        # ------------------------------------------------------------------
        ref_frame = min(self.group_person_frame_idx, T - 1)
        hip_x = person_hip_coords[:, :, ref_frame, 0]  # (B, N)
        sorted_indices = torch.argsort(hip_x, dim=-1)  # (B, N)

        half_n = N // 2
        left_team_idx = sorted_indices[:, :half_n].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T, D)
        right_team_idx = sorted_indices[:, half_n:].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, T, D)

        left_feats = torch.gather(person_feats, dim=1, index=left_team_idx).mean(dim=(1, 2))   # (B, D)
        right_feats = torch.gather(person_feats, dim=1, index=right_team_idx).mean(dim=(1, 2)) # (B, D)

        # Concatenate [Left, Right] to preserve court-side asymmetry (l_spike vs r_spike, etc.)
        z_k = self.subgroup_proj(torch.cat([left_feats, right_feats], dim=-1))  # (B, D)

        # ------------------------------------------------------------------
        # 4. Multi-Stage Progressive Unified Layers
        # ------------------------------------------------------------------
        pred_logits = []
        pred_logits_person = []

        curr_person_feats = person_feats
        curr_ball_feats = ball_feats

        last_norm_hr = None
        last_norm_hoi = None
        last_norm_group = None
        last_norm_gi = None

        for l in range(self.trans_layers):
            # Module 1: Unified Relationship Map
            f_hr, hr_map, hoi_raw_sim, v_p, v_o = self.rel_maps[l](
                curr_person_feats, curr_ball_feats
            )

            # Module 2: Geometry-Aware HOI Extractor
            f_hoi, hoi_weights = self.hoi_extractors[l](
                curr_person_feats.permute(0, 2, 1, 3).contiguous(),
                curr_ball_feats.permute(0, 2, 1, 3).contiguous(),
                person_coords_norm,
                ball_coords_norm,
                hoi_raw_sim,
            )

            # Module 3: Multi-Scale Temporal Modeling + Attention Pooling
            z_hr, node_hr = self.temporal_hrs[l](f_hr)
            z_hoi, node_hoi = self.temporal_hois[l](f_hoi)

            # Module 4a: Bidirectional Cross-Gating
            z_prime_hr, z_prime_hoi, g_hr, g_hoi = self.cross_gatings[l](z_hr, z_hoi)

            # Module 4b: Prediction Heads & Subgroup Fusion
            group_logits_l, person_logits_l, norm_group, norm_hr, norm_hoi, norm_gi = self.prediction_heads[l](
                z_prime_hr, z_prime_hoi, z_k, node_hr, node_hoi
            )

            pred_logits.append(group_logits_l)
            pred_logits_person.append(person_logits_l)

            last_norm_hr = norm_hr
            last_norm_hoi = norm_hoi
            last_norm_group = norm_group
            last_norm_gi = norm_gi

            # Residual update for person features into next layer
            delta_feats = (f_hr + f_hoi).permute(0, 2, 1, 3).contiguous() / 2.0
            curr_person_feats = curr_person_feats + delta_feats

        # ------------------------------------------------------------------
        # 5. Contrastive Prototypes Clustering
        # ------------------------------------------------------------------
        scores_r = self.prototypes(last_norm_hr)
        scores_i = self.prototypes(last_norm_hoi)
        scores_g = self.prototypes(last_norm_group)
        scores_gi = self.prototypes(last_norm_gi)
        scores = [scores_r, scores_i, scores_g, scores_gi]

        return pred_logits, pred_logits_person, scores, last_norm_group


def bicausal_unified(args):
    """Factory function instantiating BiCausalUnified with given args."""
    return BiCausalUnified(args)


bicausal = bicausal_unified
