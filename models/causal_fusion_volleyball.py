"""
causal_fusion_volleyball.py  —  Mamba-backed Fusion Transformer
===============================================================
All five ``TransformerEncoderLayer`` instances inside ``Fusion_Block``
have been replaced with ``MambaEncoderLayer`` from models/mamba_modules.py.

The structural logic (Joint→Person→Relation/Interaction→Group cascade),
output shapes, and the ``Fusion_trans`` wrapper API are all unchanged.

Config key changes (mamba_modules.py is fully backward compatible with new
keys defined in volleyball_config.yml):
    innerTx_nhead           → (dropped; Mamba has no heads)
    innerTx_dim_feedforward → innerMamba_dim_feedforward
    innerTx_dropout         → innerMamba_dropout
    (same pattern for middle, outer, group)
"""

import torch
import copy
import torch.nn.functional as F
from torch.nn.modules.module import Module
from torch.nn.modules.container import ModuleList
from torch.nn.modules.normalization import LayerNorm

# ── Core change: import MambaEncoderLayer instead of TransformerEncoderLayer
from models.mamba_modules import MambaEncoderLayer
from utils.misc import build_mlp


# ---------------------------------------------------------------------------
# Helper to pull a Mamba config value from args, with sensible defaults.
# Falls back to the old Tx dim_feedforward keys if the new Mamba keys are
# absent (ensures backward compatibility with old checkpoints/configs).
# ---------------------------------------------------------------------------
def _mamba_layer(args, prefix: str, d_model: int) -> MambaEncoderLayer:
    """
    Build a MambaEncoderLayer from config args.

    Reads (in priority order):
        {prefix}Mamba_d_state, {prefix}Mamba_dim_feedforward,
        {prefix}Mamba_dropout  from args (new Mamba keys)
    Falls back to:
        mamba_d_state, mamba_dim_feedforward, {prefix}Tx_dropout (old keys)
    """
    d_state        = getattr(args, f'{prefix}Mamba_d_state',
                     getattr(args, 'mamba_d_state', 16))
    d_conv         = getattr(args, f'{prefix}Mamba_d_conv',
                     getattr(args, 'mamba_d_conv', 4))
    expand         = getattr(args, f'{prefix}Mamba_expand',
                     getattr(args, 'mamba_expand', 2))
    dim_ff         = getattr(args, f'{prefix}Mamba_dim_feedforward',
                     getattr(args, 'mamba_dim_feedforward',
                     getattr(args, f'{prefix}Tx_dim_feedforward', 1024)))
    dropout        = getattr(args, f'{prefix}Mamba_dropout',
                     getattr(args, f'{prefix}Tx_dropout', 0.1))
    activation     = getattr(args, 'mamba_activation', 'gelu')

    return MambaEncoderLayer(
        d_model=d_model,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        dim_feedforward=dim_ff,
        dropout=dropout,
        activation=activation,
        bidirectional=True,       # all fusion blocks use bidirectional Mamba
    )


# ===========================================================================
# Fusion_trans — unchanged public API
# ===========================================================================

class Fusion_trans(Module):
    def __init__(self, args, d_model, num_layers, final_norm=None,
                 return_intermediate=False):
        '''
        d_model           : representation dimension
        num_layers        : number of Fusion_trans blocks
        final_norm        : whether to apply LayerNorm to final outputs
        return_intermediate: whether to return output from every block
        '''
        super(Fusion_trans, self).__init__()

        encoder_block = Fusion_Block(args, d_model)
        self.layers = _get_clones(encoder_block, num_layers)
        self.num_layers = num_layers
        self.final_norm = final_norm
        self.return_intermediate = return_intermediate

        if self.final_norm:
            self.norm_output_fine        = LayerNorm(d_model)
            self.norm_output_middle      = LayerNorm(d_model)
            self.norm_output_middle_cls  = LayerNorm(d_model)
            self.norm_output_relation    = LayerNorm(d_model)
            self.norm_output_group       = LayerNorm(d_model)
            self.norm_output_inter       = LayerNorm(d_model)
            self.norm_output_cls_gi      = LayerNorm(d_model)

    def forward(self, CLS_token, ball, joints, person, relation, inter, group,
                left_group_people_idx, right_group_people_idx):
        '''
        CLS_token : (1, B, d)
        ball      : (1, B, d)
        joints    : (N*J, B, d)
        person    : (N, B, d)
        relation  : (N*(N-1), B, d)
        inter     : (N+O, B, d)
        group     : (2, B, d)
        '''
        output_CLS    = CLS_token
        output_ball   = ball
        output_joints = joints
        output_person = person
        output_rela   = relation
        output_group  = group
        output_inter  = inter
        intermediate  = []

        for mod in self.layers:
            (CLS_f, CLS_m, CLS_c, CLS_i,
             output_CLS, output_ball, output_joints, output_person,
             output_rela, output_inter, output_group, CLS_gi) = mod(
                output_CLS, output_ball, output_joints, output_person,
                output_rela, output_inter, output_group,
                left_group_people_idx, right_group_people_idx)

            if self.return_intermediate:
                intermediate.append(
                    [CLS_c, CLS_i, output_CLS, output_person, CLS_gi])

        if self.final_norm is not None:
            CLS_c         = self.norm_output_relation(CLS_c)
            CLS_i         = self.norm_output_inter(CLS_i)
            output_CLS    = self.norm_output_group(output_CLS)
            output_person = self.norm_output_middle(output_person)
            CLS_gi        = self.norm_output_cls_gi(CLS_gi)
            if self.return_intermediate:
                intermediate[-1] = [CLS_c, CLS_i, output_CLS, output_person, CLS_gi]

        if self.return_intermediate:
            return intermediate
        return CLS_c, CLS_i, output_CLS, output_person, CLS_gi


# ===========================================================================
# Fusion_Block — all TransformerEncoderLayer → MambaEncoderLayer
# ===========================================================================

class Fusion_Block(Module):
    def __init__(self, args, d_model):
        super(Fusion_Block, self).__init__()

        # ── Joint-level Mamba (was: joints_trans_block)
        self.joints_trans_block = _mamba_layer(args, 'inner', d_model)

        self.joints2person = Joint2Person(args, args.N, args.J, d_model)

        # ── Person-level Mamba (was: person_trans_block)
        self.person_trans_block = _mamba_layer(args, 'middle', d_model)

        self.middle2rela   = Person2Relation(args, args.N, args.J, d_model)
        self.person2inter  = Person2Interaction(args, args.N, args.J, d_model)

        # ── Relation-level Mamba (was: outer_tblock)
        self.outer_tblock = _mamba_layer(args, 'outer', d_model)

        # ── Interaction-level Mamba (was: inter_trans_block)
        self.inter_trans_block = _mamba_layer(args, 'outer', d_model)

        self.rela2group  = Rela2Group(args.N // 2, d_model)

        # ── Group-level Mamba (was: group_trans_block)
        self.group_trans_block = _mamba_layer(args, 'group', d_model)

        self.inter2group = Inter2Group(args.N // 2, d_model)

    def forward(self, CLS_token, ball, joints, person, relation, inter, group,
                left_group_people_idx, right_group_people_idx):
        '''
        CLS_token : (1, B, d)
        joints    : (N*J, B, d)
        person    : (N, B, d)
        relation  : (N*(N-1), B, d)
        inter     : (N+O, B, d)
        group     : (2, B, d)
        '''
        # ── Joint → Person cascade
        output_joints = self.joints_trans_block(
            torch.cat([CLS_token, ball, joints], dim=0))
        CLS_f         = output_joints[0, :, :].unsqueeze(0)
        ball_f        = output_joints[1, :, :].unsqueeze(0)
        output_joints = output_joints[2:, :, :]

        person_update = person + self.joints2person(
            output_joints.transpose(0, 1)).transpose(0, 1)
        output_person = self.person_trans_block(
            torch.cat([CLS_f, ball_f, person_update], dim=0))
        CLS_m         = output_person[0, :, :].unsqueeze(0)
        ball_m        = output_person[1, :, :].unsqueeze(0)
        output_person = output_person[2:, :, :]

        # ── Interaction branch
        inter_update  = inter + self.person2inter(output_person, ball_m)
        output_inter  = self.inter_trans_block(
            torch.cat([CLS_m, ball_m, inter_update], dim=0))
        CLS_i         = output_inter[0, :, :].unsqueeze(0)
        ball_i        = output_inter[1, :, :].unsqueeze(0)
        output_inter  = output_inter[2:, :, :]
        inter_no_ball = output_inter

        # ── Relation branch
        rela_update   = relation + self.middle2rela(
            output_person.transpose(0, 1)).transpose(0, 1)
        output_rela   = self.outer_tblock(
            torch.cat([CLS_m, ball_m, rela_update], dim=0))
        CLS_c         = output_rela[0, :, :].unsqueeze(0)
        ball_c        = output_rela[1, :, :].unsqueeze(0)
        output_rela   = output_rela[2:, :, :]

        # ── Group aggregation (from relation + interaction)
        group_rela  = self.rela2group(
            output_rela.transpose(0, 1),
            left_group_people_idx, right_group_people_idx).transpose(0, 1)
        group_inter = self.inter2group(
            inter_no_ball.transpose(0, 1),
            left_group_people_idx, right_group_people_idx).transpose(0, 1)
        group_update = group + group_rela + group_inter

        output_group = self.group_trans_block(
            torch.cat([CLS_c, CLS_i, ball_c, ball_i, group_update], dim=0))
        CLS_g    = output_group[0, :, :].unsqueeze(0)
        ball_g   = output_group[2, :, :].unsqueeze(0)
        CLS_gi   = output_group[1, :, :].unsqueeze(0)
        ball_gi  = output_group[3, :, :].unsqueeze(0)   # noqa: F841
        output_group = output_group[4:, :, :]

        return (CLS_f, CLS_m, CLS_c, CLS_i, CLS_g, ball_g,
                output_joints, output_person, output_rela,
                output_inter, output_group, CLS_gi)


# ===========================================================================
# Aggregation modules (unchanged — no transformers inside)
# ===========================================================================

class Joint2Person(Module):
    def __init__(self, args, N, J, d_model):
        super(Joint2Person, self).__init__()
        self.N, self.J, self.d = N, J, d_model
        self.person_projection_layer = build_mlp(
            input_dim=J * d_model, hidden_dims=[d_model], output_dim=d_model)

    def forward(self, joint_feats):
        # joint_feats: (B, N*J, d)
        B = joint_feats.size(0)
        N, J, d = self.N, self.J, self.d
        return self.person_projection_layer(
            joint_feats.view(-1, N, J, d).flatten(2, 3))  # (B, N, d)


class Inter2Group(Module):
    def __init__(self, num_person_per_group, d_model):
        super(Inter2Group, self).__init__()
        self.num_person_per_group = num_person_per_group
        self.person_to_group_projection = build_mlp(
            input_dim=num_person_per_group * d_model,
            hidden_dims=[d_model], output_dim=d_model)

    def forward(self, inter_feats, left_group_people_idx, right_group_people_idx):
        # inter_feats: (B, N+1, d) — first N (2*num_person_per_group) are person interaction tokens
        B, _, d = inter_feats.shape
        N = self.num_person_per_group * 2
        person_inter = inter_feats[:, :N, :]
        left_idx = left_group_people_idx.unsqueeze(-1).expand(-1, -1, d)
        right_idx = right_group_people_idx.unsqueeze(-1).expand(-1, -1, d)
        left_repre = torch.gather(person_inter, dim=1, index=left_idx)
        right_repre = torch.gather(person_inter, dim=1, index=right_idx)
        left_feats = self.person_to_group_projection(left_repre.flatten(1, 2))
        right_feats = self.person_to_group_projection(right_repre.flatten(1, 2))
        return torch.stack([left_feats, right_feats], dim=1)  # (B, 2, d)


class Person2Interaction(Module):
    def __init__(self, args, N, J, d_model):
        super(Person2Interaction, self).__init__()
        self.N, self.J, self.d = N, J, d_model
        self.interaction_projection_layer = build_mlp(
            input_dim=d_model, hidden_dims=[d_model], output_dim=d_model)

    def forward(self, person_feats, ball_feats):
        feats = torch.cat([person_feats, ball_feats], dim=0)
        return self.interaction_projection_layer(feats)


class Person2Relation(Module):
    def __init__(self, args, N, J, d_model):
        super(Person2Relation, self).__init__()
        self.N, self.J, self.d = N, J, d_model
        self.interaction_indexes = [N * i + j for i in range(N) for j in range(N)
                                    if N * i + j != N * i + i]
        self.interaction_projection_layer = build_mlp(
            input_dim=d_model * 2, hidden_dims=[d_model], output_dim=d_model)

    def forward(self, person_feats):
        B = person_feats.size(0)
        N, d = self.N, self.d
        tem1 = person_feats.repeat(1, N, 1).reshape(B, N, N, d).transpose(1, 2).flatten(1, 2)
        tem2 = person_feats.repeat(1, N, 1)
        tem3 = torch.cat([tem1, tem2], dim=-1)
        interactions = tem3[:, self.interaction_indexes, :]
        return self.interaction_projection_layer(interactions)


class Rela2Group(Module):
    def __init__(self, num_person_per_group, d_model):
        super(Rela2Group, self).__init__()
        self.num_person_per_group = num_person_per_group
        self.person_to_group_projection = build_mlp(
            input_dim=num_person_per_group * d_model,
            hidden_dims=[d_model], output_dim=d_model)

    def forward(self, rela_feats, left_group_people_idx, right_group_people_idx):
        # rela_feats: (B, N*(N-1), d) e.g. (B, 132, d)
        B, _, d = rela_feats.shape
        N = self.num_person_per_group * 2
        # Average each person's relation representations across their (N-1) pairwise interactions
        rela_per_person = rela_feats.view(B, N, N - 1, d).mean(dim=2)  # (B, N, d)
        left_idx = left_group_people_idx.unsqueeze(-1).expand(-1, -1, d)
        right_idx = right_group_people_idx.unsqueeze(-1).expand(-1, -1, d)
        left_repre = torch.gather(rela_per_person, dim=1, index=left_idx)
        right_repre = torch.gather(rela_per_person, dim=1, index=right_idx)
        left_feats = self.person_to_group_projection(left_repre.flatten(1, 2))
        right_feats = self.person_to_group_projection(right_repre.flatten(1, 2))
        return torch.stack([left_feats, right_feats], dim=1)  # (B, 2, d)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _get_clones(module, N):
    return ModuleList([copy.deepcopy(module) for _ in range(N)])
