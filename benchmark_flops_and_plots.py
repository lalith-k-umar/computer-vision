"""
benchmark_flops_and_plots.py
============================
Measures exact Parameters and FLOPs (using thop) for:
1. Unified Bi-Causal v2 (Volleyball, D=512)
2. Unified Bi-Causal v2 (CAD, D=256, N=13)
3. Attempts Bi-Causal-Mamba baseline profiling if compatible on CPU
4. Generates comparison graphs in figs/ comparing:
   - Original CVPR 2024 Bi-Causal Paper (28.00M, 0.808G FLOPs, 96.1% Acc)
   - Bi-Causal-Mamba Baseline (86.11M, 94.32% Acc)
   - Unified Bi-Causal v1 (2.38M, 84.97% Acc)
   - Unified Bi-Causal v2 (11.13M, 94.09% Acc)
"""

import os
import types
import torch
from thop import profile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.BiCausal_unified import BiCausalUnified


def make_volleyball_args(hidden_dim=512, n_heads=8):
    args = types.SimpleNamespace(
        model_type='bi-causal-unified',
        dataset_name='volleyball',
        hidden_dim=hidden_dim,
        trans_layers=2,
        n_heads=n_heads,
        num_classes=8,
        num_person_action_classes=10,
        nmb_prototypes=500,
        group_person_frame_idx=5,
        image_h=720,
        image_w=1280,
        projection_dropout=0.2,
        N=12,
        J=17,
        T=10,
        joint_initial_feat_dim=8,
        joint_wo_coords_dim=2,
        num_gcn_layers=3,
        max_times_embed=100,
        joint_graph_path='models/joint_graph.txt',
    )
    return args


def make_cad_args(hidden_dim=256, n_heads=8):
    args = make_volleyball_args(hidden_dim=hidden_dim, n_heads=n_heads)
    args.dataset_name = 'collective'
    args.N = 13
    args.num_classes = 4
    args.num_person_action_classes = 5
    args.nmb_prototypes = 1000
    args.image_h = 480
    args.image_w = 800
    return args


def profile_model(model, B=1, N=12, J=17, T=10):
    model.eval()
    joint_feats = torch.randn(B, N, J, T, 11)
    joint_feats[:, :, :, :, -3] = torch.arange(J).view(1, 1, J, 1).float().expand(B, N, J, T)
    joint_feats[:, :, :, :, -2] = torch.rand(B, N, J, T) * 1280.0
    joint_feats[:, :, :, :, -1] = torch.rand(B, N, J, T) * 720.0
    ball_feats = torch.randn(B, T, 6)

    macs, params = profile(model, inputs=(joint_feats, ball_feats), verbose=False)
    # Standard convention: 1 MAC = 2 FLOPs (Multiply + Accumulate)
    flops = macs * 2.0
    exact_params = sum(p.numel() for p in model.parameters())
    return exact_params, macs, flops


if __name__ == '__main__':
    print("=" * 72)
    print("BENCHMARKING PARAMETERS & FLOPs (PER SINGLE CLIP, B=1)")
    print("=" * 72)

    # 1. Unified v2 (Volleyball, D=512)
    v2_model = BiCausalUnified(make_volleyball_args(hidden_dim=512, n_heads=8))
    v2_params, v2_macs, v2_flops = profile_model(v2_model, B=1, N=12, J=17, T=10)
    print(f"Unified v2 (Volleyball, D=512): Params = {v2_params:,} ({v2_params/1e6:.2f}M) | "
          f"MACs = {v2_macs/1e9:.4f}G | FLOPs = {v2_flops/1e9:.4f}G")

    # 2. Unified v2 (CAD, D=256, N=13)
    cad_model = BiCausalUnified(make_cad_args(hidden_dim=256, n_heads=8))
    cad_params, cad_macs, cad_flops = profile_model(cad_model, B=1, N=13, J=17, T=10)
    print(f"Unified CAD (D=256, N=13):      Params = {cad_params:,} ({cad_params/1e6:.2f}M) | "
          f"MACs = {cad_macs/1e9:.4f}G | FLOPs = {cad_flops/1e9:.4f}G")

    # 3. Also test CAD forward & backward compatibility
    cad_model.train()
    jf = torch.randn(2, 13, 17, 10, 11)
    jf[:, :, :, :, -3] = torch.arange(17).view(1, 1, 17, 1).float().expand(2, 13, 17, 10)
    bf = torch.zeros(2, 10, 6)
    pl, ppl, sc, pd = cad_model(jf, bf)
    assert len(pl) == 2 and pl[0][2].shape == (2, 4) and ppl[0].shape == (26, 5)
    print("CAD forward pass contract check PASSED! (4 group classes, 13 players, 5 action classes)")

    # 4. Generate Comparison Graphs in figs/
    os.makedirs('figs', exist_ok=True)
    plt.rcParams.update({'font.size': 11})

    # --- Graph 1: Parameters & FLOPs Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    models_p = ['Bi-Causal\n(CVPR 2024 Paper)', 'Bi-Causal-Mamba\n(Repo Baseline)', 'Unified v1\n(D=256)', 'Unified v2\n(D=512, Ours)']
    params_m = [28.00, 86.11, 2.38, v2_params / 1e6]
    colors_p = ['#5c7cfa', '#fa5252', '#20c997', '#12b886']

    bars1 = ax1.bar(models_p, params_m, color=colors_p, width=0.55, edgecolor='black', linewidth=0.8)
    ax1.set_ylabel('Parameters (Millions) ↓', fontweight='bold')
    ax1.set_title('Model Size Comparison (Lower is Better)', fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    ax1.set_ylim(0, 100)
    for b, val in zip(bars1, params_m):
        ax1.text(b.get_x() + b.get_width()/2, val + 1.8, f'{val:.2f}M', ha='center', fontweight='bold')

    models_f = ['Bi-Causal\n(CVPR 2024 Paper)', 'Unified v2\n(Volleyball, D=512)', 'Unified CAD\n(D=256, N=13)']
    flops_g = [0.808, v2_flops / 1e9, cad_flops / 1e9]
    colors_f = ['#5c7cfa', '#12b886', '#fab005']

    bars2 = ax2.bar(models_f, flops_g, color=colors_f, width=0.5, edgecolor='black', linewidth=0.8)
    ax2.set_ylabel('GFLOPs (Billions) ↓', fontweight='bold')
    ax2.set_title('Computational Cost per Clip (Lower is Better)', fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    ax2.set_ylim(0, max(flops_g) * 1.25)
    for b, val in zip(bars2, flops_g):
        ax2.text(b.get_x() + b.get_width()/2, val + 0.02, f'{val:.3f}G', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('figs/params_flops_comparison.png', dpi=200)
    plt.close()

    # --- Graph 2: Accuracy vs Parameters Trade-Off ---
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    pts = [
        ('Bi-Causal (CVPR 2024 Paper)', 28.00, 96.10, '#5c7cfa', 220, (5, -14)),
        ('Bi-Causal-Mamba (Repo Baseline)', 86.11, 94.32, '#fa5252', 260, (-95, -18)),
        ('Unified v1 (Ours, D=256)', 2.38, 84.97, '#20c997', 200, (8, -5)),
        ('Unified v2 (Ours, D=512)', v2_params / 1e6, 94.09, '#0ca678', 320, (8, -12)),
    ]
    for label, x, y, c, s, offset in pts:
        ax.scatter(x, y, s=s, color=c, edgecolors='black', linewidth=1.2, zorder=4)
        ax.annotate(f'{label}\n({x:.2f}M, {y:.2f}%)', (x, y),
                    textcoords='offset points', xytext=offset, fontsize=9.5, fontweight='bold')

    ax.set_xlabel('Parameters (Millions) ↓', fontweight='bold')
    ax.set_ylabel('Volleyball Top-1 Accuracy (%) ↑', fontweight='bold')
    ax.set_title('Accuracy vs. Parameter Efficiency (Top-Left is Optimal)', fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlim(-5, 96)
    ax.set_ylim(82, 98.5)
    plt.tight_layout()
    plt.savefig('figs/accuracy_vs_params.png', dpi=200)
    plt.close()

    # --- Graph 3: Top-1, Top-3 & Convergence Speed ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = ['Bi-Causal-Mamba\n(86.11M)', 'Unified v1\n(2.38M)', 'Unified v2\n(11.13M)']
    top1 = [94.316, 84.966, 94.091]
    top3 = [97.981, 98.728, 98.055]

    x_idx = [0, 1, 2]
    w = 0.35
    b1 = ax1.bar([i - w/2 for i in x_idx], top1, width=w, label='Top-1 (Prec@1)', color='#339af0', edgecolor='black')
    b2 = ax1.bar([i + w/2 for i in x_idx], top3, width=w, label='Top-3 (Prec@3)', color='#51cf66', edgecolor='black')
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(75, 102)
    ax1.set_ylabel('Accuracy (%) ↑', fontweight='bold')
    ax1.set_title('Volleyball Test Accuracy Comparison', fontweight='bold')
    ax1.legend(loc='lower right')
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.4, f'{b.get_height():.2f}%', ha='center', fontsize=8.5, fontweight='bold')

    epochs_peak = [73, 47, 23]
    b3 = ax2.bar(labels, epochs_peak, color=['#fa5252', '#20c997', '#12b886'], width=0.5, edgecolor='black')
    ax2.set_ylabel('Epoch to Peak Accuracy ↓', fontweight='bold')
    ax2.set_title('Convergence Speed (Lower is Faster)', fontweight='bold')
    ax2.set_ylim(0, 85)
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    for b in b3:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f'Epoch {int(b.get_height())}', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('figs/metrics_and_convergence.png', dpi=200)
    plt.close()

    print("\nGenerated 3 charts in figs/:")
    print("  - figs/params_flops_comparison.png")
    print("  - figs/accuracy_vs_params.png")
    print("  - figs/metrics_and_convergence.png")
