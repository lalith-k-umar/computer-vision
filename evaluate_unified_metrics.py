"""
evaluate_unified_metrics.py
===========================
Reads your actual training log file and live model config (.yml) to:
1. Measure exact Parameters (module-by-module breakdown), MACs, FLOPs, Model Size (MB), and Latency.
2. Parse epoch-level training and test metrics directly from the log file.
3. Generate real data-driven plots in figs/ from the parsed log & live profiler.

Usage:
  python evaluate_unified_metrics.py --cfg configs/volleyball_unified.yml --log logs/Bi-Causal-Unified-v2-train.log
  python evaluate_unified_metrics.py --cfg configs/volleyball_unified.yml --log logs/Bi-Causal-Unified-v2-train.log --baseline_log Bi-Causal-Mamba-2026-10-24T22-34-17Z-train.log
"""

import os
import re
import time
import argparse
import types
import yaml
import torch
from thop import profile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models import create_model


def load_args_from_yaml(cfg_path):
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    args = types.SimpleNamespace(**cfg)
    return args


def parse_training_log(log_path):
    """Parse epoch-level training and test metrics from a training log."""
    train_epoch_metrics = {}
    epochs = []
    prec1_list, prec3_list = [], []
    prec1i_list, prec1c_list, prec1gi_list = [], [], []
    test_loss_list = []

    re_train_batch = re.compile(
        r'Train \[e(\d+)\]\[(\d+)/(\d+)\].*?'
        r'Loss [\d.]+\(([\d.]+)\).*?'
        r'Top1 [\d.]+\(([\d.]+)\).*?'
        r'Top3 [\d.]+\(([\d.]+)\)')
    # Track last Test batch average Loss per epoch
    last_batch_loss = None
    re_test_batch = re.compile(r'Test \[e(\d+)\]\[(\d+)/(\d+)\].*?Loss [\d.]+\(([\d.]+)\)')
    re_prec1 = re.compile(r'Test Prec@1:\s*([\d.]+)\s*%\s*/\s*Prec@3:\s*([\d.]+)\s*%\s*@epoch-(\d+)')
    re_branches = re.compile(r'== prec1i:\s*([\d.]+)\s*%\s*/\s*prec1c:\s*([\d.]+)\s*%\s*/\s*prec1gi:\s*([\d.]+)\s*%')
    re_params = re.compile(r'number of params:\s*(\d+)')

    logged_params = None
    current_branch_vals = (None, None, None)

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            m_p = re_params.search(line)
            if m_p:
                logged_params = int(m_p.group(1))

            m_train = re_train_batch.search(line)
            if m_train:
                epoch = int(m_train.group(1))
                train_epoch_metrics[epoch] = {
                    'loss': float(m_train.group(4)),
                    'prec1': float(m_train.group(5)),
                    'prec3': float(m_train.group(6)),
                }

            m_tb = re_test_batch.search(line)
            if m_tb:
                last_batch_loss = float(m_tb.group(4))

            m_p1 = re_prec1.search(line)
            if m_p1 and 'Best Test' not in line:
                p1, p3, ep = float(m_p1.group(1)), float(m_p1.group(2)), int(m_p1.group(3))
                epochs.append(ep)
                prec1_list.append(p1)
                prec3_list.append(p3)
                test_loss_list.append(last_batch_loss if last_batch_loss is not None else 0.0)

            m_br = re_branches.search(line)
            if m_br:
                prec1i_list.append(float(m_br.group(1)))
                prec1c_list.append(float(m_br.group(2)))
                prec1gi_list.append(float(m_br.group(3)))

    return {
        'logged_params': logged_params,
        'train_epochs': sorted(train_epoch_metrics),
        'train_loss': [train_epoch_metrics[epoch]['loss'] for epoch in sorted(train_epoch_metrics)],
        'train_prec1': [train_epoch_metrics[epoch]['prec1'] for epoch in sorted(train_epoch_metrics)],
        'train_prec3': [train_epoch_metrics[epoch]['prec3'] for epoch in sorted(train_epoch_metrics)],
        'epochs': epochs,
        'prec1': prec1_list,
        'prec3': prec3_list,
        'prec1i': prec1i_list,
        'prec1c': prec1c_list,
        'prec1gi': prec1gi_list,
        'test_loss': test_loss_list,
    }


def profile_model_live(model, args):
    """Measures exact parameters (by module), MACs, FLOPs, and latency on a single clip."""
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    N = getattr(args, 'N', 12)
    J = getattr(args, 'J', 17)
    T = getattr(args, 'T', 10)
    H = getattr(args, 'image_h', 720)
    W = getattr(args, 'image_w', 1280)

    joint_feats = torch.randn(1, N, J, T, 11, device=device)
    joint_feats[:, :, :, :, -3] = torch.arange(J, device=device).view(1, 1, J, 1).float().expand(1, N, J, T)
    joint_feats[:, :, :, :, -2] = torch.rand(1, N, J, T, device=device) * W
    joint_feats[:, :, :, :, -1] = torch.rand(1, N, J, T, device=device) * H
    ball_feats = torch.randn(1, T, 6, device=device)

    # 1. Exact parameter breakdown by top-level component
    module_params = {}
    for name, mod in model.named_children():
        cnt = sum(p.numel() for p in mod.parameters())
        module_params[name] = cnt
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 2. FLOPs / MACs via thop
    macs, _ = profile(model, inputs=(joint_feats, ball_feats), verbose=False)
    flops = macs * 2.0

    # 3. Warmup + Inference Latency (ms/clip)
    with torch.no_grad():
        for _ in range(3):
            _ = model(joint_feats, ball_feats)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            _ = model(joint_feats, ball_feats)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        latency_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'module_params': module_params,
        'macs': macs,
        'flops': flops,
        'size_mb': (total_params * 4) / (1024 ** 2),
        'latency_ms': latency_ms,
    }


def save_fig_safe(path):
    abs_path = os.path.abspath(path)
    if os.path.exists(abs_path):
        try:
            os.remove(abs_path)
        except OSError:
            pass
    plt.savefig(abs_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_plots(stats, log_data, baseline_data=None, out_dir='figs'):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 10.5,
        'axes.edgecolor': '#555555',
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    # Natural light pastel palette
    light_palette = [
        '#B8D8BA',  # soft sage
        '#A8DADC',  # light sky blue
        '#F6DFB0',  # warm sand
        '#D4C4E8',  # soft lavender
        '#F5C3B8',  # pale coral
        '#BCE3D9',  # light mint
        '#E2D4C0',  # warm stone
        '#B9CBE8',  # soft periwinkle
    ]

    # 1. Parameter Distribution (Ordered sequentially from first stage to last stage, no "Module X" labels)
    mp = stats['module_params']
    ordered_stages = [
        ('Pose, Ball & GCN/Fourier Encoders', (
            mp.get('person_encoder', 0) + mp.get('ball_encoder', 0) +
            mp.get('time_embed_layer', 0) + mp.get('joint_class_gcn_layers', 0) +
            mp.get('joint_class_embed_layer', 0) + mp.get('coords_embed_layer', 0)
        )),
        ('Kinematic Subgroup Projection', mp.get('subgroup_proj', 0)),
        ('Unified Relationship Map', mp.get('rel_maps', 0)),
        ('Geometry-Aware HOI Extractor', mp.get('hoi_extractors', 0)),
        ('Temporal Conv & Attention Pooling', mp.get('temporal_hrs', 0) + mp.get('temporal_hois', 0)),
        ('Bidirectional Cross-Gating', mp.get('cross_gatings', 0)),
        ('Prediction Heads & Fusion', mp.get('prediction_heads', 0)),
        ('Contrastive Prototypes', mp.get('prototypes', 0)),
    ]
    ordered_stages = [(k, v) for k, v in ordered_stages if v > 0]
    names = [k for k, _ in ordered_stages]
    vals_m = [v / 1e6 for _, v in ordered_stages]
    colors = light_palette[:len(names)]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    # Reverse for barh so first stage appears at the TOP and last stage at the BOTTOM
    bars = ax.barh(names[::-1], vals_m[::-1], color=colors[::-1], height=0.60, edgecolor='#666666', linewidth=0.6)
    ax.set_xlabel('Parameters (Millions)', fontweight='bold')
    ax.set_title(f'Parameter Distribution (First to Last Stage) — Total: {stats["total_params"]/1e6:.2f}M',
                 fontweight='bold', pad=12)
    ax.grid(axis='x', linestyle=':', color='#cccccc', alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(vals_m) * 1.28)
    for b, v in zip(bars, vals_m[::-1]):
        pct = (v * 1e6 / stats['total_params']) * 100.0
        ax.text(v + max(vals_m) * 0.02, b.get_y() + b.get_height() / 2,
                f'{v:.2f}M ({pct:.1f}%)', va='center', fontsize=9, color='#222222')
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'unified_parameter_distribution.png')
    plt.savefig(p1, dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Model Size Comparison (Separate Graph)
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    comp_names = ['Bi-Causal\n(Official Repo)', 'Bi-Causal\nMamba Baseline', 'Unified v2\n(Ours)']
    comp_vals = [60.04, 86.11, stats['total_params'] / 1e6]
    comp_colors = ['#BDD7EE', '#F8CBAD', '#B8D8BA']
    b_comp = ax.bar(comp_names, comp_vals, color=comp_colors, width=0.45, edgecolor='#666666', linewidth=0.6)
    ax.set_ylabel('Total Parameters (Millions)', fontweight='bold')
    ax.set_title(f'Model Size Comparison (MACs: {stats["macs"]/1e9:.2f}G)', fontweight='bold', pad=12)
    ax.grid(axis='y', linestyle=':', color='#cccccc', alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 98)
    for b, v in zip(b_comp, comp_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f'{v:.2f}M',
                ha='center', fontsize=9.5, fontweight='bold', color='#222222')
    plt.tight_layout()
    p2 = os.path.join(out_dir, 'unified_model_size_comparison.png')
    plt.savefig(p2, dpi=300, bbox_inches='tight')
    plt.close()

    if not log_data:
        return [p1, p2]

    plots = [p1, p2]
    train_epochs = log_data['train_epochs']
    if train_epochs:
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        ax.plot(train_epochs, log_data['train_prec1'], label='Training Top-1',
                color='#66A182', linewidth=2.2)
        ax.plot(train_epochs, log_data['train_prec3'], label='Training Top-3',
                color='#7EB2DD', linewidth=2.0, linestyle='--')
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Training Accuracy (%)', fontweight='bold')
        ax.set_title('Training Accuracy vs. Epoch', fontweight='bold', pad=10)
        ax.grid(True, linestyle=':', color='#cccccc', alpha=0.8)
        ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#dddddd')
        plt.tight_layout()
        train_accuracy_path = os.path.join(out_dir, 'unified_train_accuracy_curve.png')
        plt.savefig(train_accuracy_path, dpi=300, bbox_inches='tight')
        plt.close()
        plots.append(train_accuracy_path)

        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        ax.plot(train_epochs, log_data['train_loss'], label='Training Loss',
                color='#E6A57E', linewidth=2.2)
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Training Loss', fontweight='bold')
        ax.set_title('Training Loss vs. Epoch', fontweight='bold', pad=10)
        ax.grid(True, linestyle=':', color='#cccccc', alpha=0.8)
        ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#dddddd')
        plt.tight_layout()
        train_loss_path = os.path.join(out_dir, 'unified_train_loss_curve.png')
        plt.savefig(train_loss_path, dpi=300, bbox_inches='tight')
        plt.close()
        plots.append(train_loss_path)

    if not log_data['epochs']:
        return plots

    ep = log_data['epochs']

    # 3. Test Accuracy vs. Epoch (Separate Graph)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(ep, log_data['prec1'], label=f'Unified Top-1 (Best: {max(log_data["prec1"]):.2f}%)',
            color='#66A182', linewidth=2.2)
    ax.plot(ep, log_data['prec3'], label=f'Unified Top-3 (Best: {max(log_data["prec3"]):.2f}%)',
            color='#7EB2DD', linewidth=2.0, linestyle='--')
    if baseline_data and baseline_data['epochs']:
        ax.plot(baseline_data['epochs'], baseline_data['prec1'],
                label=f'Mamba Baseline Top-1 (Best: {max(baseline_data["prec1"]):.2f}%)',
                color='#E09F7D', linewidth=1.8, alpha=0.9)
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
    ax.set_title('Test Accuracy vs. Epoch', fontweight='bold', pad=10)
    ax.grid(True, linestyle=':', color='#cccccc', alpha=0.8)
    ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#dddddd')
    plt.tight_layout()
    p3 = os.path.join(out_dir, 'unified_accuracy_curve.png')
    plt.savefig(p3, dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Test Loss vs. Epoch (Separate Graph)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(ep, log_data['test_loss'], label='Unified Test Loss', color='#E6A57E', linewidth=2.2)
    if baseline_data and baseline_data['epochs']:
        ax.plot(baseline_data['epochs'], baseline_data['test_loss'],
                label='Mamba Baseline Test Loss', color='#A9B4C2', linewidth=1.8, alpha=0.9)
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Test Loss', fontweight='bold')
    ax.set_title('Test Loss vs. Epoch', fontweight='bold', pad=10)
    ax.grid(True, linestyle=':', color='#cccccc', alpha=0.8)
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#dddddd')
    plt.tight_layout()
    p4 = os.path.join(out_dir, 'unified_loss_curve.png')
    plt.savefig(p4, dpi=300, bbox_inches='tight')
    plt.close()

    # 5. Multi-Head Branch Comparison Over Epochs
    p5 = None
    if len(log_data['prec1c']) == len(ep):
        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        ax.plot(ep, log_data['prec1'], label='Group Fused (Prec@1)', color='#66A182', linewidth=2.2)
        ax.plot(ep, log_data['prec1c'], label='HR Branch (prec1c)', color='#7EB2DD', linewidth=1.6)
        ax.plot(ep, log_data['prec1i'], label='HOI Branch (prec1i)', color='#E6C27A', linewidth=1.6)
        ax.plot(ep, log_data['prec1gi'], label='Joint GI (prec1gi)', color='#B89FD0', linewidth=1.6, linestyle=':')
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Test Top-1 Accuracy (%)', fontweight='bold')
        ax.set_title('Multi-Head Branch Progression', fontweight='bold', pad=10)
        ax.grid(True, linestyle=':', color='#cccccc', alpha=0.8)
        ax.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#dddddd')
        plt.tight_layout()
        p5 = os.path.join(out_dir, 'unified_branch_comparison.png')
        save_fig_safe(p5)

    return plots + [p for p in [p3, p4, p5] if p]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, required=True, help='Path to model .yml config')
    parser.add_argument('--log', type=str, default=None, help='Path to your Unified training log')
    parser.add_argument('--baseline_log', type=str, default=None, help='Optional baseline log for overlay')
    parser.add_argument('--out_dir', type=str, default='figs', help='Output directory for plots')
    cli_args = parser.parse_args()

    args = load_args_from_yaml(cli_args.cfg)
    model = create_model(args)
    stats = profile_model_live(model, args)

    print("=" * 72)
    print(f"LIVE MODEL PROFILE: {args.model_type} ({args.dataset_name})")
    print("=" * 72)
    print(f"Total Parameters:      {stats['total_params']:,} ({stats['total_params']/1e6:.2f}M)")
    print(f"Trainable Parameters:  {stats['trainable_params']:,}")
    print(f"Model Footprint:       {stats['size_mb']:.2f} MB (FP32)")
    print(f"MACs (thop, B=1):      {stats['macs']/1e9:.4f} G")
    print(f"FLOPs (2 x MACs, B=1): {stats['flops']/1e9:.4f} G")
    print(f"CPU Latency (B=1):     {stats['latency_ms']:.2f} ms / clip")
    print("\nModule-by-Module Parameter Breakdown:")
    for name, cnt in sorted(stats['module_params'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {name:<25} {cnt:>10,}  ({cnt/stats['total_params']*100:5.1f}%)")

    log_data = None
    if cli_args.log and os.path.exists(cli_args.log):
        log_data = parse_training_log(cli_args.log)
        if log_data['epochs']:
            best_idx = log_data['prec1'].index(max(log_data['prec1']))
            print("\n" + "=" * 72)
            print(f"PARSED LOG METRICS: {cli_args.log}")
            print("=" * 72)
            print(f"Epochs Logged:         {len(log_data['epochs'])} (up to Epoch {log_data['epochs'][-1]})")
            print(f"Best Test Top-1:       {log_data['prec1'][best_idx]:.3f}% (@ Epoch {log_data['epochs'][best_idx]})")
            print(f"Best Test Top-3:       {max(log_data['prec3']):.3f}%")
            print(f"Final Epoch Top-1:     {log_data['prec1'][-1]:.3f}% | Top-3: {log_data['prec3'][-1]:.3f}%")
        else:
            print(f"\n[Warning] No Test Prec@1 lines found in {cli_args.log}")

        if log_data['train_epochs']:
            print(f"Training Epochs Logged: {len(log_data['train_epochs'])} (up to Epoch {log_data['train_epochs'][-1]})")
            print(f"Final Train Top-1:      {log_data['train_prec1'][-1]:.3f}% | Top-3: {log_data['train_prec3'][-1]:.3f}%")
            print(f"Final Train Loss:       {log_data['train_loss'][-1]:.4f}")
        else:
            print(f"[Warning] No Train batch metrics found in {cli_args.log}")

    baseline_data = None
    if cli_args.baseline_log and os.path.exists(cli_args.baseline_log):
        baseline_data = parse_training_log(cli_args.baseline_log)

    plots = generate_plots(stats, log_data, baseline_data, out_dir=cli_args.out_dir)
    print("\nGenerated Plots:")
    for p in plots:
        print(f"  - {p}")
