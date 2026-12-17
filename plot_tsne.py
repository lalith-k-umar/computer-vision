"""
plot_tsne.py
=============
End-to-end feature extraction and t-SNE visualization for GAR Bi-Causal-Mamba.

Generates presentation-grade (300 DPI) t-SNE plots comparing:
  1. Fused Group Activity Representations (Main presentation figure)
  2. Multi-Stream Ablation (Relation Stream vs. Interaction Stream vs. Fused Stream)

Usage:
------
# 1. Generate t-SNE from a trained checkpoint on Volleyball dataset:
python plot_tsne.py --cfg configs/volleyball_config.yml \
                    --checkpoint /path/to/best_model.pth \
                    --out_dir ./figs/tsne \
                    --perplexity 30

# 2. Override dataset directory if running locally:
python plot_tsne.py --cfg configs/volleyball_config.yml \
                    --checkpoint /path/to/best_model.pth \
                    --dataset_dir /local/path/to/volleyball \
                    --device cuda

# 3. Re-plot from pre-extracted features (without running inference again):
python plot_tsne.py --features_path ./figs/tsne/extracted_features.npz \
                    --dataset_name volleyball
"""

import os
try:
    import numpy._core
except (ImportError, ModuleNotFoundError):
    try:
        import numpy.core as _core
        sys.modules['numpy._core'] = _core
        for _attr in dir(_core):
            sys.modules['numpy._core.' + _attr] = getattr(_core, _attr)
    except Exception:
        pass
import sys
import yaml
import argparse

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Project imports
from models import create_model
from datasets.data_loader import return_dataset


# Class names for datasets
CLASS_NAMES = {
    'volleyball': [
        'Right Set', 'Left Set',
        'Right Spike', 'Left Spike',
        'Right Pass', 'Left Pass',
        'Right Winpoint', 'Left Winpoint'
    ],
    'collective': [
        'Walking', 'Waiting', 'Queueing', 'Talking'
    ]
}

# Curated, accessible color palette for high contrast in slides
PALETTE_8 = [
    '#1f77b4', '#aec7e8',  # Sets (Blue tones)
    '#d62728', '#ff9896',  # Spikes (Red tones)
    '#2ca02c', '#98df8a',  # Passes (Green tones)
    '#9467bd', '#c5b0d5',  # Winpoints (Purple tones)
]
PALETTE_4 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


def parse_args():
    parser = argparse.ArgumentParser(description="t-SNE Visualization for Bi-Causal-Mamba")
    parser.add_argument('--cfg', type=str, default='configs/volleyball_config.yml',
                        help='Path to YAML configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to trained .pth / .pt model checkpoint')
    parser.add_argument('--dataset_dir', type=str, default=None,
                        help='Override dataset directory in config')
    parser.add_argument('--features_path', type=str, default=None,
                        help='Load pre-saved .npz features directly to plot without model inference')
    parser.add_argument('--out_dir', type=str, default='./figs/tsne',
                        help='Output directory to save plots')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to run inference on: cuda or cpu')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size during feature extraction')
    parser.add_argument('--max_samples', type=int, default=2500,
                        help='Maximum number of test clips to extract (None for all)')
    parser.add_argument('--perplexity', type=float, default=30.0,
                        help='t-SNE perplexity (recommended: 20-50)')
    parser.add_argument('--n_iter', type=int, default=1000,
                        help='t-SNE optimization iterations')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--dataset_name', type=str, default=None,
                        help='Explicit dataset name (if using --features_path)')

    args = parser.parse_args()

    # Load YAML config if provided
    if args.cfg and os.path.exists(args.cfg):
        with open(args.cfg, 'r') as f:
            cfg = yaml.safe_load(f)
        for k, v in cfg.items():
            if not hasattr(args, k) or getattr(args, k) is None:
                set_arg = getattr(args, k, None)
                if set_arg is None:
                    setattr(args, k, v)

    if args.dataset_name is None:
        args.dataset_name = getattr(args, 'dataset_name', 'volleyball')

    return args


def load_model_and_checkpoint(args, device):
    """Instantiate Bi-Causal-Mamba and load weights safely."""
    print(f"[*] Creating model (model_type='{getattr(args, 'model_type', 'bi-causal')}') ...")
    if not hasattr(args, 'model_type'):
        args.model_type = 'bi-causal'

    # Fallback default dimensions if not present in config
    if not hasattr(args, 'hidden_dim'):
        args.hidden_dim = 256
    if not hasattr(args, 'trans_layers'):
        args.trans_layers = 1
    if not hasattr(args, 'classifier_use_batchnorm'):
        args.classifier_use_batchnorm = False
    if not hasattr(args, 'classifier_dropout'):
        args.classifier_dropout = 0.3
    if not hasattr(args, 'nmb_prototypes'):
        args.nmb_prototypes = 500

    model = create_model(args)

    if args.checkpoint:
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found at: {args.checkpoint}")
        print(f"[*] Loading checkpoint weights from: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device)

        state_dict = ckpt['model'] if 'model' in ckpt else (
            ckpt['state_dict'] if 'state_dict' in ckpt else ckpt)

        # Strip 'module.' prefix if trained with DistributedDataParallel
        clean_state_dict = {}
        for k, v in state_dict.items():
            key = k[7:] if k.startswith('module.') else k
            clean_state_dict[key] = v

        missing, unexpected = model.load_state_dict(clean_state_dict, strict=False)
        if len(missing) > 0:
            print(f"[!] Warning: Missing keys when loading checkpoint: {len(missing)}")
        if len(unexpected) > 0:
            print(f"[!] Warning: Unexpected keys when loading checkpoint: {len(unexpected)}")
        print("[+] Checkpoint loaded successfully.")
    else:
        print("[!] No checkpoint provided. Using initialized model weights.")

    model.to(device)
    model.eval()
    return model


def extract_features(model, dataloader, device, max_samples=None):
    """
    Extract representations:
      - group_feats: Fused Group Activity embedding (group_cls_normed)
      - relation_feats: Stream from Relation Module (relation_cls_normed)
      - inter_feats: Stream from Interaction Module (inter_cls_normed)
      - targets: Ground truth group activity label (0 .. num_classes-1)
    """
    print("[*] Extracting feature representations across test dataset...")
    group_feats_list = []
    rel_feats_list = []
    inter_feats_list = []
    targets_list = []

    # Hook into Fusion_trans or forward loop to grab multi-stream features
    collected_rel = []
    collected_inter = []

    def hook_fusion_outputs(module, input, output):
        # output is a list of layers: [CLS_c, CLS_i, output_CLS, output_person, CLS_gi]
        last_out = output[-1] if isinstance(output, list) else output
        rel_cls = last_out[0].transpose(0, 1).squeeze(1)  # (B, d)
        inter_cls = last_out[1].transpose(0, 1).squeeze(1)  # (B, d)
        rel_norm = nn.functional.normalize(rel_cls, dim=1, p=2, eps=1e-8)
        inter_norm = nn.functional.normalize(inter_cls, dim=1, p=2, eps=1e-8)
        collected_rel.append(rel_norm.detach().cpu())
        collected_inter.append(inter_norm.detach().cpu())

    hook_handle = None
    if hasattr(model, 'Fusion_trans'):
        hook_handle = model.Fusion_trans.register_forward_hook(hook_fusion_outputs)

    total_samples = 0
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(dataloader):
            joint_feats = batch_data[0].to(device)
            targets = batch_data[1]
            ball_feats = batch_data[5].to(device) if len(batch_data) > 5 else None

            # Forward pass: returns (pred_logits, pred_logits_person, scores, group_cls_normed)
            pred_logits, _, _, group_cls_normed = model(joint_feats, ball_feats)

            group_feats_list.append(group_cls_normed.detach().cpu().numpy())
            targets_list.append(targets.numpy())

            total_samples += len(targets)
            if max_samples and total_samples >= max_samples:
                print(f"[*] Reached max_samples limit ({max_samples}). Stopping extraction.")
                break

    if hook_handle is not None:
        hook_handle.remove()

    group_feats = np.concatenate(group_feats_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)

    rel_feats = torch.cat(collected_rel, dim=0).numpy() if len(collected_rel) > 0 else None
    inter_feats = torch.cat(collected_inter, dim=0).numpy() if len(collected_inter) > 0 else None

    # Slice to match exact total_samples in case of early exit
    group_feats = group_feats[:total_samples]
    targets = targets[:total_samples]
    if rel_feats is not None:
        rel_feats = rel_feats[:total_samples]
    if inter_feats is not None:
        inter_feats = inter_feats[:total_samples]

    print(f"[+] Extraction complete: {total_samples} samples extracted. Feature dimension: {group_feats.shape[1]}")
    return group_feats, rel_feats, inter_feats, targets


def run_tsne(features, perplexity=30.0, n_iter=1000, seed=42):
    """Compute 2D t-SNE projection."""
    print(f"[*] Computing t-SNE projection (perplexity={perplexity}, n_iter={n_iter}) ...")
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter,
                random_state=seed, init='pca', learning_rate='auto')
    embedding_2d = tsne.fit_transform(features)
    return embedding_2d


def plot_single_tsne(embedding_2d, targets, class_names, out_path, title):
    """Generates a presentation-ready t-SNE scatter plot."""
    num_classes = len(class_names)
    palette = PALETTE_8 if num_classes == 8 else (
        PALETTE_4 if num_classes == 4 else plt.cm.tab10(np.linspace(0, 1, num_classes)))

    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#fafafa')

    # Subtle grid
    ax.grid(True, linestyle='--', alpha=0.35, color='#cccccc', zorder=1)

    for cls_idx in range(num_classes):
        mask = (targets == cls_idx)
        if not np.any(mask):
            continue

        color = palette[cls_idx]
        pts = embedding_2d[mask]

        # Main points
        ax.scatter(
            pts[:, 0], pts[:, 1],
            c=[color],
            label=f"{class_names[cls_idx]} (n={np.sum(mask)})",
            s=48,
            alpha=0.82,
            edgecolors='white',
            linewidth=0.6,
            zorder=3
        )

        # Plot cluster centroid marker
        centroid = np.median(pts, axis=0)
        ax.scatter(
            centroid[0], centroid[1],
            c=[color],
            s=160,
            marker='X',
            edgecolors='black',
            linewidth=1.2,
            zorder=4
        )

    ax.set_title(title, fontsize=15, fontweight='bold', pad=14, color='#111111')
    ax.set_xlabel("t-SNE Dimension 1", fontsize=11, fontweight='medium', labelpad=8)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=11, fontweight='medium', labelpad=8)

    # Clean borders
    for spine in ax.spines.values():
        spine.set_color('#bbbbbb')
        spine.set_linewidth(0.8)

    # Legend formatted cleanly
    legend = ax.legend(
        loc='best',
        frameon=True,
        framealpha=0.92,
        facecolor='white',
        edgecolor='#dddddd',
        fontsize=9,
        title="Group Activity Class",
        title_fontsize=10
    )
    legend.get_title().set_fontweight('bold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"[+] Saved t-SNE plot to:\n    • {out_path}\n    • {out_path.replace('.png', '.pdf')}")


def plot_multistream_comparison(rel_2d, inter_2d, group_2d, targets, class_names, out_path):
    """Side-by-side 3-panel comparison: Relation Stream vs. Interaction Stream vs. Fused."""
    num_classes = len(class_names)
    palette = PALETTE_8 if num_classes == 8 else (
        PALETTE_4 if num_classes == 4 else plt.cm.tab10(np.linspace(0, 1, num_classes)))

    streams = [
        ("Relation Module (RM Stream)", rel_2d),
        ("Interaction Module (IM Stream)", inter_2d),
        ("Bi-Causal Fused Representation", group_2d),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), dpi=300)
    fig.patch.set_facecolor('white')

    for ax_idx, (stream_title, emb_2d) in enumerate(streams):
        ax = axes[ax_idx]
        ax.set_facecolor('#fafafa')
        ax.grid(True, linestyle='--', alpha=0.35, color='#cccccc', zorder=1)

        for cls_idx in range(num_classes):
            mask = (targets == cls_idx)
            if not np.any(mask):
                continue

            color = palette[cls_idx]
            pts = emb_2d[mask]

            ax.scatter(
                pts[:, 0], pts[:, 1],
                c=[color],
                label=class_names[cls_idx] if ax_idx == 2 else None,
                s=36,
                alpha=0.75,
                edgecolors='white',
                linewidth=0.4,
                zorder=3
            )

            # Centroid
            centroid = np.median(pts, axis=0)
            ax.scatter(
                centroid[0], centroid[1],
                c=[color],
                s=120,
                marker='X',
                edgecolors='black',
                linewidth=1.0,
                zorder=4
            )

        ax.set_title(stream_title, fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel("t-SNE Dim 1", fontsize=10)
        ax.set_ylabel("t-SNE Dim 2", fontsize=10)
        for spine in ax.spines.values():
            spine.set_color('#cccccc')

    # Common legend on the rightmost plot
    axes[2].legend(
        bbox_to_anchor=(1.04, 1),
        loc="upper left",
        frameon=True,
        facecolor='white',
        edgecolor='#dddddd',
        fontsize=9,
        title="Activity Class",
        title_fontsize=10
    ).get_title().set_fontweight('bold')

    plt.suptitle("Bi-Causal Mamba Multi-Stream Feature Evolution (GAR)", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.savefig(out_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"[+] Saved Multi-Stream comparison plot to:\n    • {out_path}\n    • {out_path.replace('.png', '.pdf')}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    class_names = CLASS_NAMES.get(args.dataset_name.lower(), [f'Class {i}' for i in range(8)])

    # -------------------------------------------------------------
    # Option A: Plot directly from pre-saved .npz features
    # -------------------------------------------------------------
    if args.features_path:
        print(f"[*] Loading pre-extracted features from: {args.features_path}")
        data = np.load(args.features_path)
        group_feats = data['group_feats']
        targets = data['targets']
        rel_feats = data['rel_feats'] if 'rel_feats' in data else None
        inter_feats = data['inter_feats'] if 'inter_feats' in data else None
    else:
        # -------------------------------------------------------------
        # Option B: Run inference to extract features
        # -------------------------------------------------------------
        device = torch.device(args.device)
        model = load_model_and_checkpoint(args, device)

        print("[*] Preparing Test DataLoader ...")
        test_dataset = return_dataset(args.dataset_name, args, train_model=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=getattr(args, 'num_workers', 4),
            drop_last=False
        )

        group_feats, rel_feats, inter_feats, targets = extract_features(
            model, test_loader, device, max_samples=args.max_samples
        )

        # Save extracted features so user never has to re-extract on CPU/GPU
        save_features_path = os.path.join(args.out_dir, "extracted_features.npz")
        save_dict = {'group_feats': group_feats, 'targets': targets}
        if rel_feats is not None:
            save_dict['rel_feats'] = rel_feats
        if inter_feats is not None:
            save_dict['inter_feats'] = inter_feats
        np.savez_compressed(save_features_path, **save_dict)
        print(f"[+] Cached raw extracted features to: {save_features_path}")

    # -------------------------------------------------------------
    # 1. Main t-SNE Plot: Fused Group Activity Representation
    # -------------------------------------------------------------
    group_2d = run_tsne(group_feats, perplexity=args.perplexity, n_iter=args.n_iter, seed=args.seed)
    main_plot_path = os.path.join(args.out_dir, "tsne_group_activity_fused.png")
    plot_single_tsne(
        group_2d,
        targets,
        class_names,
        main_plot_path,
        title=f"t-SNE of Bi-Causal-Mamba Group Activity Features ({args.dataset_name.capitalize()})"
    )

    # -------------------------------------------------------------
    # 2. Multi-Stream Ablation Plot (if RM & IM streams are available)
    # -------------------------------------------------------------
    if rel_feats is not None and inter_feats is not None:
        rel_2d = run_tsne(rel_feats, perplexity=args.perplexity, n_iter=args.n_iter, seed=args.seed)
        inter_2d = run_tsne(inter_feats, perplexity=args.perplexity, n_iter=args.n_iter, seed=args.seed)

        comparison_plot_path = os.path.join(args.out_dir, "tsne_multistream_comparison.png")
        plot_multistream_comparison(
            rel_2d, inter_2d, group_2d, targets, class_names, comparison_plot_path
        )


if __name__ == '__main__':
    main()
