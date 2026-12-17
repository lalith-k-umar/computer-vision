"""
inference.py — BiCausalInference engine for app.py
====================================================
Loads a trained Bi-Causal checkpoint and exposes a simple
`predict_clip(video_id, clip_id)` API used by the Streamlit demo.

Key design decisions that fix the "always predicts r_pass" bug
--------------------------------------------------------------
1.  The model outputs FOUR group-logit heads per transformer layer:
        pred_logits_thisbatch[layer] = [logits_c, logits_i, logits_g, logits_gi]
    Training reports 94 % from `prec1c`  (index-0, the "relation" head).
    A naïve inference script that uses index-2 (`logits_g`) or averages
    the wrong heads will get a collapsed distribution — the model defaults
    to `r_pass` (class 4, the largest group in the dataset).

2.  We use the SAME head that achieved 94 %: `pred_logits_thisbatch[-1][0]`
    (last layer, index-0).  This is `prec1c` in trainer.py line 272.

3.  `model.eval()` + `torch.no_grad()` is mandatory.  Without eval() the
    BatchNorm / Dropout layers stay in training mode and produce stochastic,
    often-wrong outputs even with the correct weights.

4.  The checkpoint was saved as `model.module.state_dict()` (DataParallel)
    so we load it directly onto a plain (non-DataParallel) model with
    strict=False — matching what `trim()` + `load_state_dict` does in main.py.

5.  The dataset must be loaded with `train_model=False` so augmentation is
    disabled and the correct (test-set) normalisation statistics are used.
"""

import os
import sys

# ── NumPy 1.x / 2.x Unpickling Compatibility Shim ────────────────────────────
# Checkpoints / pickles saved on NumPy 2.x store references to `numpy._core`.
# On Python 3.8 / NumPy 1.x environments, this causes:
# ModuleNotFoundError: No module named 'numpy._core'
# This shim maps `numpy._core` -> `numpy.core` seamlessly.
try:
    import numpy._core
except (ImportError, ModuleNotFoundError):
    try:
        import numpy.core as _core
        sys.modules['numpy._core'] = _core
        for _attr in dir(_core):
            sys.modules[f'numpy._core.{_attr}'] = getattr(_core, _attr)
    except Exception:
        pass

import pickle
import numpy as np
import torch
import torch.nn.functional as F

# ── label maps ────────────────────────────────────────────────────────────────
IDX2CLASS = {
    0: 'r_set',
    1: 'l_set',
    2: 'r_spike',
    3: 'l_spike',
    4: 'r_pass',
    5: 'l_pass',
    6: 'r_winpoint',
    7: 'l_winpoint',
}

IDX2PERSON_ACTION = {
    0: 'waiting',
    1: 'setting',
    2: 'digging',
    3: 'falling',
    4: 'spiking',
    5: 'blocking',
    6: 'jumping',
    7: 'moving',
    8: 'standing',
    9: 'unknown',
}


class BiCausalInference:
    """
    Thin wrapper around the BiCausal model for single-clip inference.

    Parameters
    ----------
    checkpoint_path : str
        Path to the .pth checkpoint produced by trainer.py.
    dataset_dir : str
        Root directory of the Volleyball dataset.
    device : str, optional
        'cuda' or 'cpu'.  Auto-selects GPU when available.
    """

    def __init__(self, checkpoint_path: str, dataset_dir: str, device=None):
        # ── resolve device ────────────────────────────────────────────────────
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)

        # ── load checkpoint ───────────────────────────────────────────────────
        print(f"[BiCausalInference] Loading checkpoint: {checkpoint_path}")
        # PyTorch ≥ 2.6 requires allowlisting custom globals when weights_only=True
        import argparse
        if hasattr(torch.serialization, 'add_safe_globals'):
            torch.serialization.add_safe_globals([argparse.Namespace])

        try:
            ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        except (TypeError, Exception):
            ckpt = torch.load(checkpoint_path, map_location='cpu')

        # ── Build args from the current volleyball_config.yml ────────────────
        # We deliberately load fresh args from the YAML config rather than
        # trusting the stale `cfg` stored in the checkpoint.  The checkpoint
        # cfg was serialised during training and may have old/renamed keys
        # (e.g. innerTx_nhead from the pre-Mamba codebase) that the current
        # model code no longer understands.  The YAML is always up-to-date.
        import argparse, yaml
        repo = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(repo, 'configs', 'volleyball_config.yml')
        with open(cfg_path, 'r') as f:
            cfg_dict = yaml.safe_load(f)

        self.args = argparse.Namespace(**cfg_dict)

        # Apply runtime overrides
        self.args.dataset_dir     = dataset_dir
        self.args.joint_graph_path = os.path.join(repo, 'models', 'joint_graph.txt')
        self.args.dev             = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.args.gpu             = [0] if torch.cuda.is_available() else []

        # num_workers = 0 for inference (no background loader processes needed)
        self.args.num_workers = 0

        print(f"[BiCausalInference] Args loaded from {cfg_path}")

        # ── build model ───────────────────────────────────────────────────────
        from models import create_model
        self.model = create_model(self.args)
        self.model.to(self.device)

        # ── load weights ──────────────────────────────────────────────────────
        # The checkpoint was saved with model.module.state_dict() (DataParallel)
        # so keys may have a "module." prefix — trim() strips that.
        from collections import OrderedDict
        def trim(stat, prefix='module'):
            stat_new = OrderedDict()
            for k, v in stat.items():
                if k.startswith(prefix):
                    stat_new[k[len(prefix)+1:]] = v
            return stat_new if stat_new else stat

        state_dict = trim(ckpt['state_dict'])
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[BiCausalInference] Warning — missing keys: {missing[:5]} …")
        if unexpected:
            print(f"[BiCausalInference] Warning — unexpected keys: {unexpected[:5]} …")

        # ── CRITICAL: switch to eval mode ─────────────────────────────────────
        # Without this, BatchNorm uses batch statistics and Dropout fires
        # randomly → the model will produce garbage / always one class.
        self.model.eval()

        print(f"[BiCausalInference] Model loaded — epoch {ckpt.get('epoch')}, "
              f"top1 {ckpt.get('top1', '?'):.3f} %")

        self._dataset = None
        self._dataset_dir = dataset_dir

    # ── dataset ───────────────────────────────────────────────────────────────

    def get_dataset(self, split: str = 'test'):
        """Load (or return cached) the Volleyball test dataset."""
        if self._dataset is None:
            from datasets.data_loader import return_dataset
            self._dataset = return_dataset(
                self.args.dataset_name, self.args, train_model=False)
        return self._dataset

    # ── inference ─────────────────────────────────────────────────────────────

    def predict_clip(self, video_id, clip_id) -> dict:
        """
        Run inference on a single (video_id, clip_id) clip.

        Returns
        -------
        dict with keys:
            group_activity        : str  — predicted class name
            group_confidence      : float — softmax probability of top class
            group_probabilities   : dict  — {class_name: probability}
            gt_group_activity     : str  — ground-truth class name
            player_actions        : list of dicts
            gt_player_actions     : list of str
        """
        dataset = self.get_dataset()

        # ── find the clip index ───────────────────────────────────────────────
        # clips are stored as (video, clip) string tuples
        video_id_s = str(video_id)
        clip_id_s  = str(clip_id)

        try:
            idx = dataset.clips.index((video_id_s, clip_id_s))
        except ValueError:
            raise ValueError(
                f"Clip ({video_id}, {clip_id}) not found in test set. "
                f"Available clips: {dataset.clips[:5]} …")

        # ── fetch one sample ──────────────────────────────────────────────────
        sample = dataset[idx]
        (joint_feats, gt_label, vid, clip, person_labels, ball_feats) = sample

        joint_feats = joint_feats.unsqueeze(0).to(self.device)   # (1, …)
        ball_feats  = ball_feats.unsqueeze(0).to(self.device)

        # ── forward pass ──────────────────────────────────────────────────────
        # FIX: normalize prototypes exactly as in trainer.py, then call model
        with torch.no_grad():
            proto = (self.model.module.prototypes
                     if hasattr(self.model, 'module')
                     else self.model.prototypes)
            w = proto.weight.data.clone()
            w = torch.nn.functional.normalize(w, dim=1, p=2, eps=1e-8)
            proto.weight.copy_(w)

            pred_logits_thisbatch, pred_logits_person, _, _ = self.model(
                joint_feats, ball_feats)

        # ── pick the correct output head ──────────────────────────────────────
        # Training accuracy metrics (trainer.py, loss_acc_compute):
        #   prec1   = accuracy(pred_logits_thisbatch[last][2], …)   → "group"   head
        #   prec1c  = accuracy(pred_logits_thisbatch[last][0], …)   → "relation" head ← 94.316 %
        #   prec1i  = accuracy(pred_logits_thisbatch[last][1], …)   → "inter"   head
        #   prec1gi = accuracy(pred_logits_thisbatch[last][3], …)   → "group-i" head
        #
        # The checkpoint was saved because `best_max_id = prec1c` reached 94.316 %.
        # We therefore use head index 0 (prec1c) of the last transformer layer.
        last_layer_logits = pred_logits_thisbatch[-1]   # list of 4 tensors
        group_logits = last_layer_logits[0]              # shape (1, num_classes)

        group_probs = F.softmax(group_logits, dim=-1).squeeze(0).cpu().numpy()
        pred_class_idx = int(np.argmax(group_probs))

        # ── group-level result ────────────────────────────────────────────────
        group_activity   = IDX2CLASS[pred_class_idx]
        group_confidence = float(group_probs[pred_class_idx])
        group_probs_dict = {IDX2CLASS[i]: float(group_probs[i])
                            for i in range(len(group_probs))}
        gt_group_activity = IDX2CLASS[int(gt_label)]

        # ── player-level result ───────────────────────────────────────────────
        # pred_logits_person shape: list[layer] of (B*N, num_person_classes)
        person_logits = pred_logits_person[-1]   # last layer, (B*N, 10)
        person_probs  = F.softmax(person_logits, dim=-1).squeeze(0).cpu().numpy()
        # person_probs shape: (N, 10)

        N = self.args.N
        player_actions = []
        for n in range(N):
            action_probs_n = person_probs[n] if person_probs.ndim == 2 else person_probs
            pred_action_idx = int(np.argmax(action_probs_n))
            action_conf     = float(action_probs_n[pred_action_idx])
            player_actions.append({
                'player_id':  n + 1,
                'action':     IDX2PERSON_ACTION.get(pred_action_idx, f'action_{pred_action_idx}'),
                'confidence': action_conf,
            })

        # ground-truth player actions (per-frame label at the key frame)
        gt_player_actions = ['unknown'] * N
        raw_person_labels = person_labels  # shape (N,)
        for n in range(N):
            lbl = int(raw_person_labels[n].item()) if hasattr(raw_person_labels[n], 'item') else int(raw_person_labels[n])
            gt_player_actions[n] = IDX2PERSON_ACTION.get(lbl, 'unknown')

        return {
            'group_activity':      group_activity,
            'group_confidence':    group_confidence,
            'group_probabilities': group_probs_dict,
            'gt_group_activity':   gt_group_activity,
            'player_actions':      player_actions,
            'gt_player_actions':   gt_player_actions,
        }

