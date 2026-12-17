"""
prepare_collective_pkl.py
=========================
Reads the raw Collective Activity Dataset .dat track files and produces
the two pickle files required by the GAR-Bi-Causal-Unified codebase:

  1. tracks_normalized.pkl
       dict keyed by (video_id, clip_id) -> dict keyed by frame_id
       -> list of bounding boxes [y1_norm, x1_norm, y2_norm, x2_norm]

  2. tracks_normalized_with_person_action_label.pkl
       dict keyed by (video_id, clip_id) -> dict keyed by frame_id
       -> numpy array of shape (N,) with integer action labels
          0=NA, 1=Walking, 2=Waiting, 3=Queueing, 4=Talking

Also produces:
  3. annotations.pkl
       dict[video_id][clip_id]['group_activity'] -> int label
       0=Walking, 1=Waiting, 2=Queueing, 3=Talking

Usage (run from the directory that contains the extracted tracks/ folder):
  python prepare_collective_pkl.py --tracks_dir ./tracks --out_dir .

The script does NOT require any deep-learning libraries; only numpy + pickle.
"""

import os
import re
import pickle
import argparse
import numpy as np
from collections import defaultdict

# ---------------------------------------------------------------------------
# Label maps (must match collective.py)
# ---------------------------------------------------------------------------
GROUP_ACTION2IDX = {'Walking': 0, 'Waiting': 1, 'Queueing': 2, 'Talking': 3}
PERSON_ACTION2IDX = {'NA': 0, 'Walking': 1, 'Waiting': 2, 'Queueing': 3, 'Talking': 4}

# Default frame size per video (from collective.py FRAMES_SIZE dict)
FRAMES_SIZE = {
    1: (480, 720), 2: (480, 720), 3: (480, 720), 4: (480, 720),
    5: (480, 720), 6: (480, 720), 7: (480, 720), 8: (480, 720),
    9: (480, 720), 10: (480, 720), 11: (480, 720), 12: (480, 720),
    13: (480, 720), 14: (480, 720), 15: (450, 800), 16: (480, 720),
    17: (480, 720), 18: (480, 720), 19: (480, 720), 20: (450, 800),
    21: (450, 800), 22: (450, 800), 23: (450, 800), 24: (450, 800),
    25: (480, 720), 26: (480, 720), 27: (480, 720), 28: (480, 720),
    29: (480, 720), 30: (480, 720), 31: (480, 720), 32: (480, 720),
    33: (480, 720), 34: (480, 720), 35: (480, 720), 36: (480, 720),
    37: (480, 720), 38: (480, 720), 39: (480, 720), 40: (480, 720),
    41: (480, 720), 42: (480, 720), 43: (480, 720), 44: (480, 720),
}

# ---------------------------------------------------------------------------
# Parser for the .dat format
# ---------------------------------------------------------------------------
# Each .dat file has the following structure (one block per clip):
#
#   <frame_id> <n_persons>
#   <x1> <y1> <x2> <y2> <action_label>   <- repeated n_persons times
#   ...
#   <frame_id> <n_persons>
#   ...
#   ---  (separator between clips)
#
# action_label is a string: Walking / Waiting / Queueing / Talking / NA
# (or sometimes an integer 1-5 in some versions; we handle both)

INT_TO_PERSON_ACTION = {1: 'NA', 2: 'Walking', 3: 'Waiting', 4: 'Queueing', 5: 'Talking'}

def parse_dat_file(filepath, video_id):
    """
    Returns:
        clips: list of dicts, each with keys:
            'clip_id'   : int (1-indexed clip index within this video)
            'frames'    : dict[frame_id] -> list of person dicts
            'group_activity': str (majority-vote over person actions)
    """
    with open(filepath, 'r') as f:
        lines = [l.rstrip('\n') for l in f.readlines()]

    clips = []
    clip_id = 0
    i = 0
    current_clip_frames = {}  # frame_id -> list of {bbox, action}

    def finish_clip():
        nonlocal current_clip_frames, clip_id
        if current_clip_frames:
            clip_id += 1
            # determine group activity by majority vote over all person actions
            action_counts = defaultdict(int)
            for fid, persons in current_clip_frames.items():
                for p in persons:
                    action_counts[p['action']] += 1
            group_activity = max(action_counts, key=action_counts.get)
            clips.append({
                'clip_id': clip_id,
                'frames': current_clip_frames,
                'group_activity': group_activity,
            })
        current_clip_frames = {}

    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('---') or line.lower().startswith('clip'):
            finish_clip()
            i += 1
            continue

        parts = line.split()
        # Try to parse as frame header: <frame_id> <n_persons>
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            frame_id = int(parts[0])
            n_persons = int(parts[1])
            persons = []
            for _ in range(n_persons):
                i += 1
                if i >= len(lines):
                    break
                pline = lines[i].strip().split()
                if len(pline) < 5:
                    continue
                try:
                    x1, y1, x2, y2 = float(pline[0]), float(pline[1]), float(pline[2]), float(pline[3])
                    action_raw = pline[4]
                    # Normalize bbox to [0,1]
                    h, w = FRAMES_SIZE.get(video_id, (480, 720))
                    x1_n = max(0.0, min(x1 / w, 1.0))
                    y1_n = max(0.0, min(y1 / h, 1.0))
                    x2_n = max(0.0, min(x2 / w, 1.0))
                    y2_n = max(0.0, min(y2 / h, 1.0))
                    # Resolve action label
                    if action_raw.isdigit():
                        action_str = INT_TO_PERSON_ACTION.get(int(action_raw), 'NA')
                    else:
                        action_str = action_raw if action_raw in PERSON_ACTION2IDX else 'NA'
                    persons.append({
                        'bbox': [y1_n, x1_n, y2_n, x2_n],  # (y1, x1, y2, x2) normalised
                        'action': action_str,
                    })
                except (ValueError, IndexError):
                    continue
            current_clip_frames[frame_id] = persons
        else:
            # Unrecognised line; treat as clip separator
            finish_clip()

        i += 1

    finish_clip()  # flush the last clip
    return clips


# ---------------------------------------------------------------------------
# Build the three output dictionaries
# ---------------------------------------------------------------------------

def build_pickles(tracks_dir):
    """
    Returns three dicts ready to be pickled:
      tracks_norm    : (video_id, clip_id) -> frame_id -> list of [y1,x1,y2,x2]
      person_actions : (video_id, clip_id) -> frame_id -> np.array(N,) of int labels
      annotations    : video_id -> clip_id -> {'group_activity': int}
    """
    tracks_norm    = {}   # (video_id, clip_id) -> frame_id -> list of bbox lists
    person_actions = {}   # (video_id, clip_id) -> frame_id -> np.array(N,)
    annotations    = defaultdict(dict)  # video_id -> {clip_id: {'group_activity': int}}

    dat_files = sorted([f for f in os.listdir(tracks_dir) if f.endswith('.dat')],
                       key=lambda x: int(re.search(r'\d+', x).group()))

    for dat_file in dat_files:
        video_id = int(re.search(r'\d+', dat_file).group())
        filepath = os.path.join(tracks_dir, dat_file)
        print(f'  Processing {dat_file}  (video {video_id}) ...', end=' ')

        clips = parse_dat_file(filepath, video_id)
        print(f'{len(clips)} clips found')

        for clip_info in clips:
            cid = clip_info['clip_id']
            frames = clip_info['frames']
            group_activity = clip_info['group_activity']

            # --- tracks_normalized ---
            clip_tracks = {}
            for fid, persons in frames.items():
                clip_tracks[fid] = [p['bbox'] for p in persons]
            tracks_norm[(video_id, cid)] = clip_tracks

            # --- person_actions ---
            clip_actions = {}
            for fid, persons in frames.items():
                labels = np.array([PERSON_ACTION2IDX[p['action']] for p in persons], dtype=np.int64)
                clip_actions[fid] = labels[:, np.newaxis]  # (N, 1) to match expected shape
            person_actions[(video_id, cid)] = clip_actions

            # --- annotations ---
            group_idx = GROUP_ACTION2IDX.get(group_activity, 0)
            annotations[video_id][cid] = {'group_activity': group_idx}

    return tracks_norm, person_actions, dict(annotations)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Prepare Collective Activity Dataset pkl files')
    parser.add_argument('--tracks_dir', default='./tracks',
                        help='Directory containing track<N>.dat files (default: ./tracks)')
    parser.add_argument('--out_dir', default='.',
                        help='Directory to write the three output .pkl files (default: .)')
    args = parser.parse_args()

    if not os.path.isdir(args.tracks_dir):
        raise FileNotFoundError(f'tracks_dir not found: {args.tracks_dir}')

    os.makedirs(args.out_dir, exist_ok=True)

    print(f'\nReading .dat files from: {args.tracks_dir}')
    tracks_norm, person_actions, annotations = build_pickles(args.tracks_dir)

    # 1. tracks_normalized.pkl
    out1 = os.path.join(args.out_dir, 'tracks_normalized.pkl')
    with open(out1, 'wb') as f:
        pickle.dump(tracks_norm, f)
    print(f'\n[1/3] Saved tracks_normalized.pkl  ({len(tracks_norm)} clips)  -> {out1}')

    # 2. tracks_normalized_with_person_action_label.pkl
    out2 = os.path.join(args.out_dir, 'tracks_normalized_with_person_action_label.pkl')
    with open(out2, 'wb') as f:
        pickle.dump(person_actions, f)
    print(f'[2/3] Saved tracks_normalized_with_person_action_label.pkl  ({len(person_actions)} clips)  -> {out2}')

    # 3. annotations.pkl
    out3 = os.path.join(args.out_dir, 'annotations.pkl')
    with open(out3, 'wb') as f:
        pickle.dump(annotations, f)
    n_clips_total = sum(len(v) for v in annotations.values())
    print(f'[3/3] Saved annotations.pkl  ({n_clips_total} clips across {len(annotations)} videos)  -> {out3}')

    print('\nDone! All three pickle files are ready.')
    print('Set dataset_dir in your config to:', os.path.abspath(args.out_dir))


if __name__ == '__main__':
    main()
