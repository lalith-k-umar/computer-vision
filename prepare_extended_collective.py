"""Prepare an isolated six-class Collective Activity dataset from CAD v2.

The original 44-video dataset is copied unchanged. New videos 45-72 are
converted from Stanford annotations and target trajectories, with COCO
Keypoint R-CNN poses aligned to the annotated people.
"""

import argparse
import glob
import json
import os
import pickle
import re
import shutil
import tarfile
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import keypointrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor


GROUP_LABELS = {
    5: 0,  # Walking
    3: 1,  # Waiting
    4: 2,  # Queueing
    6: 3,  # Talking
    7: 4,  # Dancing
    8: 5,  # Jogging
}
PERSON_LABELS = {
    1: 0,  # NA
    5: 1,  # Walking
    3: 2,  # Waiting
    4: 3,  # Queueing
    6: 4,  # Talking
    7: 5,  # Dancing
    8: 6,  # Jogging
}

NUM_PERSONS = 13
NUM_KEYPOINTS = 17
CLIP_LENGTH = 10


def parse_annotations(path):
    """Return frame_id -> [(xyxy box, raw action id), ...]."""
    annotations = defaultdict(list)
    with open(path, 'r') as annotation_file:
        for line_number, line in enumerate(annotation_file, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 7:
                raise ValueError(
                    '{}:{}: expected 7 annotation fields, found {}'.format(
                        path, line_number, len(fields)))
            frame_id = int(fields[0])
            x, y, width, height = (float(value) for value in fields[1:5])
            action_id = int(fields[5])
            annotations[frame_id].append(
                ((x, y, x + width, y + height), action_id))
    return dict(annotations)


def parse_track_file(track_file):
    """Return frame_id -> {target_id: xyxy box} from ActivityTracks format."""
    tracks = defaultdict(dict)
    target_id = None
    in_bounding_boxes = False
    for line in track_file:
        if re.match(r'\s*Target\s+\d+\b', line):
            target_match = re.match(r'\s*Target\s+(\d+)\b', line)
            target_id = int(target_match.group(1))
            in_bounding_boxes = False
            continue
        if re.match(r'\s*Bounding Boxes\b', line, re.IGNORECASE):
            in_bounding_boxes = True
            continue
        if re.match(r'\s*3D\s+Traj', line, re.IGNORECASE):
            in_bounding_boxes = False
            continue
        if not in_bounding_boxes:
            continue
        fields = line.split()
        if target_id is None or len(fields) != 5:
            continue
        try:
            frame_id, x, y, width, height = (
                int(float(value)) for value in fields)
        except ValueError:
            continue
        tracks[frame_id][target_id] = (
            float(x), float(y), float(x + width), float(y + height))
    return dict(tracks)


def load_tracks_from_archive(archive_path, video_id):
    expected_name = 'track{}.dat'.format(video_id)
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = [
            member for member in archive.getmembers()
            if os.path.basename(member.name) == expected_name
        ]
        if len(members) != 1:
            raise FileNotFoundError(
                'Expected one {} in {}'.format(expected_name, archive_path))
        track_stream = archive.extractfile(members[0])
        if track_stream is None:
            raise OSError('Could not read {} from {}'.format(
                expected_name, archive_path))
        return parse_track_file(
            line.decode('utf-8', errors='replace')
            for line in track_stream)


def box_iou(box_a, box_b):
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection + 1e-12)


def match_annotations_to_targets(annotation_rows, target_boxes, min_iou):
    """Associate per-frame annotation rows with persistent trajectory IDs."""
    pairs = []
    for row_index, (annotation_box, _) in enumerate(annotation_rows):
        for target_id, target_box in target_boxes.items():
            pairs.append((
                box_iou(annotation_box, target_box),
                row_index,
                target_id,
            ))
    pairs.sort(reverse=True)

    row_to_target = {}
    used_targets = set()
    for overlap, row_index, target_id in pairs:
        if overlap < min_iou:
            break
        if row_index not in row_to_target and target_id not in used_targets:
            row_to_target[row_index] = target_id
            used_targets.add(target_id)

    unmatched = sorted(set(range(len(annotation_rows))) - set(row_to_target))
    if unmatched:
        raise ValueError(
            'Could not associate {} annotated people with ActivityTracks '
            'targets (minimum IoU {}).'.format(len(unmatched), min_iou))
    return row_to_target


def normalized_box(box, width, height):
    x1, y1, x2, y2 = box
    return [
        max(0.0, min(y1 / height, 1.0)),
        max(0.0, min(x1 / width, 1.0)),
        max(0.0, min(y2 / height, 1.0)),
        max(0.0, min(x2 / width, 1.0)),
    ]


def infer_keypoints(model, image, device, detection_threshold, keypoint_threshold):
    image_tensor = to_tensor(image).to(device)
    with torch.no_grad():
        prediction = model([image_tensor])[0]

    detections = []
    for index, score in enumerate(prediction['scores'].detach().cpu().tolist()):
        if score < detection_threshold:
            continue
        box = prediction['boxes'][index].detach().cpu().numpy()
        points = prediction['keypoints'][index].detach().cpu().numpy()
        joints = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float64)
        for joint_id, point in enumerate(points):
            if point[2] >= keypoint_threshold:
                joints[joint_id] = (point[0], point[1], joint_id)
        detections.append((tuple(float(value) for value in box), joints))
    return detections


def associate_keypoints(actor_boxes, detections, min_iou):
    pairs = []
    for actor_index, actor_box in enumerate(actor_boxes):
        if actor_box is None:
            continue
        for detection_index, (detection_box, _) in enumerate(detections):
            pairs.append((
                box_iou(actor_box, detection_box),
                actor_index,
                detection_index,
            ))
    pairs.sort(reverse=True)

    actor_joints = {}
    used_detections = set()
    for overlap, actor_index, detection_index in pairs:
        if overlap < min_iou:
            break
        if actor_index not in actor_joints and detection_index not in used_detections:
            actor_joints[actor_index] = detections[detection_index][1]
            used_detections.add(detection_index)
    return actor_joints


def prepare_video(video_id, source_dir, archive_path, model, device, args):
    sequence_dir = os.path.join(source_dir, 'seq{}'.format(video_id))
    annotation_path = os.path.join(sequence_dir, 'annotations.txt')
    if not os.path.isfile(annotation_path):
        raise FileNotFoundError('Missing {}'.format(annotation_path))

    annotations = parse_annotations(annotation_path)
    tracks = load_tracks_from_archive(archive_path, video_id)
    image_paths = {}
    for image_path in glob.glob(os.path.join(sequence_dir, 'frame*')):
        match = re.search(r'frame(\d+)\.[^.]+$', image_path)
        if match:
            image_paths[int(match.group(1))] = image_path
    if not image_paths:
        raise FileNotFoundError('No frame images found in {}'.format(sequence_dir))

    first_image = Image.open(image_paths[min(image_paths)]).convert('RGB')
    width, height = first_image.size
    frame_size = (height, width)

    video_tracks = {}
    video_person_actions = {}
    video_annotations = {}
    video_joints = {}
    generated_clips = 0
    pose_matches = 0
    pose_assignments = 0

    for clip_start in sorted(annotations):
        annotation_rows = annotations[clip_start]
        missing_frames = [
            clip_start + offset
            for offset in range(CLIP_LENGTH)
            if clip_start + offset not in image_paths
        ]
        if missing_frames:
            print(
                'Skipping seq{} frame {}: incomplete 10-frame clip; missing '
                'image frames {}'.format(
                    video_id, clip_start, missing_frames),
                flush=True)
            continue
        if clip_start not in tracks:
            print(
                'Skipping seq{} frame {}: no ActivityTracks boxes at '
                'annotation frame'.format(video_id, clip_start),
                flush=True)
            continue

        try:
            row_to_target = match_annotations_to_targets(
                annotation_rows, tracks[clip_start], args.annotation_iou)
        except ValueError as error:
            print(
                'Skipping seq{} frame {}: {}'.format(
                    video_id, clip_start, error),
                flush=True)
            continue
        actors = []
        for row_index, (box, raw_action) in enumerate(annotation_rows):
            if raw_action not in PERSON_LABELS:
                person_label = -1
            else:
                person_label = PERSON_LABELS[raw_action]
            target_id = row_to_target[row_index]
            actors.append((row_index, target_id, box, raw_action, person_label))

        if len(actors) > NUM_PERSONS:
            actors = sorted(
                actors,
                key=lambda actor: (
                    -((actor[2][2] - actor[2][0]) *
                      (actor[2][3] - actor[2][1])),
                    actor[0],
                ),
            )[:NUM_PERSONS]
            actors.sort(key=lambda actor: actor[0])

        group_counts = Counter(
            GROUP_LABELS[actor[3]]
            for actor in actors
            if actor[3] in GROUP_LABELS
        )
        if not group_counts:
            raise ValueError(
                'No supported group activity at video {} frame {}'.format(
                    video_id, clip_start))
        group_label = group_counts.most_common(1)[0][0]

        actions = [actor[4] for actor in actors]
        annotation_boxes = [
            normalized_box(actor[2], width, height)
            for actor in actors
        ]
        annotation_item = {
            'frame_id': clip_start,
            'group_activity': group_label,
            'actions': actions,
            'bboxes': [tuple(box) for box in annotation_boxes],
        }

        clip_key = (video_id, clip_start)
        clip_tracks = {}
        clip_person_actions = {}
        clip_joints = {}
        target_ids = [actor[1] for actor in actors]

        for offset in range(CLIP_LENGTH):
            actual_frame = clip_start + offset
            local_frame = offset + 1
            targets_this_frame = tracks.get(actual_frame, {})
            actor_boxes = [
                targets_this_frame.get(target_id)
                for target_id in target_ids
            ]

            frame_boxes = []
            for box in actor_boxes:
                if box is None:
                    frame_boxes.append([0.0, 0.0, 0.0, 0.0])
                else:
                    frame_boxes.append(normalized_box(box, width, height))
            frame_boxes.extend(
                [[0.0, 0.0, 0.0, 0.0]] * (NUM_PERSONS - len(frame_boxes)))
            clip_tracks[local_frame] = frame_boxes

            labels = np.full((NUM_PERSONS, 1), -1, dtype=np.int64)
            for actor_index, actor in enumerate(actors):
                labels[actor_index, 0] = actor[4]
            clip_person_actions[local_frame] = labels

            image = Image.open(image_paths[actual_frame]).convert('RGB')
            if image.size != (width, height):
                raise ValueError(
                    'Inconsistent image size in seq{}: expected {}, got {} '
                    'at frame {}'.format(
                        video_id, (width, height), image.size, actual_frame))
            detections = infer_keypoints(
                model, image, device, args.detection_threshold,
                args.keypoint_threshold)
            matched_joints = associate_keypoints(
                actor_boxes, detections, args.pose_iou)
            pose_matches += len(matched_joints)
            pose_assignments += len(actors)
            frame_joints = np.zeros(
                (NUM_PERSONS, NUM_KEYPOINTS, 3), dtype=np.float64)
            for actor_index, joints in matched_joints.items():
                frame_joints[actor_index] = joints
            for joint_id in range(NUM_KEYPOINTS):
                frame_joints[len(actors):, joint_id, 2] = joint_id
            clip_joints[local_frame] = frame_joints

        video_tracks[clip_key] = clip_tracks
        video_person_actions[clip_key] = clip_person_actions
        video_annotations[clip_start] = annotation_item
        video_joints[clip_start] = clip_joints
        generated_clips += 1

    if generated_clips == 0:
        raise ValueError('No complete 10-frame clips found in seq{}'.format(video_id))
    return (
        video_tracks,
        video_person_actions,
        video_annotations,
        video_joints,
        frame_size,
        pose_matches,
        pose_assignments,
    )


def copy_original_dataset(source_root, output_root):
    required_files = (
        'annotations.pkl',
        'tracks_normalized.pkl',
        'tracks_normalized_with_person_action_label.pkl',
    )
    for name in required_files:
        path = os.path.join(source_root, name)
        if not os.path.isfile(path):
            raise FileNotFoundError('Missing original dataset file: {}'.format(path))
    joints_path = os.path.join(source_root, 'joints')
    if not os.path.isdir(joints_path):
        raise FileNotFoundError('Missing original joints directory: {}'.format(joints_path))
    if os.path.exists(output_root):
        raise FileExistsError(
            'Output directory already exists; choose a new path: {}'.format(
                output_root))

    os.makedirs(os.path.dirname(os.path.abspath(output_root)), exist_ok=True)
    os.makedirs(output_root)
    for name in required_files:
        shutil.copy2(os.path.join(source_root, name), output_root)
    shutil.copytree(joints_path, os.path.join(output_root, 'joints'))


def main():
    parser = argparse.ArgumentParser(
        description='Build an isolated prepared dataset for augmented CAD.')
    parser.add_argument('--source-root', required=True,
                        help='Original prepared 44-video dataset root.')
    parser.add_argument('--extended-source', required=True,
                        help='Directory containing extracted seq45-seq72.')
    parser.add_argument('--trajectory-archive', required=True,
                        help='Path to Stanford ActivityTracks.tar.gz.')
    parser.add_argument('--output-root', required=True,
                        help='New output directory; it must not already exist.')
    parser.add_argument('--first-video', type=int, default=45)
    parser.add_argument('--last-video', type=int, default=72)
    parser.add_argument('--annotation-iou', type=float, default=0.1)
    parser.add_argument('--pose-iou', type=float, default=0.05)
    parser.add_argument('--detection-threshold', type=float, default=0.3)
    parser.add_argument('--keypoint-threshold', type=float, default=0.05)
    parser.add_argument('--min-pose-match-rate', type=float, default=0.7)
    args = parser.parse_args()

    if args.first_video != 45 or args.last_video != 72:
        parser.error('This converter currently supports CAD v2 videos 45-72.')
    if not 0.0 <= args.annotation_iou <= 1.0:
        parser.error('--annotation-iou must be between 0 and 1.')
    if not 0.0 <= args.pose_iou <= 1.0:
        parser.error('--pose-iou must be between 0 and 1.')
    if not 0.0 <= args.min_pose_match_rate <= 1.0:
        parser.error('--min-pose-match-rate must be between 0 and 1.')

    staging_root = args.output_root + '.building'
    if os.path.exists(args.output_root) or os.path.exists(staging_root):
        parser.error(
            'Output or staging directory already exists; choose a new output '
            'path: {}'.format(args.output_root))
    copy_original_dataset(args.source_root, staging_root)
    with open(os.path.join(staging_root, 'annotations.pkl'), 'rb') as file:
        all_annotations = pickle.load(file)
    with open(os.path.join(staging_root, 'tracks_normalized.pkl'), 'rb') as file:
        all_tracks = pickle.load(file)
    with open(os.path.join(
            staging_root, 'tracks_normalized_with_person_action_label.pkl'),
            'rb') as file:
        all_person_actions = pickle.load(file)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = keypointrcnn_resnet50_fpn(pretrained=True).to(device).eval()
    frame_sizes = {}

    joints_root = os.path.join(staging_root, 'joints')
    for video_id in range(args.first_video, args.last_video + 1):
        print('Preparing seq{}...'.format(video_id), flush=True)
        (tracks, person_actions, annotations, joints, frame_size,
         pose_matches, pose_assignments) = prepare_video(
            video_id, args.extended_source, args.trajectory_archive,
            model, device, args)
        frame_sizes[str(video_id)] = frame_size
        for key, value in tracks.items():
            all_tracks[key] = value
        for key, value in person_actions.items():
            all_person_actions[key] = value
        all_annotations[video_id] = annotations

        video_joints_dir = os.path.join(joints_root, str(video_id))
        os.makedirs(video_joints_dir, exist_ok=True)
        for clip_start, joint_data in joints.items():
            path = os.path.join(
                video_joints_dir, '{}.pickle'.format(clip_start))
            with open(path, 'wb') as file:
                pickle.dump(
                    joint_data, file, protocol=pickle.HIGHEST_PROTOCOL)

        coverage = 100.0 * pose_matches / max(1, pose_assignments)
        print('  {} clips; pose/track matches: {}/{} ({:.1f}%)'.format(
            len(annotations), pose_matches, pose_assignments, coverage),
            flush=True)
        if coverage / 100.0 < args.min_pose_match_rate:
            print(
                '  WARNING: pose/track match rate is below {:.0f}%; inspect '
                'this sequence before training.'.format(
                    args.min_pose_match_rate * 100.0),
                flush=True)

    for name, value in (
        ('annotations.pkl', all_annotations),
        ('tracks_normalized.pkl', all_tracks),
        ('tracks_normalized_with_person_action_label.pkl', all_person_actions),
    ):
        with open(os.path.join(staging_root, name), 'wb') as file:
            pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(staging_root, 'frame_sizes.json'), 'w') as file:
        json.dump(frame_sizes, file, indent=2)
        file.write('\n')
    group_counts = Counter(
        item['group_activity']
        for clips in all_annotations.values()
        for item in clips.values()
    )
    print('Group-label counts in merged dataset: {}'.format(
        dict(sorted(group_counts.items()))))
    os.replace(staging_root, args.output_root)
    print('Prepared extended dataset at {}'.format(args.output_root))


if __name__ == '__main__':
    main()
