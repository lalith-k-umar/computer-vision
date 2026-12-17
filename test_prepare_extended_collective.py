import io
import os
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from prepare_extended_collective import (
    box_iou,
    match_annotations_to_targets,
    normalized_box,
    parse_annotations,
    parse_track_file,
    prepare_video,
)


class ExtendedCollectivePreparationTests(unittest.TestCase):
    class FakePoseModel:
        def __call__(self, images):
            return [{
                'scores': torch.tensor([0.99]),
                'boxes': torch.tensor([[2.0, 2.0, 22.0, 26.0]]),
                'keypoints': torch.tensor([[
                    [10.0, 12.0, 0.99]
                ] * 17]),
            }]

    def test_parse_annotations_groups_people_by_frame(self):
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as file:
            file.write(
                '001 10 20 30 40 7 3\n'
                '001 15 25 10 20 8 4\n'
                '011 1 2 3 4 5 1\n'
            )
            path = file.name
        try:
            annotations = parse_annotations(path)
        finally:
            os.unlink(path)

        self.assertEqual(list(annotations), [1, 11])
        self.assertEqual(annotations[1][0], ((10.0, 20.0, 40.0, 60.0), 7))
        self.assertEqual(annotations[1][1][1], 8)

    def test_parse_activity_tracks_preserves_target_identity(self):
        tracks = parse_track_file([
            'Total frames 10\n',
            'Number of Targets 1\n',
            'Target 1 (frames from 1 to 2)\n',
            'Bounding Boxes (frame, x, y, width, height)\n',
            '1 10 20 30 40\n',
            '2 11 21 30 40\n',
            '3D Trajetory (frame, x, z, height, pose)\n',
            '1 0.1 0.2 1.7 3\n',
        ])

        self.assertEqual(tracks[1][1], (10.0, 20.0, 40.0, 60.0))
        self.assertEqual(tracks[2][1], (11.0, 21.0, 41.0, 61.0))

    def test_match_annotations_to_targets_uses_box_overlap(self):
        rows = [
            ((0.0, 0.0, 10.0, 10.0), 7),
            ((20.0, 20.0, 30.0, 30.0), 8),
        ]
        target_boxes = {
            4: (1.0, 1.0, 11.0, 11.0),
            9: (21.0, 21.0, 31.0, 31.0),
        }

        self.assertEqual(
            match_annotations_to_targets(rows, target_boxes, 0.1),
            {0: 4, 1: 9},
        )

    def test_match_annotations_to_targets_fails_on_unmatched_person(self):
        rows = [((0.0, 0.0, 10.0, 10.0), 7)]
        with self.assertRaises(ValueError):
            match_annotations_to_targets(rows, {}, 0.1)

    def test_box_iou_and_normalized_box(self):
        self.assertAlmostEqual(
            box_iou((0, 0, 10, 10), (5, 5, 15, 15)), 1.0 / 7.0)
        self.assertEqual(
            normalized_box((10, 20, 50, 60), 100, 100),
            [0.2, 0.1, 0.6, 0.5],
        )

    def test_prepare_video_writes_model_compatible_clip_arrays(self):
        with tempfile.TemporaryDirectory() as root:
            sequence_dir = os.path.join(root, 'seq45')
            os.makedirs(sequence_dir)
            with open(os.path.join(sequence_dir, 'annotations.txt'), 'w') as f:
                f.write(
                    '001 2 2 20 24 7 3\n'
                    '011 25 25 6 6 8 3\n'
                    '021 2 2 20 24 7 3\n'
                    '031 2 2 20 24 7 3\n'
                )
            for frame_id in range(1, 41):
                Image.new('RGB', (32, 32)).save(os.path.join(
                    sequence_dir, 'frame{:04d}.jpg'.format(frame_id)))

            track_text = (
                'Total frames 10\n'
                'Number of Targets 1\n'
                'Target 1 (frames from 1 to 10)\n'
                'Bounding Boxes (frame, x, y, width, height)\n'
            )
            track_text += ''.join(
                '{} 2 2 20 24\n'.format(frame_id)
                for frame_id in range(1, 21))
            archive_path = os.path.join(root, 'ActivityTracks.tar.gz')
            with tarfile.open(archive_path, 'w:gz') as archive:
                payload = track_text.encode('utf-8')
                info = tarfile.TarInfo('tracks/track45.dat')
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

            args = SimpleNamespace(
                annotation_iou=0.1,
                detection_threshold=0.3,
                keypoint_threshold=0.05,
                pose_iou=0.05,
            )
            with patch('builtins.print') as mocked_print:
                tracks, people, annotations, joints, size, matches, assignments = (
                    prepare_video(
                        45, root, archive_path, self.FakePoseModel(),
                        torch.device('cpu'), args))

            self.assertEqual(size, (32, 32))
            self.assertEqual(set(annotations), {1})
            self.assertTrue(any(
                'Skipping seq45 frame 11' in str(call)
                for call in mocked_print.call_args_list))
            self.assertTrue(any(
                'Skipping seq45 frame 21' in str(call)
                for call in mocked_print.call_args_list))
            self.assertTrue(any(
                'Skipping seq45 frame 31: no ActivityTracks boxes' in str(call)
                for call in mocked_print.call_args_list))
            self.assertEqual(annotations[1]['group_activity'], 4)
            self.assertEqual(people[(45, 1)][1][0, 0], 5)
            self.assertEqual(tracks[(45, 1)][1][0], [0.0625, 0.0625, 0.8125, 0.6875])
            self.assertEqual(joints[1][1].shape, (13, 17, 3))
            np.testing.assert_array_equal(joints[1][1][0, 0], [10.0, 12.0, 0.0])
            self.assertEqual((matches, assignments), (10, 10))


if __name__ == '__main__':
    unittest.main()
