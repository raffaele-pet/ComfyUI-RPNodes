import base64
import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

try:
    from comfy.ldm.sam3.tracker import pack_masks
except ModuleNotFoundError:
    raise unittest.SkipTest("Selection tests require ComfyUI with SAM 3.1")

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo.parent))
sv = importlib.import_module(f"{repo.name}.video_conditioning.selective_video")


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.mask = torch.zeros((8, 8), dtype=torch.bool)
        self.mask[2:6, 2:6] = True
        self.track = (0, pack_masks(self.mask.expand(4, -1, -1)))
        self.seed = sv.encode_mask(self.mask)
        self.part = dict(text="person", threshold=0.5, frame=0, seed=self.seed)
        self.local = dict(self.part, frame=2, local=True)

    def card(self, *parts, **settings):
        group = dict(name="PERSON", parts=list(parts), color="#ff0000", expand=0, **settings)
        return sv.parse_groups({"selections": [group], "video": "test.mp4"}, "test.mp4", 4)[0]

    def test_local_detections_keep_the_same_sam_cache_key(self):
        first = self.card(self.part)
        extra = self.card(self.local)
        with patch.object(sv, "track_parts", return_value=[self.track]) as tracker, \
                patch.object(sv, "TRACK_CACHE", sv.OrderedDict()):
            ticket, _ = sv.base_tracks("test", [first], None)
            changed = self.card(self.part, self.local)
            reused, tracks = sv.base_tracks("test", [changed, extra], None)
            self.assertEqual(ticket, reused)
            tracker.assert_called_once()
            self.assertIsNone(tracks[1][1])
            self.assertIsNone(sv.selection_mask(tracks[1], extra, [0, 1], (8, 8), (8, 8)))
            mask = sv.selection_mask(tracks[1], extra, [1, 2, 2, 3], (8, 8), (8, 8))
            self.assertEqual(mask.sum((1, 2)).tolist(), [0, 16, 16, 0])

    def test_same_color_overlap_is_tinted_once_without_changing_binary_masks(self):
        groups = [self.card(self.part, preprocessor="none"), self.card(self.local)]
        images = torch.zeros((4, 8, 8, 3))
        masks = sv.apply_selections(images, groups, [self.track, (0, None)], range(4),
                                    (8, 8), artwork={}, check=lambda: None)
        self.assertTrue(torch.equal(masks.bool(), self.mask.expand(4, -1, -1)))
        self.assertTrue(torch.equal(images[..., 0], masks * 0.75))
        self.assertFalse(images[..., 1:].any())

    def test_paint_overrides_expansion_and_hole_fill_only_on_the_edited_frame(self):
        pixels = np.zeros((8, 8, 4), dtype=np.uint8)
        pixels[3, 3] = [0, 0, 0, 255]
        pixels[0, 0] = 255
        brush = base64.b64encode(sv.encoded_image(pixels, "PNG")).decode()
        edit = dict(self.local, brush=brush)
        group = self.card(self.part, edit)
        group["expand"] = 1
        mask = sv.selection_mask(self.track, group, range(4), (8, 8), (8, 8))
        self.assertEqual(mask[:, 3, 3].tolist(), [True, True, False, True])
        self.assertEqual(mask[:, 0, 0].tolist(), [False, False, True, False])
        self.assertTrue(mask[:, 1, 1].all())

    def test_manual_seed_takes_over_its_interval_when_retracking(self):
        brush = dict(self.part, frame=3, brush=self.seed)
        group = self.card(self.part, dict(self.part, frame=3), brush)
        with patch.object(sv, "track_parts", return_value=[self.track, self.track]) as tracker, \
                patch.object(sv, "TRACK_CACHE", sv.OrderedDict()):
            sv.base_tracks("test", [group], None)
            parts = tracker.call_args.args[1]
            self.assertEqual([(p["start"], p["end"]) for p in parts], [(0, 1), (2, 3)])
            self.assertIn("brush", parts[1])

    def test_legacy_opacity_and_missing_mask(self):
        legacy = self.card(self.part, preprocessor="segmentation", segmentation_opacity=0)
        self.assertEqual(legacy["segmentation_opacity"], 0)
        with self.assertRaisesRegex(ValueError, "Missing mask"):
            self.card({k: v for k, v in self.local.items() if k != "seed"})
