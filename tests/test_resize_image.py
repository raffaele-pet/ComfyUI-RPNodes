import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).parents[1]))
try:
    import comfy_api.latest
except ModuleNotFoundError:
    raise unittest.SkipTest("Resize integration tests require the ComfyUI Python environment")

from comfy_extras.nodes_post_processing import scale_to_multiple_cover, scale_to_multiple_stretch

from image_sizing_and_resizing.resize_image import RPResizeImage


class ResizeImageTests(unittest.TestCase):
    def test_stretch_to_multiple_matches_native_for_image_and_mask(self):
        for width, height, multiple, expected in (
            (1000, 666, 32, (992, 640)),
            (64, 96, 32, (64, 96)),
            (20, 77, 32, (32, 64)),
            (15, 17, 1, (15, 17)),
        ):
            with self.subTest(width=width, height=height, multiple=multiple):
                mask = torch.arange(width * height, dtype=torch.float32).reshape(1, height, width) % 2
                image = mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                resized, out_width, out_height, out_mask = RPResizeImage.execute(
                    image, {"resize_type": "stretch to multiple"}, "nearest-exact", str(multiple), "cpu", mask
                ).result

                self.assertEqual((out_width, out_height), expected)
                torch.testing.assert_close(resized, scale_to_multiple_stretch(image, multiple, "nearest-exact"))
                torch.testing.assert_close(out_mask, scale_to_multiple_stretch(mask, multiple, "nearest-exact"))

    def test_scale_by_factor_still_rounds_to_nearest_multiple(self):
        result = RPResizeImage.execute(
            torch.zeros((1, 60, 53, 3)), {"resize_type": "scale by factor", "factor": 1.0},
            "nearest-exact", "32", "cpu"
        ).result
        self.assertEqual(result[1:3], (64, 64))

    def test_scale_to_multiple_matches_native_center_crop(self):
        for width, height in ((100, 70), (70, 100), (20, 77)):
            with self.subTest(width=width, height=height):
                mask = torch.linspace(0, 1, width * height).reshape(1, height, width)
                image = mask.unsqueeze(-1).expand(-1, -1, -1, 3)
                resized, out_width, out_height, out_mask = RPResizeImage.execute(
                    image, {"resize_type": "scale to multiple"}, "nearest-exact", "32", "cpu", mask
                ).result

                expected_image = scale_to_multiple_cover(image, 32, "nearest-exact")
                self.assertEqual((out_width, out_height), (expected_image.shape[2], expected_image.shape[1]))
                torch.testing.assert_close(resized, expected_image)
                torch.testing.assert_close(out_mask, scale_to_multiple_cover(mask, 32, "nearest-exact"))
