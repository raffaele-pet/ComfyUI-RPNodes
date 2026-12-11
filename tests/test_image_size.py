import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parents[1]))
try:
    import comfy_api.latest
except ModuleNotFoundError:
    raise unittest.SkipTest("Image sizing tests require the ComfyUI Python environment")

from comfy_extras.nodes_resolution import ASPECT_RATIOS, ResolutionSelector

from image_sizing_and_resizing.image_size import RPImageSize


class ImageSizeTests(unittest.TestCase):
    def test_native_presets_match_resolution_selector(self):
        for ratio in ASPECT_RATIOS:
            for grid in (1, 2, 8, 16, 32):
                with self.subTest(ratio=ratio, multiple=grid):
                    result = RPImageSize.execute(ratio, 1.0, str(grid)).result
                    self.assertEqual(result[:2], ResolutionSelector.execute(ratio, 1.0, grid).result)

    def test_actual_ratio_and_budget_are_distinct_values(self):
        self.assertEqual(
            RPImageSize.execute("9:16 (Portrait Widescreen)", 1.0, "32").result,
            (768, 1376, "24:43", 1.0),
        )

    def test_migrated_portrait_can_keep_exact_dimensions(self):
        result = RPImageSize.execute("7:9 (Portrait Classic)", 0.98, "16").result
        self.assertEqual(result, (896, 1152, "7:9", 0.98))
