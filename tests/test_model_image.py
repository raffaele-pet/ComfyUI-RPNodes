import sys
import unittest
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).parents[1]))
try:
    import comfy_api.latest
except ModuleNotFoundError:
    raise unittest.SkipTest("Model image tests require the ComfyUI Python environment")

from image_sizing_and_resizing.image_size import area_dimensions
from image_sizing_and_resizing.model_image import (
    CATALOG,
    GRIDS,
    RPModelImageResize,
    RPModelImageSize,
    model_resolution,
    model_resize_dimensions,
    preset_label,
)


class ModelImageTests(unittest.TestCase):
    def test_every_preset_respects_its_model_grid(self):
        self.assertEqual(CATALOG.keys(), GRIDS.keys())
        for model, tiers in CATALOG.items():
            grid = GRIDS[model]
            for rows in tiers.values():
                for row in rows:
                    self.assertGreaterEqual(row["width"], grid)
                    self.assertGreaterEqual(row["height"], grid)
                    self.assertEqual((row["width"] % grid, row["height"] % grid), (0, 0))

    def test_catalog_uses_corrected_official_z_image_portrait(self):
        model = "Z-Image-Turbo"
        tier = next(iter(CATALOG[model]))
        row = next(row for row in CATALOG[model][tier] if row["ratio"] == "3:7")
        result = RPModelImageSize.execute({
            "model": model, "resolution": {"resolution": tier, "dimensions": preset_label(row)},
        }).result
        self.assertEqual(result[:2], (576, 1344))

    def test_resize_uses_source_ratio_and_model_specific_budget_and_grid(self):
        image = torch.zeros((1, 66, 100, 3))
        mask = torch.zeros((1, 66, 100))
        tier = "1 MP ~ 1K (1024 × 1024)"
        output, width, height, _, resized_mask, megapixels = RPModelImageResize.execute(
            {"model": "Qwen-Image-2.1", "resolution": tier}, "nearest-exact", image=image, mask=mask,
        ).result
        self.assertEqual((width, height), (1248, 832))
        self.assertEqual(tuple(output.shape[1:3]), tuple(resized_mask.shape[1:3]))
        self.assertEqual(megapixels, 1.0)
        for tier, expected in zip(CATALOG["MOSS-Image (Base / SFT)"], (0.25, 1, 1.5, 2, 4)):
            self.assertEqual(model_resolution("MOSS-Image (Base / SFT)", tier)[2], expected)

    def test_flux3_canvas_remains_stable_through_reference_resize(self):
        for width, height in ((1568, 672), (672, 1568), (1330, 1000), (913, 1137)):
            target = model_resize_dimensions("FLUX.3 Klein", width, height, 1.0)
            round_trip = tuple(round(side) // 16 * 16 for side in area_dimensions(*target, 1.0))
            self.assertEqual(target, round_trip)

    def test_krea_long_side_limit_preserves_shape_and_grid(self):
        self.assertEqual(model_resize_dimensions("Krea 2", 1600, 900, 4.0), (2048, 1152))
