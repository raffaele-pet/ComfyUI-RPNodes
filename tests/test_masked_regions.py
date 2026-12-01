import json
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[1]))

try:
    import comfy_api.latest
except ModuleNotFoundError:
    raise unittest.SkipTest("Masked region tests require the ComfyUI Python environment")

from image_sizing_and_resizing.masked_regions import Box, RPMaskedRegionPaste, crop_masked_regions, paste_masked_regions
from image_sizing_and_resizing.region_prompts import RPRegionPrompts, detail_boxes


class MaskedRegionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_components_are_pasted_in_order_at_fractional_output_size(self):
        source = torch.rand((1, 21, 31, 3))
        mask = torch.zeros((1, 21, 31))
        mask[0, 3:8, 24:30] = 1
        mask[0, 14:20, 1:8] = 1
        mask[0, 15:18, 3:5] = 0
        crops, analysis, bounds, context = crop_masked_regions(source, mask, 0.25, 256)
        self.assertEqual(len(crops), 2)
        self.assertTrue(all(crop.shape[1] % 32 == crop.shape[2] % 32 == 0 for crop in crops))
        self.assertEqual(len(analysis), len(bounds))
        self.assertTrue(all(box.width > 0 and box.height > 0 for box in bounds))
        base = torch.zeros((1, 47, 73, 3))
        edits = [torch.full_like(crops[0], 0.8), torch.full_like(crops[1], 0.3)]
        output = paste_masked_regions(base, context, edits, 0)
        support = F.interpolate(mask[:, None], size=(47, 73), mode="nearest-exact")[:, 0] > 0
        self.assertTrue(torch.equal(output[~support], base[~support]))
        self.assertTrue(torch.all(output[support] > 0))
        self.assertAlmostEqual(output[0, 12, 63, 0].item(), 0.8, places=5)
        self.assertAlmostEqual(output[0, 41, 13, 0].item(), 0.3, places=5)

    def test_soft_mask_keeps_its_values_and_full_opacity_feather_stays_inside(self):
        source = torch.zeros((1, 16, 16, 3))
        mask = torch.zeros((1, 16, 16))
        mask[0, 3:13, 2:14] = 0.5
        crops, _, _, context = crop_masked_regions(source, mask, 0, 256)
        edit = [torch.ones_like(crops[0])]
        result = paste_masked_regions(source, context, edit, 4)
        self.assertTrue(torch.equal(result[mask == 0], source[mask == 0]))
        self.assertLess(result[0, 3, 5, 0], result[0, 8, 5, 0])
        self.assertAlmostEqual(result[0, 8, 5, 0].item(), 0.5, places=5)

    def test_empty_load_image_mask_does_not_request_edits(self):
        source = torch.rand((1, 11, 18, 3))
        crops, analysis, bounds, context = crop_masked_regions(source, torch.zeros((1, 64, 64)), 0.25, 256)
        self.assertEqual((crops, analysis, bounds), ([], [], []))
        self.assertEqual(RPMaskedRegionPaste.check_lazy_status([source], [context], [None], [8]), [])
        self.assertIs(paste_masked_regions(source, context, [None], 8), source)

    def test_regions_keep_batch_indices(self):
        source = torch.zeros((2, 13, 17, 3))
        masks = torch.zeros((2, 13, 17))
        masks[0, 4:8, 3:6] = 1
        masks[1, 6:10, 7:11] = 1
        crops, _, _, context = crop_masked_regions(source, masks, 0.25, 256)
        patches = [torch.ones_like(crops[0]), torch.full_like(crops[1], 0.4)]
        result = paste_masked_regions(source, context, patches, 0)
        torch.testing.assert_close(result[masks == 0], source[masks == 0], atol=0, rtol=0)
        self.assertAlmostEqual(result[0, 6, 4, 0].item(), 1)
        self.assertAlmostEqual(result[1, 8, 9, 0].item(), 0.4, places=6)

    def test_prompt_groups_and_bounds(self):
        selection = Box(24, 16, 72, 48)
        grounding = '[{"bbox_2d":[100,150,510,550],"label":"dial"},{"bbox_2d":[420,250,890,790],"label":"lever"}]'
        first = detail_boxes(96, 64, grounding, 7, selection)
        self.assertEqual(first[0].box, Box(24, 16, 49, 35))
        self.assertEqual(first[1].box, Box(40, 16, 72, 48))
        second = detail_boxes(112, 90, '[]', 7, Box(9, 10, 19, 20))
        images = [torch.zeros((1, 64, 96, 3)), torch.zeros((1, 90, 112, 3))]
        captions = [json.dumps({"appearance": text}) for text in ["brass dial", "black lever", "blue seam"]]
        prompts, audit = RPRegionPrompts.execute(images, [first, second], captions, ["Restore the reference"], ["Compact JSON"]).result
        self.assertIn("brass dial", prompts[0])
        self.assertIn("black lever", prompts[0])
        self.assertNotIn("blue seam", prompts[0])
        self.assertIn("blue seam", prompts[1])
        self.assertIn("Region 2", audit)
        self.assertEqual(json.loads(prompts[1])["canvas_settings"]["aspect_ratio"], "56:45, 112 × 90 px")


if __name__ == "__main__":
    unittest.main()
