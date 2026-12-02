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

from image_sizing_and_resizing.load_image_regions import read_regions
from image_sizing_and_resizing.masked_regions import Box, LabeledBox, ManualBox, RPMaskedRegionPaste, crop_masked_regions, paste_masked_regions
from image_sizing_and_resizing.region_prompts import PromptBoxes, RPRegionBoxes, RPRegionPrompts, RPVisualText, caption_instruction, detail_boxes, observations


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
        prompts, audit = RPRegionPrompts.execute(images, [PromptBoxes(first), PromptBoxes(second)], captions,
                                                ["Restore the reference"], ["Compact JSON"]).result
        self.assertIn("brass dial", prompts[0])
        self.assertIn("black lever", prompts[0])
        self.assertNotIn("blue seam", prompts[0])
        self.assertIn("blue seam", prompts[1])
        self.assertIn("Region 2", audit)
        self.assertEqual(json.loads(prompts[1])["canvas_settings"]["aspect_ratio"], "56:45, 112 × 90 px")

    def test_manual_boxes_keep_exact_footprints_and_order_when_they_overlap(self):
        state = json.dumps({"version": 1, "images": {"input/folder/photo.png": [
            {"box": [0.1, 0.2, 0.6, 0.7], "label": "number 45"},
            {"box": [0.4, 0.4, 0.9, 0.8], "annotations": [{"x": 0.25, "y": 0.8, "text": "Quadrante «é»"}]},
        ]}})
        regions = read_regions(state, "folder\\photo.png", 20, 10)
        self.assertEqual(regions, (ManualBox(((2, 2), (12, 2), (12, 7), (2, 7)), "number 45"),
                                   ManualBox(((8, 4), (18, 4), (18, 8), (8, 8)), "Quadrante «é»")))
        self.assertEqual(read_regions(state, "other/photo.png", 20, 10), ())
        source = torch.zeros((1, 10, 20, 3))
        crops, _, bounds, context = crop_masked_regions(source, torch.zeros((1, 64, 64)), 0.25, 256, regions)
        self.assertEqual([box.label for box in bounds], [item.label for item in regions])
        expected = source.clone()
        expected[:, 2:7, 2:12] = 0.4
        expected[:, 4:8, 8:18] = 0.8
        edits = [torch.full_like(crops[0], 0.4), torch.full_like(crops[1], 0.8)]
        result = paste_masked_regions(source, context, edits, 0)
        torch.testing.assert_close(result, expected, atol=1e-6, rtol=0)

    def test_polygon_edges_follow_output_pixel_centers_and_feather_inward(self):
        state = json.dumps({"version": 1, "images": {"input/photo.png": [
            {"points": [[.1, .1], [.5, .1], [.7, .7], [.1, .7]], "label": "display"},
        ]}})
        manual = read_regions(state, "photo.png", 20, 20)
        source = torch.rand((1, 20, 20, 3))
        crops, _, _, context = crop_masked_regions(source, torch.zeros((1, 64, 64)), 0.25, 256, manual)
        background = torch.zeros((1, 47, 73, 3))
        y, x = torch.meshgrid((torch.arange(47) + .5) * 20 / 47, (torch.arange(73) + .5) * 20 / 73, indexing="ij")
        inside = (x >= 2) & (y >= 2) & (y < 14) & (x < 10 + (y - 2) / 3)
        edits = [torch.ones_like(crops[0])]
        hard = paste_masked_regions(background, context, edits, 0)
        soft = paste_masked_regions(background, context, edits, 6)
        self.assertTrue(torch.equal(hard[0, :, :, 0] > 0, inside))
        self.assertTrue(torch.equal(soft[0][~inside], background[0][~inside]))
        self.assertTrue(torch.any((soft > 0) & (soft < 1)))
        self.assertEqual(soft.max().item(), 1)

    def test_subject_context_preserves_automatic_captioning_and_layer_geometry(self):
        source = torch.zeros((1, 64, 96, 3))
        grounding = '[{"bbox_2d":[260,300,480,500],"label":"dial"},{"bbox_2d":[500,400,700,600],"label":"lever"}]'
        selection = Box(24, 16, 72, 48)
        manual = LabeledBox(selection, 'pannello «é»')
        crops, requests, layout, _ = RPRegionBoxes.execute(source, grounding, 7, manual).result
        _, plain_requests, plain_layout, _ = RPRegionBoxes.execute(source, grounding, 7, selection).result
        self.assertEqual(len(crops), 2)
        self.assertEqual(requests, plain_requests)
        self.assertEqual(layout.details, plain_layout.details)
        captions = ['{"appearance":"black dial"}', '{"appearance":"metal lever"}']
        prompts, _ = RPRegionPrompts.execute([source, source], [layout, plain_layout], captions * 2,
                                            ["Restore the reference"], ["Compact JSON"]).result
        labeled, plain = (json.loads(prompt)["layers"] for prompt in prompts)
        self.assertEqual(labeled[1:], plain[1:])
        self.assertIn(manual.label, labeled[0]["description"])
        self.assertIn("Do not write those words in the image", labeled[0]["description"])
        self.assertEqual(prompts[0].count(manual.label), 1)

    def test_generic_caption_does_not_suggest_instrument_markings(self):
        instruction = caption_instruction("sneaker")
        self.assertNotIn("radial_ticks", instruction)
        self.assertNotIn("pointer", instruction)
        self.assertEqual(observations('{"marking_patterns":["radial_ticks"]}', "sneaker"), {})
        self.assertIn("radial_ticks", caption_instruction("dial"))
        schema = RPVisualText.define_schema()
        self.assertFalse(next(item for item in schema.inputs if item.id == "image").optional)

    def test_source_reference_keeps_local_detail_and_rejects_broad_replacements(self):
        source = torch.full((1, 128, 128, 3), 0.4)
        mask = torch.ones((1, 128, 128))
        crops, _, _, context = crop_masked_regions(source, mask, 0, 256)
        edit = crops[0].clone()
        edit[:, 20:100, 25:100] = 0.85
        edit[:, 155:220, 100:180:2] += 0.10
        edit[:, 155:220, 101:180:2] -= 0.10
        background = torch.full_like(edit, 0.40)
        result = paste_masked_regions(background, context, [edit], 0, crops)
        unguarded = paste_masked_regions(background, context, [edit], 0)
        self.assertTrue(torch.equal(result[:, 35:85, 40:85], background[:, 35:85, 40:85]))
        detail = torch.std(result[:, 160:210, 105:175]).item()
        unguarded_detail = torch.std(unguarded[:, 160:210, 105:175]).item()
        self.assertGreater(detail, 0.7 * unguarded_detail)


if __name__ == "__main__":
    unittest.main()
