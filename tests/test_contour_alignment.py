import asyncio
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from image_sizing_and_resizing.contour_alignment import (
    contour_raster, refine_contours, sample_curves, trace_contours,
)
from image_sizing_and_resizing.dense_grid_align import warp_image


class ContourAlignmentTests(unittest.TestCase):
    def test_subpixel_curves_include_thin_chromatic_boundaries(self):
        a = np.full((80, 120, 3), [0.4, 0.31, 0.2], np.float32)
        b = np.array([0.2, 0.366, 0.36], np.float32)
        a[20:58, 41:44] = b
        curves = trace_contours(a, 0.012, 0.25, 2.5, (0, 0, 120, 80))
        points, _ = sample_curves(curves, 1.0)
        straight = points[(points[:, 1] > 25) & (points[:, 1] < 53), 0]
        self.assertTrue(np.any((straight > 40) & (straight < 41)))
        self.assertTrue(np.any((straight > 43) & (straight < 44)))
        self.assertGreater(contour_raster(curves, a.shape[:2])[30:45, 39:46].max(), 0.5)

    def test_local_curve_warp_improves_small_detail_and_preserves_distant_pixels(self):
        original = np.full((150, 150, 3), 0.17, np.float32)
        outline = np.array([[61, 56], [73, 57], [70, 68], [75, 79], [61, 84], [58, 72]], np.int32)
        cv2.fillPoly(original, [outline], (0.64, 0.45, 0.27), cv2.LINE_AA)
        cv2.line(original, (62, 59), (67, 70), (0.9, 0.78, 0.65), 1, cv2.LINE_AA)
        cv2.circle(original, (66, 77), 2, (0.24, 0.44, 0.64), -1, cv2.LINE_AA)
        y, x = np.mgrid[:150, :150].astype(np.float32)
        move = np.exp(-((x - 66) ** 2 + (y - 70) ** 2) / 600)
        edited = cv2.remap(original, x - 3.1 * move, y + 2.3 * move, cv2.INTER_CUBIC)
        edited = np.clip(edited * 1.14 + 0.04, 0, 1)
        curves_a, curves_b = [trace_contours(img, 0.012, 0.25, 2.5, (0, 0, 150, 150))
                              for img in (original, edited)]
        zero = np.zeros((*original.shape[:2], 2), np.float32)
        protection = np.zeros(original.shape[:2], np.float32)
        field, accepted = refine_contours(original, edited, curves_a, curves_b, zero, protection,
                                          8, 12, 1, 24, 0.55)
        aligned = warp_image(edited, field)
        target = original * 1.14 + 0.04
        roi = (slice(51, 90), slice(52, 83))
        initial_error = np.abs(edited[roi] - target[roi]).mean()
        aligned_error = np.abs(aligned[roi] - target[roi]).mean()
        self.assertGreater(accepted, 20)
        self.assertLess(aligned_error, 0.72 * initial_error)
        np.testing.assert_array_equal(aligned[:25], edited[:25])

    def test_blank_or_identical_images_add_no_motion(self):
        blank = np.full((70, 90, 3), 0.3, np.float32)
        curves = trace_contours(blank, 0.012, 0.25, 2.5, (5, 5, 80, 65))
        self.assertEqual(curves.shape, (0, 4, 2))
        field = np.zeros((70, 90, 2), np.float32)
        result, accepted = refine_contours(blank, blank, curves, curves, field, field[..., 0],
                                           8, 12, 1, 24, 0.55)
        self.assertEqual(accepted, 0)
        np.testing.assert_array_equal(result, field)

    def test_shared_layout_and_optional_edited_curves_work_with_the_executor(self):
        try:
            import comfy_api.latest
        except ModuleNotFoundError:
            self.skipTest("ComfyUI Python environment is required")
        import execution
        from image_sizing_and_resizing.tile_alignment_experimental import (
            RPTileMergeAdvancedExperimental, RPTileSplitExperimental,
        )

        cv2.setNumThreads(2)
        torch.set_num_threads(2)
        split = RPTileSplitExperimental.execute
        _, context, reference, _, curves, _ = split(torch.full((1, 24, 31, 3), 0.3), "4", "nearest-exact").result
        edited, aligned_context, *_ = split(torch.full((1, 48, 62, 3), 0.3), "6", "nearest-exact",
                                           layout_from=context).result
        self.assertEqual(len(edited), 4)
        self.assertEqual(aligned_context["positions"], context["positions"])
        settings = dict(color_method="reinhard_lab", tile_color_strength=0, global_color_strength=0,
                        alignment_strength=1, grid_spacing=16, max_shift=96, anchor_tolerance=1,
                        seam_feather=0, rigidity=0.5, minimum_match=0.55, contour_strength=1,
                        contour_search=9, contour_influence=12, preview_tile=1)
        inputs = {key: [value] for key, value in settings.items()}
        inputs.update(tiles=edited, tile_context=[context], original_contours=[curves])
        node = RPTileMergeAdvancedExperimental
        node.VALIDATE_CLASS()
        results = asyncio.run(execution._async_map_node_over_list(
            "rp-contours", "merge", node, inputs, "execute", v3_data={}))
        outputs, _, _ = execution.get_output_from_returns(results, node)
        self.assertEqual(len(results), 1)
        self.assertEqual(len(outputs[1]), 4)
        torch.testing.assert_close(outputs[0][0], reference, rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(outputs[6][0]).item(), 0)


if __name__ == "__main__":
    unittest.main()
