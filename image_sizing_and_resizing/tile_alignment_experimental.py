import numpy as np
import torch

from comfy.utils import ProgressBar
from comfy_api.latest import io

from .contour_alignment import contour_raster, refine_contours, trace_contours
from .dense_grid_align import cv2
from .tile_merge_advanced import RPTileMergeAdvanced, merge_advanced
from .tiled_image import RPTileSplit, TILE_SIZE, TileContext, split_tiles


TileContours = io.Custom("RP_TILE_CONTOURS")


def _tile_bounds(context, index):
    left, top, _, _ = context["padding"]
    width, height = context["content_size"]
    x, y = context["positions"][index % len(context["positions"])]
    return (max(0, left - x), max(0, top - y),
            min(TILE_SIZE, left + width - x), min(TILE_SIZE, top + height - y))


def _preview_index(preview_tile, count):
    return min(max(preview_tile, 1), count) - 1


class RPTileSplitExperimental(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        split = RPTileSplit.define_schema()
        return io.Schema(
            node_id="RPTileSplitExperimental", display_name="RP Tile Split Experimental",
            category=split.category,
            description="Split the image and trace subpixel cubic curves from luminance and color boundaries.",
            inputs=split.inputs + [
                io.Float.Input("contour_contrast", default=0.016, min=0.002, max=0.15, step=0.001,
                               tooltip="Minimum local boundary contrast. Lower values capture fainter details and more noise."),
                io.Float.Input("curve_tolerance", default=0.30, min=0.08, max=2.0, step=0.02,
                               tooltip="Cubic curve fitting tolerance in tile pixels."),
                io.Float.Input("min_curve_length", default=2.5, min=1.0, max=24.0, step=0.5),
                io.Int.Input("preview_tile", default=1, min=1, max=4096,
                             tooltip="1-based index in the splitter's output order, including batches."),
                TileContext.Input("layout_from", optional=True,
                                  tooltip="Use the original splitter's exact canvas, tile positions, and content rectangle."),
            ],
            outputs=split.outputs + [
                TileContours.Output(display_name="contours"),
                io.Image.Output(display_name="contour_preview"),
            ],
        )

    @classmethod
    def execute(cls, image, tile_count="12", upscale_method="lanczos", contour_contrast=0.016,
                curve_tolerance=0.30, min_curve_length=2.5, preview_tile=1, layout_from=None):
        tiles, context, reference, layout = split_tiles(image, int(tile_count), upscale_method, layout_from=layout_from)
        settings = (contour_contrast, curve_tolerance, min_curve_length)
        progress = ProgressBar(len(tiles))
        curves = []
        for index, tile in enumerate(tiles):
            pixels = tile[0].detach().to(device="cpu", dtype=torch.float32).numpy()
            curves.append(trace_contours(pixels, *settings, _tile_bounds(context, index)))
            progress.update(1)
        index = _preview_index(preview_tile, len(curves))
        raster = contour_raster(curves[index], (TILE_SIZE, TILE_SIZE))
        preview = torch.from_numpy(raster)[None, ..., None].expand(-1, -1, -1, 3).contiguous()
        return io.NodeOutput(tiles, context, reference, layout, (context, curves, settings), preview)


def _check_layout(context, contours):
    geometry = ("positions", "padding", "content_size", "batch_size")
    other = contours[0]
    if any(context[key] != other[key] for key in geometry):
        raise ValueError("RP Tile Merge Advanced Experimental: use the original tile_context as layout_from on the edited splitter.")


class RPTileMergeAdvancedExperimental(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        merge = RPTileMergeAdvanced.define_schema()
        return io.Schema(
            node_id="RPTileMergeAdvancedExperimental", display_name="RP Tile Merge Advanced Experimental",
            category=merge.category, is_input_list=True,
            description="Refine the Advanced Merge warp with matched cubic contours before composing edited tiles.",
            inputs=merge.inputs[:2] + [
                TileContours.Input("original_contours"),
                TileContours.Input("edited_contours", optional=True,
                                   tooltip="Connect the edited splitter's contours or trace the received tiles during merge."),
            ] + merge.inputs[2:] + [
                io.Float.Input("contour_strength", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Amount of local contour correction added to the existing elastic grid."),
                io.Int.Input("contour_search", default=9, min=2, max=24,
                             tooltip="Search radius in tile pixels around the location predicted by the elastic grid."),
                io.Int.Input("contour_influence", default=12, min=3, max=48,
                             tooltip="Maximum influence in tile pixels around a matched part of a curve."),
                io.Int.Input("preview_tile", default=1, min=1, max=4096),
            ],
            outputs=merge.outputs + [io.Image.Output(display_name="contour_overlay")],
        )

    @classmethod
    def execute(cls, tiles, tile_context, original_contours, color_method, tile_color_strength, global_color_strength,
                alignment_strength, grid_spacing, max_shift, anchor_tolerance, seam_feather, rigidity, minimum_match,
                contour_strength, contour_search, contour_influence, preview_tile, edited_contours=None):
        if len(tile_context) != 1 or len(original_contours) != 1 or (edited_contours and len(edited_contours) != 1):
            raise ValueError("RP Tile Merge Advanced Experimental: connect one context and one contour packet per splitter.")
        context = tile_context[0]
        packet_a = original_contours[0]
        _check_layout(context, packet_a)
        packet_b = edited_contours[0] if edited_contours else None
        if packet_b is not None:
            _check_layout(context, packet_b)
        curves_a, settings = packet_a[1:]
        selected = _preview_index(preview_tile[0], len(curves_a))
        matches = []
        overlay = None

        def refine(index, original, edited, field, protect):
            nonlocal overlay
            if (not alignment_strength[0] or not contour_strength[0]) and index != selected:
                matches.append(0)
                return field
            before = curves_a[index]
            after = (packet_b[1][index] if packet_b is not None else
                     trace_contours(edited, *settings, _tile_bounds(context, index)))
            field, count = refine_contours(original, edited, before, after, field, protect,
                                          contour_search[0], contour_influence[0],
                                          contour_strength[0] if alignment_strength[0] else 0,
                                          max_shift[0], minimum_match[0])
            matches.append(count)
            if index == selected:
                shape = original.shape[:2]
                a = contour_raster(before, shape)
                b = contour_raster(after, shape)
                y, x = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
                b = cv2.remap(b, x + field[..., 0] * alignment_strength[0],
                              y + field[..., 1] * alignment_strength[0], cv2.INTER_LINEAR)
                overlay = torch.from_numpy(np.stack((b, a, np.zeros_like(a)), axis=-1))[None]
            return field

        result = merge_advanced(tiles, context, color_method[0], tile_color_strength[0], global_color_strength[0],
                                alignment_strength[0], grid_spacing[0], max_shift[0], anchor_tolerance[0],
                                seam_feather[0], rigidity[0], minimum_match[0], refine_field=refine)
        report = (result[-1] + f"\nContour correspondences by tile: {', '.join(str(count) for count in matches)}."
                  f" Overlay tile {selected + 1}: green original, red aligned edit, yellow overlap.")
        return io.NodeOutput(*result[:-1], report, overlay)


NODE_CLASS_MAPPINGS = {
    "RPTileSplitExperimental": RPTileSplitExperimental,
    "RPTileMergeAdvancedExperimental": RPTileMergeAdvancedExperimental,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RPTileSplitExperimental": "RP Tile Split Experimental",
    "RPTileMergeAdvancedExperimental": "RP Tile Merge Advanced Experimental",
}
