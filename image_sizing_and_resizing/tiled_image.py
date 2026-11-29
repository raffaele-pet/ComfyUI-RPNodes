import math

import torch
import torch.nn.functional as F

import comfy.utils
from comfy_api.latest import io


TILE_SIZE = 1024
TILE_COUNTS = ["4", "6", "8", "9", "10", "12", "15", "16", "18", "20", "24", "25"]
TileContext = io.Custom("RP_TILE_CONTEXT")


def tile_layout(width, height, count):
    # More seams get a wider transition, from 192 px (4) to 288 px (25).
    overlap = round((128 + 32 * math.sqrt(count)) / 16) * 16
    stride = TILE_SIZE - overlap
    candidates = []
    for rows in range(1, count + 1):
        if count % rows:
            continue
        columns = count // rows
        canvas_width = TILE_SIZE + (columns - 1) * stride
        canvas_height = TILE_SIZE + (rows - 1) * stride
        error = abs(math.log((canvas_width / canvas_height) / (width / height)))
        candidates.append((error, abs(rows - columns), rows, columns, canvas_width, canvas_height))
    _, _, rows, columns, canvas_width, canvas_height = min(candidates)
    scale = min(canvas_width / width, canvas_height / height)
    scaled_width = min(canvas_width, max(1, round(width * scale)))
    scaled_height = min(canvas_height, max(1, round(height * scale)))
    left = (canvas_width - scaled_width) // 2
    top = (canvas_height - scaled_height) // 2
    return {
        "rows": rows, "columns": columns, "overlap": overlap,
        "canvas_size": (canvas_width, canvas_height),
        "content_size": (scaled_width, scaled_height),
        "padding": (left, top, canvas_width - scaled_width - left, canvas_height - scaled_height - top),
        "positions": [(column * stride, row * stride) for row in range(rows) for column in range(columns)],
    }


def split_tiles(image, count, upscale_method):
    height, width = image.shape[1:3]
    layout = tile_layout(width, height, count)
    scaled_width, scaled_height = layout["content_size"]
    reference = comfy.utils.common_upscale(
        image[..., :3].movedim(-1, 1), scaled_width, scaled_height, upscale_method, "disabled"
    ).movedim(1, -1)
    left, top, right, bottom = layout["padding"]
    padded = F.pad(reference.movedim(-1, 1), (left, right, top, bottom), mode="replicate").movedim(1, -1)
    tiles = [padded[b:b + 1, y:y + TILE_SIZE, x:x + TILE_SIZE].clone()
             for b in range(image.shape[0]) for x, y in layout["positions"]]
    context = {**layout, "reference": reference, "original_size": (width, height), "batch_size": image.shape[0]}
    description = (
        f'{layout["columns"]} columns x {layout["rows"]} rows; {count} tiles/image, 1024 x 1024; '
        f'overlap {layout["overlap"]} px; output {scaled_width} x {scaled_height}; '
        f'padding L/T/R/B: {left}/{top}/{right}/{bottom}'
    )
    return tiles, context, reference, description


class RPTileSplit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPTileSplit", display_name="RP Tile Split", category="RP/image_sizing_and_resizing",
            description="Resize once without cropping, then split into exact 1024 x 1024 tiles. Edge padding and positions are saved for RP Tile Merge.",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("tile_count", options=TILE_COUNTS, default="12"),
                io.Combo.Input("upscale_method", options=["lanczos", "bicubic", "bilinear", "area", "nearest-exact"], default="lanczos"),
            ],
            outputs=[
                io.Image.Output(display_name="tiles", is_output_list=True),
                TileContext.Output(display_name="tile_context"),
                io.Image.Output(display_name="scaled_image"),
                io.String.Output(display_name="layout"),
            ],
        )

    @classmethod
    def execute(cls, image, tile_count="12", upscale_method="lanczos"):
        return io.NodeOutput(*split_tiles(image, int(tile_count), upscale_method))


NODE_CLASS_MAPPINGS = {"RPTileSplit": RPTileSplit}
NODE_DISPLAY_NAME_MAPPINGS = {"RPTileSplit": "RP Tile Split"}
