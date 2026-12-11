import json
import math
from fractions import Fraction
from pathlib import Path

from comfy_api.latest import io
from nodes import MAX_RESOLUTION

from .image_size import area_dimensions
from .resize_geometry import UPSCALE_METHODS
from .resize_image import RPImageResize


CATALOG = json.loads(Path(__file__).with_name("model_image_presets.json").read_text(encoding="utf-8"))
GRIDS = {
    "FLUX.2 Klein": 16,
    "FLUX.3 Klein": 16,
    "Ideogram 4.6": 32,
    "Krea 2": 16,
    "Ming Image 0.2": 16,
    "MiniMax H3 Image": 32,
    "MOSS-Image (Base / SFT)": 16,
    "Qwen-Image-2.1": 32,
    "Z-Image-Turbo": 16,
}
BUDGET_OVERRIDES = {
    "Ideogram 4.6": {1440: 2.0},
    "MOSS-Image (Base / SFT)": {1248: 1.5, 1456: 2.0},
}
SIDE_LIMITS = {"Ideogram 4.6": 8192, "Krea 2": 2048}
_CATEGORY = "RP/Image sizing and resizing"


def preset_label(row):
    return f"{row['ratio']} ({row['label']}) - {row['width']} x {row['height']}"


def exact_ratio(width, height):
    ratio = Fraction(width, height)
    return f"{ratio.numerator}:{ratio.denominator}"


def model_resolution(model, resolution):
    rows = CATALOG[model][resolution]
    square = rows[0]["width"]
    budget = BUDGET_OVERRIDES.get(model, {}).get(square, square**2 / 1024**2)
    return rows, square, budget


def model_input(with_dimensions):
    options = []
    for model in sorted(CATALOG, key=str.casefold):
        tiers = CATALOG[model]
        if with_dimensions:
            resolution = io.DynamicCombo.Input("resolution", options=[
                io.DynamicCombo.Option(tier, [io.Combo.Input("dimensions", [preset_label(row) for row in rows])])
                for tier, rows in tiers.items()
            ])
        else:
            resolution = io.Combo.Input("resolution", list(tiers), tooltip="Select the model's target pixel budget.")
        options.append(io.DynamicCombo.Option(model, [resolution]))
    return io.DynamicCombo.Input("model", options=options)


def model_resize_dimensions(model, width, height, budget):
    grid = GRIDS[model]
    side_limit = min(SIDE_LIMITS.get(model, MAX_RESOLUTION), MAX_RESOLUTION)
    side_limit = side_limit // grid * grid
    target_width, target_height = area_dimensions(width, height, budget)
    longer_side = max(target_width, target_height)
    limited = longer_side > side_limit
    if limited:
        scale = side_limit / longer_side
        target_width *= scale
        target_height *= scale

    if model == "FLUX.3 Klein" and not limited and min(target_width, target_height) >= grid:
        # Match the resize-to-budget and VAE floor used for references by ComfyUI.
        size = tuple(max(grid, math.floor(side / grid) * grid) for side in (target_width, target_height))
        for _ in range(32):
            next_size = tuple(min(side_limit, max(grid, round(side) // grid * grid))
                              for side in area_dimensions(*size, budget))
            if next_size == size:
                break
            size = next_size
        return size

    size = tuple(min(side_limit, max(grid, math.floor(side / grid + 0.5) * grid))
                 for side in (target_width, target_height))
    if model == "Ideogram 4.6":
        if max(width, height) > 6 * min(width, height):
            raise ValueError("Ideogram 4.6 supports source aspect ratios from 1:6 to 6:1.")
        aligned_width, aligned_height = size
        if aligned_width * aligned_height > 4096**2:
            # At the highest tier, keep the closest edge alignment within the area limit.
            if aligned_width / target_width > aligned_height / target_height:
                aligned_width -= grid
            else:
                aligned_height -= grid
        return min(aligned_width, 6 * aligned_height), min(aligned_height, 6 * aligned_width)
    return size


class RPModelImageSize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPModelImageSize", display_name="RP Model Image Size", category=_CATEGORY,
            description="Select model-specific canvas dimensions and their target pixel budget.",
            inputs=[model_input(with_dimensions=True)],
            outputs=[
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.String.Output(display_name="aspect_ratio_approx"),
                io.String.Output(display_name="aspect_ratio"),
                io.Int.Output(display_name="resolution", tooltip="Square reference size for the selected tier."),
                io.Float.Output(display_name="megapixels", tooltip="Target budget before grid alignment."),
            ],
        )

    @classmethod
    def execute(cls, model):
        selected = model["resolution"]
        rows, square, budget = model_resolution(model["model"], selected["resolution"])
        row = next(row for row in rows if preset_label(row) == selected["dimensions"])
        width, height = row["width"], row["height"]
        return io.NodeOutput(width, height, row["ratio"], exact_ratio(width, height), square, budget)


class RPModelImageResize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPModelImageResize", display_name="RP Model Image Resize", category=_CATEGORY,
            description="Resize to a model's pixel budget and alignment using the source aspect ratio.",
            inputs=[
                io.Image.Input("image", optional=True),
                io.Mask.Input("mask", optional=True),
                model_input(with_dimensions=False),
                io.Combo.Input("upscale_method", UPSCALE_METHODS, default="lanczos"),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.String.Output(display_name="aspect_ratio", tooltip="Actual ratio after grid alignment."),
                io.Mask.Output(display_name="mask"),
                io.Float.Output(display_name="megapixels", tooltip="Target budget before grid alignment."),
            ],
        )

    @classmethod
    def execute(cls, model, upscale_method, image=None, mask=None):
        if image is None:
            if mask is None:
                raise ValueError("Connect an image or a mask to RP Model Image Resize.")
            image = mask.unsqueeze(-1).expand(-1, -1, -1, 3)
        height, width = image.shape[1:3]
        model_name = model["model"]
        _, _, budget = model_resolution(model_name, model["resolution"])
        width, height = model_resize_dimensions(model_name, width, height, budget)
        resized, width, height, mask = RPImageResize.execute(
            image, {"resize_type": "scale dimensions", "width": width, "height": height},
            upscale_method, "1", "cpu", mask,
        ).result
        return io.NodeOutput(resized, width, height, exact_ratio(width, height), mask, budget)


NODE_CLASS_MAPPINGS = {"RPModelImageSize": RPModelImageSize, "RPModelImageResize": RPModelImageResize}
NODE_DISPLAY_NAME_MAPPINGS = {"RPModelImageSize": "RP Model Image Size", "RPModelImageResize": "RP Model Image Resize"}
