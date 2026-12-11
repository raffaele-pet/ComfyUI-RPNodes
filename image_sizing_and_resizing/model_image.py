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
    "FLUX.3 Klein": 16,
    "FLUX.2 Klein": 16,
    "Krea 2": 16,
    "MOSS-Image (Base / SFT)": 16,
    "Qwen-Image-2.1": 32,
    "Z-Image-Turbo": 16,
}
MOSS_BUDGETS = dict(zip((512, 1024, 1248, 1456, 2048), (0.25, 1.0, 1.5, 2.0, 4.0)))
_CATEGORY = "RP/Image sizing and resizing"


def preset_label(row):
    return f"{row['ratio']} ({row['label']}) - {row['width']} x {row['height']}"


def exact_ratio(width, height):
    ratio = Fraction(width, height)
    return f"{ratio.numerator}:{ratio.denominator}"


def model_resolution(model, resolution):
    rows = CATALOG[model][resolution]
    square = rows[0]["width"]
    budget = MOSS_BUDGETS[square] if model == "MOSS-Image (Base / SFT)" else square**2 / 1024**2
    return rows, square, budget


def model_input(with_dimensions):
    options = []
    for model, tiers in CATALOG.items():
        names = sorted(tiers, key=lambda tier: not tier.startswith("1 MP "))
        if with_dimensions:
            resolution = io.DynamicCombo.Input("resolution", options=[
                io.DynamicCombo.Option(tier, [io.Combo.Input("dimensions", [preset_label(row) for row in tiers[tier]])])
                for tier in names
            ])
        else:
            resolution = io.Combo.Input("resolution", names, tooltip="Select the model's target pixel budget.")
        options.append(io.DynamicCombo.Option(model, [resolution]))
    return io.DynamicCombo.Input("model", options=options)


def model_resize_dimensions(model, width, height, budget):
    grid = GRIDS[model]
    side_limit = 2048 if model == "Krea 2" else MAX_RESOLUTION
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

    return tuple(min(side_limit, max(grid, math.floor(side / grid + 0.5) * grid))
                 for side in (target_width, target_height))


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
