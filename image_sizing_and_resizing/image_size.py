import math
from fractions import Fraction

from comfy_api.latest import io
from comfy_extras.nodes_resolution import ASPECT_RATIOS, AspectRatio


IMAGE_RATIOS = {
    **ASPECT_RATIOS,
    "7:9 (Portrait Classic)": (7, 9),
    "9:7 (Classic)": (9, 7),
}
MULTIPLE_HINTS = {
    "1": "Exact size",
    "2": "Even dimensions / H.264",
    "8": "U-Net Image Models (e.g. SDXL)",
    "16": "Transformer Image Models (e.g. FLUX)",
    "32": "Video Models (e.g. MiniMax H3)",
}


def aspect_ratio_input():
    return io.Combo.Input("aspect_ratio", [ratio.value if isinstance(ratio, AspectRatio) else ratio for ratio in IMAGE_RATIOS],
                          default=AspectRatio.SQUARE,
                          tooltip="Target canvas ratio before alignment to the selected multiple.")


def megapixels_input():
    return io.Float.Input("megapixels", default=1.0, min=0.01, max=16.0, step=0.01,
                          tooltip="Target pixel count. 1 MP is 1024 × 1024 pixels.")


def multiple_input():
    return io.Combo.Input("multiple", list(MULTIPLE_HINTS), default="2",
                          tooltip="Round each side to the nearest selected multiple.",
                          extra_dict={"rp_multiple_hints": MULTIPLE_HINTS})


def area_dimensions(width, height, megapixels):
    scale = math.sqrt(megapixels * 1024**2 / (width * height))
    return width * scale, height * scale


def align_dimensions(width, height, multiple):
    multiple = int(multiple)
    return tuple(max(multiple, round(side / multiple) * multiple) for side in (width, height))


class RPImageSize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPImageSize",
            display_name="RP Image Size",
            category="RP/Image sizing and resizing",
            description="Calculate dimensions from an aspect ratio, pixel budget and alignment.",
            inputs=[aspect_ratio_input(), megapixels_input(), multiple_input()],
            outputs=[
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.String.Output(display_name="aspect_ratio", tooltip="Actual ratio of the aligned dimensions."),
                io.Float.Output(display_name="megapixels", tooltip="The selected target budget before alignment."),
            ],
        )

    @classmethod
    def execute(cls, aspect_ratio, megapixels, multiple):
        ideal_width, ideal_height = area_dimensions(*IMAGE_RATIOS[aspect_ratio], megapixels)
        width, height = align_dimensions(ideal_width, ideal_height, multiple)
        ratio = Fraction(width, height)
        return io.NodeOutput(width, height, f"{ratio.numerator}:{ratio.denominator}", megapixels)


NODE_CLASS_MAPPINGS = {"RPImageSize": RPImageSize}
NODE_DISPLAY_NAME_MAPPINGS = {"RPImageSize": "RP Image Size"}
