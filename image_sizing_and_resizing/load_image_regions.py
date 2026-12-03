import json
from pathlib import PurePosixPath

import torch

import folder_paths
from comfy_api.latest import io
from nodes import LoadImage

from .masked_regions import CATEGORY, ManualBox, ManualRegions


def image_key(image):
    name, directory = folder_paths.annotated_filepath(image)
    kind = {folder_paths.get_temp_directory(): "temp", folder_paths.get_output_directory(): "output"}.get(directory, "input")
    name = PurePosixPath(name.replace("\\", "/")).as_posix()
    return f"{kind}/{name}"


def is_unit_coordinate(value):
    return type(value) in (float, int) and 0 <= value <= 1


def read_label(entry):
    label = entry.get("label")
    if isinstance(label, str):
        return label
    annotations = entry.get("annotations")
    if not isinstance(annotations, list):
        return ""
    texts = {item["text"] for item in annotations if isinstance(item, dict) and
             isinstance(item.get("text"), str) and item["text"].strip()}
    return next(iter(texts)) if len(texts) == 1 else ""


def valid_quad(corners):
    turns = [(bx - ax) * (cy - by) - (by - ay) * (cx - bx)
             for (ax, ay), (bx, by), (cx, cy) in zip(corners, corners[1:] + corners[:1], corners[2:] + corners[:2])]
    # A nondegenerate simple quadrilateral has at least three turns in the same direction.
    return all(abs(turn) > 1e-9 for turn in turns) and sum(turn > 0 for turn in turns) != 2


def read_regions(data, image, width, height):
    try:
        state = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError("Invalid RP Load Image Regions data.") from error
    if not isinstance(state, dict) or state.get("version") != 1 or not isinstance(state.get("images"), dict):
        raise ValueError("Invalid RP Load Image Regions data.")
    regions = state["images"].get(image_key(image), [])
    if not isinstance(regions, list):
        raise ValueError("Invalid bounding box list for the selected image.")
    output = []
    for entry in regions:
        if not isinstance(entry, dict):
            raise ValueError("Invalid bounding box entry.")
        points = entry.get("points")
        if points is None:
            coords = entry.get("box")
            if not isinstance(coords, list) or len(coords) != 4 or not all(map(is_unit_coordinate, coords)):
                raise ValueError("A box needs four normalized pairs of coordinates.")
            x0, y0, x1, y1 = coords
            if x1 <= x0 or y1 <= y0:
                raise ValueError("A box is empty at the selected image's resolution.")
            points = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        if (not isinstance(points, list) or len(points) != 4 or
                not all(isinstance(point, list) and len(point) == 2 and all(map(is_unit_coordinate, point)) for point in points)):
            raise ValueError("A box needs four normalized pairs of coordinates.")
        corners = tuple((round(x * width, 9), round(y * height, 9)) for x, y in points)
        if not valid_quad(corners):
            raise ValueError("A box needs four distinct corners and edges that do not cross.")
        output.append(ManualBox(corners, read_label(entry)))
    return tuple(output)


def load_selected_regions(image, selection_mode, region_data):
    pixels, mask = LoadImage().load_image(image)
    if selection_mode == "Mask":
        return io.NodeOutput(pixels, mask, ())
    height, width = pixels.shape[1:3]
    return io.NodeOutput(pixels, torch.zeros_like(mask), read_regions(region_data, image, width, height))


class RPLoadImageRegions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPLoadImageRegions", display_name="RP Load Image Regions", category=CATEGORY,
            description="Load an image and use the native Mask Editor or draw quadrilaterals with an optional subject description.",
            inputs=[io.Combo.Input("image", options=LoadImage.INPUT_TYPES()["required"]["image"][0], upload=io.UploadType.image),
                    io.Combo.Input("selection_mode", options=["Mask", "Boxes"], default="Mask"),
                    io.String.Input("region_data", default='{"version":1,"images":{}}', dynamic_prompts=False,
                                    socketless=True, advanced=True)],
            outputs=[io.Image.Output(), io.Mask.Output(), ManualRegions.Output(display_name="manual_boxes")],
        )

    @classmethod
    def validate_inputs(cls, image):
        return LoadImage.VALIDATE_INPUTS(image)

    @classmethod
    def fingerprint_inputs(cls, image):
        return LoadImage.IS_CHANGED(image)

    @classmethod
    def execute(cls, image, selection_mode, region_data):
        return load_selected_regions(image, selection_mode, region_data)


class RPDetailRegionLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPDetailRegionLoader", display_name="RP Load Image & Detail Regions", category=CATEGORY,
            description="Load the source and draw labeled detail regions to restore after tiled upscaling.",
            inputs=[io.Combo.Input("image", display_name="source_image",
                                   options=LoadImage.INPUT_TYPES()["required"]["image"][0], upload=io.UploadType.image),
                    io.Combo.Input("region_tool", options=["Boxes", "Mask"], default="Boxes"),
                    io.String.Input("detail_region_data", default='{"version":1,"images":{}}',
                                    dynamic_prompts=False, socketless=True, advanced=True)],
            outputs=[io.Image.Output(display_name="source_image"), io.Mask.Output(display_name="painted_mask"),
                     ManualRegions.Output(display_name="detail_regions")],
        )

    @classmethod
    def validate_inputs(cls, image):
        return LoadImage.VALIDATE_INPUTS(image)

    @classmethod
    def fingerprint_inputs(cls, image):
        return LoadImage.IS_CHANGED(image)

    @classmethod
    def execute(cls, image, region_tool, detail_region_data):
        return load_selected_regions(image, region_tool, detail_region_data)


NODE_CLASS_MAPPINGS = {
    "RPLoadImageRegions": RPLoadImageRegions, "RPDetailRegionLoader": RPDetailRegionLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RPLoadImageRegions": "RP Load Image Regions", "RPDetailRegionLoader": "RP Load Image & Detail Regions",
}
