import json
import math
from pathlib import PurePosixPath

import torch

import folder_paths
from comfy_api.latest import io
from nodes import LoadImage

from .masked_regions import Box, BoxAnnotation, CATEGORY, LabeledBox, ManualRegions


def image_key(image):
    name, directory = folder_paths.annotated_filepath(image)
    kind = {folder_paths.get_temp_directory(): "temp", folder_paths.get_output_directory(): "output"}.get(directory, "input")
    name = PurePosixPath(name.replace("\\", "/")).as_posix()
    return f"{kind}/{name}"


def is_unit_coordinate(value):
    return type(value) in (float, int) and 0 <= value <= 1


def read_annotations(entry):
    if "annotations" not in entry:
        legacy = entry.get("label", "")
        return (BoxAnnotation(0.5, 0.5, legacy),) if isinstance(legacy, str) and legacy.strip() else ()
    if not isinstance(entry["annotations"], list):
        raise ValueError("Invalid annotation list for the bounding box.")
    annotations = []
    for item in entry["annotations"]:
        if (not isinstance(item, dict) or not isinstance(item.get("text"), str)
                or not all(is_unit_coordinate(item.get(axis)) for axis in ("x", "y"))):
            raise ValueError("An annotation needs normalized x and y coordinates and text.")
        if item["text"].strip():
            annotations.append(BoxAnnotation(item["x"], item["y"], item["text"]))
    return tuple(annotations)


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
        coords = entry.get("box")
        if not isinstance(coords, list) or len(coords) != 4 or not all(map(is_unit_coordinate, coords)):
            raise ValueError("A bounding box needs four normalized coordinates.")
        box = Box(*(math.floor(v * extent + 0.5) for v, extent in zip(coords, (width, height, width, height))))
        if box.width <= 0 or box.height <= 0:
            raise ValueError("A bounding box is empty at the selected image's resolution.")
        output.append(LabeledBox(box, read_annotations(entry)))
    return tuple(output)


class RPLoadImageRegions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPLoadImageRegions", display_name="RP Load Image Regions", category=CATEGORY,
            description="Load an image and use the native Mask Editor or draw independent boxes with positioned annotations.",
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
        pixels, mask = LoadImage().load_image(image)
        if selection_mode == "Mask":
            return io.NodeOutput(pixels, mask, ())
        height, width = pixels.shape[1:3]
        return io.NodeOutput(pixels, torch.zeros_like(mask), read_regions(region_data, image, width, height))


NODE_CLASS_MAPPINGS = {"RPLoadImageRegions": RPLoadImageRegions}
NODE_DISPLAY_NAME_MAPPINGS = {"RPLoadImageRegions": "RP Load Image Regions"}
