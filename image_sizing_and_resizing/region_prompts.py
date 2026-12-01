import json
import math
import re
from dataclasses import dataclass

import torch

from comfy_api.latest import io

from .dense_grid_align import cv2
from .masked_regions import Box, BoxAnnotation, CATEGORY, LabeledBox, RegionBounds, resize


RegionLayout = io.Custom("RP_REGION_LAYOUT")
MODES = ["Compact JSON", "JSON with geometry", "Base prompt"]
MARKS = {
    "radial_ticks": "short ticks along the existing dial arc",
    "number_shapes": "number-shaped marks in their existing positions",
    "printed_rows": "fine strokes along the existing printed rows",
    "display_dividers": "thin dividers between the existing display zones",
    "green_bars": "green indicator bars at their existing positions",
    "button_marks": "short markings on the existing buttons",
    "stitching": "fine repeated thread stitches",
}
KINDS = {
    "display|screen": ("radial_ticks", "number_shapes", "printed_rows", "display_dividers", "green_bars"),
    "dial|gauge": ("radial_ticks", "number_shapes"),
    "label|plaque|inscription": ("printed_rows",),
    "buttons?|switches?|controls?": ("button_marks",),
    "stitch(?:ed|ing|es)?|seam": ("stitching",),
}


@dataclass(frozen=True)
class Detail:
    box: Box
    label: str
    annotations: tuple[BoxAnnotation, ...] = ()
    annotation_frame: tuple[float, float, float, float] | None = None


def json_from_text(text, opener, value_type):
    decoder = json.JSONDecoder()
    for match in re.finditer(re.escape(opener), text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, value_type):
            return value
    return None


def plain_words(text, limit):
    return " ".join(re.findall(r"\b[A-Za-z][A-Za-z'\-]*\b", text)[:limit]).strip(" .")


def detail_boxes(width, height, grounding, limit, selection):
    frame = Box(0, 0, width, height)
    if isinstance(selection, LabeledBox):
        return (Detail(frame.intersect(selection.box), "selected detail", selection.annotations, selection.annotation_frame),)
    area = frame.intersect(selection) if selection is not None else frame
    details = []
    for item in json_from_text(grounding, "[", list) or []:
        if not isinstance(item, dict):
            continue
        coords, label = item.get("bbox_2d"), item.get("label")
        if not isinstance(label, str) or not isinstance(coords, list) or len(coords) != 4:
            continue
        if not all(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1000 for value in coords):
            continue
        box = Box(*(round(value * extent / 1000) for value, extent in zip(coords, (width, height, width, height)))).intersect(area)
        label = plain_words(label, 12)
        if not label or box.width <= 0 or box.height <= 0:
            continue
        if any(duplicate_box(box, detail.box) for detail in details):
            continue
        details.append(Detail(box, label))
        if len(details) >= limit:
            break
    return tuple(details) or (Detail(area, "selected detail" if selection is not None else "source image"),)


def duplicate_box(a, b):
    overlap = a.intersect(b)
    common = max(0, overlap.width) * max(0, overlap.height)
    return common >= 0.88 * min(a.width * a.height, b.width * b.height)


def patterns_for(label):
    return next((choices for kind, choices in KINDS.items() if re.search(rf"\b(?:{kind})\b", label, re.I)), tuple(MARKS))


def caption_instruction(detail):
    markings = "Keep inscriptions as visual marks. Return no transcribed labels or readings. "
    if detail.annotations:
        points = [{"x": round(item.x, 5), "y": round(item.y, 5), "text": item.text} for item in detail.annotations]
        markings = (f"User annotations: {json.dumps(points, ensure_ascii=False)}. "
                    "Each normalized x, y point starts from the top left of this crop and refers to a different local detail. "
                    "Describe the visible feature at or nearest each point. Preserve any supplied characters that identify an existing marking there. "
                    "Describe unidentified inscriptions as visual marks and avoid inferred readings. ")
    return (
        f"Describe only the visible {detail.label} in this crop. Give factual shapes, colors, materials and spatial relationships. "
        "Describe the direction of a clearly visible pointer and any reflections. Preserve the visible parts of cropped objects. "
        + markings + 'Output only JSON {"appearance":"brief shapes and colors", "geometry":"brief fixed spatial arrangement", '
        '"marking_patterns":[]}. Include only visible marking patterns from '
        + ", ".join(patterns_for(detail.label)) + ". Use at most 25 English words across appearance and geometry."
    )


def prepare_detail_crops(image, grounding, limit, selection):
    if image.shape[0] != 1:
        raise ValueError("RP Region Boxes requires one image per grounding result.")
    height, width = image.shape[1:3]
    details = detail_boxes(width, height, grounding, limit, selection)
    crops = []
    for detail in details:
        box = detail.box
        pixels = image[:, box.y0:box.y1, box.x0:box.x1, :3]
        factor = 320 / max(box.width, box.height)
        crops.append(resize(pixels.float(), max(1, round(box.width * factor)), max(1, round(box.height * factor)),
                            "bicubic" if factor >= 1 else "area").clamp(0, 1))
    factor = min(1, 960 / max(width, height))
    preview = resize(image[..., :3].float(), max(1, round(width * factor)), max(1, round(height * factor)), "area")
    if cv2 is not None:
        preview = preview.cpu().contiguous().clone()
        pixels = preview[0].numpy()
        for index, detail in enumerate(details, 1):
            box = detail.box
            corner = round(box.x0 * factor), round(box.y0 * factor)
            cv2.rectangle(pixels, corner, (round(box.x1 * factor) - 1, round(box.y1 * factor) - 1), (0.25, 1, 0.62), 1)
            cv2.putText(pixels, str(index), (corner[0] + 3, corner[1] + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0.25, 1, 0.62), 1)
    return crops, [caption_instruction(detail) for detail in details], details, preview


def observations(text, label):
    value = json_from_text(text, "{", dict) or {}
    fields = {}
    for key in ("appearance", "geometry"):
        if not isinstance(value.get(key), str):
            continue
        phrases = re.split(r"[.;,!\n]+", value[key])
        phrases = [part for part in phrases if not re.search(
            r'[\d"“”‘’]|\b(?:reads?|labelled|labeled|says?|spells?|temperature|altitude|fuel|compass|speedometer)\b', part, re.I)]
        cleaned = plain_words(" ".join(phrases), 25)
        if cleaned:
            fields[key] = cleaned
    patterns = value.get("marking_patterns")
    if isinstance(patterns, list):
        choices = patterns_for(label)
        found = dict.fromkeys(pattern for pattern in patterns if isinstance(pattern, str) and pattern in choices)
        if found:
            fields["markings"] = ", ".join(MARKS[pattern] for pattern in found)
    return fields


def coordinates(cx, cy, width, height):
    return f"cx: {cx:.5f}, cy: {cy:.5f}, w: {width:.5f}, h: {height:.5f}"


def build_prompt(image, layout, captions, base_prompt, mode):
    height, width = image.shape[1:3]
    common = math.gcd(width, height)
    canvas = {"aspect_ratio": f"{width // common}:{height // common}, {width} × {height} px",
              "ambient_lighting": "Copy the original exposure, color balance, dark areas and glass reflections across the entire frame.",
              "image_style": "Photographic restoration at higher optical definition. The source is the exact spatial reference for crop, perspective, object silhouettes, and internal markings."}
    layers = [{"description": base_prompt, "coordinates": "cx: 0.50000, cy: 0.50000, w: 1.00000, h: 1.00000",
               "hierarchy_and_relation": "Full original photograph in its exact framing, below the detailed regions.", "color_specs": []}]
    audit = []
    for detail, caption in zip(layout, captions):
        fields = observations(caption, detail.label)
        box = detail.box
        description = detail.label + "."
        if mode == "JSON with geometry":
            description += " " + " ".join(f"{key.title()}: {text}." for key, text in fields.items())
        elif "appearance" in fields:
            description += " " + fields["appearance"] + "."
        coords = coordinates((box.x0 + box.x1) / (2 * width), (box.y0 + box.y1) / (2 * height),
                             box.width / width, box.height / height)
        layers.append({"description": description, "coordinates": coords,
                       "hierarchy_and_relation": "Existing source detail at the same position, with the original scale and orientation.",
                       "color_specs": []})
        audit.append(description)
        if detail.annotations:
            x0, y0, x1, y1 = detail.annotation_frame or (box.x0, box.y0, box.x1, box.y1)
            for item in detail.annotations:
                x = (x0 + item.x * (x1 - x0)) / width
                y = (y0 + item.y * (y1 - y0)) / height
                hint = json.dumps(item.text, ensure_ascii=False)
                coords = coordinates(x, y, (x1 - x0) * 0.12 / width, (y1 - y0) * 0.12 / height)
                layers.append({
                    "description": f"User annotation for the existing detail at this point: {hint}.",
                    "coordinates": coords,
                    "hierarchy_and_relation": (
                        "The center marks a point within the selected source detail. Use the reference for the feature's "
                        "actual extent and orientation. Treat an object name as guidance for identifying it. Preserve explicitly "
                        "identified markings in place with their supplied characters."
                    ),
                    "color_specs": [],
                })
                audit.append(f"({item.x:.1%}, {item.y:.1%}) {hint}")
    return json.dumps({"canvas_settings": canvas, "layers": layers}, ensure_ascii=False), "\n".join(audit)


class RPRegionBoxes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPRegionBoxes", display_name="RP Region Boxes", category=CATEGORY,
            description="Create detail crops and caption instructions from Qwen-VL grounding or a precise labeled manual box.",
            inputs=[io.Image.Input("image"), io.String.Input("grounding", force_input=True, lazy=True),
                    io.Int.Input("max_boxes", default=7, min=1, max=12),
                    RegionBounds.Input("selection_boxes", optional=True)],
            outputs=[io.Image.Output(display_name="detail_crops", is_output_list=True),
                     io.String.Output(display_name="caption_requests", is_output_list=True),
                     RegionLayout.Output(display_name="boxes"), io.Image.Output(display_name="preview")],
        )

    @classmethod
    def check_lazy_status(cls, image, grounding, max_boxes, selection_boxes=None):
        return ["grounding"] if grounding is None and not isinstance(selection_boxes, LabeledBox) else []

    @classmethod
    def execute(cls, image, grounding, max_boxes, selection_boxes=None):
        return io.NodeOutput(*prepare_detail_crops(image, grounding, max_boxes, selection_boxes))


class RPRegionPrompts(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPRegionPrompts", display_name="RP Region Prompts", category=CATEGORY,
            description="Combine each region's observations and optional manual label with a fixed Ming Image JSON prompt, in crop order.",
            is_input_list=True,
            inputs=[io.Image.Input("images"), RegionLayout.Input("boxes", lazy=True),
                    io.String.Input("captions", force_input=True, lazy=True), io.String.Input("base_prompt", force_input=True),
                    io.Combo.Input("mode", options=MODES, default=MODES[0])],
            outputs=[io.String.Output(display_name="prompts", is_output_list=True), io.String.Output(display_name="observations")],
        )

    @classmethod
    def check_lazy_status(cls, images, boxes, captions, base_prompt, mode):
        if mode[0] == "Base prompt":
            return []
        return [key for key, values in (("boxes", boxes), ("captions", captions)) if not values or values[0] is None]

    @classmethod
    def execute(cls, images, boxes, captions, base_prompt, mode):
        if mode[0] == "Base prompt":
            return io.NodeOutput([base_prompt[0]] * len(images), "Base prompt")
        if len(images) != len(boxes) or sum(map(len, boxes)) != len(captions):
            raise ValueError("RP Region Prompts requires one set of boxes per image and one caption per box, in crop order.")
        prompts, audit = [], []
        start = 0
        for index, (image, image_boxes) in enumerate(zip(images, boxes), 1):
            end = start + len(image_boxes)
            prompt, notes = build_prompt(image, image_boxes, captions[start:end], base_prompt[0], mode[0])
            prompts.append(prompt)
            audit.append(f"Region {index}\n{notes}")
            start = end
        return io.NodeOutput(prompts, "\n\n".join(audit))


NODE_CLASS_MAPPINGS = {"RPRegionBoxes": RPRegionBoxes, "RPRegionPrompts": RPRegionPrompts}
NODE_DISPLAY_NAME_MAPPINGS = {"RPRegionBoxes": "RP Region Boxes", "RPRegionPrompts": "RP Region Prompts"}
