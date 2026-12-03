import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from comfy_api.latest import io

from .dense_grid_align import cv2
from .tiled_image import TILE_SIZE


CATEGORY = "RP/image_sizing_and_resizing"
RegionContext = io.Custom("RP_MASKED_REGION_CONTEXT")
RegionBounds = io.Custom("RP_REGION_BOUNDS")
ManualRegions = io.Custom("RP_MANUAL_REGIONS")


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    def intersect(self, other):
        return Box(max(self.x0, other.x0), max(self.y0, other.y0),
                   min(self.x1, other.x1), min(self.y1, other.y1))


@dataclass(frozen=True)
class ManualBox:
    corners: tuple[tuple[float, float], ...]
    label: str

    @property
    def bounds(self):
        x, y = zip(*self.corners)
        return Box(math.floor(min(x)), math.floor(min(y)), math.ceil(max(x)), math.ceil(max(y)))


@dataclass(frozen=True)
class LabeledBox:
    box: Box
    label: str


@dataclass(frozen=True)
class Region:
    batch: int
    crop: Box
    content_size: tuple[int, int]
    canvas_size: tuple[int, int]
    alpha: torch.Tensor | None
    corners: tuple[tuple[float, float], ...] = ()
    mask_box: Box | None = None


@dataclass(frozen=True)
class MaskedRegionContext:
    source_size: tuple[int, int]
    batch_size: int
    regions: tuple[Region, ...]


def resize(image, width, height, method):
    return F.interpolate(image.movedim(-1, 1), size=(height, width), mode=method,
                         **({} if method == "area" else {"align_corners": False})).movedim(1, -1)


def painted_regions(mask, batch, width, height):
    if not torch.any(mask > 0):
        return
    if cv2 is None:
        raise RuntimeError("RP Masked Region Crop requires OpenCV.")
    if mask.ndim != 3 or mask.shape[0] not in (1, batch):
        raise ValueError("RP Masked Region Crop requires one mask or one mask per image.")
    if tuple(mask.shape[1:]) != (height, width):
        mask = F.interpolate(mask[:, None].float(), size=(height, width), mode="nearest-exact")[:, 0]
    mask = mask.detach().to(device="cpu", dtype=torch.float32).clamp(0, 1).numpy()

    for batch_index in range(batch):
        alpha = mask[0 if len(mask) == 1 else batch_index]
        count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
        order = sorted(range(1, count), key=lambda label: (int(stats[label, cv2.CC_STAT_TOP]),
                                                           int(stats[label, cv2.CC_STAT_LEFT])))
        for label in order:
            x, y, w, h, _ = (int(value) for value in stats[label])
            tight = np.s_[y:y + h, x:x + w]
            yield batch_index, Box(x, y, x + w, y + h), None, torch.from_numpy(np.where(labels[tight] == label, alpha[tight], 0))


def region_selections(mask, batch, width, height, manual_boxes):
    if manual_boxes:
        return ((index, item.bounds, item, None) for index in range(batch) for item in manual_boxes)
    return painted_regions(mask, batch, width, height)


def crop_masked_regions(image, mask, context_padding, working_side, manual_boxes=()):
    batch, height, width, _ = image.shape
    selections = region_selections(mask, batch, width, height, manual_boxes)
    references, analysis, bounds, regions = [], [], [], []
    for batch_index, box, manual, alpha in selections:
        margin = max(16, round(max(box.width, box.height) * context_padding)) if context_padding else 0
        crop = Box(max(0, box.x0 - margin), max(0, box.y0 - margin), min(width, box.x1 + margin), min(height, box.y1 + margin))
        crop_image = image[batch_index:batch_index + 1, crop.y0:crop.y1, crop.x0:crop.x1, :3]
        scale = working_side / max(crop.width, crop.height)
        cw, ch = max(1, round(crop.width * scale)), max(1, round(crop.height * scale))
        pw, ph = math.ceil(cw / 32) * 32, math.ceil(ch / 32) * 32
        pixels = resize(crop_image.float(), cw, ch, "bicubic" if scale >= 1 else "area").clamp(0, 1)
        reference = F.pad(pixels.movedim(-1, 1), (0, pw - cw, 0, ph - ch), mode="replicate").movedim(1, -1)
        analysis_scale = min(1, 512 / max(pw, ph))
        thumbnail = resize(reference, max(1, round(pw * analysis_scale)), max(1, round(ph * analysis_scale)), "area")
        region_alpha = None if manual else F.pad(alpha, (box.x0 - crop.x0, crop.x1 - box.x1, box.y0 - crop.y0, crop.y1 - box.y1))
        frame = ((box.x0 - crop.x0) * cw / crop.width, (box.y0 - crop.y0) * ch / crop.height,
                 (box.x1 - crop.x0) * cw / crop.width, (box.y1 - crop.y0) * ch / crop.height)
        target = Box(math.floor(frame[0]), math.floor(frame[1]), math.ceil(frame[2]), math.ceil(frame[3]))
        references.append(reference)
        analysis.append(thumbnail)
        bounds.append(LabeledBox(target, manual.label) if manual and manual.label.strip() else target)
        regions.append(Region(batch_index, crop, (cw, ch), (pw, ph), region_alpha, manual.corners if manual else ()))
    return references, analysis, bounds, MaskedRegionContext((width, height), batch, tuple(regions))


def covering_square(box, width, height):
    side = max(box.width, box.height)

    def origin(start, stop, limit):
        centered = (start + stop - side) // 2
        # If the square exceeds an axis, keep the full image on that axis.
        return max(min(0, limit - side), min(centered, max(0, limit - side)))

    x = origin(box.x0, box.x1, width)
    y = origin(box.y0, box.y1, height)
    return Box(x, y, x + side, y + side)


def sampling_grid(box, x, y):
    gy, gx = torch.meshgrid(2 * (y - box.y0) / box.height - 1,
                            2 * (x - box.x0) / box.width - 1, indexing="ij")
    return torch.stack((gx, gy), dim=-1)[None]


def detail_crop(image, box, image_bounds):
    visible = box.intersect(image_bounds)
    pixels = image[:, visible.y0:visible.y1, visible.x0:visible.x1, :3].float()
    if visible == box:
        method = "bicubic" if box.width <= TILE_SIZE else "area"
        return resize(pixels, TILE_SIZE, TILE_SIZE, method).clamp_(0, 1)

    offsets = (torch.arange(TILE_SIZE, device=pixels.device, dtype=torch.float32) + 0.5) * (box.width / TILE_SIZE)
    grid = sampling_grid(visible, offsets + box.x0, offsets + box.y0)
    sampled = F.grid_sample(pixels.movedim(-1, 1), grid, mode="bicubic",
                            padding_mode="border", align_corners=False)
    return sampled.movedim(1, -1).clamp_(0, 1)


def crop_detail_regions(image, mask, manual_boxes=()):
    batch, height, width, _ = image.shape
    image_bounds = Box(0, 0, width, height)
    size = (TILE_SIZE, TILE_SIZE)
    crops, labels, regions = [], [], []
    for batch_index, box, manual, alpha in region_selections(mask, batch, width, height, manual_boxes):
        square = covering_square(box, width, height)
        crops.append(detail_crop(image[batch_index:batch_index + 1], square, image_bounds))
        labels.append(manual.label.strip() if manual else "")
        regions.append(Region(batch_index, square, size, size, alpha,
                              manual.corners if manual else (), mask_box=box))
    return crops, labels, MaskedRegionContext((width, height), batch, tuple(regions))


def polygon_alpha(x, y, corners, scale_x, scale_y, feather):
    # Test output pixel centers against the original edges, including when the canvas is enlarged.
    px, py = x[None, :] * scale_x, y[:, None] * scale_y
    vertices = [(vx * scale_x, vy * scale_y) for vx, vy in corners]
    inside = torch.zeros((len(y), len(x)), device=x.device, dtype=torch.bool)
    distance_squared = None
    for (ax, ay), (bx, by) in zip(vertices, vertices[1:] + vertices[:1]):
        dx, dy = bx - ax, by - ay
        if dy:
            inside ^= ((py > ay) != (py > by)) & (px < ax + (py - ay) * dx / dy)
        if feather:
            fraction = ((px - ax) * dx + (py - ay) * dy).div(dx * dx + dy * dy).clamp_(0, 1)
            squared = (px - ax - fraction * dx).square() + (py - ay - fraction * dy).square()
            distance_squared = squared if distance_squared is None else torch.minimum(distance_squared, squared)
    if not feather:
        return inside.to(dtype=x.dtype)[None, None]
    distance = distance_squared.sqrt_() * inside
    fade = distance.amax().clamp(min=1, max=max(1, feather))
    return (distance / fade).clamp_(max=1)[None, None]


def painted_alpha(region, x, y, feather):
    box = region.mask_box or region.crop
    mask = region.alpha.to(device=x.device)[None, None]
    # Keep soft strokes and confine interpolation and feathering to the painted footprint.
    sx, sy = (x - box.x0).floor().long(), (y - box.y0).floor().long()
    inside_x, inside_y = (sx >= 0) & (sx < box.width), (sy >= 0) & (sy < box.height)
    support = ((mask[:, :, sy.clamp(0, box.height - 1)[:, None], sx.clamp(0, box.width - 1)] > 0)
               & inside_y[:, None] & inside_x)
    alpha = F.grid_sample(mask, sampling_grid(box, x, y), align_corners=False) * support
    if feather:
        edge = np.pad(support[0, 0].cpu().numpy().astype(np.uint8), 1)
        distance = cv2.distanceTransform(edge, cv2.DIST_L2, 5)[1:-1, 1:-1]
        width = max(1.0, min(feather, float(distance.max())))
        alpha *= torch.from_numpy(np.minimum(distance / width, 1)).to(x.device)
    return alpha


def paste_masked_regions(image, context, edited, feather, *, allow_resized=False):
    if not context.regions:
        return image
    patches = [patch[index:index + 1] for patch in edited for index in range(patch.shape[0])]
    if len(patches) != len(context.regions) or image.shape[0] != context.batch_size:
        raise ValueError("Region composite requires matching image batches and one edited crop per region in crop order.")

    result = image.clone()
    out_height, out_width = image.shape[1:3]
    scale_x, scale_y = out_width / context.source_size[0], out_height / context.source_size[1]
    device = image.device
    for region, patch in zip(context.regions, patches):
        cw, ch = region.content_size
        pw, ph = region.canvas_size
        height, width = patch.shape[1:3]
        if (height, width) != (ph, pw):
            if not allow_resized or width * ph != height * pw:
                raise ValueError(f"Region composite expected an edited crop with aspect {pw}:{ph}, got {width} × {height}.")
            cw, ch = max(1, round(cw * width / pw)), max(1, round(ch * height / ph))
        box = region.crop
        x0, x1 = max(0, math.floor(box.x0 * scale_x)), min(out_width, math.ceil(box.x1 * scale_x))
        y0, y1 = max(0, math.floor(box.y0 * scale_y)), min(out_height, math.ceil(box.y1 * scale_y))
        x = (torch.arange(x0, x1, dtype=torch.float32, device=device) + 0.5) / scale_x
        y = (torch.arange(y0, y1, dtype=torch.float32, device=device) + 0.5) / scale_y
        alpha = (polygon_alpha(x, y, region.corners, scale_x, scale_y, feather)
                 if region.corners else painted_alpha(region, x, y, feather))

        pixels = patch[:, :ch, :cw, :3].to(device=device, dtype=torch.float32).movedim(-1, 1)
        if allow_resized:
            target_height = min(ch, math.ceil(box.height * scale_y))
            target_width = min(cw, math.ceil(box.width * scale_x))
            if (target_height, target_width) != (ch, cw):
                pixels = F.interpolate(pixels, size=(target_height, target_width), mode="bicubic",
                                       align_corners=False, antialias=True)
        pixels = F.grid_sample(pixels, sampling_grid(box, x, y), mode="bicubic",
                               padding_mode="border", align_corners=False).clamp(0, 1)
        destination = result[region.batch:region.batch + 1, y0:y1, x0:x1, :3]
        destination.copy_(torch.lerp(destination.float(), pixels.movedim(1, -1), alpha.movedim(1, -1)).to(image.dtype))
    return result


class RPMaskedRegionCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPMaskedRegionCrop", display_name="RP Masked Region Crop", category=CATEGORY,
            description="Extract one crop per connected painted area or per manual quadrilateral, with context for editing.",
            inputs=[io.Image.Input("image"), io.Mask.Input("mask"),
                    io.Float.Input("context_padding", default=0.25, min=0, max=2, step=0.05),
                    io.Int.Input("working_side", default=1024, min=256, max=2048, step=32),
                    ManualRegions.Input("manual_boxes", optional=True)],
            outputs=[io.Image.Output(display_name="crops", is_output_list=True),
                     io.Image.Output(display_name="analysis", is_output_list=True),
                     RegionBounds.Output(display_name="selection_boxes", is_output_list=True),
                     RegionContext.Output(display_name="box_context")],
        )

    @classmethod
    def execute(cls, image, mask, context_padding, working_side, manual_boxes=None):
        return io.NodeOutput(*crop_masked_regions(image, mask, context_padding, working_side, manual_boxes or ()))


class RPMaskedRegionPaste(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPMaskedRegionPaste", display_name="RP Masked Region Paste", category=CATEGORY,
            description="Place edited crops on the final image at their original coordinates, scaled to the output size.",
            is_input_list=True,
            inputs=[io.Image.Input("image"), RegionContext.Input("box_context"),
                    io.Image.Input("edited", lazy=True),
                    io.Int.Input("feather", default=8, min=0, max=128, tooltip="Inner feather in output pixels.")],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def check_lazy_status(cls, image, box_context, edited, feather):
        return ["edited"] if box_context[0].regions and (not edited or edited[0] is None) else []

    @classmethod
    def execute(cls, image, box_context, edited, feather):
        return io.NodeOutput(paste_masked_regions(image[0], box_context[0], edited, feather[0]))


class RPDetailRegionCrop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPDetailRegionCrop", display_name="RP Detail Region Crop", category=CATEGORY,
            description="Prepare a tight square per selected detail and keep its subject label separate from the pixels.",
            inputs=[io.Image.Input("source_image"), io.Mask.Input("painted_mask"),
                    ManualRegions.Input("detail_regions", optional=True)],
            outputs=[io.Image.Output(display_name="detail_crops", is_output_list=True),
                     io.String.Output(display_name="subject_hints", is_output_list=True),
                     RegionContext.Output(display_name="detail_placement")],
        )

    @classmethod
    def execute(cls, source_image, painted_mask, detail_regions=None):
        return io.NodeOutput(*crop_detail_regions(source_image, painted_mask, detail_regions or ()))


class RPDetailRegionComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPDetailRegionComposite", display_name="RP Detail Region Composite", category=CATEGORY,
            description="Blend high-resolution detail crops inside their exact outlines after RP Tile Merge.",
            is_input_list=True,
            inputs=[io.Image.Input("merged_image"), RegionContext.Input("detail_placement"),
                    io.Image.Input("restored_details", lazy=True),
                    io.Int.Input("edge_feather", default=8, min=0, max=128,
                                 tooltip="Feather inward, in output pixels. Later selections are composited on top.")],
            outputs=[io.Image.Output(display_name="refined_image")],
        )

    @classmethod
    def check_lazy_status(cls, merged_image, detail_placement, restored_details, edge_feather):
        if detail_placement[0].regions and (not restored_details or restored_details[0] is None):
            return ["restored_details"]
        return []

    @classmethod
    def execute(cls, merged_image, detail_placement, restored_details, edge_feather):
        return io.NodeOutput(paste_masked_regions(
            merged_image[0], detail_placement[0], restored_details, edge_feather[0], allow_resized=True,
        ))


NODE_CLASS_MAPPINGS = {
    "RPMaskedRegionCrop": RPMaskedRegionCrop, "RPMaskedRegionPaste": RPMaskedRegionPaste,
    "RPDetailRegionCrop": RPDetailRegionCrop, "RPDetailRegionComposite": RPDetailRegionComposite,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RPMaskedRegionCrop": "RP Masked Region Crop", "RPMaskedRegionPaste": "RP Masked Region Paste",
    "RPDetailRegionCrop": "RP Detail Region Crop", "RPDetailRegionComposite": "RP Detail Region Composite",
}
