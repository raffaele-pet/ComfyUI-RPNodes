import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from comfy_api.latest import io

from .dense_grid_align import cv2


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


def crop_masked_regions(image, mask, context_padding, working_side, manual_boxes=()):
    batch, height, width, _ = image.shape
    if manual_boxes:
        selections = ((index, item.bounds, item, None)
                      for index in range(batch) for item in manual_boxes)
    else:
        selections = painted_regions(mask, batch, width, height)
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


def painted_alpha(region, grid, x, y, feather):
    box = region.crop
    mask = region.alpha.to(device=x.device)[None, None]
    # Keep soft strokes and confine interpolation and feathering to the painted footprint.
    sx, sy = (x - box.x0).floor().long(), (y - box.y0).floor().long()
    inside_x, inside_y = (sx >= 0) & (sx < box.width), (sy >= 0) & (sy < box.height)
    support = ((mask[:, :, sy.clamp(0, box.height - 1)[:, None], sx.clamp(0, box.width - 1)] > 0)
               & inside_y[:, None] & inside_x)
    alpha = F.grid_sample(mask, grid, align_corners=False) * support
    if feather:
        edge = np.pad(support[0, 0].cpu().numpy().astype(np.uint8), 1)
        distance = cv2.distanceTransform(edge, cv2.DIST_L2, 5)[1:-1, 1:-1]
        width = max(1.0, min(feather, float(distance.max())))
        alpha *= torch.from_numpy(np.minimum(distance / width, 1)).to(x.device)
    return alpha


def source_confidence(reference, edited):
    height, width = reference.shape[1:3]
    ratio = min(1.0, 256 / max(height, width))
    size = (max(1, round(height * ratio)), max(1, round(width * ratio)))
    ref = F.adaptive_avg_pool2d(reference[..., :3].float().movedim(-1, 1), size)
    candidate = F.adaptive_avg_pool2d(edited[..., :3].float().movedim(-1, 1), size)
    # Allow fine detail and moderate tone differences. Large changes at this scale replace scene content.
    error = (ref - candidate).abs().mean(dim=1, keepdim=True)
    error = F.avg_pool2d(error, 3, stride=1, padding=1, count_include_pad=False)
    return ((0.18 - error) / (0.18 - 0.075)).clamp_(0, 1)


def paste_masked_regions(image, context, edited, feather, reference=None):
    if not context.regions:
        return image
    patches = [patch[index:index + 1] for patch in edited for index in range(patch.shape[0])]
    if len(patches) != len(context.regions) or image.shape[0] != context.batch_size:
        raise ValueError("RP Masked Region Paste requires one edited crop per region in crop order.")

    references = (None,) * len(patches) if reference is None else [
        ref[index:index + 1] for ref in reference for index in range(ref.shape[0])
    ]
    if len(references) != len(patches):
        raise ValueError("RP Masked Region Paste requires one source reference per edited crop.")
    result = image.clone()
    out_height, out_width = image.shape[1:3]
    scale_x, scale_y = out_width / context.source_size[0], out_height / context.source_size[1]
    device = image.device
    for region, patch, source in zip(context.regions, patches, references):
        cw, ch = region.content_size
        pw, ph = region.canvas_size
        if tuple(patch.shape[1:3]) != (ph, pw):
            raise ValueError(f"RP Masked Region Paste expected {pw} × {ph} for the edited crop, got {patch.shape[2]} × {patch.shape[1]}.")
        box = region.crop
        x0, x1 = math.floor(box.x0 * scale_x), min(out_width, math.ceil(box.x1 * scale_x))
        y0, y1 = math.floor(box.y0 * scale_y), min(out_height, math.ceil(box.y1 * scale_y))
        x = (torch.arange(x0, x1, dtype=torch.float32, device=device) + 0.5) / scale_x
        y = (torch.arange(y0, y1, dtype=torch.float32, device=device) + 0.5) / scale_y
        gy, gx = torch.meshgrid(2 * (y - box.y0) / box.height - 1,
                                2 * (x - box.x0) / box.width - 1, indexing="ij")
        grid = torch.stack((gx, gy), dim=-1)[None]
        alpha = (polygon_alpha(x, y, region.corners, scale_x, scale_y, feather)
                 if region.corners else painted_alpha(region, grid, x, y, feather))

        patch = patch[:, :ch, :cw, :3].to(device=device, dtype=torch.float32)
        if source is not None:
            if tuple(source.shape[1:3]) != (ph, pw):
                raise ValueError("RP Masked Region Paste requires the unedited crop at the same canvas size as the edited crop.")
            confidence = source_confidence(source[:, :ch, :cw].to(device=device), patch)
            alpha *= F.grid_sample(confidence, grid, padding_mode="border", align_corners=False)
        pixels = patch.movedim(-1, 1)
        pixels = F.grid_sample(pixels, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(0, 1)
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
                    io.Int.Input("feather", default=8, min=0, max=128, tooltip="Inner feather in output pixels."),
                    io.Image.Input("reference", optional=True,
                                   tooltip="Original working crops. Rejects major local changes before blending the edits.")],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def check_lazy_status(cls, image, box_context, edited, feather, reference=None):
        return ["edited"] if box_context[0].regions and (not edited or edited[0] is None) else []

    @classmethod
    def execute(cls, image, box_context, edited, feather, reference=None):
        return io.NodeOutput(paste_masked_regions(image[0], box_context[0], edited, feather[0], reference))


NODE_CLASS_MAPPINGS = {"RPMaskedRegionCrop": RPMaskedRegionCrop, "RPMaskedRegionPaste": RPMaskedRegionPaste}
NODE_DISPLAY_NAME_MAPPINGS = {"RPMaskedRegionCrop": "RP Masked Region Crop", "RPMaskedRegionPaste": "RP Masked Region Paste"}
