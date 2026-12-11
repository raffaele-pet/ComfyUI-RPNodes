import math

import torch

from comfy import model_management
from comfy_api.latest import io
from comfy_extras.nodes_resolution import ASPECT_RATIOS, AspectRatio
from nodes import MAX_RESOLUTION

from .smart_image_resize import (
    CROP_POSITIONS,
    RESIZE_MODES,
    UPSCALE_METHODS,
    _crop_box,
    _pad_image,
    _pad_mask,
    _resize_image,
    _resize_nchw,
)


_MULTIPLE_HINTS = {
    "1": "Exact size",
    "2": "Even dimensions / H.264",
    "8": "U-Net Image Models (e.g. SDXL)",
    "16": "Transformer Image Models (e.g. FLUX)",
    "32": "Video Models (e.g. MiniMax H3)",
}
_LEGACY_MULTIPLES = {"4", "64", "128", "256", "512"}
_VSR = "nvidia_rtx_vsr"


def _target_size(resize_type, width, height):
    mode = resize_type["resize_type"]
    if mode == "match size":
        match_height, match_width = resize_type["match"].shape[1:3]
        return match_width, match_height
    if mode == "scale dimensions":
        target_width, target_height = resize_type["width"], resize_type["height"]
        if target_width and target_height:
            return target_width, target_height
        if target_width or target_height:
            scale = target_width / width if target_width else target_height / height
        else:
            return width, height
    elif mode == "scale width":
        scale = (resize_type["width"] or width) / width
    elif mode == "scale height":
        scale = (resize_type["height"] or height) / height
    elif mode == "scale longer dimension":
        side = max(width, height)
        scale = (resize_type["longer_size"] or side) / side
    elif mode == "scale shorter dimension":
        side = min(width, height)
        scale = (resize_type["shorter_size"] or side) / side
    elif mode == "scale by factor":
        scale = resize_type["multiplier"]
    elif mode == "scale total pixels":
        scale = math.sqrt(resize_type["megapixels"] * 1024**2 / (width * height))
    elif mode == "scale aspect ratio":
        ratio_width, ratio_height = ASPECT_RATIOS[resize_type["aspect_ratio"]]
        scale = math.sqrt(resize_type["megapixels"] * 1024**2 / (ratio_width * ratio_height))
        return ratio_width * scale, ratio_height * scale
    else:
        raise ValueError(f"Unsupported resize type: {mode}")
    return width * scale, height * scale


def _resize_with_vsr(image, width, height):
    height_in, width_in = image.shape[1:3]
    if width < width_in or height < height_in:
        return _resize_image(image, width, height, "bilinear")

    try:
        import nvvfx
    except ImportError as error:
        raise RuntimeError("RTX Video Super Resolution requires nvidia-vfx and a compatible NVIDIA GPU.") from error

    channels = image.shape[-1]
    rgb = image.expand(-1, -1, -1, 3) if channels == 1 else image[..., :3]
    frames = rgb.movedim(-1, 1).cuda().contiguous()
    with nvvfx.VideoSuperRes(nvvfx.effects.QualityLevel.ULTRA) as effect:
        effect.output_width = math.ceil(width / 8) * 8
        effect.output_height = math.ceil(height / 8) * 8
        effect.load()
        enhanced = [torch.from_dlpack(effect.run(frame).image).clone() for frame in frames]
    result = torch.stack(enhanced).movedim(1, -1).to(image)
    if result.shape[1:3] != (height, width):
        result = _resize_image(result, width, height, "bilinear")
    if channels == 1:
        return result.mean(dim=-1, keepdim=True)
    if channels == 4:
        return torch.cat((result, _resize_image(image[..., 3:], width, height, "bilinear")), dim=-1)
    return result


class RPResizeImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        def dimension(name):
            return io.Int.Input(name, default=512, min=0, max=MAX_RESOLUTION,
                                tooltip="Use 0 for automatic sizing.")

        def geometry_options(modes):
            return [
                io.Combo.Input("keep_proportion", modes, default="stretch"),
                io.Combo.Input("crop_position", CROP_POSITIONS, default="center",
                               tooltip="Anchor used for cropping or padding."),
                io.String.Input("pad_color", default="0, 0, 0", tooltip="RGB values for solid padding."),
            ]

        megapixels = io.Float.Input("megapixels", default=1.0, min=0.01, max=16.0, step=0.01)
        canvas_modes = [mode for mode in RESIZE_MODES if mode not in {"resize", "total_pixels"}]
        option = io.DynamicCombo.Option
        return io.Schema(
            node_id="RPResizeImage",
            display_name="RP Resize Image",
            category="RP/Image sizing and resizing",
            description="Resize an image and its mask together, with optional pixel-grid alignment.",
            inputs=[
                io.Image.Input("image"),
                io.Mask.Input("mask", optional=True),
                io.DynamicCombo.Input("resize_type", options=[
                    option("scale dimensions", [dimension("width"), dimension("height"),
                                                *geometry_options(RESIZE_MODES)]),
                    option("scale aspect ratio", [
                        io.Combo.Input("aspect_ratio", AspectRatio, default=AspectRatio.SQUARE,
                                       tooltip="Target canvas ratio before alignment to the selected multiple."),
                        megapixels,
                        *geometry_options(canvas_modes),
                    ]),
                    option("scale by factor", [
                        io.Float.Input("multiplier", display_name="factor", default=1.0, min=0.01, max=8.0, step=0.01),
                    ]),
                    option("scale longer dimension", [dimension("longer_size")]),
                    option("scale shorter dimension", [dimension("shorter_size")]),
                    option("scale width", [dimension("width")]),
                    option("scale height", [dimension("height")]),
                    option("scale total pixels", [megapixels]),
                    option("match size", [
                        io.MultiType.Input("match", [io.Image, io.Mask],
                                           tooltip="Reference size before alignment. Use multiple = 1 for an exact match."),
                        *geometry_options(canvas_modes),
                    ]),
                ]),
                io.Combo.Input("upscale_method", [*UPSCALE_METHODS, _VSR], default="lanczos"),
                io.Combo.Input("multiple", list(_MULTIPLE_HINTS), default="2",
                               tooltip="Round each side to the nearest selected multiple.",
                               extra_dict={"rp_multiple_hints": _MULTIPLE_HINTS}),
                io.Combo.Input("device", ["cpu", "gpu"], default="cpu",
                               tooltip="Lanczos runs on CPU. RTX VSR uses an NVIDIA GPU."),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Mask.Output(display_name="mask"),
            ],
        )

    @classmethod
    def validate_inputs(cls, multiple):
        # Older prompts can keep the grid they were saved with.
        return multiple in _MULTIPLE_HINTS or multiple in _LEGACY_MULTIPLES

    @classmethod
    def execute(cls, image, resize_type, upscale_method, multiple, device, mask=None):
        batch, source_height, source_width, _ = image.shape
        width, height = _target_size(resize_type, source_width, source_height)
        keep = resize_type.get("keep_proportion", "stretch")
        position = resize_type.get("crop_position", "center")
        source_ratio = source_width / source_height
        if keep == "resize":
            scale = min(width / source_width, height / source_height)
            width, height = source_width * scale, source_height * scale
        elif keep == "total_pixels":
            area = width * height
            width, height = math.sqrt(area * source_ratio), math.sqrt(area / source_ratio)

        multiple = int(multiple)
        width = max(multiple, round(width / multiple) * multiple)
        height = max(multiple, round(height / multiple) * multiple)

        compute_device = model_management.get_torch_device() if device == "gpu" and upscale_method != "lanczos" else "cpu"
        image = image.to(compute_device)
        if mask is not None:
            mask = mask.to(compute_device)
            if mask.shape[0] == 1:
                mask = mask.expand(batch, -1, -1)
            elif mask.shape[0] != batch:
                raise ValueError("Connect one mask or one mask per image.")
            if mask.shape[1:3] != (source_height, source_width):
                mask = _resize_nchw(mask.unsqueeze(1), source_width, source_height, "bilinear").squeeze(1)

        use_padding = keep.startswith("pad") or keep == "pillarbox_blur"
        if use_padding:
            scale = min(width / source_width, height / source_height)
            resized_width = max(1, round(source_width * scale))
            resized_height = max(1, round(source_height * scale))
        else:
            resized_width, resized_height = width, height
            if keep == "crop":
                x, y, crop_width, crop_height = _crop_box(source_width, source_height, width / height, position)
                image = image[:, y:y + crop_height, x:x + crop_width, :]
                if mask is not None:
                    mask = mask[:, y:y + crop_height, x:x + crop_width]

        if image.shape[1:3] != (resized_height, resized_width):
            if upscale_method == _VSR:
                image = _resize_with_vsr(image, resized_width, resized_height)
            elif upscale_method == "lanczos" and image.shape[-1] == 1:
                # ComfyUI's Pillow Lanczos squeezes a single input channel.
                image = _resize_image(image.expand(-1, -1, -1, 3),
                                      resized_width, resized_height, "lanczos")[..., :1]
            else:
                image = _resize_image(image, resized_width, resized_height, upscale_method)
        if mask is None:
            mask = image.new_zeros(image.shape[:3])
        elif mask.shape[1:3] != (resized_height, resized_width):
            if upscale_method == "lanczos":
                mask = _resize_image(mask.unsqueeze(-1).expand(-1, -1, -1, 3),
                                     resized_width, resized_height, "lanczos")[..., 0]
            else:
                method = "bilinear" if upscale_method == _VSR else upscale_method
                mask = _resize_nchw(mask.unsqueeze(1), resized_width, resized_height, method).squeeze(1)
                mask = mask.clamp(0, 1)

        if use_padding and (resized_width, resized_height) != (width, height):
            image, pads = _pad_image(image, width, height, position, keep, resize_type.get("pad_color", "0, 0, 0"))
            mask = _pad_mask(mask, width, height, pads)

        return io.NodeOutput(image.cpu(), image.shape[2], image.shape[1], mask.cpu())


NODE_CLASS_MAPPINGS = {"RPResizeImage": RPResizeImage}
NODE_DISPLAY_NAME_MAPPINGS = {"RPResizeImage": "RP Resize Image"}
