import math

import torch

from comfy import model_management
from comfy_api.latest import io
from nodes import MAX_RESOLUTION

from .image_size import (
    IMAGE_RATIOS,
    MULTIPLE_HINTS,
    align_dimensions,
    area_dimensions,
    aspect_ratio_input,
    megapixels_input,
    multiple_input,
)
from .resize_geometry import (
    CROP_POSITIONS,
    RESIZE_MODES,
    UPSCALE_METHODS,
    _crop_box,
    _pad_image,
    _pad_mask,
    _resize_image,
    _resize_nchw,
)


_LEGACY_MULTIPLES = {"4", "64", "128", "256", "512"}
_SCALE_TO_MULTIPLE = "scale to multiple"
_STRETCH_TO_MULTIPLE = "stretch to multiple"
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
    elif mode == "scale by longer side":
        side = max(width, height)
        scale = (resize_type["longer_size"] or side) / side
    elif mode == "scale by shorter side":
        side = min(width, height)
        scale = (resize_type["shorter_size"] or side) / side
    elif mode == "scale by factor":
        scale = resize_type["factor"]
    elif mode == "scale to total pixels":
        return area_dimensions(width, height, resize_type["megapixels"])
    elif mode == "scale to aspect ratio":
        return area_dimensions(*IMAGE_RATIOS[resize_type["aspect_ratio"]], resize_type["megapixels"])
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

        def geometry_options(modes, default="stretch"):
            return [
                io.Combo.Input("keep_proportion", modes, default=default),
                io.Combo.Input("crop_position", CROP_POSITIONS, default="center",
                               tooltip="Anchor used for cropping or padding."),
                io.String.Input("pad_color", default="0, 0, 0", tooltip="RGB values for solid padding."),
            ]

        megapixels = megapixels_input()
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
                    option("scale by factor", [
                        io.Float.Input("factor", default=1.0, min=0.01, max=8.0, step=0.01),
                    ]),
                    option("scale to total pixels", [megapixels]),
                    option("scale to aspect ratio", [
                        aspect_ratio_input(),
                        megapixels,
                        *geometry_options(canvas_modes, default="crop"),
                    ]),
                    option("scale by longer side", [dimension("longer_size")]),
                    option("scale by shorter side", [dimension("shorter_size")]),
                    option("scale width", [dimension("width")]),
                    option("scale height", [dimension("height")]),
                    option(_SCALE_TO_MULTIPLE, []),
                    option(_STRETCH_TO_MULTIPLE, []),
                    option("match size", [
                        io.MultiType.Input("match", [io.Image, io.Mask],
                                           tooltip="Reference size before alignment. Use multiple = 1 for an exact match."),
                        *geometry_options(canvas_modes),
                    ]),
                ]),
                io.Combo.Input("upscale_method", [*UPSCALE_METHODS, _VSR], default="lanczos"),
                multiple_input("Round to the nearest multiple. 'scale to multiple' and 'stretch to multiple' round down."),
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
        return multiple in MULTIPLE_HINTS or multiple in _LEGACY_MULTIPLES

    @classmethod
    def execute(cls, image, resize_type, upscale_method, multiple, device, mask=None):
        batch, source_height, source_width, _ = image.shape
        mode = resize_type["resize_type"]
        keep = resize_type.get("keep_proportion", "stretch")
        position = resize_type.get("crop_position", "center")
        if mode in (_SCALE_TO_MULTIPLE, _STRETCH_TO_MULTIPLE):
            multiple = int(multiple)
            width = source_width // multiple * multiple
            height = source_height // multiple * multiple
            if mode == _STRETCH_TO_MULTIPLE:
                width, height = max(multiple, width), max(multiple, height)
            elif not width or not height:
                width, height = source_width, source_height
        else:
            width, height = _target_size(resize_type, source_width, source_height)
            if keep == "resize":
                scale = min(width / source_width, height / source_height)
                width, height = source_width * scale, source_height * scale
            elif keep == "total_pixels":
                area = width * height
                source_ratio = source_width / source_height
                width, height = math.sqrt(area * source_ratio), math.sqrt(area / source_ratio)
            width, height = align_dimensions(width, height, multiple)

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
        if mode == _SCALE_TO_MULTIPLE:
            scale_width, scale_height = width / source_width, height / source_height
            if scale_width >= scale_height:
                resized_width = width
                resized_height = max(height, math.ceil(source_height * scale_width))
            else:
                resized_width = max(width, math.ceil(source_width * scale_height))
                resized_height = height
        elif use_padding:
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

        if mode == _SCALE_TO_MULTIPLE and (resized_width, resized_height) != (width, height):
            left = (resized_width - width) // 2
            top = (resized_height - height) // 2
            image = image[:, top:top + height, left:left + width, :]
            mask = mask[:, top:top + height, left:left + width]
        elif use_padding and (resized_width, resized_height) != (width, height):
            image, pads = _pad_image(image, width, height, position, keep, resize_type.get("pad_color", "0, 0, 0"))
            mask = _pad_mask(mask, width, height, pads)

        return io.NodeOutput(image.cpu(), image.shape[2], image.shape[1], mask.cpu())


NODE_CLASS_MAPPINGS = {"RPResizeImage": RPResizeImage}
NODE_DISPLAY_NAME_MAPPINGS = {"RPResizeImage": "RP Resize Image"}
