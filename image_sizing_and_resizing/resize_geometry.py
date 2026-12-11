import torch
import torch.nn.functional as F

from comfy.utils import common_upscale


UPSCALE_METHODS = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]
RESIZE_MODES = [
    "stretch",
    "resize",
    "pad",
    "pad_edge",
    "pad_edge_pixel",
    "crop",
    "pillarbox_blur",
    "total_pixels",
]
CROP_POSITIONS = ["center", "top", "bottom", "left", "right"]


def _parse_color(text, channels, dtype, device):
    try:
        values = [float(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError:
        values = []
    if not values:
        values = [0.0, 0.0, 0.0]
    if max(values) > 1.0:
        values = [value / 255.0 for value in values]
    while len(values) < channels:
        values.append(values[-1])
    return torch.tensor(values[:channels], dtype=dtype, device=device).clamp(0.0, 1.0)


def _resize_nchw(tensor, width, height, method):
    return common_upscale(tensor, width, height, method, crop="disabled")


def _resize_image(image, width, height, method):
    return _resize_nchw(image.movedim(-1, 1), width, height, method).movedim(1, -1)


def _crop_box(width, height, target_ratio, position):
    source_ratio = width / height
    if source_ratio > target_ratio:
        crop_width, crop_height = max(1, round(height * target_ratio)), height
    else:
        crop_width, crop_height = width, max(1, round(width / target_ratio))

    if position == "left":
        x = 0
    elif position == "right":
        x = width - crop_width
    else:
        x = (width - crop_width) // 2

    if position == "top":
        y = 0
    elif position == "bottom":
        y = height - crop_height
    else:
        y = (height - crop_height) // 2
    return x, y, crop_width, crop_height


def _padding(target_width, target_height, width, height, position):
    extra_width = max(0, target_width - width)
    extra_height = max(0, target_height - height)
    if position == "left":
        left, right = 0, extra_width
    elif position == "right":
        left, right = extra_width, 0
    else:
        left, right = extra_width // 2, extra_width - extra_width // 2
    if position == "top":
        top, bottom = 0, extra_height
    elif position == "bottom":
        top, bottom = extra_height, 0
    else:
        top, bottom = extra_height // 2, extra_height - extra_height // 2
    return left, right, top, bottom


def _blur(image, sigma):
    radius = max(1, int(3.0 * sigma))
    coords = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = image.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    image = F.conv2d(image, horizontal, padding=(0, radius), groups=channels)
    return F.conv2d(image, vertical, padding=(radius, 0), groups=channels)


def _pad_image(image, target_width, target_height, position, mode, color):
    batch, height, width, channels = image.shape
    left, right, top, bottom = _padding(target_width, target_height, width, height, position)

    if mode == "pillarbox_blur":
        scale = max(target_width / width, target_height / height)
        bg_width, bg_height = max(1, round(width * scale)), max(1, round(height * scale))
        background = _resize_image(image, bg_width, bg_height, "bilinear")
        x = max(0, (bg_width - target_width) // 2)
        y = max(0, (bg_height - target_height) // 2)
        background = background[:, y : y + target_height, x : x + target_width, :]
        background = _blur(background.movedim(-1, 1), max(1.0, 0.006 * min(target_width, target_height)))
        background = (background * 0.35).clamp(0.0, 1.0).movedim(1, -1)
        background[:, top : top + height, left : left + width, :] = image
        return background, (left, right, top, bottom)

    if mode == "pad_edge_pixel":
        output = F.pad(image.movedim(-1, 1), (left, right, top, bottom), mode="replicate").movedim(1, -1)
        return output, (left, right, top, bottom)

    if mode == "pad_edge":
        output = torch.empty(
            (batch, target_height, target_width, channels), dtype=image.dtype, device=image.device
        )
        output[:, :, :, :] = image.mean(dim=(1, 2), keepdim=True)
        if top:
            output[:, :top, :, :] = image[:, 0, :, :].mean(dim=1, keepdim=True).unsqueeze(1)
        if bottom:
            output[:, top + height :, :, :] = image[:, -1, :, :].mean(dim=1, keepdim=True).unsqueeze(1)
        if left:
            output[:, :, :left, :] = image[:, :, 0, :].mean(dim=1, keepdim=True).unsqueeze(1)
        if right:
            output[:, :, left + width :, :] = image[:, :, -1, :].mean(dim=1, keepdim=True).unsqueeze(1)
        output[:, top : top + height, left : left + width, :] = image
        return output, (left, right, top, bottom)

    fill = _parse_color(color, channels, image.dtype, image.device)
    output = fill.view(1, 1, 1, channels).repeat(batch, target_height, target_width, 1)
    output[:, top : top + height, left : left + width, :] = image
    return output, (left, right, top, bottom)


def _pad_mask(mask, target_width, target_height, pads, fill=1.0):
    left, right, top, bottom = pads
    output = torch.full(
        (mask.shape[0], target_height, target_width), fill, dtype=mask.dtype, device=mask.device
    )
    output[:, top : top + mask.shape[1], left : left + mask.shape[2]] = mask
    return output
