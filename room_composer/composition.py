"""Pixel work of RP Room Composer. It needs only NumPy and Pillow, so it can be tested without ComfyUI."""
import math

import numpy as np
from PIL import Image


SAMPLE_SIZE = 1024
FOUR_MEGAPIXELS = 2048 * 2048
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def output_size(width, height, choice):
    """Size of every scene output. The editor draws the objects at this size, see `drawingSize` in scene.js."""
    if choice != "4 MP":
        return width, height
    scale = math.sqrt(FOUR_MEGAPIXELS / (width * height))
    return max(1, math.floor(width * scale + 0.5)), max(1, math.floor(height * scale + 0.5))


def resize(pixels, width, height):
    """Lanczos for float images with any number of channels."""
    if pixels.shape[:2] == (height, width):
        return pixels
    channels = [Image.fromarray(pixels[..., index]).resize((width, height), Image.Resampling.LANCZOS)
                for index in range(pixels.shape[2])]
    return np.clip(np.stack([np.asarray(channel) for channel in channels], axis=-1), 0, 1)


def place_layer(image, position, canvas_size, size):
    """The cropped drawing of the objects back in the whole frame, as premultiplied RGBA."""
    pixels = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255
    canvas = np.zeros((canvas_size[1], canvas_size[0], 4), dtype=np.float32)
    x, y = position
    if x < 0 or y < 0 or x + pixels.shape[1] > canvas_size[0] or y + pixels.shape[0] > canvas_size[1]:
        raise ValueError("The saved objects do not fit the photo. Open the room editor and save the scene again.")
    canvas[y:y + pixels.shape[0], x:x + pixels.shape[1], :3] = pixels[..., :3] * pixels[..., 3:]
    canvas[y:y + pixels.shape[0], x:x + pixels.shape[1], 3] = pixels[..., 3]
    return resize(canvas, *size)


def over(photo, layer):
    return photo * (1 - layer[..., 3:]) + layer[..., :3]


def grayscale(layer):
    """The textured objects in shades of gray on black."""
    return np.repeat((layer[..., :3] @ LUMA)[..., None], 3, axis=-1)


def material_sample(image, tile, rotation, span, extent=1.0):
    """
    A flat, square piece of a material `span` meters wide, with the scale and rotation chosen on the object.

    `tile` is the real width of one repetition in meters and `extent` the part of it covered by the image.
    """
    source = image.convert("RGB")
    scale = tile * extent / span * SAMPLE_SIZE / source.width
    if scale < 1:
        # A repeated pattern does not shrink well: first bring one repetition to its size, with its neighbors around it.
        size = max(1, round(source.width * scale)), max(1, round(source.height * scale))
        margin = math.ceil(3 / scale)
        wrapped = wrap(np.asarray(source), -margin, source.width + margin, -margin, source.height + margin)
        box = (margin, margin, margin + source.width, margin + source.height)
        scale = source.width * scale / size[0]
        source = Image.fromarray(wrapped).resize(size, Image.Resampling.LANCZOS, box=box)
    angle = math.radians(rotation)
    cos, sin = math.cos(angle) / scale, math.sin(angle) / scale
    reach = SAMPLE_SIZE / 2 * (abs(cos) + abs(sin))
    first = math.floor(-reach) - 3
    last = math.ceil(reach) + 3
    patch = Image.fromarray(wrap(np.asarray(source), first, last, first, last))
    half = SAMPLE_SIZE / 2
    transform = (cos, sin, -half * (cos + sin) - first, -sin, cos, half * (sin - cos) - first)
    return patch.transform((SAMPLE_SIZE, SAMPLE_SIZE), Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC)


def wrap(pixels, left, right, top, bottom):
    rows = np.arange(top, bottom) % pixels.shape[0]
    columns = np.arange(left, right) % pixels.shape[1]
    return np.ascontiguousarray(pixels[rows][:, columns])
