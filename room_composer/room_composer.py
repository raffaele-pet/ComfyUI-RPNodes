import asyncio
import hashlib
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image

import folder_paths
from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker
from nodes import LoadImage
from server import PromptServer

from . import composition, room_mesh
from .scene import MAX_MATERIALS, file_in, material_color, material_file, saved_scene


FOLDER = Path(__file__).parent
FIXED_OUTPUTS = 2
PREVIEW_SIDE = 1024


def to_tensor(pixels):
    return torch.from_numpy(np.ascontiguousarray(pixels, dtype=np.float32))[None]


def light_photo(image, side, scene=None):
    """
    A small copy of the photo in the temporary folder: from another computer the original can take many seconds to show up.

    For the node, `scene` is the saved picture to show in place of the photo, or an empty text. That copy declares the size of the photo.
    """
    name, folder = folder_paths.annotated_filepath(image)
    inputs = folder_paths.get_input_directory()
    path = file_in(folder or inputs, name)
    shown = file_in(inputs, scene) if scene else path
    state = "|".join(f"{file}|{file.stat().st_mtime_ns}|{file.stat().st_size}" for file in (path, shown))
    key = hashlib.sha1(f"{state}|{side}|{scene is None}".encode()).hexdigest()
    temporary = Path(folder_paths.get_temp_directory()) / "rp_room_composer"
    copy = next(temporary.glob(f"{key}_*.jpg"), None)
    if copy is None:
        with Image.open(path) as photo, Image.open(shown) as source:
            width, height = composition.photo_size(photo)
            data = composition.light_copy(source, side, None if scene is None else (width, height))
        temporary.mkdir(parents=True, exist_ok=True)
        copy = temporary / f"{key}_{width}x{height}.jpg"
        copy.write_bytes(data)
    width, height = map(int, copy.stem.split("_")[1].split("x"))
    return {"filename": copy.name, "subfolder": temporary.name, "type": "temp", "width": width, "height": height}


def compose_room(image, scene_data, output_size):
    scene = saved_scene(scene_data, image)
    inputs = folder_paths.get_input_directory()
    photo = LoadImage().load_image(image)[0][0, ..., :3].cpu().numpy()
    size = composition.output_size(photo.shape[1], photo.shape[0], output_size)

    objects = np.zeros((size[1], size[0], 4), dtype=np.float32)
    if scene.get("objects"):
        with Image.open(file_in(inputs, scene["objects"])) as layer:
            objects = composition.place_layer(layer, scene["position"], scene["size"], size)
    samples = []
    for material in scene["materials"]:
        if color := material_color(material["source"]):
            sample = Image.new("RGB", (composition.SAMPLE_SIZE, composition.SAMPLE_SIZE), color)
        else:
            with Image.open(material_file(material["source"], inputs)) as source:
                sample = composition.material_sample(
                    source, material["tile"], material["rotation"], material["span"], material["extent"])
        samples.append(to_tensor(np.asarray(sample, dtype=np.float32) / 255))
    # The editor removes the unused outputs. A workflow that still uses one stops there with an explanation.
    unused = [ExecutionBlocker(f"RP Room Composer: material output {index + 1} is not in the saved scene.")
              for index in range(len(samples), MAX_MATERIALS)]
    return (
        to_tensor(composition.over(composition.resize(photo, *size), objects)),
        to_tensor(objects[..., 3]),
        *samples, *unused,
    )


class RPRoomComposer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RPRoomComposer", display_name="RP Room Composer", category="RP/room_composer",
            description="Turn a photo of a room into a 3D scene, place 3D models with real measures and dress them with materials. "
                        "Open the editor from the node; every material becomes its own output.",
            search_aliases=["atrium", "3d room", "furniture", "materials", "texture"],
            inputs=[
                io.Combo.Input("image", options=LoadImage.INPUT_TYPES()["required"]["image"][0], upload=io.UploadType.image,
                               tooltip="Photo of the room."),
                io.String.Input("scene_data", default="", dynamic_prompts=False, socketless=True),
                io.Combo.Input("output_size", options=["4 MP", "Original"], default="4 MP",
                               tooltip="Size of the image and the mask, with the proportions of the photo. The 3D objects are drawn at 4 MP or more, "
                                       "not enlarged. Material outputs are 1024 x 1024."),
            ],
            outputs=[
                io.Image.Output(display_name="rough_image", tooltip="The photo with the textured objects, as in the editor."),
                io.Mask.Output(display_name="object_mask", tooltip="Silhouette of the objects."),
                *(io.Image.Output(display_name=f"material_{index + 1}", tooltip="1024 x 1024 sample of a material or color, with the scale and rotation used on most of its surface.")
                  for index in range(MAX_MATERIALS)),
            ],
        )

    @classmethod
    def validate_inputs(cls, image, scene_data):
        valid = LoadImage.VALIDATE_INPUTS(image)
        if valid is not True:
            return valid
        try:
            saved_scene(scene_data, image)
        except ValueError as error:
            return str(error)
        return True

    @classmethod
    def fingerprint_inputs(cls, image, scene_data, output_size):
        return LoadImage.IS_CHANGED(image)

    @classmethod
    def execute(cls, image, scene_data, output_size):
        return io.NodeOutput(*compose_room(image, scene_data, output_size))


if getattr(PromptServer, "instance", None) is not None:
    # Outside WEB_DIRECTORY, where ComfyUI would load every script at startup: only a workflow with this node needs the 3D editor.
    @PromptServer.instance.routes.get("/rp/room-composer/{folder:editor|materials}/{name:.+}")
    async def asset(request):
        try:
            path = file_in(FOLDER / request.match_info["folder"], request.match_info["name"])
        except ValueError:
            return web.Response(status=404)
        response = web.FileResponse(path)
        # aiohttp also "compresses" the empty body of a 304, and those bytes would break the next answer on the connection.
        asks_again = "If-None-Match" in request.headers or "If-Modified-Since" in request.headers
        if path.suffix in {".js", ".mjs", ".css", ".json"} and not asks_again:
            response.enable_compression()
        return response

    @PromptServer.instance.routes.get("/rp/room-composer/photo")
    async def photo(request):
        try:
            side = min(4096, max(64, int(request.query.get("side", 1024))))
            return web.json_response(await asyncio.to_thread(light_photo, request.query.get("image", ""), side))
        except (OSError, ValueError):
            return web.Response(status=404)

    @PromptServer.instance.routes.get("/rp/room-composer/preview")
    async def preview(request):
        try:
            return web.json_response(await asyncio.to_thread(
                light_photo, request.query.get("image", ""), PREVIEW_SIDE, request.query.get("scene", "")))
        except (OSError, ValueError):
            return web.Response(status=404)

    @PromptServer.instance.routes.get("/rp/room-composer/room")
    async def room(request):
        folder = folder_paths.get_directory_by_type(request.query.get("type", "output"))
        try:
            path = file_in(folder, request.query.get("path", "")) if folder else None
        except ValueError:
            path = None
        if path is None or path.suffix.lower() != ".glb":
            return web.Response(status=404)
        body = await asyncio.to_thread(lambda: room_mesh.compact(*room_mesh.read_glb(path.read_bytes())))
        return web.Response(body=body, content_type="application/octet-stream", headers={"Content-Encoding": "gzip"})

NODE_CLASS_MAPPINGS = {"RPRoomComposer": RPRoomComposer}
NODE_DISPLAY_NAME_MAPPINGS = {"RPRoomComposer": "RP Room Composer"}
