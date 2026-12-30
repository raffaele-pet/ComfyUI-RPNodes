"""Reads what the room editor saved in the node."""
import json
import re
from pathlib import Path, PurePosixPath


MAX_MATERIALS = 20
OPEN_EDITOR = "Open the room editor, place the objects and press Save."
MATERIALS = Path(__file__).parent / "materials"


def image_key(image):
    """Same key as `imageLocation` in room_composer.js: folder type and path of the selected photo."""
    match = re.search(r" \[(input|output|temp)\]$", image)
    path = image[:match.start()] if match else image
    parts = [part for part in PurePosixPath(path.replace("\\", "/")).parts if part not in ("", ".")]
    return "/".join([match.group(1) if match else "input", *parts])


def is_number(value, minimum=None):
    return type(value) in (int, float) and abs(value) < 1e9 and (minimum is None or value > minimum)


def saved_scene(data, image):
    """The drawing saved for this photo. Every message says what to do next."""
    if not data:
        raise ValueError(OPEN_EDITOR)
    try:
        state = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError("The saved room scene cannot be read. " + OPEN_EDITOR) from error
    rooms = state.get("rooms") if isinstance(state, dict) and state.get("version") == 1 else None
    if not isinstance(rooms, dict):
        raise ValueError("The saved room scene cannot be read. " + OPEN_EDITOR)
    result = (rooms.get(image_key(image)) or {}).get("result")
    if not isinstance(result, dict):
        raise ValueError("This photo has no saved scene yet. " + OPEN_EDITOR)
    size, materials = result.get("size"), result.get("materials")
    if (not isinstance(size, list) or len(size) != 2 or not all(type(value) is int and 0 < value <= 32768 for value in size)
            or not isinstance(materials, list) or len(materials) > MAX_MATERIALS):
        raise ValueError("The saved room scene cannot be read. " + OPEN_EDITOR)
    for material in materials:
        if (not isinstance(material, dict) or not isinstance(material.get("source"), str)
                or not all(is_number(material.get(name), 0) for name in ("tile", "extent", "span"))
                or not is_number(material.get("rotation"))):
            raise ValueError("A saved material cannot be read. " + OPEN_EDITOR)
    position = result.get("position", [0, 0])
    if not isinstance(position, list) or len(position) != 2 or not all(type(value) is int and value >= 0 for value in position):
        raise ValueError("The saved room scene cannot be read. " + OPEN_EDITOR)
    return result


def file_in(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not name or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"A file of the saved scene is missing: {name}. " + OPEN_EDITOR)
    return path


def material_color(source):
    """The color of a material without a picture, or None."""
    return source.removeprefix("color:") if re.fullmatch(r"color:#[0-9a-f]{6}", source) else None


def material_file(source, input_directory):
    """Presets ship with the node; custom materials are in ComfyUI/input."""
    if source.startswith("preset:"):
        return file_in(MATERIALS, source.removeprefix("preset:") + ".jpg")
    return file_in(input_directory, source)
