"""Sends the room built by MoGe to the editor in a form that travels well, for a ComfyUI on another computer."""
import gzip
import json
import struct

import numpy as np


INDEX_TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4"}


def read_glb(data):
    """Positions, UVs and triangles of the first mesh of a GLB file."""
    magic, _version, _length, json_length, _kind = struct.unpack_from("<4sIIII", data)
    if magic != b"glTF":
        raise ValueError("Not a GLB file.")
    document = json.loads(data[20:20 + json_length])
    start = 20 + json_length + 8
    primitive = document["meshes"][0]["primitives"][0]

    def read(index, width):
        accessor = document["accessors"][index]
        view = document["bufferViews"][accessor["bufferView"]]
        kind = "<f4" if accessor["componentType"] == 5126 else INDEX_TYPES[accessor["componentType"]]
        offset = start + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(data, kind, accessor["count"] * width, offset).reshape(-1, width)

    return read(primitive["attributes"]["POSITION"], 3), read(primitive["attributes"]["TEXCOORD_0"], 2), read(primitive["indices"], 1).reshape(-1, 3)


def compact(positions, uvs, triangles):
    """
    Counts, positions, triangles and UVs, gzipped. `decodeRoom` in moge.js reads them back.

    The mesh is a grid over the photo: written as steps from the previous row, triangles and UVs almost vanish.
    Positions keep 16 significant bits, a tenth of a millimeter on a piece of furniture.
    """
    rounded = positions.astype("<f4").view("<u4") + 0x80 & 0xFFFFFF00
    steps = np.diff(triangles.astype("<i8"), axis=0, prepend=0).astype("<i4")
    grid = np.rint(np.clip(uvs, 0, 1) * 65535).astype("<i4")
    uv_steps = (np.diff(grid, axis=0, prepend=0) & 0xFFFF).astype("<u2")
    header = struct.pack("<II", len(positions), len(triangles))
    # One column after the other: neighboring values are more alike.
    body = b"".join(array.T.tobytes() for array in (rounded, steps, uv_steps))
    return gzip.compress(header + body, 5)
