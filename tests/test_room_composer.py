import gzip
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


# Loaded by path: the package itself needs ComfyUI, these files do not.
FOLDER = Path(__file__).parents[1] / "room_composer"


def load(name):
    spec = importlib.util.spec_from_file_location(f"room_composer_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


composition, room_mesh, scene = load("composition"), load("room_mesh"), load("scene")


def saved(**changes):
    result = {"size": [8, 6], "position": [0, 0], "objects": "a.png", "materials": [
        {"source": "preset:rovere", "tile": 1, "extent": 1, "rotation": 0, "span": 0.5}], **changes}
    return json.dumps({"version": 1, "rooms": {"input/room.png": {"result": result}}})


class CompositionTests(unittest.TestCase):
    def copy(self, photo, side, **options):
        file = BytesIO()
        photo.save(file, "JPEG", quality=95, **options)
        size = composition.photo_size(Image.open(file))
        return Image.open(BytesIO(composition.light_copy(Image.open(file), side, size))), size

    def test_scene_outputs_have_4_megapixels_or_the_size_of_the_photo(self):
        for photo, size in (((1600, 1600), (2048, 2048)), ((4000, 3000), (2365, 1774)), ((1080, 1920), (1536, 2731)), ((2048, 2048), (2048, 2048))):
            self.assertEqual(composition.output_size(*photo, "4 MP"), size)
            self.assertEqual(composition.output_size(*photo, "Original"), photo)

    def test_at_4_megapixels_the_drawing_of_the_objects_is_not_resampled(self):
        size = composition.output_size(1600, 1600, "4 MP")
        pixels = np.random.default_rng(5).integers(0, 256, (40, 60, 4), dtype=np.uint8)
        placed = composition.place_layer(Image.fromarray(pixels), (1000, 700), size, size)[700:740, 1000:1060]
        np.testing.assert_array_equal(placed[..., 3], pixels[..., 3].astype(np.float32) / 255)
        np.testing.assert_allclose(placed[..., :3] * 255, pixels[..., :3] * placed[..., 3:], atol=1e-3)

    def test_the_light_copy_declares_the_size_of_the_photo(self):
        for size in ((1600, 1067), (4032, 3024), (3000, 8191)):
            copy, _ = self.copy(Image.new("RGB", size), 1024)
            exif = copy.getexif()
            details = exif.get_ifd(0x8769)
            self.assertEqual((details[0xA002], details[0xA003], exif[0x0128]), (*size, 2))
            self.assertAlmostEqual(float(exif[0x011A]), 72 * copy.width / size[0], places=6)
            self.assertAlmostEqual(float(exif[0x011B]), 72 * copy.height / size[1], places=6)
        file = BytesIO()
        Image.new("RGB", (300, 200)).save(file, "JPEG")
        self.assertFalse(Image.open(BytesIO(composition.light_copy(Image.open(file), 100))).getexif())

    def test_the_light_copy_is_small_and_tells_the_size_of_the_photo(self):
        copy, size = self.copy(Image.new("RGB", (3000, 1500), (90, 120, 60)), 1024)
        self.assertEqual((copy.format, copy.size, size), ("JPEG", (1024, 512), (3000, 1500)))
        np.testing.assert_allclose(copy.getpixel((500, 200)), (90, 120, 60), atol=3)
        copy, size = self.copy(Image.new("RGB", (300, 200)), 1024)
        self.assertEqual((copy.size, size), ((300, 200), (300, 200)))

    def test_the_light_copy_is_turned_like_the_photo(self):
        photo = Image.new("RGB", (400, 200), (0, 0, 255))
        photo.paste((255, 0, 0), (0, 0, 200, 200))
        exif = Image.Exif()
        exif[0x0112] = 6  # The camera was turned: the left side of the file is the top of the photo.
        copy, size = self.copy(photo, 100, exif=exif)
        self.assertEqual((copy.size, size), ((50, 100), (200, 400)))
        np.testing.assert_allclose(copy.getpixel((25, 20)), (255, 0, 0), atol=4)
        np.testing.assert_allclose(copy.getpixel((25, 80)), (0, 0, 255), atol=4)

    def test_objects_drawn_larger_come_back_to_the_size_of_the_outputs(self):
        placed = composition.place_layer(Image.new("RGBA", (20, 20), (255, 255, 255, 255)), (20, 0), (80, 60), (8, 6))
        self.assertEqual(placed.shape, (6, 8, 4))
        self.assertGreater(float(placed[0, 2:4].min()), 0.9)
        self.assertLess(float(placed[4:].max()), 0.01)

    def test_objects_cover_only_their_own_pixels(self):
        layer = Image.new("RGBA", (2, 2), (255, 0, 0, 255))
        layer.putpixel((0, 0), (0, 255, 0, 128))
        placed = composition.place_layer(layer, (3, 1), (8, 6), (8, 6))
        photo = np.full((6, 8, 3), 0.5, dtype=np.float32)
        image = composition.over(photo, placed)
        outside = placed[..., 3] == 0
        self.assertEqual(int((~outside).sum()), 4)
        self.assertTrue(np.array_equal(image[outside], photo[outside]))
        np.testing.assert_allclose(image[2, 4], [1, 0, 0])
        np.testing.assert_allclose(image[1, 3], [0.249, 0.751, 0.249], atol=0.002)

    def test_objects_outside_the_photo_are_refused(self):
        with self.assertRaisesRegex(ValueError, "save the scene again"):
            composition.place_layer(Image.new("RGBA", (4, 4)), (3, 0), (6, 6), (6, 6))


class MaterialSampleTests(unittest.TestCase):
    def setUp(self):
        stripes = np.zeros((128, 128, 3), dtype=np.uint8)
        stripes[:, :64] = 255
        self.stripes = Image.fromarray(stripes)

    def borders(self, sample, axis):
        line = np.asarray(sample.convert("L"), dtype=int)
        line = line[512] if axis == "x" else line[:, 512]
        return int(np.count_nonzero(np.diff(line > 127)))

    def test_scale_sets_the_number_of_repetitions(self):
        for tile, repetitions in ((1, 1), (0.25, 4), (0.05, 20)):
            sample = composition.material_sample(self.stripes, tile, 0, 1)
            self.assertEqual(sample.size, (1024, 1024))
            self.assertAlmostEqual(self.borders(sample, "x"), repetitions * 2, delta=1)
            self.assertEqual(self.borders(sample, "y"), 0)

    def test_rotation_turns_the_pattern(self):
        sample = composition.material_sample(self.stripes, 0.25, 90, 1)
        self.assertEqual(self.borders(sample, "x"), 0)
        self.assertAlmostEqual(self.borders(sample, "y"), 8, delta=1)

    def test_extent_is_the_part_of_the_repetition_covered_by_the_image(self):
        sample = composition.material_sample(self.stripes, 0.5, 0, 1, extent=0.5)
        self.assertAlmostEqual(self.borders(sample, "x"), 8, delta=1)


class RoomMeshTests(unittest.TestCase):
    def test_glb_survives_the_compact_form(self):
        positions = np.random.default_rng(3).normal(size=(12, 3)).astype("<f4")
        uvs = np.random.default_rng(4).random((12, 2)).astype("<f4")
        triangles = np.array([[0, 1, 2], [2, 1, 3], [11, 0, 5]], dtype="<u4")
        chunks = [positions.tobytes(), uvs.tobytes(), triangles.tobytes()]
        offsets = [0, len(chunks[0]), len(chunks[0]) + len(chunks[1])]
        document = json.dumps({
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}]}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 12}, {"bufferView": 1, "componentType": 5126, "count": 12},
                          {"bufferView": 2, "componentType": 5125, "count": 9}],
            "bufferViews": [{"byteOffset": offset} for offset in offsets],
        }).encode()
        document += b" " * (-len(document) % 4)
        body = b"".join(chunks)
        glb = struct.pack("<4sIIII", b"glTF", 2, 28 + len(document) + len(body), len(document), 0x4E4F534A) + document \
            + struct.pack("<II", len(body), 0x004E4942) + body
        data = gzip.decompress(room_mesh.compact(*room_mesh.read_glb(glb)))
        self.assertEqual(struct.unpack_from("<II", data), (12, 3))
        read = np.frombuffer(data, "<f4", 36, 8).reshape(3, 12).T
        np.testing.assert_allclose(read, positions, rtol=2e-5)
        steps = np.frombuffer(data, "<i4", 9, 8 + 144).reshape(3, 3).T
        np.testing.assert_array_equal(np.cumsum(steps, axis=0), triangles)
        grid = np.cumsum(np.frombuffer(data, "<u2", 24, 8 + 144 + 36).reshape(2, 12).T.astype(int), axis=0) & 0xFFFF
        np.testing.assert_allclose(grid / 65535, uvs, atol=1e-5)

    def test_other_files_are_refused(self):
        with self.assertRaises(ValueError):
            room_mesh.read_glb(b"\x89PNG" + bytes(40))


class SceneTests(unittest.TestCase):
    def test_every_photo_has_its_own_scene(self):
        self.assertEqual(scene.saved_scene(saved(), "room.png")["size"], [8, 6])
        self.assertEqual(scene.saved_scene(saved(), "room.png [input]")["size"], [8, 6])
        for image in ("other.png", "room.png [output]", "sub/room.png"):
            with self.assertRaisesRegex(ValueError, "no saved scene"):
                scene.saved_scene(saved(), image)

    def test_a_scene_that_cannot_be_used_says_what_to_do(self):
        material = {"source": "preset:rovere", "tile": 1, "extent": 1, "rotation": 0, "span": 1}
        broken = ["", "{", "[]", '{"version": 2}', saved(size=[0, 6]), saved(size=None), saved(position=[-1, 0]), saved(materials="x"),
                  saved(materials=[material] * (scene.MAX_MATERIALS + 1))]
        broken += [saved(materials=[{**material, name: value}]) for name, value in
                   (("tile", 0), ("span", "1"), ("rotation", None), ("extent", True), ("source", 3))]
        for data in broken:
            with self.subTest(data=data[:80]), self.assertRaisesRegex(ValueError, "Open the room editor"):
                scene.saved_scene(data, "room.png")

    def test_a_color_is_a_material_without_a_file(self):
        self.assertEqual(scene.material_color("color:#1e90ff"), "#1e90ff")
        for source in ("color:red", "color:#fff", "color:#1e90ff ", "color:#1e90ff/../a", "preset:rovere", "a/color:#1e90ff"):
            with self.subTest(source=source):
                self.assertIsNone(scene.material_color(source))

    def test_files_never_leave_their_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "input"
            root.mkdir()
            (root / "wood.jpg").write_bytes(b"x")
            (Path(folder) / "secret.jpg").write_bytes(b"x")
            self.assertEqual(scene.material_file("wood.jpg", root), (root / "wood.jpg").resolve())
            for name in ("../secret.jpg", str(Path(folder) / "secret.jpg"), "", "missing.jpg", "preset:../catalog", "preset:none"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    scene.material_file(name, root)
        self.assertEqual(scene.material_file("preset:rovere", ".").name, "rovere.jpg")


if __name__ == "__main__":
    unittest.main()
