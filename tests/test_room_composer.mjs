import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";

import {formatLength, guessUnitScale, metersPerUnit, parseLength} from "../room_composer/editor/measure.js";
import {decodeRoom, roomPrompt} from "../room_composer/editor/moge.js";
import {calibrateRoom, placeRoom, rotate} from "../room_composer/editor/room.js";
import {arrangeOutputs, collectMaterials, drawingSize, nameOutputs, placeObjects, readScene, saveScene} from "../room_composer/editor/scene.js";
import {makeSeamless, seamStrength} from "../room_composer/editor/seamless.js";
import {Store} from "../room_composer/editor/store.js";
import {languages, translator} from "../room_composer/editor/strings.js";

const material = (source, places, look = {}) => ({label: source, source, tile: .5, extent: 1, rotation: 0, span: 1, places, ...look});

test("one output for each look, shown at the larger span", () => {
    const list = collectMaterials([
        material("preset:oak", ["a:0", "a:1"]), material("preset:oak", ["b:0"], {span: 2}),
        material("preset:oak", ["c:0"], {rotation: 90}), material("preset:velvet", ["a:2"]),
    ]);
    assert.deepEqual(list.map(({source, rotation, span, places}) => [source, rotation, span, places]), [
        ["preset:oak", 0, 2, ["a:0", "a:1", "b:0"]], ["preset:oak", 90, 1, ["c:0"]], ["preset:velvet", 0, 1, ["a:2"]],
    ]);
    assert.deepEqual(nameOutputs(list, [{source: "preset:oak", tile: .25}]).map(({output}) => output), ["preset:oak 200% 0°", "preset:oak 200% 90°", "preset:velvet"]);
});

test("a material keeps its output when others come and go", () => {
    const [oak, velvet, steel] = [material("preset:oak", ["a:0"]), material("preset:velvet", ["a:1"]), material("preset:steel", ["a:2"])];
    const {materials, removed} = arrangeOutputs([oak, velvet], [steel, velvet]);
    assert.deepEqual([materials.map(({source}) => source), removed], [["preset:velvet", "preset:steel"], [true, false]]);
    const turned = {...velvet, rotation: 45};
    assert.deepEqual(arrangeOutputs([oak, velvet], [turned, oak]), {materials: [oak, turned], removed: [false, false]});
});

test("a material that replaces another takes its output", () => {
    const before = [material("preset:brass", ["a:0", "a:1"]), material("preset:velvet", ["a:2"])];
    const ruby = material("preset:ruby", ["a:0", "a:1"]);
    assert.deepEqual(arrangeOutputs(before, [before[1], ruby]), {materials: [ruby, before[1]], removed: [false, false]});
    // The same material on another object counts more than the place.
    const moved = material("preset:brass", ["b:0"]);
    assert.deepEqual(arrangeOutputs(before, [ruby, moved]).materials.map(({source}) => source), ["preset:brass", "preset:ruby"]);
});

test("objects follow the workflow, positions belong to one photo", () => {
    const object = {id: "a", name: "Bench", scale: [1, 1, 1], parts: {seat: "oak"}, looks: {}, position: [1, 0, 2], rotation: [0, 30, 0], visible: false};
    const materials = {oak: {id: "oak"}, unused: {id: "unused"}};
    const scene = JSON.parse(JSON.stringify(saveScene(readScene(""), "input/one.png", {objects: [object], materials, room: {fovY: 50}, measures: [], result: {size: [1, 1]}})));
    assert.deepEqual(Object.keys(scene.materials), ["oak"]);
    assert.deepEqual(placeObjects(scene.objects, scene.rooms["input/one.png"].layout, 0), [object]);
    assert.deepEqual(placeObjects(scene.objects, undefined, 0)[0].visible, true);
    const both = saveScene(readScene(JSON.stringify(scene)), "input/two.png", {objects: [{...object, position: [5, 0, 5]}], materials, room: null, measures: []});
    assert.deepEqual(both.rooms["input/one.png"].layout.a.position, [1, 0, 2]);
    assert.deepEqual(both.rooms["input/two.png"].layout.a.position, [5, 0, 5]);
    assert.deepEqual(readScene("broken").objects, []);
});

test("undo groups the steps of a gesture and never points at a missing object", () => {
    const store = new Store({objects: [{id: "a", position: [0, 0, 0], parts: {}, looks: {}}], materials: {}, measures: [], selected: "a", parts: []});
    for (let x = 1; x <= 5; x++) store.updateObject("a", {position: [x, 0, 0]}, "drag-1");
    store.endGroup();
    store.assign("a", ["seat"], {id: "oak", tile: .4});
    assert.deepEqual([store.past.length, store.selection.looks], [2, {oak: {tile: .4, rotation: 0}}]);
    store.assign("a", ["seat"], null);
    assert.deepEqual([store.selection.parts, store.selection.looks], [{}, {}]);
    store.undo(); store.undo(); store.undo();
    assert.deepEqual(store.selection.position, [0, 0, 0]);
    store.redo();
    assert.deepEqual(store.selection.position, [5, 0, 0]);
    store.edit({objects: [...store.state.objects, {id: "b"}]});
    store.set({selected: "b"});
    store.undo();
    assert.equal(store.state.selected, null);
});

test("lengths, units and reference lines", () => {
    assert.deepEqual(["1.2 m", "80cm", "800 mm", "80", "1,5", "x", "0"].map(parseLength), [1.2, .8, .8, .8, 1.5, null, null]);
    assert.deepEqual([formatLength(.85, "en-US"), formatLength(1.94, "it-IT")], ["85 cm", "1,94 m"]);
    assert.equal(metersPerUnit([{a: [0, 0, 0], b: [2, 0, 0], meters: 1}, {a: [0, 0, 0], b: [0, 9, 0], meters: null}]), .5);
    assert.equal(metersPerUnit([]), 1);
    assert.deepEqual([[1.9, .9, .7], [190, 90, 70], [1900, 900, 700]].map(guessUnitScale), [1, .01, .001]);
});

/** Floor and back wall seen by a camera 1.6 high, tilted by `pitch`, in the space of the lens like MoGe. */
function syntheticRoom(size, pitch, fovY) {
    const half = Math.tan(fovY * Math.PI / 360), q = [Math.sin(-pitch / 2), 0, 0, Math.cos(pitch / 2)], back = [-q[0], 0, 0, q[3]];
    const positions = [], uvs = [];
    for (let row = 0; row < size; row++) {
        for (let column = 0; column < size; column++) {
            const ray = rotate([((column + .5) / size * 2 - 1) * half, (1 - (row + .5) / size * 2) * half, -1], q);
            const floor = ray[1] < 0 ? -1.6 / ray[1] : Infinity, wall = -5 / ray[2], reach = Math.min(floor, wall);
            positions.push(...rotate(ray.map((value) => value * reach), back));
            uvs.push(column / (size - 1), row / (size - 1));
        }
    }
    return {positions: new Float32Array(positions), uvs: new Float32Array(uvs)};
}

test("the calibration finds field of view, tilt and height of the camera", () => {
    const pitch = .3, room = syntheticRoom(128, pitch, 50), pose = calibrateRoom(room, {width: 128, height: 128, decimation: 1});
    assert.ok(Math.abs(pose.fovY - 50) < .05, `fovY ${pose.fovY}`);
    assert.ok(Math.abs(pose.cameraPosition[1] - 1.6) < .01, `height ${pose.cameraPosition[1]}`);
    assert.ok(Math.abs(2 * Math.asin(-pose.cameraQuaternion[0]) - pitch) < .005, `tilt ${pose.cameraQuaternion}`);
    placeRoom(room.positions, pose);
    // The bottom row of the photo is floor.
    assert.ok(Math.abs(room.positions[room.positions.length - 2]) < .01);
    assert.equal(calibrateRoom({positions: new Float32Array(9), uvs: new Float32Array(6)}, {width: 2, height: 2, decimation: 1}), null);
});

test("the compact mesh is read back", () => {
    const buffer = new ArrayBuffer(8 + 36 + 24 + 12);
    new Uint32Array(buffer, 0, 2).set([3, 2]);
    new Float32Array(buffer, 8, 9).set([0, 1, 2, 10, 11, 12, 20, 21, 22]);
    new Int32Array(buffer, 44, 6).set([2, -1, 1, 1, 0, 2]);
    new Uint16Array(buffer, 68, 6).set([0, 65535, 1, 0, 0, 65535]);
    const {positions, indices, uvs} = decodeRoom(buffer);
    assert.deepEqual([...positions], [0, 10, 20, 1, 11, 21, 2, 12, 22]);
    assert.deepEqual([...indices], [2, 1, 0, 1, 2, 2]);
    assert.deepEqual([...uvs], [0, 0, 1, 0, 0, 1]);
});

test("MoGe gets a light photo and a name that is never in the cache", () => {
    const large = roomPrompt({image: "room.png", model: "moge.safetensors", width: 6000, height: 4000});
    assert.deepEqual(large.size, {width: 1536, height: 1024, decimation: 2});
    assert.deepEqual(large.prompt["rp-room-geometry"].inputs.image, ["rp-room-size", 0]);
    const small = roomPrompt({image: "room.png", model: "moge.safetensors", width: 800, height: 600});
    assert.deepEqual([small.size.decimation, "rp-room-size" in small.prompt], [1, false]);
    assert.match(small.prompt["rp-room-save"].inputs.filename_prefix, /^rp_room_composer\/room_\w+$/);
});

test("objects are drawn at 4 MP or at the size of a larger photo", () => {
    assert.deepEqual(drawingSize({width: 1600, height: 1600}), {width: 2048, height: 2048});
    assert.deepEqual(drawingSize({width: 6000, height: 4000}), {width: 6000, height: 4000});
});

test("a photo with different borders becomes repeatable", () => {
    const width = 160, height = 120, data = new Uint8ClampedArray(width * height * 4);
    for (let index = 0, seed = 7; index < width * height; index++) {
        seed = seed * 16807 % 2147483647;
        const x = index % width, value = 90 + x / width * 80 + seed % 24;
        data.set([value, value * .9, value * .8, 255], index * 4);
    }
    const image = {data, width, height}, joined = makeSeamless(image);
    assert.ok(seamStrength(image) > 1.6 && seamStrength(joined) < 1.6, `${seamStrength(image)} → ${seamStrength(joined)}`);
    assert.ok(joined.width <= width && joined.width > width / 2);
});

test("catalog and texts are complete", () => {
    const catalog = JSON.parse(readFileSync(new URL("../room_composer/materials/catalog.json", import.meta.url), "utf8"));
    assert.equal(new Set(catalog.map(({id}) => id)).size, catalog.length);
    for (const item of catalog) {
        assert.ok(item.tile > 0 && item.en && item.it && item.category, item.id);
        for (const file of [`${item.id}.jpg`, `thumbs/${item.id}.webp`]) assert.ok(readFileSync(new URL(`../room_composer/materials/${file}`, import.meta.url)).length > 50, file);
    }
    assert.deepEqual(Object.keys(languages.it).sort(), Object.keys(languages.en).sort());
    assert.equal(translator("fr")("save"), "Save");
    assert.equal(translator("it")("error-save", {message: "x"}), "La scena non è stata salvata: x");
});
