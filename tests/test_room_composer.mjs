import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";

import {cableEnds, cablePath, innermostPixels, layoutNodes, NODE} from "../room_composer/editor/cables.js";
import {formatLength, guessUnitScale, metersPerUnit, parseLength} from "../room_composer/editor/measure.js";
import {decodeRoom, roomPrompt} from "../room_composer/editor/moge.js";
import {calibrateRoom, placeRoom, rotate} from "../room_composer/editor/room.js";
import {arrangeOutputs, collectMaterials, colorMaterial, colorOf, drawingSize, placeObjects, readScene, saveScene, SETTINGS, turnedFaces} from "../room_composer/editor/scene.js";
import {makeSeamless, seamStrength} from "../room_composer/editor/seamless.js";
import {readShape} from "../room_composer/editor/shape.js";
import {Store} from "../room_composer/editor/store.js";
import {languages, translator} from "../room_composer/editor/strings.js";
import {imageInfo} from "../web/js/image_saving/image_info.js";
import {migrateRoomComposer} from "../web/js/room_composer/migration.js";

const material = (source, places, look = {}) => ({label: source, source, tile: .5, extent: 1, rotation: 0, span: 1, places, ...look});

/** A look as in a scene, and a surface of it: `areas` are the sides that face X, Y and Z, then the round pieces. */
const look = (material, change = {}) => ({...SETTINGS, material, tile: .5, pivot: [0, 0, 0], order: 0, ...change});
const surface = (name, places, areas, change = {}, span = 1) => ({
    material: {label: name, source: `preset:${name}`, extent: 1}, look: look(name, change), areas: [...areas, 0, 0, 0].slice(0, 6), span, places,
});

test("one output for each material, with the look that covers the most", () => {
    const list = collectMaterials([
        surface("oak", ["a:0"], [0, 0, 1]), surface("velvet", ["a:2"], [9, 0, 0]), surface("oak", ["c:0"], [0, 0, 1.5], {rotation: 90, order: 1}, 2),
        surface("oak", ["a:1", "b:0"], [0, 0, 1], {order: 2}, 3),
    ]);
    // The two that look the same count together, and every place stays on the output.
    assert.deepEqual(list.map(({output, source, rotation, span, places}) => [output, source, rotation, span, places]), [
        ["oak", "preset:oak", 0, 3, ["a:0", "c:0", "a:1", "b:0"]], ["velvet", "preset:velvet", 0, 1, ["a:2"]],
    ]);
});

test("with the same surface the output shows the look applied first", () => {
    const rotation = (first, second) => collectMaterials([
        surface("oak", ["a:0"], [0, first, 0], {rotation: 90, order: 5}), surface("oak", ["a:1"], [0, second, 0], {rotation: 30, order: 2}),
    ])[0].rotation;
    assert.deepEqual([rotation(1, 1), rotation(1.004, 1), rotation(1.2, 1)], [30, 30, 90]);
});

test("the output is turned as the widest side of its look", () => {
    const turned = {rotation: 10, turn: [20, 40, -90]};
    assert.deepEqual(turnedFaces(turned), [30, 50, -80, -40, -60, 70]);
    const rotation = (areas) => collectMaterials([surface("oak", ["a:0"], areas, turned)])[0].rotation;
    assert.deepEqual([rotation([1, 3, 2]), rotation([1, 1, 2]), rotation([0, 1, 0, 0, 5, 0])], [50, 280, 300]);
});

test("a color is a material like the others", () => {
    const blue = colorMaterial("#1e90ff");
    assert.deepEqual([blue.label, blue.source, colorOf(blue), colorOf({source: "preset:oak"})], ["#1E90FF", "color:#1e90ff", "#1e90ff", null]);
    assert.equal(colorMaterial("#1e90ff").id, blue.id);
    // While it is being chosen the parts pass from one color to the next in a single step.
    const looks = {one: look(blue.id), two: look("oak")};
    const store = new Store({objects: [{id: "a", parts: {seat: "one", leg: "two"}, looks}], materials: {[blue.id]: blue}, measures: []});
    for (const color of ["#112233", "#445566"]) store.replace("a", "one", colorMaterial(color), "color");
    store.endGroup();
    const {id} = colorMaterial("#445566"), [object] = store.state.objects;
    assert.deepEqual([store.past.length, object.parts, object.looks, store.materialOf(object, "seat").label], [1, {seat: "one", leg: "two"}, {...looks, one: look(id)}, "#445566"]);
    store.undo();
    assert.equal(store.materialOf(store.state.objects[0], "seat"), blue);
});

test("a new name is not a step of the scene and undo does not take it back", () => {
    const store = new Store({objects: [{id: "a", parts: {seat: "one"}, looks: {one: look("mine")}}], materials: {mine: {id: "mine", label: "texture 2"}}, measures: []});
    store.connect({id: "oak", tile: 1}, {objectId: "a", partIds: ["leg"], pivot: [0, 0, 0]});
    store.rename("mine", "Sofa fabric");
    store.rename("missing", "Nothing");
    assert.deepEqual([store.past.length, Object.keys(store.state.materials).sort()], [1, ["mine", "oak"]]);
    store.undo();
    assert.equal(store.state.materials.mine.label, "Sofa fabric");
    store.redo();
    assert.equal(store.state.materials.mine.label, "Sofa fabric");
});

/** A node saved when it also gave the solid color and the grayscale image. */
function oldWorkflow(asObjects = false) {
    const names = ["rough_image", "solid_color_image", "grayscale_objects", "object_mask", "material_1", "material_2"];
    const rows = names.map((name, slot) => [slot + 1, 7, slot, 20 + slot, 0, slot === 3 ? "MASK" : "IMAGE"]);
    rows.push([9, 5, 1, 7, 0, "IMAGE"]);
    return {
        nodes: [
            {id: 7, type: "RPRoomComposer", outputs: names.map((name, slot) => ({name, links: [slot + 1], slot_index: slot}))},
            {id: 5, type: "Other", outputs: [{name: "a"}, {name: "solid_color_image", links: [9]}]},
            ...names.map((name, slot) => ({id: 20 + slot, type: "PreviewImage", inputs: [{name: "images", link: slot + 1}]})),
        ],
        links: asObjects ? rows.map(([id, origin_id, origin_slot, target_id, target_slot, type]) => ({id, origin_id, origin_slot, target_id, target_slot, type})) : rows,
    };
}

for (const asObjects of [false, true]) {
    test(`saved workflows lose only the links of the two old outputs, links as ${asObjects ? "objects" : "lists"}`, () => {
        const workflow = oldWorkflow(asObjects);
        migrateRoomComposer(workflow);
        const [node, other, ...targets] = workflow.nodes;
        assert.deepEqual(node.outputs, ["rough_image", "object_mask", "material_1", "material_2"].map((name, slot) => ({name, links: [[1, 4, 5, 6][slot]], slot_index: slot})));
        assert.deepEqual(targets.map(({inputs}) => inputs[0].link), [1, null, null, 4, 5, 6]);
        assert.deepEqual(workflow.links.map((link) => asObjects ? [link.id, link.origin_slot] : [link[0], link[2]]), [[1, 0], [4, 1], [5, 2], [6, 3], [9, 1]]);
        assert.equal(other.outputs.length, 2);
        const migrated = JSON.stringify(workflow);
        migrateRoomComposer(workflow);
        assert.equal(JSON.stringify(workflow), migrated);
    });
}

test("the output size of a saved workflow stays, and is 4 MP where there was none", () => {
    const scene = '{"version":1}';
    for (const [saved, current] of [
        [["a.png", "Original", scene, "image", null], ["a.png", scene, "Original", "image", null]],
        [["a.png", "4 MP"], ["a.png", "", "4 MP"]],
        [["a.png", scene, "image", null], ["a.png", scene, "4 MP", "image", null]],
        [["a.png", scene, "Original", "image", null], ["a.png", scene, "Original", "image", null]],
        [["a.png", ""], ["a.png", ""]],
    ]) {
        const node = {type: "RPRoomComposer", widgets_values: [...saved]}, other = {type: "Other", widgets_values: [...saved]};
        migrateRoomComposer({nodes: [node, other]});
        migrateRoomComposer({nodes: [node, other]});
        assert.deepEqual([node.widgets_values, other.widgets_values], [current, saved]);
    }
});

test("the photo has its size and proportions below it", () => {
    assert.deepEqual([[1600, 1600], [4032, 3024], [1080, 1920], [1600, 1067]].map((size) => imageInfo(...size)),
        ["1600 × 1600 | 1:1", "4032 × 3024 | 4:3", "1080 × 1920 | 9:16", "1600 × 1067 | 1600:1067"]);
});

test("saved workflows are updated inside subgraphs too", () => {
    const inner = {...oldWorkflow(true), outputs: [{name: "IMAGE", linkIds: [2]}, {name: "MASK", linkIds: [4]}], floatingLinks: [{id: 30, origin_id: 7, origin_slot: 3}]};
    migrateRoomComposer({nodes: [], links: [], definitions: {subgraphs: [inner]}});
    assert.deepEqual([inner.nodes[0].outputs.length, inner.floatingLinks[0].origin_slot, inner.outputs.map(({linkIds}) => linkIds)], [4, 1, [[], [4]]]);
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
    const object = {id: "a", name: "Bench", scale: [1, 1, 1], parts: {seat: "one"}, looks: {one: look("oak")}, position: [1, 0, 2], rotation: [0, 30, 0], visible: false};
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

test("scenes with one look for each material still open, and their textures stay where they were", () => {
    const saved = {version: 1, materials: {}, rooms: {}, objects: [
        {id: "a", parts: {seat: "oak", leg: "steel"}, looks: {oak: {tile: .8, rotation: 45}, steel: {tile: .2, rotation: 0}}}, {id: "b", parts: {top: "oak"}, looks: {oak: {tile: .3, rotation: 0}}},
    ]};
    const [a, b] = readScene(JSON.stringify(saved)).objects;
    assert.deepEqual([a.parts, a.looks.oak], [{seat: "oak", leg: "steel"}, {...SETTINGS, material: "oak", tile: .8, rotation: 45, pivot: null, order: 0}]);
    assert.deepEqual([a.looks.steel.order, b.looks.oak.order], [1, 2]);
    // What this version saves comes back as it is.
    const scene = {...saved, objects: [a, {...b, looks: {"look-3": look("oak", {turn: [0, 90, 0], shift: [.1, 0, 0], blend: .2, order: 3})}}]};
    assert.deepEqual(readScene(JSON.stringify(scene)).objects, scene.objects);
});

test("undo groups the steps of a gesture and never points at a missing object", () => {
    const store = new Store({objects: [{id: "a", position: [0, 0, 0], parts: {}, looks: {}}], materials: {}, measures: [], selected: "a"});
    for (let x = 1; x <= 5; x++) store.updateObject("a", {position: [x, 0, 0]}, "drag-1");
    store.endGroup();
    store.connect({id: "oak", tile: .4}, {objectId: "a", partIds: ["seat"], pivot: [0, 1, 0]});
    assert.deepEqual([store.past.length, Object.values(store.selection.looks)], [2, [look("oak", {tile: .4, pivot: [0, 1, 0], order: 1})]]);
    store.disconnect({objectId: "a", partIds: ["seat"]});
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

test("the same material can be used many times, each with its own settings", () => {
    const oak = {id: "oak", tile: .4}, store = new Store({materials: {}, measures: [], selected: "a", objects: [{id: "a", parts: {}, looks: {}}]});
    const to = (...partIds) => ({objectId: "a", partIds, pivot: [0, 0, partIds.length]}), used = () => store.selection.parts;
    store.connect(oak, to("seat"));
    const first = store.state.active;
    store.connect(oak, to("back"));
    const second = store.state.active;
    assert.notEqual(first, second);
    assert.deepEqual([used(), store.state.part, Object.keys(store.state.materials)], [{seat: first, back: second}, "back", ["oak"]]);
    store.updateLook("a", second, {turn: [0, 0, 90]});
    assert.deepEqual([store.selection.looks[first].turn, store.selection.looks[second].turn], [[0, 0, 0], [0, 0, 90]]);
    // Its node takes another part along, with the same settings. The other look had no more parts and goes away.
    store.connect(oak, to("seat"), {use: {objectId: "a", id: second}});
    assert.deepEqual([used(), Object.keys(store.selection.looks)], [{seat: second, back: second}, [second]]);
    store.disconnect({objectId: "a", partIds: ["seat", "back"]});
    assert.deepEqual([used(), store.selection.looks, store.isWorn("oak")], [{}, {}, false]);
    // A look that is gone cannot be changed by a control that is still open.
    store.updateLook("a", second, {tile: 3});
    assert.deepEqual(store.selection.looks, {});
});

test("a cable carries the settings of its material to another object", () => {
    const oak = {id: "oak", tile: .4}, worn = look("oak", {tile: .8, rotation: 45, turn: [0, 90, 0], order: 3});
    const store = new Store({materials: {oak}, measures: [], selected: "a", objects: [
        {id: "a", parts: {seat: "one", back: "one"}, looks: {one: worn}}, {id: "b", parts: {top: "two"}, looks: {two: look("linen", {order: 4})}},
    ]});
    const [a, b] = [0, 1].map((index) => () => store.state.objects[index]);
    // It leaves the first part and replaces what the second one wore, in a single step. There it is centered on the new part.
    store.connect(oak, {objectId: "b", partIds: ["top"], pivot: [0, 2, 0]}, {use: {objectId: "a", id: "one"}, from: {objectId: "a", partIds: ["seat"]}});
    assert.deepEqual([a().parts, a().looks, Object.values(b().looks)], [{back: "one"}, {one: worn}, [{...worn, pivot: [0, 2, 0], order: 5}]]);
    store.undo();
    assert.deepEqual([a().parts, b().parts], [{seat: "one", back: "one"}, {top: "two"}]);
    // From the library it starts with its own size, and enters the scene.
    store.connect({id: "wool", tile: .3}, {objectId: "b", partIds: ["top"], pivot: [0, 2, 0]});
    assert.deepEqual([Object.values(b().looks), store.state.materials.wool], [[look("wool", {tile: .3, pivot: [0, 2, 0], order: 5})], {id: "wool", tile: .3}]);
});

test("material nodes stand beside the object and stay in the window", () => {
    const photo = {left: 200, right: 800}, view = {width: 1000, height: 600}, {width, height, border, gap} = NODE;
    const inside = ({spots}, {width: w, height: h}) => spots.every(({x, y}) => x >= border && y >= border && x + width <= w - border && y + height <= h - border);
    // Outside of the photo when there is room, on the nearer side.
    const right = layoutNodes(3, {left: 500, right: 780, top: 200, bottom: 400}, photo, view);
    assert.equal(right.side, 1);
    assert.ok(right.spots.every(({x}) => x >= photo.right) && inside(right, view));
    const left = layoutNodes(3, {left: 230, right: 500, top: 200, bottom: 400}, photo, view);
    assert.equal(left.side, -1);
    assert.ok(left.spots.every(({x}) => x + width <= photo.left) && inside(left, view));
    // The side does not change while the object moves, until there is no more room.
    assert.equal(layoutNodes(3, {left: 500, right: 780, top: 200, bottom: 400}, photo, view, -1).side, -1);
    const full = {left: 0, right: 1000};
    assert.equal(layoutNodes(1, {left: 700, right: 990, top: 0, bottom: 90}, full, view, 1).side, -1);
    // Near a corner, with many materials or with an object larger than the window, they are all in view and apart.
    for (const [count, bounds] of [[1, {left: 5, right: 60, top: 0, bottom: 20}], [14, {left: 300, right: 420, top: 560, bottom: 600}], [5, {left: -300, right: 1400, top: -90, bottom: 900}]]) {
        const layout = layoutNodes(count, bounds, full, view);
        assert.ok(layout.spots.length === count && inside(layout, view));
        layout.spots.forEach((a, index) => layout.spots.slice(index + 1).forEach((b) => assert.ok(Math.abs(a.x - b.x) >= width + gap || Math.abs(a.y - b.y) >= height + gap)));
    }
});

test("cables reach the visible parts, or the widest one when they are many", () => {
    const part = (id, depth) => ({id, point: depth ? {x: depth, y: 0, depth} : null});
    assert.deepEqual(cableEnds([part("a", 3), part("b"), part("c", 5)]).map((end) => end.partIds), [["a"], ["c"]]);
    assert.deepEqual(cableEnds(["a", "b", "c", "d", "e"].map((id, index) => part(id, [2, 0, 9, 4, 1][index]))).map((end) => [end.partIds, end.point.x]), [[["c", "a", "b", "d", "e"], 9]]);
    assert.deepEqual(cableEnds(["a", "b", "c", "d", "e"].map((id) => part(id))), []);
    // The chosen part has its own, to be moved or taken away alone.
    const many = ["a", "b", "c", "d", "e", "f"].map((id, index) => part(id, [2, 0, 9, 4, 1, 3][index]));
    assert.deepEqual(cableEnds(many, "f").map((end) => end.partIds), [["f"], ["c", "a", "b", "d", "e"]]);
    assert.deepEqual(cableEnds(many, "b").map((end) => end.partIds), [["c", "a", "d", "e", "f"]]);
    assert.equal(cableEnds(many, "other").length, 1);
    assert.match(cablePath({x: 0, y: 0}, {x: 100, y: 50}), /^M0 0C42\.5 0 57\.5 50 100 50$/);
    assert.match(cablePath({x: 100, y: 0}, {x: 0, y: 0}), /^M100 0C62 0 38 0 0 0$/);
});

test("the end of a cable is the innermost pixel of its part", () => {
    // A ring around a square, as a frame around its panel: the end of the ring falls on the ring, not in its empty center.
    const size = 21, labels = new Uint8Array(size * size);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
        const distance = Math.max(Math.abs(x - 10), Math.abs(y - 10));
        labels[y * size + x] = distance <= 3 ? 2 : distance >= 6 && distance <= 8 ? 1 : 0;
    }
    const points = innermostPixels(labels, size, size), ring = points.get(1);
    assert.deepEqual(points.get(2), {x: 10, y: 10, depth: 4});
    assert.equal(labels[ring.y * size + ring.x], 1);
    assert.deepEqual([ring.depth, points.has(0)], [2, false]);
});

/** Triangles of a box, or of a tube around Y, moved by `place`. */
function boxOf([x, y, z], place = (point) => point) {
    const corner = (index) => place([(index & 1 ? 1 : -1) * x / 2, (index & 2 ? 1 : -1) * y / 2, (index & 4 ? 1 : -1) * z / 2]);
    return [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
        .flatMap(([a, b, c, d]) => [a, b, c, a, c, d]).flatMap(corner);
}
function tubeOf(bottom, top, height, sides, place = (point) => point) {
    const point = (index, radius, y) => place([Math.sin(index / sides * 2 * Math.PI) * radius, y, Math.cos(index / sides * 2 * Math.PI) * radius]);
    return Array.from({length: sides}, (_value, index) => {
        const [a, b] = [index, index + 1].map((step) => point(step, bottom, -height / 2)), [c, d] = [index + 1, index].map((step) => point(step, top, height / 2));
        return [a, b, c, a, c, d, a, place([0, -height / 2, 0]), b, d, c, place([0, height / 2, 0])];
    }).flat(2);
}
const leaning = (degrees, move = 0) => ([x, y, z]) => {
    const angle = degrees * Math.PI / 180;
    return [x + move, y * Math.cos(angle) - z * Math.sin(angle), y * Math.sin(angle) + z * Math.cos(angle)];
};
/** Angle in degrees and way, without its sign, of the rotation that straightens a piece. */
const rotationOf = ({base: [x, y, z, w]}) => [2 * Math.acos(Math.min(1, Math.abs(w))) * 180 / Math.PI, Math.hypot(x, y, z)];

test("the texture is laid flat on straight pieces, along the leaning ones and around the round ones", () => {
    const box = readShape(new Float32Array(boxOf([1, 2, 3])));
    assert.deepEqual([box.fits, box.min, box.max, box.areas.map((area) => Number(area.toFixed(3)))], [[null], [-.5, -1, -1.5], [.5, 1, 1.5], [12, 6, 4, 0, 0, 0]]);
    const back = readShape(new Float32Array(boxOf([.6, .5, .05], leaning(15)))).fits;
    assert.ok(back.length === 1 && !back[0].radius && Math.abs(rotationOf(back[0])[0] - 15) < .1, JSON.stringify(back));
    // Two legs of the same mesh, one of them tapered and leaning: each has its axis.
    const legs = readShape(new Float32Array([...tubeOf(.03, .03, .45, 24), ...tubeOf(.015, .03, .45, 24, leaning(12, 1))]));
    assert.deepEqual([legs.fits.length, new Set(legs.pieces).size], [2, 2]);
    for (const {radius, axis} of legs.fits) assert.ok(axis === 1 && radius > .015 && radius <= .031, String(radius));
    assert.ok(rotationOf(legs.fits[0])[0] < .1 && Math.abs(rotationOf(legs.fits[1])[0] - 12) < .5);
    assert.ok(Math.abs(legs.fits[1].center[0] - 1) < .01);
    // Most of a leg goes around its axis, most of a round top faces up.
    assert.ok(legs.areas[4] > legs.areas[1] * 5);
    const top = readShape(new Float32Array(tubeOf(.4, .4, .03, 48)));
    assert.ok(top.fits[0].axis === 1 && top.areas[1] > top.areas[4] * 5);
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
