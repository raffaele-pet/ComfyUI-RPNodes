import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";

import * as scenes from "../room_composer/editor/scene.js";

const KEY = "input/room.png";
let extension, saved;
const editor = {...scenes, preload: async () => {}, openEditor: async () => saved};
const source = readFileSync(new URL("../web/js/room_composer/room_composer.js", import.meta.url), "utf8")
    .replace(/^import .*;\r?\n/gm, "").replace("=> import(", "=> loadModule(");
vm.runInNewContext(source, {
    app: {registerExtension(value) { extension = value; }, extensionManager: {}, nodeOutputs: {}},
    api: {fileURL: (path) => path, apiURL: (path) => path, fetchApi: async () => ({ok: true, json: async () => ({filename: "room.jpg", width: 1600, height: 1600})})},
    loadModule: async () => editor, imageLocation: () => ({key: KEY, filename: "room.png", subfolder: "", type: "input"}),
    imageInfo: () => "", migrateRoomComposer() {}, document: {documentElement: {lang: "en"}}, window: {}, setTimeout() {}, URLSearchParams,
});

/** Grows as the nodes of ComfyUI do: with every new output, and while it is drawn when its content needs more room. */
class Node {
    comfyClass = "RPRoomComposer"; id = 1; flags = {}; size = [300, 40]; graph = {isRootGraph: true};
    outputs = Array.from({length: 22}, (_value, index) => ({name: `output_${index}`}));
    widgets = [{name: "image", value: "room.png"}, {name: "scene_data", value: ""}];
    addWidget(type, name, value, callback) { return this.addCustomWidget({type, name, value, callback}); }
    addCustomWidget(widget) { this.widgets.push(widget); return widget; }
    addOutput(name) { this.outputs.push({name}); this.draw(210); }
    removeOutput(index) { this.outputs.splice(index, 1); }
    computeSize() {
        const label = Math.max(...this.outputs.map((output) => (output.label ?? output.name).length)) * 8;
        return [Math.max(210, label), this.outputs.length * 20 + this.widgets.reduce((height, widget) => height
            + (widget.computeSize ? widget.computeSize()[1] : widget.computeLayoutSize ? widget.computeLayoutSize(this).minHeight : 20) + 4, 0)];
    }
    setSize(size) { this.size = [...size]; }
    draw(width = 0) { this.setSize([Math.max(this.size[0], width), Math.max(this.size[1], this.computeSize()[1])]); }
    setDirtyCanvas() {}
}

function createNode() {
    const node = new Node();
    extension.nodeCreated(node);
    return node;
}

async function save(node, count, label = "Oak") {
    const materials = Array.from({length: count}, (_value, index) => ({source: `preset:${index}`, places: [`a:${index}`], output: `${label} ${index}`}));
    saved = {version: 1, outputs: JSON.parse(node.widgets[1].value || "{}").outputs, objects: [], materials: {}, rooms: {[KEY]: {result: {materials}}}};
    await node.widgets.find((widget) => widget.name === "open_room_editor").callback();
    node.draw();
    assert.equal(node.outputs.length, 2 + count);
}

test("a new node leaves room for the photo", () => {
    const {size, outputs} = createNode();
    assert.deepEqual([outputs.length, size[0]], [2, 300]);
    assert.ok(size[1] >= 220 + 2 * 20 + 2 * 24 && size[1] < 400, String(size[1]));
});

test("saving a scene keeps the size of the node", async () => {
    for (const size of [[520, 900], [300, 400]]) for (const shown of [[{}], undefined]) {
        const node = createNode();
        node.setSize(size);
        // The photo is not there yet when the node was never drawn or its file is on the way.
        node.imgs = shown;
        for (const count of [1, 6, 2, 0]) {
            await save(node, count);
            assert.deepEqual(node.size, size, `${count} materials`);
        }
    }
});

test("a long name does not make the node wider", async () => {
    const node = createNode();
    node.setSize([260, 700]);
    await save(node, 2, "Fabric of the sofa in the living room");
    assert.deepEqual(node.size, [260, 700]);
});

test("another photo with its own scene keeps the size of the node", async () => {
    const node = createNode();
    node.setSize([520, 900]);
    await save(node, 3);
    node.imgs = [{}];
    node.widgets[0].callback();
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual([node.size, node.outputs.length], [[520, 900], 5]);
});

test("the node grows only when outputs and controls would not fit", async () => {
    const node = createNode();
    node.setSize([300, 400]);
    await save(node, 20);
    assert.deepEqual(node.size, [300, node.computeSize()[1]]);
});
