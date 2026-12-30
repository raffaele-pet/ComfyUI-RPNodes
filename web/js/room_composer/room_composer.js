import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { imageLocation } from "../image_sizing_and_resizing/region_geometry.js";

const NODE = "RPRoomComposer";
/** Outputs that do not depend on the materials: rough image, solid color image, grayscale objects and mask. */
const FIXED_OUTPUTS = 4;
/** Served by room_composer.py. It is outside the folder of the extensions, so it only loads when the editor opens. */
const EDITOR = "/rp/room-composer/editor/";

const labels = {
    en: {open: "Open room editor", choose: "Choose a room image first.", failed: "The room editor cannot be loaded. Restart ComfyUI and reload the page."},
    it: {open: "Apri editor stanza", choose: "Scegli prima l’immagine della stanza.", failed: "L’editor non si carica. Riavvia ComfyUI e ricarica la pagina."},
};
const language = () => (app.extensionManager.setting?.get?.("Comfy.Locale") || document.documentElement.lang || "en").split("-")[0];
const text = (name) => (labels[language()] ?? labels.en)[name];
const warn = (detail) => app.extensionManager.toast.add({severity: "warn", summary: "RP Room Composer", detail, life: 8000});
const widget = (node, name) => node.widgets?.find((item) => item.name === name);

function readData(node) {
    try {
        const scene = JSON.parse(widget(node, "scene_data")?.value);
        return scene?.version === 1 ? scene : null;
    } catch { return null; }
}

function resize(node) {
    const [width, height] = node.computeSize();
    node.setSize([Math.max(node.size[0], width), Math.max(node.imgs?.length ? node.size[1] : 0, height)]);
}

/** One output for each material, named after it. `removed` says which of the present ones go away with their links. */
function setMaterialOutputs(node, names, removed = []) {
    for (let index = node.outputs.length - 1; index >= FIXED_OUTPUTS; index--) {
        if (removed[index - FIXED_OUTPUTS] || index >= FIXED_OUTPUTS + names.length + removed.filter(Boolean).length) node.removeOutput(index);
    }
    names.forEach((label, index) => {
        const slot = FIXED_OUTPUTS + index;
        if (!node.outputs[slot]) node.addOutput(`material_${index + 1}`, "IMAGE");
        Object.assign(node.outputs[slot], {name: `material_${index + 1}`, label});
    });
    resize(node);
    node.setDirtyCanvas(true, true);
}

/** Shows the saved scene in the node, in place of the photo. */
function showPreview(node, path) {
    if (!path) return;
    const segments = path.split("/"), filename = segments.pop(), reference = {filename, subfolder: segments.join("/"), type: "input"};
    const image = new Image();
    image.onload = () => {
        node.images = [reference];
        app.nodeOutputs[String(node.id)] = {images: [reference]};
        node.imgs = [image];
        node.imageIndex = 0;
        node.setDirtyCanvas(true, true);
    };
    image.src = api.apiURL(`/view?${new URLSearchParams(reference)}`);
}

const editorModule = (name) => import(api.fileURL(EDITOR + name));

/** Puts a scene in the node. Every material keeps the output it had, so the workflow does not need new links. */
async function applyScene(node, scene, key) {
    const {arrangeOutputs} = await editorModule("scene.js");
    const result = scene.rooms[key]?.result;
    if (!result) return;
    const {materials, removed} = arrangeOutputs(scene.outputs ?? [], result.materials);
    const next = {
        ...scene, outputs: materials.map(({source, places}) => ({source, places})),
        rooms: {...scene.rooms, [key]: {...scene.rooms[key], result: {...result, materials}}},
    };
    node.graph?.beforeChange?.();
    widget(node, "scene_data").value = JSON.stringify(next);
    setMaterialOutputs(node, materials.map((material) => material.output), removed);
    node.graph?.afterChange?.();
    showPreview(node, result.preview);
}

const open = new WeakSet();

async function openRoomEditor(node) {
    const image = widget(node, "image")?.value, location = imageLocation(image);
    if (!location) return warn(text("choose"));
    if (open.has(node)) return;
    open.add(node);
    try {
        const {openEditor} = await editorModule("editor.js").catch((error) => {
            console.error("RP Room Composer:", error);
            warn(text("failed"));
            return {};
        });
        const scene = await openEditor?.({api, image, location, data: widget(node, "scene_data").value, language: language()});
        if (scene && node.graph) await applyScene(node, scene, location.key);
    } finally { open.delete(node); }
}

app.registerExtension({
    name: "RPNodes.RoomComposer",
    nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        const data = widget(node, "scene_data"), image = widget(node, "image");
        data.hidden = true;
        data.computeSize = () => [0, -4];
        node.addWidget("button", "open_room_editor", null, () => openRoomEditor(node), {serialize: false}).label = text("open");
        setMaterialOutputs(node, []);

        const saved = () => {
            const scene = readData(node), key = imageLocation(image.value)?.key;
            return scene?.rooms?.[key]?.result ? {scene, key} : null;
        };
        // Another photo of the same workflow can have its own scene: the outputs follow it.
        const changed = image.callback;
        image.callback = function (...args) {
            const answer = changed?.apply(this, args), current = saved();
            if (current) applyScene(node, current.scene, current.key);
            return answer;
        };
        const configured = node.onConfigure;
        node.onConfigure = function (...args) {
            const answer = configured?.apply(this, args), outputs = readData(node)?.outputs?.length ?? 0;
            // The definition of the node declares every possible output; only the ones in use are shown.
            while (node.outputs.length > FIXED_OUTPUTS + outputs) node.removeOutput(node.outputs.length - 1);
            // The image widget draws the photo after the workflow is loaded; the scene goes on top of it.
            setTimeout(() => { const current = saved(); if (current) showPreview(node, current.scene.rooms[current.key].result.preview); }, 300);
            return answer;
        };
    },
    getNodeMenuItems(node) {
        return node.comfyClass === NODE ? [{content: text("open"), callback: () => openRoomEditor(node)}] : [];
    },
});
