import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { imageLocation } from "../image_sizing_and_resizing/region_geometry.js";
import { migrateRoomComposerOutputs } from "./migration.js";

const NODE = "RPRoomComposer";
/** Outputs that do not depend on the materials: rough image and mask. */
const FIXED_OUTPUTS = 2;
/** Served by room_composer.py. It is outside the folder of the extensions, so only a workflow with this node loads it. */
const EDITOR = "/rp/room-composer/editor/";
/** Longest side of the photo in the node and in the editor. */
const NODE_SIDE = 1024, EDITOR_SIDE = 2048;

const labels = {
    en: {open: "Open room editor", opening: "Opening…", choose: "Choose a room image first.", failed: "The room editor cannot be loaded. Restart ComfyUI and reload the page."},
    it: {open: "Apri editor stanza", opening: "Apertura…", choose: "Scegli prima l’immagine della stanza.", failed: "L’editor non si carica. Riavvia ComfyUI e ricarica la pagina."},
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

// Picture in the node

const split = (path) => {
    const segments = path.split("/"), filename = segments.pop();
    return {filename, subfolder: segments.join("/")};
};

/** Gives a picture to the native preview of the node, in both renderers of ComfyUI. */
function showImage(node, reference) {
    const {graph} = node;
    if (!graph) return;
    app.nodeOutputs[graph.isRootGraph === false ? `${graph.id}:${node.id}` : String(node.id)] = {images: [reference]};
    node.setDirtyCanvas(true, true);
}

/** A light copy of the photo with the size of the original, which can take many seconds when ComfyUI is on another computer. */
async function lightPhoto(image, side) {
    const response = await api.fetchApi(`/rp/room-composer/photo?${new URLSearchParams({image, side})}`);
    if (!response.ok) throw new Error("photo");
    const {width, height, ...reference} = await response.json();
    return {reference, width, height};
}

/** Shows the scene saved for this photo, or the photo as soon as it is chosen. */
async function refreshPreview(node) {
    const image = widget(node, "image").value, location = imageLocation(image);
    if (!location) return;
    const saved = readData(node)?.rooms?.[location.key]?.result?.preview;
    if (saved) return showImage(node, {...split(saved), type: "input"});
    const original = {filename: location.filename, subfolder: location.subfolder, type: location.type};
    const reference = await lightPhoto(image, NODE_SIDE).then((photo) => photo.reference, () => original);
    // Meanwhile the user may have chosen another photo or saved a scene.
    if (widget(node, "image").value === image && !readData(node)?.rooms?.[location.key]?.result) showImage(node, reference);
}

/**
 * The image widget draws the original file by itself one frame after the node is created. It leaves the picture alone
 * when it finds one already prepared for the same file, so here it gets a very light one.
 */
function prepareImage(node) {
    const location = imageLocation(widget(node, "image").value);
    if (location) showImage(node, {filename: location.filename, subfolder: location.subfolder, type: location.type, preview: "jpeg;20", preview_id: "rp"});
}

const localImages = new WeakSet();

/** A file from this computer shows up at once, while it travels to ComfyUI. */
function showLocal(node, file) {
    if (!file?.type.startsWith("image/")) return;
    const image = new Image(), url = URL.createObjectURL(file);
    const wait = () => {
        if (node.isUploading) return setTimeout(wait, 200);
        setTimeout(() => URL.revokeObjectURL(url), 60000);
        // Also after an upload that failed, when the widget goes back to the previous photo.
        if (node.imgs?.[0] === image) refreshPreview(node);
    };
    image.onload = () => {
        if (!node.isUploading) return;
        localImages.add(image);
        node.imgs = [image];
        node.imageIndex = null;
        node.setDirtyCanvas(true, true);
    };
    image.src = url;
    wait();
}

function watchUploads(node) {
    const {pasteFiles, onDragDrop} = node;
    if (pasteFiles) node.pasteFiles = function (files) {
        const answer = pasteFiles.call(this, files);
        showLocal(node, files[0]);
        return answer;
    };
    if (onDragDrop) node.onDragDrop = function (event) {
        const [file] = event.dataTransfer?.files ?? [], answer = onDragDrop.call(this, event);
        showLocal(node, file);
        return answer;
    };
    const upload = widget(node, "upload");
    if (upload && pasteFiles) upload.callback = () => {
        const input = document.createElement("input");
        Object.assign(input, {type: "file", accept: "image/png,image/jpeg,image/webp"});
        input.addEventListener("change", () => { if (input.files.length) node.pasteFiles([...input.files]); });
        input.click();
    };
}

// Editor

const editorModule = (name) => import(api.fileURL(EDITOR + name));

let preloaded = false;
/** The editor loads while the user looks at the workflow, so its button answers at once. */
function preloadEditor() {
    if (preloaded) return;
    preloaded = true;
    const start = () => editorModule("editor.js").then((editor) => editor.preload()).catch(() => {});
    if (window.requestIdleCallback) requestIdleCallback(start, {timeout: 3000});
    else setTimeout(start, 1000);
}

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
    refreshPreview(node);
}

const open = new WeakSet();

async function openRoomEditor(node) {
    const image = widget(node, "image")?.value, location = imageLocation(image), button = widget(node, "open_room_editor");
    if (!location) return warn(text("choose"));
    if (open.has(node)) return;
    open.add(node);
    button.label = text("opening");
    node.setDirtyCanvas(true);
    try {
        const {openEditor} = await editorModule("editor.js").catch((error) => {
            console.error("RP Room Composer:", error);
            warn(text("failed"));
            return {};
        });
        const viewUrl = (reference) => api.apiURL(`/view?${new URLSearchParams(reference)}`);
        const original = {filename: location.filename, subfolder: location.subfolder, type: location.type};
        const closed = openEditor?.({
            api, image, key: location.key, data: widget(node, "scene_data").value, language: language(),
            // What the node already shows fills the window while the photo arrives.
            sketch: node.imgs?.[0]?.src,
            photo: lightPhoto(image, EDITOR_SIDE).then(({reference, width, height}) => ({url: viewUrl(reference), width, height}), () => ({url: viewUrl(original)})),
        });
        button.label = text("open");
        const scene = await closed;
        if (scene && node.graph) await applyScene(node, scene, location.key);
    } finally {
        open.delete(node);
        button.label = text("open");
        node.setDirtyCanvas(true);
    }
}

app.registerExtension({
    name: "RPNodes.RoomComposer",
    beforeConfigureGraph(workflow) {
        migrateRoomComposerOutputs(workflow);
    },
    nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        const data = widget(node, "scene_data"), image = widget(node, "image");
        data.hidden = true;
        data.computeSize = () => [0, -4];
        node.addWidget("button", "open_room_editor", null, () => openRoomEditor(node), {serialize: false}).label = text("open");
        setMaterialOutputs(node, []);
        watchUploads(node);
        preloadEditor();

        // It takes the place of the native callback, which downloads the original photo.
        image.callback = () => {
            if (!localImages.has(node.imgs?.[0])) node.imgs = undefined;
            // Another photo of the same workflow can have its own scene: the outputs follow it.
            const scene = readData(node), key = imageLocation(image.value)?.key;
            if (scene?.rooms?.[key]?.result) applyScene(node, scene, key);
            else refreshPreview(node);
        };
        const added = node.onAdded;
        node.onAdded = function (...args) {
            const answer = added?.apply(this, args);
            prepareImage(node);
            requestAnimationFrame(() => refreshPreview(node));
            return answer;
        };
        // A pasted node does not go through `beforeConfigureGraph`.
        const {configure, onConfigure: configured} = node;
        node.configure = function (info, ...args) {
            migrateRoomComposerOutputs({nodes: [info]});
            return configure.call(this, info, ...args);
        };
        node.onConfigure = function (info, ...args) {
            const answer = configured?.call(this, info, ...args);
            // The first version of the node had an output size between the photo and the scene.
            if (["4 MP", "Original"].includes(data.value)) data.value = info.widgets_values?.[2] ?? "";
            const oldInput = node.inputs?.findIndex((input) => input.name === "output_size") ?? -1;
            if (oldInput >= 0) node.removeInput(oldInput);
            // The definition of the node declares every possible output; only the ones in use are shown.
            const outputs = readData(node)?.outputs?.length ?? 0;
            while (node.outputs.length > FIXED_OUTPUTS + outputs) node.removeOutput(node.outputs.length - 1);
            prepareImage(node);
            return answer;
        };
    },
    getNodeMenuItems(node) {
        return node.comfyClass === NODE ? [{content: text("open"), callback: () => openRoomEditor(node)}] : [];
    },
});
