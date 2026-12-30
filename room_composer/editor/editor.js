import {button, element, field, icon, slider, toggle} from "./controls.js";
import {Files, newId} from "./files.js";
import {distance, formatLength, metersPerUnit, parseLength} from "./measure.js";
import {isModel, loadModel, MODEL_ACCEPT, modelName} from "./models.js";
import {buildRoom, openRoom} from "./moge.js";
import {collectMaterials, DEFAULT_COLOR, MAX_MATERIALS, nameOutputs, placeObjects, readScene, saveScene} from "./scene.js";
import {Stage} from "./stage.js";
import {Store} from "./store.js";
import {CATEGORIES, translator} from "./strings.js";

const HERE = new URL(".", import.meta.url);
const MATERIALS = new URL("../materials/", HERE);
const IMAGES = /\.(jpe?g|png|webp|avif|bmp|gif)$/i;
const PREVIEW_SIDE = 1024;
const round = (value, digits) => Number(value.toFixed(digits));
let presets = null;

function ensureStyle() {
    if (document.getElementById("rp-room-style")) return Promise.resolve();
    const style = element("link");
    Object.assign(style, {id: "rp-room-style", rel: "stylesheet", href: new URL("editor.css", HERE).href});
    return new Promise((resolve) => {
        style.onload = style.onerror = resolve;
        document.head.append(style);
    });
}

async function loadPresets(language) {
    presets ??= await (await fetch(new URL("catalog.json", MATERIALS), {cache: "no-cache"})).json();
    return presets.map((item) => ({
        id: item.id, label: item[language] ?? item.en, names: `${item.it} ${item.en}`.toLowerCase(), category: item.category,
        source: `preset:${item.id}`, tile: item.tile, extent: 1, ...(item.opacity ? {opacity: item.opacity} : {}),
    }));
}

async function readPhoto(url) {
    const image = element("img");
    image.alt = "";
    image.draggable = false;
    image.src = url;
    await image.decode();
    return {image, width: image.naturalWidth, height: image.naturalHeight};
}

/**
 * Opens the editor over ComfyUI. `image` is the value of the image widget and `location` its folder, name and key.
 * Resolves with the new scene, or with null when it is closed without saving.
 */
export async function openEditor({api, image, location, data, language}) {
    const t = translator(language), files = new Files(api), locale = language === "it" ? "it-IT" : "en-US";
    await ensureStyle();
    const scene = readScene(data), saved = scene.rooms[location.key];
    const viewUrl = files.url([location.subfolder, location.filename].filter(Boolean).join("/"), location.type);

    const materialUrl = ({source}) => source.startsWith("preset:") ? new URL(`${source.slice(7)}.jpg`, MATERIALS).href : files.url(source);
    const thumbnail = ({source}) => `url("${source.startsWith("preset:") ? new URL(`thumbs/${source.slice(7)}.webp`, MATERIALS).href : files.url(source)}")`;

    const modal = element("dialog", "rp-room");
    modal.setAttribute("aria-label", t("title"));
    const localUrls = [];
    let outcome = null, stage = null, job = null, messageTimer = 0, flashTimer = 0, previewTimer = 0;
    const closed = new Promise((resolve) => modal.addEventListener("close", () => resolve(outcome), {once: true}));

    // Header
    const undo = button({label: t("undo"), glyph: "undo-2", text: t("undo"), action: () => store.undo()});
    const redo = button({label: t("redo"), glyph: "redo-2", text: t("redo"), action: () => store.redo()});
    const photoView = button({label: t("photoView"), glyph: "camera", text: t("photoView"), action: () => stage.resetView()});
    const showMaterials = button({text: t("showMaterials"), action: () => store.set({colored: false})});
    const showColors = button({text: t("showColors"), action: () => store.set({colored: true})});
    const segments = element("div", "rp-room-segments", showMaterials, showColors);
    segments.setAttribute("role", "group");
    segments.setAttribute("aria-label", t("preview"));
    const save = button({glyph: "check", text: t("save"), className: "rp-room-primary", action: saveAndClose});
    const cancel = button({glyph: "x", text: t("cancel"), action: () => modal.close()});
    const expand = button({label: t("maximize"), glyph: "maximize-2", className: "rp-room-square rp-room-plain", action: () => {
        const large = modal.classList.toggle("rp-room-maximized");
        expand.replaceChildren(icon(large ? "minimize-2" : "maximize-2"));
        expand.title = large ? t("restore") : t("maximize");
        expand.setAttribute("aria-label", expand.title);
    }});
    const header = element("header", "rp-room-header",
        element("div", "rp-room-group", element("h3", "", t("title")), undo, redo, photoView, segments),
        element("div", "rp-room-group", save, cancel, expand));

    // Tools
    const tool = (name, glyph, action) => button({label: t(name), glyph, action});
    const tools = {
        translate: tool("move", "move-3d", () => chooseTool("translate")),
        rotate: tool("rotate", "rotate-3d", () => chooseTool("rotate")),
        scale: tool("resize", "scale-3d", () => chooseTool("scale")),
        measuring: tool("measure", "ruler", () => measureMode(!store.state.measuring)),
        grid: tool("grid", "grid-3x3", () => store.set({grid: !store.state.grid})),
        snap: tool("snap", "magnet", () => store.set({snap: !store.state.snap})),
    };
    const toolbar = element("div", "rp-room-tools", tools.translate, tools.rotate, tools.scale, element("hr"), tools.measuring, tools.grid, tools.snap);
    toolbar.setAttribute("role", "toolbar");

    // View
    const frame = element("div", "rp-room-frame"), overlay = element("div", "rp-room-overlay");
    const lines = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    lines.classList.add("rp-room-lines");
    overlay.append(lines);
    const message = element("div", "rp-room-message");
    message.hidden = true;
    message.setAttribute("role", "status");
    const jobText = element("span"), jobBar = element("div");
    const jobBox = element("div", "rp-room-job", jobText, element("div", "rp-room-bar", jobBar), button({text: t("cancel"), action: () => job?.abort()}));
    jobBox.hidden = true;
    const viewport = element("div", "rp-room-viewport", frame, message, jobBox);

    // Panel
    const panel = element("aside", "rp-room-panel");
    const modelInput = fileInput(MODEL_ACCEPT, true, (list) => importModel(list));
    const imageInput = fileInput("image/*", false, (list) => addMaterial(list[0]));
    modal.append(header, element("div", "rp-room-body", toolbar, viewport, panel), modelInput, imageInput);

    function fileInput(accept, multiple, use) {
        const input = element("input");
        Object.assign(input, {type: "file", accept, multiple, hidden: true});
        input.addEventListener("change", () => {
            const list = [...input.files];
            input.value = "";
            if (list.length) use(list);
        });
        return input;
    }

    modal.addEventListener("keydown", shortcuts);
    modal.addEventListener("keyup", (event) => event.stopPropagation());
    for (const type of ["keydown", "keyup"]) window.addEventListener(type, outside, true);
    document.body.append(modal);
    modal.showModal();

    let photo;
    try {
        photo = await readPhoto(viewUrl);
    } catch {
        [undo, redo, photoView, save].forEach((item) => { item.disabled = true; });
        segments.hidden = true;
        toolbar.inert = true;
        show(t("error-photo"), {error: true, keep: true});
        return finish();
    }
    frame.append(photo.image, overlay);
    const catalog = await loadPresets(language).catch(() => []);
    let library = [];

    const store = new Store({
        photo: {image: photo.image, width: photo.width, height: photo.height}, room: null,
        objects: placeObjects(scene.objects, saved?.layout, 0), materials: scene.materials, measures: saved?.measures ?? [],
        selected: null, parts: [], active: null, tool: "translate", linked: true, measuring: false, grid: false, snap: false,
        colored: false, navigated: false, job: null, category: "", query: "",
    });

    // Messages

    function show(text, {error = false, keep = false, action = null} = {}) {
        clearTimeout(messageTimer);
        message.classList.toggle("rp-room-error", error);
        message.replaceChildren(element("span", "", text), ...(action ? [action] : []),
            ...(error ? [button({label: t("cancel"), glyph: "x", className: "rp-room-small rp-room-plain", action: hideMessage})] : []));
        message.hidden = false;
        if (!keep) messageTimer = setTimeout(hideMessage, error ? 12000 : 5000);
    }

    function hideMessage() {
        clearTimeout(messageTimer);
        message.hidden = true;
    }

    /** A known problem in the language of the user, otherwise what the server said. */
    const reason = (error) => t(error?.message || String(error));
    const fail = (name) => (error) => {
        console.error("RP Room Composer:", error);
        show(name ? t(name, {message: reason(error)}) : reason(error), {error: true});
    };

    // Room

    /** Opens the saved room, or builds it. Its mesh lives in ComfyUI/output: if someone cleaned that folder, it is made again. */
    async function prepareRoom(known) {
        if (job) return;
        job = new AbortController();
        hideMessage();
        const {signal} = job, onProgress = (value, text) => store.set({job: {value, text: t(text)}});
        try {
            if (known) onProgress(.5, "loadingRoom");
            const opened = known && await openRoom({api, room: known, signal}).catch((error) => {
                signal.throwIfAborted();
                console.warn("RP Room Composer:", error);
            });
            const {width, height} = store.state.photo;
            store.set({room: opened || await buildRoom({api, image, width, height, onProgress, signal})});
            store.set({job: null});
            if (opened) return;
            show(t("dragHint"));
        } catch (error) {
            store.set({job: null});
            const retry = button({text: t("createRoom"), className: "rp-room-primary", action: () => prepareRoom(known)});
            if (signal.aborted) show(t("createRoom"), {keep: true, action: retry});
            else {
                console.error("RP Room Composer:", error);
                show(t("error-room", {message: reason(error)}), {error: true, keep: true, action: retry});
            }
        } finally { job = null; }
    }

    // Objects

    const objectName = (object) => object.name || t("object");
    const partName = (part, index) => part.name || `${t("part")} ${index + 1}`;

    async function importModel(list, event) {
        const main = list.find(isModel);
        if (!main) return show(t("unsupported-files"), {error: true});
        show(t("loadingModel"), {keep: true});
        const parts = list.filter((file) => file === main || !isModel(file)), urls = Object.fromEntries(parts.map((file) => [file.name, URL.createObjectURL(file)]));
        localUrls.push(...Object.values(urls));
        let root;
        try { root = await loadModel({main: main.name, files: urls}); } catch (error) {
            console.error("RP Room Composer:", error);
            return show(t("error-model", {name: main.name}), {error: true});
        }
        show(t("uploading"), {keep: true});
        try {
            const model = await files.uploadModel(main, parts), id = newId();
            const [placed] = placeObjects([...store.state.objects, {id}], Object.fromEntries(store.state.objects.map((object) => [object.id, object])), 0).slice(-1);
            const position = (event && stage.dropPoint(event)) || placed.position;
            hideMessage();
            // Already read from this computer: no need to download it again.
            stage.imported.set(id, root);
            store.edit({objects: [...store.state.objects, {
                id, name: modelName(main.name), model, scale: [1, 1, 1], parts: {}, looks: {}, position, rotation: [0, 0, 0], visible: true,
            }]});
            select(id);
        } catch (error) { fail()(error); }
    }

    function select(id, parts = []) { store.set({selected: id, parts, active: null}); }

    function duplicate(object) {
        const id = newId(), step = .3 / metersPerUnit(store.state.measures), [x, y, z] = object.position;
        store.edit({objects: [...store.state.objects, {...object, id, position: [x + step, y, z + step]}]});
        select(id);
    }

    function remove(id) {
        store.edit({objects: store.state.objects.filter((object) => object.id !== id)});
        if (store.state.selected === id) select(null);
    }

    function setDimension(object, axis, text) {
        const meters = parseLength(text), natural = stage.naturalSize(object.id);
        if (!meters || !(natural?.[axis] > 1e-6)) return false;
        const current = store.state.objects.find((item) => item.id === object.id), wanted = meters / natural[axis], ratio = wanted / current.scale[axis];
        store.updateObject(object.id, {scale: current.scale.map((value, index) => store.state.linked ? value * ratio : index === axis ? wanted : value)});
        return true;
    }

    function dimensionStep(object, axis) {
        return (direction) => {
            const current = store.state.objects.find((item) => item.id === object.id), natural = stage.naturalSize(object.id);
            setDimension(object, axis, `${Math.max(.01, natural[axis] * current.scale[axis] + direction * .01)}m`);
        };
    }

    /** The chosen parts, or all of them. */
    function targetParts() {
        const {selected, parts} = store.state, all = selected ? stage.partsOf(selected).map((part) => part.id) : [];
        return parts.length ? parts.filter((id) => all.includes(id)) : all;
    }

    function pick(hit, event) {
        if (!hit) return select(null);
        const {selected, parts} = store.state;
        if (hit.objectId !== selected) return select(hit.objectId);
        const extend = event.ctrlKey || event.metaKey;
        choosePart(hit.partId, extend, parts);
        flash(hit.objectId, store.state.parts);
    }

    function choosePart(id, extend, parts = store.state.parts) {
        const only = parts.length === 1 && parts[0] === id;
        const next = extend ? parts.includes(id) ? parts.filter((part) => part !== id) : [...parts, id] : only ? [] : [id];
        store.set({parts: next, active: null});
    }

    function flash(objectId, partIds) {
        clearTimeout(flashTimer);
        stage.highlight(partIds.length ? {objectId, partIds} : null);
        flashTimer = setTimeout(() => stage.highlight(null), 450);
    }

    // Materials

    const allMaterials = () => {
        const custom = new Map([...library, ...Object.values(store.state.materials).filter((item) => item.category === "Custom")].map((item) => [item.id, item]));
        return [...custom.values(), ...catalog];
    };

    function applyMaterial(material) {
        const {selected} = store.state;
        if (!selected) return;
        clearTimeout(previewTimer);
        stage.preview(null);
        // The names in the two languages only serve the search.
        const {names, ...definition} = material ?? {};
        store.assign(selected, targetParts(), material && definition);
        store.set({active: material?.id ?? null});
    }

    function previewMaterial(material) {
        clearTimeout(previewTimer);
        previewTimer = setTimeout(() => {
            const {selected, job: busy} = store.state;
            stage.preview(material && selected && !busy ? {objectId: selected, partIds: targetParts(), material} : null);
        }, material ? 140 : 40);
    }

    async function addMaterial(file) {
        show(t("uploading"), {keep: true});
        try {
            const material = await files.addMaterial(file);
            library = [material, ...library.filter((item) => item.id !== material.id)];
            hideMessage();
            applyMaterial(material);
            sections.materials.refresh();
            await files.writeLibrary(library);
        } catch (error) { fail()(error); }
    }

    async function forget(material) {
        library = library.filter((item) => item.id !== material.id);
        sections.materials.refresh();
        await files.writeLibrary(library).catch(fail());
    }

    // Measures: two clicks, or one drag, on something with a known length

    let draft = null;
    function measureMode(on) {
        draft = null;
        store.set({measuring: on});
        if (on) show(t("measureHint"), {keep: true});
        else hideMessage();
    }

    function measureEvent(type, point) {
        if (type === "move") {
            if (draft && point) draft.b = point;
        } else if (type === "down") {
            if (!point) return;
            draft = {a: draft?.a ?? point, b: point};
        } else if (draft) {
            if (point) draft.b = point;
            // The first click only fixes one end, a drag or the second click ends the line.
            if (distance(draft.a, draft.b) > .03) {
                const measure = {id: newId(), a: draft.a.map((value) => round(value, 5)), b: draft.b.map((value) => round(value, 5)), meters: null};
                store.edit({measures: [...store.state.measures, measure]});
                measureMode(false);
                drawOverlay();
                overlayTags.get(measure.id)?.input.focus();
            }
        }
        stage.invalidate();
    }

    function setMeasure(id, text) {
        const meters = parseLength(text);
        if (!meters) return false;
        store.edit({measures: store.state.measures.map((measure) => measure.id === id ? {...measure, meters} : measure)});
        return true;
    }

    // Overlay: measures of the selected object and of the room, editable in place

    const overlayTags = new Map();
    function tag(id, build) {
        let item = overlayTags.get(id);
        if (!item) {
            item = build();
            item.line = document.createElementNS("http://www.w3.org/2000/svg", "line");
            item.id = id;
            lines.append(item.line);
            if (item.node) overlay.append(item.node);
            overlayTags.set(id, item);
        }
        return item;
    }

    function dropTag(id) {
        const item = overlayTags.get(id);
        item.line.remove();
        item.node?.remove();
        overlayTags.delete(id);
    }

    function placeTag(item, [a, b], visible = true) {
        const shown = visible && a.visible && b.visible;
        item.line.toggleAttribute("hidden", !shown);
        item.line.style.display = shown ? "" : "none";
        if (item.node) item.node.hidden = !shown;
        if (!shown) return;
        for (const [name, value] of Object.entries({x1: a.x, y1: a.y, x2: b.x, y2: b.y})) item.line.setAttribute(name, value.toFixed(1));
        if (!item.node) return;
        const width = frame.clientWidth, height = frame.clientHeight;
        item.node.style.left = `${Math.min(width - 44, Math.max(44, (a.x + b.x) / 2)).toFixed(1)}px`;
        item.node.style.top = `${Math.min(height - 16, Math.max(16, (a.y + b.y) / 2)).toFixed(1)}px`;
    }

    function drawOverlay() {
        const {objects, selected, measures, measuring, job: busy} = store.state, alive = new Set();
        const object = objects.find((item) => item.id === selected), natural = object && stage.naturalSize(object.id);
        if (natural && object.visible && !measuring && !busy) {
            for (const [axis, name] of ["width", "height", "depth"].entries()) {
                const id = `${object.id}-${axis}`;
                alive.add(id);
                const item = tag(id, () => {
                    const size = field({label: t(name), commit: (text) => setDimension(object, axis, text), step: dimensionStep(object, axis)});
                    size.input.title = t(name);
                    return {...size, node: element("div", "rp-room-tag", size.input)};
                });
                item.show(formatLength(natural[axis] * object.scale[axis], locale));
                placeTag(item, stage.dimensionEdge(object.id, axis));
            }
        }
        for (const measure of measures) {
            alive.add(measure.id);
            const item = tag(measure.id, () => {
                const length = field({label: t("measureLength"), commit: (text) => setMeasure(measure.id, text)});
                length.input.placeholder = t("measureLength");
                return {...length, node: element("div", "rp-room-tag", length.input, button({
                    label: t("removeMeasure"), glyph: "x", className: "rp-room-small rp-room-plain",
                    action: () => store.edit({measures: store.state.measures.filter((other) => other.id !== measure.id)}),
                }))};
            });
            item.line.classList.add("rp-room-ruler");
            item.node.classList.toggle("rp-room-unset", !measure.meters);
            item.show(measure.meters ? formatLength(measure.meters, locale) : "");
            // Measures with a value only show up while measuring, so they do not cover the photo.
            placeTag(item, [stage.projectPoint(measure.a), stage.projectPoint(measure.b)], measuring || !measure.meters);
        }
        if (draft) {
            alive.add("draft");
            const item = tag("draft", () => ({}));
            item.line.classList.add("rp-room-ruler");
            placeTag(item, [stage.projectPoint(draft.a), stage.projectPoint(draft.b)]);
        }
        for (const id of overlayTags.keys()) if (!alive.has(id)) dropTag(id);
    }

    // Panel sections. Each one is rebuilt only when its key changes, so a field in use is never replaced.

    const sections = {};
    function section(name, {key, build}) {
        const node = element("section", `rp-room-section rp-room-${name}`);
        let last, update;
        const refresh = () => {
            node.replaceChildren();
            update = build(node);
            node.hidden = !node.childElementCount;
            update?.();
        };
        sections[name] = {refresh, sync() {
            const next = key();
            if (next !== last) {
                last = next;
                refresh();
            } else update?.();
        }};
        panel.append(node);
    }

    const isRead = ({id}) => Boolean(stage.naturalSize(id)) || stage.unreadable.has(id);
    section("objects", {
        key: () => JSON.stringify([store.state.selected, store.state.objects.map((object) => [object.id, object.name, object.visible, isRead(object)])]),
        build(node) {
            const {objects, selected} = store.state;
            const open = () => modelInput.click();
            if (!objects.length) {
                node.append(element("h4", "", t("objects")), button({glyph: "upload", text: t("importModel"), className: "rp-room-primary", action: open}), element("p", "rp-room-note", t("noObjects")));
                return;
            }
            node.append(element("div", "rp-room-section-head", element("h4", "", t("objects")), button({glyph: "upload", text: t("import"), label: t("importModel"), action: open})));
            const list = element("div", "rp-room-list");
            list.setAttribute("role", "listbox");
            for (const object of objects) {
                const label = element("span", `rp-room-name${object.visible ? "" : " rp-room-hidden"}`, isRead(object) ? objectName(object) : t("loadingModel"));
                label.title = t("rename");
                const small = (name, glyph, action, extra = "") => button({label: t(name), glyph, className: `rp-room-small ${extra}`, action: (event) => {
                    event.stopPropagation();
                    action();
                }});
                const row = element("div", "rp-room-row", label,
                    small(object.visible ? "hide" : "show", object.visible ? "eye" : "eye-off", () => store.updateObject(object.id, {visible: !object.visible}), object.visible ? "" : "rp-room-keep"),
                    small("duplicate", "copy", () => duplicate(object)), small("remove", "trash-2", () => remove(object.id)));
                row.setAttribute("role", "option");
                row.setAttribute("aria-selected", String(object.id === selected));
                row.tabIndex = 0;
                row.addEventListener("click", () => { if (store.state.selected !== object.id) select(object.id); });
                row.addEventListener("keydown", (event) => { if (event.key === "Enter" && event.target === row) select(object.id); });
                label.addEventListener("dblclick", () => {
                    const rename = field({label: t("object"), commit: (text) => { if (text.trim()) store.updateObject(object.id, {name: text.trim().slice(0, 48)}); }});
                    rename.show(objectName(object));
                    rename.input.addEventListener("blur", () => rename.input.replaceWith(label));
                    label.replaceWith(rename.input);
                    rename.input.focus();
                });
                list.append(row);
            }
            const sizes = sizeRow();
            node.append(list, ...(sizes ? [sizes.node] : []));
            return sizes?.update;
        },
    });

    /** Real size of the selected object, one field for each side. */
    function sizeRow() {
        const object = store.selection;
        if (!object || !stage.naturalSize(object.id)) return null;
        const names = ["width", "height", "depth"];
        const sizes = names.map((name, axis) => field({label: t(name), commit: (text) => setDimension(object, axis, text), step: dimensionStep(object, axis)}));
        const lock = button({label: t("linked"), glyph: "lock", className: "rp-room-small", action: () => store.set({linked: !store.state.linked})});
        const node = element("div", "rp-room-sizes", ...names.map((name, axis) => {
            const label = element("label", "", t(name)[0], sizes[axis].input);
            label.title = t(name);
            return label;
        }), lock);
        let linked = null;
        return {node, update() {
            const current = store.selection, natural = stage.naturalSize(object.id);
            if (!current || !natural) return;
            sizes.forEach((size, axis) => size.show(formatLength(natural[axis] * current.scale[axis], locale)));
            if (linked === store.state.linked) return;
            linked = store.state.linked;
            lock.replaceChildren(icon(linked ? "lock" : "lock-open"));
            lock.title = t(linked ? "linked" : "unlinked");
            lock.setAttribute("aria-label", lock.title);
            lock.setAttribute("aria-pressed", String(linked));
        }};
    }

    section("parts", {
        key: () => JSON.stringify([store.state.selected, stage.partsOf(store.state.selected).length, store.state.parts, store.selection?.parts]),
        build(node) {
            const object = store.selection, parts = object ? stage.partsOf(object.id) : [];
            if (parts.length < 2) return;
            const list = element("div", "rp-room-list"), chosen = store.state.parts;
            const row = (name, chip, extra, pressed, partIds, action) => {
                const item = element("button", "rp-room-row", chip, element("span", "rp-room-name", name), extra && element("span", "rp-room-extra", extra));
                item.type = "button";
                item.setAttribute("aria-pressed", String(pressed));
                item.addEventListener("click", (event) => {
                    stage.highlight(null);
                    action(event);
                });
                item.addEventListener("pointerenter", () => stage.highlight({objectId: object.id, partIds}));
                item.addEventListener("pointerleave", () => stage.highlight(null));
                return item;
            };
            const chip = (material) => {
                const mark = element("span", `rp-room-chip${material ? "" : " rp-room-original"}`);
                if (material) mark.style.backgroundImage = thumbnail(material);
                return mark;
            };
            list.append(row(t("allParts"), icon("boxes"), "", !chosen.length, parts.map((part) => part.id), () => store.set({parts: [], active: null})));
            parts.forEach((part, index) => {
                const material = store.state.materials[object.parts[part.id]];
                list.append(row(partName(part, index), chip(material), material?.label, chosen.includes(part.id), [part.id], (event) => choosePart(part.id, event.ctrlKey || event.metaKey)));
            });
            list.title = t("partsHint");
            node.append(element("h4", "", t("parts")), list);
            list.querySelector('[aria-pressed="true"]')?.scrollIntoView({block: "nearest"});
        },
    });

    section("materials", {
        key: () => `${Boolean(store.selection)}|${Object.keys(store.state.materials).filter((id) => id.startsWith("custom-"))}`,
        build(node) {
            if (!store.selection) {
                if (store.state.objects.length) node.append(element("h4", "", t("materials")), element("p", "rp-room-note", t("chooseObject")));
                return;
            }
            const names = CATEGORIES[language] ?? CATEGORIES.en, grid = element("div", "rp-room-swatches"), categories = element("select");
            const {input: search} = field({label: t("search"), commit: () => true});
            search.type = "search";
            search.placeholder = t("search");
            search.value = store.state.query;
            for (const name of ["", "Custom", ...new Set(catalog.map((item) => item.category))]) {
                const option = element("option", "", name ? names[name] : t("allCategories"));
                option.value = name;
                categories.append(option);
            }
            categories.value = store.state.category;
            categories.setAttribute("aria-label", t("materials"));
            const fill = () => {
                const words = store.state.query.toLowerCase().split(/\s+/).filter(Boolean);
                const found = allMaterials().filter((item) => (!store.state.category || item.category === store.state.category)
                    && words.every((word) => (item.names ?? item.label.toLowerCase()).includes(word)));
                const add = element("button", "rp-room-swatch rp-room-add", icon("image-plus"));
                Object.assign(add, {type: "button", title: t("addMaterial")});
                add.setAttribute("aria-label", t("addMaterial"));
                add.addEventListener("click", () => imageInput.click());
                grid.replaceChildren(add, ...found.map(swatch), ...(found.length ? [] : [element("p", "rp-room-note", t("noResults"))]));
                mark();
            };
            const mark = () => {
                const used = currentMaterials();
                for (const item of grid.querySelectorAll("[data-id]")) item.setAttribute("aria-pressed", String(used.includes(item.dataset.id)));
            };
            search.addEventListener("input", () => { store.set({query: search.value}); fill(); });
            // The field only applies on blur; here the text itself is the filter.
            search.addEventListener("blur", () => { search.value = store.state.query; });
            categories.addEventListener("change", () => { store.set({category: categories.value}); fill(); });
            const original = button({label: t("originalMaterial"), glyph: "rotate-ccw", className: "rp-room-small", action: () => applyMaterial(null)});
            node.append(element("div", "rp-room-section-head", element("h4", "", t("materials")), original), element("div", "rp-room-search", search, categories), grid);
            fill();
            return () => {
                mark();
                original.disabled = !currentMaterials().length;
            };
        },
    });

    function swatch(material) {
        const item = element("div", "rp-room-swatch");
        Object.assign(item, {title: material.label, tabIndex: 0});
        item.dataset.id = material.id;
        item.style.backgroundImage = thumbnail(material);
        item.setAttribute("role", "button");
        item.setAttribute("aria-label", material.label);
        item.addEventListener("click", () => applyMaterial(material));
        item.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); applyMaterial(material); } });
        item.addEventListener("pointerenter", () => previewMaterial(material));
        item.addEventListener("pointerleave", () => previewMaterial(null));
        if (library.includes(material)) item.append(button({label: t("forget"), glyph: "x", className: "rp-room-small", action: (event) => {
            event.stopPropagation();
            forget(material);
        }}));
        return item;
    }

    /** Materials of the chosen parts, in the order of the parts. */
    const currentMaterials = () => {
        const object = store.selection;
        return object ? [...new Set(targetParts().map((id) => object.parts[id]).filter(Boolean))] : [];
    };
    const activeMaterial = () => {
        const used = currentMaterials();
        return used.includes(store.state.active) ? store.state.active : used[0] ?? null;
    };

    section("texture", {
        key: () => JSON.stringify([store.state.selected, currentMaterials(), activeMaterial()]),
        build(node) {
            const object = store.selection, id = activeMaterial(), material = id && store.state.materials[id];
            if (!object || !material) return;
            const look = () => store.selection?.looks[id], end = () => store.endGroup();
            const change = (patch) => store.updateLook(object.id, id, patch, "look");
            // Around the size of the material: from an eighth to eight times, even steps to the eye.
            const scale = slider({label: t("scale"), unit: "%", min: 12.5, max: 800, toSlider: (value) => Math.log2(value / 100), fromSlider: (value) => 2 ** value * 100, end,
                change: (value) => change({tile: round(material.tile * value / 100, 5)})});
            const rotation = slider({label: t("rotation"), unit: "°", min: 0, max: 360, end, change: (value) => change({rotation: round(value, 1)})});
            const color = () => look()?.color ?? {on: false, value: DEFAULT_COLOR, opacity: 1};
            const enabled = toggle({label: t("solidColor"), change: (on) => {
                store.updateLook(object.id, id, {color: {...color(), on}});
                store.set({colored: on || anyColor()});
            }});
            const picker = element("input", "rp-room-color");
            picker.type = "color";
            picker.setAttribute("aria-label", t("color"));
            picker.addEventListener("input", () => { change({color: {...color(), value: picker.value}}); store.set({colored: true}); });
            picker.addEventListener("change", end);
            const opacity = slider({label: t("opacity"), unit: "%", min: 0, max: 100, end, change: (value) => {
                change({color: {...color(), opacity: round(value / 100, 3)}});
                if (!store.state.colored) store.set({colored: true});
            }});
            const reset = button({label: t("reset"), glyph: "rotate-ccw", className: "rp-room-small", action: () => {
                end();
                change({tile: material.tile, rotation: 0});
                end();
            }});
            const used = currentMaterials();
            node.append(element("div", "rp-room-section-head", element("h4", "", t("texture")), element("span", "rp-room-current", material.label), reset));
            if (used.length > 1) {
                node.append(element("div", "rp-room-chips", ...used.map((name) => {
                    const item = element("button", "rp-room-swatch"), definition = store.state.materials[name];
                    Object.assign(item, {type: "button", title: definition.label});
                    item.setAttribute("aria-label", definition.label);
                    item.setAttribute("aria-pressed", String(name === id));
                    item.style.backgroundImage = thumbnail(definition);
                    item.addEventListener("click", () => store.set({active: name}));
                    return item;
                })));
            }
            node.append(scale.node, rotation.node, element("div", "rp-room-setting", element("span", "rp-room-grow", t("solidColor")), picker, enabled.node), opacity.node);
            return () => {
                const now = look();
                if (!now) return;
                const cover = color();
                scale.show(now.tile / material.tile * 100);
                rotation.show(now.rotation);
                enabled.show(cover.on);
                picker.hidden = opacity.node.hidden = !cover.on;
                if (picker.value !== cover.value) picker.value = cover.value;
                opacity.show(cover.opacity * 100);
            };
        },
    });

    // State of the buttons

    const anyColor = () => store.state.objects.some((object) => Object.values(object.looks).some((look) => look.color?.on));

    function chooseTool(name) {
        if (store.state.measuring) measureMode(false);
        store.set({tool: name});
    }

    function sync() {
        const {state} = store, busy = Boolean(state.job);
        undo.disabled = busy || !store.past.length;
        redo.disabled = busy || !store.future.length;
        photoView.disabled = !state.navigated;
        segments.hidden = !anyColor();
        showMaterials.setAttribute("aria-pressed", String(!state.colored));
        showColors.setAttribute("aria-pressed", String(state.colored));
        for (const name of ["translate", "rotate", "scale"]) tools[name].setAttribute("aria-pressed", String(!state.measuring && state.tool === name));
        for (const name of ["measuring", "grid", "snap"]) tools[name].setAttribute("aria-pressed", String(state[name]));
        tools.measuring.disabled = !state.room;
        // Away from the point of view of the photo, the room mesh takes its place.
        photo.image.style.visibility = state.navigated && state.room ? "hidden" : "";
        frame.classList.toggle("rp-room-measuring", state.measuring);
        jobBox.hidden = !busy;
        save.disabled = busy;
        if (busy) {
            jobText.textContent = state.job.text;
            jobBar.style.width = `${state.job.value * 100}%`;
        }
        Object.values(sections).forEach((item) => item.sync());
    }

    function fitFrame() {
        const width = viewport.clientWidth - 24, height = viewport.clientHeight - 24, scale = Math.min(width / photo.width, height / photo.height);
        if (!(scale > 0)) return;
        const across = Math.round(photo.width * scale), down = Math.round(photo.height * scale);
        Object.assign(frame.style, {
            width: `${across}px`, height: `${down}px`,
            left: `${Math.round((viewport.clientWidth - across) / 2)}px`, top: `${Math.round((viewport.clientHeight - down) / 2)}px`,
        });
    }

    // Save

    async function saveAndClose() {
        if (!stage || store.state.job || save.disabled) return;
        document.activeElement?.blur?.();
        save.disabled = true;
        save.lastElementChild.textContent = t("saving");
        try {
            // A model still on its way, or missing, would take its outputs and their links with it.
            await stage.modelsRead();
            const {state} = store, surfaces = [], missing = state.objects.find((item) => item.visible && !stage.naturalSize(item.id));
            if (missing) throw new Error(t("missing-model", {name: objectName(missing)}));
            for (const object of state.objects.filter((item) => item.visible)) {
                const all = stage.partsOf(object.id);
                for (const id of new Set(all.map((part) => object.parts[part.id]).filter((name) => state.materials[name]))) {
                    const parts = all.filter((part) => object.parts[part.id] === id), {label, source, extent} = state.materials[id], {tile, rotation} = object.looks[id];
                    surfaces.push({
                        label, source, tile, extent, rotation, span: round(stage.surfaceSpan(object, parts), 4),
                        places: parts.map((part) => `${object.id}:${all.indexOf(part)}`),
                    });
                }
            }
            const materials = nameOutputs(collectMaterials(surfaces), Object.values(state.materials));
            if (materials.length > MAX_MATERIALS) throw new Error(t("too-many", {count: materials.length, max: MAX_MATERIALS}));
            const layers = await stage.capture();
            const result = {size: [layers.size.width, layers.size.height], materials};
            if (layers.objects) {
                result.position = layers.position;
                [result.objects, result.colored] = await Promise.all([
                    files.uploadImage(layers.objects, "scenes"), layers.colored ? files.uploadImage(layers.colored, "scenes") : undefined,
                ]);
            }
            result.preview = await files.uploadImage(drawPreview(layers), "previews", "image/jpeg");
            const {geometry, ...room} = state.room ?? {};
            outcome = saveScene(scene, location.key, {...state, room: state.room ? room : null, result});
            modal.close();
        } catch (error) {
            fail("error-save")(error);
            save.disabled = false;
            save.lastElementChild.textContent = t("save");
        }
    }

    /** Small picture of the scene for the node. */
    function drawPreview(layers) {
        const scale = Math.min(1, PREVIEW_SIDE / Math.max(photo.width, photo.height)), canvas = document.createElement("canvas");
        canvas.width = Math.round(photo.width * scale);
        canvas.height = Math.round(photo.height * scale);
        const context = canvas.getContext("2d"), reduce = canvas.width / layers.size.width;
        context.imageSmoothingQuality = "high";
        context.drawImage(photo.image, 0, 0, canvas.width, canvas.height);
        if (layers.objects) context.drawImage(layers.objects, layers.position[0] * reduce, layers.position[1] * reduce, layers.objects.width * reduce, layers.objects.height * reduce);
        return canvas;
    }

    // Keyboard and dropped files

    // The shortcuts of ComfyUI must not reach the graph behind, not even when nothing in the editor has the focus.
    function shortcuts(event) {
        event.stopPropagation();
        if (event.target.matches?.("input[type=text], input[type=search], select") || !stage) return;
        const key = event.key.toLowerCase(), {state} = store;
        const command = event.ctrlKey || event.metaKey;
        const actions = command ? {
            z: () => event.shiftKey ? store.redo() : store.undo(), y: () => store.redo(), d: () => store.selection && duplicate(store.selection), s: saveAndClose,
        } : {
            w: () => chooseTool("translate"), e: () => chooseTool("rotate"), r: () => chooseTool("scale"),
            m: () => state.room && measureMode(!state.measuring), g: () => store.set({grid: !state.grid}), s: () => store.set({snap: !state.snap}),
            delete: () => state.selected && remove(state.selected), backspace: () => state.selected && remove(state.selected),
        };
        if (!actions[key] || state.job) return;
        event.preventDefault();
        actions[key]();
    }

    function outside(event) {
        if (modal.contains(event.target)) return;
        if (event.type === "keydown") shortcuts(event);
        else event.stopPropagation();
    }

    // Escape first leaves what is in progress. It closes the editor only when there is nothing to lose.
    modal.addEventListener("cancel", (event) => {
        if (event.target !== modal) return;
        if (!stage) return;
        event.preventDefault();
        if (store.state.measuring) measureMode(false);
        else if (store.state.selected) select(null);
        else if (!store.past.length && !store.state.job) modal.close();
    });
    modal.addEventListener("dragover", (event) => {
        event.preventDefault();
        event.stopPropagation();
        viewport.classList.add("rp-room-drop");
    });
    modal.addEventListener("dragleave", (event) => { if (!modal.contains(event.relatedTarget)) viewport.classList.remove("rp-room-drop"); });
    modal.addEventListener("drop", (event) => {
        event.preventDefault();
        event.stopPropagation();
        viewport.classList.remove("rp-room-drop");
        const list = [...event.dataTransfer.files];
        if (!list.length || !stage || store.state.job) return;
        if (list.length === 1 && IMAGES.test(list[0].name) && store.selection) addMaterial(list[0]);
        else importModel(list, event);
    });

    // Start

    const observer = new ResizeObserver(fitFrame);
    observer.observe(viewport);
    fitFrame();
    try {
        stage = new Stage(frame, store, {
            materialUrl, onPick: pick, onMeasure: measureEvent,
            modelUrls: (model) => Object.fromEntries(Object.entries(model.files).map(([name, path]) => [name, files.url(path)])),
            onError(kind, error, subject) {
                console.error("RP Room Composer:", error);
                show(t(`error-${kind}`, {name: subject?.name || subject?.label || "", message: reason(error)}), {error: true});
            },
        });
    } catch (error) {
        observer.disconnect();
        stage = null;
        save.disabled = true;
        show(t("error-editor", {message: error.message}), {error: true, keep: true});
        return finish();
    }
    frame.append(overlay);
    stage.onFrame(drawOverlay);
    store.subscribe(sync);
    sync();
    files.readLibrary().then((items) => {
        library = items;
        if (modal.open) sections.materials.refresh();
    }, () => {});
    prepareRoom(saved?.room);
    return finish();

    async function finish() {
        const value = await closed;
        for (const type of ["keydown", "keyup"]) window.removeEventListener(type, outside, true);
        job?.abort();
        clearTimeout(messageTimer);
        clearTimeout(flashTimer);
        clearTimeout(previewTimer);
        stage?.dispose();
        localUrls.forEach((url) => URL.revokeObjectURL(url));
        modal.remove();
        return value;
    }
}
