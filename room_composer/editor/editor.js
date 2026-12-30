import {axisFields, button, element, field, icon, slider} from "./controls.js";
import {Files, newId} from "./files.js";
import {Links} from "./links.js";
import {distance, formatLength, metersPerUnit, parseLength} from "./measure.js";
import {collectMaterials, colorMaterial, colorOf, MAX_MATERIALS, placeObjects, readScene, saveScene, SETTINGS} from "./scene.js";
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

/** The part of the editor with three.js, which is large: the window opens while it arrives. */
const loadEngine = () => Promise.all([import("./stage.js"), import("./models.js"), import("./moge.js")]).then((modules) => Object.assign({}, ...modules));

/** Downloads in advance what the editor needs, so it opens at once. */
export async function preload() { await Promise.all([ensureStyle(), loadEngine(), loadPresets("en")]); }

/** `width` and `height` are the ones of the original, when `url` is a smaller copy. */
async function readPhoto({url, width, height}) {
    const image = photoElement(url);
    await image.decode();
    return {image, width: width ?? image.naturalWidth, height: height ?? image.naturalHeight};
}

function photoElement(url) {
    const image = element("img");
    image.alt = "";
    image.draggable = false;
    if (url) image.src = url;
    return image;
}

/**
 * Opens the editor over ComfyUI. `image` is the value of the image widget, `key` the name of its scene and `photo` a
 * promise of its address and size; `sketch` is any picture of it already at hand.
 * Resolves with the new scene, or with null when it is closed without saving.
 */
export async function openEditor({api, image, key, data, language, sketch, photo: arriving}) {
    const t = translator(language), files = new Files(api), locale = language === "it" ? "it-IT" : "en-US";
    arriving.catch(() => {});
    await ensureStyle();
    const scene = readScene(data), saved = scene.rooms[key];

    const materialUrl = ({source}) => source.startsWith("preset:") ? new URL(`${source.slice(7)}.jpg`, MATERIALS).href : files.url(source);
    const thumbnail = (material) => {
        const {source} = material, color = colorOf(material);
        if (color) return `linear-gradient(${color}, ${color})`;
        return `url("${source.startsWith("preset:") ? new URL(`thumbs/${source.slice(7)}.webp`, MATERIALS).href : files.url(source)}")`;
    };

    const modal = element("dialog", "rp-room");
    modal.setAttribute("aria-label", t("title"));
    const localUrls = [];
    let outcome = null, stage = null, links = null, job = null, messageTimer = 0, flashTimer = 0;
    const closed = new Promise((resolve) => modal.addEventListener("close", () => resolve(outcome), {once: true}));

    // Header
    const undo = button({label: t("undo"), glyph: "undo-2", text: t("undo"), action: () => store.undo()});
    const redo = button({label: t("redo"), glyph: "redo-2", text: t("redo"), action: () => store.redo()});
    const photoView = button({label: t("photoView"), glyph: "camera", text: t("photoView"), action: () => stage.resetView()});
    const save = button({glyph: "check", text: t("save"), className: "rp-room-primary", action: saveAndClose});
    const cancel = button({glyph: "x", text: t("cancel"), action: () => modal.close()});
    const expand = button({label: t("maximize"), glyph: "maximize-2", className: "rp-room-square rp-room-plain", action: () => {
        const large = modal.classList.toggle("rp-room-maximized");
        expand.replaceChildren(icon(large ? "minimize-2" : "maximize-2"));
        expand.title = large ? t("restore") : t("maximize");
        expand.setAttribute("aria-label", expand.title);
    }});
    const actions = element("div", "rp-room-group", undo, redo, photoView);
    const header = element("header", "rp-room-header",
        element("div", "rp-room-group", element("h3", "", t("title")), actions),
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
    const start = element("div", "rp-room-start", element("p", "", t("roomIntro")),
        button({glyph: "box", text: t("createRoom"), className: "rp-room-primary", action: createRoom}));
    start.hidden = true;
    const viewport = element("div", "rp-room-viewport", frame, start, message, jobBox);

    // Panel
    const panel = element("aside", "rp-room-panel");
    const modelInput = fileInput("", true, (list) => importModel(list));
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

    // The window is already there with what the node shows. Its controls wait for the photo and for the 3D engine.
    const photo = {image: photoElement(sketch), width: 3, height: 2};
    frame.append(photo.image, overlay);
    actions.inert = toolbar.inert = save.disabled = true;
    const observer = new ResizeObserver(fitFrame);
    observer.observe(viewport);
    if (sketch) photo.image.decode().then(() => {
        if (stage) return;
        Object.assign(photo, {width: photo.image.naturalWidth, height: photo.image.naturalHeight});
        fitFrame();
    }, () => {});
    const slow = setTimeout(() => show(t("opening"), {keep: true}), 400);
    const [engine, catalog, read] = await Promise.all([
        loadEngine().catch((error) => ({error})), loadPresets(language).catch(() => []), arriving.then(readPhoto).catch(() => null),
    ]);
    clearTimeout(slow);
    if (!modal.open) return finish();
    hideMessage();
    if (engine.error || !read) {
        show(read ? t("error-editor", {message: engine.error.message}) : t("error-photo"), {error: true, keep: true});
        return finish();
    }
    photo.image.replaceWith(read.image);
    Object.assign(photo, read);
    fitFrame();
    modelInput.accept = engine.MODEL_ACCEPT;
    let library = [];

    const store = new Store({
        photo: {...photo}, room: null,
        objects: placeObjects(scene.objects, saved?.layout, 0), materials: scene.materials, measures: saved?.measures ?? [],
        // The only object of a scene shows its materials without looking for it.
        selected: scene.objects.length === 1 ? scene.objects[0].id : null,
        // The look whose settings are in the panel, and the part chosen with a click.
        active: null, part: null, tool: "translate", linked: true, measuring: false, grid: false, snap: false,
        navigated: false, job: null, category: "", query: "",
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

    /** Runs one job with its progress in view and puts the room it returns in the editor. Tells if it is there. */
    async function roomJob(work, explain) {
        if (job || !stage) return false;
        job = new AbortController();
        hideMessage();
        const {signal} = job;
        try {
            const room = await work({api, signal, onProgress: (value, text) => store.set({job: {value, text: t(text)}})});
            store.set({room, job: null});
            return true;
        } catch (error) {
            store.set({job: null});
            if (!signal.aborted) {
                console.error("RP Room Composer:", error);
                show(explain(error), {error: true, keep: true});
            }
            return false;
        } finally { job = null; }
    }

    async function createRoom() {
        const done = await roomJob((options) => engine.buildRoom({...options, image, width: photo.width, height: photo.height}),
            (error) => t("error-room", {message: reason(error)}));
        if (done) show(t("dragHint"));
    }

    /** The mesh of a room lives in ComfyUI/output: if someone cleaned that folder, the user builds it again. */
    const openSaved = (room) => roomJob(({onProgress, ...options}) => {
        onProgress(.5, "loadingRoom");
        return engine.openRoom({...options, room});
    }, () => t("lost-room"));

    // Objects

    const objectName = (object) => object.name || t("object");
    const partName = (part, objectId) => part.name || `${t("part")} ${stage.partsOf(objectId).indexOf(part) + 1}`;

    async function importModel(list, event) {
        const {isModel, loadModel, modelName} = engine, main = list.find(isModel);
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
            const position = (event && store.state.room && stage.dropPoint(event)) || placed.position;
            hideMessage();
            // Already read from this computer: no need to download it again.
            stage.imported.set(id, root);
            store.edit({objects: [...store.state.objects, {
                id, name: modelName(main.name), model, scale: [1, 1, 1], parts: {}, looks: {}, position, rotation: [0, 0, 0], visible: true,
            }]});
            select(id);
        } catch (error) { fail()(error); }
    }

    function select(id) { store.set({selected: id, active: null, part: null}); }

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

    /** A click chooses the object and the part under the pointer, and shows the settings of its material. */
    function pick(hit) {
        const {selected} = store.state;
        if (hit?.objectId !== selected) select(hit?.objectId ?? null);
        if (hit) choosePart(hit.partId, hit.objectId === selected);
    }

    function choosePart(id, show = true) {
        const object = store.selection;
        store.set({active: object.parts[id] ?? store.state.active, part: id});
        if (show) flash(object.id, [id]);
    }

    function flash(objectId, partIds) {
        clearTimeout(flashTimer);
        stage.highlight(partIds.length ? {objectId, partIds} : null);
        flashTimer = setTimeout(() => stage.highlight(null), 450);
    }

    // Materials

    const isPersonal = (material) => material.category === "Custom";
    const isWorn = (id) => store.isWorn(id);
    /** The library, and what the scene wears without being in it: it comes from another user, or was removed. */
    const personalMaterials = () => {
        const worn = Object.values(store.state.materials).filter((item) => isPersonal(item) && isWorn(item.id));
        return [...new Map([...library, ...worn].map((item) => [item.id, item])).values()];
    };

    /** What a scene keeps of a material: the names in the two languages only serve the search. */
    const definitionOf = ({names, ...definition}) => definition;

    /** The object of the last connection stays selected, with the settings of its material in the panel. */
    function connected({objectId}) {
        const {tool} = store.state;
        store.set({selected: objectId, tool: tool === "scale" ? "translate" : tool});
    }

    const destination = (objectId, partIds) => ({objectId, partIds, pivot: stage.centerOf(objectId, partIds)});

    /** The whole selected object, for who works with the keyboard. */
    function wearEverywhere(material) {
        const object = store.selection;
        if (!object) return;
        const to = destination(object.id, stage.partsOf(object.id).map((part) => part.id));
        store.connect(definitionOf(material), to);
        connected(to);
    }

    /** The panels with the names of the materials. */
    const refreshNames = () => ["parts", "materials", "texture"].forEach((name) => sections[name].refresh());
    const withFirst = (list, material) => [material, ...list.filter((item) => item.id !== material.id)];

    /** A change is shown at once and applied to the library as it is on the server, which another window may have changed. */
    let saving = Promise.resolve();
    function changeLibrary(change) {
        library = change(library);
        const shown = JSON.stringify(library);
        saving = saving.catch(() => {}).then(async () => {
            library = change(await files.readLibrary());
            await files.writeLibrary(library);
            if (modal.open && JSON.stringify(library) !== shown) sections.materials.refresh();
        });
        return saving.catch(fail());
    }

    /** Adds a material to the library. Dropped on a part, it also connects to it. The same picture or color keeps its name. */
    function collect(added, to = null) {
        const material = library.find((item) => item.id === added.id) ?? store.state.materials[added.id] ?? added;
        const saved = changeLibrary((list) => withFirst(list, material));
        if (to) {
            hideMessage();
            store.connect(material, to);
            connected(to);
        } else show(t("materialAdded"));
        store.set({category: "", query: ""});
        sections.materials.refresh();
        return saved;
    }

    async function addMaterial(file, to) {
        show(t("uploading"), {keep: true});
        await files.addMaterial(file).then((material) => collect(material, to)).catch(fail());
    }

    function forget({id}) {
        changeLibrary((list) => list.filter((item) => item.id !== id));
        sections.materials.refresh();
    }

    function rename({id, label: before}, text) {
        const label = text.replace(/\s+/g, " ").trim();
        if (!label || label === before) return;
        store.rename(id, label);
        changeLibrary((list) => list.map((item) => item.id === id ? {...item, label} : item));
        refreshNames();
    }

    /** Name and removal of a personal material, next to what opened it. A click outside or Enter keeps the name, Escape does not. */
    function editMaterial(material, anchor) {
        const name = element("input", "rp-room-field"), worn = isWorn(material.id);
        Object.assign(name, {type: "text", maxLength: 48, value: material.label, autocomplete: "off"});
        name.setAttribute("aria-label", t("materialName"));
        const remove = library.some((item) => item.id === material.id) && button({glyph: "trash-2", text: t("forget"), action: () => {
            name.value = material.label;
            card.hidePopover();
            forget(material);
        }});
        if (remove) Object.assign(remove, {disabled: worn, title: worn ? t("worn") : ""});
        const card = element("div", "rp-room-card", name, remove);
        card.popover = "auto";
        name.addEventListener("keydown", (event) => {
            if (event.key === "Enter") card.hidePopover();
            else if (event.key === "Escape") name.value = material.label;
        });
        // Before the click that closed it does its own work, which may be saving the scene.
        card.addEventListener("beforetoggle", (event) => { if (event.newState === "closed") rename(material, name.value); });
        card.addEventListener("toggle", (event) => { if (event.newState === "closed") card.remove(); });
        modal.append(card);
        card.showPopover();
        const place = anchor.getBoundingClientRect(), {width, height} = card.getBoundingClientRect();
        card.style.left = `${Math.max(8, Math.min(innerWidth - width - 8, place.right - width))}px`;
        card.style.top = `${place.bottom + 6 + height > innerHeight - 8 ? place.top - height - 6 : place.bottom + 6}px`;
        name.focus();
        name.select();
    }

    const editButton = (material) => {
        const node = button({label: t("editMaterial"), glyph: "pencil", className: "rp-room-small", action: () => editMaterial(material, node)});
        node.addEventListener("pointerdown", (event) => event.stopPropagation());
        return node;
    };

    /** While a color is being chosen: the look that takes it, the color it had and what the grid of the materials shows. */
    let tuning = null;
    function tuneColor(color) {
        tuning ??= {objectId: store.state.selected, id: activeLook(), before: activeMaterial(), shown: wornPersonal()};
        const next = colorMaterial(color), material = library.find((item) => item.id === next.id) ?? next;
        tuning.material = material;
        store.replace(tuning.objectId, tuning.id, material, "color");
    }

    /** The color chosen is kept in the library, in place of the previous one when that has no name and nothing wears it. */
    function endTuning() {
        if (!tuning) return;
        const {before, material} = tuning;
        tuning = null;
        store.endGroup();
        const replaced = before.label === colorMaterial(colorOf(before)).label && !isWorn(before.id) ? before.id : null;
        changeLibrary((list) => withFirst(list.filter((item) => item.id !== replaced), material));
        sections.materials.refresh();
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
        // The sizes take the place of the material nodes while the object is being resized.
        if (natural && object.visible && store.state.tool === "scale" && store.state.room && !measuring && !busy) {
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
        links.draw(activeLook());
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

    // Dropping a material on a row of this list is the same as dropping it on the part, also when the part cannot be seen.
    let partsOpen = false;
    section("parts", {
        key: () => JSON.stringify([store.state.selected, stage.partsOf(store.state.selected).length, store.selection?.parts, activeLook(), store.state.part,
            Object.values(store.selection?.looks ?? {}).map((look) => look.material)]),
        build(node) {
            const object = store.selection, parts = object ? stage.partsOf(object.id) : [];
            if (parts.length < 2) return;
            const list = element("div", "rp-room-list"), active = activeLook(), {part: chosen} = store.state;
            const row = (name, chip, material, partIds, action) => {
                const item = element("div", "rp-room-row", chip, element("span", "rp-room-name", name), material && element("span", "rp-room-extra", material.label));
                item.dataset.part = partIds.length === 1 ? partIds[0] : "";
                item.tabIndex = 0;
                item.setAttribute("role", "button");
                item.setAttribute("aria-pressed", String(chosen ? partIds.length === 1 && partIds[0] === chosen : Boolean(material) && object.parts[partIds[0]] === active));
                item.addEventListener("click", action);
                item.addEventListener("keydown", (event) => { if (event.key === "Enter" && event.target === item) action(); });
                item.addEventListener("pointerenter", () => { if (!links.held) stage.highlight({objectId: object.id, partIds}); });
                item.addEventListener("pointerleave", () => { if (!links.held) stage.highlight(null); });
                if (material) item.append(button({label: t("disconnect"), glyph: "x", className: "rp-room-small", action: (event) => {
                    event.stopPropagation();
                    store.disconnect({objectId: object.id, partIds});
                }}));
                return item;
            };
            const all = parts.map((part) => part.id);
            list.append(row(t("allParts"), icon("boxes"), null, all, () => flash(object.id, all)));
            for (const part of parts) {
                const material = store.materialOf(object, part.id), chip = element("span", `rp-room-chip${material ? "" : " rp-room-original"}`);
                if (material) chip.style.backgroundImage = thumbnail(material);
                list.append(row(partName(part, object.id), chip, material, [part.id], () => choosePart(part.id)));
            }
            const title = element("summary", "rp-room-fold", icon("chevron-right"), element("h4", "", t("parts")), element("span", "rp-room-label", parts.length));
            const fold = element("details", "", title, list);
            fold.open = partsOpen;
            fold.addEventListener("toggle", () => { partsOpen = fold.open; });
            node.append(fold);
        },
    });

    section("materials", {
        key: () => JSON.stringify([Boolean(store.state.objects.length), Boolean(currentLooks().length), tuning?.shown ?? wornPersonal()]),
        build(node) {
            if (!store.state.objects.length) return;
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
                const found = [...personalMaterials(), ...catalog].filter((item) => (!store.state.category || item.category === store.state.category)
                    && words.every((word) => (item.names ?? item.label.toLowerCase()).includes(word)));
                const add = element("button", "rp-room-swatch rp-room-add", icon("image-plus"));
                Object.assign(add, {type: "button", title: t("addMaterial")});
                add.setAttribute("aria-label", t("addMaterial"));
                add.addEventListener("click", () => imageInput.click());
                grid.replaceChildren(add, colorTile(), ...found.map(swatch), ...(found.length ? [] : [element("p", "rp-room-note", t("noResults"))]));
                mark();
            };
            const mark = () => {
                const used = new Set(currentLooks().map((id) => store.selection.looks[id].material));
                for (const item of grid.querySelectorAll("[data-id]")) item.setAttribute("aria-pressed", String(used.has(item.dataset.id)));
            };
            search.addEventListener("input", () => { store.set({query: search.value}); fill(); });
            // The field only applies on blur; here the text itself is the filter.
            search.addEventListener("blur", () => { search.value = store.state.query; });
            categories.addEventListener("change", () => { store.set({category: categories.value}); fill(); });
            node.append(element("h4", "", t("materials")), ...(currentLooks().length ? [] : [element("p", "rp-room-note", t("connectHint"))]),
                element("div", "rp-room-search", search, categories), grid);
            fill();
            return mark;
        },
    });

    const wornPersonal = () => Object.values(store.state.materials).filter((item) => isPersonal(item) && isWorn(item.id)).map((item) => item.id);

    /** The field of the browser covers the tile, so its color picker opens next to it. */
    let lastColor = "#b4532f";
    function colorTile() {
        const input = colorField(t("addColor"));
        input.value = lastColor;
        input.addEventListener("change", () => {
            lastColor = input.value;
            collect(colorMaterial(input.value));
        });
        const tile = element("label", "rp-room-swatch rp-room-add", icon("palette"), input);
        tile.title = t("addColor");
        return tile;
    }

    function colorField(label) {
        const input = element("input", "rp-room-color");
        input.type = "color";
        input.setAttribute("aria-label", label);
        return input;
    }

    function swatch(material) {
        const item = element("div", "rp-room-swatch");
        Object.assign(item, {title: material.label, tabIndex: 0});
        item.dataset.id = material.id;
        item.style.backgroundImage = thumbnail(material);
        item.setAttribute("role", "button");
        item.setAttribute("aria-label", material.label);
        item.addEventListener("pointerdown", (event) => {
            const box = item.getBoundingClientRect();
            if (store.state.room && !store.state.job) links.take(event, definitionOf(material), {origin: {x: box.left, y: box.top + box.height / 2}});
        });
        item.addEventListener("keydown", (event) => {
            if (event.key !== "Enter" || event.target !== item) return;
            event.preventDefault();
            wearEverywhere(material);
        });
        if (isPersonal(material)) item.append(editButton(material));
        return item;
    }

    /** Looks of the selected object, in the order of its parts. */
    const currentLooks = () => {
        const object = store.selection;
        return object ? [...new Set(stage.partsOf(object.id).filter((part) => store.materialOf(object, part.id)).map((part) => object.parts[part.id]))] : [];
    };
    const activeLook = () => {
        const used = currentLooks();
        return used.includes(store.state.active) ? store.state.active : used[0] ?? null;
    };
    const activeMaterial = () => store.state.materials[store.selection?.looks[activeLook()]?.material];

    /** The part chosen with a click goes back to its original material, otherwise all the ones of the active look do. */
    function eraseTexture() {
        const object = store.selection, {part} = store.state;
        if (object && !(part && !object.parts[part])) links.erase(activeLook());
    }

    section("texture", {
        // The field of a color stays the same while the color changes, or its picker would close.
        key: () => {
            const material = activeMaterial();
            return JSON.stringify([store.state.selected, activeLook(), material && (colorOf(material) ? "color" : material.id)]);
        },
        build(node) {
            const object = store.selection, id = activeLook(), material = activeMaterial();
            if (!object || !material) return;
            const picture = element("span", "rp-room-chip"), title = element("h4", "rp-room-current"), head = element("div", "rp-room-section-head", picture, title);
            node.append(head);
            let shown = null;
            const update = (current) => {
                if (shown === current) return;
                shown = current;
                title.textContent = current.label;
                picture.style.backgroundImage = thumbnail(current);
                head.querySelector(".rp-room-edit")?.remove();
                if (!isPersonal(current)) return;
                const edit = editButton(current);
                edit.classList.add("rp-room-edit");
                title.after(edit);
            };
            if (colorOf(material)) {
                const picker = colorField(t("color"));
                picker.addEventListener("input", () => tuneColor(picker.value));
                for (const type of ["change", "blur"]) picker.addEventListener(type, endTuning);
                node.append(element("label", "rp-room-setting", element("span", "rp-room-label", t("color")), picker));
                return () => {
                    const current = activeMaterial();
                    update(current);
                    if (picker.value !== colorOf(current)) picker.value = colorOf(current);
                };
            }
            const look = () => store.selection?.looks[id], end = () => store.endGroup();
            const change = (patch) => store.updateLook(object.id, id, patch, "look");
            // Around the size of the material: from an eighth to eight times, even steps to the eye.
            const scale = slider({label: t("scale"), unit: "%", min: 12.5, max: 800, toSlider: (value) => Math.log2(value / 100), fromSlider: (value) => 2 ** value * 100, end,
                change: (value) => change({tile: round(material.tile * value / 100, 5)})});
            const rotation = slider({label: t("rotation"), unit: "°", min: 0, max: 360, end, change: (value) => change({rotation: round(value, 1)})});
            const replaced = (list, axis, value) => list.map((item, index) => index === axis ? value : item), snaps = (event) => event.shiftKey || store.state.snap;
            const turn = axisFields({
                label: t("turn"), hint: t("turnHint"), pace: 1, steps: 15, snaps, end, format: (value) => `${Math.round(value)}°`,
                // From -179 to 180: half a turn to the left is the same as half to the right.
                change: (axis, value) => change({turn: replaced(look().turn, axis, 180 - ((180 - round(value, 1)) % 360 + 360) % 360)}),
            });
            const shift = axisFields({
                label: t("shift"), hint: t("shiftHint"), pace: .2, steps: 5, snaps, end, format: (value) => value.toLocaleString(locale, {maximumFractionDigits: 1, useGrouping: false}),
                change: (axis, value) => change({shift: replaced(look().shift, axis, round(Math.min(1000, Math.max(-1000, value)) / 100, 4))}),
            });
            const blend = slider({label: t("blend"), unit: "%", min: 0, max: 100, end, change: (value) => change({blend: round(value / 100, 3)})});
            blend.node.title = t("blendHint");
            head.append(button({label: t("reset"), glyph: "rotate-ccw", className: "rp-room-small", action: () => {
                const parts = Object.keys(object.parts).filter((part) => store.selection.parts[part] === id);
                end();
                change({...SETTINGS, tile: material.tile, pivot: destination(object.id, parts).pivot});
                end();
            }}));
            node.append(scale.node, rotation.node, turn.node, shift.node, blend.node);
            return () => {
                const now = look();
                if (!now) return;
                update(activeMaterial());
                scale.show(now.tile / material.tile * 100);
                rotation.show(now.rotation);
                turn.show(now.turn);
                shift.show(now.shift.map((value) => value * 100));
                blend.show(now.blend * 100);
            };
        },
    });

    // State of the buttons

    function chooseTool(name) {
        if (store.state.measuring) measureMode(false);
        store.set({tool: name});
    }

    function sync() {
        const {state} = store, busy = Boolean(state.job);
        undo.disabled = busy || !store.past.length;
        redo.disabled = busy || !store.future.length;
        photoView.disabled = !state.navigated;
        for (const name of ["translate", "rotate", "scale"]) tools[name].setAttribute("aria-pressed", String(Boolean(state.room) && !state.measuring && state.tool === name));
        for (const name of ["measuring", "grid", "snap"]) tools[name].setAttribute("aria-pressed", String(state[name]));
        for (const item of Object.values(tools)) item.disabled = !state.room;
        // Away from the point of view of the photo, the room mesh takes its place.
        photo.image.style.visibility = state.navigated && state.room ? "hidden" : "";
        frame.classList.toggle("rp-room-measuring", state.measuring);
        jobBox.hidden = !busy;
        start.hidden = busy || Boolean(state.room);
        save.disabled = busy || !state.room;
        save.title = state.room ? "" : t("saveNeedsRoom");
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
                for (const [id, look] of Object.entries(object.looks)) {
                    const parts = all.filter((part) => object.parts[part.id] === id), material = state.materials[look.material];
                    if (!parts.length || !material) continue;
                    const {areas, span} = stage.surfaceOf(object, parts);
                    surfaces.push({material, look, areas, span: round(span, 4), places: parts.map((part) => `${object.id}:${all.indexOf(part)}`)});
                }
            }
            const materials = collectMaterials(surfaces);
            if (materials.length > MAX_MATERIALS) throw new Error(t("too-many", {count: materials.length, max: MAX_MATERIALS}));
            const layers = await stage.capture();
            const result = {size: [layers.size.width, layers.size.height], materials};
            if (layers.objects) {
                result.position = layers.position;
                result.objects = await files.uploadImage(layers.objects, "scenes");
            }
            result.preview = await files.uploadImage(drawPreview(layers), "previews", "image/jpeg");
            const {geometry, ...room} = state.room;
            outcome = saveScene(scene, key, {...state, room, result});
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
        const {state} = store, command = event.ctrlKey || event.metaKey;
        const run = (command ? {
            z: () => event.shiftKey ? store.redo() : store.undo(), y: () => store.redo(), d: () => store.selection && duplicate(store.selection), s: saveAndClose,
        } : {
            ...(state.room ? {
                w: () => chooseTool("translate"), e: () => chooseTool("rotate"), r: () => chooseTool("scale"),
                m: () => measureMode(!state.measuring), g: () => store.set({grid: !state.grid}), s: () => store.set({snap: !state.snap}),
            } : {}),
            delete: () => state.selected && remove(state.selected), backspace: eraseTexture,
        })[event.key.toLowerCase()];
        if (!run || state.job) return;
        event.preventDefault();
        run();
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
        if (links.held) links.held.drop();
        else if (store.state.measuring) measureMode(false);
        else if (store.state.selected) select(null);
        else if (!store.past.length && !store.state.job) modal.close();
    });
    /** Part under a picture dragged from another window. */
    const partUnder = (event) => {
        const hit = stage && !store.state.job && !event.target.closest?.(".rp-room-panel") ? stage.pick(event) : null;
        return hit && destination(hit.objectId, [hit.partId]);
    };
    const leave = () => {
        viewport.classList.remove("rp-room-drop");
        stage?.highlight(null);
    };
    modal.addEventListener("dragover", (event) => {
        event.preventDefault();
        event.stopPropagation();
        const part = event.dataTransfer.items[0]?.type.startsWith("image/") ? partUnder(event) : null;
        stage?.highlight(part);
        viewport.classList.toggle("rp-room-drop", !part);
    });
    modal.addEventListener("dragleave", (event) => { if (!modal.contains(event.relatedTarget)) leave(); });
    modal.addEventListener("drop", (event) => {
        event.preventDefault();
        event.stopPropagation();
        leave();
        const list = [...event.dataTransfer.files];
        if (!list.length || !stage || store.state.job) return;
        if (list.length === 1 && IMAGES.test(list[0].name)) addMaterial(list[0], partUnder(event));
        else importModel(list, event);
    });

    // Start

    try {
        stage = new engine.Stage(frame, store, {
            materialUrl, onPick: pick, onMeasure: measureEvent,
            modelUrls: (model) => Object.fromEntries(Object.entries(model.files).map(([name, path]) => [name, files.url(path)])),
            onError(kind, error, subject) {
                console.error("RP Room Composer:", error);
                show(t(`error-${kind}`, {name: subject?.name || subject?.label || "", message: reason(error)}), {error: true});
            },
        });
    } catch (error) {
        show(t("error-editor", {message: error.message}), {error: true, keep: true});
        return finish();
    }
    frame.append(overlay);
    links = new Links({modal, viewport, frame, stage, store, t, thumbnail, partName, objectName, onConnect: connected});
    stage.onFrame(drawOverlay);
    store.subscribe(sync);
    actions.inert = toolbar.inert = false;
    sync();
    saving = files.readLibrary().then((items) => {
        library = items;
        // A material may have been renamed after this scene was saved.
        for (const {id, label} of items) if (store.state.materials[id] && store.state.materials[id].label !== label) store.rename(id, label);
        if (modal.open) refreshNames();
    }, () => {});
    if (saved?.room) openSaved(saved.room);
    return finish();

    async function finish() {
        const value = await closed;
        for (const type of ["keydown", "keyup"]) window.removeEventListener(type, outside, true);
        job?.abort();
        links?.held?.drop();
        observer.disconnect();
        clearTimeout(messageTimer);
        clearTimeout(flashTimer);
        stage?.dispose();
        localUrls.forEach((url) => URL.revokeObjectURL(url));
        modal.remove();
        return value;
    }
}
