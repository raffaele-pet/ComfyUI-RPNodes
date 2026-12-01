import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import {
    annotationAt, clamp, imageLocation, loadPixels, migrateBoxPorts, moveRegion, readState, rectangle, resizeRegion, saveRegions,
} from "./region_geometry.js";

const corners = ["nw", "ne", "sw", "se"];
const labels = {
    en: ["Box Editor", "New box", "Undo", "Redo", "Save", "Cancel", "Maximize window", "Restore window",
        "Reset zoom", "Image canvas", "Annotation pen", "Delete annotation", "Delete box", "Annotation",
        "Loading image…", "Could not open the selected image."],
    it: ["Editor riquadri", "Nuovo riquadro", "Annulla modifica", "Ripristina", "Salva", "Annulla", "Massimizza finestra",
        "Ripristina finestra", "Reimposta zoom", "Canvas immagine", "Penna per etichette", "Elimina etichetta", "Elimina riquadro", "Etichetta",
        "Caricamento immagine…", "Impossibile aprire l’immagine selezionata."],
};

function element(tag, className = "", text = "") {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
}

function control(label, icon, variant, action, text = "") {
    const button = element("button", "rp-box-control " + variant, text);
    button.type = "button";
    button.title = label;
    button.setAttribute("aria-label", label);
    if (icon) {
        const glyph = element("i", icon);
        glyph.setAttribute("aria-hidden", "true");
        button.prepend(glyph);
    }
    button.addEventListener("click", action);
    return button;
}

function actionWarning(detail) {
    app.extensionManager.toast.add({severity: "warn", summary: "RP Load Image Regions", detail});
}

function openMaskEditor(node) {
    const options = [];
    node.getExtraMenuOptions?.(app.canvas, options);
    const native = options.find((option) => /Mask\s*Editor/i.test(option?.content ?? ""));
    if (native?.callback) return native.callback();
    const command = app.extensionManager.command;
    const id = "Comfy.MaskEditor.OpenMaskEditor";
    if (command?.commands?.some((item) => item.id === id)) {
        app.canvas.selectNode(node);
        return command.execute(id);
    }
    actionWarning("Use the native Mask Editor from the image preview menu.");
}

function ensureStyle() {
    if (document.getElementById("rp-image-regions-style")) return;
    const style = element("link");
    style.id = "rp-image-regions-style";
    style.rel = "stylesheet";
    style.href = new URL("./load_image_regions.css", import.meta.url).href;
    document.head.append(style);
}

function openBoxEditor(location, entries, onApply) {
    ensureStyle();
    const locale = app.extensionManager.setting?.get?.("Comfy.Locale") || document.documentElement.lang;
    const [title, newBox, undo, redo, save, cancel, maximize, restore, resetZoom, canvas, penName, deleteNote, deleteBox,
        labelText, loading, loadError] = labels[locale?.split("-")[0]] || labels.en;

    const modal = element("dialog", "rp-image-regions");
    modal.setAttribute("aria-label", title);
    const header = element("header", "rp-box-toolbar");
    const start = element("div", "rp-box-tools");
    const end = element("div", "rp-box-tools");
    const viewport = element("div", "rp-box-viewport");
    viewport.tabIndex = 0;
    viewport.setAttribute("aria-label", canvas);
    const image = element("img", "rp-box-image");
    image.alt = "";
    image.draggable = false;
    const overlays = element("div", "rp-box-overlays");
    const pending = element("div", "rp-box-shape rp-box-pending");
    pending.hidden = true;
    const labelEditor = element("div", "rp-box-label-editor");
    labelEditor.hidden = true;
    const label = element("textarea", "rp-box-label-input");
    label.setAttribute("aria-label", labelText);
    label.placeholder = labelText;
    label.rows = 2;
    const erase = control(deleteNote, "icon-[lucide--trash-2]", "rp-box-delete-note", () => {
        label.value = "";
        finishLabel(true);
        viewport.focus({preventScroll: true});
    });
    erase.addEventListener("pointerdown", (event) => event.preventDefault());
    labelEditor.append(label, erase);
    const info = element("div", "rp-box-info");
    const zoomLabel = control(resetZoom, "", "rp-box-zoom", fitImage);
    const dimensions = element("small");
    const status = element("div", "rp-box-status", loading);
    status.setAttribute("role", "status");
    info.hidden = true;
    info.append(zoomLabel, dimensions);
    viewport.append(image, overlays, pending, labelEditor, info, status);

    const add = control(newBox, "icon-[lucide--plus]", "rp-box-add", () => {
        if (!drag) setDrawing(!drawing);
        viewport.focus({preventScroll: true});
    }, newBox);
    const pen = control(penName, "icon-[lucide--pencil]", "rp-box-pen", () => {
        if (drag) return;
        finishLabel(true);
        setPen(!penMode);
        viewport.focus({preventScroll: true});
    });
    const back = control(undo, "icon-[lucide--undo-2]", "rp-box-arrow", () => restoreHistory(previous, next));
    const forward = control(redo, "icon-[lucide--redo-2]", "rp-box-arrow", () => restoreHistory(next, previous));
    const apply = control(save, "pi pi-check", "rp-box-save", () => {
        if (drag || !width) return;
        finishLabel(true);
        onApply(regions, width, height);
        modal.close();
    }, save);
    const close = control(cancel, "pi pi-times", "rp-box-cancel", () => modal.close(), cancel);
    const expand = control(maximize, "icon-[lucide--maximize-2]", "rp-box-expand", () => {
        const expanded = modal.classList.toggle("rp-box-maximized");
        expand.firstElementChild.className = expanded ? "icon-[lucide--minimize-2]" : "icon-[lucide--maximize-2]";
        expand.title = expanded ? restore : maximize;
        expand.setAttribute("aria-label", expand.title);
        viewport.focus({preventScroll: true});
    });
    start.append(element("h3", "", title), back, forward, add, pen);
    end.append(apply, close, expand);
    header.append(start, end);
    modal.append(header, viewport);

    let width = 0, height = 0, baseScale = 1, scale = 1, left = 0, top = 0, fitted = true;
    let regions = [], selected = -1, activeNote = -1, editing = null, drawing = false, penMode = false, space = false, drag = null;
    const previous = [], next = [];
    const snapshot = () => ({
        regions: regions.map((box) => ({...box, annotations: box.annotations.map((note) => ({...note}))})),
        selected,
        activeNote,
    });

    function setDrawing(value) {
        if (value) setPen(false);
        drawing = value;
        add.setAttribute("aria-pressed", String(value));
        viewport.classList.toggle("rp-box-drawing", value);
        viewport.style.cursor = "";
    }

    function setPen(value) {
        if (value) setDrawing(false);
        penMode = value;
        pen.setAttribute("aria-pressed", String(value));
        viewport.classList.toggle("rp-box-writing", value);
        viewport.style.cursor = "";
    }

    function record(before) {
        if (previous.length === 100) previous.shift();
        previous.push(before);
        next.length = 0;
    }

    function restoreHistory(from, to) {
        if (drag) return;
        finishLabel(true);
        if (!from.length) return;
        to.push(snapshot());
        ({regions, selected, activeNote} = from.pop());
        setDrawing(false);
        if (!regions.length) setPen(false);
        render();
        viewport.focus({preventScroll: true});
    }

    function beginLabel(boxIndex, noteIndex, point) {
        selected = boxIndex;
        activeNote = noteIndex;
        const note = regions[boxIndex].annotations[noteIndex];
        editing = {boxIndex, noteIndex, point: note ?? point};
        label.value = note?.text ?? "";
        erase.hidden = !note;
        labelEditor.hidden = false;
        render();
        label.focus({preventScroll: true});
        label.select();
    }

    function finishLabel(commit) {
        if (!editing) return;
        const {boxIndex, noteIndex, point} = editing;
        const notes = regions[boxIndex].annotations;
        const value = label.value;
        editing = null;
        labelEditor.hidden = true;
        if (commit && (notes[noteIndex]?.text ?? "") !== value && (noteIndex >= 0 || value.trim())) {
            record(snapshot());
            if (!value.trim()) {
                notes.splice(noteIndex, 1);
                activeNote = -1;
            } else if (noteIndex >= 0) {
                notes[noteIndex] = {...point, text: value};
            } else {
                activeNote = notes.push({...point, text: value}) - 1;
            }
        }
        render();
    }

    function remove(index) {
        finishLabel(true);
        record(snapshot());
        regions.splice(index, 1);
        selected = -1;
        activeNote = -1;
        if (!regions.length) setPen(false);
        render();
        viewport.focus({preventScroll: true});
    }

    function removeNote() {
        record(snapshot());
        regions[selected].annotations.splice(activeNote, 1);
        activeNote = -1;
        render();
        viewport.focus({preventScroll: true});
    }

    function position(element, x, y, w, h) {
        Object.assign(element.style, {left: x + "px", top: y + "px", width: w + "px", height: h + "px"});
    }

    function placeBox(element, box) {
        position(element, left + box.x0 * scale, top + box.y0 * scale,
            (box.x1 - box.x0) * scale, (box.y1 - box.y0) * scale);
    }

    function render() {
        back.disabled = !previous.length;
        forward.disabled = !next.length;
        pen.disabled = !regions.length;
        position(image, left, top, width * scale, height * scale);
        zoomLabel.textContent = Math.round(100 * scale / baseScale) + "%";
        overlays.replaceChildren(...regions.map((box, index) => {
            const active = selected === index;
            const shape = element("div", "rp-box-shape" + (active ? " rp-box-active" : ""));
            shape.dataset.box = String(index);
            placeBox(shape, box);
            if (active) {
                for (const corner of corners) {
                    const handle = element("span", "rp-box-handle");
                    handle.dataset.corner = corner;
                    shape.append(handle);
                }
            }
            if (active) {
                const actions = element("div", "rp-box-actions");
                const boxWidth = (box.x1 - box.x0) * scale;
                const boxHeight = (box.y1 - box.y0) * scale;
                if (boxWidth < 32 || boxHeight < 27) {
                    actions.classList.add("rp-box-actions-outside");
                    if (top + box.y0 * scale < 30) actions.classList.add("rp-box-actions-below");
                }
                actions.append(control(deleteBox, "icon-[lucide--trash-2]", "rp-box-delete", () => remove(index)));
                actions.addEventListener("pointerdown", (event) => {
                    if (editing && event.button === 0) event.preventDefault();
                });
                shape.append(actions);
            }
            for (const [noteIndex, note] of box.annotations.entries()) {
                if (editing?.boxIndex === index && editing.noteIndex === noteIndex) continue;
                const text = note.text.trim().replace(/\s+/g, " ");
                const mark = control(text, "", "rp-box-mark", (event) => {
                    if (event.detail || drawing || drag) return;
                    finishLabel(true);
                    const current = box.annotations.indexOf(note);
                    if (current >= 0) beginLabel(index, current);
                }, text);
                mark.dataset.annotation = String(noteIndex);
                mark.style.left = note.x * 100 + "%";
                mark.style.top = note.y * 100 + "%";
                mark.classList.toggle("rp-box-mark-left", note.x > 0.65);
                mark.classList.toggle("rp-box-mark-active", active && activeNote === noteIndex);
                shape.append(mark);
            }
            if (editing?.boxIndex === index) {
                const origin = element("span", "rp-box-note-origin");
                origin.style.left = editing.point.x * 100 + "%";
                origin.style.top = editing.point.y * 100 + "%";
                shape.append(origin);
            }
            return shape;
        }));
        if (editing) {
            const box = regions[editing.boxIndex];
            const {x, y} = editing.point;
            const w = Math.min(290, viewport.clientWidth - 12);
            const px = left + (box.x0 + x * (box.x1 - box.x0)) * scale;
            const py = top + (box.y0 + y * (box.y1 - box.y0)) * scale;
            const anchor = px + w + 12 > viewport.clientWidth ? px - w - 8 : px + 8;
            position(labelEditor, clamp(anchor, 6, viewport.clientWidth - w - 6),
                clamp(py - 10, 6, viewport.clientHeight - 58), w, 52);
        }
    }

    function fitImage() {
        if (!width || !viewport.clientWidth || !viewport.clientHeight) return;
        fitted = true;
        baseScale = scale = Math.min(viewport.clientWidth / width, viewport.clientHeight / height);
        left = (viewport.clientWidth - width * scale) / 2;
        top = (viewport.clientHeight - height * scale) / 2;
        render();
    }

    function zoomAt(x, y, factor, dx = 0, dy = 0) {
        const newScale = clamp(scale * factor, baseScale * 0.2, baseScale * 10);
        left = x + (left - x) * newScale / scale + dx;
        top = y + (top - y) * newScale / scale + dy;
        scale = newScale;
        fitted = false;
        render();
    }

    function canvasPoint(event) {
        const bounds = viewport.getBoundingClientRect();
        return {x: event.clientX - bounds.left, y: event.clientY - bounds.top};
    }

    function imagePoint(point) {
        return {x: (point.x - left) / scale, y: (point.y - top) / scale};
    }

    function snap(point) {
        return {x: clamp(Math.round(point.x), 0, width), y: clamp(Math.round(point.y), 0, height)};
    }

    function hitCorner(point, box) {
        let closest, radius = 9;
        for (const corner of corners) {
            const x = corner.includes("w") ? box.x0 : box.x1;
            const y = corner.includes("n") ? box.y0 : box.y1;
            const distance = Math.hypot(point.x - x, point.y - y) * scale;
            if (distance < radius) [closest, radius] = [corner, distance];
        }
        return closest;
    }

    function setCursor(point) {
        const corner = !drawing && !penMode && !space && regions[selected] && hitCorner(point, regions[selected]);
        viewport.style.cursor = corner ? corner + "-resize" : "";
    }

    function boxAt(point, cycle, preferSelected = false) {
        const hits = regions.map((box, index) => point.x >= box.x0 && point.x <= box.x1 &&
            point.y >= box.y0 && point.y <= box.y1 ? index : -1).filter((index) => index >= 0).reverse();
        if (!hits.length) return -1;
        if (preferSelected && !cycle && hits.includes(selected)) return selected;
        return cycle ? hits[(hits.indexOf(selected) + 1) % hits.length] : hits[0];
    }

    const touches = new Map();
    function touchView() {
        const [a, b] = touches.values();
        return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y)};
    }

    viewport.addEventListener("wheel", (event) => {
        if (!width || event.target === label || !event.deltaY) return;
        event.preventDefault();
        if (drag) return;
        const {x, y} = canvasPoint(event);
        zoomAt(x, y, event.deltaY < 0 ? 1.1 : 0.9);
    }, {passive: false});

    viewport.addEventListener("pointerdown", (event) => {
        if (!width || (event.button !== 0 && event.button !== 1)) return;
        const pan = space || event.button === 1;
        const button = event.target.closest("button,textarea");
        const mark = button?.matches("[data-annotation]") ? button : null;
        if (!pan && button && !mark) return;
        const owner = mark ? Number(mark.parentElement.dataset.box) : -1;
        const note = mark && regions[owner].annotations[Number(mark.dataset.annotation)];
        const point = canvasPoint(event);
        if (event.pointerType === "touch") {
            touches.set(event.pointerId, point);
            viewport.setPointerCapture(event.pointerId);
            if (touches.size > 1) {
                if (drag?.before) ({regions, selected, activeNote} = drag.before);
                pending.hidden = true;
                drag = {kind: "pinch"};
                viewport.dataset.drag = "pan";
                render();
                return;
            }
        }
        if (drag) return;
        finishLabel(true);
        const pixel = imagePoint(point);
        const onImage = pixel.x >= 0 && pixel.y >= 0 && pixel.x <= width && pixel.y <= height;
        const corner = !pan && !drawing && !penMode && !mark && !event.altKey && regions[selected] && hitCorner(pixel, regions[selected]);
        const index = corner ? selected : (!pan && !drawing ? boxAt(pixel, event.altKey, penMode) : -1);
        if (!pan && note) {
            const noteIndex = regions[owner].annotations.indexOf(note);
            if (noteIndex < 0) return;
            const before = snapshot();
            selected = owner;
            activeNote = noteIndex;
            drag = {kind: "annotation", point: pixel, original: note, before, moved: false};
        } else if (pan || (!drawing && index < 0)) {
            drag = {kind: "pan", point, left, top};
            if (!pan && selected >= 0) {
                selected = -1;
                activeNote = -1;
                render();
            }
        } else if (drawing) {
            if (!onImage) return;
            drag = {kind: "draw", point: snap(pixel)};
            pending.hidden = false;
            placeBox(pending, rectangle(drag.point, drag.point));
        } else if (penMode) {
            drag = {kind: "new-annotation", boxIndex: index, point: pixel};
        } else {
            const before = snapshot();
            selected = index;
            activeNote = -1;
            render();
            drag = {kind: corner ? "resize" : "move", point: pixel, corner, before, original: {...regions[selected]}};
        }
        event.preventDefault();
        viewport.focus({preventScroll: true});
        viewport.dataset.drag = drag.kind;
        drag.id = event.pointerId;
        viewport.setPointerCapture(event.pointerId);
    });

    function movePointer(event) {
        const point = canvasPoint(event);
        if (touches.has(event.pointerId)) {
            const prior = touches.size === 2 ? touchView() : null;
            touches.set(event.pointerId, point);
            if (drag?.kind === "pinch" && prior?.distance > 0) {
                const current = touchView();
                zoomAt(prior.x, prior.y, current.distance / prior.distance, current.x - prior.x, current.y - prior.y);
            }
        }
        const pixel = imagePoint(point);
        if (!drag) {
            setCursor(pixel);
            return;
        }
        if (event.pointerId !== drag.id) return;
        if (drag.kind === "pan") {
            if (point.x === drag.point.x && point.y === drag.point.y && fitted) return;
            fitted = false;
            left = drag.left + point.x - drag.point.x;
            top = drag.top + point.y - drag.point.y;
        } else if (drag.kind === "draw") {
            placeBox(pending, rectangle(drag.point, snap(pixel)));
            return;
        } else if (drag.kind === "new-annotation") {
            return;
        } else if (drag.kind === "annotation") {
            const dx = pixel.x - drag.point.x, dy = pixel.y - drag.point.y;
            if (!drag.moved && Math.hypot(dx, dy) * scale < 3) return;
            drag.moved = true;
            const box = regions[selected];
            const original = drag.original;
            const point = {x: box.x0 + original.x * (box.x1 - box.x0) + dx,
                y: box.y0 + original.y * (box.y1 - box.y0) + dy};
            box.annotations[activeNote] = {...original, ...annotationAt(box, point)};
        } else if (drag.kind === "move") {
            regions[selected] = moveRegion(drag.original, Math.round(pixel.x - drag.point.x), Math.round(pixel.y - drag.point.y), width, height);
        } else {
            regions[selected] = resizeRegion(drag.original, drag.corner, snap(pixel), width, height);
        }
        render();
    }

    function endPointer(event) {
        touches.delete(event.pointerId);
        if (!drag) return;
        if (drag.kind === "pinch") {
            if (touches.size === 1) {
                const [[id, point]] = touches;
                drag = {kind: "pan", id, point, left, top};
                return;
            }
            if (touches.size) return;
        } else if (event.pointerId !== drag.id) return;
        else if (event.type === "pointerup") movePointer(event);
        const current = drag;
        drag = null;
        delete viewport.dataset.drag;
        pending.hidden = true;
        if (event.type !== "pointerup") {
            if (current.before) ({regions, selected, activeNote} = current.before);
        } else if (current.kind === "draw") {
            const box = rectangle(current.point, snap(imagePoint(canvasPoint(event))));
            if (box.x1 > box.x0 && box.y1 > box.y0) {
                record(snapshot());
                selected = regions.push({...box, annotations: []}) - 1;
                activeNote = -1;
                setDrawing(false);
            }
        } else if (current.kind === "new-annotation") {
            const at = imagePoint(canvasPoint(event));
            if (Math.hypot(at.x - current.point.x, at.y - current.point.y) * scale < 6) {
                beginLabel(current.boxIndex, -1, annotationAt(regions[current.boxIndex], current.point));
                return;
            }
        } else if (current.kind === "annotation") {
            if (!current.moved) {
                beginLabel(selected, activeNote);
                return;
            }
            const note = regions[selected].annotations[activeNote];
            if (note.x !== current.original.x || note.y !== current.original.y) record(current.before);
        } else if (current.before) {
            const {x0, y0, x1, y1} = current.original;
            const box = regions[selected];
            if (box.x0 !== x0 || box.y0 !== y0 || box.x1 !== x1 || box.y1 !== y1) record(current.before);
        }
        if (current.kind !== "draw") setCursor(imagePoint(canvasPoint(event)));
        render();
    }

    viewport.addEventListener("pointermove", movePointer);
    viewport.addEventListener("pointerup", endPointer);
    viewport.addEventListener("pointercancel", endPointer);
    viewport.addEventListener("lostpointercapture", endPointer);
    viewport.addEventListener("contextmenu", (event) => {
        if (event.target !== label) event.preventDefault();
    });
    labelEditor.addEventListener("focusout", (event) => {
        if (!labelEditor.contains(event.relatedTarget)) finishLabel(true);
    });
    modal.addEventListener("keydown", (event) => {
        const key = event.key.toLowerCase();
        const modifier = (event.ctrlKey || event.metaKey) && !event.altKey;
        event.stopPropagation();
        if (modifier && key === "enter") {
            event.preventDefault();
            apply.click();
        } else if (labelEditor.contains(event.target)) {
            if (key === "escape" || (event.target === label && key === "enter" && !event.shiftKey && !event.isComposing)) {
                event.preventDefault();
                finishLabel(key === "enter");
                viewport.focus({preventScroll: true});
            }
        } else if (modifier && (key === "z" || key === "y")) {
            event.preventDefault();
            if (key === "y" || event.shiftKey) restoreHistory(next, previous);
            else restoreHistory(previous, next);
        } else if (key === " " && !modifier) {
            event.preventDefault();
            space = true;
            viewport.classList.add("rp-box-space");
            viewport.focus({preventScroll: true});
        } else if (key === "escape" && (drawing || penMode) && !drag) {
            event.preventDefault();
            setDrawing(false);
            setPen(false);
        } else if ((key === "delete" || key === "backspace") && selected >= 0 && !drag) {
            event.preventDefault();
            if (activeNote >= 0) removeNote();
            else remove(selected);
        }
    });
    const clearSpace = () => {
        space = false;
        viewport.classList.remove("rp-box-space");
    };
    modal.addEventListener("keyup", (event) => { if (event.key === " ") clearSpace(); });
    window.addEventListener("blur", clearSpace);
    modal.addEventListener("cancel", (event) => {
        if (drag) {
            event.preventDefault();
            if (drag.before) ({regions, selected, activeNote} = drag.before);
            drag = null;
            touches.clear();
            pending.hidden = true;
            delete viewport.dataset.drag;
            render();
        }
    });

    const observer = new ResizeObserver(() => { if (fitted) fitImage(); else render(); });
    observer.observe(viewport);
    modal.addEventListener("close", () => {
        observer.disconnect();
        window.removeEventListener("blur", clearSpace);
        modal.remove();
    }, {once: true});
    add.disabled = apply.disabled = true;
    setDrawing(false);
    setPen(false);
    render();
    document.body.append(modal);
    modal.showModal();
    viewport.focus({preventScroll: true});
    image.addEventListener("load", () => {
        width = image.naturalWidth;
        height = image.naturalHeight;
        regions = loadPixels(entries, width, height);
        status.hidden = true;
        info.hidden = false;
        dimensions.textContent = width + "×" + height;
        add.disabled = apply.disabled = false;
        fitImage();
    }, {once: true});
    image.addEventListener("error", () => { status.textContent = loadError; }, {once: true});
    const {filename, subfolder, type} = location;
    image.src = api.apiURL("/view?" + new URLSearchParams({filename, subfolder, type, channel: "rgb"}));
    return modal;
}

app.registerExtension({
    name: "RPNodes.LoadImageRegions",
    beforeConfigureGraph(workflow) {
        migrateBoxPorts(workflow);
    },
    nodeCreated(node) {
        if (node.comfyClass !== "RPLoadImageRegions") return;
        const find = (name) => node.widgets?.find((widget) => widget.name === name);
        const data = find("region_data");
        if (data) {
            data.hidden = true;
            data.computeSize = () => [0, -4];
        }
        let editor;
        node.addWidget("button", "Edit selection", null, () => {
            const location = imageLocation(find("image")?.value);
            if (!location) return actionWarning("Choose an image first.");
            if (find("selection_mode")?.value !== "Boxes") return openMaskEditor(node);
            if (editor?.open || !data) return;
            const state = readState(data.value);
            editor = openBoxEditor(location, state.images[location.key], (regions, width, height) => {
                const value = JSON.stringify(saveRegions(readState(data.value), location.key, regions, width, height));
                if (value === data.value) return;
                node.graph?.beforeChange?.();
                data.value = value;
                node.graph?.afterChange?.();
                node.setDirtyCanvas(true, true);
            });
        }, {serialize: false});
    },
});
