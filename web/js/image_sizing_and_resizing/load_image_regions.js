import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import {
    bounds, clamp, containsPoint, imageLocation, loadPixels, migrateBoxPorts, moveCorner, moveRegion, readState, rectangle, saveRegions,
} from "./region_geometry.js";

const labels = {
    en: ["Box Editor", "New box", "Undo", "Redo", "Save", "Cancel", "Maximize window", "Restore window",
        "Reset zoom", "Image canvas", "Edit label", "Delete box", "Label", "Loading image…", "Could not open the selected image."],
    it: ["Editor riquadri", "Nuovo riquadro", "Annulla modifica", "Ripristina", "Salva", "Annulla", "Massimizza finestra",
        "Ripristina finestra", "Reimposta zoom", "Canvas immagine", "Modifica etichetta", "Elimina riquadro", "Etichetta",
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
    const [title, newBox, undo, redo, save, cancel, maximize, restore, resetZoom, canvas, editLabel, deleteBox,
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
    const label = element("textarea", "rp-box-label-input");
    label.setAttribute("aria-label", labelText);
    label.placeholder = labelText;
    label.rows = 2;
    label.hidden = true;
    const info = element("div", "rp-box-info");
    const zoomLabel = control(resetZoom, "", "rp-box-zoom", fitImage);
    const dimensions = element("small");
    const status = element("div", "rp-box-status", loading);
    status.setAttribute("role", "status");
    info.hidden = true;
    info.append(zoomLabel, dimensions);
    viewport.append(image, overlays, pending, label, info, status);

    const add = control(newBox, "icon-[lucide--plus]", "rp-box-add", () => {
        if (!drag) setDrawing(!drawing);
        viewport.focus({preventScroll: true});
    }, newBox);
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
    start.append(element("h3", "", title), back, forward, add);
    end.append(apply, close, expand);
    header.append(start, end);
    modal.append(header, viewport);

    let width = 0, height = 0, baseScale = 1, scale = 1, left = 0, top = 0, fitted = true;
    let regions = [], selected = -1, editing = -1, drawing = false, space = false, drag = null;
    const previous = [], next = [];
    const snapshot = () => ({regions: regions.map((box) => ({...box})), selected});

    function setDrawing(value) {
        drawing = value;
        add.setAttribute("aria-pressed", String(value));
        viewport.classList.toggle("rp-box-drawing", value);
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
        ({regions, selected} = from.pop());
        setDrawing(false);
        render();
        viewport.focus({preventScroll: true});
    }

    function beginLabel(index) {
        if (drawing || drag) return;
        finishLabel(true);
        selected = editing = index;
        label.value = regions[index].label;
        label.hidden = false;
        render();
        label.focus({preventScroll: true});
        label.select();
    }

    function finishLabel(commit) {
        if (editing < 0) return;
        const box = regions[editing];
        const value = label.value;
        editing = -1;
        label.hidden = true;
        if (commit && box.label !== value) {
            record(snapshot());
            box.label = value;
        }
        render();
    }

    function remove(index) {
        finishLabel(true);
        record(snapshot());
        regions.splice(index, 1);
        selected = -1;
        render();
        viewport.focus({preventScroll: true});
    }

    function position(element, x, y, w, h) {
        Object.assign(element.style, {left: x + "px", top: y + "px", width: w + "px", height: h + "px"});
    }

    function placeBox(element, points) {
        const box = bounds(points);
        position(element, left + box.x0 * scale, top + box.y0 * scale,
            (box.x1 - box.x0) * scale, (box.y1 - box.y0) * scale);
        return box;
    }

    function render() {
        back.disabled = !previous.length;
        forward.disabled = !next.length;
        position(image, left, top, width * scale, height * scale);
        zoomLabel.textContent = Math.round(100 * scale / baseScale) + "%";
        overlays.replaceChildren(...regions.map((box, index) => {
            const active = selected === index;
            const shape = element("div", "rp-box-shape" + (active ? " rp-box-active" : ""));
            shape.dataset.box = String(index);
            const frame = placeBox(shape, box.points);
            const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            svg.setAttribute("aria-hidden", "true");
            const polygon = document.createElementNS(svg.namespaceURI, "polygon");
            polygon.setAttribute("points", box.points.map(({x,y}) =>
                [(x - frame.x0) * scale, (y - frame.y0) * scale].join(",")).join(" "));
            svg.append(polygon);
            shape.append(svg);
            if (active) {
                for (const {x, y} of box.points) {
                    const handle = element("span", "rp-box-handle");
                    handle.style.left = (x - frame.x0) * scale + "px";
                    handle.style.top = (y - frame.y0) * scale + "px";
                    shape.append(handle);
                }
            }
            if ((box.label || active) && editing !== index) {
                const actions = element("div", "rp-box-actions");
                const boxWidth = (frame.x1 - frame.x0) * scale;
                const boxHeight = (frame.y1 - frame.y0) * scale;
                if (active && (boxWidth < 76 || boxHeight < 27)) {
                    actions.classList.add("rp-box-actions-outside");
                    if (top + frame.y0 * scale < 30) actions.classList.add("rp-box-actions-below");
                } else {
                    const first = box.points[0];
                    actions.style.left = clamp((first.x - frame.x0) * scale + 3, 3, Math.max(3, boxWidth - 65)) + "px";
                    actions.style.top = clamp((first.y - frame.y0) * scale + 3, 3, Math.max(3, boxHeight - 24)) + "px";
                }
                const text = box.label.trim().replace(/\s+/g, " ");
                const edit = control(editLabel, active ? "icon-[lucide--pencil]" : "", "rp-box-tag", () => beginLabel(index), text);
                edit.title = text || editLabel;
                actions.append(edit);
                if (active) actions.append(control(deleteBox, "icon-[lucide--trash-2]", "rp-box-delete", () => remove(index)));
                actions.addEventListener("pointerdown", (event) => {
                    if (editing >= 0 && event.button === 0) event.preventDefault();
                });
                shape.append(actions);
            }
            return shape;
        }));
        if (editing >= 0) {
            const box = bounds(regions[editing].points);
            const w = Math.min(Math.max(190, (box.x1 - box.x0) * scale), 360, viewport.clientWidth - 12);
            const x = clamp(left + box.x0 * scale, 6, viewport.clientWidth - w - 6);
            const y = clamp(top + box.y0 * scale, 6, viewport.clientHeight - 55);
            position(label, x, y, w, 49);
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
        let closest = null, radius = 9;
        for (const [corner, {x,y}] of box.points.entries()) {
            const distance = Math.hypot(point.x - x, point.y - y) * scale;
            if (distance < radius) [closest, radius] = [corner, distance];
        }
        return closest;
    }

    function setCursor(point) {
        const corner = (!drawing && !space && regions[selected]) ? hitCorner(point, regions[selected]) : null;
        viewport.style.cursor = corner !== null ? "move" : "";
    }

    function boxAt(point, cycle) {
        const hits = regions.map((box, index) => containsPoint(box.points, point) ? index : -1)
            .filter((index) => index >= 0).reverse();
        if (!hits.length) return -1;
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
        if (!pan && event.target.closest("button,textarea")) return;
        const point = canvasPoint(event);
        if (event.pointerType === "touch") {
            touches.set(event.pointerId, point);
            viewport.setPointerCapture(event.pointerId);
            if (touches.size > 1) {
                if (drag?.before) ({regions, selected} = drag.before);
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
        const corner = (!pan && !drawing && !event.altKey && regions[selected]) ? hitCorner(pixel, regions[selected]) : null;
        const index = corner !== null ? selected : (!pan && !drawing ? boxAt(pixel, event.altKey) : -1);
        if (pan || (!drawing && index < 0)) {
            drag = {kind: "pan", point, left, top};
            if (!pan && selected >= 0) {
                selected = -1;
                render();
            }
        } else if (drawing) {
            if (!onImage) return;
            drag = {kind: "draw", point: snap(pixel)};
            pending.hidden = false;
            placeBox(pending, rectangle(drag.point, drag.point));
        } else {
            const before = snapshot();
            selected = index;
            render();
            drag = {kind: corner !== null ? "resize" : "move", point: pixel, corner, before, original: regions[selected]};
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
        } else if (drag.kind === "move") {
            regions[selected] = moveRegion(drag.original, Math.round(pixel.x - drag.point.x), Math.round(pixel.y - drag.point.y), width, height);
        } else {
            const vertex = drag.original.points[drag.corner];
            const target = snap({x: vertex.x + pixel.x - drag.point.x, y: vertex.y + pixel.y - drag.point.y});
            const next = moveCorner(drag.original, drag.corner, target);
            if (next) regions[selected] = next;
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
            if (current.before) ({regions, selected} = current.before);
        } else if (current.kind === "draw") {
            const points = rectangle(current.point, snap(imagePoint(canvasPoint(event))));
            if (points[2].x > points[0].x && points[2].y > points[0].y) {
                record(snapshot());
                selected = regions.push({points, label: ""}) - 1;
                setDrawing(false);
            }
        } else if (current.before) {
            if (regions[selected].points.some(({x,y}, index) =>
                x !== current.original.points[index].x || y !== current.original.points[index].y)) record(current.before);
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
    viewport.addEventListener("dblclick", (event) => {
        if (drawing || event.target.closest("button,textarea")) return;
        const index = boxAt(imagePoint(canvasPoint(event)), false);
        if (index >= 0) beginLabel(index);
    });

    label.addEventListener("blur", () => finishLabel(true));
    modal.addEventListener("keydown", (event) => {
        const key = event.key.toLowerCase();
        const modifier = (event.ctrlKey || event.metaKey) && !event.altKey;
        event.stopPropagation();
        if (modifier && key === "enter") {
            event.preventDefault();
            apply.click();
        } else if (event.target === label) {
            if (key === "escape" || (key === "enter" && !event.shiftKey && !event.isComposing)) {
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
        } else if (key === "escape" && drawing && !drag) {
            event.preventDefault();
            setDrawing(false);
        } else if ((key === "delete" || key === "backspace") && selected >= 0 && !drag) {
            event.preventDefault();
            remove(selected);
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
            if (drag.before) ({regions, selected} = drag.before);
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
        const detail = node.comfyClass === "RPDetailRegionLoader";
        if (!detail && node.comfyClass !== "RPLoadImageRegions") return;
        const find = (name) => node.widgets?.find((widget) => widget.name === name);
        const data = find(detail ? "detail_region_data" : "region_data");
        if (data) {
            data.hidden = true;
            data.computeSize = () => [0, -4];
        }
        let editor;
        node.addWidget("button", detail ? "Edit detail regions" : "Edit selection", null, () => {
            const location = imageLocation(find("image")?.value);
            if (!location) return actionWarning("Choose an image first.");
            if (find(detail ? "region_tool" : "selection_mode")?.value !== "Boxes") return openMaskEditor(node);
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
