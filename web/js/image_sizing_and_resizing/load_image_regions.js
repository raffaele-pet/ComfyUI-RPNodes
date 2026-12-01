import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { clamp, imageLocation, loadPixels, moveRegion, readState, rectangle, resizeRegion, saveRegions } from "./region_geometry.js";

const colors = ["#78abff", "#77d7b4", "#ffbd73", "#d8a4ff", "#f48aa8"];
const corners = ["nw", "ne", "sw", "se"];

function element(tag, text = "", className = "") {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = className;
    return node;
}

function svg(tag, attributes = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
}

function button(text, action, className = "") {
    const item = element("button", text, className);
    item.type = "button";
    item.addEventListener("click", action);
    return item;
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

export function openBoxEditor(location, entries, onApply) {
    ensureStyle();
    const modal = element("dialog", "", "rp-image-regions");
    modal.setAttribute("aria-labelledby", "rp-image-region-title");
    const title = element("h2", "RP Load Image Regions");
    title.id = "rp-image-region-title";
    const header = element("header");
    const heading = element("div");
    const file = element("p", location.filename);
    heading.append(title, file);
    header.append(heading);

    const body = element("div", "", "rp-reg-body");
    const view = element("div", "", "rp-reg-view");
    const toolbar = element("div", "", "rp-reg-toolbar");
    const tools = element("div", "", "rp-reg-row");
    const zoomTools = element("div", "", "rp-reg-row");
    const zoomLabel = element("span", "—", "rp-reg-zoom");
    const viewport = element("div", "", "rp-reg-viewport");
    viewport.tabIndex = 0;
    viewport.setAttribute("aria-label", "Image canvas");
    const scroll = element("div", "", "rp-reg-scroll");
    const surface = element("div", "", "rp-reg-surface");
    const preview = element("img");
    preview.alt = "";
    const overlay = svg("svg", {"aria-hidden": "true"});
    surface.append(preview, overlay);
    scroll.append(surface);
    viewport.append(scroll);
    view.append(toolbar, viewport);

    const panel = element("aside", "", "rp-reg-panel");
    const regionHeading = element("h3", "Bounding boxes");
    const boxes = element("div", "", "rp-reg-list");
    const fields = element("div", "", "rp-reg-fields");
    const labelField = element("label", "Label");
    const label = element("textarea");
    label.placeholder = "e.g. number 45";
    label.rows = 3;
    labelField.append(label);
    const coordinates = element("div", "", "rp-reg-coordinates");
    const coordinateFields = ["X", "Y", "Width", "Height"].map((name) => {
        const field = element("label", `${name} (px)`);
        const input = element("input");
        input.type = "number";
        input.step = 1;
        field.append(input);
        coordinates.append(field);
        input.addEventListener("change", setCoordinates);
        input.addEventListener("blur", setCoordinates);
        return input;
    });
    const remove = button("Delete box", deleteSelected);
    const fieldActions = element("div", "", "rp-reg-row");
    fieldActions.append(remove);
    fields.append(labelField, coordinates, fieldActions);
    panel.append(regionHeading, boxes, fields);
    body.append(view, panel);

    const footer = element("footer");
    const status = element("p", "Loading image…", "rp-reg-muted");
    status.setAttribute("role", "status");
    const apply = button("Apply boxes", () => {
        if (!width || drag) return;
        if (coordinateFields.includes(document.activeElement)) setCoordinates();
        onApply(regions, width, height);
        modal.close();
    }, "rp-reg-primary");
    footer.append(status, button("Cancel", () => modal.close()), apply);
    modal.append(header, body, footer);

    let regions = [], selected = -1, tool = "Draw", scale = 1, fit = true;
    let width = 0, height = 0, drag = null, draft = null, labelSnapshot = null;
    const undoStack = [];
    const snapshot = () => ({ regions: regions.map((region) => ({...region})), selected });
    const color = (index) => colors[index % colors.length];
    const toolButtons = ["Draw", "Select", "Pan"].map((name) => button(name, () => setTool(name)));
    const undo = button("Undo", undoChange);
    const zoomOut = button("−", () => changeZoom(0.8));
    zoomOut.setAttribute("aria-label", "Zoom out");
    const fitButton = button("Fit", () => { fit = true; fitImage(); });
    const zoomIn = button("+", () => changeZoom(1.25));
    zoomIn.setAttribute("aria-label", "Zoom in");
    tools.append(...toolButtons, undo);
    zoomTools.append(zoomOut, zoomLabel, zoomIn, fitButton);
    toolbar.append(tools, zoomTools);

    function setTool(name) {
        tool = name;
        viewport.dataset.tool = tool;
        for (const item of toolButtons) item.setAttribute("aria-pressed", String(item.textContent === tool));
        drawOverlay();
    }

    function remember(value = snapshot()) {
        if (undoStack.length >= 50) undoStack.shift();
        undoStack.push(value);
        undo.disabled = false;
    }

    function undoChange() {
        if (!undoStack.length || drag) return;
        ({regions, selected} = undoStack.pop());
        refresh();
    }

    function deleteSelected() {
        if (selected < 0 || drag) return;
        remember();
        regions.splice(selected, 1);
        selected = Math.min(selected, regions.length - 1);
        refresh();
    }

    function setCoordinates() {
        if (selected < 0) return;
        const values = coordinateFields.map((input) => input.valueAsNumber);
        if (!values.every(Number.isFinite)) return refreshFields();
        const [px, py, w, h] = values.map(Math.round);
        const x0 = clamp(px, 0, width - 1), y0 = clamp(py, 0, height - 1);
        const x1 = x0 + clamp(w, 1, width - x0), y1 = y0 + clamp(h, 1, height - y0);
        const region = regions[selected];
        if (region.x0 === x0 && region.y0 === y0 && region.x1 === x1 && region.y1 === y1) return refreshFields();
        remember();
        Object.assign(region, {x0, y0, x1, y1});
        refresh();
    }

    function refreshFields() {
        const active = regions[selected];
        fields.hidden = !active;
        if (!active) return;
        const values = [active.x0, active.y0, active.x1 - active.x0, active.y1 - active.y0];
        const limits = [width - 1, height - 1, width - active.x0, height - active.y0];
        coordinateFields.forEach((input, i) => {
            input.min = i < 2 ? 0 : 1;
            input.max = limits[i];
            input.value = values[i];
        });
        if (label.value !== active.label) label.value = active.label;
    }

    function refreshList() {
        regionHeading.textContent = `Bounding boxes (${regions.length})`;
        if (!regions.length) {
            boxes.replaceChildren(element("p", "Drag on the image to draw a box.", "rp-reg-empty"));
            return;
        }
        boxes.replaceChildren(...regions.map((region, index) => {
            const item = button("", () => { selected = index; refresh(); }, "rp-reg-item");
            const number = element("span", index + 1, "rp-reg-chip");
            number.style.background = color(index);
            item.setAttribute("aria-pressed", String(index === selected));
            item.append(number, element("span", region.label.trim() || `Box ${index + 1}`));
            return item;
        }));
    }

    function handlePosition(region, corner) {
        return [corner.includes("w") ? region.x0 : region.x1, corner.includes("n") ? region.y0 : region.y1];
    }

    function drawOverlay() {
        const graphics = [];
        for (const [index, region] of regions.entries()) {
            const active = index === selected;
            const tint = color(index);
            const { x0, y0, x1, y1 } = region;
            graphics.push(svg("rect", {x:x0, y:y0, width:x1-x0, height:y1-y0, fill:tint,
                "fill-opacity":active ? 0.16 : 0.07, stroke:tint, "stroke-width":active ? 2 : 1,
                "vector-effect":"non-scaling-stroke"}));
            const markSize = 17 / scale;
            const pinY = clamp(y0, 0, Math.max(0, height - markSize));
            const pinX = clamp(x0, 0, Math.max(0, width - markSize));
            graphics.push(svg("rect", {x:pinX, y:pinY, width:markSize, height:markSize, rx:2/scale, fill:tint}));
            const number = svg("text", {x:pinX+markSize/2, y:pinY+markSize*0.73, "text-anchor":"middle",
                fill:"#141519", "font-size":11/scale, "font-weight":"700"});
            number.textContent = index + 1;
            graphics.push(number);
            if (active && tool === "Select") for (const corner of corners) {
                const [x,y] = handlePosition(region, corner);
                const half = 4/scale;
                graphics.push(svg("rect", {x:x-half,y:y-half,width:2*half,height:2*half,fill:tint,stroke:"#15161b",
                    "stroke-width":1,"vector-effect":"non-scaling-stroke"}));
            }
        }
        if (draft) graphics.push(svg("rect", {x:draft.x0,y:draft.y0,width:draft.x1-draft.x0,height:draft.y1-draft.y0,
            fill:color(regions.length),"fill-opacity":0.18,stroke:color(regions.length),"stroke-width":2,"vector-effect":"non-scaling-stroke"}));
        overlay.replaceChildren(...graphics);
    }

    function refresh() {
        refreshList();
        refreshFields();
        drawOverlay();
        undo.disabled = !undoStack.length;
        if (width) status.textContent = `${width} × ${height} px · ${regions.length} ${regions.length === 1 ? "box" : "boxes"}`;
    }

    function setScale(value) {
        scale = value;
        surface.style.width = `${width * scale}px`;
        surface.style.height = `${height * scale}px`;
        zoomLabel.textContent = `${Math.round(scale * 100)}%`;
        drawOverlay();
    }

    function fitImage() {
        if (!width || !viewport.clientWidth || !viewport.clientHeight) return;
        setScale(Math.max(0.0001, Math.min((viewport.clientWidth - 26) / width, (viewport.clientHeight - 26) / height, 4)));
        viewport.scrollLeft = viewport.scrollTop = 0;
    }

    function changeZoom(multiplier) {
        if (!width) return;
        const rect = surface.getBoundingClientRect(), viewRect = viewport.getBoundingClientRect();
        const x = (viewRect.left + viewport.clientWidth/2 - rect.left) / scale;
        const y = (viewRect.top + viewport.clientHeight/2 - rect.top) / scale;
        fit = false;
        setScale(clamp(scale * multiplier, Math.min(0.02, scale), 8));
        const next = surface.getBoundingClientRect();
        viewport.scrollLeft += next.left + x * scale - viewRect.left - viewport.clientWidth/2;
        viewport.scrollTop += next.top + y * scale - viewRect.top - viewport.clientHeight/2;
    }

    function imagePoint(event) {
        const rect = surface.getBoundingClientRect();
        return {x:clamp(Math.round((event.clientX - rect.left) * width / rect.width),0,width),
                y:clamp(Math.round((event.clientY - rect.top) * height / rect.height),0,height)};
    }

    viewport.addEventListener("pointerdown", (event) => {
        if (!width || drag || (event.button !== 0 && event.button !== 1)) return;
        if (event.button === 1 || tool === "Pan") {
            drag = {kind:"pan", x:event.clientX, y:event.clientY, left:viewport.scrollLeft, top:viewport.scrollTop};
        } else {
            if (!surface.contains(event.target)) return;
            const point = imagePoint(event);
            if (tool === "Draw") {
                drag = {kind:"draw", point};
                draft = rectangle(point, point);
            } else {
                const active = regions[selected];
                const corner = active && corners.find((name) => {
                    const [x,y] = handlePosition(active,name);
                    return Math.hypot(x-point.x,y-point.y) * scale <= 9;
                });
                const index = corner ? selected : regions.findLastIndex((region) =>
                    point.x >= region.x0 && point.x <= region.x1 && point.y >= region.y0 && point.y <= region.y1);
                const before = snapshot();
                selected = index;
                refresh();
                if (index < 0) return;
                drag = {kind:corner ? "resize" : "move", corner, point, before, original:{...regions[index]}};
            }
        }
        event.preventDefault();
        viewport.focus({preventScroll:true});
        viewport.dataset.dragging = drag.kind;
        viewport.setPointerCapture(event.pointerId);
    });

    viewport.addEventListener("pointermove", (event) => {
        if (!drag) return;
        if (drag.kind === "pan") {
            viewport.scrollLeft = drag.left - (event.clientX - drag.x);
            viewport.scrollTop = drag.top - (event.clientY - drag.y);
            return;
        }
        const point = imagePoint(event);
        if (drag.kind === "draw") draft = rectangle(drag.point, point);
        else if (drag.kind === "move") regions[selected] = moveRegion(drag.original, point.x-drag.point.x, point.y-drag.point.y, width, height);
        else regions[selected] = resizeRegion(drag.original, drag.corner, point, width, height);
        refreshFields();
        drawOverlay();
    });

    function endDrag(event) {
        if (!drag) return;
        const current = drag;
        drag = null;
        delete viewport.dataset.dragging;
        if (viewport.hasPointerCapture(event.pointerId)) viewport.releasePointerCapture(event.pointerId);
        if (current.kind === "pan") return;
        if (current.kind === "draw" && event.type === "pointerup") draft = rectangle(current.point, imagePoint(event));
        let added = false;
        if (current.kind === "draw" && event.type === "pointerup" && draft.x1 > draft.x0 && draft.y1 > draft.y0) {
            remember();
            selected = regions.push({...draft, label:""}) - 1;
            added = true;
        } else if (current.before && event.type === "pointercancel") {
            ({regions, selected} = current.before);
        } else if (current.before && JSON.stringify(current.original) !== JSON.stringify(regions[selected])) remember(current.before);
        draft = null;
        refresh();
        if (added) label.focus({preventScroll:true});
    }
    viewport.addEventListener("pointerup", endDrag);
    viewport.addEventListener("pointercancel", endDrag);

    label.addEventListener("focus", () => { labelSnapshot = snapshot(); });
    label.addEventListener("input", () => {
        if (selected < 0) return;
        regions[selected].label = label.value;
        refreshList();
    });
    label.addEventListener("blur", () => {
        if (labelSnapshot && selected === labelSnapshot.selected && regions[selected]?.label !== labelSnapshot.regions[selected]?.label) remember(labelSnapshot);
        labelSnapshot = null;
    });
    modal.addEventListener("keydown", (event) => {
        if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
            event.preventDefault();
            apply.click();
        }
        if (event.target.matches("input,textarea,button")) return;
        if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
            event.preventDefault();
            undoChange();
        }
        if (event.key === "Delete") { event.preventDefault(); deleteSelected(); }
        const direction = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
        if (direction && selected >= 0 && !drag && tool === "Select") {
            event.preventDefault();
            remember();
            const step = event.shiftKey ? 10 : 1;
            regions[selected] = moveRegion(regions[selected], direction[0]*step, direction[1]*step, width, height);
            refresh();
        }
    });

    apply.disabled = true;
    for (const item of [...toolButtons, zoomIn, zoomOut, fitButton]) item.disabled = true;
    const observer = new ResizeObserver(() => { if (fit) fitImage(); });
    observer.observe(viewport);
    modal.addEventListener("close", () => { observer.disconnect(); modal.remove(); }, {once:true});
    document.body.append(modal);
    modal.showModal();
    setTool("Draw");
    refresh();
    preview.addEventListener("load", () => {
        width = preview.naturalWidth;
        height = preview.naturalHeight;
        overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
        regions = loadPixels(entries, width, height);
        selected = regions.length ? 0 : -1;
        if (regions.length) setTool("Select");
        for (const item of [...toolButtons, zoomIn, zoomOut, fitButton, apply]) item.disabled = false;
        fitImage();
        refresh();
        viewport.focus({preventScroll:true});
    }, {once:true});
    preview.addEventListener("error", () => { status.textContent = "Could not open the selected image."; }, {once:true});
    const {filename, subfolder, type} = location;
    preview.src = api.apiURL(`/view?${new URLSearchParams({filename, subfolder, type, channel:"rgb"})}`);
    return modal;
}

app.registerExtension({
    name: "RPNodes.LoadImageRegions",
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
                node.graph?.beforeChange?.();
                data.value = JSON.stringify(saveRegions(readState(data.value), location.key, regions, width, height));
                node.graph?.afterChange?.();
                node.setDirtyCanvas(true, true);
            });
        }, {serialize:false});
    },
});
