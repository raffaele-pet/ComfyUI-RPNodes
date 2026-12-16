// The patch records paint (white), erase (black) and untouched pixels (transparent).
// Keep it separate from the SAM seed so Fill holes and Expand never undo a correction.
export function applyPatch(context, patch) {
    if (!patch) return;
    const { width, height } = context.canvas;
    const pixels = context.getImageData(0, 0, width, height);
    const layer = document.createElement("canvas");
    layer.width = width;
    layer.height = height;
    const ctx = layer.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(patch, 0, 0, width, height);
    const changes = ctx.getImageData(0, 0, width, height).data;
    for (let i = 0; i < changes.length; i += 4) {
        if (changes[i + 3] < 128) continue;
        pixels.data[i + 3] = changes[i] >= 128 ? 255 : 0;
    }
    context.putImageData(pixels, 0, 0);
}

export const brushStyle = `
    .rp-selective-editor .rp-brush-tools { position:absolute; left:50%; top:10px; transform:translateX(-50%);
        max-width:calc(100% - 16px); padding:4px; display:flex; align-items:center; gap:4px;
        border:1px solid var(--border-color,#545761); border-radius:10px; background:var(--background,#202125);
        box-shadow:0 2px 8px #0004; }
    .rp-selective-editor .rp-brush-tools [aria-pressed=true] { background:var(--primary,#008dec); }
    .rp-selective-editor .rp-brush-tools input { width:clamp(50px,7vw,100px); }
    .rp-selective-editor .rp-brush-tools output { font-size:12px; min-width:42px; }
    .rp-selective-editor .rp-stage.rp-playing .rp-brush-tools,
    .rp-selective-editor .rp-brush-tools [hidden] { display:none; }
    .rp-selective-editor .rp-brush-cursor { position:absolute; pointer-events:none; transform:translate(-50%,-50%);
        border-radius:50%; border:1px solid white; box-shadow:0 0 0 1px #111; }
`;

export function createBrushTools(stage, canvas, button, onMode, commit) {
    const tools = document.createElement("div");
    tools.className = "rp-brush-tools";
    tools.setAttribute("role", "toolbar");
    tools.setAttribute("aria-label", "Edit selection");
    const cursor = document.createElement("div");
    cursor.className = "rp-brush-cursor";
    cursor.hidden = true;
    const size = document.createElement("input");
    Object.assign(size, { type: "range", min: 1, max: 160, value: 30 });
    size.setAttribute("aria-label", "Brush size");
    const value = document.createElement("output");
    size.oninput = () => { value.value = `${size.value} px`; };
    size.oninput();
    let mode;
    let target;
    let stroke;
    const history = [];
    const future = [];

    function tool(name, icon, action) {
        const control = button("", action, { className: "rp-icon-button", icon: "pi pi-" + icon });
        control.setAttribute("aria-label", name);
        control.title = name;
        return control;
    }
    const add = tool("Add to selection", "pencil", () => select("add"));
    const erase = tool("Erase from selection", "eraser", () => select("erase"));
    const undo = tool("Undo stroke", "arrow-left", () => restore(history, future, "before"));
    const redo = tool("Redo stroke", "arrow-right", () => restore(future, history, "after"));
    tools.append(add, erase, size, value, undo, redo);
    stage.append(cursor, tools);

    function restore(from, to, key) {
        if (!from.length || !target) return;
        const entry = from.pop();
        to.push(entry);
        target = null;
        commit(entry[key]);
        refresh();
    }
    function refresh() {
        add.setAttribute("aria-pressed", String(mode === "add"));
        erase.setAttribute("aria-pressed", String(mode === "erase"));
        size.hidden = value.hidden = !mode;
        undo.disabled = !target || !history.length;
        redo.disabled = !target || !future.length;
        canvas.style.touchAction = mode ? "none" : "";
        canvas.style.cursor = !mode ? "" : target ? "none" : "wait";
        if (!mode || !target) cursor.hidden = true;
    }
    function select(next) {
        mode = next === mode ? null : next;
        target = null;
        refresh();
        onMode(mode);
    }
    function position(event) {
        const rect = canvas.getBoundingClientRect();
        const scale = Math.min(rect.width / canvas.width, rect.height / canvas.height);
        const x = (event.clientX - rect.left - rect.width / 2) / scale + canvas.width / 2;
        const y = (event.clientY - rect.top - rect.height / 2) / scale + canvas.height / 2;
        const inside = x >= 0 && x < canvas.width && y >= 0 && y < canvas.height;
        cursor.hidden = !inside;
        const diameter = size.valueAsNumber * scale;
        Object.assign(cursor.style, { width: diameter + "px", height: diameter + "px",
            left: (event.clientX - rect.left) + "px", top: (event.clientY - rect.top) + "px" });
        return { x, y, inside };
    }
    function segment(point) {
        const { patch, previous, color, photo } = stroke;
        const path = new Path2D();
        path.moveTo(previous.x, previous.y);
        path.lineTo(point.x, point.y);
        for (const ctx of [patch, canvas.getContext("2d")]) {
            ctx.save();
            ctx.lineCap = "round";
            ctx.lineWidth = size.valueAsNumber;
            ctx.strokeStyle = ctx === patch ? (mode === "add" ? "white" : "black")
                : mode === "add" ? color : ctx.createPattern(photo, "no-repeat");
            ctx.stroke(path);
            ctx.restore();
        }
        stroke.previous = point;
    }
    canvas.onpointerdown = (event) => {
        if (event.button !== 0 || !target || !mode || stroke) return;
        const previous = position(event);
        if (!previous.inside) return;
        event.preventDefault();
        canvas.setPointerCapture(event.pointerId);
        const layer = document.createElement("canvas");
        layer.width = canvas.width;
        layer.height = canvas.height;
        const patch = layer.getContext("2d");
        if (target.patch) patch.drawImage(target.patch, 0, 0, canvas.width, canvas.height);
        stroke = { ...target, previous, patch };
        segment(previous);
    };
    canvas.onpointermove = (event) => {
        if (!mode || !target) return;
        const point = position(event);
        if (stroke && canvas.hasPointerCapture(event.pointerId)) segment(point);
    };
    canvas.onpointerleave = () => { cursor.hidden = true; };
    canvas.onlostpointercapture = () => {
        if (!stroke) return;
        const { raw, patch, before } = stroke;
        stroke = null;
        applyPatch(raw, patch.canvas);
        const encode = (ctx) => ctx.canvas.toDataURL("image/png").split(",")[1];
        const after = { seed: encode(raw), brush: encode(patch) };
        history.push({ before, after });
        if (history.length > 32) history.shift();
        future.length = 0;
        target = null;
        refresh();
        commit(after);
    };
    refresh();
    return {
        get active() { return !!mode; },
        bind(next) { target = next; refresh(); },
        clear() {
            stroke = target = null;
            history.length = future.length = 0;
            refresh();
        },
        disable() { if (mode) select(null); },
    };
}
