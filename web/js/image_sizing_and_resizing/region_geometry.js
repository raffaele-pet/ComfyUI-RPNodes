export function imageLocation(value) {
    if (typeof value !== "string" || !value) return null;
    const suffix = value.match(/ \[(input|output|temp)\]$/);
    const type = suffix?.[1] ?? "input";
    const path = (suffix ? value.slice(0, -suffix[0].length) : value).replaceAll("\\", "/");
    const segments = path.split("/").filter((part) => part && part !== ".");
    const filename = segments.pop();
    if (!filename) return null;
    const subfolder = segments.join("/");
    return { type, subfolder, filename, key: `${type}/${[...segments, filename].join("/")}` };
}

export function readState(value) {
    try {
        const state = JSON.parse(value);
        if (state?.version === 1 && state.images && typeof state.images === "object" && !Array.isArray(state.images)) return state;
    } catch { /* Older or empty widgets start with no selections. */ }
    return { version: 1, images: {} };
}

export function loadPixels(entries, width, height) {
    if (!Array.isArray(entries)) return [];
    const extents = [width, height, width, height];
    return entries.flatMap((entry) => {
        const {box, annotations, label} = entry ?? {};
        if (!Array.isArray(box) || box.length !== 4 || !box.every((v) => Number.isFinite(v) && v >= 0 && v <= 1)) return [];
        const [x0, y0, x1, y1] = box.map((v, i) => Math.round(v * extents[i]));
        if (x1 <= x0 || y1 <= y0) return [];
        const notes = annotations ?? (typeof label === "string" && label.trim() ? [{x: 0.5, y: 0.5, text: label}] : []);
        return [{x0, y0, x1, y1, annotations: Array.isArray(notes) ? notes.filter((note) =>
            note && typeof note.text === "string" && note.text.trim() &&
            [note.x, note.y].every((v) => Number.isFinite(v) && v >= 0 && v <= 1)) : []}];
    });
}

export function saveRegions(state, key, regions, width, height) {
    const images = {...state.images};
    if (!regions.length) delete images[key];
    else {
        images[key] = regions.map(({x0, y0, x1, y1, annotations}) => ({
            box: [x0 / width, y0 / height, x1 / width, y1 / height],
            annotations,
        }));
    }
    return {version: 1, images};
}

export function rectangle(a, b) {
    return {x0: Math.min(a.x, b.x), y0: Math.min(a.y, b.y), x1: Math.max(a.x, b.x), y1: Math.max(a.y, b.y)};
}

export function clamp(value, min, max) {
    return Math.max(min, Math.min(value, max));
}

export function annotationAt(box, point) {
    return {
        x: clamp((point.x - box.x0) / (box.x1 - box.x0), 0, 1),
        y: clamp((point.y - box.y0) / (box.y1 - box.y0), 0, 1),
    };
}

export function moveRegion(region, dx, dy, width, height) {
    dx = clamp(dx, -region.x0, width - region.x1);
    dy = clamp(dy, -region.y0, height - region.y1);
    return {...region, x0: region.x0 + dx, x1: region.x1 + dx, y0: region.y0 + dy, y1: region.y1 + dy};
}

export function resizeRegion(region, corner, point, width, height) {
    const next = {...region};
    if (corner.includes("w")) next.x0 = clamp(point.x, 0, region.x1 - 1);
    else next.x1 = clamp(point.x, region.x0 + 1, width);
    if (corner.includes("n")) next.y0 = clamp(point.y, 0, region.y1 - 1);
    else next.y1 = clamp(point.y, region.y0 + 1, height);
    return next;
}

const portNames = {
    RPLoadImageRegions: {outputs: {manual_regions: "manual_boxes"}},
    RPMaskedRegionCrop: {inputs: {manual_regions: "manual_boxes"}, outputs: {selection_bounds: "selection_boxes", region_context: "box_context"}},
    RPMaskedRegionPaste: {inputs: {region_context: "box_context"}},
    RPRegionBoxes: {inputs: {selection_bounds: "selection_boxes"}, outputs: {layout: "boxes"}},
    RPRegionPrompts: {inputs: {layouts: "boxes"}},
};

export function migrateBoxPorts(workflow) {
    for (const node of workflow.nodes ?? []) {
        const sides = portNames[node.type];
        if (!sides) continue;
        for (const [side, names] of Object.entries(sides)) {
            for (const port of node[side] ?? []) {
                if (!Object.hasOwn(names, port.name)) continue;
                const name = names[port.name];
                if (port.localized_name === port.name) port.localized_name = name;
                if (port.label === port.name) port.label = name;
                port.name = name;
            }
        }
    }
    for (const graph of workflow.definitions?.subgraphs ?? []) migrateBoxPorts(graph);
}
