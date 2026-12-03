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
    return entries.flatMap((entry) => {
        const {box, points, annotations, label} = entry ?? {};
        const normalized = (v) => Number.isFinite(v) && v >= 0 && v <= 1;
        let corners = points;
        if (corners == null) {
            if (!Array.isArray(box) || box.length !== 4 || !box.every(normalized) || box[2] <= box[0] || box[3] <= box[1]) return [];
            corners = rectangle({x: box[0], y: box[1]}, {x: box[2], y: box[3]}).map(({x,y}) => [x,y]);
        }
        if (!Array.isArray(corners) || corners.length !== 4 ||
            !corners.every((p) => Array.isArray(p) && p.length === 2 && p.every(normalized))) return [];
        const pixels = corners.map(([x, y]) => ({x: +(x * width).toFixed(9), y: +(y * height).toFixed(9)}));
        if (!validQuad(pixels)) return [];
        const former = Array.isArray(annotations) ? [...new Set(annotations.map((item) => item?.text)
            .filter((text) => typeof text === "string" && text.trim()))] : [];
        return [{points: pixels, label: typeof label === "string" ? label : former.length === 1 ? former[0] : ""}];
    });
}

export function saveRegions(state, key, regions, width, height) {
    const images = {...state.images};
    if (!regions.length) delete images[key];
    else {
        images[key] = regions.map(({points, label}) => ({points: points.map(({x,y}) => [x / width, y / height]), label}));
    }
    return {version: 1, images};
}

export function rectangle(a, b) {
    const x0 = Math.min(a.x, b.x), y0 = Math.min(a.y, b.y);
    const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
    return [{x: x0, y: y0}, {x: x1, y: y0}, {x: x1, y: y1}, {x: x0, y: y1}];
}

export function bounds(points) {
    const x = points.map((point) => point.x), y = points.map((point) => point.y);
    return {x0: Math.min(...x), y0: Math.min(...y), x1: Math.max(...x), y1: Math.max(...y)};
}

export function validQuad(points) {
    const turns = points.map((a, i) => {
        const b = points[(i + 1) % 4], c = points[(i + 2) % 4];
        return (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    });
    return turns.every((turn) => Math.abs(turn) > 1e-9) && turns.filter((turn) => turn > 0).length !== 2;
}

export function containsPoint(points, {x, y}) {
    let inside = false;
    for (let i = 0; i < points.length; i++) {
        const a = points[i], b = points[(i + 1) % points.length];
        if ((a.y > y) !== (b.y > y) && x < a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y)) inside = !inside;
    }
    return inside;
}

export function clamp(value, min, max) {
    return Math.max(min, Math.min(value, max));
}

export function moveRegion(region, dx, dy, width, height) {
    const {x0, y0, x1, y1} = bounds(region.points);
    dx = clamp(dx, -x0, width - x1);
    dy = clamp(dy, -y0, height - y1);
    return {...region, points: region.points.map(({x, y}) => ({x: x + dx, y: y + dy}))};
}

export function moveCorner(region, corner, point) {
    const points = region.points.map((vertex, index) => index === corner ? point : vertex);
    return validQuad(points) ? {...region, points} : null;
}

const portNames = {
    RPRegionDetails: {
        inputs: {max_boxes: "max_regions", selection_boxes: "selection_bounds"},
        outputs: {layout: "region_layout", boxes: "region_layout"},
    },
    RPRegionPrompts: {inputs: {layouts: "region_layout", boxes: "region_layout"}},
};

export function migrateRegionNodes(workflow) {
    for (const node of workflow.nodes ?? []) {
        const values = node.widgets_values_named;
        if (node.type === "RPDetailRegionLoader") {
            if (node.widgets_values?.[1] === "Boxes") node.widgets_values[1] = "Regions";
            if (values?.region_tool === "Boxes") values.region_tool = "Regions";
        }
        if (node.type === "RPRegionBoxes") {
            node.type = "RPRegionDetails";
            if (node.properties?.["Node name for S&R"] === "RPRegionBoxes") {
                node.properties["Node name for S&R"] = node.type;
            }
            if (node.title === "RP Region Boxes") node.title = "RP Region Details";
        }
        const sides = portNames[node.type];
        if (!sides) continue;
        for (const [side, names] of Object.entries(sides)) {
            for (const port of node[side] ?? []) {
                if (!Object.hasOwn(names, port.name)) continue;
                const name = names[port.name];
                if (port.localized_name === port.name) port.localized_name = name;
                if (port.label === port.name) port.label = name;
                if (port.widget?.name === port.name) port.widget.name = name;
                port.name = name;
            }
        }
        if (node.type === "RPRegionDetails" && values && Object.hasOwn(values, "max_boxes")) {
            values.max_regions ??= values.max_boxes;
            delete values.max_boxes;
        }
    }
    for (const graph of workflow.definitions?.subgraphs ?? []) migrateRegionNodes(graph);
}
