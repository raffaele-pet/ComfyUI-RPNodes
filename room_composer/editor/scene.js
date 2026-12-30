/** The scene saved in the node, without anything that needs a browser or three.js. */

export const VERSION = 1;
export const MAX_MATERIALS = 20;
const FOUR_MEGAPIXELS = 2048 * 2048;

/** A color is a material without a picture. Its id comes from the color, as the one of a picture from its content. */
export const colorMaterial = (color) => ({id: `custom-${color.slice(1)}`, label: color.toUpperCase(), category: "Custom", source: `color:${color}`, tile: 1, extent: 1});
export const colorOf = ({source}) => source.startsWith("color:") ? source.slice(6) : null;

/**
 * An object wears `looks`: each is one use of a material, with its own settings, and `parts` tells which part has which.
 * `rotation` turns every side of the texture, `turn` adds an angle to the sides that face one axis. `shift` is in meters.
 * `pivot` is the point the texture is centered on, in the object at scale 1. `order` tells which look came first.
 */
export const SETTINGS = {rotation: 0, turn: [0, 0, 0], shift: [0, 0, 0], blend: .5};

/** Angle of the texture on the sides that face X, Y and Z, then around the round pieces with those axes, see shape.js. */
export function turnedFaces({rotation, turn: [x, y, z]}) {
    return [x, y, z, y + z, z + x, x + y].map((angle) => rotation + angle);
}

export const emptyScene = () => ({version: VERSION, objects: [], materials: {}, rooms: {}});

export function readScene(text) {
    try {
        const scene = JSON.parse(text);
        if (scene?.version === VERSION && Array.isArray(scene.objects) && scene.rooms && typeof scene.rooms === "object") {
            return {...emptyScene(), ...scene, objects: readLooks(scene.objects)};
        }
    } catch { /* A new node has no scene yet. */ }
    return emptyScene();
}

/** Older scenes have a single look for each material of an object, with its name. Without a pivot it stays where it was. */
function readLooks(objects) {
    let order = 0;
    return objects.map((object) => ({...object, looks: Object.fromEntries(Object.entries(object.looks ?? {})
        .map(([id, look]) => [id, {...SETTINGS, material: id, pivot: null, order: order++, ...look}]))}));
}

/** The objects are drawn at 4 MP or more: at the size of the outputs, see `output_size` in composition.py, or larger. They are never enlarged. */
export function drawingSize({width, height}) {
    const scale = Math.max(1, Math.sqrt(FOUR_MEGAPIXELS / (width * height)));
    return {width: Math.floor(width * scale + .5), height: Math.floor(height * scale + .5)};
}

/** Objects without a saved place in this room line up next to the visible origin of the floor. */
export function placeObjects(objects, layout, floor) {
    let placed = 0;
    return objects.map((object) => {
        const saved = layout?.[object.id];
        if (saved) return {...object, position: saved.position, rotation: saved.rotation, visible: saved.visible !== false};
        const slot = placed++;
        return {...object, position: [Math.ceil(slot / 2) * (slot % 2 ? 1.1 : -1.1), floor, 0], rotation: [0, 0, 0], visible: true};
    });
}

/** Position, rotation and visibility belong to one room; shape, size and materials follow the object in every room. */
export function saveScene(scene, key, {objects, materials, room, measures, result}) {
    const used = new Set(objects.flatMap((object) => Object.values(object.looks).map((look) => look.material)));
    return {
        ...scene, version: VERSION,
        objects: objects.map(({position, rotation, visible, ...object}) => object),
        materials: Object.fromEntries(Object.values(materials).filter((material) => used.has(material.id)).map((material) => [material.id, material])),
        rooms: {...scene.rooms, [key]: {
            room, measures,
            layout: Object.fromEntries(objects.map(({id, position, rotation, visible}) => [id, {position, rotation, visible}])),
            ...(result ? {result} : {}),
        }},
    };
}

/** Two surfaces this close are the same: the same cushion twice is never identical to the last digit. */
const SAME_SURFACE = .99;
const sum = (values) => values.reduce((total, value) => total + value, 0);

/**
 * One output for each material, however many looks use it. It shows the look that covers the most surface, turned as on
 * its widest side; with the same surface, the one applied first. Every surface has the `places` it covers, as "object:part".
 */
export function collectMaterials(surfaces) {
    const materials = new Map();
    for (const {material, look, areas, span, places} of surfaces) {
        if (!materials.has(material.source)) materials.set(material.source, {material, places: [], looks: []});
        const {looks, ...entry} = materials.get(material.source), key = JSON.stringify([look.tile, turnedFaces(look)]), same = looks.find((item) => item.key === key);
        entry.places.push(...places);
        if (same) {
            same.areas = same.areas.map((area, index) => area + areas[index]);
            same.span = Math.max(same.span, span);
            same.order = Math.min(same.order, look.order);
        } else looks.push({key, look, areas, span, order: look.order});
    }
    return [...materials.values()].map(({material: {label, source, extent}, places, looks}) => {
        const most = Math.max(...looks.map(({areas}) => sum(areas)));
        const {look, areas, span} = looks.sort((a, b) => a.order - b.order).find((item) => sum(item.areas) >= most * SAME_SURFACE);
        const angle = turnedFaces(look)[areas.indexOf(Math.max(...areas))];
        return {label, source, tile: look.tile, extent, rotation: (angle % 360 + 360) % 360, span, places, output: label};
    });
}

/**
 * Keeps every material on the output it already had, so the links of the workflow stay on the right texture.
 * A material that takes the place of another also takes its output. Returns the new list and, for each output
 * of the old one, whether it goes away.
 */
export function arrangeOutputs(previous, next) {
    const kept = previous.map(() => null), waiting = [...next];
    const objects = (item) => (item.places ?? []).map((place) => place.split(":")[0]);
    const share = (a, b) => a.some((value) => b.includes(value));
    const rules = [
        (old, item) => old.source === item.source && share(objects(old), objects(item)),
        (old, item) => old.source === item.source,
        (old, item) => share(old.places ?? [], item.places),
    ];
    for (const rule of rules) {
        previous.forEach((old, index) => {
            const match = kept[index] ? -1 : waiting.findIndex((item) => rule(old, item));
            if (match >= 0) kept[index] = waiting.splice(match, 1)[0];
        });
    }
    return {materials: [...kept.filter(Boolean), ...waiting], removed: kept.map((item) => !item)};
}
