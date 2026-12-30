/** The scene saved in the node, without anything that needs a browser or three.js. */

export const VERSION = 1;
export const MAX_MATERIALS = 20;
const FOUR_MEGAPIXELS = 2048 * 2048;

/** A color is a material without a picture. Its id comes from the color, as the one of a picture from its content. */
export const colorMaterial = (color) => ({id: `custom-${color.slice(1)}`, label: color.toUpperCase(), category: "Custom", source: `color:${color}`, tile: 1, extent: 1});
export const colorOf = ({source}) => source.startsWith("color:") ? source.slice(6) : null;

export const emptyScene = () => ({version: VERSION, objects: [], materials: {}, rooms: {}});

export function readScene(text) {
    try {
        const scene = JSON.parse(text);
        if (scene?.version === VERSION && Array.isArray(scene.objects) && scene.rooms && typeof scene.rooms === "object") {
            return {...emptyScene(), ...scene};
        }
    } catch { /* A new node has no scene yet. */ }
    return emptyScene();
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
    const used = new Set(objects.flatMap((object) => Object.values(object.parts)));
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

const sameLook = (a, b) => a.source === b.source && a.tile === b.tile && a.rotation === b.rotation;

/**
 * One output for each different material. The same material with another scale or rotation is another
 * texture, so another output; the same look on two objects is one output, shown at the larger span.
 * Every surface has the `places` it covers, as "object:part".
 */
export function collectMaterials(surfaces) {
    const list = [];
    for (const surface of surfaces) {
        const found = list.find((item) => sameLook(item, surface));
        if (found) {
            found.places.push(...surface.places);
            found.span = Math.max(found.span, surface.span);
        } else list.push({...surface, places: [...surface.places]});
    }
    return list;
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

/** Names the outputs after the materials. Two textures from the same material are told apart by scale and rotation. */
export function nameOutputs(materials, definitions) {
    return materials.map((item) => {
        if (materials.filter((other) => other.source === item.source).length < 2) return {...item, output: item.label};
        const width = definitions.find((definition) => definition.source === item.source)?.tile ?? item.tile;
        return {...item, output: `${item.label} ${Math.round(item.tile / width * 100)}% ${Math.round(item.rotation)}°`};
    });
}
