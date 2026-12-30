/** Geometry of the material nodes and of their cables, without anything that needs a browser. */

/** Size of a material node, and its distances from the next one, from the object and from the borders. */
export const NODE = {width: 144, height: 44, gap: 8, away: 56, border: 10};
/** With more parts than this, one cable stands for all of them. */
const MAX_CABLES = 4;

/** Cable from a node to the point where it ends. It leaves and arrives sideways, like the links of ComfyUI. */
export function cablePath(from, to) {
    const reach = Math.max(28, Math.hypot(to.x - from.x, to.y - from.y) * .38) * (to.x < from.x ? -1 : 1);
    const number = (value) => Number(value.toFixed(1));
    return `M${number(from.x)} ${number(from.y)}C${number(from.x + reach)} ${number(from.y)} ${number(to.x - reach)} ${number(to.y)} ${number(to.x)} ${number(to.y)}`;
}

/**
 * Column of `count` nodes on one side of the object, `side` 1 on the right and -1 on the left. Where the window is
 * wider than the photo they stand outside of it. `previous` is the side of the last drawing: it only changes when
 * there is no more room, so the nodes do not jump while the object moves.
 */
export function layoutNodes(count, bounds, photo, view, previous = 0) {
    const {width, height, gap, away, border} = NODE;
    const rows = Math.max(1, Math.floor((view.height - border * 2 + gap) / (height + gap)));
    const span = Math.ceil(count / rows) * (width + gap) - gap;
    // An object that goes beyond the photo ends, to the eye, at its border.
    const edge = {right: Math.min(bounds.right, photo.right), left: Math.max(bounds.left, photo.left)};
    const outer = {right: Math.max(edge.right + gap, photo.right + border), left: Math.min(edge.left - gap, photo.left - border) - span};
    const right = outer.right + span + border <= view.width ? outer.right : edge.right + away;
    const left = outer.left >= border ? outer.left : edge.left - away - span;
    const fits = {1: right + span + border <= view.width, [-1]: left >= border};
    const nearer = right - edge.right <= edge.left - left - span ? 1 : -1;
    const side = fits[previous] ? previous : fits[nearer] ? nearer : fits[-nearer] ? -nearer : 1;
    const start = Math.min(view.width - border - span, Math.max(border, side > 0 ? right : left));
    const total = Math.min(count, rows) * (height + gap) - gap;
    const top = Math.min(view.height - border - total, Math.max(border, (bounds.top + bounds.bottom) / 2 - total / 2));
    const columns = Math.ceil(count / rows);
    return {side, spots: Array.from({length: count}, (_item, index) => {
        // The first column is the one next to the object.
        const column = Math.floor(index / rows);
        return {x: start + (side > 0 ? column : columns - 1 - column) * (width + gap), y: top + index % rows * (height + gap)};
    })};
}

/**
 * Cables of one material: one for each visible part, or a single one to the widest part when they are many. The part
 * with the id `chosen` has its own in any case.
 */
export function cableEnds(parts, chosen = null) {
    const single = ({id, point}) => ({partIds: [id], point}), own = parts.find((part) => part.id === chosen);
    if (parts.length <= MAX_CABLES) return parts.filter((part) => part.point).map(single);
    if (own) return [...(own.point ? [single(own)] : []), ...cableEnds(parts.filter((part) => part !== own))];
    const visible = parts.filter((part) => part.point);
    if (!visible.length) return [];
    const {id, point} = visible.reduce((best, part) => part.point.depth > best.point.depth ? part : best);
    return [{partIds: [id, ...parts.map((part) => part.id).filter((other) => other !== id)], point}];
}

/**
 * For every label, the pixel deepest inside its area and its distance from the border. `labels` holds 0 where
 * there is nothing. Two passes measure the distance from the nearest different pixel (chamfer distance).
 */
export function innermostPixels(labels, width, height) {
    const depth = new Uint16Array(width * height), best = new Map();
    const at = (x, y, label) => x < 0 || y < 0 || x >= width || y >= height || labels[y * width + x] !== label ? 0 : depth[y * width + x];
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const label = labels[y * width + x];
            if (label) depth[y * width + x] = 1 + Math.min(at(x - 1, y, label), at(x, y - 1, label), at(x - 1, y - 1, label), at(x + 1, y - 1, label));
        }
    }
    for (let y = height - 1; y >= 0; y--) {
        for (let x = width - 1; x >= 0; x--) {
            const index = y * width + x, label = labels[index];
            if (!label) continue;
            depth[index] = Math.min(depth[index], 1 + Math.min(at(x + 1, y, label), at(x, y + 1, label), at(x + 1, y + 1, label), at(x - 1, y + 1, label)));
            if (depth[index] > (best.get(label)?.depth ?? 0)) best.set(label, {x, y, depth: depth[index]});
        }
    }
    return best;
}
