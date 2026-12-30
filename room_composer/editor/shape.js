/**
 * Chooses how a texture wraps a part, from its shape and without UVs. Nothing here needs a browser or three.js.
 *
 * A part is split into its separate pieces, as the four legs of a mesh. A round piece takes the texture around its
 * axis. The others take it from the three sides, turned with the piece when it leans or stands askew.
 */

/** Two vertices closer than this, in meters, are the same point. */
const WELD = 1e-5;
/** Triangles looked at to understand a piece. A dense scan has many more, and they would say the same. */
const SAMPLE = 20000;
/** Areas of a part: facing the three axes, then around each of them. */
export const FACES = 6;

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const length = Math.hypot(...a); return a.map((value) => value / length); };
const largest = (values) => values.reduce((best, value, index) => Math.abs(value) > Math.abs(values[best]) ? index : best, 0);
const axisOf = (index) => [0, 1, 2].map((other) => other === index ? 1 : 0);

/** Rotation that brings one direction onto another by the shortest way, as [x, y, z, w]. */
function between(from, to) {
    const [x, y, z] = cross(from, to), w = 1 + dot(from, to), length = Math.hypot(x, y, z, w);
    return [x, y, z, w].map((value) => value / length);
}

const multiply = ([ax, ay, az, aw], [bx, by, bz, bw]) => [
    aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz,
];

export function turn([x, y, z, w], point) {
    const once = cross([x, y, z], point).map((value) => value * 2), twice = cross([x, y, z], once);
    return point.map((value, index) => value + w * once[index] + twice[index]);
}

/** The number of the piece of every triangle, and how many there are. Pieces that touch at a vertex are one. */
function splitPieces(positions, count) {
    const corners = count * 3, size = 2 ** Math.ceil(Math.log2(corners * 2 + 2)), table = new Int32Array(size).fill(-1);
    const cells = new Int32Array(corners * 3), parent = new Int32Array(corners);
    const root = (index) => {
        while (parent[index] !== index) index = parent[index] = parent[parent[index]];
        return index;
    };
    for (let corner = 0, at = 0; corner < corners; corner++, at += 3) {
        const x = cells[at] = Math.round(positions[at] / WELD), y = cells[at + 1] = Math.round(positions[at + 1] / WELD), z = cells[at + 2] = Math.round(positions[at + 2] / WELD);
        let slot = (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) >>> 0 & size - 1;
        while (table[slot] >= 0) {
            const other = table[slot] * 3;
            if (cells[other] === x && cells[other + 1] === y && cells[other + 2] === z) break;
            slot = slot + 1 & size - 1;
        }
        if (table[slot] < 0) table[slot] = corner;
        parent[corner] = table[slot];
    }
    for (let corner = 0; corner < corners; corner += 3) {
        const first = root(corner);
        parent[root(corner + 1)] = first;
        parent[root(corner + 2)] = first;
    }
    const names = new Map(), pieces = new Int32Array(count);
    for (let triangle = 0; triangle < count; triangle++) {
        const name = root(triangle * 3);
        if (!names.has(name)) names.set(name, names.size);
        pieces[triangle] = names.get(name);
    }
    return {pieces, total: names.size};
}

/** How well a piece looks along its three axes: 1 when every side faces one of them. */
function squareness(faces, base) {
    let sum = 0, total = 0;
    for (const {normal, area} of faces) {
        sum += area * Math.max(...turn(base, normal).map(Math.abs)) ** 8;
        total += area;
    }
    return sum / total;
}

/** The rotation nearest to none that brings the sides of a piece to face the axes. */
function squareUp(faces) {
    const strength = [0, 1, 2].map((axis) => faces.reduce((sum, {normal, area}) => sum + area * normal[axis] ** 4, 0));
    const main = largest(strength);
    let facing = axisOf(main);
    for (let step = 0; step < 16; step++) {
        const next = [0, 0, 0];
        for (const {normal, area} of faces) {
            const weight = area * dot(normal, facing) ** 3;
            for (let axis = 0; axis < 3; axis++) next[axis] += weight * normal[axis];
        }
        if (!(Math.hypot(...next) > 0)) break;
        facing = unit(next);
    }
    const lean = between(facing, axisOf(main));
    // Then around that direction: four sides at right angles add up when every angle is multiplied by four.
    let across = 0, up = 0, total = 0;
    for (const {normal, area} of faces) {
        const side = turn(lean, normal), a = side[(main + 1) % 3], b = side[(main + 2) % 3], weight = area * (a * a + b * b) ** 2, angle = Math.atan2(b, a) * 4;
        across += weight * Math.cos(angle);
        up += weight * Math.sin(angle);
        total += weight;
    }
    if (Math.hypot(across, up) < total * .3) return lean;
    const half = -Math.atan2(up, across) / 8;
    return multiply([...axisOf(main).map((value) => value * Math.sin(half)), Math.cos(half)], lean);
}

/**
 * Tells if a piece goes round an axis, whole or for a good arc: there, the lines that leave its surface at a right
 * angle all meet the axis. Returns center, radius and how much it is out of round.
 */
function roundAbout(faces, axis) {
    const b = unit(cross(axis, Math.abs(axis[1]) < .9 ? [0, 1, 0] : [1, 0, 0])), c = cross(axis, b), sides = [];
    let xx = 0, xy = 0, yy = 0, x = 0, y = 0, total = 0;
    for (const {normal, center, area} of faces) {
        if (Math.abs(dot(normal, axis)) > .9) continue;
        const [s, t] = unit([-dot(normal, c), dot(normal, b), 0]), p = [dot(center, b), dot(center, c)], reach = s * p[0] + t * p[1];
        sides.push({s, t, p, area});
        xx += area * s * s; xy += area * s * t; yy += area * t * t;
        x += area * s * reach; y += area * t * reach;
        total += area;
    }
    const det = xx * yy - xy * xy;
    // The sides of a slab all face the same way, and a slight curve does not go round anything.
    if (!total || det * 4 < total * total * .75) return null;
    const middle = [(x * yy - y * xy) / det, (y * xx - x * xy) / det];
    let missed = 0, radius = 0, square = 0;
    for (const {s, t, p, area} of sides) {
        const away = [p[0] - middle[0], p[1] - middle[1]], distance = Math.hypot(...away);
        missed += area * Math.abs(s * away[0] + t * away[1]);
        radius += area * distance;
        square += area * distance * distance;
    }
    const error = missed / radius;
    radius /= total;
    const spread = Math.sqrt(Math.max(0, square / total - radius * radius)) / radius;
    if (!(error <= .15) || spread > .35) return null;
    return {error, radius, center: [0, 1, 2].map((index) => b[index] * middle[0] + c[index] * middle[1])};
}

/** The way a texture wraps one piece, or null when the three axes of the object already suit it. */
function fitPiece(faces) {
    const level = [0, 0, 0, 1], base = squareUp(faces), back = [-base[0], -base[1], -base[2], base[3]];
    let best = null;
    // A ball is round about any axis: the vertical one comes first, then the ones of the object.
    [1, 0, 2].flatMap((index) => [[axisOf(index), index === 1 ? 0 : .01], [turn(back, axisOf(index)), .03]]).forEach(([axis, extra]) => {
        const round = roundAbout(faces, axis);
        if (round && round.error + extra < (best?.score ?? Infinity)) best = {...round, direction: axis, score: round.error + extra};
    });
    if (best) {
        const axis = largest(best.direction), forward = best.direction[axis] < 0 ? best.direction.map((value) => -value) : best.direction;
        return {base: between(forward, axisOf(axis)), center: best.center, radius: best.radius, axis};
    }
    const score = squareness(faces, base);
    return score > .75 && score > squareness(faces, level) + .03 ? {base, center: [0, 0, 0], radius: 0, axis: 0} : null;
}

/**
 * Reads a part from its triangles, nine numbers for each, in meters. `fits` has one entry for each piece and `pieces`
 * says which one every triangle belongs to; `areas` are in square meters, see `FACES`.
 */
export function readShape(positions) {
    const count = Math.floor(positions.length / 9), {pieces, total} = splitPieces(positions, count);
    const sizes = new Int32Array(total), normals = new Float32Array(count * 3), surfaces = new Float32Array(count);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    const corner = (triangle, index) => [0, 1, 2].map((axis) => positions[triangle * 9 + index * 3 + axis]);
    for (let index = 0; index < count * 9; index++) {
        min[index % 3] = Math.min(min[index % 3], positions[index]);
        max[index % 3] = Math.max(max[index % 3], positions[index]);
    }
    for (let triangle = 0; triangle < count; triangle++) {
        sizes[pieces[triangle]]++;
        const at = triangle * 9, ax = positions[at + 3] - positions[at], ay = positions[at + 4] - positions[at + 1], az = positions[at + 5] - positions[at + 2];
        const bx = positions[at + 6] - positions[at], by = positions[at + 7] - positions[at + 1], bz = positions[at + 8] - positions[at + 2];
        const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, length = Math.hypot(x, y, z);
        surfaces[triangle] = length / 2;
        if (length) normals.set([x / length, y / length, z / length], triangle * 3);
    }
    const samples = Array.from({length: total}, () => []), seen = new Int32Array(total);
    for (let triangle = 0; triangle < count; triangle++) {
        const piece = pieces[triangle];
        if (seen[piece]++ % Math.ceil(sizes[piece] / SAMPLE) || !surfaces[triangle]) continue;
        const [a, b, c] = [0, 1, 2].map((index) => corner(triangle, index));
        samples[piece].push({
            normal: [normals[triangle * 3], normals[triangle * 3 + 1], normals[triangle * 3 + 2]], area: surfaces[triangle],
            center: a.map((value, axis) => (value + b[axis] + c[axis]) / 3),
        });
    }
    const fits = samples.map((faces) => faces.length ? fitPiece(faces) : null), areas = new Array(FACES).fill(0);
    for (let triangle = 0; triangle < count; triangle++) {
        const fit = fits[pieces[triangle]], normal = [normals[triangle * 3], normals[triangle * 3 + 1], normals[triangle * 3 + 2]];
        const side = fit ? turn(fit.base, normal) : normal;
        areas[fit?.radius ? Math.abs(side[fit.axis]) > Math.SQRT1_2 ? fit.axis : 3 + fit.axis : largest(side)] += surfaces[triangle];
    }
    return {pieces, fits, areas, min, max};
}
