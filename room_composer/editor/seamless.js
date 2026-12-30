/**
 * Makes the photo of a material repeatable.
 *
 * Opposite borders overlap and join along the path where they look most alike. Wide tones blend over the
 * whole overlap, blotches around the cut and details only on the cut, so the seam disappears and the texture
 * stays sharp. The period is chosen where the drawing matches: stripes, checks and herringbone work too.
 */
const OVERLAP = .3;
/** Low: the texture must still look like the photo. */
const FLATTEN = .3;
/** How much more the image can shrink to match a regular pattern. */
const SEARCH = .14;
const smooth = (value) => { const t = Math.min(1, Math.max(0, value)); return t * t * (3 - 2 * t); };
/** How visible the step between opposite borders is, compared with two neighboring rows of pixels (1 = invisible). */
export function seamStrength({ data, width, height }) {
    const difference = (first, second) => Math.abs(data[first] - data[second]) + Math.abs(data[first + 1] - data[second + 1]) + Math.abs(data[first + 2] - data[second + 2]);
    const ratio = (length, lines, at) => {
        let edge = 0, inside = 0, count = 0;
        for (let along = 0; along < length; along++) {
            edge += difference(at(along, lines - 1), at(along, 0));
            for (let line = 1; line < lines; line += Math.max(1, Math.floor(lines / 24))) {
                inside += difference(at(along, line - 1), at(along, line));
                count++;
            }
        }
        return (edge / length + 1) / (inside / count + 1);
    };
    return Math.max(ratio(height, width, (y, x) => (y * width + x) * 4), ratio(width, height, (x, y) => (y * width + x) * 4));
}
function transpose({ data, width, height }) {
    const turned = new Float32Array(data.length);
    for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++)
            for (let c = 0; c < 3; c++) turned[(x * height + y) * 3 + c] = data[(y * width + x) * 3 + c];
    return { data: turned, width: height, height: width };
}
/** Horizontal moving average, twice: enough for a soft blur. */
function blurRows({ data, width, height }, radius) {
    let source = data;
    for (let pass = 0; pass < 2; pass++) {
        const target = new Float32Array(data.length);
        for (let y = 0; y < height; y++)
            for (let c = 0; c < 3; c++) {
                const at = (x) => source[(y * width + Math.min(width - 1, Math.max(0, x))) * 3 + c];
                let sum = 0;
                for (let x = -radius; x <= radius; x++) sum += at(x);
                for (let x = 0; x < width; x++) {
                    target[(y * width + x) * 3 + c] = sum / (2 * radius + 1);
                    sum += at(x + radius + 1) - at(x - radius);
                }
            }
        source = target;
    }
    return { data: source, width, height };
}
const blur = (plane, radius) => transpose(blurRows(transpose(blurRows(plane, radius)), radius));
/**
 * Softens differences of light and contrast between areas: repeated, they would draw a checkerboard.
 * The character of the material stays, because this only works on very wide areas.
 */
function level(image, flatten) {
    const { data, width, height } = image, radius = Math.round(Math.min(width, height) / 9), wide = blur(image, radius);
    const energy = new Float32Array(data.length), mean = [0, 0, 0], count = width * height;
    for (let index = 0; index < data.length; index++) {
        mean[index % 3] += data[index] / count;
        energy[index] = (data[index] - wide.data[index]) ** 2;
    }
    const local = blur({ data: energy, width, height }, radius).data;
    let overall = 0;
    for (let index = 0; index < local.length; index++) overall += local[index] / local.length;
    const result = new Float32Array(data.length);
    for (let index = 0; index < data.length; index += 3) {
        const contrast = Math.sqrt((overall + 1) / ((local[index] + local[index + 1] + local[index + 2]) / 3 + 1));
        const gain = 1 + (Math.min(1.5, Math.max(.65, contrast)) - 1) * flatten;
        for (let c = 0; c < 3; c++) {
            const base = wide.data[index + c];
            result[index + c] = base - (base - mean[c]) * flatten + (data[index + c] - base) * gain;
        }
    }
    return { data: result, width, height };
}
/** The period where the left border best matches what follows the right border. */
function bestPeriod({ data, width, height }, overlap) {
    let best = width - overlap, lowest = Infinity;
    const step = Math.max(1, Math.floor(height / 160)), across = Math.max(1, Math.floor(overlap / 40));
    for (let period = width - overlap; period >= width - overlap - Math.round(width * SEARCH); period--) {
        let error = 0;
        for (let y = 0; y < height; y += step)
            for (let x = 0; x < overlap; x += across) {
                const a = (y * width + x) * 3, b = a + period * 3;
                error += (data[a] - data[b]) ** 2 + (data[a + 1] - data[b + 1]) ** 2 + (data[a + 2] - data[b + 2]) ** 2;
            }
        if (error < lowest) {
            lowest = error;
            best = period;
        }
    }
    return best;
}
/** Vertical path of least difference; with `closed` it starts and ends at the same point. */
function cheapestCut(cost, width, height, closed) {
    const rows = closed ? height * 2 : height;
    const total = new Float32Array(width * rows), from = new Int8Array(width * rows);
    const margin = Math.max(2, Math.round(width * .32));
    for (let y = 0; y < rows; y++)
        for (let x = 0; x < width; x++) {
            let step = 0, least = y ? total[(y - 1) * width + x] : 0;
            if (y)
                for (const side of [-1, 1])
                    if (x + side >= 0 && x + side < width && total[(y - 1) * width + x + side] < least) {
                        least = total[(y - 1) * width + x + side];
                        step = side;
                    }
            total[y * width + x] = least + cost[(y % height) * width + x] + (x < margin || x >= width - margin ? 1e7 : 0);
            from[y * width + x] = step;
        }
    let x = 0;
    for (let candidate = 1; candidate < width; candidate++)
        if (total[(rows - 1) * width + candidate] < total[(rows - 1) * width + x]) x = candidate;
    const path = new Int32Array(height);
    for (let y = rows - 1; y >= 0; y--) {
        // Of the two laps keep the middle, where start and end meet.
        const row = closed ? y - Math.floor(height / 2) : y;
        if (row >= 0 && row < height) path[closed ? (row + Math.floor(height / 2)) % height : row] = x;
        x += from[y * width + x];
    }
    return path;
}
function closeRows(image, closed, share) {
    const { width, height } = image;
    const overlap = Math.max(4, Math.round(width * share)), period = bestPeriod(image, overlap);
    const low = blur(image, Math.max(2, Math.round(overlap / 5))), middle = blur(image, Math.max(1, Math.round(overlap / 24)));
    const cost = new Float32Array(overlap * height);
    for (let y = 0; y < height; y++)
        for (let x = 0; x < overlap; x++)
            for (let c = 0; c < 3; c++) {
                const a = (y * width + x) * 3 + c, b = a + period * 3;
                cost[y * overlap + x] += ((image.data[a] - low.data[a]) - (image.data[b] - low.data[b])) ** 2;
            }
    const cut = cheapestCut(cost, overlap, height, closed);
    const result = new Float32Array(period * height * 3);
    for (let y = 0; y < height; y++)
        for (let x = 0; x < period; x++) {
            const wide = smooth((x + .5) / overlap), soft = smooth((x - cut[y]) / (overlap * .7) + .5), sharp = smooth((x - cut[y]) / 6 + .5);
            for (let c = 0; c < 3; c++) {
                const a = (y * width + x) * 3 + c, target = (y * period + x) * 3 + c;
                if (x >= overlap) {
                    result[target] = image.data[a];
                    continue;
                }
                const b = a + period * 3;
                result[target] = low.data[a] * wide + low.data[b] * (1 - wide)
                    + (middle.data[a] - low.data[a]) * soft + (middle.data[b] - low.data[b]) * (1 - soft)
                    + (image.data[a] - middle.data[a]) * sharp + (image.data[b] - middle.data[b]) * (1 - sharp);
            }
        }
    return { data: result, width: period, height };
}
/** The image followed by its reflection: vertically it matches by itself, like book-matched veneer. */
function mirrorDown({ data, width, height }) {
    const row = width * 3, result = new Float32Array(data.length * 2);
    result.set(data);
    for (let y = 0; y < height; y++)
        result.set(data.subarray(y * row, (y + 1) * row), (2 * height - 1 - y) * row);
    return { data: result, width, height: height * 2 };
}
/**
 * The same image, slightly smaller and without visible seams when it repeats.
 * With `mirror` it reflects vertically instead of overlapping: the right way for wood grain.
 */
export function makeSeamless({ data, width, height }, { overlap = OVERLAP, flatten = FLATTEN, mirror = false } = {}) {
    const plane = { data: new Float32Array(width * height * 3), width, height };
    for (let index = 0; index < width * height; index++)
        for (let c = 0; c < 3; c++) plane.data[index * 3 + c] = data[index * 4 + c];
    const sides = closeRows(level(plane, flatten), false, overlap);
    const closed = mirror ? mirrorDown(sides) : transpose(closeRows(transpose(sides), true, overlap));
    const pixels = new Uint8ClampedArray(closed.width * closed.height * 4);
    for (let index = 0; index < closed.width * closed.height; index++) {
        for (let c = 0; c < 3; c++) pixels[index * 4 + c] = closed.data[index * 3 + c];
        pixels[index * 4 + 3] = 255;
    }
    return { data: pixels, width: closed.width, height: closed.height };
}
