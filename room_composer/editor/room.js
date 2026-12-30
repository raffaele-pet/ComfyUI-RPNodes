/**
 * From the mesh made by MoGe to a room calibrated on the photo.
 *
 * MoGe returns points in camera space (origin at the lens, -Z forward). This finds the field of view and the
 * floor, then one rigid transform that brings the floor to Y = 0. The same transform is the pose of the camera:
 * that is why the first view stays aligned with the photo.
 */
const MAX_FLOOR_TILT = 55 * Math.PI / 180;

const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted.length ? sorted[Math.floor(sorted.length / 2)] : NaN;
};

/** Eigenvalues and eigenvectors of a symmetric 3×3 matrix (Jacobi). */
function symmetricEigen(matrix) {
    const a = matrix.map((row) => [...row]);
    const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (let sweep = 0; sweep < 32; sweep++) {
        if (Math.abs(a[0][1]) + Math.abs(a[0][2]) + Math.abs(a[1][2]) < 1e-14) break;
        for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
            if (Math.abs(a[p][q]) < 1e-18) continue;
            const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
            const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.hypot(theta, 1));
            const c = 1 / Math.hypot(t, 1), s = t * c;
            for (let k = 0; k < 3; k++) { const kp = a[k][p], kq = a[k][q]; a[k][p] = c * kp - s * kq; a[k][q] = s * kp + c * kq; }
            for (let k = 0; k < 3; k++) { const pk = a[p][k], qk = a[q][k]; a[p][k] = c * pk - s * qk; a[q][k] = s * pk + c * qk; }
            for (let k = 0; k < 3; k++) { const kp = v[k][p], kq = v[k][q]; v[k][p] = c * kp - s * kq; v[k][q] = s * kp + c * kq; }
        }
    }
    return [0, 1, 2].map((i) => ({value: a[i][i], vector: [v[0][i], v[1][i], v[2][i]]})).sort((x, y) => y.value - x.value);
}

/** Quaternion that brings the normal of the floor onto the Y axis: axis = n × up, w = 1 + n·up. */
function quaternionToUp([x, y, z]) {
    const q = [-z, 0, x, 1 + y], length = Math.hypot(...q);
    return length < 1e-8 ? [1, 0, 0, 0] : q.map((value) => value / length);
}

export function rotate([vx, vy, vz], [qx, qy, qz, qw]) {
    const tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx);
    return [vx + qw * tx + qy * tz - qz * ty, vy + qw * ty + qz * tx - qx * tz, vz + qw * tz + qx * ty - qy * tx];
}

/** Moves the mesh from the space of the lens to the one of the scene, where the floor is at Y = 0. */
export function placeRoom(positions, {cameraPosition, cameraQuaternion}) {
    for (let index = 0; index < positions.length; index += 3) {
        const point = rotate([positions[index], positions[index + 1], positions[index + 2]], cameraQuaternion);
        for (let axis = 0; axis < 3; axis++) positions[index + axis] = point[axis] + cameraPosition[axis];
    }
}

/** Plane of the floor, estimated with care from the lower band of the image. */
export function estimateFloor(samples) {
    const flat = (points) => {
        const heights = points.map((p) => p[1]).sort((a, b) => a - b);
        return {quaternion: [0, 0, 0, 1], floor: heights[Math.floor(heights.length * .02)] ?? 0};
    };
    if (samples.length < 64) return flat(samples);
    const center = [0, 1, 2].map((axis) => median(samples.map((point) => point[axis])));
    const distances = samples.map((point) => Math.hypot(point[0] - center[0], point[1] - center[1], point[2] - center[2]));
    const limit = [...distances].sort((a, b) => a - b)[Math.floor(distances.length * .82)];
    const kept = samples.filter((_point, index) => distances[index] <= limit);
    const pivot = [0, 1, 2].map((axis) => median(kept.map((point) => point[axis])));
    const covariance = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const point of kept) {
        const d = [point[0] - pivot[0], point[1] - pivot[1], point[2] - pivot[2]];
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) covariance[i][j] += d[i] * d[j] / kept.length;
    }
    let normal = symmetricEigen(covariance)[2].vector;
    if (normal[1] < 0) normal = normal.map((value) => -value);
    // An almost vertical "floor" is not a floor: better not to straighten anything.
    if (Math.acos(Math.min(1, normal[1])) > MAX_FLOOR_TILT) return flat(samples);
    const quaternion = quaternionToUp(normal);
    return {quaternion, floor: median(kept.map((point) => rotate(point, quaternion)[1]))};
}

/** Visible point of the floor used as the zero of the scene. */
export function sceneOrigin({cameraPosition, cameraQuaternion, fovY}) {
    const halfHeight = Math.tan(fovY * Math.PI / 360);
    const up = rotate([0, 1, 0], cameraQuaternion), forward = rotate([0, 0, -1], cameraQuaternion);
    const horizon = (-forward[1] / Math.max(Math.abs(up[1]), 1e-6)) / Math.max(halfHeight, 1e-6);
    // Below the estimated horizon, but high enough for an object at zero to stay in the frame.
    const ray = [0, Math.max(-.78, Math.min(-.38, horizon - .26)) * halfHeight, -1], length = Math.hypot(...ray);
    const direction = rotate(ray.map((value) => value / length), cameraQuaternion);
    const reach = -cameraPosition[1] / direction[1];
    if (!Number.isFinite(reach) || reach <= .05) return [cameraPosition[0] + forward[0] * 3, 0, cameraPosition[2] + forward[2] * 3];
    return [cameraPosition[0] + direction[0] * reach, 0, cameraPosition[2] + direction[2] * reach];
}

/** `positions` and `uvs` are the flat arrays of the mesh; `width` and `height` those of the image given to MoGe. */
export function calibrateRoom({positions, uvs}, {width, height, decimation}) {
    const columns = Math.ceil(width / decimation), rows = Math.ceil(height / decimation), count = positions.length / 3;
    // From the UV of the grid to the center of the pixel, in -0.5…0.5.
    const plane = (value, cells, size) => (value * (cells - 1) * decimation + .5) / size - .5;
    const step = Math.max(1, Math.floor(count / 60000)), focalX = [], focalY = [], floorSamples = [];
    for (let index = 0; index < count; index += step) {
        const x = positions[index * 3], y = positions[index * 3 + 1], z = positions[index * 3 + 2];
        if (!Number.isFinite(x + y + z) || z >= -1e-6) continue;
        const u = uvs[index * 2], v = uvs[index * 2 + 1];
        const px = plane(u, columns, width), py = plane(v, rows, height);
        if (Math.abs(px) > .12 && Math.abs(x) > 1e-6) focalX.push(px * -z / x);
        if (Math.abs(py) > .12 && Math.abs(y) > 1e-6) focalY.push(-py * -z / y);
        if (v >= .78) floorSamples.push([x, y, z]);
    }
    const fx = median(focalX), fy = median(focalY);
    if (!(fx > 0) || !(fy > 0)) return null;
    const {quaternion, floor} = estimateFloor(floorSamples);
    const degrees = (focal) => 2 * Math.atan(.5 / focal) * 180 / Math.PI;
    const pose = {fovX: degrees(fx), fovY: degrees(fy), cameraPosition: [0, -floor, 0], cameraQuaternion: quaternion};
    return {...pose, sceneOrigin: sceneOrigin(pose)};
}
