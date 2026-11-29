import numpy as np
from scipy.spatial import cKDTree

from .dense_grid_align import cv2


def trace_contours(image, min_contrast, curve_tolerance, min_length, valid):
    """Trace open and closed cubic paths on subpixel RGB boundary ridges."""
    if cv2 is None:
        raise RuntimeError("RP contour alignment requires OpenCV in the ComfyUI Python environment.")
    x0, y0, x1, y1 = valid
    if x1 - x0 < 5 or y1 - y0 < 5:
        return np.empty((0, 4, 2), np.float32)
    lab = cv2.cvtColor(np.ascontiguousarray(image[y0:y1, x0:x1, :3]), cv2.COLOR_RGB2Lab)
    light = cv2.GaussianBlur(lab * np.float32(0.01), (0, 0), 0.65)
    dx = cv2.Scharr(light, -1, 1, 0, scale=1 / 32)
    dy = cv2.Scharr(light, -1, 0, 1, scale=1 / 32)
    xx, xy, yy = (dx * dx).sum(2), (dx * dy).sum(2), (dy * dy).sum(2)
    spread = np.hypot(xx - yy, 2 * xy)
    strength = np.sqrt((xx + yy + spread) * 0.5)
    angle = np.arctan2(2 * xy, xx - yy) * 0.5
    normal_x, normal_y = np.cos(angle), np.sin(angle)
    grid_x, grid_y = np.meshgrid(np.arange(strength.shape[1], dtype=np.float32),
                                 np.arange(strength.shape[0], dtype=np.float32))
    plus = cv2.remap(strength, grid_x + normal_x, grid_y + normal_y, cv2.INTER_LINEAR)
    minus = cv2.remap(strength, grid_x - normal_x, grid_y - normal_y, cv2.INTER_LINEAR)
    ridges = (strength > min_contrast) & (strength >= minus) & (strength > plus)
    ridges[[0, -1], :] = False
    ridges[:, [0, -1]] = False
    y, x = np.nonzero(ridges)
    if not x.size:
        return np.empty((0, 4, 2), np.float32)
    strengths = strength[y, x]
    below, above = minus[y, x], plus[y, x]
    offset = np.clip((above - below) / np.maximum(2 * (2 * strengths - below - above), 1e-7), -0.5, 0.5)
    normals = np.column_stack((normal_x[y, x], normal_y[y, x]))
    points = np.column_stack((x + x0, y + y0)).astype(np.float32) + normals * offset[:, None]
    tangents = np.column_stack((-normals[:, 1], normals[:, 0]))
    point_ids = np.full(strength.shape, -1, np.int32)
    point_ids[y, x] = np.arange(x.size, dtype=np.int32)
    neighbors = np.full((x.size, 2), -1, np.int32)
    scores = np.zeros(neighbors.shape, np.float32)
    for step_x, step_y in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)):
        other = point_ids[y + step_y, x + step_x]
        delta = points[other] - points
        distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-6)
        direction = delta / distance[:, None]
        here = (tangents * direction).sum(1)
        there = np.abs((tangents[other] * direction).sum(1))
        parallel = np.abs((tangents * tangents[other]).sum(1))
        score = (np.abs(here) + there + parallel * 0.5) / (1 + 0.22 * distance)
        side = (here >= 0).astype(np.int32)
        rows = np.flatnonzero((other >= 0) & (np.abs(here) > 0.40) & (there > 0.40)
                              & (parallel > 0.45) & (score > scores[np.arange(x.size), side]))
        neighbors[rows, side[rows]] = other[rows]
        scores[rows, side[rows]] = score[rows]
    for side in range(2):
        other = neighbors[:, side]
        mutual = (neighbors[other] == np.arange(x.size)[:, None]).any(1)
        neighbors[~mutual, side] = -1

    degree = (neighbors >= 0).sum(1)
    visited = bytearray(x.size)
    curves = []
    # Walk endpoints first, then the remaining closed paths.
    for start in np.r_[np.flatnonzero(degree == 1), np.flatnonzero(degree == 2)].tolist():
        if visited[start]:
            continue
        path, previous, index = [], -1, start
        while index >= 0 and not visited[index]:
            visited[index] = 1
            path.append(index)
            first, second = neighbors[index]
            previous, index = index, int(second if first == previous or first < 0 else first)
        if len(path) < 2:
            continue
        closed = index == start
        vertices = points[path]
        distance = np.linalg.norm(np.diff(vertices, axis=0), axis=1).sum()
        if closed:
            distance += np.linalg.norm(vertices[0] - vertices[-1])
        if distance >= min_length:
            curves.append(_fit_cubics(vertices, closed, curve_tolerance))
    return np.concatenate(curves) if curves else np.empty((0, 4, 2), np.float32)


def _fit_cubics(points, closed, tolerance):
    # Keep corners and constrain each Bézier handle to the simplified chord's tolerance.
    points = cv2.approxPolyDP(points, tolerance * 0.5, closed).reshape(-1, 2)
    if len(points) < 2:
        return np.empty((0, 4, 2), np.float32)
    if closed:
        points = np.vstack((points, points[0]))
    delta = np.diff(points, axis=0)
    length = np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-6)
    unit = delta / length
    tangent = np.vstack((unit[0], unit[:-1] + unit[1:], unit[-1]))
    if closed:
        tangent[0] = tangent[-1] = unit[-1] + unit[0]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    normal = np.column_stack((-unit[:, 1], unit[:, 0]))
    first = np.clip((tangent[:-1] * normal).sum(1, keepdims=True) * length / 3, -tolerance, tolerance)
    second = np.clip((tangent[1:] * normal).sum(1, keepdims=True) * length / 3, -tolerance, tolerance)
    return np.stack((points[:-1], points[:-1] + delta / 3 + normal * first,
                     points[1:] - delta / 3 - normal * second, points[1:]), axis=1)


def sample_curves(curves, spacing):
    length = np.linalg.norm(np.diff(curves, axis=1), axis=2).sum(1)
    counts = np.maximum(1, np.ceil(length / spacing)).astype(np.int32)
    starts = np.cumsum(counts) - counts
    indices = np.repeat(np.arange(len(curves)), counts)
    t = ((np.arange(len(indices)) - starts[indices] + 0.5) / counts[indices]).astype(np.float32)[:, None]
    s = 1 - t
    p0, p1, p2, p3 = curves[indices].transpose(1, 0, 2)
    points = s ** 3 * p0 + 3 * s * s * t * p1 + 3 * s * t * t * p2 + t ** 3 * p3
    tangents = s * s * (p1 - p0) + 2 * s * t * (p2 - p1) + t * t * (p3 - p2)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-6)
    return points, tangents


def _pixel_weights(points, shape):
    height, width = shape
    x, y = points.T
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = x - ix, y - iy
    for ox, oy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        yield (iy + oy).clip(0, height - 1), (ix + ox).clip(0, width - 1), weight.astype(np.float32)


def contour_raster(curves, shape):
    points, _ = sample_curves(curves, 0.5)
    output = np.zeros(shape, np.float32)
    for y, x, weight in _pixel_weights(points, shape):
        np.maximum.at(output, (y, x), weight)
    return np.minimum(output * 1.6, 1)


def _sample(image, points):
    value = np.zeros((len(points), image.shape[2]), np.float32)
    for y, x, weight in _pixel_weights(points, image.shape[:2]):
        value += image[y, x] * weight[:, None]
    return value


def _descriptors(image, points):
    lab = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2Lab) * np.float32(0.01)
    lab = cv2.GaussianBlur(lab, (0, 0), 0.7)
    offsets = np.array([(-4, -4), (0, -4), (4, -4), (-4, 0), (0, 0), (4, 0),
                        (-4, 4), (0, 4), (4, 4), (-8, 0), (8, 0), (0, -8), (0, 8)], np.float32)
    patch = np.stack([_sample(lab, points + offset) for offset in offsets], axis=1)
    patch -= patch.mean(axis=1, keepdims=True)
    patch = patch.reshape(len(points), -1)
    return patch / np.maximum(np.linalg.norm(patch, axis=1, keepdims=True), 0.025)


def match_contours(original, edited, curves_a, curves_b, field, search, minimum_match):
    points_a, tangents_a = sample_curves(curves_a, 1.35)
    points_b, tangents_b = sample_curves(curves_b, 1.0)
    if not len(points_a) or not len(points_b):
        return points_a[:0], points_a[:0], np.empty(0, np.float32)
    predicted = points_a + _sample(field, points_a)
    tree = cKDTree(points_b)
    desc_a, desc_b = _descriptors(original, points_a), _descriptors(edited, points_b)
    count = min(24, len(points_b))
    # Keep the temporary patch comparisons small on highly textured tiles.
    winners, costs, confidences = [], [], []
    for start in range(0, len(points_a), 4096):
        sl = slice(start, start + 4096)
        distance, candidates = tree.query(predicted[sl], k=np.arange(1, count + 1), distance_upper_bound=search)
        ids = np.minimum(candidates, len(points_b) - 1)
        orientation = np.abs(np.einsum("ij,ikj->ik", tangents_a[sl], tangents_b[ids]))
        appearance = np.einsum("ij,ikj->ik", desc_a[sl], desc_b[ids])
        valid = (candidates < len(points_b)) & (orientation >= 0.75) & (appearance >= minimum_match)
        cost = np.where(valid, 0.64 * (1 - appearance) + 0.24 * (1 - orientation)
                        + 0.26 * (distance / search) ** 2, np.inf)
        best = cost.argmin(axis=1)
        row = np.arange(len(best))
        normals = tangents_a[sl, ::-1] * np.array([-1, 1], np.float32)
        separation = np.abs(np.einsum("ij,ikj->ik", normals, points_b[ids] - points_b[ids[row, best]][:, None]))
        alternative = np.where(separation > 1.5, cost, np.inf).min(axis=1)
        best_cost = cost[row, best]
        unique = alternative > best_cost + 0.028
        winners.append(ids[row, best])
        costs.append(best_cost)
        confidences.append(np.where(unique, appearance[row, best] * orientation[row, best], 0))
    winners, costs, confidence = map(np.concatenate, (winners, costs, confidences))
    reciprocal = np.full(len(points_b), np.inf, np.float32)
    np.minimum.at(reciprocal, winners, np.where(confidence > 0, costs, np.inf))
    accepted = np.isfinite(costs) & (confidence > 0) & (costs <= reciprocal[winners] + 0.06)
    residual = points_b[winners[accepted]] - predicted[accepted]
    # The tangent of a long straight edge provides little positional evidence.
    tangent = tangents_a[accepted]
    residual -= 0.65 * (residual * tangent).sum(1, keepdims=True) * tangent
    return points_a[accepted], residual, confidence[accepted]


def refine_contours(original, edited, curves_a, curves_b, field, protect, search, radius,
                    strength, max_shift, minimum_match):
    if not strength or not curves_a.size or not curves_b.size or np.array_equal(original, edited):
        return field, 0
    points, residual, confidence = match_contours(original, edited, curves_a, curves_b, field, search, minimum_match)
    if not len(points):
        return field, 0
    values = np.zeros((*field.shape[:2], 3), np.float32)
    samples = np.column_stack((residual, np.ones(len(points), np.float32))) * confidence[:, None]
    for y, x, weight in _pixel_weights(points, field.shape[:2]):
        np.add.at(values, (y, x), samples * weight[:, None])
    fine = cv2.GaussianBlur(values, (0, 0), 1.15)
    wide = cv2.GaussianBlur(values, (0, 0), max(1.5, radius * 0.42))
    near = np.clip(fine[..., 2:3] * 5, 0, 1)
    correction = (near * fine[..., :2] / np.maximum(fine[..., 2:3], 1e-6)
                  + (1 - near) * wide[..., :2] / np.maximum(wide[..., 2:3], 1e-6))
    support = cv2.distanceTransform((values[..., 2] == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    fade = np.clip(1 - support / radius, 0, 1)
    if protect.any():
        boundary = cv2.distanceTransform((protect < 0.5).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        fade *= np.clip((boundary - 1) / radius, 0, 1)
    correction *= (strength * fade * fade * (3 - 2 * fade))[..., None]
    # Limit extreme local strain without flattening corrections elsewhere in the tile.
    dx = cv2.Sobel(correction, -1, 1, 0, ksize=3, scale=1 / 8)
    dy = cv2.Sobel(correction, -1, 0, 1, ksize=3, scale=1 / 8)
    strain = np.sqrt((dx * dx + dy * dy).sum(2))
    limiter = np.minimum(1, 0.35 / np.maximum(cv2.dilate(strain, np.ones((5, 5), np.uint8)), 1e-6))
    result = field + correction * cv2.GaussianBlur(limiter, (0, 0), 1.0)[..., None]
    result *= np.minimum(1, max_shift / np.maximum(np.linalg.norm(result, axis=2, keepdims=True), 1e-6))
    return result, len(points)
