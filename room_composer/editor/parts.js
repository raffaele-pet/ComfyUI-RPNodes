import * as THREE from "./vendor/three-0.185.1.mjs";
import {readShape} from "./shape.js";

const slugify = (value) => value.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "part";

/** Every surface answers to the light of the room in the same way, whatever the format of the model. */
function toStandard(material) {
    if (material instanceof THREE.MeshStandardMaterial) return material;
    const {color, map, vertexColors, shininess} = material;
    const standard = new THREE.MeshStandardMaterial({
        name: material.name, color: color ?? 0xffffff, map: map ?? null, vertexColors, side: material.side,
        transparent: material.transparent, opacity: material.opacity, alphaTest: material.alphaTest,
        metalness: 0, roughness: THREE.MathUtils.clamp(1 - (shininess ?? 0) / 160, .35, .9),
    });
    material.dispose();
    return standard;
}

/** The parts that can take a material: a mesh, or one of the groups of a mesh with several materials (`slot`). */
export function prepareParts(root) {
    const parts = [], names = new Map();
    root.updateMatrixWorld(true);
    root.traverse((child) => {
        if (!child.isMesh || !child.geometry?.getAttribute("position")) return;
        if (!child.geometry.getAttribute("normal")) child.geometry.computeVertexNormals();
        child.material = Array.isArray(child.material) ? child.material.map(toStandard) : toStandard(child.material);
        const slots = Array.isArray(child.material) ? [...new Set(child.geometry.groups.map((group) => group.materialIndex ?? 0))] : [null];
        // Two parts must not share a vertex: each has its own way to wrap the texture.
        if (slots.length > 1 && child.geometry.index) child.geometry = child.geometry.toNonIndexed();
        for (const slot of slots) {
            const base = ((slot === null ? null : child.material[slot]?.name) || child.name || child.parent?.name || "").trim();
            const repeated = names.get(base) ?? 0;
            names.set(base, repeated + 1);
            parts.push({
                id: `part-${String(parts.length).padStart(4, "0")}-${slugify(base)}`,
                name: readableName(base) + (repeated ? ` ${repeated + 1}` : ""),
                mesh: child, slot, place: child.matrixWorld.clone(), shape: null,
            });
        }
    });
    return parts;
}

/**
 * Surfaces and size of a part, in the meters of the object at scale 1. The first time it also writes in the mesh how a
 * texture wraps the pieces that need something special, see projected_material.js.
 */
export function shapeOf(part) {
    if (part.shape) return part.shape;
    const {mesh, slot, place} = part, {geometry} = mesh, {index, groups} = geometry, position = geometry.getAttribute("position");
    const total = index?.count ?? position.count, corners = [];
    for (const {start, count} of slot === null ? [{start: 0, count: total}] : groups.filter((group) => (group.materialIndex ?? 0) === slot)) {
        const end = Math.min(total, start + count);
        for (let at = start; at < end; at++) corners.push(index ? index.getX(at) : at);
    }
    const positions = new Float32Array(corners.length * 3), point = new THREE.Vector3();
    corners.forEach((corner, at) => point.fromBufferAttribute(position, corner).applyMatrix4(place).toArray(positions, at * 3));
    const {pieces, fits, areas, min, max} = readShape(positions);
    if (fits.some(Boolean)) {
        const own = mesh.geometry = wrappedGeometry(geometry), [base, center, round] = ["rpBase", "rpCenter", "rpRound"].map((name) => own.getAttribute(name));
        for (let at = 0; at < pieces.length * 3; at++) {
            const fit = fits[pieces[Math.floor(at / 3)]];
            if (!fit) continue;
            base.setXYZW(corners[at], ...fit.base);
            center.setXYZ(corners[at], ...fit.center);
            round.setXY(corners[at], fit.radius, fit.axis);
        }
        for (const attribute of [base, center, round]) attribute.needsUpdate = true;
    }
    return part.shape = {areas, min, max};
}

/** The same geometry with room for the wrapping. The original stays as it is: other meshes of the model may use it. */
function wrappedGeometry(geometry) {
    if (geometry.getAttribute("rpBase")) return geometry;
    const own = new THREE.BufferGeometry(), {count} = geometry.getAttribute("position");
    own.setIndex(geometry.index);
    for (const [name, attribute] of Object.entries(geometry.attributes)) own.setAttribute(name, attribute);
    Object.assign(own, {
        groups: geometry.groups, morphAttributes: geometry.morphAttributes, morphTargetsRelative: geometry.morphTargetsRelative,
        boundingBox: geometry.boundingBox, boundingSphere: geometry.boundingSphere,
    });
    own.setAttribute("rpBase", new THREE.BufferAttribute(new Float32Array(count * 4).map((_value, index) => index % 4 === 3 ? 1 : 0), 4));
    own.setAttribute("rpCenter", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    own.setAttribute("rpRound", new THREE.BufferAttribute(new Float32Array(count * 2), 2));
    return own;
}

/** "Seat_LowPoly.001" → "Seat Low Poly 001"; empty when the file only has an automatic name. */
function readableName(name) {
    const words = name.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_\-.·|:#]+/g, " ").replace(/\s+/g, " ").trim();
    return /^(object|mesh|node|part|group|default|material|untitled|geometry|scene)?[\s\d]*$/i.test(words) ? "" : words.slice(0, 48);
}
