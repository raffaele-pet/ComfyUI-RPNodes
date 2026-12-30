import * as THREE from "./vendor/three-0.185.1.mjs";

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
    root.traverse((child) => {
        if (!child.isMesh || !child.geometry?.getAttribute("position")) return;
        if (!child.geometry.getAttribute("normal")) child.geometry.computeVertexNormals();
        child.material = Array.isArray(child.material) ? child.material.map(toStandard) : toStandard(child.material);
        const slots = Array.isArray(child.material) ? [...new Set(child.geometry.groups.map((group) => group.materialIndex ?? 0))] : [null];
        for (const slot of slots) {
            const base = ((slot === null ? null : child.material[slot]?.name) || child.name || child.parent?.name || "").trim();
            const repeated = names.get(base) ?? 0;
            names.set(base, repeated + 1);
            parts.push({
                id: `part-${String(parts.length).padStart(4, "0")}-${slugify(base)}`,
                name: readableName(base) + (repeated ? ` ${repeated + 1}` : ""),
                mesh: child, slot,
            });
        }
    });
    return parts;
}

/** "Seat_LowPoly.001" → "Seat Low Poly 001"; empty when the file only has an automatic name. */
function readableName(name) {
    const words = name.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_\-.·|:#]+/g, " ").replace(/\s+/g, " ").trim();
    return /^(object|mesh|node|part|group|default|material|untitled|geometry|scene)?[\s\d]*$/i.test(words) ? "" : words.slice(0, 48);
}
