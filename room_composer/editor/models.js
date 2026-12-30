import * as THREE from "./vendor/three-0.185.1.mjs";
import {guessUnitScale} from "./measure.js";

export const MODEL_EXTENSIONS = ["glb", "gltf", "obj", "fbx", "stl", "ply", "dae", "3ds", "3mf", "amf", "usd", "usda", "usdc", "usdz", "wrl", "vrml"];
/** Files that can come with a model: buffers, material libraries and textures. */
const COMPANION_EXTENSIONS = ["bin", "mtl", "png", "jpg", "jpeg", "webp", "tga", "bmp"];
export const MODEL_ACCEPT = [...MODEL_EXTENSIONS, ...COMPANION_EXTENSIONS].map((extension) => `.${extension}`).join(",");

export const extensionOf = (name) => name.split(".").pop()?.toLowerCase() ?? "";
export const isModel = (file) => MODEL_EXTENSIONS.includes(extensionOf(file.name));

/** "Relax-Chair_v2_final.glb" → "Relax Chair". */
export function modelName(filename) {
    return filename.replace(/\.[^.]+$/, "").replace(/[-_ ]?(v\d+|final|low|high|lowpoly|export|copy|copia)\b/gi, "")
        .replace(/[_\-.]+/g, " ").replace(/\s+/g, " ").trim().slice(0, 48);
}

/** In meters, centered and resting on its base. */
function normalize(root) {
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(root);
    if (box.isEmpty()) throw new Error("empty-model");
    const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
    const scale = guessUnitScale(size.toArray()), content = new THREE.Group(), pivot = new THREE.Group();
    content.add(root);
    content.scale.setScalar(scale);
    content.position.set(-center.x * scale, -box.min.y * scale, -center.z * scale);
    pivot.add(content);
    return pivot;
}

/** Textures and buffers named inside the model are found among the files imported with it. */
function resourceManager(files) {
    const lookup = new Map(Object.entries(files).map(([name, url]) => [name.toLowerCase(), url]));
    const manager = new THREE.LoadingManager();
    manager.setURLModifier((url) => {
        if (/^(data|blob):/i.test(url)) return url;
        let name = url.replaceAll("\\", "/").split(/[?#]/, 1)[0].toLowerCase();
        try { name = decodeURIComponent(name); } catch { /* Keep the original name. */ }
        return lookup.get(name.split("/").pop()) ?? url;
    });
    return manager;
}

const PARSERS = {
    glb: async (manager, buffer) => (await new THREE.GLTFLoader(manager).parseAsync(buffer, "")).scene,
    gltf: async (manager, buffer) => (await new THREE.GLTFLoader(manager).parseAsync(text(buffer), "")).scene,
    fbx: (manager, buffer) => new THREE.FBXLoader(manager).parse(buffer, ""),
    stl: (manager, buffer) => bare(new THREE.STLLoader(manager).parse(buffer)),
    ply: (manager, buffer) => bare(new THREE.PLYLoader(manager).parse(buffer)),
    dae: (manager, buffer) => new THREE.ColladaLoader(manager).parse(text(buffer), "").scene,
    "3ds": (manager, buffer) => new THREE.TDSLoader(manager).parse(buffer, ""),
    "3mf": (manager, buffer) => new THREE.ThreeMFLoader(manager).parse(buffer),
    amf: (manager, buffer) => new THREE.AMFLoader(manager).parse(buffer),
    usd: (manager, buffer) => new THREE.USDLoader(manager).parse(buffer, ""),
    wrl: (manager, buffer) => new THREE.VRMLLoader(manager).parse(text(buffer), ""),
    obj: async (manager, buffer, files) => {
        const source = text(buffer), loader = new THREE.OBJLoader(manager);
        const library = Object.keys(files).find((name) => extensionOf(name) === "mtl");
        if (library) {
            const materials = new THREE.MTLLoader(manager).parse(text(await download(files[library])), "");
            materials.preload();
            loader.setMaterials(materials);
        }
        const root = loader.parse(source);
        // 3ds Max writes OBJ with Z up. The format has no field for it, but the exporter signs the file.
        if (/3ds max wavefront obj exporter/i.test(source.slice(0, 4096))) root.rotation.x = -Math.PI / 2;
        return root;
    },
};
PARSERS.usda = PARSERS.usdc = PARSERS.usdz = PARSERS.usd;
PARSERS.vrml = PARSERS.wrl;

const text = (buffer) => new TextDecoder().decode(buffer);

function bare(geometry) {
    geometry.computeVertexNormals();
    return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({color: "#e9e7e3", roughness: .8, side: THREE.DoubleSide}));
}

async function download(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("missing-model");
    return response.arrayBuffer();
}

/** `files` are the URLs of the imported files by name, `main` the one with the model. */
export async function loadModel({main, files}) {
    const parse = PARSERS[extensionOf(main)];
    if (!parse) throw new Error("unsupported-model");
    return normalize(await parse(resourceManager(files), await download(files[main]), files));
}
