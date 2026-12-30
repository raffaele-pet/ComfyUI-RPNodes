import {makeSeamless, seamStrength} from "./seamless.js";

const FOLDER = "rp_room_composer";
const LIBRARY = "rpnodes/room_composer_materials.json";
/** Above this the repetition of a picture is visible; between two neighboring rows of pixels it would be 1. */
const VISIBLE_SEAM = 1.6;

/** Name for a content, so the same file is stored once. `crypto.subtle` is missing when ComfyUI is opened from another computer. */
export function contentName(...buffers) {
    let a = 0xdeadbeef, b = 0x41c6ce57;
    for (const buffer of buffers) {
        const bytes = new Uint8Array(buffer);
        for (let index = 0; index < bytes.length; index++) {
            a = Math.imul(a ^ bytes[index], 2654435761);
            b = Math.imul(b ^ bytes[index], 1597334677);
        }
        a = Math.imul(a ^ bytes.length, 2246822507);
        b = Math.imul(b ^ bytes.length, 3266489909);
    }
    a ^= Math.imul(b ^ b >>> 13, 3266489909);
    b ^= Math.imul(a ^ a >>> 16, 2246822507);
    return [a, b].map((value) => (value >>> 0).toString(16).padStart(8, "0")).join("");
}

export const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(8)), (value) => value.toString(16).padStart(2, "0")).join("");

/** ComfyUI/input for what the scene needs, the personal library in the user data of ComfyUI. */
export class Files {
    constructor(api) { this.api = api; }

    /** URL of a file in one of the folders of ComfyUI. `path` uses forward slashes. */
    url(path, type = "input") {
        const segments = path.split("/"), filename = segments.pop();
        return this.api.apiURL(`/view?${new URLSearchParams({filename, subfolder: segments.join("/"), type})}`);
    }

    async upload(blob, name, subfolder) {
        const body = new FormData();
        body.append("image", blob, name);
        body.append("type", "input");
        body.append("subfolder", `${FOLDER}/${subfolder}`);
        body.append("overwrite", "true");
        const response = await this.api.fetchApi("/upload/image", {method: "POST", body});
        if (!response.ok) throw new Error(response.status === 413 ? "too-large" : "upload");
        const saved = await response.json();
        return [saved.subfolder, saved.name].filter(Boolean).join("/").replaceAll("\\", "/");
    }

    async uploadImage(canvas, subfolder, type = "image/png") {
        const blob = await new Promise((resolve) => canvas.toBlob(resolve, type, .9));
        if (!blob) throw new Error("upload");
        return this.upload(blob, `${contentName(await blob.arrayBuffer())}.${type === "image/png" ? "png" : "jpg"}`, subfolder);
    }

    /** `main` is the model; the other files are its buffers, materials and textures. */
    async uploadModel(main, files) {
        const buffers = await Promise.all(files.map((file) => file.arrayBuffer()));
        const folder = `models/${contentName(...buffers)}`;
        const paths = await Promise.all(files.map((file) => this.upload(file, file.name, folder)));
        return {main: main.name, files: Object.fromEntries(files.map((file, index) => [file.name, paths[index]]))};
    }

    /** A picture of a material, ready to repeat. The borders of a photo almost never match, so they are joined here once. */
    async addMaterial(file) {
        const bitmap = await createImageBitmap(file).catch(() => { throw new Error("unreadable-image"); });
        const reduce = Math.min(1, 1024 / Math.max(bitmap.width, bitmap.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(bitmap.width * reduce));
        canvas.height = Math.max(1, Math.round(bitmap.height * reduce));
        const context = canvas.getContext("2d", {willReadFrequently: true});
        context.fillStyle = "#fff";
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.imageSmoothingQuality = "high";
        context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        bitmap.close();
        let extent = 1;
        const original = context.getImageData(0, 0, canvas.width, canvas.height);
        if (Math.min(canvas.width, canvas.height) >= 64 && seamStrength(original) >= VISIBLE_SEAM) {
            const {data, width, height} = makeSeamless(original);
            extent = width / original.width;
            canvas.width = width;
            canvas.height = height;
            context.putImageData(new ImageData(new Uint8ClampedArray(data), width, height), 0, 0);
        }
        const source = await this.uploadImage(canvas, "materials");
        const label = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim().slice(0, 48) || "Material";
        return {id: `custom-${source.split("/").pop().replace(/\.\w+$/, "")}`, label, category: "Custom", source, tile: 1, extent};
    }

    async readLibrary() {
        const response = await this.api.fetchApi(`/userdata/${encodeURIComponent(LIBRARY)}`, {cache: "no-store"});
        if (response.status === 404) return [];
        if (!response.ok) throw new Error("upload");
        const library = await response.json().catch(() => []);
        return Array.isArray(library) ? library.filter((item) => item?.id && item.source && item.tile > 0) : [];
    }

    async writeLibrary(materials) {
        const response = await this.api.fetchApi(`/userdata/${encodeURIComponent(LIBRARY)}?overwrite=true`, {method: "POST", body: JSON.stringify(materials)});
        if (!response.ok) throw new Error("upload");
    }
}
