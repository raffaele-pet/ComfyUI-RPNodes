import {calibrateRoom, placeRoom} from "./room.js";

/** Longest side of the photo given to MoGe: the mesh stays light and the shape does not change. */
const INPUT_SIZE = 1536;
const IDS = {photo: "rp-room-photo", size: "rp-room-size", model: "rp-room-model", geometry: "rp-room-geometry", mesh: "rp-room-mesh", save: "rp-room-save"};
/** Progress when each step starts, and its message. */
const STEPS = {
    [IDS.photo]: [.06, "readingPhoto"], [IDS.size]: [.08, "readingPhoto"], [IDS.model]: [.1, "loadingMoge"],
    [IDS.geometry]: [.35, "buildingRoom"], [IDS.mesh]: [.7, "buildingRoom"], [IDS.save]: [.8, "buildingRoom"],
};

const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

async function nodeDefinition(api, name) {
    const response = await api.fetchApi(`/object_info/${name}`);
    return response.ok ? (await response.json())[name] : undefined;
}

/** The MoGe nodes are part of ComfyUI; the model is chosen by the user, so take the best one installed. */
async function chooseModel(api) {
    const [loader, inference] = await Promise.all([nodeDefinition(api, "LoadMoGeModel"), nodeDefinition(api, "MoGeInference")]);
    if (!loader || !inference) throw new Error("no-moge-nodes");
    const spec = loader.input.required.model_name;
    const models = Array.isArray(spec[0]) ? spec[0] : spec[1]?.options ?? [];
    for (const wanted of [/moge_2_vitl_normal/i, /vitl.*normal/i, /vitl/i, /./]) {
        const model = models.find((name) => wanted.test(name));
        if (model) return model;
    }
    throw new Error("no-moge-model");
}

export function roomPrompt({image, model, width, height}) {
    const reduce = Math.min(1, INPUT_SIZE / Math.max(width, height));
    const size = {width: Math.max(1, Math.round(width * reduce)), height: Math.max(1, Math.round(height * reduce))};
    const decimation = Math.max(size.width, size.height) > 900 ? 2 : 1;
    const prompt = {
        [IDS.photo]: {class_type: "LoadImage", inputs: {image}},
        ...(reduce < 1 ? {[IDS.size]: {class_type: "ImageScale", inputs: {image: [IDS.photo, 0], upscale_method: "lanczos", ...size, crop: "disabled"}}} : {}),
        [IDS.model]: {class_type: "LoadMoGeModel", inputs: {model_name: model}},
        [IDS.geometry]: {class_type: "MoGeInference", inputs: {
            moge_model: [IDS.model, 0], image: [reduce < 1 ? IDS.size : IDS.photo, 0], resolution_level: 9, fov_x_degrees: 0,
            batch_size: 1, force_projection: true, apply_mask: true, refine_steps: 3,
        }},
        [IDS.mesh]: {class_type: "MoGePointMapToMesh", inputs: {
            moge_geometry: [IDS.geometry, 0], batch_index: 0, decimation, discontinuity_threshold: .04, texture: true,
        }},
        // A new name every time: with the same one ComfyUI would answer from its cache even after the file is deleted.
        [IDS.save]: {class_type: "SaveGLB", inputs: {mesh: [IDS.mesh, 0], filename_prefix: `rp_room_composer/room_${Date.now().toString(36)}`}},
    };
    return {prompt, size: {...size, decimation}};
}

/** Geometry of a room, as `compact` in room_mesh.py writes it. */
export function decodeRoom(buffer) {
    const [vertices, triangles] = new Uint32Array(buffer, 0, 2);
    const positions = new Float32Array(vertices * 3), indices = new Uint32Array(triangles * 3), uvs = new Float32Array(vertices * 2);
    const columns = new Float32Array(buffer, 8, vertices * 3);
    const steps = new Int32Array(buffer, 8 + vertices * 12, triangles * 3);
    const uvSteps = new Uint16Array(buffer, 8 + vertices * 12 + triangles * 12, vertices * 2);
    for (let axis = 0; axis < 3; axis++) {
        for (let row = 0; row < vertices; row++) positions[row * 3 + axis] = columns[axis * vertices + row];
        for (let row = 0, value = 0; row < triangles; row++) indices[row * 3 + axis] = value += steps[axis * triangles + row];
    }
    for (let axis = 0; axis < 2; axis++) {
        for (let row = 0, value = 0; row < vertices; row++) {
            value = value + uvSteps[axis * vertices + row] & 0xffff;
            uvs[row * 2 + axis] = value / 65535;
        }
    }
    return {positions, indices, uvs};
}

/** Opens a saved room again: the pose is in the scene, the mesh is the file written by ComfyUI. */
export async function openRoom({api, room, signal}) {
    const geometry = await loadGeometry({api, mesh: room.mesh, signal});
    placeRoom(geometry.positions, room);
    return {...room, geometry};
}

async function loadGeometry({api, mesh, signal}) {
    const response = await fetch(api.fileURL(`/rp/room-composer/room?${new URLSearchParams(mesh)}`), {signal});
    if (!response.ok) throw new Error("missing-room");
    return decodeRoom(await response.arrayBuffer());
}

/**
 * Builds the room of a photo on the queue of ComfyUI and finds the camera that matches the photo.
 * `image` is the value of the image widget. Aborting stops only this job.
 */
export async function buildRoom({api, image, width, height, onProgress, signal}) {
    onProgress(.02, "waitingQueue");
    const model = await chooseModel(api);
    const {prompt, size} = roomPrompt({image, model, width, height});
    const known = await Promise.all(Object.values(prompt).map((node) => nodeDefinition(api, node.class_type)));
    // An older or newer ComfyUI can have other inputs: the ones it does not know are left out.
    Object.values(prompt).forEach((node, index) => {
        const inputs = {...known[index]?.input.required, ...known[index]?.input.optional};
        for (const name of Object.keys(node.inputs)) if (!(name in inputs)) delete node.inputs[name];
    });
    signal.throwIfAborted();
    const response = await api.fetchApi("/prompt", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({client_id: api.clientId, prompt}),
    });
    const queued = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(queued.error?.message || "queue");
    const id = queued.prompt_id;

    let step = null;
    const executing = ({detail}) => {
        const node = typeof detail === "string" ? detail : detail?.node;
        if (!STEPS[node]) return;
        step = node;
        onProgress(...STEPS[node]);
    };
    const progress = ({detail}) => {
        if (detail?.prompt_id !== id || !STEPS[step] || !detail.max) return;
        const [from, message] = STEPS[step], order = Object.values(STEPS).map(([value]) => value);
        const to = order.find((value) => value > from) ?? .86;
        onProgress(from + (to - from) * detail.value / detail.max, message);
    };
    api.addEventListener("executing", executing);
    api.addEventListener("progress", progress);
    let outputs;
    try {
        while (!outputs) {
            await wait(500);
            if (signal.aborted) {
                await stop(api, id);
                signal.throwIfAborted();
            }
            const history = await api.fetchApi(`/history/${id}`);
            const entry = history.ok ? (await history.json())[id] : null;
            if (!entry) continue;
            if (entry.status?.status_str === "error") {
                const failure = entry.status.messages?.find(([name]) => name === "execution_error")?.[1];
                throw new Error(failure?.exception_message?.trim() || "room");
            }
            outputs = entry.outputs ?? {};
        }
    } finally {
        api.removeEventListener("executing", executing);
        api.removeEventListener("progress", progress);
    }
    const file = Object.values(outputs[IDS.save] ?? {}).flat().find((item) => item?.filename);
    if (!file) throw new Error("room");
    const mesh = {path: [file.subfolder, file.filename].filter(Boolean).join("/").replaceAll("\\", "/"), type: file.type ?? "output"};
    onProgress(.88, "loadingRoom");
    const geometry = await loadGeometry({api, mesh, signal}), pose = calibrateRoom(geometry, size);
    if (!pose) throw new Error("room");
    placeRoom(geometry.positions, pose);
    return {...pose, mesh, geometry};
}

/** Takes this job out of the queue, or interrupts it if it is running. Other jobs are left alone. */
async function stop(api, id) {
    const post = (path, body) => api.fetchApi(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    await post("/queue", {delete: [id]}).catch(() => {});
    await post("/interrupt", {prompt_id: id}).catch(() => {});
}
