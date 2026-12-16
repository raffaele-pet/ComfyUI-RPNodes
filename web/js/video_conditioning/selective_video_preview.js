import { api } from "/scripts/api.js";
import { applyPatch } from "./selection_brush.js";

const route = "/rp/selective-video";
export const colors = ["#1678ff", "#ff6d32", "#58d58c", "#ec56ad", "#ffd650", "#9c83ff"];
export const defaultExpansion = 10;
export const checkerboard = "repeating-conic-gradient(#333 0% 25%, #222 0% 50%) 0 / 16px 16px";

export function videoURL({ filename, type, subfolder = "" }) {
    return api.apiURL(`/view?${new URLSearchParams({ filename, type, subfolder })}`);
}

export function sourceVideoURL(video) {
    const parts = video.replaceAll("\\", "/").split("/");
    return videoURL({ filename: parts.pop(), subfolder: parts.join("/"), type: "input" });
}

export async function request(path, options) {
    const response = await api.fetchApi(route + path, options);
    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        const failure = new Error(error.error || `ComfyUI returned HTTP ${response.status}.`);
        failure.status = response.status;
        throw failure;
    }
    return response;
}

export async function post(path, payload, signal) {
    const response = await request(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
    });
    return response.json();
}

export async function previewJob(path, payload, signal) {
    let query;
    try {
        const started = await post(path, payload, signal);
        if (started.done) return started;
        query = new URLSearchParams({ job: started.job });
        while (!signal.aborted) {
            const response = await request(`/track-status?${query}`, { signal, cache: "no-store" });
            const result = await response.json();
            if (result.done) {
                if (result.error) throw new Error(result.error);
                return result;
            }
            await new Promise((resolve) => setTimeout(resolve, 450));
        }
        signal.throwIfAborted();
    } finally {
        if (signal.aborted && query) {
            request(`/track?${query}`, { method: "DELETE", keepalive: true }).catch(() => {});
        }
    }
}

function maskBytes(encoded) {
    return Uint8Array.fromBase64?.(encoded) ?? Uint8Array.from(atob(encoded), (byte) => byte.charCodeAt(0));
}

export function decodeMask(encoded) {
    return createImageBitmap(new Blob([maskBytes(encoded)], { type: "image/png" }));
}

function spreadMask(context, radius, horizontal) {
    const canvas = context.canvas;
    for (let step = 1; radius > 0; step *= 2) {
        const offset = Math.min(radius, step);
        const x = horizontal ? offset : 0;
        const y = horizontal ? 0 : offset;
        context.drawImage(canvas, -x, -y);
        context.drawImage(canvas, x, y);
        radius -= offset;
    }
}

function fillMaskHoles(context, work) {
    const { width, height } = context.canvas;
    const image = context.getImageData(0, 0, width, height);
    const rgba = image.data;
    const { visited, queue } = work;
    visited.fill(0);
    let head = 0;
    let tail = 0;
    function enqueue(index) {
        if (!visited[index] && rgba[index * 4 + 3] < 128) {
            visited[index] = 1;
            queue[tail++] = index;
        }
    }
    for (let x = 0; x < width; x += 1) {
        enqueue(x);
        enqueue(width * (height - 1) + x);
    }
    for (let y = 0; y < height; y += 1) {
        enqueue(y * width);
        enqueue(y * width + width - 1);
    }
    while (head < tail) {
        const index = queue[head++];
        const x = index % width;
        if (x > 0) enqueue(index - 1);
        if (x + 1 < width) enqueue(index + 1);
        if (index >= width) enqueue(index - width);
        if (index + width < visited.length) enqueue(index + width);
    }
    let changed = false;
    for (let index = 0; index < visited.length; index += 1) {
        const offset = index * 4;
        if (!visited[index] && rgba[offset + 3] < 128) {
            rgba.fill(255, offset, offset + 4);
            changed = true;
        }
    }
    if (changed) context.putImageData(image, 0, 0);
}

export function createPainter(canvas) {
    const context = canvas.getContext("2d");
    const scratch = document.createElement("canvas");
    const tint = scratch.getContext("2d", { willReadFrequently: true });
    let work;

    return (photo, overlays, onMask) => {
        const { width, height } = photo;
        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }
        if (scratch.width !== width || scratch.height !== height) {
            scratch.width = width;
            scratch.height = height;
            work = null;
        }

        context.globalCompositeOperation = "copy";
        context.drawImage(photo, 0, 0, width, height);
        context.globalCompositeOperation = "source-over";
        const tinted = new Map();
        for (const overlay of overlays) {
            const { bitmaps, color, opacity, radius = 0, fillHoles = false } = overlay;
            if (!bitmaps.length && !overlay.patch) continue;
            tint.clearRect(0, 0, width, height);
            for (const bitmap of bitmaps) tint.drawImage(bitmap, 0, 0, width, height);
            if (fillHoles) {
                work ??= { visited: new Uint8Array(width * height), queue: new Int32Array(width * height) };
                fillMaskHoles(tint, work);
            }
            spreadMask(tint, radius, true);
            spreadMask(tint, radius, false);
            applyPatch(tint, overlay.patch);
            onMask?.(overlay, scratch);
            const key = color.toLowerCase() + opacity;
            if (overlays.some((other) => other !== overlay && other.color.toLowerCase() + other.opacity === key)) {
                if (!tinted.has(key)) {
                    const union = document.createElement("canvas");
                    union.width = width;
                    union.height = height;
                    tinted.set(key, union);
                }
                const union = tinted.get(key);
                tint.globalCompositeOperation = "destination-out";
                tint.drawImage(union, 0, 0);
                union.getContext("2d").drawImage(scratch, 0, 0);
            }
            tint.globalCompositeOperation = "source-in";
            tint.fillStyle = color;
            tint.fillRect(0, 0, width, height);
            tint.globalCompositeOperation = "source-over";
            context.globalAlpha = opacity;
            context.drawImage(scratch, 0, 0);
        }
        context.globalAlpha = 1;
    };
}

export async function loadGroupOverlays(groups, frame, tracked, scale, readAnchor) {
    return Promise.all(groups.map(async (group, index) => {
        const owned = [];
        const load = async (encoded) => {
            const bitmap = await decodeMask(encoded).catch(() => null);
            if (bitmap) owned.push(bitmap);
            return bitmap;
        };
        const brush = group.parts.findLast((part) => part.frame === frame && part.brush);
        const patch = brush ? await (readAnchor ?? load)(brush.brush) : null;
        const bitmaps = await Promise.all([
            ...group.parts.filter((part) => part.frame === frame && !part.brush && (part.preview || part.seed))
                .map((part) => (readAnchor ?? load)(part.seed ?? part.preview)),
            tracked[index] ? load(tracked[index]) : null,
        ]);
        return {
            patch, bitmaps: bitmaps.filter(Boolean),
            color: group.color ?? colors[0],
            preprocessor: group.preprocessor,
            opacity: group.segmentation_opacity ?? 0.75,
            radius: Math.round((group.expand ?? defaultExpansion) * scale),
            fillHoles: group.fill_holes ?? true,
            owned,
        };
    }));
}

export function releaseOverlays(overlays) {
    for (const { owned } of overlays) for (const bitmap of owned) bitmap.close();
}

export async function loadPhoto(video, frame, signal) {
    const query = new URLSearchParams({ video, frame });
    const response = await request(`/frame?${query}`, { signal });
    return createImageBitmap(await response.blob());
}

export async function loadTrackedMasks(ticket, frame, signal) {
    const query = new URLSearchParams({ ticket, frame });
    const response = await request(`/track-frame?${query}`, { signal });
    return (await response.json()).masks;
}

// While edits are pending, play the source with a short rolling buffer of masks.
// No full-video encode or SAM pass is required to review local corrections.
export function liveSelectionPlayer(player, groups, ticket, slots, sourceWidth, count, signal, report) {
    const visible = groups.filter(({ parts }) => parts.length);
    const canvas = document.createElement("canvas");
    canvas.style.pointerEvents = "none";
    player.after(canvas);
    const blank = document.createElement("canvas");
    const paint = createPainter(canvas);
    const pending = new Map();
    const ready = new Map();
    let current = -1;
    let last = -1;
    let failed = false;

    function preload(frame) {
        for (let i = 0; i < Math.min(8, count); i++) {
            const index = (frame + i) % count;
            if (pending.has(index) || ready.has(index) || pending.size >= 8) continue;
            const request = ticket ? loadTrackedMasks(ticket, index, signal) : Promise.resolve([]);
            pending.set(index, request);
            request.then((masks) => {
                if (signal.aborted) return;
                ready.set(index, masks);
                if (ready.size > 24) ready.delete(ready.keys().next().value);
                if (current === index) display(index);
            }).catch((error) => {
                if (!signal.aborted && !failed) report(error);
                failed = true;
            }).finally(() => pending.delete(index));
        }
    }

    async function display(frame) {
        current = frame;
        if (last === frame || !player.videoWidth) return;
        preload(frame);
        if (!ready.has(frame)) return;
        last = frame;
        const width = Math.min(640, player.videoWidth);
        const height = Math.round(width * player.videoHeight / player.videoWidth);
        if (blank.width !== width || blank.height !== height) {
            blank.width = width;
            blank.height = height;
        }
        const masks = ready.get(frame);
        const tracked = visible.map((group) => masks[slots.get(group)]);
        const overlays = await loadGroupOverlays(visible, frame, tracked, width / sourceWidth);
        try {
            if (!signal.aborted && current === frame) paint(blank, overlays);
        } finally {
            releaseOverlays(overlays);
        }
    }
    return { preload, display, close: () => canvas.remove() };
}

export function attachNativePreview(node, setStatus) {
    let key = null;
    let controller;
    let target;
    let replaced;
    const observer = new MutationObserver(show);

    function restore() {
        if (!replaced) return;
        const { player, original, url, background } = replaced;
        replaced = null;
        player.style.background = background;
        if (player.getAttribute("src") !== url) return;
        player.pause();
        if (original) player.setAttribute("src", original);
        else player.removeAttribute("src");
    }

    function show() {
        const player = node.videoContainer?.querySelector("video");
        if (!target || !player || player.getAttribute("src") === target.url) return;
        const { url, time, transparent } = target;
        if (replaced && replaced.player !== player) restore();
        replaced = { player, original: player.getAttribute("src"), url, background: player.style.background };
        if (transparent) player.style.background = checkerboard;
        player.addEventListener("loadedmetadata", () => {
            if (player.getAttribute("src") === url) player.currentTime = time;
        }, { once: true, signal: controller.signal });
        player.addEventListener("error", () => {
            if (player.getAttribute("src") !== url) return;
            target = null;
            restore();
            setStatus("Preview expired or unavailable. Apply selections to rebuild it.");
        }, { once: true, signal: controller.signal });
        player.pause();
        player.setAttribute("src", url);
    }

    let container;
    function watch(element) {
        if (!element || element === container) return;
        observer.disconnect();
        container = element;
        observer.observe(container, { childList: true, subtree: true, attributes: true, attributeFilter: ["src"] });
        show();
    }

    const addDOMWidget = node.addDOMWidget;
    node.addDOMWidget = function (name, type, element, ...args) {
        const widget = addDOMWidget.call(this, name, type, element, ...args);
        if (name === "video-preview") watch(element);
        return widget;
    };
    watch(node.videoContainer);

    return {
        async update(video, groups, preview) {
            watch(node.videoContainer);
            const asset = preview?.asset;
            const nextKey = asset?.filename ? JSON.stringify([video, asset])
                : preview?.ticket ? JSON.stringify([video, groups, preview]) : null;
            if (nextKey === key) return;
            key = nextKey;
            controller?.abort();
            target = null;
            restore();
            if (!key) {
                setStatus("");
                return;
            }

            controller = new AbortController();
            const { signal } = controller;
            if (asset?.filename) {
                target = { url: videoURL(asset), time: asset.time, transparent: asset.transparent };
                show();
                setStatus("");
                return;
            }
            setStatus("Preparing preview…");
            try {
                const result = await previewJob("/preview-video", { video, groups, ...preview }, signal);
                if (signal.aborted) return;
                target = { url: videoURL(result.video), time: result.video.time };
                show();
                setStatus("");
            } catch (error) {
                if (!signal.aborted) setStatus(error.message);
            }
        },
        disconnect() {
            controller?.abort();
            observer.disconnect();
            key = target = null;
            container = null;
            restore();
        },
    };
}
