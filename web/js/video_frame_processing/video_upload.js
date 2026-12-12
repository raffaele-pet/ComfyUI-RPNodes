import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";


const MIN_PREVIEW_HEIGHT = 120;


function chainCallback(object, property, callback) {
    const original = object?.[property];
    object[property] = function () {
        const result = original?.apply(this, arguments);
        return callback.apply(this, arguments) ?? result;
    };
}


function videoURL({ filename, subfolder = "", type, download_filename }, timestamp) {
    const query = new URLSearchParams({ filename, subfolder, type });
    if (timestamp) query.set("timestamp", timestamp);
    const path = download_filename ? `/rp/video/view/${encodeURIComponent(download_filename)}` : "/view";
    return api.apiURL(`${path}?${query}`);
}


function addVideoPreview(node) {
    const container = document.createElement("div");
    Object.assign(container.style, {
        display: "flex",
        flexDirection: "column",
        width: "100%",
        height: "100%",
        overflow: "hidden",
    });
    const viewport = document.createElement("div");
    Object.assign(viewport.style, { position: "relative", flex: "1", minHeight: "0" });

    const video = document.createElement("video");
    video.controls = true;
    video.loop = true;
    video.playsInline = true;
    video.preload = "metadata";
    Object.assign(video.style, {
        position: "absolute",
        inset: "0",
        width: "100%",
        height: "100%",
        objectFit: "contain",
        display: "block",
    });
    viewport.appendChild(video);

    const download = document.createElement("a");
    download.textContent = "Download MOV with alpha";
    download.style.cssText = "color: var(--input-text, #eaeaea); text-align: center; padding: 4px;";
    download.hidden = true;
    container.append(viewport, download);

    const widget = node.addDOMWidget("rp-video-preview", "preview", container, {
        serialize: false,
        hideOnZoom: false,
        hideInPanel: true,
        getMinHeight: () => MIN_PREVIEW_HEIGHT,
    });
    widget.serialize = false;
    widget.hidden = true;

    node.rpShowOutputVideo = (params, exported) => {
        if (params?.filename) {
            video.src = videoURL(params, Date.now());
        } else {
            video.removeAttribute("src");
        }
        video.load();

        download.hidden = !exported?.filename;
        if (download.hidden) {
            download.removeAttribute("href");
        } else {
            download.href = videoURL(exported);
            download.download = exported.download_filename ?? exported.filename;
        }

        const hidden = !params?.filename;
        if (widget.hidden !== hidden) {
            widget.hidden = hidden;
            if (!hidden) {
                const [, minHeight] = node.computeSize();
                if (node.size[1] < minHeight) node.setSize([node.size[0], minHeight]);
            }
            node.setDirtyCanvas(true, true);
        }
    };
    chainCallback(widget, "onRemove", () => {
        video.removeAttribute("src");
        video.load();
    });
}


function addStreamingVideoUpload(node) {
    const widget = node.widgets?.find((item) => item.name === "video");
    if (!widget) return;
    const picker = document.createElement("input");
    picker.type = "file";
    picker.accept = ".avi,.m2ts,.m4v,.mkv,.mov,.mp4,.mpeg,.mpg,.mts,.webm,.wmv";
    const upload = node.addWidget(
        "button", "choose video to upload", null, () => picker.click(), { serialize: false },
    );
    addVideoPreview(node);

    const updatePreview = () => {
        const parts = String(widget.value ?? "").replaceAll("\\", "/").split("/");
        const filename = parts.pop();
        node.rpShowOutputVideo({ filename, subfolder: parts.join("/"), type: "input" });
    };
    chainCallback(widget, "callback", updatePreview);
    chainCallback(node, "onConfigure", updatePreview);
    queueMicrotask(updatePreview);

    picker.addEventListener("change", async () => {
        const file = picker.files?.[0];
        picker.value = "";
        if (!file) return;

        upload.label = "uploading video…";
        node.setDirtyCanvas(true, true);
        picker.disabled = true;
        try {
            const query = new URLSearchParams({ filename: file.name });
            const response = await api.fetchApi(`/rp/video/upload?${query}`, { method: "POST", body: file });
            if (!response.ok) throw new Error(await response.text());
            const { video } = await response.json();
            const values = widget.options.values;
            if (!values.includes(video)) widget.options.values = [...values, video];
            widget.value = video;
            widget.callback?.(video);
        } catch (error) {
            app.extensionManager.toast.add({ severity: "error", summary: "RP video upload", detail: error.message });
        } finally {
            picker.disabled = false;
            upload.label = undefined;
            node.setDirtyCanvas(true, true);
        }
    });
}


app.registerExtension({
    name: "RPNodes.VideoPreviews",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "RPLoadVideo") {
            chainCallback(nodeType.prototype, "onNodeCreated", function () {
                addStreamingVideoUpload(this);
            });
        }

        if (nodeData.name === "RPPreviewVideo") {
            chainCallback(nodeType.prototype, "onNodeCreated", function () {
                addVideoPreview(this);
            });
            chainCallback(nodeType.prototype, "onExecuted", function (message) {
                const preview = message?.rp_video?.[0];
                if (preview) this.rpShowOutputVideo?.(preview, message?.rp_video_export?.[0]);
            });
        }
    },
});
