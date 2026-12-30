# ComfyUI RPNodes

Utility nodes for ComfyUI.

- [Image saving](#image-saving)
- [Image sizing and resizing](#image-sizing-and-resizing)
- [Room composition](#room-composition)
- [Workflow utilities](#workflow-utilities)
- [Face detection](#face-detection)
- [Image folder processing](#image-folder-processing)
- [Video frame processing](#video-frame-processing)
- [Video conditioning](#video-conditioning)
- [Installation](#installation) · [Example workflow](#example-workflow)

## Image saving

Both nodes support a custom display name and download filename. Right-click the preview and choose **Save Image** to download a PNG.

### RP Preview Image

Shows images with dimensions and aspect ratio. The `images` output passes the batch through.

### RP Image Comparer

Compares two images by wipe, click or side-by-side view. Download either image separately. The `images` output passes through the `image_a` batch.

## Image sizing and resizing

### RP Image Size

Calculates width and height from an aspect ratio, megapixels and a pixel-grid multiple. Also returns the actual aspect ratio and the selected megapixel budget.

### RP Model Image Size

Selects a model, resolution tier and canvas preset. Returns dimensions, aspect ratios and the target megapixel budget.

### RP Image Resize

Resizes an image and optional mask together. Set dimensions directly, choose an aspect ratio and megapixels, or size by factor, side length, pixel count or reference. Returns the image, final width and height, and mask. `multiple` rounds to the nearest grid size (`2` by default for even dimensions, `1` for exact sizes). [Example workflow](./example_workflows/RP%20Resize%20Image.json)

`scale to multiple` rounds down and crops to fit while preserving proportions. `stretch to multiple` rounds down and stretches to fit, matching the native resize used before Ideogram 4.6 Snapback.

### RP Model Image Resize

Resizes an image and optional mask to the selected model's pixel budget and grid using the source aspect ratio. Grid alignment can change the final area. [Model sizing details](./docs/model-image-sizing.md)

### RP Image Minimum 1K

Scales the longer side to at least 1024 px while preserving proportions.

### RP Tile Split & RP Tile Merge

Split fits the image to an overlapping grid of 1024 × 1024 tiles. Send `tiles` through the editor in order, then connect the decoded tiles and the original `tile_context` to Merge. Merge aligns tiles to the source, blends seams, removes padding and can match colors. [Tile wiring and sizing](./docs/tile-editing.md) · [Merge controls](./docs/tile-merge-advanced.md) · [Tiled upscale workflow](./example_workflows/RP%20Tiled%20Upscale.json)

### RP Detail Regions

**RP Load Image & Detail Regions**, **RP Detail Region Crop**, **RP Detail Region Composite**, **RP Region Details**, and **RP Region Prompts** were built for detail-region restoration. They cover labeled selections, cropping, feathered compositing, and regional prompting. [H3 detail-region workflow](./example_workflows/RP%20Tiled%20Upscale%20-%20H3%20Image%20Realism%20%2B%20Detail%20Regions.json) · [Ming detail-region workflow](./example_workflows/RP%20Tiled%20Upscale%20-%20Masked%20Ming%20Restore.json)

## Room composition

### RP Room Composer

Builds a 3D room from a photo with MoGe. Click **Open room editor** to place 3D models with real measures, then drag materials onto their parts: 95 are included, and you can add your own images and solid colors. Textures follow the shape of each part without UVs, and every use of a material has its own scale, rotation, offset and blending.

Returns the photo with the textured objects and their mask, at 4 MP or at the size of the photo, plus one 1024 × 1024 reference for each material. Requires the native MoGe nodes and a model in `ComfyUI/models/geometry_estimation`. [Room editor guide](./docs/room-composer.md)

## Workflow utilities

### RP GPU Cleanup

Place once without wires. Unloads models and releases unused GPU memory after the workflow. Keeps previews and the node cache. Logs free VRAM on CUDA.

### RP Bypasser

Bypasses or enables connected nodes individually or all at once.

### RP Groups Muter

Mutes or enables workflow groups individually or in bulk. Properties control nested groups, filtering and sorting.

### RP Fix Workflow

Repairs broken links and invalid references, including in subgraphs. **Fix workflow and save** also overwrites the current saved workflow.

### RP Import Workflow

Adds saved workflows, JSON files or open tabs to the current canvas. **Import open tab** includes unsaved changes. Supports workflow JSON v0.4 and v1. [Based on comfyui-workflow-merger](https://github.com/raffaele-pet/comfyui-workflow-merger)

## Face detection

### RP Face Detection

Returns face crops, bounding boxes and masks with adjustable crop geometry and edge padding. Use KJNodes **BatchUncrop** to place processed crops back at their original coordinates.

Requires ComfyUI Impact Pack, Impact Subpack and a detector such as `bbox/face_yolov8m.pt`. Set `face_count_policy` to `single_or_skip` and wire `skip_reason` to the folder saver to skip images with zero or multiple faces.

## Image folder processing

Connect `flow` and `image_context` from the loader to the loop saver. Relative paths use `ComfyUI/input` and `ComfyUI/output`.

### RP Load Images from Folder

Loads images one at a time in natural filename order and provides the current image, mask and context.

### RP Save Images to Folder

Saves one result per input with its original filename and format, then advances the loop. `on_error=skip_image` skips invalid results and save errors. `clear_output_folder` deletes supported images from the destination before the run.

### RP Save Image to Folder (No Loop)

Saves an intermediate result and passes the image to the next node without advancing the loop.

## Video frame processing

### RP Load Video

Loads sampled video frames as an `IMAGE` batch, with frame rate and count. Set the output rate, frame range or dimensions in the loader.

### RP Preview Video

Previews an H.264 MP4 by default. To export transparency, connect an RGBA
`IMAGE` to `images` and select **MOV (ProRes 4444 + Alpha)** in
`output_format`. **Join Image with Alpha** can combine a frame and a mask
into an RGBA image. The MOV retains the alpha channel and the node plays a
checkerboard preview with a link to download the MOV. Enable `save_video`
to keep the selected format under `ComfyUI/output`.

The browser's **Save video as** menu and the MOV download use the basename
from `filename_prefix` and add the extension for the file being downloaded.

#### Process a video one frame at a time

Connect `video_stream` directly between the nodes and route `images` through a chain that returns one image per frame at a fixed size. Set preview `fps` to `0` to use the loader rate and enable `keep_source_audio` to keep the source audio. [Streaming workflow](./example_workflows/RP%20Streaming%20Video.json)

## Video conditioning

### RP H3-Keyframes

Adds up to 32 still-image keyframes to MiniMax H3 conditioning and distributes them across the video. Connect the H3 conditioning, video VAE and AV latent.

### RP Selective Video Guides

In **Edit video selections**, describe a subject and click **Detect**. The selection itself is the default color overlay. Open the color swatch to adjust opacity (75% for new selections), or choose Depth, Canny or a transparent OpenPose guide.

- **Track & preview** tracks the anchors and prepares playback. Pause on a frame to refine it.
- Use **Add selection** for another subject or a missing detail. Use the pencil and eraser on the active card, with the arrows to undo or redo strokes on that frame. Matching colors and opacity blend only once where masks overlap.
- **Apply selections** keeps the existing track and adds corrections on their individual frames. To propagate corrections, use **Track & preview** again before applying. Applying without a previous track starts the initial tracking pass.

`video` carries the map guides over the source with audio. Use `MASK` for the selected regions, `mask_video` to save them as video, or `frames_transparent_guide` for RGBA OpenPose frames.

Requires native SAM 3.1 and `sam3.1_multiplex_fp16.safetensors` in `ComfyUI/models/checkpoints`. Depth and OpenPose also require `comfyui_controlnet_aux` with Depth Anything V2 Large or OpenPose weights. [SAM checkpoint](https://huggingface.co/Comfy-Org/sam3.1/tree/main/checkpoints) · [ControlNet preprocessors](https://github.com/Fannovel16/comfyui_controlnet_aux) · [Pika selective-depth workflow](./example_workflows/Pika%20H3%20Flex%20-%20Reference%20to%20Video%20Restoration%20%28Selective%20Depth%29.json)

### RP Save Transparent Video

Exports ProRes 4444 MOV with alpha and shows a checkerboard preview. Connect `frames_transparent_guide` to `frames` and `video_info` to keep the loaded frame rate.

## Installation

Run these commands from `ComfyUI/custom_nodes`, using ComfyUI's Python environment. Restart ComfyUI and refresh the browser.

```bash
git clone https://github.com/raffaele-pet/ComfyUI-RPNodes.git
python -m pip install -r ComfyUI-RPNodes/requirements.txt
```

## Example workflow

Open the all-nodes workflow in ComfyUI. Each group has English and Italian notes. Choose the files and models for the groups you want to run. [RP_All_Nodes_Examples.json](./example_workflows/RP_All_Nodes_Examples.json)
