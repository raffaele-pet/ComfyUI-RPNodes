# ComfyUI RPNodes

Utility nodes for ComfyUI.

- [Image saving](#image-saving)
- [Image sizing and resizing](#image-sizing-and-resizing)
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

The smart image nodes share model presets and default to FLUX.3 Klein. [Preset catalog and sizing conventions](./docs/smart-image-presets.md)

### RP Smart Image Size

Outputs preset dimensions, exact and nominal aspect ratios, and megapixels. For FLUX.3 Klein, `megapixels` passes the selected budget to reference sizing.

### RP Smart Image Resize

Resizes images and masks together. Use the closest model preset automatically or enter dimensions manually. Choose a fit, crop or padding mode for the main output. `resized_image_no_pad` gives a proportional resize before cropping or padding.

### RP Image Minimum 1K

Scales the longer side to at least 1024 px while preserving proportions.

### RP Tile Split & RP Tile Merge

Split fits the image to an overlapping grid of 1024 × 1024 tiles. Send `tiles` through the editor in order, then connect the decoded tiles and the original `tile_context` to Merge. Merge aligns tiles to the source, blends seams, removes padding and can match colors. [Tile wiring and sizing](./docs/tile-editing.md) · [Merge controls](./docs/tile-merge-advanced.md) · [Tiled upscale workflow](./example_workflows/RP%20Tiled%20Upscale.json)

### RP Detail Regions

In **RP Load Image & Detail Regions**, choose **Boxes** and click **Edit detail regions**. Draw a rectangle, move its four corners, and double-click inside it to add an optional subject hint. Save one or more selections. **Mask** also supports painted selections.

**RP Detail Region Crop** outputs one tight square per region and sends the subject hint on a separate text socket. The H3 example uses the square in both picture slots and generates each edit at 16 MP. **RP Detail Region Composite** blends each edit inward from the original selection on top of the merged tiles. Later selections take precedence where they overlap. With an empty selection, the example runs the base tiled workflow.

[H3 tiled upscale with detail regions](./example_workflows/RP%20Tiled%20Upscale%20-%20H3%20Image%20Realism%20%2B%20Detail%20Regions.json)

### RP Masked Region Crop & Paste

In **RP Load Image Regions**, use **Mask** to paint or **Boxes** to draw a rectangle and move its four corners independently. Double-click inside a shape to give it one optional subject description. Crop produces one image per selection, and Paste blends the edit inward from the exact shape. An empty selection runs the regular tiled workflow.

**RP Region Boxes** and **RP Region Prompts** use Qwen-VL grounding and captions to build Ming's JSON prompt. The optional description guides Ming's interpretation of the existing subject. [Masked tiled upscale](./example_workflows/RP%20Tiled%20Upscale%20-%20Masked%20Ming%20Restore.json) · [Ming guided restore](./example_workflows/RP%20Ming%20Guided%20Restore.json)

## Workflow utilities

These nodes act on the open workflow without running the queue.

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

Previews an H.264 MP4. Enable `save_video` to keep it under `ComfyUI/output`.

#### Process a video one frame at a time

Connect `video_stream` directly between the nodes and route `images` through a chain that returns one image per frame at a fixed size. Set preview `fps` to `0` to use the loader rate and enable `keep_source_audio` to keep the source audio. [Streaming workflow](./example_workflows/RP%20Streaming%20Video.json)

## Video conditioning

### RP H3-Keyframes

Adds up to 32 still-image keyframes to MiniMax H3 conditioning and distributes them across the video. Connect the H3 conditioning, video VAE and AV latent.

### RP Selective Video Guides

Tracks subjects to create masks, selective maps or transparent OpenPose guides. In **Edit video selections**, describe a subject, click **Detect** to save an anchor, then choose a guide. Use **Track & preview** to check the result and **Apply selections** to prepare it for the workflow.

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
