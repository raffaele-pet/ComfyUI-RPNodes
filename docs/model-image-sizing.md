# Model image sizing

**RP Model Image Size** exposes preset dimensions. **RP Model Image Resize** uses the source ratio to calculate dimensions for the selected model and tier. It aligns each edge on the model's grid without selecting a preset ratio or adding crop or padding. The `megapixels` output is the target budget in units of 1024² pixels. The final pixel count is `width × height`.

| Profile | Grid and sizing |
| --- | --- |
| FLUX.3 Klein | 16 px. The resize profile targets dimensions stable across the ComfyUI reference resize and VAE crop. The catalog pairs are derived. [BFL specs](https://docs.bfl.ml/flux_3/flux3_image_klein) · [ComfyUI reference sizing](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_edit_model.py) |
| FLUX.2 Klein | 16 px. The catalog derives sizes from the tier's pixel budget. [BFL model](https://bfl.ai/models/flux-2-klein) · [ComfyUI latent grid](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_flux.py) |
| Krea 2 | 16 px. The resize profile keeps sides within the 2048 px range of the catalog. Four presets are from the demo. [Inference repo](https://github.com/krea-ai/krea-2) · [Demo](https://huggingface.co/spaces/krea/Krea-2/blob/main/app.py) |
| MOSS-Image (Base / SFT) | 16 px. Budgets of 1, 1.5 and 2 MP are recommended. The catalog also includes 0.25 and 4 MP. [User guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md) · [Sizing code](https://github.com/OpenMOSS/MOSS-Image/blob/20f5592077916ec8d439bed7b34d18e45c20d657/gradio_presets.py) |
| Qwen-Image-2.1 | 32 px. The catalog includes seven published 2K presets. The other entries are derived from the tier's square reference. [Model card](https://huggingface.co/Qwen/Qwen-Image-2.1#supported-aspect-ratios) |
| Z-Image-Turbo | 16 px. The catalog includes the demo's dimensions for the 1024, 1280 and 1536 tiers. Additional ratios are derived. [Demo](https://huggingface.co/spaces/Tongyi-MAI/Z-Image-Turbo/blob/main/app.py) |
