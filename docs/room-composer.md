# RP Room Composer

Places 3D models in the photo of a room, dresses them with materials and returns the images an editing model needs to turn the scene into a photograph.

## Requirements

A ComfyUI version with the native MoGe nodes, and a MoGe model in `ComfyUI/models/geometry_estimation`, such as `moge_2_vitl_normal_fp16.safetensors`. The room is built once for each photo, when you ask for it.

## Use

1. Choose the photo of the room in the node, or drop it there. The node shows it at once, like **Load Image**.
2. Click **Open room editor**, then **Create 3D room**. MoGe turns the photo into a 3D room. A saved scene opens with its room.
3. Import a 3D model with **Import**, or drop its files on the photo. For OBJ and GLTF, choose the MTL, BIN and texture files together with the model.
4. Drag the object on the floor. Rotate and resize it with the tools on the left, or type its real size.
5. Drag a material onto a part of the object. The part shows it before you release. Hold `Shift` to dress the whole object.
6. Set scale and rotation of the texture, and a solid color if you need one.
7. Click **Save**. The node shows the scene and one output for each material.

Every material of the selected object is a node next to it, with a cable to the parts that wear it:

- Click the node to see the settings of its material.
- Drag the node onto another part to connect that one too, with the same scale and rotation.
- Drag the end of a cable to another part to move it there. Release it away from the object to disconnect it: the part takes back its original material.

You can also click a material and then the part, or use the list of the parts for the ones you cannot see. A material on more than four parts has a single cable.

**Measure the room** sets the real scale: draw a line on something you know the length of, such as a door, and type its length. Without a measure the room keeps the scale estimated by MoGe.

Drag an empty point to look around the room. The saved images always use the point of view of the photo.

| Key | Action |
| --- | --- |
| `W` `E` `R` | Move, rotate, resize |
| `M` `G` `S` | Measure, floor grid, snap to steps. Hold `Shift` to snap for one gesture |
| `Ctrl+Z` `Ctrl+Shift+Z` | Undo, redo |
| `Shift` while dragging a material | Dress the whole object |
| `Enter` on a material | Dress the whole selected object |
| `Delete` on a node | Disconnect its material |
| `Esc` | Drop the cable in your hand |

## Outputs

| Output | Content |
| --- | --- |
| `rough_image` | The photo with the textured objects, as in the editor |
| `solid_color_image` | The same image, with the solid color over the materials that have one |
| `grayscale_objects` | Only the visible part of the textured objects, in shades of gray on white. As a conditioning image, the white leaves the rest of the photo open to editing |
| `object_mask` | Silhouette of the objects |
| One for each material | 1024 × 1024 sample, with the scale and rotation chosen on the object |

The first four have the size of the photo. To work at another size, resize them with a node of your choice after this one.

A material output is named after its material. The same material with two different scales or rotations has two outputs. A material keeps its output, with its links, while others come and go; a material that replaces another takes its output. Parts that keep their original material have no output. A scene can have up to 20 material outputs.

**Solid color** covers a texture with the color you choose. Opacity is 100% by default; lower it to let the texture show through. The room lights the color like any other material. Compare the two images in the editor with **Materials** and **Solid color** at the top.

## Materials

The node includes 95 materials: fabric, velvet, leather, wood, stone, metal, plastic, glass and ceramic. **Add your own image** adds a JPG, PNG or WebP file to your materials, available in every workflow of the same ComfyUI user. You can also drop the file from a folder straight onto a part. Images that do not repeat are blended at the borders.

## Files

The scene is saved in the workflow. Each photo keeps its own room and positions, so you can change photo and come back.

| Folder | Content |
| --- | --- |
| `ComfyUI/input/rp_room_composer` | Imported models, your materials and the drawings of the saved scenes |
| `ComfyUI/output/rp_room_composer` | 3D rooms built by MoGe |

Keep both folders if you want to edit a scene again. To open a workflow on another computer, copy them too.

## Credits

The editor uses [three.js](https://threejs.org) 0.185.1, included with its [MIT license](../room_composer/editor/vendor/three-LICENSE.txt). The images of the included materials were generated with Z-Image Turbo.
