# RP Room Composer

Places 3D models in the photo of a room, dresses them with materials and returns the images an editing model needs to turn the scene into a photograph.

## Requirements

A ComfyUI version with the native MoGe nodes, and a MoGe model in `ComfyUI/models/geometry_estimation`, such as `moge_2_vitl_normal_fp16.safetensors`. The room is built once for each photo, when you ask for it.

## Use

1. Choose the photo of the room in the node, or drop it there. The node shows it at once, like **Load Image**, with its size and aspect ratio below.
2. Click **Open room editor**, then **Create 3D room**. MoGe turns the photo into a 3D room. A saved scene opens with its room.
3. Import a 3D model with **Import**, or drop its files on the photo. For OBJ and GLTF, choose the MTL, BIN and texture files together with the model.
4. Drag the object on the floor. Rotate and resize it with the tools on the left, or type its real size.
5. Drag a material onto a part of the object. The part shows it before you release. Hold `Shift` to dress the whole object.
6. [Fit the texture](#fit-the-texture) to the part, or change the color if the material is a solid color.
7. Click **Save**. The node shows the scene and one output for each material.

You can drag the same material as many times as you like. Each time it becomes a new node next to the object, with its own settings and a cable to the parts that wear it:

- Click a node, or a part of the object, to see the settings of its texture.
- Drag the node onto another part to connect that one too, with the same settings.
- Drag the end of a cable to another part to move it there. Release it away from the object to disconnect it.
- Press `Backspace` (`←`) to remove the texture of the part you clicked, or of all the parts of the node you clicked. They take back their original material.

You can also click a material and then the part, or open the **Parts** list for the ones you cannot see. A node with more than four parts has a single cable, plus one for the part you clicked.

**Measure the room** sets the real scale: draw a line on something you know the length of, such as a door, and type its length. Without a measure the room keeps the scale estimated by MoGe.

Drag an empty point to look around the room. The saved images always use the point of view of the photo.

| Key | Action |
| --- | --- |
| `W` `E` `R` | Move, rotate, resize |
| `M` `G` `S` | Measure, floor grid, snap to steps. Hold `Shift` to snap for one gesture |
| `Ctrl+Z` `Ctrl+Shift+Z` | Undo, redo |
| `Shift` while dragging a material | Dress the whole object |
| `Enter` on a material | Dress the whole selected object |
| `Backspace` | Remove the texture of the chosen part or node |
| `Delete` | Remove the selected object, or the texture of the node with the keyboard focus |
| `Esc` | Drop the cable in your hand |

## Fit the texture

Textures do not need the UVs of the model. Each piece gets the way to wrap that suits its shape: straight pieces take the texture from their three sides, aligned with the piece when it leans, and round ones, such as legs, rolls and table tops, take it around their axis. The controls adjust the result:

| Control | Effect |
| --- | --- |
| **Scale** | Size of the pattern |
| **Rotation** | Turns the texture on every side |
| **By axis** | Turns it only on the sides that face X, Y or Z, the axes of the piece. Around an upright leg use X or Z, and Y for its ends |
| **Offset** | Moves the texture along an axis, in centimeters |
| **Blending** | How softly the sides meet: sharp at 0%, soft at 100% |

Drag the numbers sideways to change them, or click to type. Hold `Shift` for steps of 15° and 5 cm.

## Outputs

| Output | Content |
| --- | --- |
| `rough_image` | The photo with the textured objects, as in the editor |
| `object_mask` | Silhouette of the objects |
| One for each material | 1024 × 1024 sample, as a reference for the editing model. A solid color fills it |

`output_size` sets the size of the first two, always with the proportions of the photo:

- **4 MP** (default) gives 2048 × 2048 pixels, or as many in the proportions of the photo. The 3D objects are drawn at this size, so they keep every detail of their shape and texture. Only the photo is enlarged. A photo over 4 MP gets objects drawn at its own size, then both are reduced.
- **Original** keeps the size of the photo.

You can change it at any time, without saving the scene again.

Workflows saved with the earlier `solid_color_image` and `grayscale_objects` outputs open without them. The other links stay as they were. Workflows saved without `output_size` open with 4 MP.

A material output is named after its material. A material used many times still has a single output, with the scale and rotation of the use that covers the most surface; with the same surface, the one applied first. A material keeps its output, with its links, while others come and go; a material that replaces another takes its output. Parts that keep their original material have no output. A scene can have up to 20 material outputs.

## Materials

The node includes 95 materials: fabric, velvet, leather, wood, stone, metal, plastic, glass and ceramic. The first two tiles add your own, available in every workflow of the same ComfyUI user:

- **Add your own image** takes a JPG, PNG or WebP file. You can also drop the file from a folder straight onto a part. Images that do not repeat are blended at the borders.
- **Add a solid color** takes any color. The room lights it like the other materials, and you can change it on the object.

The pencil on one of your materials renames it or removes it. The new name also reaches the scenes that use it the next time you open them in the editor, and the outputs of the node when you save.

## Files

The scene is saved in the workflow. Each photo keeps its own room and positions, so you can change photo and come back.

| Folder | Content |
| --- | --- |
| `ComfyUI/input/rp_room_composer` | Imported models, your materials and the drawings of the saved scenes |
| `ComfyUI/output/rp_room_composer` | 3D rooms built by MoGe |

Keep both folders if you want to edit a scene again. To open a workflow on another computer, copy them too.

## Credits

The editor uses [three.js](https://threejs.org) 0.185.1, included with its [MIT license](../room_composer/editor/vendor/three-LICENSE.txt). The images of the included materials were generated with Z-Image Turbo.
