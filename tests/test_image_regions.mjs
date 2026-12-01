import assert from "node:assert/strict";
import test from "node:test";

import { annotationAt, imageLocation, loadPixels, migrateBoxPorts, moveRegion, readState, rectangle, resizeRegion, saveRegions } from "../web/js/image_sizing_and_resizing/region_geometry.js";

test("labeled boxes round-trip in pixels and remain attached to their own image", () => {
    const first = imageLocation("instruments\\cockpit.png");
    const second = imageLocation("instruments/cockpit.png [temp]");
    const regions = [
        {x0: 53, y0: 43, x1: 89, y1: 100, annotations: [{x: 0.2, y: 0.7, text: "number 45"}, {x: 0.9, y: 0.1, text: "dial"}]},
        {x0: 65, y0: 49, x1: 85, y1: 90, annotations: [{x: 0, y: 1, text: 'campanile\n«é»'}]},
    ];
    const state = saveRegions(readState(""), first.key, regions, 3029, 1061);
    const restored = readState(JSON.stringify(state));
    assert.deepEqual(loadPixels(restored.images[first.key], 3029, 1061), regions);
    assert.deepEqual(loadPixels(restored.images[second.key], 3029, 1061), []);
    assert.deepEqual(saveRegions(restored, first.key, [], 3029, 1061).images, {});
    assert.deepEqual(loadPixels([{box: [0, 0, 1, 1], label: "old label"}], 20, 10)[0].annotations,
        [{x: 0.5, y: 0.5, text: "old label"}]);
});

test("drawing reverses endpoints and movement and sizing stay inside the image", () => {
    const annotations = [{x: 0.75, y: 0.25, text: "red car"}];
    const region = {...rectangle({x: 18, y: 6}, {x: 10, y: 2}), annotations};
    assert.deepEqual(moveRegion(region, 20, -20, 20, 10), {x0: 12, y0: 0, x1: 20, y1: 4, annotations});
    assert.deepEqual(resizeRegion(region, "se", {x: 5, y: 0}, 20, 10), {x0: 10, y0: 2, x1: 11, y1: 3, annotations});
    assert.deepEqual(annotationAt(region, {x: 16, y: 3}), {x: 0.75, y: 0.25});
    assert.deepEqual(annotationAt(region, {x: 5, y: 8}), {x: 0, y: 1});
});

test("box port names migrate without changing links, slots or saved labels", () => {
    const savedLabels = '{"version":1,"images":{"input/photo.png":[{"box":[0,0,1,1],"label":"number 45"}]}}';
    const root = {
        links: [[7, 1, 2, 2, 0, "RP_MANUAL_REGIONS"]],
        nodes: [
            {id: 1, type: "RPLoadImageRegions", outputs: [{name: "IMAGE"}, {name: "MASK"}, {name: "manual_regions", links: [7]}],
                widgets_values: ["photo.png", "Boxes", savedLabels]},
            {id: 2, type: "RPMaskedRegionCrop", inputs: [{name: "manual_regions", link: 7}],
                outputs: [{name: "selection_bounds", localized_name: "selection_bounds"}, {name: "region_context", links: [8]}]},
            {id: 3, type: "RPMaskedRegionPaste", inputs: [{name: "region_context", link: 8}]},
        ],
        definitions: {subgraphs: [{nodes: [
            {type: "RPRegionBoxes", inputs: [{name: "selection_bounds"}], outputs: [{name: "layout", links: [9]}]},
            {type: "RPRegionPrompts", inputs: [{name: "layouts", link: 9}]},
            {type: "RPTileSplit", outputs: [{name: "layout"}]},
        ]}]},
    };
    const migrated = structuredClone(root);
    migrateBoxPorts(migrated);
    const [loader, crop, paste] = migrated.nodes;
    const [boxes, prompts, tileSplit] = migrated.definitions.subgraphs[0].nodes;
    assert.deepEqual(loader.outputs[2], {name: "manual_boxes", links: [7]});
    assert.deepEqual(loader.widgets_values, root.nodes[0].widgets_values);
    assert.deepEqual(crop.inputs[0], {name: "manual_boxes", link: 7});
    assert.deepEqual(crop.outputs, [{name: "selection_boxes", localized_name: "selection_boxes"}, {name: "box_context", links: [8]}]);
    assert.deepEqual(paste.inputs[0], {name: "box_context", link: 8});
    assert.deepEqual(boxes.inputs[0], {name: "selection_boxes"});
    assert.deepEqual(boxes.outputs[0], {name: "boxes", links: [9]});
    assert.deepEqual(prompts.inputs[0], {name: "boxes", link: 9});
    assert.deepEqual(tileSplit.outputs[0], {name: "layout"});
    assert.deepEqual(migrated.links, root.links);
    const once = structuredClone(migrated);
    migrateBoxPorts(migrated);
    assert.deepEqual(migrated, once);
});
