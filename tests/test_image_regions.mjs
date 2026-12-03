import assert from "node:assert/strict";
import test from "node:test";

import { bounds, containsPoint, imageLocation, loadPixels, migrateRegionNodes, moveCorner, moveRegion, readState, rectangle, saveRegions } from "../web/js/image_sizing_and_resizing/region_geometry.js";

test("labeled boxes round-trip in pixels and remain attached to their own image", () => {
    const first = imageLocation("instruments\\cockpit.png");
    const second = imageLocation("instruments/cockpit.png [temp]");
    const regions = [
        {points: [{x: 53, y: 48}, {x: 89, y: 43}, {x: 95, y: 100}, {x: 50, y: 96}], label: "number 45"},
        {points: rectangle({x: 65, y: 49}, {x: 85, y: 90}), label: 'campanile\n«é»'},
    ];
    const state = saveRegions(readState(""), first.key, regions, 3029, 1061);
    const restored = readState(JSON.stringify(state));
    assert.deepEqual(loadPixels(restored.images[first.key], 3029, 1061), regions);
    assert.deepEqual(loadPixels(restored.images[second.key], 3029, 1061), []);
    assert.deepEqual(saveRegions(restored, first.key, [], 3029, 1061).images, {});
});

test("one handle changes one corner and selection follows the polygon", () => {
    const region = {points: rectangle({x: 18, y: 6}, {x: 10, y: 2}), label: "red car"};
    assert.deepEqual(bounds(moveRegion(region, 20, -20, 20, 10).points), {x0: 12, y0: 0, x1: 20, y1: 4});
    const skewed = moveCorner(region, 1, {x: 16, y: 3});
    assert.deepEqual(skewed.points, [region.points[0], {x: 16, y: 3}, ...region.points.slice(2)]);
    assert.equal(containsPoint(skewed.points, {x: 17, y: 2.5}), false);
    assert.equal(containsPoint(skewed.points, {x: 15, y: 4}), true);
    assert.equal(moveCorner(region, 1, {x: 19, y: 8}), null);
});

test("legacy rectangles and single annotations migrate without guessing a label from multiple notes", () => {
    const box = [.1, .2, .5, .6];
    const [labeled, ambiguous] = loadPixels([
        {box, annotations: [{text: "panel"}]},
        {box, annotations: [{text: "panel"}, {text: "dial"}]},
    ], 100, 100);
    assert.deepEqual(labeled.points, rectangle({x: 10, y: 20}, {x: 50, y: 60}));
    assert.equal(labeled.label, "panel");
    assert.equal(ambiguous.label, "");
});

test("region terminology migrates without changing links, slots or saved labels", () => {
    const savedLabels = '{"version":1,"images":{"input/photo.png":[{"box":[0,0,1,1],"label":"number 45"}]}}';
    const root = {
        links: [[7, 1, 2, 2, 0, "RP_MANUAL_REGIONS"]],
        nodes: [
            {id: 1, type: "RPDetailRegionLoader",
                widgets_values: ["photo.png", "Boxes", savedLabels],
                widgets_values_named: {image: "photo.png", region_tool: "Boxes", detail_region_data: savedLabels}},
        ],
        definitions: {subgraphs: [{nodes: [
            {type: "RPRegionBoxes", title: "RP Region Boxes", properties: {"Node name for S&R": "RPRegionBoxes"},
                inputs: [{name: "selection_boxes"}, {name: "max_boxes", widget: {name: "max_boxes"}}],
                outputs: [{name: "boxes", localized_name: "boxes", links: [9]}],
                widgets_values: [7], widgets_values_named: {max_boxes: 7}},
            {type: "RPRegionPrompts", inputs: [{name: "layouts", link: 9}]},
            {type: "RPTileSplit", outputs: [{name: "layout"}]},
        ]}]},
    };
    const migrated = structuredClone(root);
    migrateRegionNodes(migrated);
    const [loader] = migrated.nodes;
    const [details, prompts, tileSplit] = migrated.definitions.subgraphs[0].nodes;
    assert.deepEqual(loader.widgets_values, ["photo.png", "Regions", savedLabels]);
    assert.deepEqual(loader.widgets_values_named, {image: "photo.png", region_tool: "Regions", detail_region_data: savedLabels});
    assert.equal(details.type, "RPRegionDetails");
    assert.equal(details.title, "RP Region Details");
    assert.deepEqual(details.properties, {"Node name for S&R": "RPRegionDetails"});
    assert.deepEqual(details.inputs, [{name: "selection_bounds"}, {name: "max_regions", widget: {name: "max_regions"}}]);
    assert.deepEqual(details.outputs[0], {name: "region_layout", localized_name: "region_layout", links: [9]});
    assert.deepEqual(details.widgets_values_named, {max_regions: 7});
    assert.deepEqual(prompts.inputs[0], {name: "region_layout", link: 9});
    assert.deepEqual(tileSplit.outputs[0], {name: "layout"});
    assert.deepEqual(migrated.links, root.links);
    const once = structuredClone(migrated);
    migrateRegionNodes(migrated);
    assert.deepEqual(migrated, once);
});
