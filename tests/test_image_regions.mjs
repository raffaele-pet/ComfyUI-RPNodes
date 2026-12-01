import assert from "node:assert/strict";
import test from "node:test";

import { imageLocation, loadPixels, moveRegion, readState, rectangle, resizeRegion, saveRegions } from "../web/js/image_sizing_and_resizing/region_geometry.js";

test("labeled boxes round-trip in pixels and remain attached to their own image", () => {
    const first = imageLocation("instruments\\cockpit.png");
    const second = imageLocation("instruments/cockpit.png [temp]");
    const regions = [
        {x0: 53, y0: 43, x1: 89, y1: 100, label: "number 45"},
        {x0: 65, y0: 49, x1: 85, y1: 90, label: 'campanile\n«é»'},
    ];
    const state = saveRegions(readState(""), first.key, regions, 3029, 1061);
    const restored = readState(JSON.stringify(state));
    assert.deepEqual(loadPixels(restored.images[first.key], 3029, 1061), regions);
    assert.deepEqual(loadPixels(restored.images[second.key], 3029, 1061), []);
    assert.deepEqual(saveRegions(restored, first.key, [], 3029, 1061).images, {});
});

test("drawing reverses endpoints and movement and sizing stay inside the image", () => {
    const region = {...rectangle({x: 18, y: 6}, {x: 10, y: 2}), label: "red car"};
    assert.deepEqual(moveRegion(region, 20, -20, 20, 10), {x0: 12, y0: 0, x1: 20, y1: 4, label: "red car"});
    assert.deepEqual(resizeRegion(region, "se", {x: 5, y: 0}, 20, 10), {x0: 10, y0: 2, x1: 11, y1: 3, label: "red car"});
});
