const NODE = "RPRoomComposer";
/** Outputs of the first versions. The ones after them moved up. */
const REMOVED_OUTPUTS = new Set(["solid_color_image", "grayscale_objects"]);

/** Takes the old outputs out of a saved workflow, so the links of the others stay on the image they had. */
export function migrateRoomComposerOutputs(workflow) {
    for (const node of workflow.nodes ?? []) {
        if (node.type !== NODE || !node.outputs?.some(({name}) => REMOVED_OUTPUTS.has(name))) continue;
        let next = 0;
        const slots = node.outputs.map(({name}) => REMOVED_OUTPUTS.has(name) ? null : next++), gone = new Set();
        for (const list of ["links", "floatingLinks"]) {
            workflow[list] = workflow[list]?.filter((link) => {
                const [id, source, slot] = Array.isArray(link) ? link : [link.id, link.origin_id, link.origin_slot];
                if (source !== node.id) return true;
                if (slots[slot] === null) {
                    gone.add(id);
                    return false;
                }
                if (Array.isArray(link)) link[2] = slots[slot];
                else link.origin_slot = slots[slot];
                return true;
            });
            if (!workflow[list]) delete workflow[list];
        }
        node.outputs = node.outputs.filter(({name}) => !REMOVED_OUTPUTS.has(name));
        node.outputs.forEach((output, slot) => { if ("slot_index" in output) output.slot_index = slot; });
        for (const target of workflow.nodes) for (const input of target.inputs ?? []) if (gone.has(input.link)) input.link = null;
        // In a subgraph a link can also end on one of its own outputs.
        for (const output of workflow.outputs ?? []) if (output.linkIds) output.linkIds = output.linkIds.filter((id) => !gone.has(id));
    }
    for (const graph of workflow.definitions?.subgraphs ?? []) migrateRoomComposerOutputs(graph);
}
