import { app } from "/scripts/app.js";

const NODE = "RPImageResize";
const OLD_NODE = "RPResizeImage";
const TITLE = "RP Image Resize";
const OLD_TITLE = "RP Resize Image";
const SIZE_NODE = "RPImageSize";
const OLD_MODES = {
    "scale by multiplier": "scale by factor",
    "scale total pixels": "scale to total pixels",
    "scale aspect ratio": "scale to aspect ratio",
    "scale longer dimension": "scale by longer side",
    "scale shorter dimension": "scale by shorter side",
};
const OLD_FACTOR_INPUT = "resize_type.multiplier";
const FACTOR_INPUT = "resize_type.factor";
let optionStyles;


function moveMaskUnderImage(inputs = []) {
    const imageIndex = inputs.findIndex((input) => input.name === "image");
    const maskIndex = inputs.findIndex((input) => input.name === "mask");
    if (imageIndex < 0 || maskIndex < 0 || maskIndex === imageIndex + 1) return;

    const previous = [...inputs];
    const image = inputs[imageIndex];
    const [mask] = inputs.splice(maskIndex, 1);
    inputs.splice(inputs.indexOf(image) + 1, 0, mask);
    return previous.map((input) => inputs.indexOf(input));
}


function migrateResizeNodes(graph) {
    for (const node of graph.nodes ?? []) {
        if (node.type !== NODE && node.type !== OLD_NODE) continue;
        node.type = NODE;
        if (node.properties?.["Node name for S&R"] === OLD_NODE) node.properties["Node name for S&R"] = NODE;
        if (node.title === OLD_TITLE || node.title?.startsWith(`${OLD_TITLE} (`)) {
            node.title = TITLE + node.title.slice(OLD_TITLE.length);
        }
        const values = node.widgets_values;
        if (Object.hasOwn(OLD_MODES, values?.[0])) values[0] = OLD_MODES[values[0]];
        const named = node.widgets_values_named;
        if (named) {
            if (Object.hasOwn(OLD_MODES, named.resize_type)) named.resize_type = OLD_MODES[named.resize_type];
            if (Object.hasOwn(named, OLD_FACTOR_INPUT)) {
                named[FACTOR_INPUT] ??= named[OLD_FACTOR_INPUT];
                delete named[OLD_FACTOR_INPUT];
            }
        }
        for (const input of node.inputs ?? []) {
            if (input.name !== OLD_FACTOR_INPUT) continue;
            input.name = FACTOR_INPUT;
            if (input.widget?.name === OLD_FACTOR_INPUT) input.widget.name = FACTOR_INPUT;
            if (input.localized_name === "multiplier") input.localized_name = "factor";
        }
        const newSlots = moveMaskUnderImage(node.inputs);
        if (!newSlots) continue;
        for (const link of graph.links ?? []) {
            if (Array.isArray(link)) {
                if (link[3] === node.id) link[4] = newSlots[link[4]] ?? link[4];
            } else if (link.target_id === node.id) {
                link.target_slot = newSlots[link.target_slot] ?? link.target_slot;
            }
        }
    }
    for (const subgraph of graph.definitions?.subgraphs ?? []) migrateResizeNodes(subgraph);
}


function installOptionStyles(hints) {
    if (optionStyles) return;
    const style = document.createElement("style");
    style.textContent = Object.entries(hints).map(([value, hint]) => {
        const label = JSON.stringify(`${value} · ${hint}`);
        const number = JSON.stringify(value);
        const text = `[role="listbox"][aria-label="multiple"] [role="option"][aria-label=${label}] > span:first-child`;
        const field = `[data-part="widget-field"] [data-value=${label}]:has(button[aria-label="multiple"])`;
        const selected = `${field} [data-part="widget-value"]`;
        return `${text} { font-size: 0; }
${text}::before { content: ${number}; font-size: .75rem; }
${text}::after { content: ${JSON.stringify(`   ${hint}`)}; white-space: pre; font-size: .75rem; color: #b7b7b7; }
${field}::before { content: ${number}; }
${selected} { font-size: 0; }
${selected}::before { content: ${number}; font-size: .75rem; }`;
    }).join("\n");
    document.head.append(style);
    optionStyles = style;
}


function configureMultiple(node, hints) {
    const widget = node.widgets?.find((entry) => entry.name === "multiple");
    if (!widget) return;
    widget.options.getOptionLabel = (value) => hints[value] ? `${value} · ${hints[value]}` : value;

    // Keep the numeric value on the canvas while supplying full labels to the HTML dropdown.
    Object.defineProperty(widget, "_displayValue", {
        configurable: true,
        get() { return this.computedDisabled ? "" : String(this.value ?? ""); },
    });

    const onClick = widget.onClick;
    widget.onClick = function (event) {
        const { e, canvas } = event;
        const x = e.canvasX - node.pos[0];
        const width = this.width || node.size[0];
        const ContextMenu = globalThis.LiteGraph?.ContextMenu;
        if (!ContextMenu || x < 40 || x > width - 40) return onClick?.call(this, event);

        const choices = this.options.values.map((value) => ({
            value,
            content: `${value}<span style="color: #b7b7b7; padding-left: 9px">${hints[value]}</span>`,
        }));
        new ContextMenu(choices, {
            event: e,
            className: "dark",
            scale: Math.max(1, canvas.ds.scale),
            callback: (choice) => this.setValue(choice.value, event),
        });
    };
}


app.registerExtension({
    name: "RPNodes.ResizeImage.Menus",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE && nodeData.name !== SIZE_NODE) return;
        const hints = nodeData.input.required.multiple[1].rp_multiple_hints;
        installOptionStyles(hints);

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = onNodeCreated?.apply(this, args);
            if (nodeData.name === NODE) moveMaskUnderImage(this.inputs);
            configureMultiple(this, hints);
            return result;
        };
    },

    beforeConfigureGraph(graph) {
        migrateResizeNodes(graph);
    },
});
