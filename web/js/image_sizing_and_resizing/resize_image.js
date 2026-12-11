import { app } from "/scripts/app.js";

const NODE = "RPResizeImage";
const FACTOR = "scale by factor";
const OLD_FACTOR = "scale by multiplier";


function migrateModes(graph) {
    for (const node of graph.nodes ?? []) {
        if (node.type !== NODE) continue;
        if (node.widgets_values?.[0] === OLD_FACTOR) node.widgets_values[0] = FACTOR;
        if (node.widgets_values_named?.resize_type === OLD_FACTOR) node.widgets_values_named.resize_type = FACTOR;
    }
    for (const subgraph of graph.definitions?.subgraphs ?? []) migrateModes(subgraph);
}


function installOptionStyles(hints) {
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
        if (nodeData.name !== NODE) return;
        const inputs = nodeData.input.required;
        const resize = inputs.resize_type[1];
        resize.options = resize.options.filter((option) => option.key !== OLD_FACTOR);
        const hints = inputs.multiple[1].rp_multiple_hints;
        installOptionStyles(hints);

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = onNodeCreated?.apply(this, args);
            configureMultiple(this, hints);
            return result;
        };
    },

    beforeConfigureGraph(graph) {
        migrateModes(graph);
    },
});
