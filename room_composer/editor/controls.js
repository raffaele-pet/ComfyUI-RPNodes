/** Small controls of the editor, in the look of the native ones. */

export function element(tag, className = "", ...children) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    node.append(...children.filter((child) => child !== null && child !== undefined && child !== false));
    return node;
}

const DRAWN = {
    ruler: "M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Zm-6.8-2.8 2-2m-5-1 2-2m-5-1 2-2m7 11 2-2",
    magnet: "m6 15-4-4 6.75-6.77a7.79 7.79 0 0 1 11 11L13 22l-4-4 6.39-6.36a2.14 2.14 0 0 0-3-3L6 15m-1-7 4 4m3 3 4 4",
};

/** An icon of ComfyUI, or a drawing for the two that ComfyUI does not have. */
export function icon(name) {
    if (!DRAWN[name]) {
        const glyph = element("i", `rp-room-icon icon-[lucide--${name}]`);
        glyph.setAttribute("aria-hidden", "true");
        return glyph;
    }
    const drawing = document.createElementNS("http://www.w3.org/2000/svg", "svg"), path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    for (const [key, value] of Object.entries({class: "rp-room-icon", viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true"})) drawing.setAttribute(key, value);
    path.setAttribute("d", DRAWN[name]);
    drawing.append(path);
    return drawing;
}

export function button({label, glyph, text = "", className = "", action}) {
    const node = element("button", `rp-room-button ${className}`, glyph && icon(glyph), text && element("span", "", text));
    node.type = "button";
    if (label && label !== text) {
        node.title = label;
        node.setAttribute("aria-label", label);
    }
    node.addEventListener("click", action);
    return node;
}

/** A field that applies its text on Enter or when it loses the focus. `commit` returns false to refuse it. */
export function field({label, className = "", commit, step}) {
    const input = element("input", `rp-room-field ${className}`);
    input.type = "text";
    input.autocomplete = "off";
    input.setAttribute("aria-label", label);
    let shown = "";
    const show = (value) => {
        shown = value;
        if (document.activeElement !== input) input.value = value;
    };
    const apply = () => {
        if (input.value !== shown && commit(input.value) === false) input.value = shown;
    };
    input.addEventListener("focus", () => input.select());
    input.addEventListener("change", apply);
    input.addEventListener("blur", () => { input.value = shown; });
    input.addEventListener("keydown", (event) => {
        if (event.key === "Enter") input.blur();
        else if (event.key === "Escape") {
            input.value = shown;
            input.blur();
            event.preventDefault();
        } else if (step && (event.key === "ArrowUp" || event.key === "ArrowDown")) {
            event.preventDefault();
            step(event.key === "ArrowUp" ? 1 : -1);
            input.value = shown;
            input.select();
        }
    });
    return {input, show};
}

/** Label, slider and field with its unit. `toSlider` and `fromSlider` convert the value when the slider is not linear. */
export function slider({label, unit, min, max, step = 1, toSlider = (value) => value, fromSlider = (value) => value, change, end}) {
    const range = element("input", "rp-room-slider");
    Object.assign(range, {type: "range", min: toSlider(min), max: toSlider(max), step: toSlider === fromSlider || toSlider(max) === max ? step : "any"});
    range.setAttribute("aria-label", label);
    let current = min;
    const set = (value) => {
        if (!Number.isFinite(value)) return false;
        change(Math.min(max, Math.max(min, value)));
        end();
        return true;
    };
    const {input, show} = field({
        label, className: "rp-room-number",
        commit: (text) => set(parseFloat(text.replace(",", "."))),
        step: (direction) => set(Math.round(current) + direction),
    });
    range.addEventListener("input", () => change(fromSlider(Number(range.value))));
    range.addEventListener("change", end);
    const node = element("div", "rp-room-setting", element("span", "rp-room-label", label), range, element("span", "rp-room-unit", input, element("span", "", unit)));
    return {node, show(value) {
        current = value;
        show(String(Math.round(value)));
        range.value = toSlider(value);
        range.style.setProperty("--fill", `${(range.value - range.min) / (range.max - range.min) * 100}%`);
    }};
}

export function toggle({label, change}) {
    const node = element("button", "rp-room-switch");
    node.type = "button";
    node.setAttribute("role", "switch");
    node.setAttribute("aria-label", label);
    node.addEventListener("click", () => change(node.getAttribute("aria-checked") !== "true"));
    return {node, show: (value) => node.setAttribute("aria-checked", String(value))};
}
