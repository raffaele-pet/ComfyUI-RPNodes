import {cableEnds, cablePath, layoutNodes, NODE} from "./cables.js";
import {element} from "./controls.js";

const SVG = "http://www.w3.org/2000/svg";
/** A press that moves less than this is a click. */
const STILL = 5;

function drawing(className) {
    const node = document.createElementNS(SVG, "svg");
    node.classList.add(className);
    node.setAttribute("aria-hidden", "true");
    return node;
}

/** Two strokes: a dark one below keeps the cable readable on any photo. */
function cableShape(parent) {
    const group = document.createElementNS(SVG, "g"), strokes = ["rp-room-cable-edge", "rp-room-cable"].map((name) => {
        const path = document.createElementNS(SVG, "path");
        path.classList.add(name);
        return path;
    });
    group.append(...strokes);
    parent.append(group);
    return {group, draw: (from, to) => strokes.forEach((path) => path.setAttribute("d", cablePath(from, to)))};
}

/**
 * The looks of the selected object as nodes next to it, each with a cable to the parts that wear it, and the cable in
 * the hand of the user. A material from the library dropped on a part becomes a new node there, with its own settings.
 * A node, or the end of a cable, connects the same look to another part; the end of a cable dropped away from the
 * objects disconnects it.
 */
export class Links {
    constructor({modal, viewport, frame, stage, store, t, thumbnail, partName, objectName, onConnect}) {
        Object.assign(this, {modal, viewport, frame, stage, store, t, thumbnail, partName, objectName, onConnect});
        this.wires = drawing("rp-room-wires");
        this.layer = element("div", "rp-room-links", this.wires);
        viewport.append(this.layer);
        this.nodes = new Map();
        this.ends = new Map();
        this.side = 0;
        /** The cable in the hand of the user. */
        this.held = null;
    }

    get visible() {
        const {state} = this.store;
        return Boolean(state.room && this.store.selection?.visible && !state.measuring && !state.job && state.tool !== "scale");
    }

    draw(active) {
        const object = this.store.selection, bounds = this.visible && this.stage.objectBounds(object.id);
        const groups = new Map(), chosen = this.store.state.part;
        for (const part of bounds ? this.stage.partsOf(object.id) : []) {
            const look = object.parts[part.id];
            if (this.store.materialOf(object, part.id)) groups.set(look, [...(groups.get(look) ?? []), part]);
        }
        const alive = new Set();
        if (groups.size) {
            const {offsetLeft: x, offsetTop: y, clientWidth: width, clientHeight: height} = this.frame;
            const inView = (point) => point && {...point, x: point.x + x, y: point.y + y};
            const {side, spots} = layoutNodes(groups.size, {left: bounds.left + x, right: bounds.right + x, top: bounds.top + y, bottom: bounds.bottom + y},
                {left: x, right: x + width}, {width: this.viewport.clientWidth, height: this.viewport.clientHeight}, this.side);
            this.side = side;
            [...groups].forEach(([id, parts], index) => {
                const spot = spots[index], port = {x: side > 0 ? spot.x : spot.x + NODE.width, y: spot.y + NODE.height / 2};
                this.drawNode(id, parts, object, spot, side, id === active);
                alive.add(id);
                for (const {partIds, point} of cableEnds(parts.map((part) => ({id: part.id, point: this.partPoint(part, inView)})), chosen)) {
                    const key = `${id}|${partIds[0]}`;
                    alive.add(key);
                    this.drawEnd(key, id, partIds, object, port, point, id === active, partIds.length === 1 && partIds[0] === chosen);
                }
            });
        } else this.side = 0;
        for (const map of [this.nodes, this.ends]) {
            for (const [key, item] of map) {
                if (alive.has(key)) continue;
                item.remove();
                map.delete(key);
            }
        }
    }

    /** The end of a cable stays on the photo even when the part goes beyond its border. */
    partPoint(part, inView) {
        const point = this.stage.partAnchor(part), {clientWidth: width, clientHeight: height} = this.frame;
        return point && point.x >= 0 && point.y >= 0 && point.x <= width && point.y <= height ? inView(point) : null;
    }

    drawNode(id, parts, object, spot, side, active) {
        let item = this.nodes.get(id);
        const material = this.store.materialOf(object, parts[0].id), chosen = parts.find((part) => part.id === this.store.state.part);
        if (!item) {
            const name = element("b"), count = element("small"), picture = element("span", "rp-room-node-picture");
            const node = element("div", "rp-room-node", picture, element("span", "rp-room-node-text", name, count), element("span", "rp-room-node-port"));
            node.tabIndex = 0;
            node.setAttribute("role", "button");
            node.style.width = `${NODE.width}px`;
            node.style.height = `${NODE.height}px`;
            const choose = () => this.store.set({active: id, part: null});
            node.addEventListener("pointerdown", (event) => this.take(event, item.material, {
                origin: this.portOf(node), use: {objectId: object.id, id}, click: choose,
            }));
            node.addEventListener("keydown", (event) => {
                if (event.key === "Enter" || event.key === " ") choose();
                else if (event.key === "Delete" || event.key === "Backspace") this.erase(id);
                else return;
                event.preventDefault();
                event.stopPropagation();
            });
            item = {node, name, count, picture, remove: () => node.remove()};
            this.nodes.set(id, item);
            this.layer.append(node);
        }
        const {node, name, count, picture} = item;
        if (item.material !== material) picture.style.backgroundImage = this.thumbnail(material);
        item.material = material;
        node.style.transform = `translate(${spot.x.toFixed(1)}px, ${spot.y.toFixed(1)}px)`;
        node.classList.toggle("rp-room-node-left", side < 0);
        node.setAttribute("aria-pressed", String(active));
        name.textContent = material.label;
        count.textContent = chosen || parts.length === 1 ? this.partName(chosen ?? parts[0], object.id) : this.t("partsCount", {count: parts.length});
        node.title = `${material.label}\n${this.t("nodeHint")}`;
    }

    portOf(node) {
        const box = node.getBoundingClientRect(), left = node.classList.contains("rp-room-node-left");
        return {x: left ? box.right : box.left, y: box.top + box.height / 2};
    }

    drawEnd(key, id, partIds, object, port, point, active, chosen) {
        let item = this.ends.get(key);
        if (!item) {
            const shape = cableShape(this.wires), end = element("div", "rp-room-end");
            end.title = this.t("endHint");
            end.addEventListener("pointerdown", (event) => this.take(event, this.nodes.get(id).material, {
                origin: this.portOf(this.nodes.get(id).node), use: {objectId: object.id, id}, from: {objectId: object.id, partIds: item.partIds},
                // A click chooses the part, as on the object.
                click: () => this.store.set({active: id, part: item.partIds.length === 1 ? item.partIds[0] : null}),
            }));
            this.layer.append(end);
            item = {shape, end, remove: () => { shape.group.remove(); end.remove(); }};
            this.ends.set(key, item);
        }
        item.partIds = partIds;
        // The one in the hand of the user is drawn above everything else.
        const held = this.held?.from?.partIds[0] === partIds[0] && this.held.use.id === id;
        item.shape.group.style.display = held ? "none" : "";
        item.end.hidden = held;
        item.shape.group.classList.toggle("rp-room-cable-active", active);
        item.end.classList.toggle("rp-room-end-chosen", chosen);
        item.shape.draw(port, point);
        item.end.style.transform = `translate(${point.x.toFixed(1)}px, ${point.y.toFixed(1)}px)`;
    }

    /** Takes a look away from the part chosen with a click, or from all of its parts when it was chosen by its node. */
    erase(id) {
        const object = this.store.selection, {part} = this.store.state;
        const worn = object ? Object.keys(object.parts).filter((name) => object.parts[name] === id) : [];
        if (worn.length) this.store.disconnect({objectId: object.id, partIds: worn.includes(part) ? [part] : worn});
    }

    /** Part under the pointer, on the object or in the list of the parts. */
    target(x, y, whole) {
        const under = document.elementFromPoint(x, y), row = under?.closest("[data-part]"), {state} = this.store;
        const hit = row ? {objectId: state.selected, partId: row.dataset.part} : this.frame.contains(under) ? this.stage.pick({clientX: x, clientY: y}) : null;
        if (!hit) return null;
        const parts = this.stage.partsOf(hit.objectId), object = state.objects.find((item) => item.id === hit.objectId);
        if (whole || parts.length === 1 || !hit.partId) {
            return {objectId: hit.objectId, partIds: parts.map((part) => part.id), label: parts.length === 1 ? this.objectName(object) : this.t("allParts"), single: false};
        }
        return {objectId: hit.objectId, partIds: [hit.partId], label: this.partName(parts.find((part) => part.id === hit.partId), hit.objectId), single: true};
    }

    /**
     * Puts a cable in the hand of the user. `use` is the look it carries, see `Store.lookFor`, and `from` the connection it
     * leaves. A `click` without moving runs that instead; without one, the cable follows the pointer to the next click.
     */
    take(event, material, {origin, use = null, from = null, click = null}) {
        if (event.button !== 0 || !material) return;
        event.preventDefault();
        event.stopPropagation();
        this.held?.drop();
        const {stage, store, modal, t} = this, start = {x: event.clientX, y: event.clientY}, focus = event.currentTarget;
        const wires = drawing("rp-room-hand-wires"), shape = cableShape(wires), plug = element("div", "rp-room-plug");
        const title = element("b"), hint = element("small", "", t("wholeHint")), label = element("div", "rp-room-plug-label", title, hint);
        const hand = element("div", "rp-room-hand", wires, plug, label);
        plug.style.backgroundImage = this.thumbnail(material);
        let pointer = {...start, whole: event.shiftKey}, moved = false, released = false, target = null, frame = 0, ready = false;
        // A photo of a material takes a moment to arrive the first time: until then the part is only highlighted.
        stage.loadTexture(material).then(() => { ready = true; if (moved) follow(); }, () => {});

        const follow = () => {
            cancelAnimationFrame(frame);
            frame = requestAnimationFrame(() => track());
        };
        const destination = () => ({objectId: target.objectId, partIds: target.partIds, pivot: stage.centerOf(target.objectId, target.partIds)});
        const track = () => {
            cancelAnimationFrame(frame);
            if (!hand.isConnected) {
                modal.append(hand);
                modal.classList.add("rp-room-connecting");
                this.stage.invalidate();
            }
            // The list of the parts is usually closed: a material over its title opens it.
            document.elementFromPoint(pointer.x, pointer.y)?.closest(".rp-room-parts details")?.setAttribute("open", "");
            target = this.target(pointer.x, pointer.y, pointer.whole);
            const place = target && destination();
            stage.preview(place && {...place, material, look: store.lookFor(material, place, use)});
            stage.highlight(ready ? null : place);
            shape.draw(origin, pointer);
            plug.classList.toggle("rp-room-plug-near", Boolean(target));
            plug.style.transform = `translate(${pointer.x}px, ${pointer.y}px)`;
            // Next to the right border the label goes on the other side of the pointer.
            label.style.transform = `translate(${pointer.x}px, ${pointer.y}px) translate(${pointer.x > innerWidth - 220 ? "calc(-100% - 20px)" : "20px"}, 14px)`;
            title.textContent = target ? target.label : from ? t("releaseToDisconnect") : material.label;
            hint.hidden = !target?.single;
        };
        const finish = (connect) => {
            if (connect && moved) track();
            const to = connect && target ? destination() : null;
            drop();
            if (!connect || !(to || from)) return;
            if (from && to?.objectId === from.objectId && from.partIds.length === to.partIds.length && from.partIds.every((id) => to.partIds.includes(id))) return;
            if (!to) return store.disconnect(from);
            store.connect(material, to, {use, from});
            this.onConnect(to);
        };
        const move = (next) => {
            pointer = {x: next.clientX, y: next.clientY, whole: next.shiftKey};
            if (!moved && Math.hypot(pointer.x - start.x, pointer.y - start.y) < STILL) return;
            moved = true;
            follow();
        };
        const up = (next) => {
            if (released) return;
            if (moved) {
                move(next);
                return finish(true);
            }
            if (click) {
                drop();
                return click();
            }
            released = true;
            focus?.focus?.({preventScroll: true});
        };
        // The click that connects must not also select or drag what is under it.
        const place = (next) => {
            if (!released) return;
            next.preventDefault();
            next.stopPropagation();
            const swallow = (after) => { after.preventDefault(); after.stopPropagation(); };
            for (const type of ["pointerup", "click"]) {
                window.addEventListener(type, swallow, {capture: true, once: true});
                setTimeout(() => window.removeEventListener(type, swallow, true), 500);
            }
            if (next.button === 0 && next.target.closest?.(".rp-room-fold")) return;
            if (next.button !== 0) return finish(false);
            moved = true;
            move(next);
            finish(true);
        };
        const key = (next) => {
            if (next.key === "Escape") {
                next.preventDefault();
                next.stopPropagation();
                if (next.type === "keydown") finish(false);
            } else if (next.key === "Shift" && moved) {
                pointer = {...pointer, whole: next.type === "keydown"};
                follow();
            }
        };
        const cancel = () => finish(false);
        const listeners = [["pointermove", move], ["pointerup", up], ["pointercancel", cancel], ["blur", cancel], ["pointerdown", place, true], ["keydown", key, true], ["keyup", key, true]];
        const drop = () => {
            listeners.forEach(([type, handler, capture]) => window.removeEventListener(type, handler, capture));
            cancelAnimationFrame(frame);
            this.held = null;
            hand.remove();
            modal.classList.remove("rp-room-connecting");
            stage.highlight(null);
            stage.preview(null);
            stage.invalidate();
        };
        listeners.forEach(([type, handler, capture]) => window.addEventListener(type, handler, capture));
        this.held = {use, from, drop};
    }
}
