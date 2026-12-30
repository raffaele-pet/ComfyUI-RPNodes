import {SETTINGS} from "./scene.js";

/** State of the open editor. Only what belongs to the scene can be undone. */
const DOCUMENT = ["objects", "materials", "measures"];

export class Store {
    constructor(state) {
        this.state = state;
        this.listeners = new Set();
        this.past = [];
        this.future = [];
        this.group = null;
    }

    subscribe(listener) {
        this.listeners.add(listener);
        return () => this.listeners.delete(listener);
    }

    set(patch) {
        this.state = {...this.state, ...patch};
        this.listeners.forEach((listener) => listener(this.state));
    }

    snapshot() { return Object.fromEntries(DOCUMENT.map((name) => [name, this.state[name]])); }

    /** Changes with the same `group`, like the steps of one drag, are undone together. */
    edit(patch, group = null) {
        if (!group || group !== this.group) {
            this.past.push(this.snapshot());
            if (this.past.length > 100) this.past.shift();
        }
        this.group = group;
        this.future = [];
        this.set(patch);
    }

    endGroup() { this.group = null; }
    undo() { this.travel(this.past, this.future); }
    redo() { this.travel(this.future, this.past); }

    travel(from, to) {
        if (!from.length) return;
        to.push(this.snapshot());
        this.group = null;
        const document = from.pop();
        const kept = document.objects.some((object) => object.id === this.state.selected);
        this.set({...document, ...(kept ? {} : {selected: null})});
    }

    get selection() { return this.state.objects.find((object) => object.id === this.state.selected) ?? null; }

    updateObject(id, change, group) {
        this.edit({objects: this.state.objects.map((object) => object.id === id
            ? {...object, ...(typeof change === "function" ? change(object) : change)} : object)}, group);
    }

    materialOf(object, partId) { return this.state.materials[object.looks[object.parts[partId]]?.material]; }
    isWorn(materialId) { return this.state.objects.some((object) => Object.values(object.looks).some((look) => look.material === materialId)); }

    /**
     * What a material looks like on the parts of `to`. A new use of the material starts with its own settings, centered on
     * them. `use`, as {objectId, id}, is a look already in the scene: the parts of its object join it, another object copies it.
     */
    lookFor(material, to, use = null) {
        const known = use && this.state.objects.find((object) => object.id === use.objectId)?.looks[use.id];
        if (known && use.objectId === to.objectId) return known;
        const order = 1 + Math.max(0, ...this.state.objects.flatMap((object) => Object.values(object.looks).map((look) => look.order)));
        return {...SETTINGS, tile: material.tile, ...known, material: material.id, pivot: to.pivot, order};
    }

    /**
     * Puts a material on the parts of `to`, see `lookFor`; `from` are the parts its cable leaves. The look and the part
     * are then the chosen ones.
     */
    connect(material, to, {use = null, from = null} = {}) {
        const look = this.lookFor(material, to, use), id = use?.objectId === to.objectId ? use.id : `look-${look.order}`;
        this.edit({
            active: id, part: to.partIds.length === 1 ? to.partIds[0] : null, materials: {...this.state.materials, [material.id]: this.state.materials[material.id] ?? material},
            objects: this.state.objects.map((object) => {
                if (object.id !== to.objectId && object.id !== from?.objectId) return object;
                const parts = {...object.parts};
                if (object.id === from?.objectId) for (const part of from.partIds) delete parts[part];
                if (object.id === to.objectId) for (const part of to.partIds) parts[part] = id;
                return dress(object, parts, object.id === to.objectId ? {...object.looks, [id]: look} : object.looks);
            }),
        });
    }

    /** These parts go back to the material of the model. */
    disconnect({objectId, partIds}) {
        this.updateObject(objectId, (object) => dress(object, Object.fromEntries(Object.entries(object.parts).filter(([part]) => !partIds.includes(part)))));
    }

    /** Gives another material to a look, which keeps its parts and its settings. */
    replace(objectId, id, material, group) {
        const objects = this.state.objects.map((object) => object.id === objectId ? {...object, looks: {...object.looks, [id]: {...object.looks[id], material: material.id}}} : object);
        this.edit({materials: {...this.state.materials, [material.id]: this.state.materials[material.id] ?? material}, objects}, group);
    }

    /** A name belongs to the material and not to the steps of the scene, so undoing them does not bring back the old one. */
    rename(id, label) {
        const change = (materials) => materials[id] ? {...materials, [id]: {...materials[id], label}} : materials;
        for (const step of [...this.past, ...this.future]) step.materials = change(step.materials);
        this.set({materials: change(this.state.materials)});
    }

    updateLook(objectId, id, change, group) {
        this.updateObject(objectId, ({looks}) => ({looks: looks[id] ? {...looks, [id]: {...looks[id], ...change}} : looks}), group);
    }
}

/** A look lives as long as a part wears it. */
function dress(object, parts, looks = object.looks) {
    const used = new Set(Object.values(parts));
    return {...object, parts, looks: Object.fromEntries(Object.entries(looks).filter(([id]) => used.has(id)))};
}
