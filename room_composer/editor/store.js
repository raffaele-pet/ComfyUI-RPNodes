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

    /**
     * Connects a material to the parts of `to`. `from` are the parts it leaves, when a connection is moved or taken away:
     * they go back to the material of the model. A material taken from an object keeps its scale and rotation.
     * The material just connected is the active one.
     */
    connect(material, {to = null, from = null, source = from?.objectId, group = null}) {
        const known = to && !this.state.materials[material.id] ? {materials: {...this.state.materials, [material.id]: material}} : {};
        const look = this.state.objects.find((object) => object.id === source)?.looks[material.id];
        this.edit({...known, ...(to && {active: material.id}), objects: this.state.objects.map((object) => {
            if (object.id !== to?.objectId && object.id !== from?.objectId) return object;
            const parts = {...object.parts};
            if (object.id === from?.objectId) for (const part of from.partIds) delete parts[part];
            if (object.id === to?.objectId) for (const part of to.partIds) parts[part] = material.id;
            const used = new Set(Object.values(parts));
            const looks = Object.fromEntries(Object.entries(object.looks).filter(([name]) => used.has(name)));
            if (used.has(material.id)) looks[material.id] ??= look ?? {tile: material.tile, rotation: 0};
            return {...object, parts, looks};
        })}, group);
    }

    /** A name belongs to the material and not to the steps of the scene, so undoing them does not bring back the old one. */
    rename(id, label) {
        const change = (materials) => materials[id] ? {...materials, [id]: {...materials[id], label}} : materials;
        for (const step of [...this.past, ...this.future]) step.materials = change(step.materials);
        this.set({materials: change(this.state.materials)});
    }

    updateLook(id, materialId, change, group) {
        this.updateObject(id, (object) => ({looks: {...object.looks, [materialId]: {...object.looks[materialId], ...change}}}), group);
    }
}
