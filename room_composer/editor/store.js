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
        this.set({...document, ...(kept ? {} : {selected: null, parts: []})});
    }

    get selection() { return this.state.objects.find((object) => object.id === this.state.selected) ?? null; }

    updateObject(id, change, group) {
        this.edit({objects: this.state.objects.map((object) => object.id === id
            ? {...object, ...(typeof change === "function" ? change(object) : change)} : object)}, group);
    }

    /** Gives a material to some parts; `null` brings back the one of the model. */
    assign(id, partIds, material) {
        const known = material && !this.state.materials[material.id] ? {materials: {...this.state.materials, [material.id]: material}} : {};
        this.edit({...known, objects: this.state.objects.map((object) => {
            if (object.id !== id) return object;
            const parts = {...object.parts};
            for (const part of partIds) {
                if (material) parts[part] = material.id;
                else delete parts[part];
            }
            const used = new Set(Object.values(parts));
            const looks = Object.fromEntries(Object.entries(object.looks).filter(([name]) => used.has(name)));
            if (material) looks[material.id] ??= {tile: material.tile, rotation: 0};
            return {...object, parts, looks};
        })});
    }

    updateLook(id, materialId, change, group) {
        this.updateObject(id, (object) => ({looks: {...object.looks, [materialId]: {...object.looks[materialId], ...change}}}), group);
    }
}
