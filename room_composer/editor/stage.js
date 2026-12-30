import * as THREE from "./vendor/three-0.185.1.mjs";
import {calibratedPose, orbitOffset, orbitTarget} from "./camera.js";
import {metersPerUnit} from "./measure.js";
import {loadModel} from "./models.js";
import {prepareParts, shapeOf} from "./parts.js";
import {loadTile, plainTile, ProjectedMaterial} from "./projected_material.js";
import {RoomLight} from "./room_light.js";
import {colorOf, drawingSize} from "./scene.js";
import {innermostPixels} from "./cables.js";

const HIGHLIGHT = new THREE.MeshBasicMaterial({
    color: 0x0b8ce9, transparent: true, opacity: .45, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, side: THREE.DoubleSide,
});
const INVISIBLE = new THREE.MeshBasicMaterial({visible: false});
const DEPTH_ONLY = new THREE.MeshBasicMaterial({colorWrite: false, side: THREE.DoubleSide});
/** Width in pixels of the small drawing that finds the visible area of the parts. */
const LABELS = 320;
const SNAP = {move: .05, turn: THREE.MathUtils.degToRad(15), scale: .05};
/** Name of the look that a part only shows while a material is over it. */
const PREVIEW = "preview";
/** Side of the tiles used to draw the saved layers, so a large photo does not exceed the limits of the GPU. */
const TILE = 2048;

function disposeTree(root) {
    root.traverse((child) => {
        if (!child.isMesh) return;
        child.geometry?.dispose();
        for (const material of [child.material].flat()) {
            Object.values(material).forEach((value) => { if (value?.isTexture) value.dispose(); });
            material.dispose();
        }
    });
}

/** The photo as the texture of the room, not larger than needed to look around. */
function photoTexture({image, width, height}) {
    const reduce = Math.min(1, 2048 / Math.max(width, height)), canvas = document.createElement("canvas");
    canvas.width = Math.round(width * reduce);
    canvas.height = Math.round(height * reduce);
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const texture = new THREE.CanvasTexture(canvas);
    // The UVs come from a GLB file, where the first row of the image is at zero.
    texture.flipY = false;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8;
    return texture;
}

/**
 * The 3D view over the photo. It draws the state of the store and turns gestures into changes of the store.
 *
 * Seen from the calibrated pose, the room only writes depth: the photo behind the transparent canvas stays
 * visible and its furniture still covers the objects. Away from that pose the room mesh becomes visible.
 */
export class Stage {
    constructor(mount, store, {modelUrls, materialUrl, onPick, onMeasure, onError}) {
        Object.assign(this, {mount, store, modelUrls, materialUrl, onPick, onMeasure, onError});
        this.scene = new THREE.Scene();
        this.camera = new THREE.PerspectiveCamera(42, 1, .02, 500);
        this.renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
        this.roomGroup = new THREE.Group();
        this.objectGroup = new THREE.Group();
        this.fill = new THREE.HemisphereLight(0xffffff, 0xaaa59e);
        this.key = new THREE.DirectionalLight();
        this.raycaster = new THREE.Raycaster();
        /** What OrbitControls cannot keep: the tilt of the camera of the photo. */
        this.offset = new THREE.Quaternion();
        this.views = new Map();
        this.loading = new Map();
        /** Models already read by the editor, by object. */
        this.imported = new Map();
        this.unreadable = new Set();
        this.textures = new Map();
        this.highlights = [];
        this.frameListeners = new Set();
        this.cleanup = [];
        this.roomMesh = this.roomLight = this.grid = this.highlighted = this.previewed = this.drag = this.press = null;
        this.gridKey = this.highlightKey = "";
        this.poseKey = null;
        this.roomGeometry = null;
        this.shift = this.disposed = false;
        this.dirty = true;
        this.lightsDue = this.anchorsDue = this.gesture = 0;
        this.labels = new THREE.WebGLRenderTarget(1, 1);

        const {renderer, scene, camera} = this;
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        renderer.setClearColor(0x000000, 0);
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        renderer.toneMapping = THREE.NoToneMapping;
        mount.append(renderer.domElement);
        // Without a room the light is neutral and only shows the volumes, see `updateLights`.
        scene.add(this.fill, this.key, this.roomGroup, this.objectGroup);
        const generator = new THREE.PMREMGenerator(renderer);
        scene.environment = generator.fromScene(new THREE.RoomEnvironment(), .04).texture;
        scene.environmentIntensity = .16;
        generator.dispose();

        this.orbit = new THREE.OrbitControls(camera, renderer.domElement);
        Object.assign(this.orbit, {
            dampingFactor: .1, enableDamping: true, screenSpacePanning: true, minDistance: .1, maxDistance: 300,
            mouseButtons: {LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.PAN},
        });
        this.orbit.addEventListener("change", () => this.checkNavigation());
        this.gizmo = new THREE.TransformControls(camera, renderer.domElement);
        this.gizmo.setSize(.62);
        scene.add(this.gizmo.getHelper());
        this.gizmo.addEventListener("change", () => this.invalidate());
        this.gizmo.addEventListener("mouseDown", () => { this.orbit.enabled = false; this.gesture++; });
        this.gizmo.addEventListener("mouseUp", () => { this.orbit.enabled = true; store.endGroup(); });
        this.gizmo.addEventListener("objectChange", () => this.commitGizmo());

        const observer = new ResizeObserver(() => this.resize());
        observer.observe(mount);
        this.cleanup.push(() => observer.disconnect(), store.subscribe(() => this.sync()));
        const listen = (target, type, handler, capture = false) => {
            target.addEventListener(type, handler, capture);
            this.cleanup.push(() => target.removeEventListener(type, handler, capture));
        };
        listen(mount, "pointerdown", (event) => this.pointerDown(event), true);
        listen(window, "pointermove", (event) => this.pointerMove(event));
        listen(window, "pointerup", (event) => this.pointerUp(event));
        listen(window, "pointercancel", (event) => this.pointerUp(event));
        listen(mount, "dblclick", (event) => this.placeOnSurface(event));
        listen(mount, "contextmenu", (event) => event.preventDefault());
        for (const [type, active] of [["keydown", true], ["keyup", false]]) {
            listen(window, type, (event) => { if (event.key === "Shift") this.setShift(active); }, true);
        }
        listen(window, "blur", () => this.setShift(false));
        this.resize();
        this.sync();
        this.animate = this.animate.bind(this);
        this.animate();
    }

    dispose() {
        this.disposed = true;
        cancelAnimationFrame(this.frame);
        this.cleanup.forEach((undo) => undo());
        this.clearHighlight();
        this.gizmo.detach();
        this.gizmo.dispose();
        this.orbit.dispose();
        this.roomLight?.dispose();
        if (this.roomMesh) disposeTree(this.roomMesh);
        this.views.forEach((view) => this.disposeView(view));
        this.textures.forEach((pending) => pending.then((texture) => texture.dispose(), () => {}));
        this.scene.environment?.dispose();
        this.labels.dispose();
        this.renderer.dispose();
        this.renderer.forceContextLoss();
        this.renderer.domElement.remove();
    }

    get state() { return this.store.state; }
    get scale() { return metersPerUnit(this.state.measures); }
    invalidate() { this.dirty = true; }
    onFrame(listener) { this.frameListeners.add(listener); this.dirty = true; }

    // Camera

    resetView() {
        const pose = calibratedPose(this.state.room);
        // What is left of a drag must not move the camera after the reset.
        this.orbit.enableDamping = false;
        this.offset.identity();
        this.orbit.update();
        this.applyPose(this.camera, pose);
        this.orbit.target.copy(orbitTarget(pose));
        this.offset.copy(orbitOffset(pose, this.orbit.target));
        this.orbit.update();
        this.camera.quaternion.copy(pose.quaternion);
        this.camera.updateMatrixWorld();
        this.orbit.enableDamping = true;
        this.dirty = true;
        if (this.state.navigated) this.store.set({navigated: false});
    }

    applyPose(camera, pose) {
        camera.fov = pose.fov;
        camera.position.copy(pose.position);
        camera.quaternion.copy(pose.quaternion);
        camera.updateProjectionMatrix();
        camera.updateMatrixWorld();
    }

    checkNavigation() {
        this.dirty = true;
        const pose = calibratedPose(this.state.room);
        const navigated = this.camera.position.distanceToSquared(pose.position) > 1e-7
            || this.orbit.target.distanceToSquared(orbitTarget(pose)) > 1e-7;
        if (navigated !== this.state.navigated) this.store.set({navigated});
    }

    resize() {
        const {clientWidth: width, clientHeight: height} = this.mount;
        if (!width || !height) return;
        this.renderer.setSize(width, height, false);
        this.camera.aspect = width / height;
        this.camera.updateProjectionMatrix();
        this.dirty = true;
    }

    animate() {
        this.frame = requestAnimationFrame(this.animate);
        this.orbit.update();
        this.camera.quaternion.multiply(this.offset).normalize();
        this.camera.updateMatrixWorld();
        const now = performance.now();
        if (!this.dirty && !this.lightsPending) {
            // With a still view the cables settle on the visible part of what they hold.
            if (!this.anchorsDue || now < this.anchorsDue) return;
            this.anchorsDue = 0;
            if (this.updateAnchors()) this.frameListeners.forEach((listener) => listener());
            return;
        }
        // The light is the one of the point where the object stands. During a drag it follows a few times per second.
        if (now > this.lightsDue) {
            this.lightsPending = false;
            this.updateLights();
        } else this.lightsPending = true;
        this.dirty = false;
        this.anchorsDue = now + 60;
        this.renderer.render(this.scene, this.camera);
        this.frameListeners.forEach((listener) => listener());
    }

    // From the state to the scene

    sync() {
        const {state} = this;
        this.syncRoom(state);
        this.roomGroup.position.set(...(state.room?.sceneOrigin ?? [0, 0, 0])).negate();
        this.syncObjects(state);
        // Without a room there is no camera yet, and the objects would float over the photo.
        this.objectGroup.visible = Boolean(state.room);
        this.syncVisibility();
        this.syncGrid(state);
        const snapping = state.snap || this.shift;
        this.gizmo.setMode(state.tool);
        this.gizmo.translationSnap = snapping ? SNAP.move / this.scale : null;
        this.gizmo.rotationSnap = snapping ? SNAP.turn : null;
        this.gizmo.scaleSnap = snapping ? SNAP.scale : null;
        const view = this.views.get(state.selected);
        if (view?.root.visible && state.room && !state.measuring && !this.highlighted && !this.previewed && !state.job) {
            if (this.gizmo.object !== view.root) this.gizmo.attach(view.root);
        } else if (this.gizmo.object) this.gizmo.detach();
        const poseKey = state.room?.geometry ?? "empty";
        if (poseKey !== this.poseKey) {
            this.poseKey = poseKey;
            this.resetView();
        }
        this.dirty = true;
    }

    syncRoom({room, photo}) {
        const geometry = room?.geometry ?? null;
        if (geometry === this.roomGeometry) return;
        this.roomGeometry = geometry;
        if (this.roomMesh) {
            this.roomGroup.remove(this.roomMesh);
            disposeTree(this.roomMesh);
        }
        this.roomLight?.dispose();
        this.roomMesh = this.roomLight = null;
        if (!geometry) return;
        const shape = new THREE.BufferGeometry();
        shape.setAttribute("position", new THREE.BufferAttribute(geometry.positions, 3));
        shape.setAttribute("uv", new THREE.BufferAttribute(geometry.uvs, 2));
        shape.setIndex(new THREE.BufferAttribute(geometry.indices, 1));
        // The photo is already lit, so the mesh shows it as it is. Set slightly back, it does not bite the base of the objects.
        this.roomMesh = new THREE.Mesh(shape, new THREE.MeshBasicMaterial({
            map: photoTexture(photo), side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 6,
        }));
        this.roomMesh.renderOrder = -100;
        this.roomGroup.add(this.roomMesh);
        this.roomLight = new RoomLight(this.renderer, this.roomMesh);
    }

    /** In the view of the photo the room only covers what stands behind it. */
    syncVisibility(photoView = !this.state.navigated) {
        if (this.roomMesh) this.roomMesh.material.colorWrite = !photoView;
    }

    /** Every object takes the tint, the reflections and the main light of the point where it stands. */
    updateLights() {
        this.lightsDue = performance.now() + 120;
        const direction = new THREE.Vector3(), color = new THREE.Vector3(), ambient = new THREE.Vector3();
        const viewer = calibratedPose(this.state.room).position;
        let lit = 0;
        for (const view of this.views.values()) {
            const point = view.center.clone().applyMatrix4(view.root.matrixWorld);
            const key = this.roomLight ? `${point.toArray().map((value) => value.toFixed(1))}` : "";
            if (key !== view.lightKey || view.litBy !== this.roomLight) {
                view.litBy = this.roomLight;
                view.lightKey = key;
                view.light?.environment.dispose();
                view.light = this.roomLight?.at(point, this.roomGroup.position, viewer) ?? null;
                this.applyLight(view);
            }
            if (view.light && view.root.visible) {
                direction.add(view.light.direction);
                color.add(view.light.color);
                ambient.add(view.light.ambient);
                lit++;
            }
        }
        if (!lit) {
            this.fill.color.set(0xffffff);
            this.fill.groundColor.set(0xaaa59e);
            this.fill.intensity = 1.55;
            this.key.position.set(-3, 6, 5);
            this.key.color.set(0xffffff);
            this.key.intensity = 1.15;
            return;
        }
        this.fill.color.setRGB(...ambient.divideScalar(lit).toArray(), THREE.LinearSRGBColorSpace);
        this.fill.groundColor.copy(this.fill.color);
        this.key.position.copy(direction);
        this.key.color.setRGB(...color.divideScalar(lit).toArray(), THREE.LinearSRGBColorSpace);
        this.fill.intensity = this.key.intensity = 1;
    }

    applyLight(view) {
        const texture = view.light?.environment.texture ?? null;
        for (const material of [...[...view.originals.values()].flat(), ...view.looks.values()]) {
            if (!material.isMeshStandardMaterial) continue;
            material.envMapIntensity = view.light ? THREE.MathUtils.lerp(view.light.intensity, view.light.reflection, material.metalness) : 1;
            if (material.envMap === texture) continue;
            material.envMap = texture;
            material.needsUpdate = true;
        }
    }

    syncObjects(state) {
        for (const [id, view] of this.views) {
            if (state.objects.some((object) => object.id === id)) continue;
            if (this.gizmo.object === view.root) this.gizmo.detach();
            this.objectGroup.remove(view.root);
            this.disposeView(view);
            this.views.delete(id);
        }
        for (const object of state.objects) {
            const view = this.views.get(object.id);
            if (view) this.applyObject(view, object);
            else if (!this.loading.has(object.id)) this.loading.set(object.id, this.loadObject(object));
        }
    }

    /** Settles when every model has been read, or cannot be. */
    async modelsRead() { await Promise.all(this.loading.values()); }

    async loadObject(object) {
        const imported = this.imported.get(object.id);
        this.imported.delete(object.id);
        let root;
        try {
            root = await (imported ?? loadModel({main: object.model.main, files: this.modelUrls(object.model)}));
        } catch (error) {
            // It stays in `loading`: another attempt would fail in the same way.
            this.unreadable.add(object.id);
            if (this.disposed) return;
            this.onError("model", error, object);
            this.store.set({});
            return;
        }
        this.loading.delete(object.id);
        if (this.disposed || !this.state.objects.some((item) => item.id === object.id)) return disposeTree(root);
        const parts = prepareParts(root);
        const bounds = new THREE.Box3().setFromObject(root, true);
        this.views.set(object.id, {
            id: object.id, root, parts, looks: new Map(), frame: new THREE.Matrix4(), scale: new THREE.Vector3(1, 1, 1), applied: "", ready: null, light: null, lightKey: "", litBy: null,
            originals: new Map(parts.map((part) => [part.mesh, part.mesh.material])),
            size: bounds.getSize(new THREE.Vector3()).toArray(), center: bounds.getCenter(new THREE.Vector3()),
        });
        this.objectGroup.add(root);
        // Not only for this view: the panel lists the parts and shows the size.
        this.store.set({});
    }

    applyObject(view, object) {
        const {root} = view, {scale, state, previewed} = this;
        root.position.set(...object.position);
        root.rotation.set(...object.rotation.map(THREE.MathUtils.degToRad));
        root.scale.set(...object.scale).divideScalar(scale);
        root.visible = object.visible;
        // From the scene to the object in real meters, where the materials are laid.
        view.frame.compose(root.position, root.quaternion, new THREE.Vector3(1, 1, 1)).invert()
            .premultiply(new THREE.Matrix4().makeScale(scale, scale, scale));
        view.scale.set(...object.scale);
        const parts = {...object.parts}, looks = {...object.looks}, materials = {...state.materials}, over = previewed?.objectId === object.id ? previewed : null;
        if (over) {
            looks[PREVIEW] = over.look;
            materials[over.material.id] ??= over.material;
            for (const id of over.partIds) parts[id] = PREVIEW;
        }
        const worn = [...new Set(Object.values(parts))].filter((id) => materials[looks[id]?.material]);
        view.wearing = {parts, looks, materials, worn, key: JSON.stringify([parts, worn.map((id) => materials[looks[id].material].source)])};
        this.applyLooks(view);
        if (view.wearing.key === view.applied) return;
        view.applied = view.wearing.key;
        view.ready = this.applyMaterials(view, view.wearing);
    }

    applyLooks(view) {
        for (const [id, material] of view.looks) if (view.wearing.looks[id]) material.setLook(view.wearing.looks[id]);
        this.applyLight(view);
    }

    async applyMaterials(view, {parts, looks, materials, worn, key}) {
        const late = () => this.disposed || view.applied !== key;
        await Promise.all(worn.map(async (id) => {
            const definition = materials[looks[id].material], present = view.looks.get(id);
            if (present?.source === definition.source) return;
            if (present?.plain && colorOf(definition)) return present.wear(definition);
            try {
                const texture = await this.loadTexture(definition);
                if (late()) return;
                view.looks.get(id)?.dispose();
                view.looks.set(id, new ProjectedMaterial(definition, texture, view));
            } catch (error) {
                if (!this.disposed) this.onError("material", error, definition);
            }
        }));
        if (late()) return;
        for (const [id, material] of view.looks) {
            if (worn.includes(id)) continue;
            material.dispose();
            view.looks.delete(id);
        }
        for (const [mesh, original] of view.originals) mesh.material = Array.isArray(original) ? [...original] : original;
        for (const part of view.parts) {
            const material = view.looks.get(parts[part.id]);
            if (!material) continue;
            if (!material.plain) shapeOf(part);
            if (part.slot === null) part.mesh.material = material;
            else part.mesh.material[part.slot] = material;
        }
        this.applyLooks(view);
        this.dirty = true;
    }

    loadTexture(definition) {
        const plain = colorOf(definition) !== null, url = plain ? "plain" : this.materialUrl(definition);
        let pending = this.textures.get(url);
        if (!pending) {
            pending = plain ? Promise.resolve(plainTile()) : loadTile(url, definition.extent);
            pending.catch(() => this.textures.delete(url));
            this.textures.set(url, pending);
        }
        return pending;
    }

    disposeView(view) {
        for (const [mesh, original] of view.originals) mesh.material = original;
        view.looks.forEach((material) => material.dispose());
        view.light?.environment.dispose();
        disposeTree(view.root);
    }

    syncGrid(state) {
        const key = state.grid ? this.scale.toFixed(4) : "";
        if (key === this.gridKey) return;
        this.gridKey = key;
        if (this.grid) {
            this.scene.remove(this.grid);
            this.grid.dispose();
            this.grid = null;
        }
        if (!key) return;
        // One cell is 50 real centimeters.
        this.grid = new THREE.GridHelper(20 / this.scale, 40, 0x0b8ce9, 0xffffff);
        this.grid.position.y = .003;
        Object.assign(this.grid.material, {transparent: true, opacity: .45, depthWrite: false});
        this.scene.add(this.grid);
    }

    // Pointer

    setShift(active) {
        if (this.shift === active) return;
        this.shift = active;
        this.sync();
    }

    aim({clientX, clientY}) {
        const box = this.renderer.domElement.getBoundingClientRect();
        const pointer = new THREE.Vector2((clientX - box.left) / box.width * 2 - 1, 1 - (clientY - box.top) / box.height * 2);
        if (Math.abs(pointer.x) > 1 || Math.abs(pointer.y) > 1) return false;
        this.raycaster.setFromCamera(pointer, this.camera);
        return true;
    }

    pick(event) {
        if (!this.state.room || !this.aim(event)) return null;
        const views = [...this.views.values()].filter((view) => view.root.visible);
        for (const hit of this.raycaster.intersectObjects(views.map((view) => view.root), true)) {
            for (const view of views) {
                const candidates = view.parts.filter((part) => part.mesh === hit.object);
                if (!candidates.length) continue;
                const part = candidates.find((item) => item.slot === (hit.face?.materialIndex ?? 0)) ?? candidates[0];
                return {objectId: view.id, partId: part.id};
            }
        }
        return null;
    }

    /** Point of the room under the pointer, in the coordinates of the scene. */
    roomPoint(event) {
        if (!this.roomMesh || !this.aim(event)) return null;
        return this.raycaster.intersectObject(this.roomMesh, true)[0]?.point.toArray() ?? null;
    }

    /** Where a model dropped on the view should stand: the surface under the pointer, or the floor. */
    dropPoint(event) {
        const point = this.roomPoint(event);
        if (point || !this.aim(event)) return point;
        const ground = this.raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0)), new THREE.Vector3());
        return ground && ground.length() < 20 ? ground.toArray() : null;
    }

    get onGizmo() { return Boolean(this.gizmo.object && this.gizmo.axis); }

    pointerDown(event) {
        if (event.button !== 0 || event.target !== this.renderer.domElement) return;
        const {state} = this;
        this.press = {x: event.clientX, y: event.clientY};
        if (state.measuring) {
            // The camera stays still while a line is drawn.
            this.orbit.enabled = false;
            return this.onMeasure("down", this.roomPoint(event));
        }
        if (state.job || this.onGizmo) return;
        // Dragging the selected object slides it on the plane where it stands.
        const hit = this.pick(event), view = hit?.objectId === state.selected ? this.views.get(hit?.objectId) : null;
        if (!view) return;
        const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 1, 0), view.root.position);
        const point = this.raycaster.ray.intersectPlane(plane, new THREE.Vector3());
        if (!point) return;
        this.orbit.enabled = false;
        this.drag = {id: view.id, plane, offset: view.root.position.clone().sub(point), moved: false};
    }

    farFromPress(event) { return Math.hypot(event.clientX - this.press.x, event.clientY - this.press.y) > 4; }

    pointerMove(event) {
        if (this.state.measuring) return this.onMeasure("move", this.roomPoint(event));
        const {drag} = this;
        if (!drag || !this.press) return;
        if (!drag.moved) {
            if (!this.farFromPress(event)) return;
            drag.moved = true;
            this.gesture++;
        }
        if (!this.aim(event)) return;
        const point = this.raycaster.ray.intersectPlane(drag.plane, new THREE.Vector3());
        if (!point || point.distanceTo(this.camera.position) > 60) return;
        point.add(drag.offset);
        const step = this.state.snap || event.shiftKey ? SNAP.move / this.scale : 0;
        const snap = (value) => step ? Math.round(value / step) * step : value;
        this.store.updateObject(drag.id, {position: [snap(point.x), point.y, snap(point.z)]}, `drag-${this.gesture}`);
    }

    pointerUp(event) {
        const {press, drag} = this;
        if (!press) return;
        const moved = this.farFromPress(event);
        this.press = this.drag = null;
        if (!this.gizmo.dragging) this.orbit.enabled = true;
        if (drag?.moved) return this.store.endGroup();
        if (event.type !== "pointerup") return;
        if (this.state.measuring) return this.onMeasure(moved ? "drag-end" : "up", this.roomPoint(event));
        if (!moved && !this.gizmo.dragging && !this.onGizmo) this.onPick(this.pick(event), event);
    }

    /** Double click: the selected object goes on that surface, even a table or a shelf. */
    placeOnSurface(event) {
        const {selected, measuring, job} = this.state;
        if (!selected || measuring || job || event.target !== this.renderer.domElement) return;
        const point = this.roomPoint(event);
        if (point) this.store.updateObject(selected, {position: point});
    }

    commitGizmo() {
        const root = this.gizmo.object, object = this.store.selection;
        if (!root || !object || !this.gizmo.dragging) return;
        const group = `gizmo-${this.gesture}`;
        if (this.state.tool === "translate") return this.store.updateObject(object.id, {position: root.position.toArray()}, group);
        if (this.state.tool === "rotate") {
            return this.store.updateObject(object.id, {rotation: [root.rotation.x, root.rotation.y, root.rotation.z].map(THREE.MathUtils.radToDeg)}, group);
        }
        const next = root.scale.clone().multiplyScalar(this.scale).toArray().map((value) => Math.max(.001, Math.abs(value)));
        if (!this.state.linked) return this.store.updateObject(object.id, {scale: next}, group);
        const ratio = next.map((value, axis) => value / object.scale[axis]).reduce((a, b) => Math.abs(b - 1) > Math.abs(a - 1) ? b : a);
        this.store.updateObject(object.id, {scale: object.scale.map((value) => value * ratio)}, group);
    }

    // Interface

    clearHighlight() { this.highlights.splice(0).forEach((mesh) => mesh.removeFromParent()); }

    /** Colors some parts, to show which ones a name in the panel stands for. */
    highlight(target) {
        const key = target ? `${target.objectId}:${target.partIds}` : "";
        if (key === this.highlightKey) return;
        this.highlightKey = key;
        this.highlighted = target;
        this.clearHighlight();
        const view = target && this.views.get(target.objectId);
        for (const part of view?.parts.filter((item) => target.partIds.includes(item.id)) ?? []) {
            const material = part.slot === null ? HIGHLIGHT : part.mesh.material.map((_item, index) => index === part.slot ? HIGHLIGHT : INVISIBLE);
            const mesh = new THREE.Mesh(part.mesh.geometry, material);
            mesh.raycast = () => {};
            part.mesh.add(mesh);
            this.highlights.push(mesh);
        }
        this.sync();
    }

    /** Shows a material, with the settings it would have there, on some parts without choosing it yet. */
    preview(target) {
        const key = (item) => item && `${item.objectId}:${item.partIds}:${item.material.id}`;
        if (key(target) === key(this.previewed)) return;
        this.previewed = target;
        this.sync();
    }

    partsOf(objectId) { return this.views.get(objectId)?.parts ?? []; }

    /**
     * Chooses a visible point of every part with a material, where its cable ends: draws each part in a flat
     * color of its own and takes the pixel deepest inside the visible area.
     */
    updateAnchors() {
        const object = this.store.selection, view = object && this.views.get(object.id), {renderer, state} = this;
        const parts = view ? view.parts.filter((part) => this.store.materialOf(object, part.id)).slice(0, 255) : [];
        if (!parts.length || !object.visible || !state.room) return false;
        const width = LABELS, height = Math.max(1, Math.round(width / this.camera.aspect)), saved = [];
        const flats = parts.map((_part, index) => new THREE.MeshBasicMaterial({
            color: new THREE.Color().setRGB((index + 1) / 255, 0, 0, THREE.LinearSRGBColorSpace), side: THREE.DoubleSide,
        }));
        const paint = (mesh, slot) => flats[parts.findIndex((part) => part.mesh === mesh && part.slot === slot)] ?? DEPTH_ONLY;
        for (const root of [this.roomGroup, this.objectGroup]) {
            root.traverse((mesh) => {
                if (!mesh.isMesh) return;
                saved.push([mesh, mesh.material]);
                mesh.material = this.highlights.includes(mesh) ? INVISIBLE
                    : Array.isArray(mesh.material) ? mesh.material.map((_item, slot) => paint(mesh, slot)) : paint(mesh, null);
            });
        }
        const extras = [this.gizmo.getHelper(), this.grid].filter(Boolean).map((item) => [item, item.visible]), pixels = new Uint8Array(width * height * 4);
        extras.forEach(([item]) => { item.visible = false; });
        this.labels.setSize(width, height);
        try {
            renderer.setRenderTarget(this.labels);
            renderer.clear();
            renderer.render(this.scene, this.camera);
            renderer.readRenderTargetPixels(this.labels, 0, 0, width, height, pixels);
        } finally {
            renderer.setRenderTarget(null);
            saved.forEach(([mesh, material]) => { mesh.material = material; });
            extras.forEach(([item, visible]) => { item.visible = visible; });
            flats.forEach((material) => material.dispose());
        }
        const centers = innermostPixels(Uint8Array.from({length: width * height}, (_value, index) => pixels[index * 4]), width, height);
        parts.forEach((part, index) => {
            const center = centers.get(index + 1);
            part.anchor = null;
            if (!center) return;
            this.raycaster.setFromCamera(new THREE.Vector2((center.x + .5) / width * 2 - 1, (center.y + .5) / height * 2 - 1), this.camera);
            const hit = this.raycaster.intersectObject(part.mesh, false).find((item) => part.slot === null || item.face?.materialIndex === part.slot);
            if (hit) part.anchor = {point: part.mesh.worldToLocal(hit.point), depth: center.depth};
        });
        return true;
    }

    /** Where the cable of a part ends on the screen, or null while the part cannot be seen. A larger `depth` is a wider visible area. */
    partAnchor(part) {
        if (!part.anchor) return null;
        const spot = this.project(part.mesh.localToWorld(part.anchor.point.clone()));
        return spot.visible ? {x: spot.x, y: spot.y, depth: part.anchor.depth} : null;
    }

    /** Rectangle around an object on the screen. */
    objectBounds(objectId) {
        const view = this.views.get(objectId);
        if (!view) return null;
        const half = new THREE.Vector3(...view.size).multiplyScalar(.5), points = [];
        for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
            const spot = this.project(view.root.localToWorld(new THREE.Vector3(x, y, z).multiply(half).add(view.center)));
            if (spot.visible) points.push(spot);
        }
        if (!points.length) return null;
        const [across, down] = ["x", "y"].map((axis) => points.map((point) => point[axis]));
        return {left: Math.min(...across), right: Math.max(...across), top: Math.min(...down), bottom: Math.max(...down)};
    }

    /** Real size in meters at scale 1, or null until the model is loaded. */
    naturalSize(objectId) { return this.views.get(objectId)?.size ?? null; }

    project(point) {
        const {x, y, z} = point.clone().project(this.camera);
        return {x: (x + 1) / 2 * this.mount.clientWidth, y: (1 - y) / 2 * this.mount.clientHeight, visible: Math.abs(z) < 1};
    }

    projectPoint(point) { return this.project(new THREE.Vector3(...point)); }

    /** Ends of the edge that stands for width, height or depth: at the front, on the left and on the right. */
    dimensionEdge(objectId, axis) {
        const view = this.views.get(objectId);
        if (!view) return null;
        const half = new THREE.Vector3(...view.size).multiplyScalar(.5);
        const start = new THREE.Vector3(axis === 2 ? half.x : -half.x, -half.y, axis === 2 ? -half.z : half.z);
        const end = start.clone().setComponent(axis, half.getComponent(axis));
        return [start, end].map((corner) => this.project(view.root.localToWorld(corner.add(view.center))));
    }

    // Saved images

    async settled() {
        await Promise.all([...this.views.values()].map((view) => view.ready));
        this.updateLights();
    }

    /**
     * The objects alone on a transparent background, from the pose of the photo and with what the room covers
     * cut away. Returns the cropped canvas and its position.
     */
    async capture() {
        await this.settled();
        const size = drawingSize(this.state.photo);
        const layer = this.drawLayer(size), box = opaqueBounds(layer);
        if (!box) return {size};
        const objects = document.createElement("canvas");
        objects.width = box.width;
        objects.height = box.height;
        objects.getContext("2d").drawImage(layer, -box.x, -box.y);
        return {size, position: [box.x, box.y], objects};
    }

    drawLayer({width, height}) {
        const canvas = document.createElement("canvas"), {renderer, state} = this;
        canvas.width = width;
        canvas.height = height;
        const context = canvas.getContext("2d");
        const shot = new THREE.PerspectiveCamera(42, state.photo.width / state.photo.height, this.camera.near, this.camera.far);
        this.applyPose(shot, calibratedPose(state.room));
        const extras = [this.gizmo.getHelper(), this.grid, ...this.highlights].filter(Boolean).map((item) => [item, item.visible]);
        const ratio = renderer.getPixelRatio();
        extras.forEach(([item]) => { item.visible = false; });
        this.syncVisibility(true);
        renderer.setPixelRatio(1);
        try {
            for (let y = 0; y < height; y += TILE) {
                for (let x = 0; x < width; x += TILE) {
                    const across = Math.min(TILE, width - x), down = Math.min(TILE, height - y);
                    renderer.setSize(across, down, false);
                    shot.setViewOffset(width, height, x, y, across, down);
                    renderer.render(this.scene, shot);
                    context.drawImage(renderer.domElement, x, y);
                }
            }
        } finally {
            extras.forEach(([item, visible]) => { item.visible = visible; });
            this.syncVisibility();
            renderer.setPixelRatio(ratio);
            this.resize();
            renderer.render(this.scene, this.camera);
        }
        return canvas;
    }

    /** Middle of some parts of an object, in its meters at scale 1. */
    centerOf(objectId, partIds) {
        const box = new THREE.Box3();
        for (const part of this.partsOf(objectId)) {
            if (!partIds.includes(part.id)) continue;
            const {min, max} = shapeOf(part);
            box.union(new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max)));
        }
        return box.getCenter(new THREE.Vector3()).toArray().map((value) => Number(value.toFixed(5)));
    }

    /**
     * Real surface of some parts, in square meters and by the way it faces, see shape.js, and the side of the largest one:
     * its second measure, so that a long narrow piece does not mislead.
     */
    surfaceOf(object, parts) {
        const {scale} = object, flat = [0, 1, 2].map((axis) => scale[(axis + 1) % 3] * scale[(axis + 2) % 3]);
        const factors = [...flat, ...flat.map((value, axis) => scale[axis] * Math.sqrt(value))];
        const shapes = parts.map(shapeOf), sides = shapes.map(({min, max}) => max.map((value, axis) => (value - min[axis]) * scale[axis]).sort((a, b) => b - a)[1]);
        return {areas: factors.map((factor, face) => shapes.reduce((total, {areas}) => total + areas[face] * factor, 0)), span: Math.max(.05, ...sides)};
    }
}

/** Smallest rectangle with everything that is not transparent. */
function opaqueBounds(canvas) {
    const {width, height} = canvas, {data} = canvas.getContext("2d").getImageData(0, 0, width, height);
    let left = width, right = -1, top = height, bottom = -1;
    for (let y = 0, index = 3; y < height; y++) {
        for (let x = 0; x < width; x++, index += 4) {
            if (!data[index]) continue;
            if (x < left) left = x;
            if (x > right) right = x;
            if (y < top) top = y;
            bottom = y;
        }
    }
    return right < 0 ? null : {x: left, y: top, width: right - left + 1, height: bottom - top + 1};
}
