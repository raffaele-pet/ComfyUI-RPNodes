import * as THREE from "./vendor/three-0.185.1.mjs";
/** Side of the six views that measure the light: a few pixels are enough. */
const FACE = 24;
/** How much of the room's tint reaches the objects: with all of it the chosen materials would no longer be recognizable. */
const TINT = .45;
/** Share of light that comes equally from every side: it keeps materials readable on the shaded side of a dark room. */
const EVEN = .45;
const LUMA = new THREE.Vector3(.2126, .7152, .0722);
const luminance = (color) => color.dot(LUMA);
/**
 * Measures the light from the photo projected on the 3D room, with nothing to set up: next to a green wall
 * an object takes a little green, near the window it is brighter.
 */
export class RoomLight {
    renderer;
    scene = new THREE.Scene();
    target = new THREE.WebGLCubeRenderTarget(FACE, { type: THREE.FloatType });
    eye = new THREE.CubeCamera(.03, 200, this.target);
    generator;
    room;
    /** How bright something white looks in this photo. */
    white;
    constructor(renderer, mesh) {
        this.renderer = renderer;
        this.generator = new THREE.PMREMGenerator(renderer);
        this.room = mesh.clone();
        let photo = null;
        this.room.traverse((child) => {
            if (!(child instanceof THREE.Mesh)) return;
            photo ??= child.material.map;
            const material = new THREE.MeshBasicMaterial({ map: child.material.map, side: THREE.DoubleSide });
            // A photo clips the lights: windows and lamps shine more than they look.
            material.onBeforeCompile = (shader) => {
                shader.fragmentShader = shader.fragmentShader.replace("#include <opaque_fragment>", `
          float rpLight = dot(outgoingLight, vec3(.2126, .7152, .0722));
          outgoingLight = mix(vec3(rpLight), outgoingLight, ${TINT}) * (1.0 + 5.0 * smoothstep(.75, 1.0, rpLight));
          #include <opaque_fragment>`);
            };
            child.material = material;
        });
        const { tone, white } = readTone(photo);
        this.white = white;
        // What the photo does not show counts as its average.
        const grey = tone.r * LUMA.x + tone.g * LUMA.y + tone.b * LUMA.z;
        this.scene.background = tone.lerp(new THREE.Color(grey, grey, grey), 1 - TINT);
        this.scene.add(this.room);
    }
    /** `origin` is the offset of the room, `viewer` the position of the camera. */
    at(position, origin, viewer) {
        this.room.position.copy(origin);
        this.room.updateMatrixWorld(true);
        this.eye.position.copy(position);
        this.eye.updateMatrixWorld(true);
        this.eye.update(this.renderer, this.scene);
        const facing = viewer.clone().sub(position).setY(0).normalize(), up = new THREE.Vector3(0, 1, 0);
        const total = new THREE.Vector3(), flow = new THREE.Vector3(), above = new THREE.Vector3(), front = new THREE.Vector3(), strongest = new THREE.Vector3();
        let weightAbove = 0, weightFront = 0, sum = 0;
        const pixels = new Float32Array(FACE * FACE * 4), ray = new THREE.Vector3(), light = new THREE.Vector3();
        this.eye.children.slice(0, 6).forEach((child, face) => {
            this.renderer.readRenderTargetPixels(this.target, 0, 0, FACE, FACE, pixels, face);
            const camera = child;
            for (let index = 0; index < FACE * FACE; index++) {
                const x = (index % FACE + .5) / FACE * 2 - 1, y = (Math.floor(index / FACE) + .5) / FACE * 2 - 1;
                const solid = (1 + x * x + y * y) ** -1.5;
                ray.set(x, y, .5).unproject(camera).sub(position).normalize();
                light.fromArray(pixels, index * 4).multiplyScalar(solid);
                total.add(light);
                sum += solid;
                flow.addScaledVector(ray, luminance(light));
                const top = Math.max(0, ray.dot(up)), ahead = Math.max(0, ray.dot(facing));
                above.addScaledVector(light, top);
                weightAbove += solid * top;
                front.addScaledVector(light, ahead);
                weightFront += solid * ahead;
                if (luminance(light) > solid) strongest.add(light);
            }
        });
        const received = above.multiplyScalar(.35 / weightAbove).add(front.multiplyScalar(.65 / weightFront));
        const mean = total.clone().divideScalar(sum);
        /** How much the light comes from one side: from 0, all diffused, to 1. */
        const directed = THREE.MathUtils.clamp(flow.length() / Math.max(1e-6, luminance(total)), 0, 1);
        const share = THREE.MathUtils.clamp(directed * 1.5, .15, .35);
        // A shaded corner is darker than the room, but the camera makes up for part of it.
        const level = this.white * THREE.MathUtils.clamp(Math.sqrt(luminance(received) / Math.max(1e-6, luminance(mean))), .9, 1.1);
        const color = (luminance(strongest) > 0 ? strongest : total).clone();
        color.divideScalar(Math.max(1e-6, luminance(color))).multiplyScalar(level * share * Math.PI);
        const direction = flow.lengthSq() ? flow.normalize() : up;
        // Seen from the camera, the three parts always add up to `level`: the atmosphere changes, the material does not.
        const reached = share * (.35 * Math.max(0, direction.dot(up)) + .65 * Math.max(0, direction.dot(facing)));
        const reflection = level / Math.max(1e-6, luminance(received));
        return {
            environment: this.generator.fromScene(this.scene, .03, .03, 200, { size: 128, position }),
            intensity: reflection * (1 - EVEN - reached), reflection,
            ambient: mean.divideScalar(Math.max(1e-6, luminance(mean))).multiplyScalar(level * EVEN * Math.PI),
            direction, color,
        };
    }
    dispose() {
        this.room.traverse((child) => { if (child instanceof THREE.Mesh)
            child.material.dispose(); });
        this.target.dispose();
        this.generator.dispose();
    }
}
/** Average tone of the photo and brightness of its whites, windows excluded. */
function readTone(texture) {
    const canvas = document.createElement("canvas"), side = 48;
    canvas.width = canvas.height = side;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!texture?.image) return { tone: new THREE.Color(.5, .5, .5), white: .85 };
    context.drawImage(texture.image, 0, 0, side, side);
    const { data } = context.getImageData(0, 0, side, side), tone = new THREE.Color(0, 0, 0), pixel = new THREE.Color(), lights = [];
    for (let index = 0; index < data.length; index += 4) {
        pixel.setRGB(data[index] / 255, data[index + 1] / 255, data[index + 2] / 255, THREE.SRGBColorSpace);
        tone.add(pixel);
        lights.push(pixel.r * LUMA.x + pixel.g * LUMA.y + pixel.b * LUMA.z);
    }
    lights.sort((a, b) => a - b);
    return { tone: tone.multiplyScalar(1 / lights.length), white: THREE.MathUtils.clamp(lights[Math.floor(lights.length * .93)] / .78, .78, 1) };
}
