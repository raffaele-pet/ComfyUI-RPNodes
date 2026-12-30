import * as THREE from "./vendor/three-0.185.1.mjs";
import {colorOf, turnedFaces} from "./scene.js";

/** Roughness and metalness by category, for the preview. The others are matte. */
const FINISH = {Metal: [.38, .85], Leather: [.55, 0], "Glass and ceramic": [.15, 0], Plastic: [.5, 0]};

/** Loads the picture of a material. `extent` is the part of the declared width it covers, see `prepareTile`. */
export async function loadTile(url, extent = 1) {
    const texture = await new THREE.TextureLoader().loadAsync(url);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8;
    texture.userData.extent = new THREE.Vector2(extent, extent * texture.image.height / texture.image.width);
    return texture;
}

/** White, for the materials that are only a color. */
export function plainTile() {
    const texture = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    texture.needsUpdate = true;
    texture.userData.extent = new THREE.Vector2(1, 1);
    return texture;
}

/** From the object to the piece the vertex belongs to, see shape.js. Positions leave from here in real meters. */
const VERTEX = `
    uniform mat4 rpFrame;
    uniform vec3 rpSize;
    uniform vec3 rpPivot;
    attribute vec4 rpBase;
    attribute vec3 rpCenter;
    attribute vec2 rpRound;
    varying vec3 vRpPosition;
    varying vec3 vRpNormal;
    flat varying vec3 vRpCenter;
    flat varying vec2 vRpRound;
    vec3 rpTurn(vec4 way, vec3 point) { return point + 2.0 * cross(way.xyz, cross(way.xyz, point) + way.w * point); }`;

const PLACE = `
    vec4 rpBack = vec4(-rpBase.xyz, rpBase.w);
    vec3 rpLength = vec3(length(rpSize * rpTurn(rpBack, vec3(1, 0, 0))), length(rpSize * rpTurn(rpBack, vec3(0, 1, 0))), length(rpSize * rpTurn(rpBack, vec3(0, 0, 1))));
    vRpPosition = rpTurn(rpBase, (rpFrame * modelMatrix * vec4(transformed, 1.0)).xyz / rpSize - rpPivot) * rpLength;
    vRpCenter = rpTurn(rpBase, rpCenter - rpPivot) * rpLength;
    int rpAxis = int(rpRound.y);
    vRpRound = vec2(rpRound.x * sqrt(rpLength[(rpAxis + 1) % 3] * rpLength[(rpAxis + 2) % 3]), rpRound.y);
    vRpNormal = rpTurn(rpBase, normalize(mat3(rpFrame) * inverseTransformDirection(normalize(normalMatrix * objectNormal), viewMatrix)));`;

const FRAGMENT = `
    uniform sampler2D rpMap;
    uniform vec2 rpTile;
    uniform vec3 rpSides;
    uniform vec3 rpRing;
    uniform vec3 rpShift;
    uniform float rpSharp;
    uniform float rpJoint;
    uniform float rpOlder;
    uniform float rpMatte;
    varying vec3 vRpPosition;
    varying vec3 vRpNormal;
    flat varying vec3 vRpCenter;
    flat varying vec2 vRpRound;

    // The slopes come with the point: where a texture starts again they would jump, and draw a line.
    vec3 rpSample(vec2 point, vec2 right, vec2 down, float angle) {
        mat2 way = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
        return textureGrad(rpMap, way * point / rpTile + .5 * (1.0 - rpOlder), way * right / rpTile, way * down / rpTile).rgb;
    }

    // One of the three sides, seen from outside.
    vec2 rpSide(int axis, vec3 point, vec3 outside) {
        return axis == 0 ? vec2(-outside.x * point.z, point.y) : axis == 1 ? vec2(point.x, -outside.y * point.z) : vec2(outside.z * point.x, point.y);
    }

    vec3 rpFlat(int axis, vec3 outside, vec3 right, vec3 down) {
        return rpSample(rpSide(axis, vRpPosition - rpShift, outside), rpSide(axis, right, outside), rpSide(axis, down, outside), rpSides[axis]);
    }

    // Around a round piece, upright on its front, or on its top when it lies towards the viewer. It joins on the other side.
    vec3 rpAround(int axis, vec3 right, vec3 down) {
        vec3 away = vRpPosition - vRpCenter;
        vec2 spoke = axis == 0 ? away.zy : axis == 1 ? away.zx : away.yx;
        float angle = atan(spoke.y, spoke.x), again = angle < 0.0 ? angle + PI2 : angle;
        vec2 slope = vec2(dFdx(angle), dFdy(angle)), other = vec2(dFdx(again), dFdy(again));
        slope = vec2(abs(slope.x) < abs(other.x) ? slope.x : other.x, abs(slope.y) < abs(other.y) ? slope.y : other.y) * vRpRound.x;
        float arc = angle * vRpRound.x, back = arc - sign(angle) * PI2 * vRpRound.x;
        vec2 point, far;
        if (axis == 0) {
            point = vec2(vRpPosition.x - rpShift.x, arc - rpShift.y + rpShift.z);
            far = vec2(point.x, back - rpShift.y + rpShift.z);
            right.xy = vec2(right.x, slope.x);
            down.xy = vec2(down.x, slope.y);
        } else {
            vec2 moved = axis == 1 ? vec2(rpShift.x - rpShift.z, vRpPosition.y - rpShift.y) : vec2(rpShift.x - rpShift.y, rpShift.z - vRpPosition.z);
            point = vec2(arc - moved.x, moved.y);
            far = vec2(back - moved.x, moved.y);
            right.xy = vec2(slope.x, axis == 1 ? right.y : -right.z);
            down.xy = vec2(slope.y, axis == 1 ? down.y : -down.z);
        }
        float joining = .5 * smoothstep(1.0 - rpJoint, 1.0, abs(angle) / PI);
        return mix(rpSample(point, right.xy, down.xy, rpRing[axis]), rpSample(far, right.xy, down.xy, rpRing[axis]), joining);
    }

    vec3 rpColor() {
        vec3 way = normalize(vRpNormal), right = dFdx(vRpPosition), down = dFdy(vRpPosition);
        // Scenes saved before the pivot had two sides mirrored.
        vec3 outside = mix(vec3(way.x < 0.0 ? -1 : 1, way.y < 0.0 ? -1 : 1, way.z < 0.0 ? -1 : 1), vec3(-1, -1, 1), rpOlder);
        vec3 color = vec3(0);
        if (vRpRound.x > 0.0) {
            int axis = int(vRpRound.y);
            float end = abs(way[axis]);
            vec2 weight = pow(vec2(sqrt(max(0.0, 1.0 - end * end)), end), vec2(rpSharp));
            color = (rpAround(axis, right, down) * weight.x + rpFlat(axis, outside, right, down) * weight.y) / (weight.x + weight.y);
        } else {
            vec3 weight = pow(abs(way), vec3(rpSharp));
            color = (rpFlat(0, outside, right, down) * weight.x + rpFlat(1, outside, right, down) * weight.y
                + rpFlat(2, outside, right, down) * weight.z) / (weight.x + weight.y + weight.z);
        }
        return color;
    }`;

/** Lays a texture on the shape of a part, in real meters: no UVs needed, and the pattern has the same size on every part. */
export class ProjectedMaterial extends THREE.MeshStandardMaterial {
    /** `frame` brings the scene to the object in meters and `scale` is the one of the object. Both follow it. */
    constructor(definition, texture, {frame, scale}) {
        const [roughness, metalness] = FINISH[definition.category] ?? [.85, 0];
        super({roughness, metalness, side: THREE.DoubleSide, transparent: definition.opacity !== undefined, opacity: definition.opacity ?? 1});
        // For the parts whose pieces need nothing special, see `fitTexture`.
        this.defaultAttributeValues = {rpBase: [0, 0, 0, 1], rpCenter: [0, 0, 0], rpRound: [0, 0]};
        this.extent = texture.userData.extent;
        this.uniforms = {
            rpMap: {value: texture}, rpFrame: {value: frame}, rpSize: {value: scale}, rpPivot: {value: new THREE.Vector3()},
            rpTile: {value: new THREE.Vector2(1, 1)}, rpSides: {value: new THREE.Vector3()}, rpRing: {value: new THREE.Vector3()}, rpShift: {value: new THREE.Vector3()},
            rpSharp: {value: 8}, rpJoint: {value: .1}, rpOlder: {value: 0},
            // Fabric, wood and stone: without the base reflection their color is the one of the picture, not a bit grayer.
            rpMatte: {value: FINISH[definition.category] ? 0 : 1},
        };
        this.wear(definition);
    }

    /** Takes the name, and the color when it is one: while it is being chosen it changes at every step of the pointer. */
    wear(definition) {
        this.source = definition.source;
        this.name = definition.label;
        this.plain = Boolean(colorOf(definition));
        if (this.plain) this.color.set(colorOf(definition));
    }

    setLook(look) {
        const {uniforms} = this, angles = turnedFaces(look).map(THREE.MathUtils.degToRad);
        uniforms.rpTile.value.copy(this.extent).multiplyScalar(Math.max(.001, look.tile));
        uniforms.rpSides.value.fromArray(angles);
        uniforms.rpRing.value.fromArray(angles, 3);
        uniforms.rpShift.value.fromArray(look.shift);
        uniforms.rpPivot.value.fromArray(look.pivot ?? [0, 0, 0]);
        uniforms.rpOlder.value = look.pivot ? 0 : 1;
        uniforms.rpSharp.value = 64 ** (1 - look.blend);
        uniforms.rpJoint.value = Math.max(.004, .4 * look.blend ** 2);
    }

    onBeforeCompile(shader) {
        Object.assign(shader.uniforms, this.uniforms);
        shader.vertexShader = shader.vertexShader
            .replace("#include <common>", `#include <common>${VERTEX}`)
            .replace("#include <project_vertex>", `#include <project_vertex>${PLACE}`);
        shader.fragmentShader = shader.fragmentShader
            .replace("#include <common>", `#include <common>${FRAGMENT}`)
            .replace("#include <map_fragment>", "diffuseColor.rgb *= rpColor();")
            .replace("#include <lights_physical_fragment>", `#include <lights_physical_fragment>
                float rpShine = 1.0 - rpMatte;
                material.specularColor *= rpShine;
                material.specularColorBlended *= rpShine;
                material.specularF90 *= rpShine;`);
    }

    customProgramCacheKey() { return "rp-projected"; }
}
