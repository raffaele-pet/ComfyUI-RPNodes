import * as THREE from "./vendor/three-0.185.1.mjs";
import {colorOf} from "./scene.js";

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

/**
 * Lays a texture by projecting it along the three axes of the object, in real meters: no UVs needed, and
 * the pattern has the same size on every part.
 */
export class ProjectedMaterial extends THREE.MeshStandardMaterial {
    constructor(definition, texture, frame) {
        const [roughness, metalness] = FINISH[definition.category] ?? [.85, 0];
        super({roughness, metalness, side: THREE.DoubleSide, transparent: definition.opacity !== undefined, opacity: definition.opacity ?? 1});
        this.name = definition.label;
        this.plain = Boolean(colorOf(definition));
        if (this.plain) this.color.set(colorOf(definition));
        this.uniforms = {
            rpMap: {value: texture}, rpFrame: {value: frame}, rpTile: {value: definition.tile},
            rpExtent: {value: texture.userData.extent}, rpTurn: {value: new THREE.Vector2(1, 0)},
            // Fabric, wood and stone: without the base reflection their color is the one of the picture, not a bit grayer.
            rpMatte: {value: FINISH[definition.category] ? 0 : 1},
        };
    }

    setLook({tile, rotation}) {
        const angle = THREE.MathUtils.degToRad(rotation);
        this.uniforms.rpTile.value = Math.max(.001, tile);
        this.uniforms.rpTurn.value.set(Math.cos(angle), Math.sin(angle));
    }

    onBeforeCompile(shader) {
        Object.assign(shader.uniforms, this.uniforms);
        shader.vertexShader = shader.vertexShader
            .replace("#include <common>", "#include <common>\nuniform mat4 rpFrame;\nvarying vec3 vRpPosition;\nvarying vec3 vRpNormal;")
            .replace("#include <project_vertex>", `#include <project_vertex>
                vRpPosition = (rpFrame * modelMatrix * vec4(transformed, 1.0)).xyz;
                vRpNormal = mat3(rpFrame) * inverseTransformDirection(normalize(normalMatrix * objectNormal), viewMatrix);`);
        shader.fragmentShader = shader.fragmentShader
            .replace("#include <common>", `#include <common>
                uniform sampler2D rpMap;
                uniform float rpTile;
                uniform vec2 rpExtent;
                uniform vec2 rpTurn;
                uniform float rpMatte;
                varying vec3 vRpPosition;
                varying vec3 vRpNormal;
                vec3 rpSample(vec2 plane) {
                    vec2 turned = vec2(plane.x * rpTurn.x - plane.y * rpTurn.y, plane.x * rpTurn.y + plane.y * rpTurn.x);
                    return texture2D(rpMap, turned / (rpTile * rpExtent)).rgb;
                }`)
            .replace("#include <map_fragment>", `
                vec3 rpWeight = pow(abs(normalize(vRpNormal)), vec3(8.0));
                rpWeight /= rpWeight.x + rpWeight.y + rpWeight.z;
                diffuseColor.rgb *= rpSample(vRpPosition.zy) * rpWeight.x
                    + rpSample(vRpPosition.xz) * rpWeight.y
                    + rpSample(vRpPosition.xy) * rpWeight.z;`)
            .replace("#include <lights_physical_fragment>", `#include <lights_physical_fragment>
                float rpShine = 1.0 - rpMatte;
                material.specularColor *= rpShine;
                material.specularColorBlended *= rpShine;
                material.specularF90 *= rpShine;`);
    }

    customProgramCacheKey() { return "rp-projected"; }
}
