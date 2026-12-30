import * as THREE from "./vendor/three-0.185.1.mjs";
/**
 * The pose that matches the photo: camera.position = cameraPosition - sceneOrigin with MoGe's quaternion
 * untouched, because the room is moved by -sceneOrigin.
 */
export function calibratedPose(room) {
    if (!room) {
        const position = new THREE.Vector3(0, 1.5, 4.2);
        const quaternion = new THREE.Quaternion().setFromEuler(new THREE.Euler(-.24, 0, 0));
        return { fov: 42, position, quaternion, target: new THREE.Vector3(0, .4, 0) };
    }
    return {
        fov: room.fovY,
        position: new THREE.Vector3(...room.cameraPosition).sub(new THREE.Vector3(...room.sceneOrigin)),
        quaternion: new THREE.Quaternion(...room.cameraQuaternion),
        target: new THREE.Vector3(0, -room.sceneOrigin[1], 0),
    };
}
/**
 * Point to orbit around. The origin of the scene is on the floor, off the optical axis: looking straight at it
 * would turn the view, so this uses its projection.
 */
export function orbitTarget(pose) {
    const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(pose.quaternion);
    const projected = pose.target.clone().sub(pose.position).dot(forward);
    const distance = Number.isFinite(projected) && projected > .5 ? projected : Math.max(1, pose.position.length());
    return pose.position.clone().addScaledVector(forward, distance);
}
/** Rotation that OrbitControls would lose by rebuilding a look-at with the Y axis up every time. */
export function orbitOffset(pose, target) {
    const base = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(pose.position, target, new THREE.Vector3(0, 1, 0)));
    return base.invert().multiply(pose.quaternion).normalize();
}
