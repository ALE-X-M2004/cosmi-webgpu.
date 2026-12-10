import * as THREE from 'three/webgpu';
import { Vec3D } from './FloatingOrigin.js';

export class ScaleController {
  constructor(camera, domElement, floatingOrigin) {
    this.camera = camera;
    this.dom = domElement;
    this.origin = floatingOrigin;

    this.targetId = 'earth';
    this.yaw = 0.65;
    this.pitch = 0.22;
    this.targetYaw = this.yaw;
    this.targetPitch = this.pitch;

    // Distance above the active body's surface (km)
    this.altitudeKm = 14_000;
    this.targetAltitudeKm = 14_000;
    this.minAltitudeKm = 25;
    this.maxAltitudeKm = 10_000_000;

    // Warp transition state (64-bit)
    this.transition = null;
    this.lookOffset = new THREE.Vector3();
    this.activePointers = new Map();
    this.lastPinchDist = null;

    this._bindEvents();
  }

  flyTo(bodyId, altitudeKm = null, durationSec = 2.0) {
    const nextBody = this.origin.get(bodyId);
    if (!nextBody) return;

    const startCam = new Vec3D().copy(this.origin.cameraPos);
    const startLook = new Vec3D().copy(this.origin.get(this.targetId).pos);

    this.targetId = bodyId;
    this.targetAltitudeKm = altitudeKm ?? Math.max(nextBody.radiusKm * 2.4, 2_000);
    this.altitudeKm = this.targetAltitudeKm;

    this.transition = {
      elapsed: 0,
      duration: durationSec,
      startCam,
      startLook,
      endBodyId: bodyId,
    };
  }

  setOverview() {
    // Side-on view centered on Earth showing the true 384,400 km gap to the Moon
    this.transition = null;
    this.targetId = 'earth';
    this.targetYaw = Math.PI * 0.5;
    this.targetPitch = 0.14;
    this.targetAltitudeKm = 680_000;
  }

  _computeOrbitCamPos(body, yaw, pitch, altitudeKm, outVec) {
    const r = body.radiusKm + altitudeKm;
    const cosP = Math.cos(pitch);
    outVec.set(
      body.pos.x + r * cosP * Math.sin(yaw),
      body.pos.y + r * Math.sin(pitch),
      body.pos.z + r * cosP * Math.cos(yaw)
    );
    return outVec;
  }

  update(dt) {
    const damp = 1 - Math.exp(-8 * dt);
    this.yaw += (this.targetYaw - this.yaw) * damp;
    this.pitch += (this.targetPitch - this.pitch) * damp;
    this.altitudeKm += (this.targetAltitudeKm - this.altitudeKm) * damp;

    const body = this.origin.get(this.targetId);
    if (!body) return;

    // GPU camera ALWAYS sits at (0, 0, 0)
    this.camera.position.set(0, 0, 0);

    if (this.transition) {
      this.transition.elapsed += dt;
      const t = Math.min(this.transition.elapsed / this.transition.duration, 1);
      // Quintic smoothstep for clean warp acceleration/deceleration
      const s = t * t * t * (t * (t * 6 - 15) + 10);

      const endCam = this._computeOrbitCamPos(
        body, this.yaw, this.pitch, this.altitudeKm, new Vec3D()
      );
      this.origin.cameraPos.set(
        this.transition.startCam.x + (endCam.x - this.transition.startCam.x) * s,
        this.transition.startCam.y + (endCam.y - this.transition.startCam.y) * s,
        this.transition.startCam.z + (endCam.z - this.transition.startCam.z) * s
      );

      const lx = this.transition.startLook.x + (body.pos.x - this.transition.startLook.x) * s;
      const ly = this.transition.startLook.y + (body.pos.y - this.transition.startLook.y) * s;
      const lz = this.transition.startLook.z + (body.pos.z - this.transition.startLook.z) * s;

      this.lookOffset.set(
        lx - this.origin.cameraPos.x,
        ly - this.origin.cameraPos.y,
        lz - this.origin.cameraPos.z
      );
      this.camera.lookAt(this.lookOffset);

      if (t >= 1) this.transition = null;
      return;
    }

    this._computeOrbitCamPos(body, this.yaw, this.pitch, this.altitudeKm, this.origin.cameraPos);

    this.lookOffset.set(
      body.pos.x - this.origin.cameraPos.x,
      body.pos.y - this.origin.cameraPos.y,
      body.pos.z - this.origin.cameraPos.z
    );
    this.camera.lookAt(this.lookOffset);
  }

  _bindEvents() {
    this.dom.addEventListener('pointerdown', (e) => {
      this.transition = null;
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.dom.setPointerCapture(e.pointerId);
    });

    this.dom.addEventListener('pointermove', (e) => {
      if (!this.activePointers.has(e.pointerId)) return;
      const prev = this.activePointers.get(e.pointerId);
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this.activePointers.size === 1) {
        this.targetYaw -= dx * 0.005;
        this.targetPitch = Math.max(-1.48, Math.min(1.48, this.targetPitch + dy * 0.005));
      } else if (this.activePointers.size === 2) {
        const pts = [...this.activePointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this.lastPinchDist !== null) {
          const factor = this.lastPinchDist / Math.max(dist, 1);
          this.targetAltitudeKm = Math.max(
            this.minAltitudeKm,
            Math.min(this.maxAltitudeKm, this.targetAltitudeKm * factor)
          );
        }
        this.lastPinchDist = dist;
      }
    });

    const release = (e) => {
      this.activePointers.delete(e.pointerId);
      if (this.activePointers.size < 2) this.lastPinchDist = null;
    };
    this.dom.addEventListener('pointerup', release);
    this.dom.addEventListener('pointercancel', release);

    this.dom.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.transition = null;
      // Logarithmic zoom: feels identical at 50 km altitude and 500,000 km out
      const zoomFactor = Math.exp(e.deltaY * 0.0014);
      this.targetAltitudeKm = Math.max(
        this.minAltitudeKm,
        Math.min(this.maxAltitudeKm, this.targetAltitudeKm * zoomFactor)
      );
    }, { passive: false });
  }
}
