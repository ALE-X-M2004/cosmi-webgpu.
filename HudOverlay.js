import * as THREE from 'three/webgpu';
import { formatDistance } from '../core/constants.js';

export class HudOverlay {
  constructor(floatingOrigin, controller, isWebGPU, reversedZ) {
    this.origin = floatingOrigin;
    this.controller = controller;
    this.telemetryEl = document.getElementById('telemetry');
    this.markersRoot = document.getElementById('markers');
    this.controlsRoot = document.getElementById('controls');
    this.markerEls = new Map();
    this._tmpVec = new THREE.Vector3();
    this._fpsFrames = 0;
    this._fpsTime = 0;
    this._fps = 60;

    // Backend badges
    const badgesEl = document.getElementById('badges');
    badgesEl.innerHTML = `
      <span class="badge ${isWebGPU ? 'gpu' : 'gl'}">${isWebGPU ? 'WebGPU' : 'WebGL 2 Fallback'}</span>
      <span class="badge rz">${reversedZ ? 'Reversed-Z ON' : 'Standard Z'}</span>
    `;

    this._buildButtons();
    this._buildMarkers();
  }

  _buildButtons() {
    const actions = [
      { label: 'Earth', fn: () => this.controller.flyTo('earth', 12_000) },
      { label: 'LEO (400 km)', fn: () => this.controller.flyTo('earth', 400) },
      { label: 'Moon (384,400 km)', fn: () => this.controller.flyTo('moon', 3_500) },
      { label: 'True-Scale Gap', fn: () => this.controller.setOverview() },
      { label: 'Sun (1 AU)', fn: () => this.controller.flyTo('sun', 2_400_000, 2.5) },
    ];

    for (const act of actions) {
      const btn = document.createElement('button');
      btn.textContent = act.label;
      btn.addEventListener('click', act.fn);
      this.controlsRoot.appendChild(btn);
    }
  }

  _buildMarkers() {
    for (const body of this.origin.bodies.values()) {
      const el = document.createElement('div');
      el.className = 'marker';
      el.innerHTML = `<div class="marker-box"></div><div class="marker-label"></div>`;
      el.addEventListener('click', () => this.controller.flyTo(body.id));
      this.markersRoot.appendChild(el);
      this.markerEls.set(body.id, { el, label: el.querySelector('.marker-label') });
    }
  }

  update(camera, dt) {
    this._fpsFrames++;
    this._fpsTime += dt;
    if (this._fpsTime >= 0.5) {
      this._fps = Math.round(this._fpsFrames / this._fpsTime);
      this._fpsFrames = 0;
      this._fpsTime = 0;
    }

    const active = this.origin.get(this.controller.targetId);
    const distFromCenter = this.origin.cameraPos.distanceTo(active.pos);
    const surfaceAlt = Math.max(0, distFromCenter - active.radiusKm);
    const distToEarth = this.origin.cameraPos.distanceTo(this.origin.get('earth').pos);

    this.telemetryEl.innerHTML = `
      Target: <b>${active.name}</b><br>
      Altitude: <b>${formatDistance(surfaceAlt)}</b><br>
      From Earth: <b>${formatDistance(distToEarth)}</b><br>
      Frame: <b>Planetary 1:1 (km)</b> | <b>${this._fps} FPS</b>
    `;

    // Update 2D reticles
    const w = window.innerWidth;
    const h = window.innerHeight;

    for (const body of this.origin.bodies.values()) {
      const entry = this.markerEls.get(body.id);
      const dist = this.origin.cameraPos.distanceTo(body.pos) - body.radiusKm;

      // Hide reticle when very close so it doesn't clutter the planet
      if (dist < body.radiusKm * 3.5) {
        entry.el.style.display = 'none';
        continue;
      }

      // Check view-space Z < 0 (safe with Reversed-Z)
      this._tmpVec.copy(body.group.position).applyMatrix4(camera.matrixWorldInverse);
      if (this._tmpVec.z >= 0) {
        entry.el.style.display = 'none';
        continue;
      }

      this._tmpVec.copy(body.group.position).project(camera);
      const x = (this._tmpVec.x * 0.5 + 0.5) * w;
      const y = (-this._tmpVec.y * 0.5 + 0.5) * h;

      if (x < -40 || x > w + 40 || y < -40 || y > h + 40) {
        entry.el.style.display = 'none';
        continue;
      }

      entry.el.style.display = 'flex';
      entry.el.style.left = `${x}px`;
      entry.el.style.top = `${y}px`;
      entry.label.textContent = `${body.name} · ${formatDistance(dist)}`;
    }
  }
}
