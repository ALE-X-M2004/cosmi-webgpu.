import * as THREE from 'three/webgpu';
import { uniform } from 'three/tsl';
import { SCALE, SUN_DIR_UNIT } from '../core/constants.js';
import { Vec3D } from '../core/FloatingOrigin.js';
import {
  createEarthMaterial,
  createAtmosphereMaterial,
  createMoonMaterial,
} from '../shaders/planetTSL.js';

export function buildEarthMoonSystem(scene, floatingOrigin) {
  const sunDirVec = new THREE.Vector3(...SUN_DIR_UNIT);
  const uSunDir = uniform(sunDirVec);

  // --- Earth at (0, 0, 0) ---
  const earthGroup = new THREE.Group();
  const earthMesh = new THREE.Mesh(
    new THREE.SphereGeometry(SCALE.EARTH_RADIUS_KM, 96, 64),
    createEarthMaterial(uSunDir)
  );
  const atmoMesh = new THREE.Mesh(
    new THREE.SphereGeometry(SCALE.EARTH_ATMO_RADIUS_KM, 96, 64),
    createAtmosphereMaterial(uSunDir)
  );
  earthGroup.add(earthMesh, atmoMesh);
  scene.add(earthGroup);

  floatingOrigin.register({
    id: 'earth',
    name: 'Earth',
    radiusKm: SCALE.EARTH_RADIUS_KM,
    pos: new Vec3D(0, 0, 0),
    group: earthGroup,
    spinMesh: earthMesh,
  });

  // --- Moon at true 384,400 km distance ---
  const moonGroup = new THREE.Group();
  const moonMesh = new THREE.Mesh(
    new THREE.SphereGeometry(SCALE.MOON_RADIUS_KM, 64, 48),
    createMoonMaterial(uSunDir)
  );
  moonGroup.add(moonMesh);
  scene.add(moonGroup);

  floatingOrigin.register({
    id: 'moon',
    name: 'Moon',
    radiusKm: SCALE.MOON_RADIUS_KM,
    pos: new Vec3D(SCALE.EARTH_MOON_DIST_KM, 0, 0),
    group: moonGroup,
    spinMesh: moonMesh,
  });

  // --- Sun at true 1 AU (149,597,870.7 km) ---
  const sunGroup = new THREE.Group();
  const sunMesh = new THREE.Mesh(
    new THREE.SphereGeometry(SCALE.SUN_RADIUS_KM, 48, 32),
    new THREE.MeshBasicNodeMaterial({ color: 0xfffdf5 })
  );
  sunGroup.add(sunMesh);
  scene.add(sunGroup);

  floatingOrigin.register({
    id: 'sun',
    name: 'Sun (1 AU)',
    radiusKm: SCALE.SUN_RADIUS_KM,
    pos: new Vec3D(
      SUN_DIR_UNIT[0] * SCALE.KM_PER_AU,
      SUN_DIR_UNIT[1] * SCALE.KM_PER_AU,
      SUN_DIR_UNIT[2] * SCALE.KM_PER_AU
    ),
    group: sunGroup,
    spinMesh: null,
  });

  // --- Background Starfield (stays centered on GPU origin) ---
  const starCount = 12_000;
  const positions = new Float32Array(starCount * 3);
  const colors = new Float32Array(starCount * 3);
  const starRadius = 2.5e8; // 250M km dome, safely inside far plane

  for (let i = 0; i < starCount; i++) {
    const u = Math.random();
    const v = Math.random();
    const theta = 2 * Math.PI * u;
    const phi = Math.acos(2 * v - 1);
    positions[i * 3]     = starRadius * Math.sin(phi) * Math.cos(theta);
    positions[i * 3 + 1] = starRadius * Math.sin(phi) * Math.sin(theta);
    positions[i * 3 + 2] = starRadius * Math.cos(phi);

    // Realistic stellar color tint (blue-white to warm K/M dwarfs)
    const tint = Math.random();
    const lum = 0.35 + Math.pow(Math.random(), 3) * 0.65;
    colors[i * 3]     = lum * (tint > 0.7 ? 1.0 : 0.85);
    colors[i * 3 + 1] = lum * 0.92;
    colors[i * 3 + 2] = lum * (tint < 0.3 ? 1.0 : 0.82);
  }

  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  starGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const stars = new THREE.Points(
    starGeo,
    new THREE.PointsMaterial({ vertexColors: true, size: 1.0, sizeAttenuation: false, depthWrite: false })
  );
  stars.frustumCulled = false;
  scene.add(stars);

  return {
    update(dt) {
      earthMesh.rotation.y += dt * 0.015;
    },
  };
}
