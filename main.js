import * as THREE from 'three/webgpu';
import { FloatingOrigin } from './core/FloatingOrigin.js';
import { ScaleController } from './core/ScaleController.js';
import { buildEarthMoonSystem } from './world/EarthMoonSystem.js';
import { HudOverlay } from './ui/HudOverlay.js';

async function init() {
  const renderer = new THREE.WebGPURenderer({
    antialias: true,
    reversedDepthBuffer: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  document.body.appendChild(renderer.domElement);

  await renderer.init();

  const isWebGPU = Boolean(renderer.backend?.isWebGPUBackend);

  const scene = new THREE.Scene();
  // Opaque clear color prevents premultiplied alpha artifacts in WebGPURenderer
  scene.background = new THREE.Color(0x000004);

  // Reversed-Z allows 0.1 km (100 m) near plane and 500,000,000 km (3.3 AU) far plane simultaneously
  const camera = new THREE.PerspectiveCamera(
    48,
    window.innerWidth / window.innerHeight,
    0.1,
    5e8
  );

  const floatingOrigin = new FloatingOrigin();
  const world = buildEarthMoonSystem(scene, floatingOrigin);
  const controller = new ScaleController(camera, renderer.domElement, floatingOrigin);
  const hud = new HudOverlay(floatingOrigin, controller, isWebGPU, renderer.reversedDepthBuffer);

  const timer = new THREE.Timer();
  timer.connect(document);

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  renderer.setAnimationLoop((timestamp) => {
    timer.update(timestamp);
    const dt = Math.min(timer.getDelta(), 0.1);

    world.update(dt);
    controller.update(dt);
    floatingOrigin.sync();
    hud.update(camera, dt);

    renderer.render(scene, camera);
  });
}

init().catch((err) => {
  console.error('Cosmi WebGPU boot failed:', err);
  document.getElementById('telemetry').textContent = `Init error: ${err.message}`;
});
