// =============================================================================
// main.js — Cosmi WebGPU v2.3 (Bug-Fixed Singularity + Clean Minimal UI) True 1:1 Multi-Scale 64-Bit Floating-Origin Engine
// =============================================================================
import * as THREE from 'three/webgpu';
import { uniform, instancedBufferAttribute, mod, float, pass } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import {
  KM_PER_AU, C_KM_S, NASA_TEX_BASE, IS_MOBILE, QUALITY_PROFILES,
  SOLAR_BODIES, LANDMARK_STARS, NEBULA_CATALOG, BLACK_HOLE_CATALOG,
  HERO_GALAXIES, LANIAKEA_TRUE, SUPERSTRUCTURES_TRUE, GAIA_STARS,
  CONSTELLATION_EDGES, raDecDistToXYZ, fmtSolarDist, fmtLightTime,
  fmtLy, fmtMly, approxRedshiftFromMly, Vec3D, makeRng, randGauss, hash2,
} from './catalog.js';
import {
  uTime, uSpectralMode, createTextures, generatePlanetCanvas,
  createSafeTextureSlot, createSolidCanvasTex, generateNoiseDeepFallback, createGargantuaTSLMaterial,
  createCosmicWebVolumeTSLMaterial, createFieldGalaxyTSLMaterial,
  createStarSpriteTSLMaterial, createBatchedGalaxyDiskTSLMaterial,
  createBoilingStarTSLMaterial, createStarCoronaTSLMaterial,
  createEarthTSLMaterial, createAtmosphereShellTSLMaterial,
  createPlanetTSLMaterial, createSaturnRingTSLMaterial,
  createRelativisticJetTSLMaterial, createMilkyWayDiskTSLMaterial, createPlanckCmbTSLMaterial,
} from './shaders.js';

// =============================================================================
// 1. HERO 3D GALAXY & VOLUMETRIC NEBULA BUILDERS
// =============================================================================
function buildHero3DGalaxy(spec) {
  const group = new THREE.Group();
  const count = IS_MOBILE ? 3200 : 6800;
  const pos = new Float32Array(count * 3), col = new Float32Array(count * 3), size = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const roll = Math.random();
    let x = 0, y = 0, z = 0, c = spec.armCol, sz = spec.r * 0.068;
    if (spec.type === 'elliptical' || spec.type === 'radio' || spec.type === 'lens') {
      const rad = Math.pow(Math.random(), 2.2) * spec.r;
      const th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1);
      x = rad * Math.sin(ph) * Math.cos(th) * 1.15; y = rad * Math.cos(ph) * 0.78; z = rad * Math.sin(ph) * Math.sin(th);
      const hot = Math.exp(-rad / (spec.r * 0.35));
      c = [spec.core[0] * (0.75 + hot * 0.45), spec.core[1] * (0.65 + hot * 0.45), spec.core[2] * (0.5 + hot * 0.55)];
      sz = spec.r * (0.048 + Math.random() * 0.09);
    } else if (spec.type === 'irregular') {
      const rad = Math.pow(Math.random(), 0.85) * spec.r;
      const th = Math.random() * Math.PI * 2;
      x = Math.cos(th) * rad * 1.35 + (Math.random() - 0.5) * spec.r * 0.35;
      z = Math.sin(th) * rad * 0.78 + (Math.random() - 0.5) * spec.r * 0.35;
      y = (Math.random() - 0.5) * spec.r * 0.35;
      c = roll > 0.88 ? [1.05, 0.28, 0.62] : spec.armCol;
      sz = spec.r * (0.06 + Math.random() * 0.08);
    } else if (spec.type === 'sombrero') {
      if (roll < 0.55) {
        const rad = Math.pow(Math.random(), 2.1) * spec.r * 0.82, th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1);
        x = rad * Math.sin(ph) * Math.cos(th); y = rad * Math.cos(ph) * 0.56; z = rad * Math.sin(ph) * Math.sin(th);
        c = spec.core; sz = spec.r * (0.05 + Math.random() * 0.08);
      } else {
        const rad = spec.r * (0.72 + Math.random() * 0.32), th = Math.random() * Math.PI * 2;
        x = Math.cos(th) * rad; z = Math.sin(th) * rad; y = (Math.random() - 0.5) * spec.r * 0.05;
        c = [1.0, 0.92, 0.78]; sz = spec.r * 0.045;
      }
    } else {
      if (roll < 0.24) {
        const u = Math.pow(Math.random(), 1.8) * spec.r * 0.28, th = Math.random() * Math.PI * 2;
        x = Math.cos(th) * u * (spec.type === 'barred' ? 1.65 : 1.0);
        z = Math.sin(th) * u * (spec.type === 'barred' ? 0.72 : 1.0);
        y = (Math.random() - 0.5) * spec.r * 0.14 * Math.exp(-u / (spec.r * 0.2));
        c = spec.core; sz = spec.r * (0.055 + Math.random() * 0.085);
      } else {
        const arms = spec.arms || 2, armIdx = i % arms;
        const rad = spec.r * (0.12 + Math.pow(Math.random(), 1.15) * 0.88), rNorm = rad / spec.r;
        const twist = Math.log(rad / (spec.r * 0.1) + 0.5) * (arms === 2 ? 3.2 : 2.4);
        const th = (armIdx / arms) * Math.PI * 2 + twist + (Math.random() - 0.5) * (0.38 + rNorm * 0.52);
        x = Math.cos(th) * rad; z = Math.sin(th) * rad;
        y = (Math.random() - 0.5) * spec.r * (0.08 * Math.exp(-rNorm * 1.8) + 0.025);
        c = roll > 0.93 ? [1.05, 0.26, 0.58] : spec.armCol;
        sz = spec.r * (roll > 0.93 ? 0.085 : (0.032 + Math.random() * 0.065));
      }
    }
    pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
    const b = 0.55 + Math.random() * 0.55;
    col[i * 3] = c[0] * b; col[i * 3 + 1] = c[1] * b; col[i * 3 + 2] = c[2] * b;
    size[i] = sz;
  }

  const stars = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(pos, 3),
    new THREE.InstancedBufferAttribute(col, 3),
    new THREE.InstancedBufferAttribute(size, 1),
    { brightness: 1.32, opacity: 0.82 }
  ));
  stars.count = count; stars.frustumCulled = false; group.add(stars);

  // Sombrero & Centaurus A opaque dark dust lane
  if (spec.type === 'sombrero' || spec.type === 'radio') {
    const dCount = 480;
    const dPos = new Float32Array(dCount * 3), dCol = new Float32Array(dCount * 3), dSize = new Float32Array(dCount);
    for (let i = 0; i < dCount; i++) {
      const th = Math.random() * Math.PI * 2;
      const rad = spec.type === 'sombrero' ? spec.r * (0.76 + Math.random() * 0.24) : spec.r * (0.15 + Math.random() * 0.85);
      dPos[i * 3] = Math.cos(th) * rad; dPos[i * 3 + 1] = (Math.random() - 0.5) * spec.r * 0.05; dPos[i * 3 + 2] = Math.sin(th) * rad;
      dCol[i * 3] = 0.025; dCol[i * 3 + 1] = 0.015; dCol[i * 3 + 2] = 0.012; dSize[i] = spec.r * 0.16;
    }
    const dust = new THREE.Sprite(createStarSpriteTSLMaterial(
      new THREE.InstancedBufferAttribute(dPos, 3), new THREE.InstancedBufferAttribute(dCol, 3), new THREE.InstancedBufferAttribute(dSize, 1),
      { isDust: true, opacity: 0.62 }
    ));
    dust.count = dCount; dust.frustumCulled = false; dust.renderOrder = 2; group.add(dust);
  }

  // Cosmic Horseshoe 300-degree Luminous Blue Einstein Lens Ring!
  if (spec.type === 'lens') {
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(spec.r * 1.48, spec.r * 0.11, 14, 72, Math.PI * 1.72),
      new THREE.MeshBasicNodeMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    ring.rotation.set(0.3, 0.2, 0.5);
    group.add(ring);
  }

  // Whirlpool M51 companion NGC 5195
  if (spec.type === 'whirlpool') {
    const comp = new THREE.Mesh(
      new THREE.SphereGeometry(spec.r * 0.24, 20, 14),
      new THREE.MeshBasicNodeMaterial({ color: 0xffdf9e, transparent: true, opacity: 0.72, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    comp.position.set(spec.r * 1.18, spec.r * 0.04, spec.r * 0.32);
    group.add(comp);
  }

  // Relativistic AGN Jets (M87, Cen A, TON 618, J0529, OJ 287)
  if (spec.jet) {
    const jLen = spec.r * 3.8;
    const jGeo = new THREE.CylinderGeometry(spec.r * 0.16, spec.r * 0.02, jLen, 18, 1, true);
    const jMat = createRelativisticJetTSLMaterial(uniform(new THREE.Color(0x60a5fa)), uniform(1.35));
    const j1 = new THREE.Mesh(jGeo, jMat); j1.position.y = jLen * 0.5;
    const j2 = new THREE.Mesh(jGeo, jMat); j2.rotation.z = Math.PI; j2.position.y = -jLen * 0.5;
    group.add(j1, j2);
  }

  group.rotation.set(spec.tilt[0], spec.tilt[1], spec.tilt[2]);
  return group;
}

function buildVolumetricNebula(spec) {
  const group = new THREE.Group();
  const cloudCount = IS_MOBILE ? 950 : 1800;
  const pos = new Float32Array(cloudCount * 3), col = new Float32Array(cloudCount * 3), size = new Float32Array(cloudCount);

  for (let i = 0; i < cloudCount; i++) {
    let x = 0, y = 0, z = 0, c = [1, 0.4, 0.7], sz = 3.5;
    if (spec.id === 'pillars') {
      const colIdx = i % 3, hMax = colIdx === 0 ? 18 : colIdx === 1 ? 13.5 : 9.5;
      const baseX = colIdx === 0 ? -4.8 : colIdx === 1 ? 0.8 : 5.6, baseZ = colIdx === 0 ? 0.8 : colIdx === 1 ? -1.8 : 1.5;
      const h = Math.random(), w = (1 - h * 0.55) * (colIdx === 0 ? 2.4 : 1.8), ang = Math.random() * Math.PI * 2, rad = Math.pow(Math.random(), 0.65) * w;
      x = baseX + h * 3.2 + Math.cos(ang) * rad + Math.sin(h * 7) * 0.4; y = h * hMax - 7.5; z = baseZ + Math.sin(ang) * rad;
      c = (h > 0.78 || rad > w * 0.78) ? (h > 0.85 ? [0.45, 0.92, 1.0] : [1.0, 0.66, 0.25]) : [0.65, 0.30, 0.14];
      sz = 2.4 + Math.random() * 2.6;
    } else if (spec.id === 'orion') {
      const th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1), rad = Math.pow(Math.random(), 0.75) * 19;
      x = rad * Math.sin(ph) * Math.cos(th) * 1.25; y = rad * Math.cos(ph) * 0.92 + Math.sin(th * 2) * rad * 0.18; z = rad * Math.sin(ph) * Math.sin(th);
      const rN = rad / 19; c = rN < 0.3 ? [0.45, 0.95, 1.0] : rN < 0.7 ? [1.0, 0.28, 0.62] : [0.42, 0.22, 0.88]; sz = 3.2 + Math.random() * 4.8;
    } else if (spec.id === 'ring') {
      const th = Math.random() * Math.PI * 2, tA = Math.random() * Math.PI * 2, maj = 9.5 + (Math.random() - 0.5) * 2.8, minR = Math.pow(Math.random(), 0.6) * 3.8;
      x = (maj + minR * Math.cos(tA)) * Math.cos(th); y = (maj + minR * Math.cos(tA)) * Math.sin(th) * 0.82; z = minR * Math.sin(tA) * 1.35;
      const e = Math.hypot(x, y) / 12.5; c = e < 0.72 ? [0.18, 0.95, 0.82] : e < 0.88 ? [0.98, 0.82, 0.28] : [1.0, 0.26, 0.18]; sz = 2.4 + Math.random() * 3.0;
    } else {
      const th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1), cage = i % 3 !== 0;
      const rad = cage ? (10.5 + Math.sin(th * 5) * Math.cos(ph * 4) * 3.2 + (Math.random() - 0.5) * 2.0) : Math.pow(Math.random(), 0.8) * 9.5;
      x = rad * Math.sin(ph) * Math.cos(th) * 1.32; y = rad * Math.cos(ph) * 0.92; z = rad * Math.sin(ph) * Math.sin(th);
      c = cage ? [1.0, 0.34, 0.22] : [0.38, 0.82, 1.0]; sz = cage ? (2.0 + Math.random() * 2.4) : (3.4 + Math.random() * 3.5);
    }
    pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
    const lum = 0.45 + Math.random() * 0.55; col[i * 3] = c[0] * lum; col[i * 3 + 1] = c[1] * lum; col[i * 3 + 2] = c[2] * lum; size[i] = sz;
  }
  const clouds = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(pos, 3), new THREE.InstancedBufferAttribute(col, 3), new THREE.InstancedBufferAttribute(size, 1),
    { isCloud: true, brightness: 0.95, opacity: 0.36, highEnergy: true }
  ));
  clouds.count = cloudCount; clouds.frustumCulled = false; group.add(clouds);

  if (spec.id === 'pillars') {
    const dCount = 260, dPos = new Float32Array(dCount * 3), dCol = new Float32Array(dCount * 3), dSize = new Float32Array(dCount);
    for (let i = 0; i < dCount; i++) {
      const colIdx = i % 3, hMax = colIdx === 0 ? 16.5 : colIdx === 1 ? 12.2 : 8.5;
      const baseX = colIdx === 0 ? -4.8 : colIdx === 1 ? 0.8 : 5.6, baseZ = colIdx === 0 ? 0.8 : colIdx === 1 ? -1.8 : 1.5, h = Math.random();
      dPos[i * 3] = baseX + h * 3.1 + (Math.random() - 0.5) * 1.4; dPos[i * 3 + 1] = h * hMax - 7.5; dPos[i * 3 + 2] = baseZ + (Math.random() - 0.5) * 1.4;
      dCol[i * 3] = 0.03; dCol[i * 3 + 1] = 0.018; dCol[i * 3 + 2] = 0.015; dSize[i] = 2.8 + Math.random() * 1.8;
    }
    const darkCore = new THREE.Sprite(createStarSpriteTSLMaterial(
      new THREE.InstancedBufferAttribute(dPos, 3), new THREE.InstancedBufferAttribute(dCol, 3), new THREE.InstancedBufferAttribute(dSize, 1),
      { isDust: true, opacity: 0.56 }
    ));
    darkCore.count = dCount; darkCore.frustumCulled = false; darkCore.renderOrder = 2; group.add(darkCore);
  }
  return group;
}

// =============================================================================
// 2. FULL TRUE 1:1 UNIVERSE BUILDER (6 SEAMLESS FRAMES -> FULL 93 GLY HORIZON!)
// =============================================================================
function createUniverse(scene) {
  const texLoader = new THREE.TextureLoader();
  texLoader.setCrossOrigin('anonymous');
  const textures = createTextures();

  // Note: 'cosmic' spans ONE CONTINUOUS TRUE 1:1 VOLUME from 0.02 Mly to 220,000 Mly (220 Gly)!
  const frames = {
    solar:     { root: new THREE.Group(), bodies: new Map(), near: 1.0,   far: 1.8e10 },
    stellar:   { root: new THREE.Group(), bodies: new Map(), near: 0.05,  far: 2500 },
    nebula:    { root: new THREE.Group(), bodies: new Map(), near: 0.05,  far: 1800 },
    galactic:  { root: new THREE.Group(), bodies: new Map(), near: 0.05,  far: 5.5e5 },
    blackhole: { root: new THREE.Group(), bodies: new Map(), near: 0.004, far: 180 },
    cosmic:    { root: new THREE.Group(), bodies: new Map(), near: 0.005, far: 2.2e5 },
  };
  for (const f of Object.values(frames)) { f.root.visible = false; scene.add(f.root); }

  // ---------------------------------------------------------------------------
  // SHARED DEEP-SKY BACKGROUND DOME (Crisp Stars + Faint JWST Deep-Field Galaxies!)
  // ---------------------------------------------------------------------------
  const bgGroup = new THREE.Group();
  scene.add(bgGroup);
  const bgStarCount = 4800;
  const bgPos = new Float32Array(bgStarCount * 3), bgCol = new Float32Array(bgStarCount * 3), bgSize = new Float32Array(bgStarCount);
  for (let i = 0; i < bgStarCount; i++) {
    const th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1);
    bgPos[i * 3] = 1000 * Math.sin(ph) * Math.cos(th); bgPos[i * 3 + 1] = 1000 * Math.sin(ph) * Math.sin(th); bgPos[i * 3 + 2] = 1000 * Math.cos(ph);
    const t = Math.random(), lum = 0.16 + Math.pow(Math.random(), 3.8) * 0.82;
    bgCol[i * 3] = lum * (t > 0.72 ? 1.0 : t < 0.25 ? 0.78 : 0.92); bgCol[i * 3 + 1] = lum * 0.92; bgCol[i * 3 + 2] = lum * (t < 0.25 ? 1.0 : t > 0.72 ? 0.74 : 0.96);
    bgSize[i] = 0.40 + Math.pow(Math.random(), 5.2) * 1.35;
  }
  const bgMat = createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(bgPos, 3), new THREE.InstancedBufferAttribute(bgCol, 3), new THREE.InstancedBufferAttribute(bgSize, 1),
    { brightness: 0.92, opacity: 0.72 }
  );
  bgMat.depthTest = true; bgMat.depthWrite = false;
  const bgStars = new THREE.Sprite(bgMat); bgStars.count = bgStarCount; bgStars.frustumCulled = false;
  bgGroup.add(bgStars);

  // Delicate, faint JWST Deep-Field Background Galaxies (pitch-black sky in Optical; rich in NIRCam!)
  const skyGalCount = IS_MOBILE ? 650 : 1200;
  const sgPos = new Float32Array(skyGalCount * 3), sgCol = new Float32Array(skyGalCount * 3), sgData = new Float32Array(skyGalCount * 4);
  for (let i = 0; i < skyGalCount; i++) {
    const th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1), r = 980;
    sgPos[i * 3] = r * Math.sin(ph) * Math.cos(th); sgPos[i * 3 + 1] = r * Math.sin(ph) * Math.sin(th); sgPos[i * 3 + 2] = r * Math.cos(ph);
    const zS = Math.pow(Math.random(), 1.4);
    sgCol[i * 3] = 0.72 + zS * 0.28; sgCol[i * 3 + 1] = 0.82 - zS * 0.35; sgCol[i * 3 + 2] = 1.0 - zS * 0.55;
    sgData[i * 4] = 1.1 + Math.pow(Math.random(), 3.2) * 3.8;
    sgData[i * 4 + 1] = zS; sgData[i * 4 + 2] = Math.random(); sgData[i * 4 + 3] = Math.floor(Math.random() * 4);
  }
  const uSkyGalOpacity = uniform(0.24);
  const skyGalMat = createFieldGalaxyTSLMaterial(
    textures.galaxyAtlas, new THREE.InstancedBufferAttribute(sgPos, 3),
    new THREE.InstancedBufferAttribute(sgCol, 3), new THREE.InstancedBufferAttribute(sgData, 4), uSkyGalOpacity
  );
  skyGalMat.depthTest = true; skyGalMat.depthWrite = false;
  const skyGalSprites = new THREE.Sprite(skyGalMat); skyGalSprites.count = skyGalCount; skyGalSprites.frustumCulled = false;
  bgGroup.add(skyGalSprites);

  // ---------------------------------------------------------------------------
  // FRAME 0: TRUE 1:1 SOLAR SYSTEM + 3I/ATLAS WITH PHYSICAL SUNWARD ANTI-TAIL
  // ---------------------------------------------------------------------------
  const solarRoot = frames.solar.root;
  const uSunPos = uniform(new THREE.Vector3(0, 0, 0));
  const uSaturnPos = uniform(new THREE.Vector3(0, 0, 0));
  const uSaturnRingNormal = uniform(new THREE.Vector3(0, 1, 0));
  const uSaturnScale = uniform(1.0);

  const earthDayUrls = IS_MOBILE ? [NASA_TEX_BASE + 'earth_atmos_2048.jpg', NASA_TEX_BASE + 'earth_day_4096.jpg'] : [NASA_TEX_BASE + 'earth_day_4096.jpg', NASA_TEX_BASE + 'earth_atmos_2048.jpg'];
  const earthNightUrls = IS_MOBILE ? [NASA_TEX_BASE + 'earth_lights_2048.png', NASA_TEX_BASE + 'earth_night_4096.jpg'] : [NASA_TEX_BASE + 'earth_night_4096.jpg', NASA_TEX_BASE + 'earth_lights_2048.png'];
  const earthDayTex = createSafeTextureSlot(texLoader, earthDayUrls, generatePlanetCanvas('earth_fb'), true);
  const earthNightTex = createSafeTextureSlot(texLoader, earthNightUrls, createSolidCanvasTex(0, 0, 0, 255), true);
  const earthCloudsTex = createSafeTextureSlot(texLoader, [NASA_TEX_BASE + 'earth_clouds_1024.png'], createSolidCanvasTex(0, 0, 0, 0), false);
  const earthSpecTex = createSafeTextureSlot(texLoader, [NASA_TEX_BASE + 'earth_specular_2048.jpg'], createSolidCanvasTex(80, 80, 80, 255), false);
  const moonTex = createSafeTextureSlot(texLoader, [NASA_TEX_BASE + 'moon_1024.jpg'], generatePlanetCanvas('moon_fb'), true);

  const orbitLinesGroup = new THREE.Group(); solarRoot.add(orbitLinesGroup);
  const initialAngles = { mercury: 0.8, venus: 2.3, earth: 0.0, moon: 0.45, mars: 0.55, jupiter: 1.4, io: 0.4, europa: 2.1, ganymede: 4.0, saturn: 2.65, titan: 1.2, uranus: 4.1, neptune: 5.2, '3iatlas': 0.92 };
  const saturnRingInner = 74_500, saturnRingOuter = 140_200;
  let cometTailPivot = null;
  const _cometDir = new THREE.Vector3(), _zUnit = new THREE.Vector3(0, 0, 1);

  for (const spec of SOLAR_BODIES) {
    const group = new THREE.Group();
    let mesh = null;
    if (spec.id === 'sun') {
      mesh = new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm, 72, 48), createBoilingStarTSLMaterial(0xfffdf6, 0xff8c1a, 2.8, false));
      group.add(mesh, new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm * 2.25, 64, 40), createStarCoronaTSLMaterial(0xff6b1a, 0xfff6dc)));
    } else if (spec.id === 'earth') {
      mesh = new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm, 96, 64), createEarthTSLMaterial(earthDayTex, earthNightTex, earthCloudsTex, earthSpecTex, uSunPos));
      mesh.rotation.z = (spec.tilt * Math.PI) / 180;
      group.add(mesh, new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm * 1.038, 80, 56), createAtmosphereShellTSLMaterial(uSunPos, 0x3b9eff, 0xff6228, 1.65)));
    } else if (spec.id === 'moon') {
      mesh = new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm, 64, 48), createPlanetTSLMaterial(moonTex, uSunPos, { craterRelief: true }));
      group.add(mesh);
    } else if (spec.isComet) {
      // Interstellar Comet 3I/ATLAS: Icy Nucleus + Cyan CO2 Coma + Anti-Solar Ion Tail + Physical Sunward Anti-Tail!
      mesh = new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm, 28, 20), new THREE.MeshBasicNodeMaterial({ color: 0xe0f2fe }));
      const coma = new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm * 7.5, 28, 20), createStarCoronaTSLMaterial(0x22d3ee, 0xe0f2fe));
      cometTailPivot = new THREE.Group();
      // Main Ion Tail (+Z = pointing away from Sun)
      const ionGeo = new THREE.ConeGeometry(spec.radiusKm * 12, spec.radiusKm * 110, 20, 1, true);
      ionGeo.translate(0, spec.radiusKm * 55, 0); ionGeo.rotateX(Math.PI * 0.5);
      const ionMesh = new THREE.Mesh(ionGeo, new THREE.MeshBasicNodeMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.42, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
      // Physical Sunward Anti-Tail (-Z = pointing directly TOWARD the Sun, confirmed by Hubble/JWST 2025/2026!)
      const antiGeo = new THREE.ConeGeometry(spec.radiusKm * 5.5, spec.radiusKm * 56, 18, 1, true);
      antiGeo.translate(0, spec.radiusKm * 28, 0); antiGeo.rotateX(-Math.PI * 0.5);
      const antiMesh = new THREE.Mesh(antiGeo, new THREE.MeshBasicNodeMaterial({ color: 0xfde68a, transparent: true, opacity: 0.52, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
      cometTailPivot.add(ionMesh, antiMesh);
      group.add(mesh, coma, cometTailPivot);
    } else {
      const procTex = generatePlanetCanvas(spec.id);
      const opts = {
        craterRelief: spec.id === 'mercury' || spec.id === 'mars' || spec.id === 'ganymede',
        hazeColor: spec.id === 'mars' ? 0xe07b54 : spec.id === 'venus' ? 0xf5d69b : spec.id === 'titan' ? 0xf2a944 : spec.id === 'neptune' ? 0x7dd3fc : null,
        saturnUniforms: spec.id === 'saturn' ? { uPos: uSaturnPos, uRingNormal: uSaturnRingNormal, uScale: uSaturnScale, rInner: saturnRingInner, rOuter: saturnRingOuter } : null,
      };
      const segs = spec.moon ? 40 : 72;
      mesh = new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm, segs, Math.round(segs * 0.75)), createPlanetTSLMaterial(procTex, uSunPos, opts));
      const tiltRad = (spec.tilt * Math.PI) / 180; mesh.rotation.z = tiltRad; group.add(mesh);
      if (spec.id === 'mars') group.add(new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm * 1.032, 48, 32), createAtmosphereShellTSLMaterial(uSunPos, 0xd97b59, 0x993d24, 0.9)));
      if (spec.id === 'titan') group.add(new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm * 1.05, 40, 28), createAtmosphereShellTSLMaterial(uSunPos, 0xf2a944, 0xb85e16, 1.1)));
      if (spec.rings) {
        const ringMesh = new THREE.Mesh(new THREE.RingGeometry(saturnRingInner, saturnRingOuter, 128, 1), createSaturnRingTSLMaterial(uSunPos, uSaturnPos, uSaturnScale, spec.radiusKm, saturnRingInner, saturnRingOuter));
        ringMesh.rotation.x = Math.PI * 0.5; const rp = new THREE.Group(); rp.rotation.z = tiltRad; rp.add(ringMesh); group.add(rp);
        uSaturnRingNormal.value.copy(new THREE.Vector3(0, 1, 0).applyAxisAngle(new THREE.Vector3(0, 0, 1), tiltRad).normalize());
      }
      if (spec.faintRings) {
        const uRing = new THREE.Mesh(new THREE.RingGeometry(spec.radiusKm * 1.6, spec.radiusKm * 2.1, 72), new THREE.MeshBasicNodeMaterial({ color: 0x9ad8e6, transparent: true, opacity: 0.24, side: THREE.DoubleSide, depthWrite: false }));
        uRing.rotation.x = Math.PI * 0.5; const pv = new THREE.Group(); pv.rotation.z = tiltRad; pv.add(uRing); group.add(pv);
      }
    }
    solarRoot.add(group);
    if (spec.au > 0 && !spec.parent && !spec.isComet) {
      const pts = [], rKm = spec.au * KM_PER_AU;
      for (let s = 0; s <= 180; s++) { const a = (s / 180) * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a) * rKm, 0, Math.sin(a) * rKm)); }
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: spec.color, transparent: true, opacity: 0.24, depthWrite: false }));
      line.userData.baseAu = spec.au; orbitLinesGroup.add(line);
    }
    frames.solar.bodies.set(spec.id, { ...spec, angle: initialAngles[spec.id] ?? 0, pos: new Vec3D(0, 0, 0), group, spinMesh: mesh });
  }

  // Main Asteroid Belt (4,500 GPU sprites between 2.15 and 3.3 AU)
  const astCount = 4500, astPos = new Float32Array(astCount * 3), astCol = new Float32Array(astCount * 3), astSize = new Float32Array(astCount);
  for (let i = 0; i < astCount; i++) {
    const a = Math.random() * Math.PI * 2, r = (2.15 + Math.random() * 1.15) * KM_PER_AU;
    astPos[i * 3] = Math.cos(a) * r; astPos[i * 3 + 1] = (Math.random() - 0.5) * 0.14 * KM_PER_AU; astPos[i * 3 + 2] = Math.sin(a) * r;
    const g = 0.45 + Math.random() * 0.35; astCol[i * 3] = g; astCol[i * 3 + 1] = g * 0.94; astCol[i * 3 + 2] = g * 0.85; astSize[i] = 1_200_000 + Math.random() * 2_200_000;
  }
  const asteroidBelt = new THREE.Sprite(createStarSpriteTSLMaterial(new THREE.InstancedBufferAttribute(astPos, 3), new THREE.InstancedBufferAttribute(astCol, 3), new THREE.InstancedBufferAttribute(astSize, 1), { brightness: 0.75, opacity: 0.55 }));
  asteroidBelt.count = astCount; asteroidBelt.frustumCulled = false; solarRoot.add(asteroidBelt);

  // ---------------------------------------------------------------------------
  // FRAME 1: 3D BOILING LANDMARK STARS + BARNARD'S 4 PLANETS + TRAPPIST-1 + BETA PIC
  // ---------------------------------------------------------------------------
  const stellarRoot = frames.stellar.root;
  const exoPlanetOrbits = [];
  const siriusBPivot = new THREE.Group();
  for (const st of LANDMARK_STARS) {
    const g = new THREE.Group();
    const starMesh = new THREE.Mesh(new THREE.SphereGeometry(st.radius, 64, 48), createBoilingStarTSLMaterial(st.coreHex, st.coolHex, st.granScale, st.oblate < 0.95));
    if (st.oblate < 1.0) starMesh.scale.set(1.0, st.oblate, 1.0);
    const corona = new THREE.Mesh(new THREE.SphereGeometry(st.radius * 2.15, 48, 36), createStarCoronaTSLMaterial(st.coronaHex, st.coreHex));
    if (st.oblate < 1.0) corona.scale.set(1.0, st.oblate, 1.0);
    g.add(starMesh, corona);

    if (st.binary) {
      const wd = new THREE.Mesh(new THREE.SphereGeometry(0.65, 24, 18), new THREE.MeshBasicNodeMaterial({ color: 0xe0f2fe }));
      wd.position.set(14.5, 1.2, 0); siriusBPivot.add(wd); g.add(siriusBPivot);
    }
    if (st.hz) {
      const hz = new THREE.Mesh(new THREE.RingGeometry(st.hz[0], st.hz[1], 64), new THREE.MeshBasicNodeMaterial({ color: 0x10b981, transparent: true, opacity: 0.16, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
      hz.rotation.x = Math.PI * 0.5; g.add(hz);
    }
    if (st.debrisDisk) {
      const dd = new THREE.Mesh(new THREE.RingGeometry(st.radius * 1.9, st.radius * 3.8, 64), new THREE.MeshBasicNodeMaterial({ color: 0x93c5fd, transparent: true, opacity: 0.20, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
      dd.rotation.x = Math.PI * 0.44; g.add(dd);
    }
    if (st.planets) {
      st.planets.forEach((pl, idx) => {
        const oPts = []; for (let k = 0; k <= 72; k++) { const a = (k / 72) * Math.PI * 2; oPts.push(new THREE.Vector3(Math.cos(a) * pl.r, 0, Math.sin(a) * pl.r)); }
        g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(oPts), new THREE.LineBasicMaterial({ color: pl.col, transparent: true, opacity: 0.28, depthWrite: false })));
        const pM = new THREE.Mesh(new THREE.SphereGeometry(pl.sz, 24, 18), new THREE.MeshBasicNodeMaterial({ color: pl.col }));
        g.add(pM);
        exoPlanetOrbits.push({ mesh: pM, r: pl.r, spd: pl.spd, phase: idx * 1.7 });
      });
    }
    stellarRoot.add(g);
    frames.stellar.bodies.set(st.id, { ...st, pos: new Vec3D(...st.pos), group: g, spinMesh: starMesh, major: true });
  }

  // ---------------------------------------------------------------------------
  // FRAME 2: VOLUMETRIC 3D NEBULAE
  // ---------------------------------------------------------------------------
  const nebRoot = frames.nebula.root;
  for (const neb of NEBULA_CATALOG) {
    const g = buildVolumetricNebula(neb); nebRoot.add(g);
    frames.nebula.bodies.set(neb.id, { ...neb, pos: new Vec3D(...neb.pos), group: g, neb: true });
  }

  // ---------------------------------------------------------------------------
  // FRAME 3: HYPER-REALISTIC MILKY WAY (512px Robert Hurt Disk + 150k Stars + Dust + 100-ly Radio Bubble!)
  //          1 unit = 1 light-year; Sgr A* at (0,0,0), Sol at (26670, 65, 3200)
  // ---------------------------------------------------------------------------
  const galRoot = frames.galactic.root;
  const galGroup = new THREE.Group(); galRoot.add(galGroup);
  const mwR = 54_000;

  // 3A. Photographic 512x512 NASA/JPL Robert Hurt Unresolved Starlight Disk Plane!
  const mwDiskGeo = new THREE.PlaneGeometry(mwR * 2.15, mwR * 2.15);
  mwDiskGeo.rotateX(-Math.PI * 0.5);
  const mwDiskMat = createMilkyWayDiskTSLMaterial(textures.milkyWayDisk);
  const mwDiskMesh = new THREE.Mesh(mwDiskGeo, mwDiskMat);
  mwDiskMesh.renderOrder = 1;
  galGroup.add(mwDiskMesh);

  // 3B. 85k–155k GPU-Billboarded Stars matching exact 27° Bar + 4 Logarithmic Arms + Orion Spur + Gaia S-Warp!
  const mwMaxCount = IS_MOBILE ? 80_000 : 155_000;
  const mwPos = new Float32Array(mwMaxCount * 3), mwCol = new Float32Array(mwMaxCount * 3), mwSize = new Float32Array(mwMaxCount);
  const BAR_ANG = 0.47, cBar = Math.cos(BAR_ANG), sBar = Math.sin(BAR_ANG);
  const rngMW = makeRng(20261122);

  for (let i = 0; i < mwMaxCount; i++) {
    const roll = hash2(i, 7, 19);
    let x = 0, y = 0, z = 0, rNorm = 0;
    let isBulge = roll < 0.24, isOrion = !isBulge && roll < 0.30, isNeb = !isBulge && roll > 0.935;
    if (isBulge) {
      if (rngMW() < 0.56) {
        const barT = (rngMW() * 2 - 1) * mwR * 0.285;
        const bz = randGauss(rngMW) * mwR * 0.056 * (1 - Math.abs(barT) / (mwR * 0.38));
        x = barT * cBar - bz * sBar; z = barT * sBar + bz * cBar;
        y = randGauss(rngMW) * mwR * 0.028 * (1 + 0.48 * Math.min(1, Math.abs(barT) / (mwR * 0.16)));
      } else {
        const r = mwR * (0.04 + 0.19 * Math.pow(rngMW(), 1.45)), th = rngMW() * Math.PI * 2, ph = Math.acos(2 * rngMW() - 1);
        x = r * Math.sin(ph) * Math.cos(th); y = r * Math.cos(ph) * 0.34; z = r * Math.sin(ph) * Math.sin(th);
      }
      rNorm = Math.hypot(x, z) / mwR;
    } else if (isOrion) {
      const f = rngMW(); rNorm = 0.37 + f * 0.25; const r = mwR * rNorm, ang = -0.32 + f * 0.92 + randGauss(rngMW) * 0.085;
      x = Math.cos(ang) * r; z = Math.sin(ang) * r; y = randGauss(rngMW) * mwR * 0.018;
    } else {
      const armRoll = rngMW();
      const a0 = armRoll < 0.34 ? BAR_ANG : armRoll < 0.68 ? BAR_ANG + Math.PI : armRoll < 0.84 ? BAR_ANG + Math.PI * 0.52 : BAR_ANG + Math.PI * 1.52;
      const isMaj = armRoll < 0.68, twist = isMaj ? 4.15 : 4.25;
      const isScat = rngMW() < 0.14;
      rNorm = Math.pow(rngMW(), isScat ? 0.72 : 0.84);
      const r = mwR * (0.16 + 0.84 * rNorm);
      const ang = a0 + twist * Math.log(1.0 + rNorm * 3.45) + randGauss(rngMW) * (isScat ? Math.PI * 2 : (isMaj ? 0.16 + 0.30 * rNorm : 0.14 + 0.26 * rNorm));
      const warpF = rNorm > 0.58 ? Math.pow((rNorm - 0.58) / 0.42, 1.55) : 0.0;
      x = Math.cos(ang) * r; z = Math.sin(ang) * r;
      y = Math.sin(ang - 0.75) * warpF * mwR * 0.085 + randGauss(rngMW) * mwR * (0.017 + 0.032 * Math.exp(-rNorm * 3.0));
    }
    mwPos[i * 3] = x; mwPos[i * 3 + 1] = y; mwPos[i * 3 + 2] = z;
    if (isNeb) { mwCol[i * 3] = 1.05; mwCol[i * 3 + 1] = 0.24 + Math.random() * 0.2; mwCol[i * 3 + 2] = 0.58; mwSize[i] = 750 + Math.random() * 1400; }
    else if (isBulge) { const b = 0.58 + Math.random() * 0.45; mwCol[i * 3] = b * 1.05; mwCol[i * 3 + 1] = b * 0.82; mwCol[i * 3 + 2] = b * 0.54; mwSize[i] = 240 + Math.random() * 480; }
    else { const yO = Math.random() > 0.32, b = 0.38 + Math.random() * 0.65; mwCol[i * 3] = b * (yO ? 0.66 : 1.0); mwCol[i * 3 + 1] = b * (yO ? 0.85 : 0.88); mwCol[i * 3 + 2] = b * (yO ? 1.05 : 0.68); mwSize[i] = 145 + Math.pow(Math.random(), 2.5) * 620; }
  }
  const mwSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(mwPos, 3), new THREE.InstancedBufferAttribute(mwCol, 3), new THREE.InstancedBufferAttribute(mwSize, 1),
    { brightness: 1.15, opacity: 0.72 }
  ));
  mwSprites.count = Math.round(mwMaxCount * QUALITY_PROFILES.balanced.ratio); mwSprites.frustumCulled = false; galGroup.add(mwSprites);

  // 3C. Concave Inner-Edge Molecular Dust Rifts (NormalBlending — Vanish in JWST IR!)
  const dustCount = IS_MOBILE ? 2400 : 4800;
  const dPos = new Float32Array(dustCount * 3), dCol = new Float32Array(dustCount * 3), dSize = new Float32Array(dustCount);
  for (let i = 0; i < dustCount; i++) {
    const pR = rngMW(), a0 = pR < 0.36 ? BAR_ANG : pR < 0.72 ? BAR_ANG + Math.PI : pR < 0.86 ? BAR_ANG + Math.PI * 0.52 : BAR_ANG + Math.PI * 1.52;
    const rN = 0.14 + Math.pow(rngMW(), 0.86) * 0.78, r = mwR * rN;
    const ang = a0 + (pR < 0.72 ? 4.15 : 4.25) * Math.log(1.0 + rN * 3.45) - 0.14 + randGauss(rngMW) * (0.09 + 0.12 * rN);
    const warpF = rN > 0.58 ? Math.pow((rN - 0.58) / 0.42, 1.55) : 0.0;
    dPos[i * 3] = Math.cos(ang) * r; dPos[i * 3 + 1] = Math.sin(ang - 0.75) * warpF * mwR * 0.085 + randGauss(rngMW) * 600; dPos[i * 3 + 2] = Math.sin(ang) * r;
    dCol[i * 3] = 0.04; dCol[i * 3 + 1] = 0.024; dCol[i * 3 + 2] = 0.018; dSize[i] = 1600 + rngMW() * 2400;
  }
  const mwDustLanes = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(dPos, 3), new THREE.InstancedBufferAttribute(dCol, 3), new THREE.InstancedBufferAttribute(dSize, 1),
    { isDust: true, opacity: 0.38 }
  ));
  mwDustLanes.count = dustCount; mwDustLanes.frustumCulled = false; mwDustLanes.renderOrder = 2; galGroup.add(mwDustLanes);

  // 3D. Dark Matter NFW Halo (Revealed in Dark Matter Spectral Mode!)
  const dmCount = 6000, dmPos = new Float32Array(dmCount * 3), dmCol = new Float32Array(dmCount * 3), dmSize = new Float32Array(dmCount);
  for (let i = 0; i < dmCount; i++) {
    const th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1), r = 8_000 + Math.pow(Math.random(), 0.75) * 92_000;
    dmPos[i * 3] = r * Math.sin(ph) * Math.cos(th); dmPos[i * 3 + 1] = r * Math.cos(ph); dmPos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
    dmCol[i * 3] = 0.46; dmCol[i * 3 + 1] = 0.25; dmCol[i * 3 + 2] = 0.98; dmSize[i] = 2800 + Math.random() * 4500;
  }
  const mwDmHalo = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(dmPos, 3), new THREE.InstancedBufferAttribute(dmCol, 3), new THREE.InstancedBufferAttribute(dmSize, 1),
    { brightness: 0.95, opacity: 0.22, isDarkMatter: true }
  ));
  mwDmHalo.count = dmCount; mwDmHalo.frustumCulled = false; galGroup.add(mwDmHalo);

  // 3E. ESA Gaia 3D Constellations + 100-Light-Year Human Radio Broadcast Sphere at Sol!
  const solarGalPos = new Vec3D(26_670, 65, 3_200);
  const gaiaGroup = new THREE.Group(); galRoot.add(gaiaGroup);
  const gaiaNames = Object.keys(GAIA_STARS);
  const gPos = new Float32Array(gaiaNames.length * 3), gCol = new Float32Array(gaiaNames.length * 3), gSize = new Float32Array(gaiaNames.length);
  const gaiaXYZ = {}, tmpC = new THREE.Color();
  gaiaNames.forEach((name, idx) => {
    const [ra, dec, dist, hex, sz] = GAIA_STARS[name];
    const xyz = raDecDistToXYZ(ra, dec, dist); gaiaXYZ[name] = xyz;
    gPos[idx * 3] = xyz[0]; gPos[idx * 3 + 1] = xyz[1]; gPos[idx * 3 + 2] = xyz[2];
    tmpC.set(hex); gCol[idx * 3] = tmpC.r; gCol[idx * 3 + 1] = tmpC.g; gCol[idx * 3 + 2] = tmpC.b;
    gSize[idx] = Math.max(8, dist * 0.038 * sz);
  });
  const gaiaSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(gPos, 3), new THREE.InstancedBufferAttribute(gCol, 3), new THREE.InstancedBufferAttribute(gSize, 1),
    { brightness: 1.85, opacity: 1.0 }
  ));
  gaiaSprites.count = gaiaNames.length; gaiaSprites.frustumCulled = false; gaiaGroup.add(gaiaSprites);
  const constPts = []; for (const [a, b] of CONSTELLATION_EDGES) if (gaiaXYZ[a] && gaiaXYZ[b]) constPts.push(new THREE.Vector3(...gaiaXYZ[a]), new THREE.Vector3(...gaiaXYZ[b]));
  const constellationLines = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(constPts), new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.42, depthWrite: false }));
  gaiaGroup.add(constellationLines);

  // 100-ly Human Radio Broadcast Sphere (true 1:1 radius = 100 ly inside the 105,700 ly Milky Way!)
  const radioBubble = new THREE.Mesh(
    new THREE.SphereGeometry(100, 32, 24),
    new THREE.MeshBasicNodeMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.24, wireframe: true, blending: THREE.AdditiveBlending, depthWrite: false })
  );
  radioBubble.visible = false;
  gaiaGroup.add(radioBubble);

  frames.galactic.bodies.set('milkyway', { id: 'milkyway', name: 'Milky Way Core (Zoom → Sgr A*)', radius: 1_200, pos: new Vec3D(0, 0, 0), group: galGroup, major: true, bh: true, bhId: 'sgra' });
  frames.galactic.bodies.set('solar_neighborhood', { id: 'solar_neighborhood', name: 'Solar System & Gaia 3D', radius: 25, pos: solarGalPos, group: gaiaGroup, major: true });

  // ---------------------------------------------------------------------------
  // FRAME 4: FAST 54-STEP FACTORED KERR-SCHILD GARGANTUA BLACK HOLE ENGINE
  //          Universal SMBH frame supporting ALL 12 galaxy cores!
  // ---------------------------------------------------------------------------
  const bhRoot = frames.blackhole.root;
  const bhGroup = new THREE.Group();
  const uBhCamLocal = uniform(new THREE.Vector3(0.0, 0.45, 2.2));
  const uBhSpin = uniform(0.88);
  const uBhTint = uniform(new THREE.Color(0xffb463));
  const uBhBright = uniform(1.36);
  const uBhRegime = uniform(1.0);
  const uBhHasJet = uniform(0.0);
  const uBhCinematic = uniform(1.0); // 1.0 = Exact Singularity/Interstellar palette, 0.0 = Preset-tinted
  const initIter = IS_MOBILE ? 80 : 96;
  const uBhIterations = uniform(initIter);
  const uBhStepSize = uniform(0.0071 * (128 / initIter));
  const noiseDeepSlot = createSafeTextureSlot(texLoader, ['./noise_deep.png'], generateNoiseDeepFallback(), false, true);

  const bhMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 32, 24),
    createGargantuaTSLMaterial(
      uBhCamLocal, uBhSpin, uBhTint, uBhBright, uBhRegime, uBhHasJet, uBhCinematic,
      noiseDeepSlot, uBhIterations, uBhStepSize
    )
  );
  bhMesh.rotation.set(0.10, 0.0, 0.08);
  bhMesh.renderOrder = 5;
  bhGroup.add(bhMesh);

  // Relativistic Polar Jets for Jetted SMBHs (M87*, Cen A*, TON 618, OJ 287, etc.)
  const uBhJetCol = uniform(new THREE.Color(0x60a5fa));
  const uBhJetScale = uniform(0.0);
  const jetGeo = new THREE.CylinderGeometry(0.16, 0.025, 2.8, 24, 1, true);
  const jetMat = createRelativisticJetTSLMaterial(uBhJetCol, uBhJetScale);
  const bhJetTop = new THREE.Mesh(jetGeo, jetMat); bhJetTop.position.y = 1.48;
  const bhJetBot = new THREE.Mesh(jetGeo, jetMat); bhJetBot.rotation.z = Math.PI; bhJetBot.position.y = -1.48;
  const bhJetGroup = new THREE.Group(); bhJetGroup.rotation.copy(bhMesh.rotation); bhJetGroup.add(bhJetTop, bhJetBot);
  bhGroup.add(bhJetGroup);

  // OJ 287 Secondary Orbiting Black Hole + Disk-Impact Flare!
  const ojSecondaryGroup = new THREE.Group();
  ojSecondaryGroup.add(
    new THREE.Mesh(new THREE.SphereGeometry(0.055, 24, 18), new THREE.MeshBasicNodeMaterial({ color: 0x000000 })),
    new THREE.Mesh(new THREE.SphereGeometry(0.12, 24, 18), new THREE.MeshBasicNodeMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.65, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.BackSide }))
  );
  ojSecondaryGroup.visible = false;
  bhJetGroup.add(ojSecondaryGroup);
  bhRoot.add(bhGroup);

  let activeBhKey = 'sgra';
  function applyBlackHolePreset(key) {
    const p = BLACK_HOLE_CATALOG[key] || BLACK_HOLE_CATALOG.sgra;
    activeBhKey = p.id;
    uBhSpin.value = p.spin;
    uBhTint.value.setHex(p.diskTint);
    uBhBright.value = p.brightness;
    uBhRegime.value = p.regime;
    uBhHasJet.value = p.hasJet ? 1.0 : 0.0;
    uBhJetCol.value.setHex(p.jetCol || 0x60a5fa);
    uBhJetScale.value = p.hasJet ? 1.15 : 0.0;
    ojSecondaryGroup.visible = Boolean(p.binary);
    const spinSlider = document.getElementById('spinSlider'), spinVal = document.getElementById('spinVal');
    if (spinSlider) spinSlider.value = p.spin.toFixed(2);
    if (spinVal) spinVal.textContent = p.spin.toFixed(2);
  }
  for (const p of Object.values(BLACK_HOLE_CATALOG)) {
    frames.blackhole.bodies.set(p.id, { ...p, radius: 0.14, pos: new Vec3D(0, 0, 0), group: bhGroup, bh: true });
  }

  // ---------------------------------------------------------------------------
  // FRAME 5: ONE CONTINUOUS TRUE 1:1 EXTRAGALACTIC UNIVERSE (1 unit = 1 Mly)
  //   * 15 Hero 3D Galaxies (Zoom Core -> SMBH!) + 260 Batched 3D Cluster Galaxies
  //   * 45,000 Deep-Field Miniature Galaxies (2x2 Procedural Galaxy Atlas!)
  //   * Hyper-Realistic True 520 Mly Laniakea Supercluster (260+64 Streamlines + Mist + 10k Galaxies!)
  //   * Universe-Wide 93 Gly Volumetric 3D Cosmic Web (16-step Ray-Marched Foam + 36 Supervoids + Quipu + Walls + 4,200 GPU Streams!)
  //   * Exact r = 46,500 Mly (46.5 Gly Radius / 93 Gly Diameter) Planck CMB Horizon!
  // ---------------------------------------------------------------------------
  const cosRoot = frames.cosmic.root;
  const cosmicWorldGroup = new THREE.Group(); // Pinned at (0,0,0) in cosmic floating origin
  cosRoot.add(cosmicWorldGroup);

  // 5A. 15 Hero 3D Galaxies at True 1:1 Mly Coordinates (Every one zooms into its Kerr SMBH!)
  const heroGalMeshes = [];
  for (const h of HERO_GALAXIES) {
    const g = buildHero3DGalaxy(h);
    cosRoot.add(g); heroGalMeshes.push(g);
    frames.cosmic.bodies.set(h.id, { ...h, radius: h.r, pos: new Vec3D(...h.pos), group: g, gal: true, major: true });
  }

  // 5B. HYPER-REALISTIC LANIAKEA SUPERCLUSTER (Exact Pomarède / Tully / Cosmicflows-4 Anatomy at True 520 Mly Scale!)
  const L = LANIAKEA_TRUE;
  const laniakeaGroup = new THREE.Group();
  cosmicWorldGroup.add(laniakeaGroup);
  const rngLan = makeRng(520520);
  const lanCenter = new THREE.Vector3(...L.center);
  const lanGA = new THREE.Vector3(...L.attractor);
  const lanVoid = new THREE.Vector3(...L.localVoid);
  const lanVirgo = new THREE.Vector3(...L.virgo);
  const lanHydra = new THREE.Vector3(...L.hydraCent);
  const lanPavo = new THREE.Vector3(...L.pavoIndus);
  const lanAntlia = new THREE.Vector3(...L.antlia);
  const lanVela = new THREE.Vector3(...L.vela);
  const lanOph = new THREE.Vector3(...L.ophiuchus);
  const lanShap = new THREE.Vector3(...L.shapley);
  const lanPer = new THREE.Vector3(...L.perseus);
  const lanComa = new THREE.Vector3(...L.coma);
  const [lrx, lry, lrz] = L.radii;

  // (i) 3 Organic Tilted Amber-Gold Watershed Contour Rings dividing Infall vs Outflow!
  const cVerts = [], cCols = [];
  const cAmb1 = new THREE.Color(0xf59e0b), cAmb2 = new THREE.Color(0x9a3412);
  const cQuat = new THREE.Quaternion(), cEul = new THREE.Euler(), pA = new THREE.Vector3(), pB = new THREE.Vector3();
  [{ tx: 0.18, ty: 0.0, tz: 0.14, sc: 1.02 }, { tx: 1.32, ty: 0.55, tz: -0.25, sc: 0.98 }, { tx: -0.95, ty: 1.10, tz: 0.42, sc: 0.96 }].forEach((cp) => {
    cEul.set(cp.tx, cp.ty, cp.tz); cQuat.setFromEuler(cEul);
    for (let s = 0; s < 96; s++) {
      if (s % 5 === 4) continue;
      const a0 = (s / 96) * Math.PI * 2, a1 = ((s + 1) / 96) * Math.PI * 2;
      const w0 = 1 + 0.11 * Math.sin(a0 * 3 + cp.ty) + 0.06 * Math.cos(a0 * 5);
      const w1 = 1 + 0.11 * Math.sin(a1 * 3 + cp.ty) + 0.06 * Math.cos(a1 * 5);
      pA.set(Math.cos(a0) * lrx * cp.sc * w0, Math.sin(a0) * lry * 0.42 * w0, Math.sin(a0) * lrz * cp.sc * w0).applyQuaternion(cQuat).add(lanCenter);
      pB.set(Math.cos(a1) * lrx * cp.sc * w1, Math.sin(a1) * lry * 0.42 * w1, Math.sin(a1) * lrz * cp.sc * w1).applyQuaternion(cQuat).add(lanCenter);
      cVerts.push(pA.x, pA.y, pA.z, pB.x, pB.y, pB.z);
      const cc = (s % 2 === 0) ? cAmb1 : cAmb2;
      cCols.push(cc.r, cc.g, cc.b, cc.r, cc.g, cc.b);
    }
  });
  const contourGeo = new THREE.BufferGeometry();
  contourGeo.setAttribute('position', new THREE.Float32BufferAttribute(cVerts, 3));
  contourGeo.setAttribute('color', new THREE.Float32BufferAttribute(cCols, 3));
  laniakeaGroup.add(new THREE.LineSegments(contourGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.32, blending: THREE.AdditiveBlending, depthWrite: false })));

  // (ii) 260 Interior Feathery Catmull-Rom Streamlines + 18 Shapley Bulk Bridge + 64 Exterior Diverging Watershed Streams!
  const lanLineVerts = [], lanLineCols = [], lanCurves = [];
  const cRimIce = new THREE.Color(0x5eead4), cFeather = new THREE.Color(0xe2f1ff), cAttr = new THREE.Color(0xffb84d);
  const cMWGold = new THREE.Color(0xfde047), cShap = new THREE.Color(0xf472b6), cExt = new THREE.Color(0x38bdf8);
  const tribs = [
    { pt: lanVirgo, w: 0.25, sp: 28 }, { pt: lanPavo, w: 0.23, sp: 38 },
    { pt: lanAntlia, w: 0.20, sp: 35 }, { pt: lanVela, w: 0.16, sp: 32 }, { pt: lanOph, w: 0.16, sp: 36 },
  ];
  const extTargets = [lanPer, lanComa, lanShap];
  const NUM_INT = IS_MOBILE ? 190 : 260, NUM_EXT = IS_MOBILE ? 48 : 64;
  for (let s = 0; s < NUM_INT + NUM_EXT; s++) {
    let curve;
    const isMW = s === 0, isShap = s >= 1 && s <= 18, isExt = s >= NUM_INT;
    if (isMW) {
      curve = new THREE.CatmullRomCurve3([new THREE.Vector3(0, 0, 0), new THREE.Vector3(-12, 4, -24), lanVirgo.clone(), lanHydra.clone(), lanGA.clone()]);
    } else if (isShap) {
      const o1 = new THREE.Vector3(randGauss(rngLan) * 22, randGauss(rngLan) * 18, randGauss(rngLan) * 22);
      const o2 = new THREE.Vector3(randGauss(rngLan) * 38, randGauss(rngLan) * 28, randGauss(rngLan) * 38);
      curve = new THREE.CatmullRomCurve3([lanGA.clone().addScaledVector(o1, 0.35), lanGA.clone().lerp(lanOph, 0.55).add(o1), lanOph.clone().addScaledVector(o2, 0.45), lanShap.clone().add(o2)]);
    } else if (isExt) {
      const tgt = extTargets[(s - NUM_INT) % extTargets.length];
      const rimDir = tgt.clone().sub(lanCenter).normalize().add(new THREE.Vector3(randGauss(rngLan) * 0.42, randGauss(rngLan) * 0.36, randGauss(rngLan) * 0.42)).normalize();
      const startRim = new THREE.Vector3(lanCenter.x + rimDir.x * lrx * 1.03, lanCenter.y + rimDir.y * lry * 0.90, lanCenter.z + rimDir.z * lrz * 1.03);
      const midOut = startRim.clone().lerp(tgt, 0.48).add(new THREE.Vector3(randGauss(rngLan) * 32, randGauss(rngLan) * 24, randGauss(rngLan) * 32));
      const endOut = tgt.clone().add(new THREE.Vector3(randGauss(rngLan) * 45, randGauss(rngLan) * 35, randGauss(rngLan) * 45));
      curve = new THREE.CatmullRomCurve3([startRim, midOut, endOut]);
    } else {
      let rP = rngLan(), tr = tribs[0];
      for (const tb of tribs) { if (rP <= tb.w) { tr = tb; break; } rP -= tb.w; }
      const lDir = tr.pt.clone().sub(lanCenter).normalize().add(new THREE.Vector3(randGauss(rngLan) * 0.72, randGauss(rngLan) * 0.58, randGauss(rngLan) * 0.72)).normalize();
      const rF = 0.76 + rngLan() * 0.26;
      const stP = new THREE.Vector3(lanCenter.x + lDir.x * lrx * rF, lanCenter.y + lDir.y * lry * rF * 0.86, lanCenter.z + lDir.z * lrz * rF);
      const vd = stP.clone().sub(lanVoid);
      if (vd.length() < 68) stP.add(vd.normalize().multiplyScalar(68 - vd.length()));
      const wp1 = stP.clone().lerp(tr.pt, 0.55).add(new THREE.Vector3(randGauss(rngLan) * tr.sp * 0.65, randGauss(rngLan) * tr.sp * 0.45, randGauss(rngLan) * tr.sp * 0.65));
      const wp2 = tr.pt.clone().lerp(lanGA, 0.52).add(new THREE.Vector3(randGauss(rngLan) * tr.sp * 0.34, randGauss(rngLan) * tr.sp * 0.26, randGauss(rngLan) * tr.sp * 0.34));
      const endP = lanGA.clone().add(new THREE.Vector3(randGauss(rngLan) * 12, randGauss(rngLan) * 10, randGauss(rngLan) * 12));
      curve = new THREE.CatmullRomCurve3([stP, wp1, wp2, endP]);
    }
    lanCurves.push({ curve, isExt, isShap, isMW });
    const pts = curve.getPoints(22);
    for (let k = 0; k < pts.length - 1; k++) {
      const t0 = k / (pts.length - 1), t1 = (k + 1) / (pts.length - 1);
      let c0, c1;
      if (isMW) { c0 = cMWGold.clone().lerp(cAttr, t0); c1 = cMWGold.clone().lerp(cAttr, t1); }
      else if (isShap) { c0 = cAttr.clone().lerp(cShap, t0); c1 = cAttr.clone().lerp(cShap, t1); }
      else if (isExt) { c0 = cAmb1.clone().lerp(cExt, t0).multiplyScalar(0.65 * (1 - t0 * 0.55)); c1 = cAmb1.clone().lerp(cExt, t1).multiplyScalar(0.65 * (1 - t1 * 0.55)); }
      else {
        c0 = (t0 < 0.55 ? cRimIce.clone().lerp(cFeather, t0 / 0.55) : cFeather.clone().lerp(cAttr, (t0 - 0.55) / 0.45)).multiplyScalar(0.28 + 0.72 * Math.pow(t0, 0.55));
        c1 = (t1 < 0.55 ? cRimIce.clone().lerp(cFeather, t1 / 0.55) : cFeather.clone().lerp(cAttr, (t1 - 0.55) / 0.45)).multiplyScalar(0.28 + 0.72 * Math.pow(t1, 0.55));
      }
      lanLineVerts.push(pts[k].x, pts[k].y, pts[k].z, pts[k + 1].x, pts[k + 1].y, pts[k + 1].z);
      lanLineCols.push(c0.r, c0.g, c0.b, c1.r, c1.g, c1.b);
    }
  }
  const lanLineGeo = new THREE.BufferGeometry();
  lanLineGeo.setAttribute('position', new THREE.Float32BufferAttribute(lanLineVerts, 3));
  lanLineGeo.setAttribute('color', new THREE.Float32BufferAttribute(lanLineCols, 3));
  laniakeaGroup.add(new THREE.LineSegments(lanLineGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.36, blending: THREE.AdditiveBlending, depthWrite: false })));

  // (iii) 1,000 Volumetric Laniakea Mist Clouds (Teal-Cyan Basin -> Golden-White Great Attractor!)
  const mistCount = IS_MOBILE ? 650 : 1100;
  const lmPos = new Float32Array(mistCount * 3), lmCol = new Float32Array(mistCount * 3), lmSize = new Float32Array(mistCount);
  const mTmp = new THREE.Vector3(), cMT = new THREE.Color(0x14b8a6), cMB = new THREE.Color(0x38bdf8), cMG = new THREE.Color(0xfbbf24);
  for (let m = 0; m < mistCount; m++) {
    const t = 0.22 + Math.pow(rngLan(), 0.65) * 0.78;
    lanCurves[m % NUM_INT].curve.getPoint(t, mTmp);
    const sp = 18 + (1 - t) * 32;
    mTmp.x += randGauss(rngLan) * sp; mTmp.y += randGauss(rngLan) * sp * 0.72; mTmp.z += randGauss(rngLan) * sp;
    const coreW = 1 - THREE.MathUtils.smoothstep(mTmp.distanceTo(lanGA), 14, 125);
    const cc = coreW > 0.3 ? cMT.clone().lerp(cMG, coreW) : cMT.clone().lerp(cMB, rngLan() * 0.55);
    lmPos[m * 3] = mTmp.x; lmPos[m * 3 + 1] = mTmp.y; lmPos[m * 3 + 2] = mTmp.z;
    lmCol[m * 3] = cc.r; lmCol[m * 3 + 1] = cc.g; lmCol[m * 3 + 2] = cc.b;
    lmSize[m] = 28 + rngLan() * 34 + coreW * 32;
  }
  const lanMist = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(lmPos, 3), new THREE.InstancedBufferAttribute(lmCol, 3), new THREE.InstancedBufferAttribute(lmSize, 1),
    { isMist: true, brightness: 0.72, opacity: 0.16, highEnergy: true }
  ));
  lanMist.count = mistCount; lanMist.frustumCulled = false; laniakeaGroup.add(lanMist);

  // (iv) 9,000 Embedded Laniakea Filament Galaxies + 640 GPU-Animated Peculiar-Velocity Pulses!
  const lgCount = IS_MOBILE ? 5500 : 10000;
  const lgPos = new Float32Array(lgCount * 3), lgCol = new Float32Array(lgCount * 3), lgSize = new Float32Array(lgCount);
  const cGW = new THREE.Color(0xf8fafc), cGB = new THREE.Color(0x93c5fd), cGG = new THREE.Color(0xfde68a);
  for (let i = 0; i < lgCount; i++) {
    const t = Math.pow(rngLan(), 0.72); lanCurves[i % NUM_INT].curve.getPoint(t, mTmp);
    const sp = 8 + (1 - t) * 24; mTmp.x += randGauss(rngLan) * sp; mTmp.y += randGauss(rngLan) * sp * 0.72; mTmp.z += randGauss(rngLan) * sp;
    const nearGA = 1 - THREE.MathUtils.smoothstep(mTmp.distanceTo(lanGA), 12, 110);
    const cc = nearGA > 0.3 ? cGW.clone().lerp(cGG, 0.4 + nearGA * 0.55) : (rngLan() < 0.55 ? cGW.clone().lerp(cGB, 0.5) : cGW.clone().lerp(cGG, 0.45));
    const dim = 0.48 + rngLan() * 0.52;
    lgPos[i * 3] = mTmp.x; lgPos[i * 3 + 1] = mTmp.y; lgPos[i * 3 + 2] = mTmp.z;
    lgCol[i * 3] = cc.r * dim; lgCol[i * 3 + 1] = cc.g * dim; lgCol[i * 3 + 2] = cc.b * dim; lgSize[i] = 2.6 + rngLan() * 3.8;
  }
  const lanGalSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(lgPos, 3), new THREE.InstancedBufferAttribute(lgCol, 3), new THREE.InstancedBufferAttribute(lgSize, 1),
    { brightness: 1.12, opacity: 0.72 }
  ));
  lanGalSprites.count = lgCount; lanGalSprites.frustumCulled = false; laniakeaGroup.add(lanGalSprites);

  // GPU Bezier Pulses riding Laniakea streamlines!
  const lpCount = 640;
  const lp0 = new Float32Array(lpCount * 3), lp1 = new Float32Array(lpCount * 3), lp2 = new Float32Array(lpCount * 3);
  const lpPh = new Float32Array(lpCount * 2), lpCol = new Float32Array(lpCount * 3), lpSz = new Float32Array(lpCount);
  const qTmp = new THREE.Vector3();
  for (let i = 0; i < lpCount; i++) {
    const cObj = lanCurves[i % lanCurves.length];
    cObj.curve.getPoint(0.0, qTmp); lp0[i * 3] = qTmp.x; lp0[i * 3 + 1] = qTmp.y; lp0[i * 3 + 2] = qTmp.z;
    cObj.curve.getPoint(0.5, qTmp); lp1[i * 3] = qTmp.x; lp1[i * 3 + 1] = qTmp.y; lp1[i * 3 + 2] = qTmp.z;
    cObj.curve.getPoint(1.0, qTmp); lp2[i * 3] = qTmp.x; lp2[i * 3 + 1] = qTmp.y; lp2[i * 3 + 2] = qTmp.z;
    lpPh[i * 2] = rngLan(); lpPh[i * 2 + 1] = 0.032 + rngLan() * 0.048;
    const cc = cObj.isMW ? cMWGold : cObj.isShap ? cShap : cObj.isExt ? cExt : cAttr;
    lpCol[i * 3] = cc.r; lpCol[i * 3 + 1] = cc.g; lpCol[i * 3 + 2] = cc.b; lpSz[i] = 4.2 + rngLan() * 4.5;
  }
  const nLP0 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(lp0, 3));
  const nLP1 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(lp1, 3));
  const nLP2 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(lp2, 3));
  const nLPh = instancedBufferAttribute(new THREE.InstancedBufferAttribute(lpPh, 2));
  const ltF = mod(nLPh.x.add(uTime.mul(nLPh.y)), 1.0), luF = float(1.0).sub(ltF);
  const lanPulseSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    nLP0.mul(luF.mul(luF)).add(nLP1.mul(luF.mul(ltF).mul(2.0))).add(nLP2.mul(ltF.mul(ltF))),
    new THREE.InstancedBufferAttribute(lpCol, 3), new THREE.InstancedBufferAttribute(lpSz, 1),
    { isNodePos: true, brightness: 1.75, opacity: 0.90, highEnergy: true }
  ));
  lanPulseSprites.count = lpCount; lanPulseSprites.frustumCulled = false; laniakeaGroup.add(lanPulseSprites);

  // 5C. 260 BATCHED 3D SPIRAL/BARRED/ELLIPTICAL GALAXIES (1 Draw Call across Local Sheet & Laniakea!)
  const batchGalCount = 260;
  const galPlaneGeo = new THREE.PlaneGeometry(1, 1);
  const gPrm = new Float32Array(batchGalCount * 4), gCor = new Float32Array(batchGalCount * 3), gArm = new Float32Array(batchGalCount * 3);
  const gPrmA = new THREE.InstancedBufferAttribute(gPrm, 4), gCorA = new THREE.InstancedBufferAttribute(gCor, 3), gArmA = new THREE.InstancedBufferAttribute(gArm, 3);
  galPlaneGeo.setAttribute('aGalParams', gPrmA); galPlaneGeo.setAttribute('aGalCore', gCorA); galPlaneGeo.setAttribute('aGalArm', gArmA);
  const batchedGalaxies = new THREE.InstancedMesh(galPlaneGeo, createBatchedGalaxyDiskTSLMaterial(gPrmA, gCorA, gArmA), batchGalCount);
  batchedGalaxies.frustumCulled = false;
  const dummy = new THREE.Object3D();
  const lanHubs = [lanVirgo, lanHydra, lanGA, lanPavo, lanComa, lanPer, lanShap];
  for (let i = 0; i < batchGalCount; i++) {
    let gx, gy, gz, sc;
    if (i < 60) {
      // Local Sheet & Nearby Groups at true 1:1 galaxy diameters (0.05 – 0.16 Mly!)
      const th = hash2(i, 1, 501) * Math.PI * 2, rad = 6.5 + hash2(i, 2, 501) * 48;
      gx = Math.cos(th) * rad; gz = Math.sin(th) * rad; gy = (hash2(i, 3, 501) - 0.5) * 18;
      sc = 0.05 + hash2(i, 4, 501) * 0.11;
    } else {
      // Virgo, Hydra-Centaurus, Norma, Coma & Shapley cluster members at true 1:1 sizes (0.07 – 0.24 Mly!)
      const hb = lanHubs[i % lanHubs.length], sp = 28 + hash2(i, 9, 507) * 65;
      gx = hb.x + (hash2(i, 1, 507) - 0.5) * sp * 2; gy = hb.y + (hash2(i, 2, 507) - 0.5) * sp * 1.4; gz = hb.z + (hash2(i, 3, 507) - 0.5) * sp * 2;
      sc = 0.07 + Math.pow(hash2(i, 4, 507), 2) * 0.18;
    }
    dummy.position.set(gx, gy, gz); dummy.rotation.set(hash2(i, 5, 509) * Math.PI, hash2(i, 6, 509) * Math.PI * 2, hash2(i, 7, 509) * Math.PI);
    dummy.scale.setScalar(sc); dummy.updateMatrix(); batchedGalaxies.setMatrixAt(i, dummy.matrix);
    const tR = hash2(i, 8, 511), gT = tR < 0.45 ? 0 : tR < 0.75 ? 1 : 2;
    gPrm[i * 4] = gT; gPrm[i * 4 + 1] = gT === 2 ? 0 : (tR < 0.28 ? 2 : 3 + Math.floor(hash2(i, 9, 511) * 2));
    gPrm[i * 4 + 2] = 4.5 + hash2(i, 10, 511) * 4.5; gPrm[i * 4 + 3] = hash2(i, 11, 511) * 6.28;
    gCor[i * 3] = 1.0; gCor[i * 3 + 1] = 0.84; gCor[i * 3 + 2] = 0.56;
    gArm[i * 3] = gT === 2 ? 1.0 : 0.60; gArm[i * 3 + 1] = gT === 2 ? 0.78 : 0.82; gArm[i * 3 + 2] = gT === 2 ? 0.48 : 1.0;
  }
  batchedGalaxies.instanceMatrix.needsUpdate = true; cosmicWorldGroup.add(batchedGalaxies);

  // 5D. UNIVERSE-WIDE VOLUMETRIC COSMIC WEB SPREAD ACROSS ALL 93 GLY (46,500 Mly Radius!)
  //     (i) 36 Carved Pitch-Black Cosmic Supervoids (Boötes, Eridanus + 34 Deep Voids out to 42 Gly!)
  const rngWeb = makeRng(2026360);
  const webVoids = [
    { id: 'bootesvoid', pos: new THREE.Vector3(-420, 320, 410), r: 165 },
    { id: 'eridanusvoid', pos: new THREE.Vector3(640, -480, -560), r: 280 },
  ];
  for (let v = 0; v < 34; v++) {
    const r = 1400 + Math.pow(rngWeb(), 0.82) * 39_500;
    const th = rngWeb() * Math.PI * 2, ph = Math.acos(2 * rngWeb() - 1);
    webVoids.push({ pos: new THREE.Vector3(r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(th)), r: 650 + (r / 42000) * 3800 });
  }
  function inAnyCosmicVoid(pt, pad = 0.95) {
    for (let i = 0; i < webVoids.length; i++) if (pt.distanceTo(webVoids[i].pos) < webVoids[i].r * pad) return true;
    return false;
  }

  // Dedicated scale-gated container for all Universe-Wide Cosmic Web lines, nodes, walls & streams!
  const cosmicWebGroup = new THREE.Group();
  cosmicWorldGroup.add(cosmicWebGroup);

  // (ii) Quipu (2025), Shapley, Sloan, BOSS & HCB Great Walls
  const superGroup = new THREE.Group(); cosmicWebGroup.add(superGroup);
  const supVerts = [], supCols = [];
  const webNodes = [];
  SUPERSTRUCTURES_TRUE.forEach((sup) => {
    const cM = new THREE.Color(sup.color), cA = new THREE.Color(sup.accent);
    const vecs = sup.spine.map((p) => new THREE.Vector3(...p));
    vecs.forEach((v) => webNodes.push({ pos: v, heat: 0.95 }));
    const pts = new THREE.CatmullRomCurve3(vecs).getPoints(36);
    for (let i = 0; i < pts.length - 1; i++) {
      supVerts.push(pts[i].x, pts[i].y, pts[i].z, pts[i + 1].x, pts[i + 1].y, pts[i + 1].z);
      supCols.push(cM.r, cM.g, cM.b, cM.r, cM.g, cM.b);
    }
    sup.branches.forEach((br) => {
      supVerts.push(br[0][0], br[0][1], br[0][2], br[1][0], br[1][1], br[1][2]);
      supCols.push(cA.r, cA.g, cA.b, cM.r, cM.g, cM.b);
    });
  });
  const supGeo = new THREE.BufferGeometry();
  supGeo.setAttribute('position', new THREE.Float32BufferAttribute(supVerts, 3));
  supGeo.setAttribute('color', new THREE.Float32BufferAttribute(supCols, 3));
  superGroup.add(new THREE.LineSegments(supGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.65, blending: THREE.AdditiveBlending, depthWrite: false })));

  // (iii) 4 Stratified Universe-Wide Filament Shells spanning 550 Mly -> 44,000 Mly (44 Gly)!
  const webShells = [
    { count: 75,  rMin: 550,   rMax: 3200  },
    { count: 115, rMin: 3000,  rMax: 12000 },
    { count: 145, rMin: 11500, rMax: 27000 },
    { count: 155, rMin: 26500, rMax: 44000 },
  ];
  webShells.forEach((sh) => {
    let made = 0, att = 0;
    while (made < sh.count && att < sh.count * 12) {
      att++;
      const r = sh.rMin + Math.pow(rngWeb(), 0.85) * (sh.rMax - sh.rMin);
      const th = rngWeb() * Math.PI * 2, ph = Math.acos(2 * rngWeb() - 1);
      const p = new THREE.Vector3(r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(th));
      if (inAnyCosmicVoid(p, 0.96)) continue;
      const rw = Math.sin(p.x * 0.00035 + p.z * 0.00028) * Math.cos(p.y * 0.0004 - 0.6);
      webNodes.push({ pos: p, heat: rw > 0.12 ? (0.68 + rngWeb() * 0.32) : (0.08 + rngWeb() * 0.32) });
      made++;
    }
  });

  const webEdges = [], edgeKeySet = new Set();
  for (let i = 0; i < webNodes.length; i++) {
    const a = webNodes[i], dists = [];
    for (let j = 0; j < webNodes.length; j++) if (i !== j) dists.push({ j, d: a.pos.distanceTo(webNodes[j].pos) });
    dists.sort((u, v) => u.d - v.d);
    let linked = 0;
    for (let k = 0; k < Math.min(8, dists.length) && linked < 3; k++) {
      const j = dists[k].j, key = i < j ? `${i}_${j}` : `${j}_${i}`;
      if (edgeKeySet.has(key)) { linked++; continue; }
      const mid = new THREE.Vector3().addVectors(a.pos, webNodes[j].pos).multiplyScalar(0.5);
      if (inAnyCosmicVoid(mid, 0.88)) continue;
      edgeKeySet.add(key); webEdges.push([a, webNodes[j]]); linked++;
    }
  }

  // Braided Fire & Ice Filaments + Universe-Wide Galaxy Web Sprites + 4,000 GPU Inflow Streams!
  const wfVerts = [], wfCols = [];
  const cIce1 = new THREE.Color(0x2563eb), cIce2 = new THREE.Color(0x93c5fd), cFire1 = new THREE.Color(0xf97316), cFire2 = new THREE.Color(0xfef08a);
  const wMaxCount = IS_MOBILE ? 36_000 : 72_000;
  const wPos = new Float32Array(wMaxCount * 3), wCol = new Float32Array(wMaxCount * 3), wSize = new Float32Array(wMaxCount);
  const flowCount = IS_MOBILE ? 2400 : 4200;
  const flP0 = new Float32Array(flowCount * 3), flP1 = new Float32Array(flowCount * 3), flP2 = new Float32Array(flowCount * 3);
  const flPh = new Float32Array(flowCount * 2), flCol = new Float32Array(flowCount * 3), flSz = new Float32Array(flowCount);

  const edgeCurves = [];
  webEdges.forEach(([nA, nB]) => {
    const span = nA.pos.distanceTo(nB.pos);
    const ctrl = new THREE.Vector3().addVectors(nA.pos, nB.pos).multiplyScalar(0.5).add(new THREE.Vector3(randGauss(rngWeb), randGauss(rngWeb), randGauss(rngWeb)).multiplyScalar(span * 0.14));
    const curve = new THREE.QuadraticBezierCurve3(nA.pos, ctrl, nB.pos);
    const heat = (nA.heat + nB.heat) * 0.5;
    edgeCurves.push({ curve, nA, nB, ctrl, heat, span });
    const pts = curve.getPoints(6);
    const col = heat > 0.5 ? cFire1.clone().lerp(cFire2, (heat - 0.5) * 2) : cIce1.clone().lerp(cIce2, heat * 2);
    for (let s = 0; s < pts.length - 1; s++) {
      wfVerts.push(pts[s].x, pts[s].y, pts[s].z, pts[s + 1].x, pts[s + 1].y, pts[s + 1].z);
      wfCols.push(col.r, col.g, col.b, col.r, col.g, col.b);
    }
  });
  const wfGeo = new THREE.BufferGeometry();
  wfGeo.setAttribute('position', new THREE.Float32BufferAttribute(wfVerts, 3));
  wfGeo.setAttribute('color', new THREE.Float32BufferAttribute(wfCols, 3));
  cosmicWebGroup.add(new THREE.LineSegments(wfGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.24, blending: THREE.AdditiveBlending, depthWrite: false })));

  for (let i = 0; i < wMaxCount; i++) {
    const ec = edgeCurves[i % edgeCurves.length], t = Math.random();
    ec.curve.getPoint(t, qTmp);
    const sp = ec.span * (0.025 + Math.abs(t * 2 - 1) * 0.04);
    const gx = qTmp.x + randGauss(rngWeb) * sp, gy = qTmp.y + randGauss(rngWeb) * sp, gz = qTmp.z + randGauss(rngWeb) * sp;
    const dist = Math.hypot(gx, gy, gz);
    const sc = dist > 44_200 ? (44_200 / dist) : 1.0;
    wPos[i * 3] = gx * sc; wPos[i * 3 + 1] = gy * sc; wPos[i * 3 + 2] = gz * sc;

    // Cosmological Redshift + Fire & Ice color gradient all the way to 44 Gly (z ~ 14)!
    const zF = Math.min(dist, 44_200) / 44_200;
    const hot = ec.heat > 0.52 || Math.abs(t - 0.5) > 0.36;
    if (zF > 0.72) {
      wCol[i * 3] = 1.0; wCol[i * 3 + 1] = 0.36 - (zF - 0.72) * 0.7; wCol[i * 3 + 2] = 0.20;
    } else if (hot) {
      wCol[i * 3] = 1.0; wCol[i * 3 + 1] = 0.78; wCol[i * 3 + 2] = 0.42;
    } else {
      wCol[i * 3] = 0.42; wCol[i * 3 + 1] = 0.72; wCol[i * 3 + 2] = 1.0;
    }
    wSize[i] = (14 + dist * 0.0085) * (0.55 + Math.random() * 0.75);
  }
  const webSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(wPos, 3), new THREE.InstancedBufferAttribute(wCol, 3), new THREE.InstancedBufferAttribute(wSize, 1),
    { brightness: 1.05, opacity: 0.52, highEnergy: true }
  ));
  webSprites.count = Math.round(wMaxCount * QUALITY_PROFILES.balanced.ratio); webSprites.frustumCulled = false;
  cosmicWebGroup.add(webSprites);

  for (let i = 0; i < flowCount; i++) {
    const ec = edgeCurves[i % edgeCurves.length];
    flP0[i * 3] = ec.nA.pos.x; flP0[i * 3 + 1] = ec.nA.pos.y; flP0[i * 3 + 2] = ec.nA.pos.z;
    flP1[i * 3] = ec.ctrl.x;   flP1[i * 3 + 1] = ec.ctrl.y;   flP1[i * 3 + 2] = ec.ctrl.z;
    flP2[i * 3] = ec.nB.pos.x; flP2[i * 3 + 1] = ec.nB.pos.y; flP2[i * 3 + 2] = ec.nB.pos.z;
    flPh[i * 2] = rngWeb(); flPh[i * 2 + 1] = 0.03 + rngWeb() * 0.06;
    flCol[i * 3] = ec.heat > 0.5 ? 1.0 : 0.45; flCol[i * 3 + 1] = ec.heat > 0.5 ? 0.84 : 0.88; flCol[i * 3 + 2] = ec.heat > 0.5 ? 0.48 : 1.0;
    flSz[i] = 48 + ec.span * 0.025;
  }
  const nFP0 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flP0, 3));
  const nFP1 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flP1, 3));
  const nFP2 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flP2, 3));
  const nFPh = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flPh, 2));
  const ftF = mod(nFPh.x.add(uTime.mul(nFPh.y)), 1.0), fuF = float(1.0).sub(ftF);
  const webFlowSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    nFP0.mul(fuF.mul(fuF)).add(nFP1.mul(fuF.mul(ftF).mul(2.0))).add(nFP2.mul(ftF.mul(ftF))),
    new THREE.InstancedBufferAttribute(flCol, 3), new THREE.InstancedBufferAttribute(flSz, 1),
    { isNodePos: true, brightness: 1.55, opacity: 0.84, highEnergy: true }
  ));
  webFlowSprites.count = flowCount; webFlowSprites.frustumCulled = false; cosmicWebGroup.add(webFlowSprites);

  // (iv) 45,000 True 1:1 Void-Carved Deep-Field Miniature Galaxies (Real 0.05-0.22 Mly sizes nearby, crisp pinpoints far!)
  const fgMaxCount = IS_MOBILE ? 22_000 : 42_000;
  const fgPos = new Float32Array(fgMaxCount * 3), fgCol = new Float32Array(fgMaxCount * 3), fgData = new Float32Array(fgMaxCount * 4);
  const rngFG = makeRng(202630150);
  const heroVecs = HERO_GALAXIES.map((h) => ({ p: new THREE.Vector3(...h.pos), pad: Math.max(h.r * 18, 2.2) }));
  let fgMade = 0, fgAtt = 0;
  while (fgMade < fgMaxCount && fgAtt < fgMaxCount * 3) {
    fgAtt++;
    const tier = rngFG();
    let r, galDia;
    if (tier < 0.22) {
      // Nearby Universe (8 – 550 Mly): True 1:1 physical galaxy diameters (50k – 210k ly!)
      r = 8 + Math.pow(rngFG(), 0.82) * 542;
      galDia = 0.055 + rngFG() * 0.165;
    } else if (tier < 0.56) {
      // Mid-Universe (550 – 8,500 Mly): Crisp distant galaxies & compact groups (0.14 – 1.8 Mly)
      r = 550 + Math.pow(rngFG(), 0.84) * 7950;
      galDia = (0.14 + (r / 8500) * 1.45) * (0.6 + rngFG() * 0.8);
    } else {
      // JWST Deep Field (8,500 – 44,000 Mly): Delicate sub-degree high-z pinpoints (never giant fog!)
      r = 8500 + Math.pow(rngFG(), 0.85) * 35_500;
      galDia = (1.6 + Math.pow((r - 8500) / 35_500, 1.05) * 14.5) * (0.55 + rngFG() * 0.85);
    }
    const th = rngFG() * Math.PI * 2, ph = Math.acos(2 * rngFG() - 1);
    qTmp.set(r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(th));
    if (qTmp.distanceTo(lanVoid) < 62 || inAnyCosmicVoid(qTmp, 0.94)) continue;
    // Keep clean breathing room around every Hero Galaxy!
    let nearHero = false;
    for (let h = 0; h < heroVecs.length; h++) {
      if (qTmp.distanceTo(heroVecs[h].p) < heroVecs[h].pad) { nearHero = true; break; }
    }
    if (nearHero) continue;

    const zS = Math.min(r / 44_000, 1.0);
    fgPos[fgMade * 3] = qTmp.x; fgPos[fgMade * 3 + 1] = qTmp.y; fgPos[fgMade * 3 + 2] = qTmp.z;
    const tPick = rngFG();
    const tile = tPick < 0.40 ? 0 : tPick < 0.66 ? 1 : tPick < 0.88 ? 2 : 3;
    fgCol[fgMade * 3] = tile === 2 ? 1.0 : 0.74; fgCol[fgMade * 3 + 1] = tile === 2 ? 0.80 : 0.86; fgCol[fgMade * 3 + 2] = tile === 2 ? 0.50 : 1.0;
    fgData[fgMade * 4] = galDia;
    fgData[fgMade * 4 + 1] = zS; fgData[fgMade * 4 + 2] = rngFG(); fgData[fgMade * 4 + 3] = tile;
    fgMade++;
  }
  const uFieldGalOpacity = uniform(0.54);
  const fieldGalSprites = new THREE.Sprite(createFieldGalaxyTSLMaterial(
    textures.galaxyAtlas,
    new THREE.InstancedBufferAttribute(fgPos.subarray(0, fgMade * 3), 3),
    new THREE.InstancedBufferAttribute(fgCol.subarray(0, fgMade * 3), 3),
    new THREE.InstancedBufferAttribute(fgData.subarray(0, fgMade * 4), 4),
    uFieldGalOpacity
  ));
  fieldGalSprites.count = Math.round(fgMade * QUALITY_PROFILES.balanced.ratio);
  fieldGalSprites.frustumCulled = false; fieldGalSprites.renderOrder = -12;
  cosmicWorldGroup.add(fieldGalSprites);

  // (v) True 3D Volumetric Ray-Marched IllustrisTNG Dual-Gyroid Cosmic Foam Sphere (r = 46,200 Mly = 46.2 Gly!)
  const uWebVolCamLocal = uniform(new THREE.Vector3(0.1, 0.1, 0.2));
  const uWebVolOpacity = uniform(0.82);
  const uWebVolLod = uniform(QUALITY_PROFILES.balanced.ratio);
  const webVolMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 40, 28),
    createCosmicWebVolumeTSLMaterial(uWebVolCamLocal, uWebVolOpacity, uWebVolLod)
  );
  const WEB_VOL_RADIUS_MLY = 46_200;
  webVolMesh.scale.setScalar(WEB_VOL_RADIUS_MLY);
  webVolMesh.frustumCulled = false; webVolMesh.renderOrder = -14;
  cosmicWorldGroup.add(webVolMesh);

  // (vi) ESA Planck CMB Surface of Last Scattering (Exact True 1:1 r = 46,500 Mly -> 93.0 Gly Diameter!)
  // Completely invisible (uCmbOpacity = 0) when viewing galaxies so deep space stays pure pitch black!
  const uCmbOpacity = uniform(0.0);
  const cmbShell = new THREE.Mesh(new THREE.SphereGeometry(46_500, 96, 64), createPlanckCmbTSLMaterial(uCmbOpacity));
  cmbShell.renderOrder = -18; cmbShell.visible = false;
  cosmicWorldGroup.add(cmbShell);
  const cmbRingPts = [];
  for (let s = 0; s <= 180; s++) { const a = (s / 180) * Math.PI * 2; cmbRingPts.push(new THREE.Vector3(Math.cos(a) * 46_800, 0, Math.sin(a) * 46_800)); }
  const cmbRing = new THREE.Line(new THREE.BufferGeometry().setFromPoints(cmbRingPts), new THREE.LineBasicMaterial({ color: 0xfb923c, transparent: true, opacity: 0.35, depthWrite: false }));
  cmbRing.visible = false;
  cosmicWorldGroup.add(cmbRing);

  // Register Cosmic Landmarks (all anchored inside our single continuous 1:1 cosmic volume!)
  const mkAnchor = (id, name, radius, posArr, extra = {}) => {
    const a = new THREE.Group(); cosRoot.add(a);
    frames.cosmic.bodies.set(id, { id, name, radius, pos: new Vec3D(...posArr), group: a, ...extra });
  };
  mkAnchor('laniakea', 'Laniakea Supercluster (520 Mly)', 120, L.attractor, { major: true });
  mkAnchor('quipu',    'Quipu Superstructure (1.3 Gly)',  280, SUPERSTRUCTURES_TRUE[0].labelPos, { major: true });
  mkAnchor('sloanwall','Sloan Great Wall (1.37 Gly)',     320, SUPERSTRUCTURES_TRUE[2].labelPos, { major: true });
  mkAnchor('hcbwall',  'HCB Great Wall (~10 Gly)',       2200, SUPERSTRUCTURES_TRUE[4].labelPos, { major: true });
  mkAnchor('momz14',   'MoM-z14 (z = 14.44 Dawn)',        800, [19500, 9800, -24500], { cmb: true });
  mkAnchor('web',      'Universe-Wide Cosmic Web (93 Gly)', 14_000, [0, 0, 0], { major: true });
  mkAnchor('cmb',      'Observable Universe (93 Gly Planck CMB)', 46_500, [0, 0, 0], { major: true, cmb: true });

  const estimatedVramMb = IS_MOBILE ? 82 : 168;

  return {
    frames, bgGroup, orbitLinesGroup, constellationLines, asteroidBelt, radioBubble,
    mwDustLanes, laniakeaGroup, cosmicWebGroup, webVolMesh, fieldGalSprites, cmbShell, cmbRing, cosmicWorldGroup,
    uSunPos, uSaturnPos, uBhCamLocal, uBhSpin, uBhCinematic, uSkyGalOpacity, uFieldGalOpacity, uCmbOpacity,
    uWebVolCamLocal, uWebVolOpacity, uWebVolLod,
    bhMesh, bhGroup, galGroup, mwSprites, mwMaxCount, webSprites, wMaxCount, fgMade,
    siriusBPivot, ojSecondaryGroup, heroGalMeshes, exoPlanetOrbits, cometTailPivot,
    WEB_VOL_RADIUS_MLY, estimatedVramMb, applyBlackHolePreset, userLaniakeaOn: true, userWebVolOn: true, userCmbOn: true,
    getActiveBh: () => BLACK_HOLE_CATALOG[activeBhKey],
    applyParticleQuality(profile) {
      mwSprites.count = Math.round(mwMaxCount * profile.ratio);
      webSprites.count = Math.round(wMaxCount * profile.ratio);
      fieldGalSprites.count = Math.round(fgMade * profile.ratio);
      uWebVolLod.value = profile.ratio;
      const iters = profile.ratio < 0.6 ? 64 : profile.ratio < 0.9 ? (IS_MOBILE ? 80 : 96) : 128;
      uBhIterations.value = iters;
      uBhStepSize.value = 0.0071 * (128 / iters);
    },
    updateSolarPositions(dt, timeScaleDaysPerSec, orreryMode) {
      frames.solar.bodies.get('sun').pos.set(0, 0, 0);
      for (const body of frames.solar.bodies.values()) {
        if (body.id === 'sun') { body.spinMesh.rotation.y += dt * body.spin; continue; }
        if (body.spinMesh) body.spinMesh.rotation.y += dt * body.spin;
        if (body.isComet) {
          body.angle += dt * 0.002 * Math.min(Math.max(timeScaleDaysPerSec, 0.2), 10);
          const rKm = orreryMode ? 1.45e8 : body.au * KM_PER_AU;
          body.pos.set(Math.cos(body.angle) * rKm, rKm * 0.14, Math.sin(body.angle) * rKm);
          if (cometTailPivot) {
            // Local-space quaternion: +Z ion tail strictly away from Sun, -Z physical anti-tail strictly toward Sun!
            _cometDir.set(body.pos.x, body.pos.y, body.pos.z).normalize();
            cometTailPivot.quaternion.setFromUnitVectors(_zUnit, _cometDir);
          }
          continue;
        }
        body.angle += (dt * timeScaleDaysPerSec / body.periodDays) * Math.PI * 2;
        if (body.parent) {
          const p = frames.solar.bodies.get(body.parent), r = orreryMode ? body.orbitKm * 12 : body.orbitKm;
          body.pos.set(p.pos.x + Math.cos(body.angle) * r, p.pos.y + Math.sin(body.angle * 0.5) * r * 0.06, p.pos.z + Math.sin(body.angle) * r);
        } else {
          const rKm = orreryMode ? (15_000_000 + Math.pow(body.au, 0.52) * 58_000_000) : body.au * KM_PER_AU;
          body.pos.set(Math.cos(body.angle) * rKm, 0, Math.sin(body.angle) * rKm);
        }
      }
      uSaturnScale.value = orreryMode ? 85.0 : 1.0;
      for (const body of frames.solar.bodies.values()) {
        body.group.scale.setScalar(orreryMode ? (body.id === 'sun' ? 6.5 : body.parent ? 28 : body.radiusKm < 10_000 ? 320 : 85) : 1);
      }
      for (const line of orbitLinesGroup.children) {
        const au = line.userData.baseAu;
        line.scale.setScalar(orreryMode ? ((15_000_000 + Math.pow(au, 0.52) * 58_000_000) / (au * KM_PER_AU)) : 1);
      }
      asteroidBelt.visible = !orreryMode;
    },
  };
}

// =============================================================================
// 3. 64-BIT FLOATING-ORIGIN MULTI-SCALE CONTROLLER + UNIVERSAL CORE-ZOOM SMBH!
// =============================================================================
class MultiScaleController {
  constructor(camera, domElement, universe) {
    this.camera = camera; this.dom = domElement; this.universe = universe;
    this.activeFrame = 'solar'; this.targetId = 'earth'; this.cameraPos = new Vec3D();
    this.prevCameraPos = new Vec3D(); this.speedC = 0;
    this.yaw = 0.85; this.pitch = 0.24; this.targetYaw = this.yaw; this.targetPitch = this.pitch;
    this.altitude = 15_500; this.targetAltitude = 15_500; this.orreryMode = false;
    this.transition = null; this.lookOffset = new THREE.Vector3();
    this.activePointers = new Map(); this.lastPinchDist = null; this.onFrameChange = null;
    this._invQuat = new THREE.Quaternion(); this._tmpCam = new THREE.Vector3();
    this._bindEvents();
    this.setFrame('solar', 'earth', 15_500, true);
  }

  getLimits(frameName, body) {
    if (frameName === 'solar') { const r = body.radiusKm * (this.orreryMode ? body.group.scale.x : 1); return { min: Math.max(r * 0.08, 45), max: 1.4e10 }; }
    if (frameName === 'stellar') return { min: body.radius * 0.65, max: 360 };
    if (frameName === 'nebula') return { min: 4.5, max: 240 };
    if (frameName === 'galactic') return { min: 40, max: 350_000 };
    if (frameName === 'blackhole') return { min: 0.34, max: 5.5 };
    return { min: 0.004, max: 118_000 }; // Continuous 1:1 cosmic volume (4,000 ly -> 118 Gly!)
  }

  setFrame(frameName, bodyId, altitude = null, instant = false) {
    const frameChanged = this.activeFrame !== frameName;
    const prevFrame = this.universe.frames[this.activeFrame];
    const prevBody = prevFrame ? prevFrame.bodies.get(this.targetId) : null;

    for (const [key, f] of Object.entries(this.universe.frames)) f.root.visible = key === frameName;
    this.activeFrame = frameName;
    const frame = this.universe.frames[frameName];
    const body = frame.bodies.get(bodyId) || frame.bodies.values().next().value;
    this.targetId = body.id;

    if (frameName === 'blackhole') this.universe.applyBlackHolePreset(body.id);

    const defaultAlt = frameName === 'solar'
      ? Math.max((body.radiusKm * (this.orreryMode ? body.group.scale.x : 1)) * (body.isComet ? 42 : 2.5), 2_500)
      : frameName === 'stellar' ? body.radius * 2.8
      : frameName === 'nebula' ? body.radius * 1.9
      : frameName === 'galactic' ? (body.id === 'milkyway' ? 95_000 : 850)
      : frameName === 'blackhole' ? 1.74
      : body.id === 'cmb' ? 105_000
      : body.id === 'web' ? 38_000
      : body.id === 'laniakea' ? 540
      : body.id === 'quipu' ? 1450
      : body.id === 'sloanwall' ? 1800
      : body.id === 'hcbwall' ? 9500
      : body.id === 'momz14' ? 4200
      : Math.max((body.radius || 0.08) * 3.1, 0.08);

    const nextAlt = altitude ?? defaultAlt;
    this.targetAltitude = nextAlt;

    this.camera.near = frame.near; this.camera.far = frame.far;
    this.camera.updateProjectionMatrix();
    this.universe.bgGroup.scale.setScalar((frame.far * 0.88) / 1000);

    if (instant || frameChanged || frameName === 'blackhole') {
      this.altitude = nextAlt; this.transition = null;
      if (frameName === 'galactic' && body.id === 'milkyway') { this.targetPitch = 0.56; this.pitch = 0.56; }
      else if (frameName === 'blackhole') { this.targetPitch = 0.07; this.pitch = 0.07; this.targetYaw = 0.12; this.yaw = 0.12; }
      else if (frameName === 'cosmic' && body.id === 'laniakea') { this.targetPitch = 0.42; this.pitch = 0.42; this.targetYaw = 0.65; this.yaw = 0.65; }
      else if (frameName === 'cosmic' && body.id === 'cmb') { this.targetPitch = 0.34; this.pitch = 0.34; }
      if (this.onFrameChange) this.onFrameChange(frameName, body.name, frameChanged);
    } else {
      this.transition = { elapsed: 0, duration: 1.75, startCam: new Vec3D().copy(this.cameraPos), startLook: new Vec3D().copy((prevBody || body).pos) };
    }
  }

  _orbitPos(body, yaw, pitch, alt, out) {
    const baseR = this.activeFrame === 'solar'
      ? body.radiusKm * (this.orreryMode ? body.group.scale.x : 1)
      : (this.activeFrame === 'nebula' || (this.activeFrame === 'cosmic' && (body.id === 'cmb' || body.id === 'web'))) ? 0 : (body.radius || 0);
    const r = baseR + alt, cosP = Math.cos(pitch);
    return out.set(body.pos.x + r * cosP * Math.sin(yaw), body.pos.y + r * Math.sin(pitch), body.pos.z + r * cosP * Math.cos(yaw));
  }

  update(dt) {
    const frame = this.universe.frames[this.activeFrame];
    const body = frame.bodies.get(this.targetId);
    if (!body) return;

    // 1. Bidirectional Zoom Handoffs + UNIVERSAL CORE-ZOOM INTO ANY GALAXY'S BLACK HOLE!
    if (this.activeFrame === 'solar' && this.targetAltitude > 1.0e10) { this.setFrame('galactic', 'solar_neighborhood', 120, true); return; }
    if (this.activeFrame === 'galactic' && this.targetId === 'solar_neighborhood' && this.targetAltitude < 45) { this.setFrame('solar', 'sun', 5.2e9, true); return; }
    if (this.activeFrame === 'galactic' && this.targetId === 'milkyway' && this.targetAltitude < 140) { this.setFrame('blackhole', 'sgra', 2.2, true); return; }
    if (this.activeFrame === 'galactic' && this.targetAltitude > 280_000) { this.setFrame('cosmic', 'localgroup', 0.38, true); return; }

    // Zooming out of ANY Black Hole returns seamlessly to its host galaxy!
    if (this.activeFrame === 'blackhole' && this.targetAltitude > 4.6) {
      const bh = this.universe.getActiveBh();
      const exitAlt = bh.hostFrame === 'galactic' ? 3_800 : Math.max((this.universe.frames.cosmic.bodies.get(bh.hostId)?.radius || 0.08) * 2.4, 0.14);
      this.setFrame(bh.hostFrame, bh.hostId, exitAlt, true);
      return;
    }

    // Zooming into the nucleus of ANY Hero Galaxy launches its dedicated Kerr Gargantua SMBH!
    if (this.activeFrame === 'cosmic' && body.bhId && this.targetAltitude < Math.max(body.radius * 0.22, 0.012)) {
      if (body.id === 'localgroup') { this.setFrame('galactic', 'milkyway', 110_000, true); return; }
      this.setFrame('blackhole', body.bhId, 2.2, true);
      return;
    }

    const damp = 1 - Math.exp(-8.5 * dt);
    this.yaw += (this.targetYaw - this.yaw) * damp;
    this.pitch += (this.targetPitch - this.pitch) * damp;
    this.altitude += (this.targetAltitude - this.altitude) * damp;

    // Dynamic near-plane clamping for crisp Reversed-Z precision from 4,000 ly to 118 Gly!
    if (this.activeFrame === 'solar' || this.activeFrame === 'cosmic') {
      const minN = this.activeFrame === 'solar' ? 0.1 : 0.002;
      const maxN = this.activeFrame === 'solar' ? 250 : 350;
      const desiredNear = Math.max(minN, Math.min(maxN, this.altitude * 0.006));
      if (Math.abs(this.camera.near - desiredNear) / this.camera.near > 0.25) {
        this.camera.near = desiredNear; this.camera.updateProjectionMatrix();
      }
    }

    this.prevCameraPos.copy(this.cameraPos);
    this.camera.position.set(0, 0, 0);
    if (this.transition) {
      this.transition.elapsed += dt;
      const t = Math.min(this.transition.elapsed / this.transition.duration, 1);
      const s = t * t * t * (t * (t * 6 - 15) + 10);
      const endCam = this._orbitPos(body, this.yaw, this.pitch, this.altitude, new Vec3D());
      this.cameraPos.set(
        this.transition.startCam.x + (endCam.x - this.transition.startCam.x) * s,
        this.transition.startCam.y + (endCam.y - this.transition.startCam.y) * s,
        this.transition.startCam.z + (endCam.z - this.transition.startCam.z) * s
      );
      const lx = this.transition.startLook.x + (body.pos.x - this.transition.startLook.x) * s;
      const ly = this.transition.startLook.y + (body.pos.y - this.transition.startLook.y) * s;
      const lz = this.transition.startLook.z + (body.pos.z - this.transition.startLook.z) * s;
      this.lookOffset.set(lx - this.cameraPos.x, ly - this.cameraPos.y, lz - this.cameraPos.z);
      this.camera.lookAt(this.lookOffset);
      if (t >= 1) this.transition = null;
    } else {
      this._orbitPos(body, this.yaw, this.pitch, this.altitude, this.cameraPos);
      this.lookOffset.set(body.pos.x - this.cameraPos.x, body.pos.y - this.cameraPos.y, body.pos.z - this.cameraPos.z);
      this.camera.lookAt(this.lookOffset);
    }

    // Compute real physical flight speed in multiples of c!
    if (dt > 0.0001) {
      const stepDist = this.cameraPos.distanceTo(this.prevCameraPos);
      const kmPerUnit = this.activeFrame === 'solar' ? 1 : this.activeFrame === 'galactic' ? 9.4607e12 : this.activeFrame === 'cosmic' ? 9.4607e18 : 1e7;
      this.speedC = this.speedC * 0.8 + ((stepDist * kmPerUnit / dt) / C_KM_S) * 0.2;
    }

    this.camera.updateMatrixWorld();

    // 64-bit Floating Origin Sync!
    const cx = this.cameraPos.x, cy = this.cameraPos.y, cz = this.cameraPos.z;
    for (const b of frame.bodies.values()) b.group.position.set(b.pos.x - cx, b.pos.y - cy, b.pos.z - cz);

    if (this.activeFrame === 'solar') {
      this.universe.orbitLinesGroup.position.set(-cx, -cy, -cz);
      this.universe.asteroidBelt.position.set(-cx, -cy, -cz);
      this.universe.uSunPos.value.set(-cx, -cy, -cz);
      const sat = frame.bodies.get('saturn');
      this.universe.uSaturnPos.value.set(sat.pos.x - cx, sat.pos.y - cy, sat.pos.z - cz);
    } else if (this.activeFrame === 'blackhole') {
      // Transform camera into the tilted black hole's exact local unit-sphere space!
      this._invQuat.copy(this.universe.bhMesh.quaternion).invert();
      this._tmpCam.set(cx, cy, cz).applyQuaternion(this._invQuat);
      this.universe.uBhCamLocal.value.copy(this._tmpCam);
    } else if (this.activeFrame === 'cosmic') {
      this.universe.cosmicWorldGroup.position.set(-cx, -cy, -cz);
      // Feed exact normalized camera coordinates into the 93 Gly Volumetric Cosmic Web ray-marcher!
      const invR = 1.0 / this.universe.WEB_VOL_RADIUS_MLY;
      this.universe.uWebVolCamLocal.value.set(cx * invR, cy * invR, cz * invR);

      // Strict True 1:1 Scale-Aware Crossfading -> Pitch-black sky behind every single galaxy!
      const camRadMly = Math.hypot(cx, cy, cz);
      const isWebTarget = ['quipu', 'sloanwall', 'hcbwall', 'web', 'cmb', 'momz14'].includes(this.targetId);
      const showWebLines = (camRadMly > 260) || isWebTarget;
      this.universe.cosmicWebGroup.visible = showWebLines;

      // 93 Gly Volumetric Cosmic Web foam ONLY fades in at cosmological scales (> 650 Mly)
      const webFade = THREE.MathUtils.smoothstep(camRadMly, 650, 2800);
      this.universe.uWebVolOpacity.value = this.universe.userWebVolOn ? (0.82 * webFade) : 0.0;
      this.universe.webVolMesh.visible = this.universe.userWebVolOn && webFade > 0.005;

      // Laniakea Supercluster ONLY visible between 40 Mly and 14,000 Mly (or when targeted!)
      const lanInRange = (camRadMly > 40 && camRadMly < 14_000) || this.targetId === 'laniakea';
      this.universe.laniakeaGroup.visible = this.universe.userLaniakeaOn && lanInRange;

      // 93 Gly Planck CMB Shell stays 100% INVISIBLE below 12 Gly so galaxy backgrounds are pure pitch black!
      const cmbFade = this.targetId === 'cmb' ? 1.0 : THREE.MathUtils.smoothstep(camRadMly, 12_000, 34_000);
      const showCmb = this.universe.userCmbOn && cmbFade > 0.005;
      this.universe.cmbShell.visible = showCmb;
      this.universe.cmbRing.visible = showCmb;
      this.universe.uCmbOpacity.value = showCmb ? cmbFade : 0.0;
    }
  }

  _zoomBy(factor) {
    const frame = this.universe.frames[this.activeFrame];
    const lim = this.getLimits(this.activeFrame, frame.bodies.get(this.targetId));
    this.targetAltitude = Math.max(lim.min, Math.min(lim.max, this.targetAltitude * factor));
  }

  _bindEvents() {
    this.dom.addEventListener('pointerdown', (e) => {
      this.transition = null;
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      try { this.dom.setPointerCapture(e.pointerId); } catch {}
    });
    this.dom.addEventListener('pointermove', (e) => {
      if (!this.activePointers.has(e.pointerId)) return;
      const prev = this.activePointers.get(e.pointerId);
      const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.activePointers.size === 1) {
        const fovScale = Math.max(0.08, this.camera.fov / 48);
        this.targetYaw -= dx * 0.0052 * fovScale;
        this.targetPitch = Math.max(-1.48, Math.min(1.48, this.targetPitch + dy * 0.0052 * fovScale));
      } else if (this.activePointers.size === 2) {
        const pts = [...this.activePointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this.lastPinchDist !== null) this._zoomBy(this.lastPinchDist / Math.max(dist, 1));
        this.lastPinchDist = dist;
      }
    });
    const release = (e) => { this.activePointers.delete(e.pointerId); if (this.activePointers.size < 2) this.lastPinchDist = null; };
    this.dom.addEventListener('pointerup', release); this.dom.addEventListener('pointercancel', release);
    this.dom.addEventListener('wheel', (e) => { e.preventDefault(); this.transition = null; this._zoomBy(Math.exp(e.deltaY * 0.0014)); }, { passive: false });
  }
}

// =============================================================================
// 4. EARTH SURFACE PORTAL (MAPLIBRE GL JS)
// =============================================================================
let portalMap = null, portalOpen = false;
function openEarthPortal() {
  document.getElementById('earth-portal').classList.add('open');
  portalOpen = true;
  if (!portalMap && window.maplibregl) {
    portalMap = new maplibregl.Map({
      container: 'portal-map', center: [85.8245, 20.2961], zoom: 11.5, pitch: 58, bearing: -20,
      style: {
        version: 8,
        sources: { esriSat: { type: 'raster', tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'], tileSize: 256, attribution: 'Esri World Imagery' } },
        layers: [{ id: 'sat', type: 'raster', source: 'esriSat' }],
      },
    });
  } else if (portalMap) portalMap.resize();
}
document.getElementById('openPortalBtn').addEventListener('click', () => { document.getElementById('drawer').classList.remove('open'); openEarthPortal(); });
document.getElementById('quickPortalBtn').addEventListener('click', openEarthPortal);
document.getElementById('closePortalBtn').addEventListener('click', () => { document.getElementById('earth-portal').classList.remove('open'); portalOpen = false; });
document.querySelectorAll('#earth-portal [data-fly]').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (!portalMap) return;
    const [lng, lat, zoom] = btn.dataset.fly.split(',').map(Number);
    portalMap.flyTo({ center: [lng, lat], zoom, pitch: 60, duration: 2200 });
  });
});

// =============================================================================
// 5. BOOTSTRAP, THERMAL GUARD, TELEPHOTO FOV, EXPOSURE EV & UI WIRING
// =============================================================================
async function init() {
  const renderer = new THREE.WebGPURenderer({ antialias: true, reversedDepthBuffer: true, powerPreference: 'high-performance' });
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  await renderer.init();

  let activeQualityKey = 'balanced', thermalDprMultiplier = 1.0;
  function applyDpr(frameName) {
    const prof = QUALITY_PROFILES[activeQualityKey];
    const frameScale = frameName === 'blackhole' ? prof.bhDprScale : 1.0;
    renderer.setPixelRatio(Math.max(0.65, Math.min(window.devicePixelRatio || 1, prof.dprCap) * frameScale * thermalDprMultiplier));
    renderer.setSize(window.innerWidth, window.innerHeight);
  }
  applyDpr('solar');
  document.body.appendChild(renderer.domElement);

  const isWebGPU = Boolean(renderer.backend?.isWebGPUBackend);
  const gpuDevice = renderer.backend?.device;
  if (gpuDevice && gpuDevice.lost) {
    gpuDevice.lost.then((info) => {
      document.getElementById('telemetry').innerHTML =
        `<b style="color:#f87171">GPU Context Reset:</b><br>${info.message || 'Driver watchdog triggered'}<br>` +
        `<button onclick="location.reload()" style="margin-top:6px;padding:4px 8px;border-radius:6px;border:1px solid #38bdf8;background:#0f172a;color:#e0f2fe;cursor:pointer;">Reload Engine</button>`;
    });
  }

  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x000000);
  const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 1.0, 1.8e10);
  const universe = createUniverse(scene);
  const controller = new MultiScaleController(camera, renderer.domElement, universe);

  // WebGPU HDR Post-Processing Bloom (Three.js r187 RenderPipeline + BloomNode — exact Singularity glow!)
  let renderPipeline = null, bloomPass = null;
  try {
    const PipelineCtor = THREE.RenderPipeline || THREE.PostProcessing;
    if (PipelineCtor) {
      renderPipeline = new PipelineCtor(renderer);
      const scenePass = pass(scene, camera);
      const scenePassColor = scenePass.getTextureNode('output');
      bloomPass = bloom(scenePassColor, 0.14, 0.18, 0.55);
      renderPipeline.outputNode = scenePassColor.add(bloomPass);
    }
  } catch (e) {
    console.warn('RenderPipeline bloom unavailable, falling back to direct render:', e);
    renderPipeline = null; bloomPass = null;
  }

  function syncBloomForFrame(fr) {
    if (!bloomPass) return;
    if (fr === 'blackhole') {
      bloomPass.strength.value = 0.24; bloomPass.radius.value = 0.15; bloomPass.threshold.value = 0.0;
    } else if (fr === 'solar' || fr === 'stellar') {
      bloomPass.strength.value = 0.14; bloomPass.radius.value = 0.18; bloomPass.threshold.value = 0.55;
    } else {
      bloomPass.strength.value = 0.08; bloomPass.radius.value = 0.12; bloomPass.threshold.value = 0.65;
    }
  }
  syncBloomForFrame('solar');

  const hwInfoEl = document.getElementById('hwInfo');
  if (gpuDevice && gpuDevice.limits) {
    hwInfoEl.innerHTML = `Max GPU Buffer: <b>${Math.round((gpuDevice.limits.maxBufferSize || 0) / 1048576)} MB</b><br>Max Storage: <b>${Math.round((gpuDevice.limits.maxStorageBufferBindingSize || 0) / 1048576)} MB</b><br>Est. VRAM: <b>~${universe.estimatedVramMb} MB</b> (Safe)`;
  } else {
    hwInfoEl.innerHTML = `Backend: <b>WebGL 2 Fallback</b><br>Est. VRAM: <b>~${universe.estimatedVramMb} MB</b>`;
  }

  const badgesEl = document.getElementById('badges'), toastEl = document.getElementById('toast');
  let toastTimer = null;
  function showToast(msg) { toastEl.textContent = msg; toastEl.classList.add('show'); clearTimeout(toastTimer); toastTimer = setTimeout(() => toastEl.classList.remove('show'), 2200); }

  function renderBadges() {
    const title = { solar: 'Solar 1:1', stellar: 'Stars & Exoplanets', nebula: '3D Nebulae', galactic: 'Milky Way 1:1', blackhole: 'Gargantua Kerr', cosmic: '1:1 Extragalactic → 93 Gly' }[controller.activeFrame];
    badgesEl.innerHTML = `<span class="badge ${isWebGPU ? 'gpu' : 'gl'}">${isWebGPU ? 'WebGPU' : 'WebGL 2'}</span><span class="badge rz">${renderer.reversedDepthBuffer ? 'Rev-Z' : 'Std-Z'}</span><span class="badge hdr">ACES HDR</span><span class="badge frame">${title}</span>`;
  }
  renderBadges();
  controller.onFrameChange = (fr, name, changed) => { applyDpr(fr); syncBloomForFrame(fr); renderBadges(); if (changed || fr === 'blackhole') showToast(`TARGET → ${name.toUpperCase()}`); };

  const drawer = document.getElementById('drawer');
  document.getElementById('navToggle').addEventListener('click', () => drawer.classList.toggle('open'));
  const hudEl = document.getElementById('hud'), cinemaBtn = document.getElementById('cinemaBtn');
  cinemaBtn.addEventListener('click', () => {
    const on = hudEl.classList.toggle('cinema');
    cinemaBtn.classList.toggle('active', on);
    if (on) drawer.classList.remove('open');
  });
  document.getElementById('telemetryCard').addEventListener('click', (e) => {
    e.currentTarget.classList.toggle('compact');
  });

  // Telephoto FOV, HDR Exposure EV & Kerr Spin Sliders
  const fovSlider = document.getElementById('fovSlider'), fovVal = document.getElementById('fovVal');
  fovSlider.addEventListener('input', () => {
    const v = parseFloat(fovSlider.value);
    camera.fov = v; camera.updateProjectionMatrix();
    fovVal.textContent = v < 1 ? `${v.toFixed(2)}°` : `${v.toFixed(1)}°`;
  });
  const expSlider = document.getElementById('expSlider'), expVal = document.getElementById('expVal');
  expSlider.addEventListener('input', () => {
    const v = parseFloat(expSlider.value);
    renderer.toneMappingExposure = v; expVal.textContent = `${v.toFixed(2)} EV`;
  });
  const spinSlider = document.getElementById('spinSlider'), spinVal = document.getElementById('spinVal');
  spinSlider.addEventListener('input', () => {
    const v = parseFloat(spinSlider.value);
    universe.uBhSpin.value = v; spinVal.textContent = v.toFixed(2);
  });

  // Quality Presets
  document.querySelectorAll('#qualityRow [data-qual]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#qualityRow [data-qual]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active'); activeQualityKey = btn.dataset.qual; thermalDprMultiplier = 1.0;
      const prof = QUALITY_PROFILES[activeQualityKey];
      universe.applyParticleQuality(prof); applyDpr(controller.activeFrame);
      showToast(`QUALITY: ${prof.label.toUpperCase()}`);
    });
  });

  // Searchable Index + Drawer Buttons
  const searchCatalog = [];
  function addNav(parentEl, label, sub, frame, id) {
    searchCatalog.push({ label, sub, frame, id });
    const btn = document.createElement('button'); btn.className = 'nav-btn';
    btn.innerHTML = `${label}<span class="sub">${sub}</span>`;
    btn.addEventListener('click', () => { controller.setFrame(frame, id); renderBadges(); drawer.classList.remove('open'); });
    parentEl.appendChild(btn);
  }

  const navSolar = document.getElementById('nav-solar');
  for (const b of SOLAR_BODIES) addNav(navSolar, b.name.split(' ')[0], b.id === 'sun' ? '0 AU' : b.parent ? `${Math.round(b.orbitKm / 1000)}k km` : `${b.au} AU`, 'solar', b.id);
  addNav(navSolar, "Barnard's 4p", '5.96 ly', 'stellar', 'barnard');
  addNav(navSolar, 'TRAPPIST-1 7p', '40.7 ly', 'stellar', 'trappist1');
  addNav(navSolar, 'Beta Pictoris', '63.4 ly', 'stellar', 'betapic');

  const navStars = document.getElementById('nav-stars');
  for (const s of LANDMARK_STARS) if (!['barnard', 'trappist1', 'betapic'].includes(s.id)) addNav(navStars, s.name.split(' ')[0], s.dist, 'stellar', s.id);
  for (const n of NEBULA_CATALOG) addNav(navStars, n.name.split(' ')[0], n.dist, 'nebula', n.id);

  const navBh = document.getElementById('nav-bh');
  for (const bh of Object.values(BLACK_HOLE_CATALOG)) addNav(navBh, bh.name, bh.mass, 'blackhole', bh.id);

  const navGal = document.getElementById('nav-galaxies');
  addNav(navGal, 'ESA Gaia 3D Constellations', '1,300 ly', 'galactic', 'solar_neighborhood');
  addNav(navGal, 'Milky Way (512px Disk + Dust)', '105,700 ly', 'galactic', 'milkyway');
  for (const h of HERO_GALAXIES) addNav(navGal, h.name, h.sub, 'cosmic', h.id);

  const navCos = document.getElementById('nav-cosmic');
  addNav(navCos, 'Laniakea Watershed (Tully 1:1)', '520 Mly', 'cosmic', 'laniakea');
  addNav(navCos, 'Quipu Superstructure (2025)', '1.3 Gly', 'cosmic', 'quipu');
  addNav(navCos, 'Sloan Great Wall', '1.37 Gly', 'cosmic', 'sloanwall');
  addNav(navCos, 'Hercules–Corona Borealis Wall', '~10 Gly', 'cosmic', 'hcbwall');
  addNav(navCos, 'MoM-z14 (Cosmic Dawn z=14.4)', '33.8 Gly', 'cosmic', 'momz14');
  addNav(navCos, 'Universe-Wide 3D Cosmic Web', '93 Gly Foam', 'cosmic', 'web');
  addNav(navCos, 'Observable Universe (Planck CMB)', '93.0 Gly Ø', 'cosmic', 'cmb');

  // Instant Search Bar
  const searchInp = document.getElementById('searchInput'), searchRes = document.getElementById('searchResults');
  searchInp.addEventListener('input', () => {
    const q = searchInp.value.trim().toLowerCase();
    searchRes.innerHTML = '';
    if (!q) return;
    searchCatalog.filter((it) => `${it.label} ${it.sub} ${it.id}`.toLowerCase().includes(q)).slice(0, 8).forEach((it) => {
      const b = document.createElement('button'); b.className = 'nav-btn';
      b.innerHTML = `${it.label}<span class="sub">${it.sub}</span>`;
      b.addEventListener('click', () => { controller.setFrame(it.frame, it.id); renderBadges(); drawer.classList.remove('open'); searchInp.value = ''; searchRes.innerHTML = ''; });
      searchRes.appendChild(b);
    });
  });

  // Bottom Docks
  document.querySelectorAll('#quickNavRow [data-jump]').forEach((btn) => {
    btn.addEventListener('click', () => { const [fr, id] = btn.dataset.jump.split(':'); controller.setFrame(fr, id); renderBadges(); });
  });
  const specShort = ['Optical', 'NIRCam', 'MIRI', 'X-Ray', 'Radio', 'Dark M.'];
  const specNames = ['Optical HDR', 'JWST NIRCam', 'JWST MIRI', 'Chandra X-Ray', 'Radio / EHT 230 GHz', 'Dark Matter / Lensing'];
  let activeSpec = 0;
  const specCycleBtn = document.getElementById('specCycleBtn');
  function setSpectrum(m) {
    activeSpec = m;
    uSpectralMode.value = m;
    specCycleBtn.textContent = specShort[m];
    document.querySelectorAll('#spectralRow [data-spec]').forEach((b) => b.classList.toggle('active', Number(b.dataset.spec) === m));
    universe.uSkyGalOpacity.value = m === 1 ? 0.82 : (m === 0 ? 0.24 : 0.35);
    universe.uFieldGalOpacity.value = m === 1 ? 0.96 : (m === 0 ? 0.54 : 0.65);
    showToast(`SPECTRUM: ${specNames[m]}`);
  }
  document.querySelectorAll('#spectralRow [data-spec]').forEach((btn) => {
    btn.addEventListener('click', () => setSpectrum(Number(btn.dataset.spec)));
  });
  specCycleBtn.addEventListener('click', () => setSpectrum((activeSpec + 1) % specNames.length));

  const timePresets = [{ label: 'Paused', daysPerSec: 0 }, { label: 'Real-Time', daysPerSec: 1 / 86400 }, { label: '1d/s', daysPerSec: 1 }, { label: '30d/s', daysPerSec: 30 }, { label: '1y/s', daysPerSec: 365.25 }];
  let timeIdx = 2;
  const timeBtn = document.getElementById('timeBtn');
  timeBtn.addEventListener('click', () => {
    timeIdx = (timeIdx + 1) % timePresets.length;
    timeBtn.textContent = `⏱ ${timePresets[timeIdx].label}`;
    showToast(`TIME SCALE: ${timePresets[timeIdx].label.toUpperCase()}`);
  });

  const zoomBhBtn = document.getElementById('zoomBhBtn');
  zoomBhBtn.addEventListener('click', () => {
    const body = universe.frames[controller.activeFrame]?.bodies.get(controller.targetId);
    if (body && body.bhId) { controller.setFrame('blackhole', body.bhId, 1.74, true); renderBadges(); }
  });

  let showMarkers = true;
  function bindToggle(id, getV, setV, onT, offT) {
    const el = document.getElementById(id);
    el.addEventListener('click', () => { const n = !getV(); setV(n); el.classList.toggle('active', n); if (onT) el.textContent = n ? onT : offT; });
  }
  bindToggle('optOrbits', () => universe.orbitLinesGroup.visible, (v) => { universe.orbitLinesGroup.visible = v; }, 'Orbits ON', 'Orbits OFF');
  bindToggle('optMarkers', () => showMarkers, (v) => { showMarkers = v; }, 'Labels ON', 'Labels OFF');
  bindToggle('optConstellations', () => universe.constellationLines.visible, (v) => { universe.constellationLines.visible = v; });
  bindToggle('optRadioBubble', () => universe.radioBubble.visible, (v) => { universe.radioBubble.visible = v; showToast(v ? '100-LY HUMAN RADIO BUBBLE ON' : 'RADIO BUBBLE OFF'); });
  bindToggle('optDustLanes', () => universe.mwDustLanes.visible, (v) => { universe.mwDustLanes.visible = v; }, 'MW Dust ON', 'MW Dust OFF');
  bindToggle('optWatershed', () => universe.userLaniakeaOn, (v) => { universe.userLaniakeaOn = v; universe.laniakeaGroup.visible = v; }, 'Laniakea Flow', 'Laniakea OFF');
  bindToggle('optWebVol', () => universe.userWebVolOn, (v) => { universe.userWebVolOn = v; universe.webVolMesh.visible = v; }, '3D Web Foam', 'Foam OFF');
  bindToggle('optFieldGals', () => universe.fieldGalSprites.visible, (v) => { universe.fieldGalSprites.visible = v; }, '45k Sky Gals', 'Sky Gals OFF');
  bindToggle('optCmbShell', () => universe.userCmbOn, (v) => { universe.userCmbOn = v; universe.cmbShell.visible = v; universe.cmbRing.visible = v; }, '93 Gly CMB', 'CMB OFF');
  bindToggle('optBhCinematic', () => universe.uBhCinematic.value > 0.5, (v) => {
    universe.uBhCinematic.value = v ? 1.0 : 0.0;
    showToast(v ? 'GARGANTUA: INTERSTELLAR IMAX MODE' : 'GARGANTUA: RELATIVISTIC DOPPLER MODE');
  }, 'BH: Interstellar', 'BH: Doppler');

  const optScale = document.getElementById('optScaleMode');
  optScale.addEventListener('click', () => {
    controller.orreryMode = !controller.orreryMode; optScale.classList.toggle('active', controller.orreryMode);
    optScale.textContent = controller.orreryMode ? 'Scale: Orrery' : 'Scale: 1:1';
    if (controller.activeFrame === 'solar') controller.setFrame('solar', controller.orreryMode ? 'sun' : controller.targetId, controller.orreryMode ? 2.4e8 : null, true);
    showToast(controller.orreryMode ? 'SOLAR ORRERY OVERVIEW' : 'TRUE 1:1 ASTRONOMICAL SCALE');
  });

  // 2D Target Reticles
  const markersRoot = document.getElementById('markers'), markerEls = new Map();
  for (const [fKey, fObj] of Object.entries(universe.frames)) {
    for (const body of fObj.bodies.values()) {
      if (fKey === 'blackhole' && body.id !== 'sgra') continue;
      const el = document.createElement('div');
      el.className = `marker ${body.major ? 'major' : ''} ${body.bh ? 'bh' : ''} ${body.neb ? 'neb' : ''} ${body.cmb ? 'cmb' : ''} ${body.gal ? 'gal' : ''}`;
      el.innerHTML = `<div class="marker-dot"></div><div class="marker-label"></div>`;
      el.addEventListener('click', () => { controller.setFrame(fKey, body.id); renderBadges(); });
      markersRoot.appendChild(el);
      markerEls.set(`${fKey}:${body.id}`, { el, label: el.querySelector('.marker-label') });
    }
  }

  const telemetryEl = document.getElementById('telemetry'), quickPortalBtn = document.getElementById('quickPortalBtn');
  const spDist = document.getElementById('spDist'), spVel = document.getElementById('spVel'), spZ = document.getElementById('spZ');
  const tmpVec = new THREE.Vector3();
  let fpsFrames = 0, fpsTime = 0, fps = 60, lowFpsStreak = 0, lastNow = performance.now(), tabHidden = document.hidden;
  document.addEventListener('visibilitychange', () => { tabHidden = document.hidden; if (!tabHidden) lastNow = performance.now(); });
  window.addEventListener('resize', () => { camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); applyDpr(controller.activeFrame); });

  renderer.setAnimationLoop((now) => {
    if (tabHidden || portalOpen) return;
    const dt = Math.min(Math.max((now - lastNow) * 0.001, 0), 0.1);
    lastNow = now; uTime.value += dt;

    if (controller.activeFrame === 'solar') {
      universe.updateSolarPositions(dt, timePresets[timeIdx].daysPerSec, controller.orreryMode);
    } else if (controller.activeFrame === 'stellar') {
      universe.siriusBPivot.rotation.y += dt * 0.45;
      for (const st of universe.frames.stellar.bodies.values()) st.spinMesh.rotation.y += dt * (st.id === 'vega' ? 0.35 : 0.06);
      for (const ep of universe.exoPlanetOrbits) {
        const a = uTime.value * ep.spd + ep.phase;
        ep.mesh.position.set(Math.cos(a) * ep.r, 0, Math.sin(a) * ep.r);
      }
    } else if (controller.activeFrame === 'galactic') {
      universe.galGroup.rotation.y += dt * 0.0045;
    } else if (controller.activeFrame === 'blackhole') {
      if (universe.ojSecondaryGroup.visible) {
        const a = uTime.value * 0.85, py = Math.sin(a * 2.0) * 0.42;
        universe.ojSecondaryGroup.position.set(Math.cos(a) * 0.68, py, Math.sin(a) * 0.68);
        universe.ojSecondaryGroup.children[1].scale.setScalar(1.0 + Math.exp(-(py * py) * 18.0) * 1.85);
      }
    } else if (controller.activeFrame === 'cosmic') {
      for (const g of universe.heroGalMeshes) g.rotation.y += dt * 0.015;
    }

    controller.update(dt);

    fpsFrames++; fpsTime += dt;
    if (fpsTime >= 0.6) {
      fps = Math.round(fpsFrames / fpsTime); fpsFrames = 0; fpsTime = 0;
      if (fps < 22 && thermalDprMultiplier > 0.72) {
        lowFpsStreak++;
        if (lowFpsStreak >= 5) { thermalDprMultiplier = Math.max(0.7, thermalDprMultiplier * 0.82); applyDpr(controller.activeFrame); lowFpsStreak = 0; showToast('THERMAL GUARD: SCALED RESOLUTION'); }
      } else lowFpsStreak = 0;
    }

    const fObj = universe.frames[controller.activeFrame];
    const activeBody = fObj.bodies.get(controller.targetId);
    const distCenter = controller.cameraPos.distanceTo(activeBody.pos);
    quickPortalBtn.style.display = 'none';
    zoomBhBtn.style.display = (activeBody.bhId && controller.activeFrame !== 'blackhole') ? 'inline-block' : 'none';

    // Update Live Scale / Speed(c) / Redshift Pill & Telemetry HUD
    const sc = controller.speedC;
    spVel.textContent = sc < 0.01 ? `${(sc * C_KM_S).toFixed(0)} km/s` : sc < 999 ? `${sc.toFixed(2)}c` : sc < 1e6 ? `${(sc / 1000).toFixed(1)}k c` : `${(sc / 1e6).toFixed(1)}M c`;

    if (controller.activeFrame === 'solar') {
      const rSc = activeBody.radiusKm * (controller.orreryMode ? activeBody.group.scale.x : 1);
      const alt = Math.max(0, distCenter - rSc);
      const distSun = controller.cameraPos.distanceTo(fObj.bodies.get('sun').pos);
      spDist.textContent = fmtSolarDist(alt); spZ.textContent = `z = 0.000`;
      telemetryEl.innerHTML = `Target: <b>${activeBody.name}</b><br>Altitude: <b>${fmtSolarDist(alt)}</b><br>From Sun: <b>${fmtSolarDist(distSun)}</b> <span class="muted">(${fmtLightTime(distSun)} light)</span><br>Speed: <b>${timePresets[timeIdx].label}</b> | <b>${fps} FPS</b>`;
      quickPortalBtn.style.display = (activeBody.id === 'earth' && alt < 60_000) ? 'inline-block' : 'none';
    } else if (controller.activeFrame === 'stellar') {
      spDist.textContent = activeBody.dist; spZ.textContent = 'z = 0.000';
      telemetryEl.innerHTML = `Star: <b>${activeBody.name}</b><br>Class: <b>${activeBody.type}</b> <span class="muted">(${activeBody.tempK} K)</span><br>From Earth: <b>${activeBody.dist}</b> | <b>${fps} FPS</b>`;
    } else if (controller.activeFrame === 'nebula') {
      spDist.textContent = activeBody.dist; spZ.textContent = 'z = 0.000';
      telemetryEl.innerHTML = `Nebula: <b>${activeBody.name}</b><br>Type: <b>${activeBody.sub}</b> <span class="muted">(${activeBody.dist})</span><br>Render: <b>Volumetric 3D TSL Gas + Dust</b> | <b>${fps} FPS</b>`;
    } else if (controller.activeFrame === 'galactic') {
      spDist.textContent = fmtLy(distCenter); spZ.textContent = 'z = 0.000';
      telemetryEl.innerHTML = `Target: <b>${activeBody.name}</b><br>Distance: <b>${fmtLy(distCenter)}</b><br>Milky Way: <b>512px Disk + ${(universe.mwSprites.count / 1000).toFixed(0)}k Stars</b> | <b>${fps} FPS</b>`;
    } else if (controller.activeFrame === 'blackhole') {
      const bh = universe.getActiveBh();
      const rg = distCenter / 0.052;
      const dil = 1.0 / Math.sqrt(Math.max(1.0 - 2.0 / Math.max(rg, 2.04), 0.005));
      spDist.textContent = `${rg.toFixed(1)} r_g`; spZ.textContent = `1h = ${dil.toFixed(2)}h`;
      telemetryEl.innerHTML = `SMBH: <b>${bh.name}</b><br>Mass: <b>${bh.mass}</b> <span class="muted">(${bh.dist})</span><br>Engine: <b>Singularity Volumetric TSL + HDR Bloom</b> | <b>${fps} FPS</b>`;
    } else {
      const camRadMly = Math.hypot(controller.cameraPos.x, controller.cameraPos.y, controller.cameraPos.z);
      spDist.textContent = fmtMly(distCenter); spZ.textContent = approxRedshiftFromMly(Math.min(camRadMly, 46_500));
      telemetryEl.innerHTML = `Target: <b>${activeBody.name}</b><br>Distance: <b>${fmtMly(distCenter)}</b> <span class="muted">(Origin: ${fmtMly(camRadMly)})</span><br>Atlas: <b>${(universe.fieldGalSprites.count / 1000).toFixed(0)}k Field Gals + 93 Gly Web</b> | <b>${fps} FPS</b>`;
    }

    // Update 2D Reticles (Scale-Aware!)
    const w = window.innerWidth, h = window.innerHeight;
    for (const [mKey, entry] of markerEls.entries()) {
      const [fKey, bId] = mKey.split(':');
      if (!showMarkers || fKey !== controller.activeFrame) { entry.el.style.display = 'none'; continue; }
      const b = fObj.bodies.get(bId);
      if (fKey === 'solar' && b.moon && controller.cameraPos.distanceTo(fObj.bodies.get(b.parent).pos) > 18_000_000) { entry.el.style.display = 'none'; continue; }
      const dist = controller.cameraPos.distanceTo(b.pos);
      const hideRadius = fKey === 'solar' ? (b.radiusKm * (controller.orreryMode ? b.group.scale.x : 1)) * 4.5 : (b.radius || 0.1) * 2.2;
      if (dist < hideRadius) { entry.el.style.display = 'none'; continue; }
      // Strict scale-tier reticle decluttering so labels NEVER stack over nearby galaxies!
      if (fKey === 'cosmic') {
        const camR = Math.hypot(controller.cameraPos.x, controller.cameraPos.y, controller.cameraPos.z);
        if (b.gal && b.r < 0.25 && dist > 900) { entry.el.style.display = 'none'; continue; }
        if ((b.id === 'cmb' || b.id === 'web' || b.id === 'momz14' || b.id === 'hcbwall') && camR < 1500 && controller.targetId !== b.id) { entry.el.style.display = 'none'; continue; }
        if ((b.id === 'quipu' || b.id === 'sloanwall') && camR < 180 && controller.targetId !== b.id) { entry.el.style.display = 'none'; continue; }
        if (b.id === 'laniakea' && (camR < 25 || camR > 16000) && controller.targetId !== 'laniakea') { entry.el.style.display = 'none'; continue; }
      }
      tmpVec.copy(b.group.position).applyMatrix4(camera.matrixWorldInverse);
      if (tmpVec.z >= 0) { entry.el.style.display = 'none'; continue; }
      tmpVec.copy(b.group.position).project(camera);
      const x = (tmpVec.x * 0.5 + 0.5) * w, y = (-tmpVec.y * 0.5 + 0.5) * h;
      if (x < -40 || x > w + 40 || y < -40 || y > h + 40) { entry.el.style.display = 'none'; continue; }
      entry.el.style.display = 'flex'; entry.el.style.left = `${x}px`; entry.el.style.top = `${y}px`;
      const dTxt = fKey === 'solar' ? fmtSolarDist(dist) : fKey === 'galactic' ? fmtLy(dist) : fKey === 'cosmic' ? fmtMly(dist) : fKey === 'blackhole' ? `${(dist / 0.052).toFixed(1)} r_g` : (b.dist || '');
      entry.label.textContent = dTxt ? `${b.name} · ${dTxt}` : b.name;
    }

    if (renderPipeline) renderPipeline.render();
    else renderer.render(scene, camera);
  });
}

init().catch((err) => {
  console.error('Cosmi WebGPU v2.0 failed:', err);
  document.getElementById('telemetry').innerHTML = '<b style="color:#f87171">Init Error:</b><br>' + (err?.message || String(err));
});
