// =============================================================================
// main.js — Cosmi WebGPU v4.4.1 (Audited J2000 Orbits, TDE Occlusion & Milky Way ISM) True 1:1 Multi-Scale 64-Bit Floating-Origin Engine
// =============================================================================
import * as THREE from 'three/webgpu';
import { uniform, instancedBufferAttribute, instancedArray, instanceIndex, Fn, If, vec3, mod, float, length, max, min, clamp, fract, sin, cos, pass, mrt, output, velocity } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { traa } from 'three/addons/tsl/display/TRAANode.js';
import {
  KM_PER_AU, C_KM_S, NASA_TEX_BASE, IS_MOBILE, QUALITY_PROFILES,
  SOL_GAL_POS, SOLAR_BODIES, LANDMARK_STARS, NEBULA_CATALOG, BLACK_HOLE_CATALOG,
  HERO_GALAXIES, LANIAKEA_TRUE, SUPERSTRUCTURES_TRUE, GAIA_STARS,
  CONSTELLATION_EDGES, raDecDistToGalOffset, raDecDistToXYZ, solveKeplerPosKm, fmtSolarDist, fmtLightTime,
  fmtLy, fmtMly, approxRedshiftFromMly, Vec3D, makeRng, randGauss, hash2,
} from './catalog.js';
import {
  uTime, uSpectralMode, uStarAutoExp, uMwMacroOpacity, uCamGalPos, uBgMwOpacity,
  createTextures, generatePlanetCanvas,
  createSafeTextureSlot, createSafe3DTextureSlot, createSolidCanvasTex, generateNoiseDeepFallback,
  generateVoronoiWeb3DTexture, generateKerrLensingLUT, createGargantuaTSLMaterial,
  createCosmicWebVolumeTSLMaterial, createFieldGalaxyTSLMaterial,
  createHeroGalaxyDiskTSLMaterial, createLaniakeaRibbonTSLMaterial, createLaniakeaLineTSLMaterial,
  createStarSpriteTSLMaterial, createBatchedGalaxyDiskTSLMaterial,
  createBoilingStarTSLMaterial, createStarCoronaTSLMaterial,
  createEarthTSLMaterial, createAtmosphereShellTSLMaterial,
  createPlanetTSLMaterial, createSaturnRingTSLMaterial,
  createRelativisticJetTSLMaterial, createMilkyWayDiskTSLMaterial, createMilkyWayRiftTSLMaterial,
  generateNebula3DTexture, createVolumetricNebulaTSLMaterial,
  generateLaniakeaGravityField3DTexture, createLaniakeaVolumeTSLMaterial,
  createAllSkyMilkyWayTSLMaterial, createPlanckCmbTSLMaterial, createLocalBubbleTSLMaterial,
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
      sz = spec.r * (0.024 + Math.random() * 0.044);
    } else if (spec.type === 'irregular') {
      const rad = Math.pow(Math.random(), 0.85) * spec.r;
      const th = Math.random() * Math.PI * 2;
      x = Math.cos(th) * rad * 1.35 + (Math.random() - 0.5) * spec.r * 0.35;
      z = Math.sin(th) * rad * 0.78 + (Math.random() - 0.5) * spec.r * 0.35;
      y = (Math.random() - 0.5) * spec.r * 0.32;
      c = roll > 0.88 ? [1.05, 0.28, 0.62] : spec.armCol;
      sz = spec.r * (0.030 + Math.random() * 0.045);
    } else if (spec.type === 'sombrero') {
      if (roll < 0.55) {
        const rad = Math.pow(Math.random(), 2.1) * spec.r * 0.82, th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1);
        x = rad * Math.sin(ph) * Math.cos(th); y = rad * Math.cos(ph) * 0.54; z = rad * Math.sin(ph) * Math.sin(th);
        c = spec.core; sz = spec.r * (0.024 + Math.random() * 0.042);
      } else {
        const rad = spec.r * (0.72 + Math.random() * 0.32), th = Math.random() * Math.PI * 2;
        x = Math.cos(th) * rad; z = Math.sin(th) * rad; y = (Math.random() - 0.5) * spec.r * 0.04;
        c = [1.0, 0.92, 0.78]; sz = spec.r * 0.025;
      }
    } else {
      if (roll < 0.24) {
        const u = Math.pow(Math.random(), 1.8) * spec.r * 0.28, th = Math.random() * Math.PI * 2;
        x = Math.cos(th) * u * (spec.type === 'barred' ? 1.65 : 1.0);
        z = Math.sin(th) * u * (spec.type === 'barred' ? 0.72 : 1.0);
        y = (Math.random() - 0.5) * spec.r * 0.14 * Math.exp(-u / (spec.r * 0.2));
        c = spec.core; sz = spec.r * (0.024 + Math.random() * 0.040);
      } else {
        const arms = spec.arms || 2, armIdx = i % arms;
        const rad = spec.r * (0.12 + Math.pow(Math.random(), 1.15) * 0.88), rNorm = rad / spec.r;
        const twist = Math.log(rad / (spec.r * 0.1) + 0.5) * (arms === 2 ? 3.2 : 2.4);
        const th = (armIdx / arms) * Math.PI * 2 + twist + (Math.random() - 0.5) * (0.36 + rNorm * 0.48);
        x = Math.cos(th) * rad; z = Math.sin(th) * rad;
        y = (Math.random() - 0.5) * spec.r * (0.075 * Math.exp(-rNorm * 1.8) + 0.022);
        c = roll > 0.93 ? [1.05, 0.26, 0.58] : spec.armCol;
        sz = spec.r * (roll > 0.93 ? 0.044 : (0.016 + Math.random() * 0.032));
      }
    }
    pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
    const b = 0.48 + Math.random() * 0.52;
    col[i * 3] = c[0] * b; col[i * 3 + 1] = c[1] * b; col[i * 3 + 2] = c[2] * b;
    size[i] = sz;
  }

  // Photometric Volumetric Spiral / Elliptical Disk Plane (Crisp Hubble / JWST photographic depth!)
  const diskPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(spec.r * 2.45, spec.r * 2.45),
    createHeroGalaxyDiskTSLMaterial(spec)
  );
  diskPlane.rotation.x = -Math.PI * 0.5;
  group.add(diskPlane);
  // Subtle 3D oblate central galactic bulge so spiral & elliptical galaxies look genuinely 3D edge-on!
  const bulgeSphere = new THREE.Mesh(
    new THREE.SphereGeometry(spec.r * (spec.type === 'elliptical' ? 0.42 : 0.20), 24, 18),
    new THREE.MeshBasicNodeMaterial({
      color: new THREE.Color(spec.core[0], spec.core[1], spec.core[2]),
      transparent: true, opacity: spec.type === 'elliptical' ? 0.34 : 0.26,
      blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  bulgeSphere.scale.set(1.0, spec.type === 'elliptical' ? 0.72 : 0.46, 1.0);
  group.add(bulgeSphere);

  if (spec.type === 'elliptical' || spec.type === 'radio' || spec.type === 'lens' || spec.type === 'sombrero') {
    const crossDisk = new THREE.Mesh(
      new THREE.PlaneGeometry(spec.r * 2.2, spec.r * (spec.type === 'sombrero' ? 1.15 : 1.75)),
      createHeroGalaxyDiskTSLMaterial(spec)
    );
    group.add(crossDisk);
  }

  const stars = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(pos, 3),
    new THREE.InstancedBufferAttribute(col, 3),
    new THREE.InstancedBufferAttribute(size, 1),
    { brightness: 0.95, opacity: 0.52 }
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

  // Soft Flared Relativistic AGN / Blazar Synchrotron Plumes (M87, Cen A, TON 618, J0529, OJ 287)
  if (spec.jet) {
    const jLen = spec.r * 2.9;
    const jGeo = new THREE.CylinderGeometry(spec.r * 0.24, spec.r * 0.012, jLen, 20, 1, true);
    const jMat = createRelativisticJetTSLMaterial(uniform(new THREE.Color(0x7cc4ff)), uniform(0.86));
    const j1 = new THREE.Mesh(jGeo, jMat); j1.position.y = jLen * 0.5;
    const j2 = new THREE.Mesh(jGeo, jMat); j2.rotation.z = Math.PI; j2.position.y = -jLen * 0.5;
    // Compact incandescent AGN / blazar core pin-point
    const agnCore = new THREE.Mesh(
      new THREE.SphereGeometry(spec.r * 0.055, 16, 12),
      new THREE.MeshBasicNodeMaterial({ color: 0xfff8e7, transparent: true, opacity: 0.92, blending: THREE.AdditiveBlending, depthWrite: false })
    );
    group.add(j1, j2, agnCore);
  }

  group.rotation.set(spec.tilt[0], spec.tilt[1], spec.tilt[2]);
  return group;
}

function buildVolumetricNebula(spec) {
  const group = new THREE.Group();
  const uCamLocal = uniform(new THREE.Vector3(0, 0, 2.2));
  const uOpacity = uniform(0.0);
  const nebTex = generateNebula3DTexture(spec.id, IS_MOBILE ? 36 : 42);

  const volMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 36, 26),
    createVolumetricNebulaTSLMaterial(spec.id, uCamLocal, uOpacity, nebTex)
  );
  volMesh.scale.setScalar(spec.radius);
  volMesh.frustumCulled = false;
  volMesh.renderOrder = 3;
  group.add(volMesh);

  // Embedded illuminating O/B stars, Trapezium cluster, White Dwarf, or Crab Pulsar inside the 3D volume!
  const starPts = [];
  if (spec.id === 'orion') {
    // 4 blazing blue-white Trapezium O-stars + young Orion Nebula cluster stars
    starPts.push([0.0, 0.04, 0.14, 0xe0f2fe, 0.045], [-0.08, 0.09, 0.10, 0xbae6fd, 0.036], [0.09, -0.02, 0.16, 0x93c5fd, 0.034], [0.03, 0.11, 0.06, 0xf0f9ff, 0.030]);
    for (let i = 0; i < 24; i++) {
      const a = hash2(i, 1, 77) * Math.PI * 2, ph = Math.acos(2 * hash2(i, 2, 77) - 1), r = 0.12 + hash2(i, 3, 77) * 0.45;
      starPts.push([r * Math.sin(ph) * Math.cos(a), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(a), 0xdbeafe, 0.018]);
    }
  } else if (spec.id === 'pillars') {
    // Illuminating O-stars above the pillars + tiny crimson JWST protostars peeking from pillar tips!
    starPts.push([0.42, 0.78, 0.24, 0xe0f2fe, 0.042], [0.22, 0.84, -0.10, 0xbae6fd, 0.034], [-0.14, 0.76, 0.12, 0xff77aa, 0.024], [0.20, 0.48, -0.10, 0xff8866, 0.022], [0.50, 0.18, 0.12, 0xff9966, 0.020]);
  } else if (spec.id === 'ring') {
    // Hot central White Dwarf ionizing the M57 barrel cavity!
    starPts.push([0, 0, 0, 0xf0f9ff, 0.045]);
  } else {
    // Spinning Crab Pulsar core!
    starPts.push([0, 0, 0, 0x93c5fd, 0.052]);
  }
  const nS = starPts.length;
  const sPos = new Float32Array(nS * 3), sCol = new Float32Array(nS * 3), sSz = new Float32Array(nS);
  const tc = new THREE.Color();
  for (let i = 0; i < nS; i++) {
    sPos[i * 3] = starPts[i][0] * spec.radius; sPos[i * 3 + 1] = starPts[i][1] * spec.radius; sPos[i * 3 + 2] = starPts[i][2] * spec.radius;
    tc.setHex(starPts[i][3]); sCol[i * 3] = tc.r; sCol[i * 3 + 1] = tc.g; sCol[i * 3 + 2] = tc.b;
    sSz[i] = starPts[i][4] * spec.radius * 3.8;
  }
  const embStars = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(sPos, 3), new THREE.InstancedBufferAttribute(sCol, 3), new THREE.InstancedBufferAttribute(sSz, 1),
    { brightness: 1.85, uOpacity, diffraction: true }
  ));
  embStars.count = nS; embStars.frustumCulled = false; embStars.renderOrder = 4;
  group.add(embStars);

  return { group, volMesh, uCamLocal, uOpacity };
}

// =============================================================================
// 2. FULL TRUE 1:1 UNIVERSE BUILDER (6 SEAMLESS FRAMES -> FULL 93 GLY HORIZON!)
// =============================================================================
// Builds true 3D crossed volumetric light-ribbon geometry from curves (ZERO ugly 1px WebGL LineSegments!)
function buildCrossedRibbonGeometry(entries, segs = 22) {
  const positions = [], colors = [], uvs = [], indices = [];
  let vOff = 0;
  const tang = new THREE.Vector3(), n1 = new THREE.Vector3(), n2 = new THREE.Vector3();
  const upA = new THREE.Vector3(0, 1, 0), upB = new THREE.Vector3(1, 0, 0);

  for (let e = 0; e < entries.length; e++) {
    const { curve, width, colFn } = entries[e];
    const pts = curve.getPoints(segs);
    for (let plane = 0; plane < 2; plane++) {
      for (let k = 0; k <= segs; k++) {
        const t = k / segs;
        const p = pts[k];
        if (k === 0) tang.subVectors(pts[1], pts[0]);
        else if (k === segs) tang.subVectors(pts[segs], pts[segs - 1]);
        else tang.subVectors(pts[k + 1], pts[k - 1]);
        tang.normalize();

        const ref = Math.abs(tang.y) > 0.9 ? upB : upA;
        n1.crossVectors(tang, ref).normalize();
        n2.crossVectors(tang, n1).normalize();
        const side = plane === 0 ? n1 : n2;

        // Taper width softly at both tips and swell slightly toward attractor core
        const w = width * (0.45 + 0.55 * Math.sin(t * Math.PI)) * (0.75 + 0.45 * t);
        const c = colFn(t);

        positions.push(
          p.x - side.x * w, p.y - side.y * w, p.z - side.z * w,
          p.x + side.x * w, p.y + side.y * w, p.z + side.z * w
        );
        colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
        uvs.push(t, 0, t, 1);

        if (k < segs) {
          const a = vOff + k * 2, b = a + 1, cIdx = a + 2, d = a + 3;
          indices.push(a, b, cIdx, b, d, cIdx);
        }
      }
      vOff += (segs + 1) * 2;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

function createUniverse(scene) {
  const texLoader = new THREE.TextureLoader();
  texLoader.setCrossOrigin('anonymous');
  const textures = createTextures();

  // Note: 'cosmic' spans ONE CONTINUOUS TRUE 1:1 VOLUME from 0.02 Mly to 220,000 Mly (220 Gly)!
  const frames = {
    solar:     { root: new THREE.Group(), bodies: new Map(), near: 1.0,   far: 1.8e10 },
    stellar:   { root: new THREE.Group(), bodies: new Map(), near: 0.05,  far: 2500 },
    nebula:    { root: new THREE.Group(), bodies: new Map(), near: 0.05,  far: 1800 },
    galactic:  { root: new THREE.Group(), bodies: new Map(), near: 0.002, far: 5.5e5 },
    blackhole: { root: new THREE.Group(), bodies: new Map(), near: 0.004, far: 180 },
    cosmic:    { root: new THREE.Group(), bodies: new Map(), near: 0.005, far: 2.2e5 },
  };
  for (const f of Object.values(frames)) { f.root.visible = false; scene.add(f.root); }

  // ---------------------------------------------------------------------------
  // SHARED PHOTOGRAPHIC DEEP-SKY DOME (Pixel-Free All-Sky Milky Way + 8,500 Pinpoint Stars + Crisp JWST Sky Galaxies!)
  // ---------------------------------------------------------------------------
  const bgGroup = new THREE.Group();
  scene.add(bgGroup);

  // Seamless pixel-free analytical Milky Way band & Great Rift (ZERO 113-ly texels or stripes near nebulae!)
  const allSkyMwMesh = new THREE.Mesh(new THREE.SphereGeometry(994, 48, 32), createAllSkyMilkyWayTSLMaterial());
  allSkyMwMesh.frustumCulled = false;
  allSkyMwMesh.renderOrder = -25;
  bgGroup.add(allSkyMwMesh);

  // 8,500 Realistic Astronomical Pinpoint Stars (55% Milky Way plane concentration + authentic Planck O/B/A/F/G/K/M tints!)
  const rngSky = makeRng(20264301);
  const bgStarCount = IS_MOBILE ? 5500 : 8500;
  const bgPos = new Float32Array(bgStarCount * 3), bgCol = new Float32Array(bgStarCount * 3), bgSize = new Float32Array(bgStarCount);
  const specColors = [
    [0.64, 0.78, 1.00], // O/B blue-white
    [0.82, 0.90, 1.00], // A sapphire-white
    [0.97, 0.98, 1.00], // F crisp white
    [1.00, 0.95, 0.84], // G solar ivory
    [1.00, 0.82, 0.62], // K warm amber
    [1.00, 0.66, 0.48], // M orange-red
  ];
  for (let i = 0; i < bgStarCount; i++) {
    const inPlane = rngSky() < 0.56;
    const lon = rngSky() * Math.PI * 2;
    const lat = inPlane ? (randGauss(rngSky) * 0.16) : Math.asin(2 * rngSky() - 1);
    const cl = Math.cos(lat);
    bgPos[i * 3]     = 998 * cl * Math.cos(lon);
    bgPos[i * 3 + 1] = 998 * Math.sin(lat);
    bgPos[i * 3 + 2] = 998 * cl * Math.sin(lon);

    // True astronomical power-law magnitude distribution (many crisp dim stars, rare bright stars!)
    const magRoll = rngSky();
    const isBright = magRoll > 0.965;
    const lum = isBright ? (0.76 + rngSky() * 0.28) : (0.14 + Math.pow(rngSky(), 3.2) * 0.58);
    const cRoll = rngSky();
    const sc = cRoll < 0.10 ? specColors[0] : cRoll < 0.28 ? specColors[1] : cRoll < 0.54 ? specColors[2]
      : cRoll < 0.76 ? specColors[3] : cRoll < 0.91 ? specColors[4] : specColors[5];
    bgCol[i * 3] = sc[0] * lum; bgCol[i * 3 + 1] = sc[1] * lum; bgCol[i * 3 + 2] = sc[2] * lum;
    bgSize[i] = isBright ? (1.15 + rngSky() * 1.10) : (0.34 + Math.pow(rngSky(), 4.2) * 0.72);
  }
  const bgMat = createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(bgPos, 3), new THREE.InstancedBufferAttribute(bgCol, 3), new THREE.InstancedBufferAttribute(bgSize, 1),
    { brightness: 1.05, opacity: 0.92, pinpoint: true, autoExpose: true }
  );
  bgMat.depthTest = true; bgMat.depthWrite = false;
  const bgStars = new THREE.Sprite(bgMat); bgStars.count = bgStarCount; bgStars.frustumCulled = false;
  bgGroup.add(bgStars);

  // Delicate, razor-crisp JWST Deep-Field Background Galaxies (subtle in Optical, rich in NIRCam!)
  const skyGalCount = IS_MOBILE ? 600 : 1100;
  const sgPos = new Float32Array(skyGalCount * 3), sgCol = new Float32Array(skyGalCount * 3), sgData = new Float32Array(skyGalCount * 4);
  for (let i = 0; i < skyGalCount; i++) {
    const th = rngSky() * Math.PI * 2, ph = Math.acos(2 * rngSky() - 1), r = 986;
    sgPos[i * 3] = r * Math.sin(ph) * Math.cos(th); sgPos[i * 3 + 1] = r * Math.cos(ph); sgPos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
    const zS = Math.pow(rngSky(), 1.5);
    sgCol[i * 3] = 0.78 + zS * 0.22; sgCol[i * 3 + 1] = 0.84 - zS * 0.34; sgCol[i * 3 + 2] = 1.0 - zS * 0.52;
    sgData[i * 4] = 1.0 + Math.pow(rngSky(), 3.2) * 2.8;
    sgData[i * 4 + 1] = zS; sgData[i * 4 + 2] = rngSky(); sgData[i * 4 + 3] = Math.floor(rngSky() * 4);
  }
  const uSkyGalOpacity = uniform(0.28);
  const skyGalMat = createFieldGalaxyTSLMaterial(
    textures.galaxyAtlas, new THREE.InstancedBufferAttribute(sgPos, 3),
    new THREE.InstancedBufferAttribute(sgCol, 3), new THREE.InstancedBufferAttribute(sgData, 4), uSkyGalOpacity,
    null, 0.0022, true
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
  const uMoonPos = uniform(new THREE.Vector3(0, 0, 0));
  const uMoonRad = uniform(1_737.4);
  const uJupMoons = [
    { id: 'io',       uPos: uniform(new THREE.Vector3(0, 0, 0)), uRad: uniform(1_821.6), baseR: 1_821.6 },
    { id: 'europa',   uPos: uniform(new THREE.Vector3(0, 0, 0)), uRad: uniform(1_560.8), baseR: 1_560.8 },
    { id: 'ganymede', uPos: uniform(new THREE.Vector3(0, 0, 0)), uRad: uniform(2_634.1), baseR: 2_634.1 },
  ];
  let daysSinceJ2000 = (Date.now() - Date.UTC(2000, 0, 1, 12, 0, 0)) / 86_400_000;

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
      mesh = new THREE.Mesh(new THREE.SphereGeometry(spec.radiusKm, 96, 64), createEarthTSLMaterial(earthDayTex, earthNightTex, earthCloudsTex, earthSpecTex, uSunPos, uMoonPos, uMoonRad));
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
        craterRelief: spec.id === 'mercury' || spec.id === 'mars' || spec.id === 'ganymede' || spec.id === 'pluto' || spec.id === '2026ed138',
        hazeColor: spec.id === 'mars' ? 0xe07b54 : spec.id === 'venus' ? 0xf5d69b : spec.id === 'titan' ? 0xf2a944 : spec.id === 'neptune' ? 0x7dd3fc : spec.id === 'pluto' ? 0x93c5fd : null,
        auroraColor: spec.id === 'jupiter' ? 0x38e8ff : spec.id === 'saturn' ? 0x67e8f9 : null,
        eclipseMoons: spec.id === 'jupiter' ? uJupMoons : null,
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
      const pts = [];
      for (let s = 0; s <= 180; s++) {
        const dSample = (s / 180) * spec.periodDays;
        const p3 = solveKeplerPosKm(spec, dSample, false);
        pts.push(new THREE.Vector3(p3[0], p3[1], p3[2]));
      }
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: spec.color, transparent: true, opacity: spec.au > 35 ? 0.30 : 0.24, depthWrite: false }));
      line.userData.baseAu = spec.au; line.userData.spec = spec; orbitLinesGroup.add(line);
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

  // Kuiper Belt (4,500 Icy Trans-Neptunian Objects from 30 to 55 AU framing Pluto & Rubin's 2026 ED138!)
  const rngSol = makeRng(20264401);
  const kbCount = IS_MOBILE ? 2400 : 4500;
  const kbPos = new Float32Array(kbCount * 3), kbCol = new Float32Array(kbCount * 3), kbSz = new Float32Array(kbCount);
  for (let i = 0; i < kbCount; i++) {
    const a = rngSol() * Math.PI * 2;
    const r = (30.5 + Math.pow(rngSol(), 0.75) * 24.5) * KM_PER_AU;
    const inclSpread = randGauss(rngSol) * (0.14 * r);
    kbPos[i * 3] = Math.cos(a) * r; kbPos[i * 3 + 1] = inclSpread; kbPos[i * 3 + 2] = Math.sin(a) * r;
    const warm = rngSol() < 0.45;
    const lum = 0.36 + rngSol() * 0.38;
    kbCol[i * 3] = lum * (warm ? 0.96 : 0.72); kbCol[i * 3 + 1] = lum * (warm ? 0.72 : 0.86); kbCol[i * 3 + 2] = lum * (warm ? 0.60 : 1.0);
    kbSz[i] = 1.6e7 + rngSol() * 3.2e7;
  }
  const kuiperBelt = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(kbPos, 3), new THREE.InstancedBufferAttribute(kbCol, 3), new THREE.InstancedBufferAttribute(kbSz, 1),
    { brightness: 0.85, opacity: 0.46, pinpoint: true }
  ));
  kuiperBelt.count = kbCount; kuiperBelt.frustumCulled = false; solarRoot.add(kuiperBelt);

  // Outer Oort Cloud Spherical Icy Halo (Fades smoothly in past 30 AU to bridge Solar System -> Milky Way!)
  const oortCount = IS_MOBILE ? 1400 : 2400;
  const ooPos = new Float32Array(oortCount * 3), ooCol = new Float32Array(oortCount * 3), ooSz = new Float32Array(oortCount);
  for (let i = 0; i < oortCount; i++) {
    const th = rngSol() * Math.PI * 2, ph = Math.acos(2 * rngSol() - 1);
    const r = (90 + Math.pow(rngSol(), 1.3) * 1600) * KM_PER_AU;
    ooPos[i * 3] = r * Math.sin(ph) * Math.cos(th); ooPos[i * 3 + 1] = r * Math.cos(ph); ooPos[i * 3 + 2] = r * Math.sin(ph) * Math.sin(th);
    const lum = 0.32 + rngSol() * 0.42;
    ooCol[i * 3] = lum * 0.72; ooCol[i * 3 + 1] = lum * 0.86; ooCol[i * 3 + 2] = lum;
    ooSz[i] = r * (0.008 + rngSol() * 0.014);
  }
  const uOortOpacity = uniform(0.0);
  const oortCloud = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(ooPos, 3), new THREE.InstancedBufferAttribute(ooCol, 3), new THREE.InstancedBufferAttribute(ooSz, 1),
    { brightness: 0.78, uOpacity: uOortOpacity, pinpoint: true }
  ));
  oortCloud.count = oortCount; oortCloud.frustumCulled = false; solarRoot.add(oortCloud);

  // ---------------------------------------------------------------------------
  // UNIFIED REAL 3D MILKY WAY STARS & VOLUMETRIC NEBULAE (Placed at True J2000 Galactic 3D Coords!)
  //   Zero 1D ruler line! Every star & nebula sits in its real 3D home inside the Milky Way!
  // ---------------------------------------------------------------------------
  const galRoot = frames.galactic.root;
  const STAR_GAL_SCALE = 0.015; // 1 unit = 1 ly -> Betelgeuse ~0.28 ly, Proxima ~0.05 ly (zero neighbor overlap!)
  const exoPlanetOrbits = [];
  const landmarkStarRigList = [];
  const volumetricNebulaList = [];
  const siriusBPivot = new THREE.Group();

  for (const st of LANDMARK_STARS) {
    const g = new THREE.Group();
    const rig = new THREE.Group();
    rig.scale.setScalar(STAR_GAL_SCALE);
    const starMesh = new THREE.Mesh(new THREE.SphereGeometry(st.radius, 64, 48), createBoilingStarTSLMaterial(st.coreHex, st.coolHex, st.granScale, st.oblate < 0.95));
    if (st.oblate < 1.0) starMesh.scale.set(1.0, st.oblate, 1.0);
    const corona = new THREE.Mesh(new THREE.SphereGeometry(st.radius * 2.15, 48, 36), createStarCoronaTSLMaterial(st.coronaHex, st.coreHex));
    if (st.oblate < 1.0) corona.scale.set(1.0, st.oblate, 1.0);
    rig.add(starMesh, corona);

    if (st.binary) {
      const wd = new THREE.Mesh(new THREE.SphereGeometry(0.65, 24, 18), new THREE.MeshBasicNodeMaterial({ color: 0xe0f2fe }));
      wd.position.set(14.5, 1.2, 0); siriusBPivot.add(wd); rig.add(siriusBPivot);
    }
    if (st.hz) {
      const hz = new THREE.Mesh(new THREE.RingGeometry(st.hz[0], st.hz[1], 64), new THREE.MeshBasicNodeMaterial({ color: 0x10b981, transparent: true, opacity: 0.16, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
      hz.rotation.x = Math.PI * 0.5; rig.add(hz);
    }
    if (st.debrisDisk) {
      const dd = new THREE.Mesh(new THREE.RingGeometry(st.radius * 1.9, st.radius * 3.8, 64), new THREE.MeshBasicNodeMaterial({ color: 0x93c5fd, transparent: true, opacity: 0.20, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
      dd.rotation.x = Math.PI * 0.44; rig.add(dd);
    }
    if (st.planets) {
      st.planets.forEach((pl, idx) => {
        const oPts = []; for (let k = 0; k <= 72; k++) { const a = (k / 72) * Math.PI * 2; oPts.push(new THREE.Vector3(Math.cos(a) * pl.r, 0, Math.sin(a) * pl.r)); }
        rig.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(oPts), new THREE.LineBasicMaterial({ color: pl.col, transparent: true, opacity: 0.28, depthWrite: false })));
        const pM = new THREE.Mesh(new THREE.SphereGeometry(pl.sz, 24, 18), new THREE.MeshBasicNodeMaterial({ color: pl.col }));
        rig.add(pM);
        exoPlanetOrbits.push({ mesh: pM, r: pl.r, spd: pl.spd, phase: idx * 1.7 });
      });
    }
    g.add(rig);
    galRoot.add(g);

    const off = raDecDistToGalOffset(st.ra, st.dec, st.distLy);
    const mwPos = new Vec3D(SOL_GAL_POS[0] + off[0], SOL_GAL_POS[1] + off[1], SOL_GAL_POS[2] + off[2]);
    const galRadius = st.radius * STAR_GAL_SCALE;
    const entry = { ...st, radius: galRadius, pos: mwPos, group: g, spinMesh: starMesh, isStar: true, major: true };
    frames.galactic.bodies.set(st.id, entry);
    landmarkStarRigList.push(entry);
  }

  for (const neb of NEBULA_CATALOG) {
    const built = buildVolumetricNebula(neb);
    galRoot.add(built.group);
    const off = raDecDistToGalOffset(neb.ra, neb.dec, neb.distLy);
    const mwPos = new Vec3D(SOL_GAL_POS[0] + off[0], SOL_GAL_POS[1] + off[1], SOL_GAL_POS[2] + off[2]);
    const entry = { ...neb, pos: mwPos, group: built.group, volMesh: built.volMesh, uCamLocal: built.uCamLocal, uOpacity: built.uOpacity, neb: true };
    frames.galactic.bodies.set(neb.id, entry);
    volumetricNebulaList.push(entry);
  }

  // ---------------------------------------------------------------------------
  // FRAME 3: HYPER-REALISTIC MILKY WAY (512px Robert Hurt Disk + 150k Stars + Dust + 100-ly Radio Bubble!)
  //          1 unit = 1 light-year; Sgr A* at (0,0,0), Sol at (26670, 65, 3200)
  // ---------------------------------------------------------------------------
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
    if (isNeb) { mwCol[i * 3] = 1.02; mwCol[i * 3 + 1] = 0.26 + Math.random() * 0.18; mwCol[i * 3 + 2] = 0.54; mwSize[i] = 480 + Math.random() * 880; }
    else if (isBulge) { const b = 0.48 + Math.random() * 0.42; mwCol[i * 3] = b * 1.04; mwCol[i * 3 + 1] = b * 0.82; mwCol[i * 3 + 2] = b * 0.56; mwSize[i] = 160 + Math.random() * 320; }
    else { const yO = Math.random() > 0.32, b = 0.34 + Math.random() * 0.58; mwCol[i * 3] = b * (yO ? 0.68 : 1.0); mwCol[i * 3 + 1] = b * (yO ? 0.86 : 0.88); mwCol[i * 3 + 2] = b * (yO ? 1.04 : 0.70); mwSize[i] = 95 + Math.pow(Math.random(), 2.6) * 400; }
  }
  // Distance-attenuated Milky Way star opacity so zooming out preserves crisp 1024px dust lanes & spiral structure!
  const uMwStarOpacity = uniform(0.52);
  const mwSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    new THREE.InstancedBufferAttribute(mwPos, 3), new THREE.InstancedBufferAttribute(mwCol, 3), new THREE.InstancedBufferAttribute(mwSize, 1),
    { brightness: 0.92, uOpacity: uMwStarOpacity, nearFadeDist: 6500 }
  ));
  // 3D oblate peanut-shaped central bulge so edge-on Milky Way views look genuinely volumetric!
  const mwBulge3D = new THREE.Mesh(
    new THREE.SphereGeometry(mwR * 0.16, 32, 24),
    new THREE.MeshBasicNodeMaterial({ color: 0xffdeb0, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false })
  );
  mwBulge3D.scale.set(1.35, 0.38, 0.85); mwBulge3D.rotation.y = -BAR_ANG;
  galGroup.add(mwBulge3D);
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
    { isDust: true, opacity: 0.38, nearFadeDist: 9500 }
  ));
  mwDustLanes.count = dustCount; mwDustLanes.frustumCulled = false; mwDustLanes.renderOrder = 2; galGroup.add(mwDustLanes);

  // 3C-2. ESA Gaia 3D Milky Way Equatorial Great Rift Dark-Absorption Band (Bisects Bulge Edge-On!)
  const mwGreatRift = new THREE.Group();
  const riftMat = createMilkyWayRiftTSLMaterial();
  const riftRadii = [0.28, 0.50, 0.72];
  for (let rl = 0; rl < riftRadii.length; rl++) {
    const rNorm = riftRadii[rl];
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(rNorm, rNorm, 0.44, 64, 6, true), riftMat);
    cyl.scale.set(mwR, mwR * 0.16, mwR);
    cyl.renderOrder = 2;
    mwGreatRift.add(cyl);
  }
  const midRiftGeo = new THREE.PlaneGeometry(2.0, 2.0, 24, 24);
  midRiftGeo.rotateX(-Math.PI * 0.5);
  const midRiftPlane = new THREE.Mesh(midRiftGeo, riftMat);
  midRiftPlane.scale.set(mwR * 0.96, mwR * 0.085, mwR * 0.96);
  midRiftPlane.renderOrder = 2;
  mwGreatRift.add(midRiftPlane);
  galGroup.add(mwGreatRift);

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
  const solarGalPos = new Vec3D(...SOL_GAL_POS);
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
    { brightness: 1.72, opacity: 1.0, diffraction: true }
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

  // 3F. Milky Way Interstellar Medium: 1,000-ly Local Bubble + 9,000-ly Radcliffe Wave + Galactic Halo Tidal Streams!
  const uLocalBubbleOp = uniform(0.62);
  const localBubbleMesh = new THREE.Mesh(
    new THREE.SphereGeometry(520, 32, 24),
    createLocalBubbleTSLMaterial(uLocalBubbleOp)
  );
  localBubbleMesh.scale.set(1.08, 0.84, 1.15);
  localBubbleMesh.frustumCulled = false;
  gaiaGroup.add(localBubbleMesh);

  // 9,000-ly Undulating Radcliffe Wave Star-Forming Dust & Gas Filament passing Sol & Orion!
  const ismGroup = new THREE.Group();
  const radPts = [];
  for (let k = 0; k <= 24; k++) {
    const f = (k / 24) * 2 - 1; // -1 .. +1 -> 9,000 ly total length
    radPts.push(new THREE.Vector3(
      SOL_GAL_POS[0] - 580 + Math.sin(f * Math.PI * 1.1) * 420,
      SOL_GAL_POS[1] + Math.sin(f * Math.PI * 2.2) * 520,
      SOL_GAL_POS[2] + f * 4500
    ));
  }
  const radCurve = new THREE.CatmullRomCurve3(radPts);
  const cRadA = new THREE.Color(0x38bdf8), cRadB = new THREE.Color(0xf472b6);
  const radcliffeMesh = new THREE.Mesh(
    buildCrossedRibbonGeometry([{ curve: radCurve, width: 320, colFn: (t) => cRadA.clone().lerp(cRadB, Math.sin(t * Math.PI)) }], 36),
    createLaniakeaRibbonTSLMaterial(0.28, 0.04)
  );
  radcliffeMesh.frustumCulled = false;
  ismGroup.add(radcliffeMesh);
  galRoot.add(ismGroup);

  // Sagittarius & Magellanic Polar Tidal Stellar Streams arching 45k–78k ly around the Milky Way Halo!
  const haloStreamEntries = [];
  const sgrPts = [];
  for (let k = 0; k <= 40; k++) {
    const a = (k / 40) * Math.PI * 2.35;
    const r = 46_000 + Math.sin(a * 1.5) * 14_000 + k * 420;
    sgrPts.push(new THREE.Vector3(Math.cos(a) * r * 0.42, Math.sin(a) * r * 0.92, Math.cos(a + 0.6) * r * 0.82));
  }
  const magPts = [];
  for (let k = 0; k <= 28; k++) {
    const t = k / 28, a = -1.2 + t * 2.6;
    const r = 68_000 + t * 22_000;
    magPts.push(new THREE.Vector3(Math.cos(a) * r * 0.72, -Math.sin(a * 0.9 + 0.4) * r * 0.65 - 12_000, Math.sin(a) * r * 0.68));
  }
  const cSgr = new THREE.Color(0xfbbf24), cMag = new THREE.Color(0x7dd3fc), cFade = new THREE.Color(0x3b82f6);
  haloStreamEntries.push(
    { curve: new THREE.CatmullRomCurve3(sgrPts), width: 2200, colFn: (t) => cFade.clone().lerp(cSgr, Math.sin(t * Math.PI)) },
    { curve: new THREE.CatmullRomCurve3(magPts), width: 2600, colFn: (t) => cFade.clone().lerp(cMag, Math.sin(t * Math.PI)) }
  );
  const haloStreamsMesh = new THREE.Mesh(
    buildCrossedRibbonGeometry(haloStreamEntries, 44),
    createLaniakeaRibbonTSLMaterial(0.22, 0.03)
  );
  haloStreamsMesh.frustumCulled = false;
  galGroup.add(haloStreamsMesh);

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
  const uBhDormant = uniform(0.0);
  const uBhFeedFlare = uniform(0.0);
  const uBhFeedTint = uniform(new THREE.Color(0xff9b42));
  const uBhCinematic = uniform(1.0); // 1.0 = Full Relativistic Doppler Beaming, 0.0 = Interstellar Balanced Beaming
  const initIter = IS_MOBILE ? 64 : 80;
  const uBhIterations = uniform(initIter);
  const uBhStepSize = uniform(IS_MOBILE ? 0.0094 : 0.0082);
  const noiseDeepSlot = createSafeTextureSlot(texLoader, ['./noise_deep.png'], generateNoiseDeepFallback(), false, true);
  const kerrLutTex = generateKerrLensingLUT();

  const bhMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 32, 24),
    createGargantuaTSLMaterial(
      uBhCamLocal, uBhSpin, uBhTint, uBhBright, uBhRegime, uBhHasJet, uBhCinematic,
      noiseDeepSlot, uBhIterations, uBhStepSize, kerrLutTex, uBhDormant,
      uBhFeedFlare, uBhFeedTint
    )
  );
  bhMesh.rotation.set(0.10, 0.0, 0.08);
  bhMesh.renderOrder = 5;
  bhGroup.add(bhMesh);

  // Soft Flared Relativistic Polar Jets for Jetted SMBHs (M87*, Cen A*, TON 618, OJ 287, etc.)
  const uBhJetCol = uniform(new THREE.Color(0x60a5fa));
  const uBhJetScale = uniform(0.0);
  const jetGeo = new THREE.CylinderGeometry(0.24, 0.018, 2.6, 24, 1, true);
  const jetMat = createRelativisticJetTSLMaterial(uBhJetCol, uBhJetScale);
  const bhJetTop = new THREE.Mesh(jetGeo, jetMat); bhJetTop.position.y = 1.44;
  const bhJetBot = new THREE.Mesh(jetGeo, jetMat); bhJetBot.rotation.z = Math.PI; bhJetBot.position.y = -1.44;
  const bhJetGroup = new THREE.Group(); bhJetGroup.rotation.copy(bhMesh.rotation); bhJetGroup.add(bhJetTop, bhJetBot);
  bhGroup.add(bhJetGroup);

  // OJ 287 Secondary Orbiting Black Hole + Disk-Impact Flare!
  // Uses depthWrite: false + dynamic front/back renderOrder so BH BackSide shadow cleanly eclipses it when behind!
  const ojSecondaryGroup = new THREE.Group();
  const ojCoreMesh = new THREE.Mesh(new THREE.SphereGeometry(0.055, 24, 18), new THREE.MeshBasicNodeMaterial({ color: 0x000000, transparent: true, opacity: 1.0, depthWrite: false }));
  const ojFlareMesh = new THREE.Mesh(new THREE.SphereGeometry(0.12, 24, 18), new THREE.MeshBasicNodeMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.65, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.BackSide }));
  ojSecondaryGroup.add(ojCoreMesh, ojFlareMesh);
  ojSecondaryGroup.visible = false;
  bhJetGroup.add(ojSecondaryGroup);

  // ESA Gaia DR4 Dormant Black Hole Orbiting Companion Star (White Dwarf, Sun-Like G-Star, Metal-Poor Giant!)
  const bhCompanionGroup = new THREE.Group();
  const bhCompCoreMat = new THREE.MeshBasicNodeMaterial({ color: 0xfff3c4, transparent: true, opacity: 1.0, depthWrite: false });
  const bhCompHaloMat = new THREE.MeshBasicNodeMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.58, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.BackSide });
  const bhCompCore = new THREE.Mesh(new THREE.SphereGeometry(1.0, 28, 20), bhCompCoreMat);
  const bhCompHalo = new THREE.Mesh(new THREE.SphereGeometry(2.1, 24, 18), bhCompHaloMat);
  bhCompanionGroup.add(bhCompCore, bhCompHalo);
  bhCompanionGroup.visible = false;
  bhJetGroup.add(bhCompanionGroup);

  // INTERACTIVE BLACK HOLE FEEDING — TIDAL DISRUPTION EVENT (TDE) SPAGHETTIFICATION ENGINE!
  const TDE_STAR_TYPES = [
    { name: 'Red Supergiant',   core: 0xffb36b, halo: 0xff4d1a, tint: 0xff7b33, rad: 0.088 },
    { name: 'Sun-Like G-Star',  core: 0xfff7dc, halo: 0xffb833, tint: 0xffc864, rad: 0.068 },
    { name: 'Blue Hypergiant',  core: 0xe0f2fe, halo: 0x38bdf8, tint: 0x7dd3fc, rad: 0.078 },
  ];
  let tdeCycleIdx = 0;
  const tdeGroup = new THREE.Group();
  const tdeStarPivot = new THREE.Group();
  const tdeStarCoreMat = new THREE.MeshBasicNodeMaterial({ color: 0xfff4d6, transparent: true, opacity: 1.0, depthWrite: false });
  const tdeStarHaloMat = new THREE.MeshBasicNodeMaterial({ color: 0xff6b1a, transparent: true, opacity: 0.62, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.BackSide });
  const tdeStarCore = new THREE.Mesh(new THREE.SphereGeometry(1.0, 24, 18), tdeStarCoreMat);
  const tdeStarHalo = new THREE.Mesh(new THREE.SphereGeometry(2.2, 24, 18), tdeStarHaloMat);
  tdeStarPivot.add(tdeStarCore, tdeStarHalo);
  tdeStarPivot.visible = false;
  tdeGroup.add(tdeStarPivot);

  // 2,600 Real-Time Tidal Debris Stream Particles (65% Bound Relativistic Spiral Infall + 35% Unbound Ejected Tail!)
  const TDE_COUNT = IS_MOBILE ? 1400 : 2600;
  const tdePosArr = new Float32Array(TDE_COUNT * 3);
  const tdeColArr = new Float32Array(TDE_COUNT * 3);
  const tdeSzArr  = new Float32Array(TDE_COUNT);
  const tdeVelArr = new Float32Array(TDE_COUNT * 3);
  const tdeAgeArr = new Float32Array(TDE_COUNT);
  const tdeLifeArr = new Float32Array(TDE_COUNT);
  const tdeKindArr = new Uint8Array(TDE_COUNT); // 0=inactive, 1=bound infall spiral, 2=unbound tidal tail
  const tdePosAttr = new THREE.InstancedBufferAttribute(tdePosArr, 3);
  const tdeColAttr = new THREE.InstancedBufferAttribute(tdeColArr, 3);
  const tdeSzAttr  = new THREE.InstancedBufferAttribute(tdeSzArr, 1);
  tdePosAttr.setUsage(THREE.DynamicDrawUsage);
  tdeColAttr.setUsage(THREE.DynamicDrawUsage);
  tdeSzAttr.setUsage(THREE.DynamicDrawUsage);
  const tdeStreamSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    tdePosAttr, tdeColAttr, tdeSzAttr,
    { brightness: 1.65, opacity: 0.92, highEnergy: true }
  ));
  tdeStreamSprites.count = TDE_COUNT;
  tdeStreamSprites.frustumCulled = false;
  tdeStreamSprites.renderOrder = 7;
  tdeGroup.add(tdeStreamSprites);
  tdeGroup.visible = false;
  bhJetGroup.add(tdeGroup);

  const tdeState = {
    active: false, phase: '', starName: '',
    sx: 0, sy: 0, sz: 0, vx: 0, vy: 0, vz: 0,
    starAlive: false, starRad: 0.075, starColor: new THREE.Color(0xff9b42),
    flare: 0, baseJetScale: 0, spawnCursor: 0, elapsed: 0,
  };
  const _tdeFwd = new THREE.Vector3(), _tdeY = new THREE.Vector3(0, 1, 0);

  function resetBlackHoleFeed() {
    tdeState.active = false;
    tdeState.starAlive = false;
    tdeState.phase = '';
    tdeState.flare = 0;
    tdeState.elapsed = 0;
    tdeKindArr.fill(0);
    tdeSzArr.fill(0);
    tdeSzAttr.needsUpdate = true;
    tdeStarPivot.visible = false;
    tdeGroup.visible = false;
    uBhFeedFlare.value = 0.0;
    uBhJetScale.value = tdeState.baseJetScale;
  }

  function triggerBlackHoleFeed() {
    const st = TDE_STAR_TYPES[tdeCycleIdx % TDE_STAR_TYPES.length];
    tdeCycleIdx++;
    tdeState.active = true;
    tdeState.starAlive = true;
    tdeState.starName = st.name;
    tdeState.starRad = st.rad;
    tdeState.starColor.setHex(st.tint);
    tdeState.elapsed = 0;
    tdeState.phase = 'INBOUND APPROACH';
    tdeStarCoreMat.color.setHex(st.core);
    tdeStarHaloMat.color.setHex(st.halo);
    uBhFeedTint.value.setHex(st.tint);

    // Launch star on an exciting plunging parabolic orbit from upper-right outer edge!
    const launchAng = (tdeCycleIdx * 2.15) % (Math.PI * 2);
    const r0 = 2.05;
    tdeState.sx = Math.cos(launchAng) * r0;
    tdeState.sy = 0.24;
    tdeState.sz = Math.sin(launchAng) * r0;
    // Tangential + inward plunging velocity so it whips around the photon sphere!
    const tangX = -Math.sin(launchAng), tangZ = Math.cos(launchAng);
    tdeState.vx = -Math.cos(launchAng) * 0.52 + tangX * 0.42;
    tdeState.vy = -0.09;
    tdeState.vz = -Math.sin(launchAng) * 0.52 + tangZ * 0.42;

    tdeStarPivot.visible = true;
    tdeGroup.visible = true;
    return st.name;
  }

  function updateBlackHoleFeed(dt, camLoc) {
    if (!tdeState.active && tdeState.flare <= 0.002) {
      tdeGroup.visible = false;
      uBhFeedFlare.value = 0.0;
      return;
    }
    tdeState.elapsed += dt;
    const GM = 0.72;
    let aliveParticles = 0;

    // 1. Advance plunging victim star + spaghettification + tidal shredding!
    if (tdeState.starAlive) {
      const r = Math.hypot(tdeState.sx, tdeState.sy, tdeState.sz);
      const invR3 = GM / Math.max(r * r * r, 0.008);
      tdeState.vx -= tdeState.sx * invR3 * dt;
      tdeState.vy -= tdeState.sy * invR3 * dt;
      tdeState.vz -= tdeState.sz * invR3 * dt;
      // Relativistic prograde frame-dragging boost near horizon
      const drag = 0.09 / Math.max(r * r, 0.05);
      tdeState.vx += (-tdeState.sz / Math.max(r, 0.1)) * drag * dt;
      tdeState.vz += ( tdeState.sx / Math.max(r, 0.1)) * drag * dt;

      tdeState.sx += tdeState.vx * dt;
      tdeState.sy += tdeState.vy * dt;
      tdeState.sz += tdeState.vz * dt;

      const rNow = Math.hypot(tdeState.sx, tdeState.sy, tdeState.sz);
      tdeStarPivot.position.set(tdeState.sx, tdeState.sy, tdeState.sz);

      // Spaghettification: stretch star along velocity vector & compress transversely inside Roche limit!
      const rocheT = Math.max(0, Math.min(1, (1.28 - rNow) / 0.88));
      const stretch = 1.0 + rocheT * rocheT * 6.8;
      const squeeze = 1.0 / Math.sqrt(stretch);
      const shrink = Math.max(0.15, 1.0 - Math.max(0, (0.62 - rNow) / 0.34));
      tdeStarPivot.scale.set(tdeState.starRad * squeeze * shrink, tdeState.starRad * stretch * shrink, tdeState.starRad * squeeze * shrink);
      const vLen = Math.hypot(tdeState.vx, tdeState.vy, tdeState.vz) || 1;
      _tdeFwd.set(tdeState.vx / vLen, tdeState.vy / vLen, tdeState.vz / vLen);
      tdeStarPivot.quaternion.setFromUnitVectors(_tdeY, _tdeFwd);

      const inFront = (tdeState.sx * camLoc.x + tdeState.sy * camLoc.y + tdeState.sz * camLoc.z) >= 0;
      tdeStarCore.renderOrder = inFront ? 8 : 2;
      tdeStarHalo.renderOrder = inFront ? 9 : 3;

      if (rNow < 1.25) {
        tdeState.phase = rNow < 0.62 ? 'SPAGHETTIFICATION!' : 'ROCHE LIMIT BREACH';
        const burst = Math.round((28 + rocheT * 115) * (dt / 0.016));
        const rxN = tdeState.sx / Math.max(rNow, 0.05), ryN = tdeState.sy / Math.max(rNow, 0.05), rzN = tdeState.sz / Math.max(rNow, 0.05);
        for (let b = 0; b < burst; b++) {
          const idx = tdeState.spawnCursor % TDE_COUNT;
          tdeState.spawnCursor++;
          const isBound = (idx % 10) < 7; // 70% inward bound accretion stream, 30% unbound tidal tail!
          const spread = (Math.random() - 0.5) * 0.065;
          const lDir = isBound ? -1.0 : 1.0;
          tdePosArr[idx * 3]     = tdeState.sx + rxN * lDir * (0.04 + Math.random() * 0.05) + spread;
          tdePosArr[idx * 3 + 1] = tdeState.sy + ryN * lDir * 0.03 + (Math.random() - 0.5) * 0.04;
          tdePosArr[idx * 3 + 2] = tdeState.sz + rzN * lDir * (0.04 + Math.random() * 0.05) + (Math.random() - 0.5) * 0.065;

          const kick = isBound ? (0.82 + Math.random() * 0.25) : (1.18 + Math.random() * 0.52);
          tdeVelArr[idx * 3]     = tdeState.vx * kick + rxN * lDir * 0.28 + (Math.random() - 0.5) * 0.14;
          tdeVelArr[idx * 3 + 1] = tdeState.vy * kick * 0.55 + (Math.random() - 0.5) * 0.08;
          tdeVelArr[idx * 3 + 2] = tdeState.vz * kick + rzN * lDir * 0.28 + (Math.random() - 0.5) * 0.14;

          tdeAgeArr[idx] = 0.0;
          tdeLifeArr[idx] = isBound ? (3.8 + Math.random() * 4.5) : (4.5 + Math.random() * 4.0);
          tdeKindArr[idx] = isBound ? 1 : 2;
          tdeSzArr[idx] = 0.022 + Math.random() * 0.048;
          const sc = tdeState.starColor;
          tdeColArr[idx * 3] = Math.min(1.4, sc.r * 1.15);
          tdeColArr[idx * 3 + 1] = Math.min(1.4, sc.g * 1.10);
          tdeColArr[idx * 3 + 2] = Math.min(1.4, sc.b * 1.10);
        }
      }

      // Final tidal disruption -> star completely shreds into blazing plasma stream!
      if (rNow < 0.34 || tdeState.elapsed > 5.5) {
        tdeState.starAlive = false;
        tdeStarPivot.visible = false;
        tdeState.flare = Math.min(1.35, tdeState.flare + 0.95);
        tdeState.phase = 'ACCRETION SHOCK FLARE!';
      }
    }

    // 2. Integrate all 2,600 tidal stream particles in Kerr-like potential + viscous disk capture + BH shadow occlusion!
    const camLen = Math.hypot(camLoc.x, camLoc.y, camLoc.z) || 1;
    const camNx = camLoc.x / camLen, camNy = camLoc.y / camLen, camNz = camLoc.z / camLen;
    for (let i = 0; i < TDE_COUNT; i++) {
      const kind = tdeKindArr[i];
      if (kind === 0) continue;
      tdeAgeArr[i] += dt;
      const life = tdeLifeArr[i];
      if (tdeAgeArr[i] >= life) {
        tdeKindArr[i] = 0; tdeSzArr[i] = 0; continue;
      }

      let px = tdePosArr[i * 3], py = tdePosArr[i * 3 + 1], pz = tdePosArr[i * 3 + 2];
      let vx = tdeVelArr[i * 3], vy = tdeVelArr[i * 3 + 1], vz = tdeVelArr[i * 3 + 2];
      const r = Math.hypot(px, py, pz);

      if (r < 0.145) {
        // Swallowed by Event Horizon -> fuels the accretion flare!
        tdeKindArr[i] = 0; tdeSzArr[i] = 0;
        tdeState.flare = Math.min(1.35, tdeState.flare + 0.0022);
        continue;
      }

      aliveParticles++;
      const invR3 = (kind === 1 ? 0.86 : 0.42) / Math.max(r * r * r, 0.010);
      vx -= px * invR3 * dt;
      vy -= py * invR3 * dt;
      vz -= pz * invR3 * dt;

      if (kind === 1) {
        // Bound tidal stream settles & spirals into the equatorial accretion disk (viscous shock heating!)
        vy -= py * 1.85 * dt;
        const damp = Math.exp(-0.34 * dt);
        vx *= damp; vy *= Math.exp(-1.15 * dt); vz *= damp;
        // Prograde swirl into disk!
        const sw = 0.24 / Math.max(r, 0.16);
        vx += (-pz / Math.max(r, 0.1)) * sw * dt;
        vz += ( px / Math.max(r, 0.1)) * sw * dt;
      }

      px += vx * dt; py += vy * dt; pz += vz * dt;
      tdePosArr[i * 3] = px; tdePosArr[i * 3 + 1] = py; tdePosArr[i * 3 + 2] = pz;
      tdeVelArr[i * 3] = vx; tdeVelArr[i * 3 + 1] = vy; tdeVelArr[i * 3 + 2] = vz;

      const fadeOut = 1.0 - Math.pow(tdeAgeArr[i] / life, 1.6);
      const hot = Math.max(0, 1.0 - (r - 0.15) / 0.55);
      const sc = tdeState.starColor;
      // Hide particles eclipsed directly behind the pitch-black event horizon shadow!
      const alongCam = px * camNx + py * camNy + pz * camNz;
      let visOcc = 1.0;
      if (alongCam < 0.0) {
        const perpSq = Math.max(0, (px * px + py * py + pz * pz) - alongCam * alongCam);
        if (perpSq < 0.145 * 0.145) visOcc = 0.0;
        else if (perpSq < 0.175 * 0.175) visOcc = (Math.sqrt(perpSq) - 0.145) / 0.030;
      }
      tdeColArr[i * 3]     = (sc.r + hot * (1.25 - sc.r)) * fadeOut * visOcc;
      tdeColArr[i * 3 + 1] = (sc.g + hot * (1.12 - sc.g)) * fadeOut * visOcc;
      tdeColArr[i * 3 + 2] = (sc.b + hot * (1.18 - sc.b)) * fadeOut * visOcc;
      tdeSzArr[i] = (0.018 + hot * 0.036) * fadeOut * visOcc;
    }

    tdePosAttr.needsUpdate = true;
    tdeColAttr.needsUpdate = true;
    tdeSzAttr.needsUpdate = true;

    // 3. Exponential accretion flare & temporary TDE relativistic jet surge!
    tdeState.flare *= Math.exp(-0.14 * dt);
    if (tdeState.flare < 0.002) tdeState.flare = 0;
    uBhFeedFlare.value = tdeState.flare;
    uBhJetScale.value = Math.min(1.25, tdeState.baseJetScale + tdeState.flare * 0.92);

    if (!tdeState.starAlive && aliveParticles === 0 && tdeState.flare <= 0.002) {
      tdeState.active = false;
      tdeState.phase = '';
      tdeGroup.visible = false;
    }
  }

  bhRoot.add(bhGroup);

  let activeBhKey = 'sgra';
  function applyBlackHolePreset(key) {
    const p = BLACK_HOLE_CATALOG[key] || BLACK_HOLE_CATALOG.sgra;
    const changedBh = activeBhKey !== p.id;
    activeBhKey = p.id;
    tdeState.baseJetScale = p.hasJet ? 0.92 : 0.0;
    if (changedBh) resetBlackHoleFeed();
    uBhSpin.value = p.spin;
    uBhTint.value.setHex(p.diskTint);
    uBhBright.value = p.brightness;
    uBhRegime.value = p.regime;
    uBhHasJet.value = p.hasJet ? 1.0 : 0.0;
    uBhDormant.value = p.dormant ? 1.0 : 0.0;
    uBhJetCol.value.setHex(p.jetCol || 0x60a5fa);
    tdeState.baseJetScale = p.hasJet ? 0.92 : 0.0;
    uBhJetScale.value = Math.min(1.25, tdeState.baseJetScale + tdeState.flare * 0.92);
    ojSecondaryGroup.visible = Boolean(p.binary);
    if (p.companion) {
      bhCompanionGroup.visible = true;
      bhCompanionGroup.scale.setScalar(p.companion.sz);
      bhCompCoreMat.color.setHex(p.companion.col);
      bhCompHaloMat.color.setHex(p.companion.glow);
    } else {
      bhCompanionGroup.visible = false;
    }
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

  // Shared Camera Position Uniform (Mly) for GPU Angular-Floor Galaxy Sizing & Local Volumetric Web!
  const uCamCosmicPos = uniform(new THREE.Vector3(0, 0, 0));

  // 5B. ICONIC NASA / NATURE / DANIEL POMAREDE LANIAKEA SUPERCLUSTER (Cosmicflows-4 — 520 Mly)
  //     * 1,600 Continuous Bi-Directional RK2-Integrated Silk Velocity Streamlines (ZERO sub-pixel dashes!)
  //     * 48^3 -> 64^3 Real FFT-Solved Cosmicflows-4 3D Gravity Field (`cf4FieldSlot` [gx, gy, gz, density])!
  //     * 100,000 WebGPU Compute Velocity Tracers driven directly by `texture3D(cf4FieldTex)` (∇Φ)!
  //     * Crisp Iconic Orange-Red Milky Way Dot on the Outer Virgo Fringe + 14k Pinpoint Galaxies!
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

  // (i) Pre-Baked 3D Gravity + Overdensity Field Slot (Auto-upgrades to real FFT-solved `./data/cf4_field_64.bin`!)
  const LAN_VOL_RADIUS_MLY = 410.0;
  const uLanVolCamLocal = uniform(new THREE.Vector3(0.5, 0.2, 0.8));
  const uLanVolOpacity = uniform(0.76);
  const cf4FieldSlot = createSafe3DTextureSlot(generateLaniakeaGravityField3DTexture(L, IS_MOBILE ? 36 : 48));
  const lanVolMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 36, 26),
    createLaniakeaVolumeTSLMaterial(uLanVolCamLocal, uLanVolOpacity, cf4FieldSlot)
  );
  lanVolMesh.position.copy(lanCenter);
  lanVolMesh.scale.setScalar(LAN_VOL_RADIUS_MLY);
  lanVolMesh.frustumCulled = false;
  lanVolMesh.renderOrder = -11;
  laniakeaGroup.add(lanVolMesh);

  // (ii) Iconic Pomarede Nature Fig. 1 Bright Orange-Red Milky Way Dot on the Outer Virgo Fringe!
  const mwHomeDot = new THREE.Group();
  mwHomeDot.add(
    new THREE.Mesh(new THREE.SphereGeometry(1.6, 16, 12), new THREE.MeshBasicNodeMaterial({ color: 0xff5a1f })),
    new THREE.Mesh(new THREE.SphereGeometry(4.4, 16, 12), new THREE.MeshBasicNodeMaterial({ color: 0xff7c2a, transparent: true, opacity: 0.48, blending: THREE.AdditiveBlending, depthWrite: false }))
  );
  mwHomeDot.visible = false;
  laniakeaGroup.add(mwHomeDot);

  // (iii) 1,600 Continuous Bi-Directional RK2 Cosmicflows-4 Velocity Streamlines (True Pomarede Luminous Feather!)
  //       Rendered as continuous additive `LineSegments` (always razor-sharp 1px — ZERO sub-pixel dotted aliasing!)
  const lanAttractors = [
    { x: lanGA.x,    y: lanGA.y,    z: lanGA.z,    m: 5400, s2: 46 * 46 },
    { x: -118,       y: -18,        z: -168,       m: 2600, s2: 42 * 42 }, // Elongated Norma-Centaurus valley spine
    { x: lanHydra.x, y: lanHydra.y, z: lanHydra.z, m: 1500, s2: 42 * 42 },
    { x: lanVirgo.x, y: lanVirgo.y, z: lanVirgo.z, m: 1150, s2: 36 * 36 },
    { x: lanPavo.x,  y: lanPavo.y,  z: lanPavo.z,  m: 1350, s2: 44 * 44 },
    { x: lanAntlia.x,y: lanAntlia.y,z: lanAntlia.z,m: 1050, s2: 44 * 44 },
    { x: lanVela.x,  y: lanVela.y,  z: lanVela.z,  m: 1100, s2: 46 * 46 },
    { x: lanOph.x,   y: lanOph.y,   z: lanOph.z,   m:  900, s2: 46 * 46 },
    { x: lanShap.x,  y: lanShap.y,  z: lanShap.z,  m: 6400, s2: 88 * 88 },
    { x: lanPer.x,   y: lanPer.y,   z: lanPer.z,   m: 7000, s2: 74 * 74 },
    { x: lanComa.x,  y: lanComa.y,  z: lanComa.z,  m: 5400, s2: 74 * 74 },
  ];
  function evalLanVel(px, py, pz, out) {
    let vx = 0, vy = 0, vz = 0;
    for (let i = 0; i < lanAttractors.length; i++) {
      const a = lanAttractors[i];
      const dx = a.x - px, dy = a.y - py, dz = a.z - pz;
      const r2 = dx * dx + dy * dy + dz * dz + a.s2;
      const inv = a.m / (r2 * Math.sqrt(r2));
      vx += dx * inv; vy += dy * inv; vz += dz * inv;
    }
    const dvx = px - lanVoid.x, dvy = py - lanVoid.y, dvz = pz - lanVoid.z;
    const rv2 = dvx * dvx + dvy * dvy + dvz * dvz + 42 * 42;
    const rInv = 2900 / (rv2 * Math.sqrt(rv2));
    vx += dvx * rInv; vy += dvy * rInv; vz += dvz * rInv;
    // Large-scale tidal shear (Shapley-Perseus quadrupole) bends streamlines into organic Pomarede rivers!
    const vm = Math.hypot(vx, vy, vz) + 1e-6;
    const shear = vm * 0.42;
    vx += Math.sin(py * 0.011 + pz * 0.0085) * shear;
    vy += Math.cos(pz * 0.012 - px * 0.0090) * shear * 0.65;
    vz += Math.sin(px * 0.0095 - py * 0.011) * shear;
    out[0] = vx; out[1] = vy; out[2] = vz;
  }

  const streamPosArr = [], streamColArr = [];
  const lanSamplePts = []; // Keep interior points for realistic pinpoint galaxy seeding!
  // Iconic Pomarede / Nature Laniakea palette:
  // Deep cerulean-slate outer tips -> luminous silvery-white feather plumes -> warm glowing ivory-amber Norma valley!
  const cRimDark = new THREE.Color(0x284776), cFeatherWhite = new THREE.Color(0xe6effa), cNormaWarm = new THREE.Color(0xf7cca0);
  const cExtIndigo = new THREE.Color(0x2d4e82), cExtPlum = new THREE.Color(0x6e4362);
  const tmpLineC = new THREE.Color();

  const NUM_STREAM = IS_MOBILE ? 920 : 1650;
  const v1 = [0, 0, 0], v2 = [0, 0, 0];
  const stepDs = 11.5;

  for (let s = 0; s < NUM_STREAM; s++) {
    // Seed densely across Laniakea's organic lobes + outer watershed rim!
    const th = rngLan() * Math.PI * 2;
    const ph = Math.acos(2 * rngLan() - 1);
    const rad = 0.22 + Math.pow(rngLan(), 0.56) * 1.14;
    let sx = lanCenter.x + Math.sin(ph) * Math.cos(th) * 280 * rad;
    let sy = lanCenter.y + Math.cos(ph) * 168 * rad; // Slightly flattened supergalactic sheet like real Laniakea!
    let sz = lanCenter.z + Math.sin(ph) * Math.sin(th) * 300 * rad;

    // Carve out the real empty Local Void!
    const dvx = sx - lanVoid.x, dvy = sy - lanVoid.y, dvz = sz - lanVoid.z;
    const dV = Math.hypot(dvx, dvy, dvz);
    if (dV < 78) { const sc = (78 - dV) / Math.max(dV, 1); sx += dvx * sc; sy += dvy * sc; sz += dvz * sc; }

    // 1) Backward RK2 trace (8 steps out toward feathery watershed rim!)
    const backPts = [];
    let px = sx, py = sy, pz = sz;
    for (let st = 0; st < 8; st++) {
      evalLanVel(px, py, pz, v1);
      const n1 = Math.hypot(v1[0], v1[1], v1[2]);
      if (n1 < 1e-6) break;
      const mx = px - (v1[0] / n1) * (stepDs * 0.5), my = py - (v1[1] / n1) * (stepDs * 0.5), mz = pz - (v1[2] / n1) * (stepDs * 0.5);
      evalLanVel(mx, my, mz, v2);
      const n2 = Math.hypot(v2[0], v2[1], v2[2]);
      if (n2 < 1e-6) break;
      px -= (v2[0] / n2) * stepDs; py -= (v2[1] / n2) * stepDs; pz -= (v2[2] / n2) * stepDs;
      if (Math.hypot(px - lanCenter.x, py - lanCenter.y, pz - lanCenter.z) > 410) break;
      backPts.push([px, py, pz]);
    }
    backPts.reverse();

    // 2) Forward RK2 trace (24 steps sweeping gracefully into Norma / Great Attractor OR exterior basin!)
    const fwdPts = [[sx, sy, sz]];
    px = sx; py = sy; pz = sz;
    for (let st = 0; st < 24; st++) {
      evalLanVel(px, py, pz, v1);
      const n1 = Math.hypot(v1[0], v1[1], v1[2]);
      if (n1 < 1e-6) break;
      const mx = px + (v1[0] / n1) * (stepDs * 0.5), my = py + (v1[1] / n1) * (stepDs * 0.5), mz = pz + (v1[2] / n1) * (stepDs * 0.5);
      evalLanVel(mx, my, mz, v2);
      const n2 = Math.hypot(v2[0], v2[1], v2[2]);
      if (n2 < 1e-6) break;
      px += (v2[0] / n2) * stepDs; py += (v2[1] / n2) * stepDs; pz += (v2[2] / n2) * stepDs;
      fwdPts.push([px, py, pz]);
      if (Math.hypot(px - lanGA.x, py - lanGA.y, pz - lanGA.z) < 20
        || Math.hypot(px - lanPer.x, py - lanPer.y, pz - lanPer.z) < 28
        || Math.hypot(px - lanComa.x, py - lanComa.y, pz - lanComa.z) < 28
        || Math.hypot(px - lanShap.x, py - lanShap.y, pz - lanShap.z) < 34) break;
    }

    const fullPts = backPts.concat(fwdPts);
    if (fullPts.length < 4) continue;
    const last = fullPts[fullPts.length - 1];
    const dEndGA = Math.hypot(last[0] - lanGA.x, last[1] - lanGA.y, last[2] - lanGA.z);
    const isInterior = dEndGA < 125;
    const isShapExt = !isInterior && Math.hypot(last[0] - lanShap.x, last[1] - lanShap.y, last[2] - lanShap.z) < 145;

    if (isInterior && lanSamplePts.length < 18000) {
      for (let k = 1; k < fullPts.length; k += 2) lanSamplePts.push(fullPts[k]);
    }

    const segN = fullPts.length - 1;
    for (let k = 0; k < segN; k++) {
      const a = fullPts[k], b = fullPts[k + 1];
      const t0 = k / segN, t1 = (k + 1) / segN;
      streamPosArr.push(a[0], a[1], a[2], b[0], b[1], b[2]);

      for (let end = 0; end < 2; end++) {
        const t = end === 0 ? t0 : t1;
        const pt = end === 0 ? a : b;
        // Soft taper at outer tips AND near Norma core so 1,600 additive lines form luminous silk (NO white blowout!)
        const fade = Math.sin(Math.min(1.0, t) * Math.PI * 0.92 + 0.08);
        if (!isInterior) {
          tmpLineC.copy(isShapExt ? cExtPlum : cExtIndigo).multiplyScalar(0.18 * fade * (1 - t * 0.4));
        } else {
          const nearCore = 1.0 - THREE.MathUtils.smoothstep(Math.hypot(pt[0] - lanGA.x, pt[1] - lanGA.y, pt[2] - lanGA.z), 16, 130);
          if (t < 0.52) tmpLineC.copy(cRimDark).lerp(cFeatherWhite, t / 0.52);
          else tmpLineC.copy(cFeatherWhite).lerp(cNormaWarm, Math.max((t - 0.52) / 0.48, nearCore * 0.85));
          const br = (0.11 + 0.20 * Math.pow(t, 0.65)) * (0.40 + 0.60 * fade) * (1.0 - nearCore * 0.52);
          tmpLineC.multiplyScalar(br);
        }
        streamColArr.push(tmpLineC.r, tmpLineC.g, tmpLineC.b);
      }
    }
  }

  const lanStreamGeo = new THREE.BufferGeometry();
  lanStreamGeo.setAttribute('position', new THREE.Float32BufferAttribute(streamPosArr, 3));
  lanStreamGeo.setAttribute('color', new THREE.Float32BufferAttribute(streamColArr, 3));
  const lanStreamLines = new THREE.LineSegments(
    lanStreamGeo,
    createLaniakeaLineTSLMaterial(0.52)
  );
  lanStreamLines.frustumCulled = false;
  laniakeaGroup.add(lanStreamLines);

  // (iv) 14,000 Razor-Crisp Pinpoint Laniakea Diamond-Dust Galaxies (`0.0017 rad` — ZERO fuzzy cotton balls!)
  const lanClusterHubs = [
    { p: lanGA, w: 0.25, r: 44 }, { p: new THREE.Vector3(-118, -18, -168), w: 0.12, r: 36 },
    { p: lanHydra, w: 0.14, r: 32 }, { p: lanVirgo, w: 0.13, r: 28 },
    { p: lanPavo, w: 0.11, r: 34 }, { p: lanAntlia, w: 0.08, r: 30 },
    { p: lanVela, w: 0.07, r: 32 }, { p: lanOph, w: 0.05, r: 30 }, { p: lanShap, w: 0.05, r: 44 },
  ];
  const mTmp = new THREE.Vector3();
  const lgCount = IS_MOBILE ? 8000 : 14000;
  const lgPos = new Float32Array(lgCount * 3), lgCol = new Float32Array(lgCount * 3), lgData = new Float32Array(lgCount * 4);
  const cGW = new THREE.Color(0xeef4ff), cGB = new THREE.Color(0x88b8f8), cGG = new THREE.Color(0xf6cf92);
  for (let i = 0; i < lgCount; i++) {
    if (rngLan() < 0.42 || lanSamplePts.length === 0) {
      let rPick = rngLan(), hub = lanClusterHubs[0];
      for (const hb of lanClusterHubs) { if (rPick <= hb.w) { hub = hb; break; } rPick -= hb.w; }
      const rad = Math.pow(rngLan(), 1.35) * hub.r * 1.80;
      const th = rngLan() * Math.PI * 2, ph = Math.acos(2 * rngLan() - 1);
      mTmp.set(hub.p.x + rad * Math.sin(ph) * Math.cos(th), hub.p.y + rad * Math.cos(ph) * 0.72, hub.p.z + rad * Math.sin(ph) * Math.sin(th));
    } else {
      const spPt = lanSamplePts[i % lanSamplePts.length];
      mTmp.set(spPt[0] + randGauss(rngLan) * 14, spPt[1] + randGauss(rngLan) * 10, spPt[2] + randGauss(rngLan) * 14);
    }
    const vOff = mTmp.clone().sub(lanVoid);
    if (vOff.length() < 74) mTmp.add(vOff.normalize().multiplyScalar(74 - vOff.length()));

    const nearGA = 1 - THREE.MathUtils.smoothstep(mTmp.distanceTo(lanGA), 14, 115);
    const cc = nearGA > 0.3 ? cGW.clone().lerp(cGG, 0.45 + nearGA * 0.48) : (rngLan() < 0.56 ? cGW.clone().lerp(cGB, 0.48) : cGW.clone().lerp(cGG, 0.42));
    lgPos[i * 3] = mTmp.x; lgPos[i * 3 + 1] = mTmp.y; lgPos[i * 3 + 2] = mTmp.z;
    lgCol[i * 3] = cc.r; lgCol[i * 3 + 1] = cc.g; lgCol[i * 3 + 2] = cc.b;
    lgData[i * 4] = 0.05 + rngLan() * 0.13;
    lgData[i * 4 + 1] = 0.02 + rngLan() * 0.06;
    lgData[i * 4 + 2] = rngLan();
    lgData[i * 4 + 3] = rngLan() < 0.36 ? 0 : rngLan() < 0.60 ? 1 : rngLan() < 0.86 ? 2 : 3;
  }
  const uLanGalOpacity = uniform(0.60);
  const lanGalSprites = new THREE.Sprite(createFieldGalaxyTSLMaterial(
    textures.galaxyAtlas,
    new THREE.InstancedBufferAttribute(lgPos, 3),
    new THREE.InstancedBufferAttribute(lgCol, 3),
    new THREE.InstancedBufferAttribute(lgData, 4),
    uLanGalOpacity, uCamCosmicPos, 0.0017
  ));
  lanGalSprites.count = lgCount; lanGalSprites.frustumCulled = false; laniakeaGroup.add(lanGalSprites);

  // (v) LIVE WEBGPU COMPUTE SHADER: 100,000 Velocity Tracers Driven Directly by 3D Gravity Field Texture (`∇Φ`)!
  //     Auto-upgrades to real FFT-solved Cosmicflows-4 gravity when `./data/cf4_field_64.bin` loads!
  const lanComputeCount = IS_MOBILE ? 30_000 : 100_000;
  const uLanDt = uniform(0.016);
  const lanPosBuf = instancedArray(lanComputeCount, 'vec3');
  const lanColBuf = instancedArray(lanComputeCount, 'vec3');
  const lanSzBuf  = instancedArray(lanComputeCount, 'float');

  const vLanCenter = vec3(L.center[0], L.center[1], L.center[2]);
  const vLanGA     = vec3(L.attractor[0], L.attractor[1], L.attractor[2]);

  const computeLanInit = Fn(() => {
    const idx = instanceIndex;
    const idxF = idx.toFloat();
    const r1 = fract(sin(idxF.mul(12.9898).add(11.0)).mul(43758.5453));
    const r2 = fract(sin(idxF.mul(78.233).add(37.0)).mul(43758.5453));
    const r3 = fract(sin(idxF.mul(39.346).add(73.0)).mul(43758.5453));
    const th = r1.mul(6.2831853);
    const phi = r2.mul(2.0).sub(1.0);
    const sinP = max(float(1.0).sub(phi.mul(phi)), 0.0001).sqrt();
    const rad = float(0.26).add(r3.mul(0.76));
    const p = vLanCenter.add(vec3(
      sinP.mul(cos(th)).mul(L.radii[0]).mul(rad),
      phi.mul(L.radii[1]).mul(rad),
      sinP.mul(sin(th)).mul(L.radii[2]).mul(rad)
    ));
    lanPosBuf.element(idx).assign(p);
    lanColBuf.element(idx).assign(vec3(0.68, 0.78, 0.94));
    lanSzBuf.element(idx).assign(float(0.32).add(r3.mul(0.45)));
  })().compute(lanComputeCount);

  const computeLanUpdate = Fn(() => {
    const idx = instanceIndex;
    const p = lanPosBuf.element(idx).toVar();

    // Sample true 3D Gravity Gradient ∇Φ directly from hardware-filtered 3D Texture (`cf4FieldSlot`)!
    const uvw = clamp(p.sub(vLanCenter).div(float(LAN_VOL_RADIUS_MLY * 2.0)).add(0.5), 0.01, 0.99);
    const fieldVal = cf4FieldSlot.sample(uvw, 0);
    const gForce = fieldVal.rgb.mul(2.0).sub(1.0); // Measured or analytic normalized gravity vector!
    const localDens = fieldVal.a;

    // Gentle divergence-free 3D curl keeps tracers evenly dispersed (ZERO clumping into one vertical squiggle!)
    const curl = vec3(
      sin(p.y.mul(0.025).add(p.z.mul(0.021))),
      cos(p.z.mul(0.027).sub(p.x.mul(0.022))),
      sin(p.x.mul(0.023).add(p.y.mul(0.026)))
    ).mul(0.28);

    p.addAssign(gForce.add(curl).mul(uLanDt).mul(32.0));

    // Smooth randomized respawn when entering dense attractor cores OR leaving watershed!
    const distFromCenter = length(p.sub(vLanCenter));
    const lenGA = length(vLanGA.sub(p));
    const ageHash = fract(sin(idx.toFloat().mul(41.73).add(uTime.mul(0.7))).mul(43758.5453));
    const respawn = lenGA.lessThan(30.0)
      .or(localDens.greaterThan(0.84).and(ageHash.greaterThan(0.96)))
      .or(distFromCenter.greaterThan(385.0));

    If(respawn, () => {
      const idxF = idx.toFloat();
      const r1 = fract(sin(idxF.mul(12.9898).add(uTime.mul(13.7))).mul(43758.5453));
      const r2 = fract(sin(idxF.mul(78.233).add(uTime.mul(7.3)).add(97.0)).mul(43758.5453));
      const r3 = fract(sin(idxF.mul(39.346).add(uTime.mul(4.1)).add(53.0)).mul(43758.5453));
      const th = r1.mul(6.2831853);
      const phi = r2.mul(2.0).sub(1.0);
      const sinP = max(float(1.0).sub(phi.mul(phi)), 0.0001).sqrt();
      const rad = float(0.62).add(r3.mul(0.36));
      p.assign(vLanCenter.add(vec3(
        sinP.mul(cos(th)).mul(L.radii[0]).mul(rad),
        phi.mul(L.radii[1]).mul(rad).mul(0.86),
        sinP.mul(sin(th)).mul(L.radii[2]).mul(rad)
      )));
    });

    lanPosBuf.element(idx).assign(p);
    const heat = float(1.0).sub(min(lenGA.div(210.0), 1.0));
    lanColBuf.element(idx).assign(vec3(
      float(0.62).add(heat.mul(0.34)),
      float(0.74).add(heat.mul(0.14)),
      float(0.94).sub(heat.mul(0.24))
    ));
  })().compute(lanComputeCount);

  const lanComputeMat = createStarSpriteTSLMaterial(
    lanPosBuf.toAttribute(), lanColBuf.toAttribute(), lanSzBuf.toAttribute(),
    { isNodePos: true, isNodeCol: true, isNodeSize: true, brightness: 0.72, opacity: 0.24, pinpoint: true }
  );
  const lanComputeSprites = new THREE.Sprite(lanComputeMat);
  lanComputeSprites.count = Math.round(lanComputeCount * QUALITY_PROFILES.balanced.ratio); lanComputeSprites.frustumCulled = false;
  laniakeaGroup.add(lanComputeSprites);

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
      const th = hash2(i, 1, 501) * Math.PI * 2, rad = 4.5 + hash2(i, 2, 501) * 44;
      gx = Math.cos(th) * rad; gz = Math.sin(th) * rad; gy = (hash2(i, 3, 501) - 0.5) * 16;
      sc = 0.08 + hash2(i, 4, 501) * 0.16;
    } else {
      const hb = lanHubs[i % lanHubs.length], sp = 24 + hash2(i, 9, 507) * 58;
      gx = hb.x + (hash2(i, 1, 507) - 0.5) * sp * 2; gy = hb.y + (hash2(i, 2, 507) - 0.5) * sp * 1.4; gz = hb.z + (hash2(i, 3, 507) - 0.5) * sp * 2;
      sc = 0.14 + Math.pow(hash2(i, 4, 507), 2) * 0.36;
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

  // 5D. NEXT-GEN UNIVERSE-WIDE ILLUSTRISTNG COSMIC WEB (ZERO 1px WebGL Lines!)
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

  const cosmicWebGroup = new THREE.Group();
  cosmicWorldGroup.add(cosmicWebGroup);

  // (ii) Quipu (2025), Shapley, Sloan, BOSS & HCB Great Walls — Delicate Gossamer Gas Wisps + Dense Cluster Knots!
  const wallRibbonEntries = [];
  const webNodes = [];
  const cWallCore = new THREE.Color(0xe6a868), cWallHalo = new THREE.Color(0x6d3c7a);
  SUPERSTRUCTURES_TRUE.forEach((sup) => {
    const vecs = sup.spine.map((p) => new THREE.Vector3(...p));
    vecs.forEach((v) => webNodes.push({ pos: v, heat: 0.98 }));
    const curve = new THREE.CatmullRomCurve3(vecs);
    const span = vecs[0].distanceTo(vecs[vecs.length - 1]);
    // Thin organic gaseous filament wisp (blends naturally into IllustrisTNG web instead of a neon bar!)
    wallRibbonEntries.push({ curve, width: Math.max(6, span * 0.0085), colFn: (t) => cWallHalo.clone().lerp(cWallCore, Math.sin(t * Math.PI)) });
    sup.branches.forEach((br) => {
      const bCurve = new THREE.CatmullRomCurve3([new THREE.Vector3(...br[0]), new THREE.Vector3(...br[1])]);
      wallRibbonEntries.push({ curve: bCurve, width: Math.max(4, span * 0.006), colFn: (t) => cWallCore.clone().lerp(cWallHalo, t) });
    });
  });
  const wallRibbonMesh = new THREE.Mesh(
    buildCrossedRibbonGeometry(wallRibbonEntries, 28),
    createLaniakeaRibbonTSLMaterial(0.32, 0.10)
  );
  wallRibbonMesh.frustumCulled = false;
  cosmicWebGroup.add(wallRibbonMesh);

  // (iii) 4 Stratified Universe-Wide Filament Shells spanning 550 Mly -> 44,000 Mly (44 Gly) — Volumetric Web Galaxies + GPU Streams!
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

  const edgeCurves = [];
  const qTmp = new THREE.Vector3();
  webEdges.forEach(([nA, nB]) => {
    const span = nA.pos.distanceTo(nB.pos);
    const ctrl = new THREE.Vector3().addVectors(nA.pos, nB.pos).multiplyScalar(0.5).add(new THREE.Vector3(randGauss(rngWeb), randGauss(rngWeb), randGauss(rngWeb)).multiplyScalar(span * 0.18));
    const curve = new THREE.QuadraticBezierCurve3(nA.pos, ctrl, nB.pos);
    edgeCurves.push({ curve, nA, nB, ctrl, heat: (nA.heat + nB.heat) * 0.5, span });
  });

  // 80,000 Filament-Locked Galaxy Web Nodes (512px Hubble Galaxy Atlas + Angular Floor — ZERO stick lines!)
  const wMaxCount = IS_MOBILE ? 38_000 : 80_000;
  const wPos = new Float32Array(wMaxCount * 3), wCol = new Float32Array(wMaxCount * 3), wData = new Float32Array(wMaxCount * 4);
  for (let i = 0; i < wMaxCount; i++) {
    const ec = edgeCurves[i % edgeCurves.length], t = Math.random();
    ec.curve.getPoint(t, qTmp);
    // Concentrate galaxies tightly along curved filament ridges and blazing cluster knots at t~0 or t~1!
    const nearKnot = Math.abs(t - 0.5) > 0.36;
    const sp = ec.span * (nearKnot ? 0.022 : 0.036);
    const gx = qTmp.x + randGauss(rngWeb) * sp, gy = qTmp.y + randGauss(rngWeb) * sp, gz = qTmp.z + randGauss(rngWeb) * sp;
    const dist = Math.hypot(gx, gy, gz);
    const sc = dist > 44_200 ? (44_200 / dist) : 1.0;
    wPos[i * 3] = gx * sc; wPos[i * 3 + 1] = gy * sc; wPos[i * 3 + 2] = gz * sc;

    const zF = Math.min(dist, 44_200) / 44_200;
    const hot = ec.heat > 0.52 || nearKnot;
    if (zF > 0.74) {
      wCol[i * 3] = 0.92; wCol[i * 3 + 1] = 0.42; wCol[i * 3 + 2] = 0.30;
    } else if (hot) {
      wCol[i * 3] = 1.00; wCol[i * 3 + 1] = 0.84; wCol[i * 3 + 2] = 0.62;
    } else {
      wCol[i * 3] = 0.56; wCol[i * 3 + 1] = 0.54; wCol[i * 3 + 2] = 0.88;
    }
    wData[i * 4] = (nearKnot ? 2.4 : 1.1) + dist * 0.0028;
    wData[i * 4 + 1] = zF;
    wData[i * 4 + 2] = rngWeb();
    wData[i * 4 + 3] = nearKnot ? 2 : (rngWeb() < 0.45 ? 0 : rngWeb() < 0.72 ? 1 : 3);
  }
  const uWebGalOpacity = uniform(0.92);
  const webSprites = new THREE.Sprite(createFieldGalaxyTSLMaterial(
    textures.galaxyAtlas,
    new THREE.InstancedBufferAttribute(wPos, 3),
    new THREE.InstancedBufferAttribute(wCol, 3),
    new THREE.InstancedBufferAttribute(wData, 4),
    uWebGalOpacity, uCamCosmicPos, 0.0028
  ));
  webSprites.count = Math.round(wMaxCount * QUALITY_PROFILES.balanced.ratio); webSprites.frustumCulled = false;
  cosmicWebGroup.add(webSprites);

  // 4,200 GPU-Animated Inflow Pulses streaming into Supercluster Knots
  const flowCount = IS_MOBILE ? 2200 : 4200;
  const flP0 = new Float32Array(flowCount * 3), flP1 = new Float32Array(flowCount * 3), flP2 = new Float32Array(flowCount * 3);
  const flPh = new Float32Array(flowCount * 2), flCol = new Float32Array(flowCount * 3), flSz = new Float32Array(flowCount);
  for (let i = 0; i < flowCount; i++) {
    const ec = edgeCurves[i % edgeCurves.length];
    flP0[i * 3] = ec.nA.pos.x; flP0[i * 3 + 1] = ec.nA.pos.y; flP0[i * 3 + 2] = ec.nA.pos.z;
    flP1[i * 3] = ec.ctrl.x;   flP1[i * 3 + 1] = ec.ctrl.y;   flP1[i * 3 + 2] = ec.ctrl.z;
    flP2[i * 3] = ec.nB.pos.x; flP2[i * 3 + 1] = ec.nB.pos.y; flP2[i * 3 + 2] = ec.nB.pos.z;
    flPh[i * 2] = rngWeb(); flPh[i * 2 + 1] = 0.025 + rngWeb() * 0.05;
    flCol[i * 3] = ec.heat > 0.5 ? 1.0 : 0.48; flCol[i * 3 + 1] = ec.heat > 0.5 ? 0.84 : 0.78; flCol[i * 3 + 2] = ec.heat > 0.5 ? 0.48 : 1.0;
    flSz[i] = 36 + ec.span * 0.018;
  }
  const nFP0 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flP0, 3));
  const nFP1 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flP1, 3));
  const nFP2 = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flP2, 3));
  const nFPh = instancedBufferAttribute(new THREE.InstancedBufferAttribute(flPh, 2));
  const ftF = mod(nFPh.x.add(uTime.mul(nFPh.y)), 1.0), fuF = float(1.0).sub(ftF);
  const webFlowSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
    nFP0.mul(fuF.mul(fuF)).add(nFP1.mul(fuF.mul(ftF).mul(2.0))).add(nFP2.mul(ftF.mul(ftF))),
    new THREE.InstancedBufferAttribute(flCol, 3), new THREE.InstancedBufferAttribute(flSz, 1),
    { isNodePos: true, brightness: 1.65, opacity: 0.82, highEnergy: true }
  ));
  webFlowSprites.count = flowCount; webFlowSprites.frustumCulled = false; cosmicWebGroup.add(webFlowSprites);

  // (iv) 45,000 True 1:1 Deep-Field Miniature Galaxies (Angular-Floor Clamped -> ALWAYS Visible & Crisp!)
  const fgMaxCount = IS_MOBILE ? 24_000 : 45_000;
  const fgPos = new Float32Array(fgMaxCount * 3), fgCol = new Float32Array(fgMaxCount * 3), fgData = new Float32Array(fgMaxCount * 4);
  const rngFG = makeRng(202630150);
  const heroVecs = HERO_GALAXIES.map((h) => ({ p: new THREE.Vector3(...h.pos), pad: Math.max(h.r * 14, 1.4) }));
  let fgMade = 0, fgAtt = 0;
  while (fgMade < fgMaxCount && fgAtt < fgMaxCount * 3) {
    fgAtt++;
    const tier = rngFG();
    let r, galDia;
    if (tier < 0.28) {
      r = 4.5 + Math.pow(rngFG(), 0.78) * 580;
      galDia = 0.065 + rngFG() * 0.175;
    } else if (tier < 0.62) {
      r = 580 + Math.pow(rngFG(), 0.82) * 8200;
      galDia = 0.12 + rngFG() * 0.35;
    } else {
      r = 8800 + Math.pow(rngFG(), 0.85) * 35_200;
      galDia = 0.25 + rngFG() * 0.95;
    }
    const th = rngFG() * Math.PI * 2, ph = Math.acos(2 * rngFG() - 1);
    qTmp.set(r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(th));
    if (qTmp.distanceTo(lanVoid) < 62 || inAnyCosmicVoid(qTmp, 0.94)) continue;
    let nearHero = false;
    for (let h = 0; h < heroVecs.length; h++) {
      if (qTmp.distanceTo(heroVecs[h].p) < heroVecs[h].pad) { nearHero = true; break; }
    }
    if (nearHero) continue;

    const zS = Math.min(r / 44_000, 1.0);
    fgPos[fgMade * 3] = qTmp.x; fgPos[fgMade * 3 + 1] = qTmp.y; fgPos[fgMade * 3 + 2] = qTmp.z;
    const tPick = rngFG();
    const tile = tPick < 0.38 ? 0 : tPick < 0.64 ? 1 : tPick < 0.86 ? 2 : 3;
    fgCol[fgMade * 3] = tile === 2 ? 1.0 : 0.76; fgCol[fgMade * 3 + 1] = tile === 2 ? 0.82 : 0.88; fgCol[fgMade * 3 + 2] = tile === 2 ? 0.52 : 1.0;
    fgData[fgMade * 4] = galDia;
    fgData[fgMade * 4 + 1] = zS; fgData[fgMade * 4 + 2] = rngFG(); fgData[fgMade * 4 + 3] = tile;
    fgMade++;
  }
  const uFieldGalOpacity = uniform(0.84);
  const fieldGalSprites = new THREE.Sprite(createFieldGalaxyTSLMaterial(
    textures.galaxyAtlas,
    new THREE.InstancedBufferAttribute(fgPos.subarray(0, fgMade * 3), 3),
    new THREE.InstancedBufferAttribute(fgCol.subarray(0, fgMade * 3), 3),
    new THREE.InstancedBufferAttribute(fgData.subarray(0, fgMade * 4), 4),
    uFieldGalOpacity, uCamCosmicPos, 0.0020
  ));
  fieldGalSprites.count = Math.round(fgMade * QUALITY_PROFILES.balanced.ratio);
  fieldGalSprites.frustumCulled = false; fieldGalSprites.renderOrder = -12;
  cosmicWorldGroup.add(fieldGalSprites);

  // (v) PRE-BAKED 3D VORONOI ILLUSTRISTNG COSMIC WEB VOLUMES (Data3DTexture + Optional 96^3 Upgrade!)
  const webVolSlot = createSafe3DTextureSlot(generateVoronoiWeb3DTexture(48, 4));
  const uWebLocalCam = uniform(new THREE.Vector3(0.1, 0.1, 0.2));
  const uWebLocalOpacity = uniform(0.0);
  const uWebVolLod = uniform(QUALITY_PROFILES.balanced.ratio);
  const WEB_LOCAL_RADIUS_MLY = 4_800;
  const webLocalMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 40, 28),
    createCosmicWebVolumeTSLMaterial(uWebLocalCam, uWebLocalOpacity, uWebVolLod, webVolSlot, 1.45, 0.06)
  );
  webLocalMesh.scale.setScalar(WEB_LOCAL_RADIUS_MLY);
  webLocalMesh.frustumCulled = false; webLocalMesh.renderOrder = -13; webLocalMesh.visible = false;
  cosmicWorldGroup.add(webLocalMesh);

  //     2) Full-Universe 93 Gly IllustrisTNG Volumetric Web (r = 46,200 Mly -> Planck CMB!)
  const uWebVolCamLocal = uniform(new THREE.Vector3(0.1, 0.1, 0.2));
  const uWebVolOpacity = uniform(0.0);
  const WEB_VOL_RADIUS_MLY = 46_200;
  const webVolMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.0, 44, 32),
    createCosmicWebVolumeTSLMaterial(uWebVolCamLocal, uWebVolOpacity, uWebVolLod, webVolSlot, 2.15, 0.022)
  );
  webVolMesh.scale.setScalar(WEB_VOL_RADIUS_MLY);
  webVolMesh.frustumCulled = false; webVolMesh.renderOrder = -14; webVolMesh.visible = false;
  cosmicWorldGroup.add(webVolMesh);

  // (vi) ESA Planck CMB Surface of Last Scattering (Exact True 1:1 r = 46,500 Mly -> 93.0 Gly Diameter!)
  const uCmbOpacity = uniform(0.0);
  const cmbShell = new THREE.Mesh(new THREE.SphereGeometry(46_500, 96, 64), createPlanckCmbTSLMaterial(uCmbOpacity));
  cmbShell.renderOrder = -18; cmbShell.visible = false;
  cosmicWorldGroup.add(cmbShell);
  const cmbRingPts = [];
  for (let s = 0; s <= 180; s++) { const a = (s / 180) * Math.PI * 2; cmbRingPts.push(new THREE.Vector3(Math.cos(a) * 46_800, 0, Math.sin(a) * 46_800)); }
  const cmbRing = new THREE.Line(new THREE.BufferGeometry().setFromPoints(cmbRingPts), new THREE.LineBasicMaterial({ color: 0x8a7968, transparent: true, opacity: 0.16, depthWrite: false }));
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

  // 5E. REAL SPACE-AGENCY BINARY SURVEY CONTAINERS (Cosmicflows-4 + ESA Gaia DR4/DR3 + High-Res 96^3 Web!)
  //     Run `python build_space_data.py` to generate ./data/*.bin -> Cosmi auto-detects & mounts them!
  const surveyStatus = { cf4Count: 0, gaiaCount: 0, webDim: 48, cf4FieldDim: 0 };
  const cf4Group = new THREE.Group();
  cosmicWorldGroup.add(cf4Group);
  const gaiaRealGroup = new THREE.Group();
  const uGaiaRealOpacity = uniform(0.92);
  gaiaGroup.add(gaiaRealGroup);

  async function loadBinarySpaceCatalogs(onLoaded) {
    // A. Cosmicflows-4 Real Measured Galaxies (./data/cf4_galaxies.bin)
    try {
      const res = await fetch('./data/cf4_galaxies.bin');
      if (res.ok) {
        const buf = await res.arrayBuffer();
        const view = new DataView(buf);
        const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
        if (magic === 'CF4B') {
          const count = view.getUint32(4, true);
          const pos = new Float32Array(count * 3);
          const col = new Float32Array(count * 3);
          const data = new Float32Array(count * 4);
          let off = 8;
          for (let i = 0; i < count; i++) {
            const x = view.getFloat32(off, true), y = view.getFloat32(off + 4, true), z = view.getFloat32(off + 8, true);
            const r = view.getUint8(off + 12) / 255, g = view.getUint8(off + 13) / 255, b = view.getUint8(off + 14) / 255;
            const morph = view.getUint8(off + 15) & 3;
            off += 16;
            pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
            col[i * 3] = r; col[i * 3 + 1] = g; col[i * 3 + 2] = b;
            const dMly = Math.hypot(x, y, z);
            data[i * 4] = 0.08 + Math.min(dMly * 0.0004, 0.35);
            data[i * 4 + 1] = Math.min(dMly / 44_000, 1.0);
            data[i * 4 + 2] = (i * 0.6180339) % 1.0;
            data[i * 4 + 3] = morph;
          }
          const uCf4Op = uniform(0.78);
          const cf4Sprites = new THREE.Sprite(createFieldGalaxyTSLMaterial(
            textures.galaxyAtlas,
            new THREE.InstancedBufferAttribute(pos, 3),
            new THREE.InstancedBufferAttribute(col, 3),
            new THREE.InstancedBufferAttribute(data, 4),
            uCf4Op, uCamCosmicPos, 0.0020
          ));
          cf4Sprites.count = count; cf4Sprites.frustumCulled = false;
          cf4Group.add(cf4Sprites);
          surveyStatus.cf4Count = count;
          if (onLoaded) onLoaded('cf4', count);
        }
      }
    } catch {}

    // B. ESA Gaia DR4 / DR3 Real Bright Stars (./data/gaia_stars.bin)
    try {
      const res = await fetch('./data/gaia_stars.bin');
      if (res.ok) {
        const buf = await res.arrayBuffer();
        const view = new DataView(buf);
        const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
        if (magic === 'GAIA') {
          const count = view.getUint32(4, true);
          const pos = new Float32Array(count * 3);
          const col = new Float32Array(count * 3);
          const sz  = new Float32Array(count);
          let off = 8;
          for (let i = 0; i < count; i++) {
            const x = view.getFloat32(off, true), y = view.getFloat32(off + 4, true), z = view.getFloat32(off + 8, true);
            const r = view.getUint8(off + 12) / 255, g = view.getUint8(off + 13) / 255, b = view.getUint8(off + 14) / 255;
            const lum = view.getUint8(off + 15) / 255;
            off += 16;
            // Convert J2000 Equatorial XYZ from gaia_stars.bin -> True Galactic (l, b) offset!
            const dBin = Math.hypot(x, y, z);
            if (dBin > 0.001) {
              const decB = Math.asin(Math.max(-1, Math.min(1, y / dBin))) * (180 / Math.PI);
              let raB = Math.atan2(-z, x) * (12 / Math.PI);
              if (raB < 0) raB += 24;
              const gOff = raDecDistToGalOffset(raB, decB, dBin);
              pos[i * 3] = gOff[0]; pos[i * 3 + 1] = gOff[1]; pos[i * 3 + 2] = gOff[2];
            }
            col[i * 3] = r; col[i * 3 + 1] = g; col[i * 3 + 2] = b;
            sz[i] = Math.max(0.22, Math.min(dBin * 0.016, 12.0)) * (0.35 + lum * 0.85);
          }
          const gaiaRealSprites = new THREE.Sprite(createStarSpriteTSLMaterial(
            new THREE.InstancedBufferAttribute(pos, 3),
            new THREE.InstancedBufferAttribute(col, 3),
            new THREE.InstancedBufferAttribute(sz, 1),
            { brightness: 1.35, uOpacity: uGaiaRealOpacity, pinpoint: true }
          ));
          gaiaRealSprites.count = count; gaiaRealSprites.frustumCulled = false;
          gaiaRealGroup.add(gaiaRealSprites);
          surveyStatus.gaiaCount = count;
          if (onLoaded) onLoaded('gaia', count);
        }
      }
    } catch {}

    // C. Optional Pre-Baked High-Res 96^3 Voronoi 3D Cosmic Web Volume (./data/cosmic_web_96.bin)
    try {
      const res = await fetch('./data/cosmic_web_96.bin');
      if (res.ok) {
        const buf = await res.arrayBuffer();
        const view = new DataView(buf);
        const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
        if (magic === 'WEB3') {
          const dim = view.getUint32(4, true);
          const voxels = new Uint8Array(buf, 8, dim * dim * dim * 4);
          const hiTex = new THREE.Data3DTexture(voxels, dim, dim, dim);
          hiTex.format = THREE.RGBAFormat; hiTex.type = THREE.UnsignedByteType;
          hiTex.minFilter = THREE.LinearFilter; hiTex.magFilter = THREE.LinearFilter;
          hiTex.wrapS = THREE.RepeatWrapping; hiTex.wrapT = THREE.RepeatWrapping; hiTex.wrapR = THREE.RepeatWrapping;
          hiTex.unpackAlignment = 1; hiTex.needsUpdate = true;
          webVolSlot.replace(hiTex);
          surveyStatus.webDim = dim;
          if (onLoaded) onLoaded('web3d', dim);
        }
      }
    } catch {}

    // D. Real Cosmicflows-4 64^3 3D FFT Poisson Gravity Field + Density Volume (./data/cf4_field_64.bin)
    try {
      const res = await fetch('./data/cf4_field_64.bin');
      if (res.ok) {
        const buf = await res.arrayBuffer();
        const view = new DataView(buf);
        const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
        if (magic === 'CF4F') {
          const dim = view.getUint32(4, true);
          const voxels = new Uint8Array(buf, 24, dim * dim * dim * 4);
          const hiField = new THREE.Data3DTexture(voxels, dim, dim, dim);
          hiField.format = THREE.RGBAFormat; hiField.type = THREE.UnsignedByteType;
          hiField.minFilter = THREE.LinearFilter; hiField.magFilter = THREE.LinearFilter;
          hiField.wrapS = THREE.ClampToEdgeWrapping; hiField.wrapT = THREE.ClampToEdgeWrapping; hiField.wrapR = THREE.ClampToEdgeWrapping;
          hiField.unpackAlignment = 1; hiField.needsUpdate = true;
          cf4FieldSlot.replace(hiField);
          surveyStatus.cf4FieldDim = dim;
          if (onLoaded) onLoaded('cf4field', dim);
        }
      }
    } catch {}
  }

  const estimatedVramMb = IS_MOBILE ? 92 : 184;

  return {
    frames, bgGroup, orbitLinesGroup, constellationLines, asteroidBelt, kuiperBelt, oortCloud, uOortOpacity, radioBubble, localBubbleMesh, uLocalBubbleOp, ismGroup, haloStreamsMesh, uMoonPos, uMoonRad, uJupMoons, triggerBlackHoleFeed, updateBlackHoleFeed, tdeState, uBhFeedFlare,
    mwDiskMesh, mwBulge3D, mwDustLanes, mwGreatRift, laniakeaGroup, lanVolMesh, mwHomeDot, cosmicWebGroup, webLocalMesh, webVolMesh, fieldGalSprites, cmbShell, cmbRing, cosmicWorldGroup,
    uSunPos, uSaturnPos, uMwStarOpacity, uGaiaRealOpacity, uBhCamLocal, uBhSpin, uBhCinematic, uSkyGalOpacity, uFieldGalOpacity, uCmbOpacity, uCamCosmicPos,
    uWebLocalCam, uWebLocalOpacity, uWebVolCamLocal, uWebVolOpacity, uWebVolLod, uLanDt, uLanVolCamLocal, uLanVolOpacity,
    computeLanInit, computeLanUpdate, lanComputeSprites, cf4Group, gaiaRealGroup, surveyStatus, loadBinarySpaceCatalogs,
    bhMesh, bhGroup, galGroup, mwSprites, mwMaxCount, webSprites, wMaxCount, fgMade,
    siriusBPivot, ojSecondaryGroup, bhCompanionGroup, heroGalMeshes, exoPlanetOrbits, landmarkStarRigList, volumetricNebulaList, cometTailPivot,
    LAN_VOL_RADIUS_MLY, lanCenter, WEB_LOCAL_RADIUS_MLY, WEB_VOL_RADIUS_MLY, estimatedVramMb, applyBlackHolePreset, userLaniakeaOn: true, userWebVolOn: true, userCmbOn: true,
    getActiveBh: () => BLACK_HOLE_CATALOG[activeBhKey],
    applyParticleQuality(profile) {
      mwSprites.count = Math.round(mwMaxCount * profile.ratio);
      webSprites.count = Math.round(wMaxCount * profile.ratio);
      fieldGalSprites.count = Math.round(fgMade * profile.ratio);
      lanComputeSprites.count = Math.round(lanComputeCount * profile.ratio);
      uWebVolLod.value = profile.ratio;
      const iters = profile.ratio < 0.6 ? 48 : profile.ratio < 0.9 ? (IS_MOBILE ? 56 : 68) : (IS_MOBILE ? 80 : 96);
      uBhIterations.value = iters;
      uBhStepSize.value = profile.ratio < 0.6 ? 0.0118 : profile.ratio < 0.9 ? (IS_MOBILE ? 0.0102 : 0.0092) : 0.0078;
    },
    updateSolarPositions(dt, timeScaleDaysPerSec, orreryMode) {
      daysSinceJ2000 += dt * timeScaleDaysPerSec;
      frames.solar.bodies.get('sun').pos.set(0, 0, 0);
      for (const body of frames.solar.bodies.values()) {
        if (body.id === 'sun') { body.spinMesh.rotation.y += dt * body.spin; continue; }
        if (body.spinMesh) body.spinMesh.rotation.y += dt * body.spin;
        if (body.isComet) {
          body.angle += dt * 0.002 * Math.min(Math.max(timeScaleDaysPerSec, 0.2), 10);
          const rKm = orreryMode ? 1.45e8 : body.au * KM_PER_AU;
          body.pos.set(Math.cos(body.angle) * rKm, rKm * 0.14, Math.sin(body.angle) * rKm);
          if (cometTailPivot) {
            _cometDir.set(body.pos.x, body.pos.y, body.pos.z).normalize();
            cometTailPivot.quaternion.setFromUnitVectors(_zUnit, _cometDir);
          }
          continue;
        }
        if (body.parent) {
          body.angle += (dt * timeScaleDaysPerSec / body.periodDays) * Math.PI * 2;
          const p = frames.solar.bodies.get(body.parent), r = orreryMode ? body.orbitKm * 12 : body.orbitKm;
          const inclRad = ((body.incl || 0) * Math.PI) / 180;
          body.pos.set(
            p.pos.x + Math.cos(body.angle) * r,
            p.pos.y + Math.sin(body.angle) * Math.sin(inclRad) * r,
            p.pos.z + Math.sin(body.angle) * Math.cos(inclRad) * r
          );
        } else {
          const p3 = solveKeplerPosKm(body, daysSinceJ2000, orreryMode);
          body.pos.set(p3[0], p3[1], p3[2]);
        }
      }
      const mScale = orreryMode ? 28.0 : 1.0;
      uSaturnScale.value = orreryMode ? 85.0 : 1.0;
      uMoonRad.value = 1_737.4 * mScale;
      for (let k = 0; k < uJupMoons.length; k++) uJupMoons[k].uRad.value = uJupMoons[k].baseR * mScale;
      for (const body of frames.solar.bodies.values()) {
        body.group.scale.setScalar(orreryMode ? (body.id === 'sun' ? 6.5 : body.parent ? 28 : body.radiusKm < 10_000 ? 320 : 85) : 1);
      }
      for (const line of orbitLinesGroup.children) {
        const au = line.userData.baseAu;
        line.scale.setScalar(orreryMode ? ((15_000_000 + Math.pow(au, 0.52) * 58_000_000) / (au * KM_PER_AU)) : 1);
      }
      asteroidBelt.visible = !orreryMode;
      kuiperBelt.visible = !orreryMode;
      oortCloud.visible = !orreryMode;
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
    if (frameName === 'galactic') {
      if (body.isStar) return { min: body.radius * 0.72, max: 350_000 };
      if (body.neb) return { min: body.radius * 0.25, max: 350_000 };
      return { min: 40, max: 350_000 };
    }
    if (frameName === 'blackhole') return { min: 0.34, max: 5.5 };
    return { min: 0.004, max: 118_000 }; // Continuous 1:1 cosmic volume (4,000 ly -> 118 Gly!)
  }

  setFrame(frameName, bodyId, altitude = null, instant = false) {
    // Route legacy 'stellar' / 'nebula' jumps seamlessly into the Unified Real 3D Milky Way!
    if (frameName === 'stellar' || frameName === 'nebula') frameName = 'galactic';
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
      : frameName === 'galactic' ? (
        body.isStar ? body.radius * 2.9
        : body.neb ? body.radius * 1.95
        : body.id === 'milkyway' ? 95_000 : 850
      )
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
      : (body.neb || (this.activeFrame === 'cosmic' && (body.id === 'cmb' || body.id === 'web'))) ? 0 : (body.radius || 0);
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
      const exitAlt = bh.hostFrame === 'galactic' ? (bh.hostId === 'solar_neighborhood' ? 850 : 3_800) : Math.max((this.universe.frames.cosmic.bodies.get(bh.hostId)?.radius || 0.08) * 2.4, 0.14);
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

    // Dynamic near-plane clamping for crisp Reversed-Z precision from 0.05 ly stars to 118 Gly!
    if (this.activeFrame === 'solar' || this.activeFrame === 'galactic' || this.activeFrame === 'cosmic') {
      const minN = this.activeFrame === 'solar' ? 0.1 : this.activeFrame === 'galactic' ? 0.0004 : 0.002;
      const maxN = this.activeFrame === 'solar' ? 250 : this.activeFrame === 'galactic' ? 120 : 350;
      const desiredNear = Math.max(minN, Math.min(maxN, this.altitude * 0.006));
      if (Math.abs(this.camera.near - desiredNear) / this.camera.near > 0.45) {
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
      uBgMwOpacity.value = 0.92;
      this.universe.orbitLinesGroup.position.set(-cx, -cy, -cz);
      this.universe.asteroidBelt.position.set(-cx, -cy, -cz);
      this.universe.kuiperBelt.position.set(-cx, -cy, -cz);
      this.universe.oortCloud.position.set(-cx, -cy, -cz);
      const camSunAu = Math.hypot(cx, cy, cz) / KM_PER_AU;
      this.universe.uOortOpacity.value = THREE.MathUtils.smoothstep(camSunAu, 24.0, 120.0) * 0.72;
      this.universe.uSunPos.value.set(-cx, -cy, -cz);
      const sat = frame.bodies.get('saturn');
      this.universe.uSaturnPos.value.set(sat.pos.x - cx, sat.pos.y - cy, sat.pos.z - cz);
      const moonB = frame.bodies.get('moon');
      this.universe.uMoonPos.value.set(moonB.pos.x - cx, moonB.pos.y - cy, moonB.pos.z - cz);
      for (let k = 0; k < this.universe.uJupMoons.length; k++) {
        const jm = this.universe.uJupMoons[k], jb = frame.bodies.get(jm.id);
        jm.uPos.value.set(jb.pos.x - cx, jb.pos.y - cy, jb.pos.z - cz);
      }
    } else if (this.activeFrame === 'galactic') {
      // Counter-rotate camera position into `galGroup` local space so near-camera sprite fade NEVER drifts as the disk rotates!
      const ryG = -this.universe.galGroup.rotation.y;
      const cG = Math.cos(ryG), sG = Math.sin(ryG);
      uCamGalPos.value.set(cx * cG + cz * sG, cy, -cx * sG + cz * cG);
      const galDist = Math.hypot(cx, cy, cz);
      // Smoothly crossfade between macro 1024px Milky Way disk (for galactic overview) and pixel-free All-Sky Milky Way dome!
      // Always stays faded out when camera is inside the disk plane (|cy| < 3.5 kly & r < 56 kly) -> ZERO stretched texels!
      const aboveDisk = Math.abs(cy);
      const outOfDisk = Math.max(THREE.MathUtils.smoothstep(aboveDisk, 3_500, 15_000), THREE.MathUtils.smoothstep(galDist, 54_000, 76_000));
      const macroVis = (body.isStar || body.neb || body.id === 'solar_neighborhood')
        ? THREE.MathUtils.smoothstep(this.altitude, 6_500, 22_000) * outOfDisk
        : outOfDisk;
      uMwMacroOpacity.value = macroVis;
      uBgMwOpacity.value = 1.0 - macroVis * 0.88;
      this.universe.mwDiskMesh.visible = macroVis > 0.01;
      this.universe.mwBulge3D.visible = macroVis > 0.01;
      this.universe.mwGreatRift.visible = this.universe.mwDustLanes.visible && macroVis > 0.01;
      this.universe.uMwStarOpacity.value = THREE.MathUtils.lerp(0.52, 0.24, THREE.MathUtils.smoothstep(galDist, 55_000, 175_000)) * Math.max(macroVis, 0.22);
      // Fade 45k local Gaia stars out smoothly when viewing the full Milky Way so Sol doesn't form an overbright blob!
      const solBody = frame.bodies.get('solar_neighborhood');
      const distSol = solBody ? this.cameraPos.distanceTo(solBody.pos) : 99_999;
      this.universe.uGaiaRealOpacity.value = THREE.MathUtils.lerp(0.92, 0.0, THREE.MathUtils.smoothstep(distSol, 3_500, 16_000));
      this.universe.ismGroup.position.set(-cx, -cy, -cz);
      this.universe.uLocalBubbleOp.value = 1.0 - THREE.MathUtils.smoothstep(distSol, 900, 4_200);
      // Cull distant landmark star rigs when viewing the full Milky Way (~30 fewer draw calls!)
      for (const st of this.universe.landmarkStarRigList) {
        const dSt = this.cameraPos.distanceTo(st.pos);
        st.group.visible = dSt < 1_400 || this.targetId === st.id;
      }
      // Update each True 3D Ray-Marched Volumetric Nebula & its embedded stars inside the Milky Way!
      for (const nb of this.universe.volumetricNebulaList) {
        const dNeb = this.cameraPos.distanceTo(nb.pos);
        const maxVis = Math.max(nb.radius * 90, 900);
        const op = 1.0 - THREE.MathUtils.smoothstep(dNeb, maxVis * 0.45, maxVis);
        const vis = op > 0.005;
        nb.group.visible = vis;
        if (vis) {
          const invRN = 1.0 / nb.radius;
          nb.uCamLocal.value.set((cx - nb.pos.x) * invRN, (cy - nb.pos.y) * invRN, (cz - nb.pos.z) * invRN);
          nb.uOpacity.value = op;
        }
      }
    } else if (this.activeFrame === 'blackhole') {
      uBgMwOpacity.value = 0.55;
      // Transform camera into the tilted black hole's exact local unit-sphere space!
      this._invQuat.copy(this.universe.bhMesh.quaternion).invert();
      this._tmpCam.set(cx, cy, cz).applyQuaternion(this._invQuat);
      this.universe.uBhCamLocal.value.copy(this._tmpCam);
    } else if (this.activeFrame === 'cosmic') {
      const camRadSky = Math.hypot(cx, cy, cz);
      uBgMwOpacity.value = 1.0 - THREE.MathUtils.smoothstep(camRadSky, 2.0, 22.0);
      this.universe.cosmicWorldGroup.position.set(-cx, -cy, -cz);
      // Feed exact 64-bit camera position (Mly) into Angular-Floor Field Galaxies & Volumetric Web!
      this.universe.uCamCosmicPos.value.set(cx, cy, cz);
      const invLocalR = 1.0 / this.universe.WEB_LOCAL_RADIUS_MLY;
      this.universe.uWebLocalCam.value.set(cx * invLocalR, cy * invLocalR, cz * invLocalR);
      const invR = 1.0 / this.universe.WEB_VOL_RADIUS_MLY;
      this.universe.uWebVolCamLocal.value.set(cx * invR, cy * invR, cz * invR);

      // Strict True 1:1 Scale-Aware Crossfading -> Pitch-black sky + crisp small galaxies behind every galaxy!
      const camRadMly = Math.hypot(cx, cy, cz);
      const isWebTarget = ['quipu', 'sloanwall', 'hcbwall', 'web', 'cmb', 'momz14'].includes(this.targetId);
      const showWebNodes = (camRadMly > 240) || isWebTarget;
      this.universe.cosmicWebGroup.visible = showWebNodes;

      // Dual-Scale IllustrisTNG Volumetric Web:
      // 1) Local Supercluster Web (140 Mly -> 8,500 Mly) so Laniakea, Quipu & Sloan sit inside a rich living web!
      const locIn = THREE.MathUtils.smoothstep(camRadMly, 140, 520);
      const locOut = 1.0 - THREE.MathUtils.smoothstep(camRadMly, 4800, 10500);
      const locFade = Math.max(locIn * locOut, (this.targetId === 'quipu' || this.targetId === 'sloanwall' || this.targetId === 'laniakea') ? 0.78 : 0.0);
      this.universe.uWebLocalOpacity.value = this.universe.userWebVolOn ? (0.96 * locFade) : 0.0;
      this.universe.webLocalMesh.visible = this.universe.userWebVolOn && locFade > 0.005;

      // 2) Full Universe 93 Gly Volumetric Web (550 Mly -> 118 Gly!)
      const fullFade = Math.max(THREE.MathUtils.smoothstep(camRadMly, 550, 2200), (this.targetId === 'web' || this.targetId === 'cmb') ? 0.96 : 0.0);
      this.universe.uWebVolOpacity.value = this.universe.userWebVolOn ? (0.96 * fullFade) : 0.0;
      this.universe.webVolMesh.visible = this.universe.userWebVolOn && fullFade > 0.005;

      // Laniakea Supercluster (Pomarede 3D Density Volume + RK2 Silk Streamlines + Live Compute Flow)
      const lanInRange = (camRadMly > 28 && camRadMly < 12_000) || this.targetId === 'laniakea';
      this.universe.laniakeaGroup.visible = this.universe.userLaniakeaOn && lanInRange;
      if (this.universe.laniakeaGroup.visible) {
        const lc = this.universe.lanCenter;
        const invLanR = 1.0 / this.universe.LAN_VOL_RADIUS_MLY;
        this.universe.uLanVolCamLocal.value.set((cx - lc.x) * invLanR, (cy - lc.y) * invLanR, (cz - lc.z) * invLanR);
        const volFade = (1.0 - THREE.MathUtils.smoothstep(camRadMly, 1800, 6500));
        this.universe.uLanVolOpacity.value = 0.85 * Math.max(volFade, this.targetId === 'laniakea' ? 0.85 : 0.0);
        this.universe.lanVolMesh.visible = this.universe.uLanVolOpacity.value > 0.01;
        this.universe.mwHomeDot.visible = (camRadMly > 140 && camRadMly < 4_500) || this.targetId === 'laniakea';
      }

      // 93 Gly Planck CMB Shell stays 100% INVISIBLE below 14 Gly so galaxy backgrounds are pure pitch black!
      const cmbFade = this.targetId === 'cmb' ? 1.0 : THREE.MathUtils.smoothstep(camRadMly, 14_000, 34_000);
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
  let gpuTraaErrorCount = 0, traaEnabled = false;
  if (gpuDevice && typeof gpuDevice.addEventListener === 'function') {
    gpuDevice.addEventListener('uncapturederror', (ev) => {
      console.warn('WebGPU uncaptured error:', ev.error?.message || ev.error);
      if (traaEnabled && ++gpuTraaErrorCount >= 1) {
        setTraaEnabled(false);
        if (typeof syncTraaButton === 'function') syncTraaButton();
        if (typeof showToast === 'function') showToast('DRIVER TRAA FALLBACK → STANDARD AA');
      }
    });
  }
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
  universe.updateSolarPositions(0, 0, false);
  const controller = new MultiScaleController(camera, renderer.domElement, universe);

  // WebGPU HDR Post-Processing: RenderPipeline + BloomNode + Leak-Free Native Three.js r187 TRAA!
  let renderPipeline = null, activePass = null, activeBloom = null, traaNode = null;
  const bloomCfg = { s: 0.18, r: 0.24, t: 0.45 };
  try {
    const PipelineCtor = THREE.RenderPipeline || THREE.PostProcessing;
    if (PipelineCtor) renderPipeline = new PipelineCtor(renderer);
  } catch (e) {
    console.warn('RenderPipeline unavailable, falling back to direct render:', e);
    renderPipeline = null;
  }

  function disposePipelineNodes() {
    if (traaNode) {
      try { if (typeof traaNode.clearViewOffset === 'function') traaNode.clearViewOffset(); } catch {}
      try { traaNode.dispose(); } catch {}
      traaNode = null;
    }
    if (activeBloom) { try { activeBloom.dispose(); } catch {} activeBloom = null; }
    if (activePass) { try { activePass.dispose(); } catch {} activePass = null; }
  }

  function buildStandardPipeline() {
    if (!renderPipeline) return false;
    disposePipelineNodes();
    camera.clearViewOffset(); camera.updateProjectionMatrix();
    activePass = pass(scene, camera);
    const colNode = activePass.getTextureNode('output');
    activeBloom = bloom(colNode, bloomCfg.s, bloomCfg.r, bloomCfg.t);
    renderPipeline.outputNode = colNode.add(activeBloom);
    renderPipeline.needsUpdate = true;
    traaEnabled = false;
    return true;
  }

  function setTraaEnabled(on) {
    if (!renderPipeline) return false;
    if (!on || !isWebGPU) {
      buildStandardPipeline();
      return false;
    }
    try {
      disposePipelineNodes();
      // Dedicated single non-MSAA MRT pass for native Three.js r187 WebGPU TRAA (zero dual-pass VRAM leak!)
      activePass = pass(scene, camera, { samples: 0 });
      activePass.setMRT(mrt({ output, velocity }));
      const colNode = activePass.getTextureNode('output');
      traaNode = traa(colNode, activePass.getTextureNode('depth'), activePass.getTextureNode('velocity'), camera);
      activeBloom = bloom(traaNode, bloomCfg.s, bloomCfg.r, bloomCfg.t);
      renderPipeline.outputNode = traaNode.add(activeBloom);
      renderPipeline.needsUpdate = true;
      traaEnabled = true;
      return true;
    } catch (e) {
      console.warn('TRAA unavailable on this adapter:', e);
      buildStandardPipeline();
      return false;
    }
  }

  // Real TRAA history flush on instant camera cuts / frame jumps (stock TRAANode has no clearHistory()!)
  function resetTraaHistory() {
    if (!traaEnabled || !renderPipeline) return;
    setTraaEnabled(true);
  }

  function syncBloomForFrame(fr) {
    bloomCfg.s = fr === 'blackhole' ? 0.34 : fr === 'solar' ? 0.18 : 0.16;
    bloomCfg.r = fr === 'blackhole' ? 0.28 : fr === 'solar' ? 0.24 : 0.28;
    bloomCfg.t = fr === 'blackhole' ? 0.08 : fr === 'solar' ? 0.45 : 0.46;
    if (activeBloom) {
      activeBloom.strength.value = bloomCfg.s;
      activeBloom.radius.value = bloomCfg.r;
      activeBloom.threshold.value = bloomCfg.t;
    }
  }
  syncBloomForFrame('solar');
  if (renderPipeline) {
    if (isWebGPU) setTraaEnabled(true);
    else buildStandardPipeline();
  }

  let lanComputeReady = false;
  if (isWebGPU && typeof renderer.compute === 'function') {
    try {
      renderer.compute(universe.computeLanInit);
      lanComputeReady = true;
    } catch (e) {
      console.warn('WebGPU compute fallback:', e);
      universe.lanComputeSprites.visible = false;
    }
  } else {
    universe.lanComputeSprites.visible = false;
  }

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
    const curBody = universe.frames[controller.activeFrame]?.bodies.get(controller.targetId);
    const galTitle = curBody?.isStar ? 'Milky Way • 3D Star' : curBody?.neb ? 'Milky Way • 3D Nebula' : 'Milky Way 1:1';
    const title = { solar: 'Solar 1:1', galactic: galTitle, blackhole: 'Relativistic Kerr', cosmic: '1:1 Extragalactic → 93 Gly' }[controller.activeFrame] || 'Cosmi 1:1';
    const st = universe.surveyStatus;
    const extra = [
      st.cf4Count > 0 ? `<span class="badge gpu">CF4 ${(st.cf4Count / 1000).toFixed(0)}k</span>` : '',
      st.cf4FieldDim > 0 ? `<span class="badge gpu">∇Φ ${st.cf4FieldDim}³</span>` : '',
      st.gaiaCount > 0 ? `<span class="badge rz">GAIA ${(st.gaiaCount / 1000).toFixed(0)}k</span>` : '',
      `<span class="badge hdr">${st.webDim}³ 3D WEB</span>`,
    ].join('');
    badgesEl.innerHTML = `<span class="badge ${isWebGPU ? 'gpu' : 'gl'}">${isWebGPU ? 'WebGPU' : 'WebGL 2'}</span><span class="badge rz">${renderer.reversedDepthBuffer ? 'Rev-Z' : 'Std-Z'}</span><span class="badge frame">${title}</span>${extra}`;
  }
  renderBadges();
  universe.loadBinarySpaceCatalogs((kind, val) => {
    renderBadges();
    if (kind === 'cf4') showToast(`LOADED REAL COSMICFLOWS-4 (${val.toLocaleString()} GALAXIES)`);
    else if (kind === 'gaia') showToast(`LOADED REAL ESA GAIA (${val.toLocaleString()} STARS)`);
    else if (kind === 'web3d') showToast(`UPGRADED 3D VORONOI COSMIC WEB (${val}³)`);
    else if (kind === 'cf4field') showToast(`LOADED REAL CF4 GRAVITY FIELD (∇Φ ${val}³)`);
  });
  controller.onFrameChange = (fr, name, changed) => { applyDpr(fr); syncBloomForFrame(fr); if (changed || fr === 'blackhole') resetTraaHistory(); renderBadges(); if (changed || fr === 'blackhole') showToast(`TARGET → ${name.toUpperCase()}`); };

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
  addNav(navSolar, "Barnard's 4p", '5.96 ly', 'galactic', 'barnard');
  addNav(navSolar, 'TRAPPIST-1 7p', '40.7 ly', 'galactic', 'trappist1');
  addNav(navSolar, 'Beta Pictoris', '63.4 ly', 'galactic', 'betapic');

  const navStars = document.getElementById('nav-stars');
  for (const s of LANDMARK_STARS) if (!['barnard', 'trappist1', 'betapic'].includes(s.id)) addNav(navStars, s.name.split(' ')[0], s.dist, 'galactic', s.id);
  for (const n of NEBULA_CATALOG) addNav(navStars, n.name.split(' ')[0], n.dist, 'galactic', n.id);

  const navBh = document.getElementById('nav-bh');
  for (const bh of Object.values(BLACK_HOLE_CATALOG)) addNav(navBh, bh.name, bh.mass, 'blackhole', bh.id);

  const navGal = document.getElementById('nav-galaxies');
  addNav(navGal, 'ESA Gaia 3D Constellations', '1,300 ly', 'galactic', 'solar_neighborhood');
  addNav(navGal, 'Milky Way (1024px Disk + Dust)', '105,700 ly', 'galactic', 'milkyway');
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
    universe.uSkyGalOpacity.value = m === 1 ? 0.82 : (m === 0 ? 0.28 : 0.42);
    universe.uFieldGalOpacity.value = m === 1 ? 1.00 : (m === 0 ? 0.84 : 0.78);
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
  const feedBhBtn = document.getElementById('feedBhBtn');
  function launchFeedEvent() {
    if (controller.activeFrame !== 'blackhole') {
      controller.setFrame('blackhole', 'sgra', 1.95, true);
      renderBadges();
    }
    const starLabel = universe.triggerBlackHoleFeed();
    showToast(`TDE LAUNCHED: FEEDING ${starLabel.toUpperCase()} → ${universe.getActiveBh().name.toUpperCase()}`);
  }
  if (feedBhBtn) feedBhBtn.addEventListener('click', launchFeedEvent);
  const drawerFeedBhBtn = document.getElementById('drawerFeedBhBtn');
  if (drawerFeedBhBtn) drawerFeedBhBtn.addEventListener('click', () => { drawer.classList.remove('open'); launchFeedEvent(); });

  let showMarkers = true;
  function bindToggle(id, getV, setV, onT, offT) {
    const el = document.getElementById(id);
    el.addEventListener('click', () => { const n = !getV(); setV(n); el.classList.toggle('active', n); if (onT) el.textContent = n ? onT : offT; });
  }
  bindToggle('optOrbits', () => universe.orbitLinesGroup.visible, (v) => { universe.orbitLinesGroup.visible = v; }, 'Orbits ON', 'Orbits OFF');
  bindToggle('optMarkers', () => showMarkers, (v) => { showMarkers = v; }, 'Labels ON', 'Labels OFF');
  bindToggle('optConstellations', () => universe.constellationLines.visible, (v) => { universe.constellationLines.visible = v; });
  bindToggle('optRadioBubble', () => universe.radioBubble.visible, (v) => { universe.radioBubble.visible = v; showToast(v ? '100-LY HUMAN RADIO BUBBLE ON' : 'RADIO BUBBLE OFF'); });
  bindToggle('optDustLanes', () => universe.mwDustLanes.visible, (v) => { universe.mwDustLanes.visible = v; universe.mwGreatRift.visible = v; }, 'MW Dust ON', 'MW Dust OFF');
  bindToggle('optIsmStreams', () => universe.ismGroup.visible, (v) => { universe.ismGroup.visible = v; universe.localBubbleMesh.visible = v; universe.haloStreamsMesh.visible = v; }, 'ISM & Streams', 'ISM OFF');
  bindToggle('optWatershed', () => universe.userLaniakeaOn, (v) => { universe.userLaniakeaOn = v; universe.laniakeaGroup.visible = v; }, 'Laniakea Flow', 'Laniakea OFF');
  bindToggle('optWebVol', () => universe.userWebVolOn, (v) => { universe.userWebVolOn = v; universe.webLocalMesh.visible = v; universe.webVolMesh.visible = v; }, '3D Web Foam', 'Foam OFF');
  bindToggle('optFieldGals', () => universe.fieldGalSprites.visible, (v) => { universe.fieldGalSprites.visible = v; }, '45k Sky Gals', 'Sky Gals OFF');
  bindToggle('optSurveyData', () => universe.cf4Group.visible, (v) => {
    universe.cf4Group.visible = v; universe.gaiaRealGroup.visible = v;
    const st = universe.surveyStatus;
    if (st.cf4Count === 0 && st.gaiaCount === 0) showToast('RUN build_space_data.py FOR CF4/GAIA .BIN');
    else showToast(v ? 'REAL SURVEY CATALOGS ON' : 'REAL SURVEY CATALOGS OFF');
  }, 'Real Surveys', 'Surveys OFF');
  bindToggle('optCmbShell', () => universe.userCmbOn, (v) => { universe.userCmbOn = v; universe.cmbShell.visible = v; universe.cmbRing.visible = v; }, '93 Gly CMB', 'CMB OFF');
  bindToggle('optBhCinematic', () => universe.uBhCinematic.value > 0.5, (v) => {
    universe.uBhCinematic.value = v ? 1.0 : 0.0;
    showToast(v ? 'BH: FULL RELATIVISTIC DOPPLER BEAMING' : 'BH: INTERSTELLAR BALANCED BEAMING');
  }, 'BH: Relativistic', 'BH: Interstellar');

  const optTraa = document.getElementById('optTraa');
  function syncTraaButton() {
    if (!optTraa) return;
    optTraa.classList.toggle('active', traaEnabled);
    optTraa.textContent = traaEnabled ? 'TRAA ON' : 'TRAA OFF';
  }
  syncTraaButton();
  if (optTraa) {
    optTraa.addEventListener('click', () => {
      const ok = setTraaEnabled(!traaEnabled);
      syncTraaButton();
      showToast(ok ? 'WEBGPU TEMPORAL AA (TRAA) ON' : (isWebGPU ? 'TRAA OFF' : 'TRAA REQUIRES WEBGPU'));
    });
  }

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
    } else if (controller.activeFrame === 'galactic') {
      universe.galGroup.rotation.y += dt * 0.00025;
      universe.siriusBPivot.rotation.y += dt * 0.45;
      for (const st of universe.landmarkStarRigList) st.spinMesh.rotation.y += dt * (st.id === 'vega' ? 0.35 : 0.06);
      for (const ep of universe.exoPlanetOrbits) {
        const a = uTime.value * ep.spd + ep.phase;
        ep.mesh.position.set(Math.cos(a) * ep.r, 0, Math.sin(a) * ep.r);
      }
    } else if (controller.activeFrame === 'cosmic') {
      for (const g of universe.heroGalMeshes) g.rotation.y += dt * 0.015;
      if (lanComputeReady && universe.laniakeaGroup.visible) {
        universe.uLanDt.value = dt;
        renderer.compute(universe.computeLanUpdate);
      }
    }

    controller.update(dt);

    if (controller.activeFrame === 'blackhole') {
      const camLoc = universe.uBhCamLocal.value;
      if (universe.ojSecondaryGroup.visible) {
        const a = uTime.value * 0.85, py = Math.sin(a * 2.0) * 0.42;
        const ox = Math.cos(a) * 0.68, oz = Math.sin(a) * 0.68;
        universe.ojSecondaryGroup.position.set(ox, py, oz);
        universe.ojSecondaryGroup.children[1].scale.setScalar(1.0 + Math.exp(-(py * py) * 18.0) * 1.85);
        const inFront = (ox * camLoc.x + py * camLoc.y + oz * camLoc.z) >= 0;
        const ord = inFront ? 8 : 2;
        universe.ojSecondaryGroup.children[0].renderOrder = ord;
        universe.ojSecondaryGroup.children[1].renderOrder = ord + 1;
      }
      const activeBh = universe.getActiveBh();
      if (activeBh && activeBh.companion && universe.bhCompanionGroup.visible) {
        const c = activeBh.companion;
        const a = uTime.value * c.spd;
        const cxC = Math.cos(a) * c.orbitR, cyC = Math.sin(a) * c.orbitR * c.incl, czC = Math.sin(a) * c.orbitR;
        universe.bhCompanionGroup.position.set(cxC, cyC, czC);
        const inFront = (cxC * camLoc.x + cyC * camLoc.y + czC * camLoc.z) >= 0;
        const ord = inFront ? 8 : 2;
        universe.bhCompanionGroup.children[0].renderOrder = ord;
        universe.bhCompanionGroup.children[1].renderOrder = ord + 1;
      }
      universe.updateBlackHoleFeed(dt, camLoc);
      if (activeBloom) {
        activeBloom.strength.value = bloomCfg.s + universe.tdeState.flare * 0.24;
      }
    }

    // Dynamic Spacecraft Camera Auto-Exposure: dims background stars near sunlit Earth/planets & Sun,
    // and lets the Milky Way & stars emerge naturally on the night side!
    let targetStarExp = 1.0;
    if (controller.activeFrame === 'solar') {
      const fSol = universe.frames.solar;
      const bAct = fSol.bodies.get(controller.targetId);
      const sunB = fSol.bodies.get('sun');
      const dSun = controller.cameraPos.distanceTo(sunB.pos);
      if (dSun < 2.2e7) {
        targetStarExp = THREE.MathUtils.lerp(0.10, 0.88, THREE.MathUtils.smoothstep(dSun, 1.4e6, 2.2e7));
      } else if (bAct && bAct.id !== 'sun') {
        const rBody = bAct.radiusKm * (controller.orreryMode ? bAct.group.scale.x : 1);
        const altBody = Math.max(0, controller.cameraPos.distanceTo(bAct.pos) - rBody);
        const prox = 1.0 - THREE.MathUtils.smoothstep(altBody, rBody * 0.4, rBody * 6.5);
        // Check whether camera is on the sunlit dayside or dark nightside of the planet!
        const cxRel = controller.cameraPos.x - bAct.pos.x, cyRel = controller.cameraPos.y - bAct.pos.y, czRel = controller.cameraPos.z - bAct.pos.z;
        const sxRel = sunB.pos.x - bAct.pos.x, syRel = sunB.pos.y - bAct.pos.y, szRel = sunB.pos.z - bAct.pos.z;
        const cLen = Math.hypot(cxRel, cyRel, czRel) || 1, sLen = Math.hypot(sxRel, syRel, szRel) || 1;
        const dayDot = (cxRel * sxRel + cyRel * syRel + czRel * szRel) / (cLen * sLen);
        const dayLit = THREE.MathUtils.smoothstep(dayDot, -0.18, 0.42);
        targetStarExp = 1.0 - prox * dayLit * 0.78;
      }
    }
    uStarAutoExp.value += (targetStarExp - uStarAutoExp.value) * (1 - Math.exp(-5.0 * dt));

    fpsFrames++; fpsTime += dt;
    if (fpsTime >= 0.6) {
      fps = Math.round(fpsFrames / fpsTime); fpsFrames = 0; fpsTime = 0;
      if (fps < 26 && (traaEnabled || thermalDprMultiplier > 0.72)) {
        lowFpsStreak++;
        if (lowFpsStreak >= 5) {
          if (traaEnabled) {
            setTraaEnabled(false); syncTraaButton(); lowFpsStreak = 0;
            showToast('THERMAL GUARD: TRAA OFF FOR SMOOTH FPS');
          } else {
            thermalDprMultiplier = Math.max(0.7, thermalDprMultiplier * 0.82); applyDpr(controller.activeFrame); lowFpsStreak = 0;
            showToast('THERMAL GUARD: SCALED RESOLUTION');
          }
        }
      } else lowFpsStreak = 0;
    }

    const fObj = universe.frames[controller.activeFrame];
    const activeBody = fObj.bodies.get(controller.targetId);
    const distCenter = controller.cameraPos.distanceTo(activeBody.pos);
    quickPortalBtn.style.display = 'none';
    zoomBhBtn.style.display = (activeBody.bhId && controller.activeFrame !== 'blackhole') ? 'inline-block' : 'none';
    if (feedBhBtn) feedBhBtn.style.display = controller.activeFrame === 'blackhole' ? 'inline-block' : 'none';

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
    } else if (controller.activeFrame === 'galactic') {
      spDist.textContent = fmtLy(distCenter); spZ.textContent = 'z = 0.000';
      if (activeBody.isStar) {
        telemetryEl.innerHTML = `Star: <b>${activeBody.name}</b><br>Class: <b>${activeBody.type}</b> <span class="muted">(${activeBody.tempK} K · ${activeBody.dist})</span><br>Location: <b>Real 3D Milky Way (J2000 Galactic)</b> | <b>${fps} FPS</b>`;
      } else if (activeBody.neb) {
        telemetryEl.innerHTML = `Nebula: <b>${activeBody.name}</b><br>Region: <b>${activeBody.sub}</b> <span class="muted">(${activeBody.dist})</span><br>Render: <b>True 3D Ray-Marched Data3DTexture + Dust</b> | <b>${fps} FPS</b>`;
      } else {
        telemetryEl.innerHTML = `Target: <b>${activeBody.name}</b><br>Distance: <b>${fmtLy(distCenter)}</b><br>Milky Way: <b>1024px Disk + 3D Great Rift + ${(universe.mwSprites.count / 1000).toFixed(0)}k Stars</b> | <b>${fps} FPS</b>`;
      }
    } else if (controller.activeFrame === 'blackhole') {
      const bh = universe.getActiveBh();
      const rg = distCenter / 0.052;
      const dil = 1.0 / Math.sqrt(Math.max(1.0 - 2.0 / Math.max(rg, 2.04), 0.005));
      spDist.textContent = `${rg.toFixed(1)} r_g`; spZ.textContent = `1h = ${dil.toFixed(2)}h`;
      const compTxt = bh.companion ? ` · Companion: <b>${bh.companion.label}</b>` : '';
      const tdeTxt = universe.tdeState.active ? `<b style="color:#fde047">TDE: ${universe.tdeState.phase}</b>` : `<b>Kerr Relativistic TSL + Lensed MW</b>`;
      telemetryEl.innerHTML = `${bh.dormant ? 'Dormant BH' : 'SMBH'}: <b>${bh.name}</b><br>Mass: <b>${bh.mass}</b> <span class="muted">(${bh.dist})</span>${compTxt}<br>Engine: ${tdeTxt} | <b>${fps} FPS</b>`;
    } else {
      const camRadMly = Math.hypot(controller.cameraPos.x, controller.cameraPos.y, controller.cameraPos.z);
      spDist.textContent = fmtMly(distCenter); spZ.textContent = approxRedshiftFromMly(Math.min(camRadMly, 46_500));
      telemetryEl.innerHTML = `Target: <b>${activeBody.name}</b><br>Distance: <b>${fmtMly(distCenter)}</b> <span class="muted">(Origin: ${fmtMly(camRadMly)})</span><br>Volume: <b>${universe.surveyStatus.webDim}³ 3D Voronoi Web + ${(universe.fieldGalSprites.count / 1000).toFixed(0)}k Gals</b> | <b>${fps} FPS</b>`;
    }

    // Update 2D Reticles (Scale-Aware!)
    const w = window.innerWidth, h = window.innerHeight;
    for (const [mKey, entry] of markerEls.entries()) {
      const [fKey, bId] = mKey.split(':');
      if (!showMarkers || fKey !== controller.activeFrame) { entry.el.style.display = 'none'; continue; }
      // Only show the active black hole's own label (NEVER show Sgr A* when viewing M87*, M31*, TON 618, etc.!)
      if (fKey === 'blackhole' && bId !== controller.targetId) { entry.el.style.display = 'none'; continue; }
      const b = fObj.bodies.get(bId);
      if (fKey === 'solar' && b.moon && controller.cameraPos.distanceTo(fObj.bodies.get(b.parent).pos) > 18_000_000) { entry.el.style.display = 'none'; continue; }
      const dist = controller.cameraPos.distanceTo(b.pos);
      const hideRadius = fKey === 'solar' ? (b.radiusKm * (controller.orreryMode ? b.group.scale.x : 1)) * 4.5 : (b.radius || 0.1) * 2.2;
      if (dist < hideRadius) { entry.el.style.display = 'none'; continue; }
      // Scale-tier reticle decluttering inside the Real 3D Milky Way (clean local vs galactic view!)
      if (fKey === 'galactic') {
        if (b.isStar && dist > 1_800 && controller.targetId !== b.id) { entry.el.style.display = 'none'; continue; }
        if (b.isStar && controller.targetId !== b.id && activeBody.isStar && dist > 220) { entry.el.style.display = 'none'; continue; }
        if (b.neb && dist > 26_000 && controller.targetId !== b.id) { entry.el.style.display = 'none'; continue; }
      }
      // Strict scale-tier reticle decluttering so labels NEVER stack over nearby galaxies!
      if (fKey === 'cosmic') {
        const camR = Math.hypot(controller.cameraPos.x, controller.cameraPos.y, controller.cameraPos.z);
        if (b.gal && b.r < 0.12 && dist > 180 && controller.targetId !== b.id) { entry.el.style.display = 'none'; continue; }
        if (b.gal && b.r < 0.25 && dist > 900 && controller.targetId !== b.id) { entry.el.style.display = 'none'; continue; }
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

    if (renderPipeline) {
      try {
        renderPipeline.render();
      } catch (err) {
        if (traaEnabled) {
          console.warn('TRAA runtime fallback:', err);
          setTraaEnabled(false); syncTraaButton();
          showToast('TRAA UNSUPPORTED ON DRIVER → STANDARD AA');
          renderPipeline.render();
        } else {
          throw err;
        }
      }
    } else renderer.render(scene, camera);
  });
}

init().catch((err) => {
  console.error('Cosmi WebGPU v4.4 failed:', err);
  document.getElementById('telemetry').innerHTML = '<b style="color:#f87171">Init Error:</b><br>' + (err?.message || String(err));
});
