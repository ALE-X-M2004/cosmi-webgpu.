// =============================================================================
// shaders.js — Cosmi WebGPU v2.0.1 (Bug-Audited) Pure TSL / WGSL Shader Suite
//   * 54-Step Factored Kerr-Schild Gargantua Ray-Marcher (Loop + Break, 0 noise in loop!)
//   * 16-Step 3D Volumetric IllustrisTNG Dual-Gyroid Cosmic Web Foam
//   * 2x2 Procedural Mini-Galaxy Atlas Field Sky (45,000+ Deep-Field Galaxies)
//   * 512x512 NASA/JPL Robert Hurt Milky Way Disk + Dark Dust Lanes
//   * 6 Spectral Modes: Optical, NIRCam, MIRI, X-Ray, Radio/EHT, Dark Matter
// =============================================================================
import * as THREE from 'three/webgpu';
import {
  uniform,
  texture,
  uv,
  color,
  mix,
  normalize,
  normalWorld,
  positionWorld,
  positionLocal,
  cameraPosition,
  dot,
  cross,
  length,
  sqrt,
  pow,
  max,
  min,
  abs,
  clamp,
  smoothstep,
  sin,
  cos,
  atan,
  exp,
  log,
  mod,
  fract,
  floor,
  float,
  vec2,
  vec3,
  vec4,
  Fn,
  If,
  Loop,
  Break,
  select,
  instancedBufferAttribute,
} from 'three/tsl';
import { hash2, IS_MOBILE } from './catalog.js';

export const uTime = uniform(0);
export const uSpectralMode = uniform(0); // 0=Optical, 1=NIRCam, 2=MIRI, 3=X-Ray, 4=Radio/EHT, 5=DarkMatter

// Safe WGSL helpers (never pow(negative) or reversed smoothstep!)
function safePow(b, e) {
  return pow(max(b, 0.0001), e);
}

// -----------------------------------------------------------------------------
// 1. MULTI-WAVELENGTH 6-BAND SPECTRAL FILTER (TSL)
// -----------------------------------------------------------------------------
export function applySpectralFilter(rgbNode, energyNode = float(0.28)) {
  const lum = dot(rgbNode, vec3(0.299, 0.587, 0.114));

  // 1: JWST NIRCam (crisp warm golden-amber lift + cyan highlight)
  const nirCol = mix(rgbNode, rgbNode.mul(vec3(1.14, 1.02, 0.86)).add(vec3(0.06, 0.04, 0.02).mul(energyNode)), 0.55);
  // 2: JWST MIRI (dusty amber-gold & crimson-magenta PAH glow)
  const mirCol = mix(
    mix(color(0x200412), color(0xd93818), clamp(lum.mul(1.4).add(energyNode.mul(0.5)), 0.0, 1.0)),
    color(0xffe08a),
    smoothstep(0.55, 1.25, lum.add(energyNode.mul(0.55)))
  );
  // 3: Chandra X-Ray (deep indigo -> electric cyan -> blazing white)
  const xrE = clamp(energyNode.mul(1.35).add(lum.mul(0.35)), 0.0, 1.5);
  const xrCol = mix(
    mix(color(0x040214), color(0x2563eb), clamp(xrE, 0.0, 1.0)),
    color(0x80f3ff),
    smoothstep(0.45, 1.15, xrE)
  );
  // 4: Radio / EHT 230 GHz (synchrotron burnt-orange -> fiery gold)
  const radE = clamp(lum.mul(1.15).add(energyNode.mul(0.65)), 0.0, 1.5);
  const radCol = mix(
    mix(color(0x140300), color(0xe64808), clamp(radE, 0.0, 1.0)),
    color(0xfff0a6),
    smoothstep(0.52, 1.18, radE)
  );
  // 5: Dark Matter / Euclid Lensing (desaturated ghostly lavender-violet)
  const dmCol = mix(vec3(lum.mul(0.26)), color(0x7c3aed).mul(lum.add(0.14)), 0.62);

  let out = select(uSpectralMode.greaterThan(0.5).and(uSpectralMode.lessThan(1.5)), nirCol, rgbNode);
  out = select(uSpectralMode.greaterThan(1.5).and(uSpectralMode.lessThan(2.5)), mirCol, out);
  out = select(uSpectralMode.greaterThan(2.5).and(uSpectralMode.lessThan(3.5)), xrCol, out);
  out = select(uSpectralMode.greaterThan(3.5).and(uSpectralMode.lessThan(4.5)), radCol, out);
  out = select(uSpectralMode.greaterThan(4.5), dmCol, out);
  return out;
}

// -----------------------------------------------------------------------------
// 2. FAST UNROLLED 2D & 3D PROCEDURAL NOISE (TSL — Zero Branches!)
// -----------------------------------------------------------------------------
function hash21TSL(p) {
  const q = fract(p.mul(vec2(123.34, 456.21)));
  const qq = q.add(dot(q, q.add(45.32)));
  return fract(qq.x.mul(qq.y));
}

function noise2DTSL(p) {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const a = hash21TSL(i);
  const b = hash21TSL(i.add(vec2(1.0, 0.0)));
  const c = hash21TSL(i.add(vec2(0.0, 1.0)));
  const d = hash21TSL(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

function fbm2DTSL(pIn) {
  const v1 = noise2DTSL(pIn).mul(0.54);
  const p2 = vec2(pIn.x.mul(0.80).sub(pIn.y.mul(0.60)), pIn.x.mul(0.60).add(pIn.y.mul(0.80))).mul(2.04).add(vec2(13.7, 29.3));
  const v2 = noise2DTSL(p2).mul(0.30);
  const p3 = vec2(p2.x.mul(0.80).sub(p2.y.mul(0.60)), p2.x.mul(0.60).add(p2.y.mul(0.80))).mul(2.06).add(vec2(7.1, 19.8));
  const v3 = noise2DTSL(p3).mul(0.16);
  return v1.add(v2).add(v3);
}

function trigNoise3D(p) {
  const n1 = sin(p.x.mul(3.1).add(cos(p.z.mul(2.8)))).mul(cos(p.y.mul(3.3)));
  const n2 = sin(p.x.mul(7.3).sub(p.y.mul(6.7)).add(uTime.mul(0.22))).mul(cos(p.z.mul(7.1))).mul(0.5);
  const n3 = sin(p.z.mul(15.2).add(p.y.mul(14.1)).sub(uTime.mul(0.38))).mul(cos(p.x.mul(16.0))).mul(0.25);
  return n1.add(n2).add(n3).mul(0.5).add(0.5);
}

// -----------------------------------------------------------------------------
// 3. PROCEDURAL CANVAS TEXTURES (PORTED DIRECTLY FROM COSMI-3D v22.1!)
//    * 512x512 Robert Hurt / ESA Gaia Photographic Milky Way Disk
//    * 256x256 2x2 Mini-Galaxy Sprite Atlas (Spiral, Edge-On, Elliptical, Irr)
//    * 192x192 2x2 Organic Molecular Dust Cloud Atlas
// -----------------------------------------------------------------------------
export function createTextures() {
  // A. Soft Star Glow
  const starCanvas = document.createElement('canvas');
  starCanvas.width = 64; starCanvas.height = 64;
  const sCtx = starCanvas.getContext('2d');
  const sGrad = sCtx.createRadialGradient(32, 32, 0, 32, 32, 32);
  sGrad.addColorStop(0.0, 'rgba(255,255,255,1.0)');
  sGrad.addColorStop(0.22, 'rgba(240,248,255,0.88)');
  sGrad.addColorStop(0.55, 'rgba(140,190,255,0.26)');
  sGrad.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  sCtx.fillStyle = sGrad; sCtx.fillRect(0, 0, 64, 64);

  // B. 2x2 Procedural Dust Atlas
  const atlasCanvas = document.createElement('canvas');
  atlasCanvas.width = 192; atlasCanvas.height = 192;
  const aCtx = atlasCanvas.getContext('2d');
  function paintTile(ox, oy, blobs) {
    aCtx.save(); aCtx.beginPath(); aCtx.rect(ox, oy, 96, 96); aCtx.clip();
    blobs.forEach((b) => {
      const g = aCtx.createRadialGradient(ox + b[0], oy + b[1], 1, ox + b[0], oy + b[1], b[2]);
      g.addColorStop(0.0, `rgba(255,255,255,${b[3]})`);
      g.addColorStop(0.55, `rgba(205,205,205,${b[3] * 0.42})`);
      g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
      aCtx.fillStyle = g; aCtx.fillRect(ox, oy, 96, 96);
    });
    aCtx.restore();
  }
  paintTile(0, 0, [[28,48,22,0.46],[42,44,26,0.56],[58,48,24,0.50],[72,54,18,0.36],[48,36,16,0.30],[52,58,16,0.28]]);
  paintTile(96, 0, [[48,48,30,0.68],[38,42,18,0.45],[58,52,18,0.44],[46,60,15,0.32],[50,34,15,0.34]]);
  paintTile(0, 96, [[34,62,22,0.52],[46,50,24,0.58],[58,38,20,0.48],[64,30,14,0.34],[30,52,15,0.30],[56,56,15,0.26]]);
  paintTile(96, 96, [[48,48,38,0.42],[34,38,22,0.28],[62,58,22,0.28],[62,36,18,0.24],[34,60,18,0.24]]);
  const dustAtlas = new THREE.CanvasTexture(atlasCanvas);
  dustAtlas.minFilter = THREE.LinearFilter; dustAtlas.magFilter = THREE.LinearFilter;

  // C. 256x256 2x2 Procedural Mini-Galaxy Sprite Atlas (4 Morphologies!)
  const galAtlasCanvas = document.createElement('canvas');
  galAtlasCanvas.width = 256; galAtlasCanvas.height = 256;
  const gaCtx = galAtlasCanvas.getContext('2d');

  // Tile 0 (Top-Left): Face-on 2-Arm Grand-Design Spiral
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(0, 0, 128, 128); gaCtx.clip(); gaCtx.translate(64, 64);
  const spHalo = gaCtx.createRadialGradient(0, 0, 2, 0, 0, 48);
  spHalo.addColorStop(0.0, 'rgba(255,244,218,0.95)');
  spHalo.addColorStop(0.20, 'rgba(255,222,170,0.62)');
  spHalo.addColorStop(0.48, 'rgba(145,192,255,0.22)');
  spHalo.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = spHalo; gaCtx.fillRect(-56, -56, 112, 112);
  for (let arm = 0; arm < 2; arm++) {
    const a0 = arm * Math.PI;
    for (let k = 0; k < 28; k++) {
      const t = k / 27, r = 6 + t * 38, th = a0 + t * 3.1;
      const px = Math.cos(th) * r, py = Math.sin(th) * r * 0.86, rad = 5.5 + (1 - t) * 4.5;
      const g = gaCtx.createRadialGradient(px, py, 0.5, px, py, rad);
      g.addColorStop(0.0, (k % 7 === 4) ? 'rgba(255,145,205,0.68)' : 'rgba(205,230,255,0.62)');
      g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
      gaCtx.fillStyle = g; gaCtx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
    }
  }
  const spCore = gaCtx.createRadialGradient(0, 0, 0, 0, 0, 14);
  spCore.addColorStop(0.0, 'rgba(255,252,240,1.0)');
  spCore.addColorStop(0.5, 'rgba(255,225,175,0.65)');
  spCore.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = spCore; gaCtx.fillRect(-16, -16, 32, 32);
  gaCtx.restore();

  // Tile 1 (Top-Right): Tilted Edge-On Disk Galaxy
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(128, 0, 128, 128); gaCtx.clip(); gaCtx.translate(192, 64);
  gaCtx.save(); gaCtx.scale(1.0, 0.24);
  const edgeDisk = gaCtx.createRadialGradient(0, 0, 2, 0, 0, 50);
  edgeDisk.addColorStop(0.0, 'rgba(255,244,220,0.95)');
  edgeDisk.addColorStop(0.32, 'rgba(215,228,255,0.68)');
  edgeDisk.addColorStop(0.68, 'rgba(130,178,255,0.28)');
  edgeDisk.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = edgeDisk; gaCtx.fillRect(-54, -54, 108, 108); gaCtx.restore();
  gaCtx.save(); gaCtx.scale(1.0, 0.62);
  const edgeBulge = gaCtx.createRadialGradient(0, 0, 0, 0, 0, 20);
  edgeBulge.addColorStop(0.0, 'rgba(255,250,234,1.0)');
  edgeBulge.addColorStop(0.45, 'rgba(255,216,158,0.62)');
  edgeBulge.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = edgeBulge; gaCtx.fillRect(-24, -24, 48, 48); gaCtx.restore();
  gaCtx.fillStyle = 'rgba(25,12,6,0.26)'; gaCtx.fillRect(-34, -1.4, 68, 2.8);
  gaCtx.restore();

  // Tile 2 (Bottom-Left): Golden-Amber Elliptical Spheroid
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(0, 128, 128, 128); gaCtx.clip(); gaCtx.translate(64, 192);
  gaCtx.scale(1.0, 0.78);
  const ellipGrad = gaCtx.createRadialGradient(0, 0, 1, 0, 0, 44);
  ellipGrad.addColorStop(0.0, 'rgba(255,250,232,1.0)');
  ellipGrad.addColorStop(0.22, 'rgba(255,228,176,0.78)');
  ellipGrad.addColorStop(0.52, 'rgba(255,196,125,0.30)');
  ellipGrad.addColorStop(0.82, 'rgba(220,155,95,0.08)');
  ellipGrad.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = ellipGrad; gaCtx.fillRect(-48, -48, 96, 96);
  gaCtx.restore();

  // Tile 3 (Bottom-Right): Clumpy Blue-Pink Dwarf Irregular
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(128, 128, 128, 128); gaCtx.clip(); gaCtx.translate(192, 192);
  [[0,0,26,'rgba(180,215,255,0.62)'],[-12,-5,16,'rgba(210,235,255,0.72)'],[13,6,15,'rgba(165,205,255,0.64)'],[-6,10,12,'rgba(255,135,195,0.62)'],[9,-9,11,'rgba(255,228,185,0.68)'],[-20,4,11,'rgba(140,185,255,0.42)'],[21,-2,10,'rgba(140,185,255,0.38)']].forEach((b) => {
    const g = gaCtx.createRadialGradient(b[0], b[1], 0.5, b[0], b[1], b[2]);
    g.addColorStop(0.0, b[3]); g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
    gaCtx.fillStyle = g; gaCtx.fillRect(b[0] - b[2], b[1] - b[2], b[2] * 2, b[2] * 2);
  });
  gaCtx.restore();
  const galaxyAtlas = new THREE.CanvasTexture(galAtlasCanvas);
  galaxyAtlas.colorSpace = THREE.SRGBColorSpace;
  galaxyAtlas.minFilter = THREE.LinearFilter; galaxyAtlas.magFilter = THREE.LinearFilter;

  // D. 512x512 NASA/JPL Robert Hurt & ESA Gaia Photographic Milky Way Disk!
  const mwCanvas = document.createElement('canvas');
  mwCanvas.width = 512; mwCanvas.height = 512;
  const mCtx = mwCanvas.getContext('2d');
  mCtx.translate(256, 256);
  let mwSeed = 13372026;
  function mwRng() { mwSeed = (mwSeed * 16807) % 2147483647; return (mwSeed - 1) / 2147483646; }

  const mwHalo = mCtx.createRadialGradient(0, 0, 10, 0, 0, 248);
  mwHalo.addColorStop(0.00, 'rgba(255,244,218,0.88)');
  mwHalo.addColorStop(0.14, 'rgba(255,222,168,0.58)');
  mwHalo.addColorStop(0.32, 'rgba(182,206,255,0.22)');
  mwHalo.addColorStop(0.64, 'rgba(105,152,235,0.08)');
  mwHalo.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  mCtx.fillStyle = mwHalo; mCtx.fillRect(-256, -256, 512, 512);

  const BAR_ANG = 0.47;
  mCtx.save(); mCtx.rotate(BAR_ANG); mCtx.scale(1.0, 0.36);
  const barGrad = mCtx.createRadialGradient(0, 0, 4, 0, 0, 92);
  barGrad.addColorStop(0.00, 'rgba(255,252,236,0.96)');
  barGrad.addColorStop(0.28, 'rgba(255,224,162,0.78)');
  barGrad.addColorStop(0.62, 'rgba(235,172,102,0.34)');
  barGrad.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  mCtx.fillStyle = barGrad; mCtx.fillRect(-105, -105, 210, 210); mCtx.restore();

  const mwArms = [
    { a0: BAR_ANG + 0.00,           twist: 4.15, major: true,  w: 1.08 },
    { a0: BAR_ANG + Math.PI,        twist: 4.15, major: true,  w: 1.08 },
    { a0: BAR_ANG + Math.PI * 0.52, twist: 4.25, major: false, w: 0.78 },
    { a0: BAR_ANG + Math.PI * 1.52, twist: 4.25, major: false, w: 0.78 },
  ];
  mwArms.forEach((arm) => {
    const steps = arm.major ? 90 : 72;
    for (let k = 0; k < steps; k++) {
      const t = k / (steps - 1), rNorm = 0.16 + t * 0.80, rPx = rNorm * 238;
      const ang = arm.a0 + arm.twist * Math.log(1.0 + rNorm * 3.45);
      const px = Math.cos(ang) * rPx, py = Math.sin(ang) * rPx;
      const rad = (11 + t * 22) * arm.w, alpha = (arm.major ? 0.30 : 0.19) * (1 - t * 0.52);
      const g = mCtx.createRadialGradient(px, py, 1, px, py, rad);
      if (t < 0.28) {
        g.addColorStop(0.0, `rgba(255,228,184,${alpha.toFixed(3)})`);
        g.addColorStop(0.55, `rgba(180,210,255,${(alpha * 0.45).toFixed(3)})`);
      } else {
        g.addColorStop(0.0, `rgba(170,212,255,${alpha.toFixed(3)})`);
        g.addColorStop(0.52, `rgba(110,166,255,${(alpha * 0.42).toFixed(3)})`);
      }
      g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
      mCtx.fillStyle = g; mCtx.fillRect(px - rad, py - rad, rad * 2, rad * 2);

      if (k % 5 === 2 && t > 0.12 && t < 0.88) {
        const hr = 4.5 + mwRng() * 5.5, ox = (mwRng() - 0.5) * rad * 0.5, oy = (mwRng() - 0.5) * rad * 0.5;
        const hg = mCtx.createRadialGradient(px + ox, py + oy, 0.5, px + ox, py + oy, hr);
        hg.addColorStop(0.0, `rgba(255,95,168,${arm.major ? 0.44 : 0.28})`);
        hg.addColorStop(1.0, 'rgba(0,0,0,0.0)');
        mCtx.fillStyle = hg; mCtx.fillRect(px + ox - hr, py + oy - hr, hr * 2, hr * 2);
      }
      if (arm.major && k % 11 === 5 && t > 0.22 && t < 0.78) {
        for (let sp = 1; sp <= 8; sp++) {
          const sf = sp / 8, sr = rPx + sf * 32, sa = ang + sf * 0.42;
          const sx = Math.cos(sa) * sr, sy = Math.sin(sa) * sr, sRad = 9 + sf * 7;
          const sg = mCtx.createRadialGradient(sx, sy, 0.5, sx, sy, sRad);
          sg.addColorStop(0.0, `rgba(155,200,255,${(0.14 * (1 - sf * 0.65)).toFixed(3)})`);
          sg.addColorStop(1.0, 'rgba(0,0,0,0.0)');
          mCtx.fillStyle = sg; mCtx.fillRect(sx - sRad, sy - sRad, sRad * 2, sRad * 2);
        }
      }
    }
  });
  // Orion-Cygnus Local Spur
  for (let os = 0; os < 28; os++) {
    const f = os / 27, rPx = (0.38 + f * 0.24) * 238, ang = -0.32 + f * 0.92;
    const px = Math.cos(ang) * rPx, py = Math.sin(ang) * rPx, rad = 11 + Math.sin(f * Math.PI) * 6;
    const og = mCtx.createRadialGradient(px, py, 1, px, py, rad);
    og.addColorStop(0.0, 'rgba(182,222,255,0.24)'); og.addColorStop(0.6, 'rgba(130,185,255,0.09)'); og.addColorStop(1.0, 'rgba(0,0,0,0.0)');
    mCtx.fillStyle = og; mCtx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }
  // Dark Inner-Edge Molecular Dust Rifts
  mCtx.save(); mCtx.globalCompositeOperation = 'source-atop';
  mwArms.forEach((arm) => {
    const steps = arm.major ? 78 : 56;
    for (let k = 0; k < steps; k++) {
      const t = k / (steps - 1), rNorm = 0.16 + t * 0.74, rPx = rNorm * 234;
      const ang = arm.a0 + arm.twist * Math.log(1.0 + rNorm * 3.45) - 0.14;
      const px = Math.cos(ang) * rPx + (mwRng() - 0.5) * 4, py = Math.sin(ang) * rPx + (mwRng() - 0.5) * 4;
      const dRad = (5.5 + t * 9.5) * arm.w, dOp = (arm.major ? 0.44 : 0.28) * (1 - t * 0.45);
      const dg = mCtx.createRadialGradient(px, py, 0.5, px, py, dRad);
      dg.addColorStop(0.0, `rgba(14,7,4,${dOp.toFixed(3)})`);
      dg.addColorStop(0.6, `rgba(26,13,8,${(dOp * 0.45).toFixed(3)})`);
      dg.addColorStop(1.0, 'rgba(0,0,0,0.0)');
      mCtx.fillStyle = dg; mCtx.fillRect(px - dRad, py - dRad, dRad * 2, dRad * 2);
    }
  });
  mCtx.restore();
  // Soft central cutout for Sgr A* core
  mCtx.save(); mCtx.globalCompositeOperation = 'destination-out';
  const coreCut = mCtx.createRadialGradient(0, 0, 2, 0, 0, 14);
  coreCut.addColorStop(0.0, 'rgba(0,0,0,0.92)'); coreCut.addColorStop(0.6, 'rgba(0,0,0,0.35)'); coreCut.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  mCtx.fillStyle = coreCut; mCtx.fillRect(-16, -16, 32, 32); mCtx.restore();

  const milkyWayDisk = new THREE.CanvasTexture(mwCanvas);
  milkyWayDisk.colorSpace = THREE.SRGBColorSpace;
  milkyWayDisk.minFilter = THREE.LinearFilter; milkyWayDisk.magFilter = THREE.LinearFilter;

  return {
    starGlow: new THREE.CanvasTexture(starCanvas),
    dustAtlas,
    galaxyAtlas,
    milkyWayDisk,
  };
}

// -----------------------------------------------------------------------------
// 4. PROCEDURAL PLANET MAPS + WEBGPU-SAFE PROGRESSIVE NASA TEXTURE SLOTS
// -----------------------------------------------------------------------------
function valueNoise2D(x, y, periodX, seed) {
  const xi = Math.floor(x), yi = Math.floor(y);
  const xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const x0 = ((xi % periodX) + periodX) % periodX, x1 = (x0 + 1) % periodX;
  const a = hash2(x0, yi, seed), b = hash2(x1, yi, seed);
  const c = hash2(x0, yi + 1, seed), d = hash2(x1, yi + 1, seed);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function fbmPeriodic(u, v, freqX, freqY, octaves, seed) {
  let val = 0, amp = 0.5, fx = freqX, fy = freqY;
  for (let i = 0; i < octaves; i++) { val += amp * valueNoise2D(u * fx, v * fy, fx, seed + i * 19.3); fx *= 2; fy *= 2; amp *= 0.5; }
  return val;
}
function lerpRGB(c1, c2, t) {
  const k = Math.max(0, Math.min(1, t));
  return [c1[0] + (c2[0] - c1[0]) * k, c1[1] + (c2[1] - c1[1]) * k, c1[2] + (c2[2] - c1[2]) * k];
}

export function generatePlanetCanvas(type) {
  const isMoon = type === 'io' || type === 'europa' || type === 'ganymede' || type === 'titan';
  const W = isMoon ? 256 : (IS_MOBILE ? 512 : 1024);
  const H = W / 2;
  const canvas = document.createElement('canvas'); canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d'); const img = ctx.createImageData(W, H); const data = img.data;

  const craters = [];
  if (type === 'mercury' || type === 'mars' || type === 'moon_fb' || type === 'ganymede') {
    const count = type === 'mars' ? 75 : type === 'ganymede' ? 60 : 140;
    for (let i = 0; i < count; i++) craters.push({ u: hash2(i, 1, 7), v: 0.1 + hash2(i, 2, 7) * 0.8, r: 0.007 + Math.pow(hash2(i, 3, 7), 3) * 0.048 });
  }
  for (let y = 0; y < H; y++) {
    const v = y / H, lat = Math.abs(v - 0.5) * 2;
    for (let x = 0; x < W; x++) {
      const u = x / W;
      let rgb = [128, 128, 128];
      if (type === 'earth_fb') {
        const n = fbmPeriodic(u, v, 6, 3, 5, 3);
        rgb = lat > 0.85 + (n - 0.5) * 0.1 ? [235, 244, 255] : n > 0.54 ? lerpRGB([42, 108, 58], [164, 146, 102], (n - 0.54) * 3.5) : lerpRGB([8, 32, 76], [18, 84, 148], n / 0.54);
      } else if (type === 'mercury' || type === 'moon_fb' || type === 'ganymede') {
        const n = fbmPeriodic(u, v, 8, 4, 5, type === 'mercury' ? 11 : type === 'ganymede' ? 31 : 17);
        let cr = 0;
        for (let c = 0; c < craters.length; c++) {
          const ct = craters[c]; let du = Math.abs(u - ct.u); if (du > 0.5) du = 1 - du;
          const d = Math.hypot(du, (v - ct.v) * 0.55) / ct.r;
          if (d < 1.28) cr += d < 0.8 ? -(1 - d / 0.8) * 0.26 : Math.exp(-Math.pow((d - 0.96) * 5.8, 2)) * 0.30;
        }
        const t = Math.max(0, Math.min(1, n + cr));
        rgb = type === 'mercury' ? lerpRGB([70, 66, 64], [190, 182, 172], t) : type === 'ganymede' ? lerpRGB([96, 86, 76], [198, 190, 178], t) : lerpRGB([64, 66, 70], [196, 198, 202], t);
      } else if (type === 'venus') {
        const warp = fbmPeriodic(u, v, 4, 4, 5, 23) * 0.18;
        rgb = lerpRGB([172, 128, 66], [244, 226, 178], (Math.sin((v + warp) * Math.PI * 11) * 0.5 + 0.5) * 0.45 + fbmPeriodic((u + warp * 0.65) % 1, v, 6, 4, 5, 29) * 0.55);
      } else if (type === 'mars') {
        const n = fbmPeriodic(u, v, 6, 3, 5, 41), det = fbmPeriodic(u, v, 18, 9, 4, 47);
        const canyon = Math.exp(-Math.pow((v - 0.54) * 32, 2)) * Math.exp(-Math.pow((u - 0.32) * 8, 2)) * 0.32;
        rgb = lerpRGB([90, 38, 24], [220, 118, 68], Math.max(0, Math.min(1, n * 0.7 + det * 0.3 - canyon)));
        if (lat > 0.87 + (n - 0.5) * 0.08) rgb = lerpRGB(rgb, [244, 238, 232], (lat - 0.85) * 8);
      } else if (type === 'jupiter') {
        const turb = (fbmPeriodic(u, v, 10, 6, 5, 61) - 0.5) * 0.062, yW = v + turb;
        const b = Math.max(0, Math.min(1, 0.5 + Math.sin(yW * Math.PI * 14) * 0.31 + Math.cos(yW * Math.PI * 28 + turb * 16) * 0.16 + (fbmPeriodic(u, yW, 20, 12, 4, 67) - 0.5) * 0.19));
        rgb = b > 0.5 ? lerpRGB([198, 144, 98], [238, 224, 198], (b - 0.5) * 2) : lerpRGB([142, 78, 48], [198, 144, 98], b * 2);
        let du = u - 0.62; if (du > 0.5) du -= 1; if (du < -0.5) du += 1;
        const dv = (v - 0.63) * 2.15, grs = Math.hypot(du * 7.6, dv * 7.6);
        if (grs < 1.0) rgb = lerpRGB(lerpRGB([194, 58, 34], [242, 130, 82], Math.min(1, grs + Math.sin(grs * 13 + Math.atan2(dv, du) * 2.5) * 0.18)), rgb, Math.pow(grs, 2.5));
      } else if (type === 'saturn') {
        const yW = v + (fbmPeriodic(u, v, 8, 4, 4, 73) - 0.5) * 0.022;
        const band = Math.sin(yW * Math.PI * 18) * 0.21 + Math.cos(yW * Math.PI * 9) * 0.18 + 0.52;
        rgb = lerpRGB(lerpRGB([186, 158, 114], [240, 226, 184], band), [98, 118, 132], lat > 0.81 ? (lat - 0.81) * 2.1 : 0);
      } else if (type === 'uranus') {
        rgb = lerpRGB([116, 202, 218], [188, 240, 246], Math.sin(v * Math.PI * 7) * 0.07 + 0.5 + fbmPeriodic(u, v, 4, 4, 3, 83) * 0.12 - lat * 0.14);
      } else if (type === 'neptune') {
        // 2024 Oxford/Hubble true-color pale greenish-cyan Neptune with methane clouds
        const yW = v + (fbmPeriodic(u, v, 8, 6, 4, 97) - 0.5) * 0.04;
        const cirrus = Math.max(0, fbmPeriodic(u, v, 16, 10, 4, 101) - 0.68) * 3.0;
        rgb = lerpRGB(lerpRGB([58, 148, 178], [134, 212, 232], Math.sin(yW * Math.PI * 11) * 0.24 + 0.5), [220, 242, 255], Math.min(0.65, cirrus));
      } else if (type === 'io') {
        const n = fbmPeriodic(u, v, 8, 4, 4, 111), s = fbmPeriodic(u, v, 14, 7, 3, 117);
        rgb = lerpRGB([188, 128, 36], [246, 228, 104], n);
        if (s > 0.72) rgb = lerpRGB(rgb, [164, 52, 24], (s - 0.72) * 3.2);
      } else if (type === 'europa') {
        const n = fbmPeriodic(u, v, 6, 3, 4, 121);
        const crack = Math.abs(Math.sin((u * 14 + n * 2.5) * Math.PI) * Math.cos((v * 9 - n * 2.0) * Math.PI));
        rgb = lerpRGB(lerpRGB([196, 208, 220], [238, 244, 248], n), [146, 98, 72], (crack < 0.06 ? (0.06 - crack) / 0.06 : 0) * 0.72);
      } else if (type === 'titan') {
        rgb = lerpRGB([184, 124, 46], [234, 182, 92], Math.sin(v * Math.PI * 6) * 0.1 + 0.5 + fbmPeriodic(u, v, 5, 3, 3, 131) * 0.14);
      }
      const idx = (y * W + x) * 4;
      data[idx] = rgb[0]; data[idx + 1] = rgb[1]; data[idx + 2] = rgb[2]; data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace; tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

export function createSafeTextureSlot(loader, urls, fallbackTex, isColor = true) {
  const slot = { tex: fallbackTex, nodes: [] };
  slot.sample = (uvNode) => {
    const node = uvNode ? texture(slot.tex, uvNode) : texture(slot.tex);
    slot.nodes.push(node);
    return node;
  };
  function tryIdx(idx) {
    if (idx >= urls.length) return;
    loader.load(urls[idx], (loaded) => {
      loaded.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      loaded.wrapS = THREE.RepeatWrapping; loaded.wrapT = THREE.ClampToEdgeWrapping;
      loaded.needsUpdate = true;
      slot.tex = loaded;
      for (const n of slot.nodes) n.value = loaded;
    }, undefined, () => tryIdx(idx + 1));
  }
  tryIdx(0);
  return slot;
}

export function createSolidCanvasTex(r, g, b, a = 255) {
  const c = document.createElement('canvas'); c.width = 4; c.height = 4;
  const ctx = c.getContext('2d'); ctx.fillStyle = `rgba(${r},${g},${b},${a / 255})`; ctx.fillRect(0, 0, 4, 4);
  const t = new THREE.CanvasTexture(c); t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.ClampToEdgeWrapping;
  return t;
}

// -----------------------------------------------------------------------------
// 5. FAST 54-STEP FACTORED KERR-SCHILD GARGANTUA BLACK HOLE SHADER (TSL!)
//    Ported directly from Cosmi-3d v22.1:
//    * ZERO noise/pow/atan inside the 54-step Loop -> Early Break() on capture/escape!
//    * Shades up to 3 exact equatorial crossings AFTER the loop -> 6x faster + IMAX look!
// -----------------------------------------------------------------------------
export function createGargantuaTSLMaterial(uCamLocal, uSpin, uDiskTint, uBrightness, uRegime, uHasJet) {
  const gargantuaBlackbody = (tempIn, gFactor) => {
    const t = clamp(tempIn, 0.0, 1.95);
    const gShift = clamp(mix(float(1.0), clamp(gFactor, 0.52, 1.78), 0.48), 0.55, 1.70);
    const ts = clamp(t.mul(gShift), 0.0, 1.90);

    // Optical IMAX Gargantua Planckian Ramp: smoky burnt sienna -> honey amber -> champagne gold -> ivory white
    const c0 = vec3(0.14, 0.032, 0.008);
    const c1 = vec3(0.76, 0.27, 0.055);
    const c2 = vec3(1.00, 0.68, 0.26);
    const c3 = vec3(1.00, 0.92, 0.74);
    const c4 = vec3(1.00, 0.99, 0.96);

    let optCol = mix(c0, c1, smoothstep(0.0, 0.26, ts));
    optCol = mix(optCol, c2, smoothstep(0.26, 0.62, ts));
    optCol = mix(optCol, c3, smoothstep(0.62, 1.08, ts));
    optCol = mix(optCol, c4, smoothstep(1.08, 1.70, ts));

    // Subtle relativistic blue-white shift on approaching side, warm crimson on receding
    const blueShift = clamp(gFactor.sub(1.32).mul(0.45).mul(uSpin), 0.0, 0.48);
    optCol = mix(optCol, vec3(0.90, 0.95, 1.00), blueShift);
    const redShift = clamp(float(0.78).sub(gFactor).mul(1.35).mul(uSpin), 0.0, 0.68);
    optCol = optCol.mul(mix(vec3(1.0, 1.0, 1.0), vec3(1.08, 0.66, 0.44), redShift));

    // Regime 2: Hyperluminous UV Quasar (TON 618, J0529)
    let qCol = mix(vec3(0.22, 0.07, 0.14), vec3(0.88, 0.48, 0.24).mul(uDiskTint.mul(0.45).add(0.55)), smoothstep(0.0, 0.30, ts));
    qCol = mix(qCol, vec3(0.66, 0.86, 1.00), smoothstep(0.30, 0.72, ts));
    qCol = mix(qCol, vec3(0.98, 0.99, 1.00), smoothstep(0.72, 1.42, ts));

    const baseOpt = select(uRegime.greaterThan(1.5), qCol, optCol);
    return applySpectralFilter(baseOpt, clamp(t.mul(0.9), 0.2, 1.5));
  };

  const shadeAccretionHit = (p, rayDir, rIn, rOut, rPlus, rg, aSpin, orderBoost) => {
    const r = length(vec2(p.x, p.z));
    const rRg = max(r.div(rg), 1.02);
    const omegaKerr = float(13.5).div(safePow(rRg, 1.42).add(aSpin.mul(1.7)).add(1.2));
    const logR = log(r.add(0.055));
    const twist = uTime.mul(omegaKerr).mul(0.46).sub(logR.mul(9.2));
    const ct = cos(twist), st = sin(twist);
    const rotXZ = vec2(p.x.mul(ct).sub(p.z.mul(st)), p.x.mul(st).add(p.z.mul(ct)));

    // Dual-scale domain-warped IMAX fibrous plasma clouds + dark smoky turbulence rifts!
    const macroCloud = fbm2DTSL(rotXZ.mul(6.5).add(vec2(uTime.mul(0.025), uTime.mul(-0.020))));
    const az = atan(p.z, p.x.add(0.0001));
    const shearUV = vec2(
      r.mul(19.5).add(macroCloud.mul(1.85)),
      sin(az.mul(2.0).sub(logR.mul(12.0)).add(uTime.mul(0.65))).mul(1.4).add(cos(az.mul(3.0).add(logR.mul(9.0))).mul(0.8))
    );
    const fineFibers = fbm2DTSL(shearUV.add(vec2(0.0, uTime.mul(-0.055))));
    const microDetail = fbm2DTSL(rotXZ.mul(26.0).add(vec2(macroCloud.mul(1.9), fineFibers.mul(1.4))));
    const darkRift = smoothstep(0.56, 0.86, fbm2DTSL(rotXZ.mul(11.5).add(vec2(3.7, uTime.mul(-0.032)))));

    // Orbiting magnetic reconnection flare near ISCO
    const flareAng = uTime.mul(float(0.78).add(aSpin.mul(0.30)));
    const flarePos = vec2(cos(flareAng), sin(flareAng)).mul(rIn.add(0.048));
    const fd = length(vec2(p.x, p.z).sub(flarePos));
    const magFlare = exp(fd.mul(fd).mul(-195.0)).mul(sin(uTime.mul(3.0)).mul(0.45).add(0.55));

    // Relativistic Keplerian velocity + Doppler beaming + gravitational redshift
    const tangDir = normalize(vec3(p.z.negate(), 0.0, p.x).add(vec3(0.00001, 0.0, 0.0)));
    const radInDir = normalize(vec3(p.x, 0.0, p.z).add(vec3(0.00001, 0.0, 0.0))).negate();
    const plungeFrac = float(1.0).sub(smoothstep(rIn.mul(0.82), rIn.mul(1.05), r));
    const velDir = normalize(mix(tangDir, normalize(tangDir.mul(0.62).add(radInDir.mul(0.78))), plungeFrac));

    const beta = clamp(sqrt(rg.mul(1.12).div(max(r, rPlus.mul(1.02)))).mul(float(1.0).add(aSpin.mul(0.14).mul(plungeFrac))), 0.0, 0.72);
    const negRay = normalize(rayDir).negate();
    const cosTheta = dot(velDir, negRay);
    const gamma = float(1.0).div(sqrt(max(float(1.0).sub(beta.mul(beta)), 0.14)));
    const doppler = float(1.0).div(max(gamma.mul(float(1.0).sub(beta.mul(cosTheta))), 0.24));
    const gravShift = sqrt(clamp(float(1.0).sub(rPlus.mul(0.92).div(max(r, rPlus.mul(1.02)))), 0.10, 1.0));
    const gTotal = clamp(doppler.mul(gravShift), 0.22, 2.55);
    const beaming = mix(float(1.0), clamp(safePow(gTotal, 2.75), 0.28, 3.45), float(0.30).add(aSpin.mul(0.58)));
    const limbDark = float(0.58).add(abs(negRay.y).mul(0.42));

    // Novikov-Thorne radial profile + wide luminous IMAX outer cloud deck
    const rNorm = clamp(r.sub(rIn).div(max(rOut.sub(rIn), 0.001)), 0.0, 0.999);
    const innerEdge = smoothstep(rIn.mul(0.95), rIn.add(0.022), r);
    const xIsco = max(r.div(max(rIn, 0.02)), 1.001);
    const ntRaw = safePow(xIsco, -0.72).mul(safePow(max(float(1.0).sub(float(1.0).div(sqrt(xIsco))), 0.002), 0.25));
    const ntProfile = clamp(ntRaw.mul(2.12), 0.0, 1.38);
    const outerEdge = safePow(float(1.0).sub(smoothstep(0.24, 1.0, rNorm)), 1.42);

    const shearBands = sin(r.mul(74.0).sub(uTime.mul(1.8)).add(macroCloud.mul(5.6))).mul(0.54).add(0.46);
    const silkStreaks = sin(r.mul(190.0).add(fineFibers.mul(8.5))).mul(0.52).add(0.48);
    const fiberMask = clamp(macroCloud.mul(0.72).add(0.28).mul(fineFibers.mul(0.58).add(0.42)).mul(microDetail.mul(0.36).add(0.64)), 0.0, 1.25);
    const riftAtten = mix(float(1.0), float(0.38), darkRift.mul(smoothstep(0.08, 0.55, rNorm)));

    const density = innerEdge.mul(outerEdge).mul(fiberMask).mul(shearBands).mul(silkStreaks).mul(riftAtten).add(magFlare.mul(0.58).mul(innerEdge));
    const innerBlaze = ntProfile.mul(0.95).add(exp(rNorm.mul(-8.5)).mul(0.92)).mul(innerEdge);
    const qBoost = select(uRegime.greaterThan(1.5), float(0.26), float(0.0));
    const temp = ntProfile.mul(1.16)
      .add(exp(rNorm.mul(-7.0)).mul(0.52))
      .add(fineFibers.sub(0.45).mul(0.36))
      .add(microDetail.sub(0.5).mul(0.22))
      .add(magFlare.mul(0.45))
      .add(qBoost)
      .mul(mix(float(1.0), float(0.56), darkRift.mul(smoothstep(0.10, 0.60, rNorm))));

    const diskCol = gargantuaBlackbody(temp, gTotal);
    const intensity = density.mul(2.15).add(innerBlaze.mul(0.92)).mul(beaming).mul(limbDark).mul(uBrightness).mul(orderBoost);
    const diskAlpha = clamp(density.mul(1.58).add(innerBlaze.mul(0.58)), 0.0, 0.98);

    // Inside ISCO plunging spiral streamers
    const pEdge = smoothstep(rPlus.mul(1.03), max(rIn, rPlus.mul(1.06)), r);
    const plungeStream = smoothstep(0.32, 0.82, macroCloud.mul(0.55).add(microDetail.mul(0.45))).mul(pEdge).mul(0.62);
    const pCol = gargantuaBlackbody(pEdge.mul(0.58), gTotal).mul(plungeStream).mul(beaming).mul(limbDark).mul(uBrightness).mul(0.98);
    const pAlpha = clamp(plungeStream.mul(0.86), 0.0, 0.68);

    const outRgb = select(r.lessThan(rIn), pCol, diskCol.mul(intensity));
    const outA = select(r.lessThan(rIn), pAlpha, diskAlpha);
    return vec4(outRgb.x, outRgb.y, outRgb.z, outA);
  };

  const bhTrace = Fn(() => {
    const RG = float(0.052);
    const aSpin = clamp(uSpin, 0.0, 0.996);
    const omA2 = max(float(1.0).sub(aSpin.mul(aSpin)), 0.004);
    const rPlus = RG.mul(float(1.0).add(sqrt(omA2)));

    // Exact Bardeen-Press-Teukolsky (1972) prograde Kerr ISCO!
    const z1 = float(1.0).add(safePow(omA2, 0.3333333).mul(safePow(float(1.0).add(aSpin), 0.3333333).add(safePow(max(float(1.0).sub(aSpin), 0.0005), 0.3333333))));
    const z2 = sqrt(aSpin.mul(aSpin).mul(3.0).add(z1.mul(z1)));
    const rIn = RG.mul(float(3.0).add(z2).sub(sqrt(max(float(3.0).sub(z1).mul(float(3.0).add(z1).add(z2.mul(2.0))), 0.0001))));
    const rOut = float(0.92);

    const ro = uCamLocal;
    const rd = normalize(positionLocal.sub(uCamLocal));
    const b = dot(ro, rd);
    const c = dot(ro, ro).sub(1.0);
    const disc = b.mul(b).sub(c);

    const outColor = vec3(0.0, 0.0, 0.0).toVar();
    const outAlpha = float(0.0).toVar();

    If(disc.greaterThanEqual(0.0), () => {
      const tNear = max(0.0, b.negate().sub(sqrt(max(disc, 0.0))));
      const pos = ro.add(rd.mul(tNear)).toVar();
      const dir = rd.toVar();

      const captured = float(0.0).toVar();
      const minR = float(10.0).toVar();
      const minLz = float(0.0).toVar();
      const minRPos = vec3(1.0, 0.0, 0.0).toVar();
      const minRDir = rd.toVar();

      const hasHit1 = float(0.0).toVar();
      const hitPos1 = vec3(0.0, 0.0, 0.0).toVar();
      const hitDir1 = vec3(0.0, 0.0, -1.0).toVar();
      const hasHit2 = float(0.0).toVar();
      const hitPos2 = vec3(0.0, 0.0, 0.0).toVar();
      const hitDir2 = vec3(0.0, 0.0, -1.0).toVar();
      const hasHit3 = float(0.0).toVar();
      const hitPos3 = vec3(0.0, 0.0, 0.0).toVar();
      const hitDir3 = vec3(0.0, 0.0, -1.0).toVar();

      const prevPos = vec3(0.0, 0.0, 0.0).toVar();
      const coronaGlow = float(0.0).toVar();
      const coronaTempAcc = float(0.0).toVar();
      const jetBaseAccum = float(0.0).toVar();

      // 54-STEP ULTRA-LIGHT FACTORED KERR-SCHILD GEODESIC LOOP (0 noise/pow/atan inside loop!)
      const maxSteps = IS_MOBILE ? 46 : 54;
      Loop(maxSteps, () => {
        const r2 = dot(pos, pos);
        const r = sqrt(max(r2, 0.000001));
        const posUnit = pos.div(r);

        const hVec = cross(posUnit, dir);
        const sin2 = dot(hVec, hVec);
        const lzNorm = clamp(hVec.y.div(max(sqrt(max(sin2, 0.000001)), 0.0001)), -1.0, 1.0);

        If(r.lessThan(minR), () => {
          minR.assign(r);
          minLz.assign(lzNorm);
          minRPos.assign(pos);
          minRDir.assign(dir);
        });

        // Oblate Kerr-Schild horizon capture check -> instant early Break()!
        const cosTh = posUnit.y;
        const rKerr = sqrt(max(r2.sub(aSpin.mul(aSpin).mul(RG).mul(RG).mul(0.22).mul(float(1.0).sub(cosTh.mul(cosTh)))), 0.000001));
        If(rKerr.lessThan(rPlus.mul(1.02)), () => {
          captured.assign(1.0);
          Break();
        });
        If(r.greaterThan(1.06).and(dot(pos, dir).greaterThan(0.0)), () => {
          Break();
        });

        const planeProx = clamp(abs(pos.y).mul(2.85).add(0.35), 0.35, 1.0);
        const dt = clamp(r.mul(IS_MOBILE ? 0.132 : 0.118).mul(planeProx), 0.011, 0.078);

        // Factored O(1) Kerr gravitational deflection + Lense-Thirring frame drag -> True D-Shadow!
        const kDefl = RG.mul(3.0).mul(float(1.0).sub(aSpin.mul(0.24).mul(lzNorm).mul(float(1.0).sub(smoothstep(0.14, 0.95, r)))));
        const accel = posUnit.negate().mul(kDefl.mul(sin2).div(max(r2, 0.0001)));
        const rgOverR = RG.div(max(r, 0.02));
        const drag = cross(vec3(0.0, 1.0, 0.0), posUnit).mul(aSpin.mul(0.58).mul(rgOverR).mul(rgOverR));

        prevPos.assign(pos);
        dir.assign(normalize(dir.add(accel.add(drag).mul(dt))));
        pos.addAssign(dir.mul(dt));

        // Detect exact equatorial plane crossing (y = 0)
        const crossed = prevPos.y.greaterThan(0.0).and(pos.y.lessThanEqual(0.0))
          .or(prevPos.y.lessThan(0.0).and(pos.y.greaterThanEqual(0.0)));
        If(crossed, () => {
          const frac = abs(prevPos.y).div(max(abs(prevPos.y).add(abs(pos.y)), 0.000001));
          const hit = mix(prevPos, pos, frac);
          const hr = length(vec2(hit.x, hit.z));
          If(hr.greaterThan(rPlus.mul(1.03)).and(hr.lessThan(rOut)), () => {
            If(hasHit1.lessThan(0.5), () => {
              hasHit1.assign(1.0); hitPos1.assign(hit); hitDir1.assign(dir);
            }).ElseIf(hasHit2.lessThan(0.5), () => {
              hasHit2.assign(1.0); hitPos2.assign(hit); hitDir2.assign(dir);
            }).ElseIf(hasHit3.lessThan(0.5), () => {
              hasHit3.assign(1.0); hitPos3.assign(hit); hitDir3.assign(dir);
            });
          });
        });

        // Ultra-light volumetric flared torus haze accumulator (zero trig/noise!)
        const rXZ = length(vec2(pos.x, pos.z));
        const radFrac = clamp(rXZ.sub(rIn).div(max(rOut.sub(rIn), 0.01)), 0.0, 1.0);
        const slabH = float(0.024).add(radFrac.mul(0.078));
        If(abs(pos.y).lessThan(slabH.mul(1.75)).and(rXZ.greaterThan(rIn.mul(0.88))).and(rXZ.lessThan(rOut.mul(0.96))), () => {
          const vf = exp(pos.y.mul(pos.y).negate().div(max(slabH.mul(slabH).mul(0.38), 0.00001)));
          const rf = smoothstep(rIn.mul(0.88), rIn.add(0.045), rXZ).mul(float(1.0).sub(smoothstep(rOut.mul(0.42), rOut.mul(0.96), rXZ)));
          const dStep = vf.mul(rf).mul(dt).mul(1.55);
          coronaGlow.addAssign(dStep);
          coronaTempAcc.addAssign(dStep.mul(clamp(float(1.18).sub(radFrac.mul(0.92)), 0.16, 1.25)));
        });

        // Horizon-scale parabolic jet nozzle funnel
        If(uHasJet.greaterThan(0.5).and(abs(pos.y).greaterThan(rPlus.mul(1.08))).and(abs(pos.y).lessThan(0.95)), () => {
          const yAbs = abs(pos.y);
          const rNozzle = rPlus.mul(1.15).add(sqrt(yAbs).mul(0.19));
          const sheathD = abs(rXZ.sub(rNozzle)).div(float(0.024).add(yAbs.mul(0.036)));
          const nozzleWall = exp(sheathD.mul(sheathD).negate()).mul(float(1.0).sub(smoothstep(0.18, 0.95, yAbs)));
          jetBaseAccum.addAssign(nozzleWall.mul(dt).mul(2.1));
        });
      });

      // POST-LOOP SHADING (At most 3 calls per pixel -> fast & razor sharp!)
      const accum = vec3(0.0, 0.0, 0.0).toVar();
      const trans = float(1.0).toVar();

      If(hasHit1.greaterThan(0.5), () => {
        const s1 = shadeAccretionHit(hitPos1, hitDir1, rIn, rOut, rPlus, RG, aSpin, float(1.0));
        accum.addAssign(s1.rgb.mul(s1.a).mul(trans));
        trans.mulAssign(float(1.0).sub(s1.a.mul(0.86)));
      });
      If(hasHit2.greaterThan(0.5).and(trans.greaterThan(0.025)), () => {
        const s2 = shadeAccretionHit(hitPos2, hitDir2, rIn, rOut, rPlus, RG, aSpin, float(1.28));
        accum.addAssign(s2.rgb.mul(s2.a).mul(trans));
        trans.mulAssign(float(1.0).sub(s2.a.mul(0.86)));
      });
      If(hasHit3.greaterThan(0.5).and(trans.greaterThan(0.02)), () => {
        const s3 = shadeAccretionHit(hitPos3, hitDir3, rIn, rOut, rPlus, RG, aSpin, float(1.50));
        accum.addAssign(s3.rgb.mul(s3.a).mul(trans));
        trans.mulAssign(float(1.0).sub(s3.a.mul(0.86)));
      });

      // Blend volumetric flared accretion haze once after the loop
      If(coronaGlow.greaterThan(0.002), () => {
        const avgT = clamp(coronaTempAcc.div(max(coronaGlow, 0.001)), 0.20, 1.25);
        const cCol = gargantuaBlackbody(avgT.mul(0.88), float(1.0).sub(minLz.mul(aSpin).mul(0.16)));
        accum.addAssign(cCol.mul(min(coronaGlow, 0.95)).mul(uBrightness).mul(0.62).mul(trans));
        trans.mulAssign(exp(min(coronaGlow, 1.1).mul(-0.28)));
      });

      // Blend horizon jet launch funnel
      If(jetBaseAccum.greaterThan(0.005), () => {
        const jCol = applySpectralFilter(vec3(0.56, 0.78, 1.0), float(1.3));
        accum.addAssign(jCol.mul(min(jetBaseAccum, 1.2)).mul(uBrightness).mul(0.45).mul(trans));
      });

      // Iconic Interstellar Triple-Order Kerr Photon Ring LOCKED to shadow escape contour!
      If(captured.lessThan(0.5), () => {
        const bendAmt = clamp(float(1.0).sub(dot(dir, rd)), 0.0, 1.0);
        const rEscapeEdge = rPlus.mul(1.07);
        const ringDist = max(minR.sub(rEscapeEdge), 0.0);
        const strongBend = smoothstep(0.14, 0.78, bendAmt);

        const pVel = normalize(vec3(minRPos.z.negate(), 0.0, minRPos.x).add(vec3(0.00001, 0.0, 0.0)));
        const pCos = dot(pVel, normalize(minRDir).negate());
        const ringDoppler = mix(float(1.0), clamp(float(1.0).add(pCos.mul(0.68)), 0.44, 1.92), float(0.25).add(aSpin.mul(0.62)));

        const n2Razor = exp(ringDist.mul(-195.0)).mul(1.85).mul(strongBend);
        const n1Sharp = exp(ringDist.mul(-68.0)).mul(1.35).mul(strongBend);
        const n0Warm  = exp(ringDist.mul(-16.0)).mul(0.36).mul(smoothstep(0.05, 0.45, bendAmt));
        const photonRing = n2Razor.add(n1Sharp).add(n0Warm).mul(ringDoppler).mul(1.15);

        const ringCol = gargantuaBlackbody(float(1.44), ringDoppler);
        accum.addAssign(ringCol.mul(photonRing).mul(uBrightness).mul(trans));
        trans.mulAssign(clamp(float(1.0).sub(photonRing.mul(0.50)), 0.0, 1.0));

        // Gravitationally lensed Milky Way silver skyband + Einstein ring glow!
        If(bendAmt.greaterThan(0.015), () => {
          const nd = normalize(dir);
          const bLat = dot(nd, normalize(vec3(0.18, 0.94, 0.28)));
          const mwBand = exp(bLat.mul(bLat).mul(-26.0)).mul(0.28).mul(smoothstep(0.015, 0.14, bendAmt));
          const eGlow = exp(abs(minR.sub(rEscapeEdge.mul(1.65))).mul(-18.0)).mul(smoothstep(0.20, 0.72, bendAmt)).mul(0.16);
          accum.addAssign(vec3(0.68, 0.78, 1.0).mul(mwBand).add(vec3(1.0, 0.92, 0.78).mul(eGlow)).mul(trans));
        });
      });

      const clampedRgb = clamp(accum, vec3(0.0, 0.0, 0.0), vec3(3.8, 3.8, 3.8));
      const rawAlpha = select(captured.greaterThan(0.5), float(1.0), clamp(float(1.0).sub(trans).add(length(clampedRgb).mul(0.24)), 0.0, 1.0));
      const outerEdgeFade = smoothstep(0.0, 0.18, sqrt(max(disc, 0.0)));
      const viewEdge = mix(float(1.0), outerEdgeFade, smoothstep(0.86, 1.04, length(ro)));
      const finalEdge = select(captured.greaterThan(0.5), float(1.0), viewEdge);

      outColor.assign(clampedRgb.mul(finalEdge));
      outAlpha.assign(rawAlpha.mul(finalEdge));
    });

    return vec4(outColor.x, outColor.y, outColor.z, outAlpha);
  });

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.BackSide,
  });
  const res = bhTrace().toVar();
  mat.colorNode = res.rgb;
  mat.opacityNode = res.a;
  return mat;
}

// -----------------------------------------------------------------------------
// 6. 16-STEP 3D VOLUMETRIC ILLUSTRISTNG DUAL-GYROID COSMIC WEB FOAM (TSL!)
//    Spreads hyper-realistic Fire & Ice cosmic sponge across ALL 93 Gly!
// -----------------------------------------------------------------------------
export function createCosmicWebVolumeTSLMaterial(uCamLocal, uOpacity, uLodDensity) {
  const sampleCosmicFoam = (p) => {
    const q = p.mul(6.2);
    const warp = sin(vec3(q.y, q.z, q.x).mul(0.88).add(vec3(1.15, 2.45, 3.85))).mul(0.58)
      .add(cos(vec3(q.z, q.x, q.y).mul(1.72).add(vec3(-1.4, 0.8, 2.2))).mul(0.28));
    const w = q.add(warp);

    const g1 = dot(sin(w), cos(vec3(w.y, w.z, w.x)));
    const g2 = dot(sin(w.mul(1.46).add(vec3(2.15, -1.35, 0.72))), cos(vec3(w.z, w.x, w.y).mul(1.46)));
    const wFine = q.mul(2.15).sub(warp.mul(0.65));
    const gf = dot(sin(wFine), cos(vec3(wFine.y, wFine.z, wFine.x)));

    const sheetWall = exp(g1.mul(g1).mul(-9.5)).mul(0.18);
    const mainFil = exp(g1.mul(g1).add(g2.mul(g2)).mul(-11.5));
    const fineWeb = exp(g1.mul(g1).mul(6.0).add(gf.mul(gf).mul(10.5)).negate()).mul(0.42);

    const nodePulse = sin(w.x.mul(1.65).add(w.y.mul(1.25)).sub(w.z.mul(1.85)).add(uTime.mul(0.22))).mul(0.5).add(0.5);
    const nodeCore = exp(g1.mul(g1).add(g2.mul(g2)).mul(-28.0)).mul(smoothstep(0.32, 0.96, nodePulse));

    const regionWave = sin(p.x.mul(6.4).add(p.z.mul(5.3))).mul(cos(p.y.mul(7.2).sub(0.6)));
    const heat = smoothstep(-0.22, 0.64, regionWave.add(nodeCore.mul(0.65)));
    return vec3(sheetWall.add(mainFil.mul(0.92)).add(fineWeb), nodeCore, heat);
  };

  const webTrace = Fn(() => {
    const outCol = vec3(0.0, 0.0, 0.0).toVar();
    const outA = float(0.0).toVar();

    If(uOpacity.greaterThan(0.005), () => {
      const ro = uCamLocal;
      const rd = normalize(positionLocal.sub(uCamLocal));
      const b = dot(ro, rd);
      const c = dot(ro, ro).sub(1.0);
      const disc = b.mul(b).sub(c);

      If(disc.greaterThanEqual(0.0), () => {
        const rootDisc = sqrt(max(disc, 0.0));
        const tNear = max(0.0, b.negate().sub(rootDisc));
        const tFar = b.negate().add(rootDisc);
        const span = min(max(tFar.sub(tNear), 0.0), 1.65);

        const steps = IS_MOBILE ? 12 : 16;
        const dt = span.div(float(steps));
        const jitter = hash21TSL(vec2(rd.x.mul(413.7).add(rd.z.mul(191.3)), rd.y.mul(317.9)));
        const t = tNear.add(dt.mul(float(0.22).add(jitter.mul(0.76)))).toVar();

        const accumCol = vec3(0.0, 0.0, 0.0).toVar();
        const accumAlpha = float(0.0).toVar();

        Loop(steps, () => {
          const pos = ro.add(rd.mul(t));
          const r = length(pos);
          // Carve inner Local Group/Laniakea core (< 0.014 -> ~650 Mly) & soften near 46.5 Gly CMB edge
          const innerMask = smoothstep(0.012, 0.032, r);
          const outerMask = float(1.0).sub(smoothstep(0.84, 0.99, r));
          const camMask = smoothstep(0.018, 0.095, t.sub(tNear));
          const mask = innerMask.mul(outerMask).mul(camMask);

          If(mask.greaterThan(0.01), () => {
            const fm = sampleCosmicFoam(pos);
            const fil = fm.x, nd = fm.y, heat = fm.z;

            // IllustrisTNG Fire & Ice optical plasma foam
            const iceCol = mix(vec3(0.10, 0.34, 0.90), vec3(0.56, 0.82, 1.00), clamp(fil.mul(0.85), 0.0, 1.0));
            const fireCol = mix(vec3(0.96, 0.36, 0.05), vec3(1.00, 0.88, 0.48), clamp(nd.mul(1.15).add(heat.mul(0.35)), 0.0, 1.0));
            const optStep = mix(iceCol, fireCol, smoothstep(0.26, 0.76, heat));
            const stepCol = applySpectralFilter(optStep, clamp(heat.mul(0.85).add(nd.mul(0.8)), 0.2, 1.4));

            const depthAtten = mix(float(1.15), float(0.54), clamp(t.sub(tNear).div(1.5), 0.0, 1.0));
            const dmGain = select(uSpectralMode.greaterThan(4.5), float(1.65), float(1.0));
            const stepDens = fil.mul(0.15).add(nd.mul(0.36)).mul(mask).mul(dt).mul(depthAtten).mul(dmGain);
            accumCol.addAssign(stepCol.mul(stepDens));
            accumAlpha.addAssign(stepDens.mul(0.82));
          });

          t.addAssign(dt);
          If(accumAlpha.greaterThan(0.62), () => { Break(); });
        });

        const lodGain = mix(float(0.48), float(1.0), clamp(uLodDensity, 0.0, 1.0));
        outCol.assign(clamp(accumCol.mul(uOpacity).mul(lodGain).mul(1.55), vec3(0.0, 0.0, 0.0), vec3(1.05, 1.05, 1.05)));
        outA.assign(clamp(accumAlpha.mul(uOpacity).mul(lodGain).mul(1.25), 0.0, 0.54));
      });
    });

    return vec4(outCol.x, outCol.y, outCol.z, outA);
  });

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.BackSide,
  });
  const res = webTrace().toVar();
  mat.colorNode = res.rgb;
  mat.opacityNode = res.a;
  return mat;
}

// -----------------------------------------------------------------------------
// 7. 45,000+ DEEP-FIELD MINI-GALAXY SPRITE SKY SHADER (2x2 Procedural Atlas!)
// -----------------------------------------------------------------------------
export function createFieldGalaxyTSLMaterial(galaxyAtlasTex, posAttr, colAttr, dataAttr, uFieldOpacity) {
  const mat = new THREE.SpriteNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  // dataAttr: x=worldSize, y=redshift(0..1), z=seed(0..1), w=tileIdx(0..3)
  const gData = instancedBufferAttribute(dataAttr);
  mat.positionNode = instancedBufferAttribute(posAttr);
  // Boost galaxy apparent size in JWST NIRCam mode!
  const nirBoost = select(uSpectralMode.greaterThan(0.5).and(uSpectralMode.lessThan(1.5)), float(1.45), float(1.0));
  mat.scaleNode = gData.x.mul(nirBoost);

  const centered = uv().sub(0.5);
  const ang = gData.z.mul(6.2831853);
  const ca = cos(ang), sa = sin(ang);
  const rotUV = clamp(vec2(centered.x.mul(ca).sub(centered.y.mul(sa)), centered.x.mul(sa).add(centered.y.mul(ca))).add(0.5), 0.04, 0.96);

  const tile = floor(clamp(gData.w, 0.0, 3.0).add(0.01));
  const tileOrigin = vec2(mod(tile, 2.0).mul(0.5), floor(tile.mul(0.5)).mul(0.5));
  const atlasUV = tileOrigin.add(rotUV.mul(0.5));

  const tex = texture(galaxyAtlasTex, atlasUV);
  const baseCol = instancedBufferAttribute(colAttr);
  const zShift = gData.y;

  // Cosmological redshift reddening (local blue/gold spirals -> JWST z=14 ruby galaxies!)
  const zWarm = mix(vec3(1.0, 0.80, 0.50), vec3(1.0, 0.32, 0.22), zShift);
  const optCol = tex.rgb.mul(mix(baseCol.mul(1.12), zWarm, zShift.mul(0.76)));
  const finalRgb = applySpectralFilter(optCol, zShift.mul(0.6).add(0.3));

  const edgeMask = float(1.0).sub(smoothstep(0.18, 0.24, dot(centered, centered)));
  const alpha = clamp(tex.a.mul(edgeMask).mul(uFieldOpacity).mul(mix(float(0.86), float(0.62), zShift)), 0.0, 0.95);

  mat.colorNode = finalRgb.mul(1.18);
  mat.opacityNode = alpha;
  return mat;
}

// -----------------------------------------------------------------------------
// 8. UNIVERSAL BILLBOARDED WEBGPU SPRITE SHADER (Stars, Dust, Nebulae, Mist, Streams)
// -----------------------------------------------------------------------------
export function createStarSpriteTSLMaterial(posNodeOrAttr, colAttr, sizeAttr, opts = {}) {
  const mat = new THREE.SpriteNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: opts.isDust ? THREE.NormalBlending : THREE.AdditiveBlending,
  });
  mat.positionNode = opts.isNodePos ? posNodeOrAttr : instancedBufferAttribute(posNodeOrAttr);
  mat.scaleNode = instancedBufferAttribute(sizeAttr);

  const centered = uv().sub(0.5).mul(2.0);
  const r2 = dot(centered, centered);
  const edgeMask = float(1.0).sub(smoothstep(0.12, 1.0, r2));

  let shape;
  if (opts.isDust) {
    shape = exp(r2.mul(-2.3)).mul(edgeMask);
  } else if (opts.isCloud || opts.isMist) {
    const wisp = sin(centered.x.mul(4.8).add(uTime.mul(0.12))).mul(cos(centered.y.mul(4.5))).mul(0.16).add(0.86);
    shape = exp(r2.mul(-2.5)).mul(edgeMask).mul(wisp);
  } else {
    shape = exp(r2.mul(-9.5)).add(exp(r2.mul(-2.8)).mul(0.42)).mul(edgeMask);
  }

  const baseCol = instancedBufferAttribute(colAttr);
  const energy = opts.highEnergy ? float(0.85) : float(0.35);
  const dmBoost = opts.isDarkMatter ? smoothstep(4.2, 5.0, uSpectralMode).mul(1.9) : float(1.0);
  // Cold interstellar dust vanishes in JWST Infrared & X-Ray / Dark Matter!
  const dustIrFade = opts.isDust ? float(1.0).sub(smoothstep(0.5, 1.2, uSpectralMode).mul(0.84)) : float(1.0);
  const opNode = opts.uOpacity ? opts.uOpacity : float(opts.opacity ?? 1.0);

  mat.colorNode = opts.isDust
    ? baseCol
    : applySpectralFilter(baseCol.mul(shape).mul(opts.brightness ?? 1.25), energy).mul(dmBoost);
  mat.opacityNode = clamp(shape.mul(opNode).mul(dmBoost).mul(dustIrFade), 0.0, 1.0);
  return mat;
}

// -----------------------------------------------------------------------------
// 9. 1-DRAW-CALL BATCHED 3D SPIRAL / BARRED / ELLIPTICAL GALAXY DISK SHADER
// -----------------------------------------------------------------------------
export function createBatchedGalaxyDiskTSLMaterial(paramsAttr, coreColAttr, armColAttr) {
  const p = uv().sub(0.5).mul(2.0);
  const r = max(length(p), 0.001);
  const edgeFade = float(1.0).sub(smoothstep(0.25, 1.0, r));
  const ang = atan(p.y, p.x.add(0.0001));

  const params = instancedBufferAttribute(paramsAttr);
  const cCore = instancedBufferAttribute(coreColAttr);
  const cArm  = instancedBufferAttribute(armColAttr);

  const bulge = exp(r.mul(r).mul(-12.5)).mul(1.85).add(exp(r.mul(-3.8)).mul(0.55));
  const spiralPhase = ang.mul(params.y).add(r.mul(params.z)).add(params.w);
  const armWave = safePow(sin(spiralPhase).mul(0.5).add(0.5), 2.4);
  const fineArms = sin(spiralPhase.mul(2.0).add(r.mul(8.0))).mul(0.22).add(0.85);
  const disk = exp(r.mul(-2.1)).mul(armWave.mul(0.85).add(0.22)).mul(fineArms).mul(edgeFade);

  const barMask = smoothstep(0.4, 0.9, params.x).mul(float(1.0).sub(smoothstep(1.2, 1.7, params.x)));
  const bar = exp(p.x.mul(p.x).mul(-16.0)).mul(exp(p.y.mul(p.y).mul(-95.0))).mul(barMask).mul(1.1);
  const ellipMask = smoothstep(1.4, 1.9, params.x);
  const ellip = exp(r.mul(-2.8)).mul(1.25).mul(edgeFade);

  const spiralRgb = cCore.mul(bulge.add(bar)).add(cArm.mul(disk).mul(1.35));
  const ellipRgb = cCore.mul(ellip.add(bulge.mul(0.55)));
  const finalRgb = mix(spiralRgb, ellipRgb, ellipMask);
  const alpha = clamp(mix(bulge.add(disk).add(bar), ellip.add(bulge.mul(0.5)), ellipMask).mul(edgeFade), 0.0, 1.0);

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(finalRgb.mul(1.35), float(0.65));
  mat.opacityNode = alpha;
  return mat;
}

// -----------------------------------------------------------------------------
// 10. SOLAR, PLANETARY, SATURN SHADOWS, JETS, CMB & DARK MATTER HALOS
// -----------------------------------------------------------------------------
export function createBoilingStarTSLMaterial(coreHex, coolHex, granScale = 2.8, isOblateVega = false) {
  const p = normalize(positionLocal);
  const q = p.mul(granScale).add(vec3(uTime.mul(0.05), uTime.mul(-0.035), uTime.mul(0.045)));
  const gran1 = trigNoise3D(q);
  const gran2 = trigNoise3D(p.mul(granScale * 2.9).add(vec3(gran1.mul(1.85), uTime.mul(0.11), gran1.mul(-1.5))));
  const fine = trigNoise3D(p.mul(granScale * 6.2).add(vec3(uTime.mul(0.08), gran2.mul(1.2), 0.0)));
  const spots = smoothstep(0.14, 0.25, gran1);

  const N = normalize(normalWorld), V = normalize(cameraPosition.sub(positionWorld));
  const mu = max(dot(N, V), 0.001);
  const limbRGB = vec3(safePow(mu, 0.36), safePow(mu, 0.56), safePow(mu, 0.78));
  const latBoost = isOblateVega ? float(0.82).add(abs(p.y).mul(0.45)) : float(1.0);
  const plasma = mix(color(coolHex), color(coreHex), clamp(gran2.mul(0.65).add(fine.mul(0.35)).mul(0.82).add(0.32), 0.0, 1.0));
  const photosphere = plasma.mul(limbRGB).mul(spots.mul(0.82).add(0.18)).mul(latBoost).mul(1.85);

  const mat = new THREE.MeshBasicNodeMaterial();
  mat.colorNode = applySpectralFilter(photosphere, float(1.35));
  return mat;
}

export function createStarCoronaTSLMaterial(outerHex, innerHex) {
  const N = normalize(normalWorld), V = normalize(cameraPosition.sub(positionWorld)), p = normalize(positionLocal);
  const edge = max(dot(N.negate(), V), 0.0001);
  const streamers = trigNoise3D(p.mul(3.2).add(vec3(0, uTime.mul(0.07), uTime.mul(-0.05))));
  const prominences = safePow(trigNoise3D(p.mul(7.0).add(vec3(uTime.mul(0.12), 0, 0))), 2.2);
  const glow = safePow(edge, 3.1).mul(streamers.mul(0.6).add(0.6)).add(safePow(edge, 6.5).mul(prominences).mul(0.9));
  const col = mix(color(outerHex), color(innerHex), safePow(edge, 1.35));

  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.BackSide });
  mat.colorNode = applySpectralFilter(col.mul(glow).mul(2.0), float(1.4));
  mat.opacityNode = clamp(glow.mul(1.15), 0.0, 1.0);
  return mat;
}

export function createEarthTSLMaterial(daySlot, nightSlot, cloudsSlot, specSlot, uSunPos) {
  const baseUv = uv();
  const dayCol = daySlot.sample(baseUv).rgb;
  const nightCol = nightSlot.sample(baseUv).rgb;
  const specMask = specSlot.sample(baseUv).r;

  const cloudUv = vec2(baseUv.x.add(uTime.mul(0.0014)), baseUv.y);
  const cloudSample = cloudsSlot.sample(cloudUv);
  const cloudAmt = clamp(cloudSample.a.mul(cloudSample.r).mul(1.15), 0.0, 1.0);
  const shadowSample = cloudsSlot.sample(vec2(cloudUv.x.sub(0.0024), cloudUv.y.sub(0.0012)));
  const cloudShadow = clamp(shadowSample.a.mul(shadowSample.r).mul(0.45), 0.0, 0.45);

  const N = normalize(normalWorld), L = normalize(uSunPos.sub(positionWorld)), V = normalize(cameraPosition.sub(positionWorld));
  const NdotL = dot(N, L);
  const daylight = smoothstep(-0.14, 0.26, NdotL);
  const nightMask = float(1.0).sub(smoothstep(-0.24, 0.12, NdotL));

  const surface = mix(dayCol.mul(float(1.0).sub(cloudShadow.mul(daylight))), color(0xf8fbff), cloudAmt.mul(0.88));
  const H = normalize(L.add(V));
  const oceanSpec = safePow(max(dot(N, H), 0.0), 72.0).mul(specMask).mul(float(1.0).sub(cloudAmt)).mul(daylight).mul(0.95);
  const fresnel = safePow(float(1.0).sub(max(dot(N, V), 0.0)), 3.0);
  const twilightBelt = smoothstep(-0.24, 0.0, NdotL).mul(float(1.0).sub(smoothstep(0.0, 0.34, NdotL)));
  const rimGlow = mix(color(0x3b9eff), color(0xff5e24), twilightBelt.mul(0.88)).mul(fresnel).mul(smoothstep(-0.30, 0.35, NdotL)).mul(float(0.85).add(safePow(max(dot(V, L.negate()), 0.0), 4.0).mul(0.45)));
  const cities = nightCol.mul(nightMask).mul(float(1.0).sub(cloudAmt.mul(0.55))).mul(2.1);

  const mat = new THREE.MeshBasicNodeMaterial();
  mat.colorNode = applySpectralFilter(surface.mul(max(NdotL, 0.0).mul(1.18).add(daylight.mul(0.14)).add(0.012)).add(oceanSpec).add(cities).add(rimGlow), float(0.16).add(twilightBelt.mul(0.25)));
  return mat;
}

export function createAtmosphereShellTSLMaterial(uSunPos, dayHex, twilightHex, intensity = 1.65) {
  const N = normalize(normalWorld), V = normalize(cameraPosition.sub(positionWorld)), L = normalize(uSunPos.sub(positionWorld));
  const NdotL = dot(N, L);
  const viewDot = max(dot(N.negate(), V), 0.0001);
  const halo = safePow(viewDot, 2.7).mul(smoothstep(0.0, 0.34, viewDot));
  const sunFace = smoothstep(-0.38, 0.44, NdotL);
  const twilight = smoothstep(-0.32, 0.04, NdotL).mul(float(1.0).sub(smoothstep(0.04, 0.40, NdotL)));
  const mie = safePow(max(dot(V, L.negate()), 0.0), 5.0).mul(0.65);

  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.BackSide });
  mat.colorNode = applySpectralFilter(mix(color(dayHex), color(twilightHex), twilight.mul(0.82)).mul(halo).mul(sunFace).mul(float(intensity).add(mie)), float(0.38));
  mat.opacityNode = clamp(halo.mul(sunFace).mul(1.3), 0.0, 1.0);
  return mat;
}

export function createPlanetTSLMaterial(texOrSlot, uSunPos, options = {}) {
  const sampleTex = (u) => (typeof texOrSlot.sample === 'function' ? texOrSlot.sample(u) : texture(texOrSlot, u));
  const baseUv = uv(), base = sampleTex(baseUv).rgb;
  const N = normalize(normalWorld), L = normalize(uSunPos.sub(positionWorld)), V = normalize(cameraPosition.sub(positionWorld));
  const NdotL = dot(N, L);

  let reliefBoost = float(1.0);
  if (options.craterRelief) {
    const eps = 0.0022;
    const h0 = dot(base, vec3(0.33, 0.33, 0.33));
    const hx = dot(sampleTex(vec2(baseUv.x.add(eps), baseUv.y)).rgb, vec3(0.33, 0.33, 0.33));
    const hy = dot(sampleTex(vec2(baseUv.x, baseUv.y.add(eps))).rgb, vec3(0.33, 0.33, 0.33));
    const slope = hx.sub(h0).mul(1.8).add(hy.sub(h0).mul(0.9));
    reliefBoost = clamp(float(1.0).add(slope.mul(float(1.0).sub(clamp(abs(NdotL), 0.0, 1.0)).mul(2.4).add(0.65))), 0.55, 1.48);
  }

  let lit = smoothstep(-0.09, 0.16, NdotL).mul(max(NdotL, 0.0).mul(1.18).add(0.06)).add(0.012);
  if (options.saturnUniforms) {
    const { uPos, uRingNormal, uScale, rInner, rOuter } = options.saturnUniforms;
    const pRel = positionWorld.sub(uPos).div(uScale);
    const denom = dot(L, uRingNormal);
    const nearZero = float(1.0).sub(smoothstep(0.0, 0.0002, abs(denom)));
    const tHit = dot(pRel, uRingNormal).negate().div(mix(denom, float(0.0001), nearZero));
    const rHit = length(pRel.add(L.mul(tHit)));
    const inFront = smoothstep(0.0, 500.0, tHit);
    const inBand = smoothstep(rInner, rInner + 2500, rHit).mul(float(1.0).sub(smoothstep(rOuter - 2500, rOuter, rHit)));
    const cassini = smoothstep(115_000, 117_500, rHit).mul(float(1.0).sub(smoothstep(122_000, 124_500, rHit)));
    lit = lit.mul(float(1.0).sub(inFront.mul(inBand).mul(float(1.0).sub(cassini.mul(0.88))).mul(0.78)));
  }

  const limbHaze = options.hazeColor
    ? color(options.hazeColor).mul(safePow(float(1.0).sub(max(dot(N, V), 0.0)), 3.4)).mul(smoothstep(-0.18, 0.32, NdotL)).mul(0.42)
    : vec3(0.0);

  const mat = new THREE.MeshBasicNodeMaterial();
  mat.colorNode = applySpectralFilter(base.mul(reliefBoost).mul(lit).add(limbHaze), float(0.15));
  return mat;
}

export function createSaturnRingTSLMaterial(uSunPos, uSaturnPos, uSaturnScale, saturnRadius, rInner, rOuter) {
  const r = length(vec2(positionLocal.x, positionLocal.y));
  const tNorm = clamp(r.sub(rInner).div(rOuter - rInner), 0.0, 1.0);
  const fine1 = sin(tNorm.mul(98.0)).mul(0.5).add(0.5), fine2 = sin(tNorm.mul(260.0)).mul(0.5).add(0.5);
  const cRing = smoothstep(0.0, 0.16, tNorm).mul(0.30);
  const bRing = smoothstep(0.18, 0.24, tNorm).mul(float(1.0).sub(smoothstep(0.56, 0.59, tNorm))).mul(0.96);
  const aRing = smoothstep(0.64, 0.67, tNorm).mul(float(1.0).sub(smoothstep(0.95, 1.0, tNorm))).mul(0.74);
  const enckeGap = smoothstep(0.86, 0.87, tNorm).mul(float(1.0).sub(smoothstep(0.885, 0.895, tNorm)));
  const density = clamp(cRing.add(bRing).add(aRing).mul(float(0.72).add(fine1.mul(0.18)).add(fine2.mul(0.10))).mul(float(1.0).sub(enckeGap.mul(0.88))), 0.0, 0.96);
  const ringCol = mix(color(0xb49a72), color(0xf2e8d2), fine1.mul(0.55).add(bRing.mul(0.45)));

  const pRel = positionWorld.sub(uSaturnPos).div(uSaturnScale);
  const L = normalize(uSunPos.sub(positionWorld)), V = normalize(cameraPosition.sub(positionWorld));
  const proj = dot(pRel, L);
  const behindPlanet = float(1.0).sub(smoothstep(-5000.0, 0.0, proj));
  const perpSq = max(dot(pRel, pRel).sub(proj.mul(proj)), 0.0);
  const rSq = float(saturnRadius * saturnRadius);
  const inShadow = behindPlanet.mul(float(1.0).sub(smoothstep(rSq.mul(0.92), rSq.mul(1.05), perpSq)));
  const phaseBoost = float(1.05).add(safePow(max(dot(V, L.negate()), 0.0), 3.0).mul(0.48)).add(safePow(max(dot(V, L), 0.0), 6.0).mul(0.32));

  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
  mat.colorNode = applySpectralFilter(ringCol.mul(phaseBoost).mul(float(1.0).sub(inShadow.mul(0.95))), float(0.2));
  mat.opacityNode = density;
  return mat;
}

export function createRelativisticJetTSLMaterial(uJetCol, uJetScale) {
  const uvNode = uv();
  // CylinderGeometry uv.y = 0 at narrow nozzle base -> 1 at outer flared tip
  const y = clamp(uvNode.y, 0.0, 1.0);
  const N = normalize(normalWorld);
  const V = normalize(cameraPosition.sub(positionWorld));
  const edgeSoft = safePow(clamp(abs(dot(N, V)), 0.0, 1.0), 1.65);

  const baseFade = smoothstep(0.0, 0.08, y);
  const tipFade = safePow(float(1.0).sub(smoothstep(0.14, 1.0, y)), 1.55);
  const theta = uvNode.x.mul(6.2831853);
  const helix = sin(theta.mul(2.0).sub(y.mul(14.0)).add(uTime.mul(4.2))).mul(0.35).add(0.65);
  const knotPhase = fract(y.mul(3.4).sub(uTime.mul(0.55)));
  const shockKnots = exp(knotPhase.sub(0.5).mul(knotPhase.sub(0.5)).mul(-58.0)).mul(0.95);
  const nozzleCore = exp(y.mul(-9.0)).mul(1.35);
  const beam = baseFade.mul(tipFade).mul(edgeSoft).mul(helix.add(shockKnots).add(nozzleCore));

  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  mat.colorNode = applySpectralFilter(uJetCol.mul(beam).mul(uJetScale).mul(1.35), float(1.45));
  mat.opacityNode = clamp(beam.mul(uJetScale).mul(0.82), 0.0, 0.96);
  return mat;
}

export function createMilkyWayDiskTSLMaterial(mwDiskTex) {
  const tex = texture(mwDiskTex, uv());
  const dmDim = select(uSpectralMode.greaterThan(4.5), float(0.18), float(1.0));
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(tex.rgb.mul(1.15), float(0.45)).mul(dmDim);
  mat.opacityNode = clamp(tex.a.mul(0.58).mul(dmDim), 0.0, 0.72);
  return mat;
}

export function createPlanckCmbTSLMaterial() {
  const p = normalize(positionLocal);
  const q1 = p.mul(2.4), q2 = p.mul(5.8).add(vec3(1.7, -2.3, 0.9));
  const q3 = p.mul(12.5).add(vec3(-3.1, 1.4, 2.2)), q4 = p.mul(24.0).add(vec3(0.8, 3.6, -1.9));
  const f1 = sin(q1.x.add(cos(q1.y))).mul(cos(q1.z.sub(sin(q1.x))));
  const f2 = sin(q2.y.add(cos(q2.z))).mul(cos(q2.x.add(sin(q2.y)))).mul(0.65);
  const f3 = sin(q3.z.sub(cos(q3.x))).mul(cos(q3.y.add(sin(q3.z)))).mul(0.45);
  const f4 = sin(q4.x.add(q4.y)).mul(cos(q4.z.sub(q4.x))).mul(0.25);
  const deltaT = clamp(f1.add(f2).add(f3).add(f4).mul(0.34).add(0.5), 0.0, 1.0);

  let cmbCol = mix(color(0x0b2a8c), color(0x1db4d8), smoothstep(0.05, 0.32, deltaT));
  cmbCol = mix(cmbCol, color(0x8ee070), smoothstep(0.32, 0.52, deltaT));
  cmbCol = mix(cmbCol, color(0xf5b82e), smoothstep(0.52, 0.74, deltaT));
  cmbCol = mix(cmbCol, color(0xc92a14), smoothstep(0.74, 0.94, deltaT));

  const N = normalize(normalWorld), V = normalize(cameraPosition.sub(positionWorld));
  const rim = safePow(float(1.0).sub(abs(dot(N, V))), 1.5);
  const radioBoost = select(uSpectralMode.greaterThan(3.5).and(uSpectralMode.lessThan(4.5)), float(1.45), float(1.0));

  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
  mat.colorNode = applySpectralFilter(cmbCol.mul(float(0.65).add(rim.mul(0.65))).mul(radioBoost), deltaT.mul(0.85));
  mat.opacityNode = clamp(float(0.24).add(rim.mul(0.52)), 0.20, 0.82);
  return mat;
}
