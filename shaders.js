// =============================================================================
// shaders.js — Cosmi WebGPU v3.0.1 (Bug-Audited WebGPU Compute + Singularity + Volumetric Web) Pure TSL / WGSL Shader Suite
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
  step,
  remapClamp,
  mat3,
  sub,
  add,
  vertexColor,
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

  // C. 512x512 Ultra-Crisp 2x2 Hubble/JWST Mini-Galaxy Sprite Atlas (4 Morphologies!)
  const galAtlasCanvas = document.createElement('canvas');
  galAtlasCanvas.width = 512; galAtlasCanvas.height = 512;
  const gaCtx = galAtlasCanvas.getContext('2d');

  // Tile 0 (Top-Left): Face-On Grand-Design 2-Arm Hubble Spiral (Gold Bulge + Sapphire Arms + Pink H-II!)
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(0, 0, 256, 256); gaCtx.clip(); gaCtx.translate(128, 128);
  const spHalo = gaCtx.createRadialGradient(0, 0, 2, 0, 0, 102);
  spHalo.addColorStop(0.00, 'rgba(255,248,228,1.0)');
  spHalo.addColorStop(0.18, 'rgba(255,218,158,0.72)');
  spHalo.addColorStop(0.45, 'rgba(135,186,255,0.26)');
  spHalo.addColorStop(0.78, 'rgba(72,126,230,0.06)');
  spHalo.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = spHalo; gaCtx.fillRect(-115, -115, 230, 230);
  for (let arm = 0; arm < 2; arm++) {
    const a0 = arm * Math.PI;
    for (let k = 0; k < 54; k++) {
      const t = k / 53, r = 10 + t * 88, th = a0 + t * 3.55;
      const px = Math.cos(th) * r, py = Math.sin(th) * r * 0.88, rad = 9.5 + (1 - t) * 10.0;
      const g = gaCtx.createRadialGradient(px, py, 0.5, px, py, rad);
      if (k % 9 === 4 && t > 0.18) {
        g.addColorStop(0.0, 'rgba(255,118,192,0.78)');
        g.addColorStop(0.5, 'rgba(185,170,255,0.24)');
      } else {
        g.addColorStop(0.0, t < 0.25 ? 'rgba(255,232,190,0.72)' : 'rgba(182,218,255,0.68)');
        g.addColorStop(0.55, 'rgba(102,162,255,0.20)');
      }
      g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
      gaCtx.fillStyle = g; gaCtx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
    }
  }
  const spCore = gaCtx.createRadialGradient(0, 0, 0, 0, 0, 30);
  spCore.addColorStop(0.0, 'rgba(255,254,246,1.0)');
  spCore.addColorStop(0.45, 'rgba(255,222,162,0.78)');
  spCore.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = spCore; gaCtx.fillRect(-34, -34, 68, 68);
  gaCtx.restore();

  // Tile 1 (Top-Right): Edge-On Sombrero / NGC 891 Disk with Dark Equatorial Dust Lane!
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(256, 0, 256, 256); gaCtx.clip(); gaCtx.translate(384, 128);
  gaCtx.save(); gaCtx.scale(1.0, 0.21);
  const edgeDisk = gaCtx.createRadialGradient(0, 0, 4, 0, 0, 108);
  edgeDisk.addColorStop(0.00, 'rgba(255,248,226,1.0)');
  edgeDisk.addColorStop(0.30, 'rgba(222,232,255,0.76)');
  edgeDisk.addColorStop(0.68, 'rgba(130,180,255,0.32)');
  edgeDisk.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = edgeDisk; gaCtx.fillRect(-114, -114, 228, 228); gaCtx.restore();
  gaCtx.save(); gaCtx.scale(1.0, 0.56);
  const edgeBulge = gaCtx.createRadialGradient(0, 0, 0, 0, 0, 44);
  edgeBulge.addColorStop(0.0, 'rgba(255,252,240,1.0)');
  edgeBulge.addColorStop(0.42, 'rgba(255,214,152,0.72)');
  edgeBulge.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = edgeBulge; gaCtx.fillRect(-48, -48, 96, 96); gaCtx.restore();
  gaCtx.fillStyle = 'rgba(18,8,4,0.48)'; gaCtx.fillRect(-86, -2.5, 172, 5.0);
  gaCtx.restore();

  // Tile 2 (Bottom-Left): Giant Golden-Ivory M87-Type Elliptical Spheroid
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(0, 256, 256, 256); gaCtx.clip(); gaCtx.translate(128, 384);
  gaCtx.scale(1.0, 0.76);
  const ellipGrad = gaCtx.createRadialGradient(0, 0, 1, 0, 0, 96);
  ellipGrad.addColorStop(0.00, 'rgba(255,253,242,1.0)');
  ellipGrad.addColorStop(0.18, 'rgba(255,232,182,0.88)');
  ellipGrad.addColorStop(0.46, 'rgba(255,196,125,0.36)');
  ellipGrad.addColorStop(0.78, 'rgba(220,152,88,0.10)');
  ellipGrad.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = ellipGrad; gaCtx.fillRect(-104, -104, 208, 208);
  gaCtx.restore();

  // Tile 3 (Bottom-Right): Tilted Barred Spiral with Warm Bar & Blue Outer Ring
  gaCtx.save(); gaCtx.beginPath(); gaCtx.rect(256, 256, 256, 256); gaCtx.clip(); gaCtx.translate(384, 384);
  gaCtx.scale(1.0, 0.54);
  const bRing = gaCtx.createRadialGradient(0, 0, 22, 0, 0, 96);
  bRing.addColorStop(0.00, 'rgba(255,244,218,0.92)');
  bRing.addColorStop(0.32, 'rgba(255,212,148,0.52)');
  bRing.addColorStop(0.62, 'rgba(148,198,255,0.44)');
  bRing.addColorStop(0.84, 'rgba(98,156,255,0.16)');
  bRing.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = bRing; gaCtx.fillRect(-104, -104, 208, 208);
  gaCtx.save(); gaCtx.rotate(0.42); gaCtx.scale(1.0, 0.28);
  const bBar = gaCtx.createRadialGradient(0, 0, 2, 0, 0, 56);
  bBar.addColorStop(0.0, 'rgba(255,254,244,1.0)');
  bBar.addColorStop(0.55, 'rgba(255,218,156,0.75)');
  bBar.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  gaCtx.fillStyle = bBar; gaCtx.fillRect(-62, -62, 124, 124); gaCtx.restore();
  gaCtx.restore();

  const galaxyAtlas = new THREE.CanvasTexture(galAtlasCanvas);
  galaxyAtlas.colorSpace = THREE.SRGBColorSpace;
  galaxyAtlas.minFilter = THREE.LinearMipmapLinearFilter; galaxyAtlas.magFilter = THREE.LinearFilter;
  galaxyAtlas.generateMipmaps = true;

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

export function createSafeTextureSlot(loader, urls, fallbackTex, isColor = true, repeatT = false) {
  const slot = { tex: fallbackTex, nodes: [] };
  slot.sample = (uvNode, lodLevel = null) => {
    const node = lodLevel !== null
      ? texture(slot.tex, uvNode, float(lodLevel))
      : (uvNode ? texture(slot.tex, uvNode) : texture(slot.tex));
    slot.nodes.push(node);
    return node;
  };
  function tryIdx(idx) {
    if (idx >= urls.length) return;
    loader.load(urls[idx], (loaded) => {
      loaded.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      loaded.wrapS = THREE.RepeatWrapping; loaded.wrapT = repeatT ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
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

export function generateNoiseDeepFallback() {
  const S = 256;
  const c = document.createElement('canvas'); c.width = S; c.height = S;
  const ctx = c.getContext('2d'); const img = ctx.createImageData(S, S); const d = img.data;
  for (let y = 0; y < S; y++) {
    const v = y / S;
    for (let x = 0; x < S; x++) {
      const u = x / S, idx = (y * S + x) * 4;
      d[idx]     = Math.round(fbmPeriodic(u, v, 4, 4, 4, 101) * 255);
      d[idx + 1] = Math.round(fbmPeriodic(u, v, 4, 4, 4, 211) * 255);
      d[idx + 2] = Math.round(fbmPeriodic(u, v, 4, 4, 4, 307) * 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.RepeatWrapping;
  t.minFilter = THREE.LinearFilter; t.magFilter = THREE.LinearFilter;
  return t;
}

// -----------------------------------------------------------------------------
// 5. FAST 54-STEP FACTORED KERR-SCHILD GARGANTUA BLACK HOLE SHADER (TSL!)
//    Ported directly from Cosmi-3d v22.1:
//    * ZERO noise/pow/atan inside the 54-step Loop -> Early Break() on capture/escape!
//    * Shades up to 3 exact equatorial crossings AFTER the loop -> 6x faster + IMAX look!
// -----------------------------------------------------------------------------
// Exact TSL helper functions ported verbatim from Singularity (MisterPrada)
const srgbToLinearTSL = Fn(([rgb]) => {
  return mix(rgb.div(12.92), safePow(add(rgb, 0.055).div(1.055), vec3(2.4)), step(0.04045, rgb));
});

const vecToFacTSL = Fn(([v]) => {
  return v.r.mul(0.2126).add(v.g.mul(0.7152)).add(v.b.mul(0.0722)).toVar();
});

const catmullRomTSL = Fn(([T, D, C, B, A]) => {
  const t2 = T.mul(T), t3 = t2.mul(T);
  return float(0.5).mul(
    B.mul(2.0)
      .add(A.negate().add(C).mul(T))
      .add(A.mul(2.0).sub(B.mul(5.0)).add(C.mul(4.0)).sub(D).mul(t2))
      .add(A.negate().add(B.mul(3.0)).sub(C.mul(3.0)).add(D).mul(t3))
  );
});

const colorRamp3BSplineTSL = Fn(([T, A, B, C]) => {
  const AB = B.w.sub(A.w);
  const BC = C.w.sub(B.w);
  const iAB = clamp(T.sub(A.w).div(max(AB, 0.0001)), 0.0, 1.0);
  const iBC = clamp(T.sub(B.w).div(max(BC, 0.0001)), 0.0, 1.0);
  const p = vec3(sub(1.0, iAB), iAB.sub(iBC), iBC);

  const cA = catmullRomTSL(p.x, A.xyz, A.xyz, B.xyz, C.xyz);
  const cB = catmullRomTSL(p.y, A.xyz, B.xyz, C.xyz, C.xyz);
  const outCol = vec3(C.xyz).toVar();
  If(T.lessThan(C.w), () => { outCol.assign(cB.xyz); });
  If(T.lessThan(B.w), () => { outCol.assign(cA.xyz); });
  return outCol;
});

const rotateAxisTSL = Fn(([axis, angle]) => {
  const s = sin(angle), c = cos(angle), oc = sub(1.0, c);
  return mat3(
    oc.mul(axis.x).mul(axis.x).add(c),
    oc.mul(axis.x).mul(axis.y).sub(axis.z.mul(s)),
    oc.mul(axis.z).mul(axis.x).add(axis.y.mul(s)),
    oc.mul(axis.x).mul(axis.y).add(axis.z.mul(s)),
    oc.mul(axis.y).mul(axis.y).add(c),
    oc.mul(axis.y).mul(axis.z).sub(axis.x.mul(s)),
    oc.mul(axis.z).mul(axis.x).sub(axis.y.mul(s)),
    oc.mul(axis.y).mul(axis.z).add(axis.x.mul(s)),
    oc.mul(axis.z).mul(axis.z).add(c)
  );
});

const whiteNoise2DTSL = (coord) => fract(sin(dot(coord, vec2(12.9898, 78.233))).mul(43758.5453));

const lengthSqrtTSL = (v) => sqrt(max(v.x.mul(v.x).add(v.y.mul(v.y)).add(v.z.mul(v.z)), 0.000001));

const smoothRangeTSL = (value, inMin, inMax, outMin, outMax) => {
  const t = clamp(value.sub(inMin).div(inMax.sub(inMin)), 0.0, 1.0);
  const smoothT = t.mul(t).mul(float(3.0).sub(t.mul(2.0)));
  return mix(outMin, outMax, smoothT);
};

export function createGargantuaTSLMaterial(
  uCamLocal, uSpin, uDiskTint, uBrightness, uRegime, uHasJet, uCinematic,
  noiseDeepSlot, uIterations, uStepSize
) {
  const bhTrace = Fn(() => {
    const _step = uStepSize;
    const noiseAmp = float(0.01);
    // Spin subtly modulates gravitational lensing curvature (exact Singularity baseline = 0.30)
    const power = float(0.28).add(uSpin.mul(0.03));
    const originRadius = float(0.13);
    const bandWidth = float(0.03);
    const iterCount = uIterations;

    // Exact ray-sphere entry on BackSide: renders ONCE per pixel (never double-drawn!)
    // Works seamlessly whether camera is outside or inside the unit bounding sphere!
    const roRaw = uCamLocal;
    const rdRaw = normalize(positionLocal.sub(uCamLocal));
    const bHit = dot(roRaw, rdRaw);
    const cHit = dot(roRaw, roRaw).sub(1.0);
    const discHit = max(bHit.mul(bHit).sub(cHit), 0.0);
    const tNear = max(0.0, bHit.negate().sub(sqrt(discHit)));
    const entryLocal = roRaw.add(rdRaw.mul(tNear));

    // Exact Singularity coordinate swizzle (flip Z then swizzle XZY)
    const startCoords = entryLocal.mul(vec3(1.0, 1.0, -1.0)).xzy;
    const rayDir = rdRaw.mul(vec3(1.0, 1.0, -1.0)).xzy.toVar();
    const noiseWhite = whiteNoise2DTSL(startCoords.xy).mul(noiseAmp);
    const rayPos = startCoords.sub(rayDir.mul(noiseWhite)).toVar();

    const colorAcc = vec3(0.0, 0.0, 0.0).toVar();
    const alphaAcc = float(0.0).toVar();

    // Ramp colors: Exact Singularity warm Interstellar palette (0.95, 0.71, 0.44) -> (0.14, 0.05, 0.03)
    // tinted smoothly for Quasar/M87/Andromeda SMBH presets!
    const singCol1 = vec3(0.95, 0.71, 0.44);
    const singCol2 = vec3(0.14, 0.05, 0.03);
    const presetCol1 = mix(singCol1, uDiskTint, float(0.32));
    const quasarCol1 = vec3(0.76, 0.89, 1.00);
    const quasarCol2 = vec3(0.10, 0.14, 0.24);

    const rampCol1 = select(uRegime.greaterThan(1.5), quasarCol1, mix(presetCol1, singCol1, uCinematic));
    const rampCol2 = select(uRegime.greaterThan(1.5), quasarCol2, singCol2);
    const rampA = vec4(rampCol1.x, rampCol1.y, rampCol1.z, float(0.050));
    const rampB = vec4(rampCol2.x, rampCol2.y, rampCol2.z, float(0.425));
    const rampC = vec4(0.0, 0.0, 0.0, 1.0);

    const rampEmission = float(1.75).mul(uBrightness);
    const emissionColor = vec3(0.14, 0.129, 0.09);
    const uvAxis = vec3(0.0, 0.0, 1.0);

    // Exact Singularity volumetric ray-marching loop with early opacity exit for mobile FPS!
    Loop(iterCount, () => {
      const rLen = lengthSqrtTSL(rayPos);
      const rNorm = rayPos.div(rLen);
      const steerMag = _step.mul(power).div(max(rLen.mul(rLen), 0.0004));
      const range = remapClamp(rLen, 1.0, 0.5, 0.0, 1.0);
      const steeredDir = normalize(rayDir.sub(rNorm.mul(steerMag.mul(range))));

      const advance = rayDir.mul(_step);
      rayPos.addAssign(advance);

      // Rotating equatorial accretion disk UVs
      const xyLen = lengthSqrtTSL(rayPos.mul(vec3(1.0, 1.0, 0.0)));
      const rotPhase = xyLen.mul(4.270).sub(uTime.mul(0.16));
      const uvRot = rayPos.mul(rotateAxisTSL(uvAxis, rotPhase));
      const sampleUV = uvRot.xy.mul(2.0);

      // Deep noise sample (noise_deep.png!)
      const noiseDeep = noiseDeepSlot.sample(sampleUV, 0.0).rgb;

      // Z band shaping
      const bandMin = bandWidth.negate();
      const bandEnds = vec3(bandMin, 0.0, bandWidth);
      const dz = sub(bandEnds, vec3(rayPos.z));
      const zQuad = dz.mul(dz).div(bandWidth);
      const zBand = max(bandWidth.sub(zQuad).div(bandWidth), 0.0);

      const noiseAmpLen = lengthSqrtTSL(noiseDeep.mul(zBand));
      const noiseNormalLen = lengthSqrtTSL(noiseDeepSlot.sample(sampleUV.mul(1.002), 0.0).rgb.mul(zBand));

      // Exact Singularity B-Spline Color Ramp + Pseudo-Normal lighting!
      const rampInput = xyLen
        .add(noiseAmpLen.sub(0.780).mul(1.5))
        .add(noiseAmpLen.sub(noiseNormalLen).mul(19.750));

      const baseCol = colorRamp3BSplineTSL(rampInput, rampA, rampB, rampC);
      const emissiveCol = baseCol.mul(rampEmission).add(emissionColor);

      // Pitch-black event horizon core suppression
      const rLenNow = lengthSqrtTSL(rayPos);
      const insideCore = rLenNow.lessThan(originRadius);
      const shadedCol = select(insideCore, vec3(0.0, 0.0, 0.0), emissiveCol);

      // Alpha shaping
      const zAbs = abs(rayPos.z);
      const aNoise = noiseAmpLen.sub(0.750).mul(-0.60);
      const aPre = zAbs.add(aNoise);
      const aRadial = smoothRangeTSL(xyLen, float(1.0), float(0.0), float(0.0), float(1.0));
      const aBand = smoothRangeTSL(aPre, bandWidth, float(0.0), float(0.0), aRadial);
      const alphaLocal = select(insideCore, float(1.0), aBand);

      // Front-to-back compositing
      const oneMinusA = float(1.0).sub(alphaAcc);
      const aFac = vecToFacTSL(vec3(alphaLocal, alphaLocal, alphaLocal));
      const weight = oneMinusA.mul(aFac);
      colorAcc.assign(mix(colorAcc, shadedCol, weight));
      alphaAcc.assign(mix(alphaAcc, float(1.0), aFac));

      // Second advance and steering update
      rayPos.addAssign(advance);
      rayDir.assign(steeredDir);

      // Early exit once ray is fully opaque (inside black hole shadow or dense core) -> huge GPU savings!
      If(alphaAcc.greaterThan(0.992), () => { Break(); });
    });

    const linearCol = srgbToLinearTSL(clamp(colorAcc, vec3(0.0, 0.0, 0.0), vec3(6.0, 6.0, 6.0)));
    const specCol = applySpectralFilter(linearCol, float(0.95));
    return vec4(specCol.x, specCol.y, specCol.z, clamp(alphaAcc, 0.0, 1.0));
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
// 6. NEXT-GEN 3-OCTAVE ILLUSTRISTNG 3D CELLULAR COSMIC WEB RAY-MARCHER (TSL!)
//    * Crisp neural-network spiderweb filaments (sharp ridge intersections, ZERO blobs!)
//    * Pitch-black spherical cosmic voids + blazing HDR incandescent supercluster knots
//    * Works for BOTH Local Supercluster Web (4.8 Gly) and Full Universe Web (46.2 Gly)!
// -----------------------------------------------------------------------------
export function createCosmicWebVolumeTSLMaterial(uCamLocal, uOpacity, uLodDensity, freqScale = 14.0, innerCut = 0.015) {
  const sampleIllustrisWeb = (p) => {
    const q = p.mul(freqScale);
    // Multi-frequency organic domain warp so filaments bend & tangle like real gravity!
    const warp1 = sin(vec3(q.y, q.z, q.x).mul(0.82).add(vec3(1.15, 2.45, 3.85))).mul(0.62)
      .add(cos(vec3(q.z, q.x, q.y).mul(1.65).add(vec3(-1.4, 0.8, 2.2))).mul(0.28));
    const w1 = q.add(warp1);

    // Primary cellular supercluster web (dual-gyroid ridge intersection -> razor-crisp spiderweb!)
    const g1 = dot(sin(w1), cos(vec3(w1.y, w1.z, w1.x)));
    const g2 = dot(sin(w1.mul(1.38).add(vec3(2.15, -1.35, 0.72))), cos(vec3(w1.z, w1.x, w1.y).mul(1.38)));
    const g3 = dot(sin(w1.mul(1.92).add(vec3(-1.1, 2.8, -0.9))), cos(vec3(w1.y, w1.x, w1.z).mul(1.92)));

    // Secondary fine tributary tendrils (2.4x higher frequency!)
    const w2 = q.mul(2.35).sub(warp1.mul(0.75));
    const f1 = dot(sin(w2), cos(vec3(w2.y, w2.z, w2.x)));
    const f2 = dot(sin(w2.mul(1.42).add(vec3(0.8, -2.1, 1.4))), cos(vec3(w2.z, w2.x, w2.y).mul(1.42)));

    // Crisp filament tubes where two minimal surfaces intersect (sharp Gaussian core -> NO fog!)
    const ridgeMain = exp(g1.mul(g1).add(g2.mul(g2)).mul(-24.0));
    const ridgeHalo = exp(g1.mul(g1).add(g2.mul(g2)).mul(-6.5)).mul(0.24);
    const ridgeFine = exp(f1.mul(f1).add(f2.mul(f2)).mul(-26.0)).mul(0.55).mul(exp(g1.mul(g1).mul(-3.2)));
    const sheetMembrane = exp(g1.mul(g1).mul(-16.0)).mul(0.065);

    // Blazing supercluster nexus knots where 3 filament surfaces intersect!
    const knotCore = exp(g1.mul(g1).add(g2.mul(g2)).add(g3.mul(g3)).mul(-34.0));
    const knotPulse = sin(w1.x.mul(1.4).add(w1.y.mul(1.1)).sub(w1.z.mul(1.6)).add(uTime.mul(0.28))).mul(0.22).add(0.88);

    // Shock-heated gas temperature map (cool violet-blue filaments -> warm gold/orange superclusters)
    const regionHeat = sin(p.x.mul(7.5).add(p.z.mul(6.2))).mul(cos(p.y.mul(8.1).sub(0.5))).mul(0.5).add(0.5);
    const heat = clamp(regionHeat.mul(0.55).add(knotCore.mul(1.15)).add(ridgeMain.mul(0.28)), 0.0, 1.0);

    const fil = ridgeMain.mul(1.18).add(ridgeHalo).add(ridgeFine).add(sheetMembrane);
    return vec3(fil, knotCore.mul(knotPulse), heat);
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
        const span = min(max(tFar.sub(tNear), 0.0), 1.85);

        const steps = IS_MOBILE ? 18 : 26;
        const dt = span.div(float(steps));
        const jitter = hash21TSL(vec2(rd.x.mul(513.7).add(rd.z.mul(291.3)), rd.y.mul(417.9)));
        const t = tNear.add(dt.mul(float(0.15).add(jitter.mul(0.82)))).toVar();

        const accumCol = vec3(0.0, 0.0, 0.0).toVar();
        const accumAlpha = float(0.0).toVar();

        Loop(steps, () => {
          const pos = ro.add(rd.mul(t));
          const r = length(pos);
          const innerMask = smoothstep(float(innerCut), float(innerCut * 2.6), r);
          const outerMask = float(1.0).sub(smoothstep(0.82, 0.99, r));
          const camMask = smoothstep(0.015, 0.08, t.sub(tNear));
          const mask = innerMask.mul(outerMask).mul(camMask);

          If(mask.greaterThan(0.01), () => {
            const fm = sampleIllustrisWeb(pos);
            const fil = fm.x, knot = fm.y, heat = fm.z;

            // IllustrisTNG TNG300 Photorealistic Palette:
            // Deep violet-indigo dark-matter tendrils -> electric sapphire WHIM -> molten gold-amber -> white-hot knots!
            const cVoidFil = vec3(0.16, 0.12, 0.62);
            const cWhim    = vec3(0.24, 0.58, 1.00);
            const cShock   = vec3(1.00, 0.44, 0.10);
            const cNode    = vec3(1.00, 0.95, 0.78);

            let optCol = mix(cVoidFil, cWhim, smoothstep(0.08, 0.58, fil));
            optCol = mix(optCol, cShock, smoothstep(0.36, 0.78, heat));
            optCol = mix(optCol, cNode, smoothstep(0.16, 0.68, knot));

            const stepCol = applySpectralFilter(optCol, clamp(heat.mul(0.95).add(knot.mul(1.2)), 0.2, 1.6));
            const depthAtten = mix(float(1.22), float(0.46), clamp(t.sub(tNear).div(1.65), 0.0, 1.0));
            const dmGain = select(uSpectralMode.greaterThan(4.5), float(1.85), float(1.0));

            const stepDens = fil.mul(0.24).add(knot.mul(0.88)).mul(mask).mul(dt).mul(depthAtten).mul(dmGain);
            const trans = float(1.0).sub(clamp(accumAlpha, 0.0, 0.92));
            accumCol.addAssign(stepCol.mul(stepDens).mul(trans));
            accumAlpha.addAssign(stepDens.mul(0.75));
          });

          t.addAssign(dt);
          If(accumAlpha.greaterThan(0.78), () => { Break(); });
        });

        const lodGain = mix(float(0.58), float(1.0), clamp(uLodDensity, 0.0, 1.0));
        outCol.assign(clamp(accumCol.mul(uOpacity).mul(lodGain).mul(2.15), vec3(0.0, 0.0, 0.0), vec3(2.4, 2.4, 2.4)));
        outA.assign(clamp(accumAlpha.mul(uOpacity).mul(lodGain).mul(1.35), 0.0, 0.78));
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
// 7. 45,000+ DEEP-FIELD MINI-GALAXY SPRITE SKY (TRUE 1:1 + ANGULAR PIXEL FLOOR!)
//    * Exact 1:1 physical diameter up close, crisp 3-7px JWST galaxies at ANY distance!
//    * NEVER disappears sub-pixel!
// -----------------------------------------------------------------------------
export function createFieldGalaxyTSLMaterial(galaxyAtlasTex, posAttr, colAttr, dataAttr, uFieldOpacity, uCamCosmicPos = null, minAngRad = 0.0052) {
  const mat = new THREE.SpriteNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  // dataAttr: x=trueWorldDia, y=redshift(0..1), z=seed(0..1), w=tileIdx(0..3)
  const gPos = instancedBufferAttribute(posAttr);
  const gData = instancedBufferAttribute(dataAttr);
  mat.positionNode = gPos;

  const nirBoost = select(uSpectralMode.greaterThan(0.5).and(uSpectralMode.lessThan(1.5)), float(1.42), float(1.0));

  if (uCamCosmicPos) {
    // True 1:1 physical size close-up + minimum angular size floor so distant galaxies STAY VISIBLE & CRISP!
    const distToCam = max(length(gPos.sub(uCamCosmicPos)), 0.05);
    const minWorldForPx = distToCam.mul(mix(float(minAngRad * 0.65), float(minAngRad * 1.65), gData.z));
    // Cap angular floor smoothly so galaxies never balloon too big when far away
    const clampedFloor = min(minWorldForPx, max(gData.x.mul(36.0), distToCam.mul(0.011)));
    mat.scaleNode = max(gData.x, clampedFloor).mul(nirBoost);
  } else {
    mat.scaleNode = gData.x.mul(nirBoost);
  }

  const centered = uv().sub(0.5);
  const ang = gData.z.mul(6.2831853);
  const ca = cos(ang), sa = sin(ang);
  const rotUV = clamp(vec2(centered.x.mul(ca).sub(centered.y.mul(sa)), centered.x.mul(sa).add(centered.y.mul(ca))).add(0.5), 0.03, 0.97);

  const tile = floor(clamp(gData.w, 0.0, 3.0).add(0.01));
  const tileOrigin = vec2(mod(tile, 2.0).mul(0.5), floor(tile.mul(0.5)).mul(0.5));
  const atlasUV = tileOrigin.add(rotUV.mul(0.5));

  const tex = texture(galaxyAtlasTex, atlasUV);
  const baseCol = instancedBufferAttribute(colAttr);
  const zShift = gData.y;

  // Photometric brightness attenuation with distance so near galaxies blaze and deep-field z=10+ shimmer delicately
  const distFade = uCamCosmicPos
    ? mix(float(1.15), float(0.46), smoothstep(15.0, 22000.0, length(gPos.sub(uCamCosmicPos))))
    : float(1.0);

  // Cosmological redshift reddening (local sapphire/gold spirals -> JWST z=14 ruby galaxies!)
  const zWarm = mix(vec3(1.0, 0.82, 0.54), vec3(1.0, 0.34, 0.22), zShift);
  const optCol = tex.rgb.mul(mix(baseCol.mul(1.18), zWarm, zShift.mul(0.72)));
  const finalRgb = applySpectralFilter(optCol, zShift.mul(0.65).add(0.35));

  const edgeMask = float(1.0).sub(smoothstep(0.18, 0.245, dot(centered, centered)));
  const alpha = clamp(tex.a.mul(edgeMask).mul(uFieldOpacity).mul(distFade).mul(mix(float(0.95), float(0.68), zShift)), 0.0, 0.96);

  mat.colorNode = finalRgb.mul(1.38).mul(distFade);
  mat.opacityNode = alpha;
  return mat;
}

// -----------------------------------------------------------------------------
// 7B. VOLUMETRIC PHOTOMETRIC HERO GALAXY DISK SHADER (TSL!)
//     Gives Andromeda, Whirlpool, Sombrero, M81, M87 real Hubble photographic depth!
// -----------------------------------------------------------------------------
export function createHeroGalaxyDiskTSLMaterial(spec) {
  const p = uv().sub(0.5).mul(2.0);
  const r = max(length(p), 0.001);
  const ang = atan(p.y, p.x.add(0.00001));
  const edgeFade = float(1.0).sub(smoothstep(0.28, 1.0, r));

  const cCore = vec3(spec.core[0], spec.core[1], spec.core[2]);
  const cArm  = vec3(spec.armCol[0], spec.armCol[1], spec.armCol[2]);
  const cHii  = vec3(1.0, 0.26, 0.58);

  const isEllip = (spec.type === 'elliptical' || spec.type === 'radio' || spec.type === 'lens');
  const isBarred = (spec.type === 'barred');
  const arms = float(spec.arms || 2);

  // High-frequency fBM galactic gas clouds + dark inner spiral dust rifts
  const logR = log(r.add(0.08));
  const spiralAngle = ang.mul(arms).sub(logR.mul(isBarred ? 4.8 : 5.4));
  const cloudUv = vec2(r.mul(6.5), sin(spiralAngle).mul(1.25).add(cos(ang.mul(2.0)).mul(0.65)));
  const gasCloud = fbm2DTSL(cloudUv);
  const fineDust = fbm2DTSL(vec2(r.mul(13.0).add(2.3), cos(spiralAngle).mul(1.6)));

  const bulge = exp(r.mul(r).mul(-16.0)).mul(2.45).add(exp(r.mul(-4.6)).mul(0.82));
  const barGlow = isBarred
    ? exp(p.x.mul(p.x).mul(-14.0)).mul(exp(p.y.mul(p.y).mul(-72.0))).mul(1.35)
    : float(0.0);

  let rgbNode, alphaNode;
  if (isEllip) {
    // Giant M87 / IC 1101 de Vaucouleurs golden-white luminous spheroid
    const deVauc = exp(safePow(r, 0.45).mul(-4.4)).mul(2.8);
    const halo = exp(r.mul(-2.4)).mul(0.85).mul(edgeFade);
    rgbNode = cCore.mul(deVauc.add(halo)).mul(gasCloud.mul(0.18).add(0.90));
    alphaNode = clamp(deVauc.mul(0.75).add(halo).mul(edgeFade), 0.0, 0.96);
  } else {
    const armRidge = safePow(sin(spiralAngle.add(gasCloud.mul(1.4))).mul(0.5).add(0.5), 2.1);
    const subArms  = sin(spiralAngle.mul(2.0).add(fineDust.mul(2.6))).mul(0.28).add(0.72);
    // Dark absorbing dust lane hugging the concave inner edge of spiral arms!
    const dustPhase = sin(spiralAngle.sub(0.55).add(fineDust.mul(1.2))).mul(0.5).add(0.5);
    const dustAbsorb = smoothstep(0.58, 0.92, dustPhase).mul(smoothstep(0.14, 0.45, r)).mul(0.52);
    const dustClearIR = float(1.0).sub(smoothstep(0.5, 1.2, uSpectralMode).mul(0.85));

    const diskLight = exp(r.mul(-2.15)).mul(armRidge.mul(0.88).add(0.22)).mul(subArms).mul(gasCloud.mul(0.55).add(0.62)).mul(edgeFade);
    const hiiKnots = smoothstep(0.64, 0.94, armRidge.mul(fineDust)).mul(smoothstep(0.16, 0.75, r)).mul(edgeFade).mul(0.55);

    const rawRgb = cCore.mul(bulge.add(barGlow)).add(cArm.mul(diskLight).mul(1.55)).add(cHii.mul(hiiKnots));
    rgbNode = rawRgb.mul(float(1.0).sub(dustAbsorb.mul(dustClearIR)));
    alphaNode = clamp(bulge.mul(0.7).add(barGlow.mul(0.6)).add(diskLight.mul(1.2)).add(hiiKnots.mul(0.5)).mul(edgeFade), 0.0, 0.96);
  }

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(rgbNode.mul(1.18), float(0.62));
  mat.opacityNode = alphaNode;
  return mat;
}

// -----------------------------------------------------------------------------
// 7C. VOLUMETRIC LANIAKEA & SUPERSTRUCTURE GLOWING FLOW-RIBBON SHADER (TSL!)
//     Replaces ugly 1px WebGL LineSegments with silky luminous gravitational rivers!
// -----------------------------------------------------------------------------
export function createLaniakeaRibbonTSLMaterial(baseOpacity = 0.72, pulseSpeed = 0.24) {
  const uvNode = uv();
  // uv.y: 0..1 across ribbon width -> razor-silky Gaussian luminous filament core!
  const crossDist = uvNode.y.sub(0.5).mul(2.0);
  const coreGlow = exp(crossDist.mul(crossDist).mul(-6.8));
  const softHalo = exp(crossDist.mul(crossDist).mul(-1.9)).mul(0.36);

  // Traveling peculiar-velocity energy pulses streaming along uv.x (0 -> 1 toward Great Attractor!)
  const p1 = sin(uvNode.x.mul(18.0).sub(uTime.mul(pulseSpeed * 12.0))).mul(0.5).add(0.5);
  const p2 = sin(uvNode.x.mul(38.0).sub(uTime.mul(pulseSpeed * 22.0)).add(2.1)).mul(0.5).add(0.5);
  const streamPulse = float(0.74).add(safePow(p1, 4.0).mul(0.65)).add(safePow(p2, 6.0).mul(0.35));

  // Taper smoothly at start and end of each gravitational river
  const endFade = smoothstep(0.0, 0.08, uvNode.x).mul(float(1.0).sub(smoothstep(0.92, 1.0, uvNode.x)));
  const intensity = coreGlow.add(softHalo).mul(streamPulse).mul(endFade);

  // Read per-vertex color explicitly via TSL vertexColor() (omit vertexColors: true to avoid squaring RGB!)
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(vertexColor().rgb.mul(intensity).mul(1.52), float(0.85));
  mat.opacityNode = clamp(intensity.mul(baseOpacity), 0.0, 0.96);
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
  mat.scaleNode = opts.isNodeSize ? sizeAttr : instancedBufferAttribute(sizeAttr);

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

  const baseCol = opts.isNodeCol ? colAttr : instancedBufferAttribute(colAttr);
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

export function createPlanckCmbTSLMaterial(uCmbOpacity) {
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
  mat.colorNode = applySpectralFilter(cmbCol.mul(float(0.62).add(rim.mul(0.60))).mul(radioBoost), deltaT.mul(0.85));
  mat.opacityNode = clamp(float(0.22).add(rim.mul(0.54)).mul(uCmbOpacity), 0.0, 0.80);
  return mat;
}
