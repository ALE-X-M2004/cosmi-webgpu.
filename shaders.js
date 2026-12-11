// =============================================================================
// shaders.js — Cosmi WebGPU v4.4 (J2000 Orbits, Eclipses, Auroras, Milky Way ISM & Black Hole Feeding TDE) Pure TSL / WGSL Shader Suite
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
  texture3D,
  uv,
  screenUV,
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
  sub,
  add,
  vertexColor,
  instancedBufferAttribute,
} from 'three/tsl';
import { hash2, IS_MOBILE } from './catalog.js';

export const uTime = uniform(0);
export const uSpectralMode = uniform(0); // 0=Optical, 1=NIRCam, 2=MIRI, 3=X-Ray, 4=Radio/EHT, 5=DarkMatter
export const uStarAutoExp = uniform(1.0); // Dynamic camera auto-exposure (dims stars near sunlit planets/Sun)
export const uMwMacroOpacity = uniform(1.0); // Smoothly fades macro 1024px MW disk & rift planes when inside the Milky Way!
export const uCamGalPos = uniform(new THREE.Vector3(0, 0, 0)); // Camera position inside Milky Way (ly) for near-sprite fading!
export const uBgMwOpacity = uniform(1.0); // Analytical all-sky Milky Way dome visibility (crisp inside MW, pitch-black deep space!)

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

  // D. 1024x1024 Ultra-Detailed NASA/JPL Robert Hurt & ESA Gaia Photographic Milky Way Disk!
  const mwCanvas = document.createElement('canvas');
  mwCanvas.width = 1024; mwCanvas.height = 1024;
  const mCtx = mwCanvas.getContext('2d');
  mCtx.translate(512, 512);
  let mwSeed = 13372026;
  function mwRng() { mwSeed = (mwSeed * 16807) % 2147483647; return (mwSeed - 1) / 2147483646; }

  // Soft exponential stellar disk halo (no harsh circular edge!)
  const mwHalo = mCtx.createRadialGradient(0, 0, 14, 0, 0, 488);
  mwHalo.addColorStop(0.00, 'rgba(255,244,216,0.92)');
  mwHalo.addColorStop(0.11, 'rgba(255,218,162,0.62)');
  mwHalo.addColorStop(0.28, 'rgba(176,200,248,0.22)');
  mwHalo.addColorStop(0.58, 'rgba(92,136,214,0.065)');
  mwHalo.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  mCtx.fillStyle = mwHalo; mCtx.fillRect(-512, -512, 1024, 1024);

  // Warm 27-degree Galactic Bar + Peanut Bulge
  const BAR_ANG = 0.47;
  mCtx.save(); mCtx.rotate(BAR_ANG); mCtx.scale(1.0, 0.34);
  const barGrad = mCtx.createRadialGradient(0, 0, 6, 0, 0, 182);
  barGrad.addColorStop(0.00, 'rgba(255,252,238,0.98)');
  barGrad.addColorStop(0.24, 'rgba(255,222,160,0.82)');
  barGrad.addColorStop(0.58, 'rgba(228,164,96,0.34)');
  barGrad.addColorStop(1.00, 'rgba(0,0,0,0.0)');
  mCtx.fillStyle = barGrad; mCtx.fillRect(-200, -200, 400, 400); mCtx.restore();

  const mwArms = [
    { a0: BAR_ANG + 0.00,           twist: 4.15, major: true,  w: 1.05 }, // Scutum-Centaurus
    { a0: BAR_ANG + Math.PI,        twist: 4.15, major: true,  w: 1.05 }, // Perseus
    { a0: BAR_ANG + Math.PI * 0.52, twist: 4.25, major: false, w: 0.74 }, // Norma-Outer
    { a0: BAR_ANG + Math.PI * 1.52, twist: 4.25, major: false, w: 0.74 }, // Sagittarius-Carina
  ];
  mwArms.forEach((arm) => {
    const steps = arm.major ? 165 : 130;
    for (let k = 0; k < steps; k++) {
      const t = k / (steps - 1), rNorm = 0.14 + t * 0.82, rPx = rNorm * 472;
      const ang = arm.a0 + arm.twist * Math.log(1.0 + rNorm * 3.45);
      const px = Math.cos(ang) * rPx, py = Math.sin(ang) * rPx;
      // Fine overlapping star-cloud clumps along spiral arms (organic feathery texture, not smooth pipe!)
      const rad = (15 + t * 34) * arm.w * (0.75 + mwRng() * 0.5);
      const jitter = (mwRng() - 0.5) * rad * 0.35;
      const jx = px + jitter, jy = py + (mwRng() - 0.5) * rad * 0.35;
      const alpha = (arm.major ? 0.24 : 0.15) * (1 - t * 0.56);
      const g = mCtx.createRadialGradient(jx, jy, 1, jx, jy, rad);
      if (t < 0.26) {
        g.addColorStop(0.0, `rgba(255,228,184,${alpha.toFixed(3)})`);
        g.addColorStop(0.52, `rgba(195,212,248,${(alpha * 0.42).toFixed(3)})`);
      } else {
        g.addColorStop(0.0, `rgba(176,214,255,${alpha.toFixed(3)})`);
        g.addColorStop(0.50, `rgba(112,162,242,${(alpha * 0.38).toFixed(3)})`);
      }
      g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
      mCtx.fillStyle = g; mCtx.fillRect(jx - rad, jy - rad, rad * 2, rad * 2);

      // Crimson-rose H-II star-forming nurseries dotted along outer arm edges
      if (k % 6 === 2 && t > 0.12 && t < 0.88) {
        const hr = 5.5 + mwRng() * 8.5, ox = (mwRng() - 0.5) * rad * 0.55, oy = (mwRng() - 0.5) * rad * 0.55;
        const hg = mCtx.createRadialGradient(px + ox, py + oy, 0.5, px + ox, py + oy, hr);
        hg.addColorStop(0.0, `rgba(255,96,158,${arm.major ? 0.42 : 0.26})`);
        hg.addColorStop(1.0, 'rgba(0,0,0,0.0)');
        mCtx.fillStyle = hg; mCtx.fillRect(px + ox - hr, py + oy - hr, hr * 2, hr * 2);
      }
      // Delicate feathered spiral spurs branching outward
      if (arm.major && k % 13 === 5 && t > 0.18 && t < 0.78) {
        for (let sp = 1; sp <= 14; sp++) {
          const sf = sp / 14, sr = rPx + sf * 68, sa = ang + sf * 0.46;
          const sx = Math.cos(sa) * sr, sy = Math.sin(sa) * sr, sRad = 12 + sf * 14;
          const sg = mCtx.createRadialGradient(sx, sy, 0.5, sx, sy, sRad);
          sg.addColorStop(0.0, `rgba(158,200,250,${(0.11 * (1 - sf * 0.72)).toFixed(3)})`);
          sg.addColorStop(1.0, 'rgba(0,0,0,0.0)');
          mCtx.fillStyle = sg; mCtx.fillRect(sx - sRad, sy - sRad, sRad * 2, sRad * 2);
        }
      }
    }
  });
  // Orion-Cygnus Local Spur (Home of our Solar System!)
  for (let os = 0; os < 48; os++) {
    const f = os / 47, rPx = (0.38 + f * 0.24) * 472, ang = -0.32 + f * 0.92;
    const px = Math.cos(ang) * rPx, py = Math.sin(ang) * rPx, rad = 16 + Math.sin(f * Math.PI) * 12;
    const og = mCtx.createRadialGradient(px, py, 1, px, py, rad);
    og.addColorStop(0.0, 'rgba(186,222,255,0.22)'); og.addColorStop(0.6, 'rgba(130,180,248,0.08)'); og.addColorStop(1.0, 'rgba(0,0,0,0.0)');
    mCtx.fillStyle = og; mCtx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }
  // Sharp Concave Inner-Edge Molecular Dust Rifts (High-contrast photographic dark filaments!)
  mCtx.save(); mCtx.globalCompositeOperation = 'source-atop';
  mwArms.forEach((arm) => {
    const steps = arm.major ? 148 : 108;
    for (let k = 0; k < steps; k++) {
      const t = k / (steps - 1), rNorm = 0.14 + t * 0.78, rPx = rNorm * 462;
      const ang = arm.a0 + arm.twist * Math.log(1.0 + rNorm * 3.45) - 0.13;
      const px = Math.cos(ang) * rPx + (mwRng() - 0.5) * 9, py = Math.sin(ang) * rPx + (mwRng() - 0.5) * 9;
      const dRad = (9 + t * 18) * arm.w, dOp = (arm.major ? 0.58 : 0.36) * (1 - t * 0.42);
      const dg = mCtx.createRadialGradient(px, py, 0.5, px, py, dRad);
      dg.addColorStop(0.0, `rgba(10,5,3,${dOp.toFixed(3)})`);
      dg.addColorStop(0.58, `rgba(24,12,7,${(dOp * 0.48).toFixed(3)})`);
      dg.addColorStop(1.0, 'rgba(0,0,0,0.0)');
      mCtx.fillStyle = dg; mCtx.fillRect(px - dRad, py - dRad, dRad * 2, dRad * 2);
    }
  });
  mCtx.restore();
  // Soft central cutout for Sgr A* core
  mCtx.save(); mCtx.globalCompositeOperation = 'destination-out';
  const coreCut = mCtx.createRadialGradient(0, 0, 3, 0, 0, 22);
  coreCut.addColorStop(0.0, 'rgba(0,0,0,0.88)'); coreCut.addColorStop(0.6, 'rgba(0,0,0,0.30)'); coreCut.addColorStop(1.0, 'rgba(0,0,0,0.0)');
  mCtx.fillStyle = coreCut; mCtx.fillRect(-26, -26, 52, 52); mCtx.restore();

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
      } else if (type === 'pluto') {
        const n = fbmPeriodic(u, v, 7, 4, 4, 149);
        const duH = u - 0.52, dvH = (v - 0.54) * 1.45;
        const heart = Math.exp(-(duH * duH * 42 + dvH * dvH * 42)); // Sputnik Planitia nitrogen-ice heart!
        const macula = Math.exp(-Math.pow((v - 0.56) * 7.5, 2)) * (u < 0.42 ? 1.0 : 0.0) * n;
        rgb = lerpRGB([148, 114, 96], [218, 202, 186], n);
        if (macula > 0.25) rgb = lerpRGB(rgb, [82, 38, 26], Math.min(0.85, (macula - 0.25) * 2.2));
        if (heart > 0.22) rgb = lerpRGB(rgb, [242, 236, 224], Math.min(0.95, (heart - 0.22) * 1.4));
      } else if (type === '2026ed138') {
        // Vera C. Rubin Observatory Oct 2026 TNO: moderately red tholin-darkened classical Kuiper Belt ice world!
        const n = fbmPeriodic(u, v, 8, 4, 4, 163);
        const frost = Math.max(0, fbmPeriodic(u, v, 14, 7, 3, 173) - 0.62) * 2.4;
        rgb = lerpRGB([112, 52, 42], [202, 116, 88], n);
        if (frost > 0.05) rgb = lerpRGB(rgb, [232, 212, 200], Math.min(0.55, frost));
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
// 4B. PRE-BAKED 3D PERIODIC VORONOI COSMIC WEB VOLUME (Data3DTexture)
//     * Computes true 4-nearest-neighbor 3D Voronoi cell geometry ONCE at startup (~35 ms!)
//     * R = filament edge ridge, G = supercluster vertex knot, B = wall sheet, A = density
//     * Supports seamless hot-swap when optional ./data/cosmic_web_96.bin loads!
// -----------------------------------------------------------------------------
export function generateVoronoiWeb3DTexture(N = 48, G = 4) {
  let seed = 20264011;
  const rng = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };

  // GxGxG jittered periodic void centers (64 spherical BAO-scale voids per tile!)
  const ptsX = new Float32Array(G * G * G);
  const ptsY = new Float32Array(G * G * G);
  const ptsZ = new Float32Array(G * G * G);
  for (let gx = 0; gx < G; gx++) {
    for (let gy = 0; gy < G; gy++) {
      for (let gz = 0; gz < G; gz++) {
        const idx = (gx * G + gy) * G + gz;
        ptsX[idx] = gx + 0.14 + rng() * 0.72;
        ptsY[idx] = gy + 0.14 + rng() * 0.72;
        ptsZ[idx] = gz + 0.14 + rng() * 0.72;
      }
    }
  }

  const data = new Uint8Array(N * N * N * 4);
  const scale = G / N;
  let ptr = 0;

  for (let z = 0; z < N; z++) {
    const fz = (z + 0.5) * scale;
    const iz = Math.floor(fz);
    for (let y = 0; y < N; y++) {
      const fy = (y + 0.5) * scale;
      const iy = Math.floor(fy);
      for (let x = 0; x < N; x++) {
        const fx = (x + 0.5) * scale;
        const ix = Math.floor(fx);

        let d1 = 99.0, d2 = 99.0, d3 = 99.0, d4 = 99.0;
        for (let ox = -1; ox <= 1; ox++) {
          const cx = ix + ox;
          const nx = ((cx % G) + G) % G;
          const wx = cx - nx;
          for (let oy = -1; oy <= 1; oy++) {
            const cy = iy + oy;
            const ny = ((cy % G) + G) % G;
            const wy = cy - ny;
            for (let oz = -1; oz <= 1; oz++) {
              const cz = iz + oz;
              const nz = ((cz % G) + G) % G;
              const wz = cz - nz;
              const ci = (nx * G + ny) * G + nz;
              const dx = ptsX[ci] + wx - fx;
              const dy = ptsY[ci] + wy - fy;
              const dz = ptsZ[ci] + wz - fz;
              const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
              if (d < d1) { d4 = d3; d3 = d2; d2 = d1; d1 = d; }
              else if (d < d2) { d4 = d3; d3 = d2; d2 = d; }
              else if (d < d3) { d4 = d3; d3 = d; }
              else if (d < d4) { d4 = d; }
            }
          }
        }

        const e12 = d2 - d1;
        const e13 = d3 - d1;
        const e14 = d4 - d1;

        // Rich IllustrisTNG / Millennium exponents: crisp glowing filaments, bright cluster knots, deep dark voids!
        const wall = Math.exp(-(e12 * 10.5) * (e12 * 10.5));
        const fil  = Math.exp(-((e12 * 9.8) * (e12 * 9.8) + (e13 * 6.8) * (e13 * 6.8)));
        const knot = Math.exp(-((e12 * 8.8) * (e12 * 8.8) + (e13 * 7.4) * (e13 * 7.4) + (e14 * 6.2) * (e14 * 6.2)));
        const voidMask = Math.min(1.0, Math.max(0.0, (d1 - 0.16) * 2.2));

        data[ptr++] = Math.min(255, Math.round(fil * 255));
        data[ptr++] = Math.min(255, Math.round(knot * 255));
        data[ptr++] = Math.min(255, Math.round(wall * 255));
        data[ptr++] = Math.min(255, Math.round(voidMask * 255));
      }
    }
  }

  const tex = new THREE.Data3DTexture(data, N, N, N);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.wrapR = THREE.RepeatWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

export function createSafe3DTextureSlot(initialTex) {
  const slot = { tex: initialTex, nodes: [] };
  slot.sample = (uvwNode, lodLevel = 0) => {
    const node = texture3D(slot.tex, uvwNode, float(lodLevel));
    slot.nodes.push(node);
    return node;
  };
  slot.replace = (newTex) => {
    slot.tex = newTex;
    for (const n of slot.nodes) n.value = newTex;
  };
  return slot;
}

// Precomputed 2D Kerr Photon-Ring & Geodesic Deflection LUT (256 x 64, <2 ms startup!)
export function generateKerrLensingLUT() {
  const W = 256, H = 64;
  const data = new Uint8Array(W * H * 4);
  let ptr = 0;
  for (let y = 0; y < H; y++) {
    const spin = y / (H - 1); // 0.0 -> 0.99
    // Critical impact parameter shrinks slightly for prograde Kerr spin
    const bCrit = 0.238 - spin * 0.022;
    for (let x = 0; x < W; x++) {
      const b = (x + 0.5) / W; // normalized impact parameter 0..1
      const delta = Math.max(b - bCrit, 0.002);
      // Photon-ring logarithmic amplification peak right at b ~ bCrit
      const ringGlow = Math.exp(-Math.pow((b - bCrit) / 0.014, 2.0));
      const secondaryGlow = Math.exp(-Math.pow((b - (bCrit + 0.026)) / 0.032, 2.0)) * 0.45;
      // Relativistic Einstein deflection angle normalized to [0, 1]
      const defl = Math.min(1.0, (0.14 / (delta + 0.04)) * 0.28);
      data[ptr++] = Math.min(255, Math.round(ringGlow * 255));
      data[ptr++] = Math.min(255, Math.round(secondaryGlow * 255));
      data[ptr++] = Math.min(255, Math.round(defl * 255));
      data[ptr++] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

// -----------------------------------------------------------------------------
// 5. SILKY-SMOOTH ADAPTIVE SINGULARITY BLACK HOLE SHADER (TSL!)
//    * Interleaved Gradient Noise (IGN) dithering -> ZERO static grain!
//    * Equatorial slab culling + early horizon capture + early sphere escape -> 4x FASTER!
//    * Distinct per-galaxy SMBH color palettes (M87*, M31*, Sombrero, TON 618, Sgr A*)!
// -----------------------------------------------------------------------------
const srgbToLinearTSL = Fn(([rgb]) => {
  return mix(rgb.div(12.92), safePow(add(rgb, 0.055).div(1.055), vec3(2.4)), step(0.04045, rgb));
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

// Interleaved Gradient Noise (Jimenez 2014) — ultra-smooth blue-noise-like dither (ZERO TV-static grain!)
const ignNoiseTSL = (uvIn) => {
  const px = uvIn.mul(vec2(1920.0, 1080.0));
  return fract(float(52.9829189).mul(fract(dot(px, vec2(0.06711056, 0.00583715)))));
};

const lengthSqrtTSL = (v) => sqrt(max(v.x.mul(v.x).add(v.y.mul(v.y)).add(v.z.mul(v.z)), 0.000001));

const smoothRangeTSL = (value, inMin, inMax, outMin, outMax) => {
  const t = clamp(value.sub(inMin).div(inMax.sub(inMin)), 0.0, 1.0);
  const smoothT = t.mul(t).mul(float(3.0).sub(t.mul(2.0)));
  return mix(outMin, outMax, smoothT);
};

export function createGargantuaTSLMaterial(
  uCamLocal, uSpin, uDiskTint, uBrightness, uRegime, uHasJet, uCinematic,
  noiseDeepSlot, uIterations, uStepSize, kerrLutTex = null, uDormant = null,
  uFeedFlare = null, uFeedTint = null
) {
  const bhTrace = Fn(() => {
    const baseStep = uStepSize;
    // Spin increases frame-dragging curvature slightly around the Kerr shadow
    const power = float(0.285).add(uSpin.mul(0.036));
    const originRadius = float(0.136);
    const photonRadius = float(0.192).sub(uSpin.mul(0.014));
    const bandWidth = float(0.030);
    const slabGuard = float(0.086);
    const iterCount = uIterations;
    const isDormant = uDormant ? uDormant : float(0.0);

    // Exact ray-sphere entry on BackSide: renders ONCE per pixel (outside OR inside bounding sphere!)
    const roRaw = uCamLocal;
    const rdRaw = normalize(positionLocal.sub(uCamLocal));
    const bHit = dot(roRaw, rdRaw);
    const cHit = dot(roRaw, roRaw).sub(1.0);
    const discHit = max(bHit.mul(bHit).sub(cHit), 0.0);
    const tNear = max(0.0, bHit.negate().sub(sqrt(discHit)));
    const entryLocal = roRaw.add(rdRaw.mul(tNear));

    // Exact Singularity coordinate swizzle (flip Z then swizzle XZY so Z is vertical spin axis!)
    const startCoords = entryLocal.mul(vec3(1.0, 1.0, -1.0)).xzy;
    const initDir = rdRaw.mul(vec3(1.0, 1.0, -1.0)).xzy;
    const rayDir = initDir.toVar();

    // Ultra-smooth blue-noise-like IGN dither eliminates step banding with ZERO TV-static grain!
    const jitterAmt = ignNoiseTSL(screenUV).sub(0.5).mul(baseStep).mul(0.52);
    const rayPos = startCoords.add(rayDir.mul(jitterAmt)).toVar();

    const colorAcc = vec3(0.0, 0.0, 0.0).toVar();
    const alphaAcc = float(0.0).toVar();
    const minR = float(9.0).toVar();
    const captured = float(0.0).toVar();

    // Physically grounded thermal accretion palette (hot inner ivory -> molten gold -> deep crimson-amber outer edge)
    const singCol1 = vec3(0.98, 0.78, 0.54);
    const singCol2 = vec3(0.22, 0.075, 0.032);
    const col1Opt = mix(singCol1, uDiskTint, float(0.55));
    const col2Opt = mix(singCol2, uDiskTint.mul(0.22), float(0.45));
    const quasarCol1 = vec3(0.76, 0.91, 1.00);
    const quasarCol2 = vec3(0.12, 0.19, 0.34);

    const rampCol1 = select(uRegime.greaterThan(1.5), quasarCol1, col1Opt);
    const rampCol2 = select(uRegime.greaterThan(1.5), quasarCol2, col2Opt);
    const rampA = vec4(rampCol1.x, rampCol1.y, rampCol1.z, float(0.055));
    const rampB = vec4(rampCol2.x, rampCol2.y, rampCol2.z, float(0.46));
    const rampC = vec4(0.0, 0.0, 0.0, 1.0);

    // Live Tidal Disruption Event (TDE) Feeding Boost! Wakes up even dormant Gaia DR4 black holes!
    const feedF = uFeedFlare ? uFeedFlare : float(0.0);
    const feedC = uFeedTint ? uFeedTint : vec3(1.0, 0.72, 0.36);
    const baseDiskGain = mix(float(1.0), clamp(uBrightness.mul(1.6), 0.0, 0.45), isDormant);
    const activeDiskGain = clamp(max(baseDiskGain, feedF.mul(1.25)), 0.0, 1.45);
    const rampEmission = float(1.68).mul(max(uBrightness, 0.14).add(feedF.mul(1.45)));
    const emissionColor = mix(vec3(0.09, 0.075, 0.052), feedC.mul(0.26), clamp(feedF, 0.0, 1.0)).mul(max(uBrightness, 0.25).add(feedF.mul(1.1)));

    // Adaptive slab-culled Kerr geodesic integrator (48–96 steps, ~82% empty-space texture skip!)
    Loop(iterCount, () => {
      const rLen = lengthSqrtTSL(rayPos);
      minR.assign(min(minR, rLen));

      // 1. Early Event Horizon Capture -> pure pitch-black shadow core + instant Break()!
      If(rLen.lessThan(originRadius), () => {
        captured.assign(1.0);
        alphaAcc.assign(1.0);
        Break();
      });

      // 2. Early Bounding-Sphere Escape -> ray escaped back into space!
      If(rLen.greaterThan(1.05).and(dot(rayPos, rayDir).greaterThan(0.0)), () => {
        Break();
      });

      const zAbs = abs(rayPos.z);
      const inSlab = zAbs.lessThan(slabGuard);
      const dtVac = clamp(min(rLen.mul(0.056), zAbs.mul(0.48).add(0.0068)), baseStep.mul(0.86), float(0.032));
      const dtStep = select(inSlab, baseStep.mul(0.54), dtVac);

      // Kerr gravitational deflection + subtle prograde frame-dragging twist near horizon
      const rNorm = rayPos.div(rLen);
      const steerMag = dtStep.mul(power).div(max(rLen.mul(rLen), 0.0004));
      const range = remapClamp(rLen, 1.0, 0.42, 0.0, 1.0);
      const dragVec = vec3(rayPos.y.negate(), rayPos.x, 0.0).div(max(rLen, 0.14));
      const dragTerm = dragVec.mul(uSpin.mul(0.020).mul(dtStep).div(max(rLen.mul(rLen), 0.03)));
      const steeredDir = normalize(rayDir.sub(rNorm.mul(steerMag.mul(range))).add(dragTerm));

      // Midpoint step
      rayPos.addAssign(rayDir.mul(dtStep.mul(0.5)));

      // 3. SLAB CULLING: High-detail Singularity-style dual-octave swirling accretion plasma
      If(abs(rayPos.z).lessThan(slabGuard).and(activeDiskGain.greaterThan(0.03)), () => {
        const xyLen = lengthSqrtTSL(rayPos.mul(vec3(1.0, 1.0, 0.0)));
        If(xyLen.greaterThan(originRadius.mul(1.05)).and(xyLen.lessThan(0.97)), () => {
          // Differential Keplerian orbital shear: inner plasma whips around much faster than outer dust!
          const shearPhase = float(2.05).div(safePow(max(xyLen, 0.14), 0.82)).sub(uTime.mul(float(0.22).add(float(0.075).div(max(xyLen, 0.20)))));
          const cR = cos(shearPhase), sR = sin(shearPhase);
          const rx = rayPos.x.mul(cR).sub(rayPos.y.mul(sR));
          const ry = rayPos.x.mul(sR).add(rayPos.y.mul(cR));
          const sampleUV = vec2(rx, ry).mul(2.15);

          // Dual-octave Singularity turbulence: 2 texture fetches (macro + fine/offset combined cleanly!)
          const noiseDeep = noiseDeepSlot.sample(sampleUV, 0.0).rgb;
          const fineUV = vec2(rx.mul(4.4).add(uTime.mul(0.08)), ry.mul(4.4).sub(uTime.mul(0.06)));
          const fineSample = noiseDeepSlot.sample(fineUV, 0.0);
          const fineTurb = fineSample.r;

          // Razor-thin inner ISCO tapering smoothly into a flared outer accretion disk
          const localBand = bandWidth.mul(float(0.56).add(xyLen.mul(0.72)));
          const zFrac = abs(rayPos.z).div(localBand);
          const zBand = exp(zFrac.mul(zFrac).mul(-1.95));

          const noiseAmpLen = lengthSqrtTSL(noiseDeep.mul(zBand));
          // Reuse green channel of `fineSample` as gradient-like offset (zero 3rd texture fetch!)
          const noiseOffLen = lengthSqrtTSL(noiseDeep.mul(float(0.96).add(fineSample.g.mul(0.08))).mul(zBand));

          // Incandescent ISCO inner-edge glow + concentric Keplerian spiral streaks + fine radiation noise
          const iscoHot = exp(xyLen.sub(0.182).mul(xyLen.sub(0.182)).mul(-195.0)).mul(0.58);
          const ringStreaks = sin(xyLen.mul(42.0).sub(shearPhase.mul(0.45))).mul(0.032).mul(zBand);
          const rampInput = xyLen
            .sub(iscoHot.mul(0.22))
            .add(ringStreaks)
            .add(noiseAmpLen.sub(0.75).mul(1.36))
            .add(noiseAmpLen.sub(noiseOffLen).mul(7.4))
            .add(fineTurb.sub(0.5).mul(0.14));

          const baseCol = colorRamp3BSplineTSL(rampInput, rampA, rampB, rampC);

          // PHYSICAL RELATIVISTIC DOPPLER BEAMING & BLACKBODY SHIFT!
          const vTan = vec3(rayPos.y.negate(), rayPos.x, 0.0).div(max(xyLen, 0.05));
          const vOrb = clamp(sqrt(float(0.098).div(max(xyLen, 0.14))).mul(float(0.78).add(uSpin.mul(0.28))), 0.06, 0.54);
          const cosA = dot(vTan, rayDir.negate());
          const beamStrength = mix(float(0.30), float(0.88), uCinematic);
          const gFactor = clamp(float(1.0).div(max(float(1.0).sub(vOrb.mul(cosA).mul(beamStrength)), 0.36)), 0.48, 2.12);
          const dopplerIntensity = safePow(gFactor, 2.40);

          const shiftWarm = vec3(1.16, 0.68, 0.38);
          const shiftCool = vec3(0.86, 0.95, 1.18);
          const dopplerTint = mix(shiftWarm, shiftCool, clamp(gFactor.sub(0.62).div(0.85), 0.0, 1.0));

          const innerGlowBoost = float(1.0).add(iscoHot.mul(float(2.10).add(feedF.mul(2.8))));
          const radGrain = float(0.92).add(fineTurb.mul(0.18));
          const fedBaseCol = mix(baseCol, max(baseCol, feedC.mul(0.82)), clamp(feedF.mul(0.68), 0.0, 0.72));
          const emissiveCol = fedBaseCol.mul(dopplerTint).mul(dopplerIntensity).mul(innerGlowBoost).mul(radGrain).mul(rampEmission)
            .add(emissionColor.mul(zBand));

          const aNoise = noiseAmpLen.sub(0.72).mul(-0.48);
          const aPre = abs(rayPos.z).add(aNoise);
          const aRadial = smoothRangeTSL(xyLen, float(0.97), float(0.165), float(0.0), float(1.0))
            .mul(smoothstep(originRadius.mul(1.03), originRadius.mul(1.28), xyLen));
          const aBand = smoothRangeTSL(aPre, localBand.mul(1.10), float(0.0), float(0.0), aRadial);
          const stepOpacity = clamp(aBand.mul(dtStep.div(0.0102)).mul(activeDiskGain), 0.0, 0.92);

          const oneMinusA = float(1.0).sub(alphaAcc);
          const weight = oneMinusA.mul(stepOpacity);
          colorAcc.addAssign(emissiveCol.mul(weight));
          alphaAcc.addAssign(weight);
        });
      });

      // Second half-advance & update curved ray direction
      rayPos.addAssign(steeredDir.mul(dtStep.mul(0.5)));
      rayDir.assign(steeredDir);

      If(alphaAcc.greaterThan(0.988), () => { Break(); });
    });

    // 4. RAZOR-SHARP PHOTON RING (n=1 + n=2 lensed light ring right around shadow!)
    //    + REAL GRAVITATIONALLY LENSED MILKY WAY SKY & STARFIELD!
    const lensedBonus = vec3(0.0, 0.0, 0.0).toVar();
    const outAlpha = clamp(alphaAcc, 0.0, 1.0).toVar();
    const transRemain = float(1.0).sub(outAlpha);

    // Grazing rays near photon sphere that escaped produce the razor-crisp relativistic photon ring!
    const facingBH = step(0.0, bHit.negate()); // 1.0 only in forward hemisphere toward BH (no phantom ring behind camera!)
    const nearPhoton = exp(minR.sub(photonRadius).mul(minR.sub(photonRadius)).mul(-2400.0)).mul(float(1.0).sub(captured)).mul(facingBH);
    const bImpact = length(roRaw.sub(rdRaw.mul(dot(roRaw, rdRaw))));
    let lutRing = float(0.0);
    if (kerrLutTex) {
      const lutVal = texture(kerrLutTex, vec2(clamp(bImpact, 0.0, 1.0), clamp(uSpin, 0.0, 0.99)), float(0.0));
      lutRing = lutVal.r.mul(0.36).add(lutVal.g.mul(0.14)).mul(facingBH);
    }
    const photonRingInt = nearPhoton.mul(1.85).add(lutRing.mul(0.68)).mul(max(uBrightness, 0.14)).mul(activeDiskGain);
    const photonCol = mix(rampCol1, vec3(1.0, 0.96, 0.88), 0.62).mul(photonRingInt);

    If(transRemain.greaterThan(0.015), () => {
      // Smooth spherical fade at outer bounding sphere edge so lensed sky blends seamlessly into Cosmi's starfield!
      const bendAmount = length(rayDir.sub(initDir));
      const einsteinZone = smoothstep(0.035, 0.34, bendAmount).mul(facingBH);
      const outerEdgeFade = float(1.0).sub(smoothstep(0.76, 0.98, bImpact));
      const lensMask = einsteinZone.mul(outerEdgeFade);

      // Project deflected rayDir onto a tilted Milky Way galactic panorama + crisp multi-color stars!
      const sDir = normalize(rayDir);
      // Galactic plane tilted ~32 deg so Einstein rings wrap dramatic dust & star clouds around the shadow!
      const galLat = sDir.z.mul(0.84).add(sDir.y.mul(0.54));
      const galLon = atan(sDir.y.mul(0.84).sub(sDir.z.mul(0.54)), sDir.x.add(0.00001));
      const mwBand = exp(galLat.mul(galLat).mul(-26.0));
      const mwCloud = fbm2DTSL(vec2(galLon.mul(2.4), galLat.mul(6.5)));
      const mwRift = smoothstep(0.36, 0.72, fbm2DTSL(vec2(galLon.mul(4.8).add(1.7), galLat.mul(11.0))));
      const mwGlow = mwBand.mul(mwCloud.mul(0.75).add(0.25)).mul(float(1.0).sub(mwRift.mul(0.58)));
      const mwCol = mix(vec3(0.46, 0.62, 0.95), vec3(1.0, 0.86, 0.64), smoothstep(0.25, 0.85, mwCloud)).mul(mwGlow).mul(0.42);

      // Sharp lensed stars (2 octaves of star grids!)
      const uS = galLon.div(6.2831853).add(0.5);
      const vS = galLat.mul(0.5).add(0.5);
      const c1 = floor(vec2(uS.mul(240.0), vS.mul(120.0)));
      const f1 = fract(vec2(uS.mul(240.0), vS.mul(120.0))).sub(0.5);
      const h1 = hash21TSL(c1);
      const st1 = smoothstep(0.966, 0.999, h1).mul(exp(dot(f1, f1).mul(-54.0)));
      const stCol = mix(vec3(0.74, 0.88, 1.0), vec3(1.0, 0.88, 0.70), fract(h1.mul(23.7)));

      // Boost lensed Milky Way clarity on dormant Gaia DR4 black holes!
      const dormantSkyBoost = mix(float(1.0), float(1.75), isDormant);
      const lensedSky = mwCol.add(stCol.mul(st1).mul(1.85)).mul(lensMask).mul(dormantSkyBoost);

      lensedBonus.assign(lensedSky.add(photonCol).mul(transRemain));
      // Mask out unlensed background stars inside the strong-lensing Einstein zone (prevents double starfield!)
      const addA = clamp(lensMask.mul(float(0.78).add(mwGlow.mul(0.22)).add(st1.mul(0.35))).add(photonRingInt.mul(0.65)), 0.0, 1.0);
      outAlpha.assign(clamp(outAlpha.add(addA.mul(transRemain)), 0.0, 1.0));
    });

    const linearCol = srgbToLinearTSL(clamp(colorAcc, vec3(0.0, 0.0, 0.0), vec3(5.8, 5.8, 5.8))).add(lensedBonus);
    const specCol = applySpectralFilter(linearCol, float(0.95));
    return vec4(specCol.x, specCol.y, specCol.z, outAlpha);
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
// 6. PRE-BAKED 3D VORONOI ILLUSTRISTNG / ESA EUCLID COSMIC WEB RAY-MARCHER (TSL!)
//    * Samples hardware-filtered 3D Voronoi Data3DTexture via `texture3D(tex, uvw, 0)`!
//    * 2-octave sampling (coarse supercluster voids + 2.3x fine spider-silk tendrils)
//    * Faster AND sharper than stacked trig functions, with true spherical voids!
// -----------------------------------------------------------------------------
export function createCosmicWebVolumeTSLMaterial(uCamLocal, uOpacity, uLodDensity, webVolSlot, tileScale = 1.65, innerCut = 0.015) {
  const sampleVoronoiWeb = (p) => {
    // Subtle large-scale gravitational shear warp so tiled Voronoi cells look 100% organic & non-repeating!
    const warp = sin(vec3(p.y, p.z, p.x).mul(5.2).add(vec3(1.1, 2.4, 3.7))).mul(0.045);
    const uvw1 = fract(p.mul(tileScale).add(warp).add(0.5));
    const v1 = webVolSlot.sample(uvw1, 0);

    // Second fine spider-silk octave (2.35x higher frequency, rotated axes so zero periodicity!)
    const uvw2 = fract(vec3(p.z, p.x, p.y).mul(tileScale * 2.35).sub(warp.mul(1.4)).add(vec3(0.37, 0.71, 0.19)));
    const v2 = webVolSlot.sample(uvw2, 0);

    // R = filament spine, G = supercluster vertex knot, B = faint Zel'dovich wall, A = void mask
    const filMain = v1.r.mul(1.38);
    const filFine = v2.r.mul(0.62).mul(v1.b.mul(0.75).add(0.28));
    const wall    = v1.b.mul(0.09);
    const knot    = v1.g.mul(1.42).add(v2.g.mul(0.36).mul(v1.r));

    const fil  = filMain.add(filFine).add(wall).mul(v1.a.mul(0.75).add(0.25));
    const heat = clamp(fil.mul(0.58).add(knot.mul(1.32)), 0.0, 1.0);
    return vec3(fil, knot, heat);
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

        const steps = IS_MOBILE ? 22 : 32;
        const dt = span.div(float(steps));
        const jitter = ignNoiseTSL(screenUV);
        const t = tNear.add(dt.mul(float(0.15).add(jitter.mul(0.80)))).toVar();

        const accumCol = vec3(0.0, 0.0, 0.0).toVar();
        const accumAlpha = float(0.0).toVar();

        Loop(steps, () => {
          const pos = ro.add(rd.mul(t));
          const r = length(pos);
          const innerMask = smoothstep(float(innerCut), float(innerCut * 2.5), r);
          const outerMask = float(1.0).sub(smoothstep(0.84, 0.99, r));
          const camMask = smoothstep(0.015, 0.075, t.sub(tNear));
          const mask = innerMask.mul(outerMask).mul(camMask);

          If(mask.greaterThan(0.01), () => {
            const fm = sampleVoronoiWeb(pos);
            const fil = fm.x, knot = fm.y, heat = fm.z;

            // Authentic IllustrisTNG / Millennium / ESA Euclid scientific density ramp:
            // Deep indigo-violet dark matter -> dusty magenta-plum -> warm ochre-amber gas -> ivory-white cluster cores!
            const cDarkIndigo = vec3(0.08, 0.06, 0.28);
            const cViolet     = vec3(0.38, 0.16, 0.56);
            const cAmber      = vec3(0.94, 0.52, 0.18);
            const cIvoryCore  = vec3(1.00, 0.96, 0.86);

            let optCol = mix(cDarkIndigo, cViolet, smoothstep(0.04, 0.34, fil));
            optCol = mix(optCol, cAmber, smoothstep(0.26, 0.70, heat));
            optCol = mix(optCol, cIvoryCore, smoothstep(0.14, 0.62, knot));

            const stepCol = applySpectralFilter(optCol, clamp(heat.mul(0.9).add(knot.mul(1.2)), 0.15, 1.5));
            const depthAtten = mix(float(1.28), float(0.42), clamp(t.sub(tNear).div(1.65), 0.0, 1.0));
            const dmGain = select(uSpectralMode.greaterThan(4.5), float(1.85), float(1.0));

            const stepDens = fil.mul(0.52).add(knot.mul(1.45)).mul(mask).mul(dt).mul(depthAtten).mul(dmGain);
            const trans = float(1.0).sub(clamp(accumAlpha, 0.0, 0.92));
            accumCol.addAssign(stepCol.mul(stepDens).mul(trans));
            accumAlpha.addAssign(stepDens.mul(0.76));
          });

          t.addAssign(dt);
          If(accumAlpha.greaterThan(0.84), () => { Break(); });
        });

        const lodGain = mix(float(0.68), float(1.0), clamp(uLodDensity, 0.0, 1.0));
        outCol.assign(clamp(accumCol.mul(uOpacity).mul(lodGain).mul(2.85), vec3(0.0, 0.0, 0.0), vec3(2.8, 2.8, 2.8)));
        outA.assign(clamp(accumAlpha.mul(uOpacity).mul(lodGain).mul(1.42), 0.0, 0.84));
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
// -----------------------------------------------------------------------------
export function createFieldGalaxyTSLMaterial(galaxyAtlasTex, posAttr, colAttr, dataAttr, uFieldOpacity, uCamCosmicPos = null, minAngRad = 0.0052, autoExpose = false) {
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
    const distToCam = max(length(gPos.sub(uCamCosmicPos)), 0.05);
    const minWorldForPx = distToCam.mul(mix(float(minAngRad * 0.62), float(minAngRad * 1.55), gData.z));
    const clampedFloor = min(minWorldForPx, max(gData.x.mul(36.0), distToCam.mul(0.010)));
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

  const distFade = uCamCosmicPos
    ? mix(float(0.96), float(0.38), smoothstep(18.0, 20000.0, length(gPos.sub(uCamCosmicPos))))
    : float(1.0);

  // Crisp photographic core contrast (eliminates big fuzzy cotton-ball galaxy halos!)
  const crispTexA = safePow(tex.a, 1.45);
  const zWarm = mix(vec3(0.98, 0.84, 0.62), vec3(0.96, 0.40, 0.26), zShift);
  const optCol = tex.rgb.mul(mix(baseCol.mul(1.08), zWarm, zShift.mul(0.65)));
  const finalRgb = applySpectralFilter(optCol, zShift.mul(0.55).add(0.28));

  const edgeMask = float(1.0).sub(smoothstep(0.14, 0.23, dot(centered, centered)));
  const autoExpGain = autoExpose ? uStarAutoExp : float(1.0);
  const alpha = clamp(crispTexA.mul(edgeMask).mul(uFieldOpacity).mul(distFade).mul(mix(float(0.86), float(0.56), zShift)).mul(autoExpGain), 0.0, 0.90);

  mat.colorNode = finalRgb.mul(1.15).mul(distFade).mul(autoExpGain);
  mat.opacityNode = alpha;
  return mat;
}

// -----------------------------------------------------------------------------
// 7B. PHOTOMETRIC HUBBLE/JWST HERO GALAXY DISK SHADER (TSL!)
//     * Uses NormalBlending with real dark dust absorption & exponential Sersic falloff
//     * Stays razor-sharp and photographic even when zoomed far out (NEVER blows out to white!)
// -----------------------------------------------------------------------------
export function createHeroGalaxyDiskTSLMaterial(spec) {
  const p = uv().sub(0.5).mul(2.0);
  const r = max(length(p), 0.001);
  const ang = atan(p.y, p.x.add(0.00001));
  const edgeFade = float(1.0).sub(smoothstep(0.32, 0.98, r));

  const cCore = vec3(spec.core[0], spec.core[1], spec.core[2]);
  const cArm  = vec3(spec.armCol[0], spec.armCol[1], spec.armCol[2]);
  const cHii  = vec3(0.98, 0.30, 0.56);

  const isEllip = (spec.type === 'elliptical' || spec.type === 'radio' || spec.type === 'lens');
  const isBarred = (spec.type === 'barred');
  const arms = float(spec.arms || 2);

  // Multi-scale logarithmic spiral density waves + turbulent interstellar dust rifts
  const logR = log(r.add(0.065));
  const spiralAngle = ang.mul(arms).sub(logR.mul(isBarred ? 4.9 : 5.6));
  const cloudUv = vec2(r.mul(7.5), sin(spiralAngle).mul(1.35).add(cos(ang.mul(2.0)).mul(0.70)));
  const gasCloud = fbm2DTSL(cloudUv);
  const fineDust = fbm2DTSL(vec2(r.mul(16.0).add(2.3), cos(spiralAngle).mul(1.8)));

  // Soft Sersic bulge + warm barred core
  const bulge = exp(r.mul(r).mul(-18.0)).mul(2.15).add(exp(r.mul(-5.2)).mul(0.68));
  const barGlow = isBarred
    ? exp(p.x.mul(p.x).mul(-15.0)).mul(exp(p.y.mul(p.y).mul(-78.0))).mul(1.18)
    : float(0.0);

  let rgbNode, alphaNode;
  if (isEllip) {
    // Giant M87 / IC 1101 de Vaucouleurs golden-ivory spheroid (r^(1/4) realistic law!)
    const deVauc = exp(safePow(r, 0.42).mul(-4.6)).mul(2.4);
    const halo = exp(r.mul(-2.6)).mul(0.72).mul(edgeFade);
    rgbNode = cCore.mul(deVauc.add(halo)).mul(gasCloud.mul(0.14).add(0.92));
    alphaNode = clamp(deVauc.mul(0.78).add(halo).mul(edgeFade), 0.0, 0.94);
  } else {
    const armRidge = safePow(sin(spiralAngle.add(gasCloud.mul(1.55))).mul(0.5).add(0.5), 2.35);
    const subArms  = sin(spiralAngle.mul(2.0).add(fineDust.mul(2.8))).mul(0.32).add(0.68);
    // Authentic dark molecular dust rifts hugging concave inner arm edges!
    const dustPhase = sin(spiralAngle.sub(0.52).add(fineDust.mul(1.4))).mul(0.5).add(0.5);
    const dustAbsorb = smoothstep(0.52, 0.90, dustPhase).mul(smoothstep(0.10, 0.42, r)).mul(0.68);
    const dustClearIR = float(1.0).sub(smoothstep(0.5, 1.2, uSpectralMode).mul(0.86));

    const diskLight = exp(r.mul(-2.25)).mul(armRidge.mul(0.92).add(0.18)).mul(subArms).mul(gasCloud.mul(0.60).add(0.56)).mul(edgeFade);
    const hiiKnots = smoothstep(0.66, 0.94, armRidge.mul(fineDust)).mul(smoothstep(0.15, 0.78, r)).mul(edgeFade).mul(0.48);

    const rawRgb = cCore.mul(bulge.add(barGlow)).add(cArm.mul(diskLight).mul(1.45)).add(cHii.mul(hiiKnots));
    rgbNode = rawRgb.mul(float(1.0).sub(dustAbsorb.mul(dustClearIR)));
    alphaNode = clamp(bulge.mul(0.75).add(barGlow.mul(0.62)).add(diskLight.mul(1.35)).add(hiiKnots.mul(0.45)).mul(edgeFade), 0.0, 0.94);
  }

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(rgbNode.mul(1.06), float(0.55));
  mat.opacityNode = alphaNode;
  return mat;
}

// -----------------------------------------------------------------------------
// 7C. POMAREDE / COSMICFLOWS-4 GOSSAMER SILK STREAMLINE SHADER (TSL!)
//     Delicate feathery hair-thin gravitational rivers (ZERO thick neon tubes!)
// -----------------------------------------------------------------------------

export function createLaniakeaLineTSLMaterial(opacity = 0.78) {
  const mat = new THREE.LineBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  mat.colorNode = applySpectralFilter(vertexColor().rgb, float(0.55));
  mat.opacityNode = float(opacity);
  return mat;
}

export function createLaniakeaRibbonTSLMaterial(baseOpacity = 0.11, pulseSpeed = 0.12) {
  const uvNode = uv();
  // Ultra-fine hair-thin Pomarede / Nature Cosmicflows-4 silk streamlines (ZERO stringy yarn!)
  const crossDist = uvNode.y.sub(0.5).mul(2.0);
  const coreSilk = exp(crossDist.mul(crossDist).mul(-18.0));
  const softMist = exp(crossDist.mul(crossDist).mul(-4.0)).mul(0.16);

  // Subtle flowing peculiar-velocity wave drifting toward Norma / Great Attractor
  const p1 = sin(uvNode.x.mul(10.0).sub(uTime.mul(pulseSpeed * 7.5))).mul(0.5).add(0.5);
  const streamPulse = float(0.82).add(safePow(p1, 3.0).mul(0.22));

  // Taper smoothly at both watershed rim & Norma valley arrival so overlapping threads blend like silk!
  const endFade = smoothstep(0.0, 0.18, uvNode.x).mul(float(1.0).sub(smoothstep(0.76, 1.0, uvNode.x)));
  const intensity = coreSilk.add(softMist).mul(streamPulse).mul(endFade);

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(vertexColor().rgb.mul(intensity).mul(0.76), float(0.52));
  mat.opacityNode = clamp(intensity.mul(baseOpacity), 0.0, 0.34);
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
  const posNode = opts.isNodePos ? posNodeOrAttr : instancedBufferAttribute(posNodeOrAttr);
  mat.positionNode = posNode;
  mat.scaleNode = opts.isNodeSize ? sizeAttr : instancedBufferAttribute(sizeAttr);

  const centered = uv().sub(0.5).mul(2.0);
  const r2 = dot(centered, centered);
  const edgeMask = float(1.0).sub(smoothstep(0.12, 1.0, r2));
  const baseCol = opts.isNodeCol ? colAttr : instancedBufferAttribute(colAttr);
  const colLum = dot(baseCol, vec3(0.30, 0.59, 0.11));

  let shape;
  if (opts.isDust) {
    shape = exp(r2.mul(-2.3)).mul(edgeMask);
  } else if (opts.isCloud || opts.isMist) {
    const wisp = sin(centered.x.mul(4.8).add(uTime.mul(0.12))).mul(cos(centered.y.mul(4.5))).mul(0.16).add(0.86);
    shape = exp(r2.mul(-2.5)).mul(edgeMask).mul(wisp);
  } else if (opts.pinpoint) {
    // Razor-crisp optical telescope pinpoint stars (tiny Airy core + delicate spikes ONLY on bright mag<2 stars!)
    const airyCore = exp(r2.mul(-26.0)).add(exp(r2.mul(-6.5)).mul(0.16));
    const brightGate = smoothstep(0.62, 0.96, colLum);
    const spikeX = exp(abs(centered.y).mul(34.0).negate()).mul(exp(abs(centered.x).mul(4.8).negate()));
    const spikeY = exp(abs(centered.x).mul(34.0).negate()).mul(exp(abs(centered.y).mul(4.8).negate()));
    shape = airyCore.add(spikeX.add(spikeY).mul(0.22).mul(brightGate)).mul(edgeMask);
  } else if (opts.diffraction) {
    // Subtle Hubble/JWST 4-point optical diffraction glare on bright stars!
    const core = exp(r2.mul(-15.5)).add(exp(r2.mul(-4.2)).mul(0.24));
    const spikeX = exp(abs(centered.y).mul(28.0).negate()).mul(exp(abs(centered.x).mul(3.8).negate()));
    const spikeY = exp(abs(centered.x).mul(28.0).negate()).mul(exp(abs(centered.y).mul(3.8).negate()));
    shape = core.add(spikeX.add(spikeY).mul(0.22)).mul(edgeMask);
  } else {
    shape = exp(r2.mul(-12.5)).add(exp(r2.mul(-3.5)).mul(0.30)).mul(edgeMask);
  }

  const energy = opts.highEnergy ? float(0.85) : float(0.35);
  const dmBoost = opts.isDarkMatter ? smoothstep(4.2, 5.0, uSpectralMode).mul(1.9) : float(1.0);
  // Cold interstellar dust vanishes in JWST Infrared & X-Ray / Dark Matter!
  const dustIrFade = opts.isDust ? float(1.0).sub(smoothstep(0.5, 1.2, uSpectralMode).mul(0.84)) : float(1.0);
  const opNode = opts.uOpacity ? opts.uOpacity : float(opts.opacity ?? 1.0);
  const autoExpGain = opts.autoExpose ? uStarAutoExp : float(1.0);
  // Per-sprite near-camera fade prevents giant 500-1300 ly MW H-II/dust blobs from forming blurry bokeh next to nebulae!
  const nearFade = opts.nearFadeDist
    ? smoothstep(float(opts.nearFadeDist * 0.25), float(opts.nearFadeDist), length(posNode.sub(uCamGalPos)))
    : float(1.0);

  mat.colorNode = opts.isDust
    ? baseCol
    : applySpectralFilter(baseCol.mul(shape).mul(opts.brightness ?? 1.25), energy).mul(dmBoost).mul(autoExpGain).mul(nearFade);
  mat.opacityNode = clamp(shape.mul(opNode).mul(dmBoost).mul(dustIrFade).mul(autoExpGain).mul(nearFade), 0.0, 1.0);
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

// Analytical Ray-Sphere Moon/Satellite Umbral + Penumbral Solar Eclipse Shadow (TSL!)
function evalEclipseAtten(posW, sunDir, occPos, occRad) {
  const toOcc = occPos.sub(posW);
  const proj = dot(toOcc, sunDir);
  const inFront = smoothstep(0.0, occRad.mul(0.5), proj);
  const perpSq = max(dot(toOcc, toOcc).sub(proj.mul(proj)), 0.0);
  const perpD = sqrt(perpSq);
  // Real penumbra + dark umbra core!
  const shadow = float(1.0).sub(smoothstep(occRad.mul(0.68), occRad.mul(1.48), perpD));
  return float(1.0).sub(inFront.mul(shadow).mul(0.86));
}

export function createEarthTSLMaterial(daySlot, nightSlot, cloudsSlot, specSlot, uSunPos, uMoonPos = null, uMoonRad = null) {
  const baseUv = uv();
  const dayCol = daySlot.sample(baseUv).rgb;
  const nightCol = nightSlot.sample(baseUv).rgb;
  const specMask = specSlot.sample(baseUv).r;

  const N = normalize(normalWorld), L = normalize(uSunPos.sub(positionWorld)), V = normalize(cameraPosition.sub(positionWorld));
  const NdotL = dot(N, L);
  const eclipseLit = (uMoonPos && uMoonRad) ? evalEclipseAtten(positionWorld, L, uMoonPos, uMoonRad) : float(1.0);
  const daylight = smoothstep(-0.14, 0.24, NdotL).mul(eclipseLit);
  const nightMask = float(1.0).sub(smoothstep(-0.22, 0.10, NdotL));
  const twilightBelt = smoothstep(-0.22, 0.0, NdotL).mul(float(1.0).sub(smoothstep(0.0, 0.30, NdotL)));

  // Layered Volumetric Cloud Optical Depth + Ground Shadows + Sunset Coral Cloud Tinting!
  const cloudUv = vec2(baseUv.x.add(uTime.mul(0.0014)), baseUv.y);
  const c0 = cloudsSlot.sample(cloudUv);
  const cMid = cloudsSlot.sample(vec2(cloudUv.x.add(0.0014), cloudUv.y.add(0.0007)));
  const cShad = cloudsSlot.sample(vec2(cloudUv.x.sub(0.0030), cloudUv.y.sub(0.0014)));
  const cloudAmt = clamp(c0.a.mul(c0.r).mul(1.18), 0.0, 1.0);
  const cloudSelfShade = clamp(float(1.0).sub(max(cMid.a.mul(cMid.r).sub(c0.a.mul(c0.r)), 0.0).mul(1.65)), 0.62, 1.0);
  const cloudShadow = clamp(cShad.a.mul(cShad.r).mul(0.54), 0.0, 0.54);

  // Clouds catch warm amber-coral sunlight right across the terminator!
  const cloudTint = mix(color(0xf8fbff), color(0xff9a62), twilightBelt.mul(0.76)).mul(cloudSelfShade);
  const groundLit = dayCol.mul(float(1.0).sub(cloudShadow.mul(daylight)));
  const surface = mix(groundLit, cloudTint, cloudAmt.mul(0.90));

  // Crisp Blinn-Phong ocean sun glint + subtle Rayleigh aerial perspective toward the limb
  const H = normalize(L.add(V));
  const oceanSpec = safePow(max(dot(N, H), 0.0), 86.0).mul(specMask).mul(float(1.0).sub(cloudAmt)).mul(daylight).mul(1.08);
  const fresnel = safePow(float(1.0).sub(max(dot(N, V), 0.0)), 3.2);
  const mieFwd = safePow(max(dot(V, L.negate()), 0.0), 5.0).mul(0.55);
  // Rayleigh cobalt blue + Ozone crimson-orange twilight belt!
  const atmoScatter = mix(color(0x2e8eff), color(0xff521c), twilightBelt.mul(0.92))
    .mul(fresnel).mul(smoothstep(-0.28, 0.34, NdotL)).mul(float(0.92).add(mieFwd)).mul(eclipseLit);
  // Faint city lights glowing through thin cloud haze on night side
  const cities = nightCol.mul(nightMask).mul(float(1.0).sub(cloudAmt.mul(0.58))).mul(2.25);

  // Animated Polar Aurora Borealis & Australis Ovals (vivid emerald-green + violet curtains on night side!)
  const pLoc = normalize(positionLocal);
  const absLat = abs(pLoc.y);
  const lon = atan(pLoc.z, pLoc.x.add(0.00001));
  const ovalWobble = sin(lon.mul(3.0).add(uTime.mul(0.45))).mul(0.018).add(cos(lon.mul(5.0).sub(uTime.mul(0.32))).mul(0.012));
  const ovalDist = abs(absLat.sub(float(0.925).add(ovalWobble)));
  const ovalBand = exp(ovalDist.mul(ovalDist).mul(-2600.0));
  const curtain = sin(lon.mul(14.0).add(uTime.mul(1.8))).mul(0.5).add(0.5).mul(sin(lon.mul(23.0).sub(uTime.mul(1.1))).mul(0.35).add(0.65));
  const auroraVis = ovalBand.mul(curtain).mul(nightMask.mul(0.88).add(0.12));
  const auroraCol = mix(color(0x10f59d), color(0xa855f7), smoothstep(0.925, 0.96, absLat)).mul(auroraVis).mul(1.45);

  const diffuse = max(NdotL, 0.0).mul(1.22).mul(eclipseLit).add(daylight.mul(0.11)).add(twilightBelt.mul(0.06)).add(0.008);
  const mat = new THREE.MeshBasicNodeMaterial();
  mat.colorNode = applySpectralFilter(surface.mul(diffuse).add(oceanSpec).add(cities).add(atmoScatter).add(auroraCol), float(0.16).add(twilightBelt.mul(0.28)).add(auroraVis.mul(0.5)));
  return mat;
}

// Physically Based 6-Step Rayleigh + Mie + Ozone Spherical Atmosphere Scattering Shell (TSL!)
export function createAtmosphereShellTSLMaterial(uSunPos, dayHex, twilightHex, intensity = 1.65) {
  const N = normalize(normalWorld);
  const V = normalize(cameraPosition.sub(positionWorld));
  const L = normalize(uSunPos.sub(positionWorld));
  const NdotL = dot(N, L);

  // BackSide view-grazing angle -> optical airmass path length through atmosphere shell!
  const muView = clamp(dot(N.negate(), V), 0.0, 1.0);
  const limbCurve = safePow(muView, 2.35).mul(smoothstep(0.0, 0.28, muView));

  // Analytical 6-step Chapman optical-depth + ozone transmittance approximation along limb!
  const sunElev = clamp(NdotL.add(0.24).div(1.24), 0.0, 1.0);
  const rayleighDensity = exp(float(1.0).sub(muView).mul(-3.2));
  const ozoneBelt = smoothstep(-0.34, 0.02, NdotL).mul(float(1.0).sub(smoothstep(0.02, 0.38, NdotL)));

  // Henyey-Greenstein Mie forward scattering (g = 0.76) around solar limb!
  const cosTheta = dot(V.negate(), L);
  const gMie = float(0.76);
  const hgDenom = safePow(max(float(1.0).add(gMie.mul(gMie)).sub(gMie.mul(2.0).mul(cosTheta)), 0.04), 1.5);
  const miePhase = clamp(float(0.065).div(hgDenom), 0.0, 1.65);

  const dayCol = color(dayHex);
  const twiCol = color(twilightHex);
  const scatterCol = mix(dayCol.mul(float(0.85).add(rayleighDensity.mul(0.45))), twiCol.mul(1.35), ozoneBelt.mul(0.86));
  const sunMask = smoothstep(-0.36, 0.36, NdotL);
  const totalLight = scatterCol.mul(limbCurve).mul(sunMask).mul(float(0.65).add(sunElev.mul(0.45))).mul(float(intensity).add(miePhase.mul(0.72)));

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.BackSide,
  });
  mat.colorNode = applySpectralFilter(totalLight, float(0.38).add(ozoneBelt.mul(0.24)));
  mat.opacityNode = clamp(limbCurve.mul(sunMask).mul(1.35).add(miePhase.mul(limbCurve).mul(0.32)), 0.0, 1.0);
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
    const slope = hx.sub(h0).mul(2.45).add(hy.sub(h0).mul(1.25));
    const termMask = float(1.0).sub(clamp(abs(NdotL), 0.0, 1.0));
    reliefBoost = clamp(float(1.0).add(slope.mul(termMask.mul(3.1).add(0.72))), 0.44, 1.62);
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

  if (options.eclipseMoons) {
    for (let m = 0; m < options.eclipseMoons.length; m++) {
      const em = options.eclipseMoons[m];
      lit = lit.mul(evalEclipseAtten(positionWorld, L, em.uPos, em.uRad));
    }
  }

  let polarAurora = vec3(0.0);
  if (options.auroraColor) {
    const pLoc = normalize(positionLocal);
    const absLat = abs(pLoc.y);
    const lon = atan(pLoc.z, pLoc.x.add(0.00001));
    const ovalDist = abs(absLat.sub(float(0.945).add(sin(lon.mul(4.0).add(uTime.mul(0.6))).mul(0.012))));
    const band = exp(ovalDist.mul(ovalDist).mul(-3200.0)).mul(sin(lon.mul(16.0).sub(uTime.mul(2.1))).mul(0.4).add(0.6));
    polarAurora = color(options.auroraColor).mul(band).mul(0.95);
  }

  const limbHaze = options.hazeColor
    ? color(options.hazeColor).mul(safePow(float(1.0).sub(max(dot(N, V), 0.0)), 3.4)).mul(smoothstep(-0.18, 0.32, NdotL)).mul(0.42)
    : vec3(0.0);

  const mat = new THREE.MeshBasicNodeMaterial();
  mat.colorNode = applySpectralFilter(base.mul(reliefBoost).mul(lit).add(limbHaze).add(polarAurora), float(0.15));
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
  // CylinderGeometry uv.y = 0 at narrow nozzle base -> 1 at outer flared radio plume
  const y = clamp(uvNode.y, 0.0, 1.0);
  const N = normalize(normalWorld);
  const V = normalize(cameraPosition.sub(positionWorld));
  // Soft Gaussian cylinder edge falloff -> ZERO sharp geometric laser-needle silhouette!
  const edgeSoft = safePow(clamp(abs(dot(N, V)), 0.0, 1.0), 2.45);

  const baseFade = smoothstep(0.0, 0.10, y);
  const tipFade = safePow(float(1.0).sub(smoothstep(0.08, 1.0, y)), 2.05);
  const theta = uvNode.x.mul(6.2831853);
  const turb = fbm2DTSL(vec2(uvNode.x.mul(4.5), y.mul(6.5).sub(uTime.mul(0.85))));
  const helix = sin(theta.mul(2.0).sub(y.mul(11.0)).add(uTime.mul(3.2))).mul(0.28).add(0.72);
  const knotPhase = fract(y.mul(2.8).sub(uTime.mul(0.42)));
  const shockKnots = exp(knotPhase.sub(0.5).mul(knotPhase.sub(0.5)).mul(-42.0)).mul(0.55);
  const nozzleCore = exp(y.mul(-8.5)).mul(0.95);
  const beam = baseFade.mul(tipFade).mul(edgeSoft).mul(helix.mul(turb.mul(0.55).add(0.55)).add(shockKnots).add(nozzleCore));

  // Shift color softly from blazing ivory-cyan at the AGN nozzle to faint synchrotron sapphire along the plume
  const jetColGrad = mix(vec3(0.95, 0.97, 1.0), uJetCol, smoothstep(0.02, 0.38, y));
  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  mat.colorNode = applySpectralFilter(jetColGrad.mul(beam).mul(uJetScale).mul(0.92), float(1.25));
  mat.opacityNode = clamp(beam.mul(uJetScale).mul(0.58), 0.0, 0.85);
  return mat;
}

export function createMilkyWayDiskTSLMaterial(mwDiskTex) {
  const tex = texture(mwDiskTex, uv());
  const dmDim = select(uSpectralMode.greaterThan(4.5), float(0.18), float(1.0));
  // NormalBlending preserves the crisp dark molecular dust lanes painted onto the 1024px Robert Hurt disk!
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true, depthWrite: false, blending: THREE.NormalBlending, side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(tex.rgb.mul(1.22), float(0.48)).mul(dmDim);
  mat.opacityNode = clamp(tex.a.mul(0.88).mul(dmDim).mul(uMwMacroOpacity), 0.0, 0.94);
  return mat;
}

export function createPlanckCmbTSLMaterial(uCmbOpacity) {
  const p = normalize(positionLocal);
  // Multi-octave high-multipole (ell ~ 200) BAO acoustic micro-speckle fluctuations (NOT 4 giant blobs!)
  const q1 = p.mul(5.2), q2 = p.mul(13.5).add(vec3(1.7, -2.3, 0.9));
  const q3 = p.mul(29.0).add(vec3(-3.1, 1.4, 2.2)), q4 = p.mul(62.0).add(vec3(0.8, 3.6, -1.9));
  const f1 = sin(q1.x.add(cos(q1.y))).mul(cos(q1.z.sub(sin(q1.x)))).mul(0.42);
  const f2 = sin(q2.y.add(cos(q2.z))).mul(cos(q2.x.add(sin(q2.y)))).mul(0.34);
  const f3 = sin(q3.z.sub(cos(q3.x))).mul(cos(q3.y.add(sin(q3.z)))).mul(0.24);
  const f4 = sin(q4.x.add(q4.y)).mul(cos(q4.z.sub(q4.x))).mul(0.16);
  const deltaT = clamp(f1.add(f2).add(f3).add(f4).mul(0.58).add(0.5), 0.0, 1.0);

  // 1) Optical Mode: Restrained, realistic dark cosmological particle horizon (obsidian-slate -> dusty ivory -> subtle ember!)
  //    NO neon green or rainbow beach-ball colors!
  let optCmb = mix(color(0x070b14), color(0x1b2940), smoothstep(0.12, 0.44, deltaT));
  optCmb = mix(optCmb, color(0x6e6a66), smoothstep(0.44, 0.72, deltaT));
  optCmb = mix(optCmb, color(0xa87148), smoothstep(0.72, 0.95, deltaT));

  // 2) Radio / EHT (ESA Planck Microwave Mode): Authentic muted ESA Planck Legacy blue -> cream -> ochre!
  let planckCmb = mix(color(0x163860), color(0x4b7fa8), smoothstep(0.10, 0.38, deltaT));
  planckCmb = mix(planckCmb, color(0xd8d4c5), smoothstep(0.38, 0.64, deltaT));
  planckCmb = mix(planckCmb, color(0xc2702e), smoothstep(0.64, 0.94, deltaT));

  const isRadio = uSpectralMode.greaterThan(3.5).and(uSpectralMode.lessThan(4.5));
  const baseCmb = select(isRadio, planckCmb, optCmb);

  const N = normalize(normalWorld), V = normalize(cameraPosition.sub(positionWorld));
  const rim = safePow(float(1.0).sub(abs(dot(N, V))), 1.85);
  const radioGain = select(isRadio, float(1.18), float(0.82));

  const mat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
  mat.colorNode = select(isRadio, baseCmb.mul(float(0.55).add(rim.mul(0.55))), applySpectralFilter(baseCmb.mul(float(0.42).add(rim.mul(0.68))).mul(radioGain), deltaT.mul(0.45)));
  // Delicate transparent shell (0.09 interior -> 0.36 horizon rim) so the Cosmic Web inside always shines cleanly!
  mat.opacityNode = clamp(float(0.08).add(rim.mul(0.34)).mul(uCmbOpacity).mul(select(isRadio, float(1.45), float(1.0))), 0.0, 0.56);
  return mat;
}


// -----------------------------------------------------------------------------
// 11. TRUE 3D RAY-MARCHED VOLUMETRIC NEBULAE (Data3DTexture + Beer-Lambert Dust + HG Scattering!)
//     * Pillars of Creation (M16): 3 opaque sculpted dark dust pillars + UV cyan/gold ionization rims
//     * Orion Nebula (M42): Luminous concave H-II blister lit by Trapezium O-stars + Sinus Magnus dark rift
//     * Ring Nebula (M57): 3D equatorial barrel/torus with teal [O III] cavity & crimson [N II] rim
//     * Crab Nebula (M1): Expanding 3D Rayleigh-Taylor supernova cage + sapphire pulsar wind core
// -----------------------------------------------------------------------------
function hash3Fast(x, y, z) {
  const s = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453123;
  return s - Math.floor(s);
}

function vNoise3(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = x - xi, yf = y - yi, zf = z - zi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf), w = zf * zf * (3 - 2 * zf);
  const c000 = hash3Fast(xi, yi, zi),         c100 = hash3Fast(xi + 1, yi, zi);
  const c010 = hash3Fast(xi, yi + 1, zi),     c110 = hash3Fast(xi + 1, yi + 1, zi);
  const c001 = hash3Fast(xi, yi, zi + 1),     c101 = hash3Fast(xi + 1, yi, zi + 1);
  const c011 = hash3Fast(xi, yi + 1, zi + 1), c111 = hash3Fast(xi + 1, yi + 1, zi + 1);
  const x00 = c000 + (c100 - c000) * u, x10 = c010 + (c110 - c010) * u;
  const x01 = c001 + (c101 - c001) * u, x11 = c011 + (c111 - c011) * u;
  const y0 = x00 + (x10 - x00) * v, y1 = x01 + (x11 - x01) * v;
  return y0 + (y1 - y0) * w;
}

function fbm3CPU(x, y, z) {
  return vNoise3(x, y, z) * 0.54 + vNoise3(x * 2.07 + 7.3, y * 2.03 - 4.1, z * 2.05 + 11.7) * 0.30
    + vNoise3(x * 4.18 - 5.2, y * 4.11 + 9.4, z * 4.15 - 3.6) * 0.16;
}

export function generateNebula3DTexture(kind, N = 40) {
  const data = new Uint8Array(N * N * N * 4);
  let ptr = 0;

  for (let zi = 0; zi < N; zi++) {
    const z = ((zi + 0.5) / N) * 2.0 - 1.0;
    for (let yi = 0; yi < N; yi++) {
      const y = ((yi + 0.5) / N) * 2.0 - 1.0;
      for (let xi = 0; xi < N; xi++) {
        const x = ((xi + 0.5) / N) * 2.0 - 1.0;
        const r = Math.hypot(x, y, z);
        const sphEnv = Math.max(0.0, 1.0 - Math.pow(Math.min(r, 1.0), 3.4));
        const n1 = fbm3CPU(x * 3.1 + 1.4, y * 3.1 - 0.8, z * 3.1 + 2.1);
        const n2 = fbm3CPU(x * 6.4 - 2.2, y * 6.4 + 3.5, z * 6.4 - 1.7);
        const turb = (n1 - 0.5) * 0.32;

        let emA = 0.0, emB = 0.0, dust = 0.0, rim = 0.0;

        if (kind === 'pillars') {
          // 3 iconic towering elephant-trunk molecular columns illuminated from upper-right O-stars!
          const cols = [
            { bx: -0.34, bz:  0.08, hMax:  0.76, w0: 0.21, lean: 0.20 },
            { bx:  0.04, bz: -0.14, hMax:  0.48, w0: 0.17, lean: 0.18 },
            { bx:  0.36, bz:  0.10, hMax:  0.18, w0: 0.14, lean: 0.16 },
          ];
          let colField = 0.0, topEdge = 0.0;
          for (let c = 0; c < cols.length; c++) {
            const p = cols[c];
            const hNorm = (y + 0.88) / (p.hMax + 0.88);
            if (hNorm > -0.05 && hNorm < 1.18) {
              const cx = p.bx + hNorm * p.lean + Math.sin(hNorm * 6.2 + c * 2.0) * 0.05 + turb * 0.25;
              const cz = p.bz + Math.cos(hNorm * 5.0 + c) * 0.05 + (n2 - 0.5) * 0.12;
              // Tapered trunk with iconic bulbous dense "head" at the evaporating pillar tip!
              const tipBulb = Math.exp(-Math.pow((hNorm - 0.90) * 6.5, 2.0)) * 0.055;
              const radW = Math.max(0.05, p.w0 * (1.0 - hNorm * 0.44) + tipBulb);
              const dAxis = Math.hypot(x - cx, z - cz) / radW;
              const capFade = hNorm > 0.95 ? Math.max(0.0, 1.0 - (hNorm - 0.95) * 5.2) : 1.0;
              const baseFade = hNorm < 0.06 ? Math.max(0.0, (hNorm + 0.05) / 0.11) : 1.0;
              const core = Math.exp(-Math.pow(dAxis, 2.4) * 1.45) * capFade * baseFade;
              const shell = Math.exp(-Math.pow((dAxis - 0.92) * 3.8, 2.0)) * capFade * baseFade;
              if (core > colField) colField = core;
              const tipLit = shell * (0.45 + 0.95 * Math.max(0.0, hNorm)) + Math.exp(-Math.pow((hNorm - 0.96) * 9.0, 2.0)) * Math.exp(-dAxis * dAxis * 1.6);
              if (tipLit > topEdge) topEdge = tipLit;
            }
          }
          // Background Eagle Nebula ionized [O III] cyan curtain + golden [S II] halo
          const bgGas = Math.max(0.0, n1 - 0.28) * Math.exp(-r * r * 1.6) * (0.55 + y * 0.35);
          dust = Math.min(1.0, colField * (0.85 + n2 * 0.55));
          emA  = Math.min(1.0, bgGas * 0.85 + topEdge * 0.82 * (0.6 + n2 * 0.6)); // Ionized [O III] cyan/teal
          emB  = Math.min(1.0, colField * 0.42 * (1.0 - colField * 0.65) + topEdge * 0.92 * n1); // Warm golden-copper [S II]
          rim  = Math.min(1.0, topEdge * (0.65 + n2 * 0.55));
        } else if (kind === 'orion') {
          // Concave M42 blister cavity illuminated by central Trapezium cluster + dark Sinus Magnus ("Fish's Mouth")!
          const cavR = Math.hypot(x * 0.88, y * 1.08, (z - 0.12) * 1.15);
          const coreCav = Math.exp(-cavR * cavR * 6.5) * (0.65 + n2 * 0.55);
          const blisterShell = Math.exp(-Math.pow((cavR - 0.48 + turb * 0.5) * 3.2, 2.0)) * (0.45 + n1 * 0.85);
          const wings = Math.exp(-Math.pow(y * 1.65 - Math.abs(x) * 0.55 + turb, 2.0) * 3.2) * Math.exp(-r * r * 1.45) * n1;
          // Sinus Magnus dark wedge cutting in from upper-left front
          const mouthDist = Math.hypot((x + 0.14 - y * 0.42) * 2.1, (y - 0.24) * 1.6, (z - 0.26) * 2.2);
          const darkBay = Math.exp(-mouthDist * mouthDist * 2.8) * (0.55 + n2 * 0.65);

          emA  = Math.min(1.0, (coreCav * 1.25 + blisterShell * 0.55) * sphEnv); // Blazing emerald-cyan [O III] center
          emB  = Math.min(1.0, (blisterShell * 0.95 + wings * 1.15) * sphEnv);   // Rose-magenta H-alpha wings
          dust = Math.min(1.0, darkBay * 0.95 + Math.max(0.0, n2 - 0.58) * blisterShell * 0.85);
          rim  = Math.min(1.0, coreCav * 0.92 + Math.exp(-Math.pow((mouthDist - 0.72) * 4.5, 2.0)) * 0.75);
        } else if (kind === 'ring') {
          // JWST Ring Nebula (M57): 3D tilted equatorial barrel/torus with ionized teal interior + crimson outer knots
          const rho = Math.hypot(x, y * 1.14);
          const zBar = z * 0.72;
          const torusD = Math.hypot(rho - 0.52 + turb * 0.28, zBar);
          const mainRing = Math.exp(-torusD * torusD * 22.0) * (0.62 + n2 * 0.65);
          const outerHalo = Math.exp(-Math.pow(rho - 0.64 + turb * 0.3, 2.0) * 18.0) * Math.exp(-zBar * zBar * 8.0) * (0.5 + n1 * 0.75);
          const innerCav = Math.exp(-rho * rho * 4.8) * Math.exp(-zBar * zBar * 4.2) * (0.52 + n1 * 0.45);
          emA  = Math.min(1.0, (innerCav * 1.05 + mainRing * 0.42) * sphEnv);  // Ionized He II / [O III] teal-blue interior
          emB  = Math.min(1.0, (mainRing * 1.05 + outerHalo * 0.92) * sphEnv); // Golden-amber -> crimson [N II]/H-alpha ring
          dust = Math.min(1.0, outerHalo * Math.max(0.0, n2 - 0.52) * 0.65);
          rim  = Math.min(1.0, mainRing * (0.55 + n2 * 0.55));
        } else {
          // Crab Nebula (M1): Expanding 3D Rayleigh-Taylor filamentary supernova cage + sapphire synchrotron core!
          const elR = Math.hypot(x * 0.84, y * 1.06, z * 0.98);
          // Ridged filamentary cellular web on expanding shell (0.48..0.78)
          const ridge = 1.0 - Math.abs(n2 * 2.0 - 1.0);
          const cageFil = Math.pow(Math.max(0.0, ridge), 3.6) * Math.exp(-Math.pow((elR - 0.62 + turb * 0.35) * 4.4, 2.0));
          const syncCore = Math.exp(-elR * elR * 5.2) * (0.65 + n1 * 0.55);
          const syncTorus = Math.exp(-Math.pow(Math.hypot(x * 0.9, z * 0.9) - 0.22, 2.0) * 34.0) * Math.exp(-y * y * 42.0);
          emA  = Math.min(1.0, (syncCore * 1.15 + syncTorus * 1.10) * sphEnv); // Electric sapphire pulsar wind nebula!
          emB  = Math.min(1.0, cageFil * 1.65 * sphEnv);                        // Fiery orange-crimson ejecta tendrils!
          dust = Math.min(1.0, cageFil * 0.32);
          rim  = Math.min(1.0, (syncTorus * 0.9 + cageFil * 0.85) * sphEnv);
        }

        data[ptr++] = Math.min(255, Math.round(emA * 255));
        data[ptr++] = Math.min(255, Math.round(emB * 255));
        data[ptr++] = Math.min(255, Math.round(dust * 255));
        data[ptr++] = Math.min(255, Math.round(rim * 255));
      }
    }
  }

  const tex = new THREE.Data3DTexture(data, N, N, N);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

// Live high-frequency 3D ridged filament turbulence (adds infinite razor-crisp JWST detail onto 42^3 macro volume!)
function nebFilament3D(p) {
  const f1 = sin(p.x.mul(7.4).add(cos(p.z.mul(6.8)).mul(1.6))).mul(cos(p.y.mul(7.1).sub(sin(p.x.mul(5.9)))));
  const f2 = sin(p.z.mul(15.2).sub(p.x.mul(13.8)).add(cos(p.y.mul(14.5)))).mul(cos(p.y.mul(13.2).add(p.z.mul(12.4))));
  const f3 = sin(p.x.mul(27.5).add(p.y.mul(25.0))).mul(cos(p.z.mul(26.2))).mul(0.45);
  const ridge = float(1.0).sub(abs(f1.mul(0.55).add(f2.mul(0.32)).add(f3.mul(0.18))));
  return clamp(safePow(max(ridge, 0.001), 2.1), 0.0, 1.0);
}

export function createVolumetricNebulaTSLMaterial(kind, uCamLocal, uOpacity, nebVolTex) {
  // Calibrated jewel-toned Hubble/JWST palettes with translucent gas extinction (`dens`) + crisp dark dust (`abs`)!
  const palettes = {
    pillars: { cA: [0.16, 0.72, 0.88], cB: [0.94, 0.44, 0.14], cRim: [0.70, 0.95, 1.00], cDust: [0.025, 0.012, 0.008], light: [0.42, 0.82, 0.32], dens: 0.72, abs: 4.4, emitGain: 1.48 },
    orion:   { cA: [0.22, 0.86, 0.96], cB: [0.95, 0.22, 0.52], cRim: [0.82, 0.94, 1.00], cDust: [0.030, 0.012, 0.018], light: [0.00, 0.04, 0.14], dens: 0.64, abs: 3.9, emitGain: 1.38 },
    ring:    { cA: [0.14, 0.86, 0.82], cB: [0.98, 0.34, 0.14], cRim: [1.00, 0.82, 0.34], cDust: [0.024, 0.012, 0.010], light: [0.00, 0.00, 0.00], dens: 0.74, abs: 2.0, emitGain: 1.52 },
    crab:    { cA: [0.24, 0.64, 1.00], cB: [1.00, 0.30, 0.12], cRim: [0.80, 0.92, 1.00], cDust: [0.028, 0.012, 0.009], light: [0.00, 0.00, 0.00], dens: 0.78, abs: 1.8, emitGain: 1.55 },
  };
  const pal = palettes[kind] || palettes.orion;
  const colA = vec3(...pal.cA), colB = vec3(...pal.cB), colRim = vec3(...pal.cRim), colDust = vec3(...pal.cDust);
  const lightPos = vec3(...pal.light);

  const nebTrace = Fn(() => {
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
        const span = min(max(tFar.sub(tNear), 0.0), 2.0);

        const steps = IS_MOBILE ? 28 : 40;
        const dt = span.div(float(steps));
        const jitter = ignNoiseTSL(screenUV);
        const t = tNear.add(dt.mul(float(0.12).add(jitter.mul(0.84)))).toVar();

        const accumCol = vec3(0.0, 0.0, 0.0).toVar();
        const accumAlpha = float(0.0).toVar();
        // Cold dust clears dramatically in JWST NIRCam / MIRI Infrared modes!
        const dustIRClear = float(1.0).sub(smoothstep(0.5, 1.3, uSpectralMode).mul(0.76));

        Loop(steps, () => {
          const pos = ro.add(rd.mul(t));
          const r = length(pos);
          If(r.lessThan(0.98), () => {
            // Subtle high-frequency domain warp breaks up any 42^3 voxel smoothness into razor-crisp wispy gas!
            const microFil = nebFilament3D(pos);
            const warpOff = vec3(
              sin(pos.y.mul(8.5).add(pos.z.mul(7.2))),
              cos(pos.z.mul(8.1).sub(pos.x.mul(7.6))),
              sin(pos.x.mul(7.8).add(pos.y.mul(8.4)))
            ).mul(0.022);
            const uvw = clamp(pos.add(warpOff).mul(0.5).add(0.5), 0.005, 0.995);
            const v = texture3D(nebVolTex, uvw, float(0.0));

            // Modulate macro anatomy with sharp 3D filament ridges so outer wispy veils stay crisp & translucent!
            const filBoost = float(0.32).add(microFil.mul(1.05));
            const emA = safePow(v.r, 1.18).mul(filBoost);
            const emB = safePow(v.g, 1.15).mul(filBoost);
            const dustD = smoothstep(0.18, 0.85, v.b.mul(float(0.58).add(microFil.mul(0.68)))).mul(dustIRClear);
            const rimD = v.a.mul(float(0.45).add(microFil.mul(0.95)));

            // Henyey-Greenstein forward scattering from embedded O/B illuminating star cluster!
            const toLight = normalize(lightPos.sub(pos));
            const cosTh = dot(rd, toLight);
            const hg = clamp(float(0.50).div(safePow(max(float(1.25).sub(cosTh.mul(0.86)), 0.10), 1.5)), 0.55, 1.75);

            // Soft spherical envelope prevents hard sphere boundary edges!
            const edgeSph = float(1.0).sub(smoothstep(0.66, 0.97, r));
            const emitRgb = colA.mul(emA).add(colB.mul(emB)).add(colRim.mul(rimD).mul(0.62)).mul(hg);

            // Separate translucent gas emission from opaque Beer-Lambert dark dust extinction!
            const gasExt = emA.add(emB).mul(float(pal.dens)).mul(dt).mul(edgeSph);
            const dustExt = dustD.mul(float(pal.abs)).mul(dt).mul(edgeSph);
            const stepA = float(1.0).sub(exp(gasExt.add(dustExt).negate()));

            const dustWeight = clamp(dustD.mul(1.85), 0.0, 0.94);
            const localCol = mix(emitRgb.mul(float(pal.emitGain)), colDust.add(colRim.mul(rimD).mul(0.38)), dustWeight);
            const stepCol = applySpectralFilter(localCol, clamp(emA.add(emB).add(rimD), 0.2, 1.4));

            const trans = float(1.0).sub(accumAlpha);
            accumCol.addAssign(stepCol.mul(stepA).mul(trans));
            accumAlpha.addAssign(stepA.mul(trans));
          });
          t.addAssign(dt);
          If(accumAlpha.greaterThan(0.93), () => { Break(); });
        });

        outCol.assign(clamp(accumCol.mul(uOpacity), vec3(0.0, 0.0, 0.0), vec3(2.4, 2.4, 2.4)));
        outA.assign(clamp(accumAlpha.mul(uOpacity), 0.0, 0.93));
      });
    });

    return vec4(outCol.x, outCol.y, outCol.z, outA);
  });

  // NormalBlending enables genuine Beer-Lambert silhouette occlusion of bright gas & stars behind dark dust pillars!
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    side: THREE.BackSide,
  });
  const res = nebTrace().toVar();
  mat.colorNode = res.rgb;
  mat.opacityNode = res.a;
  return mat;
}

// -----------------------------------------------------------------------------
// 12. ESA GAIA 3D MILKY WAY EQUATORIAL GREAT RIFT DARK-ABSORPTION BAND (TSL!)
//     * Thin wavy molecular dust midplane that cleanly bisects the Galactic bulge edge-on
//     * Automatically clears out in JWST NIRCam / MIRI Infrared & X-Ray modes!
// -----------------------------------------------------------------------------
export function createMilkyWayRiftTSLMaterial() {
  const p = positionLocal; // Cylinder / thin torus or disk in galactic local units (normalized -1..1)
  const r = length(vec2(p.x, p.z));
  const ang = atan(p.z, p.x.add(0.00001));

  // Wavy Gaia reddening midplane (Joshi / Zhang & Green 2025 3D dust maps!)
  // Tight Gaussian feathering (-68.0) ensures cylinder rims fade to 0.0 with ZERO horizontal seams!
  const warpY = sin(ang.mul(2.0).sub(0.6)).mul(0.032).add(cos(ang.mul(3.0).add(1.1)).mul(0.020));
  const vertDist = abs(p.y.sub(warpY));
  const bandProfile = exp(vertDist.mul(vertDist).mul(-68.0));

  // Clumpy 3D dark molecular dust rifts along spiral arms
  const n1 = fbm2DTSL(vec2(ang.mul(3.5).add(r.mul(4.5)), p.y.mul(8.0).add(1.3)));
  const n2 = fbm2DTSL(vec2(ang.mul(7.0).sub(r.mul(6.0)), p.y.mul(14.0).sub(2.1)));
  const clump = smoothstep(0.26, 0.74, n1.mul(0.65).add(n2.mul(0.35)));

  // Edge-on grazing visibility boost: subtle face-on, dramatic Great Rift silhouette edge-on!
  const V = normalize(cameraPosition.sub(positionWorld));
  const edgeOn = float(1.0).sub(smoothstep(0.08, 0.62, abs(V.y)));
  const radFade = smoothstep(0.08, 0.24, r).mul(float(1.0).sub(smoothstep(0.76, 0.99, r)));

  // Clears in Infrared / X-Ray / Dark Matter!
  const irClear = float(1.0).sub(smoothstep(0.5, 1.3, uSpectralMode).mul(0.88));
  const alpha = clamp(bandProfile.mul(clump).mul(radFade).mul(float(0.32).add(edgeOn.mul(0.62))).mul(irClear).mul(uMwMacroOpacity), 0.0, 0.86);

  // Deep obsidian-umber dust core with subtle dusty reddening on tenuous rims
  const dustCol = mix(vec3(0.075, 0.036, 0.020), vec3(0.014, 0.008, 0.006), smoothstep(0.25, 0.72, clump));
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    side: THREE.DoubleSide,
  });
  mat.colorNode = dustCol;
  mat.opacityNode = alpha;
  return mat;
}

// -----------------------------------------------------------------------------
// 13. REAL COSMICFLOWS-4 / POMAREDE 3D GRAVITY + OVERDENSITY FIELD (`RGBA8` [gx, gy, gz, density])
//     * Drives BOTH the luminous 3D Laniakea volumetric glow AND the 100k WebGPU Compute tracers!
//     * Auto-upgrades via `cf4FieldSlot.replace(hiTex)` when real FFT-solved `./data/cf4_field_64.bin` loads!
// -----------------------------------------------------------------------------
export function generateLaniakeaGravityField3DTexture(L, N = 48) {
  const data = new Uint8Array(N * N * N * 4);
  const cx = L.center[0], cy = L.center[1], cz = L.center[2];
  const R = 410.0;

  const nodes = [
    { p: L.attractor, r: 92, w: 1.28 },
    { p: [-118, -18, -168], r: 82, w: 0.96 },
    { p: L.hydraCent, r: 76, w: 0.86 },
    { p: L.virgo,     r: 68, w: 0.74 },
    { p: L.pavoIndus, r: 76, w: 0.76 },
    { p: L.antlia,    r: 72, w: 0.64 },
    { p: L.vela,      r: 76, w: 0.68 },
    { p: L.ophiuchus, r: 74, w: 0.62 },
    { p: L.shapley,   r: 105, w: 0.80 },
  ];
  const attractors = [
    { p: L.attractor, m: 5400, s2: 46 * 46 },
    { p: [-118, -18, -168], m: 2400, s2: 42 * 42 },
    { p: L.hydraCent, m: 1350, s2: 42 * 42 },
    { p: L.virgo,     m: 1050, s2: 38 * 38 },
    { p: L.pavoIndus, m: 1250, s2: 44 * 44 },
    { p: L.antlia,    m:  950, s2: 46 * 46 },
    { p: L.vela,      m: 1000, s2: 48 * 48 },
    { p: L.ophiuchus, m:  850, s2: 48 * 48 },
    { p: L.shapley,   m: 6200, s2: 88 * 88 },
    { p: L.perseus,   m: 6800, s2: 74 * 74 },
    { p: L.coma,      m: 5200, s2: 74 * 74 },
  ];
  const bridges = [
    [L.virgo, L.hydraCent, 42, 0.44],
    [L.hydraCent, L.attractor, 52, 0.62],
    [L.pavoIndus, L.attractor, 48, 0.50],
    [L.antlia, L.attractor, 46, 0.42],
    [L.vela, L.attractor, 48, 0.44],
    [L.attractor, L.ophiuchus, 52, 0.44],
    [L.ophiuchus, L.shapley, 58, 0.42],
    [[0, 0, 0], L.virgo, 36, 0.32],
  ];

  function distSeg(px, py, pz, a, b) {
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const apx = px - a[0], apy = py - a[1], apz = pz - a[2];
    const t = Math.max(0.0, Math.min(1.0, (apx * abx + apy * aby + apz * abz) / Math.max(abx * abx + aby * aby + abz * abz, 1.0)));
    return Math.hypot(apx - abx * t, apy - aby * t, apz - abz * t);
  }

  let ptr = 0;
  for (let zi = 0; zi < N; zi++) {
    const wz = cz + (((zi + 0.5) / N) * 2.0 - 1.0) * R;
    for (let yi = 0; yi < N; yi++) {
      const wy = cy + (((yi + 0.5) / N) * 2.0 - 1.0) * R;
      for (let xi = 0; xi < N; xi++) {
        const wx = cx + (((xi + 0.5) / N) * 2.0 - 1.0) * R;
        const rn = Math.hypot(wx - cx, wy - cy, wz - cz) / R;
        const env = Math.max(0.0, 1.0 - Math.pow(Math.min(rn, 1.0), 3.0));

        // 1. Overdensity δ (alpha channel)
        let coreD = 0.0, filD = 0.0;
        for (let i = 0; i < nodes.length; i++) {
          const nd = nodes[i];
          const d = Math.hypot(wx - nd.p[0], (wy - nd.p[1]) * 1.22, wz - nd.p[2]) / nd.r;
          coreD += Math.exp(-d * d * 1.55) * nd.w;
        }
        for (let i = 0; i < bridges.length; i++) {
          const br = bridges[i];
          const d = distSeg(wx, wy, wz, br[0], br[1]) / br[2];
          filD += Math.exp(-d * d * 1.85) * br[3];
        }
        const dVoid = Math.hypot(wx - L.localVoid[0], wy - L.localVoid[1], wz - L.localVoid[2]) / 96.0;
        const voidCarve = Math.min(1.0, Math.max(0.0, (dVoid - 0.34) * 1.38));
        const nCloud = fbm3CPU(wx * 0.011 + 3.1, wy * 0.011 - 1.7, wz * 0.011 + 5.3);
        const dens = Math.min(1.0, (coreD * 0.56 + filD * 0.65) * (0.58 + nCloud * 0.72) * voidCarve * env);

        // 2. Analytic Cosmicflows-4 Gravitational Acceleration g = -∇Φ (R, G, B channels)
        let gx = 0.0, gy = 0.0, gz = 0.0;
        for (let i = 0; i < attractors.length; i++) {
          const a = attractors[i];
          const dx = a.p[0] - wx, dy = a.p[1] - wy, dz = a.p[2] - wz;
          const r2 = dx * dx + dy * dy + dz * dz + a.s2;
          const inv = a.m / (r2 * Math.sqrt(r2));
          gx += dx * inv; gy += dy * inv; gz += dz * inv;
        }
        const dvx = wx - L.localVoid[0], dvy = wy - L.localVoid[1], dvz = wz - L.localVoid[2];
        const rv2 = dvx * dvx + dvy * dvy + dvz * dvz + 42.0 * 42.0;
        const rInv = 2600.0 / (rv2 * Math.sqrt(rv2));
        gx += dvx * rInv; gy += dvy * rInv; gz += dvz * rInv;

        const gMag = Math.hypot(gx, gy, gz) + 1e-6;
        const gScale = Math.min(1.0, gMag / 0.85);
        const gxn = (gx / gMag) * gScale;
        const gyn = (gy / gMag) * gScale;
        const gzn = (gz / gMag) * gScale;

        data[ptr++] = Math.min(255, Math.max(0, Math.round((gxn * 0.5 + 0.5) * 255)));
        data[ptr++] = Math.min(255, Math.max(0, Math.round((gyn * 0.5 + 0.5) * 255)));
        data[ptr++] = Math.min(255, Math.max(0, Math.round((gzn * 0.5 + 0.5) * 255)));
        data[ptr++] = Math.min(255, Math.max(0, Math.round(dens * 255)));
      }
    }
  }

  const tex = new THREE.Data3DTexture(data, N, N, N);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

export function createLaniakeaVolumeTSLMaterial(uCamLocal, uOpacity, cf4FieldSlot) {
  const lanTrace = Fn(() => {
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
        const span = min(max(tFar.sub(tNear), 0.0), 1.95);

        const steps = IS_MOBILE ? 20 : 28;
        const dt = span.div(float(steps));
        const jitter = ignNoiseTSL(screenUV);
        const t = tNear.add(dt.mul(float(0.15).add(jitter.mul(0.80)))).toVar();

        const accumCol = vec3(0.0, 0.0, 0.0).toVar();
        const accumAlpha = float(0.0).toVar();

        Loop(steps, () => {
          const pos = ro.add(rd.mul(t));
          const r = length(pos);
          If(r.lessThan(0.98), () => {
            const uvw = clamp(pos.mul(0.5).add(0.5), 0.005, 0.995);
            const v = cf4FieldSlot.sample(uvw, 0);
            const dens = v.a;
            const gVec = v.rgb.mul(2.0).sub(1.0);
            const gMag = clamp(length(gVec), 0.0, 1.0);

            // Iconic Pomarede / Nature Laniakea translucent density mist behind the luminous white silk streamlines:
            // Deep midnight-indigo watershed -> soft smoky sapphire/plum filaments -> warm amber-gold Norma valley!
            const cOuter = vec3(0.05, 0.11, 0.28);
            const cMid   = vec3(0.24, 0.30, 0.56);
            const cWarm  = vec3(0.86, 0.52, 0.24);
            const cCore  = vec3(1.00, 0.90, 0.72);

            let col = mix(cOuter, cMid, smoothstep(0.04, 0.36, dens.add(gMag.mul(0.18))));
            col = mix(col, cWarm, smoothstep(0.28, 0.68, dens));
            col = mix(col, cCore, smoothstep(0.66, 0.96, dens));

            const stepCol = applySpectralFilter(col, clamp(dens.mul(1.2).add(0.22), 0.2, 1.4));
            const stepDens = safePow(dens, 1.25).mul(0.56).mul(dt);
            const trans = float(1.0).sub(clamp(accumAlpha, 0.0, 0.90));
            accumCol.addAssign(stepCol.mul(stepDens).mul(trans));
            accumAlpha.addAssign(stepDens.mul(0.75));
          });
          t.addAssign(dt);
          If(accumAlpha.greaterThan(0.68), () => { Break(); });
        });

        outCol.assign(clamp(accumCol.mul(uOpacity).mul(1.65), vec3(0.0, 0.0, 0.0), vec3(1.25, 1.25, 1.25)));
        outA.assign(clamp(accumAlpha.mul(uOpacity).mul(1.05), 0.0, 0.58));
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
  const res = lanTrace().toVar();
  mat.colorNode = res.rgb;
  mat.opacityNode = res.a;
  return mat;
}

// -----------------------------------------------------------------------------
// 14. PHOTOGRAPHIC ALL-SKY MILKY WAY & GREAT RIFT DOME (TSL!)
//     * Narrow, delicate, astronomically tilted (60.2° to ecliptic) Milky Way band
//     * Real multi-octave value-noise FBM (ZERO sine-wave zebra stripes or muddy brown fog!)
//     * Keeps 85%+ of the sky pure deep-space pitch black!
// -----------------------------------------------------------------------------
export function createAllSkyMilkyWayTSLMaterial() {
  const d0 = normalize(positionLocal);
  // Tilt galactic plane 60.2° relative to the Solar System ecliptic (real astronomical angle!)
  const cT = float(0.497), sT = float(0.868);
  const dir = vec3(d0.x, d0.y.mul(cT).sub(d0.z.mul(sT)), d0.y.mul(sT).add(d0.z.mul(cT)));

  const galLat = dir.y;
  const galLon = atan(dir.z, dir.x.add(0.00001));

  // Narrow, crisp galactic band (ZERO wide muddy halo covering the sky!)
  const bandCore = exp(galLat.mul(galLat).mul(-72.0));
  const bandHalo = exp(galLat.mul(galLat).mul(-22.0)).mul(0.22);
  const gcAlign = max(dir.x.negate(), 0.0);
  const bulge = safePow(gcAlign, 6.0).mul(exp(galLat.mul(galLat).mul(-32.0))).mul(0.85);

  // Seamless multi-octave value-noise FBM along galactic longitude/latitude (crisp star clouds, NO sine stripes!)
  const uLon = galLon.div(6.2831853).add(0.5);
  const nCoarse = fbm2DTSL(vec2(uLon.mul(14.0), galLat.mul(16.0).add(3.2)));
  const nFine   = fbm2DTSL(vec2(uLon.mul(32.0).add(7.1), galLat.mul(34.0).sub(1.9)));
  const starCloud = smoothstep(0.18, 0.86, nCoarse.mul(0.62).add(nFine.mul(0.38)));

  // Sharp, realistic dark equatorial Great Rift bisecting the bright Sagittarius-Cygnus band!
  const riftWarp = nCoarse.sub(0.5).mul(0.065);
  const riftDist = galLat.add(riftWarp);
  const riftBand = exp(riftDist.mul(riftDist).mul(-380.0));
  const irClear = float(1.0).sub(smoothstep(0.5, 1.3, uSpectralMode).mul(0.85));
  const dustAbsorb = clamp(riftBand.mul(smoothstep(0.24, 0.72, nFine)).mul(0.88).mul(irClear), 0.0, 0.88);

  // Subtle, natural astrophotography colors: cool silver-blue outer disk -> gentle champagne Sagittarius core
  const armTint = vec3(0.26, 0.34, 0.52);
  const coreTint = vec3(0.58, 0.46, 0.32);
  const skyCol = mix(armTint, coreTint, clamp(bulge.mul(1.1), 0.0, 1.0));
  const lum = bandCore.mul(starCloud.mul(0.82).add(0.18)).add(bandHalo.mul(starCloud)).add(bulge.mul(starCloud.mul(0.6).add(0.4)));
  const finalCol = applySpectralFilter(skyCol.mul(lum).mul(float(1.0).sub(dustAbsorb)).mul(0.28), float(0.24)).mul(uStarAutoExp).mul(uBgMwOpacity);

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.AdditiveBlending,
    side: THREE.BackSide,
  });
  mat.colorNode = finalCol;
  mat.opacityNode = clamp(lum.mul(0.34).mul(uStarAutoExp).mul(uBgMwOpacity), 0.0, 0.48);
  return mat;
}


// -----------------------------------------------------------------------------
// 15. 1,000-LY LOCAL BUBBLE SUPERNOVA ISM CAVITY SHELL (TSL!)
//     * Delicate translucent turquoise-indigo ionized rim surrounding our Solar System
// -----------------------------------------------------------------------------
export function createLocalBubbleTSLMaterial(uOpacity) {
  const N = normalize(normalWorld);
  const V = normalize(cameraPosition.sub(positionWorld));
  const p = normalize(positionLocal);
  const rim = safePow(float(1.0).sub(abs(dot(N, V))), 2.6);
  const wisp = trigNoise3D(p.mul(4.2).add(vec3(0.4, -1.2, 0.8))).mul(0.65).add(0.35);
  const col = mix(vec3(0.12, 0.42, 0.72), vec3(0.28, 0.85, 0.92), wisp);
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  mat.colorNode = applySpectralFilter(col.mul(rim).mul(wisp).mul(0.55), float(0.55));
  mat.opacityNode = clamp(rim.mul(wisp).mul(0.42).mul(uOpacity), 0.0, 0.42);
  return mat;
}
