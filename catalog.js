// =============================================================================
// catalog.js — Cosmi WebGPU v4.4.1 (Audited J2000 Orbits, TDE Occlusion & Milky Way ISM) True 1:1 Multi-Scale Astronomical Catalog
// =============================================================================

export const KM_PER_AU = 149_597_870.7;
export const KM_PER_LY = 9.4607e12;
export const C_KM_S = 299_792.458;
export const NASA_TEX_BASE = 'https://cdn.jsdelivr.net/gh/mrdoob/three.js@r187/examples/textures/planets/';
export const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);

export const QUALITY_PROFILES = {
  eco:      { label: 'Eco',      dprCap: 1.0,  bhDprScale: 0.72, ratio: 0.45 },
  balanced: { label: 'Balanced', dprCap: IS_MOBILE ? 1.30 : 1.45, bhDprScale: IS_MOBILE ? 0.78 : 0.90, ratio: 0.78 },
  high:     { label: 'High',     dprCap: IS_MOBILE ? 1.70 : 2.00, bhDprScale: 1.00, ratio: 1.00 },
};

// -----------------------------------------------------------------------------
// 1. TRUE 1:1 SOLAR SYSTEM (1 unit = 1 km) + 3I/ATLAS WITH PHYSICAL ANTI-TAIL
// -----------------------------------------------------------------------------
export const SOLAR_BODIES = [
  { id: 'sun',       name: 'Sun',      radiusKm: 696_340,  au: 0,      ecc: 0,      incl: 0,     node: 0,     peri: 0,     L0: 0,     periodDays: 1,       tilt: 7.25,  spin: 0.004, color: '#fff7e6', major: true },
  { id: 'mercury',   name: 'Mercury',  radiusKm: 2_439.7,  au: 0.3871, ecc: 0.2056, incl: 7.00,  node: 48.3,  peri: 77.5,  L0: 252.3, periodDays: 87.969,  tilt: 0.03,  spin: 0.002, color: '#9c958c' },
  { id: 'venus',     name: 'Venus',    radiusKm: 6_051.8,  au: 0.7233, ecc: 0.0068, incl: 3.39,  node: 76.7,  peri: 131.5, L0: 182.0, periodDays: 224.701, tilt: 177.4, spin: -0.001,color: '#e6c88a' },
  { id: 'earth',     name: 'Earth',    radiusKm: 6_371.0,  au: 1.0000, ecc: 0.0167, incl: 0.00,  node: 0.0,   peri: 102.9, L0: 100.5, periodDays: 365.256, tilt: 23.44, spin: 0.018, color: '#4ea8ff', major: true },
  { id: 'moon',      name: 'Moon',     radiusKm: 1_737.4,  au: 1.0000, parent: 'earth',   orbitKm: 384_400,   incl: 5.14, periodDays: 27.322, tilt: 6.68, spin: 0.005, color: '#cbd5e1' },
  { id: 'mars',      name: 'Mars',     radiusKm: 3_389.5,  au: 1.5237, ecc: 0.0934, incl: 1.85,  node: 49.6,  peri: 336.0, L0: 355.4, periodDays: 686.980, tilt: 25.19, spin: 0.017, color: '#d96b43' },
  { id: 'jupiter',   name: 'Jupiter',  radiusKm: 69_911,   au: 5.2034, ecc: 0.0489, incl: 1.30,  node: 100.5, peri: 14.8,  L0: 34.4,  periodDays: 4332.59, tilt: 3.13,  spin: 0.042, color: '#d8b48a', major: true },
  { id: 'io',        name: 'Io',       radiusKm: 1_821.6,  au: 5.2034, parent: 'jupiter', orbitKm: 421_700,   incl: 0.05, periodDays: 1.769,  tilt: 0.05, spin: 0.012, color: '#f5d76e', moon: true },
  { id: 'europa',    name: 'Europa',   radiusKm: 1_560.8,  au: 5.2034, parent: 'jupiter', orbitKm: 671_034,   incl: 0.47, periodDays: 3.551,  tilt: 0.1,  spin: 0.010, color: '#d6e4f0', moon: true },
  { id: 'ganymede',  name: 'Ganymede', radiusKm: 2_634.1,  au: 5.2034, parent: 'jupiter', orbitKm: 1_070_412, incl: 0.20, periodDays: 7.155,  tilt: 0.2,  spin: 0.008, color: '#b5a898', moon: true },
  { id: 'saturn',    name: 'Saturn',   radiusKm: 58_232,   au: 9.5371, ecc: 0.0565, incl: 2.49,  node: 113.7, peri: 92.4,  L0: 49.9,  periodDays: 10759.2, tilt: 26.73, spin: 0.038, color: '#e6d29c', rings: true, major: true },
  { id: 'titan',     name: 'Titan',    radiusKm: 2_574.7,  au: 9.5371, parent: 'saturn',  orbitKm: 1_221_870, incl: 0.35, periodDays: 15.945, tilt: 0.3,  spin: 0.006, color: '#e5a94c', moon: true },
  { id: 'uranus',    name: 'Uranus',   radiusKm: 25_362,   au: 19.191, ecc: 0.0457, incl: 0.77,  node: 74.0,  peri: 171.0, L0: 313.2, periodDays: 30688.5, tilt: 97.77, spin: -0.025,color: '#8fdbe8', faintRings: true },
  { id: 'neptune',   name: 'Neptune',  radiusKm: 24_622,   au: 30.069, ecc: 0.0113, incl: 1.77,  node: 131.8, peri: 44.9,  L0: 304.9, periodDays: 60182.0, tilt: 28.32, spin: 0.026, color: '#58b4c8' },
  { id: 'pluto',     name: 'Pluto (Kuiper)', radiusKm: 1_188.3, au: 39.482, ecc: 0.2488, incl: 17.16, node: 110.3, peri: 224.1, L0: 238.9, periodDays: 90560.0, tilt: 122.5, spin: -0.008, color: '#d6c3b0' },
  { id: '2026ed138', name: '2026 ED138 (Rubin TNO)', radiusKm: 520, au: 46.0, ecc: 0.075, incl: 28.2, node: 156.0, peri: 284.0, L0: 262.0, periodDays: 113950.0, tilt: 18.0, spin: 0.014, color: '#d97b62', major: true },
  { id: '3iatlas',   name: '3I/ATLAS (Anti-Tail)', radiusKm: 2_500, au: 3.82, ecc: 0, incl: 14.0, node: 32.0, peri: 0, L0: 52.0, periodDays: 999999, tilt: 0, spin: 0.04, color: '#67e8f9', isComet: true, major: true },
];

// True 3D J2000 Elliptical & Inclined Keplerian Solver (3-iteration Newton-Raphson -> sub-arcsec accuracy!)
export function solveKeplerPosKm(spec, daysSinceJ2000, orreryMode = false) {
  const DEG = Math.PI / 180;
  const aKm = orreryMode
    ? (15_000_000 + Math.pow(spec.au, 0.52) * 58_000_000)
    : (spec.au * KM_PER_AU);
  const e = spec.ecc || 0;
  const L = ((spec.L0 || 0) + (360.0 / spec.periodDays) * daysSinceJ2000) * DEG;
  const wBar = (spec.peri || 0) * DEG;
  const node = (spec.node || 0) * DEG;
  const incl = (spec.incl || 0) * DEG;
  const argP = wBar - node;

  // Mean anomaly M -> Eccentric anomaly E via Newton-Raphson
  let M = (L - wBar) % (Math.PI * 2);
  if (M < 0) M += Math.PI * 2;
  let E = M + e * Math.sin(M);
  for (let k = 0; k < 3; k++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));

  const xOrb = aKm * (Math.cos(E) - e);
  const zOrb = aKm * Math.sqrt(Math.max(0, 1 - e * e)) * Math.sin(E);

  const cO = Math.cos(node), sO = Math.sin(node);
  const cI = Math.cos(incl), sI = Math.sin(incl);
  const cW = Math.cos(argP), sW = Math.sin(argP);

  // Heliocentric ecliptic 3D (Y-up in Three.js!)
  const x = (cO * cW - sO * sW * cI) * xOrb + (-cO * sW - sO * cW * cI) * zOrb;
  const z = -((sO * cW + cO * sW * cI) * xOrb + (-sO * sW + cO * cW * cI) * zOrb);
  const y = (sW * sI) * xOrb + (cW * sI) * zOrb;
  return [x, y, z];
}

// Sol's True Position inside Cosmi's Milky Way Disk (1 unit = 1 ly; Sgr A* at 0,0,0)
export const SOL_GAL_POS = [26_670, 65, 3_200];

// -----------------------------------------------------------------------------
// 2. 3D BOILING LANDMARK STARS & 2025/2026 EXOPLANET SYSTEMS (REAL J2000 3D MILKY WAY COORDS!)
// -----------------------------------------------------------------------------
export const LANDMARK_STARS = [
  { id: 'proxima',    name: 'Proxima Centauri',  type: 'M5.5Ve Red Dwarf',     dist: '4.24 ly',  ra: 14.495, dec: -62.679, distLy: 4.243, tempK: 3042,  radius: 3.4,  coreHex: 0xffc499, coolHex: 0x991b0b, coronaHex: 0xff4518, oblate: 1.0,  granScale: 3.2, planets: [{ r: 7.5, sz: 0.42, col: 0x60a5fa, spd: 0.9, name: 'Proxima b' }] },
  { id: 'barnard',    name: "Barnard's Star (4p)",type: 'M4Ve • 4 Rocky Worlds',dist: '5.96 ly',  ra: 17.963, dec:   4.693, distLy: 5.963, tempK: 3134,  radius: 3.8,  coreHex: 0xffb380, coolHex: 0x8f1a0a, coronaHex: 0xff5222, oblate: 1.0,  granScale: 3.4, planets: [
    { r: 6.4, sz: 0.28, col: 0x9ca3af, spd: 1.75, name: 'Barnard d' },
    { r: 8.2, sz: 0.34, col: 0xd97757, spd: 1.25, name: 'Barnard b' },
    { r: 10.4,sz: 0.33, col: 0xb45309, spd: 0.92, name: 'Barnard c' },
    { r: 13.0,sz: 0.25, col: 0x78716c, spd: 0.65, name: 'Barnard e' },
  ] },
  { id: 'trappist1',  name: 'TRAPPIST-1 (7p)',   type: 'M8V • 7 Earth Worlds', dist: '40.7 ly',  ra: 23.108, dec:  -5.041, distLy: 40.66, tempK: 2566,  radius: 3.0,  coreHex: 0xff9b6a, coolHex: 0x7a1208, coronaHex: 0xea3c12, oblate: 1.0,  granScale: 3.0, hz: [9.5, 16.5], planets: [
    { r: 5.5, sz: 0.34, col: 0x9a3412, spd: 1.9 }, { r: 7.0, sz: 0.33, col: 0xb45309, spd: 1.5 },
    { r: 8.6, sz: 0.28, col: 0xd97706, spd: 1.2 }, { r: 10.5,sz: 0.34, col: 0x38bdf8, spd: 0.95 },
    { r: 12.6,sz: 0.36, col: 0x22d3ee, spd: 0.78},{ r: 15.0,sz: 0.39, col: 0x60a5fa, spd: 0.62 },
    { r: 17.8,sz: 0.26, col: 0x94a3b8, spd: 0.48 },
  ] },
  { id: 'sirius',     name: 'Sirius A & B',      type: 'A1V + White Dwarf',    dist: '8.60 ly',  ra:  6.752, dec: -16.716, distLy: 8.600, tempK: 9940,  radius: 6.2,  coreHex: 0xf4faff, coolHex: 0x6cb8ff, coronaHex: 0x60a5fa, oblate: 1.0,  granScale: 5.5, binary: true },
  { id: 'vega',       name: 'Vega',              type: 'A0V Fast Rotator',     dist: '25.0 ly',  ra: 18.616, dec:  38.784, distLy: 25.04, tempK: 9602,  radius: 7.2,  coreHex: 0xf8fcff, coolHex: 0x7bc4ff, coronaHex: 0x7dd3fc, oblate: 0.84, granScale: 5.0, debrisDisk: true },
  { id: 'betapic',    name: 'Beta Pictoris',     type: 'A6V + Debris Disk',    dist: '63.4 ly',  ra:  5.788, dec: -51.066, distLy: 63.40, tempK: 8052,  radius: 6.8,  coreHex: 0xfff8e8, coolHex: 0x93c5fd, coronaHex: 0x93c5fd, oblate: 1.0,  granScale: 5.0, debrisDisk: true, planets: [
    { r: 12.0, sz: 0.65, col: 0xd8b48a, spd: 0.7 }, { r: 19.5, sz: 0.75, col: 0xe6c88a, spd: 0.42 },
  ] },
  { id: 'rigel',      name: 'Rigel',             type: 'B8Ia Blue Supergiant', dist: '863 ly',   ra:  5.242, dec:  -8.202, distLy: 863.0, tempK: 12100, radius: 11.5, coreHex: 0xeef8ff, coolHex: 0x3b82f6, coronaHex: 0x38bdf8, oblate: 1.0,  granScale: 4.5 },
  { id: 'betelgeuse', name: 'Betelgeuse',        type: 'M1-2 Red Supergiant',  dist: '548 ly',   ra:  5.919, dec:   7.407, distLy: 548.0, tempK: 3600,  radius: 18.5, coreHex: 0xffbe73, coolHex: 0x7f1306, coronaHex: 0xd93814, oblate: 1.0,  granScale: 1.7 },
];

// -----------------------------------------------------------------------------
// 3. TRUE 3D RAY-MARCHED VOLUMETRIC NEBULAE (REAL J2000 3D MILKY WAY COORDS & 1:1 RADII!)
// -----------------------------------------------------------------------------
export const NEBULA_CATALOG = [
  { id: 'pillars', name: 'Pillars of Creation (M16)', dist: '6,500 ly', sub: 'Sagittarius Arm • JWST/HST', ra: 18.313, dec: -13.807, distLy: 6500, radius: 12.0 },
  { id: 'orion',   name: 'Orion Nebula (M42)',        dist: '1,344 ly', sub: 'Orion Spur • Trapezium H-II', ra:  5.588, dec:  -5.388, distLy: 1344, radius: 14.0 },
  { id: 'ring',    name: 'Ring Nebula (M57)',         dist: '2,570 ly', sub: 'Lyra • JWST Planetary Shell', ra: 18.893, dec:  33.029, distLy: 2570, radius:  3.8 },
  { id: 'crab',    name: 'Crab Nebula (M1)',          dist: '6,500 ly', sub: 'Perseus Arm • Pulsar SNR',    ra:  5.575, dec:  22.015, distLy: 6500, radius:  7.5 },
];

// -----------------------------------------------------------------------------
// 4. UNIVERSAL KERR BLACK HOLE CATALOG (Gargantua 54-Step Factored Geodesics!)
//    Every Hero Galaxy maps to its own customized Kerr SMBH when you zoom in!
// -----------------------------------------------------------------------------
export const BLACK_HOLE_CATALOG = {
  sgra:      { id: 'sgra',      hostFrame: 'galactic', hostId: 'milkyway',  name: 'Sagittarius A* (Gargantua)', mass: '4.15 Million M☉', dist: '26,670 ly',  spin: 0.88, diskTint: 0xf4b670, brightness: 1.32, regime: 1.0, hasJet: false, jetCol: 0x7dd3fc },
  lmcbh:     { id: 'lmcbh',     hostFrame: 'cosmic',   hostId: 'lmc',       name: 'LMC* (HVS-Inferred SMBH)',   mass: '~600,000 M☉',     dist: '163,000 ly', spin: 0.72, diskTint: 0xdcb892, brightness: 1.18, regime: 0.0, hasJet: false, jetCol: 0x93c5fd },
  m31bh:     { id: 'm31bh',     hostFrame: 'cosmic',   hostId: 'andromeda', name: 'M31* (Andromeda P1/P2)',     mass: '140 Million M☉',  dist: '2.54 Mly',   spin: 0.80, diskTint: 0x8cc2ff, brightness: 1.28, regime: 0.0, hasJet: false, jetCol: 0x93c5fd },
  m81bh:     { id: 'm81bh',     hostFrame: 'cosmic',   hostId: 'm81',       name: 'M81* (Bode Core)',           mass: '70 Million M☉',   dist: '11.8 Mly',   spin: 0.82, diskTint: 0xffc478, brightness: 1.26, regime: 0.0, hasJet: true,  jetCol: 0x60a5fa },
  cenabh:    { id: 'cenabh',    hostFrame: 'cosmic',   hostId: 'cena',      name: 'Centaurus A* (Radio AGN)',   mass: '55 Million M☉',   dist: '12.4 Mly',   spin: 0.90, diskTint: 0xff9b42, brightness: 1.38, regime: 0.0, hasJet: true,  jetCol: 0x7dd3fc },
  m51bh:     { id: 'm51bh',     hostFrame: 'cosmic',   hostId: 'whirlpool', name: 'M51* (Whirlpool Seyfert)',   mass: '1 Million M☉',    dist: '23.5 Mly',   spin: 0.78, diskTint: 0xffb866, brightness: 1.25, regime: 0.0, hasJet: false, jetCol: 0x60a5fa },
  m104bh:    { id: 'm104bh',    hostFrame: 'cosmic',   hostId: 'sombrero',  name: 'M104* (Sombrero SMBH)',      mass: '1.0 Billion M☉',  dist: '31.1 Mly',   spin: 0.82, diskTint: 0xffc978, brightness: 1.30, regime: 0.0, hasJet: false, jetCol: 0x93c5fd },
  m87bh:     { id: 'm87bh',     hostFrame: 'cosmic',   hostId: 'm87',       name: 'M87* (Powehi EHT)',          mass: '6.5 Billion M☉',  dist: '53.5 Mly',   spin: 0.93, diskTint: 0xff8b3d, brightness: 1.48, regime: 0.0, hasJet: true,  jetCol: 0x60a5fa },
  ic1101bh:  { id: 'ic1101bh',  hostFrame: 'cosmic',   hostId: 'ic1101',    name: 'IC 1101* (Abell 2029 UMBH)', mass: '40 Billion M☉',   dist: '1.045 Gly',  spin: 0.91, diskTint: 0xffa852, brightness: 1.42, regime: 0.0, hasJet: true,  jetCol: 0x93c5fd },
  oj287:     { id: 'oj287',     hostFrame: 'cosmic',   hostId: 'oj287g',    name: 'OJ 287 Binary SMBH',         mass: '18B + 150M M☉',   dist: '3.5 Gly',    spin: 0.94, diskTint: 0xff7038, brightness: 1.44, regime: 0.0, hasJet: true,  jetCol: 0xff6b35, binary: true },
  horseshoe: { id: 'horseshoe', hostFrame: 'cosmic',   hostId: 'horseshoe', name: 'Cosmic Horseshoe UMBH',      mass: '36 Billion M☉',   dist: '5.5 Gly',    spin: 0.90, diskTint: 0xffb35c, brightness: 1.46, regime: 0.0, hasJet: false, jetCol: 0x60a5fa },
  ton618:    { id: 'ton618',    hostFrame: 'cosmic',   hostId: 'ton618g',   name: 'TON 618 Hyper-Quasar',       mass: '40–66 Billion M☉',dist: '10.8 Gly',   spin: 0.95, diskTint: 0x93c5fd, brightness: 1.56, regime: 2.0, hasJet: true,  jetCol: 0x60a5fa },
  j0529:     { id: 'j0529',     hostFrame: 'cosmic',   hostId: 'j0529g',    name: 'QSO J0529-4351 (500T L☉)',   mass: '~1–17 Billion M☉',dist: '12.0 Gly',   spin: 0.96, diskTint: 0xbae6fd, brightness: 1.62, regime: 2.0, hasJet: true,  jetCol: 0xfbbf24 },
  // ESA Gaia DR4 (Dec 2026) Dormant Stellar-Mass Black Holes with Real Orbiting Companion Stars!
  gaiabh21:  { id: 'gaiabh21',  hostFrame: 'galactic', hostId: 'solar_neighborhood', name: 'Gaia BH21 (Nearest • WD)', mass: 'Stellar BH + WD', dist: '~650 ly (200 pc)', spin: 0.65, diskTint: 0x6ea8fe, brightness: 0.06, regime: 0.0, hasJet: false, dormant: true, companion: { label: 'White Dwarf', col: 0xdbeafe, glow: 0x60a5fa, sz: 0.032, orbitR: 0.54, spd: 0.62, incl: 0.22 } },
  gaiabh1:   { id: 'gaiabh1',   hostFrame: 'galactic', hostId: 'solar_neighborhood', name: 'Gaia BH1 (Sun-Like Star)', mass: '9.62 M☉',         dist: '1,560 ly',         spin: 0.62, diskTint: 0x7cb8ff, brightness: 0.05, regime: 0.0, hasJet: false, dormant: true, companion: { label: 'G-Type Star (5850K)', col: 0xfff3c4, glow: 0xfbbf24, sz: 0.052, orbitR: 0.62, spd: 0.48, incl: 0.18 } },
  gaiabh4:   { id: 'gaiabh4',   hostFrame: 'galactic', hostId: 'solar_neighborhood', name: 'Gaia BH4 (1.88d X-Ray)',   mass: '~9 M☉ (DR4)',     dist: '~2,600 ly',        spin: 0.76, diskTint: 0x7dd3fc, brightness: 0.24, regime: 0.0, hasJet: false, dormant: true, companion: { label: 'Close Companion (1.88d)', col: 0xe0f2fe, glow: 0x38bdf8, sz: 0.044, orbitR: 0.44, spd: 1.45, incl: 0.14 } },
  gaiabh3:   { id: 'gaiabh3',   hostFrame: 'galactic', hostId: 'milkyway',           name: 'Gaia BH3 (31 M☉ Giant)',   mass: '31 M☉ (DR4 rev)', dist: '1,926 ly',         spin: 0.72, diskTint: 0x93c5fd, brightness: 0.05, regime: 0.0, hasJet: false, dormant: true, companion: { label: 'Metal-Poor Giant', col: 0xffd28a, glow: 0xf97316, sz: 0.068, orbitR: 0.74, spd: 0.34, incl: 0.26 } },
  gaiabh15:  { id: 'gaiabh15',  hostFrame: 'galactic', hostId: 'milkyway',           name: 'Gaia BH15 (37.4 M☉ Max)',  mass: '37.4 M☉ (DR4)',   dist: '~9,000 ly',        spin: 0.78, diskTint: 0x8cc2ff, brightness: 0.06, regime: 0.0, hasJet: false, dormant: true, companion: { label: 'Ancient Metal-Poor Giant', col: 0xffc675, glow: 0xea580c, sz: 0.072, orbitR: 0.78, spd: 0.30, incl: 0.28 } },
};

// -----------------------------------------------------------------------------
// 5. TRUE 1:1 EXTRAGALACTIC HERO GALAXIES (1 unit = 1 Mly; Exact Distances!)
//    Milky Way radius = 0.0528 Mly (52,850 ly). Hero disk radii are physically
//    proportioned in Mly (M31 = 0.11 Mly at 2.54 Mly -> 23x diameter gap!)
// -----------------------------------------------------------------------------
export const HERO_GALAXIES = [
  { id: 'localgroup', name: 'Milky Way (Local Group)', distTxt: '0 Mly',     pos: [0, 0, 0],               type: 'barred',     r: 0.053, tilt: [0.18, 0.0, 0.12],  arms: 4, core: [1.0, 0.84, 0.56], armCol: [0.62, 0.84, 1.0], bhId: 'sgra',      sub: 'Home • 105k ly' },
  { id: 'lmc',        name: 'Large Magellanic Cloud',  distTxt: '0.163 Mly', pos: [-0.095, -0.092, 0.094], type: 'irregular',  r: 0.016, tilt: [0.45, 0.2, 0.6],   arms: 1, core: [1.0, 0.88, 0.68], armCol: [0.55, 0.84, 1.0], bhId: 'lmcbh',     sub: '163k ly' },
  { id: 'aquarius4',  name: 'Aquarius IV (Rubin 2026)',distTxt: '0.355 Mly', pos: [0.22, -0.18, 0.21],     type: 'irregular',  r: 0.008, tilt: [0.2, 0.4, 0.1],    arms: 1, core: [0.95, 0.90, 0.82],armCol: [0.65, 0.82, 1.0], bhId: null,        sub: '355k ly Dwarf' },
  { id: 'andromeda',  name: 'Andromeda (M31)',         distTxt: '2.54 Mly',  pos: [1.56, 0.68, -1.89],     type: 'spiral',     r: 0.076, tilt: [0.78, 0.35, -0.4], arms: 2, core: [1.0, 0.88, 0.65], armCol: [0.72, 0.88, 1.0], bhId: 'm31bh',     sub: '2.54 Mly • 152k ly' },
  { id: 'triangulum', name: 'Triangulum (M33)',        distTxt: '2.73 Mly',  pos: [1.96, 0.38, -1.86],     type: 'spiral',     r: 0.030, tilt: [-0.45, 0.3, 0.2],  arms: 3, core: [0.95, 0.90, 0.82],armCol: [0.55, 0.82, 1.0], bhId: 'm31bh',     sub: '2.73 Mly • 60k ly' },
  { id: 'm81',        name: "Bode's Galaxy (M81)",     distTxt: '11.8 Mly',  pos: [-6.4, 5.2, 8.4],        type: 'spiral',     r: 0.046, tilt: [0.55, -0.5, 0.25], arms: 2, core: [1.0, 0.82, 0.52], armCol: [0.66, 0.84, 1.0], bhId: 'm81bh',     sub: '11.8 Mly • 92k ly' },
  { id: 'cena',       name: 'Centaurus A (NGC 5128)',  distTxt: '12.4 Mly',  pos: [-7.8, -3.9, -8.8],      type: 'radio',      r: 0.036, tilt: [0.35, 0.5, -0.4],  arms: 2, core: [1.0, 0.86, 0.64], armCol: [0.95, 0.82, 0.65],jet: true, bhId: 'cenabh', sub: '12.4 Mly AGN' },
  { id: 'whirlpool',  name: 'Whirlpool (M51)',         distTxt: '23.5 Mly',  pos: [-14.2, 14.8, -11.5],    type: 'whirlpool',  r: 0.039, tilt: [0.18, 0.2, 0.12],  arms: 2, core: [1.0, 0.86, 0.62], armCol: [0.60, 0.84, 1.0], bhId: 'm51bh',     sub: '23.5 Mly • 77k ly' },
  { id: 'sombrero',   name: 'Sombrero (M104)',         distTxt: '31.1 Mly',  pos: [16.8, -6.2, -25.4],     type: 'sombrero',   r: 0.032, tilt: [0.14, 0.2, -0.08], arms: 2, core: [1.0, 0.88, 0.62], armCol: [0.95, 0.84, 0.62],bhId: 'm104bh',    sub: '31.1 Mly • 64k ly' },
  { id: 'm87',        name: 'Messier 87 (Virgo Core)', distTxt: '53.5 Mly',  pos: [-24.0, 8.2, -47.2],     type: 'elliptical', r: 0.070, tilt: [0.32, -0.2, 0.42], arms: 0, core: [1.0, 0.86, 0.58], armCol: [0.98, 0.80, 0.50],jet: true, bhId: 'm87bh',  sub: '53.5 Mly • 140k ly' },
  { id: 'ic1101',     name: 'IC 1101 (Abell 2029)',    distTxt: '1.045 Gly', pos: [-540, 290, -845],       type: 'elliptical', r: 0.850, tilt: [0.3, 0.6, 0.2],    arms: 0, core: [1.0, 0.88, 0.62], armCol: [1.0, 0.80, 0.48], bhId: 'ic1101bh',  sub: '1.045 Gly • 1.7 Mly' },
  { id: 'oj287g',     name: 'OJ 287 Blazar Host',      distTxt: '3.5 Gly',   pos: [-2100, -950, 2650],     type: 'elliptical', r: 0.140, tilt: [0.18, 0.0, 0.12],  arms: 0, core: [1.0, 0.80, 0.55], armCol: [1.0, 0.56, 0.30], jet: true, bhId: 'oj287',  sub: '3.5 Gly Binary' },
  { id: 'horseshoe',  name: 'Cosmic Horseshoe Lens',   distTxt: '5.5 Gly',   pos: [3200, 1850, -4080],     type: 'lens',       r: 0.220, tilt: [0.25, 0.4, 0.1],   arms: 0, core: [1.0, 0.78, 0.45], armCol: [0.42, 0.76, 1.0], bhId: 'horseshoe', sub: '5.5 Gly • 36B M☉' },
  { id: 'ton618g',    name: 'TON 618 Quasar',          distTxt: '10.8 Gly',  pos: [6200, 4100, -7800],     type: 'elliptical', r: 0.180, tilt: [0.28, 0.4, -0.18], arms: 0, core: [0.85, 0.94, 1.0], armCol: [0.55, 0.78, 1.0], jet: true, bhId: 'ton618', sub: '10.8 Gly Quasar' },
  { id: 'j0529g',     name: 'QSO J0529-4351',          distTxt: '12.0 Gly',  pos: [-7400, -4200, -8450],   type: 'elliptical', r: 0.200, tilt: [-0.22, 0.3, 0.24], arms: 0, core: [1.0, 0.96, 0.82], armCol: [1.0, 0.72, 0.35], jet: true, bhId: 'j0529',  sub: '12.0 Gly 500T L☉' },
];

// -----------------------------------------------------------------------------
// 6. TRUE 1:1 LANIAKEA SUPERCLUSTER (520 Mly Span) & COSMIC WEB ANATOMY (Mly!)
//    Milky Way at (0,0,0) sits inside the outer Virgo-lobe rim bordering Local Void!
// -----------------------------------------------------------------------------
export const LANIAKEA_TRUE = {
  center:    [-145, -22, -210],     // Great Attractor / Norma (~256 Mly away)
  radii:     [265, 175, 290],       // ~520 Mly true diameter!
  attractor: [-145, -22, -210],     // Great Attractor (Norma)
  localVoid: [115, 42, 130],        // Empty Local Void bordering Milky Way
  virgo:     [-24.0, 8.2, -47.2],   // Virgo Cluster (53.5 Mly)
  hydraCent: [-88, -14, -124],      // Hydra-Centaurus Trunk (~152 Mly)
  pavoIndus: [-42, -76, -158],      // Pavo-Indus Southern Strand
  antlia:    [-198, 44, -182],      // Antlia Wall
  vela:      [-72, 12, -295],       // Vela Supercluster (Zone of Avoidance)
  ophiuchus: [-235, -62, -310],     // Ophiuchus bridge
  shapley:   [-395, -95, -510],     // Shapley Supercluster (~650 Mly!)
  perseus:   [165, 32, 185],        // Perseus-Pisces Exterior Basin (~250 Mly)
  coma:      [-165, 185, -210],     // Coma Wall (~320 Mly)
};

// Quipu (2025) & Companion Superstructures + Great Walls + Supervoids at True 1:1 Mly!
export const SUPERSTRUCTURES_TRUE = [
  {
    id: 'quipu', name: 'Quipu Superstructure (2025)', color: 0xfb7185, accent: 0xfbbf24,
    spine: [[-680, 120, -490], [-560, 45, -660], [-380, -35, -790], [-140, -75, -860], [120, -25, -890], [390, 55, -810], [640, 140, -680]],
    branches: [[[-560, 45, -660], [-710, -85, -740]], [[-380, -35, -790], [-440, -190, -910]], [[-140, -75, -860], [-95, 110, -1020]]],
    labelPos: [-140, -25, -860], sub: '1.3 Gly Knotted Cord',
  },
  {
    id: 'shapley', name: 'Shapley Supercluster', color: 0x38bdf8, accent: 0x93c5fd,
    spine: [[-340, -82, -460], [-395, -95, -510], [-465, -110, -565], [-540, -90, -620]],
    branches: [[[-395, -95, -510], [-490, -160, -580]]],
    labelPos: [-425, -95, -535], sub: '650 Mly Pull',
  },
  {
    id: 'sloanwall', name: 'Sloan Great Wall', color: 0xfbbf24, accent: 0xfde68a,
    spine: [[620, 310, -520], [840, 380, -220], [960, 290, 140], [820, 160, 490], [580, 40, 740]],
    branches: [],
    labelPos: [920, 320, 110], sub: '1.37 Gly Wall',
  },
  {
    id: 'bosswall', name: 'BOSS Great Wall', color: 0xf97316, accent: 0xfdba74,
    spine: [[-3400, -1200, 2600], [-2200, -1650, 3550], [-950, -1450, 4150], [450, -1050, 4250], [1650, -600, 3750]],
    branches: [],
    labelPos: [-950, -1450, 4150], sub: '4.5 Gly Complex',
  },
  {
    id: 'hcbwall', name: 'Hercules–Corona Borealis Wall', color: 0xf43f5e, accent: 0xfda4af,
    spine: [[-8200, 4600, -3400], [-6100, 5900, -5800], [-3200, 6400, -7900], [800, 5600, -8800], [4400, 3800, -8100]],
    branches: [],
    labelPos: [-3200, 6400, -7900], sub: '~10 Gly Frontier',
  },
];

// Real 3D ESA Gaia Constellations (RA hours, Dec deg, Distance ly)
export const GAIA_STARS = {
  Betelgeuse: [5.919, 7.407, 548, '#ffb07c', 1.7], Rigel: [5.242, -8.202, 863, '#b5d6ff', 1.8],
  Bellatrix: [5.419, 6.350, 250, '#cce2ff', 1.2], Alnitak: [5.679, -1.943, 1260, '#a8ccff', 1.4],
  Alnilam: [5.603, -1.202, 1344, '#a8ccff', 1.5], Mintaka: [5.533, -0.299, 1200, '#b5d6ff', 1.3],
  Saiph: [5.796, -9.670, 650, '#b8d8ff', 1.2], Dubhe: [11.062, 61.751, 123, '#ffd2a1', 1.3],
  Merak: [11.031, 56.382, 79.7, '#e4eeff', 1.1], Phecda: [11.897, 53.695, 83.2, '#e4eeff', 1.1],
  Megrez: [12.257, 57.033, 80.5, '#e8f0ff', 0.9], Alioth: [12.900, 55.960, 82.6, '#eaf2ff', 1.3],
  Mizar: [13.399, 54.925, 82.9, '#e8f0ff', 1.2], Alkaid: [13.792, 49.313, 103.9, '#bfd8ff', 1.3],
  Caph: [0.153, 59.150, 54.7, '#fff2d6', 1.1], Schedar: [0.675, 56.537, 228, '#ffca8a', 1.3],
  GammaCas: [0.945, 60.717, 550, '#b3d4ff', 1.3], Ruchbah: [1.430, 60.235, 99.4, '#e6efff', 1.1],
  Segin: [1.907, 63.670, 410, '#bdd8ff', 1.0], Antares: [16.490, -26.432, 550, '#ff8e66', 1.8],
  Shaula: [17.560, -37.104, 570, '#b5d4ff', 1.4], Sargas: [17.622, -42.998, 300, '#fff0c8', 1.3],
  Dschubba: [16.006, -22.622, 444, '#bad6ff', 1.2], Graffias: [16.091, -19.805, 404, '#bed8ff', 1.2],
  Sirius: [6.752, -16.716, 8.6, '#d9ecff', 1.9], AlphaCen: [14.660, -60.834, 4.37, '#fff4cc', 1.6],
  Vega: [18.616, 38.784, 25.04, '#d6eaff', 1.7], Polaris: [2.530, 89.264, 433, '#fff0c2', 1.4],
  Deneb: [20.690, 45.280, 2615, '#d4e8ff', 1.7], Altair: [19.846, 8.868, 16.7, '#eef6ff', 1.4],
};

export const CONSTELLATION_EDGES = [
  ['Betelgeuse','Bellatrix'], ['Bellatrix','Mintaka'], ['Mintaka','Alnilam'], ['Alnilam','Alnitak'],
  ['Alnitak','Betelgeuse'], ['Mintaka','Rigel'], ['Alnitak','Saiph'], ['Rigel','Saiph'],
  ['Dubhe','Merak'], ['Merak','Phecda'], ['Phecda','Megrez'], ['Megrez','Dubhe'],
  ['Megrez','Alioth'], ['Alioth','Mizar'], ['Mizar','Alkaid'],
  ['Caph','Schedar'], ['Schedar','GammaCas'], ['GammaCas','Ruchbah'], ['Ruchbah','Segin'],
  ['Graffias','Dschubba'], ['Dschubba','Antares'], ['Antares','Sargas'], ['Sargas','Shaula'],
];

// Exact IAU J2000 Equatorial (RA hours, Dec deg) -> True Galactic (l, b) Offset from Sol in Milky Way Frame!
// Aligns Pillars of Creation (M16), Crab Nebula (M1), Orion (M42), and all Gaia constellations accurately to the Milky Way disk!
const _RA_NGP = (192.85948 * Math.PI) / 180;
const _DEC_NGP = (27.12825 * Math.PI) / 180;
const _L_NCP = (122.93192 * Math.PI) / 180;
const _solLenXZ = Math.hypot(SOL_GAL_POS[0], SOL_GAL_POS[2]);
const _uGCx = -SOL_GAL_POS[0] / _solLenXZ, _uGCz = -SOL_GAL_POS[2] / _solLenXZ; // l = 0° (toward Sgr A*)
const _uG90x = _uGCz, _uG90z = -_uGCx; // l = 90° (cross(Y_north, uGC) in XZ galactic plane!)

export function raDecDistToGalOffset(raHrs, decDeg, distLy) {
  const ra = (raHrs / 24) * Math.PI * 2;
  const dec = (decDeg * Math.PI) / 180;
  const sinB = Math.sin(dec) * Math.sin(_DEC_NGP) + Math.cos(dec) * Math.cos(_DEC_NGP) * Math.cos(ra - _RA_NGP);
  const b = Math.asin(Math.max(-1, Math.min(1, sinB)));
  const y = Math.cos(dec) * Math.sin(ra - _RA_NGP);
  const x = Math.sin(dec) * Math.cos(_DEC_NGP) - Math.cos(dec) * Math.sin(_DEC_NGP) * Math.cos(ra - _RA_NGP);
  const l = _L_NCP - Math.atan2(y, x);
  const cb = Math.cos(b), cl = Math.cos(l), sl = Math.sin(l);
  return [
    distLy * (cb * cl * _uGCx + cb * sl * _uG90x),
    distLy * Math.sin(b),
    distLy * (cb * cl * _uGCz + cb * sl * _uG90z),
  ];
}

export function raDecDistToXYZ(raHrs, decDeg, distLy) {
  return raDecDistToGalOffset(raHrs, decDeg, distLy);
}

export function fmtSolarDist(km) {
  const a = Math.abs(km);
  if (a < 1) return `${(km * 1000).toFixed(0)} m`;
  if (a < 10_000) return `${km.toFixed(1)} km`;
  if (a < 1_000_000) return `${Math.round(km).toLocaleString('en-IN')} km`;
  if (a < 30_000_000) return `${(km / 1e6).toFixed(2)} M km`;
  return `${(km / KM_PER_AU).toFixed(3)} AU`;
}

export function fmtLightTime(km) {
  const sec = Math.abs(km) / C_KM_S;
  if (sec < 1) return `${(sec * 1000).toFixed(1)} ms`;
  if (sec < 120) return `${sec.toFixed(1)} s`;
  if (sec < 7200) return `${(sec / 60).toFixed(1)} min`;
  return `${(sec / 3600).toFixed(2)} hr`;
}

export function fmtLy(ly) {
  const a = Math.abs(ly);
  if (a < 0.01) return `${(ly * 63241).toFixed(0)} AU`;
  if (a < 1000) return `${ly.toFixed(1)} ly`;
  if (a < 1_000_000) return `${(ly / 1000).toFixed(2)} kly`;
  return `${(ly / 1e6).toFixed(2)} Mly`;
}

export function fmtMly(mly) {
  const a = Math.abs(mly);
  if (a < 0.001) return `${(mly * 1e6).toFixed(0)} ly`;
  if (a < 1) return `${(mly * 1000).toFixed(1)} kly`;
  if (a < 1000) return `${mly.toFixed(1)} Mly`;
  return `${(mly / 1000).toFixed(2)} Gly`;
}

export function approxRedshiftFromMly(mly) {
  const gly = mly / 1000;
  if (gly < 0.15) return 'z < 0.01';
  if (gly < 12) return `z ≈ ${(gly * 0.095).toFixed(2)}`;
  if (gly < 30) return `z ≈ ${(1.1 + Math.pow((gly - 12) / 7, 1.8)).toFixed(1)}`;
  if (gly < 44.5) return `z ≈ ${(6.0 + Math.pow((gly - 30) / 4.2, 2.2)).toFixed(1)} (JWST Era)`;
  return 'z ≈ 1089 (Planck CMB)';
}

export class Vec3D {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
}

export function makeRng(seed) {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

export function randGauss(rng) {
  return (rng() + rng() + rng() - 1.5) * 1.15;
}

export function hash2(x, y, seed) {
  const h = Math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453123;
  return h - Math.floor(h);
}
