import * as THREE from 'three/webgpu';
import {
  color,
  mix,
  normalize,
  normalWorld,
  positionWorld,
  positionLocal,
  cameraPosition,
  dot,
  pow,
  max,
  clamp,
  smoothstep,
  sin,
  cos,
  float,
  oneMinus,
  abs,
} from 'three/tsl';

// Deterministic 3D sphere noise built from trig harmonics (works identically in WGSL & GLSL)
function sphereFbm(p) {
  const n1 = sin(p.x.mul(3.2).add(cos(p.z.mul(2.9)))).mul(cos(p.y.mul(3.4)));
  const n2 = sin(p.x.mul(7.1).sub(p.y.mul(6.3))).mul(cos(p.z.mul(6.8))).mul(0.5);
  const n3 = sin(p.z.mul(14.5).add(p.y.mul(13.2))).mul(cos(p.x.mul(15.1))).mul(0.25);
  return n1.add(n2).add(n3).mul(0.5).add(0.5);
}

export function createEarthMaterial(uSunDir) {
  const p = normalize(positionLocal);
  const continent = sphereFbm(p);
  const lat = abs(p.y);

  const deepOcean = color(0x071e42);
  const shallowOcean = color(0x0d4f8b);
  const landGreen = color(0x2d6a3e);
  const landArid = color(0x9b895d);
  const polarIce = color(0xeaf4ff);

  const oceanCol = mix(deepOcean, shallowOcean, smoothstep(0.35, 0.54, continent));
  const landCol = mix(landGreen, landArid, smoothstep(0.58, 0.82, continent));
  const landMask = smoothstep(0.52, 0.56, continent);

  let surface = mix(oceanCol, landCol, landMask);
  const iceMask = smoothstep(0.84, 0.93, lat.add(continent.mul(0.08)));
  surface = mix(surface, polarIce, iceMask);

  // Subtle cloud wisps
  const clouds = smoothstep(0.62, 0.84, sphereFbm(p.mul(1.8).add(1.3)));
  surface = mix(surface, color(0xf8fbff), clouds.mul(0.55));

  // Day/night terminator + ocean specular glint
  const N = normalize(normalWorld);
  const L = normalize(uSunDir);
  const V = normalize(cameraPosition.sub(positionWorld));
  const NdotL = dot(N, L);
  const daylight = smoothstep(-0.08, 0.22, NdotL);

  const H = normalize(L.add(V));
  const spec = pow(max(dot(N, H), 0.0), 48.0).mul(oneMinus(landMask)).mul(0.45).mul(daylight);

  // Faint city glow on the night side over continents
  const nightLights = color(0xffc978).mul(landMask).mul(oneMinus(daylight)).mul(0.16);

  const mat = new THREE.MeshBasicNodeMaterial();
  mat.colorNode = surface.mul(daylight.mul(0.95).add(0.025)).add(spec).add(nightLights);
  return mat;
}

export function createAtmosphereMaterial(uSunDir) {
  const N = normalize(normalWorld);
  const V = normalize(cameraPosition.sub(positionWorld));
  const L = normalize(uSunDir);

  const fresnel = pow(oneMinus(max(dot(N, V), 0.0)), 3.4);
  const sunFacing = smoothstep(-0.22, 0.35, dot(N, L));
  const terminatorWarmth = smoothstep(-0.18, 0.06, dot(N, L)).mul(
    oneMinus(smoothstep(0.06, 0.35, dot(N, L)))
  );

  const rayleighBlue = color(0x4ea8ff);
  const sunsetOrange = color(0xff8a4c);
  const glowColor = mix(rayleighBlue, sunsetOrange, terminatorWarmth.mul(0.55));

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
  });

  mat.colorNode = glowColor.mul(fresnel).mul(sunFacing).mul(1.55);
  mat.opacityNode = clamp(fresnel.mul(sunFacing).mul(1.2), 0.0, 1.0);
  return mat;
}

export function createMoonMaterial(uSunDir) {
  const p = normalize(positionLocal);
  const maria = sphereFbm(p.mul(1.2));
  const craters = sphereFbm(p.mul(5.5));

  const darkMaria = color(0x4a4d52);
  const highlands = color(0xa5a7ab);
  const base = mix(darkMaria, highlands, smoothstep(0.38, 0.65, maria)).mul(
    float(0.82).add(craters.mul(0.28))
  );

  const N = normalize(normalWorld);
  const L = normalize(uSunDir);
  const diffuse = smoothstep(-0.04, 0.16, dot(N, L)).mul(max(dot(N, L), 0.0));

  const mat = new THREE.MeshBasicNodeMaterial();
  mat.colorNode = base.mul(diffuse.mul(1.15).add(0.015));
  return mat;
}
