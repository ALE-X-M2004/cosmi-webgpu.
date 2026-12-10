export const SCALE = {
  KM_PER_AU: 149_597_870.7,
  EARTH_RADIUS_KM: 6_371.0,
  EARTH_ATMO_RADIUS_KM: 6_515.0,
  MOON_RADIUS_KM: 1_737.4,
  EARTH_MOON_DIST_KM: 384_400.0,
  SUN_RADIUS_KM: 696_340.0,
};

// Normalized Sun direction vector (Earth sits at origin; Sun sits 1 AU along this vector)
export const SUN_DIRECTION = [0.88, 0.22, 0.42];
const sunLen = Math.hypot(...SUN_DIRECTION);
export const SUN_DIR_UNIT = SUN_DIRECTION.map((v) => v / sunLen);

export function formatDistance(km) {
  const abs = Math.abs(km);
  if (abs < 1) return `${(km * 1000).toFixed(0)} m`;
  if (abs < 10_000) return `${km.toFixed(1)} km`;
  if (abs < 1_000_000) return `${Math.round(km).toLocaleString('en-IN')} km`;
  if (abs < 50_000_000) return `${(km / 1e6).toFixed(2)} M km`;
  return `${(km / SCALE.KM_PER_AU).toFixed(3)} AU`;
}
