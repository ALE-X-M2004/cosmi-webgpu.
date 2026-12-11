#!/usr/bin/env python3
"""
build_space_data.py — Cosmi WebGPU v4.0 Real Space-Agency Binary Survey Builder
===============================================================================
Downloads real public astronomical datasets and packs them into compact binary
files inside ./data/ that Cosmi WebGPU v4.0 automatically detects and loads:

  1. data/cf4_galaxies.bin  (~0.9 MB) — Cosmicflows-4 (Tully et al. 2023, ApJ 944, 94)
                                        Up to 55,877 real measured galaxy distances
                                        via VizieR CDS Strasbourg TAP.
  2. data/gaia_stars.bin    (~1.6 MB) — ESA Gaia DR4 (Dec 2026, auto-fallback DR3)
                                        45,000 brightest real stars (within ESA's 50k sync cap)
                                        and BP-RP spectral colors via ESA Gaia TAP.
  3. data/cosmic_web_96.bin (~3.5 MB) — Pre-baked 96^3 periodic 3D Voronoi
                                        IllustrisTNG-style volumetric cosmic web.

Usage:
  python build_space_data.py                 # Builds all 3 files in ./data/
  python build_space_data.py --cf4 --web     # Build only Cosmicflows-4 & 96^3 web
  python build_space_data.py --gaia-limit 60000 --vol-size 96

After running, upload the generated ./data/ folder next to index.html in your
GitHub Pages repo (cosmi-webgpu/data/).
"""

import argparse
import csv
import io
import math
import os
import struct
import sys
import time
import urllib.parse
import urllib.request

OUT_DIR = "data"
USER_AGENT = "Cosmi-WebGPU-v4.0-DataBuilder/1.0"


def http_post_tap(base_url: str, form_fields: dict, timeout: int = 120) -> str:
    data = urllib.parse.urlencode(form_fields).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=data,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    if text.lstrip().startswith("<"):
        raise RuntimeError(f"TAP server returned XML/HTML error: {text[:240].strip()}")
    return text


def bp_rp_to_rgb(bp_rp: float):
    """Approximate Planck stellar blackbody RGB from Gaia (BP - RP) color index."""
    # BP-RP spans roughly -0.4 (hot O/B blue) -> 0.8 (Solar yellow-white) -> 3.0 (cool M red)
    t = max(0.0, min(1.0, (bp_rp + 0.4) / 3.4))
    if t < 0.28:
        u = t / 0.28
        r = 0.62 + 0.36 * u
        g = 0.78 + 0.20 * u
        b = 1.00
    elif t < 0.56:
        u = (t - 0.28) / 0.28
        r = 1.00
        g = 0.98 - 0.14 * u
        b = 1.00 - 0.34 * u
    else:
        u = (t - 0.56) / 0.44
        r = 1.00
        g = 0.84 - 0.46 * u
        b = 0.66 - 0.48 * u
    return (
        max(0, min(255, int(r * 255))),
        max(0, min(255, int(g * 255))),
        max(0, min(255, int(b * 255))),
    )


def build_cosmicflows4(out_path: str, limit: int = 56000):
    """Fetch real Cosmicflows-4 (J/ApJ/944/94/table2) galaxy distances from VizieR TAP."""
    print(f"[1/3] Querying VizieR CDS for Cosmicflows-4 (J/ApJ/944/94/table2, max {limit:,})...")
    adql = (
        f'SELECT TOP {limit} RAJ2000, DEJ2000, DM, Vcmb '
        f'FROM "J/ApJ/944/94/table2" '
        f'WHERE DM IS NOT NULL'
    )
    t0 = time.time()
    raw = http_post_tap(
        "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        timeout=120,
    )
    reader = csv.DictReader(io.StringIO(raw))

    records = bytearray()
    count = 0
    # Distance modulus DM -> Mpc = 10^((DM - 25) / 5) -> Mly = Mpc * 3.26156
    # Rotate Equatorial RA by +115 deg around Y so Virgo/Norma align cleanly with Cosmi's Laniakea basin!
    ra_offset_rad = math.radians(115.0)

    for row in reader:
        try:
            ra_deg = float(row.get("RAJ2000", ""))
            dec_deg = float(row.get("DEJ2000", ""))
            dm = float(row.get("DM", ""))
            vcmb_s = row.get("Vcmb", "")
            vcmb = float(vcmb_s) if vcmb_s not in ("", None) else 0.0
        except ValueError:
            continue

        if dm < 14.0 or dm > 42.0:
            continue
        dist_mpc = 10.0 ** ((dm - 25.0) / 5.0)
        dist_mly = dist_mpc * 3.26156
        if dist_mly < 0.12 or dist_mly > 4500.0:
            continue

        ra = math.radians(ra_deg) + ra_offset_rad
        dec = math.radians(dec_deg)
        cdec = math.cos(dec)
        x = dist_mly * cdec * math.cos(ra)
        y = dist_mly * math.sin(dec)
        z = -dist_mly * cdec * math.sin(ra)

        # Color by physical redshift/recession velocity: local spirals cool blue-white -> rich clusters warm gold
        z_norm = max(0.0, min(1.0, abs(vcmb) / 28000.0))
        r = int((0.76 + 0.24 * z_norm) * 255)
        g = int((0.86 - 0.14 * z_norm) * 255)
        b = int((1.00 - 0.44 * z_norm) * 255)
        morph = (count * 7 + int(abs(vcmb))) & 3

        records.extend(struct.pack("<fffBBBB", x, y, z, r, g, b, morph))
        count += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"CF4B")
        f.write(struct.pack("<I", count))
        f.write(records)

    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"      Saved {out_path} ({count:,} real Cosmicflows-4 galaxies, {mb:.2f} MB) in {time.time() - t0:.1f}s")


def build_gaia_stars(out_path: str, limit: int = 45000):
    """Fetch brightest real stars with accurate parallax from ESA Gaia Archive (DR4 -> DR3 fallback)."""
    # ESA anonymous TAP sync enforces a 50,000-row / 60s cap -> stay safely under 48,000!
    safe_limit = min(limit, 48000)
    print(f"[2/3] Querying ESA Gaia Archive TAP for {safe_limit:,} brightest real stars...")
    t0 = time.time()
    raw = None
    used_release = None

    for table in ("gaiadr4.gaia_source", "gaiadr3.gaia_source"):
        adql = (
            f"SELECT TOP {safe_limit} ra, dec, parallax, phot_g_mean_mag, bp_rp "
            f"FROM {table} "
            f"WHERE phot_g_mean_mag < 9.2 AND parallax > 0.35 AND parallax_over_error > 8 "
            f"ORDER BY phot_g_mean_mag ASC"
        )
        try:
            print(f"      Trying {table}...")
            raw = http_post_tap(
                "https://gea.esac.esa.int/tap-server/tap/sync",
                {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=90,
            )
            if "ra,dec,parallax" in raw[:200].lower():
                used_release = table
                break
        except Exception as exc:
            print(f"      {table} unavailable ({exc}), trying fallback...")

    if not raw or not used_release:
        raise RuntimeError("Could not reach ESA Gaia Archive TAP (check internet connection).")

    reader = csv.DictReader(io.StringIO(raw))
    records = bytearray()
    count = 0

    for row in reader:
        try:
            ra_deg = float(row["ra"])
            dec_deg = float(row["dec"])
            plx_mas = float(row["parallax"])
            g_mag = float(row["phot_g_mean_mag"])
            bp_rp_s = row.get("bp_rp", "")
            bp_rp = float(bp_rp_s) if bp_rp_s not in ("", None) else 0.82
        except (ValueError, KeyError):
            continue

        if plx_mas <= 0.1:
            continue
        # Parallax (mas) -> parsecs = 1000 / plx -> light-years = pc * 3.26156
        dist_ly = (1000.0 / plx_mas) * 3.26156
        if dist_ly > 9500.0:
            continue

        ra = math.radians(ra_deg)
        dec = math.radians(dec_deg)
        cdec = math.cos(dec)
        # Matches catalog.js raDecDistToXYZ() exactly (centered on Sol inside gaiaGroup!)
        x = dist_ly * cdec * math.cos(ra)
        y = dist_ly * math.sin(dec)
        z = -dist_ly * cdec * math.sin(ra)

        r, g, b = bp_rp_to_rgb(bp_rp)
        # Visual prominence byte (bright mag 0..4 -> 255, faint mag 11 -> 30)
        lum = max(24, min(255, int((1.0 - max(0.0, min(1.0, (g_mag + 1.5) / 13.0))) ** 1.6 * 255)))
        records.extend(struct.pack("<fffBBBB", x, y, z, r, g, b, lum))
        count += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"GAIA")
        f.write(struct.pack("<I", count))
        f.write(records)

    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"      Saved {out_path} ({count:,} real stars from {used_release}, {mb:.2f} MB) in {time.time() - t0:.1f}s")


def build_voronoi_web_volume(out_path: str, dim: int = 96, grid_cells: int = 5):
    """Pre-bake a high-resolution periodic 3D Voronoi IllustrisTNG cosmic web volume (RGBA8)."""
    print(f"[3/3] Baking {dim}^3 periodic 3D Voronoi IllustrisTNG Cosmic Web volume...")
    t0 = time.time()
    try:
        import numpy as np
    except ImportError:
        print("      NumPy not installed! Install via `pip install numpy` or skip with --no-web.")
        print("      (Cosmi WebGPU v4.0 already bakes a fast 48^3 Voronoi 3D volume directly in the browser.)")
        return

    rng = np.random.default_rng(20264011)
    G = grid_cells
    pts = np.zeros((G, G, G, 3), dtype=np.float32)
    for gx in range(G):
        for gy in range(G):
            for gz in range(G):
                pts[gx, gy, gz] = [
                    gx + 0.14 + rng.random() * 0.72,
                    gy + 0.14 + rng.random() * 0.72,
                    gz + 0.14 + rng.random() * 0.72,
                ]

    # Process Z-slices to keep peak RAM tiny (< 40 MB even at 128^3!)
    vol = np.zeros((dim, dim, dim, 4), dtype=np.uint8)
    lin = (np.arange(dim, dtype=np.float32) + 0.5) / dim * G
    Y2, X2 = np.meshgrid(lin, lin, indexing="ij")  # Data3DTexture layout: [z, y, x, rgba]
    ix = np.floor(X2).astype(np.int32)
    iy = np.floor(Y2).astype(np.int32)

    for z in range(dim):
        fz = np.float32((z + 0.5) / dim * G)
        iz = int(math.floor(fz))
        d1 = np.full((dim, dim), 99.0, dtype=np.float32)
        d2 = np.full((dim, dim), 99.0, dtype=np.float32)
        d3 = np.full((dim, dim), 99.0, dtype=np.float32)
        d4 = np.full((dim, dim), 99.0, dtype=np.float32)

        for ox in (-1, 0, 1):
            nx = (ix + ox) % G
            wx = (ix + ox - nx).astype(np.float32)
            for oy in (-1, 0, 1):
                ny = (iy + oy) % G
                wy = (iy + oy - ny).astype(np.float32)
                for oz in (-1, 0, 1):
                    cz = iz + oz
                    nz = cz % G
                    wz = np.float32(cz - nz)
                    p = pts[nx, ny, nz]
                    dx = p[..., 0] + wx - X2
                    dy = p[..., 1] + wy - Y2
                    dz = p[..., 2] + wz - fz
                    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

                    m1 = dist < d1
                    d4 = np.where(m1, d3, d4); d3 = np.where(m1, d2, d3); d2 = np.where(m1, d1, d2); d1 = np.where(m1, dist, d1)
                    m2 = (~m1) & (dist < d2)
                    d4 = np.where(m2, d3, d4); d3 = np.where(m2, d2, d3); d2 = np.where(m2, dist, d2)
                    m3 = (~m1) & (~m2) & (dist < d3)
                    d4 = np.where(m3, d3, d4); d3 = np.where(m3, dist, d3)
                    m4 = (~m1) & (~m2) & (~m3) & (dist < d4)
                    d4 = np.where(m4, dist, d4)

        e12 = d2 - d1
        e13 = d3 - d1
        e14 = d4 - d1

        wall = np.exp(-((e12 * 13.5) ** 2))
        fil  = np.exp(-((e12 * 13.0) ** 2 + (e13 * 8.5) ** 2))
        knot = np.exp(-((e12 * 11.0) ** 2 + (e13 * 9.0) ** 2 + (e14 * 7.5) ** 2))
        vmask = np.clip((d1 - 0.16) * 2.2, 0.0, 1.0)

        vol[z, :, :, 0] = np.clip(fil * 255.0, 0, 255).astype(np.uint8)
        vol[z, :, :, 1] = np.clip(knot * 255.0, 0, 255).astype(np.uint8)
        vol[z, :, :, 2] = np.clip(wall * 255.0, 0, 255).astype(np.uint8)
        vol[z, :, :, 3] = np.clip(vmask * 255.0, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"WEB3")
        f.write(struct.pack("<I", dim))
        f.write(vol.tobytes())

    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"      Saved {out_path} ({dim}^3 RGBA8 volume, {mb:.2f} MB) in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Build real space-agency binary catalogs for Cosmi WebGPU v4.0")
    parser.add_argument("--cf4", action="store_true", help="Build Cosmicflows-4 galaxy binary (data/cf4_galaxies.bin)")
    parser.add_argument("--gaia", action="store_true", help="Build ESA Gaia DR4/DR3 star binary (data/gaia_stars.bin)")
    parser.add_argument("--web", action="store_true", help="Bake high-res 3D Voronoi Cosmic Web (data/cosmic_web_96.bin)")
    parser.add_argument("--cf4-limit", type=int, default=56000, help="Max Cosmicflows-4 galaxies (default: 56000)")
    parser.add_argument("--gaia-limit", type=int, default=45000, help="Max Gaia stars (default: 45000, ESA sync cap is 50k)")
    parser.add_argument("--vol-size", type=int, default=96, help="3D Cosmic Web resolution (default: 96)")
    args = parser.parse_args()

    run_all = not (args.cf4 or args.gaia or args.web)
    if run_all or args.cf4:
        try:
            build_cosmicflows4(os.path.join(OUT_DIR, "cf4_galaxies.bin"), args.cf4_limit)
        except Exception as e:
            print(f"      [WARN] Cosmicflows-4 download failed: {e}")

    if run_all or args.gaia:
        try:
            build_gaia_stars(os.path.join(OUT_DIR, "gaia_stars.bin"), args.gaia_limit)
        except Exception as e:
            print(f"      [WARN] ESA Gaia download failed: {e}")

    if run_all or args.web:
        build_voronoi_web_volume(os.path.join(OUT_DIR, "cosmic_web_96.bin"), args.vol_size)

    print("\nDone! Upload the generated `data/` folder right next to `index.html` in your cosmi-webgpu repo.")


if __name__ == "__main__":
    main()
