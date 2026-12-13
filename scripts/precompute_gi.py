"""Precompute physically integrated diffuse ring-shine irradiance onto Saturn.

Integrates reflected (south hemisphere) and transmitted (north hemisphere)
sunlight from the real Cassini RSS ring LUT (74,500 - 136,800 km) onto
Saturn's oblate 1-bar ellipsoid, accounting for Saturn's shadow on the rings
and local tangent-plane visibility.

Output: data/ring_shine_gi.npz (irradiance shape (90, 180, 4) float32)
"""

from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

A_EQ = 60_268.0
B_POL = 54_364.0
B_SUN_DEG = -8.7


def main():
    t0 = time.time()
    lut = np.load(DATA / "cassini_rss_ring_lut.npz")
    r_min, r_max = float(lut["r_min"]), float(lut["r_max"])
    props = lut["props"]  # (N, 4): tau, albedo, dust, wake
    color = lut["color"]  # (N, 4): r, g, b, 1
    r_lut = np.linspace(r_min, r_max, len(props))

    # Ring integration grid (40 radial bins x 72 azimuthal bins = 2,880 patches)
    nr, nphi = 40, 72
    r_edges = np.linspace(74_500.0, 136_800.0, nr + 1)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    dr = r_edges[1] - r_edges[0]
    dphi = 2.0 * np.pi / nphi
    phi_mid = np.linspace(-np.pi + 0.5 * dphi, np.pi - 0.5 * dphi, nphi)

    RR, PP = np.meshgrid(r_mid, phi_mid, indexing="ij")
    px = (RR * np.cos(PP)).ravel()
    py = (RR * np.sin(PP)).ravel()
    pz = np.zeros_like(px)
    p_ring = np.stack([px, py, pz], axis=-1)  # (M, 3)
    dA = (RR * dr * dphi).ravel()

    tau_r = np.interp(RR.ravel(), r_lut, props[:, 0])
    alb_r = np.interp(RR.ravel(), r_lut, props[:, 1])
    rgb_r = np.stack([
        np.interp(RR.ravel(), r_lut, color[:, c]) for c in range(3)
    ], axis=-1)

    # Sun direction & Saturn's shadow on the ring patches
    se = np.radians(B_SUN_DEG)
    sun_dir = np.array([np.cos(se), 0.0, np.sin(se)])
    k = A_EQ / B_POL
    ox, oy, oz = px, py, pz * k
    dx, dy, dz = sun_dir[0], sun_dir[1], sun_dir[2] * k
    qa = dx * dx + dy * dy + dz * dz
    qb = 2.0 * (ox * dx + oy * dy + oz * dz)
    qc = ox * ox + oy * oy + oz * oz - A_EQ * A_EQ
    disc = qb * qb - 4.0 * qa * qc
    t_hit = np.where(disc >= 0, (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * qa), np.inf)
    in_sun = ~((disc >= 0) & (t_hit > 0.0))

    # Saturn 1-bar ellipsoid grid: 90 lat x 180 lon_rel_sun
    nlat, nlon = 90, 180
    lats = np.radians(np.linspace(-89.0, 89.0, nlat))
    lons = np.radians(np.linspace(-180.0, 180.0, nlon, endpoint=False) + 1.0)
    LAT, LON = np.meshgrid(lats, lons, indexing="ij")

    r_ell = 1.0 / np.sqrt((np.cos(LAT) / A_EQ) ** 2 + (np.sin(LAT) / B_POL) ** 2)
    sx = r_ell * np.cos(LAT) * np.cos(LON)
    sy = r_ell * np.cos(LAT) * np.sin(LON)
    sz = r_ell * np.sin(LAT)
    p_sat = np.stack([sx, sy, sz], axis=-1).reshape(-1, 3)

    n_sat = np.stack([
        p_sat[:, 0] / (A_EQ * A_EQ),
        p_sat[:, 1] / (A_EQ * A_EQ),
        p_sat[:, 2] / (B_POL * B_POL),
    ], axis=-1)
    n_sat /= np.linalg.norm(n_sat, axis=-1, keepdims=True)

    mu0 = abs(sun_dir[2])
    # Evaluate ring-patch -> Saturn irradiance in chunks to stay memory-light
    irr = np.zeros((len(p_sat), 3), dtype=np.float64)
    # Keep only sunlit ring patches with non-zero tau
    keep = in_sun & (tau_r > 1e-4)
    pr_k = p_ring[keep]
    dA_k = dA[keep]
    tau_k = tau_r[keep]
    alb_k = alb_r[keep]
    rgb_k = rgb_r[keep]

    chunk = 400
    for i0 in range(0, len(p_sat), chunk):
        ps = p_sat[i0:i0 + chunk]
        ns = n_sat[i0:i0 + chunk]
        # (C, K, 3)
        vec = pr_k[None, :, :] - ps[:, None, :]
        dist2 = np.sum(vec * vec, axis=-1)
        dist = np.sqrt(dist2)
        u = vec / np.maximum(dist[:, :, None], 1.0)

        cos_sat = np.sum(u * ns[:, None, :], axis=-1)
        mu = np.clip(np.abs(u[:, :, 2]), 1e-3, 1.0)
        vis = (cos_sat > 0.0) & (np.abs(ps[:, 2:3]) > 10.0)

        # Same side of z=0 as Sun (south, z < 0) -> reflection; north (z > 0) -> transmission
        same_side = (ps[:, 2:3] * sun_dir[2]) > 0
        scat_ref = alb_k[None, :] * (mu0 / (mu + mu0)) * (
            1.0 - np.exp(-tau_k[None, :] * (1.0 / mu + 1.0 / mu0))
        )
        diff = mu - mu0
        with np.errstate(divide="ignore", invalid="ignore"):
            tr_term = np.where(
                np.abs(diff) > 1e-4,
                (mu0 / diff) * (np.exp(-tau_k[None, :] / mu) - np.exp(-tau_k[None, :] / mu0)),
                (tau_k[None, :] / mu) * np.exp(-tau_k[None, :] / mu),
            )
        scat_tr = alb_k[None, :] * np.maximum(tr_term, 0.0) * (1.0 + 0.15 * alb_k[None, :])
        scat = np.where(same_side, scat_ref, scat_tr)

        d_omega = np.maximum(cos_sat, 0.0) * mu * dA_k[None, :] / (np.pi * np.maximum(dist2, 1.0))
        w = np.where(vis, 1.55 * scat * d_omega, 0.0)
        irr[i0:i0 + chunk] = w @ rgb_k

    irr_img = irr.reshape(nlat, nlon, 3)
    rgba = np.concatenate([irr_img, np.ones((nlat, nlon, 1))], axis=-1).astype(np.float32)
    out = DATA / "ring_shine_gi.npz"
    np.savez(out, irradiance=rgba)
    print(f"Wrote {out} in {time.time() - t0:.2f}s")
    print(f"  South (lit-face bounce) peak: {irr_img[:45].max():.4f}")
    print(f"  North (unlit transmission bounce) peak: {irr_img[45:].max():.4f}")


if __name__ == "__main__":
    main()
