"""Procedural Saturn atmosphere model: zonal jets, bands, seamless 3D fBm,
domain-warped cloud turbulence, and upper-haze limb scattering.

Designed for close-up rendering and animation:
- Infinite resolution (no bitmap pixelation at 50 mm / 1080p)
- Seamless on the sphere (3D value-gradient noise on unit sphere)
- Differential zonal shear u(lat) for time animation
"""

import numpy as np


# ------------------------------------------------------------ 3D smooth noise
def _hash3(ix, iy, iz):
    """Deterministic uint32 hash -> [0, 1) float."""
    n = (
        ix.astype(np.uint32) * np.uint32(374761393)
        + iy.astype(np.uint32) * np.uint32(668265263)
        + iz.astype(np.uint32) * np.uint32(2147483647)
    )
    n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
    n = n ^ (n >> np.uint32(16))
    return (n & np.uint32(0x00FFFFFF)).astype(np.float32) / 16777216.0


def value_noise_3d(x, y, z):
    """Smooth trilinear value noise in [-1, 1] for 1D arrays x, y, z."""
    ix = np.floor(x).astype(np.int32)
    iy = np.floor(y).astype(np.int32)
    iz = np.floor(z).astype(np.int32)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    # Quintic fade
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    uz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0)

    c000 = _hash3(ix, iy, iz)
    c100 = _hash3(ix + 1, iy, iz)
    c010 = _hash3(ix, iy + 1, iz)
    c110 = _hash3(ix + 1, iy + 1, iz)
    c001 = _hash3(ix, iy, iz + 1)
    c101 = _hash3(ix + 1, iy, iz + 1)
    c011 = _hash3(ix, iy + 1, iz + 1)
    c111 = _hash3(ix + 1, iy + 1, iz + 1)

    x00 = c000 + ux * (c100 - c000)
    x10 = c010 + ux * (c110 - c010)
    x01 = c001 + ux * (c101 - c001)
    x11 = c011 + ux * (c111 - c011)
    y0 = x00 + uy * (x10 - x00)
    y1 = x01 + uy * (x11 - x01)
    return 2.0 * (y0 + uz * (y1 - y0)) - 1.0


def fbm_3d(x, y, z, octaves=4, lacunarity=2.1, gain=0.5):
    """Multi-octave 3D fractional Brownian motion."""
    total = np.zeros_like(x, dtype=np.float32)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    for _ in range(octaves):
        total += amp * value_noise_3d(x * freq, y * freq, z * freq)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


# ------------------------------------------------------------ Saturn profile
def zonal_jet_speed(lat_deg):
    """Approximate Saturn zonal wind speed u(lat) in m/s (prograde positive)."""
    # Broad ~400 m/s equatorial jet within ±30°, plus alternating mid-latitude jets
    eq_jet = 400.0 * np.exp(-(lat_deg / 18.0) ** 2)
    mid_jets = 110.0 * np.cos(np.radians((np.abs(lat_deg) - 35.0) * 6.5)) * np.clip(
        (np.abs(lat_deg) - 22.0) / 15.0, 0.0, 1.0
    ) * np.clip((78.0 - np.abs(lat_deg)) / 12.0, 0.0, 1.0)
    return eq_jet + mid_jets


def saturn_atmosphere_color(p_world, t_sec=0.0):
    """Evaluate procedural Saturn cloud albedo RGB at 3D points p_world (km).

    Returns (N, 3) float array in [0, 1].
    """
    r_xy = np.hypot(p_world[:, 0], p_world[:, 1])
    lat_rad = np.arctan2(p_world[:, 2], r_xy)
    lat_deg = np.degrees(lat_rad)
    lon_rad = np.arctan2(p_world[:, 1], p_world[:, 0])

    # Differential rotation shear: u(lat) shifts longitude over time + static shear
    u_ms = zonal_jet_speed(lat_deg)
    # 111,600 km isn't the radius here; 60,268 km is equatorial radius
    omega_shear = (u_ms / 1000.0) / np.maximum(r_xy, 5_000.0)  # rad/s
    lon_sheared = lon_rad + omega_shear * (t_sec + 18_000.0)  # +5h static shear

    # Seamless 3D unit-sphere coords for turbulence
    clat = np.cos(lat_rad)
    slat = np.sin(lat_rad)
    sx = clat * np.cos(lon_sheared)
    sy = clat * np.sin(lon_sheared)
    sz = slat

    # Anisotropic fluid-sheared turbulence (~8:1 zonal-to-meridional stretch):
    # coarse domain warp drives Kelvin-Helmholtz scalloped waves along jet edges
    warp = fbm_3d(sx * 3.2, sy * 3.2, sz * 22.0, octaves=3)
    kh_wave = np.exp(-((np.abs(lat_deg) - 15.0) / 5.5) ** 2) * np.sin(
        18.0 * lon_sheared + 2.5 * warp
    )
    lat_w = lat_deg + 1.6 * warp + 0.9 * kh_wave

    # Strongly zonally-stretched cloud ribbons & fine sheared streaks
    clouds = fbm_3d(sx * 3.8 + 1.4 * warp, sy * 3.8 - 1.4 * warp, sz * 58.0, octaves=4)
    filaments = fbm_3d(sx * 7.5 + 1.1 * clouds, sy * 7.5 - 1.1 * clouds, sz * 155.0, octaves=3)
    micro = fbm_3d(sx * 16.0, sy * 16.0, sz * 290.0, octaves=2)
    # 2-3 localized bright ammonia-cloud convective ovals with sheared prograde tails
    storm_field = fbm_3d(sx * 5.0, sy * 5.0, sz * 24.0, octaves=3)
    eddies = np.exp(-((storm_field - 0.62) / 0.11) ** 2) * np.clip(
        (np.abs(lat_deg) - 8.0) / 14.0, 0.0, 1.0
    )

    # North polar hexagon modulation (~76° N, m=6)
    hex_mask = np.exp(-((lat_deg - 76.0) / 3.5) ** 2)
    lat_w = lat_w + 1.1 * hex_mask * np.cos(6.0 * lon_rad)

    # Cassini-inspired multi-belt latitude profile:
    # creamy Equatorial Zone + golden equatorial ribbon, distinct NEB/SEB,
    # paler Tropical Zones, and alternating fine Temperate jet ribbons.
    lw = np.radians(lat_w)
    bands = (
        0.095 * np.cos(7.5 * lw)
        + 0.058 * np.sin(16.0 * lw + 0.4)
        + 0.044 * np.cos(34.0 * lw)
        + 0.030 * np.sin(72.0 * lw + 0.8)
        + 0.018 * np.cos(135.0 * lw)
    )
    eq_zone = 0.095 * np.exp(-(lat_w / 11.5) ** 2)
    eq_ribbon = -0.045 * np.exp(-(lat_w / 2.2) ** 2)
    neb_seb = -0.115 * (
        np.exp(-((lat_w - 17.5) / 4.2) ** 2) + np.exp(-((lat_w + 17.5) / 4.2) ** 2)
    )
    trop_zone = 0.050 * (
        np.exp(-((lat_w - 26.5) / 4.0) ** 2) + np.exp(-((lat_w + 26.5) / 4.0) ** 2)
    )
    polar_dark = -0.22 * np.clip((np.abs(lat_w) - 58.0) / 32.0, 0.0, 1.0)

    lum = (
        0.70 + bands + eq_zone + eq_ribbon + neb_seb + trop_zone + polar_dark
        + 0.068 * clouds + 0.048 * filaments + 0.022 * micro + 0.065 * eddies
    )

    # Warmth varies between bright creamy zones and deeper ochre/tan belts
    warm = 0.5 + 0.5 * np.tanh(3.0 * (bands + eq_zone + neb_seb + trop_zone))
    r = np.clip(lum * (0.99 - 0.03 * warm), 0.0, 1.0)
    g = np.clip(lum * (0.80 + 0.06 * warm), 0.0, 1.0)
    b = np.clip(lum * (0.48 + 0.10 * warm), 0.0, 1.0)

    # 2026-12-13 seasonal tint: north hemisphere entering winter -> cooler/bluer polar haze
    winter_n = np.clip((lat_w - 42.0) / 48.0, 0.0, 1.0) * 0.14
    r = np.clip(r - winter_n * 0.55, 0.0, 1.0)
    g = np.clip(g - winter_n * 0.10, 0.0, 1.0)
    b = np.clip(b + winter_n * 0.95, 0.0, 1.0)

    return np.stack([r, g, b], axis=-1)


def shade_planet_atmosphere(p_pl, n_pl, view_dir, sun_dir, ring_trans, t_sec=0.0):
    """Shade Saturn's atmosphere with Minnaert darkening + upper haze limb scattering."""
    mu0 = np.clip(np.sum(n_pl * sun_dir, axis=-1), 0.0, 1.0)
    mu_v = np.clip(-np.sum(n_pl * view_dir, axis=-1), 1e-4, 1.0)

    pl_rgb = saturn_atmosphere_color(p_pl, t_sec=t_sec)

    # Deep cloud deck: Minnaert limb darkening (k = 0.80, clamped at grazing
    # angles so the limb doesn't blow out before ACES tone mapping)
    k_min = 0.80
    mu_clamp = np.maximum(mu_v, 0.22)
    lit_deck = np.where(mu0 > 0, (mu0 ** k_min) * (mu_clamp ** (k_min - 1.0)), 0.0)

    # Upper-tropospheric haze layer: tight to the grazing limb so it doesn't
    # wash out cloud contrast across the disk.
    sun_soft = np.clip((np.sum(n_pl * sun_dir, axis=-1) + 0.06) / 1.06, 0.0, 1.0)
    limb_factor = (1.0 - mu_v) ** 4.0
    haze = 0.14 * limb_factor * (sun_soft ** 0.7) * (0.3 + 0.7 * ring_trans)
    haze_rgb = np.array([0.82, 0.85, 0.92])  # slightly cooler upper haze

    # Diffuse ring-shine onto Saturn's northern hemisphere (strongest inside the
    # ring shadow where sunlit B/A rings cast warm bounce light onto the cloud tops)
    lat_deg = np.degrees(np.arctan2(p_pl[:, 2], np.hypot(p_pl[:, 0], p_pl[:, 1])))
    sun_hemi = np.clip((np.sum(n_pl * sun_dir, axis=-1) + 0.25) / 1.25, 0.0, 1.0)
    ring_shine = (
        0.045 * np.exp(-((lat_deg - 15.0) / 28.0) ** 2)
        * (0.25 + 0.75 * sun_hemi) * (0.45 + 0.55 * mu_v)
    )
    shine_rgb = np.array([0.95, 0.88, 0.72])

    return (
        pl_rgb * (0.95 * lit_deck * ring_trans)[:, None]
        + (pl_rgb * shine_rgb) * ring_shine[:, None]
        + haze_rgb * haze[:, None]
    )


def march_limb_atmosphere(cam_pos, dirs_h, t_enter, t_exit, sun_dir,
                          a_eq, b_pol, ring_tau_fn, planet_shadow_fn, steps=24):
    """Ray-march Saturn's exponential atmospheric shell (scale height H = 65 km).

    Integrates front-to-back along [t_enter, t_exit] with Beer-Lambert transmittance,
    blending belt-matched cloud-top haze into pale blue Rayleigh scattering with altitude.
    """
    n_rays = len(dirs_h)
    k = a_eq / b_pol
    ds_km = (t_exit - t_enter) / steps

    rad_acc = np.zeros((n_rays, 3), dtype=float)
    trans = np.ones(n_rays, dtype=float)

    # Match cloud-top colour at the tangent point once per ray for seamless h_km=0 continuity
    t_mid = 0.5 * (t_enter + t_exit)
    p_tan = cam_pos + t_mid[:, None] * dirs_h
    cloud_haze_rgb = saturn_atmosphere_color(p_tan)
    rayleigh_rgb = np.array([0.52, 0.68, 0.96])
    shine_rgb = np.array([0.95, 0.88, 0.72])
    sigma_ext = 7.0e-4  # km^-1 -> tau_total ~ 3.5 at h_km = 0

    for i in range(steps):
        t_i = t_enter + (i + 0.5) * ds_km
        p_i = cam_pos + t_i[:, None] * dirs_h
        h_i = np.sqrt(p_i[:, 0] ** 2 + p_i[:, 1] ** 2 + (p_i[:, 2] * k) ** 2) - a_eq

        dtau = sigma_ext * np.exp(-np.maximum(h_i, 0.0) / 65.0) * ds_km
        d_alpha = 1.0 - np.exp(-dtau)

        n_i = np.stack([
            p_i[:, 0] / (a_eq * a_eq),
            p_i[:, 1] / (a_eq * a_eq),
            p_i[:, 2] / (b_pol * b_pol),
        ], axis=-1)
        n_i /= np.linalg.norm(n_i, axis=-1, keepdims=True)

        dot_s = np.sum(n_i * sun_dir, axis=-1)
        mu0 = np.clip(dot_s, 0.0, 1.0)
        sun_soft = np.clip((dot_s + 0.08) / 1.08, 0.0, 1.0)

        vis_i = planet_shadow_fn(p_i, sun_dir) * ring_tau_fn(p_i, sun_dir)

        ray_frac = np.clip(h_i / 150.0, 0.0, 1.0) ** 0.85
        shell_rgb = (
            cloud_haze_rgb * (1.0 - ray_frac[:, None])
            + rayleigh_rgb[None, :] * ray_frac[:, None]
        )

        lat_deg = np.degrees(np.arctan2(p_i[:, 2], np.hypot(p_i[:, 0], p_i[:, 1])))
        sun_hemi = np.clip((dot_s + 0.25) / 1.25, 0.0, 1.0)
        ring_shine = 0.045 * np.exp(-((lat_deg - 15.0) / 28.0) ** 2) * (0.25 + 0.75 * sun_hemi)

        lit_i = (
            0.95 * (mu0 ** 0.80) * (0.22 ** (-0.20)) * vis_i
            + 0.14 * (sun_soft ** 0.7) * (0.3 + 0.7 * vis_i)
        )
        scatter_i = (
            shell_rgb * lit_i[:, None]
            + (cloud_haze_rgb * shine_rgb) * ring_shine[:, None]
        )

        rad_acc += (trans * d_alpha)[:, None] * scatter_i
        trans *= np.exp(-dtau)

    return rad_acc, 1.0 - trans
