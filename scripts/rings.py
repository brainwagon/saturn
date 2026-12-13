"""Physically grounded Saturn ring model: PDS radial structure, gaps, ringlets,
plateaus, regional composition/colour, directional scattering, spokes, and
planetshine.

Sources: docs/research/saturn-physical-parameters.md (PDS Rings Node radii,
NSSDC albedos, Cassini optical depths & photometry).
"""

import numpy as np


def _smooth_box(r, r0, r1, edge_km=12.0):
    """Smoothstep top-hat in [0, 1] over [r0, r1] with edge width edge_km."""
    u0 = np.clip((r - (r0 - 0.5 * edge_km)) / max(edge_km, 1e-6), 0.0, 1.0)
    u1 = np.clip(((r1 + 0.5 * edge_km) - r) / max(edge_km, 1e-6), 0.0, 1.0)
    s0 = u0 * u0 * (3.0 - 2.0 * u0)
    s1 = u1 * u1 * (3.0 - 2.0 * u1)
    return s0 * s1


def _hash1(ix, seed=17):
    """Deterministic uint32 hash -> [-1, 1] float."""
    n = ix.astype(np.uint32) * np.uint32(374761393) + np.uint32((seed * 668265263) & 0xFFFFFFFF)
    n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
    n = n ^ (n >> np.uint32(16))
    return 2.0 * ((n & np.uint32(0x00FFFFFF)).astype(np.float64) / 16777216.0) - 1.0


def _value_noise_1d(x, seed=17):
    """Smooth quintic 1D value noise in [-1, 1]."""
    ix = np.floor(x).astype(np.int64)
    fx = x - ix
    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    c0 = _hash1(ix, seed)
    c1 = _hash1(ix + 1, seed)
    return c0 + u * (c1 - c0)


# Precompute 5 km-spaced 1D radial LUT for fast, non-repeating Cassini ringlet
# micro-structure across 65,000 - 145,000 km.
_R_LUT = np.linspace(65_000.0, 145_000.0, 16001)


def _build_ring_lut():
    r = _R_LUT
    # Multi-scale 1D fBm (1800 km, 650 km, 240 km, 95 km, 38 km)
    warp = _value_noise_1d(r / 1800.0, seed=11) * 260.0
    rw = r + warp
    n_coarse = _value_noise_1d(rw / 650.0, seed=23)
    n_med = _value_noise_1d(rw / 240.0, seed=37)
    n_fine = _value_noise_1d(r / 95.0, seed=53)
    n_micro = _value_noise_1d(r / 38.0, seed=71)

    # Steep-sided "wood-grain" ledges characteristic of B-ring Cassini occultations
    wood = np.tanh(2.2 * (0.55 * n_coarse + 0.45 * n_med))
    rad_mix = 0.50 * wood + 0.28 * n_fine + 0.22 * n_micro
    return rad_mix, wood, n_fine, n_micro


_LUT_RAD, _LUT_WOOD, _LUT_FINE, _LUT_MICRO = _build_ring_lut()


def _band_noise_1d(r):
    """Fast LUT interpolation of Cassini-style radial micro-structure."""
    return (
        np.interp(r, _R_LUT, _LUT_RAD),
        np.interp(r, _R_LUT, _LUT_WOOD),
        np.interp(r, _R_LUT, _LUT_FINE),
    )


def ring_properties(r, az_rad=None):
    """Return (tau, albedo, rgb, dust_frac) for ring-plane radii r (km).

    dust_frac in [0, 1] blends between main-ring backscatter and micron-dust
    forward scattering.
    """
    tau = np.zeros_like(r, dtype=float)
    alb = np.zeros_like(r, dtype=float)
    rgb = np.zeros(r.shape + (3,), dtype=float)
    dust = np.zeros_like(r, dtype=float)

    n_rad, n_wood, n_fine = _band_noise_1d(r)

    # 1. D ring (66,900 - 74,491): faint micron dust + ringlets at 67,580 & 71,710
    m = (r >= 66_900) & (r < 74_491)
    tau[m] = 6e-4
    alb[m] = 0.25
    rgb[m] = [0.72, 0.74, 0.80]
    dust[m] = 1.0
    for r0 in (67_580.0, 71_710.0):
        rm = np.abs(r - r0) < 90.0
        tau[rm] = 2.5e-3

    # 2. C ring (74,491 - 91,975): translucent, cool slate-grey, ~10 sharp plateaus
    m = (r >= 74_491) & (r < 91_975)
    rm_c = r[m]
    c_plateaus = [
        (75_150, 75_650, 0.09),
        (76_200, 77_400, 0.12),
        (78_150, 78_750, 0.11),
        (79_200, 80_550, 0.15),
        (81_350, 82_700, 0.16),
        (83_400, 84_100, 0.11),
        (84_600, 86_400, 0.17),
        (87_950, 88_550, 0.13),
        (88_900, 90_050, 0.17),
        (90_400, 91_550, 0.18),
    ]
    plat = np.zeros_like(rm_c)
    for p0, p1, amp in c_plateaus:
        plat += amp * _smooth_box(rm_c, p0, p1, 22.0)

    tau[m] = np.clip(0.065 + 0.030 * n_fine[m] + plat, 0.04, 0.36)
    plat_frac = np.clip(plat / 0.12, 0.0, 1.0)
    alb[m] = 0.19 + 0.06 * plat_frac + 0.015 * n_fine[m]
    # Dirty non-ice contaminant in troughs (cool charcoal) vs cleaner plateaus
    rgb[m] = np.stack([
        0.54 + 0.06 * plat_frac + 0.02 * n_fine[m],
        0.55 + 0.05 * plat_frac + 0.02 * n_fine[m],
        0.57 + 0.03 * plat_frac + 0.015 * n_fine[m],
    ], axis=-1)

    # C-ring named gaps & embedded dense ringlets (smooth ~15 km transitions)
    # Colombo Gap (77,748 - 77,926) + Titan/Colombo ringlet (77,867 - 77,890, tau ~4)
    g_col = _smooth_box(r, 77_748, 77_926, 15.0)
    tau *= (1.0 - g_col)
    r_col = _smooth_box(r, 77_867, 77_890, 8.0)
    tau = tau * (1.0 - r_col) + 3.5 * r_col
    alb = alb * (1.0 - r_col) + 0.35 * r_col
    rgb = rgb * (1.0 - r_col[..., None]) + np.array([0.70, 0.68, 0.65]) * r_col[..., None]

    # Maxwell Gap (87,343 - 87,610) + Maxwell ringlet (87,480 - 87,539, tau ~2)
    g_max = _smooth_box(r, 87_343, 87_610, 15.0)
    tau *= (1.0 - g_max)
    r_max = _smooth_box(r, 87_480, 87_539, 10.0)
    tau = tau * (1.0 - r_max) + 2.0 * r_max
    alb = alb * (1.0 - r_max) + 0.35 * r_max
    rgb = rgb * (1.0 - r_max[..., None]) + np.array([0.72, 0.70, 0.66]) * r_max[..., None]

    # Bond Gap (88,686 - 88,723) & Dawes Gap (90,200 - 90,221)
    for g0, g1 in [(88_686, 88_723), (90_200, 90_221)]:
        tau *= (1.0 - _smooth_box(r, g0, g1, 10.0))

    # 3. B ring (91,975 - 117,570): brightest, B1/B2/B3/B4 sub-zones + wood-grain ledges
    m = (r >= 91_975) & (r < 117_570)
    rm_vals = r[m]
    b1 = _smooth_box(rm_vals, 91_975, 99_000, 120.0)
    b2 = _smooth_box(rm_vals, 99_000, 104_000, 120.0)
    b3 = _smooth_box(rm_vals, 104_000, 110_000, 120.0)
    b4 = _smooth_box(rm_vals, 110_000, 117_570, 120.0)
    tau_b = (
        1.25 * b1
        + 2.35 * b2
        + 3.80 * b3
        + 1.95 * b4
        + 0.75 * n_rad[m]
        + 0.35 * n_wood[m]
    )
    tau[m] = np.clip(tau_b, 0.45, 5.0)
    alb[m] = 0.50 + 0.08 * b3 + 0.045 * n_rad[m]
    # Rich radial colour temperature: cleaner ivory on dense ringlets, warm ochre in troughs
    dense_w = np.clip(0.5 + 0.45 * n_wood[m] + 0.25 * b3, 0.0, 1.0)
    ivory = np.array([0.98, 0.93, 0.81])
    ochre = np.array([0.89, 0.80, 0.65])
    rgb[m] = ochre + dense_w[:, None] * (ivory - ochre)

    # Seasonal B-ring spokes (100,000 - 115,000 km) near equinox (B_sun = -8.7°)
    if az_rad is not None:
        spoke_r = np.exp(-((r - 107_500.0) / 5_500.0) ** 2)
        # Several sheared radial-ish wedges
        spoke_az = np.maximum(0.0, np.cos(7.0 * az_rad + 0.00018 * (r - 107_500.0))) ** 8
        spoke_w = spoke_r * spoke_az
        dust = np.where(m, np.clip(0.28 * spoke_w, 0.0, 0.35), dust)
        # Spokes slightly darken main-ring albedo at low phase
        alb[m] *= (1.0 - 0.14 * spoke_w[m])

    # 4. Cassini Division (117,570 - 122,050): dark grey ringlets + named gaps
    m = (r >= 117_570) & (r < 122_050)
    tau[m] = np.clip(0.09 + 0.06 * n_rad[m], 0.02, 0.20)
    alb[m] = 0.28
    rgb[m] = [0.64, 0.63, 0.62]

    # Huygens Gap (117,570 - 117,930) + Huygens ringlet (117,806 - 117,824)
    tau *= (1.0 - _smooth_box(r, 117_570, 117_930, 15.0))
    r_huy = _smooth_box(r, 117_806, 117_824, 8.0)
    tau = tau * (1.0 - r_huy) + 1.5 * r_huy
    alb = alb * (1.0 - r_huy) + 0.42 * r_huy
    rgb = rgb * (1.0 - r_huy[..., None]) + np.array([0.80, 0.77, 0.72]) * r_huy[..., None]

    # Laplace Gap (119,845 - 120,086) & Bessel/Barnard/Herschel/Kuiper gaps
    for g0, g1 in [
        (118_188, 118_290),  # Herschel
        (118_600, 118_650),  # Russell
        (118_950, 119_000),  # Jeffreys
        (119_400, 119_440),  # Kuiper
        (119_845, 120_086),  # Laplace (widest)
        (120_220, 120_316),  # Bessel / Barnard
    ]:
        tau *= (1.0 - _smooth_box(r, g0, g1, 12.0))

    # 5. A ring (122,050 - 136,770): moderate tau, pale tan + fine density waves
    m = (r >= 122_050) & (r < 136_770)
    # Density-wave-like modulation increasing toward outer A ring
    wave_env = np.clip((r[m] - 124_000) / 12_000, 0.0, 1.0)
    tau[m] = np.clip(0.58 + 0.16 * n_rad[m] + 0.10 * wave_env * np.sin(0.019 * r[m]), 0.35, 0.95)
    alb[m] = 0.47 + 0.03 * n_rad[m]
    rgb[m] = np.stack([
        0.91 + 0.02 * n_rad[m],
        0.84 + 0.02 * n_rad[m],
        0.72 + 0.02 * n_rad[m],
    ], axis=-1)

    # Encke Gap (133,423 - 133,745) + faint dusty ringlets inside
    tau *= (1.0 - _smooth_box(r, 133_423, 133_745, 15.0))
    r_enc = _smooth_box(r, 133_560, 133_608, 10.0)
    tau = tau * (1.0 - r_enc) + 0.04 * r_enc
    alb = alb * (1.0 - r_enc) + 0.50 * r_enc
    rgb = rgb * (1.0 - r_enc[..., None]) + np.array([0.88, 0.88, 0.90]) * r_enc[..., None]
    dust = dust * (1.0 - r_enc) + 0.9 * r_enc

    # Keeler Gap (136,487 - 136,522)
    tau *= (1.0 - _smooth_box(r, 136_487, 136_522, 10.0))

    # 6. F ring (139,826 - 140,612): narrow bright core at 140,224 + dusty envelope
    m = (r >= 139_826) & (r < 140_612)
    core_f = np.exp(-((r[m] - 140_224.0) / 45.0) ** 2)
    tau[m] = 0.015 + 0.14 * core_f
    alb[m] = 0.58
    rgb[m] = [0.92, 0.90, 0.88]
    dust[m] = 0.85

    # 7. G ring (166,000 - 173,200) & E ring (180,000 - 480,000): ultra-faint dust
    m = (r >= 166_000) & (r < 173_200)
    tau[m], alb[m], rgb[m], dust[m] = 1e-6, 0.5, [0.80, 0.85, 0.95], 1.0

    m = (r >= 180_000) & (r < 480_000)
    peak_e = np.exp(-((r[m] - 238_037.0) / 55_000.0) ** 2)
    tau[m] = 5e-6 * peak_e
    alb[m], rgb[m], dust[m] = 0.6, [0.80, 0.86, 0.98], 1.0

    return tau, alb, rgb, dust


def shade_rings(p_r, d_r, sun_dir, cam_z, in_sun_soft, a_eq):
    """Physically shaded ring radiance and opacity (ring_rad, alpha).

    Includes:
    - Chandrasekhar single-scattering + multiple-scattering fill
    - Unlit-side diffuse transmission
    - Backscattering + opposition surge (main icy rings) vs Henyey-Greenstein
      forward scattering (micron dust: F/G/E/D rings, spokes, Encke ringlets)
    - Warm planetshine from Saturn's sunlit hemisphere
    """
    r_rp = np.hypot(p_r[:, 0], p_r[:, 1])
    az_rp = np.arctan2(p_r[:, 1], p_r[:, 0])
    tau_r, alb_r, rgb_r, dust_r = ring_properties(r_rp, az_rp)

    mu0 = abs(sun_dir[2])
    mu = np.clip(np.abs(d_r[:, 2]), 1e-3, 1.0)
    same_side = (cam_z * sun_dir[2]) > 0

    if same_side:
        # Single scattering
        scat_1 = alb_r * (mu0 / (mu + mu0)) * (
            1.0 - np.exp(-tau_r * (1.0 / mu + 1.0 / mu0))
        )
        # Approximate 2nd+ order multiple scattering (lifts dense B-ring core)
        scat_m = 0.22 * (alb_r ** 2) * (mu0 / (mu + mu0)) * (
            1.0 - np.exp(-1.5 * tau_r)
        )
        scat = scat_1 + scat_m
    else:
        diff = mu - mu0
        with np.errstate(divide="ignore", invalid="ignore"):
            trans_term = np.where(
                np.abs(diff) > 1e-4,
                (mu0 / diff) * (np.exp(-tau_r / mu) - np.exp(-tau_r / mu0)),
                (tau_r / mu) * np.exp(-tau_r / mu),
            )
        scat = alb_r * np.maximum(trans_term, 0.0) * (1.0 + 0.15 * alb_r)

    # Phase function:
    # cos_scatter = dot(d_r, sun_dir): +1 = forward scatter (alpha=180°), -1 = backscatter (alpha=0°)
    cos_sc = np.clip(np.sum(d_r * sun_dir, axis=-1), -1.0, 1.0)
    # Main icy particles: backscattering + gentle opposition surge near alpha -> 0°
    opp_surge = 0.28 * np.exp(-np.maximum(1.0 + cos_sc, 0.0) / 0.03)
    phase_ice = 0.65 + 0.42 * (0.5 * (1.0 - cos_sc)) + opp_surge

    # Micron dust: Henyey-Greenstein forward scattering (g = 0.72)
    g = 0.72
    phase_dust = 0.22 * (1.0 - g * g) / ((1.0 + g * g - 2.0 * g * cos_sc) ** 1.5)
    phase_dust = np.clip(phase_dust, 0.1, 3.2)

    # Azimuthal self-gravity wake asymmetry (Colombo-Camichel quadrupole, ~22° pitch)
    # Produces subtle azimuthal shading in the dense B and A rings.
    az_view = np.arctan2(d_r[:, 1], d_r[:, 0])
    phi_rel = az_view - az_rp - np.radians(22.0)
    in_b = (r_rp >= 91_975) & (r_rp < 117_570)
    in_a = (r_rp >= 122_050) & (r_rp < 136_770)
    wake_amp = np.where(in_b, 0.06, np.where(in_a, 0.09, 0.0))
    wake_factor = 1.0 + wake_amp * np.cos(2.0 * phi_rel)

    phase_factor = ((1.0 - dust_r) * phase_ice + dust_r * phase_dust) * wake_factor

    # Warm planetshine from Saturn's sunlit hemisphere (+x), illuminating inner
    # D/C rings and shadowed edges with inverse-square cloud-top falloff
    u_to_pl = -p_r / np.linalg.norm(p_r, axis=-1, keepdims=True)
    sun_facing = np.clip(np.sum(-u_to_pl * sun_dir, axis=-1), 0.0, 1.0)
    r_norm = np.linalg.norm(p_r, axis=-1)
    planetshine = (
        0.042 * (0.15 + 0.85 * sun_facing) * ((a_eq / r_norm) ** 2)
        * (1.0 - np.exp(-1.4 * tau_r))
    )
    pl_shine_rgb = np.array([1.0, 0.84, 0.58])

    ring_rad = (
        rgb_r * (1.55 * scat * phase_factor * in_sun_soft)[:, None]
        + (rgb_r * pl_shine_rgb) * planetshine[:, None]
    )
    alpha = 1.0 - np.exp(-tau_r / mu)
    return ring_rad, alpha
