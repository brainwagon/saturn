"""Economical, physically-grounded ray-cast renderer for Saturn and its rings.

Uses physical parameters from docs/research/saturn-physical-parameters.md:
- Oblate 1-bar ellipsoid (a = 60,268 km, b = 54,364 km)
- PDS ring radii + optical depth profile tau(r) + regional albedo/colour
- Minnaert limb darkening + zonal atmospheric banding on Saturn
- Two-way shadows: planet shadow on rings, and ring-transmitted shadow on planet
- Chandrasekhar single-scattering slab model for rings (lit reflection &
  unlit diffuse transmission) with alpha compositing over the planet/sky
- Subtle planetshine onto the rings

Example epoch: 2026-12-13 (Sun at B_sun ≈ -8.7°, south of the ring plane).
"""

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "diagrams"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ constants
A_EQ = 60_268.0
B_POL = 54_364.0
B_SUN_DEG = -8.7  # ~1.61 yr after 2025-05-06 equinox, sin(B) = -sin(26.73)*sin(19.6°)


def ring_properties(r):
    """Return (tau, albedo, rgb) arrays for ring-plane radii r (km)."""
    tau = np.zeros_like(r, dtype=float)
    alb = np.zeros_like(r, dtype=float)
    rgb = np.zeros(r.shape + (3,), dtype=float)

    # D ring (66,900 - 74,491): very faint dust
    m = (r >= 66_900) & (r < 74_491)
    tau[m] = 5e-4
    alb[m] = 0.20
    rgb[m] = [0.65, 0.65, 0.70]

    # C ring (74,491 - 91,975): translucent, darker, neutral-grey
    m = (r >= 74_491) & (r < 91_975)
    # Subtle plateaus + radial variation
    x = (r[m] - 74_491) / (91_975 - 74_491)
    tau[m] = 0.08 + 0.14 * (0.5 + 0.5 * np.sin(18 * x)) + 0.08 * (x > 0.65)
    alb[m] = 0.20
    rgb[m] = [0.62, 0.60, 0.58]

    # Colombo & Maxwell gaps in C ring
    for g0, g1 in [(77_748, 77_926), (87_343, 87_610)]:
        gm = (r >= g0) & (r < g1)
        tau[gm] = 0.0

    # B ring (91,975 - 117,570): dense, brightest, warm cream-tan
    m = (r >= 91_975) & (r < 117_570)
    x = (r[m] - 91_975) / (117_570 - 91_975)
    # Realistic multi-band structure: B1 inner, dense B3 core (104k-110k), outer B
    core = np.exp(-((r[m] - 107_000) / 4_500) ** 2)
    ripple = 0.25 * np.sin(45 * x) + 0.15 * np.cos(110 * x)
    tau[m] = np.clip(1.4 + 2.4 * core + ripple, 0.6, 4.5)
    alb[m] = 0.52 + 0.06 * core
    # Subtle warm tan variation
    rgb[m] = np.stack([
        0.99 - 0.03 * np.sin(30 * x),
        0.91 - 0.05 * np.sin(30 * x),
        0.74 - 0.06 * np.sin(30 * x),
    ], axis=-1)

    # Cassini Division (117,570 - 122,050): low tau, greyer, Huygens gap inside
    m = (r >= 117_570) & (r < 122_050)
    x = (r[m] - 117_570) / (122_050 - 117_570)
    tau[m] = 0.06 + 0.08 * (0.5 + 0.5 * np.sin(22 * x))
    alb[m] = 0.28
    rgb[m] = [0.68, 0.66, 0.64]
    gm = (r >= 117_570) & (r < 117_930)  # Huygens Gap
    tau[gm] = 0.0

    # A ring (122,050 - 136,770): moderate tau, pale tan
    m = (r >= 122_050) & (r < 136_770)
    x = (r[m] - 122_050) / (136_770 - 122_050)
    tau[m] = 0.55 + 0.18 * np.sin(28 * x) + 0.12 * np.cos(70 * x)
    alb[m] = 0.48
    rgb[m] = [0.92, 0.84, 0.70]

    # Encke & Keeler gaps in A ring
    for g0, g1 in [(133_423, 133_745), (136_487, 136_522)]:
        gm = (r >= g0) & (r < g1)
        tau[gm] = 0.0

    # F ring (139,826 - 140,612): narrow bright core
    m = (r >= 139_826) & (r < 140_612)
    tau[m] = 0.12
    alb[m] = 0.55
    rgb[m] = [0.92, 0.88, 0.82]

    return tau, alb, rgb


def planet_albedo_color(lat_deg):
    """Zonal butterscotch/pale-yellow banding + seasonal winter-north blue tint."""
    # Low-contrast bands typical of Saturn's overlying haze
    lat = np.radians(lat_deg)
    band = (
        0.055 * np.cos(7.0 * lat)
        + 0.030 * np.sin(15.0 * lat)
        + 0.015 * np.cos(29.0 * lat)
    )
    # Equatorial zone is slightly brighter/creamier; polar region darker
    eq_bright = 0.08 * np.exp(-(lat_deg / 18.0) ** 2)
    polar_dark = 0.16 * np.clip((np.abs(lat_deg) - 62.0) / 28.0, 0.0, 1.0)

    base = 0.78 + band + eq_bright - polar_dark
    # Butterscotch / pale gold base colour
    r = np.clip(base * 0.99, 0, 1)
    g = np.clip(base * 0.84, 0, 1)
    b = np.clip(base * 0.55, 0, 1)

    # Dec 2026: north hemisphere has been in winter/spring-just-starting -> subtle cool tint near north pole
    winter = np.clip((lat_deg - 45.0) / 45.0, 0.0, 1.0) * 0.12
    r = np.clip(r - winter * 0.5, 0, 1)
    b = np.clip(b + winter * 0.9, 0, 1)
    return np.stack([r, g, b], axis=-1)


def intersect_ellipsoid(orig, d):
    """Ray-ellipsoid intersection; returns distance t (inf if miss)."""
    k = A_EQ / B_POL
    ox, oy, oz = orig[..., 0], orig[..., 1], orig[..., 2] * k
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2] * k
    qa = dx * dx + dy * dy + dz * dz
    qb = 2.0 * (ox * dx + oy * dy + oz * dz)
    qc = ox * ox + oy * oy + oz * oz - A_EQ * A_EQ
    disc = qb * qb - 4.0 * qa * qc
    with np.errstate(invalid="ignore"):
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = (-qb - sq) / (2.0 * qa)
        t2 = (-qb + sq) / (2.0 * qa)
    t = np.where((disc >= 0) & (t1 > 1e-3), t1,
                 np.where((disc >= 0) & (t2 > 1e-3), t2, np.inf))
    return t


def intersect_ring_plane(orig, d):
    """Ray-plane z=0 intersection; returns distance t (inf if miss/behind)."""
    oz = orig[..., 2]
    dz = d[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(dz) > 1e-9, -oz / dz, np.inf)
    return np.where(t > 1e-3, t, np.inf)


def shade_rays(cam_pos, dirs, sun_el_deg=B_SUN_DEG):
    """Shade an array of unit ray directions from cam_pos."""
    ny, nx, _ = dirs.shape
    se = np.radians(sun_el_deg)
    sun_dir = np.array([np.cos(se), 0.0, np.sin(se)])

    orig = np.broadcast_to(cam_pos, dirs.shape)
    t_pl = intersect_ellipsoid(orig, dirs)
    t_rp = intersect_ring_plane(orig, dirs)

    # Background: deep space
    img = np.zeros((ny, nx, 3), dtype=float)

    # 1. Shade planet wherever ray hits planet
    hit_pl = np.isfinite(t_pl)
    if np.any(hit_pl):
        p_pl = cam_pos + t_pl[hit_pl, None] * dirs[hit_pl]
        # Ellipsoid outward normal: (x/a^2, y/a^2, z/b^2)
        n = np.stack([
            p_pl[:, 0] / (A_EQ * A_EQ),
            p_pl[:, 1] / (A_EQ * A_EQ),
            p_pl[:, 2] / (B_POL * B_POL),
        ], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)

        mu0 = np.clip(np.sum(n * sun_dir, axis=-1), 0.0, 1.0)
        mu_v = np.clip(-np.sum(n * dirs[hit_pl], axis=-1), 1e-4, 1.0)

        # Ring shadow on planet: trace from p_pl toward sun_dir to z=0
        t_sh = intersect_ring_plane(p_pl, np.broadcast_to(sun_dir, p_pl.shape))
        ring_trans = np.ones(len(p_pl), dtype=float)
        has_rsh = np.isfinite(t_sh) & (mu0 > 0)
        if np.any(has_rsh):
            p_sh = p_pl[has_rsh] + t_sh[has_rsh, None] * sun_dir
            r_sh = np.hypot(p_sh[:, 0], p_sh[:, 1])
            tau_sh, _, _ = ring_properties(r_sh)
            ring_trans[has_rsh] = np.exp(-tau_sh / max(abs(sun_dir[2]), 1e-4))

        # Minnaert limb darkening (k = 0.78)
        k_min = 0.78
        lit = np.where(mu0 > 0, (mu0 ** k_min) * (mu_v ** (k_min - 1.0)), 0.0)
        lat_deg = np.degrees(np.arctan2(p_pl[:, 2], np.hypot(p_pl[:, 0], p_pl[:, 1])))
        pl_rgb = planet_albedo_color(lat_deg)

        # Very subtle ring-shine fill on dark side near equator
        ring_fill = 0.012 * np.exp(-(lat_deg / 35.0) ** 2) * (0.4 + 0.6 * mu_v)
        img[hit_pl] = pl_rgb * (1.05 * lit * ring_trans + ring_fill)[:, None]

    # 2. Shade rings and composite over planet/sky wherever ring hit is in front of planet
    hit_rp = np.isfinite(t_rp) & (t_rp < t_pl)
    if np.any(hit_rp):
        p_rp = cam_pos + t_rp[hit_rp, None] * dirs[hit_rp]
        r_rp = np.hypot(p_rp[:, 0], p_rp[:, 1])
        tau, alb, r_rgb = ring_properties(r_rp)
        in_ring = tau > 0

        if np.any(in_ring):
            p_r = p_rp[in_ring]
            d_r = dirs[hit_rp][in_ring]
            tau_r = tau[in_ring]
            alb_r = alb[in_ring]
            rgb_r = r_rgb[in_ring]

            # Planet shadow on rings
            t_psh = intersect_ellipsoid(p_r, np.broadcast_to(sun_dir, p_r.shape))
            in_sun = ~np.isfinite(t_psh)

            mu0 = abs(sun_dir[2])
            mu = np.clip(np.abs(d_r[:, 2]), 1e-3, 1.0)

            # Same side of ring plane as Sun -> lit face; opposite -> unlit face
            same_side = (cam_pos[2] * sun_dir[2]) > 0
            if same_side:
                # Single-scattering reflection
                scat = alb_r * (mu0 / (mu + mu0)) * (
                    1.0 - np.exp(-tau_r * (1.0 / mu + 1.0 / mu0))
                )
            else:
                # Diffuse transmission
                diff = mu - mu0
                with np.errstate(divide="ignore", invalid="ignore"):
                    trans_term = np.where(
                        np.abs(diff) > 1e-4,
                        (mu0 / diff) * (np.exp(-tau_r / mu) - np.exp(-tau_r / mu0)),
                        (tau_r / mu) * np.exp(-tau_r / mu),
                    )
                scat = alb_r * np.maximum(trans_term, 0.0)

            # Subtle phase boost at low phase, gentler at high phase
            cos_phase = np.clip(-np.sum(d_r * sun_dir, axis=-1), -1.0, 1.0)
            phase_factor = 0.72 + 0.35 * (0.5 * (cos_phase + 1.0))

            # Subtle warm planetshine from sunlit hemisphere of Saturn (+x)
            u_to_pl = -p_r / np.linalg.norm(p_r, axis=-1, keepdims=True)
            sun_facing = np.clip(np.sum(-u_to_pl * sun_dir, axis=-1), 0.0, 1.0)
            r_norm = np.linalg.norm(p_r, axis=-1)
            planetshine = 0.025 * sun_facing * (A_EQ / r_norm) ** 2 * (1.0 - np.exp(-tau_r))

            ring_rad = rgb_r * (
                (1.65 * scat * phase_factor * in_sun) + planetshine
            )[:, None]

            alpha = 1.0 - np.exp(-tau_r / mu)
            # Composite ring over background (planet or space)
            bg = img[hit_rp]
            bg_in = bg[in_ring]
            bg[in_ring] = ring_rad + (1.0 - alpha[:, None]) * bg_in
            img[hit_rp] = bg

    # Gentle sRGB-like tone curve so bright B ring doesn't clip while C ring & terminator read clearly
    img = np.clip(img, 0.0, None)
    img = img / (1.0 + 0.25 * img)
    img = np.clip(img, 0.0, 1.0) ** (1.0 / 2.2)
    return img


def render_scene(cam_pos, look_at, hfov_deg=44.0, nx=1200, ny=750,
                 sun_el_deg=B_SUN_DEG, up_world=None):
    """Pinhole perspective render of Saturn and its rings."""
    fwd = look_at - cam_pos
    fwd /= np.linalg.norm(fwd)
    if up_world is None:
        up_world = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_world)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    tx = np.tan(np.radians(hfov_deg / 2.0))
    ty = tx * ny / nx
    xs = np.linspace(-tx, tx, nx)
    ys = np.linspace(-ty, ty, ny)
    X, Y = np.meshgrid(xs, ys)
    dirs = fwd + X[..., None] * right + Y[..., None] * up
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return shade_rays(cam_pos, dirs, sun_el_deg=sun_el_deg)


def render_camera_view(cam_pos, yaw_deg, pitch_deg, roll_deg, focal_mm,
                       theta_deg=90.0, nx=1920, ny=1080, sun_el_deg=B_SUN_DEG):
    """Exact 16:9 (36x20.25 mm) render from yaw/pitch/roll/focal_mm."""
    th = np.radians(theta_deg)
    inward = np.array([-np.cos(th), -np.sin(th), 0.0])
    prograde = np.array([-np.sin(th), np.cos(th), 0.0])
    up_z = np.array([0.0, 0.0, 1.0])

    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    fwd = (
        np.cos(p) * np.cos(y) * inward
        + np.cos(p) * np.sin(y) * prograde
        + np.sin(p) * up_z
    )
    right0 = np.cross(fwd, up_z)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, fwd)
    right = np.cos(r) * right0 + np.sin(r) * up0
    up = -np.sin(r) * right0 + np.cos(r) * up0

    tx, ty = 18.0 / focal_mm, 10.125 / focal_mm
    xs = np.linspace(-tx, tx, nx)
    ys = np.linspace(-ty, ty, ny)
    X, Y = np.meshgrid(xs, ys)
    dirs = fwd + X[..., None] * right + Y[..., None] * up
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return shade_rays(cam_pos, dirs, sun_el_deg=sun_el_deg)


def render_cylindrical_panorama(theta_deg=90.0, h_km=-1_000.0, el_max_deg=50.0,
                                nx=2400, ny=900, sun_el_deg=B_SUN_DEG):
    """360° cylindrical panorama: az in [-180°, +180°], vertical y = tan(el)."""
    r_cam = 111_600.0
    th = np.radians(theta_deg)
    cam_pos = np.array([r_cam * np.cos(th), r_cam * np.sin(th), h_km])
    inward = np.array([-np.cos(th), -np.sin(th), 0.0])
    prograde = np.array([-np.sin(th), np.cos(th), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    az = np.radians(np.linspace(-180.0, 180.0, nx))
    ty_max = np.tan(np.radians(el_max_deg))
    ty = np.linspace(-ty_max, ty_max, ny)
    AZ, TY = np.meshgrid(az, ty)
    dirs = (
        np.cos(AZ)[..., None] * inward
        + np.sin(AZ)[..., None] * prograde
        + TY[..., None] * up
    )
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return shade_rays(cam_pos, dirs, sun_el_deg=sun_el_deg)


def render_spaceship_28mm(theta_deg, h_km, sun_el_deg=B_SUN_DEG, nx=1500, ny=1000):
    """28 mm lens (36x24 mm, 65.47° x 46.40°) at r=111,600 km, aimed 45° from prograde toward Saturn."""
    r_cam = 111_600.0
    th = np.radians(theta_deg)
    cam_pos = np.array([r_cam * np.cos(th), r_cam * np.sin(th), h_km])
    inward = np.array([-np.cos(th), -np.sin(th), 0.0])
    prograde = np.array([-np.sin(th), np.cos(th), 0.0])
    fwd = (inward + prograde) / np.sqrt(2.0)
    look_at = cam_pos + 100_000.0 * fwd
    # Keep north (+z) as up so prograde is never mirror-flipped
    up_world = np.array([0.0, 0.0, 1.0])
    # 28 mm lens on 36x24 mm -> HFOV = 2*atan(18/28) = 65.47°
    hfov_deg = np.degrees(2.0 * np.arctan(18.0 / 28.0))
    return render_scene(cam_pos, look_at, hfov_deg=hfov_deg, nx=nx, ny=ny,
                        sun_el_deg=sun_el_deg, up_world=up_world)


def render_equirectangular_panorama(theta_deg=90.0, h_km=-10_000.0,
                                    nx=4096, ny=2048, sun_el_deg=B_SUN_DEG):
    """Full 360° x 180° equirectangular panorama: az in [-180°, 180°], el in [-90°, 90°]."""
    r_cam = 111_600.0
    th = np.radians(theta_deg)
    cam_pos = np.array([r_cam * np.cos(th), r_cam * np.sin(th), h_km])
    inward = np.array([-np.cos(th), -np.sin(th), 0.0])
    prograde = np.array([-np.sin(th), np.cos(th), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    az = np.radians(np.linspace(-180.0, 180.0, nx, endpoint=False) + 180.0 / nx)
    el = np.radians(np.linspace(-90.0, 90.0, ny, endpoint=False) + 90.0 / ny)
    AZ, EL = np.meshgrid(az, el)
    ce = np.cos(EL)
    dirs = (
        (ce * np.cos(AZ))[..., None] * inward
        + (ce * np.sin(AZ))[..., None] * prograde
        + np.sin(EL)[..., None] * up
    )
    return shade_rays(cam_pos, dirs, sun_el_deg=sun_el_deg)


def main():
    t0 = time.time()
    # Camera on the lit (south) side at ~6.5 R_S, phase ~105° from Sun (+x):
    # Sun is at (+x, z < 0), so Saturn's shadow stretches in -x.
    # Putting camera at (-x, +y, -z) looks across the terminator AND the full shadow on the rings!
    az_cam = np.radians(118.0)
    el_cam = np.radians(-22.0)
    dist = 435_000.0
    cam_lit = np.array([
        dist * np.cos(el_cam) * np.cos(az_cam),
        dist * np.cos(el_cam) * np.sin(az_cam),
        dist * np.sin(el_cam),
    ])
    look_at = np.array([-16_000.0, 0.0, 0.0])  # framed slightly toward the shadow wedge

    img_lit = render_scene(cam_lit, look_at, hfov_deg=46.0, nx=1400, ny=850)

    # Also render from the unlit (north) side at symmetric elevation (+22°) for comparison
    cam_unlit = np.array([cam_lit[0], cam_lit[1], -cam_lit[2]])
    img_unlit = render_scene(cam_unlit, look_at, hfov_deg=46.0, nx=1400, ny=850)

    fig, axes = plt.subplots(2, 1, figsize=(13, 15.5), facecolor="black")
    for ax, im, title in [
        (
            axes[0],
            img_lit,
            "Lit side (south, B_cam = −22°, phase ~115°) — "
            "terminator, planet shadow on rings, & ring shadow on northern hemisphere",
        ),
        (
            axes[1],
            img_unlit,
            "Unlit side (north, B_cam = +22°) — "
            "contrast inversion (dense B ring dark, C ring & Cassini Division glow by transmission)",
        ),
    ]:
        ax.imshow(im, origin="lower")
        ax.set_axis_off()
        ax.set_title(title, color="white", fontsize=11, pad=8)

    fig.suptitle(
        f"Fig. 8 — Lit Saturn & Rings for 2026-12-13 (Sun B☉ = {B_SUN_DEG}° south, "
        f"r_cam = {dist:,.0f} km)",
        color="white",
        fontsize=13,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = OUT / "fig8_lit_saturn_dec2026.png"
    fig.savefig(out_path, dpi=130, facecolor="black")
    plt.close(fig)
    print(f"wrote {out_path} in {time.time() - t0:.2f}s")

    # Spaceship at r = 111,600 km, 28 mm lens, 45° from prograde toward Saturn.
    # Because the 28 mm frame only captures the right side of Saturn (-32.7° to -12.3°),
    # theta = 75° shows the terminator on Saturn, while theta = 105° shows Saturn's
    # shadow cutting across the rings ahead.
    img_ship_term = render_spaceship_28mm(theta_deg=75.0, h_km=-1_000.0)
    img_ship_shad = render_spaceship_28mm(theta_deg=105.0, h_km=+1_000.0)

    fig, axes = plt.subplots(2, 1, figsize=(12, 15.5), facecolor="black")
    for ax, im, title in [
        (
            axes[0],
            img_ship_term,
            "θ = 75°, h = −1,000 km (south / lit side, north up) — "
            "terminator across Saturn's visible limb",
        ),
        (
            axes[1],
            img_ship_shad,
            "θ = 105°, h = +1,000 km (north / unlit side, north up) — "
            "Saturn's shadow cutting across the rings on the right",
        ),
    ]:
        ax.imshow(im, origin="lower")
        ax.set_axis_off()
        ax.set_title(title, color="white", fontsize=10.5, pad=8)

    fig.suptitle(
        f"Fig. 9 — Spaceship view at r = 111,600 km, 28 mm lens (65.5° × 46.4°), "
        f"45° from prograde toward Saturn (2026-12-13, Sun B☉ = {B_SUN_DEG}°)",
        color="white",
        fontsize=12,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_ship = OUT / "fig9_spaceship_28mm_45deg.png"
    fig.savefig(out_ship, dpi=130, facecolor="black")
    plt.close(fig)
    print(f"wrote {out_ship}")

    # Complete 360° cylindrical panorama from r = 111,600 km at theta = 90°
    # (right on the planet's terminator: az=0° faces Saturn, az=+90° is prograde).
    pano = render_cylindrical_panorama(theta_deg=90.0, h_km=-1_000.0, el_max_deg=48.0)
    fig, ax = plt.subplots(figsize=(18, 7.2), facecolor="black")
    ax.imshow(pano, origin="lower", extent=[-180, 180, -48, 48], aspect="auto")
    for az_mark, lab in [
        (-90, "retrograde (−90°)"),
        (0, "toward Saturn (0°)"),
        (45, "45° aim"),
        (90, "prograde (+90°)"),
    ]:
        ax.axvline(az_mark, color="red", lw=0.7, ls=":", alpha=0.8)
        ax.text(az_mark, 44, lab, color="white", fontsize=9, ha="center",
                bbox=dict(fc="black", ec="none", alpha=0.6))
    ax.set_xlabel("azimuth (°)   0° = toward Saturn, +90° = prograde, ±180° = away",
                  color="white")
    ax.set_ylabel("elevation (°), cylindrical tan(el) scale", color="white")
    ax.set_xticks(np.arange(-180, 181, 30))
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("0.4")
    ax.set_title(
        f"Fig. 10 — 360° Cylindrical Panorama at r = 111,600 km, θ = 90°, "
        f"h = −1,000 km (2026-12-13, Sun B☉ = {B_SUN_DEG}°)",
        color="white", fontsize=12, pad=10,
    )
    fig.tight_layout()
    out_pano = OUT / "fig10_cylindrical_panorama.png"
    fig.savefig(out_pano, dpi=130, facecolor="black")
    plt.close(fig)
    print(f"wrote {out_pano}")

    # High-resolution 360° x 180° equirectangular panorama at h = -10,000 km
    t1 = time.time()
    eq_pano = render_equirectangular_panorama(theta_deg=90.0, h_km=-10_000.0,
                                              nx=4096, ny=2048)
    out_eq = OUT / "fig11_panorama_10000km_4096x2048.png"
    plt.imsave(out_eq, np.flipud(eq_pano))
    print(f"wrote {out_eq} in {time.time() - t1:.2f}s")

    # Direct 1920x1080 (16:9) render of the user's chosen 50mm hero view
    hero = render_camera_view(
        cam_pos=np.array([0.0, 111_600.0, -10_000.0]),
        yaw_deg=-33.24, pitch_deg=12.93, roll_deg=-10.0, focal_mm=50.0,
        theta_deg=90.0, nx=1920, ny=1080,
    )
    out_hero = OUT / "fig12_hero_50mm.png"
    plt.imsave(out_hero, np.flipud(hero))
    print(f"wrote {out_hero}")


if __name__ == "__main__":
    main()
