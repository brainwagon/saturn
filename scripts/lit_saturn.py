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

import argparse
from pathlib import Path
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from atmosphere import march_limb_atmosphere, shade_planet_atmosphere
from rings import ring_properties, shade_rings

OUT = Path(__file__).resolve().parent.parent / "diagrams"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ constants
A_EQ = 60_268.0
B_POL = 54_364.0
B_SUN_DEG = -8.7  # ~1.61 yr after 2025-05-06 equinox, sin(B) = -sin(26.73)*sin(19.6°)


def shadow_penumbra(orig, d):
    """Return solar transmission [0..1] past Saturn's ellipsoid with ~100 km penumbra."""
    k = A_EQ / B_POL
    ox, oy, oz = orig[..., 0], orig[..., 1], orig[..., 2] * k
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2] * k
    qa = dx * dx + dy * dy + dz * dz
    qb = 2.0 * (ox * dx + oy * dy + oz * dz)
    qc = ox * ox + oy * oy + oz * oz - A_EQ * A_EQ
    # Forward toward planet when qb < 0; closest approach squared in scaled sphere
    t_closest = -qb / (2.0 * qa)
    b2 = (ox * ox + oy * oy + oz * oz) - (qb * qb) / (4.0 * qa)
    b_perp = np.sqrt(np.maximum(b2, 0.0))
    # Sun angular radius at Saturn ~4.89e-4 rad -> penumbra half-width w
    w = np.maximum(t_closest, 1.0) * 4.89e-4
    u = np.clip((b_perp - (A_EQ - w)) / (2.0 * w), 0.0, 1.0)
    smooth = u * u * (3.0 - 2.0 * u)
    return np.where(t_closest > 0.0, smooth, 1.0)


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


def _gaussian_blur_2d(img, sigma):
    """Pure-NumPy separable 2D Gaussian blur for (H, W, C) arrays."""
    rad = max(int(np.ceil(3.0 * sigma)), 1)
    k = np.arange(-rad, rad + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (k / sigma) ** 2)
    ker /= ker.sum()
    pad_y = np.pad(img, ((rad, rad), (0, 0), (0, 0)), mode="edge")
    # Fast vectorized 1D convolution along y then x
    h, w, c = img.shape
    vy = np.zeros_like(img)
    for idx, w_k in enumerate(ker):
        vy += w_k * pad_y[idx:idx + h, :, :]
    pad_x = np.pad(vy, ((0, 0), (rad, rad), (0, 0)), mode="edge")
    out = np.zeros_like(img)
    for idx, w_k in enumerate(ker):
        out += w_k * pad_x[:, idx:idx + w, :]
    return out


def apply_camera_optics(hdr, exposure=1.04):
    """Add 2-scale linear-HDR optical bloom/veiling glare, subtle sensor noise,
    and ACES Filmic tone mapping.
    """
    bright = np.maximum(hdr - 0.55, 0.0)
    bloom_tight = _gaussian_blur_2d(bright, sigma=5.0)
    bloom_wide = _gaussian_blur_2d(bright, sigma=32.0)
    hdr_opt = hdr + 0.10 * bloom_tight + 0.035 * bloom_wide

    # Ultra-subtle deterministic shot/sensor noise to prevent 8-bit gradient banding
    rng = np.random.default_rng(42)
    hdr_opt = hdr_opt + rng.normal(0.0, 0.0025, size=hdr_opt.shape)
    return tonemap_aces(hdr_opt, exposure=exposure)


def tonemap_aces(img, exposure=1.04):
    """ACES Filmic tone mapping (Narkowicz 2015 fit) + sRGB gamma."""
    x = np.clip(img * exposure, 0.0, None)
    mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return np.clip(mapped, 0.0, 1.0) ** (1.0 / 2.2)


def _ring_shadow_trans_single(p_pts, sun_dir):
    """Single-ray ring-shadow transmission [0..1] for multi-step ray marching."""
    t_sh = intersect_ring_plane(p_pts, np.broadcast_to(sun_dir, p_pts.shape))
    ring_trans = np.ones(len(p_pts), dtype=float)
    has_rsh = np.isfinite(t_sh)
    if np.any(has_rsh):
        p_sh = p_pts[has_rsh] + t_sh[has_rsh, None] * sun_dir
        r_sh = np.hypot(p_sh[:, 0], p_sh[:, 1])
        sin_b = max(abs(sun_dir[2]), 1e-4)
        tau_s, _, _, _ = ring_properties(r_sh)
        ring_trans[has_rsh] = np.exp(-tau_s / sin_b)
    return ring_trans


def _composite_rings(img, mask, cam_pos, dirs, t_rp, sun_dir):
    """Composite ring plane hits in `mask` over `img` in-place."""
    if not np.any(mask):
        return
    p_rp = cam_pos + t_rp[mask, None] * dirs[mask]
    r_rp = np.hypot(p_rp[:, 0], p_rp[:, 1])
    tau, _, _, _ = ring_properties(r_rp)
    in_ring = tau > 0
    if np.any(in_ring):
        p_r = p_rp[in_ring]
        d_r = dirs[mask][in_ring]
        in_sun_soft = shadow_penumbra(p_r, np.broadcast_to(sun_dir, p_r.shape))
        ring_rad, alpha = shade_rings(p_r, d_r, sun_dir, cam_pos[2], in_sun_soft, A_EQ)
        bg = img[mask]
        bg[in_ring] = ring_rad + (1.0 - alpha[:, None]) * bg[in_ring]
        img[mask] = bg


def _ring_shadow_trans(p_pts, sun_dir):
    """5-point solar-disk ring-shadow transmission [0..1] for points p_pts."""
    t_sh = intersect_ring_plane(p_pts, np.broadcast_to(sun_dir, p_pts.shape))
    ring_trans = np.ones(len(p_pts), dtype=float)
    has_rsh = np.isfinite(t_sh)
    if np.any(has_rsh):
        p_sh = p_pts[has_rsh] + t_sh[has_rsh, None] * sun_dir
        r_sh = np.hypot(p_sh[:, 0], p_sh[:, 1])
        sin_b = max(abs(sun_dir[2]), 1e-4)
        dr_sun = (t_sh[has_rsh] * 4.89e-4) / sin_b
        offsets = (-0.85, -0.45, 0.0, 0.45, 0.85)
        weights = (0.12, 0.24, 0.28, 0.24, 0.12)
        tr_acc = np.zeros_like(r_sh)
        for off, wt in zip(offsets, weights):
            tau_s, _, _, _ = ring_properties(r_sh + off * dr_sun)
            tr_acc += wt * np.exp(-tau_s / sin_b)
        ring_trans[has_rsh] = tr_acc
    return ring_trans


def shade_rays_linear(cam_pos, dirs, sun_el_deg=B_SUN_DEG):
    """Shade an array of unit ray directions from cam_pos; returns linear HDR RGB."""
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

        # Ring shadow on planet: integrate across the finite solar disk (~3.35 arcmin)
        ring_trans = np.ones(len(p_pl), dtype=float)
        if np.any(mu0 > 0):
            ring_trans[mu0 > 0] = _ring_shadow_trans(p_pl[mu0 > 0], sun_dir)

        img[hit_pl] = shade_planet_atmosphere(
            p_pl, n, dirs[hit_pl], sun_dir, ring_trans, t_sec=0.0
        )

    # 1b. Physical atmospheric limb halo via 6-step ray-march (strict back-to-front order)
    k = A_EQ / B_POL
    ox, oy, oz = cam_pos[0], cam_pos[1], cam_pos[2] * k
    dx_s, dy_s, dz_s = dirs[..., 0], dirs[..., 1], dirs[..., 2] * k
    qa_s = dx_s * dx_s + dy_s * dy_s + dz_s * dz_s
    qb_s = 2.0 * (ox * dx_s + oy * dy_s + oz * dz_s)
    t_closest = -qb_s / (2.0 * qa_s)
    b2 = (ox * ox + oy * oy + oz * oz) - (qb_s * qb_s) / (4.0 * qa_s)
    h_km = np.sqrt(np.maximum(b2, 0.0)) - A_EQ
    hit_halo = (~hit_pl) & (t_closest > 0.0) & (h_km >= 0.0) & (h_km < 420.0)

    # 2. Composite background rings behind the limb halo before marching the halo
    hit_rp_bg = np.isfinite(t_rp) & (~hit_pl) & hit_halo & (t_rp >= t_closest)
    _composite_rings(img, hit_rp_bg, cam_pos, dirs, t_rp, sun_dir)

    # 3. Ray-march atmospheric limb halo and composite over space / background rings
    if np.any(hit_halo):
        r_out = A_EQ + 420.0
        half_chord = np.sqrt(np.maximum(r_out * r_out - b2[hit_halo], 0.0) / qa_s[hit_halo])
        t_enter = np.maximum(t_closest[hit_halo] - half_chord, 1e-3)
        t_exit = t_closest[hit_halo] + half_chord
        halo_rad, alpha_atm = march_limb_atmosphere(
            cam_pos, dirs[hit_halo], t_enter, t_exit, sun_dir,
            A_EQ, B_POL,
            ring_tau_fn=_ring_shadow_trans,
            planet_shadow_fn=lambda pts, sdir: shadow_penumbra(pts, np.broadcast_to(sdir, pts.shape)),
            steps=24,
        )
        img[hit_halo] = halo_rad + (1.0 - alpha_atm[:, None]) * img[hit_halo]

    # 4. Composite foreground rings in front of planet and limb halo
    hit_rp_fg = np.isfinite(t_rp) & (t_rp < t_pl) & (~hit_rp_bg)
    _composite_rings(img, hit_rp_fg, cam_pos, dirs, t_rp, sun_dir)

    return img


def shade_rays(cam_pos, dirs, sun_el_deg=B_SUN_DEG, exposure=1.04):
    """Shade rays and apply optical bloom + ACES Filmic tone mapping."""
    return apply_camera_optics(
        shade_rays_linear(cam_pos, dirs, sun_el_deg=sun_el_deg),
        exposure=exposure,
    )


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
                       theta_deg=90.0, nx=1920, ny=1080, sun_el_deg=B_SUN_DEG,
                       ssaa=2, exposure=1.04):
    """Exact 16:9 (36x20.25 mm) render with linear-HDR supersampling (ssaa x ssaa)."""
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
    dx = (2.0 * tx) / nx
    dy = (2.0 * ty) / ny
    xs_base = -tx + (np.arange(nx) + 0.5) * dx
    ys_base = -ty + (np.arange(ny) + 0.5) * dy

    # Rotated-grid subpixel offsets for smooth antialiasing of curved ringlets
    if ssaa == 2:
        sub_offsets = [(-0.25, -0.125), (0.25, 0.125), (-0.125, 0.25), (0.125, -0.25)]
    elif ssaa == 1:
        sub_offsets = [(0.0, 0.0)]
    else:
        grid = (np.arange(ssaa) + 0.5) / ssaa - 0.5
        sub_offsets = [(ox, oy) for oy in grid for ox in grid]

    hdr = np.zeros((ny, nx, 3), dtype=np.float64)
    for ox, oy in sub_offsets:
        X, Y = np.meshgrid(xs_base + ox * dx, ys_base + oy * dy)
        dirs = fwd + X[..., None] * right + Y[..., None] * up
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        hdr += shade_rays_linear(cam_pos, dirs, sun_el_deg=sun_el_deg)
    hdr /= len(sub_offsets)
    return apply_camera_optics(hdr, exposure=exposure)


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


def render_hero(out_name="fig12_hero_50mm.png", ssaa=2):
    """Render the 1920x1080 50 mm hero shot and save to diagrams/out_name."""
    t0 = time.time()
    hero = render_camera_view(
        cam_pos=np.array([0.0, 111_600.0, -10_000.0]),
        yaw_deg=-33.24, pitch_deg=12.93, roll_deg=-10.0, focal_mm=50.0,
        theta_deg=90.0, nx=1920, ny=1080, ssaa=ssaa,
    )
    out_hero = OUT / out_name
    plt.imsave(out_hero, np.flipud(hero))
    if out_name != "fig12_hero_50mm.png":
        shutil.copy2(out_hero, OUT / "fig12_hero_50mm.png")
    print(f"wrote {out_hero} in {time.time() - t0:.2f}s (ssaa={ssaa})")
    return out_hero


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero-only", action="store_true",
                    help="Render only the 1920x1080 hero shot")
    ap.add_argument("--out", default="fig12_hero_50mm.png",
                    help="Output filename inside diagrams/ for hero shot")
    ap.add_argument("--ssaa", type=int, default=2,
                    help="Supersampling factor (default 2 -> 4 rotated samples/px)")
    args = ap.parse_args()

    if args.hero_only:
        render_hero(args.out, ssaa=args.ssaa)
        return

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
    render_hero(args.out, ssaa=args.ssaa)


if __name__ == "__main__":
    main()
