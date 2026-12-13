"""Diagrams of Saturn and its rings as seen from a camera 1 km above the ring
plane at the synchronous ("Saturn-stationary") orbit radius.

Everything is ray-cast exactly: each pixel's ray is intersected with the
oblate planet (1-bar ellipsoid) and with the ring plane z = 0, and the pixel is
classified by whichever it hits first. Ring edges are drawn as contours of the
ring-plane intercept radius.

Sources: docs/research/saturn-physical-parameters.md (PDS Rings Node radii,
NSSDC/JPL planet radii).

Frame: Saturn centre at origin, ring plane z = 0, north = +z.
Camera at (R_CAM, 0, H_CAM). Local camera directions:
  azimuth 0   = toward Saturn (inward, -x)
  azimuth +90 = prograde (direction of orbital motion, +y)
  azimuth 180 = away from Saturn
  elevation   = angle above the local ring plane
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch, Circle, Wedge, Ellipse

OUT = Path(__file__).resolve().parent.parent / "diagrams"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- parameters
A_EQ = 60_268.0  # km, equatorial radius (1 bar)
B_POL = 54_364.0  # km, polar radius (1 bar)
R_CAM = 111_600.0  # km, synchronous orbit radius (P = 10h33m38s)
H_CAM = 1.0  # km above the ring plane

# (name, inner km, outer km, colour). Ordered; later entries override earlier
# ones where they overlap (gaps are listed after their parent ring).
REGIONS = [
    ("Clear gap (no ring)", A_EQ, 66_900, "#101830"),
    ("D ring", 66_900, 74_491, "#4b3f72"),
    ("C ring", 74_491, 91_975, "#8c8c9c"),
    ("Colombo Gap", 77_748, 77_926, "#101830"),
    ("Maxwell Gap", 87_343, 87_610, "#101830"),
    ("B ring", 91_975, 117_570, "#f2e3c2"),
    ("Cassini Division", 117_570, 122_050, "#3e5a7a"),
    ("Huygens Gap", 117_570, 117_930, "#101830"),
    ("A ring", 122_050, 136_770, "#c9a96e"),
    ("Encke Gap", 133_423, 133_745, "#101830"),
    ("Keeler Gap", 136_487, 136_522, "#101830"),
    ("Roche Division", 136_770, 139_826, "#1d2c4a"),
    ("F ring", 139_826, 140_612, "#ff7f2a"),
    ("Janus/Epimetheus ring", 149_000, 154_000, "#2f6f6f"),
    ("G ring", 166_000, 173_200, "#4f9fd0"),
    ("E ring", 180_000, 480_000, "#7a5fa8"),
]
SKY = ("Empty space / sky", "#000000")
PLANET = ("Saturn", "#e0b45c")

NAMES = [SKY[0], PLANET[0], "(empty ring plane)"] + [r[0] for r in REGIONS]
COLORS = [SKY[1], PLANET[1], "#06060c"] + [r[3] for r in REGIONS]
CMAP = ListedColormap(COLORS)
NORM = BoundaryNorm(np.arange(len(COLORS) + 1) - 0.5, len(COLORS))
I_SKY, I_PLANET, I_EMPTY = 0, 1, 2

# Edges drawn as boundary lines.
EDGES = sorted({e for r in REGIONS for e in r[1:3]} | {A_EQ})


# ---------------------------------------------------------------- ray casting
def directions_from_azel(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    inward = np.array([-1.0, 0.0, 0.0])
    prograde = np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    ce = np.cos(el)
    d = (
        (ce * np.cos(az))[..., None] * inward
        + (ce * np.sin(az))[..., None] * prograde
        + np.sin(el)[..., None] * up
    )
    return d


def cast(d):
    """Return (class index, ring-plane radius or nan) for unit directions d."""
    o = np.array([R_CAM, 0.0, H_CAM])
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]

    # Planet: scale z so the ellipsoid becomes a sphere of radius A_EQ.
    k = A_EQ / B_POL
    ox, oy, oz = o[0], o[1], o[2] * k
    ex, ey, ez = dx, dy, dz * k
    qa = ex**2 + ey**2 + ez**2
    qb = 2 * (ox * ex + oy * ey + oz * ez)
    qc = ox**2 + oy**2 + oz**2 - A_EQ**2
    disc = qb**2 - 4 * qa * qc
    with np.errstate(invalid="ignore"):
        t_pl = (-qb - np.sqrt(disc)) / (2 * qa)
    t_pl = np.where((disc >= 0) & (t_pl > 0), t_pl, np.inf)

    # Ring plane.
    with np.errstate(divide="ignore", invalid="ignore"):
        t_rp = np.where(dz < 0, -H_CAM / dz, np.inf)

    cls = np.full(d.shape[:-1], I_SKY, dtype=int)
    hit_planet = t_pl < t_rp
    hit_plane = np.isfinite(t_rp) & ~hit_planet
    cls[hit_planet] = I_PLANET

    px = ox + t_rp * dx
    py = oy + t_rp * dy
    with np.errstate(invalid="ignore"):
        R = np.where(hit_plane, np.hypot(px, py), np.nan)
    cls[hit_plane] = I_EMPTY
    for i, (_, r0, r1, _) in enumerate(REGIONS):
        cls[hit_plane & (R >= r0) & (R < r1)] = 3 + i
    return cls, R


def draw_edges(ax, X, Y, R, lw=0.5):
    with np.errstate(invalid="ignore"):
        ax.contour(X, Y, R, levels=EDGES, colors="k", linewidths=lw)


def label_column(ax, x, yvals, cls_col, side="right", skip=(), gap=0.035, tx=None):
    """Label each contiguous region along the image column at data-x = x.

    Labels sit at axes-x `tx` (default: just outside the axes on `side`),
    as close to their region's height as possible without overlapping.
    Call after the axis scale and limits are final.
    """
    runs = []
    start = 0
    for i in range(1, len(cls_col) + 1):
        if i == len(cls_col) or cls_col[i] != cls_col[start]:
            c = cls_col[start]
            if NAMES[c] not in skip:
                runs.append((c, 0.5 * (yvals[start] + yvals[i - 1])))
            start = i
    runs.sort(key=lambda r: -r[1])  # top first
    if not runs:
        return
    to_axes = ax.transData + ax.transAxes.inverted()
    want = [to_axes.transform((x, y))[1] for _, y in runs]
    f = list(want)
    for k in range(1, len(f)):  # push down
        f[k] = min(f[k], f[k - 1] - gap)
    f[-1] = max(f[-1], 0.02)
    for k in range(len(f) - 2, -1, -1):  # push up if we fell off the bottom
        f[k] = max(f[k], f[k + 1] + gap)
    if tx is None:
        tx = 1.01 if side == "right" else -0.01
    ha = "left" if side == "right" else "right"
    for (c, y), ty in zip(runs, f):
        ax.annotate(NAMES[c], xy=(x, y), xycoords="data",
                    xytext=(tx, ty), textcoords="axes fraction",
                    ha=ha, va="center", fontsize=7.5, annotation_clip=False,
                    bbox=dict(fc="w", ec="none", alpha=0.75, pad=0.3),
                    arrowprops=dict(arrowstyle="-", color="red", lw=0.6,
                                    shrinkA=0, shrinkB=0))
        ax.plot([x], [y], ".", color="red", ms=3)


def legend(ax_or_fig, present, **kw):
    handles = [
        Patch(facecolor=COLORS[i], edgecolor="0.5", label=NAMES[i])
        for i in range(len(NAMES))
        if i in present
    ]
    return ax_or_fig.legend(handles=handles, **kw)


# ---------------------------------------------------------------- figure 1
def fig_overhead():
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, lim, title in [
        (axes[0], 190_000, "Main rings (to scale), seen from above the north pole"),
        (axes[1], 500_000, "Out to the E ring (to scale)"),
    ]:
        ax.set_facecolor("black")
        for name, r0, r1, c in REGIONS:
            ax.add_patch(Wedge((0, 0), r1, 0, 360, width=r1 - r0, color=c, lw=0))
        ax.add_patch(Circle((0, 0), A_EQ, color=PLANET[1]))
        # Region hidden behind the planet (camera's view shadow)
        th = np.arcsin(A_EQ / R_CAM)
        far = 600_000
        for s in (+1, -1):
            ang = np.pi - s * th
            ax.plot(
                [R_CAM, R_CAM + far * np.cos(ang)],
                [0, far * np.sin(ang)],
                color="w", ls="--", lw=0.8,
            )
        ax.plot(R_CAM, 0, "o", color="red", ms=7, zorder=5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("km")
        ax.set_ylabel("km")

    ax = axes[0]
    L = 40_000
    for az, lab in [(0, "toward Saturn\n(az 0°)"), (90, "prograde\n(az 90°)"),
                    (180, "away\n(az 180°)"), (270, "retrograde\n(az 270°)")]:
        a = np.radians(az)
        vx, vy = -np.cos(a), np.sin(a)
        ax.annotate("", xy=(R_CAM + L * vx, L * vy), xytext=(R_CAM, 0),
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.6))
        pos = {0: (R_CAM - 1.6 * L, 0.55 * L), 90: (R_CAM, 1.35 * L),
               180: (R_CAM + 1.25 * L, 0.55 * L), 270: (R_CAM, -1.35 * L)}[az]
        ax.text(*pos, lab, color="red",
                ha="center", va="center", fontsize=9,
                bbox=dict(fc="black", ec="none", alpha=0.6))
    ax.text(R_CAM + 4_000, -6_000, "camera: r = 111,600 km,\n1 km above the rings",
            color="red", ha="left", va="top", fontsize=8,
            bbox=dict(fc="black", ec="none", alpha=0.6))
    ax.text(-150_000, 0, "hidden\nbehind\nSaturn", color="w", ha="center",
            va="center", fontsize=9)
    ax.annotate("orbital motion\n(counter-clockwise)", xy=(0.97, 0.03),
                xycoords="axes fraction", color="w", ha="right", fontsize=8)
    legend(axes[1], set(range(3, len(NAMES))) | {I_PLANET}, loc="upper left",
           fontsize=7, framealpha=0.8)
    fig.suptitle("Fig. 1 — Camera position (red dot) and look directions", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_overhead_map.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fig_allsky():
    az = np.linspace(-180, 180, 1441)
    el = np.linspace(-90, 90, 721)
    AZ, EL = np.meshgrid(az, el)
    cls, R = cast(directions_from_azel(AZ, EL))
    fig, ax = plt.subplots(figsize=(15, 7.5))
    ax.pcolormesh(AZ, EL, cls, cmap=CMAP, norm=NORM, shading="auto")
    ax.axhline(0, color="red", lw=0.6)
    ax.set_xlabel("azimuth (°)   0 = toward Saturn, +90 = prograde, ±180 = away")
    ax.set_ylabel("elevation above ring plane (°)")
    ax.set_xticks(np.arange(-180, 181, 30))
    ax.set_yticks(np.arange(-90, 91, 15))
    ax.grid(color="0.4", lw=0.3)
    ax.text(0, 12, "Saturn\n(northern hemisphere)", ha="center", fontsize=11)
    ax.text(0, -45, "B ring, seen from 1 km above its surface\n(fills the whole lower hemisphere)",
            ha="center", fontsize=11)
    ax.annotate("every other ring, gap and Saturn's southern half are squeezed\n"
                "into the horizon line: all lie within 0.003° below it",
                xy=(120, 0), xytext=(175, 30), ha="right", color="w", fontsize=10,
                arrowprops=dict(arrowstyle="->", color="w"))
    ax.set_title("Fig. 2 — Whole sky, true angles (equirectangular map)")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_allsky_true_scale.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def fig_horizon_strip():
    """Full 360° panorama: linear above the horizon, log-depression below."""
    eps = 10**-4.5

    def fwd(e):
        e = np.asarray(e, float)
        return np.where(e >= 0, e / 10, -np.log10(1 + np.abs(e) / eps))

    def inv(y):
        y = np.asarray(y, float)
        return np.where(y >= 0, 10 * y, -eps * (10 ** np.abs(y) - 1))

    az = np.linspace(-180, 180, 2881)
    el = inv(np.linspace(fwd(-90), fwd(35), 1600))
    AZ, EL = np.meshgrid(az, el)
    cls, R = cast(directions_from_azel(AZ, EL))

    fig, ax = plt.subplots(figsize=(19, 10))
    ax.pcolormesh(AZ, EL, cls, cmap=CMAP, norm=NORM, shading="auto")
    draw_edges(ax, AZ, EL, R, lw=0.4)
    ax.set_yscale("function", functions=(fwd, inv))
    ax.set_ylim(-90, 35)
    ax.axhline(0, color="red", lw=0.8)
    ax.set_xticks(np.arange(-180, 181, 30))
    ax.set_xlabel("azimuth (°)   0 = toward Saturn, +90 = prograde, ±180 = away")
    ax.set_ylabel("elevation (°): linear above horizon, logarithmic below")

    # Secondary axis: distance to where the ray meets the ring plane.
    def lab(v):
        if v >= 0:
            return f"+{v:g}°"
        s = H_CAM / np.tan(np.radians(-v))
        return f"{v:g}°\n(meets rings {s:,.0f} km away)" if s >= 1 else f"{v:g}°"
    ticks = [-90, -10, -1, -0.1, -0.01, -0.001, -1e-4, 0, 10, 20, 30]
    ax.set_yticks(ticks)
    ax.set_yticklabels([lab(t) for t in ticks], fontsize=8)

    # Margin labels: right = looking straight away (az 180),
    # left = looking straight at Saturn (az 0) — only regions below the horizon.
    icol = np.argmin(np.abs(az - 180))
    label_column(ax, 180, el, cls[:, icol], side="right",
                 skip=(SKY[0],), gap=0.024)
    icol = np.argmin(np.abs(az - 0))
    label_column(ax, 0, el, cls[:, icol], side="left", skip=(SKY[0], PLANET[0]),
                 gap=0.024, tx=(-45 + 180) / 360)
    ax.text(-50, 25, "labels in the middle: looking straight at Saturn (az 0°)",
            ha="right", color="w", fontsize=9)
    ax.text(178, 25, "labels on the right: looking straight away (az 180°)",
            ha="right", color="w", fontsize=9)
    ax.text(0, 12, "Saturn", ha="center", fontsize=12)
    ax.text(-100, 8, "black sky", ha="center", color="w", fontsize=11)
    ax.text(-100, -20, "local B ring (camera is over it)", ha="center", fontsize=11)
    ax.set_title("Fig. 3 — 360° panorama with the horizon stretched logarithmically.\n"
                 "Each ring appears below the horizon at depression ≈ 1 km / distance;"
                 " black lines are ring edges.")
    fig.subplots_adjust(left=0.13, right=0.89, top=0.92, bottom=0.07)
    fig.savefig(OUT / "fig3_panorama_log_horizon.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def pinhole(yaw_deg, pitch_deg, x, y):
    """Directions for image-plane coords (x right, y up), tangent-plane units."""
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    inward = np.array([-1.0, 0, 0])
    prograde = np.array([0, 1.0, 0])
    up = np.array([0, 0, 1.0])
    h = np.cos(yaw) * inward + np.sin(yaw) * prograde
    f = np.cos(pitch) * h + np.sin(pitch) * up
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = f + x[..., None] * r + y[..., None] * u
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


VIEWS = [
    ("A. Toward Saturn, level", 0, 0),
    ("B. Toward Saturn, tilted up 20°", 0, 20),
    ("C. Prograde (along the orbit), level", 90, 0),
    ("D. Diagonal, 45° between Saturn and prograde", 45, 0),
    ("E. Away from Saturn, level", 180, 0),
    ("F. Toward Saturn, tilted down 20°", 0, -20),
]


def fig_cameras(hfov=100.0):
    t = np.tan(np.radians(hfov / 2))
    nx, ny = 900, 600
    x = np.linspace(-t, t, nx)
    y = np.linspace(-t * ny / nx, t * ny / nx, ny)
    X, Y = np.meshgrid(x, y)
    fig, axes = plt.subplots(3, 2, figsize=(16, 17))
    present = set()
    for ax, (title, yaw, pitch) in zip(axes.flat, VIEWS):
        cls, R = cast(pinhole(yaw, pitch, X, Y))
        present |= set(np.unique(cls))
        ax.pcolormesh(X, Y, cls, cmap=CMAP, norm=NORM, shading="auto")
        draw_edges(ax, X, Y, R)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}  (yaw {yaw}°, pitch {pitch:+d}°)", fontsize=11)
        y_h = np.tan(np.radians(-pitch)) if abs(pitch) < 45 else None
        if y_h is not None and abs(y_h) < y.max():
            ax.annotate("horizon: every other ring is in this line\n(all within 0.01° of it, < 0.1 pixel)",
                        xy=(0.6 * t, y_h), xytext=(0.25 * t, y_h + 0.25 * y.max()),
                        color="w", fontsize=8,
                        arrowprops=dict(arrowstyle="->", color="red"))
    legend(fig, present, loc="lower center", ncol=6, fontsize=9)
    fig.suptitle(f"Fig. 4 — True perspective camera views, {hfov:.0f}° horizontal field of view.\n"
                 "All rings except the local B ring collapse onto the horizon line.",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(OUT / "fig4_camera_views_true.png", dpi=110)
    plt.close(fig)


def fig_camera_zooms(hfov=100.0):
    """Same views but only a thin horizon strip, stretched vertically."""
    t = np.tan(np.radians(hfov / 2))
    nx, ny = 1400, 700
    x = np.linspace(-t, t, nx)
    y_lo, y_hi = np.tan(np.radians(-0.012)), np.tan(np.radians(0.002))
    y = np.linspace(y_lo, y_hi, ny)
    X, Y = np.meshgrid(x, y)
    level_views = [v for v in VIEWS if v[2] == 0]
    label_x = {0: 0.0, 90: 45.0, 45: -25.0, 180: 0.0}
    fig, axes = plt.subplots(len(level_views), 1, figsize=(17, 4.4 * len(level_views)))
    present = set()
    for ax, (title, yaw, pitch) in zip(axes, level_views):
        cls, R = cast(pinhole(yaw, pitch, X, Y))
        present |= set(np.unique(cls))
        ax.set_xlim(-hfov / 2, hfov / 2)
        ax.set_ylim(-0.012, 0.002)
        ax.pcolormesh(np.degrees(np.arctan(X)), np.degrees(np.arctan(Y)), cls,
                      cmap=CMAP, norm=NORM, shading="auto")
        draw_edges(ax, np.degrees(np.arctan(X)), np.degrees(np.arctan(Y)), R)
        ax.axhline(0, color="red", lw=0.6, ls=":")
        xd = np.degrees(np.arctan(x))
        ic = np.argmin(np.abs(xd - label_x[yaw]))
        label_column(ax, xd[ic], np.degrees(np.arctan(y)), cls[:, ic], side="right",
                     gap=0.06, skip=(SKY[0],))
        ax.set_ylabel("elev. (°)")
        ax.set_title(f"{title}: horizon strip −0.012° … +0.002°  "
                     "(vertically stretched roughly ×1500)", fontsize=11)
    axes[-1].set_xlabel("angle from view centre (°), horizontal")
    legend(fig, present, loc="lower center", ncol=7, fontsize=9)
    fig.suptitle("Fig. 5 — Horizon zoom of the level views in Fig. 4", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 0.86, 0.97))
    fig.savefig(OUT / "fig5_camera_views_horizon_zoom.png", dpi=110)
    plt.close(fig)


def fig_28mm_45deg(h_cam=1.0, out_name="fig6_28mm_45deg.png", fig_num=6,
                   label_col_x=None):
    """True 28 mm lens on 35 mm full-frame (36x24 mm, 3:2), yaw=45°, pitch=0°."""
    global H_CAM
    old_h = H_CAM
    H_CAM = h_cam
    try:
        tx = 18.0 / 28.0  # tan(HFOV/2) -> HFOV = 65.47°
        ty = 12.0 / 28.0  # tan(VFOV/2) -> VFOV = 46.40°
        nx, ny = 1500, 1000
        x = np.linspace(-tx, tx, nx)
        y = np.linspace(-ty, ty, ny)
        X, Y = np.meshgrid(x, y)
        cls, R = cast(pinhole(45.0, 0.0, X, Y))

        xd = np.degrees(np.arctan(x))
        yd = np.degrees(np.arctan(y))
        fig, ax = plt.subplots(figsize=(14, 8.5))
        ax.pcolormesh(xd, yd, cls, cmap=CMAP, norm=NORM, shading="auto")
        draw_edges(ax, xd, yd, R, lw=0.6)
        ax.axhline(0, color="red", lw=0.6, ls=":")
        ax.set_xlim(xd[0], xd[-1])
        ax.set_ylim(yd[0], yd[-1])
        ax.set_aspect("equal")
        ax.set_xlabel("horizontal angle from centre (°)")
        ax.set_ylabel("vertical angle from centre (°)")
        ax.set_title(
            f"Fig. {fig_num} — 28 mm lens on 35 mm camera (65.5° × 46.4°), "
            f"yaw 45°, pitch 0°, r = 111,600 km, h = {h_cam:,.0f} km"
        )
        if h_cam <= 10:
            ax.annotate("horizon: all other rings & gaps\nlie within 0.01° below this line",
                        xy=(12, 0), xytext=(8, 10), color="w", fontsize=9,
                        arrowprops=dict(arrowstyle="->", color="red"))
            ax.text(-20, 14, "Saturn", color="k", fontsize=11, ha="center", weight="bold")
            ax.text(0, -12, f"B ring ({h_cam:g} km below camera)", color="k",
                    fontsize=11, ha="center")
            legend(ax, set(np.unique(cls)), loc="upper right", fontsize=9, framealpha=0.85)
        else:
            ax.text(-22, 12, "Saturn", color="k", fontsize=11, ha="center", weight="bold")
            if label_col_x is not None:
                for col_x, side in label_col_x:
                    ic = np.argmin(np.abs(xd - col_x))
                    label_column(ax, xd[ic], yd, cls[:, ic], side=side,
                                 skip=(SKY[0],), gap=0.042)
            legend(ax, set(np.unique(cls)), loc="upper right", fontsize=7.5,
                   ncol=2, framealpha=0.85)
        fig.subplots_adjust(left=0.14, right=0.84, top=0.93, bottom=0.08)
        fig.savefig(OUT / out_name, dpi=130)
        plt.close(fig)
    finally:
        H_CAM = old_h


# ---------------------------------------------------------------- numbers
def report():
    print(f"Camera: r = {R_CAM:,.0f} km, h = {H_CAM} km")
    print(f"Saturn equatorial half-width: {np.degrees(np.arcsin(A_EQ / R_CAM)):.2f}°")
    el = np.linspace(0, 40, 40001)
    cls, _ = cast(directions_from_azel(np.zeros_like(el), el))
    print(f"Saturn top (az 0): {el[cls == I_PLANET].max():.2f}° elevation")
    print("Depression angle of edges straight in/out (az 0 / 180):")
    for e in EDGES:
        s = abs(e - R_CAM)
        print(f"  R={e:>9,.0f} km  dist {s:>9,.0f} km  depression {np.degrees(np.arctan(H_CAM / s)) * 1e3:8.4f} mdeg")


if __name__ == "__main__":
    report()
    fig_overhead()
    fig_allsky()
    fig_horizon_strip()
    fig_cameras()
    fig_camera_zooms()
    fig_28mm_45deg()
    fig_28mm_45deg(h_cam=1000.0, out_name="fig7_28mm_45deg_1000km.png",
                   fig_num=7, label_col_x=[(-18.0, "left"), (28.0, "right")])
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
