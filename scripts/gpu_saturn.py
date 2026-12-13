"""RTX 4060 GPU renderer & ffmpeg 1080p60 exporter for Saturn and its rings.

Uses headless ModernGL (EGL) + GLSL 330 shaders with:
- Real Cassini RSS ring optical depth LUT (16,384 texels, PDS CORSS_8001)
- Precomputed 2D ring-shine GI irradiance map on Saturn
- Two-layer procedural atmosphere + 3 analytical storms + Mie/Rayleigh limb
- 24-step atmospheric limb ray-march with back-to-front ring compositing
- Real HYG/Hipparcos celestial starfield (15,598 stars, mag <= 7.0)
- 2-scale separable HDR optical bloom + ACES Filmic tone mapping
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import time

import moderngl
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SHADERS = ROOT / "shaders"
DATA = ROOT / "data"
DIAGRAMS = ROOT / "diagrams"
DIAGRAMS.mkdir(exist_ok=True)

B_SUN_DEG = -8.7  # 2026-12-13 Sun elevation south of ring plane
GM_SAT = 37_931_206.0
BOX_XY = 1400.0


def _build_boulder_mesh(subdiv=2):
    """Build a displaced subdivided icosphere mesh (vertices (V,6), indices (T*3,))."""
    phi = (1.0 + np.sqrt(5.0)) * 0.5
    verts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),
        (1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
        (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),
        (4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1),
    ]
    verts_list = list(verts)
    for _ in range(subdiv):
        mid_cache = {}
        new_faces = []

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key in mid_cache:
                return mid_cache[key]
            m = verts_list[a] + verts_list[b]
            m /= np.linalg.norm(m)
            idx = len(verts_list)
            verts_list.append(m)
            mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    v = np.array(verts_list, dtype=np.float64)
    f = np.array(faces, dtype=np.int32)
    # Deterministic faceted/rocky displacement
    disp = (
        0.16 * np.sin(3.7 * v[:, 0] + 1.9 * v[:, 1] - 2.3 * v[:, 2])
        + 0.10 * np.cos(6.1 * v[:, 1] + 5.3 * v[:, 2] + 0.7)
        + 0.06 * np.sin(11.3 * v[:, 0] - 8.7 * v[:, 2] + 2.1)
    )
    v = v * (1.0 + disp[:, None])

    # Recompute smooth vertex normals
    normals = np.zeros_like(v)
    tri_v = v[f]
    fn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    for k in range(3):
        np.add.at(normals, f[:, k], fn)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    v_data = np.hstack([v, normals]).astype(np.float32)
    return v_data, f.astype(np.uint32).ravel()


def _build_boulder_instances(n_inst=64000):
    """Build deterministic instanced ice-block attributes (pos, props)."""
    rng = np.random.default_rng(2026)
    ux = rng.random(n_inst)
    uy = rng.random(n_inst)
    uz = np.clip(rng.normal(0.0, 5.5, size=n_inst), -16.0, 16.0)
    inst_pos = np.column_stack([ux, uy, uz]).astype(np.float32)

    # Power-law size distribution q ~ 2.9 over [0.25, 7.5] m
    u_sz = rng.random(n_inst)
    rad = np.clip(0.25 * (1.0 - u_sz * 0.9995) ** (-1.0 / 1.9), 0.25, 7.5)
    seed = rng.uniform(0.0, 1000.0, size=n_inst)
    tumble = rng.uniform(0.05, 0.35, size=n_inst)
    prob_rank = rng.random(n_inst)
    inst_props = np.column_stack([rad, seed, tumble, prob_rank]).astype(np.float32)
    return inst_pos, inst_props


def _saturn_star_directions():
    """Transform HYG J2000 stars into Saturn's equatorial frame (Dec 2026)."""
    stars = np.load(DATA / "hyg_stars_mag7.npz")
    ra, dec = stars["rarad"], stars["decrad"]
    s_icrs = np.stack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ], axis=-1)

    # Saturn north pole (IAU WGCCRE): RA = 40.589°, Dec = 83.537°
    ra_p, dec_p = np.radians(40.589), np.radians(83.537)
    e_z = np.array([
        np.cos(dec_p) * np.cos(ra_p),
        np.cos(dec_p) * np.sin(ra_p),
        np.sin(dec_p),
    ])
    # Ecliptic north pole (obliquity 23.4393°)
    eps = np.radians(23.4393)
    e_ecl = np.array([0.0, -np.sin(eps), np.cos(eps)])

    # Descending equinox of Sun across Saturn's equator (2025-05-06)
    e_node = np.cross(e_z, e_ecl)
    e_node /= np.linalg.norm(e_node)
    # 1.61 yr past equinox -> ~19.6° along Saturn's prograde orbit around Sun
    e_perp = np.cross(e_ecl, e_node)
    e_perp /= np.linalg.norm(e_perp)
    ang = np.radians(19.6)
    u_sun_2026 = np.cos(ang) * (-e_node) + np.sin(ang) * (-e_perp)
    # Project onto Saturn's equatorial plane -> +x (sun_az = 0)
    e_x = u_sun_2026 - np.dot(u_sun_2026, e_z) * e_z
    e_x /= np.linalg.norm(e_x)
    e_y = np.cross(e_z, e_x)

    dirs_sat = np.stack([s_icrs @ e_x, s_icrs @ e_y, s_icrs @ e_z], axis=-1)
    return dirs_sat.astype(np.float32), stars["mag"].astype(np.float32), stars["ci"].astype(np.float32)


def _camera_basis_orbital(r_km, theta_deg, h_km, yaw_deg, pitch_deg, roll_deg, focal_mm):
    th = np.radians(theta_deg)
    cam_pos = np.array([r_km * np.cos(th), r_km * np.sin(th), h_km], dtype=np.float32)
    inward = np.array([-np.cos(th), -np.sin(th), 0.0], dtype=np.float32)
    prograde = np.array([-np.sin(th), np.cos(th), 0.0], dtype=np.float32)
    up_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    fwd = (
        np.cos(p) * np.cos(y) * inward
        + np.cos(p) * np.sin(y) * prograde
        + np.sin(p) * up_z
    ).astype(np.float32)
    fwd /= np.linalg.norm(fwd)
    right0 = np.cross(fwd, up_z)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, fwd)
    right = (np.cos(r) * right0 + np.sin(r) * up0).astype(np.float32)
    up = (-np.sin(r) * right0 + np.cos(r) * up0).astype(np.float32)
    half_tan = (np.float32(18.0 / focal_mm), np.float32(10.125 / focal_mm))
    return cam_pos, fwd, right, up, inward, prograde, half_tan


def _camera_basis_lookat(cam_pos, look_at, hfov_deg, nx, ny):
    cam_pos = np.asarray(cam_pos, dtype=np.float32)
    look_at = np.asarray(look_at, dtype=np.float32)
    fwd = look_at - cam_pos
    fwd /= np.linalg.norm(fwd)
    up_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, up_z)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tx = float(np.tan(np.radians(hfov_deg * 0.5)))
    ty = tx * ny / nx
    inward = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    prograde = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return cam_pos, fwd, right, up, inward, prograde, (np.float32(tx), np.float32(ty))


class SaturnGPURenderer:
    def __init__(self, width=1920, height=1080):
        self.w = width
        self.h = height
        self.ctx = moderngl.create_standalone_context(backend="egl")
        print(f"GPU: {self.ctx.info['GL_RENDERER']} ({width}x{height})")

        vs_full = (SHADERS / "fullscreen.vert").read_text()
        self.prog_stars = self.ctx.program(
            vertex_shader=(SHADERS / "stars.vert").read_text(),
            fragment_shader=(SHADERS / "stars.frag").read_text(),
        )
        self.prog_ray = self.ctx.program(
            vertex_shader=vs_full,
            fragment_shader=(SHADERS / "saturn_raycast.frag").read_text(),
        )
        self.prog_blur = self.ctx.program(
            vertex_shader=vs_full,
            fragment_shader=(SHADERS / "bloom_blur.frag").read_text(),
        )
        self.prog_post = self.ctx.program(
            vertex_shader=vs_full,
            fragment_shader=(SHADERS / "post_aces.frag").read_text(),
        )
        self.prog_boulders = self.ctx.program(
            vertex_shader=(SHADERS / "ice_boulders.vert").read_text(),
            fragment_shader=(SHADERS / "ice_boulders.frag").read_text(),
        )

        # Upload real Cassini RSS ring LUT (16384 x 1) & 2D GI irradiance map (180 x 90)
        lut = np.load(DATA / "cassini_rss_ring_lut.npz")
        self.r_min, self.r_max = float(lut["r_min"]), float(lut["r_max"])
        props = lut["props"]
        color = lut["color"]
        self.tex_props = self.ctx.texture((len(props), 1), 4, props.tobytes(), dtype="f4")
        self.tex_props.build_mipmaps()
        self.tex_props.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_props.repeat_x = False
        self.tex_props.repeat_y = False

        self.tex_color = self.ctx.texture((len(color), 1), 4, color.tobytes(), dtype="f4")
        self.tex_color.build_mipmaps()
        self.tex_color.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.tex_color.repeat_x = False
        self.tex_color.repeat_y = False

        gi = np.load(DATA / "ring_shine_gi.npz")["irradiance"]
        self.tex_gi = self.ctx.texture((gi.shape[1], gi.shape[0]), 4, gi.tobytes(), dtype="f4")
        self.tex_gi.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex_gi.repeat_x = True
        self.tex_gi.repeat_y = False

        # Upload real HYG starfield VBO
        s_dir, s_mag, s_ci = _saturn_star_directions()
        self.n_stars = len(s_mag)
        star_buf = np.column_stack([s_dir, s_mag, s_ci]).astype(np.float32)
        self.vbo_stars = self.ctx.buffer(star_buf.tobytes())
        self.vao_stars = self.ctx.vertex_array(
            self.prog_stars,
            [(self.vbo_stars, "3f 1f 1f", "in_dir", "in_mag", "in_ci")],
        )
        # Dummy VAOs for fullscreen gl_VertexID triangle (one per shader program)
        self.vao_ray = self.ctx.vertex_array(self.prog_ray, [])
        self.vao_blur = self.ctx.vertex_array(self.prog_blur, [])
        self.vao_post = self.ctx.vertex_array(self.prog_post, [])

        # Framebuffers: star_bg, main hdr, bloom half-res scratch/tight/wide, output sRGB8
        self.tex_stars = self.ctx.texture((width, height), 4, dtype="f4")
        self.fbo_stars = self.ctx.framebuffer(color_attachments=[self.tex_stars])

        self.tex_hdr = self.ctx.texture((width, height), 4, dtype="f4")
        self.depth_hdr = self.ctx.depth_renderbuffer((width, height))
        self.fbo_hdr = self.ctx.framebuffer(
            color_attachments=[self.tex_hdr],
            depth_attachment=self.depth_hdr,
        )

        # Instanced 3D ice-boulder mesh + instance buffer (for |h_km| < 2.5 km)
        b_verts, b_idx = _build_boulder_mesh(subdiv=2)
        inst_pos, inst_props = _build_boulder_instances(64000)
        self.n_boulders = len(inst_pos)
        self.vbo_b_mesh = self.ctx.buffer(b_verts.tobytes())
        self.ibo_b_mesh = self.ctx.buffer(b_idx.tobytes())
        self.vbo_b_inst_pos = self.ctx.buffer(inst_pos.tobytes())
        self.vbo_b_inst_props = self.ctx.buffer(inst_props.tobytes())
        self.vao_boulders = self.ctx.vertex_array(
            self.prog_boulders,
            [
                (self.vbo_b_mesh, "3f 3f", "in_pos", "in_normal"),
                (self.vbo_b_inst_pos, "3f/i", "in_inst_pos"),
                (self.vbo_b_inst_props, "4f/i", "in_inst_props"),
            ],
            index_buffer=self.ibo_b_mesh,
        )

        bw, bh = width // 2, height // 2
        self.bw, self.bh = bw, bh
        self.tex_b_tmp = self.ctx.texture((bw, bh), 4, dtype="f4")
        self.tex_b_tight = self.ctx.texture((bw, bh), 4, dtype="f4")
        self.tex_b_wide = self.ctx.texture((bw, bh), 4, dtype="f4")
        for t in (self.tex_b_tmp, self.tex_b_tight, self.tex_b_wide):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False
        self.fbo_b_tmp = self.ctx.framebuffer(color_attachments=[self.tex_b_tmp])
        self.fbo_b_tight = self.ctx.framebuffer(color_attachments=[self.tex_b_tight])
        self.fbo_b_wide = self.ctx.framebuffer(color_attachments=[self.tex_b_wide])

        self.tex_out = self.ctx.texture((width, height), 4, dtype="f1")
        self.fbo_out = self.ctx.framebuffer(color_attachments=[self.tex_out])

    def render(self, cam_pos, fwd, right, up, inward, prograde, half_tan,
               sun_el_deg=B_SUN_DEG, t_sec=0.0, samples=16, jitter=(0.0, 0.0),
               equirect=0, exposure=1.04, star_exposure=0.008, flip_y=1,
               r_cam_km=None, theta_deg=None, h_km=None):
        se = np.radians(sun_el_deg)
        sun_dir = (float(np.cos(se)), 0.0, float(np.sin(se)))

        if r_cam_km is None:
            r_cam_km = float(np.hypot(cam_pos[0], cam_pos[1]))
            theta_deg = float(np.degrees(np.arctan2(cam_pos[1], cam_pos[0])))
            h_km = float(cam_pos[2])
        near_boulders = 1 if (abs(h_km) < 4.0 and equirect == 0) else 0
        th = np.radians(theta_deg)
        e_rad = (float(np.cos(th)), float(np.sin(th)), 0.0)
        e_pro = (float(-np.sin(th)), float(np.cos(th)), 0.0)
        omega0 = float(np.sqrt(GM_SAT / (max(r_cam_km, 60_268.0) ** 3)))
        wake_phase = (
            float((r_cam_km % 32.0 + 32.0) % 32.0),
            float(((r_cam_km * th) % 32.0 + 32.0) % 32.0),
        )

        # 1. Pre-render HYG stars in linear HDR (additive GL_POINTS)
        self.fbo_stars.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE | moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        ps = self.prog_stars
        ps["u_fwd"].value = tuple(map(float, fwd))
        ps["u_right"].value = tuple(map(float, right))
        ps["u_up"].value = tuple(map(float, up))
        ps["u_half_tan"].value = (float(half_tan[0]), float(half_tan[1]))
        ps["u_inward"].value = tuple(map(float, inward))
        ps["u_prograde"].value = tuple(map(float, prograde))
        ps["u_equirect"].value = equirect
        ps["u_star_exposure"].value = float(star_exposure)
        self.vao_stars.render(moderngl.POINTS, vertices=self.n_stars)
        self.ctx.disable(moderngl.BLEND)

        # 2. Ray-cast Saturn, atmospheric limb, and real Cassini rings into HDR FBO
        self.fbo_hdr.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.fbo_hdr.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self.tex_props.use(0)
        self.tex_color.use(1)
        self.tex_gi.use(2)
        self.tex_stars.use(3)
        pr = self.prog_ray
        pr["u_cam_pos"].value = tuple(map(float, cam_pos))
        pr["u_fwd"].value = tuple(map(float, fwd))
        pr["u_right"].value = tuple(map(float, right))
        pr["u_up"].value = tuple(map(float, up))
        pr["u_half_tan"].value = (float(half_tan[0]), float(half_tan[1]))
        pr["u_inward"].value = tuple(map(float, inward))
        pr["u_prograde"].value = tuple(map(float, prograde))
        pr["u_sun_dir"].value = sun_dir
        pr["u_time"].value = float(t_sec)
        pr["u_samples"].value = int(samples)
        pr["u_jitter"].value = (float(jitter[0]), float(jitter[1]))
        pr["u_equirect"].value = int(equirect)
        pr["u_near_boulders"].value = int(near_boulders)
        pr["u_res"].value = (float(self.w), float(self.h))
        pr["u_r_min"].value = self.r_min
        pr["u_r_max"].value = self.r_max
        pr["u_wake_phase"].value = wake_phase
        pr["u_e_rad"].value = e_rad
        pr["u_e_pro"].value = e_pro
        pr["u_r_cam_km"].value = float(r_cam_km)
        pr["u_omega0"].value = omega0
        pr["u_ring_props"].value = 0
        pr["u_ring_color"].value = 1
        pr["u_ring_shine_gi"].value = 2
        pr["u_star_bg"].value = 3
        self.vao_ray.render(moderngl.TRIANGLES, vertices=3)

        # 2b. Floating-origin GPU-instanced 3D ice boulders when near/in ring plane
        if near_boulders == 1:
            self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            self.ctx.depth_func = "<="
            h_m = float(h_km * 1000.0)

            pbld = self.prog_boulders
            pbld["u_e_rad"].value = e_rad
            pbld["u_e_pro"].value = e_pro
            pbld["u_fwd"].value = tuple(map(float, fwd))
            pbld["u_right"].value = tuple(map(float, right))
            pbld["u_up"].value = tuple(map(float, up))
            pbld["u_half_tan"].value = (float(half_tan[0]), float(half_tan[1]))
            pbld["u_res"].value = (float(self.w), float(self.h))
            pbld["u_jitter"].value = (float(jitter[0]), float(jitter[1]))
            pbld["u_r_cam_km"].value = float(r_cam_km)
            pbld["u_h_m"].value = h_m
            pbld["u_omega0"].value = omega0
            pbld["u_time"].value = float(t_sec)
            pbld["u_r_min"].value = self.r_min
            pbld["u_r_max"].value = self.r_max
            pbld["u_ring_props"].value = 0
            pbld["u_ring_color"].value = 1
            pbld["u_sun_dir"].value = sun_dir
            pbld["u_cam_pos"].value = tuple(map(float, cam_pos))

            # Tier 0: Near-field high-density boulders (|h| < 1.2 km)
            if abs(h_km) < 1.2:
                pbld["u_box_xy"].value = BOX_XY
                pbld["u_offset_xy"].value = (0.0, 0.0)
                pbld["u_phase_x"].value = float(((r_cam_km * 1000.0) % BOX_XY + BOX_XY) % BOX_XY)
                pbld["u_phase_y"].value = float(((r_cam_km * 1000.0 * th) % BOX_XY + BOX_XY) % BOX_XY)
                pbld["u_min_radius"].value = 0.0
                pbld["u_rad_scale"].value = 1.0
                pbld["u_fade_in"].value = (0.0, 0.0)
                pbld["u_fade_out"].value = (480.0, 680.0)
                self.vao_boulders.render(moderngl.TRIANGLES, instances=self.n_boulders)

            # Tier 1: Mid-field frustum-offset larger boulders (|h| < 4.0 km, out to ~4.4 km)
            t_look = (
                float(np.clip(-h_m / fwd[2], 0.0, 2600.0))
                if (h_m * fwd[2] < -0.02 * abs(h_m))
                else 1200.0
            )
            off_rad = float((fwd[0] * e_rad[0] + fwd[1] * e_rad[1]) * t_look)
            off_pro = float((fwd[0] * e_pro[0] + fwd[1] * e_pro[1]) * t_look)
            box_far = 5200.0
            pbld["u_box_xy"].value = box_far
            pbld["u_offset_xy"].value = (off_rad, off_pro)
            pbld["u_phase_x"].value = float(((r_cam_km * 1000.0 + off_rad) % box_far + box_far) % box_far)
            pbld["u_phase_y"].value = float(((r_cam_km * 1000.0 * th + off_pro) % box_far + box_far) % box_far)
            pbld["u_min_radius"].value = 1.2
            pbld["u_rad_scale"].value = 1.35
            pbld["u_fade_in"].value = (440.0, 660.0)
            pbld["u_fade_out"].value = (2600.0, 4400.0)
            self.vao_boulders.render(moderngl.TRIANGLES, instances=self.n_boulders)

            self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        # 3. 2-scale separable HDR optical bloom (half-res for speed)
        self.ctx.viewport = (0, 0, self.bw, self.bh)
        pb = self.prog_blur
        pb["u_texel"].value = (1.0 / self.bw, 1.0 / self.bh)
        for sigma, fbo_final in [(2.5, self.fbo_b_tight), (16.0, self.fbo_b_wide)]:
            self.fbo_b_tmp.use()
            self.tex_hdr.use(0)
            pb["u_src"].value = 0
            pb["u_dir"].value = (1.0, 0.0)
            pb["u_sigma"].value = sigma
            pb["u_threshold"].value = 0.55
            self.vao_blur.render(moderngl.TRIANGLES, vertices=3)

            fbo_final.use()
            self.tex_b_tmp.use(0)
            pb["u_src"].value = 0
            pb["u_dir"].value = (0.0, 1.0)
            pb["u_sigma"].value = sigma
            pb["u_threshold"].value = 0.0
            self.vao_blur.render(moderngl.TRIANGLES, vertices=3)

        # 4. ACES Filmic tone mapping + sensor noise -> sRGB8
        self.fbo_out.use()
        self.ctx.viewport = (0, 0, self.w, self.h)
        self.tex_hdr.use(0)
        self.tex_b_tight.use(1)
        self.tex_b_wide.use(2)
        pp = self.prog_post
        pp["u_hdr"].value = 0
        pp["u_bloom_tight"].value = 1
        pp["u_bloom_wide"].value = 2
        pp["u_exposure"].value = float(exposure)
        pp["u_res"].value = (float(self.w), float(self.h))
        pp["u_flip_y"].value = int(flip_y)
        self.vao_post.render(moderngl.TRIANGLES, vertices=3)
        self.ctx.finish()
        return self.fbo_out.read(components=3)


def _save_rgb_png(raw_bytes, w, h, path):
    Image.frombytes("RGB", (w, h), raw_bytes).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hero", "overview", "night", "panorama", "animate", "ice_close", "ring_dive", "cross_check", "ring_crossing"],
                    default="hero")
    ap.add_argument("--out", default=None)
    ap.add_argument("--samples", "--ssaa", dest="samples", type=int, default=None,
                    help="Jittered Halton samples per pixel (default: 16 stills, 8 animate)")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=60)
    args = ap.parse_args()

    if args.mode == "panorama":
        w, h = 4096, 2048
        out = Path(args.out) if args.out else (DIAGRAMS / "fig11_panorama_10000km_4096x2048.png")
        ren = SaturnGPURenderer(w, h)
        basis = _camera_basis_orbital(111_600.0, 90.0, -10_000.0, 0.0, 0.0, 0.0, 50.0)
        t0 = time.time()
        raw = ren.render(*basis, samples=1, equirect=1, star_exposure=0.015)
        print(f"Panorama 4096x2048 rendered in {(time.time() - t0) * 1000:.1f} ms")
        _save_rgb_png(raw, w, h, out)
        print(f"wrote {out}")
        return

    w, h = 1920, 1080
    ren = SaturnGPURenderer(w, h)
    n_samp = args.samples if args.samples is not None else (8 if args.mode == "animate" else 16)

    if args.mode == "hero":
        out = Path(args.out) if args.out else (DIAGRAMS / "gpu_hero_1080p.png")
        basis = _camera_basis_orbital(111_600.0, 90.0, -10_000.0, -33.24, 12.93, -10.0, 50.0)
        _ = ren.render(*basis, samples=n_samp)
        t0 = time.time()
        raw = ren.render(*basis, samples=n_samp)
        print(f"GPU 1080p hero ({n_samp}x Halton) rendered in {(time.time() - t0) * 1000:.2f} ms")
        _save_rgb_png(raw, w, h, out)
        shutil.copy2(out, DIAGRAMS / "fig12_hero_50mm.png")
        print(f"wrote {out}")

    elif args.mode == "overview":
        out = Path(args.out) if args.out else (DIAGRAMS / "gpu_overview_1080p.png")
        az, el, dist = np.radians(118.0), np.radians(-22.0), 435_000.0
        cam_pos = (dist * np.cos(el) * np.cos(az), dist * np.cos(el) * np.sin(az), dist * np.sin(el))
        basis = _camera_basis_lookat(cam_pos, (-16_000.0, 0.0, 0.0), 46.0, w, h)
        t0 = time.time()
        raw = ren.render(*basis, samples=n_samp, star_exposure=0.015)
        print(f"GPU 1080p overview ({n_samp}x Halton) rendered in {(time.time() - t0) * 1000:.2f} ms")
        _save_rgb_png(raw, w, h, out)
        print(f"wrote {out}")

    elif args.mode == "night":
        out = Path(args.out) if args.out else (DIAGRAMS / "gpu_night_stars_1080p.png")
        basis = _camera_basis_orbital(125_000.0, 128.0, -14_000.0, -12.0, 5.0, -6.0, 35.0)
        t0 = time.time()
        raw = ren.render(*basis, samples=n_samp, exposure=1.45, star_exposure=0.65)
        print(f"GPU 1080p night/stars ({n_samp}x Halton) rendered in {(time.time() - t0) * 1000:.2f} ms")
        _save_rgb_png(raw, w, h, out)
        print(f"wrote {out}")

    elif args.mode == "animate":
        out = Path(args.out) if args.out else (DIAGRAMS / "saturn_demo_1080p60.mp4")
        n_frames = int(round(args.seconds * args.fps))
        cmd = [
            "/usr/bin/ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        t0 = time.time()
        for f in range(n_frames):
            u = f / max(n_frames - 1, 1)
            theta = 86.0 + 10.0 * u
            yaw = -30.0 - 8.0 * u
            pitch = 11.5 + 2.5 * np.sin(np.pi * u)
            roll = -11.0 + 3.0 * u
            h_km = -10_500.0 + 1_200.0 * u
            t_sim = u * 5400.0
            basis = _camera_basis_orbital(111_600.0, theta, h_km, yaw, pitch, roll, 50.0)
            raw = ren.render(*basis, t_sec=t_sim, samples=n_samp)
            proc.stdin.write(raw)
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err.decode('utf-8', errors='replace')}")
        dt = time.time() - t0
        print(f"Encoded {n_frames} frames ({w}x{h} @ {args.fps}fps) to {out} in {dt:.2f}s "
              f"({n_frames / dt:.1f} fps total incl. x264 encode)")

    elif args.mode == "cross_check":
        cases = [
            ("ice_check_m1000m.png", 111_600.0, 90.0, -1.000, -45.74,  8.0, -10.0, 40.0),
            ("ice_check_m100m.png",  111_600.0, 90.0, -0.100, -38.00, 12.0,  -8.0, 38.0),
            ("ice_check_0m.png",     111_600.0, 90.0,  0.000, -40.00,  0.0,  -6.0, 38.0),
            ("ice_check_p100m.png",  111_600.0, 90.0,  0.100, -42.00, -12.0, -4.0, 38.0),
        ]
        for fname, r_k, th_d, h_k, yaw_d, pit_d, roll_d, fl_m in cases:
            basis = _camera_basis_orbital(r_k, th_d, h_k, yaw_d, pit_d, roll_d, fl_m)
            t0 = time.time()
            raw = ren.render(*basis, samples=n_samp, r_cam_km=r_k, theta_deg=th_d, h_km=h_k)
            out_p = DIAGRAMS / fname
            _save_rgb_png(raw, w, h, out_p)
            print(f"GPU 1080p {fname} rendered in {(time.time() - t0) * 1000:.2f} ms -> {out_p}")

    elif args.mode == "ring_crossing":
        out = Path(args.out) if args.out else (DIAGRAMS / "saturn_ring_crossing_1080p60.mp4")
        n_frames = int(round(args.seconds * args.fps))
        cross_samp = args.samples if args.samples is not None else 8
        cmd = [
            "/usr/bin/ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        t0 = time.time()
        for f in range(n_frames):
            u = f / max(n_frames - 1, 1)
            u_c = 2.0 * u - 1.0
            h_k = 0.100 * (0.55 * u_c + 0.45 * (u_c ** 3))
            r_k = 111_600.0 + 0.04 * u
            th_d = 90.0 + 0.0003 * u
            yaw_d = -38.0 - 4.0 * u
            pit_d = float(-12.0 * np.sin(0.5 * np.pi * u_c))
            roll_d = -8.0 + 4.0 * u
            t_sim = u * 24.0
            basis = _camera_basis_orbital(r_k, th_d, h_k, yaw_d, pit_d, roll_d, 38.0)
            raw = ren.render(*basis, t_sec=t_sim, samples=cross_samp, r_cam_km=r_k, theta_deg=th_d, h_km=h_k)
            proc.stdin.write(raw)
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err.decode('utf-8', errors='replace')}")
        dt = time.time() - t0
        print(f"Encoded {n_frames} frames ({w}x{h} @ {args.fps}fps) to {out} in {dt:.2f}s "
              f"({n_frames / dt:.1f} fps total incl. x264 encode)")

    elif args.mode == "ice_close":
        for fname, r_k, th_d, h_k, yaw_d, pit_d, roll_d, fl_m in [
            ("ice_closeup_35m.png", 111_600.0, 90.0, -0.035, -36.0, 8.0, -8.0, 35.0),
            ("ice_approach_200m.png", 111_600.0, 90.0, -0.200, -34.0, 22.0, -7.0, 35.0),
        ]:
            basis = _camera_basis_orbital(r_k, th_d, h_k, yaw_d, pit_d, roll_d, fl_m)
            t0 = time.time()
            raw = ren.render(*basis, samples=n_samp, r_cam_km=r_k, theta_deg=th_d, h_km=h_k)
            out_p = DIAGRAMS / fname
            _save_rgb_png(raw, w, h, out_p)
            print(f"GPU 1080p {fname} rendered in {(time.time() - t0) * 1000:.2f} ms -> {out_p}")

    elif args.mode == "ring_dive":
        out = Path(args.out) if args.out else (DIAGRAMS / "saturn_ring_dive_1080p60.mp4")
        n_frames = int(round(args.seconds * args.fps))
        cmd = [
            "/usr/bin/ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        t0 = time.time()
        for f in range(n_frames):
            u = f / max(n_frames - 1, 1)
            # Smooth exponential descent from h = -2.5 km down to -0.015 km (15 m)
            h_k = -2.5 * ((0.015 / 2.5) ** u)
            r_k = 111_600.0 + 0.08 * u
            th_d = 90.0 + 0.0005 * u
            yaw_d = -34.0 - 4.0 * u
            pit_d = 12.0 * (1.0 - u) + 3.0 * u
            roll_d = -8.0 + 3.0 * u
            t_sim = u * 18.0
            basis = _camera_basis_orbital(r_k, th_d, h_k, yaw_d, pit_d, roll_d, 38.0)
            raw = ren.render(*basis, t_sec=t_sim, samples=n_samp, r_cam_km=r_k, theta_deg=th_d, h_km=h_k)
            proc.stdin.write(raw)
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err.decode('utf-8', errors='replace')}")
        dt = time.time() - t0
        print(f"Encoded {n_frames} frames ({w}x{h} @ {args.fps}fps) to {out} in {dt:.2f}s "
              f"({n_frames / dt:.1f} fps total incl. x264 encode)")

    elif args.mode == "cross_check":
        cases = [
            ("ice_check_m1000m.png", 111_600.0, 90.0, -1.000, -45.74,  8.0, -10.0, 40.0),
            ("ice_check_m100m.png",  111_600.0, 90.0, -0.100, -38.00, 12.0,  -8.0, 38.0),
            ("ice_check_0m.png",     111_600.0, 90.0,  0.000, -40.00,  0.0,  -6.0, 38.0),
            ("ice_check_p100m.png",  111_600.0, 90.0,  0.100, -42.00, -12.0, -4.0, 38.0),
        ]
        for fname, r_k, th_d, h_k, yaw_d, pit_d, roll_d, fl_m in cases:
            basis = _camera_basis_orbital(r_k, th_d, h_k, yaw_d, pit_d, roll_d, fl_m)
            t0 = time.time()
            raw = ren.render(*basis, samples=n_samp, r_cam_km=r_k, theta_deg=th_d, h_km=h_k)
            out_p = DIAGRAMS / fname
            _save_rgb_png(raw, w, h, out_p)
            print(f"GPU 1080p {fname} rendered in {(time.time() - t0) * 1000:.2f} ms -> {out_p}")

    elif args.mode == "ring_crossing":
        out = Path(args.out) if args.out else (DIAGRAMS / "saturn_ring_crossing_1080p60.mp4")
        n_frames = int(round(args.seconds * args.fps))
        cross_samp = args.samples if args.samples is not None else 8
        cmd = [
            "/usr/bin/ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-pix_fmt", "yuv420p", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        t0 = time.time()
        for f in range(n_frames):
            u = f / max(n_frames - 1, 1)
            u_c = 2.0 * u - 1.0
            h_k = 0.100 * (0.55 * u_c + 0.45 * (u_c ** 3))
            r_k = 111_600.0 + 0.04 * u
            th_d = 90.0 + 0.0003 * u
            yaw_d = -38.0 - 4.0 * u
            pit_d = float(-12.0 * np.sin(0.5 * np.pi * u_c))
            roll_d = -8.0 + 4.0 * u
            t_sim = u * 24.0
            basis = _camera_basis_orbital(r_k, th_d, h_k, yaw_d, pit_d, roll_d, 38.0)
            raw = ren.render(*basis, t_sec=t_sim, samples=cross_samp, r_cam_km=r_k, theta_deg=th_d, h_km=h_k)
            proc.stdin.write(raw)
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err.decode('utf-8', errors='replace')}")
        dt = time.time() - t0
        print(f"Encoded {n_frames} frames ({w}x{h} @ {args.fps}fps) to {out} in {dt:.2f}s "
              f"({n_frames / dt:.1f} fps total incl. x264 encode)")


if __name__ == "__main__":
    main()
