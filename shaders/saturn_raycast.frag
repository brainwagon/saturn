#version 330 core
in vec2 v_uv;

uniform vec3 u_cam_pos;
uniform vec3 u_fwd;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec2 u_half_tan;
uniform vec3 u_inward;
uniform vec3 u_prograde;
uniform vec3 u_sun_dir;
uniform float u_time;
uniform int u_samples;
uniform vec2 u_jitter;
uniform int u_equirect;
uniform int u_near_boulders;
uniform vec2 u_res;
uniform vec2 u_wake_phase;
uniform vec3 u_e_rad;
uniform vec3 u_e_pro;
uniform float u_r_cam_km;
uniform float u_omega0;

uniform float u_r_min;
uniform float u_r_max;
uniform sampler2D u_ring_props;    // (tau, albedo, dust_frac, wake_amp)
uniform sampler2D u_ring_color;    // (r, g, b, 1)
uniform sampler2D u_ring_shine_gi; // 180 x 90 irradiance on Saturn
uniform sampler2D u_star_bg;       // pre-rendered HYG starfield in linear HDR

out vec4 fragColor;

const float A_EQ = 60268.0;
const float B_POL = 54364.0;
const float GM_SAT = 37931206.0;
const float PI = 3.141592653589793;
const float INF = 1e20;

// ------------------------------------------------------------------ 3D Noise
float hash3(vec3 p) {
    uvec3 ip = uvec3(ivec3(floor(p)));
    uint n = ip.x * 374761393u + ip.y * 668265263u + ip.z * 2147483647u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return float(n & 0x00FFFFFFu) / 16777216.0;
}

float value_noise_3d(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float c000 = hash3(i + vec3(0, 0, 0));
    float c100 = hash3(i + vec3(1, 0, 0));
    float c010 = hash3(i + vec3(0, 1, 0));
    float c110 = hash3(i + vec3(1, 1, 0));
    float c001 = hash3(i + vec3(0, 0, 1));
    float c101 = hash3(i + vec3(1, 0, 1));
    float c011 = hash3(i + vec3(0, 1, 1));
    float c111 = hash3(i + vec3(1, 1, 1));

    float x00 = mix(c000, c100, u.x);
    float x10 = mix(c010, c110, u.x);
    float x01 = mix(c001, c101, u.x);
    float x11 = mix(c011, c111, u.x);
    return 2.0 * mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z) - 1.0;
}

float fbm3(vec3 p, int octaves) {
    float tot = 0.0;
    float amp = 1.0;
    float freq = 1.0;
    float norm = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (i >= octaves) break;
        tot += amp * value_noise_3d(p * freq);
        norm += amp;
        amp *= 0.5;
        freq *= 2.1;
    }
    return tot / norm;
}

float hash2_p(vec2 p) {
    uvec2 ip = uvec2(ivec2(floor(p)));
    uint n = ip.x * 374761393u + ip.y * 668265263u + 1442695041u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return float(n & 0x00FFFFFFu) / 16777216.0;
}

float vnoise2_p(vec2 p, vec2 per) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float c00 = hash2_p(mod(i, per));
    float c10 = hash2_p(mod(i + vec2(1.0, 0.0), per));
    float c01 = hash2_p(mod(i + vec2(0.0, 1.0), per));
    float c11 = hash2_p(mod(i + vec2(1.0, 1.0), per));
    return 2.0 * mix(mix(c00, c10, u.x), mix(c01, c11, u.x), u.y) - 1.0;
}

float phi_slab(float z) {
    return 0.5 * (1.0 + tanh(clamp(z / 0.0075, -12.0, 12.0)));
}

// ------------------------------------------------------------------ Geometry
float intersect_ellipsoid(vec3 orig, vec3 d) {
    float k = A_EQ / B_POL;
    vec3 o = vec3(orig.x, orig.y, orig.z * k);
    vec3 e = vec3(d.x, d.y, d.z * k);
    float qa = dot(e, e);
    float qb = 2.0 * dot(o, e);
    float qc = dot(o, o) - A_EQ * A_EQ;
    float disc = qb * qb - 4.0 * qa * qc;
    if (disc < 0.0) return INF;
    float sq = sqrt(disc);
    float t1 = (-qb - sq) / (2.0 * qa);
    float t2 = (-qb + sq) / (2.0 * qa);
    if (t1 > 1e-3) return t1;
    if (t2 > 1e-3) return t2;
    return INF;
}

float intersect_ring_plane(vec3 orig, vec3 d) {
    if (abs(d.z) <= 1e-9) return INF;
    float t = -orig.z / d.z;
    return (t > 1e-3) ? t : INF;
}

float shadow_penumbra(vec3 orig, vec3 d) {
    float k = A_EQ / B_POL;
    vec3 o = vec3(orig.x, orig.y, orig.z * k);
    vec3 e = vec3(d.x, d.y, d.z * k);
    float qa = dot(e, e);
    float qb = 2.0 * dot(o, e);
    float t_closest = -qb / (2.0 * qa);
    if (t_closest <= 0.0) return 1.0;
    float b2 = dot(o, o) - (qb * qb) / (4.0 * qa);
    float b_perp = sqrt(max(b2, 0.0));
    float w = max(t_closest, 1.0) * 4.89e-4;
    float u = clamp((b_perp - (A_EQ - w)) / (2.0 * w), 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}

vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

void sample_ring_lut(float r, float dr_km, out vec4 props, out vec3 col) {
    if (r < u_r_min || r > u_r_max) {
        props = vec4(0.0);
        col = vec3(0.0);
        return;
    }
    float u = (r - u_r_min) / (u_r_max - u_r_min);
    float du = clamp(dr_km / (u_r_max - u_r_min), 0.0, 0.25);
    props = textureGrad(u_ring_props, vec2(u, 0.5), vec2(du, 0.0), vec2(0.0, 0.0));
    col = textureGrad(u_ring_color, vec2(u, 0.5), vec2(du, 0.0), vec2(0.0, 0.0)).rgb;
}

float ring_shadow_trans(vec3 p_pt, vec3 sun_dir) {
    float t_sh = intersect_ring_plane(p_pt, sun_dir);
    if (t_sh >= INF * 0.5) return 1.0;
    vec3 p_sh = p_pt + t_sh * sun_dir;
    float r_sh = length(p_sh.xy);
    float sin_b = max(abs(sun_dir.z), 1e-4);
    float dr_sun = (t_sh * 4.89e-4) / sin_b;

    const float offsets[5] = float[5](-0.85, -0.45, 0.0, 0.45, 0.85);
    const float weights[5] = float[5](0.12, 0.24, 0.28, 0.24, 0.12);
    float acc = 0.0;
    for (int i = 0; i < 5; ++i) {
        vec4 rp;
        vec3 rc;
        sample_ring_lut(r_sh + offsets[i] * dr_sun, 0.35 * dr_sun, rp, rc);
        acc += weights[i] * exp(-rp.x / sin_b);
    }
    return acc;
}

// ------------------------------------------------------------------ Atmosphere
float zonal_jet_speed(float lat_deg) {
    float eq_jet = 400.0 * exp(-pow(lat_deg / 18.0, 2.0));
    float alat = abs(lat_deg);
    float mid_jets = 110.0 * cos(radians((alat - 35.0) * 6.5))
                   * clamp((alat - 22.0) / 15.0, 0.0, 1.0)
                   * clamp((78.0 - alat) / 12.0, 0.0, 1.0);
    return eq_jet + mid_jets;
}

float storm_oval(float lat_deg, float lon_rad, float s_lat, float s_lon_deg,
                 float rad_lat, float rad_lon_deg, out float core_val) {
    float dlat = (lat_deg - s_lat) / rad_lat;
    float dlon_deg = mod(degrees(lon_rad) - s_lon_deg + 540.0, 360.0) - 180.0;
    // Slight prograde wake tail
    float dlon = (dlon_deg - 1.2 * dlat * sign(s_lat)) / rad_lon_deg;
    float r2 = dlat * dlat + dlon * dlon;
    core_val = exp(-r2 * 1.8);
    float collar = exp(-pow((sqrt(r2) - 1.05) / 0.35, 2.0));
    return 0.14 * core_val - 0.075 * collar;
}

vec3 saturn_atmosphere_color(vec3 p_world, vec3 view_dir) {
    float r_xy = length(p_world.xy);
    float lat_rad = atan(p_world.z, r_xy);
    float lat_deg = degrees(lat_rad);
    float lon_rad = atan(p_world.y, p_world.x);

    float u_ms = zonal_jet_speed(lat_deg);
    float omega_shear = (u_ms / 1000.0) / max(r_xy, 5000.0);
    float lon_sheared = lon_rad + omega_shear * (u_time + 18000.0);

    float clat = cos(lat_rad);
    float slat = sin(lat_rad);
    vec3 sp = vec3(clat * cos(lon_sheared), clat * sin(lon_sheared), slat);

    // Layer 1: Deep warmer cloud deck
    float warp = fbm3(vec3(sp.x * 3.2, sp.y * 3.2, sp.z * 22.0), 3);
    float kh_wave = exp(-pow((abs(lat_deg) - 15.0) / 5.5, 2.0))
                  * sin(18.0 * lon_sheared + 2.5 * warp);
    float lat_w = lat_deg + 1.6 * warp + 0.9 * kh_wave;

    // North polar hexagon (~76 N, m=6)
    float hex_mask = exp(-pow((lat_deg - 76.0) / 3.5, 2.0));
    lat_w += 1.1 * hex_mask * cos(6.0 * lon_rad);

    float lw = radians(lat_w);
    float bands = 0.095 * cos(7.5 * lw)
                + 0.058 * sin(16.0 * lw + 0.4)
                + 0.044 * cos(34.0 * lw)
                + 0.030 * sin(72.0 * lw + 0.8)
                + 0.018 * cos(135.0 * lw);
    float eq_zone = 0.095 * exp(-pow(lat_w / 11.5, 2.0));
    float eq_ribbon = -0.045 * exp(-pow(lat_w / 2.2, 2.0));
    float neb_seb = -0.115 * (
        exp(-pow((lat_w - 17.5) / 4.2, 2.0)) + exp(-pow((lat_w + 17.5) / 4.2, 2.0))
    );
    float trop_zone = 0.050 * (
        exp(-pow((lat_w - 26.5) / 4.0, 2.0)) + exp(-pow((lat_w + 26.5) / 4.0, 2.0))
    );
    float polar_dark = -0.22 * clamp((abs(lat_w) - 58.0) / 32.0, 0.0, 1.0);

    float clouds_deep = fbm3(vec3(sp.x * 3.8 + 1.4 * warp, sp.y * 3.8 - 1.4 * warp, sp.z * 58.0), 4);
    float lum_deep = 0.67 + bands + eq_zone + eq_ribbon + neb_seb + trop_zone + polar_dark
                   + 0.060 * clouds_deep;

    // Analytical anticyclonic storm ovals (one placed in 50mm hero sunlit zone)
    float c1, c2, c3;
    float s_shift = degrees(omega_shear * u_time);
    float st = storm_oval(lat_deg, lon_rad, -13.5, 48.0 + s_shift, 2.6, 5.5, c1)
             + storm_oval(lat_deg, lon_rad,  21.5, 38.0 + s_shift, 2.8, 6.0, c2)
             + storm_oval(lat_deg, lon_rad, -36.0, 12.0 + s_shift, 3.2, 7.0, c3);
    lum_deep += st;

    float warm = 0.5 + 0.5 * tanh(3.0 * (bands + eq_zone + neb_seb + trop_zone));
    vec3 deep_rgb = clamp(vec3(
        lum_deep * (0.99 - 0.03 * warm),
        lum_deep * (0.78 + 0.06 * warm),
        lum_deep * (0.45 + 0.10 * warm)
    ), 0.0, 1.0);

    // Layer 2: Upper ammonia-ice cirrus wisps (slight altitude parallax & alpha mask)
    vec3 p_cir = p_world - view_dir * 45.0;
    float lon_cir = atan(p_cir.y, p_cir.x) + omega_shear * (u_time + 18000.0);
    float lat_cir = atan(p_cir.z, length(p_cir.xy));
    vec3 sp_c = vec3(cos(lat_cir) * cos(lon_cir), cos(lat_cir) * sin(lon_cir), sin(lat_cir));
    float fil = fbm3(vec3(sp_c.x * 7.5 + 1.1 * clouds_deep, sp_c.y * 7.5 - 1.1 * clouds_deep, sp_c.z * 165.0), 3);
    float mic = fbm3(vec3(sp_c.x * 16.0, sp_c.y * 16.0, sp_c.z * 290.0), 2);
    float cirrus_alpha = clamp((0.45 * fil + 0.25 * mic + 0.18), 0.0, 1.0) * 0.42;
    vec3 cirrus_rgb = vec3(0.95, 0.87, 0.70) * (0.85 + 0.12 * fil + 0.20 * max(c1, max(c2, c3)));

    vec3 rgb = mix(deep_rgb, cirrus_rgb, cirrus_alpha);

    // 2026-12-13 seasonal tint: north hemisphere entering winter -> cooler polar haze
    float winter_n = clamp((lat_w - 42.0) / 48.0, 0.0, 1.0) * 0.14;
    rgb = clamp(rgb + vec3(-0.55, -0.10, 0.95) * winter_n, 0.0, 1.0);
    return rgb;
}

vec3 shade_planet_atmosphere(vec3 p_pl, vec3 n_pl, vec3 view_dir, vec3 sun_dir, float ring_trans) {
    float dot_s = dot(n_pl, sun_dir);
    float mu0 = clamp(dot_s, 0.0, 1.0);
    float mu_v = clamp(-dot(n_pl, view_dir), 1e-4, 1.0);

    vec3 pl_rgb = saturn_atmosphere_color(p_pl, view_dir);

    // Deep cloud deck: Minnaert limb darkening
    float k_min = 0.80;
    float mu_clamp = max(mu_v, 0.22);
    float lit_deck = (mu0 > 0.0) ? (pow(mu0, k_min) * pow(mu_clamp, k_min - 1.0)) : 0.0;

    // True Mie + Rayleigh upper-tropospheric limb scattering
    float cos_sc = clamp(dot(view_dir, sun_dir), -1.0, 1.0);
    float p_ray = 0.75 * (1.0 + cos_sc * cos_sc);
    float g = 0.58;
    float p_mie = 0.25 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_sc, 1.5);
    float phase_limb = 0.55 * p_ray + 0.45 * min(p_mie, 2.2);

    float sun_soft = clamp((dot_s + 0.06) / 1.06, 0.0, 1.0);
    float limb_factor = pow(1.0 - mu_v, 3.8);
    float haze = 0.13 * limb_factor * phase_limb * pow(sun_soft, 0.7) * (0.3 + 0.7 * ring_trans);
    vec3 haze_rgb = vec3(0.78, 0.84, 0.94);

    // Physically integrated 2D ring-shine GI lookup (lat, lon_rel_sun)
    float lat_rad = atan(p_pl.z, length(p_pl.xy));
    float lon_rel = atan(p_pl.y, p_pl.x) - atan(sun_dir.y, sun_dir.x);
    vec2 gi_uv = vec2(lon_rel / (2.0 * PI) + 0.5, lat_rad / PI + 0.5);
    vec3 gi = texture(u_ring_shine_gi, gi_uv).rgb;

    return pl_rgb * (0.95 * lit_deck * ring_trans)
         + pl_rgb * (1.10 * gi * (0.55 + 0.45 * mu_v))
         + haze_rgb * haze;
}

vec4 march_limb_atmosphere(vec3 cam_pos, vec3 d, float t_enter, float t_exit, vec3 sun_dir) {
    const int STEPS = 24;
    float k = A_EQ / B_POL;
    float ds_km = (t_exit - t_enter) / float(STEPS);

    vec3 rad_acc = vec3(0.0);
    float trans = 1.0;

    vec3 p_tan = cam_pos + 0.5 * (t_enter + t_exit) * d;
    vec3 cloud_haze_rgb = saturn_atmosphere_color(p_tan, d);
    vec3 rayleigh_rgb = vec3(0.52, 0.68, 0.96);
    float sigma_ext = 7.0e-4;

    float cos_sc = clamp(dot(d, sun_dir), -1.0, 1.0);
    float p_ray = 0.75 * (1.0 + cos_sc * cos_sc);
    float g = 0.58;
    float p_mie = 0.25 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_sc, 1.5);
    float phase_atm = mix(1.0, 0.55 * p_ray + 0.45 * min(p_mie, 2.2), 0.55);

    for (int i = 0; i < STEPS; ++i) {
        float t_i = t_enter + (float(i) + 0.5) * ds_km;
        vec3 p_i = cam_pos + t_i * d;
        float h_i = sqrt(p_i.x * p_i.x + p_i.y * p_i.y + (p_i.z * k) * (p_i.z * k)) - A_EQ;

        float dtau = sigma_ext * exp(-max(h_i, 0.0) / 65.0) * ds_km;
        float d_alpha = 1.0 - exp(-dtau);

        vec3 n_i = normalize(vec3(p_i.x / (A_EQ * A_EQ), p_i.y / (A_EQ * A_EQ), p_i.z / (B_POL * B_POL)));
        float dot_s = dot(n_i, sun_dir);
        float mu0 = clamp(dot_s, 0.0, 1.0);
        float sun_soft = clamp((dot_s + 0.08) / 1.08, 0.0, 1.0);

        float vis_i = shadow_penumbra(p_i, sun_dir) * ring_shadow_trans(p_i, sun_dir);

        float ray_frac = pow(clamp(h_i / 150.0, 0.0, 1.0), 0.85);
        vec3 shell_rgb = mix(cloud_haze_rgb, rayleigh_rgb, ray_frac);

        float lat_rad = atan(p_i.z, length(p_i.xy));
        float lon_rel = atan(p_i.y, p_i.x) - atan(sun_dir.y, sun_dir.x);
        vec3 gi = texture(u_ring_shine_gi, vec2(lon_rel / (2.0 * PI) + 0.5, lat_rad / PI + 0.5)).rgb;

        float lit_i = 0.95 * pow(mu0, 0.80) * pow(0.22, -0.20) * vis_i
                    + 0.13 * phase_atm * pow(sun_soft, 0.7) * (0.3 + 0.7 * vis_i);
        vec3 scatter_i = shell_rgb * lit_i + cloud_haze_rgb * (1.10 * gi);

        rad_acc += (trans * d_alpha) * scatter_i;
        trans *= exp(-dtau);
    }
    return vec4(rad_acc, 1.0 - trans);
}

// ------------------------------------------------------------------ Rings
vec4 shade_rings(vec3 p_r, vec3 d_r, float t_rp, vec3 sun_dir, float cam_z, float in_sun_soft,
                 float tau_los_override, float lit_blend_override) {
    vec2 dp_km = t_rp * d_r.xy;
    float dr_cam = dot(dp_km, u_e_rad.xy) + 0.5 * dot(dp_km, dp_km) / max(u_r_cam_km, 60268.0);
    float r_rp = (t_rp < 200.0) ? (u_r_cam_km + dr_cam) : length(p_r.xy);
    float d_ang = (2.0 * u_half_tan.y) / max(u_res.y, 1.0);
    float w_px = t_rp * d_ang;
    vec2 r_hat = p_r.xy / max(r_rp, 1.0);
    float dr_km = 0.75 * w_px * (0.5 + abs(dot(d_r.xy, r_hat)) / max(abs(d_r.z), 0.025))
                / sqrt(float(max(u_samples, 1)));

    vec4 rp;
    vec3 rgb_r;
    sample_ring_lut(r_rp, dr_km, rp, rgb_r);
    float tau_r = rp.x;
    if (tau_r <= 0.0) return vec4(0.0);

    float alb_r = rp.y;
    float dust_r = rp.z;
    float wake_amp = rp.w;

    // Band-limited meso-scale self-gravity wakes & icy clump grain (< 250 m/px)
    if (w_px < 0.25) {
        float darc_cam = dot(dp_km, u_e_pro.xy);
        float wx = mod(u_wake_phase.x + dr_cam, 32.0);
        float wy = mod(u_wake_phase.y + darc_cam - 1.5 * u_omega0 * dr_cam * u_time, 32.0);
        float fade1 = 1.0 - smoothstep(0.03, 0.25, w_px);
        float fade2 = 1.0 - smoothstep(0.006, 0.055, w_px);
        float fade3 = 1.0 - smoothstep(0.0015, 0.018, w_px);
        vec2 q1 = vec2(wx * 16.0 + wy * 6.0, -wx * 2.0 + wy * 3.0);
        float w_n1 = vnoise2_p(q1, vec2(32.0));
        float w_n2 = (fade2 > 0.001)
            ? vnoise2_p(vec2(wx * 38.0 + wy * 16.0, -wx * 6.0 + wy * 8.0), vec2(64.0))
            : 0.0;
        float g_n3 = (fade3 > 0.001)
            ? vnoise2_p(vec2(wx * 96.0 + wy * 48.0, -wx * 48.0 + wy * 96.0), vec2(128.0))
            : 0.0;
        float wake_n = 0.65 * w_n1 * fade1 + 0.35 * w_n2 * fade2;
        float grain_n = 0.55 * w_n2 * fade2 + 0.45 * g_n3 * fade3;
        tau_r = max(tau_r * (1.0 + 0.26 * wake_n * (0.35 + 0.65 * wake_amp)), 0.0);
        alb_r = clamp(alb_r * (1.0 + 0.10 * wake_n + 0.14 * grain_n), 0.0, 1.0);
    }

    // Differential Keplerian shear for animation (accelerated visually when u_time > 0)
    float omega_k = sqrt(GM_SAT / (r_rp * r_rp * r_rp));
    float az_rp = atan(p_r.y, p_r.x) - omega_k * u_time;

    // Seasonal B-ring spokes (100,000 - 115,000 km)
    if (r_rp >= 91975.0 && r_rp < 117570.0) {
        float spoke_r = exp(-pow((r_rp - 107500.0) / 5500.0, 2.0));
        float spoke_az = pow(max(0.0, cos(7.0 * az_rp + 0.00018 * (r_rp - 107500.0))), 8.0);
        float spoke_w = spoke_r * spoke_az;
        dust_r = clamp(dust_r + 0.28 * spoke_w, 0.0, 0.35);
        alb_r *= (1.0 - 0.14 * spoke_w);
    }

    float mu0 = abs(sun_dir.z);
    float mu = (u_near_boulders == 1) ? max(abs(d_r.z), 0.03) : clamp(abs(d_r.z), 1e-3, 1.0);

    float scat_1 = alb_r * (mu0 / (mu + mu0)) * (1.0 - exp(-tau_r * (1.0 / mu + 1.0 / mu0)));
    float scat_m = 0.22 * (alb_r * alb_r) * (mu0 / (mu + mu0)) * (1.0 - exp(-1.5 * tau_r));
    float scat_refl = scat_1 + scat_m;

    float diff = mu - mu0;
    float tr_term = (abs(diff) > 1e-4)
        ? (mu0 / diff) * (exp(-tau_r / mu) - exp(-tau_r / mu0))
        : (tau_r / mu) * exp(-tau_r / mu);
    float scat_ms_tr = 0.085 * (alb_r * alb_r) * (mu0 / (mu + mu0)) * (1.0 - exp(-1.5 * tau_r)) / (1.0 + 0.42 * tau_r);
    float scat_trans = alb_r * max(tr_term, 0.0) * (1.0 + 0.15 * alb_r) + scat_ms_tr;

    float scat = mix(scat_trans, scat_refl, lit_blend_override);

    float cos_sc = clamp(dot(d_r, sun_dir), -1.0, 1.0);
    float opp_surge = 0.28 * exp(-max(1.0 + cos_sc, 0.0) / 0.03);
    float phase_ice = 0.65 + 0.42 * (0.5 * (1.0 - cos_sc)) + opp_surge;

    float g = 0.72;
    float phase_dust = clamp(0.22 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_sc, 1.5), 0.1, 3.2);

    // Colombo-Camichel 22-deg self-gravity wake quadrupole
    float az_view = atan(d_r.y, d_r.x);
    float phi_rel = az_view - az_rp - radians(22.0);
    float wake_factor = 1.0 + wake_amp * cos(2.0 * phi_rel);

    float phase_factor = mix(phase_ice, phase_dust, dust_r) * wake_factor;

    // 5-point sunlit-crescent planetshine integration across Saturn's +x disk
    const vec2 pts[5] = vec2[5](
        vec2(0.0, 0.0), vec2(22.0, -35.0), vec2(-22.0, -35.0), vec2(22.0, 35.0), vec2(-22.0, 35.0)
    );
    float sun_az = atan(sun_dir.y, sun_dir.x);
    float pshine = 0.0;
    for (int i = 0; i < 5; ++i) {
        float la = radians(pts[i].x);
        float lo = radians(pts[i].y) + sun_az;
        vec3 n_s = vec3(cos(la) * cos(lo), cos(la) * sin(lo), sin(la));
        vec3 p_s = vec3(A_EQ * n_s.x, A_EQ * n_s.y, B_POL * n_s.z);
        vec3 to_ring = p_r - p_s;
        float d2 = dot(to_ring, to_ring);
        vec3 u_tr = to_ring / sqrt(max(d2, 1.0));
        float vis_s = max(dot(u_tr, n_s), 0.0);
        float sun_s = max(dot(n_s, sun_dir), 0.0);
        pshine += 0.20 * vis_s * sun_s * (A_EQ * A_EQ / max(d2, 1.0));
    }
    float planetshine = 0.085 * pshine * (1.0 - exp(-1.4 * tau_r));
    vec3 pl_shine_rgb = vec3(1.0, 0.84, 0.58);

    vec3 rad = rgb_r * (1.55 * scat * phase_factor * in_sun_soft)
             + (rgb_r * pl_shine_rgb) * planetshine;
    float alpha_full = 1.0 - exp(-tau_r / mu);
    if (tau_los_override >= 0.0) {
        float alpha = 1.0 - exp(-tau_r * tau_los_override);
        float alpha_frac = clamp(alpha / max(alpha_full, 1e-4), 0.0, 1.0);
        rad *= alpha_frac;
        return vec4(rad, alpha);
    }
    return vec4(rad, alpha_full);
}

// ------------------------------------------------------------------ Ray trace
vec3 trace_ray(vec3 d) {
    vec3 col = texture(u_star_bg, v_uv).rgb;

    float t_pl = intersect_ellipsoid(u_cam_pos, d);
    float t_rp = intersect_ring_plane(u_cam_pos, d);
    bool hit_pl = (t_pl < INF * 0.5);

    if (hit_pl) {
        vec3 p_pl = u_cam_pos + t_pl * d;
        vec3 n = normalize(vec3(p_pl.x / (A_EQ * A_EQ), p_pl.y / (A_EQ * A_EQ), p_pl.z / (B_POL * B_POL)));
        float mu0 = max(dot(n, u_sun_dir), 0.0);
        float ring_tr = (mu0 > 0.0) ? ring_shadow_trans(p_pl, u_sun_dir) : 1.0;
        col = shade_planet_atmosphere(p_pl, n, d, u_sun_dir, ring_tr);
    }

    // Check limb halo
    float k = A_EQ / B_POL;
    vec3 o = vec3(u_cam_pos.x, u_cam_pos.y, u_cam_pos.z * k);
    vec3 e = vec3(d.x, d.y, d.z * k);
    float qa = dot(e, e);
    float qb = 2.0 * dot(o, e);
    float t_closest = -qb / (2.0 * qa);
    float b2 = dot(o, o) - (qb * qb) / (4.0 * qa);
    float h_km = sqrt(max(b2, 0.0)) - A_EQ;
    bool hit_halo = (!hit_pl) && (t_closest > 0.0) && (h_km >= 0.0) && (h_km < 420.0);

    bool has_rp = (t_rp < INF * 0.5);
    bool rp_bg = has_rp && hit_halo && (t_rp >= t_closest);
    float sun_sign = (u_sun_dir.z > 0.0) ? 1.0 : -1.0;
    float lit_blend = (u_near_boulders == 1)
        ? smoothstep(-0.014, 0.014, u_cam_pos.z * sun_sign)
        : ((u_cam_pos.z * u_sun_dir.z > 0.0) ? 1.0 : 0.0);

    if (rp_bg) {
        vec3 p_rp = u_cam_pos + t_rp * d;
        float in_sun = shadow_penumbra(p_rp, u_sun_dir);
        vec4 rg = shade_rings(p_rp, d, t_rp, u_sun_dir, u_cam_pos.z, in_sun, -1.0, lit_blend);
        if (u_near_boulders == 1) {
            float handoff = mix(0.20, 1.0, smoothstep(0.24, 1.05, t_rp));
            rg *= handoff;
        }
        col = rg.rgb + (1.0 - rg.a) * col;
    }

    if (hit_halo) {
        float r_out = A_EQ + 420.0;
        float half_chord = sqrt(max(r_out * r_out - b2, 0.0) / qa);
        float t_enter = max(t_closest - half_chord, 1e-3);
        float t_exit = t_closest + half_chord;
        vec4 halo = march_limb_atmosphere(u_cam_pos, d, t_enter, t_exit, u_sun_dir);
        col = halo.rgb + (1.0 - halo.a) * col;
    }

    if (u_near_boulders == 1) {
        const float S_RING = 0.0075;
        float t_max_fg = hit_pl ? t_pl : (hit_halo ? t_closest : 300000.0);
        float p0 = phi_slab(u_cam_pos.z);
        float p1 = phi_slab(u_cam_pos.z + t_max_fg * d.z);
        float z_norm = abs(u_cam_pos.z / S_RING);
        float rho0 = 0.0;
        if (z_norm <= 10.0) {
            float ch = cosh(z_norm);
            rho0 = 0.5 / (S_RING * ch * ch);
        }
        float path_over_mu = (abs(t_max_fg * d.z) < 1e-3) ? (rho0 * t_max_fg) : (abs(p1 - p0) / abs(d.z));
        if (path_over_mu > 1e-5) {
            float t_med = 0.0;
            if (abs(d.z) > 1e-4) {
                float p_med = 0.5 * (p0 + p1);
                float u_med = clamp(2.0 * p_med - 1.0, -0.99999, 0.99999);
                float z_med = S_RING * 0.5 * log((1.0 + u_med) / (1.0 - u_med));
                t_med = clamp((z_med - u_cam_pos.z) / d.z, 0.0, t_max_fg);
            } else {
                t_med = min(1.5 / max(rho0, 0.05), t_max_fg);
            }
            float t_exit_slab = 50.0;
            if (abs(d.z) > 1e-4) {
                float z_target = (d.z > 0.0) ? 0.025 : -0.025;
                t_exit_slab = max((z_target - u_cam_pos.z) / d.z, 0.0);
            }
            vec3 p_rp = u_cam_pos + t_med * d;
            float in_sun = shadow_penumbra(p_rp, u_sun_dir);
            vec4 rg = shade_rings(p_rp, d, t_med, u_sun_dir, u_cam_pos.z, in_sun, path_over_mu, lit_blend);
            float handoff = mix(0.20, 1.0, smoothstep(0.24, 1.05, t_exit_slab));
            rg *= handoff;
            col = rg.rgb + (1.0 - rg.a) * col;
        }
    } else {
        bool rp_fg = has_rp && (t_rp < t_pl) && (!rp_bg);
        if (rp_fg) {
            vec3 p_rp = u_cam_pos + t_rp * d;
            float in_sun = shadow_penumbra(p_rp, u_sun_dir);
            vec4 rg = shade_rings(p_rp, d, t_rp, u_sun_dir, u_cam_pos.z, in_sun, -1.0, lit_blend);
            col = rg.rgb + (1.0 - rg.a) * col;
        }
    }

    return col;
}

void main() {
    if (u_equirect == 1) {
        float az = (v_uv.x - 0.5) * 2.0 * PI;
        float el = (v_uv.y - 0.5) * PI;
        vec3 d = normalize(
            cos(el) * cos(az) * u_inward
            + cos(el) * sin(az) * u_prograde
            + sin(el) * vec3(0.0, 0.0, 1.0)
        );
        fragColor = vec4(trace_ray(d), 1.0);
        return;
    }

    // 16-point Halton (base 2, base 3) + per-pixel Cranley-Patterson hash rotation
    const vec2 HALTON16[16] = vec2[16](
        vec2(0.500000, 0.333333), vec2(0.250000, 0.666667),
        vec2(0.750000, 0.111111), vec2(0.125000, 0.444444),
        vec2(0.625000, 0.777778), vec2(0.375000, 0.222222),
        vec2(0.875000, 0.555556), vec2(0.062500, 0.888889),
        vec2(0.562500, 0.037037), vec2(0.312500, 0.370370),
        vec2(0.812500, 0.703704), vec2(0.187500, 0.148148),
        vec2(0.687500, 0.481481), vec2(0.437500, 0.814815),
        vec2(0.937500, 0.259259), vec2(0.031250, 0.592593)
    );
    int n_samp = clamp(u_samples, 1, 16);
    vec2 px_uv = 1.0 / u_res;
    vec2 cp = hash22(gl_FragCoord.xy);
    vec3 acc = vec3(0.0);
    for (int i = 0; i < 16; ++i) {
        if (i >= n_samp) break;
        vec2 h_off = (n_samp == 1) ? vec2(0.0) : (fract(HALTON16[i] + cp) - 0.5);
        vec2 uv = v_uv + (h_off + u_jitter) * px_uv;
        vec2 ndc = uv * 2.0 - 1.0;
        vec3 d = normalize(u_fwd + ndc.x * u_half_tan.x * u_right + ndc.y * u_half_tan.y * u_up);
        acc += trace_ray(d);
    }
    fragColor = vec4(acc / float(n_samp), 1.0);
}
