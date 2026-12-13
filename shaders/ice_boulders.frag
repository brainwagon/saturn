#version 330 core
in vec3 v_world_n;
in vec3 v_obj_pos;
in vec3 v_ring_col;
in float v_tau_ring;
in float v_z_m;
in float v_r_km;
in float v_seed;
in float v_dist_m;
in vec3 v_to_cam;
in float v_vis_view;

uniform vec3 u_sun_dir;
uniform vec3 u_e_rad;
uniform vec3 u_cam_pos;

out vec4 fragColor;

const float A_EQ = 60268.0;
const float B_POL = 54364.0;

float hash3(vec3 p) {
    uvec3 ip = uvec3(ivec3(floor(p)));
    uint n = ip.x * 374761393u + ip.y * 668265263u + ip.z * 2147483647u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return float(n & 0x00FFFFFFu) / 16777216.0;
}

float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return 2.0 * mix(
        mix(mix(hash3(i + vec3(0,0,0)), hash3(i + vec3(1,0,0)), u.x),
            mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), u.x), u.y),
        mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), u.x),
            mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), u.x), u.y),
        u.z
    ) - 1.0;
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

void main() {
    vec3 n = normalize(v_world_n);

    // 3D object-space frost/crater micro-bump perturbation
    vec3 np = v_obj_pos * 4.5 + vec3(v_seed * 0.13);
    float e = 0.08;
    float f0 = vnoise(np) + 0.45 * vnoise(np * 2.3);
    float fx = vnoise(np + vec3(e, 0, 0)) + 0.45 * vnoise((np + vec3(e, 0, 0)) * 2.3);
    float fy = vnoise(np + vec3(0, e, 0)) + 0.45 * vnoise((np + vec3(0, e, 0)) * 2.3);
    float fz = vnoise(np + vec3(0, 0, e)) + 0.45 * vnoise((np + vec3(0, 0, e)) * 2.3);
    vec3 grad = vec3(fx - f0, fy - f0, fz - f0) / e;
    n = normalize(n - 0.16 * (grad - n * dot(grad, n)));

    vec3 view_dir = normalize(v_to_cam);
    float ndotl = max(dot(n, u_sun_dir), 0.0);
    float ndotv = max(dot(n, view_dir), 0.05);

    // Rough frosted water-ice (Oren-Nayar-inspired softening + icy frost rim)
    float wrap = max((dot(n, u_sun_dir) + 0.12) / 1.12, 0.0);
    float rough_diff = mix(ndotl, wrap * 0.72, 0.25);

    // Subtle crystalline frost backscatter / specular glint
    vec3 h_vec = normalize(u_sun_dir + view_dir);
    float frost_spec = 0.14 * pow(max(dot(n, h_vec), 0.0), 14.0) * ndotl;
    float rim = 0.08 * pow(1.0 - ndotv, 3.0) * wrap;

    // Saturn shadow + vertical self-shadowing across the ~15 m ring layer
    vec3 p_sat = u_cam_pos;
    float in_sun = shadow_penumbra(p_sat, u_sun_dir);
    float sun_sign = (u_sun_dir.z < 0.0) ? -1.0 : 1.0;
    float depth_sun = 0.5 * (1.0 - tanh(clamp((sun_sign * v_z_m) / 6.5, -10.0, 10.0)));
    float mu0_eff = max(abs(u_sun_dir.z), 0.15);
    float tau_sun = 0.42 * v_tau_ring * depth_sun / mu0_eff;
    float self_atten = exp(-tau_sun);

    // Translucent frosted-ice subsurface & backlit forward-scattering
    float fwd_phase = pow(max(dot(-view_dir, u_sun_dir), 0.0), 2.0);
    float wrap_sss = max((dot(n, u_sun_dir) + 0.55) / 1.55, 0.0);
    float ice_sss = (0.28 * wrap_sss + 0.24 * fwd_phase * (0.45 + 0.55 * pow(1.0 - ndotv, 1.8))) * in_sun * self_atten;

    // Warm Saturn planetshine on the planet-facing hemisphere (-u_e_rad)
    float sun_facing = max(dot(-u_e_rad, u_sun_dir), 0.0);
    float sat_hem = max(dot(n, -u_e_rad) * 0.5 + 0.5, 0.0);
    float pl_shine = 0.075 * (0.2 + 0.8 * sun_facing) * pow(A_EQ / max(v_r_km, A_EQ), 2.0) * sat_hem;

    // Surrounding sunlit ring-sheet multiple-scatter bounce (bright on lit face, dim on unlit face)
    float lit_sheet = exp(-1.1 * v_tau_ring * depth_sun);
    float hemi_ring = 0.65 + 0.35 * dot(n, vec3(0.0, 0.0, -sun_sign));
    float ice_bounce = 0.38 * in_sun * (0.04 + 0.96 * lit_sheet) * hemi_ring;

    vec3 albedo = v_ring_col * (0.88 + 0.12 * f0);
    vec3 lit = albedo * (1.95 * (rough_diff + frost_spec + rim) * in_sun * self_atten + ice_sss + ice_bounce)
             + albedo * vec3(1.0, 0.84, 0.58) * pl_shine;

    fragColor = vec4(lit, 1.0);
}
