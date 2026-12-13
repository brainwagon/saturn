#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_inst_pos;    // (ux, uy in [0,1), z_m)
in vec4 in_inst_props;  // (radius_m, seed, tumble_speed, prob_rank)

uniform vec3 u_e_rad;
uniform vec3 u_e_pro;
uniform vec3 u_fwd;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec2 u_half_tan;
uniform vec2 u_res;
uniform vec2 u_jitter;

uniform float u_r_cam_km;
uniform float u_h_m;
uniform float u_phase_x;
uniform float u_phase_y;
uniform float u_omega0;
uniform float u_time;

uniform float u_r_min;
uniform float u_r_max;
uniform float u_box_xy;
uniform vec2 u_offset_xy;
uniform float u_min_radius;
uniform float u_rad_scale;
uniform vec2 u_fade_in;
uniform vec2 u_fade_out;
uniform sampler2D u_ring_props;
uniform sampler2D u_ring_color;

out vec3 v_world_n;
out vec3 v_obj_pos;
out vec3 v_ring_col;
out float v_tau_ring;
out float v_z_m;
out float v_r_km;
out float v_seed;
out float v_dist_m;
out vec3 v_to_cam;
out float v_vis_view;

float hash1(float n) { return fract(sin(n) * 43758.5453123); }

mat3 rot_axis(vec3 axis, float ang) {
    float c = cos(ang), s = sin(ang), oc = 1.0 - c;
    return mat3(
        oc * axis.x * axis.x + c,           oc * axis.x * axis.y - axis.z * s,  oc * axis.x * axis.z + axis.y * s,
        oc * axis.x * axis.y + axis.z * s,  oc * axis.y * axis.y + c,           oc * axis.y * axis.z - axis.x * s,
        oc * axis.x * axis.z - axis.y * s,  oc * axis.y * axis.z + axis.x * s,  oc * axis.z * axis.z + c
    );
}

void main() {
    if (in_inst_props.x < u_min_radius) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    float raw_x = in_inst_pos.x * u_box_xy - u_phase_x;
    float dx_tile = mod(raw_x + 0.5 * u_box_xy, u_box_xy) - 0.5 * u_box_xy;
    float dx_m = dx_tile + u_offset_xy.x;
    float raw_y = in_inst_pos.y * u_box_xy - u_phase_y - 1.5 * u_omega0 * dx_m * u_time;
    float dy_tile = mod(raw_y + 0.5 * u_box_xy, u_box_xy) - 0.5 * u_box_xy;
    float dy_m = dy_tile + u_offset_xy.y;
    float z_m = in_inst_pos.z;

    float r_km = u_r_cam_km + dx_m * 0.001;
    if (r_km < u_r_min || r_km > u_r_max) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    float u = (r_km - u_r_min) / (u_r_max - u_r_min);
    vec4 rp = texture(u_ring_props, vec2(u, 0.5));
    float tau = rp.x;
    float occ_prob = clamp(tau / 2.2, 0.0, 1.0);
    if (in_inst_props.w > occ_prob || tau < 0.02) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    vec3 center_rel = dx_m * u_e_rad + dy_m * u_e_pro + (z_m - u_h_m) * vec3(0.0, 0.0, 1.0);
    float dist_m = length(center_rel);
    float cz_center = dot(center_rel, u_fwd);
    float radius = in_inst_props.x * u_rad_scale;

    float phi_cam = 0.5 * (1.0 + tanh(clamp(u_h_m / 6.5, -12.0, 12.0)));
    float phi_b = 0.5 * (1.0 + tanh(clamp(z_m / 6.5, -12.0, 12.0)));
    float f_between = abs(phi_b - phi_cam);
    float mu_view = max(abs(z_m - u_h_m) / max(dist_m, 1.0), 0.22);
    float outside_w = smoothstep(12.0, 32.0, abs(u_h_m));
    float dist_occ = mix(smoothstep(30.0, 220.0, dist_m), 1.0, outside_w);
    float tau_view = 0.70 * tau * f_between * dist_occ / mu_view;
    float vis_view = exp(-tau_view);
    if (vis_view < 0.08) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    float lod_in = (u_fade_in.y > u_fade_in.x) ? smoothstep(u_fade_in.x, u_fade_in.y, dist_m) : 1.0;
    float lod_out = 1.0 - smoothstep(u_fade_out.x, u_fade_out.y, dist_m);
    float lod = lod_in * lod_out * smoothstep(0.08, 0.35, vis_view);
    if (lod <= 0.005 || cz_center < -radius * 2.5 || dist_m > u_fade_out.y + 10.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    float seed = in_inst_props.y;
    vec3 stretch = vec3(
        0.72 + 0.55 * hash1(seed + 1.3),
        0.72 + 0.55 * hash1(seed + 2.7),
        0.65 + 0.50 * hash1(seed + 4.1)
    );
    vec3 axis = normalize(vec3(
        hash1(seed + 5.1) - 0.5,
        hash1(seed + 7.3) - 0.5,
        hash1(seed + 9.7) - 0.5
    ) + vec3(0.001, 0.002, 0.003));
    float ang = hash1(seed + 11.1) * 6.283185 + in_inst_props.z * u_time;
    mat3 R = rot_axis(axis, ang);

    vec3 local_pos = R * (in_pos * stretch * (radius * lod));
    vec3 inv_stretch = 1.0 / stretch;
    vec3 world_n = normalize(R * (in_normal * inv_stretch));

    vec3 v_rel = center_rel + local_pos;
    float cx = dot(v_rel, u_right);
    float cy = dot(v_rel, u_up);
    float cz = dot(v_rel, u_fwd);

    const float NEAR = 0.5;
    const float FAR = 6500.0;
    float clip_z = ((FAR + NEAR) * cz - 2.0 * FAR * NEAR) / (FAR - NEAR);
    vec2 jit_ndc = (u_jitter - 0.5) * (2.0 / max(u_res, vec2(1.0)));

    gl_Position = vec4(
        cx / u_half_tan.x + jit_ndc.x * cz,
        cy / u_half_tan.y + jit_ndc.y * cz,
        clip_z,
        max(cz, 0.05)
    );

    v_world_n = world_n;
    v_obj_pos = in_pos * stretch;
    v_ring_col = texture(u_ring_color, vec2(u, 0.5)).rgb;
    v_tau_ring = tau;
    v_z_m = z_m;
    v_r_km = r_km;
    v_seed = seed;
    v_dist_m = dist_m;
    v_to_cam = -center_rel / max(dist_m, 1e-3);
    v_vis_view = vis_view;
}
