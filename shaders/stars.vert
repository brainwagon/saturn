#version 330 core
in vec3 in_dir;
in float in_mag;
in float in_ci;

uniform vec3 u_fwd;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec2 u_half_tan;
uniform vec3 u_inward;
uniform vec3 u_prograde;
uniform int u_equirect;
uniform float u_star_exposure;

out vec3 v_color;

const float PI = 3.141592653589793;

vec3 bv_to_rgb(float bv) {
    float t = clamp((bv + 0.4) / 2.4, 0.0, 1.0);
    // Physical O/B blue-white -> G solar white -> K/M amber-orange
    vec3 hot = vec3(0.66, 0.78, 1.00);
    vec3 mid = vec3(1.00, 0.97, 0.93);
    vec3 cool = vec3(1.00, 0.68, 0.42);
    return t < 0.42 ? mix(hot, mid, t / 0.42) : mix(mid, cool, (t - 0.42) / 0.58);
}

void main() {
    vec2 ndc;
    if (u_equirect == 1) {
        float az = atan(dot(in_dir, u_prograde), dot(in_dir, u_inward));
        float el = asin(clamp(in_dir.z, -1.0, 1.0));
        ndc = vec2(az / PI, el / (0.5 * PI));
    } else {
        float z = dot(in_dir, u_fwd);
        if (z <= 0.02) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            gl_PointSize = 0.0;
            v_color = vec3(0.0);
            return;
        }
        float x = dot(in_dir, u_right) / (z * u_half_tan.x);
        float y = dot(in_dir, u_up) / (z * u_half_tan.y);
        ndc = vec2(x, y);
    }

    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = clamp(2.0 + 0.65 * max(4.2 - in_mag, 0.0), 1.5, 5.5);
    float flux = u_star_exposure * pow(10.0, -0.4 * (in_mag - 1.5));
    v_color = bv_to_rgb(in_ci) * flux;
}
