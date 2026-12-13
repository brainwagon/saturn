#version 330 core
in vec2 v_uv;
uniform sampler2D u_hdr;
uniform sampler2D u_bloom_tight;
uniform sampler2D u_bloom_wide;
uniform float u_exposure;
uniform vec2 u_res;
uniform int u_flip_y;
out vec4 fragColor;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 tonemap_aces(vec3 x) {
    x = max(x * u_exposure, vec3(0.0));
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 uv = (u_flip_y == 1) ? vec2(v_uv.x, 1.0 - v_uv.y) : v_uv;
    vec3 hdr = texture(u_hdr, uv).rgb
             + 0.10 * texture(u_bloom_tight, uv).rgb
             + 0.035 * texture(u_bloom_wide, uv).rgb;

    // Subtle sensor shot noise (Box-Muller approx from two hashes) to prevent 8-bit banding
    vec2 px = uv * u_res;
    float n = (hash12(px) + hash12(px + 17.3) - 1.0) * 0.0022;
    hdr += vec3(n);

    vec3 srgb = pow(tonemap_aces(hdr), vec3(1.0 / 2.2));
    fragColor = vec4(srgb, 1.0);
}
