#version 330 core
in vec2 v_uv;
uniform sampler2D u_src;
uniform vec2 u_dir;
uniform float u_sigma;
uniform vec2 u_texel;
uniform float u_threshold;
out vec4 fragColor;

void main() {
    int rad = int(ceil(3.0 * u_sigma));
    float inv2s2 = 0.5 / (u_sigma * u_sigma);
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        float fi = float(i);
        float w = exp(-(fi * fi) * inv2s2);
        vec2 uv = clamp(v_uv + fi * u_dir * u_texel, 0.0, 1.0);
        vec3 s = texture(u_src, uv).rgb;
        if (u_threshold > 0.0) {
            s = max(s - vec3(u_threshold), vec3(0.0));
        }
        acc += w * s;
        wsum += w;
    }
    fragColor = vec4(acc / wsum, 1.0);
}
