#version 330 core
in vec3 v_color;
out vec4 fragColor;

void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    float psf = exp(-3.8 * r2);
    fragColor = vec4(v_color * psf, 1.0);
}
