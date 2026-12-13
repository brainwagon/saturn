"""Build a self-contained live WebGL2 3D ray-casting viewer (viewer/saturn_viewer.html).

Embeds:
- Real Cassini RSS ring optical depth LUT (8,192 texels, float16 RGBA)
- Precomputed 2D ring-shine GI irradiance map (180 x 90, float16 RGBA)
- Real HYG/Hipparcos celestial starfield in Saturn's Dec 2026 frame (mag <= 6.5)

Runs the full physical GLSL ray-caster, 24-step atmospheric limb ray-march,
2-scale HDR optical bloom, and ACES Filmic tone mapping live on the GPU.
"""

import base64
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_HTML = ROOT / "viewer" / "saturn_viewer.html"
OUT_HTML.parent.mkdir(exist_ok=True)
DOCS_HTML = ROOT / "docs" / "index.html"
DOCS_HTML.parent.mkdir(exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_saturn import _saturn_star_directions  # noqa: E402


def _b64_f16(arr):
    """Convert float array to base64-encoded IEEE-754 float16 (uint16 bit pattern)."""
    return base64.b64encode(arr.astype(np.float16).view(np.uint16).tobytes()).decode("ascii")


def _b64_f32(arr):
    return base64.b64encode(arr.astype(np.float32).tobytes()).decode("ascii")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Saturn Live GPU Ray-Caster — WebGL2</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0b0c10; color: #e6e8ec;
    font-family: system-ui, -apple-system, sans-serif;
    display: flex; flex-direction: column; align-items: center;
    min-height: 100vh; padding: 12px; gap: 10px;
  }
  header {
    width: 100%; max-width: 1180px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px;
  }
  h1 { font-size: 16px; font-weight: 600; color: #f2e3c2; }
  .sub { font-size: 12px; color: #9aa0aa; }
  .frame-wrap {
    width: 100%; max-width: 1180px; aspect-ratio: 16 / 9;
    position: relative; border: 1px solid #2b2f3a; border-radius: 6px;
    overflow: hidden; background: #000; cursor: grab;
  }
  .frame-wrap:active { cursor: grabbing; }
  canvas { width: 100%; height: 100%; display: block; }
  .hud {
    position: absolute; top: 10px; left: 12px; pointer-events: none;
    background: rgba(0, 0, 0, 0.62); padding: 7px 10px; border-radius: 4px;
    font-size: 11.5px; font-variant-numeric: tabular-nums; line-height: 1.48;
    border: 1px solid rgba(255,255,255,0.12);
  }
  .err-banner {
    display: none; position: absolute; inset: 16px; padding: 16px;
    background: rgba(80, 12, 12, 0.92); color: #ffd7d7; border: 1px solid #ff6b6b;
    border-radius: 6px; font-family: ui-monospace, monospace; font-size: 12px;
    white-space: pre-wrap; overflow: auto;
  }
  .crosshair {
    position: absolute; left: 50%; top: 50%; width: 14px; height: 14px;
    margin: -7px 0 0 -7px; pointer-events: none; opacity: 0.35;
  }
  .crosshair::before, .crosshair::after { content: ""; position: absolute; background: #ff5c5c; }
  .crosshair::before { left: 6px; top: 0; width: 1px; height: 14px; }
  .crosshair::after { top: 6px; left: 0; height: 1px; width: 14px; }
  .panel {
    width: 100%; max-width: 1180px;
    background: #14161d; padding: 10px 12px; border-radius: 6px;
    border: 1px solid #262a35; display: flex; flex-direction: column; gap: 9px;
    font-size: 12.5px;
  }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 8px 14px;
  }
  .ctrl {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    background: #101218; padding: 5px 8px; border-radius: 4px; border: 1px solid #212530;
  }
  .ctrl span.lbl { color: #b5bcc8; min-width: 78px; font-size: 12px; }
  .ctrl input[type="range"] { flex: 1; min-width: 80px; accent-color: #e0b45c; }
  .ctrl input[type="number"] {
    width: 76px; background: #0b0c10; color: #e6e8ec; border: 1px solid #2f3545;
    border-radius: 3px; padding: 2px 5px; font-size: 12px; font-variant-numeric: tabular-nums;
  }
  button {
    background: #222736; color: #e6e8ec; border: 1px solid #384056;
    padding: 5px 10px; border-radius: 4px; cursor: pointer; font-size: 12px;
  }
  button:hover { background: #2d3448; }
  button.primary { background: #4a3d22; border-color: #b58d3d; color: #f7e8c8; }
  button.primary:hover { background: #5e4e2b; }
  button.active { background: #264a3b; border-color: #4db88a; color: #d8fff0; }
  select {
    background: #222736; color: #e6e8ec; border: 1px solid #384056;
    padding: 4px 8px; border-radius: 4px; font-size: 12px;
  }
  .export-hdr {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: #9aa0aa;
  }
  textarea {
    width: 100%; height: 122px; background: #0b0c10; color: #d8dee9;
    border: 1px solid #2b2f3a; border-radius: 4px; padding: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
    resize: vertical;
  }
</style>
</head>
<body>
<header>
  <h1>Saturn Live GPU Ray-Caster (Cassini RSS Rings · 2-Layer Atmosphere · GI · HYG Stars)</h1>
  <div class="sub">Drag to pan · Scroll to zoom · WASD/Arrows steer · R/F or PgUp/PgDn height · Q/E roll · Space play</div>
</header>

<div class="frame-wrap" id="wrap">
  <canvas id="gl"></canvas>
  <div class="crosshair"></div>
  <div class="hud" id="hud"></div>
  <div class="err-banner" id="err"></div>
</div>

<div class="panel">
  <div class="row">
    <button class="primary" data-preset="hero" onclick="applyPreset('hero')">Hero (50 mm)</button>
    <button data-preset="overview" onclick="applyPreset('overview')">Overview (Cassini)</button>
    <button data-preset="night" onclick="applyPreset('night')">Night / Stars</button>
    <button data-preset="unlit" onclick="applyPreset('unlit')">Unlit North Face</button>
    <button data-preset="close" onclick="applyPreset('close')">Close B-Ring (1 km)</button>
    <button data-preset="inside" onclick="applyPreset('inside')">Inside B-Ring (−35 m)</button>
    <button data-preset="above" onclick="applyPreset('above')">Above B-Ring (+35 m)</button>
    <button onclick="crossPlane()">Cross Plane (N ↔ S)</button>
    <button onclick="setHeight(10000)">+10k</button>
    <button onclick="setHeight(1000)">+1k</button>
    <button onclick="setHeight(0.1)">+100m</button>
    <button onclick="setHeight(0)">0m</button>
    <button onclick="setHeight(-0.1)">−100m</button>
    <button onclick="setHeight(-1000)">−1k</button>
    <button onclick="setHeight(-10000)">−10k</button>
    <button onclick="setVal('roll', wrap180(S.roll + 180))">Flip 180°</button>
    <button id="playBtn" onclick="togglePlay()">Play Orbit/Shear</button>
    <select id="speedSel" onchange="S.speed = parseFloat(this.value)">
      <option value="100">100× time</option>
      <option value="1000" selected>1000× time</option>
      <option value="3600">3600× time</option>
    </select>
    <button onclick="S.tSec = 0; requestRender(true)">Reset Time</button>
    <button id="ssaaBtn" onclick="cycleAA()">AA: 64× Prog</button>
  </div>

  <div class="grid">
    <div class="ctrl">
      <span class="lbl">Radius (km)</span>
      <input id="r_km" type="range" min="70000" max="500000" step="500" value="111600">
      <input id="r_km_num" type="number" min="62000" max="1500000" step="500" value="111600">
    </div>
    <div class="ctrl">
      <span class="lbl">Orbit θ (°)</span>
      <input id="theta" type="range" min="-180" max="180" step="0.5" value="90">
      <input id="theta_num" type="number" min="-180" max="180" step="0.5" value="90">
    </div>
    <div class="ctrl">
      <span class="lbl">Height h (km)</span>
      <input id="h_km" type="range" min="-100" max="100" step="0.2" value="-76">
      <input id="h_km_num" type="number" min="-500000" max="500000" step="any" value="-10000">
    </div>
    <div class="ctrl">
      <span class="lbl">Roll (°)</span>
      <input id="roll" type="range" min="-180" max="180" step="1" value="-10">
      <input id="roll_num" type="number" min="-180" max="180" step="1" value="-10">
    </div>
    <div class="ctrl">
      <span class="lbl">Lens (mm)</span>
      <input id="fl" type="range" min="14" max="105" step="1" value="50">
      <input id="fl_num" type="number" min="10" max="200" step="1" value="50">
    </div>
    <div class="ctrl">
      <span class="lbl">Sun B☉ (°)</span>
      <input id="bsun" type="range" min="-26.73" max="26.73" step="0.1" value="-8.7">
      <input id="bsun_num" type="number" min="-26.73" max="26.73" step="0.1" value="-8.7">
    </div>
    <div class="ctrl">
      <span class="lbl">Exposure</span>
      <input id="exp" type="range" min="0.4" max="2.5" step="0.02" value="1.04">
      <input id="exp_num" type="number" min="0.1" max="5.0" step="0.05" value="1.04">
    </div>
    <div class="ctrl">
      <span class="lbl">Stars Gain</span>
      <input id="stars" type="range" min="0.0" max="1.5" step="0.01" value="0.015">
      <input id="stars_num" type="number" min="0.0" max="5.0" step="0.01" value="0.015">
    </div>
  </div>

  <div class="export-hdr">
    <span>Live camera state (copy &amp; paste back for 1080p60/4K ffmpeg export)</span>
    <button onclick="copyState(this)">Copy JSON</button>
  </div>
  <textarea id="cam_json" readonly spellcheck="false"></textarea>
</div>

<script>
const RING_PROPS_B64 = "__RING_PROPS_B64__";
const RING_COLOR_B64 = "__RING_COLOR_B64__";
const RING_GI_B64 = "__RING_GI_B64__";
const STARS_B64 = "__STARS_B64__";
const R_MIN = __R_MIN__;
const R_MAX = __R_MAX__;
const N_RING_TEX = __N_RING_TEX__;
const N_STARS = __N_STARS__;

function b64ToU16(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Uint16Array(bytes.buffer);
}
function b64ToF32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

const canvas = document.getElementById("gl");
const errBox = document.getElementById("err");
const hud = document.getElementById("hud");
const camJson = document.getElementById("cam_json");

function showError(msg) {
  errBox.style.display = "block";
  errBox.textContent = msg;
}

const gl = canvas.getContext("webgl2", { antialias: false, powerPreference: "high-performance" });
if (!gl) {
  showError("WebGL2 is required for the live GPU ray-caster.");
  throw new Error("No WebGL2");
}
const extCBF = gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
if (!extCBF) {
  showError("EXT_color_buffer_float / EXT_color_buffer_half_float is required for HDR rendering.");
  throw new Error("No float FBO");
}

let gpuName = "WebGL2 GPU";
const dbgExt = gl.getExtension("WEBGL_debug_renderer_info");
if (dbgExt) gpuName = gl.getParameter(dbgExt.UNMASKED_RENDERER_WEBGL) || gpuName;

const VS_FULL = `#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
  vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  v_uv = pos;
  gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}`;

const VS_STARS = `#version 300 es
precision highp float;
in vec3 in_dir;
in float in_mag;
in float in_ci;
uniform vec3 u_fwd;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec2 u_half_tan;
uniform float u_star_exposure;
out vec3 v_color;

vec3 bv_to_rgb(float bv) {
  float t = clamp((bv + 0.4) / 2.4, 0.0, 1.0);
  vec3 hot = vec3(0.66, 0.78, 1.00);
  vec3 mid = vec3(1.00, 0.97, 0.93);
  vec3 cool = vec3(1.00, 0.68, 0.42);
  return t < 0.42 ? mix(hot, mid, t / 0.42) : mix(mid, cool, (t - 0.42) / 0.58);
}

void main() {
  float z = dot(in_dir, u_fwd);
  if (z <= 0.02) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    v_color = vec3(0.0);
    return;
  }
  float x = dot(in_dir, u_right) / (z * u_half_tan.x);
  float y = dot(in_dir, u_up) / (z * u_half_tan.y);
  gl_Position = vec4(x, y, 0.0, 1.0);
  gl_PointSize = clamp(2.0 + 0.65 * max(4.2 - in_mag, 0.0), 1.5, 5.5);
  float flux = u_star_exposure * pow(10.0, -0.4 * (in_mag - 1.5));
  v_color = bv_to_rgb(in_ci) * flux;
}`;

const FS_STARS = `#version 300 es
precision highp float;
in vec3 v_color;
out vec4 fragColor;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(p, p);
  if (r2 > 1.0) discard;
  fragColor = vec4(v_color * exp(-3.8 * r2), 1.0);
}`;

const FS_RAY = `#version 300 es
precision highp float;
precision highp int;
in vec2 v_uv;

uniform vec3 u_cam_pos;
uniform vec3 u_fwd;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec2 u_half_tan;
uniform vec3 u_sun_dir;
uniform float u_time;
uniform int u_samples;
uniform vec2 u_jitter;
uniform int u_near_boulders;
uniform vec2 u_res;
uniform float u_r_min;
uniform float u_r_max;
uniform vec2 u_wake_phase;
uniform vec3 u_e_rad;
uniform vec3 u_e_pro;
uniform float u_r_cam_km;
uniform float u_omega0;

uniform sampler2D u_ring_props;
uniform sampler2D u_ring_color;
uniform sampler2D u_ring_shine_gi;
uniform sampler2D u_star_bg;

out vec4 fragColor;

const float A_EQ = 60268.0;
const float B_POL = 54364.0;
const float GM_SAT = 37931206.0;
const float PI = 3.141592653589793;
const float INF = 1e20;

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
  float tot = 0.0, amp = 1.0, freq = 1.0, norm = 0.0;
  for (int i = 0; i < 4; ++i) {
    if (i >= octaves) break;
    tot += amp * value_noise_3d(p * freq);
    norm += amp; amp *= 0.5; freq *= 2.1;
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
  vec2 i = floor(p), f = fract(p);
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
    props = vec4(0.0); col = vec3(0.0); return;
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
    vec4 rp; vec3 rc;
    sample_ring_lut(r_sh + offsets[i] * dr_sun, 0.35 * dr_sun, rp, rc);
    acc += weights[i] * exp(-rp.x / sin_b);
  }
  return acc;
}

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

  float clat = cos(lat_rad), slat = sin(lat_rad);
  vec3 sp = vec3(clat * cos(lon_sheared), clat * sin(lon_sheared), slat);

  float warp = fbm3(vec3(sp.x * 3.2, sp.y * 3.2, sp.z * 22.0), 3);
  float kh_wave = exp(-pow((abs(lat_deg) - 15.0) / 5.5, 2.0))
                * sin(18.0 * lon_sheared + 2.5 * warp);
  float lat_w = lat_deg + 1.6 * warp + 0.9 * kh_wave;
  float hex_mask = exp(-pow((lat_deg - 76.0) / 3.5, 2.0));
  lat_w += 1.1 * hex_mask * cos(6.0 * lon_rad);

  float lw = radians(lat_w);
  float bands = 0.095 * cos(7.5 * lw) + 0.058 * sin(16.0 * lw + 0.4)
              + 0.044 * cos(34.0 * lw) + 0.030 * sin(72.0 * lw + 0.8) + 0.018 * cos(135.0 * lw);
  float eq_zone = 0.095 * exp(-pow(lat_w / 11.5, 2.0));
  float eq_ribbon = -0.045 * exp(-pow(lat_w / 2.2, 2.0));
  float neb_seb = -0.115 * (exp(-pow((lat_w - 17.5) / 4.2, 2.0)) + exp(-pow((lat_w + 17.5) / 4.2, 2.0)));
  float trop_zone = 0.050 * (exp(-pow((lat_w - 26.5) / 4.0, 2.0)) + exp(-pow((lat_w + 26.5) / 4.0, 2.0)));
  float polar_dark = -0.22 * clamp((abs(lat_w) - 58.0) / 32.0, 0.0, 1.0);

  float clouds_deep = fbm3(vec3(sp.x * 3.8 + 1.4 * warp, sp.y * 3.8 - 1.4 * warp, sp.z * 58.0), 4);
  float lum_deep = 0.67 + bands + eq_zone + eq_ribbon + neb_seb + trop_zone + polar_dark + 0.060 * clouds_deep;

  float c1, c2, c3;
  float s_shift = degrees(omega_shear * u_time);
  lum_deep += storm_oval(lat_deg, lon_rad, -13.5, 48.0 + s_shift, 2.6, 5.5, c1)
            + storm_oval(lat_deg, lon_rad,  21.5, 38.0 + s_shift, 2.8, 6.0, c2)
            + storm_oval(lat_deg, lon_rad, -36.0, 12.0 + s_shift, 3.2, 7.0, c3);

  float warm = 0.5 + 0.5 * tanh(3.0 * (bands + eq_zone + neb_seb + trop_zone));
  vec3 deep_rgb = clamp(vec3(
    lum_deep * (0.99 - 0.03 * warm),
    lum_deep * (0.78 + 0.06 * warm),
    lum_deep * (0.45 + 0.10 * warm)
  ), 0.0, 1.0);

  vec3 p_cir = p_world - view_dir * 45.0;
  float lon_cir = atan(p_cir.y, p_cir.x) + omega_shear * (u_time + 18000.0);
  float lat_cir = atan(p_cir.z, length(p_cir.xy));
  vec3 sp_c = vec3(cos(lat_cir) * cos(lon_cir), cos(lat_cir) * sin(lon_cir), sin(lat_cir));
  float fil = fbm3(vec3(sp_c.x * 7.5 + 1.1 * clouds_deep, sp_c.y * 7.5 - 1.1 * clouds_deep, sp_c.z * 165.0), 3);
  float mic = fbm3(vec3(sp_c.x * 16.0, sp_c.y * 16.0, sp_c.z * 290.0), 2);
  float cirrus_alpha = clamp((0.45 * fil + 0.25 * mic + 0.18), 0.0, 1.0) * 0.42;
  vec3 cirrus_rgb = vec3(0.95, 0.87, 0.70) * (0.85 + 0.12 * fil + 0.20 * max(c1, max(c2, c3)));

  vec3 rgb = mix(deep_rgb, cirrus_rgb, cirrus_alpha);
  float winter_n = clamp((lat_w - 42.0) / 48.0, 0.0, 1.0) * 0.14;
  return clamp(rgb + vec3(-0.55, -0.10, 0.95) * winter_n, 0.0, 1.0);
}

vec3 shade_planet_atmosphere(vec3 p_pl, vec3 n_pl, vec3 view_dir, vec3 sun_dir, float ring_trans) {
  float dot_s = dot(n_pl, sun_dir);
  float mu0 = clamp(dot_s, 0.0, 1.0);
  float mu_v = clamp(-dot(n_pl, view_dir), 1e-4, 1.0);
  vec3 pl_rgb = saturn_atmosphere_color(p_pl, view_dir);

  float k_min = 0.80;
  float lit_deck = (mu0 > 0.0) ? (pow(mu0, k_min) * pow(max(mu_v, 0.22), k_min - 1.0)) : 0.0;

  float cos_sc = clamp(dot(view_dir, sun_dir), -1.0, 1.0);
  float p_ray = 0.75 * (1.0 + cos_sc * cos_sc);
  float g = 0.58;
  float p_mie = 0.25 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_sc, 1.5);
  float phase_limb = 0.55 * p_ray + 0.45 * min(p_mie, 2.2);

  float sun_soft = clamp((dot_s + 0.06) / 1.06, 0.0, 1.0);
  float haze = 0.13 * pow(1.0 - mu_v, 3.8) * phase_limb * pow(sun_soft, 0.7) * (0.3 + 0.7 * ring_trans);
  vec3 haze_rgb = vec3(0.78, 0.84, 0.94);

  float lat_rad = atan(p_pl.z, length(p_pl.xy));
  float lon_rel = atan(p_pl.y, p_pl.x) - atan(sun_dir.y, sun_dir.x);
  vec3 gi = texture(u_ring_shine_gi, vec2(lon_rel / (2.0 * PI) + 0.5, lat_rad / PI + 0.5)).rgb;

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
  vec4 rp; vec3 rgb_r;
  sample_ring_lut(r_rp, dr_km, rp, rgb_r);
  float tau_r = rp.x;
  if (tau_r <= 0.0) return vec4(0.0);

  float alb_r = rp.y;
  float dust_r = rp.z;
  float wake_amp = rp.w;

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

  float omega_k = sqrt(GM_SAT / (r_rp * r_rp * r_rp));
  float az_rp = atan(p_r.y, p_r.x) - omega_k * u_time;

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

  float az_view = atan(d_r.y, d_r.x);
  float phi_rel = az_view - az_rp - radians(22.0);
  float wake_factor = 1.0 + wake_amp * cos(2.0 * phi_rel);
  float phase_factor = mix(phase_ice, phase_dust, dust_r) * wake_factor;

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
    pshine += 0.20 * max(dot(u_tr, n_s), 0.0) * max(dot(n_s, sun_dir), 0.0) * (A_EQ * A_EQ / max(d2, 1.0));
  }
  float planetshine = 0.085 * pshine * (1.0 - exp(-1.4 * tau_r));
  vec3 pl_shine_rgb = vec3(1.0, 0.84, 0.58);

  vec3 rad = rgb_r * (1.55 * scat * phase_factor * in_sun_soft) + (rgb_r * pl_shine_rgb) * planetshine;
  float alpha_full = 1.0 - exp(-tau_r / mu);
  if (tau_los_override >= 0.0) {
    float alpha = 1.0 - exp(-tau_r * tau_los_override);
    float alpha_frac = clamp(alpha / max(alpha_full, 1e-4), 0.0, 1.0);
    rad *= alpha_frac;
    return vec4(rad, alpha);
  }
  return vec4(rad, alpha_full);
}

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
    vec4 rg = shade_rings(p_rp, d, t_rp, u_sun_dir, u_cam_pos.z, shadow_penumbra(p_rp, u_sun_dir), -1.0, lit_blend);
    if (u_near_boulders == 1) rg *= mix(0.20, 1.0, smoothstep(0.20, 0.90, t_rp));
    col = rg.rgb + (1.0 - rg.a) * col;
  }

  if (hit_halo) {
    float r_out = A_EQ + 420.0;
    float half_chord = sqrt(max(r_out * r_out - b2, 0.0) / qa);
    vec4 halo = march_limb_atmosphere(u_cam_pos, d, max(t_closest - half_chord, 1e-3), t_closest + half_chord, u_sun_dir);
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
      vec4 rg = shade_rings(p_rp, d, t_med, u_sun_dir, u_cam_pos.z, shadow_penumbra(p_rp, u_sun_dir), path_over_mu, lit_blend);
      rg *= mix(0.20, 1.0, smoothstep(0.20, 0.90, t_exit_slab));
      col = rg.rgb + (1.0 - rg.a) * col;
    }
  } else {
    bool rp_fg = has_rp && (t_rp < t_pl) && (!rp_bg);
    if (rp_fg) {
      vec3 p_rp = u_cam_pos + t_rp * d;
      vec4 rg = shade_rings(p_rp, d, t_rp, u_sun_dir, u_cam_pos.z, shadow_penumbra(p_rp, u_sun_dir), -1.0, lit_blend);
      col = rg.rgb + (1.0 - rg.a) * col;
    }
  }
  return col;
}

void main() {
  const vec2 HALTON4[4] = vec2[4](
    vec2(0.500000, 0.333333), vec2(0.250000, 0.666667),
    vec2(0.750000, 0.111111), vec2(0.125000, 0.444444)
  );
  int n_samp = clamp(u_samples, 1, 4);
  vec2 px_uv = 1.0 / u_res;
  vec2 cp = hash22(gl_FragCoord.xy);
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 4; ++i) {
    if (i >= n_samp) break;
    vec2 jit = (n_samp == 1) ? (fract(u_jitter + cp) - 0.5) : (fract(HALTON4[i] + cp) - 0.5);
    vec2 uv = v_uv + jit * px_uv;
    vec2 ndc = uv * 2.0 - 1.0;
    vec3 d = normalize(u_fwd + ndc.x * u_half_tan.x * u_right + ndc.y * u_half_tan.y * u_up);
    acc += trace_ray(d);
  }
  fragColor = vec4(acc / float(n_samp), 1.0);
}`;

const VS_BOULDERS = `#version 300 es
precision highp float;
in vec3 in_pos;
in vec3 in_normal;
in vec3 in_inst_pos;
in vec4 in_inst_props;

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
out vec3 v_to_cam;
out float v_vis_view;

float hash1(float n) { return fract(sin(n) * 43758.5453123); }

mat3 rot_axis(vec3 axis, float ang) {
  float c = cos(ang), s = sin(ang), oc = 1.0 - c;
  return mat3(
    oc*axis.x*axis.x + c,           oc*axis.x*axis.y - axis.z*s,  oc*axis.x*axis.z + axis.y*s,
    oc*axis.x*axis.y + axis.z*s,    oc*axis.y*axis.y + c,         oc*axis.y*axis.z - axis.x*s,
    oc*axis.x*axis.z - axis.y*s,    oc*axis.y*axis.z + axis.x*s,  oc*axis.z*axis.z + c
  );
}

void main() {
  if (in_inst_props.x < u_min_radius) { gl_Position = vec4(2.0); return; }

  float raw_x = in_inst_pos.x * u_box_xy - u_phase_x;
  float dx_tile = mod(raw_x + 0.5 * u_box_xy, u_box_xy) - 0.5 * u_box_xy;
  float dx_m = dx_tile + u_offset_xy.x;
  float raw_y = in_inst_pos.y * u_box_xy - u_phase_y - 1.5 * u_omega0 * dx_m * u_time;
  float dy_tile = mod(raw_y + 0.5 * u_box_xy, u_box_xy) - 0.5 * u_box_xy;
  float dy_m = dy_tile + u_offset_xy.y;
  float z_m = in_inst_pos.z;

  float r_km = u_r_cam_km + dx_m * 0.001;
  if (r_km < u_r_min || r_km > u_r_max) { gl_Position = vec4(2.0); return; }
  float u = (r_km - u_r_min) / (u_r_max - u_r_min);
  float tau = texture(u_ring_props, vec2(u, 0.5)).x;
  if (in_inst_props.w > clamp(tau / 2.2, 0.0, 1.0) || tau < 0.02) { gl_Position = vec4(2.0); return; }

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
  if (vis_view < 0.08) { gl_Position = vec4(2.0); return; }

  float lod_in = (u_fade_in.y > u_fade_in.x) ? smoothstep(u_fade_in.x, u_fade_in.y, dist_m) : 1.0;
  float lod_out = 1.0 - smoothstep(u_fade_out.x, u_fade_out.y, dist_m);
  float lod = lod_in * lod_out * smoothstep(0.08, 0.35, vis_view);
  if (lod <= 0.005 || cz_center < -radius * 2.5 || dist_m > u_fade_out.y + 10.0) { gl_Position = vec4(2.0); return; }

  float seed = in_inst_props.y;
  vec3 stretch = vec3(0.72 + 0.55*hash1(seed+1.3), 0.72 + 0.55*hash1(seed+2.7), 0.65 + 0.50*hash1(seed+4.1));
  vec3 axis = normalize(vec3(hash1(seed+5.1)-0.5, hash1(seed+7.3)-0.5, hash1(seed+9.7)-0.5) + vec3(0.001,0.002,0.003));
  mat3 R = rot_axis(axis, hash1(seed+11.1)*6.283185 + in_inst_props.z*u_time);

  vec3 local_pos = R * (in_pos * stretch * (radius * lod));
  vec3 v_rel = center_rel + local_pos;
  float cx = dot(v_rel, u_right), cy = dot(v_rel, u_up), cz = dot(v_rel, u_fwd);
  const float NEAR = 0.5, FAR = 6500.0;
  float clip_z = ((FAR + NEAR) * cz - 2.0 * FAR * NEAR) / (FAR - NEAR);
  vec2 jit_ndc = (u_jitter - 0.5) * (2.0 / max(u_res, vec2(1.0)));

  gl_Position = vec4(cx / u_half_tan.x + jit_ndc.x * cz, cy / u_half_tan.y + jit_ndc.y * cz, clip_z, max(cz, 0.05));
  v_world_n = normalize(R * (in_normal / stretch));
  v_obj_pos = in_pos * stretch;
  v_ring_col = texture(u_ring_color, vec2(u, 0.5)).rgb;
  v_tau_ring = tau;
  v_z_m = z_m;
  v_r_km = r_km;
  v_seed = seed;
  v_to_cam = -center_rel / max(dist_m, 1e-3);
  v_vis_view = vis_view;
}`;

const FS_BOULDERS = `#version 300 es
precision highp float;
in vec3 v_world_n;
in vec3 v_obj_pos;
in vec3 v_ring_col;
in float v_tau_ring;
in float v_z_m;
in float v_r_km;
in float v_seed;
in vec3 v_to_cam;
in float v_vis_view;

uniform vec3 u_sun_dir;
uniform vec3 u_e_rad;
uniform vec3 u_cam_pos;
out vec4 fragColor;

const float A_EQ = 60268.0, B_POL = 54364.0;

float hash3(vec3 p) {
  uvec3 ip = uvec3(ivec3(floor(p)));
  uint n = ip.x * 374761393u + ip.y * 668265263u + ip.z * 2147483647u;
  n = (n ^ (n >> 13u)) * 1274126177u;
  n = n ^ (n >> 16u);
  return float(n & 0x00FFFFFFu) / 16777216.0;
}
float vnoise(vec3 p) {
  vec3 i = floor(p), f = fract(p), u = f*f*f*(f*(f*6.0-15.0)+10.0);
  return 2.0 * mix(
    mix(mix(hash3(i+vec3(0,0,0)), hash3(i+vec3(1,0,0)), u.x), mix(hash3(i+vec3(0,1,0)), hash3(i+vec3(1,1,0)), u.x), u.y),
    mix(mix(hash3(i+vec3(0,0,1)), hash3(i+vec3(1,0,1)), u.x), mix(hash3(i+vec3(0,1,1)), hash3(i+vec3(1,1,1)), u.x), u.y), u.z
  ) - 1.0;
}
float shadow_penumbra(vec3 orig, vec3 d) {
  float k = A_EQ / B_POL;
  vec3 o = vec3(orig.x, orig.y, orig.z * k), e = vec3(d.x, d.y, d.z * k);
  float qa = dot(e, e), qb = 2.0 * dot(o, e), tc = -qb / (2.0 * qa);
  if (tc <= 0.0) return 1.0;
  float bp = sqrt(max(dot(o, o) - (qb*qb)/(4.0*qa), 0.0));
  float w = max(tc, 1.0) * 4.89e-4;
  float u = clamp((bp - (A_EQ - w)) / (2.0 * w), 0.0, 1.0);
  return u * u * (3.0 - 2.0 * u);
}

void main() {
  vec3 n = normalize(v_world_n);
  vec3 np = v_obj_pos * 4.5 + vec3(v_seed * 0.13);
  float e = 0.08, f0 = vnoise(np) + 0.45 * vnoise(np * 2.3);
  vec3 grad = vec3(
    (vnoise(np+vec3(e,0,0)) + 0.45*vnoise((np+vec3(e,0,0))*2.3)) - f0,
    (vnoise(np+vec3(0,e,0)) + 0.45*vnoise((np+vec3(0,e,0))*2.3)) - f0,
    (vnoise(np+vec3(0,0,e)) + 0.45*vnoise((np+vec3(0,0,e))*2.3)) - f0
  ) / e;
  n = normalize(n - 0.16 * (grad - n * dot(grad, n)));

  vec3 view_dir = normalize(v_to_cam);
  float ndotl = max(dot(n, u_sun_dir), 0.0);
  float ndotv = max(dot(n, view_dir), 0.05);
  float wrap = max((dot(n, u_sun_dir) + 0.12) / 1.12, 0.0);
  float rough_diff = mix(ndotl, wrap * 0.72, 0.25);
  vec3 h_vec = normalize(u_sun_dir + view_dir);
  float frost_spec = 0.14 * pow(max(dot(n, h_vec), 0.0), 14.0) * ndotl;
  float rim = 0.08 * pow(1.0 - ndotv, 3.0) * wrap;

  float in_sun = shadow_penumbra(u_cam_pos, u_sun_dir);
  float sun_sign = (u_sun_dir.z < 0.0) ? -1.0 : 1.0;
  float depth_sun = 0.5 * (1.0 - tanh(clamp((sun_sign * v_z_m) / 6.5, -10.0, 10.0)));
  float mu0_eff = max(abs(u_sun_dir.z), 0.15);
  float tau_sun = 0.42 * v_tau_ring * depth_sun / mu0_eff;
  float self_atten = exp(-tau_sun);

  float fwd_phase = pow(max(dot(-view_dir, u_sun_dir), 0.0), 2.0);
  float wrap_sss = max((dot(n, u_sun_dir) + 0.55) / 1.55, 0.0);
  float ice_sss = (0.28 * wrap_sss + 0.24 * fwd_phase * (0.45 + 0.55 * pow(1.0 - ndotv, 1.8))) * in_sun * self_atten;

  float sun_facing = max(dot(-u_e_rad, u_sun_dir), 0.0);
  float sat_hem = max(dot(n, -u_e_rad) * 0.5 + 0.5, 0.0);
  float pl_shine = 0.075 * (0.2 + 0.8 * sun_facing) * pow(A_EQ / max(v_r_km, A_EQ), 2.0) * sat_hem;
  float lit_sheet = exp(-1.1 * v_tau_ring * depth_sun);
  float hemi_ring = 0.65 + 0.35 * dot(n, vec3(0.0, 0.0, -sun_sign));
  float ice_bounce = 0.38 * in_sun * (0.04 + 0.96 * lit_sheet) * hemi_ring;

  vec3 albedo = v_ring_col * (0.88 + 0.12 * f0);
  vec3 lit = albedo * (1.95 * (rough_diff + frost_spec + rim) * in_sun * self_atten + ice_sss + ice_bounce)
           + albedo * vec3(1.0, 0.84, 0.58) * pl_shine;
  fragColor = vec4(lit, 1.0);
}`;

const FS_ACCUM = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_prev;
uniform sampler2D u_curr;
uniform int u_count;
out vec4 fragColor;
void main() {
  vec3 curr = texture(u_curr, v_uv).rgb;
  if (u_count <= 0) {
    fragColor = vec4(curr, 1.0);
  } else {
    vec3 prev = texture(u_prev, v_uv).rgb;
    fragColor = vec4(mix(prev, curr, 1.0 / float(u_count + 1)), 1.0);
  }
}`;

const FS_BLUR = `#version 300 es
precision highp float;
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
    if (u_threshold > 0.0) s = max(s - vec3(u_threshold), vec3(0.0));
    acc += w * s;
    wsum += w;
  }
  fragColor = vec4(acc / wsum, 1.0);
}`;

const FS_POST = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_hdr;
uniform sampler2D u_bloom_tight;
uniform sampler2D u_bloom_wide;
uniform float u_exposure;
uniform vec2 u_res;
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
  vec3 hdr = texture(u_hdr, v_uv).rgb
           + 0.10 * texture(u_bloom_tight, v_uv).rgb
           + 0.035 * texture(u_bloom_wide, v_uv).rgb;
  vec2 px = v_uv * u_res;
  hdr += vec3((hash12(px) + hash12(px + 17.3) - 1.0) * 0.0022);
  fragColor = vec4(pow(tonemap_aces(hdr), vec3(1.0 / 2.2)), 1.0);
}`;

function compileShader(type, src, label) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(label + " compile error:\\n" + gl.getShaderInfoLog(s));
  }
  return s;
}
function linkProg(vsSrc, fsSrc, label) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc, label + " VS"));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc, label + " FS"));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(label + " link error:\\n" + gl.getProgramInfoLog(p));
  }
  return p;
}

let progStars, progRay, progBoulders, progAccum, progBlur, progPost;
try {
  progStars = linkProg(VS_STARS, FS_STARS, "Stars");
  progRay = linkProg(VS_FULL, FS_RAY, "RayCast");
  progBoulders = linkProg(VS_BOULDERS, FS_BOULDERS, "Boulders");
  progAccum = linkProg(VS_FULL, FS_ACCUM, "Accum");
  progBlur = linkProg(VS_FULL, FS_BLUR, "BloomBlur");
  progPost = linkProg(VS_FULL, FS_POST, "PostACES");
} catch (e) {
  showError(e.message);
  throw e;
}

function makeTex2DF16(w, h, dataU16, repeatX, mipmap = false) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, dataU16);
  if (mipmap) {
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  } else {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  }
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, repeatX ? gl.REPEAT : gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

const texProps = makeTex2DF16(N_RING_TEX, 1, b64ToU16(RING_PROPS_B64), false, true);
const texColor = makeTex2DF16(N_RING_TEX, 1, b64ToU16(RING_COLOR_B64), false, true);
const texGI = makeTex2DF16(180, 90, b64ToU16(RING_GI_B64), true, false);

const starData = b64ToF32(STARS_B64);
const vaoStars = gl.createVertexArray();
gl.bindVertexArray(vaoStars);
const vboStars = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, vboStars);
gl.bufferData(gl.ARRAY_BUFFER, starData, gl.STATIC_DRAW);
const locDir = gl.getAttribLocation(progStars, "in_dir");
const locMag = gl.getAttribLocation(progStars, "in_mag");
const locCi = gl.getAttribLocation(progStars, "in_ci");
gl.enableVertexAttribArray(locDir);
gl.vertexAttribPointer(locDir, 3, gl.FLOAT, false, 20, 0);
gl.enableVertexAttribArray(locMag);
gl.vertexAttribPointer(locMag, 1, gl.FLOAT, false, 20, 12);
gl.enableVertexAttribArray(locCi);
gl.vertexAttribPointer(locCi, 1, gl.FLOAT, false, 20, 16);

const vaoEmpty = gl.createVertexArray();

// Build 1-level displaced icosphere + 16,000 instanced ice blocks directly in JS
function buildBoulderBuffers(nInst = 16000) {
  const phi = (1 + Math.sqrt(5)) * 0.5;
  let verts = [
    [-1,phi,0],[1,phi,0],[-1,-phi,0],[1,-phi,0],
    [0,-1,phi],[0,1,phi],[0,-1,-phi],[0,1,-phi],
    [phi,0,-1],[phi,0,1],[-phi,0,-1],[-phi,0,1]
  ].map(norm);
  let faces = [
    [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
    [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
    [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
    [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]
  ];
  const midCache = new Map();
  const mid = (a, b) => {
    const k = a < b ? `${a}_${b}` : `${b}_${a}`;
    if (midCache.has(k)) return midCache.get(k);
    const m = norm([verts[a][0]+verts[b][0], verts[a][1]+verts[b][1], verts[a][2]+verts[b][2]]);
    const idx = verts.length; verts.push(m); midCache.set(k, idx); return idx;
  };
  const nf = [];
  for (const [a, b, c] of faces) {
    const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
    nf.push([a,ab,ca],[b,bc,ab],[c,ca,bc],[ab,bc,ca]);
  }
  faces = nf;
  verts = verts.map(v => {
    const d = 1 + 0.16*Math.sin(3.7*v[0]+1.9*v[1]-2.3*v[2]) + 0.10*Math.cos(6.1*v[1]+5.3*v[2]+0.7) + 0.06*Math.sin(11.3*v[0]-8.7*v[2]+2.1);
    return [v[0]*d, v[1]*d, v[2]*d];
  });
  const normals = verts.map(() => [0, 0, 0]);
  for (const [a, b, c] of faces) {
    const e1 = [verts[b][0]-verts[a][0], verts[b][1]-verts[a][1], verts[b][2]-verts[a][2]];
    const e2 = [verts[c][0]-verts[a][0], verts[c][1]-verts[a][1], verts[c][2]-verts[a][2]];
    const fn = cross(e1, e2);
    for (const i of [a, b, c]) { normals[i][0]+=fn[0]; normals[i][1]+=fn[1]; normals[i][2]+=fn[2]; }
  }
  const vArr = new Float32Array(verts.length * 6);
  for (let i = 0; i < verts.length; i++) {
    const nn = norm(normals[i]);
    vArr.set([...verts[i], ...nn], i * 6);
  }
  const iArr = new Uint16Array(faces.flat());

  // Deterministic PRNG (Mulberry32)
  let s = 20261213;
  const rnd = () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const randn = () => Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-7))) * Math.cos(6.283185 * rnd());

  const instPos = new Float32Array(nInst * 3);
  const instProps = new Float32Array(nInst * 4);
  for (let i = 0; i < nInst; i++) {
    instPos[i*3] = rnd();
    instPos[i*3+1] = rnd();
    instPos[i*3+2] = Math.max(-16, Math.min(16, randn() * 5.5));
    const rad = Math.min(7.5, 0.25 * Math.pow(1.0 - rnd() * 0.9995, -1 / 1.9));
    instProps[i*4] = rad;
    instProps[i*4+1] = rnd() * 1000;
    instProps[i*4+2] = 0.05 + rnd() * 0.30;
    instProps[i*4+3] = rnd();
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vboM = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vboM);
  gl.bufferData(gl.ARRAY_BUFFER, vArr, gl.STATIC_DRAW);
  const lPos = gl.getAttribLocation(progBoulders, "in_pos");
  const lNrm = gl.getAttribLocation(progBoulders, "in_normal");
  gl.enableVertexAttribArray(lPos); gl.vertexAttribPointer(lPos, 3, gl.FLOAT, false, 24, 0);
  gl.enableVertexAttribArray(lNrm); gl.vertexAttribPointer(lNrm, 3, gl.FLOAT, false, 24, 12);

  const iboM = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, iboM);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, iArr, gl.STATIC_DRAW);

  const vboIP = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vboIP);
  gl.bufferData(gl.ARRAY_BUFFER, instPos, gl.STATIC_DRAW);
  const lIP = gl.getAttribLocation(progBoulders, "in_inst_pos");
  gl.enableVertexAttribArray(lIP); gl.vertexAttribPointer(lIP, 3, gl.FLOAT, false, 12, 0);
  gl.vertexAttribDivisor(lIP, 1);

  const vboIPr = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vboIPr);
  gl.bufferData(gl.ARRAY_BUFFER, instProps, gl.STATIC_DRAW);
  const lIPr = gl.getAttribLocation(progBoulders, "in_inst_props");
  gl.enableVertexAttribArray(lIPr); gl.vertexAttribPointer(lIPr, 4, gl.FLOAT, false, 16, 0);
  gl.vertexAttribDivisor(lIPr, 1);

  gl.bindVertexArray(null);
  return { vao, idxCount: iArr.length, nInst };
}
const boulders = buildBoulderBuffers(16000);

function makeFBO(w, h, withDepth = false) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  let depthRb = null;
  if (withDepth) {
    depthRb = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
  }
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    throw new Error("HDR Framebuffer incomplete");
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { tex, fbo, depthRb, w, h };
}

let fboStars, fboHdr, fboAccum0, fboAccum1, fboBTmp, fboBTight, fboBWide;
let accumCount = 0, accumIdx = 0;

function halton(idx, base) {
  let f = 1, r = 0, i = idx;
  while (i > 0) { f /= base; r += f * (i % base); i = Math.floor(i / base); }
  return r;
}
const HALTON64 = Array.from({ length: 64 }, (_, i) => [halton(i + 1, 2), halton(i + 1, 3)]);

function resize() {
  const r = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const w = Math.max(320, Math.round(r.width * dpr));
  const h = Math.max(180, Math.round(r.height * dpr));
  if (canvas.width === w && canvas.height === h && fboHdr) return;
  canvas.width = w;
  canvas.height = h;
  const bw = Math.max(160, w >> 1), bh = Math.max(90, h >> 1);
  [fboStars, fboHdr, fboAccum0, fboAccum1, fboBTmp, fboBTight, fboBWide].forEach(f => {
    if (f) { gl.deleteTexture(f.tex); if (f.depthRb) gl.deleteRenderbuffer(f.depthRb); gl.deleteFramebuffer(f.fbo); }
  });
  try {
    fboStars = makeFBO(w, h);
    fboHdr = makeFBO(w, h, true);
    fboAccum0 = makeFBO(w, h);
    fboAccum1 = makeFBO(w, h);
    fboBTmp = makeFBO(bw, bh);
    fboBTight = makeFBO(bw, bh);
    fboBWide = makeFBO(bw, bh);
  } catch (e) {
    showError(e.message);
  }
  requestRender(true);
}
window.addEventListener("resize", resize);

const S = {
  r_km: 111600, theta: 90, h_km: -10000,
  yaw: -33.24, pitch: 12.93, roll: -10, fl: 50,
  bsun: -8.7, exp: 1.04, stars: 0.015,
  tSec: 0, playing: false, speed: 1000, aaMode: "prog64"
};

const PRESETS = {
  hero:     { r_km: 111600, theta: 90,  h_km: -10000,  yaw: -33.24, pitch: 12.93, roll: -10, fl: 50, bsun: -8.7, exp: 1.04, stars: 0.015 },
  overview: { r_km: 403325, theta: 118, h_km: -162955, yaw: 0.0,    pitch: 22.0,  roll: 0,   fl: 42, bsun: -8.7, exp: 1.04, stars: 0.015 },
  night:    { r_km: 125000, theta: 128, h_km: -14000,  yaw: -12.0,  pitch: 5.0,   roll: -6,  fl: 35, bsun: -8.7, exp: 1.45, stars: 0.65  },
  unlit:    { r_km: 403325, theta: 118, h_km: 162955,  yaw: 0.0,    pitch: -22.0, roll: 0,   fl: 42, bsun: -8.7, exp: 1.15, stars: 0.02  },
  close:    { r_km: 111600, theta: 90,  h_km: -1.0,    yaw: -45.74, pitch: 8.0,   roll: -10, fl: 40, bsun: -8.7, exp: 1.04, stars: 0.015 },
  inside:   { r_km: 111600, theta: 90,  h_km: -0.035,  yaw: -36.0,  pitch: 8.0,   roll: -8,  fl: 35, bsun: -8.7, exp: 1.04, stars: 0.015 },
  above:    { r_km: 111600, theta: 90,  h_km: 0.035,   yaw: -38.0,  pitch: -8.0,  roll: -6,  fl: 35, bsun: -8.7, exp: 1.04, stars: 0.015 },
};

const H_SCALE = 200.0;
const H_MAX_LOG = Math.log10(170000 * H_SCALE + 1);
function sliderToH(s) {
  if (Math.abs(s) < 0.05) return 0.0;
  const h = Math.sign(s) * (Math.pow(10, (Math.abs(s) / 100) * H_MAX_LOG) - 1) / H_SCALE;
  return Math.round(h * 10000) / 10000;
}
function hToSlider(h) {
  if (h === 0) return 0;
  return Math.sign(h) * 100 * Math.log10(Math.min(Math.abs(h), 170000) * H_SCALE + 1) / H_MAX_LOG;
}

const CONTROLS = ["r_km", "theta", "h_km", "roll", "fl", "bsun", "exp", "stars"];
function syncInputs() {
  for (const k of CONTROLS) {
    const sl = document.getElementById(k), nm = document.getElementById(k + "_num");
    if (k === "h_km") {
      if (sl) sl.value = hToSlider(S.h_km);
      if (nm) nm.value = Math.round(S.h_km * 10000) / 10000;
    } else {
      if (sl) sl.value = S[k];
      if (nm) nm.value = S[k];
    }
  }
}
for (const k of CONTROLS) {
  const sl = document.getElementById(k), nm = document.getElementById(k + "_num");
  if (k === "h_km") {
    sl.addEventListener("input", () => {
      S.h_km = sliderToH(parseFloat(sl.value));
      nm.value = S.h_km;
      requestRender(true);
    });
    nm.addEventListener("change", () => {
      let v = parseFloat(nm.value);
      if (isNaN(v)) v = -10000;
      S.h_km = Math.max(-500000, Math.min(500000, v));
      sl.value = hToSlider(S.h_km);
      nm.value = S.h_km;
      requestRender(true);
    });
  } else {
    sl.addEventListener("input", () => { S[k] = parseFloat(sl.value); nm.value = sl.value; requestRender(true); });
    nm.addEventListener("change", () => { S[k] = parseFloat(nm.value); sl.value = nm.value; requestRender(true); });
  }
}
function setHeight(h) { S.h_km = h; syncInputs(); requestRender(true); }
function crossPlane() {
  S.h_km = -S.h_km;
  S.pitch = -S.pitch;
  syncInputs();
  requestRender(true);
}
function setVal(k, v) { S[k] = v; syncInputs(); requestRender(true); }
function wrap180(a) { return ((a + 180) % 360 + 360) % 360 - 180; }
function applyPreset(name) {
  Object.assign(S, PRESETS[name]);
  document.querySelectorAll("[data-preset]").forEach(b => b.classList.toggle("primary", b.dataset.preset === name));
  syncInputs();
  requestRender(true);
}
function togglePlay() {
  S.playing = !S.playing;
  const b = document.getElementById("playBtn");
  b.textContent = S.playing ? "Pause" : "Play Orbit/Shear";
  b.classList.toggle("active", S.playing);
  if (S.playing) { lastT = performance.now(); loop(); } else requestRender(true);
}
function cycleAA() {
  const order = ["prog64", "1x", "4x"];
  S.aaMode = order[(order.indexOf(S.aaMode) + 1) % 3];
  const labels = { prog64: "AA: 64× Prog", "1x": "AA: 1×", "4x": "AA: 4×" };
  document.getElementById("ssaaBtn").textContent = labels[S.aaMode];
  requestRender(true);
}

function norm(v) { const L = Math.hypot(v[0], v[1], v[2]); return [v[0]/L, v[1]/L, v[2]/L]; }
function cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }

let fpsSmooth = 60, rafScheduled = false, accumRaf = null;

function requestRender(allowRefine) {
  accumCount = 0;
  cancelAnimationFrame(accumRaf);
  if (!rafScheduled) {
    rafScheduled = true;
    requestAnimationFrame(() => {
      rafScheduled = false;
      const samples = (S.aaMode === "4x") ? 4 : 1;
      drawFrame(samples, allowRefine && S.aaMode === "prog64" && !S.playing);
      if (allowRefine && S.aaMode === "prog64" && !S.playing) {
        accumRaf = requestAnimationFrame(stepAccum);
      }
    });
  }
}

function stepAccum() {
  if (S.playing || S.aaMode !== "prog64" || accumCount >= 64) return;
  drawFrame(1, true);
  if (accumCount < 64) accumRaf = requestAnimationFrame(stepAccum);
}

let lastT = performance.now();
function loop() {
  if (!S.playing) return;
  const now = performance.now();
  const dt = Math.min((now - lastT) / 1000, 0.1);
  lastT = now;
  S.tSec += dt * S.speed;
  accumCount = 0;
  drawFrame(S.aaMode === "4x" ? 4 : 1, false);
  requestAnimationFrame(loop);
}

function drawFrame(samples, doAccum) {
  if (!fboHdr) return;
  const t0 = performance.now();
  const w = canvas.width, h = canvas.height;

  const th = S.theta * Math.PI / 180;
  const camPos = [S.r_km * Math.cos(th), S.r_km * Math.sin(th), S.h_km];
  const inward = [-Math.cos(th), -Math.sin(th), 0];
  const prograde = [-Math.sin(th), Math.cos(th), 0];
  const upZ = [0, 0, 1];

  const y = S.yaw * Math.PI / 180, p = S.pitch * Math.PI / 180, r = S.roll * Math.PI / 180;
  const fwd = norm([
    Math.cos(p)*Math.cos(y)*inward[0] + Math.cos(p)*Math.sin(y)*prograde[0],
    Math.cos(p)*Math.cos(y)*inward[1] + Math.cos(p)*Math.sin(y)*prograde[1],
    Math.sin(p)
  ]);
  const right0 = norm(cross(fwd, upZ));
  const up0 = cross(right0, fwd);
  const cr = Math.cos(r), sr = Math.sin(r);
  const right = [cr*right0[0] + sr*up0[0], cr*right0[1] + sr*up0[1], cr*right0[2] + sr*up0[2]];
  const up = [-sr*right0[0] + cr*up0[0], -sr*right0[1] + cr*up0[1], -sr*right0[2] + cr*up0[2]];
  const tx = 18.0 / S.fl, ty = 10.125 / S.fl;
  const se = S.bsun * Math.PI / 180;
  const sunDir = [Math.cos(se), 0.0, Math.sin(se)];

  const jitter = doAccum ? HALTON64[accumCount % 64] : [0.5, 0.5];

  // 1. Stars pass -> fboStars (only recompute on sample 0 or when not accumulating)
  if (!doAccum || accumCount === 0) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboStars.fbo);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(progStars);
    gl.uniform3fv(gl.getUniformLocation(progStars, "u_fwd"), fwd);
    gl.uniform3fv(gl.getUniformLocation(progStars, "u_right"), right);
    gl.uniform3fv(gl.getUniformLocation(progStars, "u_up"), up);
    gl.uniform2f(gl.getUniformLocation(progStars, "u_half_tan"), tx, ty);
    gl.uniform1f(gl.getUniformLocation(progStars, "u_star_exposure"), S.stars);
    gl.bindVertexArray(vaoStars);
    gl.drawArrays(gl.POINTS, 0, N_STARS);
    gl.disable(gl.BLEND);
  }

  const nearBoulders = Math.abs(S.h_km) < 4.0 ? 1 : 0;
  const eRad = [Math.cos(th), Math.sin(th), 0];
  const ePro = [-Math.sin(th), Math.cos(th), 0];
  const omega0 = Math.sqrt(37931206.0 / Math.pow(Math.max(S.r_km, 60268.0), 3));
  const wakePhaseX = ((S.r_km % 32.0) + 32.0) % 32.0;
  const wakePhaseY = (((S.r_km * th) % 32.0) + 32.0) % 32.0;

  // 2. Ray-cast Saturn & rings -> fboHdr
  gl.bindFramebuffer(gl.FRAMEBUFFER, fboHdr.fbo);
  gl.viewport(0, 0, w, h);
  gl.clearColor(0, 0, 0, 1);
  gl.clearDepth(1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(progRay);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texProps);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, texColor);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texGI);
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, fboStars.tex);
  gl.uniform1i(gl.getUniformLocation(progRay, "u_ring_props"), 0);
  gl.uniform1i(gl.getUniformLocation(progRay, "u_ring_color"), 1);
  gl.uniform1i(gl.getUniformLocation(progRay, "u_ring_shine_gi"), 2);
  gl.uniform1i(gl.getUniformLocation(progRay, "u_star_bg"), 3);
  gl.uniform3fv(gl.getUniformLocation(progRay, "u_cam_pos"), camPos);
  gl.uniform3fv(gl.getUniformLocation(progRay, "u_fwd"), fwd);
  gl.uniform3fv(gl.getUniformLocation(progRay, "u_right"), right);
  gl.uniform3fv(gl.getUniformLocation(progRay, "u_up"), up);
  gl.uniform2f(gl.getUniformLocation(progRay, "u_half_tan"), tx, ty);
  gl.uniform3fv(gl.getUniformLocation(progRay, "u_sun_dir"), sunDir);
  gl.uniform1f(gl.getUniformLocation(progRay, "u_time"), S.tSec);
  gl.uniform1i(gl.getUniformLocation(progRay, "u_samples"), samples);
  gl.uniform2f(gl.getUniformLocation(progRay, "u_jitter"), jitter[0], jitter[1]);
  gl.uniform1i(gl.getUniformLocation(progRay, "u_near_boulders"), nearBoulders);
  gl.uniform2f(gl.getUniformLocation(progRay, "u_res"), w, h);
  gl.uniform1f(gl.getUniformLocation(progRay, "u_r_min"), R_MIN);
  gl.uniform1f(gl.getUniformLocation(progRay, "u_r_max"), R_MAX);
  gl.uniform2f(gl.getUniformLocation(progRay, "u_wake_phase"), wakePhaseX, wakePhaseY);
  gl.uniform3fv(gl.getUniformLocation(progRay, "u_e_rad"), eRad);
  gl.uniform3fv(gl.getUniformLocation(progRay, "u_e_pro"), ePro);
  gl.uniform1f(gl.getUniformLocation(progRay, "u_r_cam_km"), S.r_km);
  gl.uniform1f(gl.getUniformLocation(progRay, "u_omega0"), omega0);
  gl.bindVertexArray(vaoEmpty);
  gl.drawArrays(gl.TRIANGLES, 0, 3);

  // 2a. Two-tier instanced 3D ice boulders when near/inside the ring plane (|h| < 4.0 km)
  if (nearBoulders === 1) {
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.depthFunc(gl.LEQUAL);
    const hM = S.h_km * 1000.0;

    gl.useProgram(progBoulders);
    gl.uniform3fv(gl.getUniformLocation(progBoulders, "u_e_rad"), eRad);
    gl.uniform3fv(gl.getUniformLocation(progBoulders, "u_e_pro"), ePro);
    gl.uniform3fv(gl.getUniformLocation(progBoulders, "u_fwd"), fwd);
    gl.uniform3fv(gl.getUniformLocation(progBoulders, "u_right"), right);
    gl.uniform3fv(gl.getUniformLocation(progBoulders, "u_up"), up);
    gl.uniform2f(gl.getUniformLocation(progBoulders, "u_half_tan"), tx, ty);
    gl.uniform2f(gl.getUniformLocation(progBoulders, "u_res"), w, h);
    gl.uniform2f(gl.getUniformLocation(progBoulders, "u_jitter"), jitter[0], jitter[1]);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_r_cam_km"), S.r_km);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_h_m"), hM);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_omega0"), omega0);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_time"), S.tSec);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_r_min"), R_MIN);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_r_max"), R_MAX);
    gl.uniform1i(gl.getUniformLocation(progBoulders, "u_ring_props"), 0);
    gl.uniform1i(gl.getUniformLocation(progBoulders, "u_ring_color"), 1);
    gl.uniform3fv(gl.getUniformLocation(progBoulders, "u_sun_dir"), sunDir);
    gl.uniform3fv(gl.getUniformLocation(progBoulders, "u_cam_pos"), camPos);
    gl.bindVertexArray(boulders.vao);

    if (Math.abs(S.h_km) < 1.2) {
      const BOX_XY = 1100.0;
      const phaseX = ((S.r_km * 1000.0) % BOX_XY + BOX_XY) % BOX_XY;
      const phaseY = ((S.r_km * 1000.0 * th) % BOX_XY + BOX_XY) % BOX_XY;
      gl.uniform1f(gl.getUniformLocation(progBoulders, "u_box_xy"), BOX_XY);
      gl.uniform2f(gl.getUniformLocation(progBoulders, "u_offset_xy"), 0.0, 0.0);
      gl.uniform1f(gl.getUniformLocation(progBoulders, "u_phase_x"), phaseX);
      gl.uniform1f(gl.getUniformLocation(progBoulders, "u_phase_y"), phaseY);
      gl.uniform1f(gl.getUniformLocation(progBoulders, "u_min_radius"), 0.0);
      gl.uniform1f(gl.getUniformLocation(progBoulders, "u_rad_scale"), 1.0);
      gl.uniform2f(gl.getUniformLocation(progBoulders, "u_fade_in"), 0.0, 0.0);
      gl.uniform2f(gl.getUniformLocation(progBoulders, "u_fade_out"), 380.0, 540.0);
      gl.drawElementsInstanced(gl.TRIANGLES, boulders.idxCount, gl.UNSIGNED_SHORT, 0, boulders.nInst);
    }

    const tLook = (hM * fwd[2] < -0.02 * Math.abs(hM)) ? Math.max(0.0, Math.min(2400.0, -hM / fwd[2])) : 1100.0;
    const offRad = (fwd[0] * eRad[0] + fwd[1] * eRad[1]) * tLook;
    const offPro = (fwd[0] * ePro[0] + fwd[1] * ePro[1]) * tLook;
    const BOX_FAR = 4800.0;
    const phaseFarX = ((S.r_km * 1000.0 + offRad) % BOX_FAR + BOX_FAR) % BOX_FAR;
    const phaseFarY = ((S.r_km * 1000.0 * th + offPro) % BOX_FAR + BOX_FAR) % BOX_FAR;
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_box_xy"), BOX_FAR);
    gl.uniform2f(gl.getUniformLocation(progBoulders, "u_offset_xy"), offRad, offPro);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_phase_x"), phaseFarX);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_phase_y"), phaseFarY);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_min_radius"), 1.2);
    gl.uniform1f(gl.getUniformLocation(progBoulders, "u_rad_scale"), 1.35);
    gl.uniform2f(gl.getUniformLocation(progBoulders, "u_fade_in"), 340.0, 500.0);
    gl.uniform2f(gl.getUniformLocation(progBoulders, "u_fade_out"), 2400.0, 4200.0);
    gl.drawElementsInstanced(gl.TRIANGLES, boulders.idxCount, gl.UNSIGNED_SHORT, 0, boulders.nInst);

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
  }

  // 2b. Progressive HDR temporal accumulation when idle
  let hdrTex = fboHdr.tex;
  if (doAccum) {
    const prevFbo = accumIdx === 0 ? fboAccum0 : fboAccum1;
    const dstFbo = accumIdx === 0 ? fboAccum1 : fboAccum0;
    gl.bindFramebuffer(gl.FRAMEBUFFER, dstFbo.fbo);
    gl.useProgram(progAccum);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, prevFbo.tex);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, fboHdr.tex);
    gl.uniform1i(gl.getUniformLocation(progAccum, "u_prev"), 0);
    gl.uniform1i(gl.getUniformLocation(progAccum, "u_curr"), 1);
    gl.uniform1i(gl.getUniformLocation(progAccum, "u_count"), accumCount);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    hdrTex = dstFbo.tex;
    accumIdx = 1 - accumIdx;
    accumCount += 1;
  }

  // 3. 2-scale HDR optical bloom (half-res)
  gl.viewport(0, 0, fboBTmp.w, fboBTmp.h);
  gl.useProgram(progBlur);
  gl.uniform2f(gl.getUniformLocation(progBlur, "u_texel"), 1 / fboBTmp.w, 1 / fboBTmp.h);
  for (const [sigma, fboOut] of [[2.5, fboBTight], [16.0, fboBWide]]) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fboBTmp.fbo);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, hdrTex);
    gl.uniform1i(gl.getUniformLocation(progBlur, "u_src"), 0);
    gl.uniform2f(gl.getUniformLocation(progBlur, "u_dir"), 1, 0);
    gl.uniform1f(gl.getUniformLocation(progBlur, "u_sigma"), sigma);
    gl.uniform1f(gl.getUniformLocation(progBlur, "u_threshold"), 0.55);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fboOut.fbo);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, fboBTmp.tex);
    gl.uniform2f(gl.getUniformLocation(progBlur, "u_dir"), 0, 1);
    gl.uniform1f(gl.getUniformLocation(progBlur, "u_threshold"), 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // 4. ACES Filmic -> default framebuffer
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, w, h);
  gl.useProgram(progPost);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, hdrTex);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, fboBTight.tex);
  gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, fboBWide.tex);
  gl.uniform1i(gl.getUniformLocation(progPost, "u_hdr"), 0);
  gl.uniform1i(gl.getUniformLocation(progPost, "u_bloom_tight"), 1);
  gl.uniform1i(gl.getUniformLocation(progPost, "u_bloom_wide"), 2);
  gl.uniform1f(gl.getUniformLocation(progPost, "u_exposure"), S.exp);
  gl.uniform2f(gl.getUniformLocation(progPost, "u_res"), w, h);
  gl.drawArrays(gl.TRIANGLES, 0, 3);

  const ms = performance.now() - t0;
  fpsSmooth = fpsSmooth * 0.85 + Math.min(999, 1000 / Math.max(ms, 0.5)) * 0.15;

  const hDisp = Math.abs(S.h_km) < 1.0 ? `${(S.h_km * 1000).toFixed(1)} m` : `${S.h_km.toFixed(0)} km`;
  const iceBadge = Math.abs(S.h_km) < 1.2 ? " [3D Ice · Near+Mid]" : (nearBoulders ? " [3D Ice · Mid]" : "");
  const aaLabel = doAccum ? `${accumCount}/64× Halton` : `${samples}×`;
  const hfov = (2 * Math.atan(tx) * 180 / Math.PI).toFixed(1);
  const vfov = (2 * Math.atan(ty) * 180 / Math.PI).toFixed(1);
  hud.innerHTML =
    `<b>${gpuName.slice(0, 38)}</b> · ${w}×${h} · ${aaLabel} · ${ms.toFixed(1)} ms<br>` +
    `Pos: r=${S.r_km.toFixed(0)} km, θ=${S.theta.toFixed(1)}°, h=${hDisp}${iceBadge}<br>` +
    `Aim: yaw=${S.yaw.toFixed(2)}°, pitch=${S.pitch >= 0 ? "+" : ""}${S.pitch.toFixed(2)}°, roll=${S.roll.toFixed(0)}°<br>` +
    `Lens: ${S.fl.toFixed(0)} mm (16:9) · FOV ${hfov}°×${vfov}° · Sun B☉=${S.bsun.toFixed(1)}° · t=${(S.tSec/60).toFixed(1)}m`;

  camJson.value = JSON.stringify({
    epoch: "2026-12-13",
    sun_el_deg: +S.bsun.toFixed(2),
    position: {
      r_km: +S.r_km.toFixed(1),
      theta_deg: +S.theta.toFixed(2),
      h_km: Math.abs(S.h_km) < 10 ? +S.h_km.toFixed(4) : +S.h_km.toFixed(1),
      xyz_km: [
        +camPos[0].toFixed(1),
        +camPos[1].toFixed(1),
        Math.abs(camPos[2]) < 10 ? +camPos[2].toFixed(4) : +camPos[2].toFixed(1),
      ],
    },
    orientation: {
      yaw_deg: +S.yaw.toFixed(2),
      pitch_deg: +S.pitch.toFixed(2),
      roll_deg: +S.roll.toFixed(2),
    },
    lens: {
      focal_mm: +S.fl.toFixed(1),
      sensor_mm: [36, 20.25],
      aspect_ratio: "16:9",
      resolution: [1920, 1080],
      hfov_deg: +hfov,
      vfov_deg: +vfov,
    },
    exposure: +S.exp.toFixed(2),
    star_exposure: +S.stars.toFixed(3),
    t_sec: +S.tSec.toFixed(1),
  }, null, 2);
}

function copyState(btn) {
  camJson.select();
  navigator.clipboard?.writeText(camJson.value);
  const orig = btn.textContent;
  btn.textContent = "Copied!";
  setTimeout(() => { btn.textContent = orig; }, 1200);
}

const wrap = document.getElementById("wrap");
let dragging = false, lx = 0, ly = 0;
wrap.addEventListener("mousedown", e => { dragging = true; lx = e.clientX; ly = e.clientY; });
window.addEventListener("mouseup", () => { if (dragging) { dragging = false; requestRender(true); } });
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  const sens = (28.0 / S.fl) * 0.12;
  const dx = (e.clientX - lx) * sens, dy = (e.clientY - ly) * sens;
  const cr = Math.cos(S.roll * Math.PI / 180), sr = Math.sin(S.roll * Math.PI / 180);
  S.yaw = wrap180(S.yaw - (cr * dx - sr * dy));
  S.pitch = Math.max(-85, Math.min(85, S.pitch + (sr * dx + cr * dy)));
  lx = e.clientX; ly = e.clientY;
  requestRender(false);
});
wrap.addEventListener("wheel", e => {
  e.preventDefault();
  S.fl = Math.max(14, Math.min(105, S.fl - Math.sign(e.deltaY) * 2));
  syncInputs();
  requestRender(true);
}, { passive: false });

window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  const step = 2.5 * (28.0 / S.fl);
  if (e.key === "ArrowLeft" || e.key === "a") S.yaw = wrap180(S.yaw - step);
  else if (e.key === "ArrowRight" || e.key === "d") S.yaw = wrap180(S.yaw + step);
  else if (e.key === "ArrowUp" || e.key === "w") S.pitch = Math.min(85, S.pitch + step);
  else if (e.key === "ArrowDown" || e.key === "s") S.pitch = Math.max(-85, S.pitch - step);
  else if (e.key === "q") setVal("roll", wrap180(S.roll - 5));
  else if (e.key === "e") setVal("roll", wrap180(S.roll + 5));
  else if (e.key === "r" || e.key === "PageUp") {
    e.preventDefault();
    const ah = Math.abs(S.h_km);
    const stepH = ah < 0.05 ? 0.005 : (ah < 0.5 ? 0.025 : (ah < 5.0 ? 0.15 : ah * 0.12));
    const nh = Math.round((S.h_km + stepH) * 10000) / 10000;
    setHeight(Math.min(500000, nh));
    return;
  } else if (e.key === "f" || e.key === "PageDown") {
    e.preventDefault();
    const ah = Math.abs(S.h_km);
    const stepH = ah < 0.05 ? 0.005 : (ah < 0.5 ? 0.025 : (ah < 5.0 ? 0.15 : ah * 0.12));
    const nh = Math.round((S.h_km - stepH) * 10000) / 10000;
    setHeight(Math.max(-500000, nh));
    return;
  } else if (e.key === " ") { e.preventDefault(); togglePlay(); return; }
  else return;
  requestRender(true);
});

const initPreset = new URLSearchParams(window.location.search).get("preset");
if (initPreset && PRESETS[initPreset]) {
  Object.assign(S, PRESETS[initPreset]);
  document.querySelectorAll("[data-preset]").forEach(b => b.classList.toggle("primary", b.dataset.preset === initPreset));
}
syncInputs();
resize();
</script>
</body>
</html>
"""


def main():
    lut = np.load(DATA / "cassini_rss_ring_lut.npz")
    props = lut["props"][::2]  # 8192 x 4
    color = lut["color"][::2]  # 8192 x 4
    gi = np.load(DATA / "ring_shine_gi.npz")["irradiance"]  # 90 x 180 x 4

    s_dir, s_mag, s_ci = _saturn_star_directions()
    keep = s_mag <= 6.5
    stars = np.column_stack([s_dir[keep], s_mag[keep], s_ci[keep]]).astype(np.float32)

    html = (
        HTML_TEMPLATE
        .replace("__RING_PROPS_B64__", _b64_f16(props))
        .replace("__RING_COLOR_B64__", _b64_f16(color))
        .replace("__RING_GI_B64__", _b64_f16(gi))
        .replace("__STARS_B64__", _b64_f32(stars))
        .replace("__R_MIN__", str(float(lut["r_min"])))
        .replace("__R_MAX__", str(float(lut["r_max"])))
        .replace("__N_RING_TEX__", str(len(props)))
        .replace("__N_STARS__", str(len(stars)))
    )
    OUT_HTML.write_text(html, encoding="utf-8")
    DOCS_HTML.write_text(html, encoding="utf-8")
    print(
        f"wrote {OUT_HTML} & {DOCS_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB) "
        f"[rings={len(props)}, gi={gi.shape[1]}x{gi.shape[0]}, stars={len(stars)}]"
    )


if __name__ == "__main__":
    main()
