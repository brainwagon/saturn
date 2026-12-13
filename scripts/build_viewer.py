"""Build a self-contained HTML5/WebGL equirectangular panorama viewer.

Embeds diagrams/fig11_panorama_10000km_4096x2048.png as a high-quality JPEG
data URI so viewer/saturn_viewer.html works directly from file:// with no CORS
issues or external dependencies.
"""

import base64
import io
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PANO_PATH = ROOT / "diagrams" / "fig11_panorama_10000km_4096x2048.png"
OUT_HTML = ROOT / "viewer" / "saturn_viewer.html"
OUT_HTML.parent.mkdir(exist_ok=True)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Saturn 10,000 km — Interactive 35mm Camera Viewer</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0b0c10; color: #e6e8ec;
    font-family: system-ui, -apple-system, sans-serif;
    display: flex; flex-direction: column; align-items: center;
    min-height: 100vh; padding: 14px; gap: 10px;
  }
  header {
    width: 100%; max-width: 1120px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    gap: 8px;
  }
  h1 { font-size: 16px; font-weight: 600; color: #f2e3c2; }
  .sub { font-size: 12px; color: #9aa0aa; }
  .frame-wrap {
    width: 100%; max-width: 1120px; aspect-ratio: 16 / 9;
    position: relative; border: 1px solid #2b2f3a; border-radius: 6px;
    overflow: hidden; background: #000; cursor: grab;
  }
  .frame-wrap:active { cursor: grabbing; }
  canvas { width: 100%; height: 100%; display: block; }
  .hud {
    position: absolute; top: 10px; left: 12px; pointer-events: none;
    background: rgba(0, 0, 0, 0.58); padding: 6px 10px; border-radius: 4px;
    font-size: 12px; font-variant-numeric: tabular-nums; line-height: 1.5;
    border: 1px solid rgba(255,255,255,0.12);
  }
  .crosshair {
    position: absolute; left: 50%; top: 50%; width: 14px; height: 14px;
    margin: -7px 0 0 -7px; pointer-events: none; opacity: 0.45;
  }
  .crosshair::before, .crosshair::after {
    content: ""; position: absolute; background: #ff5c5c;
  }
  .crosshair::before { left: 6px; top: 0; width: 1px; height: 14px; }
  .crosshair::after { top: 6px; left: 0; height: 1px; width: 14px; }
  .controls {
    width: 100%; max-width: 1120px;
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    background: #14161d; padding: 10px 12px; border-radius: 6px;
    border: 1px solid #262a35; font-size: 13px;
  }
  button {
    background: #222736; color: #e6e8ec; border: 1px solid #384056;
    padding: 5px 10px; border-radius: 4px; cursor: pointer; font-size: 12px;
  }
  button:hover { background: #2d3448; }
  button.primary { background: #4a3d22; border-color: #b58d3d; color: #f7e8c8; }
  button.primary:hover { background: #5e4e2b; }
  label { display: flex; align-items: center; gap: 6px; margin-left: auto; }
  input[type="range"] { width: 150px; accent-color: #e0b45c; }
  .export-box {
    width: 100%; max-width: 1120px;
    background: #14161d; padding: 10px 12px; border-radius: 6px;
    border: 1px solid #262a35; display: flex; flex-direction: column; gap: 6px;
  }
  .export-hdr {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: #9aa0aa;
  }
  textarea {
    width: 100%; height: 112px; background: #0b0c10; color: #d8dee9;
    border: 1px solid #2b2f3a; border-radius: 4px; padding: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
    resize: vertical;
  }
</style>
</head>
<body>
<header>
  <h1>Saturn Synchronous Orbit (r = 111,600 km, h = −10,000 km) — 2026-12-13</h1>
  <div class="sub">Drag to pan · Scroll to zoom · WASD/Arrows to steer · Q/E to roll</div>
</header>

<div class="frame-wrap" id="wrap">
  <canvas id="gl"></canvas>
  <div class="crosshair"></div>
  <div class="hud" id="hud"></div>
</div>

<div class="controls">
  <button class="primary" onclick="setView(-33.24, 12.93, 50, -10)">Default (50 mm)</button>
  <button onclick="setView(45, 0, 28, 0)">28 mm @ 45°</button>
  <button onclick="setView(0, -6, 28, 0)">Toward Saturn (0°)</button>
  <button onclick="setView(65, 6, 28, 0)">Saturn's Shadow (+65°)</button>
  <button onclick="setView(90, 0, 28, 0)">Prograde (+90°)</button>
  <button onclick="setView(180, 8, 28, 0)">Away (180°)</button>
  <button onclick="toggleRoll()">Flip 180°</button>
  <label>
    Roll: <span id="roll_val">-10°</span>
    <input id="roll" type="range" min="-180" max="180" step="1" value="-10">
  </label>
  <label>
    Lens: <span id="fl_val">50 mm</span>
    <input id="fl" type="range" min="14" max="105" step="1" value="50">
  </label>
</div>

<div class="export-box">
  <div class="export-hdr">
    <span>Camera state (copy &amp; paste back for rendering / refinement)</span>
    <button onclick="copyState(this)">Copy JSON</button>
  </div>
  <textarea id="cam_json" readonly spellcheck="false"></textarea>
</div>

<script>
const PANO_DATA_URL = "__DATA_URL__";

const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl", { antialias: true });
const hud = document.getElementById("hud");
const flSlider = document.getElementById("fl");
const flVal = document.getElementById("fl_val");
const rollSlider = document.getElementById("roll");
const rollVal = document.getElementById("roll_val");
const camJson = document.getElementById("cam_json");

let yawDeg = -33.24;
let pitchDeg = 12.93;
let rollDeg = -10.0;
let focalMm = 50.0;

const VS = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FS = `
precision highp float;
varying vec2 vUv;
uniform sampler2D uPano;
uniform vec3 uFwd;
uniform vec3 uRight;
uniform vec3 uUp;
uniform vec2 uHalfTan;

const float PI = 3.141592653589793;

void main() {
  vec3 d = normalize(uFwd + (vUv.x * 2.0 * uHalfTan.x) * uRight
                          + (vUv.y * 2.0 * uHalfTan.y) * uUp);
  float az = atan(d.y, d.x);
  float el = asin(clamp(d.z, -1.0, 1.0));
  vec2 texUv = vec2(az / (2.0 * PI) + 0.5, el / PI + 0.5);
  gl_FragColor = texture2D(uPano, texUv);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
gl.useProgram(prog);

const buf = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, buf);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(prog, "aPos");
gl.enableVertexAttribArray(loc);
gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

const uFwd = gl.getUniformLocation(prog, "uFwd");
const uRight = gl.getUniformLocation(prog, "uRight");
const uUp = gl.getUniformLocation(prog, "uUp");
const uHalfTan = gl.getUniformLocation(prog, "uHalfTan");

const tex = gl.createTexture();
let texReady = false;
const img = new Image();
img.onload = () => {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  texReady = true;
  draw();
};
img.src = PANO_DATA_URL;

function norm(v) {
  const L = Math.hypot(v[0], v[1], v[2]);
  return [v[0]/L, v[1]/L, v[2]/L];
}
function cross(a, b) {
  return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
}

function resize() {
  const r = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
  gl.viewport(0, 0, canvas.width, canvas.height);
  draw();
}
window.addEventListener("resize", resize);

function draw() {
  if (!texReady) return;
  const y = yawDeg * Math.PI / 180;
  const p = pitchDeg * Math.PI / 180;
  const r = rollDeg * Math.PI / 180;
  const fwd = [Math.cos(p)*Math.cos(y), Math.cos(p)*Math.sin(y), Math.sin(p)];
  const right0 = norm(cross([0, 0, 1], fwd));
  const up0 = cross(fwd, right0);
  const cr = Math.cos(r), sr = Math.sin(r);
  const right = [cr*right0[0] + sr*up0[0], cr*right0[1] + sr*up0[1], cr*right0[2] + sr*up0[2]];
  const up = [-sr*right0[0] + cr*up0[0], -sr*right0[1] + cr*up0[1], -sr*right0[2] + cr*up0[2]];

  const tx = 18.0 / focalMm;
  const ty = 10.125 / focalMm;
  gl.uniform3fv(uFwd, fwd);
  gl.uniform3fv(uRight, right);
  gl.uniform3fv(uUp, up);
  gl.uniform2f(uHalfTan, tx, ty);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  const hfov = (2 * Math.atan(tx) * 180 / Math.PI).toFixed(1);
  const vfov = (2 * Math.atan(ty) * 180 / Math.PI).toFixed(1);
  hud.innerHTML =
    `Yaw: ${yawDeg.toFixed(1)}° (0°=Saturn, +90°=prograde)<br>` +
    `Pitch: ${pitchDeg >= 0 ? "+" : ""}${pitchDeg.toFixed(1)}° · Roll: ${rollDeg >= 0 ? "+" : ""}${rollDeg.toFixed(0)}°<br>` +
    `Lens: ${focalMm.toFixed(0)} mm (16:9) · FOV: ${hfov}° × ${vfov}°`;

  const state = {
    epoch: "2026-12-13",
    sun_el_deg: -8.7,
    position: { r_km: 111600, theta_deg: 90.0, h_km: -10000, xyz_km: [0, 111600, -10000] },
    orientation: {
      yaw_deg: +yawDeg.toFixed(2),
      pitch_deg: +pitchDeg.toFixed(2),
      roll_deg: +rollDeg.toFixed(2),
    },
    lens: {
      focal_mm: +focalMm.toFixed(1),
      sensor_mm: [36, 20.25],
      aspect_ratio: "16:9",
      resolution: [1920, 1080],
      hfov_deg: +hfov,
      vfov_deg: +vfov,
    },
  };
  camJson.value = JSON.stringify(state, null, 2);
}

function copyState(btn) {
  camJson.select();
  navigator.clipboard?.writeText(camJson.value);
  const orig = btn.textContent;
  btn.textContent = "Copied!";
  setTimeout(() => { btn.textContent = orig; }, 1200);
}

function setRoll(deg) {
  rollDeg = ((deg + 180) % 360 + 360) % 360 - 180;
  rollSlider.value = rollDeg;
  rollVal.textContent = `${rollDeg.toFixed(0)}°`;
}

function setView(y, p, f, r = null) {
  yawDeg = y; pitchDeg = p; focalMm = f;
  flSlider.value = f; flVal.textContent = `${f} mm`;
  if (r !== null) setRoll(r);
  draw();
}
function toggleRoll() { setRoll(rollDeg + 180); draw(); }

rollSlider.addEventListener("input", () => {
  setRoll(parseFloat(rollSlider.value));
  draw();
});

flSlider.addEventListener("input", () => {
  focalMm = parseFloat(flSlider.value);
  flVal.textContent = `${focalMm} mm`;
  draw();
});

const wrap = document.getElementById("wrap");
let dragging = false, lx = 0, ly = 0;
wrap.addEventListener("mousedown", e => { dragging = true; lx = e.clientX; ly = e.clientY; });
window.addEventListener("mouseup", () => dragging = false);
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  const sens = (28.0 / focalMm) * 0.14;
  const dx = (e.clientX - lx) * sens;
  const dy = (e.clientY - ly) * sens;
  const r = rollDeg * Math.PI / 180;
  const cr = Math.cos(r), sr = Math.sin(r);
  yawDeg = ((yawDeg - (cr * dx - sr * dy) + 180) % 360 + 360) % 360 - 180;
  pitchDeg = Math.max(-85, Math.min(85, pitchDeg + (sr * dx + cr * dy)));
  lx = e.clientX; ly = e.clientY;
  draw();
});
wrap.addEventListener("wheel", e => {
  e.preventDefault();
  focalMm = Math.max(14, Math.min(105, focalMm - Math.sign(e.deltaY) * 2));
  flSlider.value = focalMm; flVal.textContent = `${focalMm} mm`;
  draw();
}, { passive: false });

window.addEventListener("keydown", e => {
  const step = 2.5 * (28.0 / focalMm);
  if (e.key === "ArrowLeft" || e.key === "a") yawDeg -= step;
  else if (e.key === "ArrowRight" || e.key === "d") yawDeg += step;
  else if (e.key === "ArrowUp" || e.key === "w") pitchDeg = Math.min(85, pitchDeg + step);
  else if (e.key === "ArrowDown" || e.key === "s") pitchDeg = Math.max(-85, pitchDeg - step);
  else if (e.key === "q") setRoll(rollDeg - 5);
  else if (e.key === "e") setRoll(rollDeg + 5);
  else return;
  yawDeg = ((yawDeg + 180) % 360 + 360) % 360 - 180;
  draw();
});

resize();
</script>
</body>
</html>
"""


def main():
    img = Image.open(PANO_PATH).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=94, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    html = HTML_TEMPLATE.replace("__DATA_URL__", f"data:image/jpeg;base64,{b64}")
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
