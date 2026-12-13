# Saturn

Physically grounded animation and visualization of Saturn and its ring system.

- **Live Interactive Viewer (GitHub Pages):** <https://brainwagon.github.io/saturn/>

## Contents

- [docs/research/saturn-physical-parameters.md](docs/research/saturn-physical-parameters.md) — Sourced physical parameters for Saturn (oblate 1-bar ellipsoid, mass/GM, rotation period, axial tilt, orbital ring-opening geometry, ring & gap radii, optical depths, thicknesses, optical/rendering properties, and major moons).
- [scripts/ring_views.py](scripts/ring_views.py) — Ray-casting script that projects Saturn and the PDS ring boundaries into `diagrams/` from a camera at the synchronous ("Saturn-stationary") orbit radius (`r = 111,600 km`), at `h = 1 km` and `h = 1,000 km` above the ring plane.
- [scripts/lit_saturn.py](scripts/lit_saturn.py) — CPU reference ray-cast renderer (2026-12-13 epoch, `B_sun = -8.7°`) with modular [scripts/atmosphere.py](scripts/atmosphere.py) and [scripts/rings.py](scripts/rings.py).
- [scripts/fetch_data.py](scripts/fetch_data.py) — Downloads and processes NASA PDS Cassini RSS ring optical depth (`CORSS_8001`, 16,384-texel LUT) and the HYG v4.1 star catalog (`mag <= 7.0`, 15,598 stars) into `data/`.
- [scripts/precompute_gi.py](scripts/precompute_gi.py) — Precomputes a physically integrated 2D (`180 × 90`) ring-shine global-illumination irradiance table on Saturn (`data/ring_shine_gi.npz`).
- [scripts/gpu_saturn.py](scripts/gpu_saturn.py) + `shaders/` — Headless `moderngl` (EGL) GLSL 330 GPU renderer & `ffmpeg` 1080p60 exporter (~9.8 ms/frame at 1920×1080 `ssaa=2` on an RTX 4060). Supports `--mode hero|overview|night|panorama|animate|ice_close|ring_dive|ring_crossing`.
- [scripts/build_viewer.py](scripts/build_viewer.py) — Builds the self-contained live WebGL2 3D ray-casting viewer in `viewer/saturn_viewer.html` and `docs/index.html` (embeds the Cassini RSS ring LUT, ring-shine GI map, and HYG stars to run the full GPU shader interactively at 60 fps with pan/pitch/roll, 3D orbit controls, two-tier instanced 3D ice boulders near the ring plane, time animation, and live camera JSON export).

## Generating data, GPU renders, video, and viewer

```bash
python3 -m venv .venv
.venv/bin/pip install matplotlib numpy pillow moderngl
.venv/bin/python scripts/fetch_data.py
.venv/bin/python scripts/precompute_gi.py
.venv/bin/python scripts/gpu_saturn.py --mode hero
.venv/bin/python scripts/gpu_saturn.py --mode panorama
.venv/bin/python scripts/gpu_saturn.py --mode animate --seconds 6 --fps 60
.venv/bin/python scripts/build_viewer.py
```
