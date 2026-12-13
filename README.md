# Saturn

Physically grounded animation and visualization of Saturn and its ring system.

## Contents

- [docs/research/saturn-physical-parameters.md](docs/research/saturn-physical-parameters.md) — Sourced physical parameters for Saturn (oblate 1-bar ellipsoid, mass/GM, rotation period, axial tilt, orbital ring-opening geometry, ring & gap radii, optical depths, thicknesses, optical/rendering properties, and major moons).
- [scripts/ring_views.py](scripts/ring_views.py) — Ray-casting script that projects Saturn and the PDS ring boundaries into `diagrams/` from a camera at the synchronous ("Saturn-stationary") orbit radius (`r = 111,600 km`), at `h = 1 km` and `h = 1,000 km` above the ring plane.
- [scripts/lit_saturn.py](scripts/lit_saturn.py) — Economical physically-grounded ray-cast renderer for Saturn and its rings (2026-12-13 epoch, `B_sun = -8.7°`), generating lit/unlit views, a 4096×2048 equirectangular panorama, and the 50 mm hero shot.
- [scripts/build_viewer.py](scripts/build_viewer.py) — Builds the self-contained interactive WebGL camera viewer in `viewer/saturn_viewer.html` (pan, pitch, roll, 35 mm focal length, and live camera JSON export).

## Generating the diagrams and viewer

```bash
python3 -m venv .venv
.venv/bin/pip install matplotlib numpy pillow
.venv/bin/python scripts/ring_views.py
.venv/bin/python scripts/lit_saturn.py
.venv/bin/python scripts/build_viewer.py
```

This writes `diagrams/fig1_*.png` through `diagrams/fig12_hero_50mm.png` and `viewer/saturn_viewer.html`.
