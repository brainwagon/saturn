# Saturn

Physically grounded animation and visualization of Saturn and its ring system.

## Contents

- [docs/research/saturn-physical-parameters.md](docs/research/saturn-physical-parameters.md) — Sourced physical parameters for Saturn (oblate 1-bar ellipsoid, mass/GM, rotation period, axial tilt, orbital ring-opening geometry, ring & gap radii, optical depths, thicknesses, optical/rendering properties, and major moons).
- [scripts/ring_views.py](scripts/ring_views.py) — Ray-casting script that projects Saturn and the PDS ring boundaries into `diagrams/` from a camera at the synchronous ("Saturn-stationary") orbit radius (`r = 111,600 km`), at `h = 1 km` and `h = 1,000 km` above the ring plane.

## Generating the diagrams

```bash
python3 -m venv .venv
.venv/bin/pip install matplotlib numpy
.venv/bin/python scripts/ring_views.py
```

This writes `fig1_overhead_map.png` through `fig7_28mm_45deg_1000km.png` into `diagrams/`.
