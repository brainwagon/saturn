"""Download and prepare primary Cassini PDS ring occultation & HYG star datasets.

Sources:
1. NASA PDS Ring-Moon Systems Node, CORSS_8001 (Rev007E X-band 2.5 km profile):
   RSS_2005_123_X43_E_TAU_10KM.TAB
2. Astronexus HYG Star Database v4.1 (Hipparcos + Yale Bright Star + Gliese)
"""

import csv
import io
from pathlib import Path
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

PDS_TAU_URL = (
    "https://pds-rings.seti.org/holdings/volumes/CORSS_8xxx/CORSS_8001/"
    "data/Rev007/Rev007E/Rev007E_RSS_2005_123_X43_E/RSS_2005_123_X43_E_TAU_10KM.TAB"
)
HYG_URL = "https://raw.githubusercontent.com/astronexus/HYG-Database/main/hyg/CURRENT/hygdata_v41.csv"


def _download(url, dest):
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"Using cached {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest.read_bytes()
    print(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "saturn-renderer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    dest.write_bytes(raw)
    print(f"Saved {dest.name} ({len(raw) / 1e6:.2f} MB)")
    return raw


def build_cassini_ring_lut():
    raw = _download(PDS_TAU_URL, DATA / "RSS_2005_123_X43_E_TAU_10KM.TAB")
    # Columns (1-based in LBL): 1=radius, 2=pole_corr, 3=timing_corr, 7=normal_tau
    arr = np.loadtxt(io.BytesIO(raw), delimiter=",", usecols=(0, 1, 2, 6))
    r_meas = arr[:, 0] + arr[:, 1] + arr[:, 2]
    tau_meas = arr[:, 3]
    order = np.argsort(r_meas)
    r_meas = r_meas[order]
    tau_meas = tau_meas[order]
    print(f"PDS RSS rows: {len(r_meas)}, r=[{r_meas[0]:.1f}, {r_meas[-1]:.1f}] km, "
          f"raw tau=[{np.nanmin(tau_meas):.3f}, {np.nanmax(tau_meas):.3f}]")

    # Resample onto 16,384-texel uniform LUT across [66,000, 146,000] km (~4.88 km/texel)
    r_min, r_max, n_tex = 66_000.0, 146_000.0, 16384
    r = np.linspace(r_min, r_max, n_tex)
    tau = np.interp(r, r_meas, tau_meas, left=0.0, right=0.0)
    tau = np.nan_to_num(tau, nan=0.0, posinf=5.2, neginf=0.0)
    tau = np.clip(tau, 0.0, 5.2)

    # Zero receiver noise (< 0.015) in clear outer/inner regions & known empty gaps
    clear = (
        (r < 74_491.0)
        | ((r > 136_770.0) & (r < 139_826.0))
        | (r > 140_612.0)
    )
    tau[clear & (tau < 0.025)] = 0.0
    tau[tau < 0.012] = 0.0

    # Blend physical D ring (66,900 - 74,491) & F ring (139,826 - 140,612) micron-dust
    # components where X-band radio occultation has negligible sensitivity.
    in_d = (r >= 66_900.0) & (r < 74_491.0)
    tau[in_d] = np.maximum(tau[in_d], 6e-4)
    for r0 in (67_580.0, 71_710.0):
        tau += 2.2e-3 * np.exp(-((r - r0) / 55.0) ** 2)

    in_f = (r >= 139_826.0) & (r < 140_612.0)
    f_core = 0.015 + 0.14 * np.exp(-((r - 140_224.0) / 45.0) ** 2)
    tau[in_f] = np.maximum(tau[in_f], f_core[in_f])

    # Regional albedo, dust fraction, wake amplitude, and Cassini VIMS/ISS-calibrated RGB
    albedo = np.zeros_like(r)
    dust = np.zeros_like(r)
    wake = np.zeros_like(r)
    rgb = np.zeros((n_tex, 3), dtype=np.float64)

    # D ring
    albedo[in_d], dust[in_d], rgb[in_d] = 0.25, 1.0, [0.72, 0.74, 0.80]

    # C ring (74,491 - 91,975): charcoal-slate troughs, slightly brighter plateaus/ringlets
    in_c = (r >= 74_491.0) & (r < 91_975.0)
    c_dense = np.clip((tau[in_c] - 0.07) / 0.25, 0.0, 1.0)
    albedo[in_c] = 0.19 + 0.08 * c_dense
    rgb[in_c] = np.stack([
        0.54 + 0.08 * c_dense,
        0.55 + 0.07 * c_dense,
        0.57 + 0.05 * c_dense,
    ], axis=-1)

    # B ring (91,975 - 117,570): cleanest warm ivory/cream on dense ringlets, ochre in troughs
    in_b = (r >= 91_975.0) & (r < 117_570.0)
    b_dense = np.clip((tau[in_b] - 0.8) / 2.8, 0.0, 1.0)
    albedo[in_b] = 0.48 + 0.12 * b_dense
    wake[in_b] = 0.06
    ivory = np.array([0.98, 0.93, 0.81])
    ochre = np.array([0.89, 0.80, 0.65])
    rgb[in_b] = ochre + b_dense[:, None] * (ivory - ochre)

    # Cassini Division (117,570 - 122,050)
    in_cd = (r >= 117_570.0) & (r < 122_050.0)
    cd_dense = np.clip(tau[in_cd] / 0.35, 0.0, 1.0)
    albedo[in_cd] = 0.26 + 0.14 * cd_dense
    rgb[in_cd] = np.stack([
        0.64 + 0.12 * cd_dense,
        0.63 + 0.11 * cd_dense,
        0.62 + 0.08 * cd_dense,
    ], axis=-1)

    # A ring (122,050 - 136,770)
    in_a = (r >= 122_050.0) & (r < 136_770.0)
    a_dense = np.clip((tau[in_a] - 0.3) / 0.55, 0.0, 1.0)
    albedo[in_a] = 0.45 + 0.07 * a_dense
    wake[in_a] = 0.09
    rgb[in_a] = np.stack([
        0.89 + 0.04 * a_dense,
        0.82 + 0.04 * a_dense,
        0.70 + 0.04 * a_dense,
    ], axis=-1)

    # Encke Gap dusty ringlet
    in_enc = (r >= 133_540.0) & (r < 133_630.0) & (tau > 0.005)
    dust[in_enc] = 0.85

    # F ring
    albedo[in_f], dust[in_f], rgb[in_f] = 0.58, 0.85, [0.92, 0.90, 0.88]

    props = np.stack([tau, albedo, dust, wake], axis=-1).astype(np.float32)
    color = np.concatenate([rgb, np.ones((n_tex, 1))], axis=-1).astype(np.float32)

    out = DATA / "cassini_rss_ring_lut.npz"
    np.savez(out, r_min=np.float32(r_min), r_max=np.float32(r_max), props=props, color=color)

    for label, lo, hi in [
        ("C ring", 74_491, 91_975),
        ("B ring", 91_975, 117_570),
        ("Cassini Div", 117_570, 122_050),
        ("A ring", 122_050, 136_770),
    ]:
        m = (r >= lo) & (r < hi)
        print(f"  {label:12s}: tau min={tau[m].min():.3f}, median={np.median(tau[m]):.3f}, max={tau[m].max():.3f}")
    print(f"Wrote {out}")


def build_hyg_stars():
    raw = _download(HYG_URL, DATA / "hygdata_v41.csv")
    rarad, decrad, mag, ci = [], [], [], []
    text = raw.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        try:
            sid = int(row["id"])
            m = float(row["mag"])
        except (ValueError, KeyError):
            continue
        if sid <= 0 or m > 7.0:
            continue
        try:
            ra = float(row["rarad"])
            dec = float(row["decrad"])
        except ValueError:
            continue
        try:
            bv = float(row["ci"]) if row["ci"] != "" else 0.6
        except ValueError:
            bv = 0.6
        rarad.append(ra)
        decrad.append(dec)
        mag.append(m)
        ci.append(bv)

    out = DATA / "hyg_stars_mag7.npz"
    np.savez(
        out,
        rarad=np.array(rarad, dtype=np.float32),
        decrad=np.array(decrad, dtype=np.float32),
        mag=np.array(mag, dtype=np.float32),
        ci=np.array(ci, dtype=np.float32),
    )
    print(f"Wrote {out} ({len(mag)} stars, mag <= 7.0)")


if __name__ == "__main__":
    build_cassini_ring_lut()
    build_hyg_stars()
