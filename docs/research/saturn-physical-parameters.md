# Saturn and its rings: physical parameters for a realistic rendering

Researched 2026-12-13. Every number has a source tag like **[NSSDC-S]**. The tags are defined in [Sources](#sources) at the end. Values marked **(derived)** I computed from sourced inputs; the formula or inputs are given next to them. Values marked **⚠ unverified** come from secondary summaries and I could not check them against a primary source.

Units: lengths are in km unless stated. **R_S = 60,268 km** (equatorial radius at 1 bar) is the unit "Saturn radii" used throughout. It is the normalisation used by [NSSDC-R]. Note that some gravity and magnetic work uses 60,330 km instead (see §1.3).

---

## 0. Animator's quick-reference table

| Quantity | Value | Source |
|---|---|---|
| Equatorial radius (1 bar) | 60,268 ± 4 km | [JPL-PP], [IAU2015] |
| Polar radius (1 bar) | 54,364 ± 10 km | [HZN], [NAIF-PCK] |
| Flattening (a−b)/a | 0.09796 (polar/equatorial = 0.902) | [NSSDC-S] |
| Volumetric mean radius | 58,232 ± 6 km | [JPL-PP] |
| Mass | 5.6832 × 10²⁶ kg (568.317 ± 0.026 × 10²⁴ kg) | [JPL-PP], [NSSDC-S] |
| GM (planet only) | 37,931,206.234 ± 98 km³ s⁻² | [HZN], [NAIF-GM] |
| Mean density | 687.1 ± 0.2 kg m⁻³ (it would float in water) | [JPL-PP] |
| **Interior rotation period (recommended)** | **10 h 33 m 38 s** (+1 m 52 s / −1 m 19 s) = 38,018 s | [MANK19] |
| IAU System III period (official, used in SPICE/IAU) | 10 h 39 m 22.4 s = 0.444009 d; W = 38.90° + 810.7939024° d⁻¹ | [NAIF-PCK], [HZN] |
| Obliquity (to orbit) | 26.73° | [NSSDC-S], [HZN] |
| North pole (ICRF, J2000) | RA 40.589°, Dec 83.537° (slow drift: −0.036°, −0.004° per century) | [NSSDC-S], [NAIF-PCK] |
| J2 | 16,290.573 ± 0.028 × 10⁻⁶ (ref. radius 60,330 km) | [IESS19] ⚠ via secondary copy of the table |
| Orbit semi-major axis | 9.537 AU = 1.4267 × 10⁹ km (J2000 mean elements) | [NSSDC-S] |
| Orbital period | 29.4475 yr (10,755.70 d sidereal) | [JPL-PP], [NSSDC-S] |
| Main rings (D inner to A outer) | 66,900 to 136,770 km (1.110 to 2.269 R_S) | [PDS-RINGS] |
| Bright rings (C inner to A outer) | 74,491 to 136,770 km (62,280 km wide) | [PDS-RINGS] |
| Main-ring vertical thickness | ~10 m typical (5 to 30 m by region) | [NASA-CAS-RINGS], [NSSDC-R] |
| Ring mass | (1.54 ± 0.49) × 10¹⁹ kg (0.41 Mimas masses) | [IESS19] |
| Ring tilt seen from the Sun / Earth | 0° to ±26.73° / 0° to ±~27.0° | (derived from [HZN]) |
| Last ring-plane crossings | Earth: 2025-03-23. Sun (equinox): 2025-05-06 | (derived from [HZN]) |
| Next solstice | ~2032-04 (Sun 26.73° south of ring plane) | (derived from [HZN]) |
| Geometric albedo | 0.499 [NSSDC-S] / 0.47 [JPL-PP] | see §1.4 |
| Bond albedo | 0.342 | [NSSDC-S] |

---

## 1. The planet

### 1.1 Shape and size

| Parameter | Value | Source |
|---|---|---|
| Equatorial radius, 1-bar level | 60,268 ± 4 km | [JPL-PP] (citing [IAU2015]), [NSSDC-S], [HZN] |
| Polar radius, 1-bar level | 54,364 ± 10 km | [HZN], [NSSDC-S]. SPICE triaxial radii (60268, 60268, 54364) [NAIF-PCK] |
| Volumetric mean radius | 58,232 ± 6 km | [JPL-PP], [HZN] |
| Flattening f = (a−b)/a | 0.09796 | [NSSDC-S], [HZN]. Check: (60268−54364)/60268 = 0.09796 (derived) |
| Volume | 8.2713 × 10¹⁴ km³ (763.6 Earths) | [NSSDC-S] |

Saturn is the most oblate planet. Its polar diameter is about 10% smaller than its equatorial diameter, and you can see this by eye in any image.

### 1.2 Mass and gravity

| Parameter | Value | Source |
|---|---|---|
| Mass | 568.317 ± 0.026 × 10²⁴ kg | [JPL-PP] (from Jacobson et al. 2006). [NSSDC-S]: 568.32 × 10²⁴ kg |
| GM, planet | 37,931,206.234 km³ s⁻² (1σ ± 98) | [HZN], [NAIF-GM] (SAT441L solution). [NSSDC-S]: 37.931 × 10⁶ |
| GM, system (planet + moons + rings) | 37,940,584.8418 km³ s⁻² | [JPL-AP], [NAIF-GM] |
| Mean density | 0.6871 ± 0.0002 g cm⁻³ | [JPL-PP]. [NSSDC-S]: 687 kg m⁻³ |
| Gravity, GM/a² (no rotation) | 10.44 m s⁻² | [JPL-PP], [HZN] |
| Effective gravity at the equator (with centrifugal term) | 8.96 m s⁻² | [NSSDC-S] |
| Effective gravity at the pole | 12.14 m s⁻² | [NSSDC-S], [HZN] |
| "Mean" gravity, GM/R_mean² | 11.19 m s⁻² | [NSSDC-S] |
| Escape velocity | 35.5 km s⁻¹ [NSSDC-S]; 36.09 km s⁻¹ [JPL-PP] | Both are computed values with slightly different radius conventions |
| Moment of inertia I/MR² | 0.210 [NSSDC-S]. Models: 0.2181 ± 0.0002 [MIL23] | |

**Discrepancy: equatorial gravity.** JPL's 10.44 m s⁻² is GM/a² and leaves out rotation. NSSDC's 8.96 m s⁻² is the effective value, net of centrifugal acceleration (ω²a ≈ 1.6 m s⁻², derived) and including the J2 term. For anything that "falls" in your scene, use 8.96 m s⁻² at the equator and 12.14 m s⁻² at the pole.

### 1.3 Zonal gravity harmonic J2

| Source | J2 | Reference radius |
|---|---|---|
| [IESS19] Cassini Grand Finale | 16,290.573 ± 0.028 × 10⁻⁶ (also J4 = −935.314, J6 = 86.340 × 10⁻⁶) | 60,330 km ⚠ The numbers come from a secondary reproduction of Iess et al. Table 1. The ring-mass result is verified from the abstract [IESS19]. |
| [NSSDC-S] | 16,298 × 10⁻⁶ | Not stated |

**Unresolved discrepancy.** Rescaling Iess's J2 to a 60,268 km reference gives 16,324 × 10⁻⁶ (derived, J2 ∝ R_ref⁻²). Neither that nor the 60,330 km value matches NSSDC's 16,298. The NSSDC figure probably comes from an older solution or a different normalisation. **Use Iess et al. (2019) with R_ref = 60,330 km.** This does not matter visually. It only matters if you integrate moon or ring orbits including nodal precession.

### 1.4 Rotation

Saturn's magnetic field is almost perfectly aligned with its spin axis, so the radio-period method that works for Jupiter fails. Several rotation periods are therefore in use:

| Period | What it is | Source |
|---|---|---|
| **10 h 39 m 22.4 s** (10.656 h; 810.7939024° d⁻¹; 1.63785 × 10⁻⁴ rad s⁻¹) | IAU "System III", from Voyager kilometric radio emission. Still the official IAU/IAG and SPICE value: W = 38.90° + 810.7939024° d | [NAIF-PCK], [HZN], [NSSDC-S], [JPL-PP] (0.44401 d) |
| **10 h 33 m 38 s** (+1 m 52 s / −1 m 19 s, 5%/95% quantiles) | Bulk interior rotation, from Saturn oscillation modes seen as waves in the C ring ("ring seismology", Cassini VIMS occultations) | [MANK19] abstract |
| **10 h 33 m 34 s ± 55 s** | Interior models fitted to Cassini Grand Finale gravity plus the Voyager-measured polar radius | [MIL19] abstract; adopted again in [MIL23] |
| ~10.7 h | NASA public-outreach rounding of System III | [NASA-FACTS] |

**Why they differ.** The radio periods measured by Voyager and Cassini (SKR) drift with time and do not track the deep interior. Both Cassini-era methods agree at about 10 h 33.6 m, about 6 minutes faster than System III. **For an animation, use 38,018 s (10 h 33 m 38 s):** ω = 0.0094692° s⁻¹ = 0.00039455° per frame at 24 fps (derived). If you need a longitude system that matches published maps or SPICE kernels, use System III instead.

**Clouds do not rotate rigidly.** Zonal winds reach up to 400 m s⁻¹ within 30° of the equator and up to 150 m s⁻¹ poleward of 30° [NSSDC-S]. An equatorial cloud at +400 m s⁻¹ relative to the 10 h 33.6 m interior goes round once every ≈ 10 h 09 m (derived: 2πa / (2πa/38,018 s + 0.4 km s⁻¹)). Gravity data show these winds extend at least 9,000 km deep [IESS19]. For realism, give each latitude band its own angular velocity, prograde (eastward, faster) at the equator.

### 1.5 Orientation

| Parameter | Value | Source |
|---|---|---|
| North pole RA (ICRF) | α₀ = 40.589° − 0.036° T | [NAIF-PCK] (= [IAU2015]), [NSSDC-S] |
| North pole Dec | δ₀ = 83.537° − 0.004° T (T = Julian centuries from J2000.0) | same |
| Prime meridian (System III) | W = 38.90° + 810.7939024° d (d = days from J2000.0 TDB) | [NAIF-PCK] |
| Obliquity to own orbit | 26.73° | [NSSDC-S], [HZN]. My cross-check from the pole and J2000 orbital elements gives 26.729° (derived) |
| Ring/equator plane inclination to the ecliptic | ≈ 28.05°. Pole at ecliptic λ ≈ 79.5°, β ≈ 61.9° (J2000) | (derived from the pole above, ε = 23.439°) |

Rotation is prograde (counter-clockwise seen from above the north pole), the same direction as the orbit and the ring particles.

---

## 2. Orbit and seasons

### 2.1 Orbital elements

| Parameter | Value | Source |
|---|---|---|
| Semi-major axis (J2000 mean elements) | 9.53707032 AU = 1.42673 × 10⁹ km | [NSSDC-S] (AU→km derived with 1 AU = 149,597,870.7 km) |
| Semi-major axis (table value) | 1,432.041 × 10⁶ km | [NSSDC-S] |
| Eccentricity | 0.05415060 (J2000 mean); 0.0520 (table) | [NSSDC-S] |
| Inclination to ecliptic | 2.48446° (J2000 mean); 2.486° (table) | [NSSDC-S] |
| Longitude of ascending node / perihelion | 113.71504° / 92.43194° | [NSSDC-S] |
| Perihelion / aphelion | 1,357.554 / 1,506.527 × 10⁶ km (9.075 / 10.071 AU) | [NSSDC-S] |
| Sidereal period | 10,755.699 d = 29.447498 yr | [NSSDC-S], [JPL-PP] |
| Tropical period | 10,746.940 d | [NSSDC-S] |
| Synodic period (opposition to opposition) | 378.09 d | [NSSDC-S] |
| Mean / max / min orbital speed | 9.67 / 10.14 / 9.14 km s⁻¹ | [NSSDC-S] |
| Solar irradiance | 14.82 W m⁻² mean; ≈ 16.5 at perihelion, ≈ 13.4 at aphelion | [NSSDC-S] (extremes derived by inverse-square) |
| Apparent solar diameter from Saturn | ≈ 3.35 arcmin (about 1/10 of the Sun's size seen from Earth) | (derived) |

**Discrepancy: semi-major axis and eccentricity.** NSSDC's table values (1,432.041 × 10⁶ km, e = 0.0520) differ by about 0.4% from its own J2000 mean elements (1,426.7 × 10⁶ km, e = 0.05415). JPL's approximate elements give a = 9.5367 AU, e = 0.0539 for 1800 to 2050 [JPL-APPROX]. Saturn's osculating orbit changes noticeably on decade timescales because of Jupiter, and the different values are averages over different epochs. For a time-accurate scene, take the ephemeris from JPL Horizons or SPICE (DE440/441) rather than from fixed elements.

### 2.2 Ring opening angle and seasons

The rings lie in Saturn's equatorial plane, so the ring opening angle **B** is the planetocentric latitude of the viewer, or of the Sun, relative to that plane. It varies over the 29.4-year orbit roughly as

  sin B☉ ≈ sin(26.73°) · sin(L − L₀)

where L is Saturn's heliocentric orbital longitude and L₀ is its longitude at an equinox. The Sun's B therefore swings between +26.73° and −26.73°. Earth's B differs from the Sun's by up to a few degrees, because Earth sits up to ~6° from the Sun as seen from Saturn. Earth's B peaks at about ±27.0°. For an exact value at a given date, query Horizons.

The dates below come from JPL Horizons (quantities 14 and 15, 5-day sampling, then 1-hour sampling around each sign change) [HZN]:

| Event | Date (UT, ±1 h) | Notes |
|---|---|---|
| Southern summer solstice | ~2002-10-27 | Sun B = −26.73° |
| Sun crosses ring plane (equinox) | **2009-08-11** | NASA also gives Aug 11, 2009 [NASA-CAS-RINGS] |
| Earth crosses ring plane | 2009-09-04 | Near solar conjunction |
| Northern summer solstice | ~2017-05-25 | NASA gives May 24, 2017 [NASA-HEX17]. The maximum is broad, so ±a few days is expected |
| **Earth crosses ring plane** | **2025-03-23** | Rings edge-on from Earth, Saturn ~10° from the Sun |
| **Sun crosses ring plane (equinox)** | **2025-05-06** | The Sun now lights the south face of the rings |
| Northern winter (southern summer) solstice | ~2032-04-12 | Sun B = −26.73° |
| Next Earth crossings | 2038-10-15, 2039-04-01, 2039-07-09 | A triple crossing |
| Next Sun crossing (equinox) | 2039-01-22 | |

Earth's B on sample dates (planetocentric, derived from [HZN]): 2024-01-15 +8.6°; 2026-12-15 −6.1°; 2028-12-14 −17.0°; 2030-12-14 −24.9°; 2032-04-12 −26.9°.

> ⚠ **Horizons trap:** Horizons' "sub-observer/sub-solar latitude" columns for Saturn are **planetographic** (geodetic). Their maximum is 31.76°, not 26.73°. Convert with tan φ_c = (1 − f)² tan φ_g, f = 0.09796, to get the ring opening angle. I verified this: 31.757° planetographic converts to 26.732° planetocentric, which equals the obliquity.

Between the Earth crossing and the Sun crossing, Earth and the Sun are on opposite sides of the ring plane. During that time we see the **unlit face** of the rings (see §4.4).

---

## 3. The ring system

### 3.1 Radial structure

The main radii are from the PDS Ring-Moon Systems Node "Vital Statistics" table [PDS-RINGS], which uses the Cassini-era absolute radius scale (French et al. 2017 and others). NSSDC values [NSSDC-R] are given where they differ. R_S = 60,268 km. τ is the normal optical depth.

| Feature | Inner (km) | Outer (km) | Inner–outer (R_S) | Width (km) | τ (normal) | Notes / associated moon |
|---|---|---|---|---|---|---|
| **D ring** | 66,900 | 74,491 (NSSDC 74,510) | 1.110 – 1.236 | 7,591 | 10⁻⁵ – 10⁻³ | Faint. Ringlets at 67,580 and 71,710 km |
| **C ring** | 74,491 (NSSDC 74,658) | 91,975 | 1.236 – 1.526 | 17,484 | 0.05 – 0.35 | Dense but translucent, with "plateaus" |
| ↳ Colombo Gap | 77,748 | 77,926 | 1.290 – 1.293 | 178 | ~0 | Contains the Titan (Colombo) ringlet, 77,867–77,890, τ ~4 |
| ↳ Maxwell Gap | 87,343 | 87,610 | 1.449 – 1.454 | 267 | ~0 | Widest gap in the C ring. Eccentric Maxwell ringlet 87,480–87,539 (τ 1–3, e = 0.00034 [NSSDC-R]) |
| ↳ Bond Gap / Dawes Gap | 88,686–88,723 / 90,200–90,221 | | | 37 / 21 | ~0 | Bond Gap: Mimas second-order resonance |
| **B ring** | 91,975 | 117,570 (NSSDC 117,507) | 1.526 – 1.951 | 25,595 | 0.4 – >5 | Most opaque ring. B3 region (104,000–110,000) median τ 3.6. The outer edge is held by the **Mimas 2:1 resonance** and is variable |
| **Cassini Division** | 117,500 | 122,050 | 1.950 – 2.025 | 4,550 (NASA: ~4,700) | 0 – 0.2 | Many low-τ ringlets and gaps |
| ↳ Huygens Gap | 117,500 | 117,930 | | 430 | ~0 | Mimas. Contains the Huygens ringlet (117,806–117,824, τ 1–2) |
| ↳ Herschel, Russell, Jeffreys, Kuiper, Laplace, Bessel, Barnard gaps | 118,188 – 120,316 | | | 4 – 241 | ~0 | Laplace Gap 119,845–120,086 is the widest |
| **A ring** | 122,050 (NSSDC 122,340) | 136,770 (NSSDC 136,780) | 2.025 – 2.269 | 14,720 | 0.4 – 1 | Many density and bending waves. Outer edge held by Janus/Epimetheus 7:6 resonance [PDS-RINGS ref. El Moutamid 2016] |
| ↳ Encke Gap | 133,423 | 133,745 | 2.214 – 2.219 | 322 | ~0 | Cleared by **Pan** (orbits at 133,584). Faint ringlets inside |
| ↳ Keeler Gap | 136,487 | 136,522 | 2.265 – 2.265 | 35 | ~0 | Cleared by **Daphnis** (136,504). Wavy edges |
| **Roche Division** | 136,770 | 139,380 | 2.269 – 2.313 | 2,610 | ~10⁻⁴ | Atlas, Prometheus |
| **F ring** | 139,826 | 140,612 | 2.320 – 2.333 | ~786 envelope | 0.01 – 0.2 (core ~0.1, NSSDC) | Narrow, eccentric (e = 0.0026 [NSSDC-R]), inclined, with a clumpy core at a = 140,224 km. Shepherded by **Prometheus** (inside) and **Pandora** (outside) |
| **Janus/Epimetheus ring** | 149,000 | 154,000 | 2.47 – 2.56 | 5,000 | 10⁻⁷ | Very faint |
| **G ring** | 166,000 | 173,200 (NSSDC 173,000) | 2.754 – 2.874 | 7,200 | 10⁻⁶ | Dust ring with an arc around Aegaeon (167,494) |
| Methone / Anthe / Pallene ring arcs | ~194,440 / ~197,655 / ~212,280 | | | | ~10⁻⁷ | Faint, at the orbits of those moons |
| **E ring** | 180,000 | 480,000 | 2.99 – 7.96 | 300,000 | ~5 × 10⁻⁶ | Fed by the **Enceladus** plumes and densest at its orbit (238,037). Up to ~30,000 km vertical extent [PDS-RINGS] |
| **Phoebe ring** | 7,720,000 | 12,500,000 | 128 – 207 | 4.8 × 10⁶ | ~2 × 10⁻⁸ | Infrared-only dust ring, ~2.4 × 10⁶ km thick, tilted with Phoebe's retrograde orbit (Verbiscer et al. 2009, via [PDS-RINGS]) |

**Discrepancy: ring edges, NSSDC vs PDS.** The two tables differ by up to ~300 km at some edges (C inner 74,658 vs 74,491; A inner 122,340 vs 122,050; B outer 117,507 vs 117,570). Reasons:
- NSSDC's table dates from 1995 (last updated 2022) and partly uses Voyager-era edge definitions. PDS uses Cassini occultation geometry (French et al. 2017).
- Some edges are not circular. The B-ring outer edge is distorted by the Mimas 2:1 resonance, plus free modes, and its radius varies with longitude by tens of km (Nicholson et al. 2014, cited by [PDS-RINGS]).

**Use the PDS values.**

**The rings lie in Saturn's equatorial plane.** Any inclination of the main rings is far below what a rendering could show. The F ring and some ringlets have tiny measurable eccentricities and inclinations. Ring particles orbit prograde with Keplerian speeds: 23.8 km s⁻¹ (period 4.9 h) at the D inner edge, 16.6 km s⁻¹ (14.3 h) at the A outer edge (derived from GM, point-mass approximation). The synchronous orbit (period = 10 h 33.6 m) is at ≈ 111,600 km in the B ring (derived). Inside that radius, ring material overtakes the planet's rotation. Outside it, material lags behind.

### 3.2 Vertical thickness, surface density, mass

| Ring | Physical thickness (m) | Surface mass density (g cm⁻²) | Source |
|---|---|---|---|
| C | ~5 | 1.4 – 7 | [NSSDC-R] |
| B | 5 – 10 | 20 – 100 | [NSSDC-R] |
| Cassini Division | ~20 | 18 – 20 (as listed) | [NSSDC-R] |
| A | 10 – 30 | 20 – 40 | [NSSDC-R] |
| G | ~10⁵ (100 km) | — | [NSSDC-R] |
| E | ~10⁷ (10,000 km). PDS gives "up to ~30,000 km" vertical extent | — | [NSSDC-R], [PDS-RINGS] |
| Main rings, general | "generally about 30 feet (10 meters) thick" | | [NASA-CAS-RINGS] |

- Local vertical structure is much taller than the ring thickness. At the 2009 equinox, shadows revealed clumps and bumps up to kilometres high, some "as tall as the Rocky Mountains", at the edges of the B ring and elsewhere. Propeller moonlets (~1 km across) kick particles "hundreds of feet (meters)" above and below the ring [NASA-CAS-RINGS].
- **Total ring mass: (1.54 ± 0.49) × 10¹⁹ kg = 0.41 ± 0.13 Mimas masses**, from Cassini Grand Finale radio tracking [IESS19].

### 3.3 Particle sizes

- The main rings are made of "centimeter- to meter-sized particles" [CUZZI10]. NASA's public description: "from smaller than a grain of sand to as large as mountains", the largest being embedded moonlets [NASA-CAS-RINGS].
- The size distribution follows a power law dN/dr ∝ r^(−q) with q ≈ 2.75–3.1. Minimum radius ~1 cm, maximum radius ~5–10 m (up to ~20 m in places). This comes from the 28 Sgr stellar occultation: French & Nicholson (2000), Icarus 145, 502 ⚠ unverified (taken from secondary summaries; I did not read the paper itself).
- Spokes, the faint rings (D, G, E, Phoebe) and the F-ring envelope are dominated by **micron-sized dust** [MITCH06], [NASA-CAS-RINGS]. Dust scatters strongly forward (see §4.4).
- Embedded moonlets create "propeller" features, which can be thousands of km long [NASA-CAS-RINGS].

### 3.4 Composition, colour, albedo

- **Composition:** "mostly water ice but also contain an undetermined reddish contaminant" [CUZZI10]. The non-icy volume fraction ranges from **~0.1 to 2%** [KEMPF23]. The C ring and Cassini Division hold the highest fraction of non-ice material, and the A and B rings are the cleanest. That fits their lower albedo below.
- **Normal albedo** (single-particle/ring reflectivity) [NSSDC-R]:

  | Ring | Albedo |
  |---|---|
  | C ring | 0.12 – 0.30 (darker, greyer) |
  | Cassini Division | 0.2 – 0.4 |
  | B ring | 0.4 – 0.6 (brightest) |
  | A ring | 0.4 – 0.6 |
  | F ring | 0.6 |

- **Colour:** overall pale tan to salmon, a slight red (UV-absorbing) tint on near-white ice [CUZZI10]. The B ring is brightest and the A ring is slightly less bright. The C ring and Cassini Division look darker and more neutral or grey because they are less dense and dirtier. ⚠ The detailed regional colour differences (VIMS spectral slopes, Filacchione et al. 2014; Cuzzi et al. 2018) are from secondary summaries only.
- **Spokes:** radial, wedge-shaped markings in the **B ring**, made of micron-sized dust lifted electrostatically [MITCH06]. They are seasonal and need a low Sun elevation over the rings. They disappeared from October 1998 to September 2005 and reappeared as equinox approached [MITCH06]. Spokes can be longer than 16,000 km and form and fade within hours [NASA-CAS-RINGS]. They appear **dark at low phase** (backscatter) and **bright at high phase** (forward scatter). ⚠ That photometric behaviour is well known, but I confirmed it only through secondary summaries.

### 3.5 The age debate

| Position | Evidence | Source |
|---|---|---|
| Young: 10⁷ – 10⁸ yr | The low ring mass (1.54 × 10¹⁹ kg) means less ice to dilute infalling dark dust | [IESS19] |
| Young: ≲ 100 – 400 Myr | Cassini's Cosmic Dust Analyzer measured the micrometeoroid flux (6.9 × 10⁻¹⁷ – 2.7 × 10⁻¹⁶ kg m⁻² s⁻¹) and compared it with the low non-icy fraction | [KEMPF23] |
| Possibly old | Simulations of hypervelocity impacts show impactor material vaporises and is removed, so accretion efficiency may be ≲ 1%. The rings could then look young while being old | [HYODO24] |
| Open | "It remains unclear whether the vigorous evolutionary processes … imply a much younger age than that of the solar system" | [CUZZI10] |

This does not affect a rendering. It is useful context for narration.

---

## 4. Visual and optical properties for rendering

### 4.1 Planet photometry and colour

| Property | Value | Source |
|---|---|---|
| Geometric albedo (V) | 0.499 [NSSDC-S]; 0.47 [JPL-PP], [HZN] | The difference comes from the reference: JPL cites the 1992 Explanatory Supplement, and NSSDC was updated in 2025 |
| Bond albedo | 0.342 | [NSSDC-S] |
| V(1,0) | −8.91 [NSSDC-S]; −8.88 [JPL-PP] | |
| Opposition magnitude | +0.7 mean (disk only); 0.05 mean with rings, −0.55 max | [NSSDC-S] |
| Effective (black-body) temperature | 81 K. 134 K at 1 bar | [NSSDC-S] |
| Atmosphere | H₂ 96.3%, He 3.25%, CH₄ 4500 ppm. Aerosols: ammonia ice, water ice, ammonium hydrosulfide | [NSSDC-S] |
| Atmosphere scale height | 59.5 km | [NSSDC-S] |

- **Colour and banding:** butterscotch to pale yellow, with low-contrast zonal bands. The contrast is much lower than Jupiter's because of an overlying haze. Band edges follow the zonal jets: a broad, fast prograde equatorial jet (up to 400 m s⁻¹ within ±30°) and weaker alternating jets at higher latitudes (≤150 m s⁻¹) [NSSDC-S].
- **Seasonal colour:** the winter hemisphere looks bluer, and the haze yellows as summer arrives. Between 2013 and 2017 the region inside the north polar hexagon changed from blue to mostly yellow haze, because photochemical aerosols form when UV sunlight returns [NASA-HEX17]. So in a 2004–2009 scene the northern hemisphere, which is in shadow and in winter, should look blue-ish.
- **North polar hexagon:** a hexagonal jet stream, wavenumber m = 6, "spanning about 20,000 miles (30,000 kilometers) across" with winds of ~200 mph (~320 km h⁻¹) and a rotating storm at the centre [NASA-FACTS]. The north polar jet is at about 76° N planetocentric [READ22].
  - **Correction to the brief:** ~29,000–30,000 km is the hexagon's **width across**, not the length of one side.
  - The side length is ≈ 13,800–14,500 km ⚠ (secondary sources). This agrees with geometry: at 76° N planetocentric the jet is ≈ 13,200 km from the spin axis (derived), and for a regular hexagon side length = circumradius.
  - There is no hexagon at the south pole, which has a compact polar cyclone instead [NASA-FACTS], [READ22].
- **Limb darkening:** strong in visible methane-band light. A Minnaert-type law with k ≈ 0.7–0.9 in the continuum is commonly used for giant planets. ⚠ unverified: I found no primary source for a Saturn-specific coefficient. Tune it against Cassini ISS true-colour images.

### 4.2 Shadows

- **Ring shadow on the planet:** the rings cast their shadow onto the hemisphere facing away from the Sun. When the Sun is north of the ring plane (2009–2025), the shadow falls on the southern hemisphere, and the reverse applies now. The shadow band is narrowest at equinox, when it is a thin line on the equator. It widens and moves to higher latitudes as |B☉| grows. You can see Cassini Division and C-ring gaps in the shadow as light stripes, because sunlight leaks through low-τ regions with a fraction e^(−τ/sin|B☉|). (Geometry derived; τ from §3.1.)
- **Planet shadow on the rings:** a wedge in the anti-sun direction. Using the shadow ellipse (equatorial semi-axis a, projected polar semi-axis √(a² sin²B + b² cos²B)), its reach in the ring plane is ≈ that projected semi-axis / sin|B☉|. That gives ≈ 123,600 km at solstice (|B☉| = 26.73°), just across the Cassini Division into the inner A ring (derived). At smaller |B☉| the shadow covers the full width of the main rings. Near opposition the shadow hides almost directly behind the planet as seen from Earth.
- **Penumbra:** the Sun is ~3.35 arcmin across at Saturn (derived). The penumbra across the rings is therefore only ~100 km wide at 100,000 km range, so shadows on the rings are nearly sharp.

### 4.3 Phase angle

- **From Earth**, Saturn's phase angle never exceeds ≈ 6.3° (derived: arcsin(1 AU / 9.07 AU) at perihelion). Earth-based views are always almost "full", so you will never see the dramatic backlit appearance from Earth.
- **Opposition effect:** the rings brighten sharply near zero phase, through shadow hiding and coherent backscatter. This is why Saturn including its rings is brightest at oppositions with the rings wide open (V = −0.55 max) [NSSDC-S]. ⚠ No primary paper fetched for the opposition-surge amplitude.

### 4.4 Lit face vs unlit face; forward vs back scattering

- **Lit face, low phase** (the usual Earth view): brightness follows optical depth and albedo. The B ring is brightest, the A ring is slightly dimmer, and the C ring and Cassini Division are dark and grey.
- **Unlit face:** light reaches you only by diffuse transmission through the ring.
  - The B ring (τ > 2–5) is nearly black because almost no light gets through.
  - The C ring, Cassini Division and parts of the A ring (moderate τ ~0.1–1) glow, so the contrast is roughly inverted [NASA-CAS-RINGS]. ⚠ The detailed photometric description is from secondary summaries; the physics follows from the τ values in §3.1.
  - Regions with τ ≪ 1 are faint on both faces.
- **High phase** (looking back towards the Sun): dust-rich regions light up strongly, because micron grains scatter mostly forward. Affected regions are the F ring, G ring, E ring, D ring, spokes, and the Encke Gap ringlets. Spokes switch from dark to bright [MITCH06], [NASA-CAS-RINGS]. The dense main rings, made of centimetre- to metre-sized particles, darken at high phase because they scatter mostly backward, like a dusty snowfield.
- **Rendering model:** treat each ring radius as a thin slab with:
  1. normal optical depth τ(r), giving transmission e^(−τ/|μ|) along the ray, with μ the cosine of the incidence or emission angle;
  2. single-scattering albedo ϖ(r), from the albedo column in §3.4;
  3. a phase function that is backscattering (Callisto-like) for the main rings and strongly forward-scattering (Henyey-Greenstein g ≈ 0.7–0.9 ⚠ illustrative) for dusty rings;
  4. planetshine onto the unlit side, which matters near equinox.

---

## 5. Moons relevant to the scene

Orbits and sizes are from [PDS-RINGS]. Titan's radius is from [JPL-SATPP]. The R_S column is derived.

| Moon | a (km) | a (R_S) | Period (d) | Mean diameter (km) | Role |
|---|---|---|---|---|---|
| Pan | 133,584 | 2.217 | 0.575 | 28 | Inside the Encke Gap, which it clears |
| Daphnis | 136,504 | 2.265 | 0.594 | 7.6 | Inside the Keeler Gap. Makes the gap edges wavy |
| Atlas | 137,666 | 2.284 | 0.602 | 30.2 | Just outside the A ring |
| Prometheus | 139,378 | 2.313 | 0.613 | 84.2 | Inner F-ring shepherd. Pulls streamers from the F ring |
| Pandora | 141,713 | 2.351 | 0.629 | 81.4 | Outer F-ring shepherd |
| Janus / Epimetheus | 151,452 (mean) | 2.513 | 0.695 | 178 / 116.2 | Co-orbitals that swap orbits every ~4 yr. Janus's 7:6 resonance holds the A-ring outer edge |
| Mimas | 185,537 | 3.079 | 0.942 | 396 | Its **2:1 resonance at the B-ring outer edge** shapes the Cassini Division and Huygens Gap |
| Enceladus | 238,037 | 3.950 | 1.37 | 504 | Plumes feed the E ring |
| **Titan** | **1,221,865** | **20.27** | **15.95** | **5,149.5** (R = 2,574.76 km [JPL-SATPP]; PDS gives 5,151) | Largest moon, bigger than Mercury. Hazy orange disk. Ringlet in the Colombo Gap is in resonance with it |
| Iapetus | 3,560,851 | 59.08 | 79.33 | 1,471 | Orbit inclined 8.3° |
| Phoebe | 12,948,000 | 214.8 | 548.02 (retrograde) | 213 | Source of the Phoebe ring |

NSSDC lists 274 known moons as of March 2025 [NSSDC-S].

---

## 6. Implications for a realistic animation

1. **Scale ratios** (derived):
   - Main bright rings span 74,491–136,770 km, so the outer A-ring diameter (273,540 km) is **2.27× the planet's equatorial diameter**.
   - Including the faint E ring, the disk extends to 8 R_S. The E ring is very faint and should be nearly invisible except at high phase.
   - The rings are ~10 m thick but ~62,000 km wide (C to A) and ~273,000 km across: a **thickness-to-diameter ratio of ~4 × 10⁻⁸**. Scaled down to 1 km across, the rings would be ~0.04 mm thick, thinner than a human hair. When seen edge-on (2025, 2039) the main rings effectively vanish, leaving only a thin line or their shadow on the planet. Render them as a zero-thickness disk with τ-based transparency, not as a volume. Only the E and G rings need vertical extent: thousands of km for the E ring, ~100 km for the G ring.
2. **Oblateness:** scale a sphere by (1, 1, 0.902) along the spin axis (b/a = 54,364/60,268). The flattening is clearly visible, so do not render a sphere.
3. **Tilt:** set the spin axis from the IAU pole (RA 40.589°, Dec 83.537°). For a scene at a specific date, compute B for the Sun and the camera from Horizons and convert from planetographic to planetocentric latitude (§2.2). Earth-view B ranges over 0 to ±27°. The "classic" wide-open view (|B| ≳ 25°) comes around the solstices: 2002–2004, 2016–2018, 2031–2033. In December 2026, Earth's B is about −6°: rings fairly narrow, south face visible.
4. **Rotation per frame:** use P = 38,018 s (10 h 33 m 38 s). That is ω = 1.6527 × 10⁻⁴ rad s⁻¹, or 0.0094692° s⁻¹. Per frame: 3.9455 × 10⁻⁴° at 24 fps, 3.156 × 10⁻⁴° at 30 fps, 1.578 × 10⁻⁴° at 60 fps. For time-lapse, one rotation takes 912,432 frames at 24 fps, or 38 s of footage at 1000× speed.
   - For SPICE or IAU longitudes, use System III: 810.7939024° d⁻¹ (P = 38,362.4 s).
   - The equatorial cloud tops move ≈ 9.96 km s⁻¹ from rotation alone (derived), plus up to 0.4 km s⁻¹ of wind.
5. **Ring motion:** if you animate ring texture (spokes, propellers, F-ring clumps), the rings shear differentially. Inner C ring material orbits in ~5.8 h and the outer A ring in ~14.3 h. Material inside ~111,600 km moves faster than the planet rotates, and material outside moves slower. Spokes initially co-rotate with the planet's magnetic field and are then sheared by Keplerian motion (§3.4).
6. **Lighting:** sunlight at Saturn is ~1% of Earth's (14.8 W m⁻²) but sits on the same spectrum. The Sun is a near point source of ~3.35'. Ring and planet shadows are sharp. Use the unlit-face inversion (§4.4) whenever the camera and the Sun are on opposite sides of the ring plane.
7. **Colours:** planet butterscotch with low-contrast bands. The hemisphere currently in winter should be bluer (§4.1). Rings near-white to tan: B brightest, C grey and darker, Cassini Division dark but not empty (τ up to 0.2).

---

## 7. Open issues

| Item | Status |
|---|---|
| J2: NSSDC 16,298 × 10⁻⁶ vs Iess 16,290.573 × 10⁻⁶ at 60,330 km | Unresolved. The NSSDC normalisation is undocumented. Iess numbers were read from a secondary copy of the table |
| Rotation period | System III (official) vs Cassini-era 10 h 33.6 m (two independent methods agree). Use the Cassini-era value for the look and System III for map longitudes |
| Ring edge radii: NSSDC vs PDS | Up to ~300 km apart. PDS (Cassini-era) preferred |
| Geometric albedo: 0.499 vs 0.47 | Different reference epochs or definitions. Either value is acceptable for rendering |
| Hexagon "29,000 km per side" in the brief | Incorrect. ~30,000 km is the width across [NASA-FACTS]. The side length ≈ 13,800–14,500 km is ⚠ secondary but consistent with jet latitude ~76° N |
| Particle-size power law (French & Nicholson 2000) | ⚠ Secondary only |
| Limb-darkening coefficients, opposition-surge amplitude, ring phase functions | ⚠ No primary source fetched. Treat the values given as starting points to tune |
| Ring colour by region (VIMS slopes) | ⚠ Secondary only. The qualitative "reddish contaminant" is primary [CUZZI10] |

---

## Sources

Every source below was fetched and read during this research unless marked otherwise.

- **[NSSDC-S]** NASA NSSDCA, *Saturn Fact Sheet*, D. R. Williams, last updated 18 Mar 2025. https://nssdc.gsfc.nasa.gov/planetary/factsheet/saturnfact.html
- **[NSSDC-R]** NASA NSSDCA, *Saturnian Rings Fact Sheet*, last updated 19 Apr 2022. https://nssdc.gsfc.nasa.gov/planetary/factsheet/satringfact.html
- **[PDS-RINGS]** NASA PDS Ring-Moon Systems Node, *Vital Statistics for Saturn's Rings and Inner Satellites*. https://pds-rings.seti.org/saturn/saturn_tables.html. It cites French et al. 2016, 2017; Nicholson et al. 2014; Colwell et al. 2009; Verbiscer et al. 2009; Jacobson et al. 2006, 2008; Thomas et al. 2010, 2018; El Moutamid et al. 2016.
- **[JPL-PP]** JPL Solar System Dynamics, *Planetary Physical Parameters*. https://ssd.jpl.nasa.gov/planets/phys_par.html. Radii from Archinal et al. 2018; mass from Jacobson et al. 2006; rotation from Seidelmann et al. 2007.
- **[JPL-SATPP]** JPL SSD, *Planetary Satellite Physical Parameters*. https://ssd.jpl.nasa.gov/sats/phys_par/ (GM and mean radius, SAT441/SAT415).
- **[JPL-AP]** JPL SSD, *Astrodynamic Parameters*. https://ssd.jpl.nasa.gov/astro_par.html
- **[JPL-APPROX]** JPL SSD, *Approximate Positions of the Planets* (Standish). https://ssd.jpl.nasa.gov/planets/approx_pos.html
- **[HZN]** JPL Horizons API, target 699 (Saturn), observer geocentre, 2000–2040, quantities 14 and 15. Physical-data header and ephemeris retrieved 2026-12-13. https://ssd.jpl.nasa.gov/api/horizons.api
- **[NAIF-PCK]** NAIF generic kernel `pck00011.tpc`, which implements the IAU WGCCRE 2015 report. https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc. Values: BODY699_POLE_RA, _POLE_DEC, _PM, _RADII.
- **[NAIF-GM]** NAIF `gm_de440.tpc` (Saturn GM from SAT441L). https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc
- **[IAU2015]** Archinal, B. A. et al. 2018, *Report of the IAU Working Group on Cartographic Coordinates and Rotational Elements: 2015*, Celest. Mech. Dyn. Astr. 130:22. doi:10.1007/s10569-017-9805-5. Read through [NAIF-PCK] and [JPL-PP]; the paper itself was not opened.
- **[MANK19]** Mankovich, C. et al. 2019, *Cassini Ring Seismology as a Probe of Saturn's Interior I: Rigid Rotation*, ApJ 871, 1. arXiv:1805.10286 (abstract read).
- **[MIL19]** Militzer, B., Wahl, S., Hubbard, W. B. 2019, *Models of Saturn's Interior Constructed with Accelerated Concentric Maclaurin Spheroid Method*, ApJ 879, 78. arXiv:1905.08907 (abstract read).
- **[MIL23]** Militzer, B. & Hubbard, W. B. 2023, *Relation of Gravity, Winds, and the Moment of Inertia of Jupiter and Saturn*, PSJ 4, 95. arXiv:2308.04986 (abstract read).
- **[IESS19]** Iess, L. et al. 2019, *Measurement and implications of Saturn's gravity field and ring mass*, Science 364, eaat2965. doi:10.1126/science.aat2965. Abstract read via PubMed 30655447; the J2n table came from a secondary reproduction.
- **[CUZZI10]** Cuzzi, J. N. et al. 2010, *An evolving view of Saturn's dynamic rings*, Science 327, 1470. doi:10.1126/science.1179118 (PubMed 20299586, abstract read).
- **[KEMPF23]** Kempf, S. et al. 2023, *Micrometeoroid infall onto Saturn's rings constrains their age to no more than a few hundred million years*, Sci. Adv. 9, eadf8537. doi:10.1126/sciadv.adf8537 (abstract read).
- **[HYODO24]** Hyodo, R., Genda, H., Madeira, G. 2025, *Pollution resistance of Saturn's ring particles during micrometeoroid impact*, Nat. Geosci. 18, 44. doi:10.1038/s41561-024-01598-9 (abstract read).
- **[MITCH06]** Mitchell, C. J. et al. 2006, *Saturn's spokes: lost and found*, Science 311, 1587. doi:10.1126/science.1123783 (abstract read).
- **[READ22]** Read, P. L. et al. 2022, *Energy Exchanges in Saturn's Polar Regions From Cassini Observations*, JGR Planets 127, e2021JE006973. doi:10.1029/2021JE006973 (abstract read).
- **[NASA-CAS-RINGS]** NASA Science, *Cassini: Rings* science page. https://science.nasa.gov/mission/cassini/science/rings/
- **[NASA-FACTS]** NASA Science, *Saturn: Facts*. https://science.nasa.gov/saturn/facts/
- **[NASA-HEX17]** NASA Science, *Saturn's Hexagon as Summer Solstice Approaches*. https://science.nasa.gov/missions/cassini/saturns-hexagon-as-summer-solstice-approaches/
- Not fetched (cited only through secondary summaries, flagged ⚠ in the text): French, R. G. & Nicholson, P. D. 2000, Icarus 145, 502 (particle sizes); Filacchione et al. 2014 and Cuzzi et al. 2018 (ring colour); Godfrey 1988 (hexagon).
