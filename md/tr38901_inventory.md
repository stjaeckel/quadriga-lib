# TR 38.901 inventory: what quadriga-lib covers

## 1. Introduction

This document lists the features of 3GPP TR 38.901 v19.5.0 (2026-09) and states, for each one, whether the C++ library of quadriga-lib implements it, in which function, and how the implementation differs from the TR. It is meant for contributors and maintainers who want to know which parts of the TR the library reproduces today, where it follows the TR only through a different API, and where the results would not match the TR.

Scope and basis:

- **Library state:** commit f1bb6913 (2026-12-11). Line numbers refer to that state and move with later edits; the function names stay valid longer. The calibration results come from the study at commit 72eb4501 (`tools/calibration_study/report.md`).
- **What counts:** only the C++ library (`src/`, `include/`) and the scenario files in `data/config/` (cited by file name and key). The MATLAB and Python wrappers expose the same functions but are not counted separately.
- **Method:** the TR text and the code were read side by side. Nothing was run for the inventory itself; results of the calibration study are cited where they apply. Where a finding rests on an existing record (a test, an API doc block, the maintainer notes in `md/ssf_notes.md` with their IDs D, A, W), the record is cited. Where it rests on reading the code only, the comment says "(from reading, not measured)". Section 6 proposes runs that would confirm these points.
- **TR reference:** the clause numbers, tables and equations of v19.5.0. The two most recent 3GPP calibration campaigns, 7–24 GHz (R1-2506406) and ISAC (R1-2509126), are based on v19.0.0. They do not cover the later corrections: CR 0028, 0036, 0040 and 0042 (7–24 GHz), CR 0029, 0031, 0033, 0038 and 0039 (ISAC), CR 0032 (handheld UT polarization), CR 0035 (UL/DL reciprocity) and CR 0043 (ZOD generation); no recalibration of these corrections was found.

How to read the table:

- **Sections:** numbered after the TR. Clause 7.x is section 3.x, clause 8 is section 4 and Annex A is section 5, each titled with the TR heading. Where a clause holds several functional blocks (7.4, 7.6, 7.8, 7.9), sub-clause 7.x.y has its own section 3.x.y (for example 7.6.1 oxygen absorption is 3.6.1). The other clauses are one table each, and the TR ref column gives the sub-clause of each row.
- **Covered:** **Yes** = implemented, possibly with a different API. **Partial** = some parts exist, or only building blocks that the caller has to combine. **No** = not implemented. Two informative sub-clauses that define no model are marked n/a.
- **Function, location:** the public function with the line where its definition starts, followed by the line of the block that implements the feature (`ssf_clusters` (`src/ssf_clusters.cpp:434`; block `:631`)).
- **Comment:** API differences, then deviations. A deviation that changes the result compared with the TR is marked **Drift:**. API differences are allowed and are noted for orientation only. These conventions recur and are not repeated in every row:
  - Angles are **elevation angles** (EoD, EoA = 90° − ZOD, ZOA; +90° points up) in **radians** in the GCS. Spreads are the same in both conventions (ESD = ZSD, ESA = ZSA). The EoD offset is −μ_offset,ZOD.
  - Antenna orientations are **Euler angles (bank, tilt, heading)** in rad, corresponding to the TR's (γ, β, α) of clause 7.1; a positive tilt points down, as the TR β.
  - Motion is given as **positions per snapshot**, not as velocity vectors; the Doppler term uses the displacement form r̂·Δr.
  - The cluster output has **N + 1 slots** (slot 0 = LOS path, zero power in NLOS; an optional ground-reflection slot; then the N NLOS clusters, not sorted by delay) and holds **coefficient powers** (LOS K/(K+1), NLOS P_n/(K+1)) (ssf_notes D4, D7, W3).
  - The GBSM functions (`ssf_clusters`, `ssf_rays` and the layout functions) have five methods: `38.901` (default, clause 7.5), `38.901_MF` (clause 7.6.5.1), `38.901_LB` and `38.901_MF_LB` (the rays of clause 7.6.2.2 on the clusters of the first two) and `quadriga` (the model of Jaeckel et al. 2019, not TR). The TR rows refer to `38.901` unless they say otherwise.

### Maintaining this inventory

The inventory is useful only while it matches the code, so a change that adds, removes or alters a TR feature updates its rows in the same commit. The section numbers follow the TR: clause 7.x is section 3.x, clause 8 is section 4 and Annex A is section 5. Clauses that hold several functional blocks (7.4, 7.6, 7.8, 7.9) are split into sections 3.x.y that carry the TR sub-clause number (for example 7.6.1 oxygen absorption is 3.6.1); the other clauses are one table each. A new feature goes into the section of its TR clause or sub-clause, so it can be found from the TR number alone. Deeper sub-clauses (such as 7.6.3.2) and individual steps are rows, and a sub-clause that gains a second functional block gets a second row rather than a longer comment. When a one-table clause grows to several functional blocks, or a new TR version adds a sub-clause to a split clause, it gets sections with the TR numbers. The points below keep the document consistent:

- **Rows:** set Covered from what the library itself does, not from what a caller could assemble. Give the definition line of the public function and the line of the block that implements the feature. State API differences and drifts separately, and keep the conventions listed above out of the individual rows. For rows that compare the library with 3GPP results, a reproducible study in this repository counts as coverage, even without an automatic test; the comment gives its scope and the open cases.
- **Evidence:** a drift that a test or a run has measured cites that test (file and line) and drops "(from reading, not measured)". Remove the matching item from section 6 once it has been run, or replace it with the result. A new drift found only by reading keeps the marker and gets a proposed run in section 6.
- **Line numbers:** they move with every edit to a cited file. When the document is refreshed, update the commit in "Library state" and recheck the cited lines against that commit (for example with `git show <commit>:src/<file>.cpp | sed -n <line>p`). A row whose feature did not change still needs its line numbers checked.
- **Summary:** after editing rows, recount the table in section 2 from the rows, and update the summary paragraphs and the drift list when a main gap closes or a drift is fixed.
- **New TR version:** update the version in the first paragraph and in "TR reference", read the new CRs in Annex B, recheck the scenario files against the parameter tables, and add rows for new sub-clauses.
- **Citations:** code, tests and scenario files do not cite this document; it cites them. The document is public, so it holds only technical content.

## 2. Summary

The large-scale model, the cluster and ray steps of clause 7.5, path loss, LOS probability and O2I loss, and most of the clause 7.6 components that act on a single link are implemented, among them the large-bandwidth rays (7.6.2.2), both blockage models (7.6.4), the BS side of the near-field model (7.6.13) and the stochastic visibility regions at the BS (7.6.14.1.3); so are the CDL and TDL models of clause 7.7 with their scaling and the MIMO correlation of the TDL models (7.7.5.2). The layout pipeline (`generate_layout`, `init_link_states`, `generate_rays`, `get_channels_from_rays`) runs the whole chain for the TR scenarios, and `get_channels_tr38901` runs it in one call. The scenario files hold the v19.5.0 table values: no number in Tables 7.5-6 and 7.5-7 to 7.5-12 differs from the TR, and the path-loss, correlation-distance, absolute-TOA, cluster-count and polarization-variability values match as well.

Not implemented: mobility procedures A and B (7.6.3.2), the UT side and the element-wise patterns of the NLOS near-field model (7.6.13), the blocker-based model of spatial non-stationarity at the TRP (7.6.14.1.2; the stochastic visibility regions of 7.6.14.1.3 and the UT grips of 7.6.14.2 are implemented), mobile scatterers (7.6.10), the ISAC model (7.9), and the stochastic part of the map-based hybrid model (clause 8 steps 4–12). The deterministic part of clause 8 is covered by the library's ray tracer. A study compares the library with the 3GPP calibrations (3.8). Against R1-2506406, all 82 compared medians (large scale, configurations 1, 2 and 3B) are in the range of the sources and 76 are within the tolerance of the study; the six others are in configuration 3B. Older campaigns differ more, in part because the TR changed, and some differences remain unexplained. The study predates the large-bandwidth rays and the blockage, near-field and visibility-region models, which are not calibrated. Sample directions of the handheld UT patterns (Table 7.8-2A, metric 5) are tested separately; no automatic test compares channel results with the calibration curves.

Main drifts in implemented features (details in the rows):

- The RMa ZOD offset uses the SMa form with the actual heights and the hUT < 3.5 m gate. The TR fixes hBS = 35 m and hUT = 1.5 m.
- The ground permittivity of the ground reflection uses the library's fits for dry, medium and wet ground. Medium and wet ground differ from TR Table 7.6.8-1.
- Oxygen absorption omits the in-band variation of eq. 7.6-2. τ_Δ of eq. 7.6-1 is missing only in NLOS for `38.901` without absolute TOA (direct `ssf_clusters` calls without `abs_toa`, or user scenario files without `absTOA_mu`), where the loss is too low.
- Blockage model A computes the loss per ray from the ray angles; the TR computes it per cluster from the cluster angles.
- The phase of the path length of NLOS paths, which eq. 7.5-22 does not have, removes the correlation of the single-frequency channel between nearby, separately dropped UTs (Step 11: NLOS coefficient).
- Defaults of the single functions that differ from the TR unless the caller sets them (the layout pipeline and its presets set the TR values): InF LOS hall V/S = 4.27, RMa/SMa LOS `SF_sigma` = 5 dB when `sf_sigma_dB` from `path_loss` is not passed.
- Small numeric deviations: RMa/SMa PL2 with the 3D breakpoint distance (≤ 0.034 dB), the rounded constants 13.33 and 20.94 (≤ 2e-3 dB), and the K-factor limit K ≥ −5 dB in C_τ, C_φ and C_θ (ssf_notes W2).

Rows per clause (a "Yes" row may still carry a drift; see the comments):

| Clause (section) | Rows | Yes | Partial | No | n/a |
|---|---|---|---|---|---|
| 7.1 Coordinate system (3.1) | 6 | 6 | 0 | 0 | 0 |
| 7.2 Scenarios (3.2) | 5 | 4 | 1 | 0 | 0 |
| 7.3 Antenna modelling (3.3) | 8 | 8 | 0 | 0 | 0 |
| 7.4 Path loss, LOS probability, penetration (3.4) | 20 | 17 | 3 | 0 | 0 |
| 7.5 Fast fading model incl. parameter tables (3.5) | 46 | 44 | 1 | 1 | 0 |
| 7.6 Additional modelling components (3.6) | 36 | 25 | 4 | 6 | 1 |
| 7.7 Link-level models (3.7) | 16 | 14 | 2 | 0 | 0 |
| 7.8 Calibration (3.8) | 14 | 5 | 9 | 0 | 0 |
| 7.9 ISAC (3.9) | 23 | 0 | 8 | 15 | 0 |
| 8 Map-based hybrid model (4) | 23 | 9 | 5 | 8 | 1 |
| Annex A (5) | 6 | 3 | 3 | 0 | 0 |

## 3. Inventory: clause 7, channel models for 0.5–100 GHz

### 3.1 Coordinate system (7.1)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Spherical angles and field components | 7.1.1, Fig. 7.1.1 | Yes | `interpolate_pattern` (`src/interpolate_pattern.cpp:137`); kernel `qd_interpolate_pattern_GENERIC` (`src/interpolate_pattern_generic.cpp:14`; basis vectors `:94`) | Elevation instead of zenith; azimuth equals the TR φ. `e_theta`/`e_phi` are F_θ/F_φ. Patterns are sampled on an elevation grid [−π/2, π/2] and interpolated. |
| Local and global coordinate systems | 7.1.2 | Yes | `arrayant` class (`include/quadriga_arrayant.hpp`); `interpolate_pattern` (`src/interpolate_pattern.cpp:137`) | Patterns and `element_pos` are given in the LCS; the array position is the Tx/Rx position, its rotation the `orientation` input (per array, element or angle). |
| LCS→GCS rotation matrix | 7.1.3, eq. 7.1-2 to 7.1-5 | Yes | `calc_rotation_matrix` (`src/calc_rotation_matrix.cpp:42`); `qd_rotation_matrix` (`src/qd_helpers_shared.hpp:328`); call in `src/qd_helpers_arrayant.cpp:126` | Same R = Rz·Ry·Rx. Euler angles (bank, tilt, heading) = (γ, β, α): a positive tilt points the antenna down, as the TR β, in all functions; pinned by the test cases "a positive tilt points down" and `tests/catch2_tests/test_interpolate_pattern.cpp:469`. |
| GCS→LCS angle mapping | 7.1.3, eq. 7.1-6 to 7.1-8 | Yes | kernel (`src/interpolate_pattern_generic.cpp:14`; block `:81`) | Cartesian R⁻¹·ρ̂ with atan2/asin, equivalent to 7.1-7/7.1-8. Local angles are an optional output. |
| Polarization rotation ψ | 7.1.3, eq. 7.1-9 to 7.1-17 | Yes | kernel (`src/interpolate_pattern_generic.cpp:14`; block `:94`) | ψ from dot products of the rotated local θ̂ with the global θ̂, φ̂ (the approach of 7.1-12). Optional output `gamma`. |
| Downtilt-only transformation | 7.1.4, eq. 7.1-18 to 7.1-26 | Yes | as 7.1.3 | General rotation with bank = heading = 0; no separate code path. |

### 3.2 Scenarios (7.2)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| UMi-street canyon and UMa | 7.2, Table 7.2-1 | Yes | `generate_layout` presets `UMi`, `UMa` (`src/generate_layout.cpp:1419`; preset table `:734`, `:735`; building share and d2D-out rule `:492`); `init_link_states` (`src/layout_pipeline.cpp:925`; O2I fields `:625`, LOS field `:711`); `3GPP_38.901_v19_UMi_*.conf`, `3GPP_38.901_v19_UMa_*.conf` | The 19-site hexagonal layout with wrap-around vectors, ISD, BS heights, the hUT floor rule, the 80 % indoor ratio, minimum distances and the UT drop come from the preset; the LOS and indoor state of each link is drawn in `init_link_states`; the propagation parameters are in the conf files. The minimum distance of building UTs is applied to d2D-out (TR 36.873 Table 6-1, note 1), so a rejected UT is redrawn with its O2I state and the building share is slightly below 80 %; `tests/catch2_tests/test_generate_layout.cpp:649` bounds it. |
| Indoor office (open, mixed) | 7.2, Table 7.2-2 | Yes | `generate_layout` presets `InH_Open`, `InH_Mixed` (`src/generate_layout.cpp:1419`; preset table `:738`, `:739`); `3GPP_38.901_v19_InH_{LOS,NLOS}.conf`; `los_probability` `InH_Open`, `InH_Mixed` | One file pair for both offices; the TR says they differ only in LOS probability, which follows from the scenario family of the preset. Both presets place 6 × 2 BSs at 20 m in a 120 × 50 m hall (hBS 3 m), set the conf key `absTOA_Lmax` of the office (the largest of length, width and height 3 m) and drop the UTs inside. |
| RMa | 7.2, Table 7.2-3 | Yes | `generate_layout` preset `RMa` (`src/generate_layout.cpp:1419`; preset table `:736`; building and car state `:541`); `3GPP_38.901_v19_RMa_*.conf` | Layout, heights, the indoor / in-car split (50 % each) and the UT drop come from the preset; in-car UTs use `o2i_loss` model `car`. |
| InF (SL, DL, SH, DH, HH) | 7.2, Table 7.2-4 | Partial | `generate_layout` presets `InF_*` (`src/generate_layout.cpp:1419`; preset table `:740` to `:744`); `3GPP_38.901_v19_InF_LOS.conf`, `_InF_NLOS_{SL,DL,SH,DH}.conf`; `los_probability` `InF_*` | No HH file: HH is LOS only, so the LOS file plus `InF_HH` (p = 1) covers it. The presets set the hall, the BS lattice, hBS and the conf keys `DS_VS` and `absTOA_Lmax` of the hall. The layout of HH is a library choice (as SH; the TR has no calibration layout for it); clutter parameters that differ from the defaults are set in `layout.tx.clutter`. |
| SMa (Rel-19) | 7.2, Table 7.2-5 | Yes | `generate_layout` preset `SMa` (`src/generate_layout.cpp:1419`; preset table `:737`; residential and floors `:542`); `3GPP_38.901_v19_SMa_*.conf` | Layout, the residential/commercial split (option `p_residential`, default 0.9), floor heights and the in-car share come from the preset. |

### 3.3 Antenna modelling (7.3)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| BS panel array (Mg, Ng, M, N, P) | 7.3.0, Fig. 7.3-1 | Yes | `generate_antenna` type `3GPP` (`src/generate_antenna.cpp:842`; tuples filled in `qd_panel_fill` `:50`, positions and port weights in `qd_arrayant_panel` `:403`) | Tuples `panel = [M, N, Mg, Ng]`, `spacing = [d_V, d_H, d_gV, d_gH]` in λ (d_H = d_V, panel spacing M·d_V and N·d_H by default; 0 allowed for co-located elements). Element order: polarization, then m (upwards along z), n (along +y), Mg, Ng, as Fig. 7.3-1; positions centered. Tested against the configurations of Tables 7.8-2 (configs 1, 2), 7.8-2A (configs 3, 4), 7.8-6A (configs 1, 2) and 7.8-6C: counts, positions and weights in closed form ("TR 38.901 calibration configurations"). |
| BS element pattern | 7.3.0, Table 7.3-1 | Yes | `qd_tr38901_element` (`src/generate_antenna.cpp:303`), `element = [φ_3dB, θ_3dB, SLA_V, A_max, G_max]` | Default 65°, 65°, 30 dB, 30 dB, 8 dBi; G_max NaN normalizes to the directivity (9.83 dBi for the default). Shape tested within 1e-10 dB for the Table 7.3-1 and the Table 7.3-2 constants, G_max NaN against the directivity within 0.01 dB. |
| UT antenna model (handheld, CPE: positions, device size, Ω_UT) | 7.3.0, Fig. 7.3-2 to 7.3-6 | Yes | `generate_antenna` types `3GPP-UT`, `3GPP-CPE` (`qd_generate_device_array`, `src/generate_antenna.cpp:553`), `device_size`, `locations` | Handheld: 8 locations on a 15 × 7 cm rectangle, in any order, repeats allowed; positions and bearings from the geometry (25.02° against 25° in A.6; the company results in R1-2506406 use both, the fields differ by at most 0.0016 at a peak of 1.84). CPE: 9 locations on a 20 × 20 cm square in the y-z plane, elements facing +x, Fig. 7.3-6 read as seen from the front (our reading). The TR gives no CPE element; the default is the UE element of TR 38.803 Table 5.2.3.3-1 (90°, 25 dB, 5 dBi). Ω_UT is the receiver orientation of the channel functions, not a generator input. |
| Handheld UT element pattern | 7.3.0, Table 7.3-2 | Yes | `generate_antenna` type `3GPP-UT`, `element` default `[125, 125, 22.5, 22.5, 5.3]` (`qd_tr38901_element`, `src/generate_antenna.cpp:303`) | Shape tested within 1e-10 dB. The antenna-imbalance note is not implemented (a per-port random loss, a channel-side draw). |
| Port mapping (TXRU sub-arrays with electrical tilt and pan) | 7.3.1, eq. 7.3-1 | Yes | `generate_antenna` type `3GPP`, `ports = [M_P, N_P]`, `steer = [tilt, pan, gain]` with several beams per panel, the flag `"combine"` (`qd_arrayant_panel`, `src/generate_antenna.cpp:403`) | Eq. 7.3-1 per sub-array of M/M_P elements (1/√K, phase reference at the sub-array center, equal to 7.3-1 up to a constant phase per port); horizontal weights for `pan` along y with d_H and the factor cos(tilt), so that the beam points to azimuth `pan` (not TR text). `tilt` is the electrical downtilt (θ_etilt = 90° + tilt). Weights in the coupling matrix by default; the flag `"combine"` combines each port into one pattern at the sub-array center (equal within 1e-12). Tilt and pan signs pinned by tests ("a positive electrical tilt points the beam down", "a positive pan turns the beam towards +y"). |
| Polarized antenna Model-1 | 7.3.2, eq. 7.3-2 to 7.3-3b | Yes | `qd_apply_polarization` (`src/generate_antenna.cpp:332`), `pol = [2 or 3, 1]`; `rotate_pattern` usage 3 (`src/pattern_transform.cpp:80`) | The element is turned by ζ about its boresight, pattern and polarization together, so F″ is evaluated at (θ″, φ″) as in eq. 7.3-3; also applied to a one-element custom `pattern`. Tested against eq. 7.3-3 with A″(θ″, φ″) on and off the rotation axis; on the axis the polarization is not rotated (`tests/catch2_tests/test_generate_antenna.cpp:226`). |
| Polarized antenna Model-2 | 7.3.2, eq. 7.3-4, 7.3-5 | Yes | `qd_apply_polarization` (`src/generate_antenna.cpp:332`), `pol = [2 or 3, 2]` | F_θ = √A′ cos ζ, F_φ = √A′ sin ζ with A′ = \|F_θ\|² + \|F_φ\|² of the element; also for a one-element custom `pattern` (e.g. the isotropic element of the panel UT configs). Tested against eq. 7.3-4/7.3-5 within 1e-12. |
| Handheld UT polarized model (CR 0032) | 7.3.2, eq. 7.3-6 to 7.3-8, Fig. 7.3-7 to 7.3-10 | Yes | `generate_antenna` type `3GPP-UT`, `pol` `[1, 2]` and `[2, 2]`; `rotate_pattern` usage 3 | Each antenna is the reference element rotated by (γ_u, 0, α_u). Tested against eq. 7.3-6 to 7.3-8 for all 8 antennas with one and two field patterns (0.01 on a 5° grid, peak 1.84) and against 8 sample directions of the InterDigital results in R1-2506406, Table 7.8-2A metric 5 (1e-4 on a 1° grid). The other z'' direction of Fig. 7.3-7 is the same antenna with a negated port weight; other `pol` values are extensions. |

### 3.4 Pathloss, LOS probability and penetration modelling (7.4)

#### 3.4.1 Pathloss (7.4.1)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Distance definitions (d2D, d3D, indoor parts) | 7.4.1, Fig. 7.4.1-1/-2, eq. 7.4-1 | Yes | `path_loss` (`src/path_loss.cpp:167`; distances `:399`) | Geometric distances from the positions; d3D = d3D-out + d3D-in for indoor UTs; clamped at ≥ 0.1 m. The optional `d2d_in` input gives the legacy outdoor-only distance (not TR). |
| RMa LOS and NLOS | 7.4.1, Table 7.4.1-1 | Yes | `path_loss` (`src/path_loss.cpp:167`); `qd_pl_dual_slope` `:47` (breakpoint `:62`); NLOS block `:513`; `3GPP_38.901_v19_RMa_*.conf` | Constants are the TR formula at h = 5 m, W = 20 m (other h, W need new keys). NLOS = max(LOS, NLOS′). **Drift:** PL2 uses the 3D breakpoint distance where the TR uses d_BP, ≤ 0.034 dB (source comment `:40`, `tests/catch2_tests/test_path_loss.cpp:350`); E = 20.94 instead of 2π/0.3. Validity ranges are not enforced. |
| UMa LOS and NLOS, random h_E | 7.4.1, Table 7.4.1-1, note 1 | Yes | `path_loss` (`src/path_loss.cpp:167`); `qd_pl_dual_slope` `:47`; h_E draw `:376`; `3GPP_38.901_v19_UMa_*.conf` | h_E per note 1 (C′ = 1 above 23 m, which the TR leaves open). **Drift:** E = 13.33 instead of 40/3 (≤ 2.1e-3 dB, `test_path_loss.cpp:341`). h_E comes from the spatially consistent column 10 of the `"lsf"` set (`rnd_he`); the TR draws it independently per link, so the loss of a moving UT steps where h_E changes (API doc `src/path_loss.cpp:153`, `test_path_loss.cpp:510`); the layout pipeline holds it at the segment start (`src/layout_pipeline.cpp:1435`). Without `rnd_he`, h_E = 1 m. |
| UMi LOS and NLOS | 7.4.1, Table 7.4.1-1 | Yes | as UMa; `3GPP_38.901_v19_UMi_*.conf` | h_E = 1 m. **Drift:** E = 13.33 (≤ 2.1e-3 dB). |
| InH LOS and NLOS | 7.4.1, Table 7.4.1-1 | Yes | `path_loss` `logdist` (`src/path_loss.cpp:437`), NLOS (`:513`); `3GPP_38.901_v19_InH_*.conf` | Exact (≤ 1e-9 dB, `test_path_loss.cpp:335`). |
| InF LOS, SL, DL, SH, DH | 7.4.1, Table 7.4.1-1 | Yes | NLOS block (`src/path_loss.cpp:513`; extra term `:525`); `3GPP_38.901_v19_InF_*.conf` | Exact, including max(PL, PL_LOS, PL_InF-SL) for DL. HH uses the LOS file. |
| SMa LOS and NLOS (Rel-19) | 7.4.1, Table 7.4.1-1 | Yes | `qd_pl_dual_slope` / NLOS block; `3GPP_38.901_v19_SMa_*.conf` | Constants at h = 10 m, W = 10 m; NLOS without max with LOS, as in the TR. **Drift:** 3D breakpoint in PL2 (≤ 0.031 dB), E = 20.94. |
| Optional NLOS path loss (UMa, UMi, InH) | 7.4.1, Table 7.4.1-1 "Optional" | Partial | `path_loss` `logdist` (`src/path_loss.cpp:437`) | The formula can be expressed with `logdist` keys, but no file ships these values. |
| Shadow-fading std per scenario | 7.4.1, Table 7.4.1-1 | Yes | `path_loss` output `sf_sigma_dB` (`src/path_loss.cpp:545`); conf `SF_sigma`, `PL_sig1`, `PL_sig2` | RMa and SMa LOS switch 4/6 dB at d_BP; all other values match. The output must be passed on to `lsp_generate` (see step 4), as the layout pipeline does (`src/layout_pipeline.cpp:1275`). |
| Frequency validity | 7.4.1, note 2 | Partial | `path_loss` API doc (`src/path_loss.cpp:103`) | Evaluated at any fc > 0; the TR ranges are stated only in the conf headers. The LSP fc floor (`LSP_fc_min`) is correctly not applied to path loss. |

#### 3.4.2 LOS probability (7.4.2)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| RMa, UMi, UMa | 7.4.2, Table 7.4.2-1 | Yes | `los_probability` (`src/los_probability.cpp:177`; RMa `:286`, UMi `:290`, UMa `:294`) | Exact. The caller passes d2D-out (`init_link_states`: d2D − d2D-in, `src/layout_pipeline.cpp:751`). UMa uses C′ = 1 above 23 m and clips to [0, 1] (the formula reaches 1.006 just above 18 m). Test `tests/catch2_tests/test_los_probability.cpp:192`. |
| InH mixed and open office | 7.4.2, Table 7.4.2-1 | Yes | `los_probability` (`src/los_probability.cpp:304`) | Exact, including the interval edges. |
| InF SL, DL, SH, DH, HH | 7.4.2, Table 7.4.2-1 | Yes | `los_probability` (defaults `src/los_probability.cpp:249`, SL/DL `:316`, SH/DH `:320`, HH `:330`) | Exact for hBS > hUT and hUT < h_c; the library defines the cases the TR leaves open (p = 1 for hUT ≥ h_c). Defaults are the Table 7.8-7 clutter values. |
| SMa (Rel-19) | 7.4.2, Table 7.4.2-1 | Yes | `los_probability` (parameters `src/los_probability.cpp:257`, block `:332`) | r_veg is the entry `r_clutter` of the input `clutter` (default 0). **Drift (outside the TR range only):** max(h − hUT, 0) is applied to all three terms, the TR applies it to the residential term only; different only for hUT ≥ 15 m (`test_los_probability.cpp:415`). |

#### 3.4.3 O2I penetration loss (7.4.3)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Building loss: low, high, low-loss A | 7.4.3.1, eq. 7.4-2/-3, Tables 7.4.3-1/-2 | Yes | `o2i_loss` (`src/o2i_loss.cpp:85`; materials `:162`, σ_P `:168`, loss `:191`) | Values match, including the Rel-19 IRR glass (25.4 + 0.11f). One N(0,1) draw per UT for all frequencies. The model mix is chosen per UT by `weights`; random inputs come from the caller. Tests `tests/catch2_tests/test_o2i_loss.cpp:75`, `:209`. |
| General material mix, wood | 7.4.3.1, eq. 7.4-3, Table 7.4.3-1 | Partial | `o2i_loss` (`src/o2i_loss.cpp:85`) | Only the fixed mixes of Table 7.4.3-2; no user-defined mix, wood unused. |
| Indoor 2D distance | 7.4.3.1 | Yes | `o2i_loss` (`src/o2i_loss.cpp:193`); conf `O2I_d2D_in_max` | min(U1, U2)·d_max: 25 m (UMa, UMi, SMa), 10 m (RMa). The SMa files hold the commercial 25 m; residential buildings (10 m) need a second call. The layout uses 10 m for SMa residential UTs (family table `src/qd_helpers_layout.hpp:679`). |
| Backward-compatible O2I below 6 GHz | 7.4.3.1, Table 7.4.3-3 | Yes | `o2i_loss` model `36.873` (`src/o2i_loss.cpp:198`) | PL_tw = 20 dB, σ_P = 0; σ_SF = 7 dB from the UMa/UMi O2I files. The TR draws the indoor distance of this model per link; `o2i_loss` draws it per row of `rnd`, so a caller who follows the TR passes one row per link (API doc `src/o2i_loss.cpp:52`). The layout families do not use this model. Test `test_o2i_loss.cpp:112`. |
| Car penetration loss | 7.4.3.2, eq. 7.4-4 | Yes | `o2i_loss` models `car`, `car_metal` (`src/o2i_loss.cpp:204`) | N(9, 5²) dB, metallized windows μ = 20 dB. Test `test_o2i_loss.cpp:138`. In a layout the value is drawn once per car UT and holds along its track (`src/layout_pipeline.cpp:1448`; building UTs follow the deviation field). |

#### 3.4.4 Autocorrelation of shadow fading (7.4.4)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Exponential SF autocorrelation | 7.4.4, eq. 7.4-5 | Yes | `gbsm_init` (`src/gbsm_phases.cpp:547`), `gbsm_draw` (`:725`), `"lsf"` generators (`:116`); `sos_preset` (`src/sos_preset.cpp:1543`); conf `SF_lambda` | Sum-of-sinusoids fields in the horizontal plane, per floor; all `SF_lambda` values match. The default preset `Exp256` (exponential ACF) without link positions (no bias removal) is the TR setting (API doc `src/gbsm_phases.cpp:539`; ACF tested at `tests/catch2_tests/test_gbsm_phases_lsf.cpp:842`); the layout pipeline uses it for the TR methods (`src/layout_pipeline.cpp:497`). Link positions in `gbsm_init` turn on the bias removal of the `"lsf"` set (library option). |

### 3.5 Fast fading model (7.5)

#### Model steps

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Angle notation (LOS, cluster, ray) | 7.5, Table 7.5-1, Fig. 7.5-2 | Yes | `ssf_clusters` (`src/ssf_clusters.cpp:434`; LOS angles `:585`, zenith conversion `:622`) | Elevation in rad, azimuth wrapped to [−π, π); N + 1 slots, not sorted (ssf_notes D4, W3). |
| Uplink by reciprocity (CR 0035) | 7.5 introduction | Partial | flag `"uplink"` of `get_channels_tr38901` (`src/get_channels_tr38901.cpp:286`; reversal `:440`), `get_channels_cdl` and `get_channels_tdl`; `channel_reverse` (`src/channel_reverse.cpp:54`) | With `"uplink"`, these generators return the transposed downlink (no conjugation, the same Doppler shift) with the two ends swapped, through `channel_reverse`; the other TR 38.901 functions (`get_channels_layout`, `get_channels_from_rays`, `gbsm_channel`) generate the downlink and leave the call of `channel_reverse` to the caller. Generating with Tx and Rx swapped instead (mirrored random fields) is exactly reciprocal only for `eod_offset_deg` = 0 and no O2I link (ssf_notes A7, D2). |
| Step 1a: scenario, GCS | 7.5 step 1a | Yes | `conf_file_read` (`src/qd_scenpar.cpp:690`); 23 files `data/config/3GPP_38.901_v19_*.conf` | One file per scenario and LOS/O2I state (one InF NLOS file per clutter type), also found by its short name (e.g. `UMa_NLOS`). The TR frequency limits are stated in the file comments only. |
| Step 1b–c: positions, LOS angles | 7.5 step 1b, 1c | Yes | `ssf_clusters` (`src/ssf_clusters.cpp:434`; LOS geometry `:580`) | Tx is the BS (downlink). Wrap-around: `init_link_states` (`src/layout_pipeline.cpp:925`; nearest image `:537`, lattice rule `src/qd_helpers_layout.hpp:94`) takes the image of the site (`layout.wrap`) nearest to the terminal and all distances of the link use it; `ssf_clusters` itself uses the positions it is given. |
| Step 1d–e: patterns, arrays, orientations | 7.5 step 1d, 1e | Yes | `gbsm_channel` (`src/gbsm_channel.cpp:636`) | `arrayant` in the LCS, Euler orientations (see 7.1). |
| Step 1f: UT speed and direction | 7.5 step 1f | Yes | `gbsm_channel` (`src/gbsm_channel.cpp:636`) | Positions per snapshot (path model `"phase"` or `"drift"`). |
| Step 1g: carrier frequency | 7.5 step 1g | Yes | `center_freq` [Hz] in all GBSM functions | The bandwidth matters only for 7.6.2. |
| Step 2: LOS/NLOS and indoor state | 7.5 step 2 | Yes | `init_link_states` (`src/layout_pipeline.cpp:925`; indoor state `:618`, LOS state `:711`, scenario file `:762`); `los_probability` (`src/los_probability.cpp:177`) | The layout draws the states from spatially correlated fields (see 3.6.3) and picks the scenario file of each link; direct callers draw them with their own SOS generators (section doc `src/gbsm_channel.cpp:217`). The LOS condition is a property of the file: LOS when `KF_mu > −30` dB (ssf_notes W1). |
| Step 3: path loss | 7.5 step 3 | Yes | `path_loss` (`src/path_loss.cpp:167`) | See 3.4.1. |
| Step 4: log-normal LSPs, frequency terms, fc floors | 7.5 step 4, Table 7.5-6 notes | Yes | `lsp_generate` (`src/lsp_generate.cpp:187`; per-link loop `:304`); `qd_gbsm_lsp_stats` (`src/qd_helpers_gbsm.hpp:330`; fc floor `:372`) | μ = P_μ + P_γ·lg(P_ω + max(fc, `LSP_fc_min`)), floors UMa 6, UMi 2, InH 6 GHz as in the notes. Returned `lsp`: DS in s, spreads in deg, K, SF, XPR linear; `lsp_mu`/`lsp_sigma` in the log domain. NLOS K "N/A" is `KF_mu` = −100 dB. |
| Step 4: SF standard deviation | 7.5 step 4 (σ_SF from Table 7.4.1-1) | Yes | `lsp_generate` input `sf_sigma_dB` (`src/lsp_generate.cpp:324`) | **Drift (default):** without `sf_sigma_dB` from `path_loss`, RMa and SMa LOS use the file value 5 dB instead of 4/6 dB before/after the breakpoint (conf comment; `tests/catch2_tests/test_lsp_generate.cpp:819`). The layout pipeline passes it. |
| Step 4: cross-correlation | 7.5 step 4 | Yes | Cholesky `src/lsp_generate.cpp:244`, symmetric root `:258`; matrix `src/qd_scenpar.cpp:311` | Default Cholesky in TR order [SF, K, DS, ASD, ASA, ZSD, ZSA]. XPR is an 8th, uncorrelated LSP (library extension) placed last, so it does not change the others. All 23 files are positive definite (`test_conf_files_v19.cpp:168`). The flag `"sqrtm"` selects the symmetric root (not TR). |
| Step 4: spread clipping (104°, 52°) | 7.5 step 4 | Yes | limits `src/lsp_generate.cpp:298`, applied `:328` | Default on; the flag `"noclip"` turns it off (not TR). |
| Step 4: co-sited sectors, different sites and floors | 7.5 step 4, Table 7.5-6 note 3 | Yes | `gbsm_init` (`src/gbsm_phases.cpp:547`); `gbsm_draw` floor offsets (`:337`) | One seed per site and scenario; sectors of a site share the LSPs; other sites need other seeds. **Drift:** floors are exactly uncorrelated only at equal horizontal positions; elsewhere a residual correlation up to about 0.16 remains (source comment `:333`, doc `:704`). |
| Step 4: LSP decorrelation distances | 7.5 step 4, Table 7.5-6 | Yes | `gbsm_draw` `"lsf"` generators (`src/gbsm_phases.cpp:116`); conf `*_lambda` | All distances match. Default SOS preset as in 3.4.4. `XPR_lambda` has no TR source. |
| Step 4: ZSD mean vs d2D, hUT, hBS, fc | Tables 7.5-7 to 7.5-12 | Yes | `src/qd_helpers_gbsm.hpp:411`; conf `ES_D_mu_*` | Written as ESD; the TR constant 0.01·1.5 is folded into `ES_D_mu`. Test `test_conf_files_v19.cpp:305`. |
| Step 4: ZOD offset μ_offset,ZOD | Tables 7.5-7 to 7.5-12 | Yes | `lsp_generate` EoD offset block (`src/lsp_generate.cpp:338`); conf `EoD_offset_*` | Output `eod_offset_deg` = −μ_offset,ZOD. UMa NLOS uses the v19 form with the fc = 6 GHz floor; UMi, SMa, InH, InF follow the TR (`test_lsp_generate.cpp:532`, `test_conf_files_v19.cpp:253`). **Drift (RMa NLOS, O2I):** the library uses the SMa form with the actual hBS, hUT and the gate hUT < 3.5 m; the TR fixes hBS = 35 m, hUT = 1.5 m and has no gate. Equal at 35/1.5 m; 0 instead of about 1° for hUT ≥ 3.5 m (from reading, not measured). |
| Step 4: InF DS with hall V/S | Table 7.5-6 Part-3 | Yes | DS term `src/qd_helpers_gbsm.hpp:389`; conf `DS_VS`, `DS_VS_a`, `DS_VS_b` | NLOS files hold the V/S of their calibration hall (4 or 4.55). **Drift (default):** `InF_LOS.conf` uses the average 4.27 for all halls, about ±0.024 in μ_lgDS (55.8 ns instead of 52.7 or 59.0 ns median) unless the caller sets `DS_VS`, as the InF layout presets do (conf comment; from reading, not measured). |
| Step 5: exponential cluster delays | 7.5 step 5, eq. 7.5-1/-2 | Yes | `ssf_clusters` (`src/ssf_clusters.cpp:434`); kernel `qd_ssf_tr` (`:28`; delays `:32`) | No sort: the TR's first cluster is the one with the smallest delay (W3). X_n from a spatially consistent field (D6). Delays in s relative to the LOS delay. Method `38.901` accepts one frequency only (D2). |
| Step 5: uniform delay distribution | 7.5 step 5 | No | – | Only the exponential distribution, which Table 7.5-6 prescribes for all scenarios. |
| Step 5: LOS delay scaling C_τ | 7.5 step 5, eq. 7.5-3/-4 | Yes | `qd_ssf_tr` (`src/ssf_clusters.cpp:41`) | **Drift:** K limited to ≥ −5 dB in the polynomial (ssf_notes W2; `tests/catch2_tests/test_ssf_clusters.cpp:351`). Without the limit (in C_τ, C_φ and C_θ together), the InH medians of configuration 1 at 6 GHz change by at most about 1 % with the **2016 parameters** (calibration study, section 5.3; not measured with v19.5.0). LOS chosen per scenario file, not per link (W1). |
| Step 6: cluster powers with per-cluster shadowing | 7.5 step 6, eq. 7.5-5/-6 | Yes | `qd_ssf_tr` (`src/ssf_clusters.cpp:47`); conf `r_DS`, `LNS_ksi` | Normalized in the log domain (W18). Z_n from the per-frequency `"clsf"` set (D6). |
| Step 6: LOS power and LOS cluster powers | 7.5 step 6, eq. 7.5-7/-8 | Yes | `qd_ssf_tr` (`src/ssf_clusters.cpp:66`); LOS slot `:697` | Output = coefficient powers of 7.5-30; the 7.5-8 powers are used inside the angle mapping only (D7, A16). |
| Step 6: −25 dB cluster removal | 7.5 step 6 | Yes | `qd_ssf_tr` (`src/ssf_clusters.cpp:63`) | Criterion on the 7.5-6 powers; a removed cluster keeps its slot with power 0, no renormalization (D5, A10; `test_ssf_clusters.cpp:372`). |
| Step 6: ray power P_n/M | 7.5 step 6 | Yes | `ssf_rays` (`src/ssf_rays.cpp:205`; `:576`) | M = `NumSubPaths` (20 in all files). The `_LB` methods use unequal ray powers (3.6.2). |
| Step 7: AOA/AOD with C_φ | 7.5 step 7, eq. 7.5-9 to 7.5-12, Table 7.5-2 | Yes | `qd_ssf_tr` (`src/ssf_clusters.cpp:73`; mapping `:88`, LOS alignment `:94`) | C_φ interpolated between table entries, constant outside (D5, A8). **Drift:** the K ≥ −5 dB limit also enters the LOS factor of 7.5-10 (W2). C_φ uses the cluster count before the −25 dB removal; the TR does not say which count (from reading, not measured). |
| Step 7: ZOA with C_θ, O2I ZOA = 90° | 7.5 step 7, eq. 7.5-14 to 7.5-17, Table 7.5-4 | Yes | `qd_ssf_tr` (`src/ssf_clusters.cpp:82`, `:88`); O2I center `:629` | C_θ as C_φ; non-monotonic entries used as given (A8). The caller passes the `o2i` flag per link (the layout pipeline does); the O2I file alone does not set 90°. |
| Step 7: ZOD with μ_offset,ZOD (CR 0043) | 7.5 step 7, eq. 7.5-19 | Yes | `qd_ssf_tr`; offset applied `src/ssf_clusters.cpp:628` | `eod_offset_deg` from `lsp_generate`, passed by the caller or the layout pipeline (omitted = 0). Applied in NLOS only; LOS follows 7.5-17 without offset, as in v19.5. |
| Step 7: ray offset angles | 7.5 step 7, eq. 7.5-13, 7.5-18, 7.5-20, Table 7.5-3 | Yes | `ssf_rays` (`src/ssf_rays.cpp:205`; c_ZSD `:514`, angles `:587`; table `src/qd_helpers_gbsm.hpp:29`); conf `PerClusterAS_*`, `PerClusterES_A`, `PerClusterES_D_scale` | c_ZSD = 3/8·10^μ_lgZSD from `lsp_mu` slice 5 (A18). Table 7.5-3 at M = 20; other M use a deterministic non-TR rule (W24). |
| Step 7: zenith wrap | 7.5 step 7 | Yes | `qd_gbsm_elev` (`src/qd_helpers_gbsm.hpp:135`); ray fold `src/ssf_rays.cpp:372` | **Drift (rare cases):** the same fold is applied to ZOD, which the TR states for ZOA only, and the azimuth is not flipped (ssf_notes A12, A23, D5; `test_ssf_clusters.cpp:454`). |
| Step 8: random coupling of rays | 7.5 step 8 | Yes | `ssf_rays` (`src/ssf_rays.cpp:530`) | Rank fields give independent random permutations within each cluster and sub-cluster, the TR's joint distribution (A20). Spatially consistent, kept per drop (D14). Not used by the `_LB` methods (7.6.2.2). |
| Step 9: per-ray XPR | 7.5 step 9, eq. 7.5-21 | Yes | `ssf_rays` (`src/ssf_rays.cpp:631`) | μ, σ from `lsp_mu`/`lsp_sigma` slice 7 in dB. The non-TR method `"quadriga"` uses a polarization rotation model instead. |
| Steps 1–9 shared by co-sited sectors | 7.5 step 9 | Yes | `ssf_rays` | Ray data are antenna-free; sectors differ only in the channel call. |
| Step 10: initial phases | 7.5 step 10 | Yes | `ssf_rays` (`src/ssf_rays.cpp:603`); `gbsm_draw` (`src/gbsm_phases.cpp:725`) | Uniform in (−π, π) from a spatially consistent field; stored as Jones entries (θθ, φθ, θφ, φφ). The flag `"nophase"` sets them to 0 (not TR). |
| Step 11: NLOS coefficient | 7.5 step 11, eq. 7.5-22 to 7.5-24 | Yes | `gbsm_channel` (`src/gbsm_channel.cpp:636`; planar call `:924`); `get_channels_planar` (`src/get_channels_planar.cpp:140`; patterns `:297`, F_rx^T·M·F_tx and phase `:349`) | **Drift (between links):** each NLOS path also gets the phase −2π(d3D + cτ)/λ, which eq. 7.5-22 does not have. It does not change the statistics of one link with random initial phases or the tap powers of the TR methods. Between separately dropped UTs it removes the correlation of the single-frequency channel (calibration study, section 5.6: at most about 0.04 in all UT settings; for metric 6 of Table 7.8-5, see 3.8.3; a recipe that removes the phase is in the spatial-consistency notes, `src/gbsm_channel.cpp:414`). Below one wavelength neither form matches a UT moved within one drop. **Drift (wideband only):** delays are per element pair including the array geometry (7.6.2.1 always on), 0.2–2.3 ns on large arrays, where 7.5 uses one delay per cluster (ssf_notes section 14, D27). |
| Step 11: Doppler term | 7.5 step 11, eq. 7.5-22, 7.5-25 | Yes | `ssf_paths` (`src/ssf_paths.cpp:115`; `:246`, `:277`) via `gbsm_channel` | Displacement form, equal to r̂·v·t while r̂ is fixed (A25, path model `"phase"`). `"drift"` is a non-TR path model (D11). Test `tests/catch2_tests/test_ssf_paths.cpp:217`. |
| Step 11: sub-clusters of the two strongest clusters | 7.5 step 11, eq. 7.5-26 to 7.5-28, Table 7.5-5 | Yes | `ssf_rays` (selection `src/ssf_rays.cpp:486`, groups `:343`, delays `:576`); c_DS `qd_gbsm_cds` (`src/qd_helpers_gbsm.hpp:225`) | Strongest = largest coefficient power; LOS and GR never split; only for M = 20 and the methods `38.901` and `38.901_MF` (A17, D13). c_DS = 3.91 ns where the TR gives N/A. UMa c_DS floor: see the UMa parameters row in 3.5. |
| Step 11: LOS coefficient | 7.5 step 11, eq. 7.5-29 | Yes | `ssf_rays` (`src/ssf_rays.cpp:408`); `get_channels_planar` (`src/get_channels_planar.cpp:349`) | Jones matrix diag(1, −1), phase from d3D, geometric angles. |
| Step 11: K-factor combination | 7.5 step 11, eq. 7.5-30 | Yes | `ssf_clusters` (`src/ssf_clusters.cpp:697`); `ssf_paths` (`src/ssf_paths.cpp:209`) | Already in the coefficient powers (D7). LOS and the first sub-cluster are two taps at delay 0: one more tap than the TR, same sum (`test_gbsm_channel.cpp:583`). `kf_ratio` is a non-TR option. |
| Step 12: path loss and shadowing | 7.5 step 12 | Yes | `ssf_paths` (`src/ssf_paths.cpp:302`); `gbsm_channel`; `get_channels_from_rays` (`src/layout_pipeline.cpp:2502`; link gain `:1477`) | `link_gain_dB` = −PL − O2I + 10·lg SF per snapshot, computed by the layout pipeline or passed by direct callers (D24); `gbsm_channel` takes 0 dB when it is omitted. |

#### Parameter tables

The scenario files hold the values of Table 7.5-6 and Tables 7.5-7 to 7.5-12; the formulas that use them are rows of the model steps above (step 4 and later).

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| UMi parameters | Table 7.5-6 Part-1, Table 7.5-8 | Yes | `3GPP_38.901_v19_UMi_*.conf` | All values match. The NLOS ZOD offset is also used in `UMi_NLOS_O2I`; the TR note covers only the ZSD, so this is the library's reading. |
| UMa parameters | Table 7.5-6 Part-1, Table 7.5-7 | Yes | `3GPP_38.901_v19_UMa_*.conf` | All values match, including the Rel-19 DS, ASA, ZSA, c_ASD and ZOD offset. **Drift (interpretation):** `PerClusterDS_fc_min = 6` applies the fc floor of note 6 also to c_DS: 3.91 instead of 4.71 ns at 3.5 GHz (ssf_notes section 15). |
| RMa parameters | Table 7.5-6 Part-2, Table 7.5-9 | Yes | `3GPP_38.901_v19_RMa_*.conf` | All table values match. **Drifts:** ZOD offset formula, LOS `SF_sigma` fallback (rows above). |
| InH parameters | Table 7.5-6 Part-2, Table 7.5-10 | Yes | `3GPP_38.901_v19_InH_*.conf` | All values match; the 6 GHz floor also applies to the ZSD frequency terms (note 4 of 7.5-10). |
| InF parameters | Table 7.5-6 Part-3, Table 7.5-11 | Yes | `3GPP_38.901_v19_InF_*.conf` | All values match; σ_SF per sub-scenario from Table 7.4.1-1. **Drift:** InF LOS V/S default (row above). |
| SMa parameters | Table 7.5-6 Part-4, Table 7.5-12 | Yes | `3GPP_38.901_v19_SMa_*.conf` | All values match, including the ZOD offset (h_cl = 3.5 m) and c_DS without fc floor. **Drift:** LOS `SF_sigma` fallback. |

### 3.6 Additional modelling components (7.6)

#### 3.6.1 Oxygen absorption (7.6.1)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Oxygen loss per cluster | 7.6.1, eq. 7.6-1, Table 7.6.1-1 | Yes | `ssf_paths` (`src/ssf_paths.cpp:115`; applied `:303`; table `qd_gbsm_oxygen`, `src/qd_helpers_gbsm.hpp:257`); `attach_terminals` (`src/layout_pipeline.cpp:2801`; large scale `:2956`, RSRP `:2973`); flag `"oxygen"` of these functions and of `gbsm_channel`, `get_channels_from_rays`, `get_channels_layout` and `get_channels_tr38901` | Off by default. Table at 52–68 GHz, linear interpolation, 0 outside (W27). Loss from each path's own length (sub-cluster rays up to +0.13 dB, A24), also in the RSRP. The large-scale rule of `attach_terminals` uses the LOS distance d3D. This extends the TR, which defines no oxygen loss for that rule; in NLOS, d3D is a lower bound of the path length. τ_Δ is not added; the layout pipeline always passes the absolute TOA. **Drift:** for `38.901` without absolute TOA (direct `ssf_clusters` calls without `abs_toa`, or user scenario files without `absTOA_mu`), τ_Δ = min τ′_n is missing, so the NLOS loss is too low (60 GHz p99: UMi 0.71 dB, UMa 1.28 dB; ssf_notes A19, section 14). |
| Oxygen loss across a large bandwidth | 7.6.1, eq. 7.6-2 | No | – | Evaluated at each `center_freq` only (A24). |

#### 3.6.2 Large bandwidth and large antenna array (7.6.2)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Per-element, per-ray propagation delay | 7.6.2.1, eq. 7.6-3, 7.6-4 | Yes | `get_channels_planar` (`src/get_channels_planar.cpp:140`; `:348`); flag `"rays"` of `gbsm_channel` | Delay τ − r̂·d/c per element pair; the frequency dependence comes through a frequency response. Taps use one power-weighted mean delay per tap and element pair. The B > c/D test is the caller's. |
| Random per-ray angle offsets | 7.6.2.2 item 1, eq. 7.6-5 | Yes | `ssf_rays` (`src/ssf_rays.cpp:553`), methods `"38.901_LB"`, `"38.901_MF_LB"` | U(-2, 2) from the four coupling blocks of the per-frequency `"ray"` set (blocks 0 to 3, at `SC_lambda`); no coupling of step 8. Test `tests/catch2_tests/test_ssf_rays.cpp:192`. |
| Intra-cluster ray delays | 7.6.2.2 item 2 | Yes | `ssf_rays` (`src/ssf_rays.cpp:553`), methods `"38.901_LB"`, `"38.901_MF_LB"`; block 14 of the `"ray"` set (`src/gbsm_phases.cpp:175`) | Minimum-subtracted as in the TR; one tap per cluster, no sub-clusters. The field (block 14 of the per-frequency `"ray"` set) decorrelates at λ_τ = 1.6·c·c_DS/c_ASA instead of `SC_lambda` (documented deviation; with `SC_lambda` the taps of separate drops stay correlated in UMa; `test_ssf_rays.cpp:877`). `quadriga` keeps its zero-mean delays (D15). |
| Unequal ray powers | 7.6.2.2 item 3, eq. 7.6-6, 7.6-7 | Yes | `ssf_rays` (`src/ssf_rays.cpp:553`), methods `"38.901_LB"`, `"38.901_MF_LB"` | Exponent in the form of clause 8.4 (eqs. 8.4-23, 8.4-24), √2·abs(α) without division by the spread in degrees: eq. 7.6-6 as printed depends on the angle unit. |
| Number of rays from bandwidth and aperture | 7.6.2.2 item 4, eq. 7.6-8 | Partial | `init_link_states` (`anchor = [anchor_freq, bandwidth, n_ray_max]`), `generate_rays` (`src/layout_pipeline.cpp:2321`; ray count `:1233`); `calc_aperture` (`src/pattern_metrics.cpp:541`) | Per site, scenario and frequency with M_ZOD = 1 (the per-link ZSD would make the count depend on the other terminals; in the calibration setups M_ZOD was 1 or did not change M); M_min = `NumSubPaths`, default M_max 100. Manual path: the caller sets `NumSubPaths`. |

#### 3.6.3 Spatial consistency (7.6.3)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Spatially consistent cluster and ray variables | 7.6.3.1 | Yes | `gbsm_init` (`src/gbsm_phases.cpp:547`), `gbsm_draw` (`:725`; `"cluster"` set `:140`, `"ray"` set `:175`) | SOS fields at `SC_lambda` for delays, shadowing, signs and offsets, coupling ranks, XPR, phases, η; slots keep the cluster identity (W3, A2). The 7.5 steps stay discontinuous under spatial consistency (documented jumps, ssf_notes section 2). **Drift:** the offsets Y_n are kept along a track together with the signs; the TR keeps only the signs (D5, A1). Separately dropped UTs keep correlated taps over 0.3–0.8·`SC_lambda` (TR-literal); their single-frequency channel is nearly uncorrelated because of the path phase (Step 11: NLOS coefficient). |
| Correlation distances | Table 7.6.3.1-2 | Yes | conf `SC_lambda`, `LOS_state_lambda`, `IO_state_lambda` | All values match. `init_link_states` reads `LOS_state_lambda` (`src/layout_pipeline.cpp:732`; InF with a given `d_clutter`: d_clutter/2, `:737`) and draws the indoor state at 50 m, the `IO_state_lambda` of all files (`src/qd_helpers_layout.hpp:729`). |
| Procedure A (cluster updates for moving UT/BS) | 7.6.3.2, eq. 7.6-9 to 7.6-14 | No | – | Not implemented (ssf_notes D1, section 16). Instead: path models `"phase"` (fixed delays and angles, displacement phase only) and `"drift"` (fixed scatterers, geometry per position, non-TR; D11). A layout track gets new clusters only at segment boundaries, where `crossfade_segments` (`src/crossfade_segments.cpp:81`) joins the channels (non-TR). |
| Procedure B | 7.6.3.2, eq. 7.6-15 to 7.6-17f | No | – | Dropped after measurement: as written it gives 0.47–0.74 (NLOS) and 0.14–0.19 (LOS) of the input spreads (ssf_notes D1, section 2). |
| LOS/NLOS and indoor state | 7.6.3.3 | Yes | `init_link_states` (`src/layout_pipeline.cpp:925`; LOS field `:711`, p_LOS `:753`); `los_probability` (`src/los_probability.cpp:177`); `sos_rand` | The LOS state of each link is a spatially correlated uniform field per site, image and family compared with p_LOS; the indoor state of each terminal is drawn from correlated fields. Both are stored in `layout.links` and can be edited before the rays are generated. **Drift:** the states are drawn at the first position of a segment and kept along it, so a moving UT changes its LOS state only at segment boundaries (API doc `src/layout_pipeline.cpp:892`). |
| Soft LOS state | 7.6.3.3, eq. 7.6-18, 7.6-19 | Partial | `los_probability` output `soft_los` (`src/los_probability.cpp:362`) | 7.6-18 per frequency with the caller's G (`rnd_g`); the two channel runs and their combination (7.6-19) are the caller's. Test `test_los_probability.cpp:447`. |
| O2I parameters | 7.6.3.3 | Yes | `o2i_loss` (`src/o2i_loss.cpp:85`; `:179`); `init_link_states` (`src/layout_pipeline.cpp:925`; `o2i_rnd` `:625`, `o2i_loss` call `:692`) | Called with spatially consistent `rnd` at the first position of each terminal (`o2i_rnd` of `layout.links`); direct callers of `o2i_loss` supply them. |
| Same floor correlated, different floors not | 7.6.3.3 | Yes | `gbsm_draw` floor IDs (`src/gbsm_phases.cpp:315`) | **Drift:** residual floor correlation, see 3.5 step 4. |
| Correlation among TRPs, uncorrelated states | 7.6.3.4, Tables 7.6.3.4-1/-2 | Yes | seed rule of `gbsm_init` (`src/gbsm_phases.cpp:547`) | One seed per site and scenario; LOS, NLOS and O2I scenarios need different seeds (W21). |

#### 3.6.4 Blockage (7.6.4)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Blockage model A | 7.6.4.1, eq. 7.6-20 to 7.6-28 | Yes | `blocker_loss` (`src/blocker_loss.cpp:87`); flags `"blockage"` and `"selfblock"` of `init_link_states` and `get_channels_tr38901`, input `blockage` of `init_link_states`; blocker fields `blockers_at` (`src/qd_helpers_layout.hpp:818`); applied per ray and snapshot by the layout hook (`src/layout_pipeline.cpp:1723`) | Library choices: azimuth from two Gaussian fields (no barrier at 0°); self-blocking region turns with the heading only; mode from the grip (`set_grip`, flag `"grip"`), landscape without a grip; InF uses the InH values (the TR has none); last-bounce scatterer as source where the ray data have it (non-TR). Applied in the layout channels, the `"rsrp"` attachment and the QRT export; the coupling-gain attachment ignores the blockers. **Drift:** the loss is computed per ray from the ray angles; step c computes it per cluster from the cluster angles and applies it to all its rays. A cluster that straddles a region edge loses part of its power instead of all or none, so deep losses of whole clusters are rarer and partial losses more frequent (from reading, not measured). Tests `tests/catch2_tests/test_blocker_loss.cpp`, `test_get_channels_tr38901.cpp:946`. |
| Blockage model B | 7.6.4.2, eq. 7.6-29, 7.6-30 | Yes | `screen_loss` (`src/screen_loss.cpp:78`); `layout.screens` (`layout_screens`, `include/quadriga_layout.hpp:90`); applied per ray and snapshot by the layout hook (`src/layout_pipeline.cpp:1723`); input `ray_loss_dB` of `gbsm_channel` | Loss per ray; NLOS and GR rays use the last-bounce scatterer as source where the ray data have it (non-TR), else the TR plane wave. Screens move on straight lines; an optional range per screen leaves out distant ones. The coupling-gain attachment ignores them. Test `tests/catch2_tests/test_screen_loss.cpp`. |

#### 3.6.5 Correlation modelling for multi-frequency simulations (7.6.5)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Multi-frequency rules | 7.6.5 | Yes | `lsp_generate`, `ssf_clusters`, `ssf_rays`; per-frequency random sets `"clsf"` and `"ray"` | Same LSP random values at all frequencies, Z_n and steps 8–11 per frequency (D14). Method `38.901` rejects more than one frequency because 7.5 cannot keep delays and angles frequency-independent (A3, D2); use `38.901_MF`. The layout pipeline runs `38.901` once per frequency with these rules (`src/layout_pipeline.cpp:1341`); `get_channels_tr38901` uses `38.901_MF` for several frequencies. |
| Alternative generation method | 7.6.5.1, eq. 7.6-30a to 7.6-30m | Yes | `ssf_clusters` method `38.901_MF` (`src/ssf_clusters.cpp:434`; kernel `qd_ssf_mf` `:113`) | TR-literal, including "wrap, then scale by √(1+K)" with its LOS jumps; none of the 7.5 rules added (D1, A4). Anchor LSPs are an input (`lsp_anchor`). Added: the 7.5 zenith fold on the final zenith angles (W4). Tests `test_ssf_clusters_mf.cpp:169`. |

#### 3.6.6 Time-varying Doppler shift (7.6.6)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Time-varying Doppler | 7.6.6, eq. 7.6-31 | Yes | `ssf_paths` (`src/ssf_paths.cpp:246`, `:277`) | Displacement form, exact for any trajectory while r̂ is fixed (A25). |

#### 3.6.7 UT rotation (7.6.7)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| UT rotation | 7.6.7 | Yes | `gbsm_channel` (`src/gbsm_channel.cpp:636`) `rx_orientation`, `tx_orientation` per snapshot | Euler angles (7.1). |

#### 3.6.8 Explicit ground reflection model (7.6.8)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Ground reflection path | 7.6.8, eq. 7.6-32 to 7.6-40 | Yes | `ssf_clusters` (GR block `src/ssf_clusters.cpp:587`); `ssf_rays` (`src/ssf_rays.cpp:408`); `ssf_paths` (`src/ssf_paths.cpp:225`); key `GR_enabled` (0 or 1) | Off in all files (TR optional); switched on per scenario file or with the `scenpar` input of `generate_layout` and `get_channels_tr38901`. GR slot power K/(K+1)·(d3D/d_GR)²·R², coefficient diag(R∥, −R⊥)/R, equal to the TR form (W7). Additive, no renormalization, as written (median +1.6 dB link power in UMi LOS; A14). Test `test_ssf_clusters.cpp:517`. |
| Ground permittivity | 7.6.8, eq. 7.6-41, 7.6-42, Table 7.6.8-1 | Partial | `lsp_generate` output `gr_eps` (`src/lsp_generate.cpp:370`) | Sign convention of eq. 7.6-40 (imaginary part ≤ 0). **Drift:** the library's dry/medium/wet fits; only very dry ground agrees with the table (3.5 GHz medium 16.87 − j0.67 vs 13.23 − j1.39, wet −j1.65 vs −j3.93; source comment `:365`). The caller can pass table values as `gr_eps`. |

#### 3.6.9 Absolute time of arrival (7.6.9)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Absolute time of arrival | 7.6.9, eq. 7.6-43, 7.6-44, Table 7.6.9-1 | Yes | `lsp_generate` (`src/lsp_generate.cpp:355`); `ssf_clusters` (`src/ssf_clusters.cpp:669`); conf `absTOA_*`; `generate_layout` InF and InH presets (`absTOA_Lmax` of the hall or office) | All values match, including the 2L/c bound. Spatially consistent, NLOS files only (including O2I; the TR does not say whether O2I counts as NLOS). Tests `test_ssf_clusters.cpp:476`, `test_lsp_generate.cpp:908`. |

#### 3.6.10 Dual mobility (7.6.10)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Doppler with Tx and Rx moving | 7.6.10, eq. 7.6-45 | Yes | `ssf_paths` (`src/ssf_paths.cpp:246`); `gbsm_draw` flag `"dual"` | Both ends in the displacement form; mirrored random fields for swap reciprocity (D2, A7, A26). |
| Mobile scatterers | 7.6.10, eq. 7.6-46 | No | – | No α, D term (ssf_notes section 16). |

#### 3.6.11 Sources of EM interference (7.6.11)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Sources of EM interference | 7.6.11 | n/a | – | The TR defines no model; interferer links use the existing scenarios. |

#### 3.6.12 Embedded devices (7.6.12)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Embedded devices | 7.6.12 | No | – | No L_embedded; the caller can add it to `link_gain_dB`. |

#### 3.6.13 Near-field channel model (7.6.13)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Near-field LOS (element-wise phase and patterns) | 7.6.13, eq. 7.6-50, 7.6-51 | Yes | `get_channels_spherical` (`src/get_channels_spherical.cpp:226`; exact distance and angles per element pair, also the ground reflection through the image of each Tx element); `gbsm_channel` (`src/gbsm_channel.cpp:636`) with rays that hold `nf_scale` (flag `"nearfield"` of `ssf_rays`, `init_link_states` and `get_channels_tr38901`) | With `nf_scale`, the path model `"phase"` computes the LOS and GR rows per element pair at the ray-data positions; the patterns are read at the angles of each pair (the optional eq. 7.6-51). `"drift"` gives all paths spherical waves from the scatterers of `ssf_scatterers`, which is not the rule of eq. 7.6-47 to 7.6-49; rays with `nf_scale` throw with `"drift"`. Tests `tests/catch2_tests/test_gbsm_channel.cpp:1217`, `test_get_channels_tr38901.cpp:907`. |
| Near-field NLOS (s_TRP, s_UE) | 7.6.13, eq. 7.6-47 to 7.6-49, Table 7.6.13-1 | Partial | `ssf_rays` flag `"nearfield"` (`nf_scale`, `src/ssf_rays.cpp:455`); `gbsm_channel` (`qd_nf_tx_gain`, `src/gbsm_channel.cpp:19`) | TRP side (eq. 7.6-47) with the `NF_*` keys: s_TRP = 1 for the NF_k1 clusters of largest power per frequency, else Beta(NF_alpha, NF_beta) by the inverse CDF of a spatially consistent uniform (block 9 of the `"cluster"` set), shared by the frequencies; L = d3D + c·delay of each ray (the TR uses the cluster delay for the weaker clusters; equal except in the _LB methods). The UT side (eq. 7.6-48) and element-wise patterns (eq. 7.6-49) are not modeled. Scenarios without NF values (RMa, SMa) keep plane waves for NLOS. Test `test_ssf_rays.cpp:1136`. |

#### 3.6.14 Spatial non-stationarity channel model (7.6.14)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| SNS at the TRP, blocker-based | 7.6.14.1.2, eq. 7.6-52 | No | – | |
| SNS at the TRP, stochastic visibility regions | 7.6.14.1.3, eq. 7.6-53 to 7.6-58 | Yes | `ssf_rays` flag `"sns"` (`src/ssf_rays.cpp:433`; `qd_sns_link_regions`, `src/qd_helpers_sns.hpp:150`) with columns 10·N to 14·N + 4 of the `"cluster"` set (`src/gbsm_phases.cpp:140`); applied at the Tx array by `gbsm_channel` (`src/gbsm_channel.cpp:636`; block `:768`; `qd_sns_tx_gain`, `src/qd_helpers_sns.hpp:184`); flag `"sns"` of `init_link_states` (layout channels and `"rsrp"` attachment) and `get_channels_tr38901` | All methods and both path models. Library rules where the TR leaves the choice open: Pr_sns by the exact inverse CDF of the truncated normal; V_n clipped to [0, 1]; P_n in dB is the cluster power at the frequency with LOS as a cluster (its K-factor share); the ground-reflection ray shares the LOS region; the draws are the same for all frequencies, V_n follows the cluster powers of each frequency. API difference: the region is stored relative to the array size and to the departure azimuth of the cluster, and each Tx array maps it to its own horizontal axis (as `calc_aperture`) and local z, so co-sited sectors share the region; W and H are the spans of `calc_aperture`; a single element gives α = 1. `export_rays_qrt` rejects rays with regions. Tests `tests/catch2_tests/test_ssf_rays.cpp:981`, `test_attach_terminals.cpp:943`, `test_get_channels_tr38901.cpp:880`. |
| SNS at the UT (grip attenuation) | 7.6.14.2, Tables 7.6.14.2-1/-2 | Yes | `generate_antenna` type `3GPP-UT` with `grip` (losses in `qd_grip_factors`, `src/generate_antenna.cpp:530`); `set_antenna` (`src/qd_layout.cpp:1419`) and the layout CSV column `grip` (one array per band in `qd_eval`, `src/qd_layout.cpp:823`); flag `"grip"` of `get_channels_tr38901` | All values of Table 7.6.14.2-2; bands below 1 GHz (locations 4 and 8 only), 1 to 8.4 GHz and 14.5 to 15.5 GHz, others throw. The random choice of Table 7.6.14.2-1 (90 % of the UTs, 58/29/13 %) and the orientations of clause 7.3 and Table 7.8-6C are made by `set_grip` (`src/qd_layout.cpp:1642`; the flag `"fixed"` keeps the orientations), one grip per terminal for all bands. Tested against the table in `tests/catch2_tests/test_generate_antenna.cpp:1289`, through the layout in `test_set_antenna.cpp`, `test_set_grip.cpp` and `test_attach_terminals.cpp:878`. |

#### 3.6.15 Number of cluster variability model (7.6.15)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Number-of-cluster variability | 7.6.15, Table 7.6.15-1 | Yes | `ssf_clusters` `n_cluster` (`src/ssf_clusters.cpp:544`, `:578`); conf `NumClusters`, `NumClusters_min` | Files hold N + 1 in both keys (D4, A9); ranges match the table; the choice is the caller's (W11). Test `test_ssf_clusters.cpp:407`. |

#### 3.6.16 Polarization power variability model (7.6.16)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Polarization power variability | 7.6.16, eq. 7.6-59 to 7.6-62 | Yes | `ssf_rays` flag `"polvar"` (`src/ssf_rays.cpp:631`); flag `"polvar"` of `init_link_states`; key `PolVar_sigma` | Off by default; not a flag of `get_channels_tr38901`. 3 dB in all files; NLOS rays only, TR methods only. **Drift:** η from spatially consistent fields at `SC_lambda` instead of independent draws (same marginals; A22). |

### 3.7 Channel models for link-level evaluations (7.7)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| CDL-A to CDL-E tables | 7.7.1, Tables 7.7.1-1 to 7.7.1-5 | Yes | `get_channels_cdl` (`src/get_channels_cdl.cpp:183`; table `src/qd_helpers_channel.cpp:1172`) | As printed; one path per row, the LOS row first in CDL-D and CDL-E. Test against a transcription `tests/catch2_tests/test_link_level_table.cpp:250`. |
| CDL step 1: ray angles | 7.7.1 step 1, eq. 7.7-0a | Yes | `get_channels_cdl` (`src/qd_helpers_channel.cpp:1493`) | Offsets of Table 7.5-3 times the cluster widths (scaled with the flag `"scale"`); elevations are not folded, so rays continue over the poles. Tests `tests/catch2_tests/test_get_channels_cdl.cpp:242`, `:464`. |
| CDL step 2: random coupling | 7.7.1 step 2 | Yes | `get_channels_cdl` (`src/qd_helpers_channel.cpp:1485`) | AOA keeps the offset order, AOD, EOD and EOA are shuffled independently per row and realization, with one seed per table row, so the window does not change the fading of the other rows; no sub-clusters. Test of the mean over the 20 × 20 offsets `tests/catch2_tests/test_get_channels_cdl.cpp:325`. |
| CDL step 3: per-ray XPR | 7.7.1 step 3, eq. 7.7-0b | Yes | `get_channels_cdl` (`src/qd_helpers_channel.cpp:1500`) | The XPR of the model on the cross-polar entries, four random phases per ray (eq. 7.5-28). Test `tests/catch2_tests/test_get_channels_cdl.cpp:393`. |
| CDL step 4: coefficients | 7.7.1 step 4 | Yes | `get_channels_cdl` via `gbsm_channel` (`src/qd_helpers_channel.cpp:1510`) | Path model `"phase"`, rays summed per row; the LOS ray has no random phase. Delays per port pair (mean over the rays, with the travel time across the arrays). Tests `tests/catch2_tests/test_get_channels_cdl.cpp:187`, `:439`. |
| Brick-wall window | 7.7.1 | Yes | `window` of `get_channels_cdl` and `get_channels_tdl` (`src/qd_helpers_channel.cpp:1392`) | Read as a window on the scaled delays, both limits included; the TR does not say what it limits. Test `tests/catch2_tests/test_link_level_table.cpp:556`. |
| TDL-A to TDL-E tables | 7.7.2, Tables 7.7.2-1 to 7.7.2-5 | Yes | `get_channels_tdl` (`src/get_channels_tdl.cpp:180`; table `src/qd_helpers_channel.cpp:1172`) | The rows of the CDL table of the same letter, with the last TDL-E delay 20.6519 as printed (`src/qd_helpers_channel.cpp:1293`); one path per row, the LOS row first in TDL-D and TDL-E. Tests `tests/catch2_tests/test_get_channels_tdl.cpp:415`, `:464`. |
| Jakes Doppler spectrum per tap, Ricean first tap | 7.7.2 | Yes | `max_doppler` of `get_channels_tdl` (`src/get_channels_tdl.cpp:272`) | A sum of `n_sin` waves (default 32) at the angles 2π(k + u)/N with random phases, per path, port pair and realization; averaged over realizations, the autocorrelation is J0. The kurtosis is 2 − 1/N instead of 2 (1.969 at N = 32). The LOS path rotates at 0.7 f_D with one random phase per realization. Tests `tests/catch2_tests/test_get_channels_tdl.cpp:152`, `:202`, `:241`, `:336`. |
| Delay scaling | 7.7.3, eq. 7.7-1, Tables 7.7.3-1/-2 | Yes | `ds` of `ds_kf` in `get_channels_cdl` and `get_channels_tdl` (`src/qd_helpers_channel.cpp:1316`) | The delays are normalized to the exact RMS delay spread (LOS included), also after a change of K. Tests `tests/catch2_tests/test_link_level_table.cpp:296`, `tests/catch2_tests/test_get_channels_tdl.cpp:415`. |
| Spatial filter: isotropic | 7.7.4.1, eq. 7.7-2 | Yes | `generate_antenna` type `iso` (`src/generate_antenna.cpp:842`; `qd_generate_arrayant_iso` `:182`); `get_channels_tdl` without a beam (default) | |
| Spatial filter: rectangular mask | 7.7.4.1, eq. 7.7-3 | Yes | `tx_beam_deg`, `rx_beam_deg`, `beam_dir_deg` of `get_channels_tdl` (`src/qd_helpers_channel.cpp:1150`) | On the angles of the CDL rows of the same letter, in the frame of the beam, edges included; widths in azimuth and elevation, pointing at the strongest row or a given direction. Tests `tests/catch2_tests/test_link_level_table.cpp:377`, `tests/catch2_tests/test_get_channels_tdl.cpp:498`. |
| Spatial filter: ITU-R M.2135 pattern | 7.7.4.1, Fig. 7.7.4-2 | Partial | `generate_antenna` type `3GPP` (`src/generate_antenna.cpp:842`; `qd_tr38901_element` `:303`) | The library element is the 7.3 pattern, not the M.2135 sector pattern (from reading, not measured). |
| Spatial filter: generation procedure | 7.7.4.2, eq. 7.7-4 | Partial | `tx_beam_deg`, `rx_beam_deg`, `beam_dir_deg` of `get_channels_tdl` (`src/qd_helpers_channel.cpp:1150`); `interpolate_pattern` (`src/interpolate_pattern.cpp:137`); `rotate_pattern` (`src/pattern_transform.cpp:80`) | `get_channels_tdl` applies eq. 7.7-4 with the rectangular mask or the isotropic filter and points a beam at the dominant (strongest) row or a given direction. Not included: other filter patterns, and filtering after the angle scaling of step 1 (the beams act on the table angles). |
| CDL angle translation and scaling | 7.7.5.1, eq. 7.7-5 to 7.7-6b, Table 7.7.5.1-1 | Yes | `spread_deg`, `mean_deg`, flags `"keeplos"`, `"scale"` of `get_channels_cdl` (`src/qd_helpers_channel.cpp:1327`) | Scale factors computed (Annex A.5) on the centered cluster angles, not taken from Table 7.7.5.1-1; cluster widths fixed by default (flag `"scale"`). Two sentences of the TR also scale the ray offsets. They date from v17.0.0, when eq. 7.7-5 scaled the ray angles; eq. 7.7-5 keeps the widths fixed, and fixed widths are closer to the target for CDL-D and -E. Tests `tests/catch2_tests/test_link_level_table.cpp:702`, `:758`. |
| TDL correlation matrix | 7.7.5.2 | Yes | `corr` of `get_channels_tdl` (`src/get_channels_tdl.cpp:180`; roots `:224`, product `:320`); `qd_hermitian_root` (`src/qd_helpers_shared.hpp:682`); `spatial_correlation` (`src/spatial_correlation.cpp:97`); `corr` of `get_channels_cdl` (`src/qd_helpers_channel.cpp:1522`) | One complex matrix over the port pairs, for all fading paths or one per path, applied to the fading part by its Hermitian root (eigenvalue decomposition; eigenvalues down to −1e-3 times the largest diagonal value, as in matrices typed with 4 digits, are set to 0); the LOS path is not correlated. `spatial_correlation` builds the ULA and cross-polarized matrices of TS 36.101 and TS 38.101-4 in library port order for the downlink; the uplink matrices of TS 36.104 and TS 38.104 follow from reversing the channel. The matrix of a CDL model between real arrays is the output `corr` of `get_channels_cdl`; the other options of the TR (IID, from a system-level model) are passed as `corr` directly. Tests `tests/catch2_tests/test_get_channels_tdl.cpp:644`, `:723`, `:750`, `:840`, `tests/catch2_tests/test_spatial_correlation.cpp:69`, `:114`. |
| K-factor of CDL/TDL-D and -E | 7.7.6, eq. 7.7.6-1, 7.7.6-2 | Yes | `kf_dB` of `ds_kf` in `get_channels_cdl` and `get_channels_tdl` (`src/qd_helpers_channel.cpp:1297`) | The fading powers change, the LOS power stays (eq. 7.7.6-1), and the delays are renormalized; ±Inf removes the LOS or the fading rows. Tests `tests/catch2_tests/test_link_level_table.cpp:296`, `tests/catch2_tests/test_get_channels_tdl.cpp:384`. |

### 3.8 Channel model calibration (7.8)

The [calibration study](../tools/calibration_study/report.md) compares the library at commit 72eb4501 with the large-scale and full calibrations, the 2017 oxygen case, metrics 3 to 6 of spatial-consistency configuration 1 and the InF calibration. The comments give its scope and exceptions. The study is not part of the test suite, and no automatic test uses the curves. It predates the large-bandwidth rays, the blockage models, the near-field model and the visibility regions. Sample directions of the handheld UT patterns are tested separately (3.3). The rows also state what the library can supply for each setup.

#### 3.8.1 Large scale calibration (7.8.1)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Large-scale setup | 7.8.1, Tables 7.8-1, 7.8-1A | Partial | `generate_layout` (`src/generate_layout.cpp:1419`; hexagonal presets `:734`, `:735`); `init_link_states` (`src/layout_pipeline.cpp:925`; LOS field `:711`, O2I fields `:625`); `attach_terminals` (`src/layout_pipeline.cpp:2801`; large-scale gain `:2956`, RSRP `:2973`); `path_loss`, `lsp_generate` (SF), `los_probability`, `o2i_loss`, `generate_antenna`; `get_channels_tr38901` | The hexagonal layout with wrap-around (`UMa`, `UMi`), the UT drop, per-link loss, SF, LOS state, O2I, the tilted vertical array and the attachment of each UT to its serving cell by the large-scale gain (default) or by RSRP (flag `"rsrp"`) exist. The DFT virtualization is the caller's. |
| Large-scale metrics: coupling loss, geometry | Table 7.8-1 | Partial | `acdf` (`src/acdf.cpp:66`) | CDFs only; coupling loss and SIR are the caller's. |
| Large-scale comparison with 3GPP results | 7.8.1 | Yes | `tools/calibration_study/report.md` | R1-2506406 (UMi and UMa at 6 and 7 GHz; SMa at 7 GHz with ISD 1299 and 1732 m): all 18 medians of coupling gain, SIR and SINR are within 1 dB and in the range of the sources (section 3.1). R1-165974 (UMi, UMa and InH at 6, 30 and 70 GHz; TR 38.900 v14.0.0): the UMi and UMa coupling gains at 30 and 70 GHz are 1.8 to 3.9 dB high. With only the old loss of infrared reflecting glass restored, the absolute difference is 0.3 to 0.8 dB (sections 4.1 and 5.2); smaller differences, including InH, remain (sections 5.3 and 10). |

#### 3.8.2 Full calibration (7.8.2)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Full calibration setup | 7.8.2, Tables 7.8-2, 7.8-2A | Yes | `generate_layout` (`src/generate_layout.cpp:1419`; sector headings `:847`, SMa mechanical tilt `:801`); `get_channels_layout` (`src/layout_pipeline.cpp:2606`); `attach_terminals` flag `"rsrp"`, `i_port_freq` (`:2801`); `generate_antenna` | All setup entries are inputs or presets: scenarios incl. SMa, 3 sectors, wrap-around, 3D UT drop and the SMa indoor split; BS configs 1–4 with their port mapping, electrical tilt and Model-2 (`generate_antenna` tuples, 3.3); UT config of Table 7.8-2 (`xpol`, isotropic) and configs B–D (`3GPP-UT`); UT heading uniform, Ω_UT,β the UT `tilt`. Tx power, bandwidth and SCS are the caller's scaling and frequency grid. |
| Full metric: DS and AS CDFs | Table 7.8-2 | Yes | `calc_delay_spread` (`src/calc_delay_spread.cpp:60`); `calc_angular_spread` (`src/calc_angular_spread.cpp:171`; TR 25.996 `:60`) | The metric asks for the TR 25.996 angular spread, `definition = "25.996"` (`tests/catch2_tests/test_calc_angular_spread.cpp:469`, `:555`). |
| Full metric: PRB singular values | Table 7.8-2 | Yes | `calc_eigenvalues` (`src/calc_eigenvalues.cpp:75`; covariance `:118`) | Eigenvalues of the mean covariance of each PRB, from the output of `freq_response` or `freq_response_mf`. The TR does not name the side; the flag `"tx"` selects the Tx side (default: Rx). Tested in closed form (`tests/catch2_tests/test_calc_eigenvalues.cpp:108`). |
| Full comparison with 3GPP results | 7.8.2 | Partial | `tools/calibration_study/report.md` | R1-2506406: all 24 medians of configurations 1 and 2 (UMi, UMa, 6 GHz) are within tolerance and in the range of the sources (section 3.2). In configuration 3B (UMi, UMa and SMa at 7 GHz), all 40 medians are in the range and 34 are within tolerance. The six others are the delay spreads of UMi (−12 %), UMa (−14 %) and SMa 1299 m (−11 %), the UMi coupling gain (+1.7 dB), the SMa 1299 m ASD (−11 %) and the smaller eigenvalue of SMa 1732 m (−1.3 dB) (section 3.3). R1-165975: configurations 1 and 2 in UMi, UMa and InH at 6, 30, 60 and 70 GHz (TR 38.900 v14.0.0). Parameter changes explain some of the differences, others remain (sections 4.1, 5 and 10 and `comparison.md`). Missing: the optional configuration 4 (UMa at 7 and 15 GHz), so 15 GHz was not compared. |

#### 3.8.3 Calibration of additional features (7.8.3)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Oxygen absorption | Table 7.8-3 | Partial | flag `"oxygen"` of `attach_terminals`, `get_channels_from_rays`, `get_channels_layout` and `get_channels_tr38901` | The gains and the attachment can include the loss; the caller computes the SINR. The in-band drift of 7.6.1 applies. The τ_Δ gap of 7.6.1 does not apply to the study, because its runs keep the absolute TOA of the scenario files. Compared with R1-1700990 for UMi at 60 GHz: the median coupling gain and SINR are 3.1 dB high and the delay spread is 11 % low. With the 2016 parameters and the old glass loss, the differences are +0.2 dB, +0.2 dB and −10 %. The difference from τ_Δ = min τ′_n was not isolated (calibration study, section 4.3). |
| Large bandwidth and large array | Table 7.8-4 | Partial | `ssf_rays` (`"38.901_LB"`), `init_link_states` (`anchor`), `calc_eigenvalues` | `calc_eigenvalues` gives the PRB singular values. The 7.6.2.2 model is available; the calibration study has not been run with it. |
| Spatial consistency | Table 7.8-5 | Partial | `gbsm_init`, `gbsm_draw` | Fields exist; Procedure A/B does not. Metrics 3 to 6 of configuration 1 were compared with R1-1700990 (UMi, 30 GHz, one site with three sectors); metrics 1 and 2 (coupling loss, SINR) were not. For the third cluster, the delay correlation is in the range of the sources at all distances, and so is the LOS-state correlation. The real-valued AOA correlation of the third cluster slot is below that range from 3 m (marginally) to 8 m. With the cluster sorted by delay, it is below the range from 1 to 12 m; the circular correlation of the cluster slot is in the range at all distances. Metric 6 is not reproduced: the path phase removes the correlation, and with the UT setting of the TR (β = 90°, random headings) it stays below 0.04 even without this phase (calibration study, section 5.6). The study used a minimum distance of 10 m instead of 0 m for indoor drops, and one three-sector site, whereas the table says "single cell". |
| Blockage | Table 7.8-6 | Partial | flags `"blockage"`, `"selfblock"` and `"grip"` of `get_channels_tr38901`; `init_link_states`, `set_grip`; `layout.screens`; `screen_loss` | Model A with the self-blocking mode of the grip and model B are implemented (3.6.4); the calibration study does not cover them. The model B setup (CDL-E with one screen) is the caller's: `get_channels_cdl` takes no screens; `screen_loss` gives the loss per ray. |
| Near field, SNS at BS and UT | Tables 7.8-6A to 7.8-6C | Partial | flags `"nearfield"` and `"sns"` of `get_channels_tr38901` and `init_link_states`; flag `"grip"` of `get_channels_tr38901`, `set_grip`, `grip` of `generate_antenna` | Near field (BS side, 3.6.13), the stochastic visibility regions at the BS (3.6.14) and the UT grips of Table 7.8-6C are implemented; the calibration study covers none of them. A prototype comparison of the grips with R1-2506406 gave per-port medians about 2.2 dB above the sources (#113). |

#### 3.8.4 Calibration of the indoor factory scenario (7.8.4)

The study compares all four halls with R1-1909704 at 3.5 and 28 GHz, using eq. A-1 for the angular spreads (four sources; metrics with fewer than four are not published). With the current parameters, the median delay spreads are 62 to 72 % lower. With the 2019 draft parameters and hall heights they agree within 2 % at 3.5 GHz and about 4 % at 28 GHz. R1-1909704 is therefore not a reference for v19.5.0, in particular not for the delay spread (sections 4.2 and 5.1). It has no first-path delay curve.

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| InF setup | 7.8.4, Table 7.8-7 | Yes | `generate_layout` presets `InF_*` (`src/generate_layout.cpp:1419`; preset table `:740` to `:744`); `los_probability` defaults; conf `DS_VS`, `absTOA_Lmax` | Clutter defaults and hall V/S and L match (`tests/catch2_tests/test_conf_files_v19.cpp:132`, `test_los_probability.cpp:220`). The BS lattice and the UT drop come from the presets. |
| InF metrics incl. first-path delay | Table 7.8-7 | Partial | `calc_angular_spread`, `calc_delay_spread`, `lsp_generate` `abs_toa` | The metric asks for the spread of A.1, `definition = "38.901"`; the caller computes the coupling loss and the geometry. |

### 3.9 Channel model(s) for ISAC (7.9)

The library has no sensing-specific code (no target, RCS or monostatic model). The ISAC CRs of v19.1 to v19.4 (0029, 0031, 0033, 0038, 0039) are therefore not reflected. Partial rows mean that a link of the ISAC model can be generated as a clause-7 BS–UT link by treating the target as a UT.

#### 3.9.1 Scenarios (7.9.1)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Sensing scenarios and target dropping | 7.9.1, Tables 7.9.1-1 to 7.9.1-5 | No | – | Of the base scenarios only UMi, UMa, RMa, SMa, InH and InF exist; aerial, V2X, HST and indoor-room scenarios are missing. |

#### 3.9.2 Physical object model (7.9.2)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| RCS model 1 | 7.9.2.1, eq. 7.9.2-1/-2 | No | – | |
| RCS model 2 | 7.9.2.1, eq. 7.9.2-3, Tables 7.9.2.1-2 to -7 | No | – | |
| Target cross-polarization matrix | 7.9.2.2, eq. 7.9.2-4/-5 | No | – | Path data hold generic Jones matrices, but nothing fills them from this model. |

#### 3.9.3 Reference channel models and required updates (7.9.3)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Reference models per link type | 7.9.3, Tables 7.9.3-1 to -3 | Partial | `path_loss`, `los_probability`, `lsp_generate`, `ssf_clusters`, `ssf_rays`; scenario files | Only the cases that reduce to clause-7 BS–UT links. BS–BS, UT–UT, aerial and V2X links are missing. |
| ISAC-specific updates (heights, d_BP height) | 7.9.3 | No | – | `path_loss` uses one UT height for both the loss and the breakpoint. |
| LOS probability for aerial UEs | 7.9.3, Tables 7.9.3-4/-5 | No | – | |

#### 3.9.4 Fast fading model (7.9.4)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Step 1: layout, scattering points | 7.9.4.0 | Partial | `get_channels_spherical` (`src/get_channels_spherical.cpp:226`) | Generic positions, patterns, orientations; no target object with scattering points. |
| Steps 2–4: LOS, PL, LSPs per link | 7.9.4.1 | Partial | `los_probability`, `path_loss`, `lsp_generate` | The monostatic rule (identical LSPs for both links of a point) is the caller's. |
| Steps 5–8: clusters and rays per link | 7.9.4.1 | Partial | `ssf_clusters`, `ssf_rays` | Monostatic equalities of angles and coupling are not available. |
| Step 9: coupling across the two links | 7.9.4.1 | Partial | `get_channels_irs` (`src/get_channels_irs.cpp:127`); `combine_irs_coord` (`src/combine_irs_coord.cpp:62`) | Building block only: the IRS cascade combines all path pairs (Option 1). Option 2 and the LOS-LOS rule are missing. |
| Step 10: path power with RCS, X dB pruning | 7.9.4.1, eq. 7.9.4-1 | No | – | |
| Step 11: absolute delay of the combined path | 7.9.4.1, eq. 7.9.4-2 | Partial | `get_channels_irs` | Sum of segment delays; Δτ rules are the caller's. |
| Steps 12–13: XPR and phases at the point | 7.9.4.1, eq. 7.9.4-3 | No | – | |
| Step 14: coefficient with target CPM and Doppler | 7.9.4.1, eq. 7.9.4-4 to 7.9.4-13 | No | – | |
| Step 15: PL, SF, RCS factor, sum over points | 7.9.4.1, eq. 7.9.4-14 | No | – | |
| Bistatic background channel | 7.9.4.2 | Partial | clause-7 chain | Only where the pair maps to a BS–UT link. |
| Monostatic background (reference points) | 7.9.4.2, eq. 7.9.4-15 | No | – | |
| Combining target and background | 7.9.4.3, eq. 7.9.4-16 | No | – | Nothing ISAC-specific; the caller adds the paths. |

#### 3.9.5 Additional modelling components (7.9.5)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Spatial consistency for ISAC links | 7.9.5.1, Table 7.9.5.1-1 | No | – | |
| Type-2 environment object (specular wall) | 7.9.5.2, eq. 7.9.5-1 to 7.9.5-13 | Partial | `plane` (`src/mesh_primitives.cpp:191`); ray tracer (`ray_progress` `src/ray_progress.cpp:302`, `ray_mesh_interact` `src/ray_mesh_interact.cpp:2726`; Fresnel `:856`) | A meshed wall gives the finite-face reflection with TE/TM Fresnel coefficients. Insertion into the target channel and the power rule are missing. Material drift as in section 4. |
| Power normalization, mobile scatterers, low-power clusters, blockage | 7.9.5.3 to 7.9.5.6 | No | – | |

#### 3.9.6 Channel model calibration (7.9.6)

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| ISAC calibration | 7.9.6 | No | – | No tests or results. The TR cites R1-2509126 (`TSGR1_123/Docs/R1-2509126.zip`), preceded by R1-2506616 (`TSGR1_122/Docs/R1-2506616.zip`), under https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/. The model version is v19.0.0; "TR 38.900 V19.0.0" in clauses 7.9.6.2 and 7.9.6.3 is a typo in the TR. |

## 4. Inventory: clause 8, map-based hybrid channel model

The deterministic part of clause 8 maps onto the library's ray tracer: `obj_file_read` → `ray_init` → (`ray_progress`, `ray_commit`) → `calc_diffraction_gain` for the direct path → `qrt_file_append` or `get_channels_spherical`. The stochastic part (random clusters merged with the deterministic ones) does not exist.

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Coordinate system | 8.1 | Yes | `get_channels_spherical` (`src/get_channels_spherical.cpp:226`); `qrt_file_read` (`src/qd_channel_qrt.cpp:1678`) | As clause 7. |
| Scenarios | 8.2 | n/a | – | No maps are shipped; the caller supplies the scene. |
| Antenna modelling | 8.3 | Yes | `get_channels_spherical`; `get_channels_multifreq` (`src/get_channels_multifreq.cpp:175`) | Same `arrayant` model; frequency-dependent patterns per bin. |
| Step 1: digital map import | 8.4 step 1 | Yes | `obj_file_read` (`src/obj_file.cpp:777`); `mitsuba_xml_file_write` (`src/mitsuba_xml_file_write.cpp:121`) | Wavefront OBJ with a material name per face; thickness from solid geometry or a sheet `thk` value. Random small objects are the caller's. |
| Material properties (ITU-R P.2040) | 8.4 step 1, eq. 7.6-40 to 7.6-42, Table 7.6.8-1 | Yes | `ray_mesh_interact` (`src/ray_mesh_interact.cpp:2726`; `Material::eta` `:498`); table `src/obj_file.cpp:31`; `data/materials_rf.csv` | ε = a·f^b − j·17.98·c·f^d/f, as 7.6-40 to 7.6-42; extensions (permeability, Lorentz pole, sheets). **Drift:** the built-in values come from a later P.2040 revision than Table 7.6.8-1: concrete, brick and plasterboard differ (e.g. concrete 5.24/0/0.0462/0.7822 vs 5.31/0/0.0326/0.8095); wood, floorboard, metal and grounds match. A user CSV can supply the TR values (from reading, not measured). |
| Step 2: layout, antennas, motion | 8.4 step 2 | Yes | `get_channels_spherical` | Positions per snapshot. |
| Step 2f: frequency bins | 8.4 step 2f | Partial | `ray_progress` (`src/ray_progress.cpp:302`); `get_channels_multifreq` | Geometry traced once, Jones and gain per frequency (up to 127). The bin rule K_B ≥ ⌈B·D/c⌉ is the caller's. |
| Step 3: LOS path | 8.4 step 3, Table 8.4-1 | Yes | `calc_diffraction_gain` (`src/calc_diffraction_gain.cpp:109`); `ray_commit` (`src/ray_commit.cpp:134`; LOS polarization `:399`) | Free-space loss from the path length. |
| Step 3: reflection | 8.4 step 3 | Yes | `ray_progress` (reflection pass `src/ray_progress.cpp:1068`); `ray_mesh_interact` (Fresnel `src/ray_mesh_interact.cpp:856`) | Shooting and bouncing ray tubes from an icosphere (`ray_init` `src/ray_init.cpp:113`) instead of images, which the TR allows. Order 0–255 (default 10). |
| Step 3: penetration | 8.4 step 3 | Yes | `ray_progress` (transmission pass `src/ray_progress.cpp:1104`); `ray_mesh_interact` | Solids with refraction (flag `"refract"`; without it, straight-path transmission) or thin sheets with the internal reflection series; order configurable (default 10, TR recommends 5). |
| Step 3: diffraction | 8.4 step 3 | Partial | `calc_diffraction_gain` (`src/calc_diffraction_gain.cpp:109`); `generate_diffraction_paths` (`src/generate_diffraction_paths.cpp:68`) | **Drift:** Fresnel-ellipsoid obstruction with knife-edge weights calibrated to 2D UTD, applied to the direct path only; no explicit edge paths, no reflection + diffraction paths, so values differ from a UTD tracer (from reading, not measured). |
| Step 3: scattering on small objects | 8.4 step 3 | No | – | "scattering is not implemented" (`src/ray_mesh_interact.cpp:3358`). |
| Step 3: outputs | 8.4 step 3 | Partial | `qrt_file_append` (`src/qd_channel_qrt.cpp:552`), `qrt_file_read` (`:1678`); `coord2path` (`src/coord2path.cpp:53`) | Interaction points, length, per-frequency gain and Jones matrix, angles, interaction count. Missing: −25 dB relative pruning (`min_gain_dB` is absolute), per-path XPR κ_RT, path IDs across positions. Delays are relative to d3D/c, not to the first arrival (from reading, not measured). |
| Step 4: LSPs for random clusters | 8.4 step 4 | No | – | |
| Steps 5–6: random-cluster delays and powers | 8.4 steps 5–6, eq. 8.4-4 to 8.4-9 | No | – | |
| Step 7: random-cluster angles | 8.4 step 7, eq. 8.4-10 to 8.4-18 | No | – | |
| Step 8: merging of clusters | 8.4 step 8 | No | – | `qrt_paths_from_scatterers` (`src/qd_channel_qrt.cpp:1978`) and `export_rays_qrt` (`src/layout_pipeline.cpp:3062`) can write GBSM paths next to traced paths, without the 8.4 rules (ssf_notes D25). |
| Steps 9–10: rays in deterministic and random clusters | 8.4 steps 9–10, eq. 8.4-19 to 8.4-25 | No | – | `gbsm_paths2rays` (`src/gbsm_paths2rays.cpp:82`) makes one ray per traced path. |
| Step 11: XPR of deterministic clusters | 8.4 step 11, eq. 8.4-26 | No | – | Traced paths keep their Jones matrix. |
| Step 12: initial phases | 8.4 step 12 | Partial | `get_channels_spherical` | Propagation phases of the traced paths; no random clusters. |
| Step 13: coefficients | 8.4 step 13, eq. 8.4-27 to 8.4-32 | Partial | `get_channels_spherical`, `get_channels_multifreq`; or `gbsm_paths2rays` → `gbsm_channel` | Deterministic clusters only; spherical waves per element instead of plane waves. |
| Step 13: oxygen absorption | 8.4 step 13, eq. 8.4-33 | Yes | `ssf_paths` (`src/ssf_paths.cpp:303`) via `gbsm_channel` | Per-path length as in 8.4-33; only through the GBSM route, not `get_channels_spherical`. |
| Step 13: blockage | 8.4 step 13 | No | – | |

## 5. Inventory: Annex A, further parameter definitions

| Feature | TR ref | Covered | Function, location | Comment |
|---|---|---|---|---|
| Angular spread | A.1, eq. A-1 | Yes | `calc_angular_spread` (`src/calc_angular_spread.cpp:171`; helper `:16`, A-1 `:86`) | `definition = "38.901"`, the circular standard deviation √(−2 ln\|Σ P e^{jφ}/Σ P\|) (`tests/catch2_tests/test_calc_angular_spread.cpp:469`). The default `"rms"` is the RMS deviation from the circular mean, which is in neither TR. For two equal paths at 0° and 120° it gives 60°, and A-1 gives 67.5°. |
| Mean angle | A.2, eq. A-2 | Partial | `calc_angular_spread` (internal mean `:20`; `orientation` output) | A-2 is computed internally but not output; with the flag `"rotate"`, `orientation` is a 3D mean direction, equal to A-2 only for equal elevations (from reading, not measured). |
| Cluster angular spread incl. LOS | A.3, eq. A-3 | Partial | `calc_angular_spread` | The caller passes the cluster angles plus the LOS path, with `definition = "38.901"`. |
| Cluster mean angle incl. LOS | A.4, eq. A-4 | Partial | as A.2 | |
| CDL AS scaling factor | A.5, eq. A-5, A-6 | Yes | `spread_deg` of `get_channels_cdl` (`src/qd_helpers_channel.cpp:1122`) | The smallest factor that reaches the spread (eq. A-6 is not monotonic); an unreachable spread throws. Test `tests/catch2_tests/test_link_level_table.cpp:702`. |
| Handheld UT antenna positions and orientations | A.6, Tables A.6-1/-2 | Yes | `generate_antenna` type `3GPP-UT` | Positions tested within 1e-12 m, bearings within 0.05° of the tables (computed from the geometry for every device size). |

## 6. Proposed runs to confirm drifts and check open points

No item is complete; items that the calibration study covers in part say so. Each item names the feature, the run and the expected outcome where known.

Large-scale model and path loss:

- **RMa ZOD offset (3.5):** `lsp_generate` with `RMa_NLOS` at 3.5 GHz, d2D = 100 m, hUT = 1.5, 3, 5, 10 m, and hBS = 35 and 25 m. TR: EoD offset +1.03° for all cases. Expected library: 1.03° only at 35/1.5 m, 0 for hUT ≥ 3.5 m, about 1.09° at hBS = 25 m.
- **InF LOS V/S default (3.5):** `lsp_generate` with `InF_LOS`, `rnd = 0`. TR median DS 52.7 ns (V/S 4) or 59.0 ns (V/S 4.55); expected default 55.8 ns.
- **SF std fallback (3.5):** RMa and SMa LOS with and without `sf_sigma_dB` from `path_loss`, below and above d_BP. Expected 5 dB without, 4/6 dB with.
- **UMa h_E (3.4.1):** the h_E correlation between UTs 5 m apart under the spatially consistent draw (the distribution is tested at `test_path_loss.cpp:510`).
- **Floor residual (3.6.3):** "cluster" fields on two floors at horizontal lags 0 to 3·`SC_lambda`; expected 0 at lag 0, up to about 0.16 elsewhere.

Antennas and coordinates:

- **LCS/GCS (3.1):** `interpolate_pattern` with (bank, tilt, heading) = (20°, −15°, 40°) at random angles; compare local angles and `gamma` with eq. 7.1-7, 7.1-8 and 7.1-15; repeat with downtilt only against 7.1-24 to 7.1-26.

Fast fading and additional components:

- **C_φ/C_θ cluster count (3.5):** `38.901`, UMa and UMi NLOS at 3.5 GHz, 2000 links; output ASA/ZSA with C from `n_cluster` against C from the count after −25 dB removal.
- **Zenith fold on ZOD (3.5):** count the NLOS rays whose zenith before folding is outside [0°, 180°] and compare the link ZSD with a fold that also flips the azimuth.
- **UMa c_DS floor (3.5):** `ssf_rays` UMa at 3.5 GHz with `PerClusterDS_fc_min` 6 and 0; sub-cluster offsets 5.0/10.0 ns vs 6.0/12.1 ns; report the ray DS change.
- **Per-element delays in taps (3.5):** UMi NLOS link, 8×8 dual-polarized array, ±50 and ±200 MHz; frequency response with per-element tap delays against one delay per tap; report the NMSE.
- **CR 0043 at cluster level (3.5):** UMa NLOS with and without `eod_offset_deg`; the mean cluster EoD should move by exactly the offset, UMa LOS not at all.
- **Oxygen τ_Δ (3.6.1):** NLOS drops at 60 GHz with `38.901` clusters without absolute TOA (`ssf_clusters` without `abs_toa`) against an oracle with τ_Δ = min τ′_n; expected p99 0.71 dB (UMi) and 1.28 dB (UMa).
- **Oxygen in-band (3.6.1):** L = 200 m, B = 2 GHz at 63 GHz; TR 2.86/2.10/1.36 dB at f_c − B/2, f_c, f_c + B/2.
- **Per-element delay 7.6.2.1 (3.6.2):** 64-element ULA with B > c/D; compare delays with τ − r̂·d/c and the band-edge phases with 7.6-3.
- **Ground permittivity (3.6.8):** GR slot power at 3.5 GHz in UMi LOS with the `lsp_generate` values and with Table 7.6.8-1 medium dry and wet ground.
- **Blockage per ray (3.6.4):** UMi links at 28 GHz with blockage model A; the loss per ray against the loss at the cluster angles applied to all rays of the cluster; report the CDFs of the cluster-power and link-gain differences.
- **Signs and offsets kept (3.6.3):** angle change per meter on a UT track with only the signs held (TR) versus signs and offsets held (library).
- **7.6.5.1 LOS jumps (3.6.5):** how often an angle crosses ±180° in step 5′ and jumps after the √(1+K) scaling at two frequencies with different K.
- **Cluster count range (3.6.15):** `n_cluster` at the range ends (UMa NLOS 15 and 20); output DS/AS ratios within the 7.5 tolerance.

Link level, calibration, Annex A:

- **Angular spread definition (5):** ASA and ASD at p5, p50 and p95 with the three definitions for 1000 UMa and UMi NLOS links.
- **Mean angle (5):** with the flag `"rotate"`, compare the `orientation` heading with A-2 for paths at elevations 0° and 60°.
- **Full calibration (3.8.2):** the optional configuration 4 (Table 7.8-2A); R1-2506406 has 3 to 5 sources for it at 7 GHz (2 to 4 for the eigenvalues) and one at 15 GHz.

Ray tracer and clause 8:

- **Materials (4):** reflection coefficient at 28 GHz, 45°, on `itu_concrete` and on a CSV row with the Table 7.6.8-1 concrete values; compare with eq. 7.6-38/39.
- **Specular wall (3.9.5):** one large `plane` as a type-2 object; compare delay, angles and Jones matrix of the traced path with eq. 7.9.5-2 to 7.9.5-13.
- **Diffraction (4):** `calc_diffraction_gain` for a knife edge, a wedge and a building corner at 3.5 and 28 GHz against UTD and ITU-R P.526; deviation in dB over shadow depth.
- **Step 3 delays (4):** NLOS-only scene without the flag `"absolute"`; the first delay should be τ′_min − d3D/c, not 0 as in the TR.
- **Penetration (4):** 0.2 m concrete slab at normal incidence, traced solid and `thk = 0.2`, against a closed-form slab with the TR concrete values.

## 7. Notes

- **CRs of v19.1 to v19.5:** Annex B gives only the subject of each CR, and the CR texts are not part of this review, so the mapping of a CR to individual table entries cannot be shown. The code and the scenario files match the v19.5.0 text in all reviewed clauses, which includes the effect of the 7–24 GHz corrections (CR 0028, 0036, 0040, 0042) and of CR 0043 (ZOD generation, tested at `tests/catch2_tests/test_lsp_generate.cpp:532`). CR 0032 (handheld UT polarized model) is implemented (3.3); the ISAC CRs (0029, 0031, 0033, 0038, 0039) are not. CR 0035 (UL/DL reciprocity) is covered as described in 3.5.
- **Scenario keys stored but unused:** `LOS_scatter_radius` is validated but read by no function (`src/qd_scenpar.cpp:167`); nor is `IO_state_lambda`, whose value 50 m the layout uses as a constant (3.6.3) and whose overrides it rejects (`src/qd_helpers_layout.hpp:638`).
- **TR text oddities found in passing (no code impact):** TDL-E tap 14 has delay 20.6519 where CDL-E cluster 14 has 20.6419; Table 7.7.5.1-1 has a stray value in the CDL-E ASD-25 row; Annex A.1 (circular standard deviation) and 7.8.2 metric 3 (TR 25.996 definition) name two different angular-spread definitions.
- **Uncertain readings:** whether O2I links count as NLOS for 7.6.9; which cluster count enters C_φ and C_θ after the −25 dB removal.
