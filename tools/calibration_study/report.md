# Calibration of the TR 38.901 channel model: results, causes of the differences, performance and follow-up work

This study runs the calibrations of 3GPP TR 38.901 clause 7.8 with quadriga-lib and compares them with the published results of the 3GPP campaigns. It answers where the library lands, explains the differences, lists the functions that were missing, reports run time and memory, and recommends how to present the results. The Python scripts in this folder reproduce it (section 11). The reference curves are summaries over the contributing companies (called *sources* here): minimum, median, maximum and number; the files contain no source names, and metrics with fewer than four sources are left out, because with three the minimum, median and maximum would be the single curves.

- **Library:** commit 72eb4501 (version 0.12.5, AVX2), unchanged, parameters of TR 38.901 v19.5.0. Experiments that needed a changed library are marked; their one-line changes are given in section 5.
- **Not covered:** the cases of clause 7.8.3 that need a model feature the library does not have (section 9), the optional config 4 (200 MHz, 15 GHz) and the ISAC calibration.

## 1. Summary

**Where does the calibration land?** Against the Rel-19 campaign (R1-2506406, TR 38.901 v19.0.0, the reference closest to the model in the library), the median of all 82 compared curves (large scale, full configurations 1, 2 and 3B; UMi, UMa, SMa; 6 and 7 GHz) lies inside the range of the 10 to 18 sources, and 76 of the 82 are within the tolerance of section 2 (1 dB, 10 %). The six others are all in configuration 3B: the delay spread of UMi, UMa and SMa 1299 m (−12, −14 and −11 %), the UMi coupling gain (+1.7 dB), the SMa 1299 m ASD (−11 %) and the smaller eigenvalue of SMa 1732 m (−1.3 dB). Large scale and configurations 1 and 2 meet the tolerance in all 42 comparisons.

**Why are there differences to other campaigns?** Most large ones come from changes of the TR after those campaigns. The parameter changes were tested by running the library with the old parameters; the last three rows have other causes:

| Difference | Cause | Evidence |
|---|---|---|
| InF delay spread, about a third of the 2019 reference | The 2019 campaign used a draft model with other delay-spread and path-loss formulas and halls of 25 and 15 m | Reproduced: 3.5 GHz medians within 2 % with the 2019 parameters (section 5.1) |
| InF angular spreads, up to 15 % low with the 2019 parameters | The 2019 campaign agreed to proposed scaling factors for 20 instead of 25 clusters | Consistent: with them the mean difference falls from −4.9 to −0.6 % (mean absolute difference from 5.3 to 4.4 %); 3 of 32 medians stay 10 to 11.5 % low (5.1) |
| Coupling loss at 30 and 70 GHz (UMi and UMa, large scale), 2 to 4 dB too small against 2016 | The loss of infrared reflecting glass changed after v17.0.0 (23 + 0.3 f to 25.4 + 0.11 f) | Changed library (glass only): the gap falls to 0.3 to 0.8 dB (5.2) |
| UMa ASD 6.5° against 20° in 2016; InH spreads | Parameters of TR 38.900 v14.0.0, not those of 38.901 v14.0.0 for InH | 2016 parameters: UMa ASD −3 to −5 %; InH ASD, ZSD and ASA within 12 % (ASA at 30 GHz −12 %); the ZSA of UMi and InH and the InH delay spread stay open (5.3) |
| Delay spread low against the median of the sources | In UMi and UMa the sources form groups; the library is in the lower one. Another sign of the correlations with the shadow fading, or none, gives higher values | Consistent with part of the sources, not proven; SMa not tested (5.4) |
| Smaller eigenvalue of configuration 2, UMi and UMa: 0.6 to 0.8 dB (Rel-19) and 1.3 dB (2016 parameters) high with β = 90° | Possibly upright UTs (β = 0°) in some sources | Consistent: at 6 GHz, the 2016 parameters and β = 0° match 2016 within 0.2 dB; the Rel-19 median lies between the two settings. The sources do not state theirs. InH is open (5.5) |
| Channel-response correlation of nearby UTs close to 0, sources 0.57 at 1 m | The library adds the propagation phase to every path (eq. 7.5-22 has none for NLOS; this effect is shown); the UT orientation of the sources is inferred | Without the phase, upright UTs (β = 0°, random heading) give 0.58 at 1 m, and β = 90° with equal headings 0.53 (5.6). This contradicts the statement in the inventory that the phase has no statistical effect |

A second, independent implementation of the large-scale model (numpy, TR formulas only, `cal_independent.py`) gives the same median coupling gain within 0.3 dB in UMi and UMa (UMi at 30 GHz: 0.5 dB, about two standard errors) and the same median SIR within 0.2 dB. The propagation model is independent, the code that selects the serving cell and computes the SIR is shared. The standard error of the coupling gain of the large-scale library runs is 0.1 to 0.2 dB. Sionna was not installed or evaluated. Large scale and configurations 1 and 2 did not need a third model; whether it could help with the open differences of configuration 3B was not checked. Differences that stay open are in section 10.

**How performant is it?** With 32 hardware threads (Ryzen 9 5950X), 5700 UTs of the large-scale calibration take 5 s. 2280 UTs of the full calibration take 26 s in UMi (configuration 1), 69 % of it in `generate_rays` and 21 % in the attachment. In configuration 3B (256 BS ports) two thirds of the time go into the channels, of which three sectors are computed per UT and one is used. `generate_rays` does not get faster beyond 16 threads (one per core), and its working memory grows with the threads (section 6).

**What is missing?** The evaluation needed five helpers that a user has to write today (section 8): the angular spreads of eq. A-1 and TR 25.996 (the library function has a third definition), PRB eigenvalues, SIR and SINR, oxygen absorption in the attachment, and the selection of the serving sector. Section 9 lists missing model features.

**How to present it?** (section 7) A tutorial is the best place: the main cases fit into about a minute. One small Catch2 fixture (about 2 s) guards the large-scale chain. This study keeps the full results, the causes and the experiments as a record of one library state.

## 2. Method

**Cases.** All cases are in `cal_cases.py`; the case names are used in the tables (`ls`: large scale, `full1`, `full2`, `full3B`: the antenna configurations, the last part: the frequency in GHz). The layout, the drop, the wrap-around, the LOS and O2I states, the path loss and the fading come from the library (`generate_layout`, `init_link_states`, `generate_rays`, `attach_terminals`, `get_channels_from_rays`). InH uses three sectors per site at 30°, 150° and 270° and 110° zenith (20° downtilt), from Table 7.8-1; the InH preset of the library has one sector.

| Group | Drops × UTs per drop | UTs |
|---|---|---|
| Large scale | 100 × 570 (InH: 576) | 57,000 (57,600) |
| Configurations 1 and 2, oxygen | 40 × 570 (InH: 576) | 22,800 (23,040) |
| Configuration 3B | 40 × 285 | 11,400 |
| InF | 40 × 540 | 21,600 |
| With 2016 parameters: large scale / full, oxygen | 60 / 20 × 570 | 34,200 / 11,400 (InH: 34,560 / 11,520) |
| Opposite sign and no SF correlations, upright UTs (6 GHz) | 20 × 570 | 11,400 |
| Spatial consistency (three UT settings) | 100 × 600 | 60,000 |

Every case has its own seeds. The LOS state, the O2I state and the shadow fading are spatially correlated fields, so **the number of drops limits the accuracy more than the number of UTs**. An early run with one seed set for all cases gave coupling gains 0.7 to 0.9 dB above the final runs in all UMa cases at once (UMi up to 0.6 dB) and looked like a model error; with other seeds it vanished. The standard error of each percentile comes from the scatter between the drops (column in `comparison.md`).

**Metrics.** Prototypes in `cal_lib.py`, checked in `cal_test.py`.

- *Coupling gain (CL, the negative coupling loss), SIR and SINR:* from the coupling gain (large scale) or the RSRP of port 0, averaged over the UT ports (full). All other cells interfere with the same power; noise −174 dBm/Hz, noise figure 9 dB. The values are gains in dB (negative), as in the workbooks.
- *Delay spread (DS) and angular spreads* (ASD, ZSD: azimuth and zenith spread of departure; ASA, ZSA: of arrival)*:* of the serving link, from all rays and the LOS path, without antenna patterns. Clause 7.8.2 asks for the spread of TR 25.996 (the smallest RMS value over all positions of the ±180° cut), clause 7.8.4 for eq. A-1; the tables use these.
- *Eigenvalues* (SV1 and SV2, the largest and the smallest, and their ratio SVR, in dB): of the mean receive covariance over the 12 subcarriers of a PRB, 8 PRBs per UT, channels without path loss, O2I loss and shadow fading but with the antennas. For configuration 2 the subcarrier spacing is 15 kHz at all frequencies. Clause 7.8.2 gives it for the Rel-19 rerun at 6 GHz only; above 6 GHz it is our assumption. A first run used 60 kHz there, which raised the smaller eigenvalue at 30 GHz by 1.8 dB in UMi and 3.6 dB in UMa (InH below 0.1 dB), while the 2016 reference of UMi and UMa changes by less than 0.1 dB between 6 and 70 GHz. Each element of configuration 3B is one port, so it has no electrical tilt. Configuration 3B uses 30 kHz (Table 7.8-2A).

**References.** `cal_refs.py` reads the workbooks and writes `cal_reference.csv`. Curves with fewer than 95 of the 101 percentiles, not ascending, or with an impossible sign are dropped; one curve was (a coupling loss in an SIR column). Metrics with fewer than four sources (for example the InF SIR and the coupling gain of InF-DH at 28 GHz) and configuration 4 are not published.

The download paths are below https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/.

| Campaign | Document | Model | Used for | Download |
|---|---|---|---|---|
| 2016, large scale / full | R1-165974 / R1-165975 | TR 38.900 v14.0.0 | Large scale, configurations 1 and 2 at 6 to 70 GHz | `TSGR1_85/Docs/R1-165974.zip` / `TSGR1_85/Docs/R1-165975.zip` |
| 2017, additional features | R1-1700990 | TR 38.900 v14.x | Oxygen, spatial consistency configuration 1 | `TSGR1_AH/NR_AH_1701/Docs/R1-1700990.zip` |
| 2019, InF | R1-1909704 (4 sources, 3 for some metrics) | Draft of Rel-16, R1-1907968 | InF | `TSGR1_98/Docs/R1-1909704.zip` |
| 2025, Rel-19 (final) | R1-2506406 | TR 38.901 v19.0.0 | 6 and 7 GHz, including configuration 3B and SMa | `TSGR1_122/Docs/R1-2506406.zip` |

**Tolerance.** A median is *within tolerance* if it differs from the median of the sources by at most 1 dB (power and eigenvalue metrics) or 10 % (spreads). "In the range" means between the smallest and the largest source at the same percentile. The range of four InF sources is often narrower than 10 %, and wide ranges say little. Marks in the tables: † outside the tolerance but in the range, ‡ outside the range at the median. Each cell shows library / reference (difference). **`comparison.md` has every comparison** with p5, p50 and p95, the range, the standard error and the number of percentiles (5 to 95) in the range.

## 3. Comparison with Rel-19 (R1-2506406)

### 3.1 Large scale (clause 7.8.1)

All 18 medians are within the tolerance and in the range.

| Case | CL | SIR | SINR |
|---|---|---|---|
| ls_UMi_6 | -111.7 / -112.0 (+0.3) | 7.4 / 7.2 (+0.2) | 5.6 / 5.3 (+0.3) |
| ls_UMi_7 | -113.5 / -113.1 (-0.4) | 7.3 / 7.1 (+0.2) | 5.2 / 4.9 (+0.3) |
| ls_UMa_6 | -119.8 / -120.3 (+0.5) | 8.6 / 8.5 (+0.1) | 5.9 / 5.6 (+0.3) |
| ls_UMa_7 | -121.4 / -121.8 (+0.4) | 8.7 / 8.2 (+0.5) | 5.6 / 5.1 (+0.4) |
| ls_SMa1299_7 | -103.3 / -103.4 (+0.1) | 6.3 / 6.3 (-0.1) | 6.2 / 6.3 (-0.1) |
| ls_SMa1732_7 | -109.1 / -108.6 (-0.5) | 6.8 / 6.6 (+0.2) | 6.6 / 6.4 (+0.2) |

![Large scale](fig_large_scale.png)

*Dashed and dotted: medians of the 2016 and 2025 sources, bands: their ranges. The band of SMa is wide because single sources differ a lot.*

### 3.2 Configurations 1 and 2 at 6 GHz (clause 7.8.2)

All 24 medians are within the tolerance and in the range. The rows `upright` are a sensitivity test (section 5.5), not the TR setup.

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| full1_UMi_6 | -105.5 / -106.1 (+0.6) | 3.3 / 3.7 (-0.4) | 144.9 / 156.1 (-7 %) | 20.8 / 19.6 (+6 %) | 0.85 / 0.86 (-1 %) | 56.3 / 57.5 (-2 %) | 9.60 / 9.86 (-3 %) |
| full1_UMa_6 | -119.1 / -119.1 (+0.0) | 5.5 / 5.7 (-0.2) | 182.7 / 188.8 (-3 %) | 6.46 / 6.35 (+2 %) | 1.78 / 1.78 (-0 %) | 59.9 / 60.8 (-1 %) | 11.4 / 11.6 (-2 %) |

| Case | CL | SIR | SV1 | SV2 | SVR |
|---|---|---|---|---|---|
| full2_UMi_6 | -109.2 / -110.1 (+0.9) | 2.3 / 2.5 (-0.2) | 10.6 / 10.6 (+0.0) | -5.0 / -5.8 (+0.8) | 15.5 / 16.3 (-0.8) |
| full2_UMa_6 | -122.7 / -122.6 (-0.1) | 4.0 / 4.2 (-0.2) | 10.9 / 10.9 (+0.0) | -7.7 / -8.3 (+0.6) | 18.4 / 19.2 (-0.8) |
| upright_full2_UMi_6 | -109.6 / -110.1 (+0.5) | 2.4 / 2.5 (-0.1) | 10.6 / 10.6 (-0.0) | -6.1 / -5.8 (-0.3) | 16.6 / 16.3 (+0.3) |
| upright_full2_UMa_6 | -122.6 / -122.6 (-0.0) | 4.2 / 4.2 (+0.0) | 10.9 / 10.9 (+0.1) | -8.9 / -8.3 (-0.6) | 19.7 / 19.2 (+0.4) |

![Configuration 1](fig_config1.png)

![Configuration 2](fig_config2.png)

### 3.3 Configuration 3B at 7 GHz

256 BS ports (8 × 16, two polarisations), four-port handheld UT (locations 1, 7, 3, 5) tilted by 45°. All 40 medians are in the range, 34 within the tolerance.

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| full3B_UMi_7 | -110.9 / -112.6 (+1.7) † | 2.4 / 2.7 (-0.3) | 142.0 / 161.9 (-12 %) † | 18.8 / 17.8 (+5 %) | 0.90 / 0.93 (-3 %) | 55.8 / 56.6 (-1 %) | 9.47 / 9.66 (-2 %) |
| full3B_UMa_7 | -124.2 / -124.7 (+0.5) | 4.1 / 4.5 (-0.4) | 176.4 / 204.5 (-14 %) † | 5.77 / 5.62 (+3 %) | 1.92 / 1.93 (-0 %) | 59.4 / 59.9 (-1 %) | 11.4 / 11.5 (-1 %) |
| full3B_SMa1299_7 | -114.3 / -114.2 (-0.1) | 6.0 / 6.1 (-0.2) | 50.0 / 55.9 (-11 %) † | 3.03 / 3.38 (-11 %) † | 1.37 / 1.39 (-2 %) | 39.7 / 40.8 (-3 %) | 14.2 / 14.9 (-5 %) |
| full3B_SMa1732_7 | -120.3 / -120.6 (+0.3) | 6.7 / 6.9 (-0.1) | 50.3 / 55.5 (-9 %) | 3.08 / 3.23 (-5 %) | 1.36 / 1.36 (-0 %) | 41.1 / 41.0 (+0 %) | 14.2 / 14.6 (-2 %) |

| Case | SV1 | SV2 | SVR |
|---|---|---|---|
| full3B_UMi_7 | 30.2 / 30.2 (-0.0) | 17.4 / 17.4 (-0.0) | 12.5 / 12.0 (+0.5) |
| full3B_UMa_7 | 30.8 / 30.7 (+0.1) | 16.9 / 16.5 (+0.4) | 13.6 / 14.1 (-0.4) |
| full3B_SMa1299_7 | 32.2 / 32.2 (+0.0) | 14.7 / 15.0 (-0.3) | 17.3 / 16.4 (+0.9) |
| full3B_SMa1732_7 | 32.2 / 32.1 (+0.1) | 14.8 / 16.1 (-1.3) † | 17.2 / 16.5 (+0.7) |

![Configuration 3B](fig_config3.png)

Outside the tolerance: the UMi coupling gain (+1.7 dB, section 10), the delay spread of UMi and UMa (section 5.4) and of SMa 1299 m (no cause tested), the SMa 1299 m ASD (−11 %) and the smaller eigenvalue of SMa 1732 m (−1.3 dB, range of the sources 17 dB wide at the median).

## 4. Comparison with the earlier campaigns

### 4.1 2016 (R1-165974, R1-165975)

Rows `r14_` use the parameters of TR 38.900 v14.0.0 **and** a library with the old glass loss (section 5.2 and 5.3); `upright_r14_` also an upright UT.

| Case | CL | SIR |
|---|---|---|
| ls_UMi_6 | -111.7 / -111.5 (-0.2) | 7.4 / 7.4 (+0.0) |
| r14_ls_UMi_6 | -111.5 / -111.5 (+0.0) | 7.4 / 7.4 (+0.0) |
| ls_UMi_30 | -129.8 / -131.6 (+1.8) ‡ | 7.4 / 7.5 (-0.1) |
| r14_ls_UMi_30 | -131.6 / -131.6 (-0.0) | 7.5 / 7.5 (-0.1) |
| ls_UMi_70 | -144.8 / -148.3 (+3.5) ‡ | 7.4 / 7.6 (-0.2) |
| r14_ls_UMi_70 | -148.5 / -148.3 (-0.2) | 7.5 / 7.6 (-0.1) |
| ls_UMa_6 | -119.8 / -120.1 (+0.3) | 8.6 / 8.6 (+0.0) |
| r14_ls_UMa_6 | -119.5 / -120.1 (+0.6) | 8.6 / 8.6 (-0.0) |
| ls_UMa_30 | -138.1 / -140.0 (+1.9) † | 8.6 / 8.6 (+0.0) |
| r14_ls_UMa_30 | -138.8 / -140.0 (+1.2) † | 8.6 / 8.6 (+0.0) |
| ls_UMa_70 | -152.2 / -156.1 (+3.9) ‡ | 8.6 / 8.5 (+0.1) |
| r14_ls_UMa_70 | -155.8 / -156.1 (+0.3) | 8.6 / 8.5 (+0.1) |
| ls_InH_6 | -58.5 / -59.3 (+0.8) | 3.5 / 3.0 (+0.5) ‡ |
| r14_ls_InH_6 | -58.6 / -59.3 (+0.7) | 3.6 / 3.0 (+0.6) ‡ |
| ls_InH_30 | -72.7 / -73.3 (+0.6) ‡ | 3.5 / 3.2 (+0.3) |
| r14_ls_InH_30 | -72.5 / -73.3 (+0.8) ‡ | 3.6 / 3.2 (+0.4) ‡ |
| ls_InH_70 | -80.0 / -80.7 (+0.7) ‡ | 3.5 / 3.1 (+0.5) |
| r14_ls_InH_70 | -80.0 / -80.7 (+0.7) ‡ | 3.5 / 3.1 (+0.4) |

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| full1_UMi_6 | -105.5 / -105.7 (+0.2) | 3.3 / 3.6 (-0.3) | 144.9 / 195.7 (-26 %) † | 20.8 / 19.6 (+6 %) | 0.85 / 0.86 (-1 %) | 56.3 / 61.5 (-9 %) | 9.60 / 10.76 (-11 %) † |
| r14_full1_UMi_6 | -105.8 / -105.7 (-0.1) | 3.6 / 3.6 (-0.0) | 152.3 / 195.7 (-22 %) † | 19.7 / 19.6 (+0 %) | 0.84 / 0.86 (-1 %) | 64.9 / 61.5 (+6 %) ‡ | 12.3 / 10.8 (+14 %) † |
| full1_UMi_30 | -123.8 / -125.6 (+1.8) † | 3.6 / 3.7 (-0.1) | 143.1 / 191.1 (-25 %) † | 20.1 / 18.8 (+7 %) | 0.85 / 0.84 (+1 %) | 55.7 / 60.9 (-9 %) ‡ | 9.35 / 10.74 (-13 %) † |
| r14_full1_UMi_30 | -125.1 / -125.6 (+0.5) | 3.7 / 3.7 (-0.1) | 144.8 / 191.1 (-24 %) † | 18.9 / 18.8 (+1 %) | 0.86 / 0.84 (+2 %) | 63.2 / 60.9 (+4 %) | 11.8 / 10.7 (+10 %) |
| full1_UMa_6 | -119.1 / -117.8 (-1.3) † | 5.5 / 4.4 (+1.0) ‡ | 182.7 / 237.9 (-23 %) † | 6.46 / 20.12 (-68 %) ‡ | 1.78 / 1.84 (-3 %) | 59.9 / 62.9 (-5 %) | 11.4 / 12.8 (-11 %) † |
| r14_full1_UMa_6 | -116.6 / -117.8 (+1.2) † | 4.4 / 4.4 (-0.0) | 188.1 / 237.9 (-21 %) † | 19.6 / 20.1 (-3 %) | 1.81 / 1.84 (-2 %) | 66.8 / 62.9 (+6 %) | 13.9 / 12.8 (+8 %) |
| full1_UMa_30 | -136.2 / -137.3 (+1.1) † | 5.1 / 4.3 (+0.8) | 178.2 / 225.1 (-21 %) † | 6.62 / 20.05 (-67 %) ‡ | 1.73 / 1.86 (-7 %) | 57.0 / 61.6 (-7 %) | 10.6 / 12.1 (-13 %) † |
| r14_full1_UMa_30 | -136.4 / -137.3 (+0.9) | 4.2 / 4.3 (-0.1) | 177.9 / 225.1 (-21 %) † | 19.1 / 20.1 (-5 %) | 1.81 / 1.86 (-3 %) | 63.1 / 61.6 (+2 %) | 12.7 / 12.1 (+5 %) |
| full1_InH_6 | -58.1 / -58.4 (+0.3) | 1.8 / 1.4 (+0.4) | 18.7 / 15.7 (+19 %) † | 30.3 / 35.6 (-15 %) ‡ | 9.20 / 11.02 (-17 %) ‡ | 30.6 / 46.7 (-34 %) ‡ | 14.4 / 12.1 (+19 %) ‡ |
| r14_full1_InH_6 | -58.2 / -58.4 (+0.1) | 1.4 / 1.4 (+0.0) | 13.1 / 15.7 (-16 %) † | 33.7 / 35.6 (-5 %) | 11.2 / 11.0 (+1 %) | 43.6 / 46.7 (-6 %) | 10.8 / 12.1 (-11 %) † |
| full1_InH_30 | -71.6 / -71.8 (+0.2) | 1.2 / 0.8 (+0.4) | 18.3 / 15.5 (+17 %) † | 30.9 / 36.0 (-14 %) ‡ | 1.27 / 1.39 (-9 %) | 22.7 / 36.4 (-38 %) ‡ | 11.3 / 8.1 (+40 %) ‡ |
| r14_full1_InH_30 | -71.5 / -71.8 (+0.3) | 1.0 / 0.8 (+0.1) | 13.3 / 15.5 (-15 %) † | 33.7 / 36.0 (-7 %) | 1.43 / 1.39 (+3 %) | 32.1 / 36.4 (-12 %) † | 7.22 / 8.09 (-11 %) ‡ |

| Case | CL | SIR | SV1 | SV2 | SVR |
|---|---|---|---|---|---|
| full2_UMi_6 | -109.2 / -109.7 (+0.5) | 2.3 / 2.5 (-0.3) | 10.6 / 10.6 (-0.0) | -5.0 / -6.4 (+1.4) † | 15.5 / 16.9 (-1.5) ‡ |
| r14_full2_UMi_6 | -108.9 / -109.7 (+0.8) | 2.5 / 2.5 (-0.0) | 10.8 / 10.6 (+0.1) | -5.1 / -6.4 (+1.3) † | 15.6 / 16.9 (-1.3) † |
| upright_r14_full2_UMi_6 | -108.7 / -109.7 (+1.0) † | 2.5 / 2.5 (-0.0) | 10.7 / 10.6 (+0.1) | -6.4 / -6.4 (+0.0) | 17.0 / 16.9 (+0.1) |
| full2_UMi_30 | -128.2 / -129.2 (+1.0) ‡ | 2.5 / 2.7 (-0.1) | 10.7 / 10.6 (+0.0) | -5.1 / -6.3 (+1.3) † | 15.6 / 16.9 (-1.3) † |
| r14_full2_UMi_30 | -128.9 / -129.2 (+0.3) | 2.7 / 2.7 (-0.0) | 10.7 / 10.6 (+0.1) | -5.1 / -6.3 (+1.3) † | 15.6 / 16.9 (-1.3) † |
| full2_UMa_6 | -122.7 / -122.7 (-0.0) | 4.0 / 3.0 (+1.1) ‡ | 10.9 / 10.5 (+0.4) | -7.7 / -5.4 (-2.2) ‡ | 18.4 / 15.8 (+2.6) ‡ |
| r14_full2_UMa_6 | -122.0 / -122.7 (+0.7) | 3.1 / 3.0 (+0.1) | 10.7 / 10.5 (+0.1) | -4.1 / -5.4 (+1.3) † | 14.6 / 15.8 (-1.2) † |
| upright_r14_full2_UMa_6 | -122.0 / -122.7 (+0.7) | 2.9 / 3.0 (-0.1) | 10.5 / 10.5 (+0.0) | -5.3 / -5.4 (+0.2) | 15.7 / 15.8 (-0.0) |
| full2_UMa_30 | -140.6 / -142.1 (+1.5) † | 4.2 / 3.0 (+1.2) ‡ | 10.9 / 10.5 (+0.4) | -7.8 / -5.5 (-2.4) ‡ | 18.5 / 15.8 (+2.7) ‡ |
| r14_full2_UMa_30 | -141.9 / -142.1 (+0.2) | 2.9 / 3.0 (-0.1) | 10.5 / 10.5 (+0.0) | -4.2 / -5.5 (+1.3) † | 14.6 / 15.8 (-1.2) † |
| full2_InH_6 | -62.5 / -63.0 (+0.5) | -0.9 / -1.2 (+0.2) | 11.2 / 10.4 (+0.9) ‡ | -21.1 / -19.1 (-2.0) † | 31.7 / 29.5 (+2.2) † |
| r14_full2_InH_6 | -62.8 / -63.0 (+0.2) | -1.1 / -1.2 (+0.0) | 10.6 / 10.4 (+0.2) | -15.6 / -19.1 (+3.5) † | 25.7 / 29.5 (-3.8) † |
| upright_r14_full2_InH_6 | -62.9 / -63.0 (+0.1) | -1.1 / -1.2 (+0.0) | 10.6 / 10.4 (+0.3) | -22.9 / -19.1 (-3.8) † | 33.2 / 29.5 (+3.7) † |
| full2_InH_30 | -76.4 / -76.8 (+0.4) | -1.1 / -1.5 (+0.4) ‡ | 11.3 / 10.4 (+0.9) ‡ | -20.5 / -20.6 (+0.1) | 31.2 / 30.8 (+0.5) |
| r14_full2_InH_30 | -76.5 / -76.8 (+0.4) | -1.3 / -1.5 (+0.2) | 10.6 / 10.4 (+0.2) | -16.9 / -20.6 (+3.7) † | 26.9 / 30.8 (-3.9) † |

![Coupling loss at high frequencies](fig_high_frequency.png)

### 4.2 InF 2019 (R1-1909704)

Rows `_2019` use the parameters and halls of the 2019 campaign. The Tx power (30 dBm) is from R1-1907968; the TR gives none.

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| inf_SL_3.5 | -60.7 / -60.5 (-0.2) | – | 56.1 / 174.0 (-68 %) ‡ | 29.9 / 29.2 (+2 %) | 15.4 / 15.9 (-3 %) | 29.6 / 32.6 (-9 %) | 16.4 / 17.9 (-8 %) |
| inf_SL_3.5_2019 | -60.7 / -60.5 (-0.2) | – | 171.3 / 174.0 (-2 %) | 28.2 / 29.2 (-4 %) ‡ | 14.7 / 15.9 (-8 %) ‡ | 28.6 / 32.6 (-12 %) † | 15.4 / 17.9 (-14 %) ‡ |
| inf_SL_28 | -77.9 / -77.7 (-0.2) | – | 55.4 / 173.5 (-68 %) ‡ | 28.6 / 29.1 (-2 %) | 14.8 / 15.7 (-6 %) ‡ | 23.2 / 25.3 (-9 %) | 13.4 / 14.9 (-10 %) ‡ |
| inf_SL_28_2019 | -78.1 / -77.7 (-0.3) ‡ | – | 166.3 / 173.5 (-4 %) ‡ | 28.7 / 29.1 (-1 %) | 14.6 / 15.7 (-7 %) ‡ | 22.4 / 25.3 (-12 %) † | 13.1 / 14.9 (-12 %) ‡ |
| inf_DL_3.5 | -74.6 / -73.1 (-1.5) ‡ | – | 58.5 / 170.6 (-66 %) ‡ | 37.8 / 38.9 (-3 %) | 16.4 / 17.0 (-4 %) ‡ | 53.6 / 55.9 (-4 %) ‡ | 24.1 / 25.5 (-5 %) |
| inf_DL_3.5_2019 | -73.4 / -73.1 (-0.3) | – | 168.3 / 170.6 (-1 %) ‡ | 38.4 / 38.9 (-1 %) | 16.5 / 17.0 (-3 %) ‡ | 54.1 / 55.9 (-3 %) ‡ | 23.7 / 25.5 (-7 %) |
| inf_DL_28 | -92.6 / -91.3 (-1.2) ‡ | – | 58.6 / 171.3 (-66 %) ‡ | 37.9 / 39.3 (-4 %) | 16.8 / 17.1 (-2 %) | 53.3 / 55.6 (-4 %) ‡ | 19.7 / 20.5 (-4 %) |
| inf_DL_28_2019 | -91.3 / -91.3 (+0.1) | – | 169.5 / 171.3 (-1 %) | 37.9 / 39.3 (-3 %) | 17.0 / 17.1 (-0 %) | 55.0 / 55.6 (-1 %) ‡ | 20.0 / 20.5 (-3 %) |
| inf_SH_3.5 | -69.3 / -69.0 (-0.3) | – | 62.5 / 222.2 (-72 %) ‡ | 28.3 / 28.0 (+1 %) | 15.2 / 16.3 (-7 %) ‡ | 28.1 / 29.4 (-4 %) | 15.5 / 17.1 (-9 %) ‡ |
| inf_SH_3.5_2019 | -69.4 / -69.0 (-0.4) | – | 218.9 / 222.2 (-2 %) ‡ | 29.2 / 28.0 (+4 %) | 15.2 / 16.3 (-7 %) ‡ | 28.3 / 29.4 (-4 %) | 15.7 / 17.1 (-8 %) ‡ |
| inf_SH_28 | -86.4 / -86.2 (-0.2) | – | 62.6 / 222.1 (-72 %) ‡ | 28.6 / 28.3 (+1 %) | 15.2 / 16.6 (-8 %) ‡ | 21.4 / 22.9 (-6 %) | 13.2 / 15.2 (-13 %) ‡ |
| inf_SH_28_2019 | -86.5 / -86.2 (-0.2) | – | 218.2 / 222.1 (-2 %) ‡ | 28.7 / 28.3 (+1 %) | 15.5 / 16.6 (-6 %) ‡ | 21.2 / 22.9 (-7 %) | 13.0 / 15.2 (-15 %) ‡ |
| inf_DH_3.5 | -65.3 / -64.4 (-0.8) ‡ | – | 52.5 / 140.8 (-63 %) ‡ | 36.9 / 38.4 (-4 %) | 16.1 / 17.3 (-7 %) ‡ | 50.7 / 52.0 (-2 %) | 21.5 / 22.8 (-6 %) |
| inf_DH_3.5_2019 | -64.5 / -64.4 (-0.1) | – | 141.6 / 140.8 (+1 %) | 37.8 / 38.4 (-2 %) | 16.5 / 17.3 (-5 %) | 51.4 / 52.0 (-1 %) | 21.7 / 22.8 (-5 %) |
| inf_DH_28 | – | – | 53.0 / 140.6 (-62 %) ‡ | 36.9 / 38.5 (-4 %) | 16.2 / 17.3 (-6 %) | 49.6 / 50.9 (-3 %) | 18.6 / 18.9 (-1 %) |
| inf_DH_28_2019 | – | – | 141.2 / 140.6 (+0 %) | 37.3 / 38.5 (-3 %) | 16.4 / 17.3 (-5 %) | 49.9 / 50.9 (-2 %) | 18.5 / 18.9 (-2 %) |

![InF](fig_inf.png)

### 4.3 Additional features 2017 (R1-1700990)

Oxygen absorption (UMi, 60 GHz). `attach_terminals` has no oxygen option; the loss is applied to the ray powers before the attachment, with the formula of the library (the result agrees with `oxygen=True` of `get_channels_from_rays` to 2e-15). As in 4.1, the difference with the present parameters comes from the parameter and glass changes. The known difference of the library, the missing τ_Δ of eq. 7.6-1, was not isolated here.

| Case | CL | SINR | DS |
|---|---|---|---|
| o2_UMi_60 | -138.4 / -141.5 (+3.1) ‡ | -18.4 / -21.5 (+3.1) ‡ | 122.1 / 137.4 (-11 %) † |
| r14_o2_UMi_60 | -141.3 / -141.5 (+0.2) | -21.3 / -21.5 (+0.2) | 123.1 / 137.4 (-10 %) † |

Spatial consistency, configuration 1 (UMi, 30 GHz, all UTs on the first floor, third cluster): section 5.6.

![Spatial consistency](fig_spatial_consistency.png)

*Delay and AOA of the third cluster, LOS state and channel response over the distance between two UTs. "Cluster slot": the third cluster slot of the library, whose identity is kept over the position; "sorted by delay": the cluster with the third smallest delay.*

## 5. Causes of the differences

Evidence levels: **reproduced**: a stated set of changes removes or greatly reduces the difference (the effect of a single change is shown only where it was tested alone); **consistent**: the data fit, but the sources do not say what they did; **open**.

### 5.1 InF: draft parameters of the 2019 campaign (delay spread: reproduced; angular spreads: consistent)

The cover sheet of R1-1909704 says that halls of 25 m (SL, SH) and 15 m (DL, DH) were proposed instead of the 10 m of Table 7.8-7. It also says that the scaling factors C of step 7 were not available for 25 clusters, so using those for 20 was proposed. The workbook confirms these factors for one source. Its parameter source, R1-1907968, gives

- the mean of the delay spread μ_lgDS = log10(70 V/S + 10) − 9 − 2.33 σ in NLOS with σ = 0.18, plus log10(0.76) in LOS (final: log10(30 V/S + 32) − 9.44 and log10(26 V/S + 14) − 9.35),
- other NLOS path losses for SH (50.5 + 12.8 log10 d) and DH (28.6 + 25.5 log10 d), no maximum with the SL loss for DL, and slightly other shadow-fading values,
- a factor of 0.6 on the LOS probability of DH beyond 1 m. The formula is not written out; the form used here is our reading.

`cal_variants.py` writes scenario files with these values; nothing else changes. The median delay spreads at 3.5 GHz then are 171, 168, 219 and 142 ns (reference 174, 171, 222, 141), and the coupling gain of DL and DH agrees within 0.4 dB. The angular spreads stay up to 14 % low at 3.5 GHz and 15 % at 28 GHz. With the scaling factors for 20 clusters they agree within 11.5 %, and most within 6 %. The mean difference changes from −4.9 to −0.6 %, the mean absolute difference only from 5.3 to 4.4 %; DL gets slightly worse (2.7 to 3.4 %). Open: the SL ASA and ZSA at 3.5 GHz and the SH ZSA at 28 GHz (10 to 11.5 % low). These runs use the same drops as those without the change; the delay spread does not change. Test change of the library (only for this experiment): in `qd_ssf_tr` (`src/ssf_clusters.cpp`) the last entries of `c_phi_n` and `c_theta_n`, for 25 clusters, are 1.289 instead of 1.358 and 1.178 instead of 1.282. The library has the correct values of v19.5.0. With that change and the 2019 parameters:

| Case | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|
| inf_SL_3.5_2019 | 171.3 / 174.0 (-2 %) | 29.2 / 29.2 (-0 %) | 15.2 / 15.9 (-5 %) ‡ | 29.2 / 32.6 (-10 %) † | 15.9 / 17.9 (-11 %) ‡ |
| inf_SL_28_2019 | 166.3 / 173.5 (-4 %) ‡ | 29.7 / 29.1 (+2 %) | 15.0 / 15.7 (-5 %) ‡ | 23.0 / 25.3 (-9 %) | 13.6 / 14.9 (-9 %) |
| inf_DL_3.5_2019 | 168.3 / 170.6 (-1 %) ‡ | 40.4 / 38.9 (+4 %) ‡ | 17.7 / 17.0 (+4 %) ‡ | 57.0 / 55.9 (+2 %) | 25.4 / 25.5 (-0 %) |
| inf_DL_28_2019 | 169.5 / 171.3 (-1 %) | 39.9 / 39.3 (+2 %) ‡ | 18.3 / 17.1 (+7 %) ‡ | 57.8 / 55.6 (+4 %) ‡ | 21.3 / 20.5 (+4 %) |
| inf_SH_3.5_2019 | 218.9 / 222.2 (-2 %) ‡ | 30.1 / 28.0 (+8 %) | 15.7 / 16.3 (-4 %) ‡ | 29.0 / 29.4 (-1 %) | 16.2 / 17.1 (-5 %) |
| inf_SH_28_2019 | 218.2 / 222.1 (-2 %) ‡ | 29.7 / 28.3 (+5 %) | 16.1 / 16.6 (-3 %) | 21.6 / 22.9 (-5 %) | 13.5 / 15.2 (-11 %) † |
| inf_DH_3.5_2019 | 141.6 / 140.8 (+1 %) | 39.8 / 38.4 (+4 %) | 17.5 / 17.3 (+1 %) | 54.0 / 52.0 (+4 %) | 23.0 / 22.8 (+1 %) ‡ |
| inf_DH_28_2019 | 141.2 / 140.6 (+0 %) | 39.2 / 38.5 (+2 %) | 17.4 / 17.3 (+1 %) | 52.5 / 50.9 (+3 %) | 19.6 / 18.9 (+4 %) |

**Consequence:** R1-1909704 is not a reference for the InF model of v19.5.0, in particular not for the delay spread.

### 5.2 Loss of infrared reflecting glass (reproduced)

All TR versions checked from v14.0.0 to v17.0.0 have L = 23 + 0.3 f (v18 was not checked), v19.5.0 has 25.4 + 0.11 f (f in GHz). At 70 GHz this is 10.9 dB less, and it enters the high-loss model of half of the buildings. Test change of the library: `L_irr = 23.0 + 0.3 * f` in `src/o2i_loss.cpp`. With all other parameters of v19.5.0 and the same seeds (median coupling gain in dB):

| Case | Library | Old glass | Reference 2016 |
|---|---|---|---|
| ls_UMi_30 | -129.8 | -130.9 | -131.6 |
| ls_UMi_70 | -144.8 | -148.6 | -148.3 |
| ls_UMa_30 | -138.1 | -139.2 | -140.0 |
| ls_UMa_70 | -152.2 | -155.7 | -156.1 |

The independent numpy implementation gives the same shift (option `old_glass`). The rest in UMa includes the changed LOS path loss (32.4 + 20 log10 d in 38.900 v14.0.0, 28 + 22 log10 d today); it is in the `r14_` rows.

### 5.3 2016 parameters (partly reproduced)

The 2016 campaign used TR 38.900 v14.0.0. Compared with it, the UMa ASD of O2I links fell from 10^1.25 to 10^0.58 degrees, which explains the change of the median UMa ASD from 20° to 6.5°. The InH model differs in most rows; for example the LOS K-factor was 2.12 + 0.84 log10(1 + f) dB with 8 clusters (today 7 dB, 15 clusters). The InH values of 38.901 v14.0.0 are already those of today, so 38.901 v14.0.0 does not explain the InH differences. `cal_variants.py` (`edits_2016`) lists all values that were changed and those that were not (ZOD offset, correlation distances).

With these parameters, the UMa ASD is −3 and −5 %, and the InH ASD, ZSD and ASA are within 12 % (6 and 30 GHz). The SIR agrees within about 0.1 dB in all configuration 1 cases. Open: the delay spread (5.4; also InH, −15 and −16 %), the ZSA (UMi +14 and +10 %, InH −11 %), the UMa coupling gain of configuration 1 at 6 GHz (+1.2 dB) and of the large-scale case at 30 GHz (+1.2 dB), the InH ASA at 30 GHz (−12 %), the large-scale SIR of InH (+0.4 to +0.6 dB; above the range at 6 and 30 GHz, inside it at 70 GHz), the large-scale coupling gain of InH at 30 and 70 GHz (+0.8 and +0.7 dB, outside the range) and the UMi ASA at 6 GHz (+6 %, outside the range). The limit K ≥ −5 dB in the scaling polynomials of the library was tested as a possible cause in InH: without it (`std::max(..., -100.0)` in `qd_ssf_tr`) the configuration 1 medians at 6 GHz with the 2016 parameters and the same drops change by at most about 1 % (ZSD +1.1 %, DS −0.7 %), much less than the open differences of 11 to 16 %. It is ruled out as their cause.

### 5.4 Delay spread and the sign of the shadow fading (consistent)

The library's median delay spread is below the median of the sources in all full-calibration comparisons except InH with the present parameters. The distribution of the sources is not a single group. For configuration 1 at 6 GHz in Rel-19 (18 sources), 10 UMi medians lie at about 140 to 160 ns and 8 at about 170 to 240 ns; 11 UMa medians lie at about 165 to 195 ns and 7 at about 225 to 290 ns. The library gives 145 and 183 ns.

In UMi and UMa, DS and shadow fading are negatively correlated (−0.4 to −0.7; SMa NLOS and O2I only −0.13). The serving cell is the strongest one, which favours links with a positive shadow fading, so their delay spread is smaller: about 218 ns over all O2I links of UMi (a separate test of a few drops) and 180 ns over the serving ones (campaign). The TR defines a positive shadow fading as more received power, and the library follows this. With the opposite sign of all correlations with the shadow fading (cases `flip_`), the medians become 228 ns (UMi) and 261 ns (UMa), which lie among the higher values. With all of them zero (`zero_`), they are 181 ns (UMi, also among the higher values) and 219 ns (UMa, between the groups). The coupling gain and SIR stay within the tolerance in all runs:

| Case | CL | SIR | DS | ASD |
|---|---|---|---|---|
| full1_UMi_6 | -105.5 / -106.1 (+0.6) | 3.3 / 3.7 (-0.4) | 144.9 / 156.1 (-7 %) | 20.8 / 19.6 (+6 %) |
| zero_full1_UMi_6 | -106.0 / -106.1 (+0.1) | 3.6 / 3.7 (-0.1) | 180.7 / 156.1 (+16 %) † | 19.2 / 19.6 (-2 %) |
| flip_full1_UMi_6 | -106.0 / -106.1 (+0.1) | 3.8 / 3.7 (+0.1) | 227.7 / 156.1 (+46 %) † | 18.4 / 19.6 (-6 %) |
| full1_UMa_6 | -119.1 / -119.1 (+0.0) | 5.5 / 5.7 (-0.2) | 182.7 / 188.8 (-3 %) | 6.46 / 6.35 (+2 %) |
| zero_full1_UMa_6 | -118.6 / -119.1 (+0.5) | 5.6 / 5.7 (-0.1) | 218.7 / 188.8 (+16 %) † | 6.30 / 6.35 (-1 %) |
| flip_full1_UMa_6 | -119.3 / -119.1 (-0.2) | 5.7 / 5.7 (+0.0) | 260.6 / 188.8 (+38 %) † | 5.69 / 6.35 (-10 %) † |

The medians of the library are in the lower group. The sign of the correlations with the shadow fading, or missing correlations, could explain part of the higher values, but the workbooks do not say what the sources used, and other causes are possible. (Setting only the DS–SF correlation to zero is not possible: the matrix of UMi LOS is then not positive definite.) The delay spread of SMa in configuration 3B cannot be explained in this way without a test, since the correlation there is weak.

### 5.5 Eigenvalues and the UT orientation (consistent)

Table 7.8-2 sets Ω_UT,β = 90°, which turns both polarisations of the UT; the cases use it. With β = 0° (upright), the smaller eigenvalue falls by 1.1 to 1.3 dB in UMi and UMa (by 7.2 dB in InH with the 2016 parameters). With the 2016 parameters the medians then are −6.4 (UMi) and −5.3 dB (UMa), against −6.4 and −5.4 dB of the 2016 sources; with β = 90° they are −5.1 and −4.1 dB. In Rel-19 the median of the sources lies between both settings (UMi −5.0, −5.8, −6.1 dB; UMa −7.7, −8.3, −8.9 dB for β = 90°, sources, β = 0°). This fits sources with both orientations; the channel response of nearby UTs (5.6) also fits β = 0°. In InH neither agrees; the median of the sources lies between the two (+3.5 and −3.8 dB at 6 GHz, range 14 dB wide).

### 5.6 Channel response of nearby UTs (effect of the phase: reproduced; UT setting of the sources: consistent)

Metric 6 of Table 7.8-5 correlates the narrowband channels of two UTs over their distance. Two things decide the result:

1. Each path of the library gets the phase −2π(d3D + cτ)/λ (`src/get_channels_planar.cpp`). Eq. 7.5-22 has no such term for NLOS rays. The phase turns by 2π over 1 cm at 30 GHz, so it removes the correlation between two positions. With the phase, the correlation is at most 0.04 at all distances for every UT setting.
2. With β = 90°, the heading turns the first antenna and its polarisation. With random headings (the TR setting) the correlation stays below 0.04 also without the phase. With β = 0° the vertical isotropic antenna does not depend on the heading.

| Distance | TR setting | β = 90°, equal headings, no path phase | β = 0°, random headings, no path phase | Sources: median (range) |
|---|---|---|---|---|
| 0 m | 0.03 | 0.87 | 0.89 | 0.90 (0.26 to 1.00) |
| 1 m | 0.03 | 0.53 | 0.58 | 0.57 (0.02 to 0.64) |
| 2 m | 0.02 | 0.28 | 0.36 | 0.37 (0.02 to 0.51) |
| 3 m | 0.01 | 0.16 | 0.21 | 0.25 (0.02 to 0.44) |

The 0 m bin has only 430 pairs. Both settings without the phase are close to the median of the sources at short distances and below it beyond; the data do not separate them. β = 0° also fits the eigenvalues (5.5). That the phase removes the correlation is shown; which setting the sources used is an inference. **The statement in `md/tr38901_inventory.md` (row "Step 11: NLOS coefficient") that the phase has no statistical effect holds for a single link but not for the correlation between UTs.** Whether the phase should stay is a design question (section 8.6).

The delay of the third cluster and the LOS state are in the range of the sources at all distances. The AOA correlation (cluster slot, real numbers as in note 1) is below their range from 3 m (marginally) to 8 m, for example 0.30 against 0.40 to 0.76 at 5 m; with the cluster sorted by delay it is below from 1 to 12 m. The jump of the angle at ±180° causes a large part: with the correlation of exp(jφ) it stays in the range at all distances (0.44 at 5 m, median 0.55). The set-up uses one site with three sectors, the serving sector and the minimum distance of UMi (10 m); the table says "single cell" and a minimum distance of 0 m for indoor drops.

## 6. Performance

### 6.1 Set-up

`cal_timing.py` was run on the idle machine (Ryzen 9 5950X, 16 cores / 32 threads, 2 CCDs) with the default OpenMP wait policy, with no other benchmark running. Every entry waited until the 1-minute load average was at most 2.0; the largest load before an entry was 2.0. The column "load" is the load before and after each entry; the load after it comes from the entry itself. Times are wall times in s, "total" includes the Python start-up. The raw data are in `cal_timing.json`, those of the memory, sector and oxygen measurements (`cal_probes.py`) in `cal_probes.json`.

### 6.2 Per case

| Case | UTs | total | layout | link states | rays | attach | metrics | channels | eigenvalues | peak GB | load |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ls_UMi_6, 10 drops | 5700 | 4.9 | 0.84 | 0.19 | – | 3.69 | 0.04 | – | – | 0.12 | 1.9 / 1.8 |
| ls_InH_6, 10 drops | 5760 | 3.3 | 0.67 | 0.39 | – | 2.12 | 0.03 | – | – | 0.11 | 1.8 / 4.3 |
| inf_SH_3.5, 4 drops | 2160 | 8.0 | 0.00 | 0.03 | 5.40 | 1.09 | 1.08 | – | – | 3.67 | 1.9 / 1.8 |
| full1_UMi_6, 4 drops | 2280 | 26.2 | 1.15 | 0.05 | 18.07 | 5.56 | 0.81 | – | – | 2.50 | 1.8 / 10.2 |
| full1_InH_6, 4 drops | 2304 | 8.4 | 1.11 | 0.08 | 2.26 | 3.66 | 0.85 | – | – | 2.49 | 2.0 / 6.1 |
| full2_UMi_6, 4 drops | 2280 | 25.0 | 0.05 | 0.15 | 18.78 | 4.00 | 0.80 | 0.47 | 0.24 | 2.49 | 1.9 / 9.3 |
| full3B_UMi_7, 2 drops | 570 | 33.6 | 0.06 | 0.03 | 7.89 | 1.61 | 0.21 | 22.08 | 1.30 | 3.72 | 1.9 / 13.9 |

Scaled to the drops of the campaign, one configuration 1 case in UMi needs about 4.4 min, one configuration 3B case about 11 min and one large-scale case in UMi (100 drops) about 50 s. The campaign itself ran under load: its stage times were 4.1 to 4.2 min (configuration 1 in UMi and UMa), 11 to 12 min (3B) and 44 to 87 s (large scale in UMi, UMa and SMa).

### 6.3 Bottlenecks

Thread scaling of configuration 1 (UMi, 2 drops of 570 UTs):

| Threads | total | rays | attach | peak GB | load |
|---|---|---|---|---|---|
| 1 | 114.4 | 58.9 | 52.8 | 0.83 | 1.9 / 1.2 |
| 2 | 59.8 | 31.4 | 26.4 | 0.91 | 1.2 / 1.8 |
| 4 | 32.0 | 16.9 | 13.4 | 0.94 | 1.8 / 2.5 |
| 8 | 18.9 | 10.5 | 6.8 | 1.07 | 2.0 / 3.5 |
| 16 | 13.5 | 8.4 | 3.6 | 1.53 | 1.9 / 5.3 |
| 32 | 13.4 | 9.1 | 2.8 | 2.46 | 1.9 / 8.8 |

Thread scaling of the channels of configuration 3B (UMi, 171 UTs, 256 × 4 ports, 3 sectors):

| Threads | total | rays | channels | peak GB | load |
|---|---|---|---|---|---|
| 1 | 179.7 | 23.0 | 146.9 | 1.88 | 2.0 / 1.2 |
| 8 | 24.8 | 3.6 | 19.3 | 2.18 | 1.2 / 3.0 |
| 32 | 11.8 | 3.3 | 7.2 | 2.16 | 1.9 / 4.3 |

- **`generate_rays`** takes 69 % of configuration 1 in UMi: 43,320 links in 18 s, 0.4 ms per link. It scales well up to 8 threads (5.6 times), then little: 7.0 times with 16 threads (one per core) and 6.5 times with 32. The loop is over the groups of links with the same site, image, conf and seed, and its largest groups limit the balance (from the code, not profiled). The RSRP attachment scales to 32 threads (19 times).
- **Memory** is not set by the rays (about 33 kB of arrays per link, 0.35 GB for 10,830 links) but mostly by the working memory of the threads: the peak for these rays is 0.83, 0.96, 1.43 and 2.40 GB with 1, 8, 16 and 32 threads. After the rays are deleted, the process holds 0.80, 0.93, 1.40 and 1.46 GB, and after `malloc_trim` 0.04, 0.17, 0.53 and 0.61 GB. So the allocator (glibc) keeps a large part, nearly all of it with one thread; with 32 threads the values vary between runs (three other runs kept 1.4 GB after `malloc_trim`), and what holds the rest was not traced. The memory does not grow over the 40 drops of a case, so this is not a leak. The campaign peaks were 2.7 to 2.9 GB in the 40-drop runs of configuration 1, 3.2 to 4.3 GB in configuration 3B and up to 4.1 GB in InF.
- **Configuration 3B**: the channels take 66 % of the time. `layout["pairing"]` selects sites, not sectors, so `get_channels_from_rays` computes three sectors per UT and the evaluation uses one. The internal function `channels_of_nodes`, which `get_channels_tr38901` uses with `links = "serving"`, computes only one. With the arrays of configuration 3B and 228 UTs, the whole call took 5.2 and 5.4 s with "serving" and 10.4 and 10.5 s with "site" (load before each call below 2.0).
- **Waiting OpenMP threads:** the passive policy changes nothing here (26.2 s in both cases); `ls_UMi_6` is slightly faster (4.5 against 4.9 s).
- The Python evaluation is small: 0.8 s for the spreads of 2280 UTs and 1.3 s for the eigenvalues of 570 UTs with 1024 coefficients per tap. C++ versions would not shorten the calibration noticeably.

## 7. How to present the results

**Recommendation:** a tutorial as the main form, one small Catch2 fixture, and this study as the record of one library state.

### 7.1 Accuracy of short runs

It follows from the scatter between drops (570 UTs per drop, InH 576). Two standard errors of a median, estimated from the campaign:

| Case and metric | 2 drops | 5 drops | 10 drops | 20 drops |
|---|---|---|---|---|
| UMi large scale, coupling gain | 2.8 dB | 1.8 dB | 1.3 dB | 0.9 dB |
| UMi large scale, SIR | 0.9 dB | 0.6 dB | 0.4 dB | 0.3 dB |
| SMa 1299 m large scale, coupling gain / SIR | 0.8 / 0.8 dB | 0.5 / 0.5 dB | 0.4 / 0.3 dB | 0.3 / 0.2 dB |
| UMi config 1, coupling gain | 2.4 dB | 1.5 dB | 1.1 dB | 0.8 dB |
| UMi config 1, DS / ASA | 9 / 4 % | 6 / 2 % | 4 / 2 % | 3 / 1 % |
| InH config 1, DS / ASA | 9 / 7 % | 6 / 5 % | 4 / 3 % | 3 / 2 % |

A fixed seed makes a test repeatable, not more accurate. A test against the sources must allow for this error plus the difference found in this study. A test against a stored value of the same seed detects every change, also wanted ones, and fails when the random numbers change.

### 7.2 Option 1: Catch2 fixtures

They run on every `make test` and catch a broken chain, but 3 to 4 s allow only a coarse check. A full calibration does not fit: one UMi drop of configuration 1 takes about 6.5 s. **Use one fixture:** SMa large scale at 7 GHz, ISD 1299 m, 3 drops of 570 UTs, median coupling gain and SIR within 1.3 dB of R1-2506406. Two standard errors are 0.65 dB, the differences found here are at most 0.1 dB, and the rest is a margin. (ISD 1732 m is not suitable: it differs by 0.55 dB and scatters more.) Five drops took 3.1 s in Python with start-up on this machine, so three take about 2 s by scaling; this has to be measured in Catch2, with the passive wait policy and on a machine with fewer cores. An InH case would be faster (1.8 s for 5 drops), but it differs more from its reference (2016, same large-scale parameters): +0.8 dB coupling gain and +0.5 dB SIR at 6 GHz, with the SIR above the range of the sources. Its serving links are 98 % LOS, so it says little. The exact checks belong in unit tests: the spread definitions (two paths, 40 random links against the shift search) and the eigenvalues against a direct DFT cost milliseconds and catch errors that a statistical test hides.

### 7.3 Option 2: calibration tutorial (Python)

It is visible and citable, runs at every release, teaches the calibration and is maintained. **Use it as the main form**, level *Advanced*. Content:

- large scale for UMi, UMa, SMa and InH, 10 drops each (about 4 × 5 s),
- configuration 1 for UMi (4 drops, 26 s) and InH (4 drops, 8 s),
- the cause of one difference, for example the glass, and a link to this study for configuration 3B and the other causes.

This is about 55 s on this machine, within the limit of one to two minutes per tutorial. On 8 threads configuration 1 takes about 1.4 times as long; 3 drops of UMi are then safer. The accuracy of 7.1 must be stated in the text. The reference values have to be in the notebook if the website cannot publish a data file (to be checked). Section 8.1 should be done before it is written. Sections 8.2 and 8.4 are needed only if configuration 2 or 3B is added, which also adds run time.

### 7.4 Option 3: separate study

It has the full statistics, the causes and the experiments with changed parameters and library, but runs for hours and drifts when the library changes. **Keep this study** as the record of commit 72eb4501 without maintaining it, and repeat it at a release that changes the channel model.

## 8. Missing functions and proposed follow-up work

Each section can be worked on separately ("Goal" gives a proposed call that the design step may change). Section 11 says how to run the scripts. The prototypes are the reference for the results. None of these is a wrong result of the channel model except where stated.

| Section | Change | Type | Recommendation | Effort |
|---|---|---|---|---|
| 8.1 | Angular spread definitions, wrong doc statement | API, docs | **Do first** | small |
| 8.2 | Serving sector in the channel stage | API | **Do** (about half the time of a one-call run with 3B arrays; estimated 44 % of the 3B case) | small |
| 8.3 | Oxygen absorption in the attachment | API | Do; can be done with 8.2 (same source file `src/layout_pipeline.cpp`, different functions) | small |
| 8.4 | Eigenvalues of PRB covariance matrices | new function | Do before a tutorial that includes configuration 2 or 3B | medium |
| 8.5 | SIR and SINR | new function or recipe | Keep as recipe in the tutorial (10 lines of numpy) | small |
| 8.6 | Propagation phase of NLOS paths | design decision | Decide; correct the inventory now | medium |
| 8.7 | Ray generation: thread balance and memory | performance | Report-only (issue candidate) | medium to large |

### 8.1 Angular spread definitions of calc_angular_spread

- **Problem:** `calc_angular_spread` uses √(Σ p·wrap(φ − φ̄)²) about the circular mean. Its docs call this "the second-moment definition of 3GPP TR 38.901", but the TR (Annex A.1, eq. A-1, in all versions checked from v14.0.0 to v19.5.0) uses √(−2 ln(|Σ p e^{jφ}| / Σ p)), and clause 7.8.2 asks for TR 25.996, the minimum over the shifts. A user who calibrates with the library function gets neither. Nothing is wrong in the generated channels.
- **Size:** for the UMa ASA at 6 GHz the three give 60.2 / 59.9 / 60.2° (A-1, TR 25.996, library) at the median and 109.5 / 90.1 / 93.7° at p95. For the InH ASA they give 26.8 / 30.6 / 30.6° at the median. The library and TR 25.996 agree within 1 % at the medians and differ by up to 4 % at p95; A-1 differs most at large spreads, and by −12 % at the median in InH.
- **Today:** `python cal_test.py` compares all definitions and shows that `calc_angular_spread` equals the second moment (deviation 4e-15); example of 40 random paths: A-1 87.2°, TR 25.996 81.6°, library 82.0°. Code: `src/qd_tools_calc_angular_spread.cpp` (helper `calc_angular_spread_1d`, doc block), `include/quadriga_tools.hpp`, `api_python/qpy_channel_statistics.cpp`, `api_mex/calc_angular_spread.cpp`; tests `tests/catch2_tests/test_calc_angular_spread.cpp`, `tests/python_tests/test_calc_angular_spread.py` and `tests/mex_tests/test_calc_angular_spread.m`. Checked at 72eb4501.
- **Goal (proposal):** a string input `definition` with `"second_moment"` (default, today's result), `"circular"` (A-1) and `"TR25996"`, for example `azimuth_spread, elevation_spread, ... = quadriga_lib.channel.calc_angular_spread( az, el, powers, definition="circular" )`; the same in C++ and MATLAB. It should work together with `wrapping` and `quantize_deg`.
- **Basis:** eq. A-1 of TR 38.901 v19.5.0; TR 25.996; prototypes `circular_spread`, `spread_25996` (O(n log n), with cumulative sums over the sorted angles) and `second_moment_spread` in `cal_lib.py`.
- **Decisions and open questions:** the default (keeping the second moment avoids changed results; `circular` would be the TR definition); A-1 is infinite for a resultant of 0 (the prototype clips); what `quantize_deg` means for the other two.
- **Done when:** the docs name the three definitions and their sources correctly; two equal paths at ±30° give 30°, 30° and √(−2 ln cos 30°) in radians converted to degrees (30.7°) for second moment, TR 25.996 and A-1, also across the ±180° cut; 40 random links agree with a search over 7200 shifts (TR 25.996; the prototype reaches 3e-13°).
- **Scope:** C++, Python, MATLAB, docs and tests of this function; the rows of Annex A.1 and clause 7.8 in `md/tr38901_inventory.md`. Not the cluster angular spread of A.3.

### 8.2 Serving sector in get_channels_from_rays

- **Problem:** `layout["pairing"]` pairs sites and terminals, so the channel stage returns all sectors of the serving site. A calibration needs only the serving sector and computes three channels per UT. In configuration 3B the channels are 66 % of the time.
- **Today:** in `cal_run.py`, `get_channels_from_rays(Ls, [rays[k] for k in lk], i_link=lk, ...)` returns 3 channels per UT and `index[0]` selects one. `get_channels_tr38901` avoids this with the internal function `qd_layout::channels_of_nodes` (`src/get_channels_tr38901.cpp`, `links = "serving"`). With 228 UTs, 256 × 4 ports and its own attachment, the call takes about 5.3 s with "serving" and 10.5 s with "site" (`cal_probes.json`).
- **Goal (proposal):** an optional input `tx_node` of `get_channels_from_rays` and `get_channels_layout`, one Tx node per Rx terminal (the first output of `attach_terminals`): `channels, index = quadriga_lib.layout.get_channels_from_rays( layout, rays, i_link=i_link, tx_node=node )`; empty means all sectors (today).
- **Basis:** `channels_of_nodes`, defined in `src/layout_pipeline.cpp` and called in `src/get_channels_tr38901.cpp`.
- **Open questions:** the name; `channels_of_nodes` needs one Tx node per Rx **node**, `attach_terminals` returns one per **terminal**, so the new input has to be expanded for terminals with several nodes; the helper has fixed values for mobility, oxygen, absolute delays and overlap and cannot be used unchanged without losing these options; whether a terminal may name several Tx nodes (multi-connectivity); what happens if `tx_node` and `pairing` do not agree (an error is proposed).
- **Done when:** with `tx_node` the result equals the selected subset of today's output within numerical tolerance (coefficients, delays, `index`), and the number of channels is the number of Rx nodes times the number of frequencies. No timing test.
- **Scope:** C++ (`src/layout_pipeline.cpp`, `include/quadriga_layout.hpp`), `api_python/qpy_layout_pipeline.cpp`, `api_mex/get_channels_from_rays.cpp` and `api_mex/get_channels_layout.cpp`, docs, tests. Not `attach_terminals`. The estimate of 44 % for configuration 3B is two thirds of its channel time (22.1 of 33.6 s), assuming that this time scales with the number of channels.

### 8.3 Oxygen absorption in attach_terminals

- **Problem:** Table 7.8-3 asks for the coupling loss, the SINR and the attachment with oxygen absorption. `get_channels_from_rays` has `oxygen`, `attach_terminals` does not, so at 60 GHz the serving cell and RSRP leave out the oxygen loss: in one UMi drop of 570 UTs (`cal_probes.json`) the median loss is 2.5 dB on the serving links and 6.0 dB over all links, and 9 % of the UTs change their serving cell.
- **Today:** `apply_oxygen` in `cal_lib.py` scales the ray powers before the call with eq. 7.6-1 (τ_Δ = 0, as the library). The channels then agree with `oxygen=True` to 2.1e-15 relative.
- **Goal (proposal):** `attach_terminals( layout, rule="rsrp", rays=rays, oxygen=True )`; for `"large_scale"` the loss over the LOS distance.
- **Basis:** TR 38.901 eq. 7.6-1 and Table 7.6.1-1; `src/ssf_paths.cpp` (`path_gain`).
- **Open questions:** whether the large-scale rule gets the option too; τ_Δ in NLOS (a separate known difference; the median effect is small, see `md/ssf_notes.md` A19).
- **Done when:** the RSRP with `oxygen=True` equals that of rays scaled with `apply_oxygen` within numerical tolerance, and `oxygen=False` is unchanged.
- **Check of the prototype:** compare `get_channels_from_rays(..., oxygen=True)` with the same call on rays from `apply_oxygen`.
- **Scope:** `src/layout_pipeline.cpp`, `include/quadriga_layout.hpp`, the Python binding (registered in `api_python/python_layout.cpp`), `api_mex/attach_terminals.cpp`, docs, tests; `get_channels_tr38901` could pass the option on (to be decided).

### 8.4 Eigenvalues of PRB covariance matrices

- **Problem:** metric 4 of Table 7.8-2 (and the metrics of Tables 7.8-4 and 7.8-6A to C) needs the eigenvalues of the mean covariance matrix over the subcarriers of a PRB. Today this takes `freq_response`, a reshape, an einsum and an eigendecomposition, and the normalisation is easy to get wrong.
- **Today:** `prb_eigenvalues` and `prb_carriers` in `cal_lib.py`; checked against a direct DFT with a loop over the subcarriers (relative deviation 7e-8; `freq_response` computes in single precision).
- **Goal (proposal):** a function such as `ev = quadriga_lib.channel.calc_eigenvalues( coeff, delay, carriers, group=12 )` with `ev` `(n_min, n_group)` per channel, `n_min` the smaller of the two port counts, linear and descending. An alternative is a recipe in the docs of `freq_response`.
- **Basis:** the note of Table 7.8-2; the channels must have no link gain (`flags` without `"pathloss"`).
- **Open questions:** Rx or Tx covariance. For one subcarrier both have the same non-zero eigenvalues, for a mean over several they differ; the calibration uses the Rx side (fewer ports). C++ or recipe: the Python version is not a bottleneck (1.3 s for 570 UTs and 1024 coefficients per tap, 8 PRBs).
- **Done when:** the result agrees with the direct sum within 1e-6, and with it in place of `prb_eigenvalues` the medians of configuration 2 are reproduced: `python cal_run.py <folder> "full2_*" 40 570`, `python cal_report.py <folder> -o <existing folder>`, then compare SV1, SV2 and SVR with the published `cal_results.csv`.
- **Scope:** one function in "Channel data and processing", both wrappers, docs, tests. No change of `freq_response`.

### 8.5 SIR and SINR

- **Problem:** `attach_terminals` returns the gains, the user computes SIR and SINR.
- **Today:** `geometry` in `cal_lib.py` (relative powers, to avoid cancellation; checked with three cells and noise by hand, 6e-15 dB).
- **Goal:** no function. A recipe in the notes of `attach_terminals` and in the tutorial is enough.
- **Done when:** the docs show the recipe. **Scope:** documentation only. If a function is wanted, the contract is that of the prototype.

### 8.6 Propagation phase of NLOS paths

- **Problem:** `get_channels_planar` and the GBSM chain give each path the phase −2π(d3D + cτ)/λ. Eq. 7.5-22 gives NLOS rays only their random initial phase and the antenna phases. For one link this has no statistical effect. For two UTs a wavelength apart it has: with spatially consistent phases (clause 7.6.3) the TR expects a correlated channel response, but the phase removes the correlation (section 5.6).
- **Today:** `python cal_sc.py 100 600 1`: the rows `H` (library) and `H_no_path_phase` (the phase of each path length removed), with three settings of the UT orientation; results in `cal_results_sc.csv`. The script evaluates one snapshot per UT and no motion.
- **Background:** in the default mobility mode of the TR methods (`phase`), the path length is fixed within a segment, so the length phase is constant per ray, and the Doppler shift comes from a separate displacement phase (`src/ssf_paths.cpp`). In a test of one UMi link at 30 GHz (times 0 and 0.02 s, `output="rays"`, `mobility="phase"`), the ratio of the coefficients of the two snapshots was the same with and without the factor exp(2πj·`path_length`/λ), to 4e-16; the script of this test is not part of the package. Leaving the phase out for NLOS rays does therefore not change the Doppler shift within a segment; transitions between segments were not tested. In the mode `drift` the Doppler shift comes from the path length, so the phase must stay. The LOS path keeps its phase −2π d3D/λ (eq. 7.5-29); the ground reflection needs its own decision. Issue #25 (nearby UTs keep nearly the same tap fading) must be considered together with this: without the phase, nearby UTs become more alike.
- **Goal:** decide between options (a) to (c); in every case correct `md/tr38901_inventory.md`, row "Step 11: NLOS coefficient". Code: `src/get_channels_planar.cpp` (the phase), `src/gbsm_single_link_channel.cpp` (its caller) and `src/ssf_paths.cpp` (the Doppler phase).
- **Options:** (a) keep the phase and correct the inventory and docs; (b) an option that leaves it out for the NLOS rays of the TR methods in mobility `phase`; (c) make this the default of the TR methods. (b) and (c) need tests of the segment transitions.
- **Done when:** the inventory states the effect for UT pairs (independent of the option); for (b) or (c), metric 6 with upright UTs is in the range of the sources at 0 to 2 m, the LOS phase is unchanged and the Doppler tests pass.
- **Scope:** the correction of the inventory is small. Everything else needs a design round.

### 8.7 Thread balance and memory of generate_rays (issue candidate, report-only)

- **Problem:** beyond 16 threads `generate_rays` does not get faster, and its memory grows with the threads (section 6.3). Part of the freed memory stays in the process; with 32 threads it was not traced where.
- **Today:** `cal_timing.json` (thread scaling) and `cal_probes.json` (memory): peaks of 0.83, 0.96, 1.43 and 2.40 GB with 1, 8, 16 and 32 threads for the rays of 10,830 links (`python cal_probes.py out.json`).
- **Code:** the functions `rays` and `group_rays` in `src/layout_pipeline.cpp` (`qd_batch_loop` over the groups; one thread handles one group).
- **Goal:** profile the group sizes and the work buffers, then decide. **Scope:** `generate_rays`, without a change of its results or interface. Thread scaling: `python cal_timing.py <out.json>` on an idle machine.
- **Ideas (not tested):** split large groups into blocks, reuse work buffers per thread, process the links of the attachment in batches as `get_channels_layout` does, so that a calibration does not have to hold all rays.
- **Done when:** to be decided; a profile of the groups and the buffers comes first. Timing tests depend on the machine and are not suitable.

## 9. Missing model features

These were not prototyped. The cases can only be calibrated when the feature exists; the baseline (sections 3 and 4) now is a starting point. The reference data are in R1-1700990 (blockage, large bandwidth, spatial consistency with mobility) and R1-2506406 (near field and spatial non-stationarity).

| Feature (TR clause, table) | State of the library | First test of an implementation |
|---|---|---|
| Blockage A and B (7.6.4, 7.8-6) | Not implemented. Model A changes cluster powers, for example between `ssf_clusters` and `ssf_rays`; model B needs per-ray knife-edge terms | Model A: coupling loss, SINR and ASA of the serving cell (10 sources); model B has one source only |
| Large bandwidth (7.6.2.2, 7.8-4) | No random ray offsets, delays and powers for the TR methods; `NumSubPaths` = 40 has fixed offsets. The per-element delays exist | Largest eigenvalue at 30 GHz with 2 GHz bandwidth (9 sources) |
| Spatial consistency with motion (7.6.3.2, 7.8-5 configuration 2) | Procedures A and B not implemented (`md/ssf_notes.md`, D1); the library uses other mobility modes | Coupling loss and SIR only (5 sources for procedure A, none for B); the rates of change of power, delay and AOA have one source and no usable reference |
| Near field, NLOS (7.6.13, 7.8-6A) | The LOS part exists with mobility "drift"; s_TRP and s_UE do not. The `NF_*` values are in the scenario files but not read | Ratios of the eigenvalues over the distance, configuration 1 |
| Spatial non-stationarity, BS and UT (7.6.14, 7.8-6B and 7.8-6C) | Not implemented; the `SNS_*` values are in the files but not read | Coupling loss and ratios of the eigenvalues |
| τ_Δ in the oxygen loss (7.6.1) | Known difference (`md/ssf_notes.md`, A19) | Oxygen case of section 4.3; the estimated effect (p99 of 0.71 dB in UMi) is below its sampling error |
| ISAC (7.9.6) | No sensing model | – |

## 10. Open questions and report-only findings

Technical questions without an explanation:

1. **Configuration 3B UMi, coupling gain +1.7 dB** against R1-2506406 (in the range, 7 standard errors of the library; about 3.4 with a rough error of the median of the sources). It is not a sampling effect: two other sets of 60 drops give −111.0 and −111.1 dB (reference −112.6 dB). UMi is also 0.6 and 0.9 dB high in configurations 1 and 2, within the tolerance; UMa and SMa agree within 0.5 dB in 3B. The ports of 3B have one element and cannot be tilted electrically. In a small test (4 drops), a mechanical tilt of 12° instead changed the gain of a UT by −0.3 dB in the median.
2. **SMa in configuration 3B:** 1299 m delay spread and ASD −11 %, 1732 m smaller eigenvalue −1.3 dB (all in the range). The notes in the workbook show that the sources did not all use the same SMa model details, which may add to the spread.
3. **Remaining differences to 2016** with its parameters (section 5.3): the ZSA of UMi and InH, the delay spread of InH, the ASA of InH (30 GHz) and UMi (6 GHz), two UMa coupling gains, and the large-scale SIR (all frequencies) and coupling gain (30 and 70 GHz) of InH. The delay spread of UMi and UMa is in item 5. For InF, the SL ASA and ZSA at 3.5 GHz and the SH ZSA at 28 GHz stay 10 to 11.5 % low (section 5.1). Not changed in the 2016 runs: the ZOD offset, the correlation distances and possible differences of the algorithm of 38.900 v14.0.0 (for example the scaling factors).
4. **InH smaller eigenvalue** (section 5.5): neither β = 0° nor β = 90° alone matches (6 GHz, 2016 parameters). The reference lies between them, so a mix of orientations is not excluded, but the 14 dB range does not allow a conclusion.
5. **Groups of the delay spread** (section 5.4; SMa not tested): only a source's own description could prove the sign of the shadow fading as the reason.
6. **AOA correlation** (section 5.6): with the circular definition above the median of the sources at 1 to 3 m, below it from 4 to 15 m, and always in the range. The sources may unwrap the angles or take another cluster.
7. **LOS probability of InF-DH in 2019:** the form of the formula with d_subsce and p_subsce is our reading.
8. **UT orientation in metric 6:** the TR setting (β = 90°, random heading) does not give the published correlation. β = 0° with any heading, or β = 90° with equal headings, does without the path phase; the data do not separate them.
9. Not tested: RMa (no 3GPP calibration was found), InH mixed office, the cluster-level effect of CR 0043, the optional config 4 (7 GHz: 3 to 5 sources, 2 to 4 for the eigenvalues; 15 GHz: 1 source).

Findings for the documentation (no code changes):

- **`md/tr38901_inventory.md`:** row "Step 11: NLOS coefficient" (section 5.6); "no 3GPP calibration has been reproduced" (line 41 and section 3.8) is outdated; the rows 7.8.1 to 7.8.4 can cite this study; section 6: "Angular spread definition", "InF calibration" and "Full calibration" have results now (sections 8.1, 4.2 and 3); the K ≥ −5 dB limit changes the InH medians of configuration 1 at 6 GHz by at most about 1 % (section 5.3).
- **Reference values:** the values of the final R1-2506406 are in `cal_reference.csv`; they differ from those of the drafts. For example the median UMa ASD of configuration 1 is 6.35° (8.3° in the June draft) and the SMa 7 GHz, 1299 m, config 3B ASA is 40.8° (25°). R1-1909704: the proposed halls were 25 m and 15 m high, the proposed factors C are those for 20 clusters (confirmed for one source), and the parameters are those of the draft R1-1907968. The curve values can be generated with `cal_refs.py`; the halls, factors and parameters come from the documents.
- **Report-only, existing issues:** #25 (correlated taps of nearby UTs; consider with 8.6) and #41 (OpenMP overhead; not seen in these long runs). No new issue was filed. Candidates if work is put off: sections 8.6 and 8.7, and blockage or large bandwidth from section 9.

Decisions needed from the maintainer: the order of the follow-ups and their contracts (8.1 to 8.4), the phase (8.6), the form of presentation (section 7), and whether the document corrections are made in one change.

## 11. Reproducing the results

The scripts need numpy and quadriga_lib (`PYTHONPATH=<repository>/lib`); the figures also need matplotlib (with Pillow), and `cal_refs.py` needs openpyxl. Run them in this folder, with `OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1` except for the timings.

| Script | Purpose |
|---|---|
| `cal_cases.py`, `cal_run.py` | The cases and their runs: `python cal_run.py out "full1_UMi_*" 40 570` (case pattern, drops, UTs per drop); one `.npz` per case |
| `cal_variants.py` | Scenario files with the 2016 and 2019 parameters and with the shadow-fading correlations reversed or set to zero |
| `cal_lib.py`, `cal_test.py` | Evaluation prototypes and their checks |
| `cal_sc.py` | Spatial consistency: `python cal_sc.py 100 600 1 [output file]` |
| `cal_probes.py` | Memory, sector and oxygen measurements: `python cal_probes.py cal_probes.json` |
| `cal_independent.py` | Second implementation of the large-scale model without the library: `python cal_independent.py 40000 [old_glass]` |
| `cal_timing.py` | Run times on an idle machine: `python cal_timing.py cal_timing.json` |
| `cal_report.py`, `cal_figures.py` | `python cal_report.py out [out_2016]` writes `cal_results.csv` and `comparison.md`; then the figures |
| `cal_refs.py` | Rebuilds the reference files from the unpacked 3GPP documents listed in it: `python cal_refs.py <folder>` |

The campaign, with the unchanged library (one folder), takes about 3 h (under load) on the machine of section 6; the runs with a changed library add about 0.8 h, plus `cal_sc.py` and the timings:

```
python cal_run.py out "ls_*" 100 570
python cal_run.py out "inf_*" 40 540
python cal_run.py out "full[12]_*" 40 570
python cal_run.py out "full3B_*" 40 285
python cal_run.py out "o2_*" 40 570
python cal_run.py out "flip_*" 20 570
python cal_run.py out "zero_*" 20 570
python cal_run.py out "upright_full2_*" 20 570
```

With the glass change of section 5.2 and a folder of its own: `"r14_ls_*" 60 570`, `"r14_full*" 20 570`, `"r14_o2_*" 20 570` and `"upright_r14_*" 20 570`; the table in 5.2 uses `"ls_UM[ai]_[37]0" 100 570` with this library in a third folder. The table at the end of 5.1 needs the change described there and `"inf_*_2019" 40 540`, again in a folder of its own. Nothing checks which library is used: a case `r14_*` run with the unchanged library gives other results without a warning. The `.npz` files of the campaign are not part of the package. Without a first seed, every case uses its own fixed seeds, so a repeat with the same library gives the same statistics.

`cal_report.py` and `cal_sc.py` replace the published files in this folder. For trial runs, use the option `-o <existing folder>` (`cal_report.py`) or the output file (`cal_sc.py`), or a copy of this folder. Use at least two drops; with one drop the standard errors are `nan`.
