# Calibration of the TR 38.901 channel model in quadriga-lib

This study runs the calibrations of 3GPP TR 38.901 clause 7.8 with quadriga-lib and compares them with the published results of the 3GPP calibration campaigns. It answers where the library lands, which further calibrations the library supports and whether their references can confirm them, why differences remain, which library functions a calibration uses, and how fast it runs. The Python scripts in this folder reproduce every number that is not marked as a separate measurement (section 12).

- **Library:** quadriga-lib at commit b04d2bbd, unchanged, with the parameters of TR 38.901 v19.5.0; Python module built with GCC 12, AVX2 on. The version string of the module (`qd.version()`) was not updated at this commit and does not identify the library state, so every result file stores the commit of the module's checkout. The campaigns ran at the earlier commit f1bb6913; with the scripts of this folder, the first two drops of 14 cases (large scale, configurations 1, 2, 3B and 4B, InF, the oxygen pipeline case, the feature cases of oxygen, blockage A, grip, large bandwidth and near field, Table 7.8-5) and of `cal_sc.py` give exactly the same values for every UT at b04d2bbd, so the results hold for b04d2bbd. Runs with a changed library test a cause; they are marked, and their one-line changes are given.
- **References:** summaries over the contributing companies (called *sources* here): minimum, median and maximum at each percentile and the number of sources. The files contain no source names. Curves with fewer than four sources are left out, because with three the minimum, median and maximum would be the single curves; such references are mentioned only in general terms.
- **Numbers:** measured with the scripts of this folder unless marked *derived* (computed from formulas of the TR or from measured values), *assumption*, or *separate measurement* (not reproducible from the files of this folder, for example the run times and the comparison with Sionna).

## 1. Summary

### 1.1 Where does the calibration land?

**Rel-19 (R1-2506406, TR 38.901 v19.0.0, the reference closest to the library):** 81 of the 82 compared medians (large scale, configurations 1, 2 and 3B; UMi, UMa and SMa; 6 and 7 GHz) are inside the range of the 10 to 18 sources, and 77 are within the tolerance of section 2 (1 dB, 10 %). The five others are in configuration 3B: the delay spread of UMi, UMa and SMa 1299 m (−12, −17 and −11 %; UMa 0.4 % below the smallest source), the UMi coupling gain (+1.1 dB) and the smaller eigenvalue of SMa 1732 m (−1.3 dB). Large scale and configurations 1 and 2 meet the tolerance in all comparisons. The new configuration 4B (section 5.7) agrees in coupling gain and SIR; in UMi and UMa its four sources report larger delay spreads than the library.

**2016 (R1-165974, R1-165975), 2019 InF (R1-1909704), 2017 features (R1-1700990):** these campaigns used earlier model versions, so most large differences come from changes of the TR, not from the library. Against 2016, 18 of 27 large-scale medians are in the range and 20 within tolerance; in configurations 1 and 2 (UMi, UMa, InH; 6 to 70 GHz) 96 of 144 are in the range and 70 within tolerance. The main differences and their causes (section 7; evidence levels: *reproduced*, a stated change removes or greatly reduces the difference; *consistent*, the data fit, but the sources do not say what they did; *open*; SF: shadow fading):

| Difference | Cause | Evidence |
|---|---|---|
| Coupling gain of UMi and UMa at 30 to 70 GHz, 0.8 to 5.3 dB above the 2016 and 2017 sources (except the one-site reading of Table 7.8-5, section 5.8) | Loss of infrared reflecting glass changed after v17.0.0 | Reproduced for large scale: the old glass loss in the independent large-scale model lowers the median by 1.1 dB (30 GHz) and 3.6 to 3.7 dB (70 GHz), to within 0.6 dB of the 2016 medians; configurations 1 and 2 at 70 GHz keep up to 1.7 dB beyond the glass change (open, 7.2) |
| UMa ASD 6.7° against 20.1°; InH spreads up to 41 % off | Parameters of TR 38.900 v14.0.0 | Reproduced: with the 2016 parameters, UMa ASD −4 %, InH ASD and ASA within 7 % at 6 GHz (7.3); some InH differences stay open |
| InF delay spread about a third of the 2019 sources | Draft parameters and ceiling heights of the 2019 campaign | Reproduced: within 2 % with the 2019 parameters; angular spreads within 9.4 % with the scaling factors for 20 clusters (test build, 7.1) |
| Delay spread below the source median in UMi and UMa | The sources form groups | Consistent: the opposite sign of the SF correlations moves the library into the upper group (7.4) |
| Smaller eigenvalue of configuration 2 in UMi and UMa 1.2 to 1.4 dB above 2016 (UMa: with the 2016 parameters) | UT orientation | Consistent: with the 2016 parameters and β = 0° within 0.2 dB (7.5) |

### 1.2 New calibrations and what their references can show

| Feature (TR table) | Can the reference confirm it? | Result | Section |
|---|---|---|---|
| Oxygen absorption, one call (7.8-3) | Partly: as the shift of the same sources from 2016 to 2017 | Consistent: coupling gain shift −3.21 dB against −3.04 [−4.59 .. +0.70] dB of the sources (their range includes zero); delay spread −23 ns against −41 [−105 .. −15] ns, inside | 5.1 |
| Blockage model A (7.8-6) | Partly, as the shift of the same sources | ASA confirmed: −8.6° against −6.9 [−11.5 .. −4.0]°; coupling gain consistent: −2.73 dB against −2.47 [−7.54 .. +0.87] dB (the range includes zero) | 5.2 |
| Blockage model B (7.8-6) | No (one source) | Formula check of `screen_loss`: equal to 1e-10 dB | 5.2 |
| UT grip, configuration A at 7 GHz (7.8-6C) | Yes | Per-port coupling gain within 0.26 dB and eigenvalue ratios within 0.31 dB of the source medians; without the grip, ports 1, 3 and 5 are 2.9 to 7.2 dB off and outside the source ranges | 5.3 |
| UT grip, configuration B at 15 GHz (7.8-6C) | Partly (4 sources) | Ratios R2 to R4 within 0.02 dB of the medians, but the grip changes them by at most 0.18 dB; per-port coupling gain 0.4 to 2.0 dB above the medians | 5.3 |
| Visibility regions at the BS, case 2 (7.8-6B) | No: no curve without the feature, ratios move by at most 0.09 dB | Inside the source ranges at 7 and 15 GHz | 5.4 |
| Near field (7.8-6A) | No for the NLOS part; the LOS part by formula | Formula check: phases equal to eq. (7.6-50) to 1e-14 rad; effect of the feature on the median ratios at most 0.16 dB (1A), 0.32 (1A optional), 0.80 (1B), 1.89 (2B) and 2.8 ± 1.2 dB (InH at 0 m); R3 and R4 of configuration 1A at 10 m are 5.4 to 5.7 dB above the source medians with and without the feature (open point) | 5.5 |
| Large bandwidth (7.8-4) | No: effect 0.09 dB against a range of 1.24 dB | Formula check of eq. (7.6-8) and the ray statistics passes; largest eigenvalue inside the range | 5.6 |
| Configuration 4B at 7 GHz (7.8-2A) | Absolute comparison only (4 to 5 sources) | Coupling gain within 0.3 dB, SIR within 0.52 dB; delay spread below the four sources in UMi and UMa | 5.7 |
| Spatial consistency, configuration 2, metrics 1 and 2 (7.8-5) | Weak: the 5 sources disagree by 17 dB in SIR | Full layout: coupling gain and SIR inside the range, SIR 10.5 dB below the median; one site: SIR 2.5 dB above the median, coupling gain 0.02 dB below the smallest source | 5.8 |

Agreement with a reference is reported as *consistent*, not as a validation. *Confirmed* means that the reference resolves the effect of the feature and the library shows it: either the effect exceeds the source range (for shifts of the same sources: the range of the shifts excludes zero), or the result without the feature lies outside the source range and the result with it inside.

### 1.3 Open points of the calibration

| Point | Status | Section |
|---|---|---|
| Configuration 3B UMi coupling gain above the sources | Consistent with a set-up difference among the sources: +1.1 and +1.3 dB in two seed sets; Sionna agrees with the library; the UT pattern and a mechanical BS tilt move it by about 0.35 dB in the library and 0.25 to 0.40 dB in Sionna; in configuration 4B (tiltable ports) the offset is gone | 7.6 |
| Delay spread below the source median (UMi, UMa, SMa) | Consistent: the sources form groups; the opposite sign of the correlations with the shadow fading moves the library into the upper group, now also in SMa; removing the LOS ray does not explain the groups | 7.4 |
| InH smaller eigenvalue against 2016 | Consistent with a mix of UT orientations: half β = 0°, half β = 90° gives −19.6 dB against −19.1 dB | 7.5 |
| Coupling gain of configurations 1 and 2 at 70 GHz up to 1.7 dB above what the glass change explains (UMa configuration 2: +5.3 dB, configuration 1: +3.7 dB) | Open: depends on the configuration | 7.2 |
| Remaining differences against 2016 with the 2016 parameters (InH delay spread, ZSA, ASA at 30 GHz, large-scale SIR; UMi ZSA) | Open; the limit K ≥ −5 dB is ruled out as a cause (medians change by at most 1.3 %) | 7.3 |
| Near field, configuration 1A at 10 m: R3 and R4 5.4 to 5.7 dB above the source medians | Open: also without the feature; configurations 1B and 2B agree | 5.5, 11.2 |
| UT grip at 15 GHz: per-port coupling gain 0.4 to 2.0 dB above the medians | Open (4 sources) | 5.3 |
| Near-field InH distances: workbook labels 10, 30, 50, 100 m against 0, 2, 6, 10 m in the TR | Consistent with a mapping by order (the shape matches) | 5.5 |
| Table 7.8-5 configuration 2: SIR 10.5 dB below the median with the full layout, 2.5 dB above it with one site | Open: the reading of "single cell" decides | 5.8, 11.3 |
| Metric 6 (channel response of nearby UTs) | Consistent: matched with the documented recipe and β = 0° (or equal headings); with the TR setting the correlation stays below 0.03 with and without the recipe | 6 |

### 1.4 Library functions and what is still awkward

All prototypes of the evaluation are replaced by library functions with the same definition; on the same rays the results agree to rounding (section 9). The calibration now uses `calc_delay_spread`, `calc_angular_spread` (definitions "38.901", "25.996", "rms"), `calc_eigenvalues`, the flags "rsrp" and "oxygen" of `attach_terminals`, `i_tx_node` of `get_channels_from_rays`, the one-call function `channel.tr38901`, `set_grip`, the flags "blockage", "selfblock", "sns" and "nearfield" of `init_link_states`, the method "38.901_LB" and `screen_loss`. One independent check stays in `cal_test.py` (the formulas written out in numpy), and the large-scale model has a second implementation without the library (`cal_independent.py`).

Still awkward for a calibrating user (section 9.2): the "rsrp" rule computes the channel of the whole BS array for every link, which makes the attachment with the arrays of Tables 7.8-6A to C slow (follow-up 11.1); in the pipeline, the ray link of a serving pair has to be found by hand before the channels are computed (afterwards the channel index names it); the PRB grid for `freq_response` is given as fractions of a bandwidth; SIR and SINR are a documented recipe, not a function; the version string does not identify the library state.

### 1.5 Performance

On the idle 16-core machine (separate measurement, section 8), one configuration 1 case in UMi with 4 drops of 570 UTs takes 23 s and one configuration 3B case with 2 drops of 285 UTs 18 s; a campaign case of section 2 thus needs about 4 and 6 min (derived). `generate_rays` takes three quarters of configuration 1 and gains little beyond 8 threads (5.4 times with 8, 5.7 with 16, issue #115); the RSRP attachment scales to 32 threads, but with the large arrays of Tables 7.8-6A to C it dominates the run time (follow-up 11.1). Against commit a3bddfd2 of the first study, measured in the same run on the same machine, configuration 3B is 39 % faster because the scripts now compute only the channels of the serving sector (`i_tx_node`), not because the library computes channels faster; in the library itself, the layout step got faster and the ray generation with one thread 9 % slower. The full cases need 2 to 4 GB at their peak, set mostly by the working memory of the threads.

## 2. Method

**Cases.** All cases are defined in `cal_cases.py`; their names are used in the tables (`ls`: large scale, `full1`, `full2`, `full3B`, `full4B`: the antenna configurations, `feat_`: a feature pair, `op_`: an open-point variant; the last part is the frequency in GHz). The layout, the drop, the wrap-around, the LOS and O2I states, the path loss and the fading come from the library (`generate_layout`, `init_link_states`, `generate_rays`, `attach_terminals`, `get_channels_from_rays`, or the one-call function `channel.tr38901`). InH uses three sectors per site at 30°, 150° and 270° and 110° zenith (20° downtilt), from Table 7.8-1; the InH preset of the library has one sector.

| Group | Drops × UTs per drop |
|---|---|
| Large scale | 100 × 570 (InH: 576) |
| Configurations 1 and 2, oxygen | 40 × 570 (InH: 576) |
| Configuration 3B / 4B | 40 × 285 / 20 × 285 |
| InF | 40 × 540 |
| With the 2016 parameters: large scale / full, oxygen | 60 / 20 × 570 |
| Opposite sign and no SF correlations, upright UTs | 20 × 570 |
| Features (section 5) | 6 to 20 drops of 57 to 570 UTs, see section 12 |
| Open points (section 7) | 40 × 285 (3B; delay spread with antenna patterns: 10 × 285), 40 × 576 (InH) |
| Spatial consistency, configuration 1 (three UT settings) | 100 × 600 |

**Seeds and sampling error.** Case k of `cal_cases.py` uses the seeds 1 + 1000 k, 2 + 1000 k, ... for its drops, so every case has its own seeds and the sampling errors of two cases are independent; new cases are appended, so the seeds of the others stay. The LOS state, the O2I state and the shadow fading are spatially correlated fields, so the number of drops limits the accuracy more than the number of UTs. The standard error (SE) of a percentile comes from the scatter of that percentile between the drops. A feature runs as a pair of cases with the same seeds, the feature off and on: both see the same layout, link states and rays, and only the feature differs (the serving sector can change). The difference of the medians then has the SE of the per-drop differences, which is typically about a third of the SE of each median (the ratio of the two ranges from 0.3 to 50 over all pairs and metrics). The variants of the open points use the seeds of their base case in the same way; the InH mix cases of section 7.5 have their own seeds (1 + 1000 (5000 + k)). A second seed set (first seed 1,000,001 + 1000 k) checks a surprising result for sampling error.

**Metrics.** All from library functions (section 9); `cal_lib.py` collects the values of the serving links.

- *Coupling gain (CL, the negative coupling loss), SIR and SINR:* from the coupling gain (large scale) or the RSRP of BS port 0 at the UT (flag "rsrp" of `attach_terminals`, TR 36.873 eq. (8.1-1)), the strongest sector serves. All other sectors interfere with the same power; noise −174 dBm/Hz, noise figure 9 dB. The values are gains in dB (negative), as in the workbooks. *Per-port CL* (Table 7.8-6C): the power of BS port 0 at each UT port, link gain included (assumption: the table does not define it further).
- *Delay spread (DS) and angular spreads* (ASD, ZSD: azimuth and zenith spread of departure; ASA, ZSA: of arrival): of the serving link, from all rays and the LOS path, without antenna patterns (assumption: the TR does not say whether the patterns weight the spreads; section 7.4 shows their effect). Clause 7.8.2 asks for the spread of TR 25.996 (the smallest RMS value over all shifts of the ±180° cut), clause 7.8.4 for eq. (A-1); the tables use these. In the feature cases the spreads come from the channels with the flag "rays", so that the losses of the feature are included.
- *Eigenvalues* (SV1, SV2: the largest and the smallest, SVR: their ratio; Rk: eigenvalue k over the largest; all in dB): of the mean receive covariance over the 12 subcarriers of a PRB, 8 PRBs spread over the band, each PRB one sample, channels without link gain. Configuration 2 uses at the BS 2 × 2 vertically polarized elements at the default spacing of `generate_antenna`. Subcarrier spacing: 15 kHz for configuration 2 at all frequencies (assumption: clause 7.8.2 gives it only for the Rel-19 rerun at 6 GHz), 30 kHz for configurations 3B and 4B and Tables 7.8-6A to C, 120 kHz for Table 7.8-4 (the largest eigenvalue is also computed at 60 kHz). With 60 kHz instead of 15 kHz, the smaller eigenvalue of configuration 2 rises by 1.8 dB in UMi and 3.6 dB in UMa at 30 to 70 GHz (InH: below 0.1 dB, same drops), while the 2016 reference of UMi and UMa changes by less than 0.1 dB between 6 and 70 GHz; this supports 15 kHz at all frequencies.

**References.** `cal_refs.py` reads the workbooks of the documents below and writes `cal_reference.csv` (only the curves that a case compares with) and `cal_reference_sc.csv`. Curves with fewer than 95 of the 101 percentiles, not ascending, or with an impossible sign are dropped. For the feature shifts, `cal_refs.py` also forms, per source that took part in two campaigns (or reported two configurations), the difference of its two curves, and stores the minimum, median and maximum of these differences; such a difference also holds every other change of a source's set-up between the two.

| Campaign | Document | Model | Used for |
|---|---|---|---|
| 2016, large scale / full | R1-165974 / R1-165975 | TR 38.900 v14.0.0 | Large scale, configurations 1 and 2 at 6 to 70 GHz |
| 2017, additional features | R1-1700990 | TR 38.900 v14.x | Oxygen, blockage model A, large bandwidth, spatial consistency configurations 1 and 2 |
| 2019, InF | R1-1909704 (4 sources, 3 for some metrics) | Draft of Rel-16, R1-1907968 | InF |
| 2025, Rel-19 (final) | R1-2506406 | TR 38.901 v19.0.0 | 6 and 7 GHz: configurations 1 to 4B, SMa, near field, visibility regions, UT grip |

The documents are below https://www.3gpp.org/ftp/tsg_ran/WG1_RL1/ (for example `TSGR1_122/Docs/R1-2506406.zip`).

**Tolerance.** A median is *within tolerance* if it differs from the median of the sources by at most 1 dB (power and eigenvalue metrics) or 10 % (spreads). "In the range" means between the smallest and the largest source at the same percentile. The range of four or five sources is often narrower than 10 %, and wide ranges say little. Marks in the tables: † outside the tolerance but in the range, ‡ outside the range at the median. Each cell shows library / reference median (difference). [comparison.md](comparison.md) has every comparison (median, range, SE, number of percentiles 5 to 95 in the range) and every paired difference.

## 3. Comparison with Rel-19 (R1-2506406)

### 3.1 Large scale (clause 7.8.1)

All 18 medians are within the tolerance and in the range.

| Case | CL | SIR | SINR |
|---|---|---|---|
| ls_UMi_6 | -111.90 / -112.00 (+0.1) | 7.29 / 7.22 (+0.1) | 5.48 / 5.25 (+0.2) |
| ls_UMi_7 | -113.21 / -113.10 (-0.1) | 7.45 / 7.09 (+0.4) | 5.29 / 4.90 (+0.4) |
| ls_UMa_6 | -119.82 / -120.30 (+0.5) | 8.69 / 8.51 (+0.2) | 5.86 / 5.57 (+0.3) |
| ls_UMa_7 | -121.68 / -121.80 (+0.1) | 8.53 / 8.20 (+0.3) | 5.42 / 5.14 (+0.3) |
| ls_SMa1299_7 | -103.42 / -103.40 (-0.0) | 6.28 / 6.32 (-0.0) | 6.23 / 6.28 (-0.1) |
| ls_SMa1732_7 | -109.09 / -108.60 (-0.5) | 6.78 / 6.57 (+0.2) | 6.63 / 6.41 (+0.2) |

![Large scale](fig_large_scale.png)

*Solid: the library; dashed with gray band: median and range of the 2016 sources; dotted with orange band: those of the 2025 sources.*

A second implementation of the large-scale model of UMi and UMa (`cal_independent.py`, numpy and the TR formulas only, 40,000 UTs, links drawn independently) gives median coupling gains within 0.24 dB of the library at 6, 7, 30 and 70 GHz and median SIRs within 0.16 dB. The propagation model is independent; the code that selects the serving cell and computes the SIR is shared.

### 3.2 Configurations 1 and 2 at 6 GHz (clause 7.8.2)

All 24 medians of the TR set-up are within the tolerance and in the range. The rows `upright_` are a sensitivity test with β = 0° (section 7.5), not the TR set-up.

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| full1_UMi_6 | -105.27 / -106.10 (+0.8) | 3.36 / 3.72 (-0.4) | 142.8 / 156.1 (-9 %) | 20.6 / 19.6 (+5 %) | 0.85 / 0.86 (-2 %) | 56.1 / 57.5 (-2 %) | 9.47 / 9.86 (-4 %) |
| full1_UMa_6 | -118.52 / -119.10 (+0.6) | 5.59 / 5.70 (-0.1) | 182.7 / 188.8 (-3 %) | 6.68 / 6.35 (+5 %) | 1.74 / 1.78 (-2 %) | 59.6 / 60.8 (-2 %) | 11.3 / 11.6 (-2 %) |

| Case | CL | SIR | SV1 | SV2 | SVR |
|---|---|---|---|---|---|
| full2_UMi_6 | -109.38 / -110.10 (+0.7) | 2.31 / 2.47 (-0.2) | 10.64 / 10.59 (+0.1) | -5.04 / -5.81 (+0.8) | 15.49 / 16.30 (-0.8) |
| full2_UMa_6 | -122.04 / -122.60 (+0.6) | 4.18 / 4.18 (+0.0) | 10.93 / 10.86 (+0.1) | -7.80 / -8.32 (+0.5) | 18.55 / 19.24 (-0.7) |
| upright_full2_UMi_6 | -109.75 / -110.10 (+0.3) | 2.33 / 2.47 (-0.1) | 10.57 / 10.59 (-0.0) | -6.05 / -5.81 (-0.2) | 16.51 / 16.30 (+0.2) |
| upright_full2_UMa_6 | -122.18 / -122.60 (+0.4) | 4.26 / 4.18 (+0.1) | 10.87 / 10.86 (+0.0) | -8.79 / -8.32 (-0.5) | 19.51 / 19.24 (+0.3) |

![Configuration 1](fig_config1.png)

![Configuration 2](fig_config2.png)

*Solid: the library; dash-dotted: the library with the 2016 parameters; dashed with gray band: median and range of the 2016 sources; dotted with orange band: those of the 2025 sources.*

### 3.3 Configuration 3B at 7 GHz

256 BS ports (8 × 16, two polarizations; each port is one element, so it has no electrical tilt), four-port handheld UT (locations 1, 7, 3, 5) tilted by 45°. 39 of the 40 medians are in the range, 35 within the tolerance.

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| full3B_UMi_7 | -111.52 / -112.60 (+1.1) † | 2.30 / 2.71 (-0.4) | 142.4 / 161.9 (-12 %) † | 19.0 / 17.8 (+7 %) | 0.90 / 0.93 (-3 %) | 56.0 / 56.6 (-1 %) | 9.44 / 9.66 (-2 %) |
| full3B_UMa_7 | -123.86 / -124.70 (+0.8) | 4.07 / 4.52 (-0.5) | 170.1 / 204.5 (-17 %) ‡ | 5.68 / 5.62 (+1 %) | 1.88 / 1.93 (-3 %) | 59.0 / 59.9 (-1 %) | 11.4 / 11.5 (-1 %) |
| full3B_SMa1299_7 | -113.92 / -114.20 (+0.3) | 6.09 / 6.15 (-0.1) | 49.7 / 55.9 (-11 %) † | 3.07 / 3.38 (-9 %) | 1.37 / 1.39 (-2 %) | 39.7 / 40.8 (-3 %) | 14.2 / 14.9 (-4 %) |
| full3B_SMa1732_7 | -120.42 / -120.60 (+0.2) | 6.66 / 6.86 (-0.2) | 51.5 / 55.5 (-7 %) | 3.10 / 3.23 (-4 %) | 1.36 / 1.36 (-0 %) | 40.9 / 41.0 (-0 %) | 14.3 / 14.6 (-2 %) |

| Case | SV1 | SV2 | SVR |
|---|---|---|---|
| full3B_UMi_7 | 30.18 / 30.21 (-0.0) | 17.35 / 17.44 (-0.1) | 12.57 / 12.01 (+0.6) |
| full3B_UMa_7 | 30.79 / 30.70 (+0.1) | 16.85 / 16.54 (+0.3) | 13.73 / 14.05 (-0.3) |
| full3B_SMa1299_7 | 32.20 / 32.17 (+0.0) | 14.76 / 15.00 (-0.2) | 17.21 / 16.36 (+0.9) |
| full3B_SMa1732_7 | 32.17 / 32.09 (+0.1) | 14.76 / 16.08 (-1.3) † | 17.16 / 16.53 (+0.6) |

![Configuration 3B](fig_config3.png)

*Solid: the library; dotted with orange band: median and range of the 2025 sources.*

Outside the tolerance: the UMi coupling gain (+1.1 dB; section 7.6), the delay spread of UMi, UMa and SMa 1299 m (section 7.4; UMa is 0.7 ns below the smallest source) and the smaller eigenvalue of SMa 1732 m (−1.3 dB, range of the sources 17 dB wide at the median).

### 3.4 Independent implementation (Sionna, separate measurement)

Sionna 2.2.1 implements the tables of TR 38.901 V19.2 (the parameters of the cases below are those of the library) and has its own drop, multicell layout and channel generation. It ran in its own environment with 60 to 100 drops of 570 UTs and the same evaluation (RSRP of BS port 0, serving sector, spreads of the serving link). Its multicell layout turns the site lattice by 30° against the sector bearings; the configuration 1 values below use the TR arrangement (sector bearings 30°, 150°, 270° toward the neighbor sites, as in the figure of Table 7.8-1 and in the library), which raises the UMa SIR by 0.66 dB against Sionna's own layout. Medians (SE):

| Case | Metric | Sionna | quadriga-lib | Sources |
|---|---|---|---|---|
| Configuration 1 UMi, 6 GHz | CL / SIR / DS | -105.29 (0.15) / 3.52 (0.04) / 146.7 (1.0) | -105.27 / 3.36 / 142.8 | -106.1 / 3.72 / 156.1 |
| Configuration 1 UMa, 6 GHz | CL / SIR / DS | -118.28 (0.11) / 5.54 (0.06) / 184.1 (1.2) | -118.52 / 5.59 / 182.7 | -119.1 / 5.70 / 188.8 |
| Configuration 3B UMi, 7 GHz | CL / SIR / DS | -111.19 (0.09) / 2.37 (0.03) / 143.1 (0.7) | -111.52 / 2.30 / 142.4 | -112.6 / 2.71 / 161.9 |
| Configuration 3B UMa, 7 GHz | CL / SIR / DS | -124.17 (0.10) / 3.99 (0.04) / 174.2 (0.7) | -123.86 / 4.07 / 170.1 | -124.7 / 4.52 / 204.5 |
| Configuration 1 at 7 GHz (no reference) | DS UMi / UMa | 146.2 (0.9) / 178.0 (0.9) | – | – |

The two implementations agree within 0.35 dB in coupling gain and SIR and within 3 % in delay spread; both are below the source medians in delay spread and above them in the 3B UMi coupling gain. The 3B rows and the 7 GHz delay spreads come from runs with Sionna's own layout (not rerun with the TR arrangement; in configuration 1 UMi the arrangement changes the coupling gain by 0.08 dB and the delay spread by 0.8 %). A run of the Sionna set-up against its own published calibration curves (TR 38.901 V16.1, configuration 1) reproduced them. All Sionna values are separate measurements.

## 4. Comparison with the earlier campaigns

### 4.1 2016 (R1-165974, R1-165975)

Rows `r14_` use the parameters of TR 38.900 v14.0.0 (section 7.3) with the glass loss of v19.5.0 (section 7.2); `upright_r14_` also an upright UT (β = 0°). The cases at 60 and 70 GHz of configurations 1 and 2 are in [comparison.md](comparison.md).

| Case | CL | SIR |
|---|---|---|
| ls_UMi_6 | -111.90 / -111.50 (-0.4) | 7.29 / 7.41 (-0.1) |
| r14_ls_UMi_6 | -111.39 / -111.50 (+0.1) | 7.29 / 7.41 (-0.1) |
| ls_UMi_30 | -130.46 / -131.60 (+1.1) ‡ | 7.36 / 7.54 (-0.2) |
| r14_ls_UMi_30 | -130.35 / -131.60 (+1.2) ‡ | 7.43 / 7.54 (-0.1) |
| ls_UMi_70 | -144.67 / -148.30 (+3.6) ‡ | 7.46 / 7.62 (-0.2) |
| r14_ls_UMi_70 | -144.86 / -148.30 (+3.4) ‡ | 7.51 / 7.62 (-0.1) |
| ls_UMa_6 | -119.82 / -120.10 (+0.3) | 8.69 / 8.59 (+0.1) |
| r14_ls_UMa_6 | -119.74 / -120.10 (+0.4) | 8.64 / 8.59 (+0.0) |
| ls_UMa_30 | -138.07 / -140.00 (+1.9) † | 8.66 / 8.56 (+0.1) |
| r14_ls_UMa_30 | -138.27 / -140.00 (+1.7) † | 8.46 / 8.56 (-0.1) |
| ls_UMa_70 | -152.28 / -156.10 (+3.8) ‡ | 8.67 / 8.55 (+0.1) |
| r14_ls_UMa_70 | -152.11 / -156.10 (+4.0) ‡ | 8.62 / 8.55 (+0.1) |
| ls_InH_6 | -58.49 / -59.32 (+0.8) | 3.58 / 3.05 (+0.5) ‡ |
| r14_ls_InH_6 | -58.49 / -59.32 (+0.8) | 3.72 / 3.05 (+0.7) ‡ |
| ls_InH_30 | -72.58 / -73.32 (+0.7) ‡ | 3.55 / 3.17 (+0.4) |
| r14_ls_InH_30 | -72.62 / -73.32 (+0.7) ‡ | 3.50 / 3.17 (+0.3) |
| ls_InH_70 | -80.12 / -80.69 (+0.6) | 3.43 / 3.08 (+0.3) |
| r14_ls_InH_70 | -80.13 / -80.69 (+0.6) | 3.47 / 3.08 (+0.4) |

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| full1_UMi_6 | -105.27 / -105.70 (+0.4) | 3.36 / 3.60 (-0.2) | 142.8 / 195.7 (-27 %) † | 20.6 / 19.6 (+5 %) | 0.85 / 0.86 (-1 %) | 56.1 / 61.5 (-9 %) | 9.47 / 10.8 (-12 %) † |
| r14_full1_UMi_6 | -105.47 / -105.70 (+0.2) | 3.68 / 3.60 (+0.1) | 148.3 / 195.7 (-24 %) † | 19.1 / 19.6 (-3 %) | 0.86 / 0.86 (+0 %) | 64.6 / 61.5 (+5 %) ‡ | 11.9 / 10.8 (+11 %) † |
| full1_UMi_30 | -124.08 / -125.60 (+1.5) † | 3.62 / 3.73 (-0.1) | 146.3 / 191.1 (-23 %) † | 20.3 / 18.8 (+8 %) | 0.85 / 0.84 (+1 %) | 55.8 / 60.9 (-8 %) ‡ | 9.38 / 10.7 (-13 %) † |
| r14_full1_UMi_30 | -123.86 / -125.60 (+1.7) † | 3.76 / 3.73 (+0.0) | 145.4 / 191.1 (-24 %) † | 18.7 / 18.8 (-1 %) | 0.86 / 0.84 (+2 %) | 63.6 / 60.9 (+4 %) | 11.7 / 10.7 (+9 %) |
| full1_UMa_6 | -118.52 / -117.80 (-0.7) | 5.59 / 4.44 (+1.2) ‡ | 182.7 / 237.9 (-23 %) † | 6.68 / 20.1 (-67 %) ‡ | 1.74 / 1.84 (-5 %) | 59.6 / 62.9 (-5 %) | 11.3 / 12.8 (-12 %) † |
| r14_full1_UMa_6 | -117.20 / -117.80 (+0.6) | 4.43 / 4.44 (-0.0) | 183.2 / 237.9 (-23 %) † | 19.3 / 20.1 (-4 %) | 1.76 / 1.84 (-4 %) | 66.3 / 62.9 (+5 %) | 13.7 / 12.8 (+7 %) |
| full1_UMa_30 | -136.22 / -137.30 (+1.1) † | 5.17 / 4.30 (+0.9) | 176.2 / 225.1 (-22 %) † | 6.61 / 20.1 (-67 %) ‡ | 1.76 / 1.86 (-5 %) | 56.9 / 61.6 (-8 %) | 10.8 / 12.1 (-11 %) † |
| r14_full1_UMa_30 | -134.92 / -137.30 (+2.4) ‡ | 4.19 / 4.30 (-0.1) | 175.8 / 225.1 (-22 %) † | 19.2 / 20.1 (-4 %) | 1.77 / 1.86 (-5 %) | 63.1 / 61.6 (+2 %) | 12.9 / 12.1 (+6 %) |
| full1_InH_6 | -58.03 / -58.36 (+0.3) | 1.87 / 1.40 (+0.5) | 18.6 / 15.7 (+19 %) † | 30.3 / 35.6 (-15 %) ‡ | 9.01 / 11.0 (-18 %) ‡ | 30.3 / 46.7 (-35 %) ‡ | 14.4 / 12.1 (+19 %) ‡ |
| r14_full1_InH_6 | -58.28 / -58.36 (+0.1) | 1.46 / 1.40 (+0.1) | 13.0 / 15.7 (-17 %) † | 33.1 / 35.6 (-7 %) | 11.3 / 11.0 (+2 %) | 43.5 / 46.7 (-7 %) | 10.6 / 12.1 (-13 %) ‡ |
| full1_InH_30 | -71.78 / -71.75 (-0.0) | 1.14 / 0.85 (+0.3) | 18.2 / 15.5 (+17 %) † | 30.4 / 36.0 (-16 %) ‡ | 1.30 / 1.39 (-6 %) | 22.6 / 36.4 (-38 %) ‡ | 11.4 / 8.09 (+41 %) ‡ |
| r14_full1_InH_30 | -71.47 / -71.75 (+0.3) | 0.87 / 0.85 (+0.0) | 13.3 / 15.5 (-15 %) † | 33.6 / 36.0 (-7 %) | 1.43 / 1.39 (+3 %) | 31.8 / 36.4 (-12 %) † | 7.13 / 8.09 (-12 %) ‡ |

| Case | CL | SIR | SV1 | SV2 | SVR |
|---|---|---|---|---|---|
| full2_UMi_6 | -109.38 / -109.70 (+0.3) | 2.31 / 2.54 (-0.2) | 10.64 / 10.63 (+0.0) | -5.04 / -6.42 (+1.4) † | 15.49 / 16.91 (-1.4) † |
| r14_full2_UMi_6 | -109.58 / -109.70 (+0.1) | 2.47 / 2.54 (-0.1) | 10.73 / 10.63 (+0.1) | -4.98 / -6.42 (+1.4) † | 15.56 / 16.91 (-1.4) † |
| upright_r14_full2_UMi_6 | -109.25 / -109.70 (+0.4) | 2.62 / 2.54 (+0.1) | 10.70 / 10.63 (+0.1) | -6.37 / -6.42 (+0.1) | 17.00 / 16.91 (+0.1) |
| full2_UMi_30 | -128.37 / -129.20 (+0.8) ‡ | 2.46 / 2.69 (-0.2) | 10.68 / 10.63 (+0.1) | -5.07 / -6.35 (+1.3) † | 15.58 / 16.89 (-1.3) † |
| r14_full2_UMi_30 | -127.69 / -129.20 (+1.5) ‡ | 2.68 / 2.69 (-0.0) | 10.72 / 10.63 (+0.1) | -5.11 / -6.35 (+1.2) † | 15.67 / 16.89 (-1.2) † |
| full2_UMa_6 | -122.04 / -122.70 (+0.7) | 4.18 / 2.97 (+1.2) ‡ | 10.93 / 10.54 (+0.4) | -7.80 / -5.43 (-2.4) ‡ | 18.55 / 15.77 (+2.8) ‡ |
| r14_full2_UMa_6 | -122.19 / -122.70 (+0.5) | 3.00 / 2.97 (+0.0) | 10.59 / 10.54 (+0.1) | -4.04 / -5.43 (+1.4) † | 14.53 / 15.77 (-1.2) † |
| upright_r14_full2_UMa_6 | -122.51 / -122.70 (+0.2) | 2.98 / 2.97 (+0.0) | 10.53 / 10.54 (-0.0) | -5.27 / -5.43 (+0.2) | 15.73 / 15.77 (-0.0) |
| full2_UMa_30 | -140.55 / -142.10 (+1.6) † | 4.13 / 3.01 (+1.1) ‡ | 10.84 / 10.50 (+0.3) | -7.82 / -5.49 (-2.3) ‡ | 18.43 / 15.80 (+2.6) ‡ |
| r14_full2_UMa_30 | -140.37 / -142.10 (+1.7) † | 2.98 / 3.01 (-0.0) | 10.59 / 10.50 (+0.1) | -4.23 / -5.49 (+1.3) † | 14.70 / 15.80 (-1.1) † |
| full2_InH_6 | -62.55 / -62.97 (+0.4) | -0.89 / -1.15 (+0.3) | 11.22 / 10.36 (+0.9) ‡ | -20.83 / -19.11 (-1.7) † | 31.47 / 29.54 (+1.9) † |
| r14_full2_InH_6 | -62.85 / -62.97 (+0.1) | -1.13 / -1.15 (+0.0) | 10.60 / 10.36 (+0.2) | -15.86 / -19.11 (+3.3) † | 25.94 / 29.54 (-3.6) † |
| upright_r14_full2_InH_6 | -62.62 / -62.97 (+0.3) | -1.02 / -1.15 (+0.1) | 10.70 / 10.36 (+0.3) | -23.12 / -19.11 (-4.0) † | 33.60 / 29.54 (+4.1) † |
| full2_InH_30 | -76.31 / -76.85 (+0.5) | -1.04 / -1.49 (+0.4) ‡ | 11.22 / 10.38 (+0.8) | -20.95 / -20.62 (-0.3) | 31.59 / 30.76 (+0.8) |
| r14_full2_InH_30 | -76.46 / -76.85 (+0.4) | -1.36 / -1.49 (+0.1) | 10.70 / 10.38 (+0.3) | -17.40 / -20.62 (+3.2) † | 27.62 / 30.76 (-3.1) † |

![Coupling gain at high frequencies](fig_high_frequency.png)

*Coupling gain and SIR of the large-scale cases of UMi and UMa at 30 and 70 GHz. Solid: the library; dashed with gray band: median and range of the 2016 sources.*

With the present parameters, the SIR agrees within 0.3 dB in UMi; in UMa configurations 1 and 2 it is 0.7 to 1.2 dB high (6 to 70 GHz), and the 2016 parameters remove this (within 0.1 dB). The coupling gain at 30 and 70 GHz stays high also with the 2016 parameters: it comes from the glass loss (section 7.2). At 60 and 70 GHz, configurations 1 and 2 of UMi and UMa are 2.8 to 5.3 dB high in coupling gain, and configuration 1 is 21 to 26 % low in delay spread; at 70 GHz this is up to 1.7 dB more than the glass change explains (section 7.2).

### 4.2 InF 2019 (R1-1909704)

Rows `_2019` use the parameters and hall ceiling heights of the 2019 campaign (section 7.1). The Tx power (30 dBm) is from R1-1907968; the TR gives none. The InF SIR and the InF-DH coupling gain at 28 GHz have fewer than four sources.

| Case | CL | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|
| inf_SL_3.5 | -60.70 / -60.50 (-0.2) | 55.6 / 174.0 (-68 %) ‡ | 29.8 / 29.2 (+2 %) | 15.1 / 15.9 (-5 %) ‡ | 29.4 / 32.6 (-10 %) | 15.9 / 17.9 (-11 %) ‡ |
| inf_SL_3.5_2019 | -60.82 / -60.50 (-0.3) ‡ | 172.5 / 174.0 (-1 %) | 29.5 / 29.2 (+1 %) | 15.0 / 15.9 (-6 %) ‡ | 30.1 / 32.6 (-7 %) | 16.0 / 17.9 (-10 %) ‡ |
| inf_SL_28 | -78.01 / -77.74 (-0.3) | 56.5 / 173.5 (-67 %) ‡ | 28.7 / 29.1 (-2 %) | 15.1 / 15.7 (-4 %) ‡ | 22.8 / 25.3 (-10 %) † | 13.4 / 14.9 (-10 %) ‡ |
| inf_SL_28_2019 | -78.01 / -77.74 (-0.3) | 170.4 / 173.5 (-2 %) | 29.2 / 29.1 (+0 %) | 14.9 / 15.7 (-5 %) ‡ | 22.4 / 25.3 (-12 %) † | 13.5 / 14.9 (-9 %) ‡ |
| inf_DL_3.5 | -74.51 / -73.10 (-1.4) ‡ | 58.0 / 170.6 (-66 %) ‡ | 38.3 / 38.9 (-1 %) | 16.4 / 17.0 (-4 %) ‡ | 55.2 / 55.9 (-1 %) | 23.5 / 25.5 (-8 %) ‡ |
| inf_DL_3.5_2019 | -73.59 / -73.10 (-0.5) ‡ | 169.7 / 170.6 (-1 %) | 37.7 / 38.9 (-3 %) | 16.3 / 17.0 (-4 %) ‡ | 53.4 / 55.9 (-4 %) ‡ | 23.8 / 25.5 (-7 %) |
| inf_DL_28 | -92.57 / -91.34 (-1.2) ‡ | 58.7 / 171.3 (-66 %) ‡ | 37.4 / 39.3 (-5 %) | 16.6 / 17.1 (-3 %) ‡ | 54.4 / 55.6 (-2 %) ‡ | 20.1 / 20.5 (-2 %) |
| inf_DL_28_2019 | -91.59 / -91.34 (-0.3) ‡ | 168.2 / 171.3 (-2 %) ‡ | 37.6 / 39.3 (-4 %) | 16.9 / 17.1 (-1 %) | 54.1 / 55.6 (-3 %) ‡ | 20.0 / 20.5 (-2 %) |
| inf_SH_3.5 | -69.15 / -68.96 (-0.2) | 61.9 / 222.2 (-72 %) ‡ | 28.7 / 28.0 (+3 %) | 15.1 / 16.3 (-7 %) ‡ | 28.1 / 29.4 (-5 %) | 15.6 / 17.1 (-8 %) ‡ |
| inf_SH_3.5_2019 | -69.31 / -68.96 (-0.4) | 220.4 / 222.2 (-1 %) | 28.4 / 28.0 (+1 %) | 15.2 / 16.3 (-7 %) ‡ | 28.1 / 29.4 (-4 %) | 15.5 / 17.1 (-9 %) ‡ |
| inf_SH_28 | -86.46 / -86.23 (-0.2) | 62.5 / 222.1 (-72 %) ‡ | 28.3 / 28.3 (-0 %) | 15.1 / 16.6 (-9 %) ‡ | 21.6 / 22.9 (-5 %) | 12.9 / 15.2 (-15 %) ‡ |
| inf_SH_28_2019 | -86.55 / -86.23 (-0.3) | 219.3 / 222.1 (-1 %) | 28.4 / 28.3 (+1 %) | 15.3 / 16.6 (-8 %) ‡ | 21.2 / 22.9 (-7 %) | 13.2 / 15.2 (-13 %) ‡ |
| inf_DH_3.5 | -65.28 / -64.42 (-0.9) ‡ | 52.9 / 140.8 (-62 %) ‡ | 36.8 / 38.4 (-4 %) | 16.0 / 17.3 (-7 %) ‡ | 50.2 / 52.0 (-3 %) | 21.7 / 22.8 (-5 %) |
| inf_DH_3.5_2019 | -64.47 / -64.42 (-0.0) | 140.2 / 140.8 (-0 %) | 37.8 / 38.4 (-2 %) | 16.0 / 17.3 (-7 %) ‡ | 50.7 / 52.0 (-2 %) | 21.8 / 22.8 (-4 %) |
| inf_DH_28 | – | 53.7 / 140.6 (-62 %) ‡ | 36.9 / 38.5 (-4 %) | 16.3 / 17.3 (-6 %) | 49.6 / 50.9 (-3 %) | 18.2 / 18.9 (-4 %) |
| inf_DH_28_2019 | – | 142.6 / 140.6 (+1 %) | 37.3 / 38.5 (-3 %) | 16.1 / 17.3 (-7 %) ‡ | 50.7 / 50.9 (-0 %) | 17.9 / 18.9 (-5 %) |

![InF](fig_inf.png)

*Solid: the library; dash-dotted: the library with the 2019 parameters; dashed with gray band: median and range of the 2019 sources.*

The range of four sources is often narrower than 10 %, so many medians within tolerance are outside the range (‡).

### 4.3 Oxygen absorption, 2017 (R1-1700990)

Pipeline cases (`attach_terminals` and channels with the flag "oxygen", 40 × 570 and 20 × 570); the one-call form with the feature pair is in section 5.1.

| Case | CL | SINR | DS |
|---|---|---|---|
| o2_UMi_60 | -138.39 / -141.50 (+3.1) ‡ | -18.42 / -21.53 (+3.1) ‡ | 122.1 / 137.4 (-11 %) † |
| r14_o2_UMi_60 | -138.64 / -141.50 (+2.9) ‡ | -18.66 / -21.53 (+2.9) † | 122.6 / 137.4 (-11 %) † |

The coupling gain is 2.9 to 3.1 dB high with the present and with the 2016 parameters; at 60 GHz the glass change lowers the building loss of the high-loss half of the indoor UTs by 9.0 dB (derived, section 7.2).

## 5. New features

Each feature runs as an off/on pair with the same drops (section 2). Before each run: can its reference confirm the feature at all? Where it cannot, a formula check (`cal_checks.py`) or the on/off difference shows what the library does. Tables: median off and on with their SE, the paired difference with its SE, the sources at p50 as median [minimum .. maximum] (number). The one-call cases (oxygen, blockage A, large bandwidth) use `channel.tr38901` with configuration 1 (or the array of Table 7.8-4), 12° electrical tilt and the dual-polarized UT with β = 90°; the grip and visibility-region cases use the layout pipeline.

![Features](fig_features.png)

*Solid: the library with the feature, dash-dotted: without it (same drops); dashed with gray band: median and range of the 2017 sources; dotted with orange band: those of the 2025 sources.*

### 5.1 Oxygen absorption with the one-call function (Table 7.8-3, UMi 60 GHz, 20 × 570)

**Can the reference confirm it?** Partly. The 2017 curves contain oxygen, but also the glass loss of their time, which differs from v19.5.0 by 9.0 dB at 60 GHz for the high-loss half of the buildings (derived from the O2I formula), so the absolute coupling gain cannot test the feature. The sources that reported both the 2016 configuration 1 and the 2017 oxygen case give a shift; it holds the oxygen loss and any other change of their set-up.

| Metric | Off (SE) | On (SE) | On − off (SE) | Sources at p50 | Shift of the same sources 2016 → 2017 |
|---|---|---|---|---|---|
| CL | -135.79 (0.39) | -138.99 (0.43) | -3.21 (0.09) | -141.50 [-145.40 .. -139.00] (9) | -3.04 [-4.59 .. 0.70] (9) |
| SINR | -15.87 (0.39) | -19.00 (0.42) | -3.13 (0.09) | -21.53 [-25.43 .. -18.58] (9) | – |
| DS [ns] | 148.8 (2.2) | 125.9 (1.6) | -22.9 (0.8) | 137.4 [120.2 .. 223.2] (9) | -41.2 [-105.0 .. -14.6] (9) |

The flag "oxygen" of `attach_terminals` and of the channel functions attenuates every ray over its path length; the delay spread comes from channels made with the flags "rays" and "oxygen". The coupling gain shift agrees with that of the sources, whose range includes zero (consistent); the delay spread shift is inside their range, at its small end (consistent). The absolute coupling gain is 0.01 dB above the largest source, as expected from the glass change. The one call and the pipeline case `o2_UMi_60` (other seeds, 40 drops) agree within about 1 and 2 standard errors: coupling gain −138.99 (0.43) against −138.39 (0.37) dB, delay spread 125.9 (1.6) against 122.1 (1.1) ns.

### 5.2 Blockage (Table 7.8-6)

**Model A (UMi 30 GHz, 20 × 570; flags "blockage" and "selfblock", landscape UTs without grip). Can the reference confirm it?** Partly, as the shift of the same 10 sources between the 2016 configuration 1 and the 2017 model A case: the range of the ASA shifts excludes zero, that of the coupling gain shifts does not; the absolute coupling gain has the glass offset (3.3 dB less loss at 30 GHz for the high-loss buildings, derived).

| Metric | Off (SE) | On (SE) | On − off (SE) | Sources at p50 | Shift of the same sources 2016 → 2017 |
|---|---|---|---|---|---|
| CL | -123.91 (0.53) | -126.64 (0.52) | -2.73 (0.09) | -128.20 [-130.40 .. -126.70] (10) | -2.47 [-7.54 .. 0.87] (10) |
| SINR | -5.01 (0.33) | -7.22 (0.41) | -2.20 (0.11) | -8.14 [-10.39 .. -3.46] (10) | – |
| ASA [°] | 55.9 (0.4) | 47.4 (0.3) | -8.55 (0.20) | 52.0 [47.9 .. 55.0] (10) | -6.89 [-11.5 .. -4.04] (10) |

Both shifts agree with those of the sources: confirmed for the ASA, consistent for the coupling gain. With the feature, the coupling gain is 0.06 dB above the largest source (glass change) and the ASA 0.5° below the smallest. The library applies the loss per ray, the TR applies model A per cluster; this choice is not resolved by the reference.

**Model B. Can the reference confirm it?** No: the 2017 model B sheet has one source. Formula check (`python cal_checks.py blockB`): `screen_loss` with the 15 path angles of CDL-E (turned so that the LOS path points along the direct path) against eqs. (7.6-29) and (7.6-30) written out in numpy, UT moving 20 m behind a 2 m × 10 m screen: largest difference 9.9e-11 dB per path, 2.3e-11 dB in the RSRP. In this TR set-up the screen hardly blocks the direct path: the LOS loss stays below 0.96 dB and the RSRP dips by 0.88 dB.

### 5.3 UT grip (Table 7.8-6C, UMi; `set_grip` against no grip with β = 45°)

**Configuration A, 7 GHz (12 × 285, 4 ports at locations 1, 7, 3, 5). Can the reference confirm it?** Yes: without the grip, the coupling gain of ports 1, 3 and 5 lies outside the range of the 9 sources (the grip changes it by up to 7 dB).

| Metric | Off (SE) | On (SE) | On − off (SE) | Sources at p50 |
|---|---|---|---|---|
| CL port 1 | -114.00 (0.71) | -117.16 (0.79) | -3.16 (0.29) | -116.90 [-119.70 .. -115.10] (9) |
| CL port 7 | -113.66 (0.80) | -114.51 (0.78) | -0.85 (0.13) | -114.60 [-117.80 .. -112.50] (9) |
| CL port 3 | -113.66 (0.74) | -118.75 (0.71) | -5.09 (0.16) | -118.80 [-126.40 .. -116.40] (9) |
| CL port 5 | -113.83 (0.78) | -120.94 (0.78) | -7.11 (0.28) | -121.00 [-126.40 .. -118.70] (9) |
| R2 | -3.67 (0.03) | -4.46 (0.05) | -0.79 (0.04) | -4.66 [-7.05 .. -3.50] (10) |
| R3 | -7.79 (0.04) | -10.27 (0.09) | -2.48 (0.07) | -10.22 [-13.75 .. -7.17] (10) |
| R4 | -12.58 (0.10) | -16.57 (0.08) | -3.99 (0.09) | -16.26 [-24.26 .. -10.73] (10) |

Confirmed: with the grip all seven medians are within 0.31 dB of the source medians and inside the ranges; without it ports 1, 3 and 5 are 2.9 to 7.2 dB off and outside the ranges, the ratios 1.0 to 3.7 dB off (inside the wide ranges).

**Configuration B, 15 GHz (10 × 285, 8 ports). Can the reference confirm it?** Partly, with 4 sources (ratios R5 to R8 have 3 and are not published). The grip changes the ratios by at most 0.18 dB, less than their ranges; the per-port coupling gains (1.1 to 3.4 dB effect) can show it.

| Metric | Off (SE) | On (SE) | On − off (SE) | Sources at p50 |
|---|---|---|---|---|
| CL port 1 | -120.62 (0.71) | -122.57 (0.66) | -1.95 (0.14) | -124.00 [-125.00 .. -121.40] (4) |
| CL port 2 | -120.40 (0.71) | -123.02 (0.62) | -2.62 (0.18) | -124.10 [-125.50 .. -119.70] (4) |
| CL port 3 | -120.91 (0.67) | -124.27 (0.67) | -3.36 (0.10) | -125.40 [-126.00 .. -121.90] (4) |
| CL port 4 | -121.38 (0.67) | -124.17 (0.75) | -2.78 (0.13) | -124.60 [-127.90 .. -123.70] (4) |
| CL port 5 | -121.20 (0.59) | -123.92 (0.71) | -2.72 (0.21) | -124.50 [-125.30 .. -124.10] (4) |
| CL port 6 | -120.50 (0.83) | -122.71 (0.74) | -2.21 (0.18) | -123.20 [-124.70 .. -121.90] (4) |
| CL port 7 | -120.44 (0.74) | -121.53 (0.63) | -1.09 (0.15) | -123.50 [-124.40 .. -122.50] (4) |
| CL port 8 | -120.58 (0.75) | -121.99 (0.71) | -1.42 (0.17) | -123.40 [-126.70 .. -122.80] (4) |
| R2 | -2.70 (0.03) | -2.69 (0.04) | +0.01 (0.03) | -2.67 [-2.82 .. -2.58] (4) |
| R3 | -5.07 (0.04) | -5.19 (0.03) | -0.12 (0.03) | -5.18 [-5.74 .. -5.04] (4) |
| R4 | -7.41 (0.07) | -7.59 (0.05) | -0.18 (0.03) | -7.58 [-7.97 .. -7.35] (4) |

Consistent for the ratios (within 0.02 dB of the medians). The per-port coupling gains are 0.4 to 2.0 dB above the source medians, ports 7 and 8 0.8 to 1.0 dB above the largest source and port 5 0.2 dB; at 7 GHz the same quantity agrees within 0.26 dB. Open point (4 sources, not investigated); the SE of each median is 0.6 to 0.8 dB.

### 5.4 Visibility regions at the BS, case 2 (Table 7.8-6B, UMi; flag "sns")

**Can the reference confirm it?** No. The table has no curve without the feature, and the feature changes the ratios by at most 0.09 dB. Set-up: BS 24 × 32 × 2 at 7 GHz (8 × 32 ports) and 64 × 16 × 2 at 15 GHz (8 × 16 ports), 12° electrical tilt; UT with isotropic elements at the handheld locations 1, 7, 3, 5, β = 45°; 10 × 114 and 6 × 114.

| Case | Metric | Off (SE) | On (SE) | On − off (SE) | Sources at p50 |
|---|---|---|---|---|---|
| 7 GHz | CL | -108.89 (0.74) | -110.82 (0.70) | -1.93 (0.33) | -111.90 [-113.20 .. -110.60] (9) |
| 7 GHz | R2 / R3 / R4 | -2.15 / -4.24 / -6.45 | -2.11 / -4.19 / -6.42 | +0.04 / +0.05 / +0.04 | -2.41 / -5.03 / -7.65 (9) |
| 15 GHz | CL | -122.53 (1.02) | -124.35 (1.18) | -1.81 (0.29) | -123.60 [-124.40 .. -121.70] (7) |
| 15 GHz | R2 / R3 / R4 | -2.21 / -4.20 / -6.47 | -2.21 / -4.29 / -6.52 | -0.00 / -0.09 / -0.05 | -2.35 / -4.53 / -6.86 (7) |

With the feature, all values are inside the source ranges, the 7 GHz ratios at their upper ends (R2 to R4 ranges: [−2.79 .. −2.06], [−5.56 .. −4.17], [−8.86 .. −6.38]). Consistent, not confirmable.

### 5.5 Near field (Table 7.8-6A; flag "nearfield")

**Can the reference confirm it?** No for the NLOS part (the BS-side term changes the median ratios by less than the source ranges); the LOS part is checked by formula. Set-up: UTs at the horizontal distance Z from their site (UMi: azimuth uniform within ±60° of the sector boresight, served by that sector; InH: any azimuth under the ceiling BS), forced LOS, only the serving links; UMi configuration 1A/1B BS 24 × 32 × 2 (8 × 32 ports), 1A optional 64 × 16 × 2 (16 × 16), 2B 64 × 16 × 2 at 15 GHz (8 × 16); InH 8 × 24 × 2 (8 × 8). UT configuration A: 2 × 1 × 2 isotropic, 0°/90°, β = 90°; configuration B: isotropic elements at locations 1, 7, 3, 5, β = 45°. The library applies the LOS and the NLOS terms together, so the comparison uses the "LoS and NLOS" sheets of the workbook. The InH sheets are labeled 10, 30, 50 and 100 m; they are mapped to the TR distances 0, 2, 6 and 10 m by order (assumption; the shape supports it: R3 of the library −17.6 / −9.4 / −8.5 / −7.9 dB against the source medians −21.8 / −11.2 / −8.5 / −8.4 dB).

**Formula check** (`python cal_checks.py nf`, UMi 7 GHz, 1536-element panel with one port per element, UT at Z = 10 and 30 m): the phase of every +45° element relative to the first equals eq. (7.6-50) to 1.1e-14 rad with the flag and the planar eq. (7.5-29) to 4e-13 rad without it; across the array the two differ by up to 1.19 rad (10 m) and 0.54 rad (30 m). The amplitudes vary by 0.94 to 1.03 across the array at 10 m, because the element pattern is read at the angles of each element pair (the optional eq. (7.6-51) form); the 3GPP element pattern at these angles reproduces them to 0.15 %.

![Near field](fig_near_field.png)

*Median R3 and R4 over the distance: sources (bar: range, line: median) and the library with and without the feature.*

| Configuration, Z | R3 on (on − off) | R3 sources | R4 on (on − off) | R4 sources |
|---|---|---|---|---|
| 1A, 10 m | -7.68 (-0.16) | -13.06 [-15.13 .. -6.52] (12) | -9.46 (-0.14) | -14.98 [-17.20 .. -8.24] (12) |
| 1A, 30 m | -17.60 (+0.09) | -17.50 [-24.45 .. -12.53] (12) | -19.68 (+0.02) | -19.72 [-27.18 .. -14.41] (12) |
| 1A, 100 m | -16.24 (-0.00) | -17.40 [-23.16 .. -10.89] (11) | -18.74 (-0.03) | -19.73 [-26.23 .. -13.30] (11) |
| 1A optional, 10 m | -8.75 (-0.18) | -14.39 [-15.33 .. -9.69] (4) | -10.45 (-0.32) | -16.38 [-17.01 .. -11.83] (4) |
| 1A optional, 30 m | -18.05 (-0.12) | -20.92 [-25.73 .. -18.39] (4) | -20.27 (+0.17) | -22.81 [-28.46 .. -20.76] (4) |
| 1B, 10 m | -6.62 (+0.07) | -7.63 [-12.10 .. -4.96] (10) | -9.25 (-0.03) | -10.71 [-13.74 .. -7.63] (10) |
| 1B, 30 m | -16.73 (+0.76) | -16.97 [-19.61 .. -6.46] (10) | -19.39 (+0.80) | -20.12 [-23.03 .. -12.64] (10) |
| 2B, 10 m | -9.06 (+0.91) | -8.12 [-11.83 .. -6.04] (9) | -11.66 (+0.62) | -10.47 [-14.73 .. -8.79] (9) |
| 2B, 30 m | -15.98 (+1.89) | -16.12 [-19.62 .. -10.28] (9) | -19.63 (+1.40) | -19.79 [-23.33 .. -11.64] (9) |
| InH A, 0 m | -17.62 (+1.58) | -21.80 [-24.46 .. -9.69] (10) | -19.32 (+2.83) | -24.79 [-27.09 .. -11.23] (10) |
| InH A, 2 m | -9.43 (+0.13) | -11.16 [-12.40 .. -8.76] (10) | -11.92 (+0.12) | -13.67 [-15.00 .. -10.66] (10) |

All distances and R2 are in [comparison.md](comparison.md). The effect of the feature on the median ratios is at most 0.16 dB in 1A, 0.32 dB in 1A optional, 0.80 dB in 1B, 1.89 dB in 2B and 2.83 ± 1.22 dB in InH at 0 m (paired SE). With the feature, all medians are inside the source ranges except 1A optional at 10 m (R3, R4 0.9 and 1.4 dB above the largest source, R2 0.1 dB) and at 30 m (0.3 and 0.5 dB). Not confirmable; consistent except configuration 1A at 10 m, where R3 and R4 are 5.4 to 5.7 dB above the source medians with and without the feature (open point, follow-up 11.2).

### 5.6 Large bandwidth (Table 7.8-4, UMi 30 GHz, 2 GHz, 10 × 342)

**Can the reference confirm it?** No: the feature changes the largest eigenvalue by +0.09 ± 0.08 dB, the sources span 1.24 dB. Set-up: method "38.901_LB", anchor [NaN, 2e9, 40] and NumSubPaths 40, so that every cluster has N_MPC = 40 rays; BS 8 × 8 × 4 panels (D_h = 15.5 λ), 120 kHz subcarriers. The off case uses the method "38.901" with 20 rays per cluster, so the pair differs in two things: the ray model of clause 7.6.2.2 and the number of rays.

| Metric | Off (SE) | On (SE) | On − off (SE) | Sources at p50 |
|---|---|---|---|---|
| CL | -129.62 (0.82) | -129.97 (0.91) | -0.34 (0.13) | -132.70 [-135.00 .. -131.00] (9) |
| SINR | -22.64 (0.82) | -22.98 (0.91) | -0.34 (0.12) | -25.75 [-28.09 .. -23.55] (9) |
| SV1 | 13.01 (0.20) | 13.10 (0.18) | +0.09 (0.08) | 12.93 [12.10 .. 13.34] (9) |
| SV1 at 60 kHz | 13.05 (0.20) | 13.13 (0.17) | +0.08 (0.09) | 12.93 [12.10 .. 13.34] (9) |

**Formula check** (`python cal_checks.py lb`): rays per cluster equal eq. (7.6-8) by hand in LOS and NLOS for M_min = 40, M_min = 20 and M_max = 1000 (NLOS: 264); over 20 seeds the intra-cluster delays stay below 2 c_DS (largest 0.998 of it), the cluster delays equal those of "38.901", the angle offsets stay within ±2 cluster spreads, and the ray powers equal eq. (7.6-6) to 1e-13. The coupling gain and SINR are 1.0 and 0.6 dB above the range (glass change, 3.3 dB at 30 GHz for the high-loss buildings, derived).

### 5.7 Configuration 4B at 7 GHz (Table 7.8-2A, 20 × 285)

**Can the reference confirm it?** Absolute comparison only, with 4 (UMi, UMa) or 5 (SMa 1299 m) sources. Table 7.8-2A defines configuration 4 for UMa only; the UMi and SMa cases follow sheets of the workbook and go beyond the TR; eigenvalues only for SMa 1299 m (4 sources). Set-up: BS 64 × 16 × 2 with 16 × 16 ports of 4 elements, 12° electrical tilt in UMi and UMa, 5° mechanical in SMa (preset); UT as in 3B; 200 MHz, 30 kHz; attachment with one combined port as in 3B.

| Case | CL | SIR | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|---|---|
| full4B_UMi_7 | -108.72 / -109.00 (+0.3) | 2.35 / 2.87 (-0.5) ‡ | 143.7 / 209.1 (-31 %) ‡ | 19.4 / 17.4 (+12 %) † | 0.89 / 0.92 (-3 %) | 56.1 / 59.8 (-6 %) ‡ | 9.57 / 10.2 (-6 %) |
| full4B_UMa_7 | -119.65 / -119.90 (+0.2) | 4.43 / 4.48 (-0.1) | 175.3 / 248.6 (-29 %) ‡ | 5.68 / 5.62 (+1 %) | 1.89 / 1.95 (-3 %) | 59.2 / 61.2 (-3 %) ‡ | 11.3 / 12.1 (-6 %) ‡ |
| full4B_SMa1299_7 | -108.33 / -108.30 (-0.0) | 6.03 / 6.20 (-0.2) | 49.5 / 56.1 (-12 %) † | 3.01 / 3.53 (-15 %) † | 1.36 / 1.38 (-1 %) | 39.7 / 40.1 (-1 %) | 14.2 / 14.9 (-4 %) ‡ |

SMa 1299 m eigenvalues: SV1 40.66 / 40.60 (+0.1), SV2 27.26 / 26.47 (+0.8), SVR 13.05 / 13.66 (−0.6), all in the range. The coupling gain agrees within 0.3 dB. From 3B to 4B the library gains +2.80 (UMi), +4.21 (UMa) and +5.59 dB (SMa); the same sources gain +3.28 [+2.72 .. +6.26] (4), +4.67 [+4.47 .. +7.55] (4) and +5.74 [+5.40 .. +5.82] (5) dB. Three of the four UMi and three of the four UMa sources of 4B report 3B delay spreads above the median of all sources, so the delay-spread gap here partly reflects which sources took part (section 7.4). Consistent.

### 5.8 Spatial consistency, configuration 2, metrics 1 and 2 (Table 7.8-5, UMi 30 GHz, 20 × 570)

**Can the reference confirm it?** Weakly. Metrics 1 and 2 (coupling gain and SIR at t = 0, a static drop; all UTs outdoors) have 5 sources whose SIR medians span 2.7 to 20.2 dB, which fits different readings of the set-up "single cell". Two readings run (assumption both): the full 19-site layout with wrap-around (`sc2_UMi_30`) and one site with three sectors and no other sites (`sc2_UMi_30_1site`, as in section 6). Procedures A and B of clause 7.6.3.2 are not implemented; the rates of change have no usable reference.

| Case | CL | SIR |
|---|---|---|
| sc2_UMi_30 | -100.51 / -104.80 (+4.3) † | 3.97 / 14.46 (-10.5) † |
| sc2_UMi_30_1site | -105.52 / -104.80 (-0.7) ‡ | 16.94 / 14.46 (+2.5) † |

Ranges [−105.5 .. −99.8] and [2.7 .. 20.2]. With the full layout both medians are inside, the SIR 10.5 dB below the median; with one site the SIR is 2.5 dB above the median (no interference from other sites) and the coupling gain 0.02 dB below the smallest source (the best of three instead of 57 sectors serves). The two readings bracket the source median; the set-up stays open (follow-up 11.3).

## 6. Spatial consistency, configuration 1, and the phase of the NLOS paths (Table 7.8-5)

UMi at 30 GHz, one site with three sectors, all UTs indoor on the first floor, 100 drops of 600 UTs (`cal_sc.py`). Cross-correlation over the distance of two UTs of the delay (metric 3) and AOA (4) of the third cluster, of the LOS state (5) and of the narrowband channel between BS port 0 and the first UT antenna (6), as in note 1 of the table: all pairs of a drop, pooled in 1 m bins. The set-up uses the minimum distance of UMi (10 m) and one three-sector site, the reading of "single cell" that section 5.8 also runs as `sc2_UMi_30_1site`; the table gives a minimum distance of 0 m for indoor drops (assumption). Metrics 3 to 6 compare UT pairs of one drop and do not depend on interference from other sites, unlike the SIR of section 5.8. Between two seed sets the bins up to 20 m differ by at most 0.06 and beyond 20 m by at most 0.02.

![Spatial consistency](fig_spatial_consistency.png)

*Delay and AOA of the third cluster, LOS state and channel response over the distance of two UTs. "Cluster slot": the third cluster slot of the library, whose identity is kept over the position; "sorted by delay": the cluster with the third smallest delay; "slot, circular": the correlation of exp(jφ) instead of φ. Channel response: "library" and "recipe for metric 6" use the TR setting (β = 90°, random heading) without and with the recipe; "same heading" is β = 90° with equal headings, "upright" is β = 0°. Dashed with gray band: median and range of the 2017 sources.*

- **Delay (metric 3) and LOS state (5):** inside the source ranges at all distances, with the cluster slot and sorted by delay.
- **AOA (4):** the real-valued correlation of the cluster slot is below the range from 4 to 8 m, sorted by delay from 1 to 12 m. The jump of the angle at ±180° causes a large part: the correlation of exp(jφ) of the cluster slot is in the range at all distances (0.45 at 5 m, source median 0.55). The sources may unwrap the angles or take another cluster.
- **Channel response (6), library default:** the library gives every path the phase −2π d/λ of its length d. Eq. (7.5-22) gives the NLOS rays only their initial phase, which is spatially consistent, so two nearby UTs have the same NLOS phases in the TR. The path phase turns by 2π over 1 cm at 30 GHz and removes the correlation: at most 0.06 at all distances in every UT setting. A single link is not affected; this concerns only the correlation between separately dropped UTs.
- **Channel response (6), documented recipe:** the docs of `gbsm_channel` (notes on spatial consistency) give the recipe for metric 6: take the rays (flags "rays" and "phase") and multiply the NLOS coefficients by exp(+j2π d/λ) before summing; the LOS path keeps its phase. `cal_sc.py` applies it to the channels of `get_channels_from_rays` (key `H_recipe`).

| Distance | TR setting (β = 90°, random heading), default / recipe | β = 90°, equal headings, recipe | β = 0°, random heading, recipe | Sources: median [min .. max] |
|---|---|---|---|---|
| 0 m | 0.004 / 0.014 | 0.84 | 0.90 | 0.90 [0.26 .. 1.00] |
| 1 m | 0.027 / 0.011 | 0.55 | 0.61 | 0.56 [0.02 .. 0.64] |
| 2 m | 0.029 / 0.010 | 0.32 | 0.38 | 0.37 [0.02 .. 0.51] |
| 3 m | 0.001 / 0.005 | 0.16 | 0.20 | 0.25 [0.02 .. 0.44] |

With the recipe, upright UTs (β = 0°) are inside the source range at all distances except one bin (20 m, below the smallest source by less than 0.01) and close to the median up to 2 m; β = 90° with equal headings is similar. With the TR setting the correlation stays below 0.02 also with the recipe: with β = 90° the random heading turns the first antenna and its polarization, while the vertical antenna of β = 0° does not depend on the heading. Which UT setting the sources used is an inference; the eigenvalues of configuration 2 point the same way (section 7.5).

## 7. Causes of the differences

Evidence levels: **reproduced**: a stated change removes or greatly reduces the difference; **consistent**: the data fit, but the sources do not say what they did; **open**.

### 7.1 InF: draft parameters of the 2019 campaign

The cover sheet of R1-1909704 says that ceiling heights of 25 m (SL, SH) and 15 m (DL, DH) were proposed instead of the 10 m of Table 7.8-7, and that the scaling factors C of step 7 were not available for 25 clusters, so using those for 20 was proposed. Its parameter source, R1-1907968, gives other delay-spread and NLOS path-loss formulas and, for DH, a factor 0.6 on the LOS probability beyond 1 m (the form with d_subsce and p_subsce is our reading). `cal_variants.py` ("2019") writes scenario files with these values; nothing else changes (rows `_2019`, section 4.2). With them, the median delay spreads are within 2 % of the sources (reproduced), and the coupling gain of DL and DH moves to within 0.5 dB.

The angular spreads stay up to 13 % low with the 2019 parameters (mean difference of the 32 angular medians −4.8 %, mean absolute 5.0 %, 3 beyond 10 %). Test build (one change, same drops): in `qd_ssf_tr` (`src/ssf_clusters.cpp`) the last entries of `c_phi_n` and `c_theta_n`, for 25 clusters, set to 1.289 and 1.178 (the values for 20 clusters) instead of 1.358 and 1.282. The angular spreads then rise by 2 to 7.5 % (delay spread unchanged), the mean difference becomes −0.5 %, the mean absolute 3.7 %, and all 32 medians are within 9.4 % (consistent: the sources as a whole do not state which factors they used). The library has the correct values of v19.5.0.

| Case (2019 parameters, factors for 20 clusters) | DS | ASD | ZSD | ASA | ZSA |
|---|---|---|---|---|---|
| inf_SL_3.5_2019 | 172.5 / 174.0 (-1 %) | 30.7 / 29.2 (+5 %) | 15.5 / 15.9 (-3 %) | 30.8 / 32.6 (-6 %) | 16.5 / 17.9 (-8 %) |
| inf_SL_28_2019 | 170.4 / 173.5 (-2 %) | 30.2 / 29.1 (+4 %) | 15.4 / 15.7 (-2 %) | 23.0 / 25.3 (-9 %) | 14.1 / 14.9 (-6 %) |
| inf_DL_3.5_2019 | 169.7 / 170.6 (-1 %) | 39.7 / 38.9 (+2 %) | 17.5 / 17.0 (+3 %) ‡ | 56.3 / 55.9 (+1 %) | 25.4 / 25.5 (-0 %) |
| inf_DL_28_2019 | 168.2 / 171.3 (-2 %) ‡ | 39.6 / 39.3 (+1 %) | 18.2 / 17.1 (+6 %) ‡ | 57.0 / 55.6 (+2 %) | 21.4 / 20.5 (+4 %) |
| inf_SH_3.5_2019 | 220.4 / 222.2 (-1 %) | 29.3 / 28.0 (+5 %) | 15.7 / 16.3 (-4 %) ‡ | 28.8 / 29.4 (-2 %) | 16.0 / 17.1 (-6 %) ‡ |
| inf_SH_28_2019 | 219.3 / 222.1 (-1 %) | 29.4 / 28.3 (+4 %) | 15.9 / 16.6 (-4 %) ‡ | 21.7 / 22.9 (-5 %) | 13.8 / 15.2 (-9 %) |
| inf_DH_3.5_2019 | 140.2 / 140.8 (-0 %) | 39.8 / 38.4 (+4 %) | 17.1 / 17.3 (-1 %) | 53.3 / 52.0 (+3 %) | 23.1 / 22.8 (+1 %) ‡ |
| inf_DH_28_2019 | 142.6 / 140.6 (+1 %) | 39.2 / 38.5 (+2 %) | 17.1 / 17.3 (-1 %) | 53.3 / 50.9 (+5 %) | 19.0 / 18.9 (+1 %) |

**Consequence:** R1-1909704 is not a reference for the InF model of v19.5.0, in particular not for the delay spread.

### 7.2 Loss of infrared reflecting glass

All TR versions checked from v14.0.0 to v17.0.0 have L_IRR = 23 + 0.3 f, v19.5.0 has 25.4 + 0.11 f (f in GHz; v18 not checked). In the high-loss O2I model, which Table 7.8-1 gives half of the indoor UTs, the building penetration loss then changes by +1.1 dB at 6 GHz and by −3.3, −9.0 and −10.9 dB at 30, 60 and 70 GHz (derived from the O2I formula). This explains why the coupling gain of UMi and UMa at 30 GHz and above lies above the 2016 and 2017 sources, also in the feature cases of section 5 and with the 2016 parameters (rows `r14_`, which keep the glass of v19.5.0). The independent large-scale model (`cal_independent.py`, option `old_glass`: only L_IRR changed) measures the effect on the median coupling gain:

| Median CL [dB] | 6 GHz | 30 GHz | 70 GHz |
|---|---|---|---|
| UMi, glass of v19.5.0 / old glass / 2016 sources | -111.69 / -111.36 / -111.50 | -130.32 / -131.44 / -131.60 | -144.50 / -148.21 / -148.30 |
| UMa, glass of v19.5.0 / old glass / 2016 sources | -120.00 / -119.64 / -120.10 | -138.31 / -139.40 / -140.00 | -152.37 / -155.97 / -156.10 |

With the old glass the median moves to within 0.2 dB of the 2016 sources in UMi and 0.6 dB in UMa (reproduced for the large-scale cases). The SIR does not change. Configurations 1 and 2 at 70 GHz are 3.7 to 5.3 dB above the 2016 sources (UMi +4.8 and +4.0 dB, UMa +3.7 and +5.3 dB for configurations 1 and 2), up to 1.7 dB more than the 3.6 to 3.7 dB of the glass change; this part depends on the configuration and is open.

### 7.3 2016 parameters

The 2016 campaign used TR 38.900 v14.0.0. Compared with it, the UMa ASD of O2I links fell from 10^1.25 to 10^0.58 degrees, which explains the change of the median UMa ASD from about 20° to 6.7°. The InH model differs in most rows, for example the LOS K-factor (2.12 + 0.84 log10(1 + f) dB with 8 clusters then, 7 dB and 15 clusters now). The InH values of 38.901 v14.0.0 are already those of today. `cal_variants.py` ("2016") lists all values that were changed and those that were not (ZOD offset, correlation distances). With these parameters (rows `r14_`, section 4.1), the UMa ASD is −4 %, the InH ASD, ZSD and ASA are within 7 % at 6 GHz, and the UMa SIR of configurations 1 and 2 agrees within 0.1 dB. Open: the delay spread (section 7.4; also InH, −15 and −17 %), the ZSA (UMi +11 and +9 %; InH −13 and −12 %, outside the range), the InH ASA at 30 GHz (−12 %), the UMi ASA at 6 GHz (+5 %, outside the range), the large-scale SIR of InH (+0.3 to +0.7 dB, outside the range at 6 GHz) and coupling gain (+0.6 to +0.8 dB, outside the range at 30 GHz). Not changed in the 2016 runs: the ZOD offset, the correlation distances and possible differences of the algorithm of 38.900 v14.0.0 (for example the scaling factors).

The limit K ≥ −5 dB of the scaling polynomials of the library was tested as a cause in InH (test build, one change: `std::max(10.0 * std::log10(kf), -5.0)` to `-100.0` in `src/ssf_clusters.cpp`, same drops, configuration 1 at 6 GHz, 40 × 576). With the 2016 parameters the medians change by at most 1.3 % (ZSD +1.3 %, DS −0.7 %), with the present parameters by less than 0.1 %: ruled out as the cause of the open differences of 12 to 17 %.

### 7.4 Delay spread and the sign of the shadow fading (consistent)

The library's median delay spread is below the median of the sources in UMi, UMa and SMa (sections 3.2, 3.3). The sources are not a single group: in UMi and UMa configuration 1 and 3B, and in SMa, they form a lower and an upper group, and the library and Sionna are in the lower one. Three of the four sources of configuration 4B report 3B delay spreads above the source median in UMi and UMa.

In UMi and UMa, DS and shadow fading (SF) are negatively correlated (−0.4 to −0.7). The serving sector is the strongest, which favors links with a positive SF and so with a smaller delay spread. The TR defines a positive SF as more received power, and the library follows it. With the opposite sign of all correlations with the SF, or with all of them zero, the delay spread rises into or between the groups. Configuration 1 at 6 GHz (variants: own seeds, 20 drops; base: 40 drops):

| Case | CL | SIR | DS | ASD |
|---|---|---|---|---|
| full1_UMi_6 | -105.27 / -106.10 (+0.8) | 3.36 / 3.72 (-0.4) | 142.8 / 156.1 (-9 %) | 20.6 / 19.6 (+5 %) |
| zero_full1_UMi_6 | -105.03 / -106.10 (+1.1) † | 3.60 / 3.72 (-0.1) | 176.5 / 156.1 (+13 %) † | 19.4 / 19.6 (-1 %) |
| flip_full1_UMi_6 | -106.24 / -106.10 (-0.1) | 3.53 / 3.72 (-0.2) | 218.9 / 156.1 (+40 %) † | 18.1 / 19.6 (-8 %) |
| full1_UMa_6 | -118.52 / -119.10 (+0.6) | 5.59 / 5.70 (-0.1) | 182.7 / 188.8 (-3 %) | 6.68 / 6.35 (+5 %) |
| zero_full1_UMa_6 | -118.26 / -119.10 (+0.8) | 5.64 / 5.70 (-0.1) | 218.5 / 188.8 (+16 %) † | 6.17 / 6.35 (-3 %) |
| flip_full1_UMa_6 | -118.12 / -119.10 (+1.0) | 5.53 / 5.70 (-0.2) | 259.9 / 188.8 (+38 %) † | 6.02 / 6.35 (-5 %) |

With the opposite sign the medians (219 ns UMi, 260 ns UMa) lie among the upper group of the sources, with all correlations zero (177 and 219 ns) between the groups; the coupling gain and SIR stay within about 1 dB. (Setting only the DS–SF correlation to zero is not possible: the matrix of UMi LOS is then not positive definite.) In SMa (configuration 3B, 1299 m, 40 × 285, same drops) the ASD–SF correlation is −0.4 (NLOS and O2I; DS–SF −0.13), so the sign matters there too:

| Case | DS [ns] (SE) | Paired change | ASD [°] (SE) | Paired change | CL change | SIR change |
|---|---|---|---|---|---|---|
| op_3B_SMa1299_base | 49.71 (0.91) | – | 3.07 (0.02) | – | – | – |
| op_3B_SMa1299_flip (opposite sign) | 60.86 (0.90) | +11.1 (0.6) | 3.94 (0.03) | +0.87 (0.03) | +0.03 | -0.08 |
| op_3B_SMa1299_zero (all zero) | 55.55 (0.87) | +5.8 (0.4) | 3.46 (0.03) | +0.39 (0.02) | +0.02 | -0.04 |
| Sources | 55.9 [40.7 .. 79.0] (15) | | 3.38 [2.92 .. 4.34] (15) | | | |

(ASD of TR 25.996, as in section 3.3; the base case equals `full3B_SMa1299_7` UT by UT.) The SMa ASD sources form two groups; the base case lies in the lower, the opposite sign in the upper group. The sign of the SF correlations, or missing correlations, can explain part of the higher values; no source states its sign, and other causes are possible.

Another explanation tested: the delay spread without the LOS ray (path type 0 removed, same rays). It raises the median by 7.8 ns (UMi), 8.5 ns (UMa) and 7.2 ns (SMa) (+5, +5 and +14 %), much less than the gap to the upper groups; in SMa it reaches the source median (56.9 against 55.9 ns). Not the explanation of the groups.

A third alternative tested: the delay spread weighted by the antenna patterns (BS port 0, power summed over the UT ports; `op_3B_UMi_dspat`, `op_3B_UMa_dspat`, 10 × 285, same rays). It lowers the median from 148.2 to 120.9 ns in UMi (−27.3 ± 1.4 ns) and from 165.6 to 153.7 ns in UMa (−12.0 ± 1.6 ns): pattern weighting moves the library away from the upper group, so it cannot explain it.

### 7.5 Eigenvalues and the UT orientation (consistent)

Table 7.8-2 sets β = 90°, which turns both polarizations of the UT; the cases use it. With β = 0° (upright), the smaller eigenvalue falls by 1.0 dB in UMi and UMa (Rel-19 parameters, 6 GHz). Against Rel-19 the source median lies between both settings: UMi −5.04 (β = 90°), −5.81 (sources), −6.05 dB (β = 0°); UMa −7.80, −8.32, −8.79 dB (section 3.2). With the 2016 parameters, β = 0° matches the 2016 sources within 0.2 dB (UMi −6.37 against −6.42 dB, UMa −5.27 against −5.43 dB), β = 90° is 1.4 dB high (section 4.1). This fits sources with both orientations; the sources do not state theirs. In InH (configuration 2, 6 GHz, 2016 parameters, 40 × 576) the source median lies between both settings; with half of the UTs upright and half at β = 90° (every other UT), the median of the smaller eigenvalue is −19.60 dB (0.20) against −19.11 [−24.03 .. −10.30] (16) dB, SV1 10.60 against 10.36 dB and SVR 29.82 against 29.54 dB; the β = 0° and β = 90° halves of the same run give −23.00 and −15.58 dB. With the present parameters the mix gives −22.79 dB (no reference with these parameters). The sources do not form two clean groups, and the 14 dB range allows no conclusion: consistent with mixed orientations, other causes not excluded. The upright setting also fits metric 6 (section 6).

### 7.6 Configuration 3B UMi coupling gain (consistent: set-up difference among the sources)

The 3B UMi coupling gain is 1.1 dB (seed set 1) and 1.3 dB (second seed set, `python cal_run.py <folder> full3B_UMi_7 40 285 1037001`) above the source median, inside the range. Sionna gives −111.19 dB, between the two library runs (separate measurement). Two set-up variants with the same drops (40 × 285):

| Variant | CL change (SE) | Sionna (separate measurement) |
|---|---|---|
| isotropic elements at the UT locations 1, 7, 3, 5 | +0.34 (0.03) | +0.25 (0.17) |
| 12° mechanical BS downtilt (the one-element ports of 3B cannot be tilted electrically) | -0.36 (0.04) | -0.40 (0.16) |

Both effects are small and agree with Sionna. The sources form two groups; the library is in the group with the higher coupling gain. No document states how the tilt was applied to one-element ports. In configuration 4B, whose 4-element ports take the 12° electrical tilt, the UMi offset is absent (+0.3 dB), and the library's 3B-to-4B gain (+2.8 dB) is at the lower end of the sources' (+3.28 [+2.72 .. +6.26] dB, section 5.7). Consistent with a set-up difference among the sources; no indication of a library defect: Sionna, implemented separately, agrees.

## 8. Performance

### 8.1 Set-up

`cal_timing.py` and `cal_probes.py` ran on the idle machine (Ryzen 9 5950X, 16 cores / 32 threads, 2 CCDs) with the default OpenMP wait policy and no other benchmark running. Measured were the library at commit b04d2bbd with the scripts of this folder and, for comparison, commit a3bddfd2 of the first study with its own scripts; both modules were built in the same way (GCC 12, AVX2 on). Two passes of each ran alternately (a3bddfd2, b04d2bbd, a3bddfd2, b04d2bbd), then the probes of both. Every entry waited until the 1-minute load average was below 2.0 (largest value before an entry: 1.99); the column "load" gives, for b04d2bbd, the larger value of the two passes before / after the entry, and the load after an entry comes from the entry itself. Times are wall times in s; "total" includes the Python start-up, the steps are the means of the two passes. `cal_timing.json` holds both passes of b04d2bbd ("pass1", "pass2"), `cal_probes.json` the memory, sector and oxygen probes. The run times of the campaigns of this study were taken under heavy load and are not performance data.

All times and memory values, and every value in the columns "a3bddfd2", are separate measurements: they cannot be reproduced from the files of this folder, only by running `cal_timing.py` and `cal_probes.py` on an idle machine. The a3bddfd2 values are a measurement of an older library on the same machine and are not part of this folder. The scatter between the two passes measures the repeatability: the totals of an entry differ by about 2 % at the median and by at most 5 %, except `ls_UMi_6` (4 s; 6 %, and 14 % at a3bddfd2, mostly in the link states). Differences below about 5 % are therefore not significant. The values published by the first study (same library as a3bddfd2) are 0 to 37 % longer than this rerun, most with one thread (configuration 1: 114.4 against 84.8 s; configuration 3B: 179.7 against 131.2 s); the cause (build or machine state) was not traced, so the comparisons below use only the rerun.

### 8.2 Per case

| Case | UTs | total | layout | link states | rays | attach | metrics | channels | eigenvalues | peak GB | a3bddfd2: total | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ls_UMi_6, 10 drops | 5700 | 4.0 / 4.3 | 0.28 | 0.60 | – | 3.15 | 0.03 | – | – | 0.07 | 5.2 / 4.5 | 1.95 / 4.5 |
| ls_InH_6, 10 drops | 5760 | 2.5 / 2.4 | 0.08 | 0.43 | – | 1.83 | 0.03 | – | – | 0.06 | 2.6 / 2.6 | 1.98 / 2.0 |
| inf_SH_3.5, 4 drops | 2160 | 6.4 / 6.5 | 0.00 | 0.11 | 4.37 | 0.96 | 0.74 | – | – | 3.77 | 6.9 / 6.9 | 1.98 / 4.5 |
| full1_UMi_6, 4 drops | 2280 | 23.1 / 23.2 | 0.11 | 0.13 | 17.32 | 4.66 | 0.39 | – | – | 2.46 | 24.3 / 24.4 | 1.94 / 11.0 |
| full1_InH_6, 4 drops | 2304 | 6.1 / 6.3 | 0.07 | 0.12 | 2.27 | 3.09 | 0.48 | – | – | 2.13 | 6.9 / 7.1 | 1.96 / 4.3 |
| full2_UMi_6, 4 drops | 2280 | 22.2 / 23.1 | 0.06 | 0.23 | 17.80 | 3.36 | 0.39 | 0.25 | 0.07 | 2.45 | 23.3 / 23.3 | 1.96 / 12.2 |
| full3B_UMi_7, 2 drops | 570 | 17.8 / 18.2 | 0.07 | 0.07 | 7.58 | 1.33 | 0.10 | 7.64 | 0.86 | 4.03 | 29.6 / 29.6 | 1.93 / 11.1 |

Scaled to the drops of the campaign (derived from the steps), one configuration 1 case in UMi needs about 3.8 min (a3bddfd2: 4.0 min), one configuration 3B case about 5.9 min (9.8 min) and one large-scale case in UMi (100 drops) about 41 s (48 s). Where the two commits differ by more than the repeatability:

- **Channels of configurations 3B and 2** (7.64 against 19.13 s and 0.25 against 0.38 s): script usage. The scripts of the first study select the serving site with `layout["pairing"]` and get the channels of all three of its sectors; the current scripts pass the serving sector with `i_tx_node` of `get_channels_from_rays`, an input the library gained after a3bddfd2, and get identical results. The channel computation itself is about as fast as before (the serving-sector call 4 to 7 % slower, the all-sector call within 1 %): `channel.tr38901` with the arrays of configuration 3B and 228 UTs took 4.72 and 4.88 s for the serving sectors and 9.13 and 9.19 s for all sectors of the serving sites (a3bddfd2: 4.54 and 4.56 s, 9.16 and 9.11 s).
- **Layout** (0.11 against 0.92 s in configuration 1 UMi, 0.28 against 0.74 s in large scale UMi): library; the scripts make the same calls of `generate_layout` and `set_antenna`. Not traced to a commit.
- **Metrics and eigenvalues** (0.39 against 0.61 s and 0.07 against 0.18 s in configuration 2): script usage; `calc_delay_spread`, `calc_angular_spread` and `calc_eigenvalues` replace the numpy forms of the first study. The evaluation stays small next to the rays and the attachment.
- **Rays** in InF (4.37 against 4.83 s) and InH (2.27 against 2.03 s), the **attachment without rays** (large scale and InF, 5 to 8 % longer) and the **peak memory** (large scale 0.07 against 0.12 GB, configuration 1 InH 2.13 against 2.49 GB, configuration 3B 4.03 against 3.71 GB): library, not traced. In configurations 1, 2 and 3B in UMi the rays and the attachment agree within 2 %.

### 8.3 Thread scaling and bottlenecks

Configuration 1 (UMi, 2 drops of 570 UTs):

| Threads | total | rays | attach | peak GB | a3bddfd2: total | a3bddfd2: rays | load |
|---|---|---|---|---|---|---|---|
| 1 | 87.1 / 87.6 | 48.0 | 38.8 | 0.58 | 85.0 / 84.6 | 44.0 | 1.90 / 1.5 |
| 2 | 45.6 / 45.2 | 25.2 | 19.7 | 0.77 | 45.9 / 45.7 | 24.6 | 1.53 / 1.9 |
| 4 | 24.4 / 24.6 | 13.8 | 10.2 | 0.91 | 25.0 / 24.9 | 13.5 | 1.93 / 2.7 |
| 8 | 14.7 / 14.8 | 8.9 | 5.3 | 1.02 | 15.4 / 15.3 | 8.8 | 1.96 / 3.4 |
| 16 | 11.7 / 12.0 | 8.4 | 2.9 | 1.48 | 12.3 / 12.3 | 8.3 | 1.98 / 5.4 |
| 32 | 11.8 / 12.3 | 8.9 | 2.4 | 2.38 | 12.4 / 12.4 | 8.8 | 1.94 / 7.0 |

Channels of configuration 3B (UMi, 171 UTs, 256 × 4 ports; b04d2bbd: serving sector, a3bddfd2: 3 sectors):

| Threads | total | rays | channels | peak GB | a3bddfd2: total | a3bddfd2: channels (3 sectors) | load |
|---|---|---|---|---|---|---|---|
| 1 | 61.4 / 61.7 | 18.3 | 36.0 | 1.81 / 1.81 | 130.8 / 131.6 | 106.5 | 1.93 / 1.5 |
| 8 | 10.4 / 10.4 | 3.3 | 5.6 | 2.22 / 2.22 | 19.6 / 19.7 | 15.0 | 1.53 / 2.6 |
| 32 | 6.9 / 7.0 | 3.3 | 2.6 | 2.72 / 2.93 | 10.4 / 10.3 | 6.2 | 1.85 / 2.2 |

- **`generate_rays`** takes 75 % of configuration 1 in UMi: 43,320 links in 17.3 s, 0.4 ms per link. It scales to 5.4 times with 8 threads and hardly further: 5.7 times with 16 (one per core) and 5.4 with 32, as at a3bddfd2 (5.0, 5.3 and 5.0 times); this limit is open as issue #115. With one thread it takes 9 % longer than at a3bddfd2 (48.0 against 44.0 s, both passes within 1 %; configuration 3B: 4.5 %); from 4 threads on the two agree within 3 %. Not traced.
- **Attachment** (rule "rsrp", BS port 0): scales to 32 threads (16 times, 38.8 to 2.4 s), as at a3bddfd2. It takes 20 % of configuration 1 in UMi, 50 % in InH and 44 % with one thread. With the arrays of Tables 7.8-6A to C the rule computes the channel of every BS element, and the attachment dominates (follow-up 11.1: 42 to 69 % of the feature cases, under load); this was not timed on the idle machine.
- **Channels of configuration 3B**: 13.8 times faster with 32 threads than with one. At a3bddfd2, with three times the channels, they scale further (17 times), so the gain of the serving-sector call shrinks from 3.0 times with one thread to 2.7 with 8 and 2.4 with 32.
- **Waiting OpenMP threads:** the passive policy changes nothing in configuration 1 (23.0 / 23.6 s against 23.1 / 23.2 s); `ls_UMi_6` is slightly faster with it (3.6 / 3.5 against 4.0 / 4.3 s; a3bddfd2: 3.7 / 3.7 against 5.2 / 4.5 s).

### 8.4 Memory

The rays hold about 33 kB of arrays per link (0.35 GB for 10,830 links), but the peak is set mostly by the working memory of the threads. For these rays (UMa, one measurement each) the peak is 0.53, 0.90, 1.41 and 2.36 GB with 1, 8, 16 and 32 threads (a3bddfd2: 0.83, 0.99, 1.44 and 2.40 GB). After the rays are deleted the process holds 0.47, 0.85, 1.37 and 1.30 GB, after `malloc_trim` 0.04, 0.13, 0.46 and 0.53 GB: the allocator (glibc) keeps a large part, as in the first study. With one thread b04d2bbd needs about 0.3 GB less, also in the thread table (0.58 against 0.83 GB). The channels of configuration 3B with 32 threads raise the case peak to 2.72 and 2.93 GB (a3bddfd2: 2.18 GB with three times the channels); not traced.

The oxygen probe of `cal_probes.py` is not a timing and is reproducible: on one UMi drop at 60 GHz, the flag "oxygen" of `attach_terminals` lowers the RSRP of the serving links by 2.45 dB at the median (5 % and 95 %: 0.89 and 6.10 dB) and changes the serving cell of 9.1 % of the UTs.

## 9. Library functions used by the calibration

### 9.1 Functions and their check

The evaluation uses only library functions. Each was compared once with the earlier numpy forms of the same definition, on the same rays of one drop per case (UMi, InH, InF, configurations 2 and 3B, oxygen; separate measurement, the numbers in the table): all agree to rounding. `cal_test.py` keeps an independent check of the spread and eigenvalue functions against formulas written out in numpy (two-path cases, 40 random links, a 7200-shift search for TR 25.996, a direct DFT per PRB).

| Quantity | Library function | Agreement with the numpy form (separate measurement) |
|---|---|---|
| Delay spread | `channel.calc_delay_spread(..., threshold_dB=inf)` | 7e-15 relative |
| Angular spreads, eq. (A-1), TR 25.996, RMS | `channel.calc_angular_spread(..., definition="38.901" / "25.996" / "rms")` | 7e-10° |
| PRB eigenvalues | `channel.calc_eigenvalues(freq_response(...), group_size=12)` | 7e-15 of the largest |
| Serving sector by RSRP | `layout.attach_terminals(..., flags="rsrp", rays=rays)` (with or without the rays) | identical gains and serving sectors |
| Oxygen in the attachment and the channels | flag "oxygen" of `attach_terminals` and the channel functions | 6e-14 dB; spreads from channels with "rays", "oxygen", "nolinkgain" |
| Channels of the serving sector only | `get_channels_from_rays(..., i_tx_node=node)` | identical coefficients, a third of the channels |
| One call for a whole calibration case | `channel.tr38901` (flags "wrap", "rsrp", "rays", "nolinkgain", feature flags) | serving links equal to `attach_terminals` |
| Features | `set_grip`; flags "blockage", "selfblock", "sns", "nearfield" of `init_link_states`; method "38.901_LB"; `gbsm.screen_loss` | sections 5.2 to 5.6 |
| SIR and SINR | documented recipe in the notes of `attach_terminals` (`cal_lib.geometry`) | – |

### 9.2 What is still awkward for a calibrating user

- **RSRP attachment with large arrays:** the "rsrp" rule computes the channel of all BS ports of every link and uses one port. With the 1536-element arrays of Tables 7.8-6A and B this takes most of the run time; the cases here work around it with an array that keeps all elements but only the weights of port 0 (follow-up 11.1).
- **Serving link:** in the pipeline, the ray link of a (serving site, UT) pair has to be found in `layout["links"]` by hand before the channels are computed (`cal_features.link_index`); afterwards row 3 of the channel index names it, and the one-call function returns it.
- **PRB grid:** `freq_response` takes the subcarriers as fractions of a bandwidth (`cal_lib.prb_carriers`).
- **Delay spread default:** `calc_delay_spread` leaves out paths more than 100 dB below the strongest by default; the TR definition needs `threshold_dB=inf` (negligible effect here).
- **SIR and SINR:** a recipe, not a function (a design choice).
- **Library state:** `qd.version()` does not identify the commit; a calibration has to record it.
- **Reference curves:** only in this folder.
- **Forced LOS and UT placement for Table 7.8-6A:** edit `layout["links"]["los"]` after `init_link_states` and place the UTs with `ut_pos` of `generate_layout`; both are documented, but the table's set-up needs both.

## 10. Open questions and report-only findings

Technical questions without an explanation:

1. **Near field, configuration 1A at 10 m:** R3 and R4 5.4 to 5.7 dB above the source medians (inside the range), in 1A optional 0.9 to 1.4 dB above all sources; the same without the feature; 1B and 2B agree (follow-up 11.2).
2. **UT grip, configuration B at 15 GHz:** per-port coupling gain 0.4 to 2.0 dB above the medians of 4 sources, while configuration A at 7 GHz agrees within 0.26 dB. Not investigated.
3. **Table 7.8-5 configuration 2:** SIR 10.5 dB below the median of 5 sources that disagree among themselves; with one site 2.5 dB above it, so the reading of "single cell" decides (section 5.8, follow-up 11.3).
4. **Groups of the delay spread** (section 7.4): only a source's own description could prove the sign of the shadow fading as the reason.
5. **InH smaller eigenvalue** (section 7.5) and **3B UMi coupling gain** (section 7.6): consistent with set-up differences among the sources; the sources do not state theirs.
6. **AOA correlation of metric 4** (section 6): below the range from 4 to 8 m with real-valued angles, in the range with exp(jφ).
7. **Near-field InH distances:** the workbook labels (10, 30, 50, 100 m) differ from the TR distances (0, 2, 6, 10 m); the mapping by order is our reading.
8. **LOS probability of InF-DH in 2019:** the form of the formula with d_subsce and p_subsce is our reading.
9. **Coupling gain of configurations 1 and 2 at 70 GHz:** up to 1.7 dB above what the glass change explains, depending on the configuration (section 7.2).
10. **Remaining differences to 2016** with its parameters (section 7.3): the ZSA of UMi and InH, the delay spread and ASA (30 GHz) of InH, the UMi ASA at 6 GHz, and the large-scale SIR and coupling gain of InH. For InF the 2019 parameters and the factors for 20 clusters leave all medians within 9.4 % (section 7.1).
11. Not tested: RMa (no 3GPP calibration found), InH mixed office, configuration 4 at 15 GHz and configuration 4C (fewer than 4 sources), visibility regions at the UT (case 1, fewer than 4 sources), procedure A rates of Table 7.8-5, the optional near-field configuration 1B (3 sources), ISAC.

Report-only findings:

- **Sionna multicell layout:** its first ring of sites sits at 0°, 60°, ..., 300° while the sector bearings stay at 30°, 150°, 270°, so the sectors point between the neighbor sites; this lowers its configuration-1 UMa SIR by 0.66 dB against the TR arrangement (separate measurement). Not a library matter.
- **Blockage model A per ray:** the library applies the loss per ray; the TR applies model A per cluster. The reference cannot resolve the difference (section 5.2).
- **Oxygen loss per path:** the library applies the loss over each path's length, eq. (7.6-1) one loss per cluster. On the rays of one UMi drop at 60 GHz (10,830 links, separate measurement), the extra loss of a single ray is at most 0.127 dB (the third sub-cluster of the two strongest clusters), the effect on the total power of a link 0.021 dB at the median and at most 0.040 dB. The documentation ("below 0.1 dB") holds for the link power, not for every ray.

## 11. Follow-ups

Each section can be taken on separately. None is a wrong result of the channel model except where stated.

### 11.1 Cost of the RSRP attachment with large arrays

- **Problem:** `attach_terminals(..., flags="rsrp")` computes, for every Tx node and Rx terminal, the full channel of all Tx ports with `qd_gbsm_channel` and then takes the RSRP of port `i_tx_port` (`src/layout_pipeline.cpp`, function `attach_terminals` and helper `qd_rsrp`). Its cost grows with the number of BS elements and ports, although one port is used. With the 1536-element BS of Table 7.8-6B, the attachment dominates the run time.
- **Example (separate measurement under heavy load):** UMi 7 GHz, 24 × 32 × 2 elements, one drop of 57 UTs, attachment with an array that keeps all 1536 elements but only the weights of port 0: 44 s without and 49 s with the flag "sns" of `init_link_states`; the channels of the 57 serving links with all 256 ports took 45 to 53 s. The campaigns spent 10 % (configuration 3B), 17 to 20 % (InF), 23 to 36 % (UMi and UMa, configurations 1 and 2) and 34 to 54 % (InH) of their time in the attachment, the feature cases with large arrays 42 to 69 % (`cal_run.py` timings in the result files, under load).
- **Goal:** the cost of the "rsrp" rule should scale with the elements that feed port `i_tx_port`, not with the whole array, with unchanged results.
- **Basis:** TR 36.873 eq. (8.1-1) (RSRP of one port); the element-wise features (visibility regions, near field) need the element positions of the port's elements only.
- **Decisions:** whether to reduce the array inside the function (keep the elements with non-zero weight for the port, then evaluate) or to compute only the selected port column; behavior for ports that combine elements across panels.
- **Tests:** RSRP and serving nodes equal to the present results within numerical tolerance for a multi-port array, with and without "sns" and "nearfield"; no timing test (a probe shows the speed-up).
- **Scope:** `attach_terminals` (C++), possibly `get_channels_tr38901` which uses it; no interface change.
- **Dependencies:** none.

### 11.2 Near field: eigenvalue ratios of configuration 1A at 10 m

- **Problem:** in Table 7.8-6A, configuration 1A (BS 24 × 32 × 2, 8 × 32 ports; UT 2 × 1 × 2 isotropic, β = 90°), the median R3 and R4 at Z = 10 m are −7.68 and −9.46 dB against source medians of −13.06 and −14.98 dB (ranges [−15.13 .. −6.52] and [−17.20 .. −8.24], 12 sources). In 1A optional (64 × 16 × 2, 16 × 16 ports) they are −8.75 and −10.45 dB, 0.9 and 1.4 dB above the largest of 4 sources. At 30 to 100 m both agree; configurations 1B and 2B (handheld UT) agree at all distances. Without the feature the values are the same within 0.35 dB, so the near-field model is not the cause.
- **Example:** `python cal_run.py out "feat_nf_1A_7_*" 8 57`, then `python cal_report.py out -o <folder>`: rows `R3_Z10`, `R4_Z10` of `feat_nf_1A_7_on` in `comparison.md`.
- **Goal:** find the cause, or show that it is a set-up difference.
- **Basis:** candidates not yet tested: the 2 × 1 × 2 UT array at β = 90° seen from about 40° above at 10 m, the BS port pattern at the LOS depression angle, the K-factor at short distance, how the sources placed the UTs (azimuth spread, height).
- **Decisions:** which candidate first; whether a deeper look is worth it with 12 sources that span 8.6 dB.
- **Tests:** a variant case per candidate with the seeds of `feat_nf_1A_7_off`, paired.
- **Scope:** study scripts only, unless a library defect is found.
- **Dependencies:** none.

### 11.3 Set-up of Table 7.8-5 configuration 2, metrics 1 and 2

- **Problem:** with the full 19-site layout, the static drop of configuration 2 gives SIR 3.97 dB against a source median of 14.46 dB, with one site of three sectors 16.94 dB (coupling gain then 0.02 dB below the smallest source); the 5 sources span 2.7 to 20.2 dB, which fits different readings of "single cell".
- **Example:** `python cal_run.py out "sc2_UMi_30*" 20 570`; `comparison.md` rows of `sc2_UMi_30` and `sc2_UMi_30_1site`.
- **Goal:** a set-up that the table supports, before this case is used as more than "inside the range".
- **Basis:** Table 7.8-5 and its notes; the documents of the 2017 campaign; the set-up of metrics 3 to 6 (one site with three sectors, section 6).
- **Decisions:** one site with three sectors and no interference from other sites, or the full layout; minimum distance for indoor drops.
- **Tests:** the case with the chosen set-up, compared with the 5 sources.
- **Scope:** `cal_cases.py` (one case), `cal_run.py` if the layout needs an option.
- **Dependencies:** procedures A and B of clause 7.6.3.2 are not implemented; they are needed for the rest of configuration 2.

## 12. Reproducing the results

The scripts need numpy and quadriga_lib built at commit b04d2bbd (or later, as long as the per-UT results stay the same) (`PYTHONPATH=<repository>/lib`); the figures need matplotlib (with Pillow), `cal_refs.py` needs openpyxl. Run them in this folder with `OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1`, except for the timings. Each case runs in a process of its own and is written to `<folder>/<case>.npz`; existing cases are skipped, so an interrupted run continues. Without a first seed every case uses its own fixed seeds (section 2), so a repeat with the same library gives the same statistics. The `.npz` files are not part of the package. Some cases need up to 9 GB of memory.

| Script | Purpose |
|---|---|
| `cal_cases.py`, `cal_run.py`, `cal_features.py` | The cases and their runs: `python cal_run.py <folder> <case pattern> <drops> <UTs per drop> [first seed] [key=value]` |
| `cal_variants.py` | Scenario files with the 2016 and 2019 parameters and with the SF correlations reversed or zero |
| `cal_openpoints.py` | Variants of the open points (section 7): `python cal_openpoints.py <folder> <pattern> <drops> <UTs>` |
| `cal_lib.py`, `cal_test.py` | Evaluation and its independent check: `python cal_test.py` |
| `cal_checks.py` | Formula checks of section 5: `python cal_checks.py [lb] [nf] [blockB]` |
| `cal_sc.py` | Spatial consistency: `python cal_sc.py 100 600 1 [output file]` |
| `cal_independent.py` | Large-scale model without the library: `python cal_independent.py 40000 [old_glass]` |
| `cal_timing.py`, `cal_probes.py` | Run times and memory on an idle machine (section 8): `python cal_timing.py <out.json>`, `python cal_probes.py <out.json>`; the two passes of section 8 are in `cal_timing.json`, the probes in `cal_probes.json` |
| `cal_report.py`, `cal_figures.py` | `python cal_report.py <folder> [<folder> ...]` writes `cal_results.csv` and `comparison.md`; then `python cal_figures.py` |
| `cal_refs.py` | Rebuilds the reference files from the unpacked 3GPP documents: `python cal_refs.py <folder>` |

Campaigns with the unchanged library (patterns in quotes):

```
python cal_run.py out "ls_*" 100 570
python cal_run.py out "full[12]_*" 40 570
python cal_run.py out "full3B_*" 40 285
python cal_run.py out "inf_*" 40 540
python cal_run.py out "o2_*" 40 570
python cal_run.py out "flip_*" 20 570
python cal_run.py out "zero_*" 20 570
python cal_run.py out "upright_full2_*" 20 570
python cal_run.py out "r14_ls_*" 60 570
python cal_run.py out "r14_full*" 20 570
python cal_run.py out "r14_o2_*" 20 570
python cal_run.py out "upright_r14_*" 20 570
python cal_run.py out_new "feat_o2_UMi_60_*" 20 570
python cal_run.py out_new "feat_blockA_UMi_30_*" 20 570
python cal_run.py out_new "feat_lb_UMi_30_*" 10 342
python cal_run.py out_new "feat_grip_UMi_7_*" 12 285
python cal_run.py out_new "feat_grip_UMi_15_*" 10 285
python cal_run.py out_new "feat_sns_UMi_7_*" 10 114
python cal_run.py out_new "feat_sns_UMi_15_*" 6 114
python cal_run.py out_new "feat_nf_1A_7_*" 8 57
python cal_run.py out_new "feat_nf_1Aopt_7_*" 6 57
python cal_run.py out_new "feat_nf_1B_7_*" 8 57
python cal_run.py out_new "feat_nf_2B_15_*" 6 57
python cal_run.py out_new "feat_nf_InHA_7_*" 8 96
python cal_run.py out_new "full4B_*" 20 285
python cal_run.py out_new "sc2_UMi_30*" 20 570
python cal_openpoints.py out_open "op_3B_*_dspat" 10 285
python cal_openpoints.py out_open "op_3B_*" 40 285
python cal_openpoints.py out_open "op_*InH_6_mix" 40 570
python cal_sc.py 100 600 1
python cal_report.py out out_new out_open
python cal_figures.py
```

The `_dspat` cases run first with 10 drops; the next command skips them, as it skips every existing case. Second seed sets (section 7.6): `python cal_run.py out2 full3B_UMi_7 40 285 1037001` (first seed 1,000,001 + 1000 k for case k). Subcarrier spacing of section 2: `python cal_run.py out_scs60 "full2_*_[367]0" 40 570 scs=60e3` and `python cal_run.py out_scs60 "r14_full2_*_30" 20 570 scs=60e3`. Test builds, each a complete build at f1bb6913 with one change, its own scenario files and its own output folder: section 7.1 (scaling factors for 20 clusters) `python cal_run.py out_p3 "inf_*_2019" 40 540`, then `python cal_report.py out_p3 -o <folder>` for the table of section 7.1; section 7.3 (no K limit) `python cal_run.py out_p2 r14_full1_InH_6 40 570` and `python cal_run.py out_p2 full1_InH_6 40 570`, compared case by case with the unchanged library: `full1_InH_6` of the main campaign and a 40-drop base `python cal_run.py out_base r14_full1_InH_6 40 570` (the main campaign has 20 drops of it); the paired differences of the medians come from the per-drop medians of the two `.npz` files of a case, as in `cal_report.paired`. Nothing checks which library is used: a case run with a changed library gives other results without a warning. `cal_report.py` and `cal_sc.py` replace the published files in this folder; for trial runs use `-o <existing folder>` or an output file, and at least two drops.
