+++
title = "Scenario configuration files"
summary = "Text file of one propagation condition of a GBSM scenario: scenario keys, path-loss model and short names"
order = 1
+++

A scenario configuration file (conf file) holds the parameters of one propagation condition of a scenario of the geometry-based stochastic model (GBSM): the numeric scenario keys, the path-loss model with its coefficients, and optional short names. The conditions are LOS and NLOS and, for UTs inside buildings, outdoor-to-indoor (O2I) LOS and NLOS: an O2I file has the large-scale parameters of indoor UTs and the path loss of the outdoor condition; the building penetration loss is not part of the file (see [o2i_loss](cpp_api.html#o2i_loss)). The scenario name is the file name without `.conf`.

The library comes with conf files for the scenarios of 3GPP TR 38.901, one file per scenario and condition:

- `3GPP_38.901_<version>_<scenario>_<condition>.conf` with the conditions `LOS`, `NLOS`, `LOS_O2I` and `NLOS_O2I`, e.g. `3GPP_38.901_v19_UMa_NLOS_O2I.conf`
- the indoor scenarios InH (`Indoor`) and InF have LOS and NLOS files only; InF NLOS has one file per clutter type (`InF_NLOS_SL`, ...)

The files are in `data/config` of the source tree and in `config` of the Windows package; [conf_file_list](cpp_api.html#conf_file_list) returns their folder in `file_dirs`. [conf_file_read](cpp_api.html#conf_file_read) reads a file by its path or by a name; for a name, it (`dirs`), [conf_file_list](cpp_api.html#conf_file_list) and the layout functions (`config_dirs`) search the caller's folders before the shipped one, so a user file of the same name replaces a shipped file.

Each shipped file has a short name, its file name without `3GPP_38.901_v19_` and `.conf` (e.g. `UMa_NLOS`). A name finds the file `<name>.conf` in the caller's folders, then in the shipped folder; else a short name of a shipped file, which stands for the name of that file, found the same way; else the first file in the caller's folders with that short name. So a user file `UMa_NLOS.conf` replaces the shipped file of that short name, in [conf_file_read](cpp_api.html#conf_file_read) and in the layout functions, as does a copy under the full name of the shipped file; a renamed copy of a shipped file does not. [conf_file_list](cpp_api.html#conf_file_list) skips the short name of a shipped file when the caller's folders define the same name. A copy of a shipped file saved under its short name (e.g. `UMa_NLOS.conf` in a user folder) may keep its `ShortName` line: a short name equal to the name of its own file is ignored.

Related functions:

- C++ [conf_file_read](cpp_api.html#conf_file_read), [conf_file_write](cpp_api.html#conf_file_write), [conf_file_list](cpp_api.html#conf_file_list), [scenpar_validate](cpp_api.html#scenpar_validate)
- MATLAB / Octave [conf_file_read](mex_api.html#conf_file_read), [conf_file_write](mex_api.html#conf_file_write), [conf_file_list](mex_api.html#conf_file_list), [scenpar_validate](mex_api.html#scenpar_validate)
- Python [conf_file_read](python_api.html#conf_file_read), [conf_file_write](python_api.html#conf_file_write), [conf_file_list](python_api.html#conf_file_list), [scenpar_validate](python_api.html#scenpar_validate)

## Example {#conf-example}

Lines of `3GPP_38.901_v19_UMa_LOS.conf`:

```text
% Config file for scenario "3GPP_38.901_v19_UMa_LOS"

ShortName =            UMa_LOS      % You can use this short name to load the file

DS_mu =               -7.067        % delay spread [log10(s)] @ 1 GHz
DS_sigma =             0.57         % delay spread STD [log10(s)] @ 1 GHz
DS_gamma =            -0.0794       % freq.-dep. of DS [log10(s)/log10(GHz)]
DS_delta =             0.026        % freq.-dep. of DS STD [log10(s)/log10(GHz)]
LSP_fc_min =           6            % lower limit of fc for the frequency-dependent terms [GHz]
DS_lambda =            30           % DS decorrelation distance [m]

ds_kf =               -0.4          % DS vs. KF
NumClusters =          13           % number of clusters (12 NLOS clusters + 1 for the LOS path)

PL_model =             dual_slope   % path-loss model
PL_A1 =                22           % TX-RX 3D dist.-dep. of the LOS-PL before break-point [dB/log10(m)]
```

The DS lines give the mean $-7.067 - 0.0794 \log_{10} f_c$ and the standard deviation $0.57 + 0.026 \log_{10} f_c$ of $\log_{10}$(DS/1 s), with $f_c$ in GHz and at least 6 GHz, as in TR 38.901 v19.5.0 Table 7.5-6. The other keys have their default, e.g. `DS_omega = 0`.

## Syntax {#conf-syntax}

- One assignment `Key = value` per line; `%` starts a comment that runs to the end of the line; blank lines are skipped. LF or CRLF line ends; a UTF-8 byte order mark at the start is skipped.
- Keys are case-sensitive names of `A-Z`, `a-z`, `0-9` and `_`. The order of the lines does not matter; a key stated more than once has its last value.
- Values by kind of key:
  - the [scenario keys](#conf-keys): one number each
  - `PL_model`: one name; the other `PL_` keys: one or more numbers separated by white space (see [Path loss](#conf-path-loss))
  - `ShortName`: one name, an alias of the scenario; the line can occur several times, each time with another value
- Numbers are decimal with an optional sign, decimal point and exponent (`-6.28`, `.5`, `6.2e-07`) and do not depend on the locale; `Inf`, `+Inf` and `-Inf` in any case. `NaN` and numbers beyond the range of a double are errors.
- Any other key is ignored, and its value is not examined; `conf_file_read` lists it in `ignored_keys`. The line `SubpathMethod = legacy` is accepted and ignored; another value of `SubpathMethod` is an error.

## Scenario keys {#conf-keys}

There are 171 scenario keys. A key that is not in a file has its default; the default 0 of many keys switches a term off, e.g. of `LSP_fc_min`, `DS_VS`, `EoD_offset_b` and `absTOA_Lmax`. The comments of the shipped files give the meaning and unit of each key; [conf_file_write](cpp_api.html#conf_file_write) with the flag `"defaults"` writes all keys with their defaults and these comments. The column Values gives the values that [scenpar_validate](cpp_api.html#scenpar_validate) and [conf_file_read](cpp_api.html#conf_file_read) accept (rules below the table).

| Group | Keys | Count | What they set | Values |
| --- | --- | ---: | --- | --- |
| LSP statistics | `<LSP>_<suffix>`, see [below](#conf-lsp) | 91 | mean, standard deviation and decorrelation distance of the 8 large-scale parameters (LSPs) | `*_lambda` ≥ 0; others any |
| LSP terms | `ES_D_mu_A`, `ES_D_mu_B`, `ES_D_mu_C`, `ES_D_mu_D`, `ES_D_mu_min`, `DS_VS`, `DS_VS_a`, `DS_VS_b`, `LSP_fc_min` | 9 | distance and height terms and lower limit of the ESD mean (TR 38.901 Tables 7.5-7 to 7.5-12), the hall term of the InF DS (Table 7.5-6 Part-3), the lower limit of the frequency; formulas [below](#conf-lsp) | `DS_VS*`, `LSP_fc_min` ≥ 0; others any |
| Correlations | `asD_ds`, `asA_ds`, `asA_sf`, `asD_sf`, `ds_sf`, `asD_asA`, `asD_kf`, `asA_kf`, `ds_kf`, `sf_kf`, `esD_ds`, `esA_ds`, `esA_sf`, `esD_sf`, `esD_esA`, `esD_asD`, `esD_asA`, `esA_asD`, `esA_asA`, `esD_kf`, `esA_kf`, `xpr_ds`, `xpr_kf`, `xpr_sf`, `xpr_asd`, `xpr_asa`, `xpr_esd`, `xpr_esa` | 28 | cross-correlation of each pair of LSPs, named by the two LSPs; the 8 × 8 matrix must be positive definite | −1 to 1 |
| Clusters and rays | `NumClusters`, `NumClusters_min`, `NumSubPaths`, `r_DS`, `LNS_ksi` | 5 | number of clusters including the LOS cluster and its lower end, rays per cluster, delay scaling, per-cluster shadowing | `NumClusters`, `NumSubPaths` 1 to 1000; `NumClusters_min` 0 to 1000; `r_DS` > 0; `LNS_ksi` ≥ 0 |
| Per-cluster spreads | `PerCluster*` | 9 | delay and angular spreads within a cluster, with the frequency terms of the cluster DS | `PerClusterDS_gamma` any; others ≥ 0 |
| EoD offset | `EoD_offset_*` | 9 | elevation offset of the departure angles (TR 38.901 Tables 7.5-7 to 7.5-12), see [below](#conf-lsp) | `EoD_offset_b`, `EoD_offset_hcl` ≥ 0; others any |
| Absolute TOA | `absTOA_*` | 4 | absolute time of arrival offset (TR 38.901 clause 7.6.9), see [below](#conf-lsp) | `absTOA_lambda`, `absTOA_Lmax` ≥ 0; others any |
| States and spatial consistency | `SC_lambda`, `LOS_state_lambda`, `IO_state_lambda`, `O2I_d2D_in_max` | 4 | decorrelation distances of the clusters and rays and of the LOS and indoor states (TR 38.901 Table 7.6.3.1-2), largest indoor distance; the layout functions do not read `IO_state_lambda` and `O2I_d2D_in_max` | ≥ 0 |
| Other model parts | `GR_enabled`, `PolVar_sigma`, `NF_*`, `SNS_*`, `LOS_scatter_radius` | 12 | ground reflection (TR 38.901 clause 7.6.8), polarization power variability (clause 7.6.16); the spatial non-stationarity (clause 7.6.14.1.3, flag `"sns"` of [ssf_rays](cpp_api.html#ssf_rays)); the near field (clause 7.6.13) and `LOS_scatter_radius` are not used in this version | `GR_enabled` 0 or 1; `NF_k1` 0 to 1000; `SNS_mu` 0 to 1; others ≥ 0 |

Values: "≥ 0", "> 0" and ranges mean finite values, the ranges of `NumClusters`, `NumSubPaths`, `NumClusters_min` and `NF_k1` whole numbers; "any" includes `Inf` and `-Inf`; `NaN` is never valid. `NumClusters_min` must not exceed `NumClusters`, `NF_alpha` and `NF_beta` must be both 0 or both > 0, and `DS_VS_a` and `DS_VS_b` must not both be 0 if `DS_VS` > 0.

## Large-scale parameters {#conf-lsp}

### Keys and statistics {#conf-lsp-keys}

The 91 LSP keys are a prefix for the LSP and a suffix for the term. The prefixes are `DS` (delay spread, $\log_{10}$ of s), `KF` (Ricean K-factor, dB), `SF` (shadow fading, dB), `AS_D`, `AS_A`, `ES_D`, `ES_A` (azimuth and elevation spreads of departure and arrival, $\log_{10}$ of deg) and `XPR` (cross-polarization ratio, dB). SF has the mean 0 and no keys of the mean, so it has 7 keys, the other LSPs 12.

| Suffix | Term | Unit |
| --- | --- | --- |
| `_mu` | mean: constant | of the LSP |
| `_gamma` | mean: frequency dependence | per $\log_{10}$(GHz) |
| `_epsilon` | mean: 2D distance dependence | per $\log_{10}$(m) |
| `_zeta` | mean: BS height dependence | per $\log_{10}$(m) |
| `_alpha` | mean: elevation dependence | per $\log_{10}$(rad) |
| `_sigma` | standard deviation: constant | of the LSP |
| `_delta` | standard deviation: frequency dependence | per $\log_{10}$(GHz) |
| `_kappa` | standard deviation: 2D distance dependence | per $\log_{10}$(m) |
| `_tau` | standard deviation: BS height dependence | per $\log_{10}$(m) |
| `_beta` | standard deviation: elevation dependence | per $\log_{10}$(rad) |
| `_omega` | frequency offset of both frequency terms | GHz |
| `_lambda` | decorrelation distance | m |

For an LSP with the prefix X, where $\mathrm{X}_{\mathrm{mu}}$ is the key `X_mu`, the mean and the standard deviation in its log domain ($\log_{10}$ for DS and the spreads, dB for KF, SF and XPR) are

$$\mu = \mathrm{X}_{\mathrm{mu}} + \mathrm{X}_{\mathrm{gamma}} \cdot \log_{10}(\mathrm{X}_{\mathrm{omega}} + f) + \mathrm{X}_{\mathrm{epsilon}} \cdot \log_{10} d + \mathrm{X}_{\mathrm{zeta}} \cdot \log_{10} h + \mathrm{X}_{\mathrm{alpha}} \cdot \log_{10} \theta$$

$$\sigma = \max\big(0,\ \max(0,\ \mathrm{X}_{\mathrm{sigma}} + \mathrm{X}_{\mathrm{delta}} \cdot \log_{10}(\mathrm{X}_{\mathrm{omega}} + f)) + \mathrm{X}_{\mathrm{kappa}} \cdot \log_{10} d + \mathrm{X}_{\mathrm{tau}} \cdot \log_{10} h + \mathrm{X}_{\mathrm{beta}} \cdot \log_{10} \theta\big)$$

with the frequency $f$ in GHz, at least `LSP_fc_min`, the 2D distance $d$ and the BS height $h$ in m, and the elevation $\theta = \arctan(h/d)$ in rad. TR 38.901 Table 7.5-6 gives the means and standard deviations in the form $A + B \cdot \log_{10}(f)$ or $A + B \cdot \log_{10}(1 + f)$: `X_mu` (or `X_sigma`) is $A$, `X_gamma` (or `X_delta`) is $B$, and `X_omega` is 0 or 1; its notes that use a frequency of at least 6 GHz (UMa, InH) or 2 GHz (UMi) are `LSP_fc_min`. $d$ and $h$ are at least 1e-4 m. The coefficients must be finite, and a frequency term ($\mathrm{X}_{\mathrm{gamma}}$ or $\mathrm{X}_{\mathrm{delta}}$ not 0) needs $\mathrm{X}_{\mathrm{omega}} + f > 0$. [lsp_generate](cpp_api.html#lsp_generate) draws the LSPs from $\mu$ and $\sigma$ and adds the terms below.

### Extra terms of single LSPs {#conf-lsp-terms}

With the UT height $h_\mathrm{UT}$:

- DS adds $\log_{10}(\mathrm{DS\_VS\_a} \cdot \mathrm{DS\_VS} + \mathrm{DS\_VS\_b})$ to its mean if `DS_VS` > 0, with `DS_VS` the volume-to-surface ratio V/S of the InF hall (TR 38.901 Table 7.5-6 Part-3).
- ESD adds $\mathrm{ES\_D\_mu\_A} \cdot d/1000 + \mathrm{ES\_D\_mu\_B} \cdot h_\mathrm{UT} + \mathrm{ES\_D\_mu\_C} \cdot |h_\mathrm{UT} - h| + \mathrm{ES\_D\_mu\_D} \cdot \max(h_\mathrm{UT} - h, 0)$ to its mean, and its mean is at least `ES_D_mu_min` (TR 38.901 Tables 7.5-7 to 7.5-12).

### Absolute time of arrival {#conf-lsp-toa}

TR 38.901 clause 7.6.9: active if `absTOA_mu` > −30; the offset of a link is $10^{\mu + \sigma x}$ s with $\mu$ = `absTOA_mu`, $\sigma$ = `absTOA_sigma` and the standard normal $x$ of the TOA column of the random values (column 8 of `rnd` of lsp_generate, 0-based), at most the time light needs for `2·absTOA_Lmax` if `absTOA_Lmax` > 0.

Hall and office size: the InF and InH NLOS files set `absTOA_Lmax`, and the InF files `DS_VS`, for the hall or office of their calibration scenario; for another hall or office, set these keys.

### EoD offset {#conf-lsp-eod}

The negative of the ZOD offset of TR 38.901 Tables 7.5-7 to 7.5-12, in deg, with the keys `EoD_offset_<k>` written as $k$ (e.g. `EoD_offset_a_gamma` as $a_\gamma$):

$$e + e_\gamma \log_{10} f + \Delta_b + \Delta_\mathrm{cl}$$

- $\Delta_b = 10^{(a + a_\gamma \log_{10} f) \log_{10} \max(b, d) + c + c_\gamma \log_{10} f + c_\mathrm{hUT} h_\mathrm{UT}}$ if $b > 0$, else 0
- $\Delta_\mathrm{cl} = \frac{180}{\pi} \left( \arctan\frac{h_\mathrm{cl} - h}{d} - \arctan\frac{h_\mathrm{UT} - h}{d} \right)$ if $h_\mathrm{cl} > 0$ and $h_\mathrm{UT} < h_\mathrm{cl}$, else 0

## Path loss {#conf-path-loss}

`PL_model` names the path-loss model, and the other `PL_` keys are its coefficients without the prefix: `PL_A1 = 22` sets the key `A1`. [path_loss](cpp_api.html#path_loss) evaluates the model; keys a model does not read are ignored. A file without `PL_model` has no path loss (0 dB). The shipped files reproduce the path loss of TR 38.901 Table 7.4.1-1 with these models to within 0.04 dB: RMa and SMa use the 3D breakpoint distance beyond the breakpoint (the TR uses the 2D one), and the files fix the building height $h$ = 5 m and the street width $W$ = 20 m (RMa), $h = W$ = 10 m (SMa).

| Model | What it is | $\sigma_\mathrm{SF}$ from |
| --- | --- | --- |
| [constant](#conf-pl-constant) | constant loss | default |
| [logdist](#conf-pl-logdist) | log-distance law | `SF` |
| [logdist_simple](#conf-pl-logdist-simple) | log-distance law without frequency term | default |
| [winner_pathloss](#conf-pl-winner-pathloss) | WINNER II path-loss formula | `SF` |
| [winner_los](#conf-pl-winner-los) | WINNER+ LOS with breakpoint | `sig1`, `sig2` |
| [winner_nlos](#conf-pl-winner-nlos) | WINNER+ NLOS in three frequency bands | default |
| [dual_slope](#conf-pl-dual-slope) | TR 38.901 LOS with breakpoint | `sig1`, `sig2` |
| [tripple_slope](#conf-pl-tripple-slope) | LOS with two breakpoints | `sig1`, `sig2`, `sig3` |
| [nlos](#conf-pl-nlos) | NLOS, at least the LOS loss | `sig` |
| [satellite](#conf-pl-satellite) | log-distance law with an elevation term and gas absorption | default |

"Default" and a key that is not set mean the SF std of the file's `SF_` keys (see [Large-scale parameters](#conf-lsp)), as [path_loss](cpp_api.html#path_loss) describes. The model name `tripple_slope` is spelled with a double p.

### Notation {#conf-pl-notation}

- $\mathrm{PL}$: path loss in dB; $\sigma_\mathrm{SF}$: shadow-fading standard deviation in dB
- $f$: carrier frequency in GHz, not limited by `LSP_fc_min`
- $d_3$, $d_2$: 3D and 2D distance in m, at least 0.1 m
- $h_\mathrm{BS}$, $h_\mathrm{UT}$: heights (z coordinates) of the Tx and the Rx in m
- key names are upright, e.g. $\mathrm{A1}$; $\mathrm{B}_j$ stands for the key `B1`, `B2` or `B3`

### constant {#conf-pl-constant}

Constant loss. Keys: `A`.

$$\mathrm{PL} = \mathrm{A}, \qquad \sigma_\mathrm{SF} = \text{default}$$

### logdist {#conf-pl-logdist}

Log-distance law with a frequency term. Keys: `A`, `B`, `C`; optional `SF`.

$$\mathrm{PL} = \mathrm{A} \cdot \log_{10} d_3 + \mathrm{B} + \mathrm{C} \cdot \log_{10} f, \qquad \sigma_\mathrm{SF} = \mathrm{SF}$$

### logdist_simple {#conf-pl-logdist-simple}

Log-distance law without a frequency term. Keys: `A`, `B`.

$$\mathrm{PL} = \mathrm{A} \cdot \log_{10} d_3 + \mathrm{B}, \qquad \sigma_\mathrm{SF} = \text{default}$$

### winner_pathloss {#conf-pl-winner-pathloss}

WINNER II path-loss formula (WINNER II D1.1.2, eq. (4.23)). Keys: `A`, `B`, `C`, `X`; optional `SF`.

$$\mathrm{PL} = \mathrm{A} \cdot \log_{10} d_3 + \mathrm{B} + \mathrm{C} \cdot \log_{10}(f/5) + \mathrm{X}, \qquad \sigma_\mathrm{SF} = \mathrm{SF}$$

### winner_los {#conf-pl-winner-los}

WINNER+ LOS with breakpoint (WINNER+ D5.3, Table 4-1, frequency term $\log_{10} f$). The breakpoint is where the two lines without the $\mathrm{F}_j \cdot h_m$ terms cross (the loss is continuous for F1 = F2), not the breakpoint distance $d'_\mathrm{BP}$ of the WINNER+ table. Keys: `A1`, `A2`, `B1`, `B2`, `C1`, `C2`, `D1`, `D2`, `E1`, `E2`, `F1`, `F2`, `sig1`, `sig2`, with `A1` different from `A2`.

With $h_b = \max(h_\mathrm{BS}, 1.5)$, $h_m = \max(h_\mathrm{UT}, 1.5)$ and $j = 1, 2$:

$$G_j = \mathrm{B}_j + \mathrm{C}_j \cdot \log_{10} f + \mathrm{D}_j \cdot \log_{10} h_b + \mathrm{E}_j \cdot \log_{10} h_m, \qquad d_\mathrm{BP} = 10^{(G_2 - G_1)/(\mathrm{A1} - \mathrm{A2})}$$

$$\mathrm{PL} = \mathrm{A}_j \cdot \log_{10} d_2 + G_j + \mathrm{F}_j \cdot h_m, \quad \sigma_\mathrm{SF} = \mathrm{sig}_j, \quad j = 1 \text{ for } d_2 \le d_\mathrm{BP}, \text{ else } j = 2$$

### winner_nlos {#conf-pl-winner-nlos}

WINNER+ NLOS in three frequency bands (WINNER+ D5.3, Table 4-1 and clause 3.1.1.1): $j = 1$ below 1.5 GHz, $j = 2$ from 1.5 GHz to below 2 GHz, else $j = 3$. Keys: `A1`, `A2`, `A3`, `Ah1`, `Ah2`, `Ah3`, `B1`, `B2`, `B3`, `C1`, `C2`, `C3`, `D1`, `D2`, `D3`, `E1`, `E2`, `E3`, `F1`, `F2`, `F3`.

With $h_b$, $h_m$ as for `winner_los`:

$$\mathrm{PL} = (\mathrm{A}_j + \mathrm{Ah}_j \cdot \log_{10} h_b) \cdot \log_{10} d_2 + \mathrm{B}_j + \mathrm{C}_j \cdot \log_{10} f + \mathrm{D}_j \cdot \log_{10} h_b + \mathrm{E}_j \cdot \log_{10} h_m + \mathrm{F}_j \cdot h_m, \qquad \sigma_\mathrm{SF} = \text{default}$$

### dual_slope {#conf-pl-dual-slope}

TR 38.901 LOS with breakpoint (Table 7.4.1-1). Keys: `A1` (or `A`), `B`, `E`; optional `A2` = A1, `C` = 0, `D` = 0, `hE` = 0, `hE_rand` = 0, `sig1`, `sig2`.

With $h_b = \max(h_\mathrm{BS}, 1.1 \cdot \mathrm{hE}, 0.1)$, $h_m = \max(h_\mathrm{UT}, 1.1 \cdot \mathrm{hE}, 0.1)$ and $\mathrm{PL}_1(x) = \mathrm{A1} \cdot \log_{10} x + \mathrm{B} + \mathrm{C} \cdot \log_{10} f + \mathrm{D} \cdot x$:

$$d_\mathrm{BP} = \mathrm{E} \cdot f \cdot (h_b - \mathrm{hE})(h_m - \mathrm{hE}), \qquad d_\mathrm{BP3} = \sqrt{d_\mathrm{BP}^2 + (h_b - h_m)^2}$$

$$\mathrm{PL} = \begin{cases} \mathrm{PL}_1(d_3), \quad \sigma_\mathrm{SF} = \mathrm{sig1} & d_2 \le d_\mathrm{BP} \\ \mathrm{PL}_1(d_\mathrm{BP3}) + \mathrm{A2} \cdot \log_{10}(d_3 / d_\mathrm{BP3}), \quad \sigma_\mathrm{SF} = \mathrm{sig2} & \text{else} \end{cases}$$

With `hE_rand` not 0 and the input `rnd_he` of [path_loss](cpp_api.html#path_loss) given (the layout functions pass it), $\mathrm{hE}$ is the random environment height of TR 38.901 Table 7.4.1-1 note 1, one per link, and $h_m$ is at least $\mathrm{hE} + 0.1$ instead of $1.1 \cdot \mathrm{hE}$; without `rnd_he`, the key `hE` and the $1.1 \cdot \mathrm{hE}$ clamp are used. Above $h_\mathrm{UT}$ = 23 m, where the note ends, the height factor $((h_\mathrm{UT} - 13)/10)^{1.5}$ of $C(d_\mathrm{2D}, h_\mathrm{UT})$ is 1, its value at 23 m.

### tripple_slope {#conf-pl-tripple-slope}

LOS with two breakpoints. Keys: `A1` (or `A`), `B`, `E1` (or `E`); optional `A2` = A1, `A3` = A2, `C` = 0, `D` = 0, `E2` = E1, `hE1` = 0, `hE2` = 0, `sig1`, `sig2`, `sig3`. The keys `hE` and `hE_rand` are not read.

With $h_b = \max(h_\mathrm{BS}, 1.1 \cdot \mathrm{hE1}, 1.1 \cdot \mathrm{hE2}, 0.1)$, $h_m$ alike from $h_\mathrm{UT}$, $\mathrm{PL}_1$ as for `dual_slope` and $d_{\mathrm{BP}k3} = \sqrt{d_{\mathrm{BP}k}^2 + (h_b - h_m)^2}$:

$$d_\mathrm{BP2} = \mathrm{E2} \cdot f \cdot (h_b - \mathrm{hE2})(h_m - \mathrm{hE2}), \qquad d_\mathrm{BP1} = \min\big(\mathrm{E1} \cdot f \cdot (h_b - \mathrm{hE1})(h_m - \mathrm{hE1}),\ d_\mathrm{BP2}\big)$$

$$\mathrm{PL} = \begin{cases} \mathrm{PL}_1(d_3), \quad \sigma_\mathrm{SF} = \mathrm{sig1} & d_2 \le d_\mathrm{BP1} \\ \mathrm{PL}_1(d_\mathrm{BP13}) + \mathrm{A2} \cdot \log_{10}(d_3 / d_\mathrm{BP13}), \quad \sigma_\mathrm{SF} = \mathrm{sig2} & d_2 \le d_\mathrm{BP2} \\ \mathrm{PL}_1(d_\mathrm{BP13}) + \mathrm{A2} \cdot \log_{10}(d_\mathrm{BP23} / d_\mathrm{BP13}) + \mathrm{A3} \cdot \log_{10}(d_3 / d_\mathrm{BP23}), \quad \sigma_\mathrm{SF} = \mathrm{sig3} & \text{else} \end{cases}$$

### nlos {#conf-pl-nlos}

NLOS, at least the LOS loss (the NLOS form of TR 38.901 Table 7.4.1-1). Keys: `An`, `Bn`; optional `Cn`, `Dn`, `D1n`, `D2n`, `D3n`, `En`, `E1n`, `E2n`, `E3n`, `Fn`, `G1n` (all 0), `G2n` = 1, `LOSmax` = 1, `Ax`, `Bx`, `Cx` (all 0), `sig`. With `LOSmax` not 0, the keys of `dual_slope` without `sig1`, `sig2` are read as well, so `A1` (or `A`), `B` and `E` are required.

With $h_b = \max(h_\mathrm{BS}, 0.1)$ and $h_m = \max(h_\mathrm{UT}, 0.1)$:

$$\begin{aligned} \mathrm{PL}_\mathrm{n} = {} & \mathrm{An} \cdot \log_{10} d_3 + \mathrm{Bn} + \mathrm{Cn} \cdot \log_{10} f + \mathrm{Dn} \cdot \log_{10} h_b + \mathrm{D1n} \cdot \log_{10}(h_b)/h_b + \mathrm{D2n} \cdot \log_{10}(h_b)/h_b^2 + \mathrm{D3n} \cdot h_b \\ & + \mathrm{En} \cdot \log_{10} h_m + \mathrm{E1n} \cdot \log_{10}(h_m)/h_m + \mathrm{E2n} \cdot \log_{10}(h_m)/h_m^2 + \mathrm{E3n} \cdot h_m + \mathrm{Fn} \cdot \log_{10} h_b \cdot \log_{10} d_3 + \mathrm{G1n} \cdot \big(\log_{10}(\mathrm{G2n} \cdot h_m)\big)^2 \end{aligned}$$

$$\mathrm{PL} = \max\big(\mathrm{PL}_\mathrm{n},\ \mathrm{PL}_\mathrm{LOS},\ \mathrm{Ax} \cdot \log_{10} d_3 + \mathrm{Bx} + \mathrm{Cx} \cdot \log_{10} f\big), \qquad \sigma_\mathrm{SF} = \mathrm{sig}$$

$\mathrm{PL}_\mathrm{LOS}$ is the `dual_slope` loss of the same file, left out if `LOSmax` is 0; the last term is left out if none of `Ax`, `Bx`, `Cx` is set.

### satellite {#conf-pl-satellite}

Log-distance law with an elevation term and the zenith attenuation of atmospheric gases. Keys, all optional: `A` = 20, `B` = 32.45, `C` = 20, `D` = 0, `usePLa` = 1.

With $s = \min(h_\mathrm{BS} / d_3, 1)$:

$$\mathrm{PL} = \mathrm{A} \cdot \log_{10} d_3 + \mathrm{B} + \mathrm{C} \cdot \log_{10} f + \mathrm{D} \cdot \log_{10}(\arcsin s) + \mathrm{PL}_\mathrm{a} / s, \qquad \sigma_\mathrm{SF} = \text{default}$$

$\arcsin s$ is in rad. $s$ uses the absolute Tx height, so it is the sine of the elevation only for a UT at z = 0. $\mathrm{PL}_\mathrm{a}$ is the zenith attenuation by atmospheric gases (1 to 100 GHz, constant outside), 0 if `usePLa` is 0; $\mathrm{PL} = +\infty$ for $s \le 0$.

## In the APIs and in layouts {#conf-api}

[conf_file_read](cpp_api.html#conf_file_read) returns the content of a file as follows:

| File | C++ | MATLAB / Octave | Python |
| --- | --- | --- | --- |
| Scenario keys | `scenpar`, `std::unordered_map<std::string, double>` | `scenpar`, struct with one field per key | `scenpar`, dict |
| `PL_model` | `pl_model`, string | field `model` of `plpar` | entry `"model"` of `plpar` |
| Other `PL_` keys | `plpar`, `std::unordered_map<std::string, std::vector<double>>`, keys without the prefix | fields of `plpar` without the prefix, row vectors | entries of `plpar` without the prefix, 1D arrays |
| `ShortName` lines | `short_names`, `std::vector<std::string>` | `short_names`, cell array | `short_names`, list |

In a [layout CSV](formats.html#layout_csv) Tx file, the column `scenpar.<key>` (e.g. `scenpar.DS_VS`) sets one scenario key for the links of a site; it replaces the value of every conf file the links of the site use, in all propagation conditions. In the layout, these values are the member `scenpar_override` of the Tx nodes, one value per node, NaN for none.

## Notes {#conf-notes}

- Angles are elevations, not the zenith angles of the TR: `ES_D` and `ES_A` are the ZSD and ZSA with the same values, and the EoD offset is the negative of the ZOD offset.
- Frequencies in a conf file are in GHz, the carrier frequencies of the API functions in Hz.
- A misspelled key is no error: a scenario key is ignored, a `PL_` key is a coefficient that no model reads. A `scenpar.<key>` column with a misspelled key, or with `IO_state_lambda` or `O2I_d2D_in_max`, which the layout functions do not read, is an error of `layout_csv_read` and `layout.is_valid`.
