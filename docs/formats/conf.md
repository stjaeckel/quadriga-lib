# Scenario conf files

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/formats.html#conf

| Section | Topics |
| --- | --- |
| [Example](#conf-example) |  |
| [Syntax](#conf-syntax) |  |
| [Scenario keys](#conf-keys) | [LSP keys](#conf-lsp) |
| [Path-loss keys](#conf-path-loss) |  |
| [In the APIs and in layouts](#conf-api) |  |
| [Notes](#conf-notes) |  |

A scenario conf file holds the parameters of one scenario of the geometry-based stochastic model (GBSM) in one LOS and indoor state: the numeric scenario keys, the path-loss model with its coefficients, and optional short names. The scenario name is the file name without `.conf`. The library comes with 23 files for TR 38.901 v19.5.0, named `3GPP_38.901_v19_<scenario>_<state>` (e.g. `3GPP_38.901_v19_UMa_LOS`, `_NLOS`, `_LOS_O2I`, `_NLOS_O2I`; InH is `Indoor`, InF NLOS has one file per clutter type), in `data/config` of the source tree and in `share/quadriga-lib/config` of an installed package. [conf_file_read](../api/cpp/geometry-based-stochastic-model.md#conf_file_read) reads a file by its path, or a shipped file by its name or short name; [conf_file_list](../api/cpp/geometry-based-stochastic-model.md#conf_file_list) and the layout functions (`config_dirs`) search the caller's folders before the shipped one, so a user file of the same name replaces a shipped file.

Related functions:

- C++ [conf_file_read](../api/cpp/geometry-based-stochastic-model.md#conf_file_read), [conf_file_write](../api/cpp/geometry-based-stochastic-model.md#conf_file_write), [conf_file_list](../api/cpp/geometry-based-stochastic-model.md#conf_file_list), [scenpar_validate](../api/cpp/geometry-based-stochastic-model.md#scenpar_validate)
- MATLAB / Octave [conf_file_read](../api/mex/geometry-based-stochastic-model.md#conf_file_read), [conf_file_write](../api/mex/geometry-based-stochastic-model.md#conf_file_write), [conf_file_list](../api/mex/geometry-based-stochastic-model.md#conf_file_list), [scenpar_validate](../api/mex/geometry-based-stochastic-model.md#scenpar_validate)
- Python [conf_file_read](../api/python/geometry-based-stochastic-model.md#conf_file_read), [conf_file_write](../api/python/geometry-based-stochastic-model.md#conf_file_write), [conf_file_list](../api/python/geometry-based-stochastic-model.md#conf_file_list), [scenpar_validate](../api/python/geometry-based-stochastic-model.md#scenpar_validate)

<a id="conf-example"></a>
## Example

Lines of `3GPP_38.901_v19_UMa_LOS.conf`:

```text
% Config file for scenario "3GPP_38.901_v19_UMa_LOS"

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

The DS lines give the mean `-7.067 - 0.0794·lg(fc)` and the standard deviation `0.57 + 0.026·lg(fc)` of lg(DS/1 s), with fc in GHz and at least 6 GHz, as in TR 38.901 v19.5.0 Table 7.5-6. The other keys have their default, e.g. `DS_omega = 0`.

<a id="conf-syntax"></a>
## Syntax

- One assignment `Key = value` per line; `%` starts a comment that runs to the end of the line; blank lines are skipped. LF or CRLF line ends; a UTF-8 byte order mark at the start is skipped.
- Keys are case-sensitive names of `A-Z`, `a-z`, `0-9` and `_`. The order of the lines does not matter; a key stated more than once has its last value.
- Values by kind of key:
  - the [scenario keys](#conf-keys): one number each
  - `PL_model`: one name; the other `PL_` keys: one or more numbers separated by white space (see [Path-loss keys](#conf-path-loss))
  - `ShortName`: one name, an alias of the scenario; the line can occur several times, each time with another value
- Numbers are decimal with an optional sign, decimal point and exponent (`-6.28`, `.5`, `6.2e-07`) and do not depend on the locale; `Inf`, `+Inf` and `-Inf` in any case. `NaN` and numbers beyond the range of a double are errors.
- Any other key is ignored, and its value is not examined; this includes QuaDRiGa's `GR_epsilon` (the complex ground permittivity comes from [lsp_generate](../api/cpp/geometry-based-stochastic-model.md#lsp_generate)). The line `SubpathMethod = legacy` of QuaDRiGa's files is accepted and ignored; another value of `SubpathMethod` is an error.

<a id="conf-keys"></a>
## Scenario keys

There are 171 scenario keys: the 138 keys of QuaDRiGa and 33 keys for TR 38.901 v19.5.0, which have no effect at their default of 0. A key that is not in a file has its default. The comments of the shipped files give the meaning and unit of each key; [conf_file_write](../api/cpp/geometry-based-stochastic-model.md#conf_file_write) with `write_defaults = true` writes all keys with their defaults and these comments. The value ranges are listed in [scenpar_validate](../api/cpp/geometry-based-stochastic-model.md#scenpar_validate).

| Group | Keys | Count | What they set |
| --- | --- | ---: | --- |
| LSP statistics | `<LSP>_<suffix>`, see [below](#conf-lsp) | 91 | mean, standard deviation and decorrelation distance of the 8 large-scale parameters (LSPs) |
| LSP terms | `ES_D_mu_A`, `ES_D_mu_B`, `ES_D_mu_C`, `ES_D_mu_D`, `ES_D_mu_min`, `DS_VS`, `DS_VS_a`, `DS_VS_b`, `LSP_fc_min` | 9 | distance and height terms and lower limit of the ESD mean (TR 38.901 Tables 7.5-7 to 7.5-12), the hall term of the InF DS (Table 7.5-6 Part-3), the lower limit of the frequency; formulas in [lsp_generate](../api/cpp/geometry-based-stochastic-model.md#lsp_generate) |
| Correlations | `asD_ds`, `asA_ds`, `asA_sf`, `asD_sf`, `ds_sf`, `asD_asA`, `asD_kf`, `asA_kf`, `ds_kf`, `sf_kf`, `esD_ds`, `esA_ds`, `esA_sf`, `esD_sf`, `esD_esA`, `esD_asD`, `esD_asA`, `esA_asD`, `esA_asA`, `esD_kf`, `esA_kf`, `xpr_ds`, `xpr_kf`, `xpr_sf`, `xpr_asd`, `xpr_asa`, `xpr_esd`, `xpr_esa` | 28 | cross-correlation of each pair of LSPs, named by the two LSPs; the 8 × 8 matrix must be positive definite |
| Clusters and rays | `NumClusters`, `NumClusters_min`, `NumSubPaths`, `r_DS`, `LNS_ksi` | 5 | number of clusters including the LOS cluster and its lower end, rays per cluster, delay scaling, per-cluster shadowing |
| Per-cluster spreads | `PerCluster*` | 9 | delay and angular spreads within a cluster, with the frequency terms of the cluster DS |
| EoD offset | `EoD_offset_*` | 9 | elevation offset of the departure angles (TR 38.901 Tables 7.5-7 to 7.5-12), see [lsp_generate](../api/cpp/geometry-based-stochastic-model.md#lsp_generate) |
| Absolute TOA | `absTOA_*` | 4 | absolute time of arrival offset (TR 38.901 clause 7.6.9) |
| States and spatial consistency | `SC_lambda`, `LOS_state_lambda`, `IO_state_lambda`, `O2I_d2D_in_max` | 4 | decorrelation distances of the clusters and rays and of the LOS and indoor states (TR 38.901 Table 7.6.3.1-2), largest indoor distance; the layout functions do not read `IO_state_lambda` and `O2I_d2D_in_max` |
| Other model parts | `GR_enabled`, `PolVar_sigma`, `NF_*`, `SNS_*`, `LOS_scatter_radius` | 12 | ground reflection (TR 38.901 clause 7.6.8), polarization power variability (clause 7.6.16); the near field (clause 7.6.13), the spatial non-stationarity (clause 7.6.14.1) and `LOS_scatter_radius` are not used in this version |

<a id="conf-lsp"></a>
### LSP keys

The 91 LSP keys are a prefix for the LSP and a suffix for the term. The prefixes are `DS` (delay spread, lg of s), `KF` (Ricean K-factor, dB), `SF` (shadow fading, dB), `AS_D`, `AS_A`, `ES_D`, `ES_A` (azimuth and elevation spreads of departure and arrival, lg of deg) and `XPR` (cross-polarization ratio, dB). SF has the mean 0 and no keys of the mean, so it has 7 keys, the other LSPs 12.

| Suffix | Term | Unit |
| --- | --- | --- |
| `_mu` | mean: constant | of the LSP |
| `_gamma` | mean: frequency dependence | per lg(GHz) |
| `_epsilon` | mean: 2D distance dependence | per lg(m) |
| `_zeta` | mean: BS height dependence | per lg(m) |
| `_alpha` | mean: elevation dependence | per lg(rad) |
| `_sigma` | standard deviation: constant | of the LSP |
| `_delta` | standard deviation: frequency dependence | per lg(GHz) |
| `_kappa` | standard deviation: 2D distance dependence | per lg(m) |
| `_tau` | standard deviation: BS height dependence | per lg(m) |
| `_beta` | standard deviation: elevation dependence | per lg(rad) |
| `_omega` | frequency offset of both frequency terms | GHz |
| `_lambda` | decorrelation distance | m |

For an LSP with the prefix X, the mean and the standard deviation in its log domain (lg for DS and the spreads, dB for KF, SF and XPR) are

$$\mu = \text{X\_mu} + \text{X\_gamma} \cdot \lg(\text{X\_omega} + f) + \text{X\_epsilon} \cdot \lg d + \text{X\_zeta} \cdot \lg h + \text{X\_alpha} \cdot \lg a$$

$$\sigma = \max\big(0,\ \max(0,\ \text{X\_sigma} + \text{X\_delta} \cdot \lg(\text{X\_omega} + f)) + \text{X\_kappa} \cdot \lg d + \text{X\_tau} \cdot \lg h + \text{X\_beta} \cdot \lg a\big)$$

with the frequency $f$ in GHz, at least `LSP_fc_min`, the 2D distance $d$ and the BS height $h$ in m, and the elevation $a = \arctan(h/d)$ in rad. TR 38.901 Table 7.5-6 gives the means and standard deviations in the form $A + B \cdot \lg(f)$ or $A + B \cdot \lg(1 + f)$: `X_mu` (or `X_sigma`) is $A$, `X_gamma` (or `X_delta`) is $B$, and `X_omega` is 0 or 1; its notes that use a frequency of at least 6 GHz (UMa, InH) or 2 GHz (UMi) are `LSP_fc_min`. [lsp_generate](../api/cpp/geometry-based-stochastic-model.md#lsp_generate) adds the LSP terms of the table above and draws the LSPs.

<a id="conf-path-loss"></a>
## Path-loss keys

`PL_model` names one of the path-loss models of [path_loss](../api/cpp/geometry-based-stochastic-model.md#path_loss) (e.g. `dual_slope`); the other `PL_` keys are its coefficients, e.g. `PL_A1`. [path_loss](../api/cpp/geometry-based-stochastic-model.md#path_loss) lists the models with the keys each one reads and their defaults; keys a model does not read are ignored. A file without `PL_model` has no path loss.

<a id="conf-api"></a>
## In the APIs and in layouts

[conf_file_read](../api/cpp/geometry-based-stochastic-model.md#conf_file_read) returns the content of a file as follows:

| File | C++ | MATLAB / Octave | Python |
| --- | --- | --- | --- |
| Scenario keys | `scenpar`, `std::unordered_map<std::string, double>` | `scenpar`, struct with one field per key | `scenpar`, dict |
| `PL_model` | `pl_model`, string | field `model` of `plpar` | entry `"model"` of `plpar` |
| Other `PL_` keys | `plpar`, `std::unordered_map<std::string, std::vector<double>>`, keys without the prefix | fields of `plpar` without the prefix, row vectors | entries of `plpar` without the prefix, 1D arrays |
| `ShortName` lines | `short_names`, `std::vector<std::string>` | `short_names`, cell array | `short_names`, list |

In a [layout CSV](layout_csv.md) Tx file, the column `scenpar.<key>` (e.g. `scenpar.DS_VS`) sets one scenario key for the links of a site; it replaces the value of every conf file the links of the site use, in all LOS and indoor states. In the layout, these values are the member `scenpar_override` of the Tx nodes, one value per node, NaN for none.

<a id="conf-notes"></a>
## Notes

- Angles are elevations, not the zenith angles of the TR: `ES_D` and `ES_A` are the ZSD and ZSA with the same values, and the EoD offset is the negative of the ZOD offset.
- Frequencies in a conf file are in GHz, the carrier frequencies of the API functions in Hz.
- A misspelled key is no error: a scenario key is ignored (`conf_file_read` lists it in `ignored_keys`), a `PL_` key is a coefficient that no model reads. A misspelled `scenpar.<key>` column is reported only when the channels are computed.
