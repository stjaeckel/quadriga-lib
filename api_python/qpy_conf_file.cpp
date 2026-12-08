// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# conf_file_list
List the scenarios defined by the conf files in a set of directories

- Lists the scenarios that [[conf_file_read]] can load: the [scenario conf files](formats.html#conf) in the given
  directories and, with the flag `"shipped"`, those that come with the library, each with its short names (flag
  `"shortnames"`)
- A file found in an earlier directory hides one of the same name in a later directory or in the shipped folder, so a
  local folder can override shared or shipped files

## Usage:
```
scenarios, file_names, file_dirs = quadriga_lib.gbsm.conf_file_list( dirs, *, flags )
```

## Inputs:
- **`dirs`** — Directories, searched in this order; one path or a list or tuple of paths, each a str,
  bytes or path-like object (e.g. `pathlib.Path`); can be an empty list or `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["shortnames", "shipped"]`; a given list replaces the default list
  - `"shortnames"`: read the files and add their short names; without it, list the files only, which is faster
  - `"shipped"`: search the folder of the shipped conf files after `dirs`; without it, only `dirs`

## Outputs:
- **`scenarios`** — Scenario names and short names; list of str; length `n_scen`
- **`file_names`** — File name including `.conf` for each entry; list of str; length `n_scen`
- **`file_dirs`** — Directory of the file for each entry, exactly as given in `dirs` (a path-like object
  converted with `os.fspath`), or the absolute path of the shipped folder; list of str; length `n_scen`

## Notes:
- **Files**: the regular files and symbolic links to regular files named `<scenario>.conf` (case-sensitive, non-empty
  scenario name), not recursive: the directories in the given order, the files of one directory in byte-wise sorted
  order of their names
- **Shipped files** (`"shipped"`): their folder is searched last, by the same rules, so a file in `dirs` overrides the
  shipped file of the same name. A short name of a shipped file that equals a file name or short name found in `dirs` is
  skipped (the user's entry wins; [[conf_file_read]] still reads the shipped file by that name)
- **Short names** (`"shortnames"`): every line `ShortName = name` that is not a comment adds an entry right after its
  file, unless the name is that of its own file (as in a copy of a shipped file saved under its short name); other lines
  are not examined
- **Errors**: raises `RuntimeError` if a short name that is not skipped equals an earlier entry, if a file name equals
  an earlier short name, if a `ShortName` value is not one name, or if a listed file cannot be opened
- **Directories**: one that does not exist, is not a directory or cannot be listed is skipped; an empty string `""` is
  the current directory

## See also:
- [[conf_file_read]] (read one of the files)
MD!*/

py::tuple conf_file_list(py::handle dirs,
                         py::handle flags)
{
    // Read inputs; one path (str, bytes, os.PathLike) is one directory, also when it is empty (= current directory)
    std::vector<std::string> dirs_v;
    std::string path;
    if (qd_python_try_path(dirs, path))
        dirs_v.push_back(path);
    else if (py::isinstance<py::list>(dirs) || py::isinstance<py::tuple>(dirs))
        for (py::handle entry : py::reinterpret_borrow<py::sequence>(dirs))
        {
            if (!qd_python_try_path(entry, path))
                throw std::invalid_argument("Input 'dirs' must be a path, a list or tuple of paths, or None.");
            dirs_v.push_back(path);
        }
    else if (!dirs.is_none())
        throw std::invalid_argument("Input 'dirs' must be a path, a list or tuple of paths, or None.");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"shortnames", "shipped"}, "flags");
    flags_l.check({"shortnames", "shipped"}); // qd_conf_file_list takes the options as values

    std::vector<std::string> file_names, file_dirs;

    const std::string shipped_dir = flags_l.has("shipped") ? qd_python_conf_dir() : std::string();
    const auto scenarios = qd_conf_file_list(dirs_v, &file_names, &file_dirs, flags_l.has("shortnames"), shipped_dir);

    auto scenarios_py = qd_python_copy2list(scenarios);
    auto file_names_py = qd_python_copy2list(file_names);
    auto file_dirs_py = qd_python_copy2list(file_dirs);

    return py::make_tuple(scenarios_py, file_names_py, file_dirs_py);
}

/*!SECTION_DESC
All functions of this section are in the submodule `quadriga_lib.gbsm`: `ssf_rays` is called as
`quadriga_lib.gbsm.ssf_rays`, `gbsm.draw` as `quadriga_lib.gbsm.draw`.<br><br>

A **geometry-based stochastic model** (GBSM) generates channels from the statistics of a type of environment, the
*scenario* (e.g. urban macro-cell without line of sight), instead of from the geometry of one site. The functions of
this section implement 3GPP TR 38.901 clause 7.5 steps 2 to 11 (LOS probability, path loss, O2I penetration loss,
large-scale parameters, clusters, rays and the channel coefficients with the antennas), with the spatial consistency of
clause 7.6.3 and further components of clause 7.6.<br><br>

Most users get GBSM channels through [[channel.tr38901]] or the layout functions ([[get_channels_layout]],
[[generate_rays]]), which run these steps for a whole network. The functions of this section are the building blocks:
for own pipelines, for checks against the TR, or to inspect and edit intermediate results.<br><br>

**Main objects**:

- **Scenario parameters** `scenpar`: the statistics of a scenario as a dict of numeric keys, with its path-loss dict
  `plpar`, read from a conf file by [[conf_file_read]]
- **Random sets**: spatially correlated random values for the LSPs, clusters and rays, so that nearby links get similar
  channels ([[gbsm.init]], [[gbsm.draw]])
- **Large-scale parameters** (LSPs) per link and frequency: delay and angular spreads, K-factor, shadow fading, XPR
  ([[lsp_generate]])
- **Clusters** per link: the LOS path, the ground reflection and the NLOS clusters, each with delay, power and angles
  ([[ssf_clusters]])
- **Rays** of one link in a ray dict ([[gbsm_rays]], from [[ssf_rays]]); with the antennas they give the channel
  ([[gbsm.single_link_channel]])

**Scenarios.** A scenario is read from a [scenario conf file](formats.html#conf), which describes the format, the
shipped files and the keys: a dict of numeric keys (`scenpar`), a path-loss dict (`plpar`: the entry `model` and the
model parameters) and optional short names. The module finds the folder of the shipped files at run time (for pip below
`sys.prefix` or the user base), also after the installation was moved. Every function that takes `scenpar` accepts the
dict of [[conf_file_read]] or [[scenpar_validate]] or any subset of its keys (`None` = all defaults), completes a copy
with the defaults of missing keys and validates it with [[scenpar_validate]], whose messages pass through, also for keys
the function does not use. A key `SubpathMethod` (QuaDRiGa's structs) must be `"legacy"`. Invalid input raises
`ValueError`, a problem with a file's access or content `RuntimeError`.<br><br>

**Workflow** for one drop of a set of links:

1. [[conf_file_read]]: the scenarios, one per LOS and indoor state
2. Per link, by the caller with own SOS generators ([[sos.init]], [[sos.rand]], [[sos.randn]]): the indoor
   state, a Uniform(0,1) value at the decorrelation distance `IO_state_lambda` of the O2I files below an indoor ratio
   of the caller's choice (e.g. TR 38.901 Table 7.2-1), and for indoor UTs [[o2i_loss]] (`loss_dB`, `d2d_in`); then the
   LOS state, a Uniform(0,1) value at `LOS_state_lambda` of the NLOS file below `p_los` of [[los_probability]] at
   `d2d_out = max(d2D - d2d_in, 0)`. The caller chooses the `los_probability` model and the `o2i_loss` models and
   weights (TR 38.901 Tables 7.4.2-1, 7.4.3-2). The states assign each link to a scenario and give the `o2i` flags of
   [[ssf_clusters]]; steps 3 to 6 run per scenario
3. Per BS site and scenario, once, with one seed for all sets: [[gbsm.init]] of the random sets in the table
   below, with the rotation of each set (passed on to step 4); `"lsf"` with the link positions for the bias removal
4. [[gbsm.draw]] of each set at the links (the shared `"ray"` set with `center_freq`, the list later passed to
   [[ssf_rays]]); [[path_loss]] (`pl_dB`, `sf_sigma_dB`; column 10 of the `"lsf"` set as `rnd_he`); [[lsp_generate]]
   with `sf_sigma_dB` (`lsp`, `abs_toa`, `gr_eps`, `eod_offset_deg`, `lsp_mu`, `lsp_sigma` for step 5)
5. [[ssf_clusters]] (`n_cluster` is the caller's choice) and [[ssf_rays]] (one ray dict per link), called as in the
   table below
6. Per link and segment: [[ssf_scatterers]] if the mobility is `drift`; then [[gbsm.single_link_channel]] with the
   link gain (see Terms) as `link_gain_dB` (TR methods: once per ray dict, which holds one frequency; `"quadriga"`:
   once per `i_freq`), or [[ssf_paths]] for other channel functions

| Method | Random sets (`set_id`) | Calls in step 5 |
| --- | --- | --- |
| `"38.901"` | `"lsf"`; `"cluster"` -1 and one per frequency; `"ray"` one per frequency | per frequency `k`: [[ssf_clusters]] and [[ssf_rays]] (`i_freq = 0`) with frequency `k` of all per-frequency inputs, frequency axis kept (`lsp[:, k:k+1]`, likewise `center_freq`, `lsp_mu`, `lsp_sigma`, `eod_offset_deg`, `gr_eps`), and the sets of frequency `k` (`rnd_freq`, `rnd_ray`) as [[gbsm.draw]] returns them |
| `"38.901_MF"` | as `"38.901"` | [[lsp_generate]] at the anchor frequency with the same `rnd` gives `lsp_anchor`; [[ssf_clusters]] once; [[ssf_rays]] per frequency `k` with `i_freq = k` |
| `"38.901_LB"`, `"38.901_MF_LB"` | as `"38.901"` | as `"38.901"` and `"38.901_MF"`; the ray model of TR 38.901 clause 7.6.2.2 (table in [[ssf_rays]]), `NumSubPaths` rays per cluster |
| `"quadriga"` | `"lsf"`; `"cluster"` -1; `"ray"` -1 | [[ssf_clusters]] and [[ssf_rays]] once for all frequencies |

For moved positions, evaluate [[gbsm.draw]] (`"lsf"`), [[path_loss]], [[lsp_generate]] and for indoor UTs [[o2i_loss]]
again with the same SOS phases: they give the link gain (see Terms) and `kf_ratio` = KF(position) / KF(drop) from
slice 1 of `lsp`. Ray dicts can also come from path data, with [[gbsm.rays_from_paths]] (e.g. of [[qrt_file_read]]), or
be filled directly (keys in [[gbsm_rays]]); continue with step 6.<br><br>

**Terms**, with the TR 38.901 names where they exist; QuaDRiGa names are marked:

- **Scenario**: type of environment with its statistics: numeric keys `scenpar`, path-loss model, short names (one conf
  file)
- **Link**: one Tx-Rx pair of a batch (column `l` of `rx_pos`)
- **Drop**: one realization of LSPs, clusters and rays at the link positions; the positions the ray data refer to
- **Cluster**: one of the N NLOS clusters of a link: delay, power, angles (TR 38.901 clause 7.5 steps 5 to 7)
- **Slot**: index in the [[ssf_clusters]] outputs: 0 LOS, 1 GR (ground reflection, if enabled), then the N clusters
- **Sub-cluster**: one of the three parts of a split cluster (step 11, Table 7.5-5)
- **Ray**: one of the `NumSubPaths` rays of a cluster, or the LOS or GR ray (QuaDRiGa: sub-path)
- **Kept ray**: a LOS or GR ray, or an NLOS ray with power > 0 at some frequency (at `i_freq` in
  [[gbsm.single_link_channel]])
- **Path**: a propagation path as [[channel.spherical]] and [[channel.planar]] take it and QRT files store it;
  [[ssf_paths]] makes one per kept ray (QuaDRiGa also says path for a cluster)
- **Tap**: rays summed in one output tap: the LOS ray, the GR ray, a sub-cluster (TR methods) or a cluster
  (`"quadriga"`)
- **Snapshot**: one Tx and Rx position and orientation at which coefficients are computed (QuaDRiGa)
- **Segment**: the snapshots of one drop over which the ray data are kept (QuaDRiGa)
- **Mobility**: how the paths follow moved ends within a segment: `"phase"` (plane waves; the phase of each ray turns,
  delays and angles stay fixed) or `"drift"` (spherical waves; the scatterers stay fixed, delays and angles follow the
  ends; QuaDRiGa drifting). Default: `"phase"` for the TR methods, `"drift"` for `"quadriga"`; how far an end may move:
  [[ssf_paths]]
- **Scatterer**: first-bounce (FBS) and last-bounce (LBS) interaction point of a ray; one point for LOS (direct line)
  and GR (ground) (QuaDRiGa)
- **Coefficient power**: power of a ray without link gain and oxygen loss (key `power` of the ray dict): the powers of
  TR 38.901 eq. (7.5-30) split over the rays, GR as [[ssf_clusters]] sets it; for data from paths the path gain
- **Path gain**: linear power gain of a path including link gain and oxygen loss
- **Link gain**: `-pl_dB - loss_dB + 10·lg(SF)` in dB of a link at a position and frequency (`link_gain_dB`), with
  `pl_dB` of [[path_loss]], `loss_dB` of [[o2i_loss]] (0 outdoors) and SF the linear shadow fading, slice 2 of `lsp`
- **Random set**: the spatially correlated random values of one `set_type` and `set_id` (table in [[gbsm.draw]])
- **Generator**: one spatially correlated random field, a [sum-of-sinusoids
  (SOS)](python_api.html#sec-sum-of-sinusoids-random-number-generator) generator; one column of a random set
- **SOS phases**: the random phases of the sinusoids of the generators of a random set (`phase`); evaluated at
  positions, they give its random values. "Phase" alone is the phase of a coefficient or ray
- **Block**: the generators of one random quantity in a set

**Model properties**:

- **Close UTs**: UTs closer than `SC_lambda` get correlated clusters and rays (TR 38.901 clause 7.6.3.1). In `"38.901"`
  and `"38.901_MF"`, the tap fading of separately dropped UTs then stays correlated over metres instead of a few
  wavelengths (tap-power correlation 0.5 at about 0.3·`SC_lambda`, 0.1 at 0.8·`SC_lambda`); `"quadriga"` and the `_LB`
  methods, whose ray delays change over about 1.6·c·c_DS/c_ASA, avoid this from about two wavelengths on (with the
  preset `Exp256`, nearer UTs decorrelate faster than a moved UT)
- **Separate drops and motion**: in all methods, the cluster delays and angles of separately dropped UTs change faster
  than for a moved UT, so their single-frequency channel and Doppler are wrong at small distances: for close UTs, drop
  once and move them with [[ssf_paths]] or [[gbsm.single_link_channel]]
- **Several bands**: `"quadriga"` uses one ray set, so the fading is correlated across bands; the TR methods draw
  coupling, XPR and phases per frequency (the `_LB` methods also the ray offsets and delays), so it is independent, also
  with `"38.901_MF"`, which keeps the delays and angles
- **Path phase**: the coefficients of all paths include the phase −2π·`path_length`/λ. TR 38.901 eq. (7.5-22) has no
  such phase for NLOS rays, so the single-frequency channels of nearby, separately dropped UTs are less correlated than
  in the TR. For metric 6 of Table 7.8-5 (TR methods), use the flags `"rays"` and `"phase"` of
  [[gbsm.single_link_channel]], and multiply only the coefficients of the NLOS paths (`path_type` 2) by
  exp(+j·2π·`path_length`/λ) before summing the paths. Taps have no `path_length`, and in mobility `"drift"` the factor
  would also remove the Doppler shift of a moving UT. With the UT orientation of Table 7.8-2 (β = 90°, random headings),
  the correlation stays low also with this factor

**Conventions.** `N = NumClusters - 1` is the number of NLOS clusters: `NumClusters` counts the LOS slot, as in
QuaDRiGa. Positions are in m; in the batch functions one column (x, y, z) per link: `rx_pos` is `(3, n_link)` (empty: no
links), `tx_pos` is `(3,)` (one Tx for all links) or `(3, n_link)`; heights are the z coordinates. The one-link
functions take a position as a `(3,)` array, and [[gbsm.single_link_channel]] one column per snapshot; scatterer
positions are `(3, n)`. Angles are elevations, not TR zenith angles (EOD, EOA, ESD for ZOD, ZOA, ZSD; also in the
conf-file keys): in rad in the GCS, azimuth in [-pi, pi), elevation in [-pi/2, pi/2] with +pi/2 up. Path types: 0 LOS,
1 GR, 2 NLOS. Tap index: rays with equal index form one tap; [[ssf_rays]] gives 3·slot + i, with i the sub-cluster (0,
1, 2) of a split cluster and 0 otherwise: LOS 0, GR 3 if enabled, NLOS cluster `n` (from 0) 3·(1 + G + n) + i with G =
1 if GR is enabled (without GR the first cluster has 3). Defaults follow TR 38.901 except two deliberate library
choices: the SOS preset `Comb256` with bias removal ([[gbsm.init]], [[gbsm.draw]]) and `method = "quadriga"` of
[[gbsm.rays_from_paths]]; QuaDRiGa variants are options. Units: frequencies in Hz, path loss in dB, DS in s, KF, SF and
XPR as linear power ratios, spreads and `_deg` offsets in degrees; conf-file keys and `scenpar` keys have the units of
the file comments (e.g. `PerClusterDS` in ns).
SECTION_DESC!*/

/*!SECTION_DESC
# gbsm_rays
Ray dict

- Holds the rays of one link at one drop, without antennas: per ray the delay, power, departure and arrival angles and
  polarization, with the Tx and Rx positions the data refer to. [[gbsm.single_link_channel]] turns it into channel
  coefficients with the antennas, [[ssf_paths]] into paths at moved positions
- Written by [[ssf_rays]] (from the clusters of a scenario) or by [[gbsm.rays_from_paths]] (from path data, e.g. of a
  ray tracer); [[ssf_scatterers]] adds the scatterer positions that the mobility `"drift"` needs. [[ssf_rays]] returns
  a list with one dict per link, [[generate_rays]] a list with one list of dicts per link (one dict per frequency
  object)

| Key | Type, shape | Meaning | Set by |
| --- | --- | --- | --- |
| `method` | str | Model that made the rays: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; sets the GR power law and the default mobility | all |
| `tx_pos`, `rx_pos` | float, `(3,)` | Tx and Rx position in [m] the ray data refer to | all |
| `center_freq` | float, `(n_freq,)` | Carrier frequencies in [Hz] | all |
| `delay` | float, `(n_ray,)` | Delays in [s] relative to the direct path, whose delay is the Tx-Rx distance / c | all |
| `power` | float, `(n_ray, n_freq)` | Ray powers (linear) without the link gain; for data from paths the path gain | all |
| `aod`, `eod`, `aoa`, `eoa` | float, `(n_ray,)` | Departure and arrival azimuth and elevation in [rad], GCS | all |
| `polmat` | float, `(8, n_ray, n_freq)` | Polarization transfer (Jones) matrix of each ray including its initial phase: the 2×2 matrix in column-major order with real and imaginary parts interleaved, ReVV, ImVV, ReHV, ImHV, ReVH, ImVH, ReHH, ImHH (first letter Rx, second Tx; V = θ, H = φ) | all |
| `path_type` | uint32, `(n_ray,)` | 0 = LOS, 1 = GR (ground reflection), 2 = NLOS | all |
| `tap` | uint32, `(n_ray,)` | Tap index; the rays with equal index are summed into one tap | all |
| `gr_eps` | complex, `(n_freq,)` or empty | Complex relative permittivity of the ground, imaginary part >= 0; needed only where a GR ray is recomputed (mobility `"drift"` with moved ends) | [[ssf_rays]], [[gbsm.rays_from_paths]] |
| `fbs_pos`, `lbs_pos` | float, `(3, n_ray)` or empty | First- and last-bounce scatterer of each ray in [m]; needed by the mobility `"drift"` | [[ssf_scatterers]], [[gbsm.rays_from_paths]] |
| `fallback` | uint32, `(n_ray,)` or empty | 1 where [[ssf_scatterers]] found no scatterers at least `d_min` from both ends that fit the delay; the ray then has its scatterers at `d_min` and a longer path than `delay` says | [[ssf_scatterers]] |
| `vis_region` | float, `(4, n_ray, n_freq)` or empty | Visibility region at the Tx array (TR 38.901 clause 7.6.14.1.3): only the elements in a rectangle at one corner of the array see the ray. Rows: azimuth in [rad] (GCS) that points to the visible horizontal side; visible vertical side (+1 upper, -1 lower); width a/W and height b/H of the rectangle as parts of the array. a/W = b/H = 1 or empty: the whole array sees the ray | [[ssf_rays]] (flag `"sns"`) |

- **Inputs and outputs**: on output all keys are present, empty where not set. As input, the keys set by all are
  required and the others may be missing (then empty); integer keys accept any real dtype. Unknown keys raise
  `ValueError` unless `strict` is `False` (argument of the call or key of the dict; see [General usage
  notes](python_api.html#sec-general-usage-notes))
- **How far an end can move**: [[ssf_scatterers]] returns the validity scales `b_med` and `b_eff` of a dict, which give
  the distance an end can move from the ray-data position before the mobility model gets inaccurate (see [[ssf_paths]])
- **Scatterers**: a dict has scatterers when `fbs_pos` has `n_ray` columns (a dict with no rays counts as having
  them). [[ssf_scatterers]] overwrites given scatterers, so solve rays without scatterers separately and concatenate
  the arrays
- **Rays from another source** take tap indices the dict does not use; at most one LOS and one GR ray and one
  `method` for all rays
- **Extreme inputs**: extreme but finite inputs (e.g. an XPR of 1000 dB, `kf_ratio` or positions near the range of
  float) can give non-finite keys or outputs; the error message of the function that reads the dict then names the
  key, not the input
SECTION_DESC!*/

/*!MD
# conf_file_read
Read and validate a QuaDRiGa scenario configuration file

- A scenario, e.g. urban macro-cell without line of sight, is described by a [scenario conf file](formats.html#conf):
  its statistics as numeric keys, the path-loss model with its parameters, and short names. Reading it is the first step
  of a GBSM simulation
- The TR 38.901 scenarios ship with the library and are found by name, e.g. `"UMa_NLOS"` ([[conf_file_list]] lists
  them); other files are read by their path
- Returns the numeric keys (`scenpar`), which the other functions of this section take, and the path-loss model and
  parameters (`plpar`) for [[path_loss]]

## Usage:
```
scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys = \
    quadriga_lib.gbsm.conf_file_read( fn, *, flags )
```

## Inputs:
- **`fn`** — Path to the conf file, or the name or short name of a shipped scenario (see [[conf_file_list]]) if it
  does not end in `.conf` and contains no `/` or `\`; a file without the extension is read by its path, e.g.
  `./name`. The short name of a shipped file is its file name without `3GPP_38.901_v19_` and `.conf`, e.g. `UMa_NLOS`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["validate"]`; a given list replaces the default list
  - `"validate"`: apply the value checks of [[scenpar_validate]]; without it, only the line grammar is checked

## Outputs:
- **`scenpar`** — Scenario parameters; dict with all scenario keys as floats in the canonical order of
  [[scenpar_validate]]
- **`plpar`** — Path-loss parameters; dict with the entry `model` (str, only if the file states
  `PL_model`) first, then one entry per `PL_` key in file order, named without the prefix `PL_`; each
  is a 1D array with one or more values; `{}` if the file has no `PL_` key
- **`lsp_xcorr`** — LSP cross-correlation matrix; symmetric with unit diagonal; order of rows and
  columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` is no error here, but [[lsp_generate]]
  raises `ValueError` for the scenario; bool
- **`short_names`** — Values of all `ShortName` lines in file order; list of str
- **`ignored_keys`** — Unknown keys, each once, in the order of their first occurrence; list of str

## Notes:
- **Errors**: raises `RuntimeError` if the file cannot be opened or is a directory, and with file name and line number
  for a line that does not follow the [conf file syntax](formats.html#conf-syntax) or, with the flag `"validate"`, for a
  value that fails [[scenpar_validate]]; `ValueError` if `fn` is a name (see Inputs) that is not a shipped scenario
- **Outputs differ from C++**: the path-loss model `pl_model` is the key `model` of `plpar`, the C++ outputs
  `key_order` and `pl_order` set the order of the keys, and `lsp_xcorr_pd` is called `lsp_xcorr_chk`

## See also:
- [[scenpar_validate]] (value checks and defaults)
- [[conf_file_list]] (find the conf files in a set of directories)
- [[conf_file_write]] (write a conf file)
MD!*/

py::tuple conf_file_read(const py::handle &fn,
                         py::handle flags)
{
    const std::string fn_s = qd_python_path(fn, "fn");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"validate"}, "flags");

    std::unordered_map<std::string, std::vector<double>> plpar;
    std::string pl_model;
    std::vector<std::string> key_order, pl_order, short_names, ignored_keys;
    arma::mat lsp_xcorr;

    auto lsp_xcorr_py = qd_python_init_output((arma::uword)8, (arma::uword)8, &lsp_xcorr);

    bool lsp_xcorr_chk = false;
    const auto scenpar = quadriga_lib::conf_file_read(qd_conf_file_path(fn_s, qd_python_conf_dir), &pl_model, &plpar,
                                                      &lsp_xcorr, &lsp_xcorr_chk, &key_order, &pl_order, &short_names,
                                                      &ignored_keys, flags_l);

    // Scenario parameters: numeric keys in canonical order
    auto scenpar_py = qd_python_scenpar2dict(scenpar, key_order);

    // Path-loss parameters: model first, then the numeric keys in file order as 1D arrays
    auto plpar_py = qd_python_plpar2dict(pl_model, plpar, pl_order);

    auto short_names_py = qd_python_copy2list(short_names);
    auto ignored_keys_py = qd_python_copy2list(ignored_keys);

    return py::make_tuple(scenpar_py, plpar_py, lsp_xcorr_py, lsp_xcorr_chk, short_names_py, ignored_keys_py);
}

/*!MD
# conf_file_write
Write a QuaDRiGa scenario configuration file

- Writes scenario parameters, path-loss parameters and short names to a [scenario conf file](formats.html#conf), e.g. to
  save a scenario changed in code; [[conf_file_read]] reads it back with the same values in single precision
- The file has the layout of the conf files of QuaDRiGa: a header, then up to 10 sections with references and, for the
  LSPs and the path-loss model, the formulas as comments. Without the flag `"defaults"` only keys whose value differs
  from the default are written

## Usage:
```
quadriga_lib.gbsm.conf_file_write( fn, scenpar, plpar, *, short_names, ref, ref_sec, valid_range, flags )
```

## Inputs:
- **`fn`** — Path of the conf file to write
- **`scenpar`** — Scenario parameters; dict with any subset of the keys returned by
  [[conf_file_read]]; real scalars (int, float, bool or a numpy value with one element); missing keys
  have their default; `None` or `{}` writes the default set
- **`plpar`** — Path-loss parameters; dict with the entry `model` (str) and one real scalar, list or
  1D array per further entry, named without the prefix `PL_`, as returned by [[conf_file_read]];
  written in dict order; `None` or `{}`: no path-loss section; default: None
- **`short_names`** — Short names of the scenario; list of str or one str; each one name of the
  characters `A-Z`, `a-z`, `0-9`, `_`; distinct; default: None
- **`ref`** — Literature reference; written in the header and before each non-empty entry of
  `ref_sec`; str; default: None (no reference)
- **`ref_sec`** — Reference per section, indexed as listed above; list of up to 10 str; an empty or
  missing entry writes no reference; default: None
- **`valid_range`** — Validity range, written as comment; rows: frequency in GHz, distance, BS
  height, UT height in m; columns: lower and upper end, one value is written if both are equal; a
  row with `NaN` is not written; `(4, 2)`; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"defaults"`: write all keys; without it, only keys that differ from their default

## Notes:
- **Header and sections**: the header has the scenario name, `ref`, the validity range and the short names. Each section
  has an optional line `% See: ref; ref_sec`; the `plpar` keys are written in dict order. Sections by entry of
  `ref_sec`: 0 large-scale distributions, 1 large-scale decorrelation distances, 2 inter-parameter correlations, 3 model
  parameters, 4 small-scale decorrelation distance, 5 ground reflection, 6 absolute TOA, 7 path-loss model, 8 EoD
  offset, 9 optional modelling components; 0 to 7 are those of QuaDRiGa, so its 8 section references can be passed
  unchanged. A section without a written key is left out
- **Read back**: every written file passes [[conf_file_read]] with the flag `"validate"`, without ignored keys
- **Numbers** are written independent of the locale; `Inf` and `-Inf` are kept, `-0` is written as `0`; a key counts
  as default if it equals the default in single precision
- **Validation** before the file is opened: the checks of [[scenpar_validate]]; `model`, the other keys of `plpar` and
  the short names are names, the short names distinct; every `plpar` key has at least one value and no `NaN`; `fn`,
  `ref` and `ref_sec` have no line break
- **Safe write**: a failed call creates no file and leaves an existing file unchanged; the directory must be writable

## See also:
- [[conf_file_read]] (read the file back)
- [[scenpar_validate]] (value checks and defaults)
MD!*/

void conf_file_write(const py::handle &fn,
                     py::handle scenpar,
                     py::handle plpar,
                     py::handle short_names,
                     py::handle ref,
                     py::handle ref_sec,
                     py::handle valid_range,
                     py::handle flags)
{
    const std::string fn_s = qd_python_path(fn, "fn");

    // Scenario parameters: dict of real scalars
    const auto scenpar_m = qd_python_dict2scenpar(scenpar, "scenpar");

    // Path-loss parameters: 'model' and the numeric entries; the dict order is the write order
    std::string pl_model;
    std::vector<std::string> pl_order;
    const auto plpar_m = qd_python_dict2plpar(plpar, pl_model, pl_order, "plpar");

    const auto short_names_v = qd_python_list2vector_Strings(short_names);

    if (!ref.is_none() && !py::isinstance<py::str>(ref))
        throw std::invalid_argument("Input 'ref' must be a str or None.");
    const std::string ref_s = ref.is_none() ? std::string() : py::cast<std::string>(ref);

    // A single str would silently become the reference of section 0
    if (py::isinstance<py::str>(ref_sec))
        throw std::invalid_argument("Input 'ref_sec' must be a list of str or None.");
    const auto ref_sec_v = qd_python_list2vector_Strings(ref_sec);

    const auto valid_range_a = qd_python_numpy2arma_Mat<double>(valid_range, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    quadriga_lib::conf_file_write(fn_s, scenpar_m, pl_model, plpar_m, pl_order, short_names_v,
                                  ref_s, ref_sec_v, valid_range_a, flags_l);
}

/*!MD
# scenpar_validate
Validate scenario parameters and complete them with default values

- Checks scenario parameters, e.g. ones built or changed in code, and adds every missing key with its default value, so
  that `scenpar_out` has all 171 [scenario keys](formats.html#conf-keys). `None` or an empty dict gives the complete
  default set
- The functions that take `scenpar` check a completed copy themselves; call this function to see the completed set, to
  check parameters early, or to get the LSP cross-correlation matrix

## Usage:
```
scenpar_out, lsp_xcorr, lsp_xcorr_chk = quadriga_lib.gbsm.scenpar_validate( scenpar_in, *, flags )
```

## Inputs:
- **`scenpar_in`** — Scenario parameters; dict with any subset of the keys returned by
  [[conf_file_read]]; real scalars (int, float, bool or a numpy value with one element); `None` or
  `{}` returns the default set; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["validate"]`; a given list replaces the default list
  - `"validate"`: apply the value checks; without it, only complete with defaults (`NaN` is accepted)

## Outputs:
- **`scenpar_out`** — Complete scenario parameters; given values are kept, missing keys have their
  default; dict with all keys as floats in the canonical order, QuaDRiGa's keys first
- **`lsp_xcorr`** — LSP cross-correlation matrix from the 28 correlation keys, symmetric with unit diagonal; order of
  rows and columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` also if it contains `NaN`; `False` is no
  error here, but [[lsp_generate]] raises `ValueError` for such parameters; bool

## Notes:
- **Unknown keys**: a name that is not one of the keys is an error, also without the flag `"validate"`
- **Value checks** with the flag `"validate"`; `NaN` is an error for every key:
  - Integer from 1 to 1000: `NumClusters`, `NumSubPaths`
  - Finite and > 0: `r_DS`
  - Finite and >= 0: the 8 decorrelation distances (`DS_lambda` ... `XPR_lambda`), `SC_lambda`, `absTOA_lambda`,
    `PerClusterDS`, `PerClusterDS_min`, `PerClusterAS_D`, `PerClusterAS_A`, `PerClusterES_D`, `PerClusterES_A`,
    `LNS_ksi`, `LOS_scatter_radius`, `LSP_fc_min`, `EoD_offset_b`, `EoD_offset_hcl`, `PerClusterDS_fc_min`,
    `PerClusterES_D_scale`, `absTOA_Lmax`, `NF_alpha`, `NF_beta`, `SNS_sigma`, `SNS_A`, `SNS_B`, `SNS_R`,
    `SNS_delta_var`, `PolVar_sigma`, `LOS_state_lambda`, `IO_state_lambda`, `O2I_d2D_in_max`, `DS_VS`, `DS_VS_a`,
    `DS_VS_b`
  - Integer from 0 to 1000: `NumClusters_min`, `NF_k1`
  - 0 or 1: `GR_enabled`
  - In the range from 0 to 1: `SNS_mu`
  - In the range from -1 to 1: the 28 correlations (`asD_ds` to `xpr_esa`)
  - All other numeric keys accept any value including `Inf` and `-Inf`
  - `NumClusters_min` must not exceed `NumClusters`
  - `NF_alpha` and `NF_beta` must be both 0 or both > 0
  - `DS_VS_a` and `DS_VS_b` must not both be 0 if `DS_VS` is > 0
- **Errors**: raises `ValueError`

## See also:
- [[conf_file_read]] (read the parameters from a conf file)
- [[conf_file_write]] (applies the same checks before writing)
MD!*/

py::tuple scenpar_validate(py::handle scenpar_in,
                           py::handle flags)
{
    // Read inputs: dict of real scalars
    auto scenpar = qd_python_dict2scenpar(scenpar_in, "scenpar_in");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"validate"}, "flags");

    std::vector<std::string> key_order;
    arma::mat lsp_xcorr;

    auto lsp_xcorr_py = qd_python_init_output((arma::uword)8, (arma::uword)8, &lsp_xcorr);

    // Completes 'scenpar' in place (a copy; the input dict is not changed)
    const bool lsp_xcorr_chk = quadriga_lib::scenpar_validate(scenpar, &lsp_xcorr, &key_order, flags_l);

    // Scenario parameters: numeric keys in canonical order
    auto scenpar_out_py = qd_python_scenpar2dict(scenpar, key_order);

    return py::make_tuple(scenpar_out_py, lsp_xcorr_py, lsp_xcorr_chk);
}
