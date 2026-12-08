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

- Lists the scenarios that [[conf_file_read]] can load: the [scenario configuration files](formats.html#conf) (conf
  files) in the given directories and those that come with the library, each followed by its short names
- A file found in an earlier directory hides one of the same name in a later directory or in the shipped folder, so a
  local folder can override shared or shipped files

## Usage:
```
scenarios, file_names, file_dirs = quadriga_lib.gbsm.conf_file_list( dirs, *, flags )
```

## Inputs:
- **`dirs`** — Directories, searched in this order; one path or a list or tuple of paths, each a str, bytes or path-like
  object (e.g. `pathlib.Path`); can be an empty list or `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"files"`: list the files only, without their short names, which is faster
  - `"nobuiltin"`: search only `dirs`, not the folder of the shipped conf files

## Outputs:
- **`scenarios`** — Scenario names and short names; list of str; length `n_scen`
- **`file_names`** — File name including `.conf` for each entry; list of str; length `n_scen`
- **`file_dirs`** — Directory of the file for each entry, exactly as given in `dirs` (a path-like object converted with
  `os.fspath`), or the absolute path of the shipped folder; list of str; length `n_scen`

## Notes:
- **Files**: the regular files and symbolic links to regular files named `<scenario>.conf` (case-sensitive, non-empty
  scenario name), not recursive: the directories in the given order, the files of one directory in byte-wise sorted
  order of their names
- **Shipped files** (without `"nobuiltin"`): their folder is searched last, by the same rules, so a file in `dirs`
  overrides the shipped file of the same name. A short name of a shipped file that equals a file name or short name
  found in `dirs` is skipped. [[conf_file_read]] reads a file of that name in `dirs` by it, but the shipped file where
  `dirs` only has a short name of that name
- **Short names** (without `"files"`): every line `ShortName = name` that is not a comment adds an entry right after its
  file, unless the name is that of its own file (as in a copy of a shipped file saved under its short name); other lines
  are not examined
- **Errors**: raises `RuntimeError` if a short name that is not skipped equals an earlier entry, if a file name equals
  an earlier short name, if a `ShortName` value is not one name, or if a listed file cannot be opened
- **Directories**: one that does not exist, is not a directory or cannot be listed is skipped; an empty string `""` is
  the current directory

## See also:
- [[conf_file_read]] (read one of the files)
- [[conf_file_write]] (write a conf file)
MD!*/

// Folders of conf_file_list and conf_file_read: one path (str, bytes, os.PathLike) is one directory, also when it is
// empty (= current directory); a list or tuple of paths; None = none
static std::vector<std::string> qd_python_conf_dirs(py::handle dirs)
{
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
    return dirs_v;
}

py::tuple conf_file_list(py::handle dirs,
                         py::handle flags)
{
    const std::vector<std::string> dirs_v = qd_python_conf_dirs(dirs);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    flags_l.check({"files", "nobuiltin"}); // qd_conf_file_list takes the options as values

    std::vector<std::string> file_names, file_dirs;

    const std::string shipped_dir = flags_l.has("nobuiltin") ? std::string() : qd_python_conf_dir();
    const auto scenarios = qd_conf_file_list(dirs_v, &file_names, &file_dirs, !flags_l.has("files"), shipped_dir);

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
  ([[gbsm.channel]])

**Scenarios.** A scenario is read from a [scenario configuration file](formats.html#conf) (conf file), which describes
the format, the shipped files and the keys: a dict of numeric keys (`scenpar`), a path-loss dict (`plpar`: the entry
`model` and the model parameters) and optional short names. The module finds the folder of the shipped files at run time
(for pip below `sys.prefix` or the user base), also after the installation was moved. Every function that takes
`scenpar` accepts the dict of [[conf_file_read]] or [[scenpar_validate]] or any subset of its keys (`None` = all
defaults), completes a copy with the defaults of missing keys and validates it with [[scenpar_validate]], whose messages
pass through, also for keys the function does not use. A key `SubpathMethod` (a line of older files, ignored) must be
`"legacy"`. Invalid input raises `ValueError`, a problem with a file's access or content `RuntimeError`.<br><br>

**Workflow** for one drop of a set of links:

1. [[conf_file_read]]: the scenarios, one per LOS and indoor state
2. Per link, by the caller with own SOS generators ([[sos.init]], [[sos.rand]], [[sos.randn]]): the indoor
   state, a Uniform(0,1) value at the decorrelation distance `IO_state_lambda` of the O2I files below an indoor ratio
   of the caller's choice (e.g. TR 38.901 Table 7.2-1), and for indoor UTs [[o2i_loss]] (`loss_dB`, `d2d_in`); then the
   LOS state, a Uniform(0,1) value at `LOS_state_lambda` of the NLOS file below `p_los` of [[los_probability]] at
   `d2d_out = max(d2D - d2d_in, 0)`. The caller chooses the `los_probability` model and the `o2i_loss` models and
   weights (TR 38.901 Tables 7.4.2-1, 7.4.3-2). The states assign each link to a scenario and give the `o2i` flags of
   [[ssf_clusters]]; steps 3 to 6 run per scenario
3. Per BS site and scenario, once, with one seed for all sets: [[gbsm.init]] of the random sets ([[random_sets]])
   in the table below, with the rotation of each set (passed on to step 4); `"lsf"` with the link positions for the
   bias removal
4. [[gbsm.draw]] of each set at the links (the `"ray"` set of `i_freq = -1` with `center_freq`, the list later passed to
   [[ssf_rays]]); [[path_loss]] (`pl_dB`, `sf_sigma_dB`; column 10 of the `"lsf"` set as `rnd_he`); [[lsp_generate]]
   with `sf_sigma_dB` (`lsp`, `abs_toa`, `gr_eps`, `eod_offset_deg`, `lsp_mu`, `lsp_sigma` for step 5)
5. [[ssf_clusters]] (`n_cluster` is the caller's choice) and [[ssf_rays]] (one ray dict per link), called as in the
   table below
6. Per link and segment: [[ssf_scatterers]] if the mobility is `drift`; then [[gbsm.channel]] with the
   link gain (see Terms) as `link_gain_dB` (TR methods: once per ray dict, which holds one frequency; `"quadriga"`:
   once per `i_freq`), or [[ssf_paths]] for other channel functions

| Method | Random sets (`set_type`, `i_freq`) | Calls in step 5 |
| --- | --- | --- |
| `"38.901"` | `"lsf"`; `"cluster"` (`"sns"` for visibility regions); `"clsf"` and `"ray"` per frequency `k` | per frequency `k`: [[ssf_clusters]] and [[ssf_rays]] (`i_freq = 0`) with frequency `k` of all per-frequency inputs, frequency axis kept (`lsp[:, k:k+1]`, likewise `center_freq`, `lsp_mu`, `lsp_sigma`, `eod_offset_deg`, `gr_eps`), and the sets of frequency `k` (`rnd_freq`, `rnd_ray`) as [[gbsm.draw]] returns them |
| `"38.901_MF"` | as `"38.901"` | [[lsp_generate]] at the anchor frequency with the same `rnd` gives `lsp_anchor`; [[ssf_clusters]] once; [[ssf_rays]] per frequency `k` with `i_freq = k` |
| `"38.901_LB"`, `"38.901_MF_LB"` | as `"38.901"` | as `"38.901"` and `"38.901_MF"`; the ray model of TR 38.901 clause 7.6.2.2 (table in [[ssf_rays]]), `NumSubPaths` rays per cluster |
| `"quadriga"` | `"lsf"`; `"cluster"` (or `"sns"`); `"ray"` with `i_freq = -1` | [[ssf_clusters]] and [[ssf_rays]] once for all frequencies |

For moved positions, evaluate [[gbsm.draw]] (`"lsf"`), [[path_loss]], [[lsp_generate]] and for indoor UTs [[o2i_loss]]
again with the same SOS phases: they give the link gain (see Terms) and `kf_ratio` = KF(position) / KF(drop) from
slice 1 of `lsp`. Ray dicts can also come from path data, with [[gbsm.paths2rays]] (e.g. of [[qrt_file_read]]), or
be filled directly (keys in [[gbsm_rays]]); continue with step 6.<br><br>

**Terms**, with the TR 38.901 names where they exist:

- **Scenario**: type of environment with its statistics: numeric keys `scenpar`, path-loss model, short names (one conf
  file)
- **Link**: one Tx-Rx pair of a batch (column `l` of `rx_pos`)
- **Drop**: one realization of LSPs, clusters and rays at the link positions; the positions the ray data refer to
- **Cluster**: one of the N NLOS clusters of a link: delay, power, angles (TR 38.901 clause 7.5 steps 5 to 7)
- **Slot**: index in the [[ssf_clusters]] outputs: 0 LOS, 1 GR (ground reflection, if enabled), then the N clusters
- **Sub-cluster**: one of the three parts of a split cluster (step 11, Table 7.5-5)
- **Ray**: one of the `NumSubPaths` rays of a cluster, or the LOS or GR ray
- **Kept ray**: a LOS or GR ray, or an NLOS ray with power > 0 at some frequency (at `i_freq` in
  [[gbsm.channel]])
- **Path**: a propagation path as [[channel.spherical]] and [[channel.planar]] take it and QRT files store it;
  [[ssf_paths]] makes one per kept ray
- **Tap**: rays summed in one output tap: the LOS ray, the GR ray, a sub-cluster (TR methods) or a cluster
  (`"quadriga"`)
- **Snapshot**: one Tx and Rx position and orientation at which coefficients are computed
- **Segment**: the snapshots of one drop over which the ray data are kept
- **Mobility**: how the paths follow moved ends within a segment: `"phase"` (plane waves; the phase of each ray turns,
  delays and angles stay fixed) or `"drift"` (spherical waves; the scatterers stay fixed, delays and angles follow the
  ends). Default: `"phase"` for the TR methods, `"drift"` for `"quadriga"`; how far an end may move:
  [[ssf_paths]]
- **Scatterer**: first-bounce (FBS) and last-bounce (LBS) interaction point of a ray; one point for LOS (direct line)
  and GR (ground)
- **Coefficient power**: power of a ray without link gain and oxygen loss (key `power` of the ray dict): the powers of
  TR 38.901 eq. (7.5-30) split over the rays, GR as [[ssf_clusters]] sets it; for data from paths the path gain
- **Path gain**: linear power gain of a path including link gain and oxygen loss
- **Link gain**: `-pl_dB - loss_dB + 10·lg(SF)` in dB of a link at a position and frequency (`link_gain_dB`), with
  `pl_dB` of [[path_loss]], `loss_dB` of [[o2i_loss]] (0 outdoors) and SF the linear shadow fading, slice 2 of `lsp`
- **Random set**: the spatially correlated random values of one `set_type` and `i_freq` ([[random_sets]])
- **Generator**: one spatially correlated random field, a
  [sum-of-sinusoids (SOS)](python_api.html#sec-sum-of-sinusoids-random-number-generator)
  generator; one column of a random set
- **SOS phases**: the random phases of the sinusoids of the generators of a random set (`sos_phase`); evaluated at
  positions, they give its random values. "Phase" alone is the phase of a coefficient, path or ray
- **Block**: the generators of one random quantity in a set

**Model properties**:

- **Close UTs**: UTs closer than `SC_lambda` get correlated clusters and rays (TR 38.901 clause 7.6.3.1). In `"38.901"`
  and `"38.901_MF"`, the tap fading of separately dropped UTs then stays correlated over metres instead of a few
  wavelengths (tap-power correlation 0.5 at about 0.3·`SC_lambda`, 0.1 at 0.8·`SC_lambda`); `"quadriga"` and the `_LB`
  methods, whose ray delays change over about 1.6·c·c_DS/c_ASA, avoid this from about two wavelengths on (with the
  preset `Exp256`, nearer UTs decorrelate faster than a moved UT)
- **Separate drops and motion**: in all methods, the cluster delays and angles of separately dropped UTs change faster
  than for a moved UT, so their single-frequency channel and Doppler are wrong at small distances: for close UTs, drop
  once and move them with [[ssf_paths]] or [[gbsm.channel]]
- **Several bands**: `"quadriga"` uses one ray set, so the fading is correlated across bands; the TR methods draw
  coupling, XPR and phases per frequency (the `_LB` methods also the ray offsets and delays), so it is independent, also
  with `"38.901_MF"`, which keeps the delays and angles
- **Path phase**: the coefficients of all paths include the phase −2π·`path_length`/λ. TR 38.901 eq. (7.5-22) has no
  such phase for NLOS rays, so the single-frequency channels of nearby, separately dropped UTs are less correlated than
  in the TR. For metric 6 of Table 7.8-5 (TR methods), use the flags `"rays"` and `"phase"` of
  [[gbsm.channel]], and multiply only the coefficients of the NLOS paths (`path_type` 2) by
  exp(+j·2π·`path_length`/λ) before summing the paths. Taps have no `path_length`, and in mobility `"drift"` the factor
  would also remove the Doppler shift of a moving UT. With the UT orientation of Table 7.8-2 (β = 90°, random headings),
  the correlation stays low also with this factor

**Conventions.** `N = NumClusters - 1` is the number of NLOS clusters: `NumClusters` counts the LOS slot. Positions are
in m; in the batch functions one column (x, y, z) per link: `rx_pos` is `(3, n_link)` (empty: no links), `tx_pos` is
`(3,)` (one Tx for all links) or `(3, n_link)`; heights are the z coordinates. The one-link functions take a position as
a `(3,)` array, and [[gbsm.channel]] one column per snapshot; scatterer positions are `(3, n)`. Angles are
elevations, not TR zenith angles (EOD, EOA, ESD for ZOD, ZOA, ZSD; also in the conf-file keys): in rad in the GCS,
azimuth in [-pi, pi), elevation in [-pi/2, pi/2] with +pi/2 up. Path types: 0 LOS, 1 GR, 2 NLOS. Tap index: rays with
equal index form one tap; [[ssf_rays]] gives 3·slot + i, with i the sub-cluster (0, 1, 2) of a split cluster and 0
otherwise: LOS 0, GR 3 if enabled, NLOS cluster `n` (from 0) 3·(1 + G + n) + i with G = 1 if GR is enabled (without GR
the first cluster has 3). Defaults follow TR 38.901 except two deliberate library choices: the SOS preset `Comb256`
([[gbsm.init]], [[gbsm.draw]]) and `method = "quadriga"` of [[gbsm.paths2rays]]; the other variants are options.
Units: frequencies in Hz, path loss in dB, DS in s, KF, SF and XPR as linear power ratios, spreads and `_deg` offsets in
degrees; conf-file keys and `scenpar` keys have the units of the file comments (e.g. `PerClusterDS` in ns).
SECTION_DESC!*/

/*!SECTION_DESC
# random_sets
Random sets

A **random set** holds the spatially correlated random values that one step of the GBSM needs per link: those of the
large-scale parameters, of the clusters or of the rays. Each column comes from one sum-of-sinusoids (SOS) generator.
[[gbsm.init]] draws the SOS phases of a set, once per BS site and scenario; [[gbsm.draw]] evaluates them at the
links. Nearby links get similar values, links far apart independent ones. The functions in the column "Used by" turn the
values into the model quantities.

With `N = NumClusters - 1` NLOS clusters and `M = NumSubPaths` rays per cluster:

| Set type | Columns | Content | Used by |
| --- | --- | --- | --- |
| `lsf` | 11 | large-scale parameters, absolute TOA, ground permittivity, environment height | [[lsp_generate]] `rnd`, [[path_loss]] `rnd_he` |
| `cluster` | `9·N` | delays of the clusters, signs and offsets of their angles | [[ssf_clusters]] `rnd` |
| `sns` | `13·N + 5` | the columns of `cluster`, then the visibility regions (TR 38.901 clause 7.6.14.1.3) | [[ssf_rays]] `rnd_cluster`, [[ssf_clusters]] `rnd` |
| `clsf` | `N` | per-cluster shadowing at one frequency | [[ssf_clusters]] `rnd_freq` |
| `ray` | `14·N·M + N` | coupling, XPR, initial phases and polarization variability of the rays; ray delays | [[ssf_rays]] `rnd_ray` |

- **Frequency index** `i_freq`: `clsf` has one set per frequency `k` (`i_freq = k`, `k >= 0`); `ray` has one set for all
  frequencies (`i_freq = -1`, method "quadriga") or one per frequency (TR methods); the other sets do not use it
- **Decorrelation distance**: `SC_lambda` for all columns except those of `lsf` (table below) and block 14 of `ray`:
  1.6·c·c_DS / `PerClusterAS_A` (in rad), within 0.1 m to 10 km, with the c_DS of frequency `k` or, for `i_freq = -1`,
  the mean c_DS over `center_freq`; at the Tx in dual mobility `PerClusterAS_D` in place of `PerClusterAS_A`. A
  decorrelation distance of 0 is used as 0.1 m
- **Distribution**: Normal(0,1), except where the tables say Uniform(0,1)

**Columns of `lsf`**:

| Column | Content | Distribution | Decorrelation distance |
| --- | --- | --- | --- |
| 0 to 7 | DS, KF, SF, ASD, ASA, ESD, ESA, XPR | Normal(0,1) | `DS_lambda` ... `XPR_lambda` |
| 8 | absolute TOA | Normal(0,1) | `absTOA_lambda` |
| 9 | ground permittivity | Uniform(0,1) | `SC_lambda` |
| 10 | environment height hE of the UMa path loss | Uniform(0,1) | `SF_lambda` |

**Columns of `cluster`**: a block is one random quantity with one column per NLOS cluster `n` (0 to `N - 1`);
block `b` is in column `b·N + n`:

| Block | Content | Distribution |
| --- | --- | --- |
| 0 | delay of the cluster | Uniform(0,1) |
| 1 to 4 | signs of the AOD, AOA, EOD and EOA offsets | Normal(0,1) |
| 5 to 8 | AOD, AOA, EOD and EOA offsets | Normal(0,1) |

`clsf` holds one such block: the shadowing of cluster `n` in column `n`.

**Columns of `sns`**: columns 0 to `9·N - 1` are those of `cluster`; then four values per NLOS cluster
`n` and for the LOS path, and Pr_sns. These columns are self-mirrored (dual mobility, see [[gbsm.draw]]):

| Column, NLOS cluster `n` | Column, LOS | Content | Distribution |
| --- | --- | --- | --- |
| `9·N + n` | `13·N` | x_n; the cluster is affected if x_n < Pr_sns | Uniform(0,1) |
| `10·N + n` | `13·N + 1` | delta_n | Normal(0,1) |
| `11·N + n` | `13·N + 2` | the draw of a | Uniform(0,1) |
| `12·N + n` | `13·N + 3` | the corner of the visible rectangle (two equiprobable bits from one value) | Uniform(0,1) |
| | `13·N + 4` | Pr_sns | Uniform(0,1) |

**Columns of `ray`**: a block is one random quantity with one column per ray `m` (0 to `M - 1`) of NLOS
cluster `n` (0 to `N - 1`), or one column per cluster (block 13); block `b` is in the column given:

| Block | Content | Column | Distribution |
| --- | --- | --- | --- |
| 0 to 3 | coupling ranks of AOD, AOA, EOD, EOA | `b·N·M + n·M + m` | Normal(0,1) |
| 4 | XPR of the ray | `4·N·M + n·M + m` | Normal(0,1) |
| 5 to 8 | initial phases θθ, θφ, φθ, φφ | `b·N·M + n·M + m` | Normal(0,1) |
| 9 to 12 | polarization power variability of θθ, θφ, φθ, φφ | `b·N·M + n·M + m` | Normal(0,1) |
| 13 | XPR of the cluster | `13·N·M + n` | Normal(0,1) |
| 14 | ray delay of "quadriga" and the `_LB` methods | `13·N·M + N + n·M + m` | Uniform(0,1) |
SECTION_DESC!*/

/*!SECTION_DESC
# gbsm_rays
Ray dict

- Holds the rays of one link at one drop, without antennas: per ray the delay, power, departure and arrival angles and
  polarization, with the Tx and Rx positions the data refer to. [[gbsm.channel]] turns it into channel
  coefficients with the antennas, [[ssf_paths]] into paths at moved positions
- Written by [[ssf_rays]] (from the clusters of a scenario) or by [[gbsm.paths2rays]] (from path data, e.g. of a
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
| `tap` | uint32, `(n_ray,)` | Tap index; the rays with equal index are summed into one tap. [[ssf_rays]] numbers them `3·s + k` with the slot `s` (0 LOS, then 1 GR if enabled, then the NLOS clusters) and `k` = 0, or 0 to 2 for the sub-clusters where [[ssf_rays]] splits a cluster (TR 38.901 step 11) | all |
| `gr_eps` | complex, `(n_freq,)` or empty | Complex relative permittivity of the ground, imaginary part >= 0; needed only where a GR ray is recomputed (mobility `"drift"` with moved ends) | [[ssf_rays]], [[gbsm.paths2rays]] |
| `fbs_pos`, `lbs_pos` | float, `(3, n_ray)` or empty | First- and last-bounce scatterer of each ray in [m]; needed by the mobility `"drift"` | [[ssf_scatterers]], [[gbsm.paths2rays]] |
| `fallback` | uint32, `(n_ray,)` or empty | 1 where [[ssf_scatterers]] found no scatterers at least `d_min` from both ends that fit the delay; the ray then has its scatterers at `d_min` and a longer path than `delay` says | [[ssf_scatterers]] |
| `vis_region` | float, `(4, n_ray, n_freq)` or empty | Visibility region of each ray at the Tx array, see Notes | [[ssf_rays]] (flag `"sns"`) |

- **Inputs and outputs**: on output all keys are present, empty where not set. As input, the keys set by all are
  required and the others may be missing (then empty); integer keys accept any real dtype. Unknown keys raise
  `ValueError` unless `strict` is `False` (argument of the call or key of the dict;
  see [General usage notes](python_api.html#sec-general-usage-notes))
- **How far an end can move**: [[ssf_scatterers]] returns the validity scales `b_med` and `b_eff` of a dict, which set
  the distance an end can move from the ray-data position before the mobility model gets inaccurate, `limit` of
  [[gbsm.channel]] (see [[ssf_paths]])
- **Scatterers**: a dict has scatterers when `fbs_pos` has `n_ray` columns (a dict with no rays counts as having
  them). [[ssf_scatterers]] overwrites given scatterers, so solve rays without scatterers separately and concatenate
  the arrays
- **Rays from another source**: when you add them to a dict, give them tap indices it does not use yet; at most one LOS and one GR ray and one
  `method` for all rays
- **Visibility regions** (`vis_region`, TR 38.901 clause 7.6.14.1.3): only a rectangle at one corner of a large Tx
  array sees a ray in full
  - Per ray and frequency, `vis_region` holds four values: the azimuth in [rad] (GCS) that points to the visible side,
    the visible vertical side (+1 upper, -1 lower), and the width and height of the rectangle as parts of the array
    (0 to 1). Empty, or width and height 1: the whole array sees the ray
  - Elements outside the rectangle receive the ray weaker: [[gbsm.channel]] scales its amplitude at element `e` by
    $\sqrt{\alpha_e}$, $\alpha_e = \exp(-13\, d_e / D)$ (eq. (7.6-58)), with `d_e` the distance of the element from
    the rectangle and D the distance from the inner corner of the rectangle to the opposite corner of the array
  - Array axes: horizontal is the direction in which the elements spread most (local x-y plane), vertical the local
    z-axis; width and height refer to the spans of [[calc_aperture]]. The visible side is the end that points towards
    the azimuth (with `tx_orientation`), so co-sited sectors share a region but see it from their own orientation. A
    single element sees every ray in full
- **Extreme inputs**: extreme but finite inputs (e.g. an XPR of 1000 dB, `kf_ratio` or positions near the range of
  float) can give non-finite keys or outputs; the error message of the function that reads the dict then names the
  key, not the input
SECTION_DESC!*/

/*!MD
# conf_file_read
Read and validate a scenario configuration file

- A scenario, e.g. urban macro-cell without line of sight, is described by a
  [scenario configuration file](formats.html#conf) (conf file): its statistics as numeric keys, the path-loss model with
  its parameters, and short names. Reading it is the first step of a GBSM simulation
- The TR 38.901 scenarios ship with the library and are found by name, e.g. `"UMa_NLOS"` ([[conf_file_list]] lists
  them); own files are found by name in `dirs` or read by their path
- Returns the numeric keys (`scenpar`), which the other functions of this section take, and the path-loss model and
  parameters (`plpar`) for [[path_loss]]

## Usage:
```
scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys = \
    quadriga_lib.gbsm.conf_file_read( fn, *, flags, dirs )
```

## Inputs:
- **`fn`** — Path to a conf file, or the name or short name of a scenario, e.g. `"UMa_NLOS"` (see [[conf_file_list]]); a
  value without `.conf` and without a folder is a name (Notes)
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"nocheck"`: only the line grammar is checked; without it, also the values, as in [[scenpar_validate]]
- **`dirs`** — Folders searched for a name before the folder of the shipped files, in this order; a path or a list or
  tuple of paths; default: `None` = only the shipped files

## Outputs:
- **`scenpar`** — Scenario parameters; dict with all scenario keys as floats in the canonical order of
  [[scenpar_validate]]
- **`plpar`** — Path-loss parameters; dict with the entry `model` (str, only if the file states `PL_model`) first, then
  one entry per `PL_` key in file order, named without the prefix `PL_`; each is a 1D array with one or more values;
  `{}` if the file has no `PL_` key
- **`lsp_xcorr`** — LSP cross-correlation matrix; symmetric with unit diagonal; order of rows and columns: DS, KF, SF,
  ASD, ASA, ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` is no error here, but [[lsp_generate]]
  raises `ValueError` for the scenario; bool
- **`short_names`** — Values of all `ShortName` lines in file order; list of str
- **`ignored_keys`** — Unknown keys, each once, in the order of their first occurrence; list of str

## Notes:
- **Names**: a name finds the file `<name>.conf` in the folders of `dirs`, then in the folder of the shipped files (the
  first folder wins); else a short name of a shipped file, which stands for the name of that file, found the same way;
  else the first file in `dirs` with that short name, the files of a folder in byte-wise sorted order. So a file
  `UMa_NLOS.conf` in `dirs` replaces the shipped file of that short name, as does a copy under the full name of the
  shipped file; a renamed copy does not
- **Errors**: raises `RuntimeError` if the file, or a conf file searched for a short name, cannot be opened or is a
  directory, and with file name and line number for a line that does not follow the
  [conf file syntax](formats.html#conf-syntax) or, without the flag `"nocheck"`, for a value that fails
  [[scenpar_validate]]; `ValueError` for a name that no file has
- **Outputs differ from C++**: the path-loss model `pl_model` is the key `model` of `plpar`, the C++ outputs `key_order`
  and `pl_order` set the order of the keys, and `lsp_xcorr_pd` is called `lsp_xcorr_chk`

## See also:
- [[conf_file_list]] (the scenarios and their files)
- [[conf_file_write]] (write a conf file)
- [[scenpar_validate]] (value checks and defaults)
- [[path_loss]] (takes `plpar`)
MD!*/

py::tuple conf_file_read(const py::handle &fn,
                         py::handle flags,
                         py::handle dirs)
{
    const std::string fn_s = qd_python_path(fn, "fn");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const std::vector<std::string> dirs_v = qd_python_conf_dirs(dirs);

    std::unordered_map<std::string, std::vector<double>> plpar;
    std::string pl_model;
    std::vector<std::string> key_order, pl_order, short_names, ignored_keys;
    arma::mat lsp_xcorr;

    auto lsp_xcorr_py = qd_python_init_output((arma::uword)8, (arma::uword)8, &lsp_xcorr);

    bool lsp_xcorr_chk = false;
    const auto scenpar = quadriga_lib::conf_file_read(qd_conf_file_path(fn_s, dirs_v, qd_python_conf_dir), flags_l, {},
                                                      &pl_model, &plpar, &lsp_xcorr, &lsp_xcorr_chk, &key_order,
                                                      &pl_order, &short_names, &ignored_keys);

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
Write a scenario configuration file

- Writes scenario parameters, path-loss parameters and short names to a [scenario configuration file](formats.html#conf)
  (conf file), e.g. to save a scenario changed in code; [[conf_file_read]] reads it back with the same values in single
  precision
- Without the flag `"defaults"` only keys whose value differs from the default are written; the layout of the file is
  described on the [Formats page](formats.html#conf)

## Usage:
```
quadriga_lib.gbsm.conf_file_write( fn, scenpar, plpar, *, flags, short_names, ref, ref_sec, valid_range )
```

## Inputs:
- **`fn`** — Path of the conf file to write
- **`scenpar`** — Scenario parameters; dict with any subset of the keys returned by [[conf_file_read]]; real scalars
  (int, float, bool or a numpy value with one element); missing keys have their default; `None` or `{}` writes the
  default set
- **`plpar`** — Path-loss parameters of one of the [path-loss models](formats.html#conf-path-loss); dict with the entry
  `model` (str) and one real scalar, list or 1D array per further entry, named without the prefix `PL_`, as returned by
  [[conf_file_read]]; written in dict order; `None` or `{}`: no path-loss section; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"defaults"`: write all keys; without it, only keys that differ from their default
- **`short_names`** — Short names of the scenario; list of str or one str; each one name of the characters `A-Z`, `a-z`,
  `0-9`, `_`; distinct; default: None
- **`ref`** — Reference of the parameters, e.g. `"3GPP TR 38.901 V19.5.0"`; written in the header as `% See: <ref>`;
  str; default: None (no reference)
- **`ref_sec`** — References per section, e.g. table numbers; a non-empty entry `k` is written at the start of section
  `k` as `% See: <ref>; <ref_sec[k]>`, e.g. `% See: 3GPP TR 38.901 V19.5.0; Table 7.5-6`; list of up to 10 str; default:
  None; sections:
  - 0: large-scale distributions
  - 1: large-scale decorrelation distances
  - 2: inter-parameter correlations
  - 3: model parameters
  - 4: small-scale decorrelation distance
  - 5: ground reflection
  - 6: absolute TOA
  - 7: path-loss model
  - 8: EoD offset
  - 9: optional modelling components
- **`valid_range`** — Validity range, written as header comments, e.g. `% Valid frequency range: 0.5 to 100 GHz`; one
  row per quantity, columns lower and upper end; equal ends are written once, a row with `NaN` is left out; `(4, 2)`;
  default: None (no range lines); rows:
  - row 0: frequency in GHz
  - row 1: distance in m
  - row 2: BS height in m
  - row 3: UT height in m

## Notes:
- **Sections**: a section without a written key is left out
- **Read back**: every written file passes [[conf_file_read]] with its value checks, without ignored keys
- **Numbers** are written independent of the locale; `Inf` and `-Inf` are kept, `-0` is written as `0`; a key counts as
  default if it equals the default in single precision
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
                     py::handle flags,
                     py::handle short_names,
                     py::handle ref,
                     py::handle ref_sec,
                     py::handle valid_range)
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

    quadriga_lib::conf_file_write(fn_s, scenpar_m, flags_l, pl_model, plpar_m, pl_order, short_names_v,
                                  ref_s, ref_sec_v, valid_range_a);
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
- **`scenpar_in`** — Scenario parameters; dict with any subset of the keys returned by [[conf_file_read]]; real scalars
  (int, float, bool or a numpy value with one element); `None` or `{}` returns the default set; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"nocheck"`: only complete with defaults (`NaN` is accepted); without it, also check the values

## Outputs:
- **`scenpar_out`** — Complete scenario parameters; given values are kept, missing keys have their default; dict with
  all keys as floats in the canonical order, the order in which [[conf_file_write]] writes them
- **`lsp_xcorr`** — LSP cross-correlation matrix from the 28 correlation keys, symmetric with unit diagonal; order of
  rows and columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` also if it contains `NaN`; `False` is no
  error here, but [[lsp_generate]] raises `ValueError` for such parameters; bool

## Notes:
- **Value checks** (without `"nocheck"`): the valid values of each key are listed with the
  [scenario keys](formats.html#conf-keys); `NaN` is an error for every key
- **Unknown keys**: a name that is not one of the keys is an error, also with `"nocheck"`
- **Errors**: raises `ValueError`

## See also:
- [[conf_file_read]] (read the parameters from a conf file)
- [[conf_file_write]] (applies the same checks before writing)
- [[lsp_generate]] (needs a positive definite `lsp_xcorr`)
MD!*/

py::tuple scenpar_validate(py::handle scenpar_in,
                           py::handle flags)
{
    // Read inputs: dict of real scalars
    auto scenpar = qd_python_dict2scenpar(scenpar_in, "scenpar_in");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    std::vector<std::string> key_order;
    arma::mat lsp_xcorr;

    auto lsp_xcorr_py = qd_python_init_output((arma::uword)8, (arma::uword)8, &lsp_xcorr);

    // Completes 'scenpar' in place (a copy; the input dict is not changed)
    const bool lsp_xcorr_chk = quadriga_lib::scenpar_validate(scenpar, flags_l, &lsp_xcorr, &key_order);

    // Scenario parameters: numeric keys in canonical order
    auto scenpar_out_py = qd_python_scenpar2dict(scenpar, key_order);

    return py::make_tuple(scenpar_out_py, lsp_xcorr_py, lsp_xcorr_chk);
}
