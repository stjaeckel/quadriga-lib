// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# SSF_RAYS
Rays of a set of links from their clusters

- Splits the clusters of each link into rays (TR 38.901 clause 7.5 steps 7 to 10) and returns one ray struct
  ([[gbsm_rays]]) per link: per ray the delay, power, angles, polarization with its initial phase, path type and tap
  index
- The ray models of the methods, the ray layout and the visibility regions are described in [[ssf_models]].
  [[gbsm_channel]] turns the rays into channel coefficients with the antennas
- A pure function of the clusters, the LSPs and the random values, without a seed: a link does not depend on the other
  links of the call. `fbs_pos`, `lbs_pos` and `fallback` stay empty (see [[ssf_scatterers]])

## Usage:
```
rays = quadriga_lib.ssf_rays( scenpar, tx_pos, rx_pos, center_freq, lsp, lsp_mu, lsp_sigma, delay, ...
    power, aod, eod, aoa, eoa, rnd_ray, flags, method, i_freq, gr_eps, rnd_cluster );
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: `NumClusters`, `NumSubPaths`, the
  `PerCluster*` fields, `GR_enabled`, `PolVar_sigma`, the `SNS_*` fields with `'sns'`, the `NF_*` fields with `'nearfield'`
- **`tx_pos`** — Tx positions in m; `[3, n_link]`, or 3 elements for all links
- **`rx_pos`** — Rx positions in m; `[3, n_link]`
- **`center_freq`** — Center frequencies in Hz, > 0; `[n_freq]`
- **`lsp`** — LSPs (from [[lsp_generate]]); only the XPR LSP is used, by `'quadriga'`; `[n_link, n_freq, 8]`
- **`lsp_mu`** — Log-domain means of the LSPs (from [[lsp_generate]]); the ESD and XPR means are used;
  `[n_link, n_freq, 8]`
- **`lsp_sigma`** — Log-domain standard deviations of the LSPs (from [[lsp_generate]]); the XPR value is used;
  `[n_link, n_freq, 8]`
- **`delay`** — Cluster delays in s (from [[ssf_clusters]]; `delay` to `eoa` are its outputs 1 to 6 in this order);
  `[n_link, n_slot, n_freq]` for `'38.901_MF'` and `'38.901_MF_LB'`, else `[n_link, n_slot, 1]`
- **`power`** — Cluster powers (from [[ssf_clusters]]); `[n_link, n_slot, n_freq]`
- **`aod`**, **`eod`** — Cluster azimuth and elevation of departure in rad (from [[ssf_clusters]]); sizes as `delay`
- **`aoa`**, **`eoa`** — Cluster azimuth and elevation of arrival in rad (from [[ssf_clusters]]); sizes as `delay`
- **`rnd_ray`** — `'ray'` sets (from [[gbsm_draw]]) with `n_gen` columns; TR methods: slice `k` is the set with
  `i_freq = k`, `[n_link, n_gen, n_freq]`, or only the set of `i_freq`, `[n_link, n_gen]`; `'quadriga'`: the set
  with `i_freq = 0`, `[n_link, n_gen]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'nophase'`: all initial phases 0; without it, random initial phases from the ray set
  - `'polvar'`: TR methods: polarization power variability of TR 38.901 clause 7.6.16 on the NLOS rays, with std
    `PolVar_sigma` (field default 0: no effect)
  - `'sns'`: visibility regions at the Tx arrays (spatial non-stationarity, TR 38.901 clause 7.6.14.1.3, see
    [[ssf_models]]); writes the visibility region of each ray to the field `vis_region` ([[gbsm_rays]]); needs
    `rnd_cluster`
  - `'nearfield'`: curved wavefronts at the Tx arrays (near field, TR 38.901 clause 7.6.13, see [[ssf_models]]); writes
    the near-field scale of each ray to the field `nf_scale` ([[gbsm_rays]]); needs `rnd_cluster`
- **`method`** — Method of [[ssf_clusters]]: `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'` or `'quadriga'`,
  see [[ssf_models]]; default: `'38.901'`
- **`i_freq`** — TR methods: index into `center_freq`, 1-based; `'quadriga'`: must be 1; default: 1
- **`gr_eps`** *(optional)* — Complex relative permittivity of the ground, imaginary part <= 0 (from
  [[lsp_generate]]); required if `GR_enabled`, else ignored; `[n_link, n_freq]`
- **`rnd_cluster`** *(optional)* — The `'cluster'` set (from [[gbsm_draw]]); required by the flags `'sns'` and
  `'nearfield'`, else ignored; `[n_link, 14·N + 5]`

## Output:
- **`rays`** — Ray structs, one per link, TR methods at frequency `i_freq` only (used by [[ssf_scatterers]],
  [[ssf_paths]], [[gbsm_channel]]); `[1, n_link]` struct array

## Notes:
- **LOS and GR rays**: delay, angles and power of their slot; Jones matrix diag(1, -1) for LOS, the GR matrix of
  [[ssf_models]]
- **Frequencies**: the TR methods compute frequency `i_freq` with slice `i_freq` of `rnd_ray` (`'38.901'` takes one
  frequency); `'quadriga'` computes all frequencies with one geometry and per-frequency powers, XPR and Jones matrices

## See also:
- [[ssf_models]] (ray models, ray layout, visibility regions)
- [[ssf_clusters]] (the clusters)
- [[ssf_scatterers]] (scatterer positions and validity scales of one link)
- [[ssf_paths]] (paths of one link)
- [[gbsm_channel]] (channel coefficients from a ray struct)
- [[gbsm_paths2rays]] (ray struct from path data)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 14 || nrhs > 19)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto scenpar = qd_mex_struct2scenpar(prhs[0], "scenpar");
    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[1], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[2], false, "rx_pos");
    const arma::vec center_freq = qd_mex_get_Col<double>(prhs[3], false, "center_freq");
    const arma::cube lsp = qd_mex_get_Cube<double>(prhs[4], false, "lsp");
    const arma::cube lsp_mu = qd_mex_get_Cube<double>(prhs[5], false, "lsp_mu");
    const arma::cube lsp_sigma = qd_mex_get_Cube<double>(prhs[6], false, "lsp_sigma");
    const arma::cube delay = qd_mex_get_Cube<double>(prhs[7], false, "delay");
    const arma::cube power = qd_mex_get_Cube<double>(prhs[8], false, "power");
    const arma::cube aod = qd_mex_get_Cube<double>(prhs[9], false, "aod");
    const arma::cube eod = qd_mex_get_Cube<double>(prhs[10], false, "eod");
    const arma::cube aoa = qd_mex_get_Cube<double>(prhs[11], false, "aoa");
    const arma::cube eoa = qd_mex_get_Cube<double>(prhs[12], false, "eoa");
    const arma::cube rnd_ray = qd_mex_get_Cube<double>(prhs[13], false, "rnd_ray");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 15) ? nullptr : prhs[14], {}, "flags");
    const std::string method = (nrhs < 16) ? std::string("38.901") : qd_mex_get_string(prhs[15], "38.901", "method");
    const arma::uword i_freq = (nrhs < 17) ? 0 : qd_mex_get_index(prhs[16], "i_freq"); // 1-based -> 0-based
    arma::cx_mat gr_eps;
    if (nrhs > 17)
        qd_mex_get_complex_Mat<double>(prhs[17], "gr_eps", gr_eps, false);
    const arma::mat rnd_cluster = (nrhs < 19) ? arma::mat() : qd_mex_get_Mat<double>(prhs[18], false, "rnd_cluster");


    std::vector<quadriga_lib::gbsm_rays> rays;
    CALL_QD(rays = quadriga_lib::ssf_rays(scenpar, tx_pos, rx_pos, center_freq, lsp, lsp_mu, lsp_sigma, delay, power,
                                          aod, eod, aoa, eoa, rnd_ray, flags, method, i_freq, gr_eps, rnd_cluster));
    plhs[0] = qd_mex_gbsm_rays2struct(rays);
}
