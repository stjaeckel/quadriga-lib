// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# SSF_CLUSTERS
Cluster delays, powers and angles of a set of links

- The multipath of a link arrives in clusters: groups of echoes with a common delay and direction. This function turns
  the LSPs and the cluster random values of each link into its clusters (TR 38.901 clause 7.5 steps 5 to 7): the LOS
  slot, the ground reflection if enabled and the NLOS clusters, each with delay, power and angles
- The methods, the slot layout, the powers and delays and the ground reflection are described in [[ssf_models]].
  [[ssf_rays]] then splits the clusters into rays

## Usage:
```
[ delay, power, aod, eod, aoa, eoa, n_active ] = quadriga_lib.ssf_clusters( scenpar, tx_pos, ...
    rx_pos, lsp, rnd, method, rnd_freq, lsp_anchor, eod_offset_deg, abs_toa, gr_eps, o2i, n_cluster );
```

## Inputs:
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); used: `NumClusters`, `NumClusters_min`, `KF_mu`,
  `absTOA_mu`, `r_DS`, `LNS_ksi`, `GR_enabled`
- **`tx_pos`** — Tx positions in [m]; z >= 0 with ground reflection; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; z >= 0 with ground reflection; `[3, n_link]`
- **`lsp`** — LSPs (from [[lsp_generate]]); DS, ASD, ASA, ESD, ESA (slices 1, 4 to 7) > 0, KF (slice 2) >= 0;
  `'38.901'`: one frequency, call once per frequency; `[n_link, n_freq, 8]`
- **`rnd`** — The `'cluster'` set (from [[gbsm_draw]]), `[n_link, 14·N + 5]`. Only its first 9·N columns are used
  here, so a matrix of just these columns, `[n_link, 9·N]`, is accepted as well; the first N columns (cluster
  delays) must be in [0, 1]
- **`method`** — `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'` or `'quadriga'`, see [[ssf_models]]; the
  `_LB` methods give the clusters of `'38.901'` and `'38.901_MF'`; default: `'38.901'`
- **`rnd_freq`** *(optional)* — One `'clsf'` set per frequency (from [[gbsm_draw]]), stacked as slices: slice `k` is
  the set with `set_type = 'clsf'` and `i_freq = k`; `'38.901'` takes one slice, the set of the frequency in `lsp`;
  required by the TR methods; `[n_link, N, n_freq]`
- **`lsp_anchor`** *(optional)* — LSPs at the anchor frequency, e.g. 2 GHz (from [[lsp_generate]]); required by
  `'38.901_MF'`; `[n_link, 1, 8]`
- **`eod_offset_deg`** — EoD offset in [deg] (from [[lsp_generate]]); used by `'38.901'` and `'quadriga'` in NLOS
  scenarios; `[n_link, n_freq]`; default: 0
- **`abs_toa`** — Absolute TOA offset in [s], >= 0 (from [[lsp_generate]]); required by `'quadriga'` in NLOS
  scenarios with `absTOA_mu > -30`; `[n_link]`; default: no offset
- **`gr_eps`** *(optional)* — Complex relative permittivity of the ground, real part >= 1, imaginary part <= 0 (from
  [[lsp_generate]]); required if `GR_enabled > 0`; `[n_link, n_freq]`
- **`o2i`** — O2I flag per link (mean arrival elevation 0), logical or numeric; used by `'38.901'` in NLOS scenarios;
  `[n_link]`; default: no O2I link
- **`n_cluster`** — Active NLOS clusters per link (a count) in `[min(max(1, NumClusters_min - 1), N), N]`; `[n_link]`;
  default: N

## Outputs:
- **`delay`** — Delays in [s] (used by [[ssf_rays]]); `[n_link, n_slot, n_freq]` for `'38.901_MF'`, else
  `[n_link, n_slot, 1]`
- **`power`** — Coefficient powers, linear (used by [[ssf_rays]]); `[n_link, n_slot, n_freq]`
- **`aod`**, **`eod`** — Azimuth in [-π, π) and elevation in [-π/2, π/2] of departure in [rad] (used by [[ssf_rays]]);
  sizes as `delay`
- **`aoa`**, **`eoa`** — Azimuth in [-π, π) and elevation in [-π/2, π/2] of arrival in [rad] (used by [[ssf_rays]]);
  sizes as `delay`
- **`n_active`** — Number of NLOS clusters with power > 0; uint32; `[n_link, 1]`

## Notes:
- **Slots**: NLOS cluster `n` (from 1) is in slot $1 + g_\mathrm{GR} + n$ ($g_\mathrm{GR}$ = 1 with ground reflection,
  else 0) and belongs to the columns `b·N + n` of `rnd`; the slot layout and the clusters beyond `n_cluster` are in
  [[ssf_models]]
- **Spatial consistency**: TR 38.901 clause 7.6.3.1 keeps only the signs of the cluster angle offsets, blocks 1 to 4 of
  the `'cluster'` set ([[random_sets]]: columns N + 1 to 5·N), unchanged per drop; the other blocks are spatially
  consistent and evaluated at the position. The library recommends also keeping the offsets, blocks 5 to 8 (columns
  5·N + 1 to 9·N), at their values at the segment start when `ssf_clusters` is called again at moved positions: cluster
  angles from separate evaluations change much faster than for a moving UT (Model properties in [[ssf_models]])
- **NLOS file names**: files named NLOS but with `KF_mu > -30` run as LOS (see [[ssf_models]])
- **`NumClusters = 1`**: `rnd` must be empty or `[n_link, 5]` (the `'cluster'` set); `rnd_freq` and
  `lsp_anchor` are not used
- **Consistent inputs**: `scenpar`, `lsp`, `rnd` and `rnd_freq` must come from the same scenario; only their sizes are
  checked

## See also:
- [[ssf_models]] (methods, slots, powers and delays)
- [[gbsm_draw]] (the random values `rnd` and `rnd_freq`)
- [[lsp_generate]] (the LSPs, EoD offset, absolute TOA and ground permittivity)
- [[ssf_rays]] (the rays of the clusters)
- [[calc_delay_spread]], [[calc_angular_spread]] (spreads of the output)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 5 || nrhs > 13)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto scenpar = qd_mex_struct2scenpar(prhs[0], "scenpar");
    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[1], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[2], false, "rx_pos");
    const arma::cube lsp = qd_mex_get_Cube<double>(prhs[3], false, "lsp");
    const arma::mat rnd = qd_mex_get_Mat<double>(prhs[4], false, "rnd");
    const std::string method = (nrhs < 6) ? std::string("38.901") : qd_mex_get_string(prhs[5], "38.901", "method");
    const arma::cube rnd_freq = (nrhs < 7) ? arma::cube() : qd_mex_get_Cube<double>(prhs[6], false, "rnd_freq");
    const arma::cube lsp_anchor = (nrhs < 8) ? arma::cube() : qd_mex_get_Cube<double>(prhs[7], false, "lsp_anchor");
    const arma::mat eod_offset_deg = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "eod_offset_deg");
    const arma::vec abs_toa = (nrhs < 10) ? arma::vec() : qd_mex_get_Col<double>(prhs[9], false, "abs_toa");
    arma::cx_mat gr_eps;
    if (nrhs > 10)
        qd_mex_get_complex_Mat<double>(prhs[10], "gr_eps", gr_eps, false);
    const std::vector<bool> o2i = (nrhs < 12) ? std::vector<bool>() : qd_mex_matlab2vector_Bool(prhs[11], "o2i");
    const arma::u32_vec n_cluster =
        (nrhs < 13) ? arma::u32_vec() : qd_mex_get_Col<unsigned>(prhs[12], false, "n_cluster");

    // Output allocation in MATLAB memory, sizes from a completed copy of 'scenpar'; an invalid 'scenpar' allocates
    // nothing, the library call then throws its message
    arma::cube delay, power, aod, eod, aoa, eoa;
    arma::u32_vec n_active;
    auto sp = scenpar;
    bool known = true;
    try
    {
        quadriga_lib::scenpar_validate(sp);
    }
    catch (const std::exception &)
    {
        known = false;
    }
    if (known)
    {
        const arma::uword n_link = qd_gbsm_n_link(rx_pos), n_freq = lsp.n_cols;
        const arma::uword n_slot = (arma::uword)sp.at("NumClusters") + (sp.at("GR_enabled") > 0.0 ? 1 : 0);
        const arma::uword n_fd = (method == "38.901_MF" || method == "38.901_MF_LB") ? n_freq : 1;
        arma::cube *out[6] = {&delay, &power, &aod, &eod, &aoa, &eoa};
        for (int k = 0; k < 6 && k < std::max(nlhs, 1); ++k)
            plhs[k] = qd_mex_init_output(out[k], n_link, n_slot, k == 1 ? n_freq : n_fd);
        if (nlhs > 6)
            plhs[6] = qd_mex_init_output(&n_active, n_link);
    }

    arma::u32_vec *p_n_active = (nlhs > 6) ? &n_active : nullptr;
    CALL_QD(quadriga_lib::ssf_clusters(scenpar, tx_pos, rx_pos, lsp, rnd, delay, power, aod, eod, aoa, eoa, method,
                                       rnd_freq, lsp_anchor, eod_offset_deg, abs_toa, gr_eps, o2i, n_cluster, p_n_active));
}
