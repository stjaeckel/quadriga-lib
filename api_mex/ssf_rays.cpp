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
# SSF_RAYS
Rays of a set of links from their clusters

- Splits the clusters of [[ssf_clusters]] into rays and returns one ray struct ([[gbsm_rays]]) per link (TR 38.901
  clause 7.5 steps 7 to 10): per ray the delay, power, angles, polarization with its initial phase, path type and tap
  index. [[gbsm_single_link_channel]] turns these into channel coefficients with the antennas
- Optional TR features: the rays of large bandwidths and arrays (methods `_LB`, clause 7.6.2.2), visibility regions at
  the BS (flag `'sns'`, clause 7.6.14.1.3) and polarization power variability (flag `'polvar'`, clause 7.6.16)
- A pure function of the clusters, the LSPs and the random values, without a seed: a link does not depend on the other
  links of the call. `fbs_pos`, `lbs_pos` and `fallback` stay empty (see [[ssf_scatterers]])

## Usage:
```
rays = quadriga_lib.ssf_rays( scenpar, tx_pos, rx_pos, center_freq, lsp, lsp_mu, lsp_sigma, delay, ...
    power, aod, eod, aoa, eoa, rnd_ray, method, i_freq, gr_eps, flags, rnd_cluster );
```

## Inputs:
- **`scenpar`** — Scenario parameters; used: `NumClusters`, `NumSubPaths`, the `PerCluster*` fields, `GR_enabled`,
  `PolVar_sigma`, the `SNS_*` fields with `'sns'`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`center_freq`** — Carrier frequencies in [Hz]; `[n_freq]`
- **`lsp`**, **`lsp_mu`**, **`lsp_sigma`** — LSPs, log-domain means and std from [[lsp_generate]], slices and units as
  there; used: the ESD mean and the XPR mean and std, the XPR LSP for `'quadriga'`; `[n_link, n_freq, 8]`
- **`delay`**, **`power`**, **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Cluster delays, powers and angles, outputs 1 to
  6 of [[ssf_clusters]] in this order (`n_slot` slots); `power` `[n_link, n_slot, n_freq]`, the others
  `[n_link, n_slot, n_freq]` for `'38.901_MF'` and `'38.901_MF_LB'`, else `[n_link, n_slot, 1]`
- **`rnd_ray`** — `'ray'` sets from [[gbsm_draw]] (`n_gen` columns); TR methods: slice `k` = set `k`,
  `[n_link, n_gen, n_freq]`, or only the set of `i_freq`, `[n_link, n_gen]`; `'quadriga'`: the shared set
  (`set_id = 0`), `[n_link, n_gen]`
- **`method`** — Method of [[ssf_clusters]]: `'38.901'`, `'38.901_MF'`, `'38.901_LB'`, `'38.901_MF_LB'` or `'quadriga'`;
  see the table in the Notes; default: `'38.901'`
- **`i_freq`** — TR methods: index into `center_freq`, 1-based; `'quadriga'`: must be 1; default: 1
- **`gr_eps`** *(optional)* — Complex ground permittivity from [[lsp_generate]]; required if `GR_enabled`, else
  ignored; `[n_link, n_freq]`
- **`flags`** — Options, a char array or a cell array of char arrays ([usage
  notes](mex_api.html#sec-general-usage-notes)); default (omitted or `[]`): `{'random'}`; `{}` = none; a given list
  replaces the default list
  - `'polvar'`: TR methods: polarization power variability of clause 7.6.16 on the NLOS rays, with std `PolVar_sigma`
    (field default 0: no effect)
  - `'random'`: random initial phases; without it, all initial phases 0
  - `'sns'`: visibility regions at the Tx (Notes), written to the field `vis_region` of the rays; needs `rnd_cluster`;
    all methods
- **`rnd_cluster`** *(optional)* — Shared `'cluster'` set of [[gbsm_draw]] drawn with the flag `'sns'` of
  [[gbsm_init]]; required by `'sns'`, else ignored; `[n_link, 13·N + 5]`

## Output:
- **`rays`** — Ray structs, one per link, TR methods at frequency `i_freq` only; `[1, n_link]` struct array

## Notes:
- **Ray layout** per link, fixed per scenario: ray 1 LOS, 2 GR (if `GR_enabled`), then ray `m` of NLOS cluster `n` (both
  from 1) at `1 + G + (n - 1)·M + m` (`G` = 1 with GR, `M` = `NumSubPaths`); clusters at power 0 keep their rays at
  power 0
- **LOS and GR rays**: delay, angles and power of their slot; Jones matrix diag(1, -1) (LOS), GR as in [[ssf_clusters]]
- **NLOS rays** by the method, table below: offsets scaled by the cluster spreads `PerClusterAS_D`, `PerClusterAS_A`,
  `PerClusterES_A` and the cluster ESD of eq. (7.5-20), `PerClusterES_D_scale`·10^(`lsp_mu` of ESD), or `PerClusterES_D`
  if the scale is 0; coupling (step 8, not for the `_LB` methods): within a cluster or sub-cluster, the ray with the
  k-th smallest value of a quantity's rank block gets the k-th smallest offset, separately for AOD, AOA, EOD and EOA
- **c_DS**, the cluster DS of Table 7.5-6: `max(PerClusterDS_min, PerClusterDS + PerClusterDS_gamma·lg f')` ns with
  `f' = max(center_freq/1e9, PerClusterDS_fc_min)`; 3.91 ns where `PerClusterDS` = 0
- **Methods**:

| Method | `'38.901'`, `'38.901_MF'` | `'38.901_LB'`, `'38.901_MF_LB'` (clause 7.6.2.2) | `'quadriga'` |
| --- | --- | --- | --- |
| Frequencies per call | `i_freq` only; slice `i_freq` of `rnd_ray`; `'38.901'` takes one frequency | as `'38.901'`, `'38.901_MF'` | all; one geometry, per frequency powers, XPR and Jones matrices; the shared `'ray'` set |
| Offsets | Table 7.5-3, coupled (step 8) | c·α, α = 4·Φ(x) - 2 of blocks 0 to 3 (item 1) | Table 7.5-3, coupled |
| Angles | offsets added to azimuth and elevation, elevation folded at the poles (step 7) | as `'38.901'` | offset pattern rotated to the cluster direction; equal at elevation 0 |
| Ray delays | cluster delay; sub-clusters + 0, 1.28, 2.56 c_DS (Table 7.5-5) | cluster delay + 2·c_DS·(u - min of u in the cluster), u of block 14 (item 2) | cluster delay + 2·c_DS·(u - mean of u in the cluster), u of block 14; negative delays set to 0 |
| Ray powers | P_n / `NumSubPaths` | P_n·w_m / Σ w, w_m = exp(-2·u_m - √2·Σ\|α\|) over the four angles (item 3, eq. (7.6-6) in the form of clause 8.4) | P_n / `NumSubPaths` |
| Taps | sub-cluster of the two strongest clusters (`NumSubPaths` = 20), else cluster | cluster | cluster |
| Polarization | XPR and four initial phases per ray (steps 9, 10) | as `'38.901'` | rotation model of QuaDRiGa: one phase, XPR per ray and per cluster |
| c_DS, cluster ESD | at frequency `i_freq` | at frequency `i_freq` | mean over the frequencies |

- **`NumSubPaths` other than 20** (TR offsets): below 20, the first values of a reordered Table 7.5-3, shifted to mean 0
  and scaled to rms 1; above 20, Laplacian quantiles at the rms of Table 7.5-3; no sub-clusters
- **Sub-clusters** (step 11): the two clusters of largest power at frequency `i_freq` (equal powers: lower index first),
  rays at the positions 1-10, 11-16 and 17-20 (TR rays 1-8, 19, 20; 9-12, 17, 18; 13-16); every tap is a contiguous
  block of rays
- **`_LB` methods**: `NumSubPaths` is the number of rays M of eq. (7.6-8); [[init_link_states]] sets it from the
  bandwidth and the BS array; a tap holds rays of different delays, so wide bands need the rays, not the taps
- **`'quadriga'` polarization**: the polarization matrix refers to the end with the larger z, then x, then y
  (coordinates within 1 mm count as equal; the Tx if all tie), so UTs dropped separately at equal heights may get
  transposed matrices
- **Visibility regions** (flag `'sns'`, TR 38.901 clause 7.6.14.1.3, spatial non-stationarity at the TRP; fields
  `SNS_*`): a cluster, LOS counted as one, is affected if its value x_n < Pr_sns, with Pr_sns per link from
  Normal(`SNS_mu`, `SNS_sigma`²) truncated to [0, 1] (exact inverse CDF). An affected cluster is fully visible only in
  a rectangle a × b at one corner of the Tx array, with $V_n = A \exp(-(P_{max} - P_n)/R) + B + \delta_n$ clipped to
  [0, 1], a/W uniform in [V_n, 1] and b/H = V_n/(a/W) (A, B, R = `SNS_A`, `SNS_B`, `SNS_R`; δ_n of variance
  `SNS_delta_var`; A = 0 drops the term); P_n in [dB] is the cluster power at the frequency, LOS as a cluster by its
  K-factor share; the GR ray shares the LOS region
  - `vis_region` holds the region relative to the array size and to the cluster: the horizontal side as a global azimuth
    (left or right of the departure azimuth of the cluster), the vertical side up or down, so that each Tx array applies
    it in its own orientation ([[gbsm_single_link_channel]]); the draws are the same for all frequencies, V_n follows
    the cluster powers of each frequency

## See also:
- [[ssf_clusters]] (the clusters)
- [[ssf_scatterers]] (scatterer positions and validity scales of one link)
- [[ssf_paths]] (paths of one link)
- [[gbsm_single_link_channel]] (channel coefficients from a ray struct)
- [[gbsm_rays_from_paths]] (ray struct from path data)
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
    const std::string method = (nrhs < 15) ? std::string("38.901") : qd_mex_get_string(prhs[14], "38.901", "method");
    const arma::uword i_freq = (nrhs < 16) ? 0 : qd_mex_get_index(prhs[15], "i_freq"); // 1-based -> 0-based
    arma::cx_mat gr_eps;
    if (nrhs > 16)
        qd_mex_get_complex_Mat<double>(prhs[16], "gr_eps", gr_eps, false);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 18) ? nullptr : prhs[17], {"random"}, "flags");
    const arma::mat rnd_cluster = (nrhs < 19) ? arma::mat() : qd_mex_get_Mat<double>(prhs[18], false, "rnd_cluster");


    // Output struct array in MATLAB memory, sizes from a completed copy of 'scenpar'; with an invalid 'scenpar' the
    // library call throws its message before any output is needed
    std::vector<quadriga_lib::gbsm_rays> rays;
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
        arma::uword N, M, G, n_ray, n_gen;
        qd_gbsm_ray_layout(sp, N, M, G, n_ray, n_gen);
        const arma::uword n_freq_out = (method == "quadriga") ? center_freq.n_elem : 1;
        plhs[0] = qd_mex_init_gbsm_rays(qd_gbsm_n_link(rx_pos), n_ray, n_freq_out, G == 1, false, rays, flags.has("sns"));
    }

    CALL_QD(quadriga_lib::ssf_rays(scenpar, tx_pos, rx_pos, center_freq, lsp, lsp_mu, lsp_sigma, delay, power, aod,
                                   eod, aoa, eoa, rnd_ray, rays, method, i_freq, gr_eps, flags, rnd_cluster));

    // The method string cannot be aliased
    for (size_t l = 0; l < rays.size(); ++l)
        mxSetField(plhs[0], (mwIndex)l, "method", mxCreateString(rays[l].method.c_str()));
}
