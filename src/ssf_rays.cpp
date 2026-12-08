// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "quadriga_lib.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_gbsm.hpp"
#include "qd_helpers_sns.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Ray offsets alpha_m of M rays per unit cluster spread, ascending
// - M = 20: the 20 values of Table 7.5-3
// - M < 20: the first M values o of a reordered Table 7.5-3, alpha = (o - mean(o)) / rms(o - mean(o));
//   mean 0 and rms 1, not symmetric; M = 1 gives 0
// - M > 20: Laplacian quantiles q_k = -ln(2·(1 - j_k / (M + 1))), j_k = M - K + k, k = 1 ... K = floor(M / 2), the
//   set {0 if M is odd, +-q_k} scaled to the rms of Table 7.5-3; symmetric, the largest offset grows with M
static std::vector<double> qd_ray_offsets(arma::uword M)
{
    const double ng[20] = {-0.8844, 1.1481, 0.6797, -1.1481, -0.6797, 1.5195, -0.0447, 0.3715, -1.5195, -0.2492,
                           -0.5129, 0.5129, 0.8844, -2.1551, -0.1413, 0.1413, 0.0447, 2.1551, -0.3715, 0.2492};
    auto rms = [](const std::vector<double> &v)
    {
        double s = 0.0;
        for (double x : v)
            s += x * x;
        return std::sqrt(s / (double)v.size());
    };
    std::vector<double> o;
    if (M == 20)
        for (double a : qd_table_7_5_3)
            o.push_back(a), o.push_back(-a);
    else if (M < 20)
    {
        double mean = 0.0;
        for (arma::uword m = 0; m < M; ++m)
            mean += ng[m] / (double)M;
        for (arma::uword m = 0; m < M; ++m)
            o.push_back(ng[m] - mean);
        const double r = rms(o);
        for (double &x : o)
            x = (r > 0.0) ? x / r : 0.0;
    }
    else
    {
        std::vector<double> table;
        for (double a : qd_table_7_5_3)
            table.push_back(a), table.push_back(-a);
        const arma::uword K = M / 2;
        if (M % 2 == 1)
            o.push_back(0.0);
        for (arma::uword k = 1; k <= K; ++k)
        {
            const double q = -std::log(2.0 * (1.0 - (double)(M - K + k) / (double)(M + 1)));
            o.push_back(q), o.push_back(-q);
        }
        const double scale = rms(table) / rms(o);
        for (double &x : o)
            x *= scale;
    }
    std::sort(o.begin(), o.end());
    return o;
}

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# ssf_rays
Rays of a set of links from their clusters

- Splits the clusters of [[ssf_clusters]] into rays and writes one [[gbsm_rays]] object per link (TR 38.901 clause 7.5
  steps 7 to 10): per ray the delay, power, angles, polarization with its initial phase, path type and tap index.
  [[gbsm_single_link_channel]] turns these into channel coefficients with the antennas
- Optional TR features: the rays of large bandwidths and arrays (methods `_LB`, clause 7.6.2.2), visibility regions at
  the BS (flag `"sns"`, clause 7.6.14.1.3) and polarization power variability (flag `"polvar"`, clause 7.6.16)
- A pure function of the clusters, the LSPs and the random values, without a seed: a link does not depend on the other
  links of the call. `fbs_pos`, `lbs_pos` and `fallback` stay empty (see [[ssf_scatterers]])

## Declaration:
```
void quadriga_lib::ssf_rays(
    const std::unordered_map<std::string, double> &scenpar,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const double_list &center_freq,
    const arma::cube &lsp,
    const arma::cube &lsp_mu,
    const arma::cube &lsp_sigma,
    const arma::cube &delay,
    const arma::cube &power,
    const arma::cube &aod,
    const arma::cube &eod,
    const arma::cube &aoa,
    const arma::cube &eoa,
    const arma::cube &rnd_ray,
    std::vector<gbsm_rays> &rays,
    const std::string &method = "38.901",
    arma::uword i_freq = 0,
    const arma::cx_mat &gr_eps = arma::cx_mat(),
    const flag_list &flags = {"random"},
    const arma::mat &rnd_cluster = arma::mat());
```

## Inputs:
- **`scenpar`** — Scenario parameters; used: `NumClusters`, `NumSubPaths`, the `PerCluster*` keys, `GR_enabled`,
  `PolVar_sigma`, the `SNS_*` keys with `"sns"`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`center_freq`** — Carrier frequencies in [Hz]; `[n_freq]`
- **`lsp`**, **`lsp_mu`**, **`lsp_sigma`** — LSPs, log-domain means and std from [[lsp_generate]], slices and units as
  there; used: the ESD mean and the XPR mean and std, the XPR LSP for `"quadriga"`; `[n_link, n_freq, 8]`
- **`delay`**, **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Cluster delays and angles from [[ssf_clusters]] (`n_slot`
  slots); `[n_link, n_slot, n_freq]` for the multi-frequency methods `"38.901_MF"` and `"38.901_MF_LB"`, else
  `[n_link, n_slot, 1]`
- **`power`** — Cluster powers from [[ssf_clusters]]; `[n_link, n_slot, n_freq]`
- **`rnd_ray`** — `"ray"` sets from [[gbsm_draw]] (`n_gen` columns); TR methods: slice `k` = set `k`,
  `[n_link, n_gen, n_freq]`, or only the set of `i_freq`, `[n_link, n_gen, 1]`; `"quadriga"`: the shared set,
  `[n_link, n_gen, 1]`
- **`method`** *(optional)* — Method of [[ssf_clusters]]: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or
  `"quadriga"`; see the table
- **`i_freq`** *(optional)* — TR methods: index into `center_freq`, 0-based; `"quadriga"`: must be 0
- **`gr_eps`** *(optional)* — Ground permittivity from [[lsp_generate]]; required if `GR_enabled`, else ignored;
  `[n_link, n_freq]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: `{"random"}`; a
  given list replaces the default list
  - `"polvar"`: TR methods: polarization power variability of clause 7.6.16 on the NLOS rays, with std `PolVar_sigma`
    (key default 0: no effect)
  - `"random"`: random initial phases; without it, all initial phases 0
  - `"sns"`: visibility regions at the Tx (Notes), written to `vis_region` of the rays; needs `rnd_cluster`; all methods
- **`rnd_cluster`** *(optional)* — Shared `"cluster"` set of [[gbsm_draw]] drawn with the flag `"sns"` of [[gbsm_init]];
  required by `"sns"`, else ignored; `[n_link, 13·N + 5]`

## Output:
- **`rays`** — Ray data, one entry per link, TR methods at frequency `i_freq` only; resized to `n_link`, existing
  entries are overwritten (their memory is reused); `[n_link]`

## Notes:
- **Ray layout** per link, fixed per scenario: index 0 LOS, 1 GR (if `GR_enabled`), then ray `m` of NLOS cluster `n` at
  `1 + G + n·M + m` (`G` = 1 with GR, `M` = `NumSubPaths`); clusters at power 0 keep their rays at power 0
- **LOS and GR rays**: delay, angles and power of their slot; Jones matrix diag(1, -1) (LOS), GR as in [[ssf_clusters]]
- **NLOS rays** by the method, table below: offsets scaled by the cluster spreads `PerClusterAS_D`, `PerClusterAS_A`,
  `PerClusterES_A` and the cluster ESD of eq. (7.5-20), `PerClusterES_D_scale`·10^(`lsp_mu` of ESD), or `PerClusterES_D`
  if the scale is 0; coupling (step 8, not for the `_LB` methods): within a cluster or sub-cluster, the ray with the
  k-th smallest value of a quantity's rank block gets the k-th smallest offset, separately for AOD, AOA, EOD and EOA
- **c_DS**, the cluster DS of Table 7.5-6: `max(PerClusterDS_min, PerClusterDS + PerClusterDS_gamma·lg f')` ns with
  `f' = max(center_freq/1e9, PerClusterDS_fc_min)`; 3.91 ns where `PerClusterDS` = 0
- **Methods**:

| Method | `"38.901"`, `"38.901_MF"` | `"38.901_LB"`, `"38.901_MF_LB"` (clause 7.6.2.2) | `"quadriga"` |
| --- | --- | --- | --- |
| Frequencies per call | `i_freq` only; slice `i_freq` of `rnd_ray`; `"38.901"` takes one frequency | as `"38.901"`, `"38.901_MF"` | all; one geometry, per frequency powers, XPR and Jones matrices; the shared "ray" set |
| Offsets | Table 7.5-3, coupled (step 8) | c·α, α = 4·Φ(x) - 2 of blocks 0 to 3 (item 1) | Table 7.5-3, coupled |
| Angles | offsets added to azimuth and elevation, elevation folded at the poles (step 7) | as `"38.901"` | offset pattern rotated to the cluster direction; equal at elevation 0 |
| Ray delays | cluster delay; sub-clusters + 0, 1.28, 2.56 c_DS (Table 7.5-5) | cluster delay + 2·c_DS·(u - min of u in the cluster), u of block 14 (item 2) | cluster delay + 2·c_DS·(u - mean of u in the cluster), u of block 14; negative delays set to 0 |
| Ray powers | P_n / `NumSubPaths` | P_n·w_m / Σ w, w_m = exp(-2·u_m - √2·Σ\|α\|) over the four angles (item 3, eq. (7.6-6) in the form of clause 8.4) | P_n / `NumSubPaths` |
| Taps | sub-cluster of the two strongest clusters (`NumSubPaths` = 20), else cluster | cluster | cluster |
| Polarization | XPR and four initial phases per ray (steps 9, 10) | as `"38.901"` | rotation model of QuaDRiGa: one phase, XPR per ray and per cluster |
| c_DS, cluster ESD | at frequency `i_freq` | at frequency `i_freq` | mean over the frequencies |

- **`NumSubPaths` other than 20** (TR offsets): below 20, the first values of a reordered Table 7.5-3, shifted to mean 0
  and scaled to rms 1; above 20, Laplacian quantiles at the rms of Table 7.5-3; no sub-clusters
- **Sub-clusters** (step 11): the two clusters of largest power at frequency `i_freq` (equal powers: lower index first),
  rays at the positions 0-9, 10-15 and 16-19 (TR rays 1-8, 19, 20; 9-12, 17, 18; 13-16); every tap is a contiguous block
  of rays
- **`_LB` methods**: `NumSubPaths` is the number of rays M of eq. (7.6-8); [[init_link_states]] sets it from the
  bandwidth and the BS array; a tap holds rays of different delays, so wide bands need the rays, not the taps
- **`"quadriga"` polarization**: the polarization matrix refers to the end with the larger z, then x, then y
  (coordinates within 1 mm count as equal; the Tx if all tie), so UTs dropped separately at equal heights may get
  transposed matrices
- **Visibility regions** (flag `"sns"`, TR 38.901 clause 7.6.14.1.3, spatial non-stationarity at the TRP; keys `SNS_*`):
  a cluster, LOS counted as one, is affected if its value x_n < Pr_sns, with Pr_sns per link from Normal(`SNS_mu`,
  `SNS_sigma`²) truncated to [0, 1] (exact inverse CDF). An affected cluster is fully visible only in a rectangle a × b
  at one corner of the Tx array, with $V_n = A \exp(-(P_{max} - P_n)/R) + B + \delta_n$ clipped to [0, 1], a/W uniform
  in [V_n, 1] and b/H = V_n/(a/W) (A, B, R = `SNS_A`, `SNS_B`, `SNS_R`; δ_n of variance `SNS_delta_var`; A = 0 drops the
  term); P_n in [dB] is the cluster power at the frequency, LOS as a cluster by its K-factor share; the GR ray shares
  the LOS region
  - `vis_region` holds the region relative to the array size and to the cluster: the horizontal side as a global azimuth
    (left or right of the departure azimuth of the cluster), the vertical side up or down, so that each Tx array applies
    it in its own orientation ([[gbsm_single_link_channel]]); the draws are the same for all frequencies, V_n follows
    the cluster powers of each frequency

## See also:
- [[ssf_clusters]] (the clusters)
- [[gbsm_rays]] (attributes of the output)
- [[ssf_paths]] (paths of one link)
MD!*/

void quadriga_lib::ssf_rays(const std::unordered_map<std::string, double> &scenpar,
                            const double_mat &tx_pos_in,
                            const double_mat &rx_pos_in,
                            const double_list &center_freq_in,
                            const arma::cube &lsp,
                            const arma::cube &lsp_mu,
                            const arma::cube &lsp_sigma,
                            const arma::cube &delay,
                            const arma::cube &power,
                            const arma::cube &aod,
                            const arma::cube &eod,
                            const arma::cube &aoa,
                            const arma::cube &eoa,
                            const arma::cube &rnd_ray,
                            std::vector<gbsm_rays> &rays,
                            const std::string &method,
                            arma::uword i_freq,
                            const arma::cx_mat &gr_eps,
                            const flag_list &flags,
                            const arma::mat &rnd_cluster)
{
    const arma::mat tx_pos = tx_pos_in.view<double>();
    const arma::mat rx_pos = rx_pos_in.view<double>();
    const arma::vec &center_freq = center_freq_in.vec();

    // Validation, before the output is touched
    const qd_gbsm_method_t mt = qd_gbsm_method(method);
    const bool m_tr = mt.tr, m_mf = mt.mf, m_qd = mt.qd, lb = mt.lb;
    const bool pol_qd = m_qd; // rotation polarization model of QuaDRiGa
    flags.check({"polvar", "random", "sns"});
    const bool polvar = flags.has("polvar"), random = flags.has("random");
    const bool sns = flags.has("sns");
    if (polvar && m_qd)
        throw std::invalid_argument("Flag 'polvar' applies to the TR methods only.");

    std::unordered_map<std::string, double> sp = scenpar;
    quadriga_lib::scenpar_validate(sp);
    arma::uword N, M, G, n_ray, n_gen;
    qd_gbsm_ray_layout(sp, N, M, G, n_ray, n_gen);
    const arma::mat tx = qd_gbsm_cols(tx_pos), rx = qd_gbsm_cols(rx_pos);
    qd_gbsm_check_links(&tx, &rx);
    qd_gbsm_check_fc(center_freq);
    const arma::uword n_link = rx.n_cols, F = center_freq.n_elem, n_slot = 1 + G + N;
    if (m_tr && F > 1)
        throw std::invalid_argument(
            "Input 'center_freq' must have one element for method '" + method + "'; use a multi-frequency method for several frequencies.");
    if (!m_qd && i_freq >= F)
        throw std::invalid_argument("Input 'i_freq' is out of range for " + std::to_string(F) + " frequencies.");
    if (m_qd && i_freq != 0)
        throw std::invalid_argument("Input 'i_freq' must select the first frequency for method 'quadriga'.");

    auto has_size = [](const arma::cube &c, arma::uword r, arma::uword n_col, arma::uword n_sl)
    { return c.n_rows == r && c.n_cols == n_col && c.n_slices == n_sl; };
    const std::pair<const arma::cube *, const char *> stats[3] = {{&lsp, "lsp"}, {&lsp_mu, "lsp_mu"}, {&lsp_sigma, "lsp_sigma"}};
    for (const auto &x : stats)
        if (!has_size(*x.first, n_link, F, 8))
            throw std::invalid_argument("Input '" + std::string(x.second) + "' must have size [n_link, n_freq, 8].");
    const std::pair<const arma::cube *, const char *> geo[5] = {
        {&delay, "delay"}, {&aod, "aod"}, {&eod, "eod"}, {&aoa, "aoa"}, {&eoa, "eoa"}};
    for (const auto &x : geo)
        if (!has_size(*x.first, n_link, n_slot, m_mf ? F : 1))
            throw std::invalid_argument("Input '" + std::string(x.second) +
                                        "' must have size [n_link, n_slot, n_freq] for the methods '38.901_MF' and "
                                        "'38.901_MF_LB', else [n_link, n_slot, 1].");
    if (!has_size(power, n_link, n_slot, F))
        throw std::invalid_argument("Input 'power' must have size [n_link, n_slot, n_freq].");
    if (n_gen == 0 ? rnd_ray.n_elem != 0 : !(has_size(rnd_ray, n_link, n_gen, 1) || (!m_qd && has_size(rnd_ray, n_link, n_gen, F))))
        throw std::invalid_argument("Input 'rnd_ray' must have size [n_link, " + std::to_string(n_gen) +
                                    ", n_freq] or [n_link, " + std::to_string(n_gen) + ", 1] for the TR methods or [n_link, " +
                                    std::to_string(n_gen) + ", 1] for 'quadriga'.");
    if (G)
        qd_gbsm_check_gr(gr_eps, n_link, F, tx, rx);
    // Visibility regions at the Tx (TR 38.901 clause 7.6.14.1.3): the shared "cluster" set with its SNS columns
    qd_sns_par snsp;
    if (sns)
    {
        const arma::uword n_c = 9 * N + (arma::uword)qd_sns_n_gen(N);
        if (rnd_cluster.n_rows != n_link || rnd_cluster.n_cols != n_c)
            throw std::invalid_argument("Input 'rnd_cluster' must have size [n_link, " + std::to_string(n_c) +
                                        "] for 'sns': the shared \"cluster\" set drawn with the flag 'sns'.");
        if (!rnd_cluster.is_finite())
            throw std::invalid_argument("Input 'rnd_cluster' must be finite.");
        for (arma::uword c = 9 * N; c < n_c; ++c)
        {
            if ((c >= 10 * N && c < 11 * N) || c == 13 * N + 1) // delta values, Normal
                continue;
            if (arma::any(rnd_cluster.col(c) < 0.0) || arma::any(rnd_cluster.col(c) > 1.0))
                throw std::invalid_argument("Values of the uniform SNS columns of 'rnd_cluster' must be in [0, 1].");
        }
        snsp.mu = sp.at("SNS_mu"), snsp.sigma = sp.at("SNS_sigma"), snsp.A = sp.at("SNS_A"), snsp.B = sp.at("SNS_B");
        snsp.R = sp.at("SNS_R"), snsp.delta_std = std::sqrt(sp.at("SNS_delta_var"));
    }

    // Values used: the TR methods read frequency i_freq (geometry slice i_freq for "38.901_MF", else 0), "quadriga"
    // all frequencies
    const arma::uword k0 = m_qd ? 0 : i_freq, k1 = m_qd ? F - 1 : i_freq, g = m_mf ? i_freq : 0;
    for (const auto &x : geo)
        if (!x.first->slice(g).is_finite())
            throw std::invalid_argument("Input '" + std::string(x.second) + "' must be finite.");
    for (arma::uword k = k0; k <= k1; ++k)
    {
        qd_check_finite_nonneg(power.slice_memptr(k), power.n_elem_slice, "power");
    }
    for (arma::uword k = k0; k <= k1; ++k)
        for (arma::uword l = 0; l < n_link; ++l)
            if (!std::isfinite(lsp_mu(l, k, 5)) || !std::isfinite(lsp_mu(l, k, 7)))
                throw std::invalid_argument("Input 'lsp_mu' must be finite.");
    for (arma::uword k = k0; k <= k1; ++k)
        for (arma::uword l = 0; l < n_link; ++l)
            if (!(std::isfinite(lsp_sigma(l, k, 7)) && lsp_sigma(l, k, 7) >= 0.0))
                throw std::invalid_argument("Input 'lsp_sigma' must be finite and >= 0.");
    for (arma::uword k = k0; k <= k1 && pol_qd; ++k)
        for (arma::uword l = 0; l < n_link; ++l)
            if (!(std::isfinite(lsp(l, k, 7)) && lsp(l, k, 7) > 0.0))
                throw std::invalid_argument("Input 'lsp' must be finite and > 0.");
    if (n_gen > 0 && !rnd_ray.slice(rnd_ray.n_slices > 1 ? i_freq : 0).is_finite())
        throw std::invalid_argument("Input 'rnd_ray' must be finite.");
    const arma::uword NM = N * M, b14 = 13 * NM + N; // first column of block 14
    const arma::uword r_slice = rnd_ray.n_slices > 1 ? i_freq : 0; // slice of rnd_ray: set i_freq, or the one slice given
    if ((m_qd || lb) && n_gen > 0)
    {
        const arma::mat x = rnd_ray.slice(r_slice).cols(b14, n_gen - 1);
        if (arma::any(arma::vectorise(x) < 0.0) || arma::any(arma::vectorise(x) > 1.0))
            throw std::invalid_argument("Values of block 14 of 'rnd_ray' must be in [0, 1].");
    }
    auto check = [&](const auto &m)
    {
        qd_check_alias(&m, "rays", &tx_pos, &rx_pos, &center_freq, &lsp, &lsp_mu, &lsp_sigma, &delay, &power, &aod,
                       &eod, &aoa, &eoa, &rnd_ray, &gr_eps);
    };
    for (const gbsm_rays &r : rays)
        check(r.tx_pos), check(r.rx_pos), check(r.center_freq), check(r.delay), check(r.power), check(r.aod),
            check(r.eod), check(r.aoa), check(r.eoa), check(r.polmat), check(r.path_type), check(r.tap),
            check(r.gr_eps), check(r.fbs_pos), check(r.lbs_pos), check(r.fallback), check(r.vis_region);

    if (rays.size() != n_link)
        rays.resize(n_link);
    if (n_link == 0)
        return;

    // Ray offsets per unit cluster spread, ascending: all M offsets for an unsplit cluster; at M = 20 the three
    // sub-cluster groups of Table 7.5-5 at the ray positions 0-9 (TR rays 1-8, 19, 20), 10-15 (TR rays 9-12, 17,
    // 18) and 16-19 (TR rays 13-16), from the magnitudes a_k of TR rays 2k - 1 and 2k
    const std::vector<double> off_all = qd_ray_offsets(M);
    std::vector<double> off_sub[3];
    if (M == 20)
    {
        const int grp[3][5] = {{0, 1, 2, 3, 9}, {4, 5, 8, -1, -1}, {6, 7, -1, -1, -1}};
        for (int i = 0; i < 3; ++i)
        {
            for (int a : grp[i])
                if (a >= 0)
                    off_sub[i].push_back(-qd_table_7_5_3[a]), off_sub[i].push_back(qd_table_7_5_3[a]);
            std::sort(off_sub[i].begin(), off_sub[i].end());
        }
    }

    // c_DS of frequency i_freq (TR methods) or the mean over all frequencies ("quadriga", the value of gbsm_draw)
    const double pi = arma::datum::pi, d2r = pi / 180.0, sqrt_half = std::sqrt(0.5);
    const double c_asd = sp.at("PerClusterAS_D"), c_asa = sp.at("PerClusterAS_A"), c_zsa = sp.at("PerClusterES_A");
    const double zsd_scale = sp.at("PerClusterES_D_scale"), c_zsd0 = sp.at("PerClusterES_D");
    const double pv_sigma = sp.at("PolVar_sigma");
    double c_ds = 0.0;
    for (arma::uword k = k0; k <= k1; ++k)
        c_ds += qd_gbsm_cds(sp, center_freq(k));
    c_ds /= (double)(k1 - k0 + 1);
    const bool tx_single = tx.n_cols != n_link, rotation = m_qd; // angle model of QuaDRiGa
    const arma::uword Fo = k1 - k0 + 1; // output frequencies

    // Elevation in [rad] of the zenith angle 90 deg - el_c + off (in [deg]), folded at 180 deg (used for ZOA and ZOD)
    auto fold = [d2r](double el_c, double off)
    { return qd_gbsm_elev(90.0 - el_c / d2r + off); };

    // Ray direction of the rotation angle model: the offset direction (azimuth a, elevation e in [rad]) rotated by
    // R = Rz(az_c)·Ry(-el_c), which maps (1, 0, 0) to the cluster direction; equal to the additive model at el_c = 0
    auto rotate = [](double az_c, double el_c, double a, double e, double &az, double &el)
    {
        const double ce = std::cos(el_c), se = std::sin(el_c), ca = std::cos(az_c), sa = std::sin(az_c);
        const double v[3] = {std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)};
        const double w[3] = {ce * ca * v[0] - sa * v[1] - se * ca * v[2], ce * sa * v[0] + ca * v[1] - se * sa * v[2],
                             se * v[0] + ce * v[2]};
        az = qd_gbsm_wrap(std::atan2(w[1], w[0])), el = std::atan2(w[2], std::sqrt(w[0] * w[0] + w[1] * w[1]));
    };

    auto one_link = [&](arma::uword l)
    {
        const arma::uword t = tx_single ? 0 : l;
        gbsm_rays &r = rays[l];

        // Sizes; attributes of the right size are written in place
        r.method = method;
        // Positions are matrices (a [1, 3] position keeps its shape); all other members are vectors
        if (r.tx_pos.n_elem != 3)
            r.tx_pos.set_size(3);
        if (r.rx_pos.n_elem != 3)
            r.rx_pos.set_size(3);
        r.center_freq.set_size(Fo), r.delay.set_size(n_ray);
        r.aod.set_size(n_ray), r.eod.set_size(n_ray), r.aoa.set_size(n_ray), r.eoa.set_size(n_ray);
        r.path_type.set_size(n_ray), r.tap.set_size(n_ray);
        r.power.set_size(n_ray, Fo);
        r.polmat.set_size(8, n_ray, Fo);
        if (G)
            r.gr_eps = gr_eps.row(l).cols(k0, k1).st();
        else if (!r.gr_eps.empty())
            r.gr_eps.reset();
        for (auto *x : {&r.fbs_pos, &r.lbs_pos})
            if (!x->empty())
                x->reset();
        if (!r.fallback.empty())
            r.fallback.reset();
        for (arma::uword i = 0; i < 3; ++i)
            r.tx_pos(i) = tx(i, t), r.rx_pos(i) = rx(i, l);
        for (arma::uword k = k0; k <= k1; ++k)
            r.center_freq(k - k0) = center_freq(k);
        r.polmat.zeros();

        // LOS and GR rays: the slot values; Jones matrices diag(1, -1) (TR 38.901 eq. (7.5-29)) and
        // diag(R_par, -R_perp) / R with R² = (abs(R_par)² + abs(R_perp)²) / 2 (eqs. (7.6-38) to (7.6-40); R = 0 gives 0)
        const double dx = rx(0, l) - tx(0, t), dy = rx(1, l) - tx(1, t);
        for (arma::uword s = 0; s < 1 + G; ++s)
        {
            r.delay(s) = delay(l, s, g);
            r.aod(s) = aod(l, s, g), r.eod(s) = eod(l, s, g), r.aoa(s) = aoa(l, s, g), r.eoa(s) = eoa(l, s, g);
            r.path_type(s) = (unsigned)s, r.tap(s) = (unsigned)(3 * s);
        }
        for (arma::uword k = k0; k <= k1; ++k)
        {
            const arma::uword o = k - k0;
            r.power(0, o) = power(l, 0, k), r.polmat(0, 0, o) = 1.0, r.polmat(6, 0, o) = -1.0;
            if (!G)
                continue;
            r.power(1, o) = power(l, 1, k);
            std::complex<double> R_par, R_perp;
            qd_gbsm_fresnel(gr_eps(l, k), tx(2, t), rx(2, l),
                            std::sqrt(dx * dx + dy * dy), R_par, R_perp);
            const double R = std::sqrt(0.5 * (std::norm(R_par) + std::norm(R_perp)));
            if (R > 0.0)
                r.polmat(0, 1, o) = R_par.real() / R, r.polmat(1, 1, o) = R_par.imag() / R,
                               r.polmat(6, 1, o) = -R_perp.real() / R, r.polmat(7, 1, o) = -R_perp.imag() / R;
        }

        // Visibility regions: one per cluster slot and frequency (powers of that frequency, LOS as a cluster), copied
        // to the rays of the slot (ray layout 0 LOS, 1 GR, then 1 + G + n·M + m); GR takes the LOS region
        if (sns)
        {
            r.vis_region.set_size(4, n_ray, Fo);
            arma::vec Ps(n_slot), As(n_slot);
            arma::mat reg;
            for (arma::uword s = 0; s < n_slot; ++s)
                As(s) = aod(l, s, g);
            for (arma::uword k = k0; k <= k1; ++k)
            {
                for (arma::uword s = 0; s < n_slot; ++s)
                    Ps(s) = power(l, s, k);
                qd_sns_link_regions(snsp, Ps, As, G, N, rnd_cluster, l, reg);
                double *V = r.vis_region.slice_memptr(k - k0);
                for (arma::uword i = 0; i < n_ray; ++i)
                {
                    const arma::uword s = (i < 1 + G) ? i : 1 + G + (i - 1 - G) / M;
                    std::memcpy(V + 4 * i, reg.colptr(s), 4 * sizeof(double));
                }
            }
        }
        else if (!r.vis_region.empty())
            r.vis_region.reset();
        if (N == 0)
            return;

        // Split (TR 38.901 clause 7.5 step 11, TR methods with M = 20 only): the two clusters of the largest
        // coefficient power > 0 at frequency i_freq, equal powers in cluster order
        arma::uword split_a = N, split_b = N; // N = none
        for (arma::uword n = 0; n < N && M == 20 && !m_qd && !lb; ++n)
        {
            const double p = power(l, 1 + G + n, i_freq);
            if (!(p > 0.0))
                continue;
            if (split_a == N || p > power(l, 1 + G + split_a, i_freq))
                split_b = split_a, split_a = n;
            else if (split_b == N || p > power(l, 1 + G + split_b, i_freq))
                split_b = n;
        }

        // Owner end of the rotation polarization model: the end of larger z, then x, then y, where the ends differ
        // by more than 1 mm; the Tx if all three tie. The Rx as owner transposes the matrix (swap reciprocity)
        bool rx_owner = false;
        for (arma::uword i : {2, 0, 1})
            if (std::abs(rx(i, l) - tx(i, t)) > 1e-3)
            {
                rx_owner = rx(i, l) > tx(i, t);
                break;
            }

        // Spreads in [deg] per rank block (0 AOD, 1 AOA, 2 ZOD, 3 ZOA); c_ZSD of eq. (7.5-20), "quadriga": the mean
        // over the frequencies
        double c_zsd = 0.0;
        for (arma::uword k = k0; k <= k1; ++k)
            c_zsd += zsd_scale > 0.0 ? zsd_scale * std::pow(10.0, lsp_mu(l, k, 5)) : c_zsd0;
        c_zsd /= (double)Fo;
        const double c_spread[4] = {c_asd, c_asa, c_zsd, c_zsa};
        std::vector<double> xr(n_gen); // the values of the link, contiguous
        for (arma::uword c = 0; c < n_gen; ++c)
            xr[c] = rnd_ray.at(l, c, r_slice);
        auto x = [&](arma::uword b, arma::uword n, arma::uword m)
        { return xr[b * NM + n * M + m]; };
        std::vector<arma::uword> order(M);
        std::vector<double> alpha(4 * M), w(lb ? M : 0); // offset per rank block and ray position; _LB ray weights

        for (arma::uword n = 0; n < N; ++n)
        {
            const arma::uword s = 1 + G + n;
            const bool split = n == split_a || n == split_b;

            // Coupling (step 8): within each group of ray positions, the ray with the k-th smallest value of the
            // rank block gets the k-th smallest offset of the group (equal values: lower position first)
            const arma::uword n_grp = split ? 3 : 1, first[3] = {0, 10, 16}, size[3] = {split ? 10 : M, 6, 4};
            for (arma::uword q = 0; q < 4 && !lb; ++q)
                for (arma::uword i = 0; i < n_grp; ++i)
                {
                    const std::vector<double> &A = split ? off_sub[i] : off_all;
                    for (arma::uword j = 0; j < size[i]; ++j)
                        order[j] = first[i] + j;
                    std::stable_sort(order.begin(), order.begin() + size[i],
                                     [&](arma::uword a, arma::uword b)
                                     { return x(q, n, a) < x(q, n, b); });
                    for (arma::uword j = 0; j < size[i]; ++j)
                        alpha[q * M + order[j]] = A[j];
                }

            // "quadriga" ray delays: tau'' = 2·c_DS·u (u of block 14, Uniform), minus the mean over the cluster;
            // negative delays are set to 0
            double tau_mean = 0.0;
            for (arma::uword m = 0; m < M && m_qd; ++m)
                tau_mean += 2.0 * c_ds * xr[b14 + n * M + m];
            tau_mean /= (double)M;

            // _LB methods (TR 38.901 clause 7.6.2.2 items 1 to 3): offsets alpha = 4·Phi(x) - 2 of blocks 0 to 3,
            // U(-2, 2), in place of the coupled table offsets; delays tau'' = 2·c_DS·u (u of block 14) minus the
            // cluster minimum; ray powers P_n·w_m / sum(w) with w_m = exp(-tau''_m / c_DS - sqrt(2)·(sum of abs(alpha)
            // over the four angles)), the form of clause 8.4 for eq. (7.6-6); tau''_m / c_DS = 2·u_m also for c_DS = 0
            double u_min = 1.0, w_sum = 0.0;
            for (arma::uword m = 0; m < M && lb; ++m)
                u_min = std::min(u_min, xr[b14 + n * M + m]);
            for (arma::uword m = 0; m < M && lb; ++m)
            {
                double s_abs = 0.0;
                for (arma::uword q = 0; q < 4; ++q)
                {
                    const double a = std::erfc(-x(q, n, m) * sqrt_half) * 2.0 - 2.0;
                    alpha[q * M + m] = a, s_abs += std::abs(a);
                }
                w[m] = std::exp(-2.0 * xr[b14 + n * M + m] - std::sqrt(2.0) * s_abs);
                w_sum += w[m];
            }

            for (arma::uword m = 0; m < M; ++m)
            {
                const arma::uword i = 1 + G + n * M + m, sub = split ? (m < 10 ? 0 : (m < 16 ? 1 : 2)) : 0;

                // Delay (TR methods: eq. (7.5-26), Table 7.5-5), tap, power P_n / M
                if (m_qd)
                    r.delay(i) = std::max(delay(l, s, g) + (2.0 * c_ds * xr[b14 + n * M + m] - tau_mean), 0.0);
                else if (lb)
                    r.delay(i) = delay(l, s, g) + 2.0 * c_ds * (xr[b14 + n * M + m] - u_min);
                else
                    r.delay(i) = delay(l, s, g) + (sub == 0 ? 0.0 : (sub == 1 ? 1.28 : 2.56)) * c_ds;
                r.tap(i) = (unsigned)(3 * s + sub), r.path_type(i) = 2;
                for (arma::uword k = k0; k <= k1; ++k)
                    r.power(i, k - k0) = lb ? power(l, s, k) * w[m] / w_sum : power(l, s, k) / (double)M;

                // Angles (step 7, eqs. (7.5-13), (7.5-18), (7.5-20)): offsets c·alpha_m in [deg]
                if (rotation)
                {
                    rotate(aod(l, s, g), eod(l, s, g), c_spread[0] * alpha[m] * d2r,
                           -c_spread[2] * alpha[2 * M + m] * d2r, r.aod(i), r.eod(i));
                    rotate(aoa(l, s, g), eoa(l, s, g), c_spread[1] * alpha[M + m] * d2r,
                           -c_spread[3] * alpha[3 * M + m] * d2r, r.aoa(i), r.eoa(i));
                }
                else
                {
                    r.aod(i) = qd_gbsm_wrap(aod(l, s, g) + c_spread[0] * alpha[m] * d2r);
                    r.aoa(i) = qd_gbsm_wrap(aoa(l, s, g) + c_spread[1] * alpha[M + m] * d2r);
                    r.eod(i) = fold(eod(l, s, g), c_spread[2] * alpha[2 * M + m]);
                    r.eoa(i) = fold(eoa(l, s, g), c_spread[3] * alpha[3 * M + m]);
                }

                // Initial phases 2·pi·Phi(x) - pi with the standard normal CDF Phi; 8-row layout of polmat: Re/Im of
                // theta-theta, phi-theta (Rx phi, Tx theta), theta-phi, phi-phi; phase blocks 5, 7, 6, 8
                const arma::uword block[4] = {5, 7, 6, 8};
                double ph[4];
                for (int e = 0; e < 4; ++e)
                    ph[e] = random ? pi * std::erfc(-x(block[e], n, m) * sqrt_half) - pi : 0.0;

                for (arma::uword k = k0; k <= k1; ++k)
                {
                    const arma::uword o = k - k0;
                    if (pol_qd)
                    {
                        // Polarization rotation model: XPR X in [dB] per ray (block 4) and per cluster (block 13)
                        // from the XPR LSP and 0.1 times its std; gamma = atan(10^(-X/20)), kappa likewise;
                        // J = e^(j·Phi)·[[cos(gamma)·e^(-j·kappa), sin(gamma)·e^(j·kappa)],
                        //                [sin(gamma)·e^(-j·kappa), -cos(gamma)·e^(j·kappa)]]
                        const double mu = 10.0 * std::log10(lsp(l, k, 7)), sg = 0.1 * lsp_sigma(l, k, 7);
                        const double gam = std::atan(std::pow(10.0, -(mu + sg * x(4, n, m)) / 20.0));
                        const double kap = std::atan(std::pow(10.0, -(mu + sg * xr[13 * NM + n]) / 20.0));
                        const double cg = std::cos(gam), sgm = std::sin(gam);
                        const std::complex<double> J[4] = {std::polar(cg, ph[0] - kap), std::polar(sgm, ph[0] - kap),
                                                           std::polar(sgm, ph[0] + kap), -std::polar(cg, ph[0] + kap)};
                        const int e8[4] = {0, rx_owner ? 2 : 1, rx_owner ? 1 : 2, 3}; // tt, pt, tp, pp
                        for (int e = 0; e < 4; ++e)
                            r.polmat(2 * e8[e], i, o) = J[e].real(), r.polmat(2 * e8[e] + 1, i, o) = J[e].imag();
                        continue;
                    }

                    // TR model (steps 9, 10, eqs. (7.5-21), (7.5-28)): XPR kappa = 10^(X/10), X = mu + sigma·x in
                    // [dB]; clause 7.6.16: powers eta_b = eta'_b·(2 + 2/kappa) / (eta'_tt + eta'_pp + (eta'_tp +
                    // eta'_pt)/kappa) with eta'_b = 10^(PolVar_sigma·x_b/10) (eqs. (7.6-61), (7.6-62)), blocks 9-12
                    const double ik = std::pow(10.0, -(lsp_mu(l, k, 7) + lsp_sigma(l, k, 7) * x(4, n, m)) / 10.0);
                    double amp[4] = {1.0, ik, ik, 1.0};
                    if (polvar)
                    {
                        double eta[4];
                        for (int e = 0; e < 4; ++e)
                            eta[e] = std::pow(10.0, pv_sigma * x(block[e] + 4, n, m) / 10.0);
                        const double nrm = (2.0 + 2.0 * ik) / (eta[0] + eta[3] + (eta[1] + eta[2]) * ik);
                        for (int e = 0; e < 4; ++e)
                            amp[e] *= eta[e] * nrm;
                    }
                    for (int e = 0; e < 4; ++e)
                    {
                        const double a = std::sqrt(amp[e]);
                        r.polmat(2 * e, i, o) = a * std::cos(ph[e]), r.polmat(2 * e + 1, i, o) = a * std::sin(ph[e]);
                    }
                }
            }
        }
    };

    // Exceptions (only std::bad_alloc can occur) must not leave the parallel region. Limit: 0.16 to 0.19 ms per link
    // (N = 19, M = 20; "quadriga" with the rotation models at two frequencies 0.3 ms); the default thread count is
    // 1.7 to 2.2 times faster than serial at 4 links (1.7 at 3)
    bool omp_failed = false;
    std::string omp_error;
#pragma omp parallel for if (n_link >= 4)
    for (long long l = 0; l < (long long)n_link; ++l)
    {
        OMP_SAFE_CALL(omp_failed, omp_error, one_link((arma::uword)l));
    }
    if (omp_failed)
        throw std::runtime_error(omp_error);
}
