// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_gbsm.hpp"

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# ssf_paths
Antenna-free paths of one link at one position

- Turns the rays of one link ([[gbsm_rays]]) into propagation paths at new Tx and Rx positions near the ray-data
  positions: path gains with the link gain, lengths, polarization matrices and on request angles and scatterers. Pass
  them to a channel function with your own antennas, or write them to a QRT file
- Mobility, how the paths follow the moved ends: `"phase"` (plane waves; lengths and angles stay those of the rays, the
  phase of each path turns with the displacement, TR 38.901 eq. (7.5-22)) or `"drift"` (spherical waves; the scatterers
  of [[ssf_scatterers]] stay fixed, lengths and angles follow the ends). `"auto"`: `"phase"` for the TR methods,
  `"drift"` for `"quadriga"`
- `"phase"`: use the outputs with [[get_channels_planar]] and the arrays at the positions of `rays`. `"drift"`: use them
  at the new positions with [[get_channels_spherical]] or [[get_channels_multifreq]], or pass them to
  [[qrt_paths_from_scatterers]]. [[gbsm_single_link_channel]] does this for one link with its antennas
- Each end may move only a limited distance from the ray-data position: about 0.1 to 1 m in `"phase"` and 1.5 to 12 m in
  `"drift"` (Notes); beyond it, draw new rays

## Declaration:
```
void quadriga_lib::ssf_paths(
    const gbsm_rays &rays,
    const double_list &link_gain_dB,
    arma::mat &path_gain,
    arma::vec &path_length,
    arma::cube &polmat,
    const std::string &mobility = "auto",
    const double_mat &tx_pos = {},
    const double_mat &rx_pos = {},
    const double_list &kf_ratio = {},
    const flag_list &flags = {},
    arma::vec *aod = nullptr,
    arma::vec *eod = nullptr,
    arma::vec *aoa = nullptr,
    arma::vec *eoa = nullptr,
    arma::mat *fbs_pos = nullptr,
    arma::mat *lbs_pos = nullptr,
    arma::u32_vec *path_type = nullptr,
    arma::uvec *ray_ind = nullptr);
```

## Inputs:
- **`rays`** — Ray data of the link, see [[gbsm_rays]]
- **`link_gain_dB`** — Link gain (see Terms) at the position in [dB], per frequency; 0 for data from paths; `[n_freq]`
- **`mobility`** *(optional)* — `"phase"`, `"drift"` or `"auto"`, see above
- **`tx_pos`**, **`rx_pos`** *(optional)* — Tx and Rx position in [m]; omitted: the positions of `rays`; `[3, 1]` or
  `[1, 3]`
- **`kf_ratio`** *(optional)* — K-factor at the position over the K-factor of the rays, KF(position) / KF(drop), >= 0,
  per frequency; omitted: 1; `[n_freq]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"oxygen"`: oxygen absorption of TR 38.901 clause 7.6.1

## Outputs:
- **`path_gain`** — Path gains (linear); `[n_path, n_freq]`
- **`path_length`** — Path lengths in [m]; `[n_path]`
- **`polmat`** — Polarization transfer matrices, layout as in [[gbsm_rays]]; `[8, n_path, n_freq]`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** *(optional)* — Departure and arrival angles in [rad], GCS; `[n_path]`
- **`fbs_pos`**, **`lbs_pos`** *(optional)* — Scatterer positions in [m]; `[3, n_path]`, `[3, 0]` in `"phase"`
- **`path_type`** *(optional)* — Path type, 0 = LOS, 1 = GR, 2 = NLOS; `[n_path]`
- **`ray_ind`** *(optional)* — Index of the ray in `rays`, 0-based, e.g. for `rays.tap(ray_ind)`; `[n_path]`

## Notes:
- **Kept rays**: LOS and GR rays always (also at zero power) and NLOS rays with power > 0 at some frequency; paths in
  ray order
- **Path quantities** per mobility:

| Quantity | `"phase"` | `"drift"` |
| --- | --- | --- |
| Path length | Tx-Rx distance of `rays` + c·delay | Polyline Tx, FBS, LBS, Rx; LOS direct line; GR via the specular point |
| Angles | Ray data | Geometry: towards FBS and LBS, LOS direct line, GR towards the image points |
| `polmat` | Ray `polmat` times the displacement phase | Ray `polmat`; GR recomputed when an end moved |
| `fbs_pos`, `lbs_pos` | `[3, 0]` | Scatterers of the rays; LOS midpoint of the direct line; GR specular point |

- **Arrays in `"phase"`**: with the arrays at the new positions instead of those of `rays`, the LOS path is no longer
  identified and the displacement phase counts twice, without an error
- **GR in `"drift"`** with an end moved (any coordinate differs from `rays`): GR power by the power law of `rays.method`
  (`(d3D / d_GR)²` for the TR methods, 1 for `"quadriga"`), GR `polmat` the scalar multiple of `diag(R_par, -R_perp)`
  (TR 38.901 eqs. (7.6-38), (7.6-39)) that best fits the stored matrix, which replaces a matrix of another form (e.g. a
  conjugated one). Fallback rays have their longer polyline, also at the positions of `rays`
- **Path gain** per frequency: the coefficient power; with `kf_ratio` LOS and GR are rescaled against NLOS so that the
  K-factor of the coefficient powers changes by `kf_ratio`, LOS + NLOS keep their sum; times `10^(link_gain_dB / 10)`;
  with the flag `"oxygen"` times the absorption of TR 38.901 clause 7.6.1 (Table 7.6.1-1 at each frequency) over each
  path's own length, at the carrier only (no in-band variation of eq. (7.6-2))
- **Oxygen delay offset**: the offset τ_Δ of eq. (7.6-1) is not added: NLOS delays with the absolute time of arrival
  (`abs_toa` of [[ssf_clusters]]; [[generate_rays]] always passes it, and all shipped v19 NLOS and O2I files define it)
  already contain it as Δτ. TR 38.901 clause 7.6.3.2 sets τ_Δ = Δτ with clause 7.6.9; its use in clause 7.6.1 is an
  interpretation. In NLOS, the loss is too low only for `"38.901"` without this delay (no `abs_toa`, or a scenario file
  without `absTOA_mu`)
- **Validity** per moving end, with `b_eff` and `b_med` of [[gbsm_rays]]: `"phase"` up to about `sqrt(λ · b_eff / 8)`,
  typically 0.1 to 1 m at the carrier, about 0.15 to 0.35 m at the edges of a 400 MHz band; `"drift"` up to about
  `0.2 · b_med`, typically 1.5 to 12 m, new segment from `0.5 · b_med`; in `"drift"` each path length changes by at most
  the displacement. [[gbsm_single_link_channel]] reports the displacement relative to the limit
- **Errors**: throws `std::invalid_argument` for invalid input; in `"drift"` also without scatterers, and for a GR ray
  at moved ends without permittivity in `rays` or with an end below z = 0

## See also:
- [[gbsm_rays]] (input data, validity scales `b_eff` and `b_med`)
- [[gbsm_single_link_channel]] (channel coefficients of one link over a segment)
- [[gbsm_rays_from_paths]] (ray data from path data, e.g. of a QRT file)
- [[ssf_scatterers]] (scatterers for `"drift"`)
MD!*/

void quadriga_lib::ssf_paths(const gbsm_rays &rays,
                             const double_list &link_gain_dB_in,
                             arma::mat &path_gain,
                             arma::vec &path_length,
                             arma::cube &polmat,
                             const std::string &mobility,
                             const double_mat &tx_pos_in,
                             const double_mat &rx_pos_in,
                             const double_list &kf_ratio_in,
                             const flag_list &flags,
                             arma::vec *aod,
                             arma::vec *eod,
                             arma::vec *aoa,
                             arma::vec *eoa,
                             arma::mat *fbs_pos,
                             arma::mat *lbs_pos,
                             arma::u32_vec *path_type,
                             arma::uvec *ray_ind)
{
    const arma::mat tx_pos = tx_pos_in.view<double>();
    const arma::mat rx_pos = rx_pos_in.view<double>();
    const arma::vec &link_gain_dB = link_gain_dB_in.vec();
    const arma::vec &kf_ratio = kf_ratio_in.vec();
    // Validation; no output is touched before all checks passed
    const std::string err = rays.is_valid();
    if (!err.empty())
        throw std::invalid_argument(err);
    if (mobility != "phase" && mobility != "drift" && mobility != "auto")
        throw std::invalid_argument("Input 'mobility' must be 'phase', 'drift' or 'auto'.");
    const arma::uword n_ray = rays.n_ray(), n_freq = rays.n_freq();
    if (link_gain_dB.n_elem != n_freq)
        throw std::invalid_argument("Input 'link_gain_dB' must have n_freq elements.");
    if (!link_gain_dB.is_finite())
        throw std::invalid_argument("Input 'link_gain_dB' must be finite.");
    if (!tx_pos.empty())
        qd_xyz(tx_pos, "tx_pos");
    if (!rx_pos.empty())
        qd_xyz(rx_pos, "rx_pos");
    if (!kf_ratio.empty() && kf_ratio.n_elem != n_freq)
        throw std::invalid_argument("Input 'kf_ratio' must have n_freq elements.");
    qd_check_finite_nonneg(kf_ratio.memptr(), kf_ratio.n_elem, "kf_ratio");
    flags.check({"oxygen"});
    const bool oxygen = flags.has("oxygen");
    auto check = [&](const auto *out, const char *name)
    {
        qd_check_alias(out, name, &rays.tx_pos, &rays.rx_pos, &rays.center_freq, &rays.delay, &rays.power, &rays.aod,
                       &rays.eod, &rays.aoa, &rays.eoa, &rays.polmat, &rays.path_type, &rays.tap, &rays.gr_eps,
                       &rays.fbs_pos, &rays.lbs_pos, &rays.fallback, &link_gain_dB, &tx_pos, &rx_pos, &kf_ratio);
    };
    check(&polmat, "polmat"), check(path_type, "path_type"), check(ray_ind, "ray_ind");
    const arma::mat *outputs[8] = {&path_gain, &path_length, aod, eod, aoa, eoa, fbs_pos, lbs_pos};
    const char *names[8] = {"path_gain", "path_length", "aod", "eod", "aoa", "eoa", "fbs_pos", "lbs_pos"};
    for (int i = 0; i < 8; ++i)
        check(outputs[i], names[i]);
    qd_check_alias_list(outputs, names);

    const bool drift = mobility == "drift" || (mobility == "auto" && rays.method == "quadriga");
    const double *T0 = rays.tx_pos.memptr(), *R0 = rays.rx_pos.memptr();
    const double *T = !tx_pos.empty() ? tx_pos.memptr() : T0, *R = !rx_pos.empty() ? rx_pos.memptr() : R0;
    const bool moved = T[0] != T0[0] || T[1] != T0[1] || T[2] != T0[2] || R[0] != R0[0] || R[1] != R0[1] ||
                       R[2] != R0[2]; // exact: the positions of rays reproduce the drop geometry
    const bool gr_new = drift && moved && arma::any(rays.path_type == 1);
    if (drift && n_ray > 0 && rays.fbs_pos.n_cols != n_ray)
        throw std::invalid_argument("Mobility 'drift' needs 'rays.fbs_pos' and 'rays.lbs_pos'; solve the scatterers "
                                    "first.");
    if (gr_new && rays.gr_eps.empty())
        throw std::invalid_argument("Input 'rays.gr_eps' is required to recompute the ground reflection away from "
                                    "the positions of 'rays'.");
    if (gr_new && (T[2] < 0.0 || R[2] < 0.0))
        throw std::invalid_argument("Ground reflection requires z >= 0 in 'tx_pos' and 'rx_pos'.");

    // Kept rays: LOS and GR always, NLOS with power > 0 at some frequency
    std::vector<arma::uword> keep;
    for (arma::uword i = 0; i < n_ray; ++i)
        if (rays.path_type(i) != 2 || arma::any(rays.power.row(i) > 0.0))
            keep.push_back(i);
    const arma::uword n_path = (arma::uword)keep.size(), n_sc = drift ? n_path : 0;

    // Outputs
    path_gain.set_size(n_path, n_freq);
    path_length.set_size(n_path);
    polmat.set_size(8, n_path, n_freq);
    for (arma::vec *v : {aod, eod, aoa, eoa})
        if (v != nullptr)
            v->set_size(n_path);
    for (arma::mat *m : {fbs_pos, lbs_pos})
        if (m != nullptr)
            m->set_size(3, n_sc);
    if (path_type != nullptr)
        path_type->set_size(n_path);
    if (ray_ind != nullptr)
        ray_ind->set_size(n_path);

    const double c0 = qd_speed_of_light, pi2 = 6.283185307179586;

    // K rescale per frequency (TR coefficient powers with K' = kf_ratio·K_c, K_c = S_L / S_N the K-factor of the
    // coefficient powers): a_L = r·(S_L + S_N) / (r·S_L + S_N) for LOS and GR, a_N = (S_L + S_N) / (r·S_L + S_N)
    // for NLOS, so that LOS + NLOS keep their sum; r·S_L + S_N = 0 gives a_L = 0, a_N = 1
    arma::vec a_L(n_freq, arma::fill::ones), a_N(n_freq, arma::fill::ones), lin(n_freq), alpha(n_freq);
    for (arma::uword k = 0; k < n_freq; ++k)
    {
        double S_L = 0.0, S_N = 0.0;
        for (arma::uword i = 0; i < n_ray; ++i)
            (rays.path_type(i) == 0 ? S_L : S_N) += (rays.path_type(i) == 1) ? 0.0 : rays.power(i, k);
        const double r = !kf_ratio.empty() ? kf_ratio(k) : 1.0, q = r * S_L + S_N;
        if (S_L + S_N > 0.0)
            a_L(k) = (q > 0.0) ? r * (S_L + S_N) / q : 0.0, a_N(k) = (q > 0.0) ? (S_L + S_N) / q : 1.0;
        lin(k) = std::pow(10.0, 0.1 * link_gain_dB(k));
        alpha(k) = oxygen ? qd_gbsm_oxygen(rays.center_freq(k)) : 0.0; // each path's own length, τ_Δ is not added
    }

    // Ground reflection at the ray-data and the new positions: specular point G, Fresnel coefficients and power law
    // g = (d3D / d_GR')², d_GR' = max(d_GR, 1e-5), for the TR methods, 1 for quadriga
    double G[3];
    qd_gbsm_specular_point(T, R, G);
    const double mid[3] = {0.5 * (T[0] + R[0]), 0.5 * (T[1] + R[1]), 0.5 * (T[2] + R[2])};
    const double R_img[3] = {R[0], R[1], -R[2]}, T_img[3] = {T[0], T[1], -T[2]};
    auto gr_law = [&](const double *a, const double *b)
    {
        const double d3D = qd_gbsm_dist(a, b), d2D = std::hypot(b[0] - a[0], b[1] - a[1]);
        const double d_gr = std::max(std::sqrt(d2D * d2D + (a[2] + b[2]) * (a[2] + b[2])), 1e-5);
        return (rays.method == "quadriga") ? 1.0 : (d3D / d_gr) * (d3D / d_gr);
    };
    const double g_ratio = gr_new && gr_law(T0, R0) > 0.0 ? gr_law(T, R) / gr_law(T0, R0) : 1.0;

    const double dT[3] = {T[0] - T0[0], T[1] - T0[1], T[2] - T0[2]}, dR[3] = {R[0] - R0[0], R[1] - R0[1], R[2] - R0[2]};
    const double d3D_0 = qd_gbsm_dist(T0, R0);
    for (arma::uword p = 0; p < n_path; ++p)
    {
        const arma::uword i = keep[p];
        const unsigned type = rays.path_type(i);
        double L = d3D_0 + c0 * rays.delay(i), ang[4] = {rays.aod(i), rays.eod(i), rays.aoa(i), rays.eoa(i)};
        double proj = 0.0;                 // "phase": r_rx·dR + r_tx·dT
        const double *F = mid, *B = mid; // "drift": scatterers of the path
        if (!drift)
        {
            const double ce = std::cos(ang[1]), ca = std::cos(ang[3]);
            proj = ce * std::cos(ang[0]) * dT[0] + ce * std::sin(ang[0]) * dT[1] + std::sin(ang[1]) * dT[2] +
                   ca * std::cos(ang[2]) * dR[0] + ca * std::sin(ang[2]) * dR[1] + std::sin(ang[3]) * dR[2];
        }
        else if (type == 2)
        {
            F = rays.fbs_pos.colptr(i), B = rays.lbs_pos.colptr(i);
            L = qd_gbsm_dist(T, F) + qd_gbsm_dist(F, B) + qd_gbsm_dist(B, R);
            qd_gbsm_direction(T, {F, B, R}, ang[0], ang[1]), qd_gbsm_direction(R, {B, F, T}, ang[2], ang[3]);
        }
        else if (type == 0)
        {
            L = qd_gbsm_dist(T, R);
            qd_gbsm_direction(T, {R}, ang[0], ang[1]), qd_gbsm_direction(R, {T}, ang[2], ang[3]);
        }
        else // GR: angles towards the image points, also defined for an end on the ground
        {
            F = G, B = G, L = qd_gbsm_dist(T, G) + qd_gbsm_dist(G, R);
            qd_gbsm_direction(T, {R_img}, ang[0], ang[1]), qd_gbsm_direction(R, {T_img}, ang[2], ang[3]);
        }

        for (arma::uword k = 0; k < n_freq; ++k)
        {
            const double *m0 = rays.polmat.slice_memptr(k) + 8 * i;
            double *m = polmat.slice_memptr(k) + 8 * p, P = rays.power(i, k);
            for (int e = 0; e < 8; ++e)
                m[e] = m0[e];
            if (!drift) // displacement phase exp(j·2·pi·f/c·(r_rx·dR + r_tx·dT)), TR eq. (7.5-22)
            {
                const double ph = pi2 * rays.center_freq(k) / c0 * proj, cp = std::cos(ph), sp = std::sin(ph);
                for (int e = 0; e < 8; e += 2)
                    m[e] = m0[e] * cp - m0[e + 1] * sp, m[e + 1] = m0[e] * sp + m0[e + 1] * cp;
            }
            else if (type == 1 && gr_new)
            {
                // M(t) = q·diag(R_par(t), -R_perp(t)) with q = <D_0, M_0> / |D_0|²_F the scalar that best maps
                // D_0 = diag(R_par, -R_perp) at the ray-data positions to the stored M_0 (<X, Y> = sum conj(X)·Y);
                // exact at the ray-data positions and continuous for any complex scalar multiple; D_0 = 0 keeps M_0
                std::complex<double> par0, per0, par, per;
                qd_gbsm_fresnel(rays.gr_eps(k), T0[2], R0[2], std::hypot(R0[0] - T0[0], R0[1] - T0[1]), par0, per0);
                qd_gbsm_fresnel(rays.gr_eps(k), T[2], R[2], std::hypot(R[0] - T[0], R[1] - T[1]), par, per);
                const double nD = std::norm(par0) + std::norm(per0);
                if (nD > 0.0)
                {
                    const std::complex<double> q = (std::conj(par0) * std::complex<double>(m0[0], m0[1]) -
                                                    std::conj(per0) * std::complex<double>(m0[6], m0[7])) /
                                                   nD;
                    const std::complex<double> a = q * par, b = -q * per;
                    m[0] = a.real(), m[1] = a.imag(), m[2] = m[3] = m[4] = m[5] = 0.0, m[6] = b.real(), m[7] = b.imag();
                }
                P *= g_ratio; // GR power law of the method
            }
            P *= (type == 2 ? a_N(k) : a_L(k)) * lin(k);
            path_gain(p, k) = (alpha(k) > 0.0) ? P * std::pow(10.0, -alpha(k) * L * 1e-4) : P;
        }

        path_length(p) = L;
        double *out[4] = {aod ? aod->memptr() : nullptr, eod ? eod->memptr() : nullptr, aoa ? aoa->memptr() : nullptr,
                          eoa ? eoa->memptr() : nullptr};
        for (int q = 0; q < 4; ++q)
            if (out[q] != nullptr)
                out[q][p] = ang[q];
        for (int j = 0; j < 3 && drift; ++j)
        {
            if (fbs_pos != nullptr)
                (*fbs_pos)(j, p) = F[j];
            if (lbs_pos != nullptr)
                (*lbs_pos)(j, p) = B[j];
        }
        if (path_type != nullptr)
            (*path_type)(p) = type;
        if (ray_ind != nullptr)
            (*ray_ind)(p) = i;
    }
}
