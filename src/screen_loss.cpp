// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_shared.hpp"

#include <cmath>
#include <stdexcept>

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# screen_loss
Loss of rays by rectangular screens near the receiver

- People, vehicles and other objects near a terminal block some of its rays. This function computes the loss of each ray
  by rectangular screens with the knife-edge model of blockage model B (TR 38.901 clause 7.6.4.2, eqs. (7.6-29) and
  (7.6-30)), per screen and frequency, and sums the losses of all screens in dB
- The screens model the blockers (Table 7.6.4.2-5); their positions, sizes and motion are inputs of the caller
- Pass the result as `ray_loss_dB` to [[gbsm_channel]], one column per snapshot (Notes)

## Declaration:
```
arma::mat quadriga_lib::screen_loss(
    const double_list &center_freq,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::vec &aoa,
    const arma::vec &eoa,
    const double_mat &screen_pos,
    const double_mat &screen_size,
    const arma::u32_vec &path_type = {},
    const arma::mat &lbs_pos = {});
```

## Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx position in [m]; used by LOS rays; `[3, 1]` or `[1, 3]`
- **`rx_pos`** — Rx position in [m]; `[3, 1]` or `[1, 3]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in [rad], GCS; not used by LOS rays; `[n_ray]`
- **`screen_pos`** — Screen centers in [m]; `[3, n_screen]`, `n_screen = 0` allowed; one screen also `[1, 3]`
- **`screen_size`** — Width and height of each screen in [m], finite and > 0; `[2, n_screen]`; one screen also `[1, 2]`
- **`path_type`** *(optional)* — Path type, 0 = LOS, 1 = GR, 2 = NLOS; omitted: all NLOS; `[n_ray]`
- **`lbs_pos`** *(optional)* — Last-bounce scatterer positions in [m], one column per ray as the path data of
  [[ssf_paths]] and [[channel]]; columns of LOS rays are not used; omitted: the plane-wave form of the TR; `[3, n_ray]`

## Returns:
- Loss `loss_dB` in [dB], >= 0 (used by [[gbsm_channel]] as `ray_loss_dB`); `[n_ray, n_freq]`

## Notes:
- **Geometry**: each screen is turned about its center to face the ray, with horizontal top and bottom edges. The edge
  distances are those of the screen center in ray coordinates: along the direction from the Rx toward the source of the
  ray (`aoa`, `eoa`), horizontal across it (along `(-sin(aoa), cos(aoa), 0)`, also for a vertical ray), and
  perpendicular to both
- **Path types**: LOS rays (`path_type` 0) arrive from the Tx, whatever `aoa` and `eoa` say (e.g. angles of ray data at
  other positions), and use the path difference over both ends with the Tx as the source.
  NLOS and GR rays use, as in the TR, the distance to the receiver only (a plane wave: screens beyond the last scatterer
  also attenuate), or with `lbs_pos` the path difference over both ends with their last-bounce scatterer as the source
  (GR: the specular point). GR rays are not covered by the TR. A screen behind the receiver, and in the two-end forms
  one beyond the source, gives no loss
- **Use with [[gbsm_channel]]**: per snapshot, `center_freq` = `rays.center_freq(i_freq)`, the snapshot
  positions as `tx_pos`, `rx_pos`, and as angles `rays.aoa`, `rays.eoa` (`"phase"`) or the angles of [[ssf_paths]] at
  the snapshot (`"drift"`; its rows are the kept rays, placed with `ray_ind`); `lbs_pos` from `rays.lbs_pos` after
  [[ssf_scatterers]] or from `ssf_paths` (`"drift"` only; empty: plane wave), in the order of the angles; the column is
  one snapshot of `ray_loss_dB`
- **Screens near the transmitter**: exchange the ends (departure angles, positions, `fbs_pos` for `lbs_pos`)
- **Errors**: throws `std::invalid_argument` for invalid input

## See also:
- [[gbsm_channel]] (applies the loss per ray and snapshot)
- [[layout_screens]] (screens in a layout, applied by its channel functions)
- [[ssf_paths]] (arrival angles at moved positions)
MD!*/

arma::mat quadriga_lib::screen_loss(const double_list &center_freq_in,
                                    const double_mat &tx_pos_in,
                                    const double_mat &rx_pos_in,
                                    const arma::vec &aoa,
                                    const arma::vec &eoa,
                                    const double_mat &screen_pos_in,
                                    const double_mat &screen_size_in,
                                    const arma::u32_vec &path_type,
                                    const arma::mat &lbs_pos)
{
    const arma::vec &center_freq = center_freq_in.vec();
    const arma::mat tx_pos = tx_pos_in.view<double>(), rx_pos = rx_pos_in.view<double>();
    const arma::mat screen_pos = screen_pos_in.view<double>(true); // [1, 3] = one screen
    arma::mat screen_size = screen_size_in.view<double>();
    if (screen_size.n_rows == 1 && screen_size.n_cols == 2) // [1, 2] = one screen
        screen_size = screen_size.t();
    if (!center_freq.is_finite() || arma::any(center_freq <= 0.0))
        throw std::invalid_argument("Input 'center_freq' must be finite and > 0.");
    for (const auto &p : {std::make_pair(&tx_pos, "tx_pos"), std::make_pair(&rx_pos, "rx_pos")})
    {
        if (p.first->n_elem != 3)
            throw std::invalid_argument("Input '" + std::string(p.second) + "' must have 3 elements.");
        if (!p.first->is_finite())
            throw std::invalid_argument("Input '" + std::string(p.second) + "' must be finite.");
    }
    const arma::uword n_ray = aoa.n_elem, n_freq = center_freq.n_elem;
    if (eoa.n_elem != n_ray)
        throw std::invalid_argument("Inputs 'aoa' and 'eoa' must have the same number of elements.");
    if (!aoa.is_finite() || !eoa.is_finite())
        throw std::invalid_argument("Inputs 'aoa' and 'eoa' must be finite.");
    if (!path_type.empty() && path_type.n_elem != n_ray)
        throw std::invalid_argument("Input 'path_type' must have n_ray elements.");
    if (arma::any(path_type > 2u))
        throw std::invalid_argument("Input 'path_type' must be 0, 1 or 2.");
    const arma::uword n_scr = screen_pos.empty() ? 0 : screen_pos.n_cols; // empty of any shape: no screens
    if (n_scr > 0 && screen_pos.n_rows != 3)
        throw std::invalid_argument("Input 'screen_pos' must have 3 rows.");
    if (screen_size.n_elem != 2 * n_scr || (n_scr > 0 && screen_size.n_rows != 2))
        throw std::invalid_argument("Input 'screen_size' must have 2 rows and n_screen columns.");
    if (!screen_pos.is_finite())
        throw std::invalid_argument("Input 'screen_pos' must be finite.");
    if (!screen_size.is_finite() || arma::any(arma::vectorise(screen_size) <= 0.0))
        throw std::invalid_argument("Input 'screen_size' must be finite and > 0.");
    if (!lbs_pos.empty() && (lbs_pos.n_rows != 3 || lbs_pos.n_cols != n_ray))
        throw std::invalid_argument("Input 'lbs_pos' must have 3 rows and n_ray columns.");
    if (!lbs_pos.is_finite())
        throw std::invalid_argument("Input 'lbs_pos' must be finite.");

    const double pi = 3.141592653589793, *T = tx_pos.memptr(), *R = rx_pos.memptr();
    auto dist = [&](const double *a) { return std::sqrt((a[0] - R[0]) * (a[0] - R[0]) + (a[1] - R[1]) * (a[1] - R[1]) +
                                                        (a[2] - R[2]) * (a[2] - R[2])); };
    const double r_tx = dist(T);
    arma::vec k_pi(n_freq); // pi / lambda
    for (arma::uword k = 0; k < n_freq; ++k)
        k_pi(k) = pi * center_freq(k) / qd_speed_of_light;

    arma::mat loss(n_ray, n_freq, arma::fill::zeros);
    for (arma::uword i = 0; i < n_ray; ++i)
    {
        // Ray coordinates: u along the arrival direction, y horizontal across it, z perpendicular to both. A LOS ray
        // arrives from the Tx, whatever 'aoa' and 'eoa' say (e.g. the angles of ray data at other positions)
        const bool is_los = !path_type.empty() && path_type(i) == 0;
        double az = aoa(i), el = eoa(i);
        if (is_los && r_tx > 0.0)
            az = std::atan2(T[1] - R[1], T[0] - R[0]), el = std::asin(std::max(-1.0, std::min(1.0, (T[2] - R[2]) / r_tx)));
        const double ca = std::cos(az), sa = std::sin(az), ce = std::cos(el), se = std::sin(el);
        const double u[3] = {ce * ca, ce * sa, se}, y[3] = {-sa, ca, 0.0}, z[3] = {-se * ca, -se * sa, ce};
        // Both ends (D1 + D2 - r) for LOS with the Tx as source, and for NLOS and GR with their last-bounce scatterer
        // (plane wave of the TR: source at infinity, the far-end term is 0)
        const double r = is_los ? r_tx : lbs_pos.empty() ? arma::datum::inf : dist(lbs_pos.colptr(i));
        for (arma::uword s = 0; s < n_scr; ++s)
        {
            const double *c = screen_pos.colptr(s), d[3] = {c[0] - R[0], c[1] - R[1], c[2] - R[2]};
            const double x = u[0] * d[0] + u[1] * d[1] + u[2] * d[2];
            if (x <= 0.0 || x >= r) // behind the receiver, or beyond the source
                continue;
            const double o[2] = {z[0] * d[0] + z[1] * d[1] + z[2] * d[2], y[0] * d[0] + y[1] * d[1]}; // h, w views
            const double sz[2] = {screen_size(1, s), screen_size(0, s)};
            // Path differences of the two edges per view (D1 - r' or D1 + D2 - r, in a form without cancellation, so
            // that an edge on the ray gives 0, not a negative rounding error) and the edge signs. The TR rule (+ for
            // both edges if the ray passes through the screen in that view, else - for the edge with the shorter
            // path) is the sign of the edge offset taken outward: + for the lower edge at or below the ray and the
            // upper edge at or above it
            double dd[2][2], sg[2][2];
            for (int v = 0; v < 2; ++v)
                for (int e = 0; e < 2; ++e)
                {
                    const double b = o[v] + (e == 0 ? -0.5 : 0.5) * sz[v], b2 = b * b;
                    dd[v][e] = b2 / (std::sqrt(x * x + b2) + x) + b2 / (std::sqrt((r - x) * (r - x) + b2) + r - x);
                    sg[v][e] = ((e == 0) ? b <= 0.0 : b >= 0.0) ? 1.0 : -1.0;
                }
            for (arma::uword k = 0; k < n_freq; ++k)
            {
                double F[2] = {0.0, 0.0};
                for (int v = 0; v < 2; ++v)
                    for (int e = 0; e < 2; ++e)
                        F[v] += std::atan(sg[v][e] * 0.5 * pi * std::sqrt(k_pi(k) * dd[v][e])) / pi;
                const double a = 1.0 - F[0] * F[1]; // > 0 for finite screens; rounding can reach 0 (huge screens)
                loss(i, k) += (a > 0.0) ? -20.0 * std::log10(a) : arma::datum::inf;
            }
        }
    }
    return loss;
}
