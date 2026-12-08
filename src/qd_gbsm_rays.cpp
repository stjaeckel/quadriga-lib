// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_gbsm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Members of the class gbsm_rays: sizes, validation, the scatterer distance scales b_med and b_eff, and the
// two-bounce scatterer solver.

// b_med and b_eff: validation and the distance b of ray i from end e (0 Tx, 1 Rx) at the ray-data positions:
// NLOS end to FBS (Tx) or LBS (Rx), LOS d3D, GR the length via the specular point (image method)
static void qd_rays_check_freq(const quadriga_lib::gbsm_rays &r, arma::uword i_freq)
{
    const std::string err = r.is_valid();
    if (!err.empty())
        throw std::invalid_argument(err);
    if (i_freq >= r.n_freq())
        throw std::invalid_argument("Input 'i_freq' is out of range for " + std::to_string(r.n_freq()) +
                                    " frequencies.");
}

static double qd_rays_end_dist(const quadriga_lib::gbsm_rays &r, arma::uword i, int e)
{
    const double *T = r.tx_pos.memptr(), *R = r.rx_pos.memptr();
    const double *P = (r.path_type(i) == 2) ? (e == 0 ? r.fbs_pos.colptr(i) : r.lbs_pos.colptr(i)) : nullptr;
    const double R_img[3] = {R[0], R[1], -R[2]};
    if (P == nullptr) // LOS, GR
        return qd_gbsm_dist(T, (r.path_type(i) == 1) ? R_img : R);
    return qd_gbsm_dist(P, (e == 0) ? T : R);
}

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# gbsm_rays
Class for the ray data of one link (geometry-based stochastic model)

- Holds the rays of one link at one drop, without antennas: per ray the delay, power, departure and arrival angles and
  polarization, with the Tx and Rx positions the data refer to. [[gbsm_channel]] turns it into channel
  coefficients with the antennas, [[ssf_paths]] into paths at moved positions
- Written by [[ssf_rays]] (from the clusters of a scenario) or by [[gbsm_paths2rays]] (from path data, e.g. of a
  ray tracer); [[ssf_scatterers]] adds the scatterer positions that the mobility `"drift"` needs
- Plain data: set the attributes by name; the class does not normalize or reorder them, and its users check them with
  `is_valid()`

## Attributes:
| Attribute | Type, size | Meaning | Set by |
| --- | --- | --- | --- |
| `method` | `std::string`, default `"38.901"` | Model that made the rays: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; sets the GR power law and the default mobility | all |
| `tx_pos`, `rx_pos` | `arma::mat`, 3 elements; `[3, 1]` as written by the library | Tx and Rx position in [m] the ray data refer to | all |
| `center_freq` | `arma::vec`, `[n_freq]` | Carrier frequencies in [Hz] | all |
| `delay` | `arma::vec`, `[n_ray]` | Delays in [s] relative to the direct path, whose delay is the Tx-Rx distance / c | all |
| `power` | `arma::mat`, `[n_ray, n_freq]` | Ray powers (linear) without the link gain; for data from paths the path gain | all |
| `aod`, `eod`, `aoa`, `eoa` | `arma::vec`, `[n_ray]` | Departure and arrival azimuth and elevation in [rad], GCS | all |
| `polmat` | `arma::cube`, `[8, n_ray, n_freq]` | Polarization transfer (Jones) matrix of each ray including its initial phase: the 2×2 matrix in column-major order with real and imaginary parts interleaved, ReVV, ImVV, ReHV, ImHV, ReVH, ImVH, ReHH, ImHH (first letter Rx, second Tx; V = θ, H = φ) | all |
| `path_type` | `arma::u32_vec`, `[n_ray]` | 0 = LOS, 1 = GR (ground reflection), 2 = NLOS | all |
| `tap` | `arma::u32_vec`, `[n_ray]` | Tap index; the rays with equal index are summed into one tap. [[ssf_rays]] numbers them `3·s + k` with the slot `s` (0 LOS, then 1 GR if enabled, then the NLOS clusters) and `k` = 0, or 0 to 2 for the sub-clusters where [[ssf_rays]] splits a cluster (TR 38.901 step 11) | all |
| `gr_eps` | `arma::cx_vec`, `[n_freq]` or empty | Complex relative permittivity of the ground, imaginary part >= 0; needed only where a GR ray is recomputed (mobility `"drift"` with moved ends) | [[ssf_rays]], [[gbsm_paths2rays]] |
| `fbs_pos`, `lbs_pos` | `arma::mat`, `[3, n_ray]` or empty | First- and last-bounce scatterer of each ray in [m]; needed by the mobility `"drift"` | [[ssf_scatterers]], [[gbsm_paths2rays]] |
| `fallback` | `arma::u32_vec`, `[n_ray]` or empty | 1 where [[ssf_scatterers]] found no scatterers at least `d_min` from both ends that fit the delay; the ray then has its scatterers at `d_min` and a longer path than `delay` says | [[ssf_scatterers]] |
| `vis_region` | `arma::cube`, `[4, n_ray, n_freq]` or empty | Visibility region of each ray at the Tx array, see Notes | [[ssf_rays]] (flag `"sns"`) |

## Member functions:
| Member | Returns |
| --- | --- |
| `n_ray()` | Number of rays, length of `delay` |
| `n_freq()` | Number of frequencies, length of `center_freq` |
| `empty()` | `true` if `n_ray() == 0` |
| `is_valid()` | Empty string if the object is valid, else the message of the first failed check |
| `b_med(i_freq = 0)` | Validity scale of the mobility `"drift"` in [m], two values (Tx, Rx): the lower power-weighted median of the distances Tx to FBS and Rx to LBS over the NLOS rays with power > 0 at `i_freq` (0-based); see [[ssf_paths]]; NaN without scatterers or without NLOS power |
| `b_eff(i_freq = 0)` | Validity scale of the mobility `"phase"` in [m], two values (Tx, Rx): `sqrt(ΣP / Σ(P / b²))` over the rays with power `P > 0` at `i_freq`, `b` the distance to the source of the ray (the scatterer, for LOS the other end, for GR the path length); see [[ssf_paths]]; NaN without scatterers or without power |

## Notes:
- **Errors**: `b_med` and `b_eff` throw the `is_valid()` message for an invalid object and an error for
  `i_freq >= n_freq()`
- **Scatterers**: an object has scatterers when `fbs_pos` has `n_ray` columns (an empty object counts as having them).
  [[ssf_scatterers]] overwrites given scatterers, so solve rays without scatterers in a separate object and concatenate
  the attributes
- **Rays from another source**: when you add them to an object, give them tap indices it does not use yet; at most one LOS and one GR ray (checked by
  `is_valid()`) and one `method` for all rays
- **Visibility regions** (`vis_region`, TR 38.901 clause 7.6.14.1.3): only a rectangle at one corner of a large Tx
  array sees a ray in full
  - Per ray and frequency, `vis_region` holds four values: the azimuth in [rad] (GCS) that points to the visible side,
    the visible vertical side (+1 upper, -1 lower), and the width and height of the rectangle as parts of the array
    (0 to 1). Empty, or width and height 1: the whole array sees the ray
  - Elements outside the rectangle receive the ray weaker: [[gbsm_channel]] scales its amplitude at element `e` by
    $\sqrt{\alpha_e}$, $\alpha_e = \exp(-13\, d_e / D)$ (eq. (7.6-58)), with `d_e` the distance of the element from
    the rectangle and D the distance from the inner corner of the rectangle to the opposite corner of the array
  - Array axes: horizontal is the direction in which the elements spread most (local x-y plane), vertical the local
    z-axis; width and height refer to the spans of [[calc_aperture]]. The visible side is the end that points towards
    the azimuth (with `tx_orientation`), so co-sited sectors share a region but see it from their own orientation. A
    single element sees every ray in full
- **Extreme inputs**: extreme but finite inputs (e.g. an XPR of 1000 dB, `kf_ratio` or positions near the range of
  double) can give non-finite attributes or outputs; the consumer's `is_valid()` message then names the attribute, not
  the input
- **Versions**: later versions append attributes, so set them by name

## See also:
- [[ssf_rays]] (ray data of a set of links)
- [[gbsm_paths2rays]] (ray data from path data)
- [[ssf_scatterers]] (scatterers for the mobility `"drift"`)
- [[ssf_paths]] (paths of one link at one position)
- [[gbsm_channel]] (channel of the link)
MD!*/

arma::uword quadriga_lib::gbsm_rays::n_ray() const
{
    return delay.n_elem;
}

arma::uword quadriga_lib::gbsm_rays::n_freq() const
{
    return center_freq.n_elem;
}

bool quadriga_lib::gbsm_rays::empty() const
{
    return n_ray() == 0;
}

std::string quadriga_lib::gbsm_rays::is_valid() const
{
    const arma::uword n = n_ray(), nf = n_freq();

    if (!qd_gbsm_method_known(method))
        return "Input 'rays.method' must be '38.901', '38.901_MF', '38.901_LB', '38.901_MF_LB' or 'quadriga'.";
    const std::pair<std::string, const arma::mat *> pos[2] = {{"tx_pos", &tx_pos}, {"rx_pos", &rx_pos}};
    for (const auto &p : pos)
    {
        if (p.second->n_elem != 3)
            return "Input 'rays." + p.first + "' must have 3 elements.";
        if (!p.second->is_finite())
            return "Input 'rays." + p.first + "' must be finite.";
    }
    if (nf == 0)
        return "Input 'rays.center_freq' cannot be empty.";
    if (!center_freq.is_finite() || arma::any(center_freq <= 0.0))
        return "Input 'rays.center_freq' must be finite and > 0.";
    if (!delay.is_finite())
        return "Input 'rays.delay' must be finite.";
    if (power.n_rows != n || power.n_cols != nf)
        return "Input 'rays.power' must have size [n_ray, n_freq].";
    if (!power.is_finite() || arma::any(arma::vectorise(power) < 0.0))
        return "Input 'rays.power' must be finite and >= 0.";
    const std::pair<std::string, const arma::vec *> ang[4] = {{"aod", &aod}, {"eod", &eod}, {"aoa", &aoa},
                                                              {"eoa", &eoa}};
    for (const auto &p : ang)
    {
        if (p.second->n_elem != n)
            return "Input 'rays." + p.first + "' must have n_ray elements.";
        if (!p.second->is_finite())
            return "Input 'rays." + p.first + "' must be finite.";
    }
    if (polmat.n_rows != 8 || polmat.n_cols != n || polmat.n_slices != nf)
        return "Input 'rays.polmat' must have size [8, n_ray, n_freq].";
    if (!polmat.is_finite())
        return "Input 'rays.polmat' must be finite.";
    if (path_type.n_elem != n)
        return "Input 'rays.path_type' must have n_ray elements.";
    if (arma::any(path_type > 2))
        return "Values of 'rays.path_type' must be 0 (LOS), 1 (GR) or 2 (NLOS).";
    if (arma::accu(path_type == 0) > 1 || arma::accu(path_type == 1) > 1)
        return "Input 'rays.path_type' can hold at most one LOS and one GR ray.";
    if (tap.n_elem != n)
        return "Input 'rays.tap' must have n_ray elements.";

    // Permittivity: empty or [n_freq]
    if (gr_eps.n_elem != 0 && gr_eps.n_elem != nf)
        return "Input 'rays.gr_eps' must be empty or have n_freq elements.";
    if (!qd_gbsm_gr_eps_ok(gr_eps))
        return "Input 'rays.gr_eps' must be finite, with real part >= 1 and imaginary part >= 0.";

    // Scatterers: both [3, n_ray] or both without elements; a matrix without elements but with n_ray > 0 columns
    // would count as "has scatterers" and is rejected
    auto sized = [n](const arma::mat &x)
    { return x.n_rows == 3 && x.n_cols == n; };
    auto none = [n](const arma::mat &x)
    { return x.n_elem == 0 && (n == 0 || x.n_cols != n); };
    if (!((sized(fbs_pos) && sized(lbs_pos)) || (none(fbs_pos) && none(lbs_pos))))
        return "Inputs 'rays.fbs_pos' and 'rays.lbs_pos' must both be empty or both have size [3, n_ray].";
    if (!fbs_pos.is_finite())
        return "Input 'rays.fbs_pos' must be finite.";
    if (!lbs_pos.is_finite())
        return "Input 'rays.lbs_pos' must be finite.";
    if (fallback.n_elem != 0 && fallback.n_elem != n)
        return "Input 'rays.fallback' must be empty or have n_ray elements.";
    if (arma::any(fallback > 1))
        return "Values of 'rays.fallback' must be 0 or 1.";
    if (vis_region.n_elem != 0)
    {
        if (vis_region.n_rows != 4 || vis_region.n_cols != n || vis_region.n_slices != nf)
            return "Input 'rays.vis_region' must be empty or have size [4, n_ray, n_freq].";
        if (!vis_region.is_finite())
            return "Input 'rays.vis_region' must be finite.";
        for (arma::uword k = 0; k < vis_region.n_slices; ++k)
            for (arma::uword i = 0; i < n; ++i)
            {
                const double v = vis_region(1, i, k), aw = vis_region(2, i, k), bh = vis_region(3, i, k);
                if ((v != 1.0 && v != -1.0) || aw < 0.0 || aw > 1.0 || bh < 0.0 || bh > 1.0)
                    return "Values of 'rays.vis_region' must have the vertical side +1 or -1 and a/W, b/H in [0, 1].";
            }
    }
    return "";
}

arma::vec quadriga_lib::gbsm_rays::b_med(arma::uword i_freq) const
{
    qd_rays_check_freq(*this, i_freq);
    arma::vec b(2, arma::fill::value(arma::datum::nan));
    if (fbs_pos.n_cols != n_ray())
        return b;

    // Lower weighted median: NLOS rays with power > 0 sorted by distance (stable: equal distances keep the ray
    // order), the first distance whose cumulative power reaches half the total
    for (int e = 0; e < 2; ++e)
    {
        std::vector<std::pair<double, double>> v;
        double total = 0.0, cum = 0.0;
        for (arma::uword i = 0; i < n_ray(); ++i)
            if (path_type(i) == 2 && power(i, i_freq) > 0.0)
                v.push_back({qd_rays_end_dist(*this, i, e), power(i, i_freq)}), total += power(i, i_freq);
        std::stable_sort(v.begin(), v.end(), [](const std::pair<double, double> &x, const std::pair<double, double> &y)
                         { return x.first < y.first; });
        for (const auto &x : v)
            if (2.0 * (cum += x.second) >= total)
            {
                b(e) = x.first;
                break;
            }
        if (!v.empty() && std::isnan(b(e))) // rounding of the sum: the largest distance
            b(e) = v.back().first;
    }
    return b;
}

arma::vec quadriga_lib::gbsm_rays::b_eff(arma::uword i_freq) const
{
    qd_rays_check_freq(*this, i_freq);
    arma::vec b(2, arma::fill::value(arma::datum::nan));
    if (fbs_pos.n_cols != n_ray())
        return b;

    // (sum P / sum (P / b^2))^(1/2) over the rays with power > 0
    for (int e = 0; e < 2; ++e)
    {
        double sp = 0.0, sq = 0.0;
        for (arma::uword i = 0; i < n_ray(); ++i)
            if (power(i, i_freq) > 0.0)
            {
                const double d = qd_rays_end_dist(*this, i, e);
                sp += power(i, i_freq), sq += power(i, i_freq) / (d * d);
            }
        if (sp > 0.0)
            b(e) = std::sqrt(sp / sq);
    }
    return b;
}

/*!MD
# ssf_scatterers
Place the first- and last-bounce scatterers of the rays of one link

- The mobility `"drift"` keeps the scatterers of a link fixed while the Tx or Rx moves, and recomputes the length and
  angles of each path from the geometry. This function places these scatterers in a [[gbsm_rays]] object: for each NLOS
  ray a first-bounce scatterer (FBS) in the departure direction and a last-bounce scatterer (LBS) in the arrival
  direction, at equal distances from their ends, so that the path Tx, FBS, LBS, Rx has the length of the ray's delay
- Call it once per link after [[ssf_rays]] and before [[ssf_paths]] or [[gbsm_channel]] with `"drift"`. It
  writes `fbs_pos`, `lbs_pos` and `fallback` of all rays and nothing else; given scatterers are overwritten

## Declaration:
```
void quadriga_lib::ssf_scatterers(gbsm_rays &rays, double d_min = 2.0);
```

## Inputs:
- **`rays`** — Ray data of one link, see [[gbsm_rays]]; `fbs_pos`, `lbs_pos` and `fallback` are written
- **`d_min`** *(optional)* — Minimum distance of the scatterers to both ends in [m], finite and > 0

## Notes:
- **No exact solution**: where no scatterer pair at least `d_min` from both ends fits the delay, both scatterers are
  placed at `d_min` in the ray's own directions and `fallback` is 1: the path is longer than the ray, `delay` keeps its
  value. With `d_min` = 2 m this applies to up to about 23 % of the rays (most in the TR methods without absolute TOA)
  and lengthens them by up to 25 ns (median below 5 ns), the DS of a link by up to 3 ns; `b_med` can then equal `d_min`
- **LOS, GR and rays without power**: the LOS ray and NLOS rays with zero power at all frequencies get the midpoint of
  the direct line; the GR ray gets the specular point on z = 0, which requires both ends at z >= 0
- **Errors**: throws `std::invalid_argument` with the `is_valid()` message for an invalid object, which stays unchanged
- **Several links**: one link per call; loop over the objects of [[ssf_rays]]

## See also:
- [[gbsm_rays]] (attributes, validity scales `b_med` and `b_eff`)
- [[ssf_paths]] (paths at moved positions with `"drift"`)
MD!*/

void quadriga_lib::ssf_scatterers(gbsm_rays &rays, double d_min)
{
    const std::string err = rays.is_valid();
    if (!err.empty())
        throw std::invalid_argument(err);
    if (!std::isfinite(d_min) || d_min <= 0.0)
        throw std::invalid_argument("Input 'd_min' must be finite and > 0.");
    if (arma::any(rays.path_type == 1) && (rays.tx_pos(2) < 0.0 || rays.rx_pos(2) < 0.0))
        throw std::invalid_argument("Ground reflection requires z >= 0 in 'rays.tx_pos' and 'rays.rx_pos'.");

    const arma::uword n = rays.n_ray();
    rays.fbs_pos.set_size(3, n);
    rays.lbs_pos.set_size(3, n);
    rays.fallback.set_size(n);

    const double *T = rays.tx_pos.memptr(), *R = rays.rx_pos.memptr();
    const double D[3] = {T[0] - R[0], T[1] - R[1], T[2] - R[2]};
    const double DD = D[0] * D[0] + D[1] * D[1] + D[2] * D[2], d3D = std::sqrt(DD);
    const double mid[3] = {0.5 * (T[0] + R[0]), 0.5 * (T[1] + R[1]), 0.5 * (T[2] + R[2])};

    double G[3];
    qd_gbsm_specular_point(T, R, G);

    for (arma::uword i = 0; i < n; ++i)
    {
        double *F = rays.fbs_pos.colptr(i), *B = rays.lbs_pos.colptr(i);
        rays.fallback(i) = 0;
        if (rays.path_type(i) == 1)
        {
            for (int j = 0; j < 3; ++j)
                F[j] = G[j], B[j] = G[j];
            continue;
        }
        bool on = false; // power > 0 at some frequency
        for (arma::uword k = 0; k < rays.power.n_cols; ++k)
            on = on || rays.power(i, k) > 0.0;
        if (rays.path_type(i) == 0 || !on)
        {
            for (int j = 0; j < 3; ++j)
                F[j] = mid[j], B[j] = mid[j];
            continue;
        }

        // Balanced rule FBS = T + s·u_d, LBS = R + s·u_a with 2·s + abs(D + s·w) = L, w = u_d - u_a: the smallest
        // root of (4 - w·w)·s² - (4·L + 2·D·w)·s + (L² - D·D) = 0 in the cancellation-free form. g(s) = 2·s +
        // abs(D + s·w) is non-decreasing (abs(w) <= 2), and so is a + b + abs(D + a·u_d - b·u_a) in a and b: a
        // solution with both distances >= d_min exists iff s >= d_min. Otherwise (also for L <= abs(D)) both
        // scatterers go to d_min along the ray's own directions, which lengthens the ray.
        const double ce = std::cos(rays.eod(i)), ca = std::cos(rays.eoa(i));
        const double ud[3] = {ce * std::cos(rays.aod(i)), ce * std::sin(rays.aod(i)), std::sin(rays.eod(i))};
        const double ua[3] = {ca * std::cos(rays.aoa(i)), ca * std::sin(rays.aoa(i)), std::sin(rays.eoa(i))};
        const double w[3] = {ud[0] - ua[0], ud[1] - ua[1], ud[2] - ua[2]};
        const double L = d3D + qd_speed_of_light * rays.delay(i);
        double s = 0.0;
        if (L > d3D) // zero or negative excess length: fallback (also avoids the 0 / 0 of L = -d3D)
        {
            const double A = std::max(4.0 - (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]), 0.0);
            const double Bq = 4.0 * L + 2.0 * (D[0] * w[0] + D[1] * w[1] + D[2] * w[2]), C = L * L - DD;
            s = 2.0 * C / (Bq + std::sqrt(std::max(Bq * Bq - 4.0 * A * C, 0.0)));
            s = std::isfinite(s) ? s : 0.0;
        }
        if (s < d_min)
            s = d_min, rays.fallback(i) = 1;
        for (int j = 0; j < 3; ++j)
            F[j] = T[j] + s * ud[j], B[j] = R[j] + s * ua[j];
    }
}
