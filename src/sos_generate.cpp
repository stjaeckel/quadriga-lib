// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_sos.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_sos.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

/*!SECTION
Sum-of-sinusoids random number generator
SECTION!*/

/*!MD
# sos_generate
Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF

- Searches `n_sin` spatial frequencies such that the autocorrelation function (ACF) of the sinusoids,
  `R(dx) = (1/n_sin) · sum_n cos( 2·pi · f_n·dx )`, approximates the target ACF in all directions
- Each sinusoid has a fixed direction and a signed spatial frequency along it. `n_dim = 1`: no direction;
  `n_dim = 2`: directions on the half circle; `n_dim = 3`: directions on the upper hemisphere.
  The flag `"regular"` places them regularly (equally spaced azimuth, spiral lattice, as the test directions
  of [[sos_calc_mse]]); without it, they are drawn at random
- Iteration: in each pass every sinusoid is re-fitted once. Its spatial frequency is chosen to fit the residual between
  the target and the contribution of all other sinusoids along its own direction: coarse search over a grid with a
  spacing of `0.1 / max(dist)`, then a step refinement; with the tail term (see below), a second refinement starts at
  the current spatial frequency. The new spatial frequency is kept only if the cost decreases, i.e. the mean squared
  error over the test directions plus the tail term. The iteration stops after a pass that changes nothing or lowers the
  cost by less than a factor of 1e-6 (1e-3 with the tail term), or after 1000 passes
- The flag `"random"` starts from uniformly random spatial frequencies; without it, the set is built up sinusoid by
  sinusoid in the first pass
- Sinusoids with nearly the same spatial frequency look alike inside the range of `dist`, but add up beyond it, and the
  values stay correlated there (see `acf_tail` of [[sos_calc_mse]])
- `n_dim = 1`: the tail term `tail_weight · mean( R(dx)^2 )`, with `dx` from `max(dist)` to `50·max(dist)`, lets
  the ACF fall to an rms of about `1/sqrt( 2·n_sin )`. Set `tail_weight = 0` for targets that stay correlated
  beyond the range, e.g. periodic ones or ones with a constant part. `spatial_freq_min` does not help here:
  sinusoids can collect at this limit
- The tail term increases the error inside the range, with the largest relative increase for smooth targets such
  as Gaussian or Bessel (Jakes) ACFs. A smaller `tail_weight` usually reduces this increase, but leaves more
  correlation beyond the range
- `n_dim = 2, 3`: sinusoids with a spatial frequency near zero keep the ACF above zero at all larger distances. To
  prevent this, set `spatial_freq_min`; the tables of [[sos_preset]] use `0.05 / d` with the decorrelation distance `d`
- Use enough test directions: with few (e.g. 10) the result fits those directions and is worse in
  others; the tables of [[sos_preset]] were made with 300
- `spatial_freq_min` and `spatial_freq_max` limit the magnitude of the spatial frequency along the direction of each
  sinusoid; by default there is no lower limit, and the upper limit is `15 / max(dist)`
- The search grid has `( spatial_freq_max - spatial_freq_min ) · max(dist) / 0.1 + 1` points, and its cosines are stored for
  all sample points. It must not have more than 100000 points (the default has 151), which limits
  `spatial_freq_max - spatial_freq_min` to less than `10000 / max(dist)`
- The function runs on one thread
- `test_dir` and the reported error use the same test directions as [[sos_calc_mse]] with the same `n_dir`
- All computations are done in double precision for both instantiations
- A seed >= 0 makes the result repeatable on one platform. The search takes accept/reject decisions, so a
  difference in the last bit of the input or of the math library can lead to another table of equivalent
  quality

## Declaration:
```
arma::Mat<dtype> quadriga_lib::sos_generate(
    const arma::Col<dtype> &acf,
    const arma::Col<dtype> &dist,
    arma::uword n_sin,
    arma::Col<dtype> *ase = nullptr,
    arma::Mat<dtype> *test_dir = nullptr,
    arma::uword n_dim = 3,
    arma::uword n_dir = 10,
    double spatial_freq_min = 0.0,
    double spatial_freq_max = NAN,
    double tail_weight = 0.1,
    arma::sword seed = -1,
    const flag_list &flags = {"regular", "random"});
```

## Inputs:
- **`acf`** — Target ACF; at least 2 elements; `[n_acf]`
- **`dist`** — Sample points of the ACF in [m]; must start at 0, increase strictly and be finite; `[n_acf]`
- **`n_sin`** — Number of sinusoids; must be > 0
- **`n_dim`** *(optional)* — Number of dimensions; 1, 2 or 3
- **`n_dir`** *(optional)* — Number of test directions; must be > 0; ignored for `n_dim = 1`
- **`spatial_freq_min`** *(optional)* — Lower limit of the spatial-frequency magnitude in [1/m]; must be >= 0; 0 = none
- **`spatial_freq_max`** *(optional)* — Upper limit of the spatial-frequency magnitude in [1/m]; NaN or <= 0: default
  `15 / max(dist)`; must be larger than `spatial_freq_min`; limited by the size of the search grid, see above
- **`tail_weight`** *(optional)* — Weight of the tail term; must be finite and >= 0; 0 = off; only used for
  `n_dim = 1`
- **`seed`** *(optional)* — Seed; must be >= -1; `-1` seeds from the system random device
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default:
  `{"regular", "random"}`; a given list replaces the default list
  - `"regular"`: regular directions of the sinusoids; without it, random directions
  - `"random"`: start from random spatial frequencies; without it, build up the set sinusoid by sinusoid

## Outputs:
- **`ase`** *(optional)* — Mean squared error over the test directions after each pass, linear scale; does not
  include the tail term and may rise between passes when that is used; `[n_pass]`
- **`test_dir`** *(optional)* — Test directions in [rad]; `[n_dir, 2]` with columns `{azimuth, elevation}`
  for `n_dim = 3`; `[n_dir, 1]` with the azimuth for `n_dim = 2`; empty for `n_dim = 1`

## Returns:
- Spatial frequencies `spatial_freq` in [1/m]; `[n_sin, n_dim]`

## See also:
- [[sos_calc_mse]] (error of a spatial-frequency table)
- [[sos_preset]] (precomputed tables)
MD!*/

template <typename dtype>
arma::Mat<dtype> quadriga_lib::sos_generate(const arma::Col<dtype> &acf,
                                            const arma::Col<dtype> &dist,
                                            arma::uword n_sin,
                                            arma::Col<dtype> *ase,
                                            arma::Mat<dtype> *test_dir,
                                            arma::uword n_dim,
                                            arma::uword n_dir,
                                            double spatial_freq_min_in,
                                            double spatial_freq_max_in,
                                            double tail_weight,
                                            arma::sword seed,
                                            const flag_list &flags)
{
    const dtype spatial_freq_min = dtype(spatial_freq_min_in);
    const dtype spatial_freq_max = dtype(spatial_freq_max_in);
    qd_sos_check_acf(acf, dist);
    qd_check_alias(ase, "ase", &acf, &dist);
    qd_check_alias(test_dir, "test_dir", &acf, &dist);
    qd_check_alias_outputs(ase, "ase", test_dir, "test_dir");
    if (n_sin == 0)
        throw std::invalid_argument("Input 'n_sin' cannot be 0.");
    if (n_dim < 1 || n_dim > 3)
        throw std::invalid_argument("Input 'n_dim' must be 1, 2 or 3.");
    if (n_dir == 0)
        throw std::invalid_argument("Input 'n_dir' cannot be 0.");
    if (!(spatial_freq_min >= (dtype)0.0) || !std::isfinite((double)spatial_freq_min))
        throw std::invalid_argument("Input 'spatial_freq_min' must be >= 0.");
    if (std::isinf((double)spatial_freq_max))
        throw std::invalid_argument("Input 'spatial_freq_max' must be finite or NaN.");
    const double d_max = (double)dist.at(dist.n_elem - 1);
    const double f_hi = (spatial_freq_max > (dtype)0.0) ? (double)spatial_freq_max : 15.0 / d_max, f_lo = (double)spatial_freq_min;
    if (!(f_hi > f_lo))
        throw std::invalid_argument("Input 'spatial_freq_max' (or its default) must be larger than 'spatial_freq_min'.");
    // The cosines of the search grid are stored for all sample points; the presets use 150 grid points
    const double n_grid_d = std::floor((f_hi * d_max - f_lo * d_max) / 0.1 + 1.0e-9) + 1.0;
    if (!(n_grid_d <= 100000.0))
        throw std::invalid_argument("Input 'spatial_freq_max' is too large: the search grid of ( spatial_freq_max - spatial_freq_min ) · max(dist) / 0.1 points cannot exceed 100000.");
    if (!(tail_weight >= 0.0) || !std::isfinite(tail_weight))
        throw std::invalid_argument("Input 'tail_weight' must be finite and >= 0.");
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= -1.");
    flags.check({"regular", "random"});
    const bool regular = flags.has("regular"), random = flags.has("random");

    const arma::uword n_acf = acf.n_elem, n_test = (n_dim == 1) ? 1 : n_dir;
    const double two_pi = 6.283185307179586;

    // Internal frequency unit: periods per fitted range, i.e. the model along a direction is
    // (1/n_sin) · sum_n cos( f_n · dn ) with dn = 2·pi · dist / max(dist)
    const double f_lo_n = f_lo * d_max, f_hi_n = f_hi * d_max;
    std::vector<double> R(n_acf), dn(n_acf);
    for (arma::uword s = 0; s < n_acf; ++s)
        R[s] = (double)acf.at(s), dn[s] = two_pi * (double)dist.at(s) / d_max;

    // out[s] = cos( f · dn[s] ) for all sample points. For equally spaced sample points the cosine is
    // advanced by a plane rotation per sample (error grows by one rounding per sample), which is much
    // faster than one cosine call per sample.
    const bool equal_steps = qd_sos_equally_spaced(dist);
    const double dn_step = two_pi / (double)(n_acf - 1);
    auto cos_series = [&](double f, double *out)
    {
        if (equal_steps)
        {
            const double cr = std::cos(f * dn_step), sr = std::sin(f * dn_step);
            double c = 1.0, sn = 0.0;
            for (arma::uword s = 0; s < n_acf; ++s)
            {
                out[s] = c;
                double c_next = c * cr - sn * sr;
                sn = sn * cr + c * sr, c = c_next;
            }
        }
        else
            for (arma::uword s = 0; s < n_acf; ++s)
                out[s] = std::cos(f * dn[s]);
    };

    std::mt19937_64 rng = qd_rng(seed);

    // Directions of the sinusoids and test directions, unit vectors
    std::vector<double> ux(n_sin), uy(n_sin), uz(n_sin), tx(n_test), ty(n_test), tz(n_test), az(n_test), el(n_test);
    qd_sos_directions(n_test, n_dim, tx.data(), ty.data(), tz.data(), az.data(), el.data());
    if (regular || n_dim == 1)
        qd_sos_directions(n_sin, n_dim, ux.data(), uy.data(), uz.data());
    else
        for (arma::uword n = 0; n < n_sin; ++n)
        {
            double a = two_pi * (qd_rng_uniform(rng) - 0.5), z = 0.0;
            if (n_dim == 3)
                z = 2.0 * qd_rng_uniform(rng) - 1.0;
            double r = std::sqrt(1.0 - z * z);
            ux[n] = r * std::cos(a), uy[n] = r * std::sin(a), uz[n] = z;
        }

    // Search grid of the frequency magnitude with a spacing of 0.1 periods, and its cosines, Size [n_acf, n_grid]
    const arma::uword n_grid = (arma::uword)std::floor((f_hi_n - f_lo_n) / 0.1 + 1.0e-9) + 1;
    std::vector<double> grid(n_grid), grid_cos(n_grid * n_acf);
    for (arma::uword k = 0; k < n_grid; ++k)
    {
        grid[k] = f_lo_n + 0.1 * (double)k;
        for (arma::uword s = 0; s < n_acf; ++s)
            grid_cos[k * n_acf + s] = std::cos(grid[k] * dn[s]);
    }

    // Signed frequency of each sinusoid along its direction
    // Without random start values every sinusoid begins at the lowest allowed magnitude
    std::vector<double> fn(n_sin, f_lo_n);
    if (random)
    {
        const double top = std::min(3.141592653589793, f_hi_n);
        for (arma::uword n = 0; n < n_sin; ++n)
        {
            double mag = (top > f_lo_n) ? f_lo_n + qd_rng_uniform(rng) * (top - f_lo_n) : f_lo_n;
            fn[n] = (qd_rng_uniform(rng) < 0.5) ? -mag : mag;
        }
    }

    // Sum over all sinusoids of their ACF along each test direction, Size [n_acf, n_test]
    arma::mat sum_test(n_acf, n_test), term_old(n_acf, n_test), term_new(n_acf, n_test);
    auto test_term = [&](arma::uword n, double f, arma::mat &term)
    {
        for (arma::uword t = 0; t < n_test; ++t)
        {
            cos_series(f * (ux[n] * tx[t] + uy[n] * ty[t] + uz[n] * tz[t]), term.colptr(t));
        }
    };
    auto rebuild_sum = [&]()
    {
        sum_test.zeros();
        for (arma::uword n = 0; n < n_sin; ++n)
        {
            test_term(n, fn[n], term_new);
            sum_test += term_new;
        }
    };
    auto cost_of = [&](const arma::mat &sum) -> double
    {
        double acc = 0.0;
        for (arma::uword t = 0; t < n_test; ++t)
        {
            const double *p = sum.colptr(t);
            for (arma::uword s = 0; s < n_acf; ++s)
            {
                double e = R[s] - p[s] / (double)n_sin;
                acc += e * e;
            }
        }
        return acc / (double)(n_acf * n_test);
    };

    const double weight = 1.0 / (double)n_sin;
    std::vector<double> resid(n_acf), series(n_acf), other(n_acf);

    // Tail term, 1-D only: mean of the squared ACF over [1, tail_end] · max(dist). It is a sum over all pairs of
    // K(f, g) = ( w(f - g) + w(f + g) ) / 2, the mean of cos( 2·pi·f·x ) · cos( 2·pi·g·x ) over x = 1 ... tail_end, with
    // w(x) = ( sin( 2·pi·x·tail_end ) - sin( 2·pi·x ) ) / ( 2·pi·x · (tail_end - 1) ) and w(0) = 1. The sines of f - g and
    // f + g follow from the sines and cosines of f and g at both ends of the window.
    const bool use_tail = n_dim == 1 && tail_weight > 0.0;
    const double tail_end = 50.0, tail_scale = two_pi * (tail_end - 1.0);
    struct window_ends
    {
        double s1, c1, s2, c2;
    };
    auto get_ends = [&](double f) -> window_ends
    {
        double a = two_pi * f, b = a * tail_end;
        return {std::sin(a), std::cos(a), std::sin(b), std::cos(b)};
    };
    std::vector<window_ends> ends; // One entry per sinusoid, empty without the tail term

    // Part of the weighted tail term that depends on sinusoid n, if it has the frequency f; the other sinusoids are
    // those with an entry in 'ends'
    auto tail_part = [&](double f, arma::uword n) -> double
    {
        if (!use_tail)
            return 0.0;
        const window_ends e = get_ends(f);
        auto pair_mean = [&](double g, const window_ends &h) -> double
        {
            const double p = e.s2 * h.c2 - e.s1 * h.c1, q = e.c2 * h.s2 - e.c1 * h.s1, d = f - g, s = f + g;
            const double wd = std::abs(d) < 1.0e-6 ? 1.0 : (p - q) / (tail_scale * d);
            const double ws = std::abs(s) < 1.0e-6 ? 1.0 : (p + q) / (tail_scale * s);
            return 0.5 * (wd + ws);
        };
        double acc = 0.0;
        for (arma::uword m = 0; m < ends.size(); ++m)
            acc += (m == n) ? 0.0 : pair_mean(fn[m], ends[m]);
        return tail_weight * weight * weight * (2.0 * acc + pair_mean(f, e));
    };

    // Squared error of the weighted cosine with frequency f against the residual, without the tail term
    auto fit_error = [&](double f) -> double
    {
        cos_series(f, series.data());
        double acc = 0.0;
        for (arma::uword s = 0; s < n_acf; ++s)
        {
            double e = resid[s] - weight * series[s];
            acc += e * e;
        }
        return acc;
    };

    // The sum and the tail term are updated incrementally, so that the tracked cost never increases
    std::vector<double> ase_list;
    rebuild_sum();
    double mse = random ? cost_of(sum_test) : std::numeric_limits<double>::infinity(), tail = 0.0;
    for (arma::uword n = 0; use_tail && n < n_sin; ++n)
    {
        tail += tail_part(fn[n], n); // Pairs with the sinusoids before n
        ends.push_back(get_ends(fn[n]));
    }
    double cost = mse + tail;
    arma::uword n_changed = 1;
    bool converged = false;

    for (arma::uword pass = 0; pass < 1000 && n_changed != 0 && !converged; ++pass)
    {
        n_changed = 0;
        const bool build_up = pass == 0 && !random;
        const double cost_start = cost;

        for (arma::uword n = 0; n < n_sin; ++n)
        {
            // Residual along the direction of sinusoid n. Regular pass: target minus the contribution of all
            // other sinusoids. Build-up pass: target minus the mean of the sinusoids placed so far.
            arma::uword n_other = 0;
            std::fill(other.begin(), other.end(), 0.0);
            for (arma::uword m = 0; m < n_sin; ++m)
                if (build_up ? (m < n) : (m != n))
                {
                    cos_series(fn[m] * (ux[m] * ux[n] + uy[m] * uy[n] + uz[m] * uz[n]), series.data());
                    for (arma::uword s = 0; s < n_acf; ++s)
                        other[s] += series[s];
                    ++n_other;
                }
            const double other_scale = build_up ? (n_other == 0 ? 0.0 : 1.0 / (double)n_other) : weight;
            for (arma::uword s = 0; s < n_acf; ++s)
                resid[s] = R[s] - other_scale * other[s];

            // Coarse search
            arma::uword k_best = 0;
            double x_best = std::numeric_limits<double>::infinity();
            for (arma::uword k = 0; k < n_grid; ++k)
            {
                const double *gc = &grid_cos[k * n_acf];
                double acc = 0.0;
                for (arma::uword s = 0; s < n_acf; ++s)
                {
                    double e = resid[s] - weight * gc[s];
                    acc += e * e;
                }
                acc += build_up ? 0.0 : (double)n_acf * tail_part(grid[k], n);
                if (acc < x_best)
                    x_best = acc, k_best = k;
            }

            // Step refinement inside the limits
            auto search_error = [&](double f_try) -> double
            {
                return fit_error(f_try) + (build_up ? 0.0 : (double)n_acf * tail_part(f_try, n));
            };
            auto refine = [&](double &f_best, double &e_best)
            {
                double step = 0.037;
                while (std::abs(step) > 1.0e-6)
                {
                    double f_try = std::min(std::max(f_best + step, f_lo_n), f_hi_n);
                    double e_try = search_error(f_try);
                    if (e_try < e_best)
                        e_best = e_try, f_best = f_try;
                    else
                        step *= -0.21;
                }
            };
            double f = grid[k_best], x = x_best;
            refine(f, x);

            // With the tail term, the minima are closer together than the grid points: also start at the current frequency
            if (use_tail && !build_up)
            {
                double f_cur = std::abs(fn[n]), x_cur = search_error(f_cur);
                refine(f_cur, x_cur);
                if (x_cur < x)
                    f = f_cur;
            }

            // A cosine does not have a sign of its frequency; it is drawn at random
            if (qd_rng_uniform(rng) < 0.5)
                f = -f;

            // Keep the new frequency only if the cost decreases: the error over the test directions plus the tail term
            test_term(n, fn[n], term_old);
            test_term(n, f, term_new);
            arma::mat sum_try = sum_test - term_old + term_new;
            double mse_try = cost_of(sum_try), tail_try = tail + tail_part(f, n) - tail_part(fn[n], n);
            if (mse_try + tail_try < cost)
            {
                mse = mse_try, tail = tail_try, cost = mse + tail, fn[n] = f, sum_test = sum_try;
                if (use_tail)
                    ends[n] = get_ends(f);
                ++n_changed;
            }
        }
        ase_list.push_back(mse);
        converged = cost_start - cost < (use_tail ? 1.0e-3 : 1.0e-6) * cost_start;
    }

    arma::Mat<dtype> spatial_freq(n_sin, n_dim, arma::fill::none);
    for (arma::uword n = 0; n < n_sin; ++n)
    {
        spatial_freq.at(n, 0) = (dtype)(fn[n] * ux[n] / d_max);
        if (n_dim > 1)
            spatial_freq.at(n, 1) = (dtype)(fn[n] * uy[n] / d_max);
        if (n_dim > 2)
            spatial_freq.at(n, 2) = (dtype)(fn[n] * uz[n] / d_max);
    }

    if (ase != nullptr)
    {
        ase->set_size(ase_list.size());
        for (arma::uword i = 0; i < ase_list.size(); ++i)
            ase->at(i) = (dtype)ase_list[i];
    }

    if (test_dir != nullptr)
    {
        arma::uword nr = (n_dim == 1) ? 0 : n_test, nc = (n_dim == 1) ? 0 : n_dim - 1;
        test_dir->set_size(nr, nc);
        for (arma::uword t = 0; t < nr; ++t)
        {
            test_dir->at(t, 0) = (dtype)az[t];
            if (nc > 1)
                test_dir->at(t, 1) = (dtype)el[t];
        }
    }
    return spatial_freq;
}

template arma::Mat<float> quadriga_lib::sos_generate(const arma::Col<float> &acf, const arma::Col<float> &dist, arma::uword n_sin, arma::Col<float> *ase,
                                                     arma::Mat<float> *test_dir, arma::uword n_dim, arma::uword n_dir, double spatial_freq_min,
                                                     double spatial_freq_max, double tail_weight, arma::sword seed, const flag_list &flags);
template arma::Mat<double> quadriga_lib::sos_generate(const arma::Col<double> &acf, const arma::Col<double> &dist, arma::uword n_sin, arma::Col<double> *ase,
                                                      arma::Mat<double> *test_dir, arma::uword n_dim, arma::uword n_dir, double spatial_freq_min,
                                                      double spatial_freq_max, double tail_weight, arma::sword seed, const flag_list &flags);
