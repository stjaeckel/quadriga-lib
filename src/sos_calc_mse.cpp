// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_sos.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_sos.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos_calc_mse
Mean squared error of the ACF of a set of sinusoids

- Compares the ACF $R$ of the sinusoids ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)) with the
  target ACF $R_t$ at $K$ test points $\Delta\mathbf{x}_k$. The result is the mean squared error (MSE), given in dB:

  $$ \mathrm{MSE} = \frac{1}{K} \sum_{k=1}^{K} \left( R(\Delta\mathbf{x}_k) - R_t(\lvert \Delta\mathbf{x}_k \rvert) \right)^2, \qquad \mathrm{MSE}_\mathrm{dB} = 10 \log_{10} \mathrm{MSE} $$

- $\mathrm{MSE}_\mathrm{dB}$ is negative for an MSE below 1; smaller values mean a better approximation, and an exact
  match gives -Inf. The three MSE results differ only in their test points.
- Test directions: for `n_dim = 1` the only direction is the axis. For `n_dim = 2` there are `n_dir` directions on the
  half circle with the azimuth $\pi i / n_\mathrm{dir}$. For `n_dim = 3` there are `n_dir` directions on a spiral
  (Fibonacci) lattice on the upper hemisphere, with $\sin(\theta_i) = (i + 0.5) / n_\mathrm{dir}$ and the azimuth
  $i \pi (3 - \sqrt{5})$ wrapped to $(-\pi, \pi]$, where $\theta$ is the elevation and $i$ = 0 ... `n_dir - 1`.

## Declaration:
```
dtype quadriga_lib::sos_calc_mse(
    const arma::Mat<dtype> &spatial_freq,
    const arma::Col<dtype> &acf,
    const arma::Col<dtype> &dist,
    arma::uword n_dir = 10,
    dtype *mse_core_dB = nullptr,
    dtype *mse_all_dB = nullptr,
    arma::Col<dtype> *acf_tail = nullptr,
    arma::Mat<dtype> *test_dir = nullptr);
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in 1/m, one row per sinusoid (from [[sos_preset]] or [[sos_generate]]);
  `n_dim` = 1, 2 or 3; `[n_sin, n_dim]`
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos_preset]]); at least 2 elements; `[n_acf]`
- **`dist`** — Distances of the target ACF in m; must start at 0 and be equally spaced; `[n_acf]`
- **`n_dir`** *(optional)* — Number of test directions; must be > 0; not used for `n_dim = 1`

## Outputs:
- **`mse_core_dB`** *(optional)* — $\mathrm{MSE}_\mathrm{dB}$ on the grid of [[sos_acf_approx]] against [[sos_acf_2d]],
  within a radius of `n_acf` grid steps around the center; for `n_dim = 3` averaged over the three planes; for
  `n_dim = 1` at the distances `dist`, where it equals the result along the test directions; computed only when
  requested
- **`mse_all_dB`** *(optional)* — $\mathrm{MSE}_\mathrm{dB}$ on the complete grid, which reaches to twice the last
  distance `max(dist)` and has a target of 0 beyond it; for `n_dim = 1` on the whole axis; computed only when requested
- **`acf_tail`** *(optional)* — ACF of the sinusoids, averaged over the test directions, at 2, 4, 10 and 20 times
  `max(dist)`, where the target is 0; `n_low` sinusoids near zero spatial frequency show up as a plateau of height
  `n_low / n_sin`; `[4]`
- **`test_dir`** *(optional)* — Test directions in rad; `[n_dir, 2]` with the columns {azimuth, elevation} for
  `n_dim = 3`, `[n_dir, 1]` with the azimuth for `n_dim = 2`, and empty for `n_dim = 1`

## Returns:
- $\mathrm{MSE}_\mathrm{dB}$ at the distances `dist` along the test directions

## See also:
- [[sos_generate]] (minimizes this MSE, in 1-D plus a tail term)
- [[sos_acf_approx]], [[sos_acf_2d]] (the two grids that are compared)
MD!*/

template <typename dtype>
dtype quadriga_lib::sos_calc_mse(const arma::Mat<dtype> &spatial_freq,
                                 const arma::Col<dtype> &acf,
                                 const arma::Col<dtype> &dist,
                                 arma::uword n_dir,
                                 dtype *mse_core_dB,
                                 dtype *mse_all_dB,
                                 arma::Col<dtype> *acf_tail,
                                 arma::Mat<dtype> *test_dir)
{
    if (spatial_freq.n_elem == 0)
        throw std::invalid_argument("Input 'spatial_freq' cannot be empty.");
    if (spatial_freq.n_cols > 3)
        throw std::invalid_argument("Input 'spatial_freq' must have 1, 2 or 3 columns.");
    qd_sos_check_acf(acf, dist);
    qd_check_alias(acf_tail, "acf_tail", &spatial_freq, &acf, &dist);
    qd_check_alias(test_dir, "test_dir", &spatial_freq, &acf, &dist);
    qd_check_alias_outputs(acf_tail, "acf_tail", test_dir, "test_dir");
    qd_check_alias_outputs(mse_core_dB, "mse_core_dB", mse_all_dB, "mse_all_dB");
    if (!qd_sos_equally_spaced(dist))
        throw std::invalid_argument("Input 'dist' must be equally spaced.");
    if (n_dir == 0)
        throw std::invalid_argument("Input 'n_dir' cannot be 0.");

    const arma::uword n_dim = spatial_freq.n_cols, n_test = (n_dim == 1) ? 1 : n_dir;

    const arma::uword n_sin = spatial_freq.n_rows, n_acf = acf.n_elem;
    const double two_pi = 6.283185307179586, d_max = (double)dist.at(n_acf - 1);

    // Test directions and the frequency of each sinusoid along each of them
    std::vector<double> ux(n_test), uy(n_test), uz(n_test), az(n_test), el(n_test);
    qd_sos_directions(n_test, n_dim, ux.data(), uy.data(), uz.data(), az.data(), el.data());

    arma::mat ft(n_sin, n_test);
    for (arma::uword t = 0; t < n_test; ++t)
        for (arma::uword n = 0; n < n_sin; ++n)
        {
            double f = (double)spatial_freq.at(n, 0) * ux[t];
            if (n_dim > 1)
                f += (double)spatial_freq.at(n, 1) * uy[t];
            if (n_dim > 2)
                f += (double)spatial_freq.at(n, 2) * uz[t];
            ft.at(n, t) = f;
        }

    // ACF of the sinusoids along direction t at distance d
    auto acf_dir = [&](arma::uword t, double d) -> double
    {
        const double *f = ft.colptr(t);
        double acc = 0.0;
        for (arma::uword n = 0; n < n_sin; ++n)
            acc += std::cos(two_pi * f[n] * d);
        return acc / (double)n_sin;
    };

    // Squared errors of all test directions; the order of the parallel sum depends on the number of threads
    double err = 0.0;
    const long long n_test_ll = (long long)n_test;
#pragma omp parallel for reduction(+ : err) if (n_test > 1) num_threads(qd_omp_threads())
    for (long long i_test = 0; i_test < n_test_ll; ++i_test)
        for (arma::uword s = 0; s < n_acf; ++s)
        {
            double e = (double)acf.at(s) - acf_dir((arma::uword)i_test, (double)dist.at(s));
            err += e * e;
        }
    const double mse = 10.0 * std::log10(err / (double)(n_test * n_acf));

    if (mse_core_dB != nullptr || mse_all_dB != nullptr)
    {
        const arma::mat freq_d = arma::conv_to<arma::mat>::from(spatial_freq);
        const arma::vec acf_d = arma::conv_to<arma::vec>::from(acf), dist_d = arma::conv_to<arma::vec>::from(dist);
        const long long S = (long long)n_acf, half = 2 * S - 2;

        const arma::cube approx = quadriga_lib::sos_acf_approx<double>(freq_d, dist_d);

        double core = 0.0, all = 0.0;
        if (n_dim == 1)
        {
            // Target on the axis: the table mirrored around the center, 0 beyond the last sample point
            for (long long k = -half; k <= half; ++k)
            {
                long long a = (k < 0) ? -k : k;
                double target = (a < S) ? acf_d.at((arma::uword)a) : 0.0;
                double e = approx.at((arma::uword)(k + half), 0, 0) - target;
                all += e * e;
            }
            all /= (double)(2 * half + 1);
            core = err / (double)n_acf;
        }
        else
        {
            const arma::mat target = quadriga_lib::sos_acf_2d<double>(acf_d, dist_d);
            for (arma::uword pl = 0; pl < approx.n_slices; ++pl)
            {
                double sum_core = 0.0, sum_all = 0.0, n_core = 0.0;
                for (long long ic = -half; ic <= half; ++ic)
                    for (long long ir = -half; ir <= half; ++ir)
                    {
                        double e = approx.at((arma::uword)(ir + half), (arma::uword)(ic + half), pl) - target.at((arma::uword)(ir + half), (arma::uword)(ic + half));
                        sum_all += e * e;
                        if (ic * ic + ir * ir <= S * S)
                            sum_core += e * e, n_core += 1.0;
                    }
                core += sum_core / n_core / (double)approx.n_slices;
                all += sum_all / (double)((2 * half + 1) * (2 * half + 1)) / (double)approx.n_slices;
            }
        }
        if (mse_core_dB != nullptr)
            *mse_core_dB = (n_dim == 1) ? (dtype)mse : (dtype)(10.0 * std::log10(core));
        if (mse_all_dB != nullptr)
            *mse_all_dB = (dtype)(10.0 * std::log10(all));
    }

    if (acf_tail != nullptr)
    {
        acf_tail->set_size(4);
        const double mult[4] = {2.0, 4.0, 10.0, 20.0};
        arma::mat tail(n_test, 4, arma::fill::none);
#pragma omp parallel for if (n_test > 1) num_threads(qd_omp_threads())
        for (long long i_test = 0; i_test < n_test_ll; ++i_test)
            for (arma::uword k = 0; k < 4; ++k)
                tail.at((arma::uword)i_test, k) = acf_dir((arma::uword)i_test, mult[k] * d_max);
        for (arma::uword k = 0; k < 4; ++k)
        {
            double acc = 0.0;
            for (arma::uword t = 0; t < n_test; ++t)
                acc += tail.at(t, k);
            acf_tail->at(k) = (dtype)(acc / (double)n_test);
        }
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

    return (dtype)mse;
}

template float quadriga_lib::sos_calc_mse(const arma::Mat<float> &spatial_freq, const arma::Col<float> &acf, const arma::Col<float> &dist, arma::uword n_dir,
                                          float *mse_core_dB, float *mse_all_dB, arma::Col<float> *acf_tail, arma::Mat<float> *test_dir);
template double quadriga_lib::sos_calc_mse(const arma::Mat<double> &spatial_freq, const arma::Col<double> &acf, const arma::Col<double> &dist, arma::uword n_dir,
                                           double *mse_core_dB, double *mse_all_dB, arma::Col<double> *acf_tail, arma::Mat<double> *test_dir);
