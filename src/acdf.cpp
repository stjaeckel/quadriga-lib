// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_math.hpp"
#include "qd_helpers_shared.hpp"

#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <vector>

/*!SECTION
Math functions
SECTION!*/

/*!SECTION_DESC
Helper functions for rotations and coordinates, fast trigonometry, interpolation and statistics. The library uses them
internally; they are also useful in own code.

- **Rotations and coordinates**: [[calc_rotation_matrix]] turns orientations into rotation matrices; [[fast_geo2cart]]
  and [[fast_cart2geo]] convert between Cartesian vectors and azimuth, elevation and length.
- **Fast trigonometry** for very large arrays: [[fast_sincos]], [[fast_asin]], [[fast_acos]], [[fast_atan2]], and
  [[fast_slerp]] to interpolate between complex values along the phase arc.
- **Interpolation**: [[interp_2D]] (also `interp_1D`) interpolates several data sets on one grid at once.
- **Statistics**: [[acdf]] gives the empirical CDFs of several data sets and their average.

**Conventions**:

- Angles: azimuth in $[-\pi, \pi]$, counted from the x-axis toward the y-axis; elevation in $[-\pi/2, \pi/2]$,
  counted from the x-y plane, $\pi/2$ points to the zenith.
- Elementwise functions: all inputs have the same number of elements, the outputs too; empty inputs give empty outputs.
- Fast functions (`fast_*`): each has an AVX2 kernel and a GENERIC kernel (plain C++), both within the error stated per
  function; `use_kernel = 0` picks AVX2 where the CPU has it. [[fast_sincos]], [[fast_asin]], [[fast_acos]],
  [[fast_atan2]] and [[fast_slerp]] compute in single precision and return it also for double input: they are meant for
  very large arrays, where a double output would add a pass and a copy that doubles the peak memory; double-precision
  callers use the standard library. [[fast_geo2cart]] and [[fast_cart2geo]] return `dtype`; their GENERIC kernel
  computes in `dtype`, so `use_kernel = 1` gives full double precision.
SECTION_DESC!*/

/*!MD
# acdf
Empirical cumulative distribution functions (CDF) of several data sets, their average and quantile statistics

- Computes the empirical cumulative distribution function (CDF) of each of several data sets on common bins, e.g.
  of a channel parameter in several simulation runs.
- Averages the CDFs over the sets in quantile space: the average CDF lies between the CDFs of the sets, while
  averaging the CDF values of well-separated sets gives a CDF with steps.
- Returns the mean and standard deviation of the quantiles at 0.1, 0.2, ..., 0.9 over the sets, which show how much
  the distribution varies between them.

## Declaration:
```
void quadriga_lib::acdf(
    const arma::Mat<dtype> &data,
    arma::Col<dtype> *bins = nullptr,
    arma::Mat<dtype> *cdf_per_set = nullptr,
    arma::Col<dtype> *cdf_avg = nullptr,
    arma::Col<dtype> *mu = nullptr,
    arma::Col<dtype> *sig = nullptr,
    arma::uword n_bins = 201);
```

## Inputs:
- **`data`** — Data sets, one per column, magnitudes below about 1e18; `[n_samples, n_sets]`
- **`bins`** *(optional, in/out)* — Bin centers: non-empty = used, finite and strictly ascending; empty = generated and
  stored; `nullptr` = generated, not returned; `[n_bins]`
- **`n_bins`** *(optional)* — Number of generated bins, >= 2; not used with given bins

## Outputs:
- **`cdf_per_set`** *(optional)* — CDF of each set at the bin centers; `[n_bins, n_sets]`
- **`cdf_avg`** *(optional)* — Average CDF of the sets, in quantile space; `[n_bins]`
- **`mu`** *(optional)* — Mean over the sets of the quantiles at 0.1, ..., 0.9; `[9]`
- **`sig`** *(optional)* — Standard deviation over the sets of these quantiles; `[9]`

## Notes:
- **Bins**: each finite value counts for the nearest bin center (values outside the bins for the first or last one);
  the CDF is the cumulative count divided by the number of finite values of the set. Generated bins are equally
  spaced from the smallest to the largest finite value of `data` (±10 % of the value, or ±1 for 0, if all values are
  equal).
- **Average CDF**: for the probabilities $P = 0, 0.001, \dots, 1$, the bins at which the CDFs of the sets reach $P$
  are averaged over the sets; the average CDF at a bin is the largest $P$ whose averaged quantile lies below the
  midpoint to the next bin (last bin: 1). For identical sets it equals their CDF to within 0.001.
- **Quantile statistics**: each quantile is the mean of the bins at the 11 probabilities within $\pm 0.005$ of it;
  the standard deviation is normalized by $N - 1$, with $N$ sets; one set gives its quantiles and 0.
- **Non-finite values** are left out. A set without finite values gets a NaN CDF and is left out of the average CDF
  and the quantile statistics, which are NaN if no set has finite values (possible only with given bins); with
  generated bins, `data` without finite values throws.

## See also:
- [[calc_delay_spread]] (delay spreads of many CIRs, a typical input)
MD!*/

template <typename dtype>
void quadriga_lib::acdf(const arma::Mat<dtype> &data,
                        arma::Col<dtype> *bins,
                        arma::Mat<dtype> *cdf_per_set,
                        arma::Col<dtype> *cdf_avg,
                        arma::Col<dtype> *mu,
                        arma::Col<dtype> *sig,
                        arma::uword n_bins)
{
    // --- Input validation ---

    if (data.is_empty())
        throw std::invalid_argument("Input 'data' must not be empty.");

    if (n_bins < 2)
        throw std::invalid_argument("Input 'n_bins' must be at least 2.");

    qd_check_alias(bins, "bins", &data);
    qd_check_alias(cdf_per_set, "cdf_per_set", &data, bins);
    qd_check_alias(cdf_avg, "cdf_avg", &data, bins);
    qd_check_alias(mu, "mu", &data, bins);
    qd_check_alias(sig, "sig", &data, bins);
    qd_check_alias_outputs(cdf_per_set, "cdf_per_set", cdf_avg, "cdf_avg");
    qd_check_alias_outputs(cdf_per_set, "cdf_per_set", mu, "mu");
    qd_check_alias_outputs(cdf_per_set, "cdf_per_set", sig, "sig");
    qd_check_alias_outputs(cdf_avg, "cdf_avg", mu, "mu");
    qd_check_alias_outputs(cdf_avg, "cdf_avg", sig, "sig");
    qd_check_alias_outputs(mu, "mu", sig, "sig");

    arma::uword n_samples = data.n_rows;
    arma::uword n_sets = data.n_cols;

    // --- Determine bins ---

    bool bins_provided = (bins != nullptr && bins->n_elem > 0);
    arma::Col<dtype> bins_local;

    if (bins_provided)
    {
        bins_local = *bins;
        const dtype *pb = bins_local.memptr();
        for (arma::uword i = 0; i < bins_local.n_elem; ++i)
            if (!std::isfinite(pb[i]) || (i != 0 && !(pb[i] > pb[i - 1])))
                throw std::invalid_argument("Input 'bins' must be finite and strictly ascending.");
    }
    else
    {
        // Find min and max of all finite data
        dtype mi = std::numeric_limits<dtype>::max();
        dtype ma = std::numeric_limits<dtype>::lowest();
        const dtype *p_data = data.memptr();
        arma::uword n_total = n_samples * n_sets;

        for (arma::uword i = 0; i < n_total; ++i)
        {
            dtype val = p_data[i];
            if (std::isfinite(val))
            {
                if (val < mi)
                    mi = val;
                if (val > ma)
                    ma = val;
            }
        }

        if (mi > ma)
            throw std::invalid_argument("Input 'data' contains no finite values.");

        if (mi == ma)
        {
            dtype offset = (mi == (dtype)0.0) ? (dtype)1.0 : std::abs(mi) * (dtype)0.1;
            mi -= offset;
            ma += offset;
        }

        bins_local.set_size(n_bins);
        dtype step = (ma - mi) / (dtype)(n_bins - 1);
        for (arma::uword i = 0; i < n_bins; ++i)
            bins_local(i) = mi + (dtype)i * step;

        if (bins != nullptr)
            *bins = bins_local;
    }

    arma::uword no_bins = bins_local.n_elem;
    const dtype *p_bins = bins_local.memptr();

    // --- Compute individual CDFs (cdf_per_set) ---

    // We need the individual CDFs for cdf_avg/mu/sig computation regardless of whether cdf_per_set is requested
    // A set without finite values gets a NaN column and is left out of cdf_avg, mu and sig
    arma::Mat<dtype> cdf_per_set_local(no_bins, n_sets, arma::fill::zeros);
    std::vector<arma::uword> valid_sets;
    valid_sets.reserve(n_sets);

    for (arma::uword s = 0; s < n_sets; ++s)
    {
        const dtype *p_col = data.colptr(s);
        dtype *p_cdf = cdf_per_set_local.colptr(s);
        arma::uword n_valid = 0;

        // Compute histogram counts
        // MATLAB's hist assigns each value to the nearest bin center
        // Bin edges are midpoints between consecutive bin centers
        for (arma::uword i = 0; i < n_samples; ++i)
        {
            dtype val = p_col[i];
            if (!std::isfinite(val))
                continue;

            ++n_valid;

            // Values outside the bin range go to the first or last bin; others to the nearest bin center
            if (val <= p_bins[0])
            {
                p_cdf[0] += (dtype)1.0;
            }
            else if (val >= p_bins[no_bins - 1])
            {
                p_cdf[no_bins - 1] += (dtype)1.0;
            }
            else
            {
                // Binary search for the nearest bin center
                arma::uword lo = 0, hi = no_bins - 1;
                while (hi - lo > 1)
                {
                    arma::uword mid = (lo + hi) / 2;
                    if (val < p_bins[mid])
                        hi = mid;
                    else
                        lo = mid;
                }
                // val is between p_bins[lo] and p_bins[hi]
                // Assign to nearest bin center
                dtype edge = (p_bins[lo] + p_bins[hi]) / (dtype)2.0;
                if (val < edge)
                    p_cdf[lo] += (dtype)1.0;
                else
                    p_cdf[hi] += (dtype)1.0;
            }
        }

        // Cumulative sum and normalize
        if (n_valid > 0)
        {
            dtype cumsum = (dtype)0.0;
            for (arma::uword b = 0; b < no_bins; ++b)
            {
                cumsum += p_cdf[b];
                p_cdf[b] = cumsum / (dtype)n_valid;
            }
            valid_sets.push_back(s);
        }
        else
            for (arma::uword b = 0; b < no_bins; ++b)
                p_cdf[b] = std::numeric_limits<dtype>::quiet_NaN();
    }

    if (cdf_per_set != nullptr)
        *cdf_per_set = cdf_per_set_local;

    // --- Compute averaged CDF, mu, sig ---

    const arma::uword n_valid_sets = (arma::uword)valid_sets.size();

    if (cdf_avg != nullptr || mu != nullptr || sig != nullptr)
    {
        if (n_valid_sets == 0)
        {
            // No set has data (only possible with user bins)
            if (cdf_avg != nullptr)
                cdf_avg->set_size(no_bins), cdf_avg->fill(std::numeric_limits<dtype>::quiet_NaN());
            if (mu != nullptr)
                mu->set_size(9), mu->fill(std::numeric_limits<dtype>::quiet_NaN());
            if (sig != nullptr)
                sig->set_size(9), sig->fill(std::numeric_limits<dtype>::quiet_NaN());
        }
        else if (n_valid_sets == 1)
        {
            // No averaging needed
            if (cdf_avg != nullptr)
                *cdf_avg = cdf_per_set_local.col(valid_sets[0]);

            if (mu != nullptr || sig != nullptr)
            {
                arma::Col<dtype> mu_local(9);
                arma::Col<dtype> sig_local(9, arma::fill::zeros);
                const dtype *p_cdf = cdf_per_set_local.colptr(valid_sets[0]);
                for (arma::uword q = 0; q < 9; ++q)
                {
                    dtype level = (dtype)(q + 1) * (dtype)0.1;
                    arma::uword idx = 0;
                    for (arma::uword b = 0; b < no_bins; ++b)
                    {
                        if (p_cdf[b] >= level)
                        {
                            idx = b;
                            break;
                        }
                        idx = b;
                    }
                    mu_local(q) = p_bins[idx];
                }
                if (mu != nullptr)
                    *mu = mu_local;
                if (sig != nullptr)
                    *sig = sig_local;
            }
        }
        else
        {
            // Quantile-space averaging
            // Fine grid of probability levels 0, 0.001, ..., 1
            const arma::uword n_vals = 1001;
            arma::Col<dtype> vals(n_vals);
            for (arma::uword i = 0; i < n_vals; ++i)
                vals(i) = (dtype)i / (dtype)(n_vals - 1);

            // For each probability level, find x-value from each CDF and average
            arma::Col<dtype> Sc_q(n_vals); // averaged x-values in quantile space

            bool get_mu_sig = (mu != nullptr || sig != nullptr);
            arma::Mat<dtype> temp;
            if (get_mu_sig)
                temp.set_size(n_valid_sets, n_vals);

            // CDFs of the sets with finite values
            arma::Mat<dtype> cdf_valid;
            if (n_valid_sets != n_sets)
                cdf_valid = cdf_per_set_local.cols(arma::conv_to<arma::uvec>::from(valid_sets));
            const arma::Mat<dtype> &cdf_use = (n_valid_sets != n_sets) ? cdf_valid : cdf_per_set_local;

            for (arma::uword v = 0; v < n_vals; ++v)
            {
                dtype level = vals(v);
                double sum_x = 0.0; // in double: the mean of equal values stays on that value

                for (arma::uword s = 0; s < n_valid_sets; ++s)
                {
                    const dtype *p_cdf = cdf_use.colptr(s);
                    // Find first bin where CDF > level
                    arma::uword idx = no_bins - 1;
                    for (arma::uword b = 0; b < no_bins; ++b)
                    {
                        if (p_cdf[b] >= level)
                        {
                            idx = b;
                            break;
                        }
                    }
                    dtype x_val = p_bins[idx];
                    sum_x += (double)x_val;
                    if (get_mu_sig)
                        temp(s, v) = x_val;
                }
                Sc_q(v) = (dtype)(sum_x / (double)n_valid_sets);
            }

            // Compute mu and sig at quantile levels 0.1, 0.2, ..., 0.9
            if (get_mu_sig)
            {
                arma::Col<dtype> mu_local(9);
                arma::Col<dtype> sig_local(9);

                for (arma::uword q = 0; q < 9; ++q)
                {
                    // Quantile level (q+1)*0.1 corresponds to index (q+1)*100
                    // Use a window around it for robustness (matching MATLAB)
                    arma::uword center = (q + 1) * 100;
                    arma::uword i_start = (center >= 5) ? center - 5 : 0;
                    arma::uword i_end = (center + 5 < n_vals) ? center + 5 : n_vals - 1;

                    dtype sum_val = (dtype)0.0;
                    dtype sum_sq = (dtype)0.0;
                    arma::uword count = 0;

                    for (arma::uword v = i_start; v <= i_end; ++v)
                    {
                        for (arma::uword s = 0; s < n_valid_sets; ++s)
                        {
                            dtype val = temp(s, v);
                            sum_val += val;
                            sum_sq += val * val;
                            ++count;
                        }
                    }

                    dtype mean_val = sum_val / (dtype)count;
                    mu_local(q) = mean_val;

                    // Sample std (N - 1), as MATLAB's std
                    dtype n_f = (dtype)count;
                    dtype sample_var = (sum_sq - sum_val * sum_val / n_f) / (n_f - (dtype)1.0);
                    sig_local(q) = (sample_var > (dtype)0.0) ? std::sqrt(sample_var) : (dtype)0.0;
                }

                if (mu != nullptr)
                    *mu = mu_local;
                if (sig != nullptr)
                    *sig = sig_local;
            }

            // Map the averaged quantile function back to the bins: the CDF at bin b is the largest level whose
            // averaged quantile is nearest to bin b or a lower one, i.e. below the midpoint to the next bin (the
            // rule of the histogram above). Level 0 belongs to the first bin; Sc_q and the midpoints increase, so
            // 'count' (the number of levels up to bin b) carries over from one bin to the next.
            if (cdf_avg != nullptr)
            {
                arma::Col<dtype> Sc_local(no_bins);
                arma::uword count = 1;
                for (arma::uword b = 0; b < no_bins; ++b)
                {
                    if (b + 1 == no_bins)
                        count = n_vals;
                    else
                    {
                        const dtype edge = (p_bins[b] + p_bins[b + 1]) / (dtype)2.0;
                        while (count < n_vals && Sc_q(count) < edge)
                            ++count;
                    }
                    Sc_local(b) = (dtype)(count - 1) / (dtype)(n_vals - 1);
                }
                *cdf_avg = Sc_local;
            }
        }
    }
}

template void quadriga_lib::acdf(const arma::Mat<float> &data,
                                 arma::Col<float> *bins,
                                 arma::Mat<float> *cdf_per_set,
                                 arma::Col<float> *cdf_avg,
                                 arma::Col<float> *mu,
                                 arma::Col<float> *sig,
                                 arma::uword n_bins);

template void quadriga_lib::acdf(const arma::Mat<double> &data,
                                 arma::Col<double> *bins,
                                 arma::Mat<double> *cdf_per_set,
                                 arma::Col<double> *cdf_avg,
                                 arma::Col<double> *mu,
                                 arma::Col<double> *sig,
                                 arma::uword n_bins);
