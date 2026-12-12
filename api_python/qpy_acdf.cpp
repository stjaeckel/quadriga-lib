// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Math functions
SECTION!*/

/*!SECTION_DESC
Helper functions for rotations and coordinates, fast trigonometry, interpolation and statistics. The library uses them
internally; they are also useful in own code.

- **Rotations and coordinates**: [[calc_rotation_matrix]] turns orientations into rotation matrices; [[fast_geo2cart]]
  and [[fast_cart2geo]] convert between Cartesian vectors and azimuth, elevation and length.
- **Fast trigonometry** for very large arrays: [[fast_sincos]].
- **Interpolation**: [[interp]] interpolates several data sets on one grid at once, in 1D or 2D.
- **Statistics**: [[acdf]] gives the empirical CDFs of several data sets and their average.

**Conventions**:

- Angles: azimuth in $[-\pi, \pi]$, counted from the x-axis toward the y-axis; elevation in $[-\pi/2, \pi/2]$,
  counted from the x-y plane, $\pi/2$ points to the zenith.
- Elementwise functions: all inputs have the same shape, the outputs too; empty inputs give empty outputs.
- Fast functions (`fast_*`): each has an AVX2 kernel and a GENERIC kernel (plain C++), both within the error stated per
  function; `use_kernel = 0` picks AVX2 where the CPU has it. [[fast_sincos]] computes in single precision and returns
  float32 also for float64 input: it is meant for very large arrays, where a double output would double the memory;
  double-precision callers use `numpy.sin` and `numpy.cos`. [[fast_geo2cart]] and [[fast_cart2geo]] return float64;
  their GENERIC kernel computes in double, so `use_kernel = 1` gives full double precision.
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

## Usage:
```
cdf_per_set, bins_out, cdf_avg, mu, sig = quadriga_lib.tools.acdf( data, bins, *, n_bins )
```

## Inputs:
- **`data`** — Data sets, one per column, magnitudes below about 1e18; `(n_samples, n_sets)`
- **`bins`** — Bin centers, finite and strictly ascending; `(n_bins_in,)`; default: `None` (generated bins)
- **`n_bins`** — Number of generated bins, >= 2; not used with `bins`; default: 201

## Outputs:
- **`cdf_per_set`** — CDF of each set at the bin centers; `(n_bins_out, n_sets)`
- **`bins_out`** — Bin centers, `bins` or the generated ones; `(n_bins_out,)`
- **`cdf_avg`** — Average CDF of the sets, in quantile space; `(n_bins_out,)`
- **`mu`** — Mean over the sets of the quantiles at 0.1, ..., 0.9; `(9,)`
- **`sig`** — Standard deviation over the sets of these quantiles; `(9,)`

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
  and the quantile statistics, which are NaN if no set has finite values (possible only with `bins`); with
  generated bins, `data` without finite values throws.

## See also:
- [[calc_delay_spread]] (delay spreads of many CIRs, a typical input)
MD!*/

py::tuple acdf(const py::array_t<double> &data,
               py::handle bins,
               arma::uword n_bins)
{
    const auto data_a = qd_python_numpy2arma_Mat<double>(data, true);
    const auto bins_in_a = qd_python_numpy2arma_Col<double>(bins, true);

    arma::uword n_bins_out = bins_in_a.empty() ? n_bins : bins_in_a.n_elem;
    arma::uword n_sets = data_a.n_cols;

    arma::mat cdf_per_set;
    arma::vec cdf_avg, bins_out, mu, sig;

    auto cdf_per_set_py = qd_python_init_output(n_bins_out, n_sets, &cdf_per_set);
    auto cdf_avg_py = qd_python_init_output(n_bins_out, &cdf_avg);
    auto mu_py = qd_python_init_output(9, &mu);
    auto sig_py = qd_python_init_output(9, &sig);

    if (!bins_in_a.empty())
        bins_out = bins_in_a;

    quadriga_lib::acdf<double>(data_a, &bins_out, &cdf_per_set, &cdf_avg, &mu, &sig, n_bins);

    auto bins_out_py = qd_python_copy2numpy(&bins_out);

    return py::make_tuple(cdf_per_set_py, bins_out_py, cdf_avg_py, mu_py, sig_py);
}
