// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos.acf_2d
Target ACF on a 2-D grid

- Evaluates a rotationally symmetric target ACF on a square grid by linear interpolation at the radial distance.
  Beyond the last distance $D_{max}$ of the target ACF, the value is 0.
- The grid axis runs from $-2 D_{max}$ to $2 D_{max}$ with the spacing of `dist`. It has `n_grid = 4·n_acf - 3`
  points, and its center is element `2·n_acf - 2` (0-based).
- The result is the reference for [[sos.acf_approx]].

## Usage:
```
acf_2d, dist_2d = quadriga_lib.sos.acf_2d( acf, dist )
```

## Inputs:
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos.preset]]); at least 2 elements; `(n_acf,)`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, be equally spaced and finite; `(n_acf,)`

## Outputs:
- **`acf_2d`** — Target ACF on the grid; `(n_grid, n_grid)`
- **`dist_2d`** — Grid axis in [m]; `(n_grid,)`

## See also:
- [[sos.acf_approx]] (ACF of the sinusoids on the same grid)
- [[sos.calc_mse]] (mean squared error between the two)
MD!*/

py::tuple sos_acf_2d(const py::array_t<double> &acf,
                     const py::array_t<double> &dist)
{
    const auto acf_a = qd_python_numpy2arma_Col<double>(acf, true);
    const auto dist_a = qd_python_numpy2arma_Col<double>(dist, true);

    // Output allocation of the optional output (a table with fewer than 2 samples is left to the library to reject)
    const arma::uword n_grid = (acf_a.n_elem < 2) ? 0 : 4 * acf_a.n_elem - 3;
    arma::vec dist_2d;
    auto dist_2d_py = qd_python_init_output(n_grid, &dist_2d);

    const arma::mat acf_2d = quadriga_lib::sos_acf_2d<double>(acf_a, dist_a, &dist_2d);

    return py::make_tuple(qd_python_copy2numpy(&acf_2d), dist_2d_py);
}

/*!MD
# sos.acf_approx
ACF produced by a set of sinusoids

- Evaluates the ACF $R$ of the sinusoids ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)) on the
  grid axis of [[sos.acf_2d]]. Only the distances `dist` are used, not the ACF values.
- For `n_dim = 1` the result lies along the axis, `(n_grid, 1, 1)`. For `n_dim = 2` it covers the x-y plane,
  `(n_grid, n_grid, 1)`. For `n_dim = 3` it covers the x-y, x-z and y-z planes at the index 0, 1 and 2 of the last
  axis, `(n_grid, n_grid, 3)`.
- In a plane, the row index belongs to the second axis and the column index to the first. Each plane is exactly
  point-symmetric about its center, since $R(-\Delta\mathbf{x}) = R(\Delta\mathbf{x})$.

## Usage:
```
acf_approx, dist_2d = quadriga_lib.sos.acf_approx( spatial_freq, dist )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos.preset]] or [[sos.generate]]);
  `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, be equally spaced and finite; at least 2 elements;
  `(n_acf,)`

## Outputs:
- **`acf_approx`** — ACF of the sinusoids; its size depends on `n_dim` as described above
- **`dist_2d`** — Grid axis in [m]; `(n_grid,)`

## See also:
- [[sos.acf_2d]] (target ACF on the same grid)
- [[sos.calc_mse]] (mean squared error between the two)
MD!*/

py::tuple sos_acf_approx(const py::array_t<double> &spatial_freq,
                         const py::array_t<double> &dist)
{
    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    const auto dist_a = qd_python_numpy2arma_Col<double>(dist, true);

    // Output allocation of the optional output (invalid sizes are left to the library to reject)
    const arma::uword n_grid = (dist_a.n_elem < 2) ? 0 : 4 * dist_a.n_elem - 3;
    arma::vec dist_2d;
    auto dist_2d_py = qd_python_init_output(n_grid, &dist_2d);

    const arma::cube acf_approx = quadriga_lib::sos_acf_approx<double>(freq_a, dist_a, &dist_2d);

    return py::make_tuple(qd_python_copy2numpy(&acf_approx), dist_2d_py);
}

/*!MD
# sos.acf_estimate
Monte-Carlo estimate of the ACF of one generator

- Estimates the ACF of one realization of a generator from its values at `2·n_pos` random positions in a cube with the
  half edge `0.4 · max(bins)` around the origin. For each distance bin, the estimate is the mean of the product of the
  two values of all position pairs in the bin. This uses the zero mean and unit variance of the generator, so the
  estimate is not limited to [-1, 1].
- Bin `i` reaches from the midpoint between `bins[i-1]` and `bins[i]` (excluded) to the midpoint between `bins[i]` and
  `bins[i+1]` (included). The first bin starts at 1e-5 m, and the last ends half a mean bin spacing above the last bin
  center.
- `acf_est_dual` is the same estimate for the reciprocal value of two devices ([[sos.val]]). The first `n_pos`
  positions belong to the first device and the others to the second, and two links form a pair if the distances
  between their first devices and between their second devices fall into the same bin. This estimate approximates the
  square of the ACF.
- The estimate scatters around the ACF of the sinusoids, by about 0.25 at one decorrelation distance when `max(bins)`
  is 5 decorrelation distances. The mean over many realizations approaches that ACF.

## Usage:
```
acf_est, dist_est, acf_est_dual = quadriga_lib.sos.acf_estimate( spatial_freq, sos_phase, bins, n_pos, \
    *, seed )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos.preset]] or [[sos.generate]]);
  `(n_sin, 3)`
- **`sos_phase`** — SOS phases of one generator in [rad] (from [[sos.init]]); `(n_sin,)`
- **`bins`** — Bin centers in [m]; must be >= 0, increase strictly and be finite; at least 2 elements; `(n_bin,)`
- **`n_pos`** — Number of random positions per device; `int`; must be > 1
- **`seed`** — Seed of the positions; `int`; must be >= -1; -1 seeds from the system random device; default: -1

## Outputs:
- **`acf_est`** — Estimated ACF; `(n_bin,)`
- **`dist_est`** — Mean distance of the pairs in each bin in [m]; `(n_bin,)`
- **`acf_est_dual`** — Estimated ACF for two devices; `(n_bin,)`

## Notes:
- **Empty bins**: bins with fewer than 6 pairs give NaN in `acf_est` and `dist_est`. `acf_est_dual` counts its own
  pairs.
- **Cost**: one device has `2·n_pos^2` pairs. The GENERIC kernel is used, so the result does not depend on the CPU.

## See also:
- [[sos.acf_approx]] (ACF of the sinusoids in closed form)
MD!*/

py::tuple sos_acf_estimate(const py::array_t<double> &spatial_freq,
                           const py::array_t<double> &phase,
                           const py::array_t<double> &bins,
                           arma::uword n_pos,
                           arma::sword seed)
{
    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    const auto phase_a = qd_python_numpy2arma_Col<double>(phase, true);
    const auto bins_a = qd_python_numpy2arma_Col<double>(bins, true);

    arma::vec dist_est, acf_est_dual;
    auto dist_est_py = qd_python_init_output(bins_a.n_elem, &dist_est);
    auto acf_est_dual_py = qd_python_init_output(bins_a.n_elem, &acf_est_dual);

    const arma::vec acf_est = quadriga_lib::sos_acf_estimate<double>(freq_a, phase_a, bins_a, n_pos, seed, &dist_est, &acf_est_dual);

    return py::make_tuple(qd_python_copy2numpy(&acf_est), dist_est_py, acf_est_dual_py);
}

/*!MD
# sos.acf_interp
Target ACF at given distances

- Interpolates a target ACF linearly at the given distances. Beyond the last distance of the target ACF, the result is
  the last value of the table.

## Usage:
```
acf_out = quadriga_lib.sos.acf_interp( acf, dist, dist_out )
```

## Inputs:
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos.preset]]); at least 2 elements; `(n_acf,)`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, increase strictly and be finite; `(n_acf,)`
- **`dist_out`** — Distances in [m] at which the ACF is wanted; must be >= 0; `(n_out,)`

## Output:
- **`acf_out`** — ACF at the distances `dist_out`; `(n_out,)`

## See also:
- [[sos.preset]] (target ACFs of the predefined models)
MD!*/

py::array_t<double> sos_acf_interp(const py::array_t<double> &acf,
                                   const py::array_t<double> &dist,
                                   const py::array_t<double> &dist_out)
{
    const auto acf_a = qd_python_numpy2arma_Col<double>(acf, true);
    const auto dist_a = qd_python_numpy2arma_Col<double>(dist, true);
    const auto dist_out_a = qd_python_numpy2arma_Col<double>(dist_out, true);

    const arma::vec val = quadriga_lib::sos_acf_interp<double>(acf_a, dist_a, dist_out_a);
    return qd_python_copy2numpy(&val);
}
