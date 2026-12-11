// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos.preset
Spatial frequencies and ACF of a predefined sum-of-sinusoids generator

- Returns precomputed spatial frequencies for the decorrelation distance $d_c$, together with the target ACF they were
  fitted to.
- A preset name is the ACF type `Exp`, `Gauss` or `Comb` followed by the number of sinusoids `n_sin` (128, 256, 512 or
  1024), e.g. `"Comb256"`. Upper and lower case must match.
- At the distance $D$, the target ACF is $e^{-D/d_c}$ for `Exp` and $e^{-(D/d_c)^2}$ for `Gauss`. `Comb` follows
  `Gauss` up to $D = d_c$ and `Exp` beyond. All three are $e^{-1}$ at $D = d_c$.
- Each doubling of `n_sin` doubles the computing time and lowers the mean squared error of the ACF by 3 to 5 dB.
  [[sos.calc_mse]] reports an $\text{MSE}_{dB}$ of -27, -31, -34 and -38 dB for `Exp128` to `Exp1024`, and -31, -36,
  -40 and -42 dB for `Comb128` to `Comb1024`. `Comb256` is a good default; take a larger table if the shape of the ACF
  matters, and a smaller one if speed does.

## Usage:
```
spatial_freq, acf, dist = quadriga_lib.sos.preset( name, dist_decorr )
```

## Inputs:
- **`name`** — Name of the preset, e.g. `"Comb256"`; `str`
- **`dist_decorr`** — Decorrelation distance $d_c$ in [m]; must be > 0; default: 10.0

## Outputs:
- **`spatial_freq`** — Spatial frequencies in [1/m] (used by [[sos.val]] and [[sos.map]] after the rotation of
  [[sos.init]]); `(n_sin, 3)`
- **`acf`** — Target ACF at the distances `dist` (used by [[sos.calc_mse]], [[sos.acf_interp]]); `(200,)`
- **`dist`** — Distances of the target ACF in [m], from 0 to $4.975\, d_c$ in steps of $0.025\, d_c$; `(200,)`

## Notes:
- **Dimensions**: the tables are 3-dimensional and work with positions of 1, 2 or 3 columns.
- **Fit at the decorrelation distance**: at $D = d_c$, the direction-averaged ACF of the sinusoids is 0.39 to 0.41
  instead of $e^{-1} \approx 0.37$ for the `Comb` tables and `Exp128`, so it falls to $e^{-1}$ 5 to 8 % beyond $d_c$.
  For the other tables it does so within 2.5 % of $d_c$.
- **Beyond the largest distance of the target ACF**: no sinusoid has a wavelength above 20 decorrelation distances.
  The direction-averaged ACF therefore stays near 0 (its magnitude is below 0.015 at 10, 20, 50 and 100 decorrelation
  distances), and the mean over a large area is not offset. One realization keeps a residual
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).
- **How the tables were made**: [[sos.generate]] with the 200-sample target ACF for $d_c$ = 10 m,
  `sizes = [n_sin, 3, 300]`, `fit = [0.005, 15 / 49.75]`, no flags, and the seeds 39, 3, 2, 5 (`Exp`), 13, 32, 6, 21
  (`Gauss`) and 13, 25, 37, 47 (`Comb`) for 128 to 1024 sinusoids. Sinusoid $n$ points in direction $n$ of the spiral
  lattice of [[sos.calc_mse]]. The tables are stored for 10 m and scaled by $10 / d_c$.

## See also:
- [[sos.init]] (SOS phases and rotation for the generators)
- [[sos.generate]] (spatial frequencies for other target ACFs)
MD!*/

py::tuple sos_preset(const std::string &name,
                     double dist_decorr)
{
    // Output allocation; the number of sinusoids is known only after the call
    arma::vec acf, dist;
    auto acf_py = qd_python_init_output((arma::uword)200, &acf);
    auto dist_py = qd_python_init_output((arma::uword)200, &dist);

    const arma::mat spatial_freq = quadriga_lib::sos_preset<double>(name, dist_decorr, &acf, &dist);

    auto freq_py = qd_python_copy2numpy(&spatial_freq);

    return py::make_tuple(freq_py, acf_py, dist_py);
}

/*!MD
# sos.init
Draw random phases and a random rotation for a set of sum-of-sinusoids generators

- Draws the SOS phases of `n_gen` generators and, with `rotate=True`, the random rotation of their spatial frequencies
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).
- The phases are uniform in $[-\pi, \pi)$. The matrix is filled column by column from one random stream, so for the
  same seed, column `g` does not depend on `n_gen`.
- The rotation is uniformly distributed over all rotations. It comes from a stream of its own, so the phases do not
  depend on whether it is requested. Pass it to [[sos.val]], [[sos.map]] and [[sos.remove_bias]], which apply it as
  `spatial_freq @ sos_rotation.T`.

## Usage:
```
sos_phase = quadriga_lib.sos.init( n_sin, n_gen, *, seed )
sos_phase, sos_rotation = quadriga_lib.sos.init( n_sin, n_gen, *, seed, rotate=True )
```

## Inputs:
- **`n_sin`** — Number of sinusoids per generator (the rows of the spatial frequencies); `int`; must be > 0
- **`n_gen`** — Number of generators; `int`; must be > 0
- **`seed`** — Seed of the SOS phases and the rotation; `int`; must be >= -1; -1 seeds from the system random device
  and gives new values on each call; default: -1
- **`rotate`** — `True`: also return the rotation `sos_rotation`; default: False

## Outputs:
- **`sos_phase`** — SOS phases in [rad] (used by [[sos.val]], [[sos.map]], [[sos.remove_bias]]); `(n_sin, n_gen)`
- **`sos_rotation`** — Rotation matrix of the spatial frequencies (used by [[sos.val]], [[sos.map]],
  [[sos.remove_bias]]); only with `rotate = True`; `(3, 3)`

## Notes:
- **Reproducibility**: a seed >= 0 gives the same phases on all platforms (no distribution class of the standard
  library is used) and the same rotation within rounding. The random state of numpy is not used.

## See also:
- [[sos.preset]] (spatial frequencies the phases belong to)
- [[sos.val]] (evaluation)
MD!*/

py::object sos_init(arma::uword n_sin,
                    arma::uword n_gen,
                    arma::sword seed,
                    py::handle rotate)
{
    const bool rotate_b = qd_python_flag(rotate, false, "rotate");
    qd_python_check_output_size({n_sin, n_gen}, sizeof(double)); // ValueError before the C++ allocation
    arma::mat rotation;
    const arma::mat phase = quadriga_lib::sos_init<double>(n_sin, n_gen, seed, rotate_b ? &rotation : nullptr);
    if (!rotate_b)
        return qd_python_copy2numpy(&phase);
    return py::make_tuple(qd_python_copy2numpy(&phase), qd_python_copy2numpy(&rotation));
}

/*!MD
# sos.generate
Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF

- Fits `n_sin` spatial frequencies so that the ACF of the sinusoids
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)) approximates the target ACF in all directions.
  The target ACF should reach to about 5 decorrelation distances.
- Each sinusoid has a fixed direction and a signed spatial frequency along it. By default, the directions lie on the
  half circle (`n_dim = 2`) or on a spiral lattice on the upper hemisphere (`n_dim = 3`), built like the test
  directions of [[sos.calc_mse]] with `n_sin` points. With the flag `"randdir"` they are random.
- The fit runs in passes. In each pass, each sinusoid gets the spatial frequency that best fits the residual between
  the target and the other sinusoids along its direction: a grid search with a spacing of `0.1 / max(dist)`, then a
  refinement. The new spatial frequency is kept if the cost decreases. The cost is the mean squared error of the ACF
  over the test directions ([[sos.calc_mse]]) plus the tail term. The fit stops after a pass that lowers the cost by
  less than a factor of 1e-6 (1e-3 with the tail term), or after 1000 passes.
- The result is used like a preset: SOS phases from [[sos.init]], values from [[sos.val]].

## Usage:
```
spatial_freq, mse_pass, test_dir = quadriga_lib.sos.generate( acf, dist, sizes, *, fit, flags, seed )
```

## Inputs:
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos.preset]]); at least 2 elements; `(n_acf,)`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, increase strictly and be finite; `(n_acf,)`
- **`sizes`** — Sizes `[n_sin, n_dim, n_dir]`, a list or an `int`; 1 to 3 entries, and missing entries take their
  defaults
  - `n_sin`: number of sinusoids; must be > 0
  - `n_dim`: number of dimensions; 1, 2 or 3; default 3
  - `n_dir`: number of test directions; must be > 0; default 10; not used for `n_dim = 1`
- **`fit`** — Fit settings `[spatial_freq_min, spatial_freq_max, tail_weight]`; at most 3 entries, and missing entries
  take their defaults; default: `None`
  - `spatial_freq_min`: lower limit of the magnitude of the spatial frequencies in [1/m]; must be >= 0; default 0,
    which means no limit
  - `spatial_freq_max`: upper limit of the magnitude in [1/m]; must be finite or NaN; NaN or a value <= 0 selects
    `15 / max(dist)`; the resulting limit must be larger than `spatial_freq_min`; default NaN
  - `tail_weight`: weight of the tail term; must be finite and >= 0; 0 turns the tail term off; default 0.1; used only
    for `n_dim = 1`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"randdir"`: random directions of the sinusoids instead of regular ones
  - `"incremental"`: the first pass builds up the set sinusoid by sinusoid, instead of starting from random spatial
    frequencies
- **`seed`** — Seed of the random directions, start values and signs; `int`; must be >= -1; -1 seeds from the system
  random device; default: -1

## Outputs:
- **`spatial_freq`** — Spatial frequencies in [1/m] (used by [[sos.val]], [[sos.map]], [[sos.calc_mse]]);
  `(n_sin, n_dim)`
- **`mse_pass`** — Mean squared error of the ACF over the test directions after each pass, on a linear scale and
  without the tail term, so it may rise between passes when the tail term is used; `(n_pass,)`
- **`test_dir`** — Test directions in [rad], the same as in [[sos.calc_mse]] for the same `n_dir`; `(n_dir, 2)` with
  the columns {azimuth, elevation} for `n_dim = 3`, `(n_dir, 1)` with the azimuth for `n_dim = 2`, and empty `(0, 0)`
  for `n_dim = 1`

## Notes:
- **Low spatial frequencies**: sinusoids with nearly the same spatial frequency look alike within `dist` but add up
  beyond it, and so do sinusoids near zero spatial frequency. The values then stay correlated beyond the largest
  distance of the target ACF (`acf_tail` of [[sos.calc_mse]]). In 2-D and 3-D, set `spatial_freq_min`; the presets use
  0.05 divided by the decorrelation distance.
- **Tail term** (1-D only): `tail_weight` times the mean of $R^2$ from `max(dist)` to `50 · max(dist)`. It lets the
  ACF fall to an rms of about $1/\sqrt{2N}$ beyond the range, but raises the error within the range, most for smooth
  targets such as Gaussian or Bessel (Jakes) ACFs. A smaller weight raises it less but leaves more correlation beyond
  the range. Set `tail_weight = 0` for targets that stay correlated beyond the range (periodic ones, or ones with a
  constant part). `spatial_freq_min` does not help in 1-D, since sinusoids then collect at this limit.
- **Test directions**: with few of them (e.g. 10), the result fits those directions and is worse in others. The
  presets were made with 300.
- **Search grid**: it has `( spatial_freq_max - spatial_freq_min ) · max(dist) / 0.1 + 1` points (151 by default),
  whose cosines are stored for all distances of the target ACF. It may have at most 100000 points.
- **Repeatability**: the function runs on one thread. A seed >= 0 makes the result repeatable on one platform. Since
  the search takes accept/reject decisions, a difference in the last bit of the input or of the math library can give
  another table of the same quality.

## See also:
- [[sos.calc_mse]] (mean squared error of the result)
- [[sos.preset]] (precomputed tables)
MD!*/

py::tuple sos_generate(const py::array_t<double> &acf,
                       const py::array_t<double> &dist,
                       const py::handle &sizes,
                       const py::handle &fit,
                       py::handle flags,
                       arma::sword seed)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const auto acf_a = qd_python_numpy2arma_Col<double>(acf, true);
    const auto dist_a = qd_python_numpy2arma_Col<double>(dist, true);
    const auto sizes_a = qd_python_numpy2arma_Col<arma::uword>(sizes, true, false, "sizes");
    const auto fit_a = qd_python_numpy2arma_Col<double>(fit, true); // None is empty: all defaults

    // Outputs; the number of passes and the size of test_dir are known only after the call
    arma::mat test_dir;
    arma::vec mse_pass;

    const arma::mat spatial_freq = quadriga_lib::sos_generate<double>(acf_a, dist_a, sizes_a, fit_a, flags_l, seed, &mse_pass, &test_dir);

    auto freq_py = qd_python_copy2numpy(&spatial_freq);
    auto mse_pass_py = qd_python_copy2numpy(&mse_pass);
    auto test_dir_py = qd_python_copy2numpy(&test_dir);

    return py::make_tuple(freq_py, mse_pass_py, test_dir_py);
}

/*!MD
# sos.calc_mse
Mean squared error of the ACF of a set of sinusoids

- Compares the ACF $R$ of the sinusoids ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)) with the
  target ACF $R_t$ at $K$ test points $\Delta\mathbf{x}_k$. The result is the mean squared error (MSE), given in dB:

  $$ \text{MSE} = \frac{1}{K} \sum_{k=1}^{K} \left( R(\Delta\mathbf{x}_k) - R_t(\lvert \Delta\mathbf{x}_k \rvert) \right)^2, \qquad \text{MSE}_{dB} = 10 \log_{10} \text{MSE} $$

- $\text{MSE}_{dB}$ is negative for an MSE below 1; smaller values mean a better approximation, and an exact match
  gives -Inf. The three MSE results differ only in their test points.
- Test directions: for `n_dim = 1` the only direction is the axis. For `n_dim = 2` there are `n_dir` directions on the
  half circle with the azimuth $\pi i / n_{dir}$. For `n_dim = 3` there are `n_dir` directions on a spiral (Fibonacci)
  lattice on the upper hemisphere, with $\sin(\theta_i) = (i + 0.5) / n_{dir}$ and the azimuth $i \pi (3 - \sqrt{5})$
  wrapped to $(-\pi, \pi]$, where $\theta$ is the elevation and $i$ = 0 ... `n_dir - 1`.

## Usage:
```
mse_dB, mse_core_dB, mse_all_dB, acf_tail, test_dir = quadriga_lib.sos.calc_mse( spatial_freq, acf, \
    dist, *, n_dir )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos.preset]] or [[sos.generate]]);
  `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos.preset]]); at least 2 elements; `(n_acf,)`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, be equally spaced and finite; `(n_acf,)`
- **`n_dir`** — Number of test directions; `int`; must be > 0; not used for `n_dim = 1`; default: 10

## Outputs:
- **`mse_dB`** — $\text{MSE}_{dB}$ at the distances `dist` along the test directions; `float`
- **`mse_core_dB`** — $\text{MSE}_{dB}$ on the grid of [[sos.acf_approx]] against [[sos.acf_2d]], within a radius of
  `n_acf` grid steps around the center; for `n_dim = 3` averaged over the three planes; for `n_dim = 1` at the
  distances `dist`, where it equals the result along the test directions; `float`
- **`mse_all_dB`** — $\text{MSE}_{dB}$ on the complete grid, which reaches to twice the last distance `max(dist)` and
  has a target of 0 beyond it; for `n_dim = 1` on the whole axis; `float`
- **`acf_tail`** — ACF of the sinusoids, averaged over the test directions, at 2, 4, 10 and 20 times `max(dist)`,
  where the target is 0; `n_low` sinusoids near zero spatial frequency show up as a plateau of height `n_low / n_sin`;
  `(4,)`
- **`test_dir`** — Test directions in [rad]; `(n_dir, 2)` with the columns {azimuth, elevation} for `n_dim = 3`,
  `(n_dir, 1)` with the azimuth for `n_dim = 2`, and empty `(0, 0)` for `n_dim = 1`

## See also:
- [[sos.generate]] (minimizes this MSE, in 1-D plus a tail term)
- [[sos.acf_approx]], [[sos.acf_2d]] (the two grids that are compared)
MD!*/

py::tuple sos_calc_mse(const py::array_t<double> &spatial_freq,
                       const py::array_t<double> &acf,
                       const py::array_t<double> &dist,
                       arma::uword n_dir)
{
    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    const auto acf_a = qd_python_numpy2arma_Col<double>(acf, true);
    const auto dist_a = qd_python_numpy2arma_Col<double>(dist, true);

    // Output allocation; the size of test_dir depends on the number of dimensions
    double mse_core_dB = 0.0, mse_all_dB = 0.0;
    arma::vec acf_tail;
    arma::mat test_dir;
    auto acf_tail_py = qd_python_init_output((arma::uword)4, &acf_tail);

    double mse_dB = quadriga_lib::sos_calc_mse<double>(freq_a, acf_a, dist_a, n_dir, &mse_core_dB, &mse_all_dB, &acf_tail, &test_dir);

    auto test_dir_py = qd_python_copy2numpy(&test_dir);

    return py::make_tuple(mse_dB, mse_core_dB, mse_all_dB, acf_tail_py, test_dir_py);
}
