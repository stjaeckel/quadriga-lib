// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Sum-of-sinusoids random number generator
SECTION!*/

/*!MD
# sos.rand
Spatially correlated Uniform distributed random numbers

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a
  preset, draws its phases and evaluates it at the given positions; see [[sos.val]] for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `quadriga_lib.sos.init( n_sin, n_gen, seed=seed )`,
  with or without a second device; the phases of a generator therefore do not depend on the number of
  generators
- Spatial frequencies: the preset rotated by the rotation of `quadriga_lib.sos.init( ..., rotate=True )`, one rotation
  per seed for all generators of the call. The presets are isotropic, so the direction-averaged ACF does not change;
  beyond the fitted range, one realization keeps a residual of rms `1/sqrt(2·n_sin)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [[sos.val]]; with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) with `"reciprocal"`, the value does
  not change when the devices swap positions; with different ones without `"reciprocal"` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- The Normal distributed value `s` of the generator is mapped to `0.5 · erfc( -s / sqrt(2) )`
- Each call with `seed = -1` gives a new realization. With a seed >= 0 the phases are the same on
  all platforms: the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and
  without AVX2 differ by the tolerance stated in [[sos.val]]. The random state of numpy is not used
- A seed selects the phases, not the field: calls with the same seed but other decorrelation
  distances or another preset return related fields, equal at the coordinate origin and
  correlated around it. Use different seeds, or several entries of `dist_decorr` in one call, for
  quantities that must be independent
- An optional array that is `None` or empty counts as not given

## Usage:
```
val = quadriga_lib.sos.rand( dist_decorr, pos, pos_b, *, dist_decorr_b, preset, seed )
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances; one generator per entry; must be >= 0; `(n_gen,)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; a 1-D array is one column, i.e. one x-coordinate per
  position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device; requires `pos_b`; must
  be >= 0; `None` = same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [[sos.preset]]; `str`; default: "Comb256"
- **`seed`** — Seed of the phases; `int`; must be >= -1; -1 seeds from the system random device;
  default: -1

## Output:
- **`val`** — Values, approximately Uniform distributed between 0 and 1; one row per position, one
  column per generator; `(n_pos, n_gen)`

## See also:
- [[sos.val]] (evaluation with given spatial frequencies and phases)
- [[sos.preset]], [[sos.init]] (the two steps this function combines)
- [[sos.randn]], [[sos.randi]] (Normal and integer values)
MD!*/

py::array_t<double> sos_rand(const py::array_t<double> &dist_decorr,
                             const py::array_t<double> &pos,
                             py::handle pos_b,
                             py::handle dist_decorr_b,
                             const std::string &preset,
                             arma::sword seed)
{
    const auto dist_decorr_a = qd_python_numpy2arma_Col<double>(dist_decorr, true);
    const auto pos_a = qd_python_numpy2arma_Mat<double>(pos, true);
    const auto pos_b_a = qd_python_numpy2arma_Mat<double>(pos_b, true);
    const auto dist_decorr_b_a = qd_python_numpy2arma_Col<double>(dist_decorr_b, true);

    arma::mat val;
    auto val_py = qd_python_init_output(pos_a.n_rows, dist_decorr_a.n_elem, &val);

    quadriga_lib::sos_rand<double>(dist_decorr_a, pos_a, val, pos_b_a, dist_decorr_b_a, preset, seed);

    return val_py;
}

/*!MD
# sos.randi
Spatially correlated integer random numbers

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a
  preset, draws its phases and evaluates it at the given positions; see [[sos.val]] for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `quadriga_lib.sos.init( n_sin, n_gen, seed=seed )`,
  with or without a second device; the phases of a generator therefore do not depend on the number of
  generators
- Spatial frequencies: the preset rotated by the rotation of `quadriga_lib.sos.init( ..., rotate=True )`, one rotation
  per seed for all generators of the call. The presets are isotropic, so the direction-averaged ACF does not change;
  beyond the fitted range, one realization keeps a residual of rms `1/sqrt(2·n_sin)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [[sos.val]]; with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) with `"reciprocal"`, the value does
  not change when the devices swap positions; with different ones without `"reciprocal"` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- The Uniform value `u` of [[sos.rand]] is mapped to `ceil( u · imax )`, limited to 1 ... `imax`
- Each call with `seed = -1` gives a new realization. With a seed >= 0 the phases are the same on
  all platforms: the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and
  without AVX2 differ by the tolerance stated in [[sos.val]], and an integer can then differ by 1
  where the Uniform value lies at a step. The random state of numpy is not used
- A seed selects the phases, not the field: calls with the same seed but other decorrelation
  distances or another preset return related fields, equal at the coordinate origin and
  correlated around it. Use different seeds, or several entries of `dist_decorr` in one call, for
  quantities that must be independent
- An optional array that is `None` or empty counts as not given

## Usage:
```
val = quadriga_lib.sos.randi( dist_decorr, pos, imax, pos_b, *, dist_decorr_b, preset, seed )
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances; one generator per entry; must be >= 0; `(n_gen,)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; a 1-D array is one column, i.e. one x-coordinate per
  position
- **`imax`** — Largest value; `int`; must be > 0
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device; requires `pos_b`; must
  be >= 0; `None` = same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [[sos.preset]]; `str`; default: "Comb256"
- **`seed`** — Seed of the phases; `int`; must be >= -1; -1 seeds from the system random device;
  default: -1

## Output:
- **`val`** — Integer values from 1 to `imax`, each with approximately the same probability;
  returned as `float64`; one row per position, one column per generator; `(n_pos, n_gen)`

## See also:
- [[sos.val]] (evaluation with given spatial frequencies and phases)
- [[sos.preset]], [[sos.init]] (the two steps this function combines)
- [[sos.randn]], [[sos.rand]] (Normal and Uniform values)
MD!*/

py::array_t<double> sos_randi(const py::array_t<double> &dist_decorr,
                              const py::array_t<double> &pos,
                              arma::uword imax,
                              py::handle pos_b,
                              py::handle dist_decorr_b,
                              const std::string &preset,
                              arma::sword seed)
{
    const auto dist_decorr_a = qd_python_numpy2arma_Col<double>(dist_decorr, true);
    const auto pos_a = qd_python_numpy2arma_Mat<double>(pos, true);
    const auto pos_b_a = qd_python_numpy2arma_Mat<double>(pos_b, true);
    const auto dist_decorr_b_a = qd_python_numpy2arma_Col<double>(dist_decorr_b, true);

    arma::mat val;
    auto val_py = qd_python_init_output(pos_a.n_rows, dist_decorr_a.n_elem, &val);

    quadriga_lib::sos_randi<double>(dist_decorr_a, pos_a, imax, val, pos_b_a, dist_decorr_b_a, preset, seed);

    return val_py;
}

/*!MD
# sos.randn
Spatially correlated Normal distributed random numbers

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a
  preset, draws its phases and evaluates it at the given positions; see [[sos.val]] for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `quadriga_lib.sos.init( n_sin, n_gen, seed=seed )`,
  with or without a second device; the phases of a generator therefore do not depend on the number of
  generators
- Spatial frequencies: the preset rotated by the rotation of `quadriga_lib.sos.init( ..., rotate=True )`, one rotation
  per seed for all generators of the call. The presets are isotropic, so the direction-averaged ACF does not change;
  beyond the fitted range, one realization keeps a residual of rms `1/sqrt(2·n_sin)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [[sos.val]]; with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) with `"reciprocal"`, the value does
  not change when the devices swap positions; with different ones without `"reciprocal"` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- Each call with `seed = -1` gives a new realization. With a seed >= 0 the phases are the same on
  all platforms: the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and
  without AVX2 differ by the tolerance stated in [[sos.val]]. The random state of numpy is not used
- A seed selects the phases, not the field: calls with the same seed but other decorrelation
  distances or another preset return related fields, equal at the coordinate origin and
  correlated around it. Use different seeds, or several entries of `dist_decorr` in one call, for
  quantities that must be independent
- An optional array that is `None` or empty counts as not given

## Usage:
```
val = quadriga_lib.sos.randn( dist_decorr, pos, pos_b, *, dist_decorr_b, preset, seed )
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances; one generator per entry; must be >= 0; `(n_gen,)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; a 1-D array is one column, i.e. one x-coordinate per
  position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device; requires `pos_b`; must
  be >= 0; `None` = same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [[sos.preset]]; `str`; default: "Comb256"
- **`seed`** — Seed of the phases; `int`; must be >= -1; -1 seeds from the system random device;
  default: -1

## Output:
- **`val`** — Values, approximately Normal distributed with zero mean and unit variance; one row
  per position, one column per generator; `(n_pos, n_gen)`

## See also:
- [[sos.val]] (evaluation with given spatial frequencies and phases)
- [[sos.preset]], [[sos.init]] (the two steps this function combines)
- [[sos.rand]], [[sos.randi]] (Uniform and integer values)
MD!*/

py::array_t<double> sos_randn(const py::array_t<double> &dist_decorr,
                              const py::array_t<double> &pos,
                              py::handle pos_b,
                              py::handle dist_decorr_b,
                              const std::string &preset,
                              arma::sword seed)
{
    const auto dist_decorr_a = qd_python_numpy2arma_Col<double>(dist_decorr, true);
    const auto pos_a = qd_python_numpy2arma_Mat<double>(pos, true);
    const auto pos_b_a = qd_python_numpy2arma_Mat<double>(pos_b, true);
    const auto dist_decorr_b_a = qd_python_numpy2arma_Col<double>(dist_decorr_b, true);

    arma::mat val;
    auto val_py = qd_python_init_output(pos_a.n_rows, dist_decorr_a.n_elem, &val);

    quadriga_lib::sos_randn<double>(dist_decorr_a, pos_a, val, pos_b_a, dist_decorr_b_a, preset, seed);

    return val_py;
}
