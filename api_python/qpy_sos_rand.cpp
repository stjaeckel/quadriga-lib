// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos.rand
Spatially correlated Uniform distributed random numbers

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos.init]]
  for `seed`, and evaluates it at the positions with [[sos.val]]
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.
- Each Normal distributed value $s$ is mapped to $\frac{1}{2} \operatorname{erfc}( -s / \sqrt{2} )$.

## Usage:
```
val = quadriga_lib.sos.rand( dist_decorr, pos, pos_b, *, dist_decorr_b, preset, seed )
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `(n_gen,)`
- **`pos`** — Positions of the first device in m, one row per position; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a
  1-D array is one column, i.e. one x-coordinate per position
- **`pos_b`** — Positions of the second device in m, one row per position; `None` or empty means one device; the number
  of columns may differ from `pos`; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a 1-D array is one column, i.e. one
  x-coordinate per position; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device in m; requires `pos_b`; must be >= 0; `None` or
  empty means the same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [[sos.preset]]; `str`; default: "Comb256"
- **`seed`** — Seed of the SOS phases and the rotation, >= 0; `int`; -1: drawn from the system random device, a new
  realization on each call; default: -1

## Output:
- **`val`** — Values, approximately Uniform distributed between 0 and 1; one row per position, one column per
  generator; `(n_pos, n_gen)`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos.val]].
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos.randn]], [[sos.randi]] (Normal and integer values)
- [[sos.val]] (evaluation of a kept generator)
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

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos.init]]
  for `seed`, and evaluates it at the positions with [[sos.val]]
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.
- Each Uniform value $u$ of [[sos.rand]] is mapped to `ceil( u · imax )` and limited to 1 ... `imax`.

## Usage:
```
val = quadriga_lib.sos.randi( dist_decorr, pos, imax, pos_b, *, dist_decorr_b, preset, seed )
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `(n_gen,)`
- **`pos`** — Positions of the first device in m, one row per position; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a
  1-D array is one column, i.e. one x-coordinate per position
- **`imax`** — Largest value; `int`; must be > 0
- **`pos_b`** — Positions of the second device in m, one row per position; `None` or empty means one device; the number
  of columns may differ from `pos`; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a 1-D array is one column, i.e. one
  x-coordinate per position; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device in m; requires `pos_b`; must be >= 0; `None` or
  empty means the same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [[sos.preset]]; `str`; default: "Comb256"
- **`seed`** — Seed of the SOS phases and the rotation, >= 0; `int`; -1: drawn from the system random device, a new
  realization on each call; default: -1

## Output:
- **`val`** — Integer values from 1 to `imax`, each with approximately the same probability; returned as `float64`;
  one row per position, one column per generator; `(n_pos, n_gen)`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos.val]], and an integer can then differ by 1 where the Uniform value lies at a step.
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos.randn]], [[sos.rand]] (Normal and Uniform values)
- [[sos.val]] (evaluation of a kept generator)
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

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos.init]]
  for `seed`, and evaluates it at the positions with [[sos.val]]
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.

## Usage:
```
val = quadriga_lib.sos.randn( dist_decorr, pos, pos_b, *, dist_decorr_b, preset, seed )
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `(n_gen,)`
- **`pos`** — Positions of the first device in m, one row per position; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a
  1-D array is one column, i.e. one x-coordinate per position
- **`pos_b`** — Positions of the second device in m, one row per position; `None` or empty means one device; the number
  of columns may differ from `pos`; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a 1-D array is one column, i.e. one
  x-coordinate per position; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device in m; requires `pos_b`; must be >= 0; `None` or
  empty means the same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [[sos.preset]]; `str`; default: "Comb256"
- **`seed`** — Seed of the SOS phases and the rotation, >= 0; `int`; -1: drawn from the system random device, a new
  realization on each call; default: -1

## Output:
- **`val`** — Values, approximately Normal distributed with zero mean and unit variance; one row per position, one
  column per generator; `(n_pos, n_gen)`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos.val]].
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos.rand]], [[sos.randi]] (Uniform and integer values)
- [[sos.val]] (evaluation of a kept generator)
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
