// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Sum-of-sinusoids random number generator
SECTION!*/

/*!SECTION_DESC
These functions generate **spatially correlated random numbers**: values that are random, but similar at
nearby positions. Two positions that are much closer than the *decorrelation distance* get almost the same
value, two positions that are far apart get uncorrelated values (see the presets below for the limit of one
realization). The decorrelation distance is the distance
at which the correlation has fallen to `exp(-1)`, about 0.37. Typical uses are shadow fading maps and the
spatially consistent parameters of the 3GPP TR 38.901 channel model.<br><br>

The values are a sum of sinusoids, `s(x) = sqrt(2/N) · sum_n cos( 2·pi · f_n·x + phi_n )`. The spatial frequencies
`f_n` set how the correlation falls with the distance, i.e. the autocorrelation function (ACF). The random
phases `phi_n` select one realization of the random field. The generator needs no map and no grid:
positions can be anywhere, in 1, 2 or 3 dimensions, and the same spatial frequencies and phases always give the
same field.<br><br>

The functions are in the submodule `quadriga_lib.sos`: [[sos.val]] is called as `quadriga_lib.sos.val`. In the
examples, `np` is numpy.<br><br>

**Quick start**<br>
[[sos.randn]] sets up the generators, draws the phases and returns the values in one call. [[sos.rand]]
and [[sos.randi]] do the same for Uniform and integer values.

```
# 1000 positions; one row per position, columns are (x, y, z) in meters
pos = np.random.default_rng(0).random((1000, 3)) * 100

# One independent generator per decorrelation distance: 10 m and 50 m
dist_decorr = [10, 50]

# Normal distributed values with zero mean and unit variance, shape (1000, 2)
val = quadriga_lib.sos.randn(dist_decorr, pos, seed=42)

# Uniform values between 0 and 1, and integers from 1 to 6
uni = quadriga_lib.sos.rand(dist_decorr, pos, seed=42)
dice = quadriga_lib.sos.randi(dist_decorr, pos, 6, seed=42)
```

The argument `seed` is the seed. With the same seed, decorrelation distances and preset, a later call returns the same
field, also at other positions. Without a seed every call gives a new field. The functions have their own
random stream; the random state of numpy has no effect on them.<br><br>

A seed selects a set of phases and a rotation, not a field. Calls with the same seed but another decorrelation distance
or another preset return related fields: they are equal at the coordinate origin and correlated around it. Quantities
that must be independent of each other, such as shadow fading and delay spread, therefore need different seeds, or one
call with one entry of `dist_decorr` per quantity: the generators of one call are independent.<br><br> **Keeping a
generator**<br> A generator is the spatial frequencies from [[sos.preset]], turned by the rotation from [[sos.init]],
and the phases from [[sos.init]]. [[sos.val]] evaluates them. Each column of the phase array is one independent
generator. Evaluating many generators in one call is much cheaper than one call per generator, because the sines and
cosines of the positions are shared: 20 generators take less than twice as long as one.

```
# Spatial frequencies of a predefined generator for a decorrelation distance of 10 m
spatial_freq, acf, dist = quadriga_lib.sos.preset("Comb256", 10)

# Phases of 20 generators, each column one independent random field, and the rotation of the spatial frequencies
sos_phase, sos_rotation = quadriga_lib.sos.init(spatial_freq.shape[0], 20, seed=42, rotate=True)
spatial_freq = spatial_freq @ sos_rotation.T

# Values of all 20 generators at the positions, shape (1000, 20)
val_all = quadriga_lib.sos.val(spatial_freq, sos_phase, pos)

# The same fields at other positions, at any later time
pos_new = pos + 2.5
val_new = quadriga_lib.sos.val(spatial_freq, sos_phase, pos_new)

# Uniform distributed output
val_uni = quadriga_lib.sos.val(spatial_freq, sos_phase, pos, flags="uniform")

# Map on a regular grid, shape (n_y, n_x, 1, 20); the first generator is saved as an image
x = np.arange(0, 250.5, 0.5)
y = np.arange(0, 100.5, 0.5)
grid = quadriga_lib.sos.map(spatial_freq, sos_phase, x, y)
quadriga_lib.tools.write_png("map.png", grid[:, :, 0, 0])
```

- **Positions:** one row per position, `(n_pos, 3)`. Results have one row per position and one column per
  generator, `(n_pos, n_gen)`. A one-dimensional array is one coordinate per position: `[x, y, z]` is three
  positions on the x-axis; one position is a two-dimensional array with one row.
- **Presets:** `Exp`, `Gauss` and `Comb`, each with 128, 256, 512 or 1024 sinusoids, e.g. `"Exp512"`. `Exp`
  is the exponential ACF `exp(-d/d0)`, `Gauss` is `exp(-(d/d0)^2)`, and `Comb` follows `Gauss` up to the
  decorrelation distance `d0` and `Exp` beyond it. Each doubling of the number of sinusoids doubles the
  computing time and lowers the error of the ACF by 3 to 4 dB: [[sos.calc_mse]] reports 28, 31, 34 and
  38 dB for `Exp128` to `Exp1024` and 31, 35, 39 and 42 dB for `Comb128` to `Comb1024`. `"Comb256"` is a
  good default; take a larger table if the shape of the ACF matters, a smaller one if speed does.
- **Far apart:** the errors above cover the fitted range, up to 5 decorrelation distances. Beyond it, the ACF of
  one realization does not fall to zero but keeps a residual of rms `1/sqrt(2·n_sin)`, 0.044 for 256 sinusoids.
  With fixed spatial frequencies it is the same in every realization. The rotation of [[sos.init]], new for each seed,
  turns it into a random residual that averages out over realizations; [[sos.randn]], [[sos.rand]],
  [[sos.randi]] and the layout functions use it, [[gbsm.init]] returns it on request.
- **Both ends mobile:** if a value belongs to a link between two moving devices, pass both positions.
  The value then changes smoothly when either device moves, keeps the correlation of one device while the
  other stays, and does not change when the two ends swap.

```
# Positions of the two ends of 1000 links; one value per link and generator, shape (1000, 20)
pos_tx = pos
pos_rx = np.random.default_rng(1).random((1000, 3)) * 100
val_link = quadriga_lib.sos.val(spatial_freq, sos_phase, pos_tx, pos_rx)
```

- **Mean over an area:** the values at positions that lie within a few decorrelation distances of each
  other are similar, so their average is not zero for a single realization. This is how a correlated
  field behaves. [[sos.remove_bias]] can force the average to zero if an application needs it. This
  removes variance: for 200 positions in a square with an edge of 20 decorrelation distances 2.5 %, for
  an edge of 5 decorrelation distances 14 %, for 2 already 44 %. It is meant for positions that spread
  over many decorrelation distances.
- **Coordinates:** use local coordinates. The argument `f_n·x` of a sinusoid is computed in double
  precision and is known to about 1e-16 of its size, so the values lose accuracy with the distance from
  the origin counted in wavelengths. Up to 1e9 wavelengths (more than 1e9 m for a decorrelation distance
  of 10 m) the results stay within the tolerance stated in [[sos.val]].
- **Threads and memory:** the functions that take noticeable time use the OpenMP threads of the process,
  except [[sos.generate]], which runs on one thread. No result depends on the number of threads,
  except the last digits of the errors of [[sos.calc_mse]].
  [[sos.val]] computes in its output: it needs no further memory of that size for one device and one more
  array of that size for two reciprocal devices.

**Own autocorrelation functions**<br>
[[sos.generate]] finds the spatial frequencies for any ACF that is given as a table over the distance, and
[[sos.calc_mse]] reports how well the result fits. The table should reach to about 5 decorrelation
distances.

```
# Target ACF from 0 to 5 decorrelation distances, here a Gaussian shape with 5 m
dist_own = np.arange(200) * 0.125
acf_own = np.exp(-np.square(dist_own / 5))

# 256 sinusoids in 3-D, 300 test directions, wavelengths up to 20 decorrelation distances (100 m)
freq_own, ase, test_dir = quadriga_lib.sos.generate(acf_own, dist_own, 256, n_dir=300, spatial_freq_min=0.01, seed=1)

# Approximation error in dB, larger is better; about 35 dB for this example
mse_dB, mse_core_dB, mse_all_dB, acf_tail, test_dir = quadriga_lib.sos.calc_mse(freq_own, acf_own, dist_own)
```

The result is used like a preset: draw phases with [[sos.init]] and evaluate with [[sos.val]]. To
change the decorrelation distance afterwards, divide the spatial frequencies and multiply the distances by the
same factor.<br><br>

**Reference**<br>
S. Jaeckel, L. Raschkowski, F. Burkhardt, L. Thiele; "Efficient Sum-of-Sinusoids-Based Spatial Consistency
for the 3GPP New-Radio Channel Model"; 2018 IEEE Globecom Workshops (GC Wkshps); 2018; Available:
<a target="_blank" rel="noopener noreferrer" href="https://ieeexplore.ieee.org/document/8644265">IEEE Xplore</a> (Original version),
<a target="_blank" rel="noopener noreferrer" href="publications/2018_sum_of_sinusoids.pdf">PDF version</a>,
<a target="_blank" rel="noopener noreferrer" href="publications/2018_sum_of_sinusoids.md">Markdown version</a><br><br>
SECTION_DESC!*/

/*!MD
# sos.val
Spatially correlated random values at given positions

- Sum-of-sinusoids generator: at position `x` a generator with `n_sin` sinusoids produces
  `s(x) = sqrt(2/n_sin) · sum_n cos( 2·pi · f_n·x + phi_n )`, with the spatial frequencies `f_n` (rows of
  `spatial_freq`, in cycles per meter) and the phases `phi_n` (one column of `sos_phase`)
- For uniformly random phases, `s` has zero mean, unit variance and the autocorrelation function
  (ACF) `(1/n_sin) · sum_n cos( 2·pi · f_n·dx )`, which approximates the target ACF the
  spatial frequencies were fitted to; with many sinusoids the values are approximately Normal distributed
- All generators of one call share the spatial frequencies; each column of `sos_phase` is one generator. The
  sines and cosines of the positions are computed once and reused for all generators
- Positions are given as one row per position with the columns `(x, y, z)`; they may have fewer
  columns than `spatial_freq`; missing coordinates are 0
- One device (`pos_b` omitted): `val = s(pos)`
- Two devices (`pos_b` given): one generator over the positions of both,
  `s(x, y) = sqrt(2/n_sin) · sum_n cos( 2·pi · (f_n·x + b·f_p(n)·y) + phi_n )`, with
  `b = spatial_freq_scale_b` and `p` a fixed pseudo-random permutation of the sinusoids that depends only on
  `n_sin` and pairs no sinusoid with itself. The correlation of two links approximates the product of the
  ACFs of the two moves; while one device stays at its position, it is the ACF of one device (with
  the flag `"reciprocal"` for devices more than about one decorrelation distance apart)
- The flag `"reciprocal"` (requires `b = 1`): `val = ( s(pos, pos_b) + s(pos_b, pos) ) / sqrt( 2 + 2·c )` with
  `c = (1/n_sin) · sum_n cos( 2·pi · (f_n - f_p(n))·(pos - pos_b) )`. The value does not change when the
  two devices swap their positions; for devices closer than about one decorrelation distance the
  correlation of two links contains the term this symmetry requires
- Without `"reciprocal"`: `val = s(pos, pos_b)`. With `pos` and `pos_b` exchanged, the same phases give a
  second field with the same statistics, for example the arrival value of a link whose departure value
  is `val`
- For large moves of both devices the correlation keeps a residual with rms `1/sqrt(2·n_sin)`
- With `"reciprocal"`, a position where `c = -1` (possible only for tables with few sinusoids) gives NaN
- The flag `"uniform"` maps the values to `0.5 · erfc( -val / sqrt(2) )`, which is uniform between 0 and
  1 as far as `val` is Normal distributed. The limits 0 and 1 are included: a value far out in the
  tail is rounded to them
- Kernels: GENERIC computes in double precision. AVX2 evaluates sine and cosine in single
  precision; its values differ from GENERIC by less than `4e-7 · sqrt( 2·n_sin )`, typically by
  less than 1e-6; with two devices and `"reciprocal"` the difference is scaled by
  `2 / sqrt( 2 + 2·c )`, at most about 1.7 for the presets; with 2 sinusoids the difference can
  exceed this scaled bound, measured up to about 20 times
- Accuracy far from the origin: the argument `f_n·x` is known to about 1e-16 of its size. The
  bound between the kernels holds up to about 1e9 periods of the sinusoids; beyond that both
  kernels lose accuracy at the same rate
- A NaN or infinite coordinate gives NaN at that position and does not affect other positions
- The value at a position does not depend on the other positions or generators of the call, nor
  on the number of threads
- An optional array that is `None` or empty counts as not given

## Usage:
```
val = quadriga_lib.sos.val( spatial_freq, sos_phase, pos, pos_b, *, spatial_freq_scale_b, flags, \
    use_kernel )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`sos_phase`** — Phases; one column per generator; `(n_sin, n_gen)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; not more columns than `spatial_freq`; a 1-D array is one column,
  i.e. one x-coordinate per position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`spatial_freq_scale_b`** — Spatial-frequency scale of the second device, i.e. decorrelation distance of the
  first device divided by that of the second; must be > 0; other than 1 requires `pos_b` and flags
  without `"reciprocal"`; default: 1.0
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["reciprocal"]`; a given list replaces the default list
  - `"reciprocal"`: two devices: the value does not change when the devices swap positions
  - `"uniform"`: values Uniform between 0 and 1; without it, Normal(0,1)
- **`use_kernel`** — Compute kernel: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2 (throws if
  unavailable); `int`; default: 0

## Output:
- **`val`** — Values; one row per position, one column per generator; `(n_pos, n_gen)`

## See also:
- [[sos.preset]] (spatial frequencies and ACF of the predefined models)
- [[sos.init]] (random phases)
- [[sos.map]] (evaluation on a grid)
- [[sos.randn]] (generator set-up and evaluation in one call)
MD!*/

py::array_t<double> sos_val(const py::array_t<double> &spatial_freq,
                            const py::array_t<double> &phase,
                            const py::array_t<double> &pos,
                            py::handle pos_b,
                            double spatial_freq_scale_b,
                            py::handle flags,
                            int use_kernel)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"reciprocal"}, "flags");

    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    const auto phase_a = qd_python_numpy2arma_Mat<double>(phase, true);
    const auto pos_a = qd_python_numpy2arma_Mat<double>(pos, true);
    const auto pos_b_a = qd_python_numpy2arma_Mat<double>(pos_b, true);

    arma::mat val;
    auto val_py = qd_python_init_output(pos_a.n_rows, phase_a.n_cols, &val);

    quadriga_lib::sos_val<double>(freq_a, phase_a, pos_a, val, pos_b_a, spatial_freq_scale_b, flags_l, use_kernel);

    return val_py;
}

/*!MD
# sos.map
Spatially correlated random values on a regular grid

- Evaluates the generators of [[sos.val]] for one device at all combinations of the grid vectors
- Output in meshgrid order: element `[iy, ix, iz, g]` belongs to the position
  `(x[ix], y[iy], z[iz])` and to generator `g`, i.e. column `g` of `sos_phase`
- The number of grid vectors given must not exceed the number of columns of `spatial_freq`; a `y` or `z`
  that is `None` or empty means a single sample at 0 on that axis
- `z` can be given without `y` if `spatial_freq` has 3 columns
- The values are those of [[sos.val]] at the grid points, bit for bit; kernels, accuracy and the
  Uniform mapping are described there

## Usage:
```
map = quadriga_lib.sos.map( spatial_freq, sos_phase, x, y, z, *, flags, use_kernel )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`sos_phase`** — Phases; one column per generator; `(n_sin, n_gen)`
- **`x`** — Grid points on the x-axis; `(nx,)`
- **`y`** — Grid points on the y-axis; requires `n_dim >= 2`; `None` = one sample at 0, `ny = 1`;
  `(ny,)`; default: `None`
- **`z`** — Grid points on the z-axis; requires `n_dim = 3`; `None` = one sample at 0, `nz = 1`;
  `(nz,)`; default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"uniform"`: values Uniform between 0 and 1; without it, Normal(0,1)
- **`use_kernel`** — Compute kernel: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2 (throws if
  unavailable); `int`; default: 0

## Output:
- **`map`** — Values; `(ny, nx, nz, n_gen)`

## See also:
- [[sos.val]] (evaluation at arbitrary positions, two devices)
MD!*/

py::array_t<double> sos_map(const py::array_t<double> &spatial_freq,
                            const py::array_t<double> &phase,
                            const py::array_t<double> &x,
                            py::handle y,
                            py::handle z,
                            py::handle flags,
                            int use_kernel)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    const auto phase_a = qd_python_numpy2arma_Mat<double>(phase, true);
    const auto x_a = qd_python_numpy2arma_Col<double>(x, true);
    const auto y_a = qd_python_numpy2arma_Col<double>(y, true);
    const auto z_a = qd_python_numpy2arma_Col<double>(z, true);

    const arma::uword nx = x_a.n_elem, ny = y_a.is_empty() ? 1 : y_a.n_elem;
    const arma::uword nz = z_a.is_empty() ? 1 : z_a.n_elem, n_gen = phase_a.n_cols;

    std::vector<arma::cube> map;
    auto map_py = qd_python_init_output(ny, nx, nz, n_gen, &map);

    quadriga_lib::sos_map<double>(freq_a, phase_a, x_a, map, y_a, z_a, flags_l, use_kernel);

    return map_py;
}

/*!MD
# sos.remove_bias
Remove the sample mean of sum-of-sinusoids generators over a set of positions

- One realization of a spatially correlated random field has a non-zero mean over a finite set of
  positions. Its variance over the realizations is the mean of the autocorrelation function (ACF)
  over all pairs of positions, which is much larger than `1 / n_pos` when the positions lie within
  a few decorrelation distances of each other. This is a property of any correlated field, not an
  error of the generator
- This function adds one offset to all phases of a generator such that the mean of the Normal
  distributed values of [[sos.val]] over the given positions becomes zero
- Closed form, no iteration: with `z_n = mean over the positions of exp( j·2·pi · f_n·x )` and
  `Z = sum_n z_n · exp( j·phi_n )`, the mean is `sqrt(2/n_sin) · Re( exp( j·offset ) · Z )`,
  which vanishes for `offset = pi/2 - arg(Z)` and for that value minus pi; the one with the
  smaller magnitude is applied, so the offset lies between -pi/2 and pi/2
- One offset per generator; with two devices (`pos_b` given) it zeroes the mean of the two-device value
  of [[sos.val]] with the same `spatial_freq_scale_b` and flag `"reciprocal"`
- Two reciprocal devices at a position where the normalization of [[sos.val]] is singular (`c = -1`) throw
- Effect on the statistics: the result is the field conditioned on a zero mean over the positions.
  The variance at a position drops from 1 to `1 - c^2 / v`, where `v` is the variance of the
  sample mean and `c` the mean ACF between that position and all positions; on average over the
  positions the loss is at least `v`. It is small only if the positions spread over many
  decorrelation distances. For positions within about one decorrelation distance most of the
  variance is removed
- The zero mean holds for exactly these positions and spatial frequencies. It is lost when the phases are
  used with other spatial frequencies (another decorrelation distance) or positions
- Rule of thumb, measured for 200 positions in a square with the edge `L` and the decorrelation
  distance `d` (`Comb256`): the variance drops by 74 % for `L = d`, 44 % for `L = 2·d`, 14 % for
  `L = 5·d`, 5 % for `L = 10·d`, 2.5 % for `L = 20·d` and less than 1 % from `L = 50·d` on
- Phases are returned in the interval from -pi (included) to pi (excluded). A generator whose
  `abs(Z)` is below `1e-14 · n_sin` already has a zero mean for every offset and is returned
  unchanged, also if its phases lie outside that interval
- The C++ in/out argument `sos_phase` is split into `sos_phase_in` and `sos_phase_out`: the input array is not modified,
  the corrected phases are a new array; C++ messages name it `sos_phase`
- An optional array that is `None` or empty counts as not given

## Usage:
```
sos_phase_out, offset, mean_before = quadriga_lib.sos.remove_bias( spatial_freq, sos_phase_in, pos, pos_b, \
    *, spatial_freq_scale_b, flags )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`sos_phase_in`** — Phases; one column per generator; `(n_sin, n_gen)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; not more columns than `spatial_freq`; a 1-D array is one column,
  i.e. one x-coordinate per position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; default: `None`
- **`spatial_freq_scale_b`** — Spatial-frequency scale of the second device as in [[sos.val]]; must be > 0;
  other than 1 requires `pos_b` and flags without `"reciprocal"`; default: 1.0
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = `["reciprocal"]`; a given list replaces the default list
  - `"reciprocal"`: two devices: the reciprocal mode of [[sos.val]]

## Outputs:
- **`sos_phase_out`** — Corrected phases; `(n_sin, n_gen)`
- **`offset`** — Offsets added to the phases; `(n_gen, 1)`
- **`mean_before`** — Sample mean of the values of [[sos.val]] for the given arguments before the
  correction; `(n_gen, 1)`

## See also:
- [[sos.val]] (the values whose mean is removed)
MD!*/

py::tuple sos_remove_bias(const py::array_t<double> &spatial_freq,
                          const py::array_t<double> &phase_in,
                          const py::array_t<double> &pos,
                          py::handle pos_b,
                          double spatial_freq_scale_b,
                          py::handle flags)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {"reciprocal"}, "flags");

    // Read inputs; the phases are modified by the library and therefore copied
    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    arma::mat phase_out = qd_python_numpy2arma_Mat<double>(phase_in, false);
    const auto pos_a = qd_python_numpy2arma_Mat<double>(pos, true);
    const auto pos_b_a = qd_python_numpy2arma_Mat<double>(pos_b, true);

    arma::mat offset, mean_before;
    quadriga_lib::sos_remove_bias<double>(freq_a, phase_out, pos_a, pos_b_a,
                                          spatial_freq_scale_b, flags_l, &offset, &mean_before);

    return py::make_tuple(qd_python_copy2numpy(&phase_out), qd_python_copy2numpy(&offset),
                          qd_python_copy2numpy(&mean_before));
}
