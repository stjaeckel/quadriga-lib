// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!SECTION_DESC
These functions generate **spatially correlated random values**: values that are similar at nearby positions and
independent far apart. Typical uses are shadow-fading maps and the spatially consistent random values of the 3GPP TR
38.901 channel model ([[random_sets]]). The values are sums of sinusoids (SOS)
([Jaeckel et al. 2018](publications.html#jaeckel-2018-sos)). They need no map or grid: positions can be anywhere in 1,
2 or 3 dimensions, and the same generator gives the same value at the same position in every call.

The functions are in the submodule `quadriga_lib.sos`: [[sos.val]] is called as `quadriga_lib.sos.val`.

**Terms**:

| Term | Meaning |
| --- | --- |
| Random field | A random value at every position. One draw of the whole field is a realization. |
| Spatial frequency | A vector in [1/m] that sets the direction and the number of periods per meter of one sinusoid. |
| SOS phase | The random start phase of one sinusoid in [rad]. |
| Generator | One set of spatial frequencies with one set of SOS phases. It gives one realization of a random field. Generators that share the spatial frequencies but have their own SOS phases give independent realizations. |
| ACF | Autocorrelation function: the correlation of the values at two positions as a function of the displacement between them. |
| Decorrelation distance | The distance at which the ACF has fallen to $e^{-1} \approx 0.37$. |
| Target ACF | The ACF that the spatial frequencies are fitted to, given as values at a list of distances that starts at 0. |
| Preset | Precomputed spatial frequencies for one target ACF and number of sinusoids, e.g. `Comb256` ([[sos.preset]]). |
| Device | The owner of a position. With two devices, a value belongs to the link between them, e.g. between a base station and a terminal. |
| Reciprocal value | A value of two devices that stays the same when the devices swap positions. |
| Directed value | A value of two devices that changes when the devices swap positions. Swapping the devices gives a second field with the same statistics, e.g. for a quantity at the arrival end of a link whose departure-end value is the first. |

**Model**:

A generator with $N$ sinusoids has the spatial frequencies $\mathbf{f}_n$ (the rows of `spatial_freq`, from
[[sos.preset]] or [[sos.generate]]) and the SOS phases $\varphi_n$ (one column of `sos_phase`, from [[sos.init]]). Its
value at the position $\mathbf{x}$ is

$$ s(\mathbf{x}) = \sqrt{\frac{2}{N}} \sum_{n=1}^{N} \cos\left( 2\pi\, \mathbf{f}_n \cdot \mathbf{x} + \varphi_n \right) $$

Over uniformly random SOS phases, $s$ has zero mean and unit variance, and with many sinusoids it is approximately
Normal distributed. The correlation of two values at the displacement $\Delta\mathbf{x}$ is the ACF of the sinusoids

$$ R(\Delta\mathbf{x}) = \frac{1}{N} \sum_{n=1}^{N} \cos\left( 2\pi\, \mathbf{f}_n \cdot \Delta\mathbf{x} \right) $$

which approximates the target ACF that the spatial frequencies were fitted to. To change the decorrelation distance,
divide the spatial frequencies and multiply the distances of the target ACF by the same factor.

**Two devices**: a value that belongs to a link between two moving devices at the positions $\mathbf{x}$ (`pos`) and
$\mathbf{y}$ (`pos_b`) comes from one generator over both positions. The directed value is

$$ s(\mathbf{x}, \mathbf{y}) = \sqrt{\frac{2}{N}} \sum_{n=1}^{N} \cos\left( 2\pi \left( \mathbf{f}_n \cdot \mathbf{x} + b\, \mathbf{f}_{p(n)} \cdot \mathbf{y} \right) + \varphi_n \right) $$

where $p$ is a fixed pseudo-random permutation of the sinusoids that depends only on $N$ and pairs no sinusoid with
itself, and $b$ is the decorrelation distance of the first device divided by that of the second (`decorr_ratio`). For
$b = 1$ the reciprocal value is

$$ s_r(\mathbf{x}, \mathbf{y}) = \frac{s(\mathbf{x}, \mathbf{y}) + s(\mathbf{y}, \mathbf{x})}{\sqrt{2 + 2c}} \quad \text{with} \quad c = \frac{1}{N} \sum_{n=1}^{N} \cos\left( 2\pi (\mathbf{f}_n - \mathbf{f}_{p(n)}) \cdot (\mathbf{x} - \mathbf{y}) \right) $$

A reciprocal value needs the same decorrelation distance at both devices. For $b \ne 1$, or with the flag `"directed"`
of [[sos.val]], the value is therefore the directed value. Both values change smoothly when either device moves. The
correlation of two links approximates the product of the ACFs of the two moves, so while one device stays, it is the
ACF of the other device; for the reciprocal value this holds only for devices more than about one decorrelation
distance apart ([[sos.val]]).

**Rotation**: beyond the largest distance of the target ACF (5 decorrelation distances for the presets), the ACF of
one realization does not fall to 0. It keeps a residual of rms $1/\sqrt{2N}$, which is 0.044 for 256 sinusoids. With
fixed spatial frequencies this residual is the same in every realization. [[sos.init]] therefore also draws a random
rotation `sos_rotation` per seed. [[sos.val]], [[sos.map]] and [[sos.remove_bias]] take it as an input and use the
rotated spatial frequencies `spatial_freq @ sos_rotation.T`, so the residual averages out over realizations.
[[sos.randn]], [[sos.rand]], [[sos.randi]] and the layout functions rotate, and [[gbsm.init]] returns the rotation on
request.

**Seeds**: a seed selects SOS phases and a rotation, not a field. Calls with the same seed but other spatial
frequencies (another decorrelation distance or preset) return related fields, which are equal at the coordinate origin
and correlated around it. Quantities that must be independent, such as shadow fading and delay spread, need different
seeds or different columns of one call.

**Mean over an area**: values at positions within a few decorrelation distances of each other are similar, so their
mean is not 0 in one realization. This is how a correlated field behaves. [[sos.remove_bias]] sets the mean to 0 at
the cost of variance.

**Workflow**:

1. Spatial frequencies: [[sos.preset]] returns them for a predefined target ACF and decorrelation distance.
   [[sos.generate]] fits them to another target ACF.
2. SOS phases and rotation: [[sos.init]] draws them from a seed, one column per generator.
3. Values: [[sos.val]] evaluates the generators, with their rotation, at given positions, for one or two devices.
   [[sos.map]] evaluates them on a regular grid. All generators of one call share the sines and cosines of the
   positions, so many generators in one call cost much less than one call each.
4. Optional: [[sos.remove_bias]] changes the SOS phases so that the mean over a set of positions is 0.

[[sos.randn]] (Normal), [[sos.rand]] (Uniform) and [[sos.randi]] (integers) do steps 1 to 3 in one call, from the
decorrelation distances, the positions and a seed. To check spatial frequencies, [[sos.calc_mse]] reports the mean
squared error of their ACF against the target ACF, [[sos.acf_approx]] and [[sos.acf_2d]] give both ACFs on a grid, and
[[sos.acf_estimate]] estimates the ACF of one realization. [[sos.acf_interp]] interpolates a target ACF at given
distances.

**Conventions**:

- Positions: one row per position with the columns (x, y, z) in [m]. With fewer columns, the missing coordinates are
  0.
- Values: Normal distributed with zero mean and unit variance. The flag `"uniform"` maps them to Uniform between 0 and
  1.
- Seeds: -1 seeds from the system random device and gives new values on each call. A seed >= 0 gives the same SOS
  phases on all platforms and the same rotation within rounding. The random state of numpy is not used.
- Threads: the functions that take noticeable time run in parallel, except [[sos.generate]]. No result depends on the
  number of threads beyond the last digits of [[sos.calc_mse]].
- Target ACF tables: functions that need equally spaced distances accept deviations of up to 1e-4 of the step.
SECTION_DESC!*/

/*!MD
# sos.val
Spatially correlated random values at given positions

- Evaluates generators at given positions. All generators share the spatial frequencies, and each column of
  `sos_phase` is one generator. The formulas are in the
  [section intro](python_api.html#sec-sum-of-sinusoids-random-fields).
- With one device (`pos_b` omitted), the result is $s(\mathbf{x})$ at the positions `pos`.
- With two devices (`pos_b` given), the result is the reciprocal value $s_r$. With the flag `"directed"`, or with
  `decorr_ratio` other than 1, it is the directed value $s(\mathbf{x}, \mathbf{y})$.

## Usage:
```
val = quadriga_lib.sos.val( spatial_freq, sos_phase, pos, *, sos_rotation, flags, pos_b, \
    decorr_ratio, use_kernel )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos.preset]] or [[sos.generate]]);
  `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`sos_phase`** — SOS phases in [rad], one column per generator (from [[sos.init]]); `(n_sin, n_gen)`
- **`pos`** — Positions of the first device in [m]; at most `n_dim` columns; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)`; a 1-D array is one column, i.e. one x-coordinate per position
- **`sos_rotation`** — Random rotation of the spatial frequencies (from [[sos.init]]); applied as
  `spatial_freq @ sos_rotation.T`; `None` or empty means the spatial frequencies are used as given; requires 3 columns
  of `spatial_freq`; `(3, 3)`; default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"directed"`: with two devices, the directed value instead of the reciprocal value; no effect for one device
  - `"uniform"`: values Uniform between 0 and 1 instead of Normal(0,1)
- **`pos_b`** — Positions of the second device in [m]; `None` or empty means one device; at most `n_dim` columns, and
  the number may differ from `pos`; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a 1-D array is one column, i.e. one
  x-coordinate per position; default: `None`
- **`decorr_ratio`** — Decorrelation distance of the first device divided by that of the second ($b$ in the
  [section intro](python_api.html#sec-sum-of-sinusoids-random-fields)); must be finite and > 0; a value other than 1
  requires `pos_b` and gives the directed value; default: 1.0
- **`use_kernel`** — Compute kernel ([usage notes](python_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC, 2
  = AVX2; `int`; default: 0

## Output:
- **`val`** — Values; one row per position, one column per generator; `(n_pos, n_gen)`

## Notes:
- **Correlation of reciprocal values**: while one device stays, the correlation is the ACF of the other device only
  for devices more than about one decorrelation distance apart. For closer devices it contains a further term that the
  symmetry requires. For large moves of both devices the correlation keeps a residual of rms $1/\sqrt{2N}$.
- **Singular normalization**: for the reciprocal value, a position where the term $c$ of the reciprocal value
  ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)) is -1 gives NaN. This is possible only for
  tables with few sinusoids.
- **Uniform values**: the flag `"uniform"` maps a value $s$ to $\frac{1}{2} \operatorname{erfc}( -s / \sqrt{2} )$,
  which is uniform as far as $s$ is Normal distributed. Values far out in the tail are rounded to 0 or 1.
- **Kernels**: GENERIC computes in double precision. AVX2 reduces $\mathbf{f}_n \cdot \mathbf{x}$ to one period in
  double precision, evaluates sine and cosine and partial sums over 16 sinusoids in single precision, and adds these
  in double precision. It differs from GENERIC by less than $4 \cdot 10^{-7} \sqrt{2N}$, typically by less than 1e-6.
  For the reciprocal value the difference can be up to $2 / \sqrt{2 + 2c}$ times this bound, with $c$ as in the
  section intro, which is at most about 1.7 for the presets. With 2 sinusoids the difference was measured up to about
  20 times the bound.
- **Far from the origin**: use local coordinates. The argument $\mathbf{f}_n \cdot \mathbf{x}$ is known to about 1e-16
  of its size, so the kernel bound holds up to about 1e9 periods of the sinusoids (more than 1e9 m for a decorrelation
  distance of 10 m). Beyond that, both kernels lose accuracy at the same rate, and from 2^53 periods on every position
  returns the value at the origin.
- **Independence**: the value at a position does not depend on the other positions or generators of the call. A NaN or
  infinite coordinate gives NaN at that position only.

## See also:
- [[sos.map]] (evaluation on a grid)
- [[sos.randn]] (generators set up and evaluated in one call)
- [[sos.remove_bias]] (zero mean over a set of positions)
MD!*/

py::array_t<double> sos_val(const py::array_t<double> &spatial_freq,
                            const py::array_t<double> &phase,
                            const py::array_t<double> &pos,
                            py::handle sos_rotation,
                            py::handle flags,
                            py::handle pos_b,
                            double decorr_ratio,
                            int use_kernel)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    const auto phase_a = qd_python_numpy2arma_Mat<double>(phase, true);
    const auto pos_a = qd_python_numpy2arma_Mat<double>(pos, true);
    const auto rotation_a = qd_python_numpy2arma_Mat<double>(sos_rotation, true);
    const auto pos_b_a = qd_python_numpy2arma_Mat<double>(pos_b, true);

    arma::mat val;
    auto val_py = qd_python_init_output(pos_a.n_rows, phase_a.n_cols, &val);

    quadriga_lib::sos_val<double>(freq_a, phase_a, pos_a, val, rotation_a, flags_l, pos_b_a, decorr_ratio, use_kernel);

    return val_py;
}

/*!MD
# sos.map
Spatially correlated random values on a regular grid

- Evaluates generators for one device at all combinations of the grid vectors. The values are those of [[sos.val]] at
  the grid points.
- The result is in meshgrid order: element `[iy, ix, iz, g]` belongs to the position `(x[ix], y[iy], z[iz])` and to
  generator `g`.

## Usage:
```
map = quadriga_lib.sos.map( spatial_freq, sos_phase, x, *, sos_rotation, flags, y, z, use_kernel )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos.preset]] or [[sos.generate]]);
  `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`sos_phase`** — SOS phases in [rad], one column per generator (from [[sos.init]]); `(n_sin, n_gen)`
- **`x`** — Grid points on the x-axis in [m]; `(nx,)`
- **`sos_rotation`** — Random rotation of the spatial frequencies (from [[sos.init]]); applied as
  `spatial_freq @ sos_rotation.T`; `None` or empty means the spatial frequencies are used as given; requires 3 columns
  of `spatial_freq`; `(3, 3)`; default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"uniform"`: values Uniform between 0 and 1 instead of Normal(0,1), as in [[sos.val]]
- **`y`** — Grid points on the y-axis in [m]; requires `n_dim >= 2`; `None` or empty means one sample at 0; `(ny,)`;
  default: `None`
- **`z`** — Grid points on the z-axis in [m]; requires `n_dim = 3`, also without `y`; `None` or empty means one sample
  at 0; `(nz,)`; default: `None`
- **`use_kernel`** — Compute kernel ([usage notes](python_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC, 2
  = AVX2; `int`; default: 0

## Output:
- **`map`** — Values; element `(iy, ix, iz, g)` belongs to the grid position as described above and to generator `g`;
  `(ny, nx, nz, n_gen)`

## See also:
- [[sos.val]] (evaluation at given positions and for two devices)
MD!*/

py::array_t<double> sos_map(const py::array_t<double> &spatial_freq,
                            const py::array_t<double> &phase,
                            const py::array_t<double> &x,
                            py::handle sos_rotation,
                            py::handle flags,
                            py::handle y,
                            py::handle z,
                            int use_kernel)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    const auto phase_a = qd_python_numpy2arma_Mat<double>(phase, true);
    const auto rotation_a = qd_python_numpy2arma_Mat<double>(sos_rotation, true);
    const auto x_a = qd_python_numpy2arma_Col<double>(x, true);
    const auto y_a = qd_python_numpy2arma_Col<double>(y, true);
    const auto z_a = qd_python_numpy2arma_Col<double>(z, true);

    const arma::uword nx = x_a.n_elem, ny = y_a.is_empty() ? 1 : y_a.n_elem;
    const arma::uword nz = z_a.is_empty() ? 1 : z_a.n_elem, n_gen = phase_a.n_cols;

    std::vector<arma::cube> map;
    auto map_py = qd_python_init_output(ny, nx, nz, n_gen, &map);

    quadriga_lib::sos_map<double>(freq_a, phase_a, x_a, map, rotation_a, flags_l, y_a, z_a, use_kernel);

    return map_py;
}

/*!MD
# sos.remove_bias
Remove the sample mean of sum-of-sinusoids generators over a set of positions

- One realization of a correlated field has a non-zero mean over positions that lie within a few decorrelation
  distances of each other ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)). This function adds
  one offset per generator to its SOS phases, so that the mean of the Normal distributed values of [[sos.val]] over
  the given positions becomes 0.
- The offset follows in closed form. With $z_n$ the mean of $e^{j 2\pi \mathbf{f}_n \cdot \mathbf{x}}$ over the
  positions and $Z = \sum_n z_n e^{j\varphi_n}$, the mean is $\sqrt{2/N}\, \operatorname{Re}( e^{j\delta} Z )$. Of its
  two zeros, the offset $\delta$ between $-\pi/2$ and $\pi/2$ is applied.
- With two devices (`pos_b` given), the mean of the value of [[sos.val]] with the same `decorr_ratio` and flags
  becomes 0.
- The C++ in/out argument `sos_phase` is split into `sos_phase_in` and `sos_phase_out`. The input array is not
  modified, and C++ messages name it `sos_phase`.

## Usage:
```
sos_phase_out, offset, mean_before = quadriga_lib.sos.remove_bias( spatial_freq, sos_phase_in, pos, \
    *, sos_rotation, flags, pos_b, decorr_ratio )
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos.preset]] or [[sos.generate]]);
  `n_dim` = 1, 2 or 3; `(n_sin, n_dim)`
- **`sos_phase_in`** — SOS phases in [rad], one column per generator (from [[sos.init]]); `(n_sin, n_gen)`
- **`pos`** — Positions of the first device in [m]; at most `n_dim` columns; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)`; a 1-D array is one column, i.e. one x-coordinate per position
- **`sos_rotation`** — Random rotation of the spatial frequencies (from [[sos.init]]); applied as
  `spatial_freq @ sos_rotation.T`; `None` or empty means the spatial frequencies are used as given; requires 3 columns
  of `spatial_freq`; `(3, 3)`; default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"directed"`: with two devices, the directed value instead of the reciprocal value, as in [[sos.val]]
- **`pos_b`** — Positions of the second device in [m]; `None` or empty means one device; at most `n_dim` columns, and
  the number may differ from `pos`; `(n_pos, 1)`, `(n_pos, 2)` or `(n_pos, 3)`; a 1-D array is one column, i.e. one
  x-coordinate per position; default: `None`
- **`decorr_ratio`** — Decorrelation distance of the first device divided by that of the second ($b$ in the
  [section intro](python_api.html#sec-sum-of-sinusoids-random-fields)); must be finite and > 0; a value other than 1
  requires `pos_b` and gives the directed value; default: 1.0

## Outputs:
- **`sos_phase_out`** — SOS phases with the offsets added, in [rad]; `(n_sin, n_gen)`
- **`offset`** — Offsets added to the phases in [rad]; `(n_gen, 1)`
- **`mean_before`** — Mean of the values over the positions before the correction; `(n_gen, 1)`

## Notes:
- **Loss of variance**: the result is the field under the condition of a zero mean over the positions. At a position,
  the variance drops from 1 to $1 - r^2 / v$, where $v$ is the variance of the sample mean (the mean ACF over all
  pairs of positions) and $r$ is the mean ACF between that position and all positions. Averaged over the positions,
  the loss is at least $v$.
- **Rule of thumb**, measured for 200 positions in a square with the edge $L$ and the decorrelation distance $d_c$
  (`Comb256`): the variance drops by 74 % for $L = d_c$, 44 % for $L = 2 d_c$, 14 % for $L = 5 d_c$, 5 % for
  $L = 10 d_c$, 2.5 % for $L = 20 d_c$, and by less than 1 % from $L = 50 d_c$ on. The function is meant for positions
  that spread over many decorrelation distances.
- **Validity**: the zero mean holds for exactly these positions and spatial frequencies. Other positions or another
  decorrelation distance lose it. The mean of the Uniform values of [[sos.val]] is not exactly 0.5 afterwards.
- **Phases**: phases that get an offset are returned in $[-\pi, \pi)$. A generator with $\lvert Z \rvert$ below
  $10^{-14} N$ already has a zero mean and is left unchanged.
- **Singular normalization**: two devices with the reciprocal value at a position where the term $c$ of the reciprocal
  value ([section intro](python_api.html#sec-sum-of-sinusoids-random-fields)) is -1 throw.

## See also:
- [[sos.val]] (the values whose mean is removed)
- [[gbsm.init]] (bias removal of the large-scale parameters)
MD!*/

py::tuple sos_remove_bias(const py::array_t<double> &spatial_freq,
                          const py::array_t<double> &phase_in,
                          const py::array_t<double> &pos,
                          py::handle sos_rotation,
                          py::handle flags,
                          py::handle pos_b,
                          double decorr_ratio)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    // Read inputs; the phases are modified by the library and therefore copied
    const auto freq_a = qd_python_numpy2arma_Mat<double>(spatial_freq, true);
    arma::mat phase_out = qd_python_numpy2arma_Mat<double>(phase_in, false);
    const auto pos_a = qd_python_numpy2arma_Mat<double>(pos, true);
    const auto rotation_a = qd_python_numpy2arma_Mat<double>(sos_rotation, true);
    const auto pos_b_a = qd_python_numpy2arma_Mat<double>(pos_b, true);

    arma::mat offset, mean_before;
    quadriga_lib::sos_remove_bias<double>(freq_a, phase_out, pos_a, rotation_a, flags_l, pos_b_a,
                                          decorr_ratio, &offset, &mean_before);

    return py::make_tuple(qd_python_copy2numpy(&phase_out), qd_python_copy2numpy(&offset),
                          qd_python_copy2numpy(&mean_before));
}
