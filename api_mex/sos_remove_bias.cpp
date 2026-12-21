// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# SOS_REMOVE_BIAS
Remove the sample mean of sum-of-sinusoids generators over a set of positions

- One realization of a correlated field has a non-zero mean over positions that lie within a few decorrelation
  distances of each other ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)). This function adds one
  offset per generator to its SOS phases, so that the mean of the Normal distributed values of [[sos_val]] over the
  given positions becomes 0.
- The offset follows in closed form. With $z_n$ the mean of $e^{j 2\pi \mathbf{f}_n \cdot \mathbf{x}}$ over the
  positions and $Z = \sum_n z_n e^{j\varphi_n}$, the mean is $\sqrt{2/N}\, \operatorname{Re}( e^{j\delta} Z )$. Of its
  two zeros, the offset $\delta$ between $-\pi/2$ and $\pi/2$ is applied.
- With two devices (`pos_b` given), the mean of the value of [[sos_val]] with the same `decorr_ratio` and flags
  becomes 0.
- The C++ in/out argument `sos_phase` is split into `sos_phase_in` and `sos_phase_out`; C++ messages name it
  `sos_phase`.

## Usage:
```
[ sos_phase_out, offset, mean_before ] = quadriga_lib.sos_remove_bias( spatial_freq, sos_phase_in, pos, ...
    sos_rotation, flags, pos_b, decorr_ratio );
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in 1/m, one row per sinusoid (from [[sos_preset]] or [[sos_generate]]);
  `n_dim` = 1, 2 or 3; `[n_sin, n_dim]`
- **`sos_phase_in`** — SOS phases in rad, one column per generator (from [[sos_init]]); `[n_sin, n_gen]`
- **`pos`** — Positions of the first device in m, one row per position; at most `n_dim` columns; `[n_pos, 1]`,
  `[n_pos, 2]` or `[n_pos, 3]`
- **`sos_rotation`** *(optional)* — Random rotation of the spatial frequencies (from [[sos_init]]); applied as
  `spatial_freq * sos_rotation.'`; omitted or empty means the spatial frequencies are used as given; requires 3
  columns of `spatial_freq`; `[3, 3]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'directed'`: with two devices, the directed value instead of the reciprocal value, as in [[sos_val]]
- **`pos_b`** *(optional)* — Positions of the second device in m, one row per position; omitted or empty means one
  device; at most `n_dim` columns, and the number may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`decorr_ratio`** — Decorrelation distance of the first device divided by that of the second ($b$ in the
  [section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)); must be > 0; a value other than 1 requires `pos_b`
  and gives the directed value; default: 1

## Outputs:
- **`sos_phase_out`** — SOS phases with the offsets added, in rad; `[n_sin, n_gen]`
- **`offset`** — Offsets added to the phases in rad; `[n_gen, 1]`
- **`mean_before`** — Mean of the values over the positions before the correction; `[n_gen, 1]`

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
  decorrelation distance lose it. The mean of the Uniform values of [[sos_val]] is not exactly 0.5 afterwards.
- **Phases**: phases that get an offset are returned in $[-\pi, \pi)$. A generator with $\lvert Z \rvert$ below
  $10^{-14} N$ already has a zero mean and is left unchanged.
- **Singular normalization**: two devices with the reciprocal value at a position where the term $c$ of the reciprocal
  value ([section intro](mex_api.html#sec-sum-of-sinusoids-random-fields)) is -1 throw.

## See also:
- [[sos_val]] (the values whose mean is removed)
- [[gbsm_init]] (bias removal of the large-scale parameters)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 3 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // Read inputs; the phases are modified by the library and therefore copied
    const arma::mat spatial_freq = qd_mex_get_Mat<double>(prhs[0], false, "spatial_freq");
    arma::mat phase = qd_mex_get_Mat<double>(prhs[1], true, "sos_phase_in");
    const arma::mat pos = qd_mex_get_Mat<double>(prhs[2], false, "pos");
    const arma::mat sos_rotation = (nrhs < 4) ? arma::mat() : qd_mex_get_Mat<double>(prhs[3], false, "sos_rotation");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 5) ? nullptr : prhs[4], {}, "flags");
    const arma::mat pos_b = (nrhs < 6) ? arma::mat() : qd_mex_get_Mat<double>(prhs[5], false, "pos_b");
    const double decorr_ratio = (nrhs < 7) ? 1.0 : qd_mex_get_scalar<double>(prhs[6], "decorr_ratio", 1.0);

    arma::mat offset, mean_before;
    arma::mat *p_offset = (nlhs > 1) ? &offset : nullptr;
    arma::mat *p_mean_before = (nlhs > 2) ? &mean_before : nullptr;

    CALL_QD(quadriga_lib::sos_remove_bias<double>(spatial_freq, phase, pos, sos_rotation, flags, pos_b, decorr_ratio, p_offset, p_mean_before));

    plhs[0] = qd_mex_copy2matlab(&phase);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&offset);
    if (nlhs > 2)
        plhs[2] = qd_mex_copy2matlab(&mean_before);
}
