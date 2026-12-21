// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_tools.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# CALC_XPR
Calculate the cross-polarization ratio (XPR) of each snapshot in the linear and the circular polarization basis

- Total-power ratio: the co- and cross-polar powers of the paths of a snapshot, weighted by the path powers $p_l$, are
  summed, and the XPR is their ratio; the paths in the LOS window are left out unless the flag `'los'` is set; with
  `'strongest'` or `'first'`, only the strongest or the first (lowest index) path of the window is left out, as LOS
  path of [[calc_k_factor]]
- Entries of the polarization transfer matrix $M$ of a path, first index receive, second transmit polarization: rows 1-2
  of `polmat` = $M_\mathrm{vv}$, 3-4 = $M_\mathrm{hv}$ (H rx, V tx), 5-6 = $M_\mathrm{vh}$ (V rx, H tx), 7-8 =
  $M_\mathrm{hh}$, each as real and imaginary part
- Circular basis: $M_{rt} = \mathbf{r}^T M \, \mathbf{t}$ (plain transpose), as [[get_channels_spherical]]
  couples antenna patterns, with the same vectors at both ends, each in the $(e_\theta, e_\phi)$ frame of its antenna:
  $\mathbf{L} = (1, +j) / \sqrt{2}$ (LHCP) and $\mathbf{R} = (1, -j) / \sqrt{2}$ (RHCP) in (V, H), which gives

  $$M_\mathrm{LL}, M_\mathrm{RR} = \frac{1}{2} \left( M_\mathrm{vv} - M_\mathrm{hh} \pm j (M_\mathrm{vh} + M_\mathrm{hv}) \right)$$

  $$M_\mathrm{LR}, M_\mathrm{RL} = \frac{1}{2} \left( M_\mathrm{vv} + M_\mathrm{hh} \pm j (M_\mathrm{hv} - M_\mathrm{vh}) \right)$$

  (upper sign for the first entry)

- The names L and R follow the IEEE definition (rotation seen along the propagation direction) for the time
  convention $e^{+j 2\pi f t}$, which the coefficients $e^{-j 2\pi f \tau}$ of the library imply, with
  $e_\theta \times e_\phi$ the outward direction of the pattern
- Co-polar means the same circular vector at both ends: the LOS matrix $\mathrm{diag}(1, -1)$ of
  [[get_channels_spherical]] is co-polar (handedness kept), $\mathrm{diag}(1, 1)$ (one mirrored component, as
  by a single reflection) is cross-polar

## Usage:
```
[ xpr, pg ] = quadriga_lib.calc_xpr( powers, polmat, path_length, tx_pos, rx_pos, flags, ...
    window_size );
```

## Inputs:
- **`powers`** — Path powers $p_l$, linear; `[n_path, n_snap]`
- **`polmat`** — Polarization transfer matrices, magnitudes below about 1e18; `[8, n_path, n_snap]`
- **`path_length`** — Path lengths in m; `[n_path, n_snap]`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `[3, n_snap]`, or 3 elements for all snapshots
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'los'`: include the LOS paths in the XPR
  - `'strongest'`: only the strongest path in the LOS window is LOS; not with `'first'`
  - `'first'`: only the first path (lowest index) in the LOS window is LOS
- **`window_size`** — LOS window in m, >= 0: paths with `path_length` <= $d_\mathrm{TR}$ +
  `window_size` are LOS, $d_\mathrm{TR}$ the Tx-Rx distance; default: 0.01

## Outputs:
- **`xpr`** — XPR, linear; `[n_snap, 6]`; columns:

  | Column | XPR |
  | ------ | --- |
  | 1 | Linear: $(P_\mathrm{vv} + P_\mathrm{hh}) / (P_\mathrm{vh} + P_\mathrm{hv})$ with $P_{rt} = \sum_l p_l \lvert M_{rt} \rvert^2$ |
  | 2 | V (receive V): $P_\mathrm{vv} / P_\mathrm{vh}$ |
  | 3 | H (receive H): $P_\mathrm{hh} / P_\mathrm{hv}$ |
  | 4 | Circular: $(P_\mathrm{LL} + P_\mathrm{RR}) / (P_\mathrm{LR} + P_\mathrm{RL})$ |
  | 5 | LHCP (receive L): $P_\mathrm{LL} / P_\mathrm{LR}$ |
  | 6 | RHCP (receive R): $P_\mathrm{RR} / P_\mathrm{RL}$ |

- **`pg`** — Path gain of all paths, LOS included,
  $\frac{1}{2} \sum_l p_l \sum_{r,t \in \{v,h\}} \lvert M_{rt} \rvert^2$; `[n_snap, 1]`

## Notes:
- A ratio with zero cross-polar power is infinite, or 0 if the co-polar power is zero too (also for a snapshot without
  paths, which has `pg` = 0)
- A scaling of `polmat` does not change the XPR, but `pg`

## See also:
- [[calc_k_factor]] (LOS and NLOS power with the same LOS window)
- [[get_channels_spherical]] (polarization transfer matrices of the paths)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 5 || nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::vector<arma::vec> powers = qd_mex_matlab2vector_Col<double>(prhs[0], 1, "powers");
    const std::vector<arma::mat> polmat = qd_mex_matlab2vector_Mat<double>(prhs[1], 2, "polmat");
    const std::vector<arma::vec> path_length = qd_mex_matlab2vector_Col<double>(prhs[2], 1, "path_length");
    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[3], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[4], false, "rx_pos");

    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 6) ? nullptr : prhs[5], {}, "flags");
    const double window_size = (nrhs < 7) ? 0.01 : qd_mex_get_scalar<double>(prhs[6], "window_size", 0.01);

    arma::mat xpr;
    arma::vec pg;
    arma::vec *p_pg = (nlhs > 1) ? &pg : nullptr;

    CALL_QD(xpr = quadriga_lib::calc_xpr<double>(powers, polmat, path_length, tx_pos, rx_pos, flags, window_size, p_pg));

    plhs[0] = qd_mex_copy2matlab(&xpr);

    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&pg);
}
