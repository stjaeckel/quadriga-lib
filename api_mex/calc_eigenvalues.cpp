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
# CALC_EIGENVALUES
Calculate the eigenvalues of the channel covariance for groups of subcarriers

- The eigenvalues show how the power of a MIMO channel is spread over its spatial layers. 3GPP TR 38.901 calls them
  "PRB singular values", but they are powers, not amplitudes
- Each group holds $N_\mathrm{g}$ consecutive subcarriers with the channel matrices $H_k$. Its covariance is a mean over
  the subcarriers; the mean of $H_k$ is not subtracted:

  | `flags` | Covariance | `n_eig` |
  | ------- | ---------- | ------- |
  | none (Rx side) | $\frac{1}{N_\mathrm{g}} \sum_k H_k H_k^H$ | `n_rx` |
  | `'tx'` (Tx side) | $\frac{1}{N_\mathrm{g}} \sum_k H_k^H H_k$ | `n_tx` |

- All `n_eig` eigenvalues are returned, zeros included: linear powers in descending order, not normalized

## Usage:
```
ev = quadriga_lib.calc_eigenvalues( hmat, group_size, flags );
```

## Inputs:
- **`hmat`** — Complex frequency response, as [[freq_response]] and [[freq_response_mf]] return it;
  `[n_rx, n_tx, n_carrier]` or `[n_rx, n_tx, n_carrier, n_snap]`, not empty; missing trailing dimensions are 1; real
  input is accepted
- **`group_size`** — Subcarriers per group, a divisor of `n_carrier`: 12 = one PRB, 1 = per subcarrier, 0 = all in one
  group; default: 12
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'tx'`: eigenvalues of the Tx side; without it, of the Rx side

## Output:
- **`ev`** — Eigenvalues; `[n_eig, n_group, n_snap]` with `n_group = n_carrier / group_size`, or 1 for
  `group_size = 0`; MATLAB drops trailing dimensions of 1

## Notes:
- **Side:** for one subcarrier, both sides have the same non-zero eigenvalues; for the mean over several, they
  generally differ. Transposing the channel swaps the sides: for the uplink of [[get_channels_tr38901]]
  (flag `'uplink'`), the other side (the flag `'tx'` toggled) gives the downlink values
- **Rank:** a group has up to min(`n_eig`, $N_\mathrm{g}$ · ports of the other side) non-zero eigenvalues, which can be
  more than min(`n_rx`, `n_tx`)
- **TR 38.901 calibration** (v19.5.0, Tables 7.8-2, 7.8-4 and 7.8-6A to C): use channels with `'nolinkgain'` and
  12 contiguous subcarriers per PRB, and plot 10 log10 of the values or of their ratios to the largest one; the TR does
  not name the side. Tables 7.8-6A to C use min(BS ports, UT ports) values: all of the side with fewer ports, or the same
  number of largest values of the other side (generally different values)
- NaN and Inf entries are not checked: all values of a group with such an entry are NaN, other groups are unaffected

## See also:
- [[freq_response]], [[freq_response_mf]] (frequency response)
- [[calc_capacity]] (MIMO capacity from the frequency response)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    std::vector<arma::cx_cube> hmat;
    qd_mex_get_complex_CubeVec<double>(prhs[0], "hmat", hmat);
    const arma::uword group_size = (nrhs < 2) ? 12 : qd_mex_get_scalar<arma::uword>(prhs[1], "group_size", 12);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");

    arma::cube ev;
    CALL_QD(ev = quadriga_lib::calc_eigenvalues<double>(hmat, group_size, flags));
    plhs[0] = qd_mex_copy2matlab(&ev);
}
