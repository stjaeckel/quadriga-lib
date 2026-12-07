// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# SPATIAL_CORRELATION
MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models

- The spatial correlation matrix R_spat of the 3GPP test specifications (TS 36.101 and TS 38.101-4, Annex B) for
  uniform linear and cross-polarised panel arrays at the BS and the UT, as input `corr` of [[get_channels_tdl]]
  (TR 38.901 clause 7.7.5.2); the matrices of real arrays come from the output `corr` of [[get_channels_cdl]]
- Ports of each end in the order of the [[generate_antenna]] panels: the polarisation varies fastest, then the row
  (`M_P`), then the column (`N_P`). A port pair has the 1-based index `i_ut + n_ut · (i_bs - 1)`, the order of a
  downlink `coeff` slice (`i_rx + n_rx · (i_tx - 1)`). The TS number the antennas with the polarisation slowest and,
  in 2D arrays, the column fastest, so their printed matrices list the pairs in another order
- For the pairs of the BS port (p, m, n) and the UT port (q, k, l), and of (p', m', n') and (q', k', l'), with M, N, K
  and L rows and columns at the BS and the UT:

  $$R = \alpha_V^{((m-m')/(M-1))^2} \alpha_H^{((n-n')/(N-1))^2} \beta_V^{((k-k')/(K-1))^2} \beta_H^{((l-l')/(L-1))^2} g$$

  with a factor 1 for a dimension of size 1; g = 0 for q ≠ q', g = 1 for q = q' and p = p', otherwise g = −γ for the
  first and +γ for the second UT polarisation
- The matrix describes the downlink (the BS is the Tx). The flag `'uplink'` of [[get_channels_tdl]] reverses the finished
  channel, whose pairs then have the index `i_bs + n_bs · (i_ut - 1)`; this gives the uplink matrices of TS 36.104
  and TS 38.104 with the pairs reordered

## Usage:
```
R = quadriga_lib.spatial_correlation( bs_ports, ut_ports, alpha, beta, gamma );
```

## Inputs:
- **`bs_ports`** — BS ports `[M_P, N_P, P]`: per column (vertical), per row (horizontal), and the number of
  polarisations, 1 or 2 (not the `pol` code of [[generate_antenna]]); missing or zero entries are 1; (N1, N2, P) in
  the TS; at most 4096 port pairs together with `ut_ports`
- **`ut_ports`** — UT ports `[M_P, N_P, P]`, as `bs_ports`
- **`alpha`** — BS correlation `[vertical, horizontal]` (α1 and α2 in the TS), in [0, 1]; one value
  for both; default: `[]` (0)
- **`beta`** — UT correlation `[vertical, horizontal]`, in [0, 1]; one value for both; default: `[]` (0)
- **`gamma`** — Cross-polar correlation γ between the two BS polarisations, in [−1, 1]; no effect with one
  BS polarisation; default: 0

## Output:
- **`R`** — Correlation matrix `[n_pair, n_pair]`, `n_pair = n_bs · n_ut`, complex with imaginary part 0 (Octave: real)

## Example:
```
% TDLA30-10 with the cross-polarised high correlation, 8 BS and 2 UT ports
R = quadriga_lib.spatial_correlation( [4, 1, 2], [1, 1, 2], 0.9, 0.9, 0.3 );
chan = quadriga_lib.get_channels_tdl( 'TDLA30', 8, 2, 3.5e9, 1, 1, [], [1, 1e-3], 10, 0, R );

% Uplink, medium correlation of TS 38.104, 4 BS and 2 UT ports; the inputs describe the downlink
R_ul = quadriga_lib.spatial_correlation( 4, 2, 0.9, 0.3 );
ul = quadriga_lib.get_channels_tdl( 'TDL-A', 4, 2, 3.5e9, 1, 1, [], [], 0, 0, R_ul, [], [], [], [], ...
    [], 32, {'uplink', 'normalize'} );
```

## Notes:
- **Levels of the TS** (α at the BS, β at the UT):

  | Level | α | β | γ | Arrays, direction | Source |
  | --- | --- | --- | --- | --- | --- |
  | Low | 0 | 0 | | linear, both | TS 36.101, 36.104, 38.101-4, 38.104 |
  | Medium | 0.3 | 0.9 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium | 0.9 | 0.3 | | linear, uplink | TS 36.104, 38.104 |
  | Medium A | 0.3 | 0.3874 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium B | 0.3 | 0.005154 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium C | 0 | 0.07179 | | linear, downlink | TS 38.101-4 |
  | High | 0.9 | 0.9 | | linear, both | TS 36.101, 36.104, 38.101-4, 38.104 |
  | Medium (TS 36.101: Medium A) | 0.3 | 0.6 | 0.2 | cross-polarised, downlink | TS 36.101, 38.101-4 |
  | High | 0.9 | 0.9 | 0.3 | cross-polarised, downlink | TS 36.101, 38.101-4 |
  | Low | 0 | 0 | 0 | cross-polarised, uplink (the only level) | TS 36.104, 38.104 |
- **Rounding**: the TS print the matrices with 4 digits and regularise some of them as (R + a I) / (1 + a), so that
  they stay positive semidefinite; the values returned here are not rounded and need no regularisation

## See also:
- [[get_channels_tdl]] (the TDL channels with this correlation)
- [[get_channels_cdl]] (the correlation of a CDL model between real arrays)
- [[generate_antenna]] (the port order of the panel arrays)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 2 || nrhs > 5)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::uvec bs_ports = qd_mex_get_Col<arma::uword>(prhs[0], false, "bs_ports");
    const arma::uvec ut_ports = qd_mex_get_Col<arma::uword>(prhs[1], false, "ut_ports");
    const arma::vec alpha = (nrhs < 3) ? arma::vec() : qd_mex_get_Col<double>(prhs[2], false, "alpha");
    const arma::vec beta = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "beta");
    const double gamma = (nrhs < 5) ? 0.0 : qd_mex_get_scalar<double>(prhs[4], "gamma", 0.0);

    arma::cx_cube R;
    CALL_QD(R = quadriga_lib::spatial_correlation(bs_ports, ut_ports, alpha, beta, gamma));
    const arma::cx_mat R2(R.memptr(), R.n_rows, R.n_cols, false, true);
    plhs[0] = qd_mex_copy2matlab(&R2);
}
