// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# channel.spatial_correlation
MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models

- The spatial correlation matrix R_spat of the 3GPP test specifications (TS 36.101 and TS 38.101-4, Annex B) for
  uniform linear and cross-polarised panel arrays at the BS and the UT, as input `corr` of [[channel.tdl]]
  (TR 38.901 clause 7.7.5.2); the matrices of real arrays come from the output `corr` of [[channel.cdl]]
- Ports of each end in the order of the [[generate_antenna]] panels: the polarisation varies fastest, then the row
  (`M_P`), then the column (`N_P`). A port pair has the 0-based index `i_ut + n_ut · i_bs`, the order of a downlink
  `coeff` slice (`i_rx + n_rx · i_tx`, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`). The TS number
  the antennas with the polarisation slowest and, in 2D arrays, the column fastest, so their printed matrices list the
  pairs in another order
- For the pairs of the BS port (p, m, n) and the UT port (q, k, l), and of (p', m', n') and (q', k', l'), with M, N, K
  and L rows and columns at the BS and the UT:

  $$R = \alpha_V^{((m-m')/(M-1))^2} \alpha_H^{((n-n')/(N-1))^2} \beta_V^{((k-k')/(K-1))^2} \beta_H^{((l-l')/(L-1))^2} g$$

  with a factor 1 for a dimension of size 1; g = 0 for q ≠ q', g = 1 for q = q' and p = p', otherwise g = −γ for the
  first and +γ for the second UT polarisation
- The matrix describes the downlink (the BS is the Tx). The flag `"uplink"` of [[channel.tdl]] reverses the finished
  channel, whose pairs then have the index `i_bs + n_bs · i_ut`; this gives the uplink matrices of TS 36.104 and
  TS 38.104 with the pairs reordered

## Usage:
```
R = quadriga_lib.channel.spatial_correlation( bs_ports, ut_ports, *, alpha, beta, gamma )
```

## Inputs:
- **`bs_ports`** — BS ports `[M_P, N_P, P]`: per column (vertical), per row (horizontal), and the number of
  polarisations, 1 or 2 (not the `pol` code of [[generate_antenna]]); missing or zero entries are 1; (N1, N2, P) in
  the TS; at most 4096 port pairs together with `ut_ports`
- **`ut_ports`** — UT ports `[M_P, N_P, P]`, as `bs_ports`
- **`alpha`** — BS correlation `[vertical, horizontal]` (α1 and α2 in the TS), in [0, 1]; one value
  for both; default: None (0)
- **`beta`** — UT correlation `[vertical, horizontal]`, in [0, 1]; one value for both; default: None (0)
- **`gamma`** — Cross-polar correlation γ between the two BS polarisations, in [−1, 1]; no effect with one
  BS polarisation; default: 0

## Output:
- **`R`** — Correlation matrix `(n_pair, n_pair)`, `n_pair = n_bs · n_ut`, complex with imaginary part 0

## Example:
```
import quadriga_lib as qd

# TDLA30-10 with the cross-polarised high correlation, 8 BS and 2 UT ports
R = qd.channel.spatial_correlation( [4, 1, 2], [1, 1, 2], alpha=0.9, beta=0.9, gamma=0.3 )
chan = qd.channel.tdl( "TDLA30", 8, 2, time_grid=[1, 1e-3], max_doppler=10, corr=R )

# Uplink, medium correlation of TS 38.104, 4 BS and 2 UT ports; the inputs describe the downlink
R_ul = qd.channel.spatial_correlation( [4], [2], alpha=0.9, beta=0.3 )
ul = qd.channel.tdl( "TDL-A", 4, 2, corr=R_ul, flags=["uplink", "normalize"] )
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
- [[channel.tdl]] (the TDL channels with this correlation)
- [[channel.cdl]] (the correlation of a CDL model between real arrays)
- [[generate_antenna]] (the port order of the panel arrays)
MD!*/
py::array_t<std::complex<double>> spatial_correlation(const py::handle &bs_ports,
                                                      const py::handle &ut_ports,
                                                      const py::handle &alpha,
                                                      const py::handle &beta,
                                                      const double gamma)
{
    const arma::uvec bs = qd_python_numpy2arma_Col<arma::uword>(bs_ports, true, false, "bs_ports");
    const arma::uvec ut = qd_python_numpy2arma_Col<arma::uword>(ut_ports, true, false, "ut_ports");
    const arma::vec a = qd_python_numpy2arma_Col<double>(alpha, true), b = qd_python_numpy2arma_Col<double>(beta, true);
    const arma::cx_cube R = quadriga_lib::spatial_correlation(bs, ut, a, b, gamma);
    const arma::cx_mat R2(const_cast<std::complex<double> *>(R.memptr()), R.n_rows, R.n_cols, false, true);
    return qd_python_copy2numpy(&R2);
}
