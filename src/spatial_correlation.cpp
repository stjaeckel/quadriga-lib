// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# spatial_correlation
MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models

- The spatial correlation matrix R_spat of the 3GPP test specifications (TS 36.101 and TS 38.101-4, Annex B) for
  uniform linear and cross-polarised panel arrays at the BS and the UT, as input `corr` of [[get_channels_tdl]]
  (TR 38.901 clause 7.7.5.2); the matrices of real arrays come from the output `corr` of [[get_channels_cdl]]
- Ports of each end in the order of the [[generate_antenna]] panels: the polarisation varies fastest, then the row
  (`M_P`), then the column (`N_P`). A port pair has the 0-based index `i_ut + n_ut · i_bs`, the order of a downlink
  `coeff` slice (`i_rx + n_rx · i_tx`). The TS number the antennas with the polarisation slowest and, in 2D arrays,
  the column fastest, so their printed matrices list the pairs in another order
- For the pairs of the BS port (p, m, n) and the UT port (q, k, l), and of (p', m', n') and (q', k', l'), with M, N, K
  and L rows and columns at the BS and the UT:

  $$R = \alpha_V^{((m-m')/(M-1))^2} \alpha_H^{((n-n')/(N-1))^2} \beta_V^{((k-k')/(K-1))^2} \beta_H^{((l-l')/(L-1))^2} g$$

  with a factor 1 for a dimension of size 1; g = 0 for q ≠ q', g = 1 for q = q' and p = p', otherwise g = −γ for the
  first and +γ for the second UT polarisation
- The matrix describes the downlink (the BS is the Tx). The flag `"uplink"` of [[get_channels_tdl]] reverses the finished
  channel, whose pairs then have the index `i_bs + n_bs · i_ut`; this gives the uplink matrices of TS 36.104 and
  TS 38.104 with the pairs reordered

## Declaration:
```
arma::cx_cube quadriga_lib::spatial_correlation(
    const uint_list &bs_ports,
    const uint_list &ut_ports,
    const double_list &alpha = {},
    const double_list &beta = {},
    double gamma = 0.0);
```

## Inputs:
- **`bs_ports`** — BS ports `{M_P, N_P, P}`: per column (vertical), per row (horizontal), and the number of
  polarisations, 1 or 2 (not the `pol` code of [[generate_antenna]]); missing or zero entries are 1; (N1, N2, P) in
  the TS; at most 4096 port pairs together with `ut_ports`
- **`ut_ports`** — UT ports `{M_P, N_P, P}`, as `bs_ports`
- **`alpha`** *(optional)* — BS correlation `{vertical, horizontal}` (α1 and α2 in the TS), in [0, 1]; one value
  for both; omitted = 0
- **`beta`** *(optional)* — UT correlation `{vertical, horizontal}`, in [0, 1]; one value for both; omitted = 0
- **`gamma`** *(optional)* — Cross-polar correlation γ between the two BS polarisations, in [−1, 1]; no effect with one
  BS polarisation

## Returns:
- Correlation matrix `[n_pair, n_pair, 1]`, `n_pair = n_bs · n_ut`, with imaginary part 0

## Example:
```
// TDLA30-10 with the cross-polarised high correlation, 8 BS and 2 UT ports
const arma::cx_cube R = quadriga_lib::spatial_correlation({4, 1, 2}, {1, 1, 2}, 0.9, 0.9, 0.3);
auto chan = quadriga_lib::get_channels_tdl("TDLA30", 8, 2, 3.5e9, 1, 1, {}, {1.0, 1e-3}, 10.0, 0.0, R);

// Uplink, medium correlation of TS 38.104, 4 BS and 2 UT ports; the inputs describe the downlink
const arma::cx_cube R_ul = quadriga_lib::spatial_correlation({4}, {2}, 0.9, 0.3);
auto ul = quadriga_lib::get_channels_tdl("TDL-A", 4, 2, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, R_ul, {}, {}, {},
                                         {}, {}, 32, {"uplink", "normalize"});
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

arma::cx_cube quadriga_lib::spatial_correlation(const uint_list &bs_ports, const uint_list &ut_ports, const double_list &alpha,
                                                const double_list &beta, double gamma)
{
    // Ports {M_P, N_P, P} of an end, missing or zero entries are 1; correlations {vertical, horizontal}, one value: both
    auto ports = [](const uint_list &x, const char *name)
    {
        const arma::uvec &v = x.vec();
        arma::uvec p = {1, 1, 1};
        for (arma::uword i = 0; i < v.n_elem && i < 3; ++i)
            p[i] = v[i] == 0 ? 1 : v[i];
        if (v.n_elem > 3 || p[2] > 2)
            throw std::invalid_argument("Input '" + std::string(name) + "' must hold at most 3 entries {M_P, N_P, P}, with P = 1 or 2.");
        return p;
    };
    auto corr = [](const double_list &x, const char *name)
    {
        const arma::vec &v = x.vec();
        if (v.n_elem > 2 || arma::any(v < 0.0 || v > 1.0) || v.has_nan())
            throw std::invalid_argument("Input '" + std::string(name) + "' must be empty or hold 1 or 2 values in [0, 1].");
        return v.n_elem == 0 ? arma::vec{0.0, 0.0} : arma::vec{v[0], v[v.n_elem - 1]};
    };
    const arma::uvec bs = ports(bs_ports, "bs_ports"), ut = ports(ut_ports, "ut_ports");
    if ((double)bs[0] * (double)bs[1] * (double)bs[2] * (double)ut[0] * (double)ut[1] * (double)ut[2] > 4096.0) // 256 MiB
        throw std::invalid_argument("Inputs 'bs_ports' and 'ut_ports' must give at most 4096 port pairs.");
    const arma::vec a = corr(alpha, "alpha"), b = corr(beta, "beta");
    if (!(gamma >= -1.0 && gamma <= 1.0))
        throw std::invalid_argument("Input 'gamma' must be finite and in [-1, 1].");

    // Correlation of the indices i and j of a dimension of size N: c^(((i - j) / (N - 1))^2), 1 for i = j (0^0 = 1)
    auto f = [](double c, arma::uword i, arma::uword j, arma::uword N)
    {
        if (i == j)
            return 1.0;
        const double d = ((double)i - (double)j) / (double)(N - 1);
        return std::pow(c, d * d);
    };

    // Port i of an end {M, N, P} in the order of generate_antenna: polarisation i % P, row (i / P) % M, column i / (P M).
    // R of the pairs (BS port x, UT port y) and (x', y'), pair index y + n_ut x, is the product of the four Toeplitz
    // factors and g: 0 for different UT polarisations, 1 for equal BS polarisations, else -gamma for the first UT
    // polarisation and +gamma for the second (TS 38.101-4 and TS 36.101, cross-polarised arrays)
    const arma::uword n_bs = bs[0] * bs[1] * bs[2], n_ut = ut[0] * ut[1] * ut[2], n = n_bs * n_ut;
    arma::cx_cube R(n, n, 1, arma::fill::zeros);
    for (arma::uword x2 = 0; x2 < n_bs; ++x2)
        for (arma::uword y2 = 0; y2 < n_ut; ++y2)
            for (arma::uword x = 0; x < n_bs; ++x)
                for (arma::uword y = 0; y < n_ut; ++y)
                {
                    const arma::uword p = x % bs[2], p2 = x2 % bs[2], q = y % ut[2], q2 = y2 % ut[2];
                    if (q != q2)
                        continue;
                    const double g = p == p2 ? 1.0 : (q == 0 ? -gamma : gamma);
                    R(y + n_ut * x, y2 + n_ut * x2, 0) =
                        g * f(a[0], (x / bs[2]) % bs[0], (x2 / bs[2]) % bs[0], bs[0]) * f(a[1], x / (bs[2] * bs[0]), x2 / (bs[2] * bs[0]), bs[1]) *
                        f(b[0], (y / ut[2]) % ut[0], (y2 / ut[2]) % ut[0], ut[0]) * f(b[1], y / (ut[2] * ut[0]), y2 / (ut[2] * ut[0]), ut[1]);
                }
    return R;
}
