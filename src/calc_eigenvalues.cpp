// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"
#include "qd_helpers_shared.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# calc_eigenvalues
Calculate the eigenvalues of the channel covariance for groups of subcarriers

- The eigenvalues show how the power of a MIMO channel is spread over its spatial layers. 3GPP TR 38.901 calls them
  "PRB singular values", but they are powers, not amplitudes
- Each group holds $N_\mathrm{g}$ consecutive subcarriers with the channel matrices $H_k$. Its covariance is a mean over
  the subcarriers; the mean of $H_k$ is not subtracted:

  | `flags` | Covariance | `n_eig` |
  | ------- | ---------- | ------- |
  | none (Rx side) | $\frac{1}{N_\mathrm{g}} \sum_k H_k H_k^H$ | `n_rx` |
  | `"tx"` (Tx side) | $\frac{1}{N_\mathrm{g}} \sum_k H_k^H H_k$ | `n_tx` |

- All `n_eig` eigenvalues are returned, zeros included: linear powers in descending order, not normalized

## Declaration:
```
arma::Cube<dtype> quadriga_lib::calc_eigenvalues(
        const std::vector<arma::Cube<std::complex<dtype>>> &hmat,
        arma::uword group_size = 12,
        const flag_list &flags = {});
```

## Inputs:
- **`hmat`** — Frequency response, as [[freq_response]] and [[freq_response_mf]] return it; `n_snap` cubes
  `[n_rx, n_tx, n_carrier]` of the same size, not empty
- **`group_size`** *(optional)* — Subcarriers per group, a divisor of `n_carrier`: 12 = one PRB, 1 = per subcarrier,
  0 = all in one group
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"tx"`: eigenvalues of the Tx side; without it, of the Rx side

## Returns:
- Eigenvalues; `[n_eig, n_group, n_snap]` with `n_group = n_carrier / group_size`, or 1 for `group_size = 0`

## Notes:
- **Side:** for one subcarrier, both sides have the same non-zero eigenvalues; for the mean over several, they
  generally differ. Transposing the channel swaps the sides: for the uplink of [[get_channels_tr38901]]
  (flag `"uplink"`), the other side (the flag `"tx"` toggled) gives the downlink values
- **Rank:** a group has up to min(`n_eig`, $N_\mathrm{g}$ · ports of the other side) non-zero eigenvalues, which can be
  more than min(`n_rx`, `n_tx`)
- **TR 38.901 calibration** (v19.5.0, Tables 7.8-2, 7.8-4 and 7.8-6A to C): use channels with `"nolinkgain"` and
  12 contiguous subcarriers per PRB, and plot 10 log10 of the values or of their ratios to the largest one; the TR does
  not name the side. Tables 7.8-6A to C use min(BS ports, UT ports) values: all of the side with fewer ports, or the same
  number of largest values of the other side (generally different values)
- Covariances and eigenvalues are computed in double precision
- NaN and Inf entries are not checked: all values of a group with such an entry are NaN, other groups are unaffected

## See also:
- [[freq_response]], [[freq_response_mf]] (frequency response)
- [[calc_capacity]] (MIMO capacity from the frequency response)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios)
MD!*/

template <typename dtype>
arma::Cube<dtype> quadriga_lib::calc_eigenvalues(const std::vector<arma::Cube<std::complex<dtype>>> &hmat,
                                                 arma::uword group_size,
                                                 const flag_list &flags)
{
    flags.check({"tx"});
    const bool tx_side = flags.has("tx");
    if (hmat.empty() || hmat[0].is_empty())
        throw std::invalid_argument("Input 'hmat' cannot be empty.");

    const arma::uword n_rx = hmat[0].n_rows, n_tx = hmat[0].n_cols, n_carrier = hmat[0].n_slices;
    const arma::uword n_snap = (arma::uword)hmat.size();
    for (arma::uword i_snap = 1; i_snap < n_snap; ++i_snap)
        if (arma::size(hmat[i_snap]) != arma::size(hmat[0]))
            throw std::invalid_argument("Snapshot " + std::to_string(i_snap) +
                                        ": Input 'hmat' must have the same size as the first snapshot.");

    const arma::uword n_sc = (group_size == 0) ? n_carrier : group_size; // Subcarriers per group
    if (n_carrier % n_sc != 0)
        throw std::invalid_argument("Input 'group_size' must divide the number of subcarriers in 'hmat'.");

    // The n_sc matrices of a group (Tx side: their transposes) form one matrix G [n_eig, n_col], and G * G^H / n_sc is
    // their mean covariance. G^H * G / n_sc has the same non-zero eigenvalues, so the smaller of the two, A [n, n], is
    // used. X [len, n] holds the rows (n_eig <= n_col) or the columns of G as its columns.
    const arma::uword n_eig = tx_side ? n_tx : n_rx, n_other = tx_side ? n_rx : n_tx, n_col = n_other * n_sc;
    const arma::uword n = std::min(n_eig, n_col), len = std::max(n_eig, n_col);
    const arma::uword step_eig = (n_eig <= n_col) ? len : 1, step_col = (n_eig <= n_col) ? 1 : len;

    arma::cx_mat X(len, n, arma::fill::none), A(n, n, arma::fill::none);
    arma::Cube<dtype> output(n_eig, n_carrier / n_sc, n_snap, arma::fill::zeros);

    for (arma::uword i_snap = 0; i_snap < n_snap; ++i_snap)
        for (arma::uword i_group = 0; i_group < output.n_cols; ++i_group)
        {
            const std::complex<dtype> *h = hmat[i_snap].slice_memptr(i_group * n_sc);
            std::complex<double> *x = X.memptr();
            for (arma::uword k = 0; k < n_sc; ++k)
                for (arma::uword t = 0; t < n_tx; ++t)
                    for (arma::uword r = 0; r < n_rx; ++r, ++h)
                    {
                        const arma::uword i_eig = tx_side ? t : r, i_col = k * n_other + (tx_side ? r : t);
                        x[i_eig * step_eig + i_col * step_col] = {(double)h->real(), (double)h->imag()};
                    }

            // A = X^H * X / n_sc (or its conjugate, which has the same eigenvalues)
            double trace = 0.0;
            for (arma::uword q = 0; q < n; ++q)
            {
                for (arma::uword p = 0; p <= q; ++p)
                {
                    const std::complex<double> *x_p = X.colptr(p), *x_q = X.colptr(q);
                    std::complex<double> sum = 0.0;
                    for (arma::uword i = 0; i < len; ++i)
                        sum += qd_cmul(std::conj(x_p[i]), x_q[i]);
                    A.at(p, q) = sum / (double)n_sc;
                    A.at(q, p) = std::conj(A.at(p, q));
                }
                trace += A.at(q, q).real();
            }

            // The trace sums the powers of all entries: it is not finite if one of them is NaN or Inf
            dtype *ev = output.slice_colptr(i_snap, i_group);
            if (!std::isfinite(trace))
            {
                std::fill_n(ev, n_eig, std::numeric_limits<dtype>::quiet_NaN());
                continue;
            }

            qd_jacobi_eigenvalues(A, trace);
            for (arma::uword i = 0; i < n; ++i)
                ev[i] = dtype(std::max(A.at(i, i).real(), 0.0)); // Rounding can make zeros negative
            std::sort(ev, ev + n, std::greater<dtype>());
        }
    return output;
}

template arma::Cube<float> quadriga_lib::calc_eigenvalues(const std::vector<arma::Cube<std::complex<float>>> &hmat,
                                                          arma::uword group_size,
                                                          const flag_list &flags);

template arma::Cube<double> quadriga_lib::calc_eigenvalues(const std::vector<arma::Cube<std::complex<double>>> &hmat,
                                                           arma::uword group_size,
                                                           const flag_list &flags);
