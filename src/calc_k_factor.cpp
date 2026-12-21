// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"
#include "qd_helpers_shared.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# calc_k_factor
Calculate the Rician K-factor of each snapshot, the ratio of the LOS to the NLOS power

- $K = P_\mathrm{LOS} / P_\mathrm{NLOS}$ with the sums of the path powers; the LOS window holds the paths with a length
  `path_length` <= $d_\mathrm{TR}$ + `window_size`, $d_\mathrm{TR}$ the Tx-Rx distance
- By default, all paths in the window are LOS and all others NLOS; with `"strongest"` or `"first"`, only one path of
  the window is LOS, the others in it are NLOS. Use one of them for GBSM channels, whose first NLOS cluster can have
  the LOS delay ([[gbsm_channel]] puts the LOS ray first)
- Without NLOS power, $K$ is infinite, or 0 if the LOS power is zero too (also for a snapshot without paths)

## Declaration:
```
arma::Col<dtype> quadriga_lib::calc_k_factor(
    const std::vector<arma::Col<dtype>> &powers,
    const std::vector<arma::Col<dtype>> &path_length,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const flag_list &flags = {},
    double window_size = 0.01,
    arma::Col<dtype> *pg = nullptr);
```

## Inputs:
- **`powers`** — Path powers, linear; `[n_snap]` vectors `[n_path]`, at least one snapshot; `n_path` may differ
  between the snapshots
- **`path_length`** — Path lengths in m; `[n_snap]` vectors `[n_path]`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `[3, n_snap]`, or `[3, 1]` or `[1, 3]` for all snapshots
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)), at most one; default: none
  - `"strongest"`: only the strongest path in the LOS window is LOS
  - `"first"`: only the first path (lowest index) in the LOS window is LOS
- **`window_size`** *(optional)* — LOS window in m, >= 0

## Output:
- **`pg`** *(optional)* — Sum of all path powers, linear; `[n_snap]`

## Returns:
- K-factor, linear; `[n_snap]`

## See also:
- [[calc_xpr]] (XPR with the same LOS window)
- [[calc_delay_spread]] (delay spread of the same paths)
MD!*/

template <typename dtype>
arma::Col<dtype> quadriga_lib::calc_k_factor(const std::vector<arma::Col<dtype>> &powers,
                                             const std::vector<arma::Col<dtype>> &path_length,
                                             const double_mat &tx_pos_in,
                                             const double_mat &rx_pos_in,
                                             const flag_list &flags,
                                             double window_size_in,
                                             arma::Col<dtype> *pg)
{
    flags.check({"strongest", "first"});
    const bool strongest = flags.has("strongest"), first = flags.has("first");
    if (strongest && first)
        throw std::invalid_argument("Flags 'strongest' and 'first' cannot be combined.");

    const arma::Mat<dtype> tx_pos = tx_pos_in.view<dtype>(true);
    const arma::Mat<dtype> rx_pos = rx_pos_in.view<dtype>(true);
    const dtype window_size = dtype(window_size_in);

    // --- Input validation ---
    arma::uword n_snap = (arma::uword)powers.size();
    if (n_snap == 0)
        throw std::invalid_argument("Input 'powers' must not be empty.");

    if (path_length.size() != n_snap)
        throw std::invalid_argument("Inputs 'powers' and 'path_length' must have the same length.");

    if (tx_pos.n_rows != 3 || (tx_pos.n_cols != 1 && tx_pos.n_cols != n_snap))
        throw std::invalid_argument("Input 'tx_pos' must have 3 rows and either 1 or 'n_snap' columns.");

    if (rx_pos.n_rows != 3 || (rx_pos.n_cols != 1 && rx_pos.n_cols != n_snap))
        throw std::invalid_argument("Input 'rx_pos' must have 3 rows and either 1 or 'n_snap' columns.");

    if (!(window_size >= (dtype)0) || !std::isfinite(window_size))
        throw std::invalid_argument("Input 'window_size' must be finite and >= 0.");

    for (arma::uword i = 0; i < n_snap; ++i)
    {
        if (powers[i].n_elem != path_length[i].n_elem)
            throw std::invalid_argument("Entry " + std::to_string(i) + ": Inputs 'powers' and 'path_length' must have the same number of elements.");
    }

    qd_check_alias(pg, "pg", &tx_pos, &rx_pos);
    for (arma::uword i = 0; i < n_snap; ++i)
        qd_check_alias(pg, "pg", &powers[i], &path_length[i]);

    const bool tx_fixed = (tx_pos.n_cols == 1);
    const bool rx_fixed = (rx_pos.n_cols == 1);

    arma::Col<dtype> kf(n_snap, arma::fill::none);
    if (pg != nullptr)
        pg->set_size(n_snap);

    const dtype *tx_ptr = tx_pos.memptr();
    const dtype *rx_ptr = rx_pos.memptr();

    for (arma::uword i = 0; i < n_snap; ++i)
    {
        const dtype *tx_col = tx_fixed ? tx_ptr : tx_ptr + i * 3;
        const dtype *rx_col = rx_fixed ? rx_ptr : rx_ptr + i * 3;
        const dtype dTR = qd_calc_length(rx_col[0], rx_col[1], rx_col[2], tx_col[0], tx_col[1], tx_col[2]);
        const dtype threshold = dTR + window_size;

        const arma::uword n_path = powers[i].n_elem;
        const dtype *pw_ptr = powers[i].memptr();
        const dtype *pl_ptr = path_length[i].memptr();

        // Index of the one LOS path with "strongest" or "first", n_path if the window is empty
        arma::uword i_los = n_path;
        if (strongest || first)
            for (arma::uword p = 0; p < n_path; ++p)
                if (pl_ptr[p] <= threshold && (i_los == n_path || (strongest && pw_ptr[p] > pw_ptr[i_los])))
                {
                    i_los = p;
                    if (first)
                        break;
                }

        dtype los_power = (dtype)0, nlos_power = (dtype)0;
        for (arma::uword p = 0; p < n_path; ++p)
        {
            const bool los = (strongest || first) ? p == i_los : pl_ptr[p] <= threshold;
            if (los)
                los_power += pw_ptr[p];
            else
                nlos_power += pw_ptr[p];
        }

        if (nlos_power == (dtype)0)
            kf(i) = (los_power > (dtype)0) ? (dtype)HUGE_VAL : (dtype)0;
        else
            kf(i) = los_power / nlos_power;

        if (pg != nullptr)
            (*pg)(i) = los_power + nlos_power;
    }
    return kf;
}

template arma::Col<float> quadriga_lib::calc_k_factor(const std::vector<arma::Col<float>> &, const std::vector<arma::Col<float>> &,
                                                      const double_mat &, const double_mat &, const flag_list &, double,
                                                      arma::Col<float> *);

template arma::Col<double> quadriga_lib::calc_k_factor(const std::vector<arma::Col<double>> &, const std::vector<arma::Col<double>> &,
                                                       const double_mat &, const double_mat &, const flag_list &, double,
                                                       arma::Col<double> *);
