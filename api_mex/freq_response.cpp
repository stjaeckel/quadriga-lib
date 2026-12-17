// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex.hpp"
#include "qd_helpers_shared.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!MD
# FREQ_RESPONSE
Frequency response of a MIMO channel at the given subcarriers

- The frequency response of one snapshot at the subcarriers $k$: $H_k = \sum_l a_l \, e^{-j 2\pi f_k \tau_l}$ with the
  offset $f_k$ = `bandwidth` · `pilot_grid(k)` from the carrier
- One snapshot is a 3D array; several snapshots are 4D arrays with the snapshots on the 4th dimension, as in a
  channel ([[channel]]; zero-padded paths do not change the result), or cell arrays with one array per snapshot
  (`coeff` and `delay` of the same length), where the number of paths may differ; snapshots are computed in parallel
- For a multi-frequency channel and absolute carrier frequencies, use [[freq_response_mf]]
- Precision: the phase is reduced to one period in double precision; sin / cos, coefficients and sums are single
  precision

## Usage:
```
hmat = quadriga_lib.freq_response( coeff, delay, pilot_grid, bandwidth, i_snap, use_kernel );
```

## Inputs:
- **`coeff`** — Complex coefficients; `[n_rx, n_tx, n_path, n_snap]`, or a cell array of length `n_snap` with one
  `[n_rx, n_tx, n_path]` array per snapshot
- **`delay`** — Delays in s; `[n_rx, n_tx, n_path, n_snap]` or `[1, 1, n_path, n_snap]`, or a cell array as `coeff`
- **`pilot_grid`** — Subcarrier positions relative to the bandwidth, finite: 0 = carrier, 1 = carrier + `bandwidth`;
  -0.5 to 0.5 is a band centered on the carrier; `[n_carrier, 1]`
- **`bandwidth`** — Bandwidth in Hz, finite and >= 0
- **`i_snap`** — 1-based indices of the snapshots to compute; `[n_out, 1]`; default: `[]` (all snapshots)
- **`use_kernel`** — Kernel: 0 = auto (AVX2 if available, else GENERIC), 1 = GENERIC, 2 = AVX2 (error if unavailable);
  default: 0

## Outputs:
- **`hmat`** — Complex frequency response; `[n_rx, n_tx, n_carrier, n_out]`; the selected snapshots must have equal
  `n_rx` and `n_tx`

## See also:
- [[freq_response_mf]] (multi-frequency channel, absolute carrier frequencies)
- [[calc_eigenvalues]] (eigenvalues of the channel covariance)
- [[calc_capacity]] (MIMO capacity of the channels)
- [[get_channels_spherical]] (coefficients and delays)
- [[quantize_delays]] (delays on a tap grid, for time-domain processing)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 4 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // A batch as cell arrays, one snapshot as a 3D array, or the stacked layout as 4D arrays; in cell arrays,
    // coefficients of class double (complex) and delays of class double are not copied
    std::vector<arma::cx_cube> coeff;
    std::vector<arma::cube> delay;
    auto get_coeff = [&](const mxArray *a, const char *name)
    {
        coeff.emplace_back();
        if (a == nullptr)
            return;
        qd_mex_check_input(a, name, 3, true);
        qd_mex_get_complex_Cube<double>(a, name, coeff.back(), false);
    };
    auto get_delay = [](const mxArray *a, const char *name)
    {
        qd_mex_check_input(a, name, 3);
        return qd_mex_get_Cube<double>(a, false, name);
    };

    if (mxIsCell(prhs[0]) || mxIsCell(prhs[1]))
    {
        const char *error = "Inputs 'coeff' and 'delay' must both be cell arrays.";
        if (!mxIsCell(prhs[0]))
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "%s", error);
        for (size_t i = 0, n = mxGetNumberOfElements(prhs[0]); i < n; ++i)
            get_coeff(mxGetCell(prhs[0], (mwIndex)i), "coeff");
        delay = qd_mex_read_cell<arma::cube>(prhs[1], "delay", error, get_delay);
    }
    else // One snapshot (3D) or the stacked layout of a channel (4D, snapshots on the 4th dimension)
    {
        qd_mex_get_complex_CubeVec<double>(prhs[0], "coeff", coeff);
        delay = qd_mex_matlab2vector_Cube<double>(prhs[1], 3, "delay");
        auto no_paths = [](const mxArray *a, auto &out) // No paths: one empty cube per snapshot
        {
            const mwSize *d = mxGetDimensions(a);
            const mwSize nd = mxGetNumberOfDimensions(a);
            if (out.empty())
            {
                using cube = typename std::decay_t<decltype(out)>::value_type;
                out.resize(nd > 3 ? d[3] : 1, cube(d[0], d[1], nd > 2 ? d[2] : 1));
            }
        };
        no_paths(prhs[0], coeff), no_paths(prhs[1], delay);
    }

    const auto pilot_grid = qd_mex_get_Col<double>(prhs[2], false, "pilot_grid");
    const double bandwidth = qd_mex_get_scalar<double>(prhs[3], "bandwidth");
    const arma::uvec i_snap = (nrhs < 5) ? arma::uvec() : qd_mex_get_index_Col(prhs[4], "i_snap");
    const int use_kernel = (nrhs < 6) ? 0 : qd_mex_get_scalar<int>(prhs[5], "use_kernel", 0);

    // Output [n_rx, n_tx, n_carrier, n_out]: the selected snapshots must share n_rx and n_tx; C++ checks the rest
    arma::uvec snap;
    CALL_QD(snap = qd_snapshot_list(i_snap, coeff.size()));
    const arma::uword n_rx = snap.is_empty() ? 0 : coeff[snap[0]].n_rows;
    const arma::uword n_tx = snap.is_empty() ? 0 : coeff[snap[0]].n_cols;
    for (arma::uword s : snap)
        if (coeff[s].n_rows != n_rx || coeff[s].n_cols != n_tx)
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "All snapshots of 'coeff' must have the same number of rows and columns.");

    // C++ writes the complex result into the MATLAB array
    std::vector<arma::cx_cube> hmat;
    plhs[0] = qd_mex_init_output(&hmat, n_rx, n_tx, pilot_grid.n_elem, snap.n_elem);

    CALL_QD(quadriga_lib::freq_response<double>(coeff, delay, pilot_grid, bandwidth, hmat, i_snap, use_kernel));
}
