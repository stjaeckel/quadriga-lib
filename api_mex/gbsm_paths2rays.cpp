// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# GBSM_PATHS2RAYS
Ray data of one link from path data, e.g. of a ray tracer

- Turns the paths of one link, e.g. read from a QRT file with [[qrt_file_read]], into ray data ([[gbsm_rays]]), so that
  the functions of this section can use them: [[ssf_paths]] and [[gbsm_channel]] move the ends and add the antennas,
  [[screen_loss]] adds blockage
- Each path becomes one ray: `delay` from the path length, `power` = path gain, the angles from the positions of the
  ends and the scatterers. The scatterers are kept, so the path model `'drift'` works without [[ssf_scatterers]]
- QRT files store no path types: pass `path_type` to mark the ground reflection

## Usage:
```
rays = quadriga_lib.gbsm_paths2rays( center_freq, tx_pos, rx_pos, fbs_pos, lbs_pos, path_gain, ...
    path_length, polmat, method, path_type, tap, gr_eps );
```

## Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in [m]; `[3]`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in [m]; `[3, n_path]`
- **`path_gain`** — Path gains (linear); `[n_path, n_freq]`
- **`path_length`** — Path lengths in [m]; `[n_path]`
- **`polmat`** — Polarization transfer matrices, layout as in [[gbsm_rays]]; `[8, n_path, n_freq]`
- **`method`** — Value of `rays.method` in the result; sets the GR power law and the default path model; default:
  `'quadriga'`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS, at most one LOS and one GR; `[n_path]`; default: `[]`
  (Notes)
- **`tap`** — Tap index, see [[gbsm_rays]]; `[n_path]`; default: one tap per path, numbered as by [[ssf_rays]] with the
  ground reflection enabled: LOS 0, GR 3, the other paths 6, 9, … in path order
- **`gr_eps`** — Complex relative permittivity of the ground, imaginary part <= 0, e.g. `5.0 - 0.3i`;
  needed only where a GR ray is recomputed, i.e. in the path model `'drift'` at moved ends; `[n_freq]`; default: `[]`

## Output:
- **`rays`** — Ray data with `n_ray = n_path`, see [[gbsm_rays]] (used by [[ssf_paths]], [[gbsm_channel]]); the path
  gains include the path loss, so use it with [[gbsm_channel]] without `link_gain_dB` and `kf_ratio`

## Notes:
- **Path data** in the names and order of [[qrt_file_read]], read without the flag `'raw'` (with `'uplink'`, the reverse
  link; with `'raw'`, `power` holds only the free-space gain)
- **Delays and angles**: `delay` = (path length - Tx-Rx distance) / c. Angles point from the Tx to the first of
  `fbs_pos`, `lbs_pos`, `rx_pos` that differs from it, and from the Rx to the first of `lbs_pos`, `fbs_pos`, `tx_pos`;
  GR angles to the image of the other end (z mirrored); 0 if `tx_pos` = `rx_pos`
- **Path types**: without `path_type`, LOS where FBS = LBS on the direct line (within 0.1 mm), else NLOS. For QRT files
  whose paths were built from GBSM scatterers pass the `n_interact` of [[qrt_file_read]] (interaction count = path
  type); for ray-traced files set it yourself (values > 2 are an error). The GR point (`lbs_pos`) must be within 1 mm of
  z = 0

## See also:
- [[qrt_file_read]] (source of the path data)
- [[ssf_paths]] (paths at moved positions)
- [[export_rays_qrt]] (QRT files with the rays of a layout)
- [[gbsm_channel]] (channel of the link)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 8 || nrhs > 12)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::vec center_freq = qd_mex_get_Col<double>(prhs[0], false, "center_freq");
    const arma::vec tx_pos = qd_mex_get_Col<double>(prhs[1], false, "tx_pos");
    const arma::vec rx_pos = qd_mex_get_Col<double>(prhs[2], false, "rx_pos");
    const arma::mat fbs_pos = qd_mex_get_Mat<double>(prhs[3], false, "fbs_pos");
    const arma::mat lbs_pos = qd_mex_get_Mat<double>(prhs[4], false, "lbs_pos");
    const arma::mat path_gain = qd_mex_get_Mat<double>(prhs[5], false, "path_gain");
    const arma::vec path_length = qd_mex_get_Col<double>(prhs[6], false, "path_length");
    const arma::cube polmat = qd_mex_get_Cube<double>(prhs[7], false, "polmat");
    const std::string method = (nrhs < 9) ? std::string("quadriga") : qd_mex_get_string(prhs[8], "quadriga", "method");
    const arma::u32_vec path_type = (nrhs < 10) ? arma::u32_vec() : qd_mex_get_Col<unsigned>(prhs[9], false, "path_type");
    const arma::u32_vec tap = (nrhs < 11) ? arma::u32_vec() : qd_mex_get_Col<unsigned>(prhs[10], false, "tap");
    arma::cx_vec gr_eps;
    if (nrhs > 11)
        qd_mex_get_complex_Col<double>(prhs[11], "gr_eps", gr_eps);

    quadriga_lib::gbsm_rays rays;
    CALL_QD(rays = quadriga_lib::gbsm_paths2rays(center_freq, tx_pos, rx_pos, fbs_pos, lbs_pos, path_gain, path_length,
                                                 polmat, method, path_type, tap, gr_eps));
    plhs[0] = qd_mex_gbsm_rays2struct({rays}); // codes 'path_type' and 'tap' are not shifted
}
