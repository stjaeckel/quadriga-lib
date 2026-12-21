// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include <cstring>
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# SSF_SCATTERERS
Place the first- and last-bounce scatterers of the rays of one link

- The path model `'drift'` ([[ssf_models]]) keeps the scatterers of a link fixed while the Tx or Rx moves, and
  recomputes the length and angles of each path from the geometry. This function places these scatterers in a ray struct
  ([[gbsm_rays]]): for each NLOS ray a first-bounce scatterer (FBS) in the departure direction and a last-bounce
  scatterer (LBS) in the arrival direction, at equal distances from their ends, so that the path Tx, FBS, LBS, Rx has
  the length of the ray's delay
- Call it once per link after [[ssf_rays]] and before [[ssf_paths]] or [[gbsm_channel]] with `'drift'`. It
  sets `fbs_pos`, `lbs_pos` and `fallback` of all rays and nothing else; given scatterers are overwritten
- It also returns the validity scales `b_med` and `b_eff`, which tell how far an end can move before the path model gets
  inaccurate (see [[ssf_models]])

## Usage:
```
[ rays_out, b_med, b_eff ] = quadriga_lib.ssf_scatterers( rays, d_min );
```

## Inputs:
- **`rays`** — Ray data of one link (from [[ssf_rays]] or [[generate_rays]]), see [[gbsm_rays]]; `[1, 1]` struct
- **`d_min`** — Minimum distance of the scatterers to both ends in m, > 0; default: 2

## Outputs:
- **`rays_out`** — Copy of `rays` (all fields; unchanged fields keep their class) with new `fbs_pos`, `lbs_pos`
  `[3, n_ray]` and `fallback` `[n_ray, 1]` (uint32); `rays` is not changed (used by [[ssf_paths]] and [[gbsm_channel]]
  with `'drift'`)
- **`b_med`** — Typical distance in m from the Tx to its first-bounce scatterers (row 1) and from the Rx to its
  last-bounce scatterers (row 2); sets how far an end can move in the path model `'drift'` (Notes); NaN without NLOS
  power; column `k` for frequency `k`; `[2, n_freq]`
- **`b_eff`** — Effective distance in m from each end to the sources of its rays, near sources weighted more, row 1
  Tx, row 2 Rx; sets how far an end can move in the path model `'phase'` (Notes); NaN without power; column `k` for
  frequency `k`; `[2, n_freq]`

## Notes:
- **How far an end can move**: about `0.2 · b_med` in `'drift'` and about $\sqrt{\lambda\, b_\mathrm{eff} / 8}$ in
  `'phase'` from the ray-data position (see [[ssf_models]]). `b_med` is the lower power-weighted median of the distances
  Tx to FBS and Rx to LBS over the NLOS rays with power > 0, fallback rays included. `b_eff` is
  $\sqrt{\sum P / \sum (P / b^2)}$ over the rays with power `P > 0`, with `b` the distance to the scatterer (NLOS), to
  the other end (LOS) or the length of the GR path
- **No exact solution**: where no scatterer pair at least `d_min` from both ends fits the delay, both scatterers are
  placed at `d_min` in the ray's own directions and `fallback` is 1: the path is longer than the ray, `delay` keeps its
  value. With `d_min` = 2 m this applies to up to about 23 % of the rays (most in the TR methods without absolute TOA)
  and lengthens them by up to 25 ns (median below 5 ns), the DS of a link by up to 3 ns; `b_med` can then equal `d_min`
- **LOS, GR and rays without power**: the LOS ray and NLOS rays with zero power at all frequencies get the midpoint of
  the direct line; the GR ray gets the specular point on z = 0, which requires both ends at z >= 0
- **Errors**: raises an error with the validity message for an invalid ray struct
- **Several links**: one link per call; loop over the elements of a struct array:
  `rays(l) = quadriga_lib.ssf_scatterers( rays(l) )`

## See also:
- [[ssf_rays]] (ray data of a set of links)
- [[ssf_paths]] (paths at moved positions with `'drift'`)
- [[gbsm_channel]] (reports `b_med`, `b_eff` and the displacement ratios)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    // The input is borrowed (read-only); the solver writes into the three new fields of the output
    auto rays = qd_mex_struct2gbsm_rays(prhs[0]);
    const double d_min = (nrhs < 2) ? 2.0 : qd_mex_get_scalar<double>(prhs[1], "d_min", 2.0);
    const arma::uword n_ray = rays.n_ray(), n_freq = rays.n_freq();

    // Output struct with all fields: the solver outputs allocated, the other fields copied (empty where missing)
    plhs[0] = qd_mex_make_struct(qd_mex_gbsm_rays_fields, 1);
    for (const auto &f : qd_mex_gbsm_rays_fields)
    {
        mxArray *a;
        if (f == "fbs_pos")
            a = qd_mex_init_output(&rays.fbs_pos, 3, n_ray);
        else if (f == "lbs_pos")
            a = qd_mex_init_output(&rays.lbs_pos, 3, n_ray);
        else if (f == "fallback")
            a = qd_mex_init_output(&rays.fallback, n_ray);
        else // A plain copy of the data: mxDuplicateArray of the fields leaks memory in Octave
        {
            const mxArray *in = qd_mex_char_from_string(mxGetField(prhs[0], 0, f.c_str())); // MATLAB string objects
            if (in == nullptr)
                a = mxCreateNumericMatrix(0, 0, mxDOUBLE_CLASS, mxREAL);
            else if (mxIsChar(in))
                a = mxCreateString(qd_mex_get_string(in, "", "rays." + f).c_str());
            else // An empty cell or struct (non-empty ones are rejected when read) is copied as an empty double
            {
                a = mxIsLogical(in) ? mxCreateLogicalArray(mxGetNumberOfDimensions(in), mxGetDimensions(in))
                                    : mxCreateNumericArray(mxGetNumberOfDimensions(in), mxGetDimensions(in),
                                                           mxIsNumeric(in) ? mxGetClassID(in) : mxDOUBLE_CLASS,
                                                           mxIsComplex(in) ? mxCOMPLEX : mxREAL); // 'gr_eps'
                if (mxGetNumberOfElements(in) > 0)
                    std::memcpy(mxGetData(a), mxGetData(in), mxGetNumberOfElements(in) * mxGetElementSize(in));
            }
        }
        mxSetField(plhs[0], 0, f.c_str(), a);
    }

    CALL_QD(quadriga_lib::ssf_scatterers(rays, d_min));

    // Validity scales per frequency
    arma::mat b_med, b_eff;
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&b_med, 2, n_freq);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&b_eff, 2, n_freq);
    for (arma::uword k = 0; k < n_freq; ++k)
    {
        if (nlhs > 1)
            CALL_QD(b_med.col(k) = rays.b_med(k));
        if (nlhs > 2)
            CALL_QD(b_eff.col(k) = rays.b_eff(k));
    }
}
