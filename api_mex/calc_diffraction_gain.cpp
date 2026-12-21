// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_tools.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# CALC_DIFFRACTION_GAIN
Calculate the diffraction gain of links in a triangle mesh

- The gain estimates how much of the Fresnel ellipsoid between Tx and Rx is blocked by the mesh. The ellipsoid is
  sampled by elliptic arcs that consist of straight segments. Each segment loses power at the faces it crosses (see the
  [material model](https://quadriga-lib.org/quadriga_lib_material_model.md)), and a weighted sum over all arcs gives the
  gain. The weights are fitted to the diffraction at a 2D edge (UTD) and applied to any 3D shape.
- With sub-meshes, an arc skips all faces of a sub-mesh whose bounding box it misses.

## Usage:
```
[ gain, polmat, coord ] = quadriga_lib.calc_diffraction_gain( tx_pos, rx_pos, mesh, mtl_ind, ...
    mtl_prop, center_freq, lod, flags, thin_slab_threshold, sub_mesh_ind, use_kernel, gpu_id );
```

## Inputs:
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m, one row per link; `[n_pos, 3]`
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`mtl_ind`** — Material of each face, 1-based, 0 = none (the `csv_ind` output of [[obj_read]]); `[n_mesh]`
- **`mtl_prop`** — Material table, a struct with one field per column (the `csv_prop` output of [[obj_read]])
- **`center_freq`** — Center frequency in Hz
- **`lod`** — Level of detail of the ellipsoid; default: 2<br><br>
   | `lod` | Arcs per link | Segments per arc | Use |
   | ----- | ------------- | ---------------- | --- |
   | 0     | 1             | 1                | direct line only |
   | 1     | 7             | 3                | coarse |
   | 2     | 19            | 3                | default |
   | 3     | 37            | 4                | fine |
   | 4     | 61            | 5                | finest |
   | 5, 6  | 1, 2          | 2                | tests; all arcs on the direct line |
   | 7     | 1             | 10               | direct line in 10 segments |

- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'scalar'`: scalar mode (section intro), e.g. for acoustics, with the speed of sound
  - `'fspl'`: `gain` includes the free-space loss of the direct distance (Notes)
  - `'phase'`: `polmat` includes the phase of the direct distance (Notes)
  - `'verbose'`: prints the progress per segment
- **`thin_slab_threshold`** — Amplitude of one round trip inside a layer (the product of its two reflection coefficients
  and its loss) at or above which the bounces inside the layer are summed in closed form; below it, the bounces are left
  out; 0: always summed; default: 0
- **`sub_mesh_ind`** — First row of each sub-mesh, 1-based (from [[triangle_mesh_segmentation]]); `[n_sub]`;
  default: `[]`, no sub-meshes
- **`use_kernel`** — Kernel of the intersections ([usage notes](mex_api.html#sec-general-usage-notes)); 0 selects as
  [[ray_triangle_intersect]]; default: 0
- **`gpu_id`** — CUDA device; default: 0

## Outputs:
- **`gain`** — Power gain of each link, linear: relative to free space, from 0 to 1; with `'fspl'` including the
  free-space loss; `[n_pos, 1]`
- **`polmat`** — Polarization transfer matrix (section intro), normalized to a largest column power of 1, so that it
  holds only the polarization coupling and the phase; `[8, n_pos]`, or `[2, n_pos]` in scalar mode
- **`coord`** — Inner points of the diffraction path in m, the mean of all arcs weighted with their gains, without Tx
  and Rx; `[3, n_seg - 1, n_pos]` with `n_seg` the segments per arc

## Notes:
- **Free-space loss** (`'fspl'`) of the direct distance `d` in m, as [[qrt_read]] applies it to a path without
  reflections: in EM mode `32.45 + 20·log10(f_GHz) + 20·log10(d)` dB; in scalar mode `20·log10(d) + α(f)·d` dB, with
  the air absorption `α` of ISO 9613-1 at 20 °C, 50 % humidity and 1 atm.
- **Phase** (`'phase'`): $e^{-j 2\pi d / \lambda}$ with the wavelength of `center_freq`, the phase that
  [[get_channels_spherical]] adds from the path length. It has unit magnitude, so `polmat` stays normalized.
- **Thin layers**: the default `thin_slab_threshold` 0 differs from the 0.15 of the C++ ray tracer (`ray_progress`).

## See also:
- [[triangle_mesh_segmentation]] (makes the sub-meshes)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 6 || nrhs > 12)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");

    if (nlhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::mat tx_pos = qd_mex_get_Mat<double>(prhs[0], false, "tx_pos");
    const arma::mat rx_pos = qd_mex_get_Mat<double>(prhs[1], false, "rx_pos");
    const arma::mat mesh = qd_mex_get_Mat<double>(prhs[2], false, "mesh");
    const arma::uvec mtl_ind = qd_mex_get_Col<arma::uword>(prhs[3], false, "mtl_ind"); // 1-based, 0 = none; no shift intended

    auto mtl_prop = qd_mex_struct2map<double>(prhs[4], "mtl_prop");

    if (mxGetNumberOfElements(prhs[5]) == 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'center_freq' cannot be empty.");
    double center_freq = qd_mex_get_scalar<double>(prhs[5], "center_freq");
    int lod = (nrhs < 7) ? 2 : qd_mex_get_scalar<int>(prhs[6], "lod", 2);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 8) ? nullptr : prhs[7], {}, "flags");
    double thin_slab_threshold = (nrhs < 9) ? 0.0 : qd_mex_get_scalar<double>(prhs[8], "thin_slab_threshold", 0.0);
    arma::u32_vec sub_mesh_ind = (nrhs < 10) ? arma::u32_vec() : qd_mex_get_index_Col<unsigned>(prhs[9], "sub_mesh_ind"); // 1-based -> 0-based
    int use_kernel = (nrhs < 11) ? 0 : qd_mex_get_scalar<int>(prhs[10], "use_kernel", 0);
    int gpu_id = (nrhs < 12) ? 0 : qd_mex_get_scalar<int>(prhs[11], "gpu_id", 0);

    arma::uword n_pos = tx_pos.n_rows;

    arma::vec gain;
    arma::mat polmat;
    arma::cube coord;

    plhs[0] = qd_mex_init_output(&gain, n_pos);

    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&polmat, (flags.has("scalar") ? 2 : 8), n_pos);

    arma::mat *p_polmat = (nlhs > 1) ? &polmat : nullptr;
    arma::cube *p_coord = (nlhs > 2) ? &coord : nullptr; // Size depends on lod, set by C++

    CALL_QD(quadriga_lib::calc_diffraction_gain(tx_pos, rx_pos, mesh, mtl_ind, mtl_prop, center_freq, lod, flags,
                                                &gain, p_polmat, p_coord, thin_slab_threshold, sub_mesh_ind, use_kernel, gpu_id));

    if (nlhs > 2) // Keep the [3, 0, n_pos] shape for lod 0
        plhs[2] = qd_mex_copy2matlab(&coord);
}
