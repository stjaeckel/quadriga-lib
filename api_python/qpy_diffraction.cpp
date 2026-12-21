// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# calc_diffraction_gain
Calculate the diffraction gain of links in a triangle mesh

- The gain estimates how much of the Fresnel ellipsoid between Tx and Rx is blocked by the mesh. The ellipsoid is
  sampled by elliptic arcs that consist of straight segments. Each segment loses power at the faces it crosses (see the
  [material model](https://quadriga-lib.org/quadriga_lib_material_model.md)), and a weighted sum over all arcs gives the
  gain. The weights are fitted to the diffraction at a 2D edge (UTD) and applied to any 3D shape.
- With sub-meshes, an arc skips all faces of a sub-mesh whose bounding box it misses.

## Usage:
```
# Output as tuple
data = quadriga_lib.RTtools.calc_diffraction_gain( tx_pos, rx_pos, mesh, mtl_ind, mtl_prop, \
    center_freq, *, lod, flags, thin_slab_threshold, sub_mesh_ind, use_kernel, gpu_id )

# Unpacked outputs
gain, polmat, coord = quadriga_lib.RTtools.calc_diffraction_gain( tx_pos, rx_pos, mesh, mtl_ind, \
    mtl_prop, center_freq, *, lod, flags, thin_slab_threshold, sub_mesh_ind, use_kernel, gpu_id )
```

## Inputs:
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m, one row per link; `(n_pos, 3)`
- **`mesh`** — Triangle mesh; `(n_mesh, 9)`
- **`mtl_ind`** — Material of each face, 1-based, 0 = none (the `csv_ind` output of [[obj_read]]); `(n_mesh,)`
- **`mtl_prop`** — Material table, a `dict` with one key per column (the `csv_prop` output of [[obj_read]])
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

- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"scalar"`: scalar mode (section intro), e.g. for acoustics, with the speed of sound
  - `"fspl"`: `gain` includes the free-space loss of the direct distance (Notes)
  - `"phase"`: `polmat` includes the phase of the direct distance (Notes)
  - `"verbose"`: prints the progress per segment
- **`thin_slab_threshold`** — Amplitude of one round trip inside a layer (the product of its two reflection coefficients
  and its loss) at or above which the bounces inside the layer are summed in closed form; below it, the bounces are left
  out; 0: always summed; default: 0.0
- **`sub_mesh_ind`** — First row of each sub-mesh, 0-based (from [[triangle_mesh_segmentation]]); `(n_sub,)`;
  default: `None`, no sub-meshes
- **`use_kernel`** — Kernel of the intersections ([usage notes](python_api.html#sec-general-usage-notes)); 0 selects as
  [[ray_triangle_intersect]]; default: 0
- **`gpu_id`** — CUDA device; default: 0

## Outputs:
- **`gain`** — Power gain of each link, linear: relative to free space, from 0 to 1; with `"fspl"` including the
  free-space loss; `(n_pos,)`
- **`polmat`** — Polarization transfer matrix (section intro), normalized to a largest column power of 1, so that it
  holds only the polarization coupling and the phase; `(8, n_pos)`, or `(2, n_pos)` in scalar mode
- **`coord`** — Inner points of the diffraction path in m, the mean of all arcs weighted with their gains, without Tx
  and Rx; `(3, n_seg - 1, n_pos)` with `n_seg` the segments per arc

## Notes:
- **Free-space loss** (`"fspl"`) of the direct distance `d` in m, as [[qrt_read]] applies it to a path without
  reflections: in EM mode `32.45 + 20·log10(f_GHz) + 20·log10(d)` dB; in scalar mode `20·log10(d) + α(f)·d` dB, with
  the air absorption `α` of ISO 9613-1 at 20 °C, 50 % humidity and 1 atm.
- **Phase** (`"phase"`): $e^{-j 2\pi d / \lambda}$ with the wavelength of `center_freq`, the phase that
  [[channel.spherical]] adds from the path length. It has unit magnitude, so `polmat` stays normalized.
- **Thin layers**: the default `thin_slab_threshold` 0 differs from the 0.15 of the C++ ray tracer (`ray_progress`).

## See also:
- [[triangle_mesh_segmentation]] (makes the sub-meshes)
MD!*/

py::tuple calc_diffraction_gain(const py::array_t<double> &tx_pos,
                                const py::array_t<double> &rx_pos,
                                const py::array_t<double> &mesh,
                                const py::handle &mtl_ind,
                                const py::handle &mtl_prop,
                                double center_freq,
                                int lod,
                                py::handle flags,
                                double thin_slab_threshold,
                                const py::handle &sub_mesh_ind,
                                int use_kernel,
                                int gpu_id)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const auto tx_pos_a = qd_python_numpy2arma_Mat<double>(tx_pos, true);
    const auto rx_pos_a = qd_python_numpy2arma_Mat<double>(rx_pos, true);
    const auto mesh_a = qd_python_numpy2arma_Mat<double>(mesh, true);
    const auto mtl_ind_a = qd_python_numpy2arma_Col<arma::uword>(mtl_ind, true, false, "mtl_ind");
    const auto mtl_prop_map = qd_python_dict2map<double>(mtl_prop);
    const auto sub_mesh_index_a = qd_python_numpy2arma_Col<unsigned>(sub_mesh_ind, true, false, "sub_mesh_ind");

    arma::uword n_pos = tx_pos_a.n_rows;

    // Pre-allocate outputs in Python memory and map Armadillo wrappers to them;
    // the size of coord depends on lod and is set by C++ (copied after the call)
    arma::vec gain;
    arma::mat polmat;
    arma::cube coord;
    auto gain_p = qd_python_init_output(n_pos, &gain);
    auto polmat_p = qd_python_init_output((flags_l.has("scalar") ? 2 : 8), n_pos, &polmat);

    quadriga_lib::calc_diffraction_gain<double>(tx_pos_a, rx_pos_a, mesh_a, mtl_ind_a, mtl_prop_map, center_freq, lod, flags_l,
                                                &gain, &polmat, &coord, thin_slab_threshold, sub_mesh_index_a, use_kernel, gpu_id);

    return py::make_tuple(gain_p, polmat_p, qd_python_copy2numpy(&coord));
}
