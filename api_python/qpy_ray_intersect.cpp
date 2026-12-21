// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# ray_point_intersect
Find the points that lie inside ray tubes

- Each ray tube starts at its origin with the triangle `trivec` and widens along the three corner rays `tridir`. For
  each point, the function returns the tubes that contain it, e.g. to find which receivers a ray tube reaches.
- With sub-clouds, a tube skips all points of a sub-cloud whose bounding box it misses.

## Usage:
```
hit_count, hit_ind, hit_offset = quadriga_lib.RTtools.ray_point_intersect( points, orig, trivec, \
    tridir, sub_cloud_ind, *, use_kernel, gpu_id )
```

## Inputs:
- **`points`** — Points in m; `(n_points, 3)`
- **`orig`** — Ray origins in m; `(n_ray, 3)`
- **`trivec`** — Corners of the wavefront relative to the origin, [x1, y1, z1, ..., z3] in m; `(n_ray, 9)`
- **`tridir`** — Directions of the three corner rays, Cartesian, need not be normalized; `(n_ray, 9)`
- **`sub_cloud_ind`** — First row of each sub-cloud, 0-based (from [[point_cloud_segmentation]]); `(n_sub,)`;
  default: `None`, no sub-clouds
- **`use_kernel`** — Kernel ([usage notes](python_api.html#sec-general-usage-notes)); 0 selects CUDA for large problems
  (`n_points` ≥ 1e4 and `n_points·n_ray` ≥ 1e8) if available, else AVX2, else the generic code; CUDA takes at most 65535
  sub-clouds; default: 0
- **`gpu_id`** — CUDA device; default: 0

## Outputs:
- **`hit_count`** — Number of rays that contain each point; uint32; `(n_points,)`
- **`hit_ind`** — Rays that contain each point, 0-based, point after point; int64; `(n_hit,)`
- **`hit_offset`** — Start of each point's rays in `hit_ind`; the rays of point `i` are
  `hit_ind[hit_offset[i]:hit_offset[i+1]]`; uint32; `(n_points + 1,)`

## Notes:
- **Precision**: the computation is in single precision. With `double` input, coordinates are taken relative to the
  median of the points first, so the accuracy depends on the size of the scene, not on its distance from the
  coordinate origin.
- **Rays per point**: `numpy.split(hit_ind, hit_offset[1:-1])` gives one array per point.

## See also:
- [[icosphere]] (makes ray tubes)
MD!*/

py::tuple ray_point_intersect(const py::array_t<double> &points,
                              const py::array_t<double> &orig,
                              const py::array_t<double> &trivec,
                              const py::array_t<double> &tridir,
                              const py::handle &sub_cloud_ind,
                              int use_kernel,
                              int gpu_id)
{

    const auto orig_arma = qd_python_numpy2arma_Mat(orig, true);
    const auto trivec_arma = qd_python_numpy2arma_Mat(trivec, true);
    const auto tridir_arma = qd_python_numpy2arma_Mat(tridir, true);
    const auto points_arma = qd_python_numpy2arma_Mat(points, true);
    const auto sub_cloud_ind_arma = qd_python_numpy2arma_Col<unsigned>(sub_cloud_ind, true, false, "sub_cloud_ind");

    // Both sizes are known up front, so the library writes straight into the
    // numpy buffers. Sizing them exactly prevents a resize inside the library,
    // which would detach the Armadillo object from the numpy memory.
    arma::u32_vec hit_count, hit_offset;
    auto hit_count_p = qd_python_init_output(points_arma.n_rows, &hit_count);
    auto hit_offset_p = qd_python_init_output(points_arma.n_rows + 1, &hit_offset);

    // The flat hit list is sized by the library, so it cannot be pre-allocated
    std::vector<unsigned> hit_ind;

    quadriga_lib::ray_point_intersect<double>(points_arma, orig_arma, trivec_arma, tridir_arma,
                                              &hit_ind, &hit_offset, &hit_count, nullptr,
                                              sub_cloud_ind_arma, use_kernel, gpu_id);

    // Copy the flat list into numpy, widening to the signed 64 bit index type.
    // The Armadillo wrapper only aliases the vector, it does not copy.
    py::array_t<py::ssize_t> hit_index_p;
    if (!hit_ind.empty())
    {
        const arma::u32_vec hit_index_arma(hit_ind.data(), (arma::uword)hit_ind.size(), false, true);
        hit_index_p = qd_python_copy2numpy<unsigned, py::ssize_t>(&hit_index_arma);
    }

    return py::make_tuple(hit_count_p, hit_index_p, hit_offset_p);
}

/*!MD
# ray_triangle_intersect
Find where rays hit a triangle mesh

- For each ray from `orig` to `dest`, returns the number of faces it crosses and the first two hits (FBS and SBS)
  with their face indices. The hit test is the Möller–Trumbore algorithm; edges and corners count as hits.
- With sub-meshes, a ray skips all faces of a sub-mesh whose bounding box it misses.

## Usage:
```
# Output as tuple
data = quadriga_lib.RTtools.ray_triangle_intersect( orig, dest, mesh, sub_mesh_ind, aabb, *, \
    use_kernel, gpu_id )

# Unpacked outputs
fbs, sbs, n_interact, fbs_ind, sbs_ind = quadriga_lib.RTtools.ray_triangle_intersect( orig, dest, mesh, \
    sub_mesh_ind, aabb, *, use_kernel, gpu_id )
```

## Inputs:
- **`orig`** — Ray origins in m; `(n_ray, 3)`
- **`dest`** — Ray destinations in m; `(n_ray, 3)`
- **`mesh`** — Triangle mesh; further columns are ignored; `(n_mesh, 9)`
- **`sub_mesh_ind`** — First row of each sub-mesh, 0-based (from [[triangle_mesh_segmentation]]); `(n_sub,)`;
  default: `None`, no sub-meshes
- **`aabb`** — Bounding boxes of the sub-meshes (from [[triangle_mesh_aabb]]); `(n_sub, 6)`; default: `None`,
  computed here
- **`use_kernel`** — Kernel ([usage notes](python_api.html#sec-general-usage-notes)); 0 selects CUDA for large problems
  (`n_mesh` ≥ 1e4 and `n_ray·n_mesh` ≥ 2e9) if available, else AVX2, else the generic code; CUDA takes at most 65535
  sub-meshes; default: 0
- **`gpu_id`** — CUDA device; default: 0

## Outputs:
- **`fbs`** — First hit in m; `(n_ray, 3)`
- **`sbs`** — Second hit in m; `(n_ray, 3)`
- **`n_interact`** — Number of faces between `orig` and `dest`; uint32; `(n_ray,)`
- **`fbs_ind`** — Face of the first hit, 1-based, 0 = no hit; uint32; `(n_ray,)`
- **`sbs_ind`** — Face of the second hit, 1-based, 0 = none; uint32; `(n_ray,)`

## Notes:
- **Precision**: the AVX2 and CUDA kernels compute in single precision, the generic code in the precision of the
  input. With `double` input, the AVX2 kernel forms the vectors between ray origins, corners and boxes in `double`
  first, so its accuracy depends on the size of the scene, not on its distance from the coordinate origin (e.g. UTM
  coordinates); the CUDA kernel rounds the coordinates themselves.
- **Equal distances**: hits at the same distance, e.g. on a shared edge, come in the order of the face index.

## See also:
- [[ray_point_intersect]] (hits of ray tubes with points)
MD!*/

py::tuple ray_triangle_intersect(const py::array_t<double> &orig,
                                 const py::array_t<double> &dest,
                                 const py::array_t<double> &mesh,
                                 const py::handle &sub_mesh_ind,
                                 const py::handle &aabb,
                                 int use_kernel,
                                 int gpu_id)
{
    const auto orig_arma = qd_python_numpy2arma_Mat(orig, true);
    const auto dest_arma = qd_python_numpy2arma_Mat(dest, true);
    const auto triangles_arma = qd_python_numpy2arma_Mat(mesh, true);
    const auto sub_mesh_index_arma = qd_python_numpy2arma_Col<unsigned>(sub_mesh_ind, true, false, "sub_mesh_ind");
    const auto aabb_arma = qd_python_numpy2arma_Mat<double>(aabb, true);

    arma::uword n_ray = orig_arma.n_rows;

    // Pre-allocate outputs in Python memory and map Armadillo wrappers to them
    arma::mat fbs, sbs;
    arma::u32_vec n_interact, fbs_ind, sbs_ind;

    auto fbs_p = qd_python_init_output(n_ray, (arma::uword)3, &fbs);
    auto sbs_p = qd_python_init_output(n_ray, (arma::uword)3, &sbs);
    auto n_interact_p = qd_python_init_output(n_ray, &n_interact);
    auto fbs_ind_p = qd_python_init_output(n_ray, &fbs_ind);
    auto sbs_ind_p = qd_python_init_output(n_ray, &sbs_ind);

    quadriga_lib::ray_triangle_intersect<double>(orig_arma, dest_arma, triangles_arma,
                                                 &fbs, &sbs, &n_interact, &fbs_ind, &sbs_ind,
                                                 sub_mesh_index_arma, aabb_arma, use_kernel, gpu_id);

    return py::make_tuple(fbs_p, sbs_p, n_interact_p, fbs_ind_p, sbs_ind_p);
}
