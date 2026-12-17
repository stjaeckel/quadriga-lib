// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# point_cloud_aabb
Calculate the axis-aligned bounding boxes of the sub-clouds of a point cloud

- Each box is one row [x_min, x_max, y_min, y_max, z_min, z_max] in [m]. The row count can be padded with rows of
  zeros to a multiple of `vec_size`.

## Usage:
```
aabb = quadriga_lib.RTtools.point_cloud_aabb( points, sub_cloud_ind, *, vec_size )
```

## Inputs:
- **`points`** — Points in [m]; `(n_points, 3)`
- **`sub_cloud_ind`** — First row of each sub-cloud, 0-based (from [[point_cloud_segmentation]]); `(n_sub,)`;
  default: `None`, the whole cloud is one box
- **`vec_size`** — Rows are padded to a multiple of this; default: 1, no padding

## Outputs:
- **`aabb`** — Bounding boxes; `(n_sub, 6)` before padding

## See also:
- [[point_cloud_segmentation]] (makes the sub-clouds)
MD!*/

py::array_t<double> point_cloud_aabb(const py::array_t<double> &points,
                                     const py::handle &sub_cloud_ind,
                                     arma::uword vec_size)

{
    const auto points_arma = qd_python_numpy2arma_Mat(points, true);
    const auto sub_cloud_ind_arma = qd_python_numpy2arma_Col<unsigned>(sub_cloud_ind, true, false, "sub_cloud_ind");

    const arma::mat aabb = quadriga_lib::point_cloud_aabb(points_arma, sub_cloud_ind_arma, vec_size);

    return qd_python_copy2numpy(&aabb);
}

/*!MD
# point_cloud_segmentation
Sort a point cloud into spatial clusters (sub-clouds) for fast intersection tests

- The cloud is split at the middle of its bounding box, along the longest side where possible, again and again, until
  no sub-cloud has more than `target_size` points. A sub-cloud that cannot be split with at least 10 % of its points
  on each side stays larger.
- [[ray_point_intersect]] tests the bounding box of a sub-cloud first and skips all its points when a ray tube misses
  it.
- Each sub-cloud can be padded to a multiple of `vec_size` points; the padding points lie at the center of the
  sub-cloud. Padding only makes [[ray_point_intersect]] faster.

## Usage:
```
# Output as tuple
data = quadriga_lib.RTtools.point_cloud_segmentation( points, *, target_size, vec_size )

# Unpacked outputs
points_out, sub_cloud_ind, forward_ind, reverse_ind = \
    quadriga_lib.RTtools.point_cloud_segmentation( points, *, target_size, vec_size )
```

## Inputs:
- **`points`** — Points in [m]; `(n_points, 3)`
- **`target_size`** — Largest number of points per sub-cloud before padding; default: 1024
- **`vec_size`** — Points per sub-cloud are padded to a multiple of this (e.g. 8 for AVX2); default: 1, no padding

## Outputs:
- **`points_out`** — Points sorted by sub-cloud, with padding; `(n_points_out, 3)`
- **`sub_cloud_ind`** — First row of each sub-cloud in `points_out`, 0-based; int64; `(n_sub,)`
- **`forward_ind`** — Row in `points` of each row of `points_out`, 1-based, 0 for padding; int64; `(n_points_out,)`
- **`reverse_ind`** — Row in `points_out` of each row of `points`, 0-based; int64; `(n_points,)`

## See also:
- [[point_cloud_aabb]] (bounding boxes of the sub-clouds)
MD!*/

py::tuple point_cloud_segmentation(const py::array_t<double> &points,
                                   arma::uword target_size,
                                   arma::uword vec_size)
{
    const auto points_arma = qd_python_numpy2arma_Mat(points, true);

    arma::mat points_out;
    arma::u32_vec sub_cloud_ind, forward_ind, reverse_ind;

    quadriga_lib::point_cloud_segmentation<double>(points_arma, points_out, sub_cloud_ind,
                                                   target_size, vec_size, &forward_ind, &reverse_ind);

    auto points_out_p = qd_python_copy2numpy(&points_out);
    auto sub_cloud_ind_p = qd_python_copy2numpy<unsigned, py::ssize_t>(&sub_cloud_ind);
    auto forward_ind_p = qd_python_copy2numpy<unsigned, py::ssize_t>(&forward_ind);
    auto reverse_ind_p = qd_python_copy2numpy<unsigned, py::ssize_t>(&reverse_ind);

    return py::make_tuple(points_out_p, sub_cloud_ind_p, forward_ind_p, reverse_ind_p);
}

/*!MD
# triangle_mesh_aabb
Calculate the axis-aligned bounding boxes of the sub-meshes of a mesh

- Each box is one row [x_min, x_max, y_min, y_max, z_min, z_max] in [m]. The row count can be padded to a multiple
  of `vec_size` for the AVX2 and CUDA kernels.

## Usage:
```
aabb = quadriga_lib.RTtools.triangle_mesh_aabb( mesh, sub_mesh_ind, *, vec_size )
```

## Inputs:
- **`mesh`** — Triangle mesh; further columns are ignored; `(n_mesh, 9)`
- **`sub_mesh_ind`** — First row of each sub-mesh, 0-based (from [[triangle_mesh_segmentation]]); `(n_sub,)`;
  default: `None`, the whole mesh is one box
- **`vec_size`** — Rows are padded to a multiple of this (e.g. 8 for AVX2, 32 for CUDA); default: 1, no padding

## Outputs:
- **`aabb`** — Bounding boxes; `(n_sub, 6)` before padding

## See also:
- [[ray_triangle_intersect]] (takes the boxes as `aabb`)
MD!*/

py::array_t<double> triangle_mesh_aabb(const py::array_t<double> &mesh,
                                       const py::handle &sub_mesh_ind,
                                       arma::uword vec_size)
{
    const auto triangles_arma = qd_python_numpy2arma_Mat(mesh, true);
    const auto sub_mesh_index_arma = qd_python_numpy2arma_Col<unsigned>(sub_mesh_ind, true, false, "sub_mesh_ind");

    const arma::mat aabb = quadriga_lib::triangle_mesh_aabb(triangles_arma, sub_mesh_index_arma, vec_size);

    return qd_python_copy2numpy(&aabb);
}

/*!MD
# triangle_mesh_segmentation
Sort the faces of a mesh into spatial clusters (sub-meshes) for fast intersection tests

- The mesh is split at the middle of its bounding box, along the longest side where possible, again and again, until
  no sub-mesh has more than `target_size` faces. A sub-mesh that cannot be split with at least 10 % of its faces on
  each side stays larger.
- The intersection functions test the bounding box of a sub-mesh first and skip all its faces when a ray misses it.
- Each sub-mesh can be padded to a multiple of `vec_size` faces for the AVX2 and CUDA kernels; the padding faces have
  zero size, lie at the center of the sub-mesh and have material index 0.

## Usage:
```
# Output as tuple
data = quadriga_lib.RTtools.triangle_mesh_segmentation( mesh, *, target_size, vec_size, mtl_ind )

# Unpacked outputs
mesh_out, sub_mesh_ind, mesh_ind, mtl_ind_out = \
    quadriga_lib.RTtools.triangle_mesh_segmentation( mesh, *, target_size, vec_size, mtl_ind )
```

## Inputs:
- **`mesh`** — Triangle mesh; `(n_mesh, 9)`
- **`target_size`** — Largest number of faces per sub-mesh; about `sqrt(n_mesh)` is usually fastest; default: 1024
- **`vec_size`** — Faces per sub-mesh are padded to a multiple of this (e.g. 8 for AVX2, 32 for CUDA); default: 1, no
  padding
- **`mtl_ind`** — Material index of each face (e.g. the `csv_ind` output of [[obj_read]]); `(n_mesh,)`;
  default: `None`

## Outputs:
- **`mesh_out`** — Faces sorted by sub-mesh, with padding; `(n_mesh_out, 9)`
- **`sub_mesh_ind`** — First row of each sub-mesh in `mesh_out`, 0-based; int64; `(n_sub,)`
- **`mesh_ind`** — Row in `mesh` of each row of `mesh_out`, 1-based, 0 for padding; int64; `(n_mesh_out,)`
- **`mtl_ind_out`** — Material index of each row of `mesh_out`; empty when `mtl_ind` is `None` or empty; int64;
  `(n_mesh_out,)`

## See also:
- [[triangle_mesh_aabb]] (bounding boxes of the sub-meshes)
- [[ray_triangle_intersect]], [[calc_diffraction_gain]] (take `mesh_out` and `sub_mesh_ind`)
MD!*/

py::tuple triangle_mesh_segmentation(const py::array_t<double> &mesh,
                                     arma::uword target_size,
                                     arma::uword vec_size,
                                     const py::handle &mtl_ind)
{
    const auto triangles_a = qd_python_numpy2arma_Mat<double>(mesh, true);
    const auto mtl_ind_a = qd_python_numpy2arma_Col<arma::uword>(mtl_ind, true, false, "mtl_ind");

    arma::mat mesh_out;
    arma::uvec mtl_ind_out;
    arma::u32_vec sub_mesh_ind, mesh_ind;

    arma::uvec *p_mtl_ind_out = mtl_ind_a.is_empty() ? nullptr : &mtl_ind_out;

    quadriga_lib::triangle_mesh_segmentation<double>(triangles_a, mesh_out, sub_mesh_ind,
                                                     target_size, vec_size,
                                                     mtl_ind_a, p_mtl_ind_out, &mesh_ind);

    return py::make_tuple(
        qd_python_copy2numpy(&mesh_out),
        qd_python_copy2numpy<unsigned, py::ssize_t>(&sub_mesh_ind),
        qd_python_copy2numpy<unsigned, py::ssize_t>(&mesh_ind),
        qd_python_copy2numpy<arma::uword, py::ssize_t>(&mtl_ind_out));
}
