// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"

#include <cstring>

// Scales data[0 .. N-1] by 'scalar'
template <typename dtype>
static inline void qd_multiply_scalar(dtype scalar, dtype *data, size_t N)
{
    for (size_t i = 0; i < N; ++i)
        data[i] *= scalar;
}

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# point_inside_mesh
Test whether points lie inside the objects of a mesh

- Four rays are cast from each point. A point is inside when one of its rays first hits a face from the back side. With
  `obj_ind`, the function returns the object that contains each point.
- The objects must be closed and have outward normals; [[mesh_check]] finds objects that are not. Remove open faces from
  the mesh before the call, also the sheets of the ray tracer (`thk` > 0): points behind them count as inside.
- With `distance` > 0, points close to a face also count as inside. This test casts more rays, in the directions of an
  [[icosphere]], takes longer, and can miss points near thin or small objects.

## Declaration:
```
arma::uvec quadriga_lib::point_inside_mesh(
    const arma::Mat<dtype> &points,
    const arma::Mat<dtype> &mesh,
    const arma::uvec &obj_ind = {},
    double distance = 0.0);
```

## Inputs:
- **`points`** — Points in m; `[n_points, 3]`
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`obj_ind`** *(optional)* — Object of each face, 0-based (e.g. from [[obj_read]]); `[n_mesh]`
- **`distance`** *(optional)* — Distance to a face in m below which a point counts as inside, 0 to 20

## Returns:
- 0 for a point outside; for a point inside 1, or with `obj_ind` the object index plus 1; `[n_points]`
MD!*/

template <typename dtype>
arma::uvec quadriga_lib::point_inside_mesh(const arma::Mat<dtype> &points,
                                           const arma::Mat<dtype> &mesh,
                                           const arma::uvec &obj_ind,
                                           double distance_in)
{
    const dtype distance = dtype(distance_in);
    if (points.n_cols != 3)
        throw std::invalid_argument("Input 'points' must have 3 columns.");

    if (mesh.n_cols != 9)
        throw std::invalid_argument("Input 'mesh' must have 9 columns containing x,y,z coordinates of 3 vertices.");

    if (obj_ind.n_elem != 0 && obj_ind.n_elem != mesh.n_rows)
        throw std::invalid_argument("Number of elements in 'obj_ind' does not match number of rows in 'mesh'.");

    if (!(distance >= 0.0 && distance <= 20.0)) // Also rejects NaN
        throw std::invalid_argument("Input 'distance' must be between 0 and 20 m.");

    if (points.n_rows == 0)
        return arma::uvec();

    arma::uword n_points = points.n_rows;
    arma::uword n_mesh = mesh.n_rows;

    // Generate 4 rays for "inside" detection [x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3 ]
    dtype dir[12] = {dtype(1.0), dtype(-0.5), dtype(-0.25), dtype(-0.25), dtype(0.0), dtype(0.866), dtype(-0.433), dtype(-0.433), dtype(0.0), dtype(0.0), dtype(0.866), dtype(-0.866)};
    qd_rotate_inplace<dtype>(0.1745f, 0.3491f, 0.5236f, dir, 4, true);
    qd_multiply_scalar<dtype>(1000.0f, dir, 12);
    arma::uword n_cast = 4;

    // Generate additional rays for distance check
    arma::Mat<dtype> direction;
    if (distance > 0.0)
    {
        arma::Mat<dtype> tmp;
        auto n_div = (arma::uword)std::ceil(distance) + 1;
        quadriga_lib::icosphere<dtype>(n_div, 1000.0, {}, &tmp); // face centers
        n_cast += tmp.n_rows;

        direction.set_size(n_cast, 3);
        size_t n_bytes = 4 * sizeof(dtype);
        std::memcpy(direction.colptr(0), dir, n_bytes);
        std::memcpy(direction.colptr(1), &dir[4], n_bytes);
        std::memcpy(direction.colptr(2), &dir[8], n_bytes);

        n_bytes = tmp.n_rows * sizeof(dtype);
        std::memcpy(direction.colptr(0) + 4, tmp.colptr(0), n_bytes);
        std::memcpy(direction.colptr(1) + 4, tmp.colptr(1), n_bytes);
        std::memcpy(direction.colptr(2) + 4, tmp.colptr(2), n_bytes);
    }

    // Generate ray origin and destination points
    arma::Mat<dtype> orig(n_points * n_cast, 3, arma::fill::none);
    arma::Mat<dtype> dest(n_points * n_cast, 3, arma::fill::none);
    dtype *p_orig = orig.memptr();
    dtype *p_dest = dest.memptr();

    qd_repeat_sequence(points.memptr(), n_points * 3, n_cast, 1, p_orig);

    if (direction.n_elem != 0)
    {
        qd_repeat_sequence(direction.colptr(0), n_cast, 1, n_points, dest.colptr(0));
        qd_repeat_sequence(direction.colptr(1), n_cast, 1, n_points, dest.colptr(1));
        qd_repeat_sequence(direction.colptr(2), n_cast, 1, n_points, dest.colptr(2));

        dtype scale = distance * dtype(0.001);
        for (arma::uword i = 0; i < orig.n_elem; ++i)
        {
            dtype orig_tmp = (i % n_cast < 4) ? p_orig[i] : p_dest[i] * scale + p_orig[i];
            p_dest[i] += p_orig[i];
            p_orig[i] = orig_tmp;
        }
    }
    else
    {
        qd_repeat_sequence(dir, n_cast, 1, n_points, dest.colptr(0));
        qd_repeat_sequence(&dir[4], n_cast, 1, n_points, dest.colptr(1));
        qd_repeat_sequence(&dir[8], n_cast, 1, n_points, dest.colptr(2));

        for (arma::uword i = 0; i < orig.n_elem; ++i)
            p_dest[i] += p_orig[i];
    }

    // Sub-meshes with bounding boxes for the intersection test
    arma::Mat<dtype> meshR;
    arma::u32_vec sub_mesh_ind(1);
    size_t target_size = 10 * (size_t)std::ceil(std::sqrt((double)n_mesh));
    target_size = (target_size < 1024) ? 1024 : target_size;

    // Carry obj_ind through the reordering/padding so fbs_ind (into meshR) maps correctly.
    arma::uvec obj_ind_R;
    bool have_obj = (obj_ind.n_elem != 0);
    quadriga_lib::triangle_mesh_segmentation(mesh, meshR, sub_mesh_ind, target_size, 8,
                                             obj_ind, have_obj ? &obj_ind_R : nullptr);

    // Calculate intersections
    arma::Mat<dtype> fbs, sbs;
    arma::u32_vec n_interact, fbs_ind, sbs_ind;
    ray_triangle_intersect(orig, dest, meshR, &fbs, &sbs, &n_interact, &fbs_ind, &sbs_ind, sub_mesh_ind);

    // Calculate the incidence angles
    arma::Col<dtype> fbs_angle, thickness;
    quadriga_lib::ray_mesh_interact<dtype>(0, 1.0e9, &orig, &dest, &meshR,
                                           nullptr, nullptr,                   // mtl_ind, mtl_prop
                                           &fbs_ind, &sbs_ind,                 // fbs_ind, sbs_ind
                                           "compact",                          // Compact output
                                           nullptr, nullptr,                   // trivec, tridir
                                           nullptr, nullptr, nullptr, nullptr, // origN, destN, fbsN, sbsN
                                           nullptr, nullptr,                   // gainN, polmatN
                                           nullptr, nullptr,                   // trivecN, tridirN
                                           &fbs_angle, &thickness);            // fbs_angle, thickness

    // Check inside condition
    arma::uvec result(n_points, arma::fill::zeros);
    arma::uword *p_out = result.memptr();
    unsigned *p_fbs_ind = fbs_ind.memptr();
    const arma::uword *p_obj_R = have_obj ? obj_ind_R.memptr() : nullptr;
    dtype *p_fbs_angle = fbs_angle.memptr();
    dtype *p_thickness = thickness.memptr();

    arma::uword n_ang = fbs_angle.n_elem;
    arma::uword i_ang = 0;
    for (arma::uword i_point = 0; i_point < n_points; ++i_point)
        for (arma::uword i_cast = 0; i_cast < n_cast; ++i_cast)
        {
            arma::uword i_ray = i_point * n_cast + i_cast;
            if (p_fbs_ind[i_ray] == 0) // No interaction with the mesh
                continue;
            if (i_ang >= n_ang) // safety: angle/thickness arrays are compacted to hits
                break;
            if (p_out[i_point] == 0 && (p_fbs_angle[i_ang] < 0.0 || p_thickness[i_ang] < 0.001))
            {
                if (p_obj_R)
                    p_out[i_point] = p_obj_R[p_fbs_ind[i_ray] - 1] + 1;
                else
                    p_out[i_point] = 1;
            }
            ++i_ang;
        }
    return result;
}

template arma::uvec quadriga_lib::point_inside_mesh(const arma::Mat<float> &points,
                                                    const arma::Mat<float> &mesh,
                                                    const arma::uvec &obj_ind,
                                                    double distance);

template arma::uvec quadriga_lib::point_inside_mesh(const arma::Mat<double> &points,
                                                    const arma::Mat<double> &mesh,
                                                    const arma::uvec &obj_ind,
                                                    double distance);