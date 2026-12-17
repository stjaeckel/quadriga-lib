// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"

#include <cmath>
#include <stdexcept>

// Dot product of V and K, optionally divided by |V| |K| (unchanged if one of them has zero length)
template <typename dtype>
static inline dtype qd_dotp(dtype vx, dtype vy, dtype vz, // Vector V
                         dtype kx, dtype ky, dtype kz, // Vector K
                         bool normalize = false)
{
    dtype dot = vx * kx + vy * ky + vz * kz;

    if (normalize)
    {
        dtype v_mag = std::sqrt(vx * vx + vy * vy + vz * vz);
        dtype k_mag = std::sqrt(kx * kx + ky * ky + kz * kz);
        if (v_mag > 0 && k_mag > 0)
            dot /= (v_mag * k_mag);
    }

    return dot;
}

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# path_to_tube
Turn a path into a tube mesh for display

- The tube has a ring of `n_edges` corners around each used point of the path. Neighboring rings are joined by quads,
  and each quad is split into two triangles with outward normals. This shows the paths of [[coord2path]] in 3D
  viewers such as Blender.
- Rings closer than 2·`radius` would overlap, so the tube uses only the path points that lie at least that far from
  the previous point used; the end point is always used. A path whose points all lie within 2·`radius` of its start
  throws.
- Where the path turns back by more than 160°, an extra ring keeps the tube from cutting through itself.

## Declaration:
```
arma::Mat<dtype> quadriga_lib::path_to_tube(
    const arma::Mat<dtype> &path_coord,
    double radius = 1.0,
    arma::uword n_edges = 5,
    arma::Mat<dtype> *vert = nullptr,
    arma::umat *faces = nullptr);
```

## Inputs:
- **`path_coord`** — Points of the path in [m], one column per point (e.g. the `path_coord` output of [[coord2path]]);
  `[3, n_coord]`
- **`radius`** *(optional)* — Tube radius in [m], > 0
- **`n_edges`** *(optional)* — Corners of each ring, ≥ 3

## Outputs:
- **`vert`** *(optional)* — Ring corners in [m], one column each; `[3, n_ring·n_edges]` with `n_ring` the used points
  plus the extra rings
- **`faces`** *(optional)* — Quads as 4 0-based column indices into `vert`; `[4, n_quad]` with
  `n_quad = (n_used - 1)·n_edges`

## Returns:
- Triangle mesh; quad `i` gives the rows `2i` and `2i + 1`; `[2·n_quad, 9]`

## See also:
- [[obj_write]] (writes the mesh to a file)
MD!*/

// Convert paths to tubes
template <typename dtype>
arma::Mat<dtype> quadriga_lib::path_to_tube(const arma::Mat<dtype> &path_coord, double radius_in, arma::uword n_edges,
                                            arma::Mat<dtype> *vert_out, arma::umat *faces_out)
{
    const dtype radius = dtype(radius_in);
    qd_check_alias(vert_out, "vert", &path_coord);

    if (path_coord.n_rows != 3ULL)
        throw std::invalid_argument("Input 'path_coord' must have 3 rows containing x,y,z coordinates.");

    if (path_coord.n_cols < 2ULL)
        throw std::invalid_argument("Input 'path_coord' must have 2 or more columns.");

    if (!path_coord.is_finite())
        throw std::invalid_argument("Input 'path_coord' must contain only finite values.");

    double radius_d = (double)radius;
    if (!std::isfinite(radius_d) || radius_d <= 0.0)
        throw std::invalid_argument("Input 'radius' must be finite and larger than 0.");

    if (n_edges < 3ULL)
        throw std::invalid_argument("Input 'n_edges' must be at least 3.");

    // Points within 2 radii of the last kept point are merged into it, so a finely sampled path keeps its extent; the
    // end point is always kept and replaces the last kept point if it lies within 2 radii of it
    const arma::uword n_coord_in = path_coord.n_cols;
    const dtype *p_coord = path_coord.memptr();
    const double length_limit = 2.0 * radius_d;

    arma::mat path_coord_local(3ULL, n_coord_in, arma::fill::none);
    double *p_coord_local = path_coord_local.memptr();
    p_coord_local[0] = (double)p_coord[0], p_coord_local[1] = (double)p_coord[1], p_coord_local[2] = (double)p_coord[2];

    arma::uword n_coord = 1ULL; // Number of kept points
    for (arma::uword i = 1ULL; i < n_coord_in; ++i)
    {
        const double x = (double)p_coord[3ULL * i], y = (double)p_coord[3ULL * i + 1ULL], z = (double)p_coord[3ULL * i + 2ULL];
        double *last = &p_coord_local[3ULL * (n_coord - 1ULL)];
        const double dx = x - last[0], dy = y - last[1], dz = z - last[2];
        if (std::sqrt(dx * dx + dy * dy + dz * dz) > length_limit) // Keep
        {
            last += 3;
            ++n_coord;
        }
        else if (i != n_coord_in - 1ULL) // Merge
            continue;
        last[0] = x, last[1] = y, last[2] = z;
    }

    if (n_coord < 2ULL)
        throw std::invalid_argument("All points in 'path_coord' lie within 2 x 'radius' of the first point.");
    const arma::uword n_segments = n_coord - 1ULL;


    // At steep angles between path segments, the path is split and an additional ring of vertices is added
    // Count the splits first
    double angle_limit = 0.939692620785908; // cosd(20)
    arma::uword n_split = 0ULL;
    arma::uvec subseg_indices(n_segments, arma::fill::zeros);
    arma::uword *i_subseg = subseg_indices.memptr();
    for (arma::uword i_seg = 1ULL; i_seg < n_segments; ++i_seg)
    {
        // Vertices v0, v1, v2
        const double *v = &p_coord_local[3ULL * (i_seg - 1ULL)];

        double dx = v[0] - v[3], dy = v[1] - v[4], dz = v[2] - v[5]; // From v1 to v0
        double fx = v[6] - v[3], fy = v[7] - v[4], fz = v[8] - v[5]; // From v1 to v2

        // Calculate the angle between vectors "d" and "f"
        double cos_ang_df = qd_dotp(dx, dy, dz, fx, fy, fz, true);

        if (cos_ang_df > angle_limit)
            ++n_split;
        i_subseg[i_seg] = n_split;
    }

    arma::uword n_vert = (n_coord + n_split) * n_edges;
    arma::uword n_faces = (n_coord - 1ULL) * n_edges;

    arma::Mat<dtype> vert_local;
    arma::umat faces_local;
    arma::Mat<dtype> &vert = vert_out ? *vert_out : vert_local;
    arma::umat &faces = faces_out ? *faces_out : faces_local;
    vert.set_size(3ULL, n_vert);
    faces.set_size(4ULL, n_faces);

    dtype *p_vert = vert.memptr();
    arma::uword *p_face = faces.memptr();

    double x0 = 0.0, x1 = 0.0, x2 = 0.0;              // x of the points v0, v1, v2
    double y0 = 0.0, y1 = 0.0, y2 = 0.0;              // y of the points v0, v1, v2
    double z0 = 0.0, z1 = 0.0, z2 = 0.0;              // z of the points v0, v1, v2
    double dx = 0.0, dy = 0.0, dz = 0.0, len_d = 0.0; // Vector from v0 to v1
    double fx = 0.0, fy = 0.0, fz = 0.0, len_f = 0.0; // Vector from v1 to v2

    // Vector "u" is orthogonal to "d" and points to the first edge
    double ux = NAN, uy = NAN, uz = NAN;

    // Temporary storage for the vertices
    arma::mat orig(n_edges, 3ULL), dest(n_edges, 3ULL), fbs(n_edges, 3ULL);
    double *p_orig = orig.memptr();
    double *p_dest = dest.memptr();
    double *p_fbs = fbs.memptr();

    arma::uword i_vert = 0ULL; // Vertex counter
    for (arma::uword i_seg = 0ULL; i_seg < n_segments; ++i_seg)
    {
        // Vector "g" is orthogonal to "-d" and "f"
        double gx = NAN, gy = NAN, gz = NAN;

        // Segment and next segment are collinear (straight continuation or exact reversal): no bend plane
        bool collinear = false;

        // Vector "h" lies in between "-d" and "f"
        double hx = NAN, hy = NAN, hz = NAN;

        // The angle between vectors "-d" and "f"
        double ang_df = NAN;

        // Pointer to the coordinates
        const double *p_coord_seg = &p_coord_local[3ULL * i_seg];

        // Get start and end point of the current segment
        if (i_seg == 0ULL)
        {
            x0 = p_coord_seg[0], y0 = p_coord_seg[1], z0 = p_coord_seg[2]; // "v0"
            x1 = p_coord_seg[3], y1 = p_coord_seg[4], z1 = p_coord_seg[5]; // "v1"

            // Calculate "d"
            dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
            len_d = std::sqrt(dx * dx + dy * dy + dz * dz);
            double scl = 1.0 / len_d;
            dx *= scl, dy *= scl, dz *= scl;

            // Pick an arbitrary vector "u" that is orthogonal to "d"
            if (std::abs(dx) > 1.0e-6 || std::abs(dy) > 1.0e-6)
                ux = -dy, uy = dx, uz = 0.0;
            else
                ux = 0.0, uy = 1.0, uz = 0.0;
            scl = 1.0 / std::sqrt(ux * ux + uy * uy);
            ux *= scl, uy *= scl;
        }
        else // i_seg > 0
        {
            // Copy "v0", "v1" and "d" from the previous iteration
            x0 = x1, y0 = y1, z0 = z1;
            x1 = x2, y1 = y2, z1 = z2;
            dx = fx, dy = fy, dz = fz, len_d = len_f;
        }

        if (i_seg < n_segments - 1ULL)
        {
            x2 = p_coord_seg[6], y2 = p_coord_seg[7], z2 = p_coord_seg[8]; // "v2"

            // Calculate "f"
            fx = x2 - x1, fy = y2 - y1, fz = z2 - z1;
            len_f = std::sqrt(fx * fx + fy * fy + fz * fz);
            double scl = 1.0 / len_f;
            fx *= scl, fy *= scl, fz *= scl;

            // Calculate a normal-vector "g" that is orthogonal to "-d" and "f"
            // - For (nearly) collinear "d" and "f" the cross product vanishes and has no direction; "u" is then used,
            //   which is orthogonal to "d" (any normal works: the ring is carried over without rotation)
            qd_crossp(-dx, -dy, -dz, fx, fy, fz, &gx, &gy, &gz);
            double len_g = std::sqrt(gx * gx + gy * gy + gz * gz);
            collinear = !(len_g > 1.0e-10);
            if (collinear)
                gx = ux, gy = uy, gz = uz;
            else
            {
                double scl = 1.0 / len_g;
                gx *= scl, gy *= scl, gz *= scl;
            }

            // Calculate the angle between vectors "-d" and "f"
            ang_df = qd_dotp(-dx, -dy, -dz, fx, fy, fz, true);
            ang_df = std::acos(ang_df > 1.0 ? 1.0 : (ang_df < -1.0 ? -1.0 : ang_df));

            // Calculate vector "h" that lies in between "-d" and "f"
            qd_rotate_around_axis(-dx, -dy, -dz, gx, gy, gz, 0.5 * ang_df, &hx, &hy, &hz);
        }

        // Generate origin points for the edges by rotating "u" around "d"
        for (arma::uword i_edge = 0ULL; i_edge < n_edges; ++i_edge)
        {
            double ex = ux, ey = uy, ez = uz;
            if (i_edge != 0ULL)
            {
                double theta = (double)i_edge * 6.283185307179586 / (double)n_edges;
                qd_rotate_around_axis(ux, uy, uz, dx, dy, dz, theta, &ex, &ey, &ez);
            }

            // Scale by radius
            ex = ex * radius_d;
            ey = ey * radius_d;
            ez = ez * radius_d;

            // Update FBS by shifting to v1 (also for a straight continuation, where the ring is carried over)
            if (i_seg == n_segments - 1ULL || i_subseg[i_seg] != i_subseg[i_seg + 1ULL] || collinear)
            {
                p_fbs[i_edge] = ex + x1;
                p_fbs[i_edge + n_edges] = ey + y1;
                p_fbs[i_edge + 2ULL * n_edges] = ez + z1;
            }

            // Shift to v0
            ex += x0, ey += y0, ez += z0;

            // Write edge vertices to ray origin
            p_orig[i_edge] = ex;
            p_orig[i_edge + n_edges] = ey;
            p_orig[i_edge + 2ULL * n_edges] = ez;

            // For the first segment of a new sub-segment, these origin points are also the starting points of the tube
            if (i_seg == 0ULL || i_subseg[i_seg - 1ULL] != i_subseg[i_seg])
            {
                p_vert[i_vert] = (dtype)ex;
                p_vert[i_vert + 1ULL] = (dtype)ey;
                p_vert[i_vert + 2ULL] = (dtype)ez;
                i_vert += 3ULL;
            }
        }

        // Projection mode (not for a straight continuation: the bisecting plane is orthogonal to "d" there)
        if (i_seg < n_segments - 1ULL && i_subseg[i_seg] == i_subseg[i_seg + 1ULL] && !collinear)
        {
            // Generate destination points for the projection
            // - Minimum angle "ang_df" = 10 deg --> tand(80°) = 5.7
            double d = len_d + 5.7 * radius_d;
            for (arma::uword i_edge = 0ULL; i_edge < n_edges; ++i_edge)
            {
                p_dest[i_edge] = p_orig[i_edge] + d * dx;
                p_dest[i_edge + n_edges] = p_orig[i_edge + n_edges] + d * dy;
                p_dest[i_edge + 2ULL * n_edges] = p_orig[i_edge + 2ULL * n_edges] + d * dz;
            }

            // Build a projection plane (triangle) to calculate the destination points of the tube
            // - Triangle has an inner radius of "0.5 * radius"
            // - When hitting at an incident angle of 10°, we need to scale by at least 0.5 / sin(10°) = 2.9
            d = 20.0 * radius_d;
            arma::mat proj_plane = {d * gx + x1, d * gy + y1, d * gz + z1,
                                    d * (hx - gx) + x1, d * (hy - gy) + y1, d * (hz - gz) + z1,
                                    d * (-hx - gx) + x1, d * (-hy - gy) + y1, d * (-hz - gz) + z1};

            // Calculate intersection points with the plane
            quadriga_lib::ray_triangle_intersect(orig, dest, proj_plane, &fbs);
        }

        // Write FBS coordinates to output
        for (arma::uword i_edge = 0ULL; i_edge < n_edges; ++i_edge)
        {
            p_vert[i_vert] = (dtype)p_fbs[i_edge];
            p_vert[i_vert + 1ULL] = (dtype)p_fbs[i_edge + n_edges];
            p_vert[i_vert + 2ULL] = (dtype)p_fbs[i_edge + 2ULL * n_edges];
            i_vert += 3ULL;
        }

        // Update "u" for the next segment by rotating it around "-g"
        // - Collinear segments keep "u", which is orthogonal to the next segment as well
        if (!collinear)
        {
            ang_df = qd_dotp(dx, dy, dz, fx, fy, fz, true);
            ang_df = std::acos(ang_df > 1.0 ? 1.0 : (ang_df < -1.0 ? -1.0 : ang_df));
            qd_rotate_around_axis(ux, uy, uz, -gx, -gy, -gz, ang_df, &ux, &uy, &uz);
        }

        // Build face matrix
        for (arma::uword i_edge = 0ULL; i_edge < n_edges; ++i_edge)
        {
            arma::uword ind = 4ULL * (n_edges * i_seg + i_edge);
            arma::uword offset = i_subseg[i_seg] * n_edges;
            p_face[ind] = n_edges * i_seg + offset + i_edge;
            p_face[ind + 1ULL] = n_edges * i_seg + offset + (i_edge + 1ULL) % n_edges;
            p_face[ind + 2ULL] = n_edges * (i_seg + 1ULL) + offset + (i_edge + 1ULL) % n_edges;
            p_face[ind + 3ULL] = n_edges * (i_seg + 1ULL) + offset + i_edge;
        }
    }

    // Split each quad {a, b, c, d} into the triangles {a, b, c} and {a, c, d}; the edges run around the path in the
    // positive sense about its direction, so the normals point away from the path
    arma::Mat<dtype> mesh(2ULL * n_faces, 9ULL, arma::fill::none);
    const arma::uword n_tri = 2ULL * n_faces;
    dtype *p_mesh = mesh.memptr();
    const arma::uword corner[6] = {0ULL, 1ULL, 2ULL, 0ULL, 2ULL, 3ULL};
    for (arma::uword i_face = 0ULL; i_face < n_faces; ++i_face)
        for (arma::uword k = 0ULL; k < 2ULL; ++k)
        {
            const arma::uword i_tri = 2ULL * i_face + k;
            for (arma::uword v = 0ULL; v < 3ULL; ++v)
            {
                const dtype *src = &p_vert[3ULL * p_face[4ULL * i_face + corner[3ULL * k + v]]];
                p_mesh[i_tri + 3ULL * v * n_tri] = src[0];
                p_mesh[i_tri + (3ULL * v + 1ULL) * n_tri] = src[1];
                p_mesh[i_tri + (3ULL * v + 2ULL) * n_tri] = src[2];
            }
        }
    return mesh;
}

template arma::Mat<float> quadriga_lib::path_to_tube(const arma::Mat<float> &path_coord, double radius, arma::uword n_edges,
                                                     arma::Mat<float> *vert, arma::umat *faces);

template arma::Mat<double> quadriga_lib::path_to_tube(const arma::Mat<double> &path_coord, double radius, arma::uword n_edges,
                                                      arma::Mat<double> *vert, arma::umat *faces);
