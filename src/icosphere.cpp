// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# icosphere
Build a triangle mesh of a sphere from a subdivided icosahedron

- The icosphere has `20·n_div²` faces of nearly equal size, with all corners on the sphere, so its faces sample all
  directions almost uniformly.
- Its faces can also serve as ray tubes that cover all directions, as [[ray_init]] uses them. The optional outputs give
  the face centers as ray origins, the corners of the wavefront and the directions of the corner rays.

## Declaration:
```
arma::Mat<dtype> quadriga_lib::icosphere(
    arma::uword n_div = 1,
    double radius = 1.0,
    const flag_list &flags = {},
    arma::Mat<dtype> *center = nullptr,
    arma::Col<dtype> *length = nullptr,
    arma::Mat<dtype> *trivec = nullptr,
    arma::Mat<dtype> *tridir = nullptr);
```

## Inputs:
- **`n_div`** *(optional)* — Subdivisions per edge of the icosahedron
- **`radius`** *(optional)* — Radius in [m], > 0
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"xyz"`: `tridir` as Cartesian vectors; without it, as azimuth and elevation

## Outputs:
- **`center`** *(optional)* — Face centers in [m]; `[n_face, 3]`
- **`length`** *(optional)* — Distance of each face center from the sphere center in [m]; `[n_face]`
- **`trivec`** *(optional)* — Corners of each face relative to its center in [m]; `[n_face, 9]`
- **`tridir`** *(optional)* — Directions of the three corner rays, {az, el} in [rad] per corner, or {x, y, z} with
  `"xyz"`; `[n_face, 6]` or `[n_face, 9]`

## Returns:
- Triangle mesh with outward normals; `[n_face, 9]` with `n_face = 20·n_div²`

## See also:
- [[cube]], [[plane]] (other bodies)
- [[ray_point_intersect]] (takes the ray tubes)
MD!*/

// Construct a geodesic polyhedron (icosphere), a convex polyhedron made from triangles
template <typename dtype>
arma::Mat<dtype> quadriga_lib::icosphere(arma::uword n_div, double radius_in, const flag_list &flags, arma::Mat<dtype> *center,
                                         arma::Col<dtype> *length, arma::Mat<dtype> *trivec, arma::Mat<dtype> *tridir)
{
    flags.check({"xyz"});
    const bool direction_xyz = flags.has("xyz");
    const dtype radius = dtype(radius_in);
    if (n_div == 0)
        throw std::invalid_argument("Input 'n_div' cannot be 0.");

    if (!std::isfinite(radius) || radius <= dtype(0.0))
        throw std::invalid_argument("Input 'radius' must be a finite positive number.");

    // The largest output, 20 * n_div^2 faces with 9 values each, must fit into 64 bits
    const arma::uword uword_max = std::numeric_limits<arma::uword>::max();
    if (n_div > uword_max / n_div || n_div * n_div > uword_max / 180)
        throw std::invalid_argument("Input 'n_div' is too large.");

    arma::uword n_faces = n_div * n_div * 20;

    // Set sizes
    qd_check_alias_list<arma::Mat<dtype>>({center, length, trivec, tridir}, {"center", "length", "trivec", "tridir"});

    arma::Mat<dtype> mesh(n_faces, 9, arma::fill::none);

    if (center != nullptr)
        center->set_size(n_faces, 3);

    if (length != nullptr)
        length->set_size(n_faces);

    if (trivec != nullptr)
        trivec->set_size(n_faces, 9);

    int calc_directions = (tridir == nullptr) ? 0 : (direction_xyz ? 2 : 1);
    if (tridir != nullptr)
        tridir->set_size(n_faces, direction_xyz ? 9 : 6);

    // Vertex coordinates of a regular icosahedron
    double r = (double)radius, p = 1.618033988749895 * r, z = 0.0;
    double val[180] = {z, z, z, z, z, z, z, z, -p, -p, p, p, -r, -r, r, z, z, z, z, z,
                       r, r, r, r, r, -r, -r, -r, z, z, z, z, -p, -p, -p, r, r, r, r, r,
                       p, p, p, p, p, p, p, p, r, r, r, r, z, z, z, -p, -p, -p, -p, -p,
                       z, -p, p, -r, r, r, -r, -p, -r, -p, r, p, -p, z, z, -r, -p, z, p, r,
                       -r, z, z, p, p, -p, -p, z, p, z, -p, z, z, -r, -r, p, z, -r, z, p,
                       p, r, r, z, z, z, z, r, z, -r, z, -r, -r, -p, -p, z, -r, -p, -r, z,
                       p, z, r, -p, -r, p, r, -r, -p, -r, p, r, z, r, p, r, -r, -p, z, p,
                       z, -r, p, z, p, z, -p, -p, z, -p, z, p, -r, -p, z, p, p, z, -r, z,
                       r, p, z, r, z, r, z, z, -r, z, -r, z, -p, z, -r, z, z, -r, -p, -r};

    // Rotate x and y-coordinates slightly to avoid artifacts in regular grids
    constexpr double si = 0.0078329; // ~ 0.45 degree
    constexpr double co = 0.999969322368236;
    for (size_t n = 0; n < 20; ++n)
    {
        double tmp = val[n];
        val[n] = co * tmp - si * val[n + 20];
        val[n + 20] = si * tmp + co * val[n + 20];
        tmp = val[n + 60];
        val[n + 60] = co * tmp - si * val[n + 80];
        val[n + 80] = si * tmp + co * val[n + 80];
        tmp = val[n + 120];
        val[n + 120] = co * tmp - si * val[n + 140];
        val[n + 140] = si * tmp + co * val[n + 140];
    }

    // Convert to armadillo matrix
    arma::Mat<double> icosahedron = arma::Mat<double>(val, 20, 9, false, true);

    // Subdivide faces of the icosahedron
    arma::Mat<double> icosphere = quadriga_lib::subdivide_triangles(icosahedron, n_div);

    double *p_icosphere = icosphere.memptr();
    dtype *p_mesh = mesh.memptr();
    dtype *p_center = (center == nullptr) ? nullptr : center->memptr();
    dtype *p_length = (length == nullptr) ? nullptr : length->memptr();
    dtype *p_trivec = (trivec == nullptr) ? nullptr : trivec->memptr();
    dtype *p_direction = calc_directions ? tridir->memptr() : nullptr;

    // Process all faces
    double ri = 1.0 / r;
    for (arma::uword n = 0; n < n_faces; ++n)
    {
        // Project the three vertices onto the sphere
        for (arma::uword k = 0; k < 9; k += 3)
        {
            double *v = &p_icosphere[n + k * n_faces];
            double tmp = r / std::sqrt(v[0] * v[0] + v[n_faces] * v[n_faces] + v[2 * n_faces] * v[2 * n_faces]);
            v[0] *= tmp, v[n_faces] *= tmp, v[2 * n_faces] *= tmp;
        }

        // Absolute vertex coordinates
        for (arma::uword m = 0; m < 9; ++m)
            p_mesh[n + m * n_faces] = dtype(p_icosphere[n + m * n_faces]);

        if (calc_directions == 1) // Spherical
        {
            for (arma::uword k = 0; k < 3; ++k)
            {
                const double *v = &p_icosphere[n + 3 * k * n_faces];
                double tmp = v[2 * n_faces] * ri;
                tmp = (tmp > 1.0) ? 1.0 : (tmp < -1.0 ? -1.0 : tmp);
                p_direction[n + 2 * k * n_faces] = (dtype)std::atan2(v[n_faces], v[0]);
                p_direction[n + (2 * k + 1) * n_faces] = (dtype)std::asin(tmp);
            }
        }
        else if (calc_directions == 2) // Cartesian
        {
            for (arma::uword m = 0; m < 9; ++m)
                p_direction[n + m * n_faces] = dtype(p_icosphere[n + m * n_faces] * ri);
        }

        // Calculate normal vector of the plane that is formed by the 3 vertices
        double Ux = p_icosphere[n + 3 * n_faces] - p_icosphere[n],
               Uy = p_icosphere[n + 4 * n_faces] - p_icosphere[n + n_faces],
               Uz = p_icosphere[n + 5 * n_faces] - p_icosphere[n + 2 * n_faces];

        double Vx = p_icosphere[n + 6 * n_faces] - p_icosphere[n],
               Vy = p_icosphere[n + 7 * n_faces] - p_icosphere[n + n_faces],
               Vz = p_icosphere[n + 8 * n_faces] - p_icosphere[n + 2 * n_faces];

        double Nx, Ny, Nz;
        qd_crossp(Ux, Uy, Uz, Vx, Vy, Vz, &Nx, &Ny, &Nz, true);

        // Distance from origin to plane
        double tmp = (p_icosphere[n] * Nx + p_icosphere[n + n_faces] * Ny + p_icosphere[n + 2 * n_faces] * Nz);

        // Origin projection onto face plane, rounded to dtype
        const dtype cx = dtype(tmp * Nx), cy = dtype(tmp * Ny), cz = dtype(tmp * Nz);
        if (p_center != nullptr)
            p_center[n] = cx, p_center[n + n_faces] = cy, p_center[n + 2 * n_faces] = cz;

        if (p_length != nullptr)
            p_length[n] = (dtype)std::abs(tmp);

        // Calculate vectors pointing from the face center to the triangle vertices
        if (p_trivec != nullptr)
        {
            const double c[3] = {(double)cx, (double)cy, (double)cz};
            for (arma::uword m = 0; m < 9; ++m)
                p_trivec[n + m * n_faces] = dtype(p_icosphere[n + m * n_faces] - c[m % 3]);
        }
    }

    return mesh;
}

template arma::Mat<float> quadriga_lib::icosphere(arma::uword n_div, double radius, const flag_list &flags, arma::Mat<float> *center,
                                                  arma::Col<float> *length, arma::Mat<float> *trivec, arma::Mat<float> *tridir);

template arma::Mat<double> quadriga_lib::icosphere(arma::uword n_div, double radius, const flag_list &flags, arma::Mat<double> *center,
                                                   arma::Col<double> *length, arma::Mat<double> *trivec, arma::Mat<double> *tridir);
