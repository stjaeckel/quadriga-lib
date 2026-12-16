// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_lib.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"
#include "quadriga_lib_generic_functions.hpp"

#if BUILD_WITH_AVX2
#include "quadriga_lib_avx2_functions.hpp"
#endif

#if BUILD_WITH_CUDA
#include "quadriga_lib_cuda_functions.hpp"
#endif

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# ray_point_intersect
Calculate intersections of ray beams with points in 3D space

- Models rays as volumetric beams defined by a triangular wavefront that diverges from the origin, enabling energy spread simulation.
- Reports, for each point, the list of 0-based ray indices whose beam intersects that point.
- The primary output is a flat CSR pair (`hit_ind`, `hit_offset`); the ray indices of point `i` are `hit_ind[hit_offset[i] .. hit_offset[i+1]-1]`.
- All outputs are optional and are only computed when a non-NULL pointer is passed.
- All internal computations use single precision; with `double` input, coordinates are taken relative to the
  median of the points before rounding, so the precision depends on the size of the scene, not on its distance from
  the coordinate origin (e.g. UTM coordinates)

## Declaration:
```
void quadriga_lib::ray_point_intersect(
    const arma::Mat<dtype> &points,
    const arma::Mat<dtype> &orig,
    const arma::Mat<dtype> &trivec,
    const arma::Mat<dtype> &tridir,
    std::vector<unsigned> *hit_ind = nullptr,
    arma::u32_vec *hit_offset = nullptr,
    arma::u32_vec *hit_count = nullptr,
    std::vector<arma::u32_vec> *hits_per_point = nullptr,
    const arma::u32_vec &sub_cloud_ind = arma::u32_vec(),
    int use_kernel = 0,
    int gpu_id = 0);
```

## Inputs:
- **`points`** — 3D point cloud coordinates; `[n_points, 3]`
- **`orig`** — Ray origin positions in global Cartesian coordinates; `[n_ray, 3]`
- **`trivec`** — Vectors from ray origin center to triangular wavefront vertices, order `[v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z]`; `[n_ray, 9]`
- **`tridir`** — Direction vectors of the three vertex-rays in Cartesian coordinates (need not be normalized), order `[d1x, d1y, d1z, d2x, d2y, d2z, d3x, d3y, d3z]`; `[n_ray, 9]`
- **`sub_cloud_ind`** *(optional)* — Segment boundary indices for the point cloud (see [[point_cloud_segmentation]]); sub-clouds
  need not be aligned to the SIMD vector size (padding with `vec_size` is optional and only improves speed); `[n_sub]`
- **`use_kernel`** *(optional)* — Compute kernel selector; throws if unavailable and for other values:
  - 0 = auto: CUDA for large problems (`n_points >= 1e4` and `n_points * n_ray >= 1e8`) when CUDA is available and
    can take the sub-clouds, else AVX2, else GENERIC
  - 1 = GENERIC, 2 = AVX2, 3 = CUDA (at most 65535 sub-clouds)
- **`gpu_id`** *(optional)* — CUDA device ID; ignored when not using CUDA

## Outputs:
- **`hit_ind`** *(optional)* — Flat list of 0-based ray indices, grouped by point; written by the compute kernel without an intermediate copy; `[n_hit]`
- **`hit_offset`** *(optional)* — Start of each point's block within `hit_ind`, last element is `n_hit`; `[n_points + 1]`
- **`hit_count`** *(optional)* — Number of rays intersecting each point, equals `hit_offset[i+1] - hit_offset[i]`; `[n_points]`
- **`hits_per_point`** *(optional)* — Per-point list of 0-based ray indices; allocates one `arma::u32_vec` per non-empty point, so only request it when the split form is actually needed; `[n_points]`

## See also:
- [[icosphere]] (generate ray beams)
- [[point_cloud_segmentation]] (generate sub-cloud index)
- [[subdivide_rays]] (subdivide beams into sub-beams)
- [[ray_triangle_intersect]] (ray–triangle intersection)
- [[ray_mesh_interact]] (beam–mesh interaction)
MD!*/

template <typename dtype>
void quadriga_lib::ray_point_intersect(const arma::Mat<dtype> &points,
                                       const arma::Mat<dtype> &orig,
                                       const arma::Mat<dtype> &trivec,
                                       const arma::Mat<dtype> &tridir,
                                       std::vector<unsigned> *hit_ind,
                                       arma::u32_vec *hit_offset,
                                       arma::u32_vec *hit_count,
                                       std::vector<arma::u32_vec> *hits_per_point,
                                       const arma::u32_vec &sub_cloud_ind,
                                       int use_kernel, int gpu_id)
{
    // Suppress unused-parameter warning when CUDA support is disabled at compile time
#if !BUILD_WITH_CUDA
    (void)gpu_id;
#endif

    // Input validation
    if (points.n_elem == 0)
        throw std::invalid_argument("Input 'points' cannot be empty.");
    if (orig.n_elem == 0)
        throw std::invalid_argument("Input 'orig' cannot be empty.");

    if (points.n_cols != 3)
        throw std::invalid_argument("Input 'points' must have 3 columns containing x,y,z coordinates.");
    if (orig.n_cols != 3)
        throw std::invalid_argument("Input 'orig' must have 3 columns containing x,y,z coordinates.");
    if (trivec.n_cols != 9)
        throw std::invalid_argument("Input 'trivec' must have 9 columns containing x,y,z coordinates of ray tube vertices.");
    if (tridir.n_cols != 9)
        throw std::invalid_argument("Input 'tridir' must have 9 columns containing ray directions in Cartesian format.");

    size_t n_ray_t = orig.n_rows;
    size_t n_point_t = (size_t)points.n_rows;
    int n_ray_i = (int)n_ray_t;
    long long n_point_l = (long long)n_point_t;

    // Bound check
    if (n_point_t >= INT32_MAX)
        throw std::invalid_argument("Input 'points' has too many rows; the limit is 2147483646.");
    if (n_ray_t >= INT32_MAX)
        throw std::invalid_argument("Input 'orig' has too many rows; the limit is 2147483646.");

    if (trivec.n_rows != n_ray_t)
        throw std::invalid_argument("Number of rows in 'orig' and 'trivec' do not match.");
    if (tridir.n_rows != n_ray_t)
        throw std::invalid_argument("Number of rows in 'orig' and 'tridir' do not match.");
    qd_check_alias(hit_offset, "hit_offset", &sub_cloud_ind);
    qd_check_alias(hit_count, "hit_count", &sub_cloud_ind);
    qd_check_alias_outputs(hit_offset, "hit_offset", hit_count, "hit_count");
    if (hits_per_point != nullptr)
        for (const auto &h : *hits_per_point)
            qd_check_alias(&h, "hits_per_point", &sub_cloud_ind);

    // Sub-cloud indices; without them the point cloud is one sub-cloud
    size_t n_sub_t = (size_t)qd_check_sub_ind(sub_cloud_ind, n_point_t, "sub_cloud_ind", "point");
    const unsigned first_point = 0;
    const unsigned *p_sub = (n_sub_t == 0) ? &first_point : sub_cloud_ind.memptr();
    n_sub_t = (n_sub_t == 0) ? 1 : n_sub_t;

    // Auto selection: CUDA has a fixed cost of 2.5 to 30 ms per call and pays off only for many points and beams.
    // Measured with float input on a Ryzen 9 5950X (32 threads, AVX2) and an RTX 2070 Super: icosphere beams from one
    // origin (20 to 1e5 beams), 500 to 1e6 points (randn * 30 m, segmented with the point_cloud_segmentation
    // defaults), load average 6 to 23. From n_point * n_ray = 1e8 with at least 1e4 points CUDA took 0.23 to 0.58 of
    // the AVX2 time (980 beams with 2e5 points: about the same); below, AVX2 was faster in 10 of 15 cases (up to 44
    // times), CUDA in 20 beams with 1e6 points (CUDA / AVX2 = 0.63), 9680 beams with 1e4 points (0.77) and three
    // cases of a few ms whose AVX2 times were raised by a CPU start-up effect of the timed processes.
    const bool cuda_faster = n_point_t >= 10000 && (double)n_point_t * (double)n_ray_t >= 1.0e8;
    const int kernel = qd_kernel_auto_cuda(use_kernel, n_sub_t, cuda_faster);

#if BUILD_WITH_AVX2
    const size_t vec_size = (kernel == 2) ? qd_avx2_vec_size : 1;
#else
    const size_t vec_size = 1;
#endif

    // Reference point: per axis, the median of the finite coordinates of up to about 1024 points spread over the
    // cloud (a few far-away points do not move it). Points and beam vertices are rounded to float relative to it, so
    // that their precision depends on the size of the scene and not on its distance from the coordinate origin (e.g.
    // UTM coordinates).
    dtype ref[3] = {(dtype)0.0, (dtype)0.0, (dtype)0.0};
    {
        const size_t stride = n_point_t / 1024 + 1;
        std::vector<dtype> sample;
        sample.reserve(n_point_t / stride + 1);
        for (int k = 0; k < 3; ++k)
        {
            const dtype *p = points.colptr(k);
            sample.clear();
            for (size_t i_point = 0; i_point < n_point_t; i_point += stride)
                if (std::isfinite(p[i_point]))
                    sample.push_back(p[i_point]);
            if (!sample.empty())
            {
                auto mid = sample.begin() + sample.size() / 2;
                std::nth_element(sample.begin(), mid, sample.end());
                ref[k] = *mid;
            }
        }
    }

    // Prepare ray data
    auto trivecA = arma::fmat(n_ray_t, 9, arma::fill::none); // Vertex origins, relative to the reference point
    auto normalA = arma::fmat(n_ray_t, 3, arma::fill::none); // Normal vector
    auto dirA = arma::fmat(n_ray_t, 9, arma::fill::none);    // Vertex directions (Cartesian)
    auto invDotA = arma::fmat(n_ray_t, 3, arma::fill::none); // 1 / dot(direction, normal) per vertex
    {
        const dtype *p_orig = orig.memptr();
        const dtype *p_trivec = trivec.memptr();
        const dtype *p_tridir = tridir.memptr();

        float *p_trivecA = trivecA.memptr();
        float *p_normalA = normalA.memptr();
        float *p_dirA = dirA.memptr();
        float *p_invDotA = invDotA.memptr();

#pragma omp parallel for if (n_ray_i >= 8192) num_threads(qd_omp_threads())
        for (int i_ray = 0; i_ray < n_ray_i; ++i_ray)
        {
            // Load origin, relative to the reference point
            dtype Nx = p_orig[i_ray] - ref[0],
                  Ny = p_orig[i_ray + n_ray_i] - ref[1],
                  Nz = p_orig[i_ray + 2 * n_ray_i] - ref[2];

            // Load first vertex
            dtype Vx = p_trivec[i_ray],
                  Vy = p_trivec[i_ray + n_ray_i],
                  Vz = p_trivec[i_ray + 2 * n_ray_i];

            // Calculate first vertex location, relative to the reference point
            p_trivecA[i_ray] = float(Nx + Vx);
            p_trivecA[i_ray + n_ray_i] = float(Ny + Vy);
            p_trivecA[i_ray + 2 * n_ray_i] = float(Nz + Vz);

            // Load second vertex
            dtype Ux = p_trivec[i_ray + 3 * n_ray_i],
                  Uy = p_trivec[i_ray + 4 * n_ray_i],
                  Uz = p_trivec[i_ray + 5 * n_ray_i];

            // Calculate second vertex location, relative to the reference point
            p_trivecA[i_ray + 3 * n_ray_i] = float(Nx + Ux);
            p_trivecA[i_ray + 4 * n_ray_i] = float(Ny + Uy);
            p_trivecA[i_ray + 5 * n_ray_i] = float(Nz + Uz);

            // Calculate edge from first to second vertex
            Ux -= Vx, Uy -= Vy, Uz -= Vz;

            // Process third vertex
            dtype tmp = p_trivec[i_ray + 6 * n_ray_i];
            p_trivecA[i_ray + 6 * n_ray_i] = float(Nx + tmp);
            Vx = tmp - Vx;

            tmp = p_trivec[i_ray + 7 * n_ray_i];
            p_trivecA[i_ray + 7 * n_ray_i] = float(Ny + tmp);
            Vy = tmp - Vy;

            tmp = p_trivec[i_ray + 8 * n_ray_i];
            p_trivecA[i_ray + 8 * n_ray_i] = float(Nz + tmp);
            Vz = tmp - Vz;

            // Normal vector
            qd_crossp(Ux, Uy, Uz, Vx, Vy, Vz, &Nx, &Ny, &Nz);
            p_normalA[i_ray] = float(Nx);
            p_normalA[i_ray + n_ray_i] = float(Ny);
            p_normalA[i_ray + 2 * n_ray_i] = float(Nz);

            // Vertex directions, normalized if needed, and the inverse dot product with the normal vector
            for (int k = 0; k < 3; ++k)
            {
                const int o = i_ray + 3 * k * n_ray_i;
                Vx = p_tridir[o], Vy = p_tridir[o + n_ray_i], Vz = p_tridir[o + 2 * n_ray_i];

                tmp = Vx * Vx + Vy * Vy + Vz * Vz;
                if (std::abs(tmp - (dtype)1.0) > (dtype)2e-7)
                    tmp = std::sqrt((dtype)1.0 / tmp), Vx *= tmp, Vy *= tmp, Vz *= tmp;

                p_dirA[o] = float(Vx);
                p_dirA[o + n_ray_i] = float(Vy);
                p_dirA[o + 2 * n_ray_i] = float(Vz);

                tmp = Vx * Nx + Vy * Ny + Vz * Nz;
                p_invDotA[i_ray + k * n_ray_i] = float((dtype)1.0 / tmp);
            }
        }
    }

    // The AVX2 kernel reads the points of a sub-cloud in blocks of vec_size starting at the first point of the
    // sub-cloud, so the last block may reach up to vec_size - 1 points past the end of the point list
    size_t n_point_s = n_point_t + vec_size - 1;
    size_t n_sub_s = (n_sub_t % vec_size == 0) ? n_sub_t : vec_size * (n_sub_t / vec_size + 1);

    // Point data in SoA layout
    arma::fvec Px_vec(n_point_s, arma::fill::none), Py_vec(n_point_s, arma::fill::none), Pz_vec(n_point_s, arma::fill::none);
    float *Px = Px_vec.memptr(), *Py = Py_vec.memptr(), *Pz = Pz_vec.memptr();

    // AABB data per sub-cloud
    arma::fvec Xmin_vec(n_sub_s, arma::fill::none), Xmax_vec(n_sub_s, arma::fill::none);
    arma::fvec Ymin_vec(n_sub_s, arma::fill::none), Ymax_vec(n_sub_s, arma::fill::none);
    arma::fvec Zmin_vec(n_sub_s, arma::fill::none), Zmax_vec(n_sub_s, arma::fill::none);
    float *Xmin = Xmin_vec.memptr(), *Xmax = Xmax_vec.memptr();
    float *Ymin = Ymin_vec.memptr(), *Ymax = Ymax_vec.memptr();
    float *Zmin = Zmin_vec.memptr(), *Zmax = Zmax_vec.memptr();

    // Convert points to float relative to the reference point and compute the bounding box of each sub-cloud
    const dtype *p_points = points.memptr();

    // Set parameters for the first AABB
    size_t i_sub = 0, i_next = (n_sub_t == 1) ? n_point_t - 1 : (size_t)p_sub[1] - 1;
    float x_min = INFINITY, x_max = -INFINITY,
          y_min = INFINITY, y_max = -INFINITY,
          z_min = INFINITY, z_max = -INFINITY;

    for (size_t i_point = 0; i_point < n_point_t; ++i_point)
    {
        dtype x = p_points[i_point] - ref[0],
              y = p_points[i_point + n_point_t] - ref[1],
              z = p_points[i_point + 2 * n_point_t] - ref[2];

        // Typecast to float and update AABB
        float xf = (float)x, yf = (float)y, zf = (float)z;
        x_min = (xf < x_min) ? xf : x_min, x_max = (xf > x_max) ? xf : x_max;
        y_min = (yf < y_min) ? yf : y_min, y_max = (yf > y_max) ? yf : y_max;
        z_min = (zf < z_min) ? zf : z_min, z_max = (zf > z_max) ? zf : z_max;

        Px[i_point] = xf, Py[i_point] = yf, Pz[i_point] = zf;

        // Update sub-cloud data for the next AABB
        if (i_point == i_next)
        {
            // Write current AABB data
            Xmin[i_sub] = x_min, Xmax[i_sub] = x_max;
            Ymin[i_sub] = y_min, Ymax[i_sub] = y_max;
            Zmin[i_sub] = z_min, Zmax[i_sub] = z_max;

            x_min = INFINITY, x_max = -INFINITY,
            y_min = INFINITY, y_max = -INFINITY,
            z_min = INFINITY, z_max = -INFINITY;

            ++i_sub;
            if (i_sub < n_sub_t)
                i_next = (i_sub == n_sub_t - 1) ? n_point_t - 1 : (size_t)p_sub[i_sub + 1] - 1;
        }
    }

    // Add padding to the point data
    for (size_t i_point = n_point_t; i_point < n_point_s; ++i_point)
        Px[i_point] = 0.0f, Py[i_point] = 0.0f, Pz[i_point] = 0.0f;

    // Add padding to the AABB data
    for (size_t i_sub = n_sub_t; i_sub < n_sub_s; ++i_sub)
    {
        Xmin[i_sub] = 0.0f, Xmax[i_sub] = 0.0f;
        Ymin[i_sub] = 0.0f, Ymax[i_sub] = 0.0f;
        Zmin[i_sub] = 0.0f, Zmax[i_sub] = 0.0f;
    }

    // CSR row pointers, written into the caller's buffer when one is provided
    arma::u32_vec off_vec;
    if (hit_offset != nullptr)
        hit_offset->set_size(n_point_t + 1);
    else
        off_vec.set_size(n_point_t + 1);
    unsigned *p_off = (hit_offset != nullptr) ? hit_offset->memptr() : off_vec.memptr();

    // Flat list of ray indices, grouped by point. The kernel writes into the
    // caller's buffer directly, the local one is only a fallback.
    std::vector<unsigned> idx_local;
    std::vector<unsigned> *p_idx_vec = (hit_ind != nullptr) ? hit_ind : &idx_local;

    if (kernel == 3) // CUDA
    {
#if BUILD_WITH_CUDA
        qd_RPI_CUDA(Px, Py, Pz, n_point_t,
                    p_sub, Xmin, Xmax, Ymin, Ymax, Zmin, Zmax, n_sub_t,
                    trivecA.colptr(0), trivecA.colptr(1), trivecA.colptr(2),
                    trivecA.colptr(3), trivecA.colptr(4), trivecA.colptr(5),
                    trivecA.colptr(6), trivecA.colptr(7), trivecA.colptr(8),
                    normalA.colptr(0), normalA.colptr(1), normalA.colptr(2),
                    dirA.colptr(0), dirA.colptr(1), dirA.colptr(2),
                    dirA.colptr(3), dirA.colptr(4), dirA.colptr(5),
                    dirA.colptr(6), dirA.colptr(7), dirA.colptr(8),
                    invDotA.colptr(0), invDotA.colptr(1), invDotA.colptr(2),
                    n_ray_t, p_idx_vec, p_off, gpu_id);
#endif
    }
    else if (kernel == 2) // AVX2
    {
#if BUILD_WITH_AVX2
        qd_RPI_AVX2(Px, Py, Pz, n_point_t,
                    p_sub, Xmin, Xmax, Ymin, Ymax, Zmin, Zmax, n_sub_t,
                    trivecA.colptr(0), trivecA.colptr(1), trivecA.colptr(2),
                    trivecA.colptr(3), trivecA.colptr(4), trivecA.colptr(5),
                    trivecA.colptr(6), trivecA.colptr(7), trivecA.colptr(8),
                    normalA.colptr(0), normalA.colptr(1), normalA.colptr(2),
                    dirA.colptr(0), dirA.colptr(1), dirA.colptr(2),
                    dirA.colptr(3), dirA.colptr(4), dirA.colptr(5),
                    dirA.colptr(6), dirA.colptr(7), dirA.colptr(8),
                    invDotA.colptr(0), invDotA.colptr(1), invDotA.colptr(2),
                    n_ray_t, p_idx_vec, p_off);
#endif
    }
    else // GENERIC
    {
        qd_RPI_GENERIC(Px, Py, Pz, n_point_t,
                       p_sub, Xmin, Xmax, Ymin, Ymax, Zmin, Zmax, n_sub_t,
                       trivecA.colptr(0), trivecA.colptr(1), trivecA.colptr(2),
                       trivecA.colptr(3), trivecA.colptr(4), trivecA.colptr(5),
                       trivecA.colptr(6), trivecA.colptr(7), trivecA.colptr(8),
                       normalA.colptr(0), normalA.colptr(1), normalA.colptr(2),
                       dirA.colptr(0), dirA.colptr(1), dirA.colptr(2),
                       dirA.colptr(3), dirA.colptr(4), dirA.colptr(5),
                       dirA.colptr(6), dirA.colptr(7), dirA.colptr(8),
                       invDotA.colptr(0), invDotA.colptr(1), invDotA.colptr(2),
                       n_ray_t, p_idx_vec, p_off);
    }

    // The kernel has filled 'hit_ind' and 'p_off', the remaining outputs
    // are derived from those without touching the flat list again
    const unsigned *p_idx = p_idx_vec->data();

    // Hit counter
    if (hit_count != nullptr)
    {
        hit_count->set_size(n_point_t);

        unsigned *p_cnt = hit_count->memptr();
        for (size_t i_point = 0; i_point < n_point_t; ++i_point)
            p_cnt[i_point] = p_off[i_point + 1] - p_off[i_point];
    }

    // Split form, one arma::u32_vec per non-empty point
    if (hits_per_point != nullptr)
    {
        hits_per_point->resize(n_point_t); // No-op at the right length, so wrapped entries keep their memory
        arma::u32_vec *p_out = hits_per_point->data();
        for (size_t i_point = 0; i_point < n_point_t; ++i_point) // Serial, so that a size error is not thrown inside the parallel region
            p_out[i_point].set_size(p_off[i_point + 1] - p_off[i_point]);

#pragma omp parallel for schedule(static) if (n_point_l >= 4096) num_threads(qd_omp_threads())
        for (long long i_point = 0; i_point < n_point_l; ++i_point)
        {
            unsigned n_local = p_off[i_point + 1] - p_off[i_point];
            if (n_local != 0)
                std::memcpy(p_out[i_point].memptr(), &p_idx[p_off[i_point]], n_local * sizeof(unsigned));
        }
    }
}

template void quadriga_lib::ray_point_intersect(const arma::Mat<float> &points,
                                                const arma::Mat<float> &orig,
                                                const arma::Mat<float> &trivec,
                                                const arma::Mat<float> &tridir,
                                                std::vector<unsigned> *hit_ind,
                                                arma::u32_vec *hit_offset,
                                                arma::u32_vec *hit_count,
                                                std::vector<arma::u32_vec> *hits_per_point,
                                                const arma::u32_vec &sub_cloud_ind,
                                                int use_kernel, int gpu_id);

template void quadriga_lib::ray_point_intersect(const arma::Mat<double> &points,
                                                const arma::Mat<double> &orig,
                                                const arma::Mat<double> &trivec,
                                                const arma::Mat<double> &tridir,
                                                std::vector<unsigned> *hit_ind,
                                                arma::u32_vec *hit_offset,
                                                arma::u32_vec *hit_count,
                                                std::vector<arma::u32_vec> *hits_per_point,
                                                const arma::u32_vec &sub_cloud_ind,
                                                int use_kernel, int gpu_id);
