// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"
#include "quadriga_lib_generic_functions.hpp"

#include <cstring>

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
# ray_triangle_intersect
Find where rays hit a triangle mesh

- For each ray from `orig` to `dest`, returns the number of faces it crosses and the first two hits (FBS and SBS)
  with their face indices. The hit test is the Möller–Trumbore algorithm; edges and corners count as hits.
- With sub-meshes, a ray skips all faces of a sub-mesh whose bounding box it misses.

## Declaration:
```
void quadriga_lib::ray_triangle_intersect(
    const arma::Mat<dtype> &orig,
    const arma::Mat<dtype> &dest,
    const arma::Mat<dtype> &mesh,
    arma::Mat<dtype> *fbs = nullptr,
    arma::Mat<dtype> *sbs = nullptr,
    arma::u32_vec *n_interact = nullptr,
    arma::u32_vec *fbs_ind = nullptr,
    arma::u32_vec *sbs_ind = nullptr,
    const arma::u32_vec &sub_mesh_ind = {},
    const arma::Mat<dtype> &aabb = {},
    int use_kernel = 0,
    int gpu_id = 0);
```

## Inputs:
- **`orig`** — Ray origins in m; `[n_ray, 3]`
- **`dest`** — Ray destinations in m; `[n_ray, 3]`
- **`mesh`** — Triangle mesh; further columns are ignored; `[n_mesh, 9]`
- **`sub_mesh_ind`** *(optional)* — First row of each sub-mesh, 0-based (from [[triangle_mesh_segmentation]]);
  `[n_sub]`
- **`aabb`** *(optional)* — Bounding boxes of the sub-meshes (from [[triangle_mesh_aabb]]); empty: computed here;
  `[n_sub, 6]`
- **`use_kernel`** *(optional)* — Kernel ([usage notes](cpp_api.html#sec-general-usage-notes)); 0 selects CUDA for large
  problems (`n_mesh` ≥ 1e4 and `n_ray·n_mesh` ≥ 2e9) if available, else AVX2, else the generic code; CUDA takes at most
  65535 sub-meshes
- **`gpu_id`** *(optional)* — CUDA device

## Outputs:
- **`fbs`** *(optional)* — First hit in m; `[n_ray, 3]`
- **`sbs`** *(optional)* — Second hit in m; `[n_ray, 3]`
- **`n_interact`** *(optional)* — Number of faces between `orig` and `dest`; `[n_ray]`
- **`fbs_ind`** *(optional)* — Face of the first hit, 1-based, 0 = no hit (used by [[ray_mesh_interact]]); `[n_ray]`
- **`sbs_ind`** *(optional)* — Face of the second hit, 1-based, 0 = none (used by [[ray_mesh_interact]]); `[n_ray]`

## Notes:
- **Precision**: the AVX2 and CUDA kernels compute in single precision, the generic code in the precision of the
  input. With `double` input, the AVX2 kernel forms the vectors between ray origins, corners and boxes in `double`
  first, so its accuracy depends on the size of the scene, not on its distance from the coordinate origin (e.g. UTM
  coordinates); the CUDA kernel rounds the coordinates themselves.
- **Equal distances**: hits at the same distance, e.g. on a shared edge, come in the order of the face index.

## See also:
- [[ray_point_intersect]] (hits of ray tubes with points)
MD!*/

template <typename dtype>
void quadriga_lib::ray_triangle_intersect(const arma::Mat<dtype> &orig, const arma::Mat<dtype> &dest, const arma::Mat<dtype> &mesh,
                                          arma::Mat<dtype> *fbs, arma::Mat<dtype> *sbs, arma::u32_vec *n_interact,
                                          arma::u32_vec *fbs_ind, arma::u32_vec *sbs_ind,
                                          const arma::u32_vec &sub_mesh_ind, const arma::Mat<dtype> &aabb,
                                          int use_kernel, int gpu_id)
{
    // Suppress unused-parameter warning when CUDA support is disabled at compile time
#if !BUILD_WITH_CUDA
    (void)gpu_id;
#endif

    // Input validation
    if (orig.n_elem == 0)
        throw std::invalid_argument("Input 'orig' cannot be empty.");
    if (orig.n_cols < 3)
        throw std::invalid_argument("Input 'orig' must have at least 3 columns containing x,y,z coordinates.");

    arma::uword n_ray = orig.n_rows;

    if (dest.n_cols < 3)
        throw std::invalid_argument("Input 'dest' must have at least 3 columns containing x,y,z coordinates.");
    if (dest.n_rows != n_ray)
        throw std::invalid_argument("Number of rows in 'orig' and 'dest' do not match.");

    if (mesh.n_elem == 0)
        throw std::invalid_argument("Input 'mesh' cannot be empty.");
    if (mesh.n_cols < 9)
        throw std::invalid_argument("Input 'mesh' must have at least 9 columns containing x,y,z coordinates of 3 vertices.");

    arma::uword n_mesh = mesh.n_rows;

    qd_check_alias(fbs, "fbs", &orig, &dest, &mesh, &aabb);
    qd_check_alias(sbs, "sbs", &orig, &dest, &mesh, &aabb);
    qd_check_alias_outputs(fbs, "fbs", sbs, "sbs");
    qd_check_alias(n_interact, "n_interact", &sub_mesh_ind);
    qd_check_alias(fbs_ind, "fbs_ind", &sub_mesh_ind);
    qd_check_alias(sbs_ind, "sbs_ind", &sub_mesh_ind);
    qd_check_alias_outputs(n_interact, "n_interact", fbs_ind, "fbs_ind");
    qd_check_alias_outputs(n_interact, "n_interact", sbs_ind, "sbs_ind");
    qd_check_alias_outputs(fbs_ind, "fbs_ind", sbs_ind, "sbs_ind");

    // Sub-mesh indices; without them the mesh is one sub-mesh
    arma::uword n_sub = qd_check_sub_ind(sub_mesh_ind, n_mesh, "sub_mesh_ind", "mesh face");
    const unsigned first_face = 0;
    const unsigned *p_smi = (n_sub == 0) ? &first_face : sub_mesh_ind.memptr();
    n_sub = (n_sub == 0) ? 1 : n_sub;

    // Auto selection: CUDA has a fixed cost of 2.5 to 7 ms per call and pays off only for large meshes with many rays.
    // Measured with float input on a Ryzen 9 5950X (32 threads, AVX2) and an RTX 2070 Super: random 1-2 m triangles
    // in a 100 m box, segmented with the triangle_mesh_segmentation defaults, 12 to 1e5 faces, 500 to 1e6 rays, load
    // average 6 to 23. CUDA took 0.59 to 0.91 of the AVX2 time from n_mesh * n_ray = 2e9 with 1e4 and 1e5 faces,
    // about the same at 1e9; with 1e3 faces AVX2 stayed faster up to 1e6 rays (CUDA / AVX2 = 1.5).
    const bool cuda_faster = n_mesh >= 10000 && (double)n_mesh * (double)n_ray >= 2.0e9;
    const int kernel = qd_kernel_auto_cuda(use_kernel, n_sub, cuda_faster);

    // Compute or validate AABB
    qd_check_aabb(aabb, n_sub);
    const arma::Mat<dtype> aabb_computed = aabb.empty() ? quadriga_lib::triangle_mesh_aabb(mesh, sub_mesh_ind) : arma::Mat<dtype>();
    const arma::Mat<dtype> *p_aabb = aabb.empty() ? &aabb_computed : &aabb;

    // AABB data per sub-mesh
    const dtype *Xmin = p_aabb->colptr(0), *Xmax = p_aabb->colptr(1);
    const dtype *Ymin = p_aabb->colptr(2), *Ymax = p_aabb->colptr(3);
    const dtype *Zmin = p_aabb->colptr(4), *Zmax = p_aabb->colptr(5);

    // Mesh vertex pointers
    const dtype *Tx = mesh.colptr(0), *Ty = mesh.colptr(1), *Tz = mesh.colptr(2);
    const dtype *Ux = mesh.colptr(3), *Uy = mesh.colptr(4), *Uz = mesh.colptr(5);
    const dtype *Vx = mesh.colptr(6), *Vy = mesh.colptr(7), *Vz = mesh.colptr(8);

    const dtype *ox = orig.colptr(0), *oy = orig.colptr(1), *oz = orig.colptr(2);
    const dtype *dx = dest.colptr(0), *dy = dest.colptr(1), *dz = dest.colptr(2);

    // Kernel outputs, every element is written by the kernel
    arma::Col<dtype> Wf(n_ray), Ws(n_ray); // Normalized FBS and SBS hit distances
    arma::u32_vec If(n_ray), Is(n_ray);    // Index of mesh element hit at FBS/SBS, 1-based, 0 = no hit
    arma::u32_vec hit_cnt(n_ray);

    unsigned *p_hit_cnt = (n_interact == nullptr) ? nullptr : hit_cnt.memptr();

    if (kernel == 3) // CUDA
    {
#if BUILD_WITH_CUDA
        qd_RTI_CUDA<dtype>(Tx, Ty, Tz, Ux, Uy, Uz, Vx, Vy, Vz, n_mesh,
                           p_smi, Xmin, Xmax, Ymin, Ymax, Zmin, Zmax, n_sub,
                           ox, oy, oz, dx, dy, dz,
                           n_ray, Wf.memptr(), Ws.memptr(), If.memptr(), Is.memptr(), p_hit_cnt, gpu_id);
#endif
    }
    else if (kernel == 2) // AVX2
    {
#if BUILD_WITH_AVX2
        qd_RTI_AVX2<dtype>(Tx, Ty, Tz, Ux, Uy, Uz, Vx, Vy, Vz, n_mesh,
                           p_smi, Xmin, Xmax, Ymin, Ymax, Zmin, Zmax, n_sub,
                           ox, oy, oz, dx, dy, dz,
                           n_ray, Wf.memptr(), Ws.memptr(), If.memptr(), Is.memptr(), p_hit_cnt);
#endif
    }
    else // GENERIC
    {
        qd_RTI_GENERIC<dtype>(Tx, Ty, Tz, Ux, Uy, Uz, Vx, Vy, Vz, n_mesh,
                              p_smi, Xmin, Xmax, Ymin, Ymax, Zmin, Zmax, n_sub,
                              ox, oy, oz, dx, dy, dz,
                              n_ray, Wf.memptr(), Ws.memptr(), If.memptr(), Is.memptr(), p_hit_cnt);
    }

    // Compute FBS location in GCS
    if (fbs != nullptr)
    {
        fbs->set_size(n_ray, 3);

        dtype *px = fbs->colptr(0), *py = fbs->colptr(1), *pz = fbs->colptr(2);
        dtype *w = Wf.memptr();

        for (arma::uword i = 0; i < n_ray; ++i)
        {
            px[i] = ox[i] + w[i] * (dx[i] - ox[i]);
            py[i] = oy[i] + w[i] * (dy[i] - oy[i]);
            pz[i] = oz[i] + w[i] * (dz[i] - oz[i]);
        }
    }

    // Compute SBS location in GCS
    if (sbs != nullptr)
    {
        sbs->set_size(n_ray, 3);

        dtype *px = sbs->colptr(0), *py = sbs->colptr(1), *pz = sbs->colptr(2);
        dtype *w = Ws.memptr();

        for (arma::uword i = 0; i < n_ray; ++i)
        {
            px[i] = ox[i] + w[i] * (dx[i] - ox[i]);
            py[i] = oy[i] + w[i] * (dy[i] - oy[i]);
            pz[i] = oz[i] + w[i] * (dz[i] - oz[i]);
        }
    }

    // Copy the rest
    arma::uword no_bytes = (arma::uword)n_ray * sizeof(unsigned);
    if (n_interact != nullptr)
    {
        n_interact->set_size(n_ray);
        std::memcpy(n_interact->memptr(), p_hit_cnt, no_bytes);
    }
    if (fbs_ind != nullptr)
    {
        fbs_ind->set_size(n_ray);
        std::memcpy(fbs_ind->memptr(), If.memptr(), no_bytes);
    }
    if (sbs_ind != nullptr)
    {
        sbs_ind->set_size(n_ray);
        std::memcpy(sbs_ind->memptr(), Is.memptr(), no_bytes);
    }
}

template void quadriga_lib::ray_triangle_intersect(const arma::Mat<float> &orig, const arma::Mat<float> &dest, const arma::Mat<float> &mesh,
                                                   arma::Mat<float> *fbs, arma::Mat<float> *sbs, arma::u32_vec *n_interact,
                                                   arma::u32_vec *fbs_ind, arma::u32_vec *sbs_ind,
                                                   const arma::u32_vec &sub_mesh_ind, const arma::Mat<float> &aabb,
                                                   int use_kernel, int gpu_id);

template void quadriga_lib::ray_triangle_intersect(const arma::Mat<double> &orig, const arma::Mat<double> &dest, const arma::Mat<double> &mesh,
                                                   arma::Mat<double> *fbs, arma::Mat<double> *sbs, arma::u32_vec *n_interact,
                                                   arma::u32_vec *fbs_ind, arma::u32_vec *sbs_ind,
                                                   const arma::u32_vec &sub_mesh_ind, const arma::Mat<double> &aabb,
                                                   int use_kernel, int gpu_id);
