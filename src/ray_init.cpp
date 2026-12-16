// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_lib.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_site.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# ray_init
Seed a sphere of rays from a point source

- Launches `n_ray` rays from a point source `O` onto an [[icosphere]] tessellation, giving near-uniform
  angular coverage of the full sphere (4π sr).
- `n_ray` is quantized to the icosphere grid: `n_div = round(sqrt(n_ray_target / 20))` (min 1) and
  `n_ray = 20 · n_div²`, so the returned count is the closest tessellation to `n_ray_target`, not exact.
- Ray origins sit on a small launch sphere of radius `r0` centered at `O`, not at `O` itself, so the beam
  triangles (`trivec`) have finite extent from the first segment.
- When `mesh` or `rx_points` is supplied, `r0` is auto-sized to 0.8× the distance to the nearest obstacle
  (found along a coarse probe sphere) or receive point, whichever is closer, clamped to ≥ 0.01 m. A receive
  point inside the launch sphere would never be hit by any ray, so it bounds `r0` the same way an obstacle
  does. If neither is within `max_path_length`, or with both omitted, `r0 = 0.01 m`.
- Emits the per-ray medium-state words and distance accumulators consumed by [[ray_state_update]], all
  initialized to the outside-air / zero-distance start state. `path_dir_prev` and the refracted half of
  `acc_dist` are tracked per frequency, since the Snell bend that defines them depends on the material at
  the evaluation frequency. A launched ray is outside a medium, so the initial direction is the geometric
  one and is replicated across all `n_freq` slices of `path_dir_prev`.
- Beam wavefront (`trivec`) and directions (`tridir`, Cartesian) match the [[ray_mesh_interact]] input format.

## Declaration:
```
arma::uword ray_init(
    arma::uword n_ray_target,
    arma::uword n_freq,
    const arma::fmat &orig_pos,
    float max_path_length,
    arma::fmat *orig = nullptr,
    arma::fmat *dest = nullptr,
    arma::fmat *trivec = nullptr,
    arma::fmat *tridir = nullptr,
    arma::Col<short> *mtl_ind_prev = nullptr,
    arma::Col<short> *mtl_ind_current = nullptr,
    arma::Col<short> *mtl_ind_buffer = nullptr,
    arma::fcube *path_dir_prev = nullptr,
    arma::fmat *acc_dist = nullptr,
    std::vector<quadriga_lib::path> *paths = nullptr,
    const arma::fmat &mesh = arma::fmat(),
    const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),
    const arma::fmat &aabb = arma::fmat(),
    const arma::fmat &rx_points = arma::fmat(),
    const flag_list &flags = {});
```

## Inputs:
- **`n_ray_target`** — Desired ray count; quantized to the nearest icosphere grid (see above)
- **`n_freq`** — Number of frequency bins allocated per path in `paths`; must be ≥ 1, and at most 127 when `paths`
  is requested (the [[path]] layout)
- **`orig_pos`** — Point-source (transmitter) position in GCS [m]; `[3, 1]` or `[1, 3]`
- **`max_path_length`** — Maximum ray length [m]; sets `dest` and bounds the launch-sphere probe (floored at 0.01 m)
- **`mesh`** *(optional)* — Triangle mesh faces; see [[obj_file_read]]; `[n_mesh, 9]`. Used only to auto-size
  the launch sphere `r0`. Empty → the mesh does not bound `r0`.
- **`sub_mesh_ind`** *(optional)* — Sub-mesh partition offsets for the accelerated intersect; 0-based,
  strictly increasing, first entry 0; passed to [[ray_triangle_intersect]]; `[n_sub]`. Empty → no partitioning
- **`aabb`** *(optional)* — Axis-aligned bounding box per sub-mesh; `[n_sub, 6]`. Requires `sub_mesh_ind`.
  Unlike [[ray_progress]], boxes are *not* computed internally when omitted: the probe is a fixed 2880 rays,
  so building them here would usually cost more than it saves. Pass the [[triangle_mesh_aabb]] result the
  caller already holds for the tracing loop.
- **`rx_points`** *(optional)* — Receive points in 3D space; `[n_point, 3]`. Used only to bound the launch
  sphere `r0`, so that no receiver starts inside it. Empty → receivers are not considered.
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"scalar"`: path storage layout passed to `paths` is SCALAR (acoustic, one pressure coefficient per frequency);
    without it, EM (2×2 Jones matrix per frequency)

## Outputs:
- **`orig`** *(optional)* — Ray origins on the launch sphere, `O + r0·d̂`; `[n_ray, 3]`
- **`dest`** *(optional)* — Ray destinations at `max_path_length` from `O`; `[n_ray, 3]`
- **`trivec`** *(optional)* — Beam wavefront triangle vertices relative to origin; `[n_ray, 9]`, matches [[ray_mesh_interact]]
- **`tridir`** *(optional)* — Per-vertex ray directions, Cartesian; `[n_ray, 9]`
- **`mtl_ind_prev`**, **`mtl_ind_current`**, **`mtl_ind_buffer`** *(optional)* — Initial medium-state words for
  [[ray_state_update]], all zeroed (outside air, no flags); `[n_ray]`
- **`path_dir_prev`** *(optional)* — Initial physical ray direction (unit vectors from `O`), one slice per frequency;
  `[n_ray, 3, n_freq]`. Every slice is seeded with the same launch direction. Slice `f` is contiguous, so a
  consumer can alias it as an `[n_ray, 3]` matrix without copying
- **`acc_dist`** *(optional)* — Accumulated in-layer distance, zeroed; `[n_ray, 1 + n_freq]`; col 0 = geometric distance
  (frequency-independent, shared), col `1+f` = refracted distance at frequency `f`
- **`paths`** *(optional)* — Per-ray [[path]] objects, one per ray; each reinitialized to 0 segments with `n_freq`
  frequency bins in the layout set by `"scalar"`, and `length` seeded to `orig_length` (the `O`-to-origin offset);
  `n_ray` entries

## Returns:
- Number of rays generated, `n_ray = 20 · n_div²`

## See also:
- [[icosphere]] (generates the ray fan, beam wavefront, and directions)
- [[ray_triangle_intersect]] (launch-sphere sizing and per-segment intersection)
- [[triangle_mesh_segmentation]] (generates `sub_mesh_ind`)
- [[triangle_mesh_aabb]] (generates `aabb`)
- [[ray_mesh_interact]] (consumes `orig` / `dest` / `trivec` / `tridir`)
- [[ray_state_update]] (consumes the medium-state words, `path_dir_prev`, and `acc_dist`)
- [[ray_commit]] (consumes the same `rx_points` when committing paths that reach a receiver)
- [[path]] (the per-ray storage object populated in `paths`)
MD!*/

arma::uword quadriga_lib::ray_init(arma::uword n_ray_target,
                                   arma::uword n_freq,
                                   const arma::fmat &orig_pos,
                                   float max_path_length,
                                   arma::fmat *orig,
                                   arma::fmat *dest,
                                   arma::fmat *trivec,
                                   arma::fmat *tridir,
                                   arma::Col<short> *mtl_ind_prev,
                                   arma::Col<short> *mtl_ind_current,
                                   arma::Col<short> *mtl_ind_buffer,
                                   arma::fcube *path_dir_prev,
                                   arma::fmat *acc_dist,
                                   std::vector<quadriga_lib::path> *paths,
                                   const arma::fmat &mesh,
                                   const arma::u32_vec &sub_mesh_ind,
                                   const arma::fmat &aabb,
                                   const arma::fmat &rx_points,
                                   const flag_list &flags)
{
    flags.check({"scalar"});
    const bool scalar_mode = flags.has("scalar");
    const float *p_orig_pos = qd_xyz(orig_pos, "orig_pos");
    const float Ox = p_orig_pos[0], Oy = p_orig_pos[1], Oz = p_orig_pos[2];

    qd_check_alias_list({orig, dest, trivec, tridir, acc_dist}, {"orig", "dest", "trivec", "tridir", "acc_dist"},
                        &mesh, &aabb, &rx_points);
    qd_check_alias_list({mtl_ind_prev, mtl_ind_current, mtl_ind_buffer},
                        {"mtl_ind_prev", "mtl_ind_current", "mtl_ind_buffer"});

    // Validate mesh
    bool has_mesh = mesh.n_rows != 0;
    if (has_mesh && mesh.n_cols != 9)
        throw std::invalid_argument("Input 'mesh' must have 9 columns containing x,y,z coordinates of 3 vertices.");

    // Validate receive points
    bool has_points = rx_points.n_rows != 0;
    if (has_points && rx_points.n_cols != 3)
        throw std::invalid_argument("Input 'rx_points' must have 3 columns containing x,y,z coordinates.");

    // Validate the sub-mesh partition and its bounding boxes. Both only accelerate the probe, so
    // they are ignored outright when there is no mesh to probe against.
    if (has_mesh)
        qd_check_aabb(aabb, qd_check_sub_ind(sub_mesh_ind, mesh.n_rows, "sub_mesh_ind", "mesh face"));

    // Enforce minimum path length
    max_path_length = max_path_length < 0.01f ? 0.01f : max_path_length;

    // Number of icosphere divisions
    arma::uword n_div = (arma::uword)std::round(std::sqrt((double)n_ray_target / 20.0));
    n_div = n_div == 0 ? 1 : n_div;         // Must be >= 1
    arma::uword n_ray = 20 * n_div * n_div; // Number of rays

    if (n_freq == 0)
        throw std::invalid_argument("Input 'n_freq' cannot be 0.");
    if (paths && n_freq > 127)
        throw std::invalid_argument("Input 'n_freq' cannot exceed 127 when 'paths' is requested.");

    // Detect launch sphere size
    float r0 = 0.01f; // Launch sphere radius, default = 1 cm
    if (has_mesh || has_points)
    {
        // Squared distance to the nearest obstacle or receive point, seeded with the probe range
        float d2_min = max_path_length * max_path_length;

        if (has_mesh)
        {
            // Make a small icosphere
            arma::fmat orig_tmp, intersect_tmp;
            arma::fvec length_tmp;
            arma::uword n_rays_test = quadriga_lib::icosphere<float>(12, 0.01f, orig_tmp, &length_tmp);

            // Test origin and destinations
            arma::fmat dest_tmp(n_rays_test, 3, arma::fill::none);
            const float *p_length = length_tmp.memptr();
            float *p_start = orig_tmp.memptr(), *p_end = dest_tmp.memptr();
            for (size_t i_ray = 0; i_ray < n_rays_test; ++i_ray)
            {
                float scl = max_path_length / p_length[i_ray];
                p_end[i_ray] = p_start[i_ray] * scl + Ox;
                p_end[i_ray + n_rays_test] = p_start[i_ray + n_rays_test] * scl + Oy;
                p_end[i_ray + 2 * n_rays_test] = p_start[i_ray + 2 * n_rays_test] * scl + Oz;
                p_start[i_ray] += Ox;
                p_start[i_ray + n_rays_test] += Oy;
                p_start[i_ray + 2 * n_rays_test] += Oz;
            }

            // Get intersect coordinates
            quadriga_lib::ray_triangle_intersect<float>(orig_tmp, dest_tmp, mesh, &intersect_tmp, nullptr, nullptr, nullptr, nullptr, sub_mesh_ind, aabb);

            // Nearest obstacle along the probe sphere
            float *p_intersect = intersect_tmp.memptr();
            for (arma::uword i_ray = 0; i_ray < n_rays_test; ++i_ray)
            {
                float Lx = p_intersect[i_ray] - Ox;
                float Ly = p_intersect[i_ray + n_rays_test] - Oy;
                float Lz = p_intersect[i_ray + 2 * n_rays_test] - Oz;
                float d_squared = Lx * Lx + Ly * Ly + Lz * Lz;
                d2_min = (d_squared < d2_min) ? d_squared : d2_min;
            }
        }

        if (has_points)
        {
            // A receive point inside the launch sphere is never reached by any ray, so the
            // nearest one bounds r0 in the same way an obstacle does
            const arma::uword n_points = rx_points.n_rows;
            const float *p_points = rx_points.memptr();

#pragma omp parallel if (n_points >= 32768) num_threads(qd_omp_threads())
            {
                float d2_local = d2_min;

#pragma omp for schedule(static) nowait
                for (long long i_pt = 0; i_pt < (long long)n_points; ++i_pt)
                {
                    const arma::uword i = (arma::uword)i_pt;
                    float Lx = p_points[i] - Ox;
                    float Ly = p_points[i + n_points] - Oy;
                    float Lz = p_points[i + 2 * n_points] - Oz;
                    float d_squared = Lx * Lx + Ly * Ly + Lz * Lz;
                    d2_local = (d_squared < d2_local) ? d_squared : d2_local;
                }

#pragma omp critical
                d2_min = (d2_local < d2_min) ? d2_local : d2_min;
            }
        }

        // Fall back to the default radius when nothing was found within max_path_length
        if (d2_min >= 0.99f * max_path_length * max_path_length)
            r0 = 0.01f;
        else
            r0 = std::sqrt(d2_min) * 0.8f;
        r0 = (r0 < 0.01f) ? 0.01f : r0;
    }

    // Generate rays
    arma::fmat orig_local;
    arma::fvec orig_length_local;
    quadriga_lib::icosphere<float>(n_div, r0, orig_local, &orig_length_local, trivec, tridir, "xyz");
    const float *p_orig_local = orig_local.memptr(), *p_length_local = orig_length_local.memptr();

    bool has_orig = orig != nullptr;
    if (has_orig)
        orig->set_size(n_ray, 3);
    float *p_orig = has_orig ? orig->memptr() : nullptr;

    bool has_dir = path_dir_prev != nullptr;
    if (has_dir)
        path_dir_prev->set_size(n_ray, 3, n_freq);
    float *p_dir = has_dir ? path_dir_prev->memptr() : nullptr;

    bool has_dest = dest != nullptr;
    if (has_dest)
        dest->set_size(n_ray, 3);
    float *p_dest = has_dest ? dest->memptr() : nullptr;

    bool has_paths = paths != nullptr;
    if (has_paths && paths->size() != n_ray)
        paths->resize(n_ray);

#pragma omp parallel for schedule(static) if (n_ray * n_freq >= 2048) num_threads(qd_omp_threads())
    for (long long i_ray = 0; i_ray < (long long)n_ray; ++i_ray)
    {
        arma::uword i_ray0 = (arma::uword)i_ray;
        arma::uword i_ray1 = i_ray0 + n_ray;
        arma::uword i_ray2 = i_ray1 + n_ray;

        float scl = 1.0f / p_length_local[i_ray];

        if (has_orig)
        {
            p_orig[i_ray0] = p_orig_local[i_ray0] + Ox;
            p_orig[i_ray1] = p_orig_local[i_ray1] + Oy;
            p_orig[i_ray2] = p_orig_local[i_ray2] + Oz;
        }

        if (has_dir)
        {
            p_dir[i_ray0] = p_orig_local[i_ray0] * scl;
            p_dir[i_ray1] = p_orig_local[i_ray1] * scl;
            p_dir[i_ray2] = p_orig_local[i_ray2] * scl;
        }

        if (has_dest)
        {
            scl *= max_path_length;
            p_dest[i_ray0] = p_orig_local[i_ray0] * scl + Ox;
            p_dest[i_ray1] = p_orig_local[i_ray1] * scl + Oy;
            p_dest[i_ray2] = p_orig_local[i_ray2] * scl + Oz;
        }

        if (has_paths)
        {
            (*paths)[i_ray0].init(0, n_freq, scalar_mode);
            (*paths)[i_ray0].set_length(p_length_local[i_ray0]);
        }
    }

    // Replicate the launch direction into the remaining frequency slices. A launched ray is outside
    // a medium, so every frequency starts from the same geometric direction. The ray loop above wrote
    // slice 0 and each slice is contiguous, so this is one copy per frequency.
    if (has_dir && n_freq > 1)
    {
        const size_t slice = 3 * (size_t)n_ray;
        for (arma::uword i_freq = 1; i_freq < n_freq; ++i_freq)
            std::memcpy(p_dir + i_freq * slice, p_dir, slice * sizeof(float));
    }

    if (mtl_ind_prev)
        mtl_ind_prev->zeros(n_ray);

    if (mtl_ind_current)
        mtl_ind_current->zeros(n_ray);

    if (mtl_ind_buffer)
        mtl_ind_buffer->zeros(n_ray);

    if (acc_dist)
        acc_dist->zeros(n_ray, 1 + n_freq);

    return n_ray;
}
