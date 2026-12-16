// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_lib_H
#define quadriga_lib_H

#define QUADRIGA_LIB_VERSION_STR "0.12.5"

#include <armadillo>
#include <string>
#include <vector>
#include <array>
#include <memory>

// If arma::uword and size_t are not the same width (e.g. 64 bit), the compiler will throw an error here
// This allows the use of "arma::uword", "size_t" and "unsigned long long" interchangeably
// This requires a 64 bit platform, but will compile on Linux, Windows and macOS
static_assert(sizeof(arma::uword) == sizeof(size_t), "arma::uword and size_t have different sizes");
static_assert(sizeof(unsigned long long) == sizeof(size_t), "unsigned long and size_t have different sizes");

#include "quadriga_math.hpp"
#include "quadriga_arrayant.hpp"
#include "quadriga_channel.hpp"
#include "quadriga_tools.hpp"
#include "quadriga_sos.hpp"
#include "quadriga_gbsm.hpp"
#include "quadriga_layout.hpp"

namespace quadriga_lib
{
    // Returns the version number as a string in format (x.y.z)
    std::string quadriga_lib_version();

    // Returns the armadillo version used by quadriga-lib in format (x.y.z)
    std::string quadriga_lib_armadillo_version();

    // Check if AVX2 is supported
    bool quadriga_lib_has_AVX2();

    // Check if CUDA is supported
    bool quadriga_lib_has_CUDA();

    // Read or set the number of threads of the library: empty = read, 0 = automatic, 1 or more = fixed
    int thread_count(const uint_list &n_threads = {});

    // Initialize rays; float only; returns n_ray; min 190 byte per ray
    arma::uword ray_init(
        arma::uword n_ray_target,                            // Target number of rays
        arma::uword n_freq,                                  // Number of frequencies, 1 to 127 with 'paths'
        const arma::fmat &orig_pos,                          // Origin position in [m], [3, 1] or [1, 3]
        float max_path_length,                               // Maximum path length
        arma::fmat *orig = nullptr,                          // Ray origins in GCS, [n_ray, 3]
        arma::fmat *dest = nullptr,                          // Ray destinations in GCS, [n_ray, 3]
        arma::fmat *trivec = nullptr,                        // Beam wavefront vertices relative to origin, [n_ray, 9]
        arma::fmat *tridir = nullptr,                        // Vertex-ray directions, [n_ray, 9]
        arma::Col<short> *mtl_ind_prev = nullptr,            // Previous medium (0 = outside), [n_ray]
        arma::Col<short> *mtl_ind_current = nullptr,         // Current medium (0 = outside), [n_ray]
        arma::Col<short> *mtl_ind_buffer = nullptr,          // Next-transition buffer (0 = empty), [n_ray]
        arma::fcube *path_dir_prev = nullptr,                // Physical ray direction, [n_ray, 3]
        arma::fmat *acc_dist = nullptr,                      // Accumulated in-layer distance, [n_ray, 2]
        std::vector<quadriga_lib::path> *paths = nullptr,    // Path data storage, 64 byte + overflow, [n_ray]
        const arma::fmat &mesh = arma::fmat(),               // Optional: faces of the triangular mesh for sphere size detection, [ n_mesh, 9 ]
        const arma::u32_vec &sub_mesh_ind = arma::u32_vec(), // Optional: Sub-mesh index, 0-based, [n_sub]
        const arma::fmat &aabb = arma::fmat(),               // Axis-aligned bounding boxes for the sub-meshes, Size [ n_sub, 6 ]
        const arma::fmat &rx_points = arma::fmat(),          // Receive points in 3D Space, Size: [n_points, 3]
        const flag_list &flags = {});                        // Options "scalar" (scalar (acoustic) path layout; without: EM); default: none

    // Flag rays for subdivision
    void ray_subdivide_flag(
        const arma::fmat &mesh,                       // Faces of the triangular mesh, [n_mesh, 9]
        const arma::fmat &orig,                       // Ray origins in GCS, [n_ray, 3]
        const arma::fmat &dest,                       // Ray destinations in GCS, [n_ray, 3]
        const arma::u32_vec &fbs_ind,                 // 1-based FBS face index, 0 = no hit, [n_ray]
        const arma::fmat &trivec,                     // Beam wavefront vertices relative to ray origin, [n_ray, 9]
        const arma::fmat &tridir,                     // Vertex-ray directions, Cartesian [n_ray, 9]
        const std::vector<quadriga_lib::path> &paths, // Path data storage, [n_ray]
        const arma::Col<short> &mtl_ind_current,      // Current medium (0 = outside), [n_ray]
        std::vector<bool> &subdiv_flag,               // Output: true where the ray must be split, [n_ray]
        uint8_t max_interactions = 20,                // Total number of interactions per ray, 0-255
        uint8_t max_subdivisions = 2,                 // Number of subdivisions, 0-255
        float subdivision_tolerance = 3.0f);          // Max. beam edge length in [m] before subdivision

    // Progress rays to next iteration step
    // - Retuns number of rays in new launch configuration
    // - Termination conditions: below min gain, reached destination
    // - Rays exceeding any of their assigned limits (reflections, transmissions, subdivision) are terminated
    // - Launch configuration is updated in-place
    std::array<unsigned, 4> ray_progress(
        const arma::fmat &mesh,                                              // Faces of the triangular mesh, [n_mesh, 9]
        const arma::uvec &mtl_ind,                                           // 1-based material index per face, [n_mesh]
        const std::unordered_map<std::string, std::vector<float>> &mtl_prop, // Material properties
        const arma::fvec &center_freq,                                       // Center frequencies in Hz (acoustic Hz in scalar mode), [n_freq]
        const arma::fmat &orig_pos,                                          // Global origin position in [m], [3, 1] or [1, 3]
        arma::fmat &orig,                                                    // Ray origins in GCS, updated in-place, [n_ray, 3]
        arma::fmat &dest,                                                    // Ray destinations in GCS, updated in-place, [n_ray, 3]
        arma::Col<short> &mtl_ind_prev,                                      // Previous medium (0 = outside), updated in-place, [n_ray]
        arma::Col<short> &mtl_ind_current,                                   // Current medium (0 = outside), updated in-place, [n_ray]
        arma::Col<short> &mtl_ind_buffer,                                    // Next-transition buffer (0 = empty), updated in-place, [n_ray]
        arma::fcube &path_dir_prev,                                          // Physical ray direction, updated in-place, [n_ray, 3]
        arma::fmat &acc_dist,                                                // Accumulated in-layer distance, updated in-place, [n_ray, 2]
        std::vector<quadriga_lib::path> &paths,                              // Path data storage, 64 byte + overflow, updated in-place, [n_ray]
        arma::fmat *trivec = nullptr,                                        // Optional: Beam wavefront vertices relative to origin, updated in-place, [n_ray, 9]
        arma::fmat *tridir = nullptr,                                        // Optional: Vertex-ray directions, updated in-place, Cartesian [n_ray, 9]
        const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),                 // Optional: Sub-mesh index, 0-based, [n_sub]
        const arma::fmat &aabb = arma::fmat(),                               // Optional: Bounding box matrix; [n_sub, 6]
        uint8_t max_interactions = 20,                                       // Total number of interactions per ray, 0-255
        uint8_t max_reflections = 10,                                        // Number of reflections, 0-255
        uint8_t max_transmissions = 10,                                      // Number of transmissions / refractions, 0-255
        uint8_t max_subdivisions = 2,                                        // Number of subdivisions, 0-255
        float min_gain_dB = -140.0f,                                         // Minimum gain below which a path is terminated
        float subdivision_tolerance = 3.0f,                                  // Max. beam edge length in [m] before subdivision
        float thin_slab_threshold = 0.15f,                                   // Resolve threshold on the round-trip in-slab amplitude, 0 to 1
        const flag_list &flags = {},                                         // Options "refract" (refraction; without: straight-path transmission), "scalar" (scalar (acoustic) mode; without: EM)
        const arma::u32_vec &n_interact_in = arma::u32_vec(),                // Optional: Externally computed intersection count per ray, skips the internal intersector, [n_ray]
        const arma::u32_vec &fbs_ind_in = arma::u32_vec(),                   // Optional: Externally computed 1-based FBS face index, 0 = no hit, [n_ray]
        const arma::u32_vec &sbs_ind_in = arma::u32_vec(),                   // Optional: Externally computed 1-based SBS face index, 0 = no hit, [n_ray]
        const std::vector<bool> &subdiv_flag_in = std::vector<bool>());      // Optional: List of beam to subdivide, [n_ray]

    // Compute the committed paths (paths that hit a receiver)
    // - Adds committed paths to the provided paths_commit vector
    // - Returns the number of newly committed paths
    // - Only includes points that are not shaded by the mesh at the next FBS location
    // - Drops rays that fall below the minimum gain (@ center_freq[0]) or exceed the maximum length
    arma::uword ray_commit(
        const std::vector<quadriga_lib::path> &paths,                        // In-flight path data storage, [n_ray]
        std::vector<quadriga_lib::path> &paths_commit,                       // Committed data storage, extended by [n_ray_commit]
        const arma::fmat &mesh,                                              // Faces of the triangular mesh, [n_mesh, 9]
        const std::unordered_map<std::string, std::vector<float>> &mtl_prop, // Material properties
        const arma::fvec &center_freq,                                       // Center frequencies in Hz (acoustic Hz in scalar mode), [n_freq]
        const arma::fmat &orig,                                              // Ray origins in GCS, [n_ray, 3]
        const arma::u32_vec &fbs_ind,                                        // 1-based FBS face index, 0 = no hit, [n_ray]
        const arma::fmat &trivec,                                            // Beam wavefront vertices relative to ray origin, [n_ray, 9]
        const arma::fmat &tridir,                                            // Vertex-ray directions, Cartesian [n_ray, 9]
        const arma::Col<short> &mtl_ind_current,                             // Current medium (0 = outside), [n_ray]
        const arma::fmat &rx_points,                                         // Receive points in 3D Space, Size: [n_points, 3]
        const arma::u32_vec &sub_cloud_ind = arma::u32_vec(),                // Sub-cloud index, 0-based, Length: [n_sub]
        const arma::u32_vec &point_ind = arma::u32_vec(),                    // Mapping "rx_points" to "points_out", 1-based, Length: [ n_points_out ]
        const std::vector<bool> &subdiv_flag_in = std::vector<bool>(),       // Optional: List of beam to subdivide, [n_ray], empty = none
        float max_path_length = 10e3,                                        // Maximum path length
        float min_gain_dB = -140.0f,                                         // Minimum gain below which a path is terminated
        uint8_t min_segments = 0,                                            // Minimum number of segment required to commit a path
        bool ignore_direct_path = false);                                    // Flag to ignore all paths that have no reflections (covered separately by calc_diffraction_gain)

}

#endif