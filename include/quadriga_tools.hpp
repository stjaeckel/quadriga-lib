// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_tools_H
#define quadriga_tools_H

#include <armadillo>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "quadriga_common.hpp"

// If arma::uword and size_t are not the same width (e.g. 64 bit), the compiler will throw an error here
// This allows the use of "uword", "size_t" and "unsigned long long" interchangeably
// This requires a 64 bit platform, but will compile on Linux, Windows and macOS
static_assert(sizeof(arma::uword) == sizeof(unsigned long long), "arma::uword and unsigned long long have different sizes");
static_assert(sizeof(size_t) == sizeof(unsigned long long), "size_t and unsigned long long have different sizes");

namespace quadriga_lib
{
    // ---- Site-specific simulation tools ----

    // Class for one propagation path: interaction points, transfer coefficients and interaction types
    // - Holds up to 255 interaction points (segments) and coefficients for 1 to 127 frequencies; origin and destination are not stored
    // - Coefficients per frequency: polarization transfer matrix in EM mode (8 values), complex pressure in scalar mode (2 values)
    // - Built by ray_progress, stored in QRT files by qrt_append
    class path
    {
    private:
        uint8_t nFRQ = 1;                                                   // Bit 7: scalar flag; bits 0-6: number of frequencies
        uint8_t nSEG = 0;                                                   // Number of interaction points
        uint8_t interact_type[2] = {0, 0};                                  // Type codes of the first 2 interactions
        float len_acc = 0.0f;                                               // Length from the origin to the last point in m
        float xprmat[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}; // EM: matrix of frequency 0, column-major; scalar: frequencies 0-3
        float *data = nullptr;                                              // Data buffer, layout below

        // Data buffer EM:
        // ┌─────────────────────────────────────────────────────┐
        // │ Coordinates: [x,y,z] × nSEG = 12×nSEG bytes         │
        // ├─────────────────────────────────────────────────────┤
        // │ Jones: [ReVV,ImVV,ReHV,ImHV,ReVH,ImVH,ReHH,ImHH]    │
        // │        × nFREQ-1 = 32×(nFREQ-1) bytes               │
        // ├─────────────────────────────────────────────────────┤
        // | Interactions: 4 * ((nSEG+1) / 4) bytes, nSEG > 2    │
        // └─────────────────────────────────────────────────────┘

        // Data buffer SCALAR:
        // ┌─────────────────────────────────────────────────────┐
        // │ Coordinates: [x,y,z] × nSEG = 12×nSEG bytes         │
        // ├─────────────────────────────────────────────────────┤
        // │ Coeff: [Re,Im] × (nFREQ-4) = 8×(nFREQ-4) bytes      │
        // ├─────────────────────────────────────────────────────┤
        // | Interactions: 4 * ((nSEG+1) / 4) bytes, nSEG > 2    │
        // └─────────────────────────────────────────────────────┘

    public:
        unsigned i_cir = 0; // Index of the CIR the path belongs to, 0-based
        uint8_t n_ref = 0;  // Number of reflections
        uint8_t n_tra = 0;  // Number of transmissions (refractions)
        uint8_t n_sub = 0;  // Number of subdivisions
        uint8_t n_sct = 0;  // Number of scattering events

        path() = default;                       // EM path without points, 1 frequency
        path(path &&other) noexcept;            // Move constructor; other is left without points
        path(const path &other);                // Copy constructor
        path &operator=(path &&other) noexcept; // Move assignment; other is left without points
        path &operator=(const path &other);     // Copy assignment
        void free();                            // Releases the buffer: 0 points, 1 frequency, EM mode
        ~path() { free(); }                     // Destructor

        size_t n_seg() const { return (size_t)nSEG; }         // Number of interaction points
        size_t n_freq() const { return size_t(nFRQ & 0x7F); } // Number of frequencies
        bool is_scalar() const { return (nFRQ & 0x80) != 0; } // True in scalar mode

        // Reset the path: points at the origin, coefficients of value one, counters and length 0
        void init(
            size_t segments = 0,    // Number of interaction points, 0-255
            size_t frequencies = 1, // Number of frequencies, 1-127
            bool scalar = false);   // Scalar mode instead of EM mode

        // Create a path as set by init
        path(
            size_t segments,        // Number of interaction points, 0-255
            size_t frequencies = 1, // Number of frequencies, 1-127
            bool scalar = false);   // Scalar mode instead of EM mode

        // Pointer to the coordinates {x, y, z} in m of interaction point seg, 0-based
        const float *coord(size_t seg = 0) const; // Read only
        float *coord(size_t seg = 0);             // Read and write

        // Coordinate x (0 = x, 1 = y, 2 = z) of the last point in m; NaN for a path without points
        float operator()(unsigned x) const { return (nSEG > 0 && x < 3 && data) ? data[(size_t(nSEG) - 1) * 3 + x] : NAN; }

        float length() const { return len_acc; }      // Stored length from the origin to the last point in m
        void set_length(float val) { len_acc = val; } // Sets the stored length in m

        // Length of the path from the origin O through the interaction points to the destination D in m
        // - Without O: stored length plus the distance from the last point to D; NaN for a path without points
        // - With O: computes all legs and updates the stored length
        float calc_length(float Dx, float Dy, float Dz) const;                         // Without O
        float calc_length(float Dx, float Dy, float Dz, float Ox, float Oy, float Oz); // With O
        float calc_length(const float *D, const float *O = nullptr);                   // Positions as {x, y, z}

        // Pointer to the coefficients of frequency i_freq, 0-based: 8 values (EM, column-major) or 2 values (scalar)
        const float *polmat(size_t i_freq = 0) const; // Read only
        float *polmat(size_t i_freq = 0);             // Read and write

        // Apply an interaction to the coefficients of one frequency and return the new gain
        // - Multiplies the coefficients from the left by coeff_update and scales their power by gain_update
        float polmat_update(
            const float *coeff_update = nullptr, // Interaction, 8 values (EM) or 2 values (scalar); nullptr: none
            float gain_update = 1.0f,            // Power gain of the interaction, linear
            size_t i_freq = 0,                   // Frequency index, 0-based
            float freq = 0.0f,                   // Frequency in Hz; 0: returned gain without free-space loss
            float len = 0.0f);                   // Path length in m for the free-space loss; 0: stored length

        // Power gain of the path at one frequency
        float calc_gain(
            float freq = 0.0f,       // Frequency in Hz; 0: without free-space loss
            size_t i_freq = 0,       // Frequency index, 0-based
            float len = 0.0f) const; // Path length in m for the free-space loss; 0: stored length

        // Copy the path into another object
        // - Returns the stored length in m
        float duplicate(
            path &target) const; // Output: Copy of the path

        // Copy the path with one more interaction point into another object
        // - The counters are copied unchanged; the caller updates them
        // - Returns the new stored length in m; the first point adds nothing to it
        float extend(
            path &target,            // Output: Extended copy of the path
            float x,                 // x-coordinate of the new point in m
            float y,                 // y-coordinate of the new point in m
            float z,                 // z-coordinate of the new point in m
            uint8_t type = 0) const; // Interaction type code of the new point

        // Interaction type codes, one per interaction point (codes: see ray_state_update)
        std::vector<uint8_t> interaction_type_codes() const;                // Returns the codes, [n_seg]
        void set_interaction_type_codes(const std::vector<uint8_t> &codes); // Sets the codes, [n_seg]
    };
    static_assert(sizeof(path) == 56, "path must be exactly 56 bytes");

    // Calculate the diffraction gain of links in a triangle mesh
    // - Estimates how much of the Fresnel ellipsoid between Tx and Rx is blocked, with a weighted sum over arcs
    // - Each arc loses power at the faces it crosses; sub-meshes speed up the search for these faces
    template <typename dtype>
    void calc_diffraction_gain(
        const arma::Mat<dtype> &tx_pos,                                      // Tx positions in m, one row per link, [n_pos, 3]
        const arma::Mat<dtype> &rx_pos,                                      // Rx positions in m, one row per link, [n_pos, 3]
        const arma::Mat<dtype> &mesh,                                        // Triangle mesh in m, [n_mesh, 9]
        const arma::uvec &mtl_ind,                                           // Material of each face, 1-based, 0 = none, [n_mesh]
        const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop, // Material table (csv_prop of obj_read)
        double center_freq,                                                  // Center frequency in Hz; "scalar": acoustic frequency
        int lod = 2,                                                         // Level of detail, 0-7; 0 = direct line only, 4 = finest
        const flag_list &flags = {},                                         // Options "scalar", "fspl", "phase", "verbose"; default: none
        arma::Col<dtype> *gain = nullptr,                                    // Optional output: Power gain, linear, [n_pos]
        arma::Mat<dtype> *polmat = nullptr,                                  // Optional output: Polarization transfer matrix, [8, n_pos], with "scalar" [2, n_pos]
        arma::Cube<dtype> *coord = nullptr,                                  // Optional output: Diffraction path in m without Tx and Rx, [3, n_seg-1, n_pos]
        double thin_slab_threshold = 0.0,                                    // Round-trip amplitude in a layer at or above which its inner bounces are summed; 0 = always
        const arma::u32_vec &sub_mesh_ind = {},                              // First row of each sub-mesh, 0-based, [n_sub]
        int use_kernel = 0,                                                  // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA
        int gpu_id = 0);                                                     // CUDA device ID

    // Return the RGB values of a named colormap
    // - Maps: jet, parula, winter, hot, turbo, copper, spring, cool, gray, autumn, summer
    // - Returns RGB values from 0 to 255, one row per color, [64, 3] or with "high" [256, 3]
    arma::uchar_mat colormap(
        const std::string &map,       // Name of the map
        const flag_list &flags = {}); // Options "high"; default: none

    // Combine the interaction points of the two halves of paths over an IRS
    // - Joins every path from Tx to the IRS with every path from the IRS to Rx, with the IRS position in between
    // - With the active_path_out output of get_channels_irs as active_path, the points match the paths of that function
    template <typename dtype>
    void combine_irs_coord(
        const double_mat &irs_pos,                  // IRS position in m, [3, 1] or [1, 3]
        const arma::u32_vec &n_interact_1,          // Number of interaction points per path, Tx to IRS, [n_path_1]
        const arma::Mat<dtype> &interact_coord_1,   // Interaction points in m, Tx to IRS, [3, sum(n_interact_1)]
        const arma::u32_vec &n_interact_2,          // Number of interaction points per path, IRS to Rx, [n_path_2]
        const arma::Mat<dtype> &interact_coord_2,   // Interaction points in m, IRS to Rx, [3, sum(n_interact_2)]
        arma::u32_vec &n_interact,                  // Output: Number of interaction points per combined path, [n_path_irs]
        arma::Mat<dtype> &interact_coord,           // Output: Interaction points in m, [3, sum(n_interact)]
        const flag_list &flags = {},                // Options "reverse1", "reverse2"; default: none
        const std::vector<bool> &active_path = {}); // Combinations to keep; empty: all, [n_path_1 * n_path_2]

    // Calculate the length, angles and bounce points of paths from their interaction points
    // - A path runs from Tx through its interaction points to Rx
    // - A LOS path gets the midpoint between Tx and Rx as first and last bounce (FBS, LBS)
    template <typename dtype>
    void coord2path(
        const double_mat &tx_pos,                             // Tx position in m, [3, 1] or [1, 3]
        const double_mat &rx_pos,                             // Rx position in m, [3, 1] or [1, 3]
        const arma::u32_vec &n_interact,                      // Number of interaction points per path, 0 = LOS, [n_path]
        const arma::Mat<dtype> &interact_coord,               // Interaction points in m, path after path, [3, sum(n_interact)]
        const flag_list &flags = {},                          // Options "reverse"; default: none
        arma::Col<dtype> *path_length = nullptr,              // Optional output: Length from Tx to Rx in m, [n_path]
        arma::Mat<dtype> *fbs_pos = nullptr,                  // Optional output: First interaction point in m, [3, n_path]
        arma::Mat<dtype> *lbs_pos = nullptr,                  // Optional output: Last interaction point in m, [3, n_path]
        arma::Mat<dtype> *path_angles = nullptr,              // Optional output: {AOD, EOD, AOA, EOA} in rad, [n_path, 4]
        std::vector<arma::Mat<dtype>> *path_coord = nullptr); // Optional output: All points with Tx and Rx in m, n_path matrices [3, n_interact + 2]

    // Build a triangle mesh of a cube
    // - The default is a box of 2 x 2 x 2 m centered at the origin; it is scaled, rotated and moved, in this order
    // - Returns the mesh with outward normals, [12 * n_div^2, 9]
    template <typename dtype = double>
    arma::Mat<dtype> cube(
        const double_list &scale = {1.0},              // Scale factors {x, y, z}, or one for all axes; empty: 1
        const double_list &rotation = {0.0, 0.0, 0.0}, // Euler angles {x, y, z} in rad; empty: none
        const double_list &location = {0.0, 0.0, 0.0}, // Position of the center {x, y, z} in m; empty: origin
        const arma::uword n_div = 1);                  // Subdivisions per edge

    // Build a triangle mesh of a sphere from a subdivided icosahedron
    // - The faces have nearly equal size and can serve as ray tubes that cover all directions
    // - Returns the mesh with outward normals, [n_face, 9] with n_face = 20 * n_div^2
    template <typename dtype = double>
    arma::Mat<dtype> icosphere(
        arma::uword n_div = 1,               // Subdivisions per edge of the icosahedron
        double radius = 1.0,                 // Radius in m
        const flag_list &flags = {},         // Options "xyz"; default: none
        arma::Mat<dtype> *center = nullptr,  // Optional output: Face centers in m, [n_face, 3]
        arma::Col<dtype> *length = nullptr,  // Optional output: Distance of the face centers from the sphere center in m, [n_face]
        arma::Mat<dtype> *trivec = nullptr,  // Optional output: Corners of each face relative to its center in m, [n_face, 9]
        arma::Mat<dtype> *tridir = nullptr); // Optional output: Directions of the corner rays, {az, el} in rad, [n_face, 6], or with "xyz" Cartesian, [n_face, 9]

    // Problem found by mesh_check
    struct mesh_finding
    {
        std::string type; // "open", "inside_out", "overlap" or "sheets"
        arma::uvec obj;   // IDs of all objects involved, as in obj_ind, ascending
        arma::vec pos;    // Location of the problem in m, [3]
        double size;      // Overlap: diameter of the largest shared ball found in m; otherwise 0
    };

    // Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh
    // - Overlaps are reported for solids only; faces of a material with thk > 0 are sheets
    // - Three or more sheets less than 1 mm apart in a shared area are a problem, two are allowed
    // - Returns one entry per problem: open, then inside-out objects, overlaps from large to small, then sheets
    template <typename dtype>
    std::vector<mesh_finding> mesh_check(
        const arma::Mat<dtype> &mesh,                                             // Triangle mesh in m, [n_mesh, 9]
        const arma::uvec &obj_ind,                                                // Object ID of each face, any values, [n_mesh]
        const arma::uvec &mtl_ind = {},                                           // Material of each face, 1-based, 0 = none, [n_mesh]
        const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop = {}, // Material table (csv_prop of obj_read); only thk is used
        double tolerance = 0.0005);                                               // Diameter of the smallest shared ball that counts as overlap in m

    // Write a triangle mesh as a Mitsuba 3 scene for Sionna RT
    // - Writes the XML file and a folder <stem>_meshes next to it with one PLY file per object
    // - An object with faces of several materials becomes one object per material
    template <typename dtype>
    void mitsuba_xml_write(
        const std::string &fn,                     // Path of the XML file, ending in .xml
        const arma::Mat<dtype> &vert_list,         // Vertices in m, [n_vert, 3]
        const arma::umat &face_ind,                // Corners of each face as rows of vert_list, 0-based, [n_mesh, 3]
        const arma::uvec &obj_ind,                 // Object of each face, 0-based, [n_mesh]
        const arma::uvec &mtl_ind,                 // Material of each face, 1-based, 0 not allowed, [n_mesh]
        const std::vector<std::string> &obj_names, // Object names, [max(obj_ind) + 1]
        const std::vector<std::string> &mtl_names, // Material names, [max(mtl_ind)]
        const flag_list &flags = {},               // Options "itu"; default: none
        const arma::Mat<dtype> &bsdf = {});        // Principled BSDF values for rendering in Mitsuba, [n_mtl, 17]

    // Read a Wavefront OBJ file with its geometry and materials
    // - Reads triangles only; returns the faces as a mesh and as a vertex list with indices
    // - Visual materials (mtl_*, bsdf) come from the MTL file next to the OBJ file
    // - Propagation materials (csv_*) come from a CSV file or the built-in ITU-R P.2040 table, matched by name
    // - Returns the number of faces n_mesh
    template <typename dtype = double>
    arma::uword obj_read(
        const std::string &fn,                                                    // Path of the OBJ file; empty: only the material table is read
        const std::string &fn_csv = "",                                           // Path of the material table (CSV); empty: built-in table
        const flag_list &flags = {},                                              // Options "strictmtl"; default: none
        arma::Mat<dtype> *mesh = nullptr,                                         // Optional output: Triangle mesh in m, [n_mesh, 9]
        arma::Mat<dtype> *vert_list = nullptr,                                    // Optional output: Vertices in m, [n_vert, 3]
        arma::umat *face_ind = nullptr,                                           // Optional output: Corners of each face as rows of vert_list, 0-based, [n_mesh, 3]
        arma::uvec *obj_ind = nullptr,                                            // Optional output: Object of each face, 0-based, [n_mesh]
        std::vector<std::string> *obj_names = nullptr,                            // Optional output: Object names in file order
        arma::uvec *mtl_ind = nullptr,                                            // Optional output: Visual material of each face, 1-based, 0 = none, [n_mesh]
        std::vector<std::string> *mtl_names = nullptr,                            // Optional output: Names of the visual materials, [n_mtl]
        arma::Mat<dtype> *bsdf = nullptr,                                         // Optional output: Principled BSDF values of the visual materials, [n_mtl, 17]
        arma::uvec *csv_ind = nullptr,                                            // Optional output: Table material of each face, 1-based, 0 = none, [n_mesh]
        std::vector<std::string> *csv_names = nullptr,                            // Optional output: Names of all materials of the table, [n_csv]
        std::unordered_map<std::string, std::vector<dtype>> *csv_prop = nullptr); // Optional output: Material table, n_csv values per column name

    // Write a triangle mesh with its objects and materials as a Wavefront OBJ file
    // - The geometry is given either as mesh or as vert_list with face_ind
    // - With materials, also writes the MTL file, and with csv_names the material table as a CSV file
    // - The faces of one object must follow each other
    template <typename dtype>
    void obj_write(
        const std::string &fn,                                                    // Path of the OBJ file, ending in .obj; empty: only outputs
        const flag_list &flags = {},                                              // Options "split", "defaults"; default: none
        const arma::Mat<dtype> &mesh = {},                                        // Triangle mesh in m, [n_mesh, 9]
        const arma::uvec &obj_ind = {},                                           // Object of each face, 0-based; empty: one object, [n_mesh]
        const arma::uvec &mtl_ind = {},                                           // Visual material of each face, 1-based, 0 = none, [n_mesh]
        const std::vector<std::string> &obj_names = {},                           // Object names, at least max(obj_ind) + 1
        const std::vector<std::string> &mtl_names = {},                           // Names of the visual materials, at least max(mtl_ind)
        const arma::Mat<dtype> &vert_list = {},                                   // Vertices in m, [n_vert, 3]
        const arma::umat &face_ind = {},                                          // Corners of each face as rows of vert_list, 0-based, [n_mesh, 3]
        const arma::Mat<dtype> &bsdf = {},                                        // Principled BSDF values of the visual materials; empty: gray, [n_mtl, 17]
        double threshold = 0.001,                                                 // Distance in m below which corners of an object are merged
        const arma::uvec &csv_ind = {},                                           // Table material of each face, 1-based, 0 = none, [n_mesh]
        const std::vector<std::string> &csv_names = {},                           // Names of all materials of the table, [n_csv]
        const std::unordered_map<std::string, std::vector<dtype>> &csv_prop = {}, // Material table, n_csv values per column name
        arma::Mat<dtype> *vert_list_out = nullptr,                                // Optional output: Vertices as written in m, [n_vert, 3]
        arma::umat *face_ind_out = nullptr);                                      // Optional output: Corners of each face as rows of vert_list_out, 0-based, [n_mesh, 3]

    // Turn a path into a tube mesh for display
    // - Shows paths, e.g. from coord2path, in 3D viewers such as Blender
    // - Points closer than 2 * radius to the previous point used are left out; the end point is always used
    // - Returns the mesh with outward normals, two triangles per quad, [2 * n_quad, 9]
    template <typename dtype>
    arma::Mat<dtype> path_to_tube(
        const arma::Mat<dtype> &path_coord, // Points of the path in m, [3, n_coord]
        double radius = 1.0,                // Tube radius in m
        arma::uword n_edges = 5,            // Corners of each ring, at least 3
        arma::Mat<dtype> *vert = nullptr,   // Optional output: Ring corners in m, [3, n_ring * n_edges]
        arma::umat *faces = nullptr);       // Optional output: Quads as 4 column indices into vert, 0-based, [4, n_quad]

    // Build a triangle mesh of a plane
    // - The default is a square of 2 x 2 m in the x-y plane centered at the origin, with normals in +z direction
    // - The plane is scaled, rotated and moved, in this order
    // - Returns the mesh, [2 * n_div^2, 9]
    template <typename dtype = double>
    arma::Mat<dtype> plane(
        const double_list &scale = {1.0},              // Scale factors {x, y}, or one for both axes; a third value is ignored; empty: 1
        const double_list &rotation = {0.0, 0.0, 0.0}, // Euler angles {x, y, z} in rad; empty: none
        const double_list &location = {0.0, 0.0, 0.0}, // Position of the center {x, y, z} in m; empty: origin
        const arma::uword n_div = 1);                  // Subdivisions per edge

    // Calculate the axis-aligned bounding boxes of the sub-clouds of a point cloud
    // - Returns one row {x_min, x_max, y_min, y_max, z_min, z_max} in m per sub-cloud, [n_sub, 6] before padding
    template <typename dtype>
    arma::Mat<dtype> point_cloud_aabb(
        const arma::Mat<dtype> &points,          // Points in m, [n_points, 3]
        const arma::u32_vec &sub_cloud_ind = {}, // First row of each sub-cloud, 0-based; empty: one box, [n_sub]
        arma::uword vec_size = 1);               // Rows are padded with zeros to a multiple of this; 1 = no padding

    // Sort a point cloud into spatial clusters (sub-clouds) for fast intersection tests
    // - Splits the cloud until no sub-cloud has more than target_size points, where possible
    // - Padding points lie at the center of their sub-cloud
    // - Returns the number of sub-clouds n_sub
    template <typename dtype>
    arma::uword point_cloud_segmentation(
        const arma::Mat<dtype> &points,        // Points in m, [n_points, 3]
        arma::Mat<dtype> &points_out,          // Output: Points sorted by sub-cloud, with padding, [n_points_out, 3]
        arma::u32_vec &sub_cloud_ind,          // Output: First row of each sub-cloud in points_out, 0-based, [n_sub]
        arma::uword target_size = 1024,        // Largest number of points per sub-cloud before padding
        arma::uword vec_size = 1,              // Points per sub-cloud are padded to a multiple of this (e.g. 8 for AVX2); 1 = no padding
        arma::u32_vec *forward_ind = nullptr,  // Optional output: Row in points of each row of points_out, 1-based, 0 = padding, [n_points_out]
        arma::u32_vec *reverse_ind = nullptr); // Optional output: Row in points_out of each row of points, 0-based, [n_points]

    // Test whether points lie inside the objects of a mesh
    // - The objects must be closed and have outward normals; mesh_check finds objects that are not
    // - Returns 0 for a point outside; for a point inside 1, or with obj_ind the object index plus 1, [n_points]
    template <typename dtype>
    arma::uvec point_inside_mesh(
        const arma::Mat<dtype> &points, // Points in m, [n_points, 3]
        const arma::Mat<dtype> &mesh,   // Triangle mesh in m, [n_mesh, 9]
        const arma::uvec &obj_ind = {}, // Object of each face, 0-based, [n_mesh]
        double distance = 0.0);         // Distance to a face in m below which a point counts as inside, 0-20

    // Commit the paths of a launch configuration that reach a receiver
    // - Appends one path to paths_commit for every pair of a ray tube and an Rx point inside it
    // - Skips an Rx behind the plane of the first-hit face, paths that are too long or too weak, and rays marked for subdivision
    // - The member i_cir of a new path is the 0-based index of the Rx point
    // - Returns the number of new paths n_commit
    arma::uword ray_commit(
        const std::vector<quadriga_lib::path> &paths,                        // Paths of the rays, [n_ray]
        std::vector<quadriga_lib::path> &paths_commit,                       // Committed paths, updated in place: n_commit entries appended
        const arma::fmat &mesh,                                              // Triangle mesh in m, [n_mesh, 9]
        const std::unordered_map<std::string, std::vector<float>> &mtl_prop, // Material table (csv_prop of obj_read)
        const arma::fvec &center_freq,                                       // Center frequencies in Hz, 1 to 127 values, [n_freq]
        const arma::fmat &orig,                                              // Ray origins in m, [n_ray, 3]
        const arma::u32_vec &fbs_ind,                                        // Face of the first hit, 1-based, 0 = no hit, [n_ray]
        const arma::fmat &trivec,                                            // Corners of the wavefront relative to the origin in m, [n_ray, 9]
        const arma::fmat &tridir,                                            // Directions of the corner rays, Cartesian, [n_ray, 9]
        const arma::Col<short> &mtl_ind_current,                             // State word of the current medium, 0 = outside, [n_ray]
        const arma::fmat &rx_points,                                         // Rx points in m, [n_point, 3]
        const arma::u32_vec &sub_cloud_ind = {},                             // First row of each sub-cloud, 0-based, [n_sub]
        const arma::u32_vec &point_ind = {},                                 // Original row of each Rx point, 1-based, 0 = padding (forward_ind of point_cloud_segmentation), [n_point]
        const std::vector<bool> &subdiv_flag_in = {},                        // Rays marked for subdivision; empty: none, [n_ray]
        float max_path_length = 10e3,                                        // Maximum path length including the leg to the Rx in m
        float min_gain_dB = -140.0f,                                         // Minimum path gain at center_freq[0] in dB
        uint8_t min_segments = 0,                                            // Minimum number of interaction points of a path, 0-255
        bool ignore_direct_path = false);                                    // Skip paths without reflection and scattering

    // Seed a sphere of rays from a point source
    // - Launches rays in all directions with nearly uniform density, from a small sphere around the source
    // - mesh and rx_points only limit the radius of this sphere, so that it stays clear of them
    // - Returns the number of rays n_ray = 20 * n_div^2, close to the target
    arma::uword ray_init(
        arma::uword n_ray_target,                         // Target number of rays
        arma::uword n_freq,                               // Number of frequencies, at least 1; with paths at most 127
        const arma::fmat &orig_pos,                       // Source position in m, [3, 1] or [1, 3]
        float max_path_length,                            // Maximum ray length in m
        const flag_list &flags = {},                      // Options "scalar"; default: none
        arma::fmat *orig = nullptr,                       // Optional output: Ray origins in m, [n_ray, 3]
        arma::fmat *dest = nullptr,                       // Optional output: Ray destinations in m, [n_ray, 3]
        arma::fmat *trivec = nullptr,                     // Optional output: Corners of the wavefront relative to the origin in m, [n_ray, 9]
        arma::fmat *tridir = nullptr,                     // Optional output: Directions of the corner rays, Cartesian, [n_ray, 9]
        arma::Col<short> *mtl_ind_prev = nullptr,         // Optional output: State word of the previous medium, all 0, [n_ray]
        arma::Col<short> *mtl_ind_current = nullptr,      // Optional output: State word of the current medium, all 0, [n_ray]
        arma::Col<short> *mtl_ind_buffer = nullptr,       // Optional output: State word of the deferred medium, all 0, [n_ray]
        arma::fcube *path_dir_prev = nullptr,             // Optional output: Ray directions, unit vectors, [n_ray, 3, n_freq]
        arma::fmat *acc_dist = nullptr,                   // Optional output: Distances inside a layer, all 0, [n_ray, 1 + n_freq]
        std::vector<quadriga_lib::path> *paths = nullptr, // Optional output: Paths without interaction points, [n_ray]
        const arma::fmat &mesh = {},                      // Triangle mesh in m, [n_mesh, 9]
        const arma::u32_vec &sub_mesh_ind = {},           // First row of each sub-mesh, 0-based, [n_sub]
        const arma::fmat &aabb = {},                      // Bounding boxes of the sub-meshes in m, [n_sub, 6]
        const arma::fmat &rx_points = {});                // Rx points in m, [n_point, 3]

    // Calculate reflection, transmission, or refraction of EM/acoustic waves at mesh surfaces
    // - Handles one face hit per ray, from the first and second hit (FBS, SBS) of ray_triangle_intersect
    // - Assumes air wherever the mesh names no material; ray_state_update corrects this for rays inside a medium
    // - Spreading loss and the loss inside solids are not included
    // - Outputs have n_rayN = n_ray rays, or with "compact" only those with a hit
    template <typename dtype>
    void ray_mesh_interact(
        int interaction_type,                                                // 0, 1, 2 = EM reflection, transmission, refraction; 3, 4, 5 = scalar reflection, transmission, refraction
        double center_freq,                                                  // Center frequency in Hz; types 3-5: acoustic frequency
        const arma::Mat<dtype> *orig,                                        // Ray origins in m, [n_ray, 3]
        const arma::Mat<dtype> *dest,                                        // Ray destinations in m, [n_ray, 3]
        const arma::Mat<dtype> *mesh,                                        // Triangle mesh in m, [n_mesh, 9]
        const arma::uvec *mtl_ind,                                           // Material of each face, 1-based, 0 = air; nullptr: all air, [n_mesh]
        const std::unordered_map<std::string, std::vector<dtype>> *mtl_prop, // Material table (csv_prop of obj_read); nullptr: air
        const arma::u32_vec *fbs_ind,                                        // Face of the first hit, 1-based, 0 = no hit, [n_ray]
        const arma::u32_vec *sbs_ind,                                        // Face of the second hit, 1-based, 0 = none, [n_ray]
        const flag_list &flags = {},                                         // Options "compact"; default: none
        const arma::Mat<dtype> *trivec = nullptr,                            // Corners of the wavefront relative to orig in m, [n_ray, 9]
        const arma::Mat<dtype> *tridir = nullptr,                            // Directions of the corner rays, {az, el} in rad, [n_ray, 6], or Cartesian, [n_ray, 9]
        arma::Mat<dtype> *origN = nullptr,                                   // Optional output: New origins in m, [n_rayN, 3]
        arma::Mat<dtype> *destN = nullptr,                                   // Optional output: New destinations in m, [n_rayN, 3]
        arma::Mat<dtype> *fbsN = nullptr,                                    // Optional output: First hit in m, [n_rayN, 3]
        arma::Mat<dtype> *sbsN = nullptr,                                    // Optional output: Second hit in m, [n_rayN, 3]
        arma::Col<dtype> *gainN = nullptr,                                   // Optional output: Power gain, linear, [n_rayN]
        arma::Mat<dtype> *polmatN = nullptr,                                 // Optional output: Polarization transfer matrix, [8, n_rayN], scalar types [2, n_rayN]
        arma::Mat<dtype> *trivecN = nullptr,                                 // Optional output: New wavefront corners relative to origN in m, [n_rayN, 9]
        arma::Mat<dtype> *tridirN = nullptr,                                 // Optional output: New directions of the corner rays, format of tridir, [n_rayN, 6] or [n_rayN, 9]
        arma::Col<dtype> *fbs_angleN = nullptr,                              // Optional output: Angle between ray and face at the FBS in rad, [n_rayN]
        arma::Col<dtype> *thicknessN = nullptr,                              // Optional output: Distance from FBS to SBS in m, [n_rayN]
        arma::Col<dtype> *edge_lengthN = nullptr,                            // Optional output: Longest edge of the ray tube at the new origin in m, Inf for a partial hit, [n_rayN]
        arma::Mat<dtype> *normal_vecN = nullptr,                             // Optional output: Face normals at FBS and SBS, [n_rayN, 6]
        std::vector<uint8_t> *out_typeN = nullptr,                           // Optional output: Interaction type code, 0 = no hit, [n_rayN]
        arma::Mat<dtype> *path_dirN = nullptr,                               // Optional output: Path direction with refraction, [n_rayN, 3]
        arma::u32_vec *ray_indN = nullptr);                                  // Optional output: Input ray of each output ray, 0-based, [n_rayN]

    // Find the points that lie inside ray tubes
    // - A ray tube starts with the triangle trivec at its origin and widens along the corner rays tridir
    template <typename dtype>
    void ray_point_intersect(
        const arma::Mat<dtype> &points,                       // Points in m, [n_points, 3]
        const arma::Mat<dtype> &orig,                         // Ray origins in m, [n_ray, 3]
        const arma::Mat<dtype> &trivec,                       // Corners of the wavefront relative to the origin in m, [n_ray, 9]
        const arma::Mat<dtype> &tridir,                       // Directions of the corner rays, Cartesian, [n_ray, 9]
        std::vector<unsigned> *hit_ind = nullptr,             // Optional output: Rays that contain each point, 0-based, point after point, [n_hit]
        arma::u32_vec *hit_offset = nullptr,                  // Optional output: Start of the rays of each point in hit_ind, 0-based, [n_points + 1]
        arma::u32_vec *hit_count = nullptr,                   // Optional output: Number of rays that contain each point, [n_points]
        std::vector<arma::u32_vec> *hits_per_point = nullptr, // Optional output: Rays of each point, 0-based, one vector per point, [n_points]
        const arma::u32_vec &sub_cloud_ind = {},              // First row of each sub-cloud, 0-based, [n_sub]
        int use_kernel = 0,                                   // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA
        int gpu_id = 0);                                      // CUDA device ID

    // Advance a ray set by one interaction, spawning reflected, transmitted, and subdivided rays
    // - Rays that miss the mesh, fall below the minimum gain or reach a limit are dropped; rays marked for subdivision are split
    // - All arguments "updated in place" have n_ray rows on entry, n_out on return; no rows: end of the trace
    // - center_freq[0] defines the geometry; the other frequencies only get their own coefficients
    // - Returns {n_hit, n_subdiv, n_reflect, n_transmit}; n_out = 4 * n_subdiv + n_reflect + n_transmit
    std::array<unsigned, 4> ray_progress(
        const arma::fmat &mesh,                                              // Triangle mesh in m, [n_mesh, 9]
        const arma::uvec &mtl_ind,                                           // Material of each face, 1-based, 0 = air, [n_mesh]
        const std::unordered_map<std::string, std::vector<float>> &mtl_prop, // Material table (csv_prop of obj_read)
        const arma::fvec &center_freq,                                       // Center frequencies in Hz, 1 to 127 values, [n_freq]
        const arma::fmat &orig_pos,                                          // Source position in m, [3, 1] or [1, 3]
        arma::fmat &orig,                                                    // Ray origins in m, updated in place, [n_ray, 3]
        arma::fmat &dest,                                                    // Ray destinations in m, updated in place, [n_ray, 3]
        arma::Col<short> &mtl_ind_prev,                                      // State word of the previous medium, updated in place, [n_ray]
        arma::Col<short> &mtl_ind_current,                                   // State word of the current medium, updated in place, [n_ray]
        arma::Col<short> &mtl_ind_buffer,                                    // State word of the deferred medium, updated in place, [n_ray]
        arma::fcube &path_dir_prev,                                          // Ray directions, updated in place, [n_ray, 3, n_freq]
        arma::fmat &acc_dist,                                                // Distances inside the layer in m: geometric, then refracted per frequency, updated in place, [n_ray, 1 + n_freq]
        std::vector<quadriga_lib::path> &paths,                              // Paths of the rays, updated in place, [n_ray]
        const flag_list &flags = {},                                         // Options "refract", "scalar"; default: none
        arma::fmat *trivec = nullptr,                                        // Corners of the wavefront relative to the origin in m, updated in place; nullptr: no ray tubes, [n_ray, 9]
        arma::fmat *tridir = nullptr,                                        // Directions of the corner rays, Cartesian, updated in place, [n_ray, 9]
        const arma::u32_vec &sub_mesh_ind = {},                              // First row of each sub-mesh, 0-based, [n_sub]
        const arma::fmat &aabb = {},                                         // Bounding boxes of the sub-meshes in m; empty: computed here, [n_sub, 6]
        uint8_t max_interactions = 20,                                       // Maximum interactions per ray, 0-255
        uint8_t max_reflections = 10,                                        // Maximum reflections per ray, 0-255
        uint8_t max_transmissions = 10,                                      // Maximum transmissions or refractions per ray, 0-255
        uint8_t max_subdivisions = 2,                                        // Maximum subdivisions per ray, 0-255
        float min_gain_dB = -140.0f,                                         // Minimum path gain at center_freq[0] in dB
        float subdivision_tolerance = 3.0f,                                  // Longest edge of a ray tube in m before it is split
        float thin_slab_threshold = 0.15f,                                   // Round-trip amplitude in a layer at or above which its inner bounces are summed, 0-1; 0 = always
        const arma::u32_vec &n_interact_in = {},                             // Number of faces hit by each ray; empty: computed here, [n_ray]
        const arma::u32_vec &fbs_ind_in = {},                                // Face of the first hit, 1-based, 0 = no hit, [n_ray]
        const arma::u32_vec &sbs_ind_in = {},                                // Face of the second hit, 1-based, 0 = none, [n_ray]
        const std::vector<bool> &subdiv_flag_in = {});                       // Rays to split; empty: decided here, [n_ray]

    // Per-ray medium state machine with closed-form thin-slab (Fabry-Pérot) resolution
    // - Corrects the outputs of ray_mesh_interact for the medium each ray is in, and tracks this medium in state words
    // - Applies the loss and excess phase of the leg inside the medium that the ray leaves
    // - Sums the bounces inside a layer in closed form, or leaves them to the ray tracer (eps)
    // - Names ending in N have one entry per output ray of ray_mesh_interact, the other ray data one per input ray
    template <typename dtype>
    void ray_state_update(
        int interaction_type,                                                // 0, 1, 2 = EM reflection, transmission, refraction; 3, 4, 5 = scalar reflection, transmission, refraction
        double center_freq,                                                  // Center frequency in Hz; types 3-5: acoustic frequency
        const arma::Mat<dtype> *orig,                                        // Ray origins in m, [n_ray, 3]
        const arma::Mat<dtype> *dest,                                        // Ray destinations in m, [n_ray, 3]
        const arma::Mat<dtype> *fbsN,                                        // First hit in m, [n_rayN, 3]
        const arma::Mat<dtype> *sbsN,                                        // Second hit in m, [n_rayN, 3]
        const arma::u32_vec *n_interact,                                     // Number of faces between orig and dest, [n_ray]
        const arma::Col<dtype> *fbs_angleN,                                  // Angle between ray and face at the FBS in rad, [n_rayN]
        const arma::Mat<dtype> *normal_vecN,                                 // Face normals at FBS and SBS, [n_rayN, 6]
        const std::vector<uint8_t> *out_typeN,                               // Interaction type code of ray_mesh_interact, [n_rayN]
        const std::unordered_map<std::string, std::vector<dtype>> *mtl_prop, // Material table (csv_prop of obj_read)
        const arma::Col<short> *mtl_ind_fbsN,                                // Material of the FBS face, 1-based, 0 = air, [n_rayN]
        const arma::Col<short> *mtl_ind_sbsN,                                // Material of the SBS face, 1-based, 0 = air, [n_rayN]
        const arma::Col<short> *mtl_ind_prev_in = nullptr,                   // State word of the previous medium; nullptr: air, [n_ray]
        const arma::Col<short> *mtl_ind_current_in = nullptr,                // State word of the current medium; nullptr: air, [n_ray]
        const arma::Col<short> *mtl_ind_buffer_in = nullptr,                 // State word of the deferred medium; nullptr: none, [n_ray]
        const arma::Mat<dtype> *path_dir_prev = nullptr,                     // Ray directions before the hit, [n_ray, 3]
        const arma::Col<dtype> *acc_dist_geometric = nullptr,                // Geometric distance inside the layer in m; nullptr: 0, [n_ray]
        const arma::Col<dtype> *acc_dist_refracted = nullptr,                // Refracted distance inside the layer in m; nullptr: 0, [n_ray]
        arma::Col<short> *mtl_ind_prev_outN = nullptr,                       // Optional output: New word of the previous medium, [n_rayN]
        arma::Col<short> *mtl_ind_current_outN = nullptr,                    // Optional output: New word of the current medium, [n_rayN]
        arma::Col<short> *mtl_ind_buffer_outN = nullptr,                     // Optional output: New word of the deferred medium, [n_rayN]
        arma::Col<dtype> *gainN = nullptr,                                   // Power gain, linear, updated in place, [n_rayN]
        arma::Mat<dtype> *polmatN = nullptr,                                 // Polarization transfer matrix, updated in place, [8, n_rayN], scalar types [2, n_rayN]
        arma::Mat<dtype> *path_dirN = nullptr,                               // Path directions after the hit, updated in place, [n_rayN, 3]
        arma::Col<dtype> *acc_dist_geometricN = nullptr,                     // Optional output: New geometric distance in m, [n_rayN]
        arma::Col<dtype> *acc_dist_refractedN = nullptr,                     // Optional output: New refracted distance in m, [n_rayN]
        std::vector<uint8_t> *resolved_typeN = nullptr,                      // Optional output: Resolved type code, 0 = ray ends; may be out_typeN, [n_rayN]
        const arma::u32_vec *ray_indN = nullptr,                             // Input ray of each output ray, 0-based; nullptr: same order, [n_rayN]
        double eps = 0.15,                                                   // Round-trip amplitude in a layer at or above which its inner bounces are summed; 0 = always
        arma::Mat<dtype> *origN = nullptr,                                   // New origins in m, updated in place, [n_rayN, 3]
        arma::Mat<dtype> *destN = nullptr,                                   // New destinations in m, updated in place, [n_rayN, 3]
        const arma::Mat<dtype> *tridir = nullptr,                            // Directions of the corner rays before the hit, Cartesian, [n_ray, 9]
        arma::Mat<dtype> *tridirN = nullptr,                                 // Directions of the corner rays after the hit, Cartesian, updated in place, [n_rayN, 9]
        const std::vector<uint8_t> *verdict_inN = nullptr,                   // 1 = sum the inner bounces, 0 = do not; nullptr: decided by eps, [n_rayN]
        std::vector<uint8_t> *verdict_outN = nullptr);                       // Optional output: 1 where the inner bounces were summed, [n_rayN]

    // Compute the per-ray subdivision decision from the ray-tube footprint at the first bounce
    // - Marks a ray when its tube is too wide on the first-hit face, unless it is inside a medium or at a limit
    // - ray_progress makes the same decision when it gets no flags
    // - Returns true for each ray to split, always false without a hit, [n_ray]
    std::vector<bool> ray_subdivide_flag(
        const arma::fmat &mesh,                       // Triangle mesh in m, [n_mesh, 9]
        const arma::fmat &orig,                       // Ray origins in m, [n_ray, 3]
        const arma::fmat &dest,                       // Ray destinations in m, [n_ray, 3]
        const arma::u32_vec &fbs_ind,                 // Face of the first hit, 1-based, 0 = no hit, [n_ray]
        const arma::fmat &trivec,                     // Corners of the wavefront relative to the origin in m, [n_ray, 9]
        const arma::fmat &tridir,                     // Directions of the corner rays, Cartesian, [n_ray, 9]
        const std::vector<quadriga_lib::path> &paths, // Paths of the rays, [n_ray]
        const arma::Col<short> &mtl_ind_current,      // State word of the current medium, 0 = outside, [n_ray]
        uint8_t max_interactions = 20,                // Maximum interactions per ray, 0-255
        uint8_t max_subdivisions = 2,                 // Maximum subdivisions per ray, 0-255; 0 = never split
        float subdivision_tolerance = 3.0f);          // Longest edge of a ray tube in m before it is split

    // Find where rays hit a triangle mesh
    // - Returns the number of faces between origin and destination and the first two hits (FBS, SBS)
    // - With sub-meshes, a ray skips all faces of a sub-mesh whose bounding box it misses
    template <typename dtype>
    void ray_triangle_intersect(
        const arma::Mat<dtype> &orig,           // Ray origins in m, [n_ray, 3]
        const arma::Mat<dtype> &dest,           // Ray destinations in m, [n_ray, 3]
        const arma::Mat<dtype> &mesh,           // Triangle mesh in m, [n_mesh, 9]
        arma::Mat<dtype> *fbs = nullptr,        // Optional output: First hit in m, [n_ray, 3]
        arma::Mat<dtype> *sbs = nullptr,        // Optional output: Second hit in m, [n_ray, 3]
        arma::u32_vec *n_interact = nullptr,    // Optional output: Number of faces between orig and dest, [n_ray]
        arma::u32_vec *fbs_ind = nullptr,       // Optional output: Face of the first hit, 1-based, 0 = no hit, [n_ray]
        arma::u32_vec *sbs_ind = nullptr,       // Optional output: Face of the second hit, 1-based, 0 = none, [n_ray]
        const arma::u32_vec &sub_mesh_ind = {}, // First row of each sub-mesh, 0-based, [n_sub]
        const arma::Mat<dtype> &aabb = {},      // Bounding boxes of the sub-meshes in m; empty: computed here, [n_sub, 6]
        int use_kernel = 0,                     // Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA
        int gpu_id = 0);                        // CUDA device ID

    // Split ray tubes into four smaller tubes
    // - Splits each selected tube at the midpoints of its wavefront edges
    // - Outputs that already have at least n_rayN rows are not resized; only their first n_rayN rows are written
    // - Returns the number of new rays n_rayN = 4 * n_subdiv
    template <typename dtype>
    arma::uword subdivide_rays(
        const arma::Mat<dtype> &orig,        // Ray origins in m, [n_ray, 3]
        const arma::Mat<dtype> &trivec,      // Corners of the wavefront relative to the origin in m, [n_ray, 9]
        const arma::Mat<dtype> &tridir,      // Directions of the corner rays, {az, el} in rad, [n_ray, 6], or Cartesian, [n_ray, 9]
        const flag_list &flags = {},         // Options "transpose"; default: none
        const arma::Mat<dtype> &dest = {},   // Ray destinations in m, [n_ray, 3]
        arma::Mat<dtype> *origN = nullptr,   // Optional output: New origins in m, [n_rayN, 3]
        arma::Mat<dtype> *trivecN = nullptr, // Optional output: Wavefront corners relative to origN in m, [n_rayN, 9]
        arma::Mat<dtype> *tridirN = nullptr, // Optional output: Directions of the corner rays, format of tridir, [n_rayN, 6] or [n_rayN, 9]
        arma::Mat<dtype> *destN = nullptr,   // Optional output: New destinations in m, not written without dest, [n_rayN, 3]
        const arma::u32_vec &index = {});    // Rays to split, 0-based, may repeat; empty: all, [n_subdiv]

    // Split each triangle of a mesh into smaller triangles
    // - Returns the mesh with n_div^2 triangles of equal size per face, [n_mesh * n_div^2, 9]
    template <typename dtype>
    arma::Mat<dtype> subdivide_triangles(
        const arma::Mat<dtype> &mesh,       // Triangle mesh in m, [n_mesh, 9]
        arma::uword n_div,                  // Subdivisions per edge
        const arma::uvec &mtl_ind = {},     // Material index of each face, [n_mesh]
        arma::uvec *mtl_ind_out = nullptr); // Optional output: Material index of each new face, [n_mesh * n_div^2]

    // Calculate the axis-aligned bounding boxes of the sub-meshes of a mesh
    // - Returns one row {x_min, x_max, y_min, y_max, z_min, z_max} in m per sub-mesh, [n_sub, 6] before padding
    template <typename dtype>
    arma::Mat<dtype> triangle_mesh_aabb(
        const arma::Mat<dtype> &mesh,           // Triangle mesh in m, [n_mesh, 9]
        const arma::u32_vec &sub_mesh_ind = {}, // First row of each sub-mesh, 0-based; empty: one box, [n_sub]
        arma::uword vec_size = 1);              // Rows are padded with zeros to a multiple of this (e.g. 8 for AVX2, 32 for CUDA); 1 = no padding

    // Sort the faces of a mesh into spatial clusters (sub-meshes) for fast intersection tests
    // - Splits the mesh until no sub-mesh has more than target_size faces, where possible
    // - Padding faces have zero size, lie at the center of their sub-mesh and have material index 0
    // - Returns the number of sub-meshes n_sub
    template <typename dtype>
    arma::uword triangle_mesh_segmentation(
        const arma::Mat<dtype> &mesh,       // Triangle mesh in m, [n_mesh, 9]
        arma::Mat<dtype> &mesh_out,         // Output: Faces sorted by sub-mesh, with padding, [n_mesh_out, 9]
        arma::u32_vec &sub_mesh_ind,        // Output: First row of each sub-mesh in mesh_out, 0-based, [n_sub]
        arma::uword target_size = 1024,     // Largest number of faces per sub-mesh before padding
        arma::uword vec_size = 1,           // Faces per sub-mesh are padded to a multiple of this (e.g. 8 for AVX2, 32 for CUDA); 1 = no padding
        const arma::uvec &mtl_ind = {},     // Material index of each face, [n_mesh]
        arma::uvec *mtl_ind_out = nullptr,  // Optional output: Material index of each row of mesh_out, [n_mesh_out]
        arma::u32_vec *mesh_ind = nullptr); // Optional output: Row in mesh of each row of mesh_out, 1-based, 0 = padding, [n_mesh_out]

    // Write a matrix as a color-coded PNG image
    // - Each element becomes one pixel, with row 0 at the top
    // - Values from min_val to max_val are mapped linearly to the colors, values outside are clipped
    template <typename dtype>
    void write_png(
        const std::string &fn,               // Path of the PNG file
        const arma::Mat<dtype> &data,        // Values, one per pixel, [height, width]
        const flag_list &flags = {},         // Options "log"; default: none
        const std::string &colormap = "jet", // Name of the map, see colormap
        double min_val = NAN,                // Value of the first color, with "log" in dB; NaN: smallest finite value
        double max_val = NAN);               // Value of the last color, with "log" in dB; NaN: largest finite value
}

#endif
