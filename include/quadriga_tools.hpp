// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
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

    // Class for storing and managing path data
    class path
    {
    private:
        uint8_t nFRQ = 1;                                                   // Bit 7: scalar flag; bits 0-6: number of frequencies (1-127)
        uint8_t nSEG = 0;                                                   // Number of segments
        uint8_t interact_type[2] = {0, 0};                                  // Type of the first 2 interactions
        float len_acc = 0.0f;                                               // Accumulated path length
        float xprmat[8] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}; // EM: Jones matrix for freq 0, col-major; SCALAR: Pressure coeffs for freqs 0-3
        // Jones labels <out><in> (= <rx><tx> in get_channels_*): ReHV = H out, V in = rows 2-3; ReVH = V out, H in = rows 4-5
        float *data = nullptr; // Variable-length data buffer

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
        unsigned i_cir = 0; // CIR index (= the CIR to which the path belongs)
        uint8_t n_ref = 0;  // Number of reflections
        uint8_t n_tra = 0;  // Number of transmissions / refractions
        uint8_t n_sub = 0;  // Number of subdivisions
        uint8_t n_sct = 0;  // Number of scattering events

        path() = default;                       // Default constructor: 0 segments, 1 frequency, EM mode
        path(path &&other) noexcept;            // Move constructor
        path(const path &other);                // Copy constructor
        path &operator=(path &&other) noexcept; // Move assignment
        path &operator=(const path &other);     // Copy assignment
        void free();                            // Manually clear data buffer
        ~path() { free(); }                     // Destructor

        size_t n_seg() const { return (size_t)nSEG; }         // Number of segments
        size_t n_freq() const { return size_t(nFRQ & 0x7F); } // Number of frequencies
        bool is_scalar() const { return (nFRQ & 0x80) != 0; } // Layout mode

        // Initialize data storage to a given layout
        void init(size_t segments = 0, size_t frequencies = 1, bool scalar = false);
        path(size_t segments, size_t frequencies = 1, bool scalar = false); // Init constructor

        // Access coordinates of a specific segment
        const float *coord(size_t seg = 0) const; // Read-only
        float *coord(size_t seg = 0);             // Read + write

        // Gets last segment coordinate by index (0=x, 1=y, 2=z)
        float operator()(unsigned x) const { return (nSEG > 0 && x < 3 && data) ? data[(size_t(nSEG) - 1) * 3 + x] : NAN; }

        // Calculate the total length of the path
        // D = destination after last seg, O = origin before first seg
        float length() const { return len_acc; }                                       // Get length
        void set_length(float val) { len_acc = val; }                                  // Set length
        float calc_length(float Dx, float Dy, float Dz) const;                         // member length + last to D distance
        float calc_length(float Dx, float Dy, float Dz, float Ox, float Oy, float Oz); // calculate full path length
        float calc_length(const float *D, const float *O = nullptr);                   // 3-element overload

        // Access the polarization transfer matrix (EM) or pressure coefficient (scalar) of frequency index i_freq
        const float *polmat(size_t i_freq = 0) const; // Read only
        float *polmat(size_t i_freq = 0);             // Read + write

        // Left-multiply ray's polarization transfer matrix; coeff_update must have length 8 (EM) or 2 (scalar)
        // + calculate gain from the coefficients; freq in Hz, freq > 0 applies the free-space loss
        float polmat_update(const float *coeff_update = nullptr, float gain_update = 1.0f, size_t i_freq = 0, float freq = 0.0f, float len = 0.0f);

        // Calculate gain from the coefficients; freq in Hz, freq > 0 applies the free-space loss
        float calc_gain(float freq = 0.0f, size_t i_freq = 0, float len = 0.0f) const;

        // Duplicate path, writing to "target"; return length
        float duplicate(path &target) const;

        // Duplicate path and append segment; n_ref and n_tra are not changed; return length
        // - Must be called before polmat_update/gain to use the correct path length in gain calculation
        float extend(path &target, float x, float y, float z, uint8_t type = 0) const;

        // Get/set the interaction type sequence
        std::vector<uint8_t> interaction_type_codes() const;
        void set_interaction_type_codes(const std::vector<uint8_t> &codes);
    };
    static_assert(sizeof(path) == 56, "path must be exactly 56 bytes");

    // Calculate diffraction gain for multiple transmit and receive positions
    template <typename dtype> // Supported types: float or double
    void calc_diffraction_gain(
        const arma::Mat<dtype> &tx_pos,                                      // TX positions; Size: [ n_pos, 3 ]
        const arma::Mat<dtype> &rx_pos,                                      // RX positions; Size: [ n_pos, 3 ]
        const arma::Mat<dtype> &mesh,                                        // Triangle vertices; Size: [ n_mesh, 9 ]
        const arma::uvec &mtl_ind,                                           // 1-based material index, 0 = no material; Size: [n_mesh]
        const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop, // Material properties; Length: [n_mtl]
        double center_freq,                                                  // Center frequency in [Hz]; acoustic Hz in scalar mode
        int lod = 2,                                                         // Level of detail, 0-7 (0 = direct ray only)
        const flag_list &flags = {},                                         // Options "scalar" (acoustic mode), "fspl" (fold the geometric spreading loss into gain), "phase" (multiply polmat by exp(-j·2π·d/λ)), "verbose" (print the progress); default: none
        arma::Col<dtype> *gain = nullptr,                                    // Diffraction gain, linear scale; Size: [ n_pos ]
        arma::Mat<dtype> *polmat = nullptr,                                  // Polarization transfer matrix; Size [8, n_pos] for EM or [2, n_pos] for scalar
        arma::Cube<dtype> *coord = nullptr,                                  // Diffracted path coords (excl. endpoints); Size: [ 3, n_seg-1, n_pos ]
        double thin_slab_threshold = 0.0,                                    // Resolve threshold on the round-trip in-slab amplitude rho: summed where rho >= eps; 0 = always; >= 1 re-emits every series with rho < 1
        const arma::u32_vec &sub_mesh_ind = {},                              // Sub-mesh index, 0-based; Length: [ n_sub ]
        int use_kernel = 0,                                                  // Kernel: 0=auto, 1=GENERIC, 2=AVX2, 3=CUDA
        int gpu_id = 0);                                                     // CUDA device ID, ignored otherwise

    // Generate colormap
    // - Returns a 64 x 3 matrix of unsigned chars, 256 x 3 with the flag "high"
    // - Supported colormaps: jet, parula, winter, hot, turbo, copper, spring, cool, gray, autumn, summer
    arma::uchar_mat colormap(const std::string &map, const flag_list &flags = {}); // Options "high" (256 rows instead of 64); default: none

    // Combine path interaction coordinates for Intelligent Reflective Surfaces (IRS)
    // - Requires 2 channel segments: (1) TX -> IRS and (2) IRS -> RX
    // - Generates output for n_path_irs paths where n_path_irs <= n_path_1 * n_path_2
    // - Optional input 'active_path' selects a subset of paths generated by 'channel::get_channels_irs'
    // - The flags "reverse1" / "reverse2" only reverse the interaction coordinates for the segment. TX / IRS / RX positions are not reversed.
    template <typename dtype> // Supported types: float or double
    void combine_irs_coord(
        const double_mat &irs_pos,                  // IRS position in Cartesian coordinates, [3, 1] or [1, 3]
        const arma::u32_vec &n_interact_1,          // Number interaction points for segment 1, 0 = LOS, vector of length [n_path_1]
        const arma::Mat<dtype> &interact_coord_1,   // Interaction coordinates for segment 1, matrix of size [3, sum(n_interact_1)]
        const arma::u32_vec &n_interact_2,          // Number interaction points for segment 2, 0 = LOS, vector of length [n_path_2]
        const arma::Mat<dtype> &interact_coord_2,   // Interaction coordinates for segment 2, matrix of size [3, sum(n_interact_2)]
        arma::u32_vec &n_interact,                  // Output: Combined number of interaction coordinates, vector of length [n_path_irs]
        arma::Mat<dtype> &interact_coord,           // Output: Combined interaction coordinates, matrix of size [3, sum(n_interact)]
        const flag_list &flags = {},                // Options "reverse1" (reverse interact_coord for segment 1), "reverse2" (for segment 2); default: none
        const std::vector<bool> &active_path = {}); // List of active paths, vector of length [n_path_1 * n_path_2]

    // Convert path interaction coordinates into FBS/LBS positions, path length and angles
    // - FBS / LBS position of the LOS path is placed half way between TX and RX
    // - Size of the output arguments is adjusted if it does not match the required size
    template <typename dtype> // Supported types: float or double
    void coord2path(
        const double_mat &tx_pos,                             // Transmitter position in Cartesian coordinates, [3, 1] or [1, 3]
        const double_mat &rx_pos,                             // Receiver position in Cartesian coordinates, [3, 1] or [1, 3]
        const arma::u32_vec &n_interact,                      // Number interaction points of a path with the environment, 0 = LOS, vector of length [n_path]
        const arma::Mat<dtype> &interact_coord,               // Interaction coordinates of paths with the environment, matrix of size [3, sum(n_interact)]
        const flag_list &flags = {},                          // Options "reverse" (reverse the path, swap TX and RX positions); default: none
        arma::Col<dtype> *path_length = nullptr,              // Absolute path length from TX to RX phase center, vector of length [n_path]
        arma::Mat<dtype> *fbs_pos = nullptr,                  // First-bounce scatterer positions, matrix of size [3, n_path]
        arma::Mat<dtype> *lbs_pos = nullptr,                  // Last-bounce scatterer positions, matrix of size [3, n_path]
        arma::Mat<dtype> *path_angles = nullptr,              // Departure and arrival angles {AOD, EOD, AOA, EOA}, matrix of size [n_path, 4]
        std::vector<arma::Mat<dtype>> *path_coord = nullptr); // Interaction coordinates, vector (n_path) of matrices of size [3, n_interact + 2]

    // Make a (default) cube
    template <typename dtype = double>
    arma::Mat<dtype> cube(
        const double_list &scale = {1.0},              // Scale; one value scales all axes; [3] scales {x,y,z} independently
        const double_list &rotation = {0.0, 0.0, 0.0}, // Euler rotations in [rad], [3]; empty = default
        const double_list &location = {0.0, 0.0, 0.0}, // Location, [3]; empty = default
        const arma::uword n_div = 1);                  // Number of divisions

    // Construct a geodesic polyhedron (icosphere), a convex polyhedron made from triangles
    // - Returns the triangle mesh, absolute vertex coordinates, normals pointing outward, Size: [ n_faces, 9 ]
    // - The optional output "tridir" can have 2 Formats: Spherical or Cartesian
    // - For spherical directions, the values of "tridir" are in the order [ v1az, v1el, v2az, v2el, v3az, v3el ]
    // - For Cartesian directions, the order is [ v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z ]
    template <typename dtype = double> // Allowed types: float or double
    arma::Mat<dtype> icosphere(
        arma::uword n_div = 1,               // Number of sub-segments per edge, results in n_faces = 20 * n_div^2 elements
        double radius = 1.0,                 // Radius of the icosphere in meters
        const flag_list &flags = {},         // Options "xyz" (Cartesian directions; without: spherical); default: none
        arma::Mat<dtype> *center = nullptr,  // Pointing vector from the origin to the center of the triangle, matrix of size [n_faces, 3]
        arma::Col<dtype> *length = nullptr,  // Length of the pointing vector "center" (slightly smaller than 1), vector of length [n_faces]
        arma::Mat<dtype> *trivec = nullptr,  // Vectors pointing from "center" to the vertices of the triangle, matrix of size [n_faces, 9], [x1 y1 z1 x2 y2 z2 x3 y3 z3]
        arma::Mat<dtype> *tridir = nullptr); // Directions of the vertex-rays; matrix of size [n_faces, 6] or [n_faces, 9]

    // Problem found by mesh_check
    struct mesh_finding
    {
        std::string type; // "open", "inside_out", "overlap" or "sheets"
        arma::uvec obj;   // IDs of all objects involved, as in obj_ind, ascending
        arma::vec pos;    // Location in [m], Length [ 3 ]
        double size;      // Overlap: diameter of the largest shared ball found (lower bound) in [m]; otherwise 0
    };

    // Checks the objects of a triangle mesh for overlaps, three or more co-located sheets, and solids that are open or inside out
    // - Returns one entry per problem: open and inside-out solids, then overlaps from large to small, then sheets
    template <typename dtype> // Supported types: float or double
    std::vector<mesh_finding> mesh_check(
        const arma::Mat<dtype> &mesh,                                             // Faces of the triangular mesh, Size: [ n_mesh, 9 ]
        const arma::uvec &obj_ind,                                                // Object ID per triangle (any values, e.g. 0-based from obj_read), Size: [ n_mesh ]
        const arma::uvec &mtl_ind = {},                                           // Material index, 1-based (0 = no material), Size: [ n_mesh ]
        const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop = {}, // Material properties; thk > 0 marks sheets
        double tolerance = 0.0005);                                               // Smallest diameter of a shared ball in [m]

    // Write a 3D model to a Mitsuba 3 XML file
    // - Mitsuba 3 is a research-oriented, retargetable rendering system: https://www.mitsuba-renderer.org
    // - NVIDIA Sionna RT is an open-source, hardware-accelerated differentiable ray tracer for radio propagation
    //   modeling, built on top of Mitsuba 3: https://developer.nvidia.com/sionna
    // - Mitsuba 3 XML files can be used to import 3D geometry into Sionna RT.
    // - This function converts a 3D mesh from quadriga-lib into the Mitsuba XML format.
    template <typename dtype>
    void mitsuba_xml_write(
        const std::string &fn,                     // Output file name
        const arma::Mat<dtype> &vert_list,         // Vertex list, size [n_vert, 3]
        const arma::umat &face_ind,                // Face indices (0-based), size [n_mesh, 3]
        const arma::uvec &obj_ind,                 // Object indices (0-based), size [n_mesh]
        const arma::uvec &mtl_ind,                 // Material indices (1-based), size [n_mesh]
        const std::vector<std::string> &obj_names, // Object names, length = max(obj_ind)+1
        const std::vector<std::string> &mtl_names, // Material names, length = max(mtl_ind)
        const flag_list &flags = {},               // Options "itu" (map material names to the ITU materials of Sionna); default: none
        const arma::Mat<dtype> &bsdf = {});        // BSDF data, size [mtl_names.size(), 17]; empty = none

    // Read Wavefront .obj file — see obj_read documentation block for details
    template <typename dtype = double>
    arma::uword obj_read(
        const std::string &fn,                                                    // File name, must end with .obj
        const std::string &fn_csv = "",                                           // Optional EM/acoustic material CSV file
        const flag_list &flags = {},                                              // Options "strictmtl" (throw if a material in obj is not in csv; without: index 0, no material); default: none
        arma::Mat<dtype> *mesh = nullptr,                                         // Triangle vertices, Size: [n_mesh, 9]
        arma::Mat<dtype> *vert_list = nullptr,                                    // Vertex list, Size: [n_vert, 3]
        arma::umat *face_ind = nullptr,                                           // 0-based vertex indices per face, Size: [n_mesh, 3]
        arma::uvec *obj_ind = nullptr,                                            // 0-based object index, Size: [n_mesh]
        std::vector<std::string> *obj_names = nullptr,                            // Object names, Size: [max(obj_ind)+1]
        arma::uvec *mtl_ind = nullptr,                                            // 1-based material index from .mtl file (0 = no material), Size: [n_mesh]
        std::vector<std::string> *mtl_names = nullptr,                            // Material names from .mtl file, Size: [n_mtl]
        arma::Mat<dtype> *bsdf = nullptr,                                         // BSDF data from .mtl file, Size: [n_mtl, 17]
        arma::uvec *csv_ind = nullptr,                                            // 1-based material index from .csv file (0 = no material), Size: [n_mesh]
        std::vector<std::string> *csv_names = nullptr,                            // Material names from .csv file (the full table), Size: [n_csv]
        std::unordered_map<std::string, std::vector<dtype>> *csv_prop = nullptr); // Material properties; Keys=csv col names; Length: [n_csv]

    // Write Wavefront .obj file
    template <typename dtype> // Supported types: float or double
    void obj_write(
        const std::string &fn,                                                    // File name
        const flag_list &flags = {},                                              // Options "defaults" (also write canonical columns absent from csv_prop), "split" (split each object into connected components); default: none
        const arma::Mat<dtype> &mesh = {},                                        // Faces of the triangular mesh, Size: [ n_mesh, 9 ]
        const arma::uvec &obj_ind = {},                                           // Object index, 0-based, Size: [ n_mesh ]
        const arma::uvec &mtl_ind = {},                                           // Material index, 1-based (0 = no material), Size: [ n_mesh ]
        const std::vector<std::string> &obj_names = {},                           // Object names, Length: > max(obj_ind)
        const std::vector<std::string> &mtl_names = {},                           // Material names, Length: >= max(mtl_ind)
        const arma::Mat<dtype> &vert_list = {},                                   // List of vertices found in the OBJ file, Size: [ n_vert, 3 ]
        const arma::umat &face_ind = {},                                          // Vertex indices matching the corresponding mesh elements, 0-based, Size: [ n_mesh, 3 ]
        const arma::Mat<dtype> &bsdf = {},                                        // BSDF data for the .MTL File, size [mtl_names.size, 17]
        double threshold = 0.001,                                                 // Co-location threshold for vertices, Default: 1 mm
        const arma::uvec &csv_ind = {},                                           // 1-based EM/acoustic-material index per face (0 = no material)
        const std::vector<std::string> &csv_names = {},                           // EM/acoustic material names
        const std::unordered_map<std::string, std::vector<dtype>> &csv_prop = {}, // Material properties keyed by column name
        arma::Mat<dtype> *vert_list_out = nullptr,                                // Out: List of vertices generated from mesh, Size: [ n_vert, 3 ]
        arma::umat *face_ind_out = nullptr);                                      // Out: faces indices generated from mesh, 0-based, Size: [ n_mesh, 3 ]

    // Convert paths to tubes
    // - Paths are defined by a list of ordered points
    // - Returns a triangle mesh around the path for rendering, e.g. in Blender, normals pointing away from the path,
    //   Size: [ 2 * n_quads, 9 ]
    // - Edges of the faces lie on a circle around the path with a given radius
    // - Internal computations are done in double precision for accuracy
    template <typename dtype>
    arma::Mat<dtype> path_to_tube(
        const arma::Mat<dtype> &path_coord, // Path coordinates, size [3, n_coord ]
        double radius = 1.0,                // Tube radius in meters
        arma::uword n_edges = 5,            // Number of points in the circle building the tube, must be >= 3
        arma::Mat<dtype> *vert = nullptr,   // Vertices of the tube, size [3, n_coord * n_edges ]
        arma::umat *faces = nullptr);       // Quad face indices, 0-based, size [4, (n_coord-1) * n_edges]

    // Make a (default) plane
    template <typename dtype = double>
    arma::Mat<dtype> plane(
        const double_list &scale = {1.0},              // Scale; one value scales x and y; [2] or [3] scales {x,y} independently, z is ignored
        const double_list &rotation = {0.0, 0.0, 0.0}, // Euler rotations in [rad], [3]; empty = default
        const double_list &location = {0.0, 0.0, 0.0}, // Location, [3]; empty = default
        const arma::uword n_div = 1);                  // Number of divisions

    // Calculate the axis-aligned bounding box (AABB) of a point cloud
    // - The point cloud can be composed of sub-clouds, where each new sub-cloud is indicated by an index (= starting row number in points list)
    // - Returns the bounding boxes {x_min, x_max, y_min, y_max, z_min, z_max}, Size: [ n_sub padded to vec_size, 6 ];
    //   padding rows are zeros
    template <typename dtype>
    arma::Mat<dtype> point_cloud_aabb(
        const arma::Mat<dtype> &points,          // Points in 3D Space, Size: [ n_points, 3 ]
        const arma::u32_vec &sub_cloud_ind = {}, // Sub-cloud index, Length: [ n_sub ]
        arma::uword vec_size = 1);               // Vector size for SIMD processing (e.g. 8 for AVX2)

    // Reorganize a point cloud into smaller sub-clouds for faster processing
    // - Recursively splits the cloud until number of elements per sub-cloud is below a target size
    // - Creates the "sub_cloud_ind" indicating the start index of each sub-cloud
    // - A "vec_size" can be used to align the sub-clouds to a given vector size for SIMD processing (AVX or CUDA)
    // - For vec_size > 1, unused elements in a sub-cloud are padded with points at the center of the sub-cloud AABB
    // - "forward_ind" contains for each row of "points_out" its row in "points" in 1-based notation, padded with 0s for vec_size > 1
    // - "reverse_ind" contains for each row of "points" its row in "points_out" in 0-based notation
    // - Returns number of sub-clouds "n_sub"
    template <typename dtype>
    arma::uword point_cloud_segmentation(
        const arma::Mat<dtype> &points,        // Points in 3D Space (input), Size: [ n_points, 3 ]
        arma::Mat<dtype> &points_out,          // Reorganized points (output), Size: [ n_points_out, 3 ]
        arma::u32_vec &sub_cloud_ind,          // Sub-cloud index, 0-based, Length: [ n_sub ]
        arma::uword target_size = 1024,        // Target value for the sub-cloud size
        arma::uword vec_size = 1,              // Vector size for SIMD processing (e.g. 8 for AVX2)
        arma::u32_vec *forward_ind = nullptr,  // Row in "points" of each row of "points_out", 1-based, Length: [ n_points_out ]
        arma::u32_vec *reverse_ind = nullptr); // Row in "points_out" of each row of "points", 0-based, Length: [ n_points ]

    // Tests whether points are inside a triangle mesh using raycasting
    // - Returns 0 = outside, 1 = inside any object (no obj_ind), or 1-based object index (with obj_ind), size: [n_points]
    template <typename dtype>
    arma::uvec point_inside_mesh(
        const arma::Mat<dtype> &points, // Points in 3D space, size: [n_points, 3]
        const arma::Mat<dtype> &mesh,   // Triangular mesh faces, size: [n_mesh, 9]
        const arma::uvec &obj_ind = {}, // Optional object indices, 0-based, size: [n_mesh]
        double distance = 0.0);         // Optional minimum distance from objects in [m]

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
        const arma::u32_vec &sub_cloud_ind = {},                             // Sub-cloud index, 0-based, Length: [n_sub]
        const arma::u32_vec &point_ind = {},                                 // Mapping "rx_points" to "points_out", 1-based, Length: [ n_points_out ]
        const std::vector<bool> &subdiv_flag_in = {},                        // Optional: List of beam to subdivide, [n_ray], empty = none
        float max_path_length = 10e3,                                        // Maximum path length
        float min_gain_dB = -140.0f,                                         // Minimum gain below which a path is terminated
        uint8_t min_segments = 0,                                            // Minimum number of segment required to commit a path
        bool ignore_direct_path = false);                                    // Flag to ignore all paths that have no reflections (covered separately by calc_diffraction_gain)

    // Initialize rays; float only; returns n_ray; min 190 byte per ray
    arma::uword ray_init(
        arma::uword n_ray_target,                         // Target number of rays
        arma::uword n_freq,                               // Number of frequencies, 1 to 127 with 'paths'
        const arma::fmat &orig_pos,                       // Origin position in [m], [3, 1] or [1, 3]
        float max_path_length,                            // Maximum path length
        const flag_list &flags = {},                      // Options "scalar" (scalar (acoustic) path layout; without: EM); default: none
        arma::fmat *orig = nullptr,                       // Ray origins in GCS, [n_ray, 3]
        arma::fmat *dest = nullptr,                       // Ray destinations in GCS, [n_ray, 3]
        arma::fmat *trivec = nullptr,                     // Beam wavefront vertices relative to origin, [n_ray, 9]
        arma::fmat *tridir = nullptr,                     // Vertex-ray directions, [n_ray, 9]
        arma::Col<short> *mtl_ind_prev = nullptr,         // Previous medium (0 = outside), [n_ray]
        arma::Col<short> *mtl_ind_current = nullptr,      // Current medium (0 = outside), [n_ray]
        arma::Col<short> *mtl_ind_buffer = nullptr,       // Next-transition buffer (0 = empty), [n_ray]
        arma::fcube *path_dir_prev = nullptr,             // Physical ray direction, [n_ray, 3]
        arma::fmat *acc_dist = nullptr,                   // Accumulated in-layer distance, [n_ray, 2]
        std::vector<quadriga_lib::path> *paths = nullptr, // Path data storage, 64 byte + overflow, [n_ray]
        const arma::fmat &mesh = {},                      // Optional: faces of the triangular mesh for sphere size detection, [ n_mesh, 9 ]
        const arma::u32_vec &sub_mesh_ind = {},           // Optional: Sub-mesh index, 0-based, [n_sub]
        const arma::fmat &aabb = {},                      // Axis-aligned bounding boxes for the sub-meshes, Size [ n_sub, 6 ]
        const arma::fmat &rx_points = {});                // Receive points in 3D Space, Size: [n_points, 3]

    // Calculate the interaction of rays (beams) with a triangle mesh
    template <typename dtype>
    void ray_mesh_interact(
        int interaction_type,                                                // 0 = EM reflect, 1 = EM transmit 2 = EM refract 3 = scalar reflect, 4 = scalar transmit, 5 = scalar refract
        double center_freq,                                                  // Center frequency in [Hz]; acoustic Hz for types 3-5
        const arma::Mat<dtype> *orig,                                        // Ray origins in GCS, [n_ray, 3]
        const arma::Mat<dtype> *dest,                                        // Ray destinations in GCS, [n_ray, 3]
        const arma::Mat<dtype> *mesh,                                        // Triangle mesh faces, [n_mesh, 9]
        const arma::uvec *mtl_ind,                                           // 1-based material index, Size: [n_mesh]
        const std::unordered_map<std::string, std::vector<dtype>> *mtl_prop, // Material properties; Length: [n_mtl]
        const arma::u32_vec *fbs_ind,                                        // 1-based FBS mesh index (0 = no hit), [n_ray]
        const arma::u32_vec *sbs_ind,                                        // 1-based SBS mesh index (0 = no hit), [n_ray]
        const flag_list &flags = {},                                         // Options "compact" (remove non-hits from output, key on fbs_ind != 0); default: none
        const arma::Mat<dtype> *trivec = nullptr,                            // Beam wavefront vertices relative to origin, [n_ray, 9]
        const arma::Mat<dtype> *tridir = nullptr,                            // Vertex-ray directions, spherical [n_ray, 6] or Cartesian [n_ray, 9]
        arma::Mat<dtype> *origN = nullptr,                                   // New origins after interaction, [n_rayN, 3]
        arma::Mat<dtype> *destN = nullptr,                                   // New destinations after interaction, [n_rayN, 3]
        arma::Mat<dtype> *fbsN = nullptr,                                    // First interaction points in GCS, [n_rayN, 3]
        arma::Mat<dtype> *sbsN = nullptr,                                    // Second interaction points in GCS, [n_rayN, 3]
        arma::Col<dtype> *gainN = nullptr,                                   // Interaction gain (linear, excl. FSPL), [n_rayN]
        arma::Mat<dtype> *polmatN = nullptr,                                 // Polarization transfer matrix (row order: get_channels_spherical), [8, n_rayN] for EM or [2, n_rayN] for scalar
        arma::Mat<dtype> *trivecN = nullptr,                                 // Updated beam wavefront vertices, [n_rayN, 9]
        arma::Mat<dtype> *tridirN = nullptr,                                 // Updated vertex-ray directions, format matches input
        arma::Col<dtype> *fbs_angleN = nullptr,                              // Incidence angle at FBS in [rad], [n_rayN]
        arma::Col<dtype> *thicknessN = nullptr,                              // Material thickness (FBS-SBS distance) in [m], [n_rayN]
        arma::Col<dtype> *edge_lengthN = nullptr,                            // Max beam triangle edge length at new origin, [n_rayN, 3]
        arma::Mat<dtype> *normal_vecN = nullptr,                             // FBS/SBS normals [Nx_F Ny_F Nz_F Nx_S Ny_S Nz_S], [n_rayN, 6]
        std::vector<uint8_t> *out_typeN = nullptr,                           // Interaction type code, [n_rayN]
        arma::Mat<dtype> *path_dirN = nullptr,                               // Refraction-correct path direction, [n_rayN, 3]
        arma::u32_vec *ray_indN = nullptr);                                  // 0-based input ray index for each output ray, [n_rayN]

    // Calculate the intersections of ray tubes with point clouds
    template <typename dtype>
    void ray_point_intersect(
        const arma::Mat<dtype> &points,                       // Points in 3D Space, [ n_points, 3 ]
        const arma::Mat<dtype> &orig,                         // Ray origin points in GCS,[ n_ray, 3 ]
        const arma::Mat<dtype> &trivec,                       // Vectors pointing from the origin to the vertices of the triangular propagation tube, [ n_ray, 9 ]
        const arma::Mat<dtype> &tridir,                       // Directions of the vertex-rays; Cartesian format; [ n_ray, 9 ]
        std::vector<unsigned> *hit_ind = nullptr,             // flat list of 0-based ray indices, [n_hit]
        arma::u32_vec *hit_offset = nullptr,                  // 0-based start of each point's block, [n_points + 1]
        arma::u32_vec *hit_count = nullptr,                   // Hit counter; Optional Output; Length [ n_points ]
        std::vector<arma::u32_vec> *hits_per_point = nullptr, // Number of hits per point and the (0-based) indices of the rays that hit each point; [n_points]
        const arma::u32_vec &sub_cloud_ind = {},              // Sub-cloud index, 0-based, Optional, Length: [ n_sub ]
        int use_kernel = 0,                                   // Kernel selection: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA
        int gpu_id = 0);                                      // GPU device ID for CUDA kernel, ignored otherwise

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
        const flag_list &flags = {},                                         // Options "refract" (refraction; without: straight-path transmission), "scalar" (scalar (acoustic) mode; without: EM)
        arma::fmat *trivec = nullptr,                                        // Optional: Beam wavefront vertices relative to origin, updated in-place, [n_ray, 9]
        arma::fmat *tridir = nullptr,                                        // Optional: Vertex-ray directions, updated in-place, Cartesian [n_ray, 9]
        const arma::u32_vec &sub_mesh_ind = {},                              // Optional: Sub-mesh index, 0-based, [n_sub]
        const arma::fmat &aabb = {},                                         // Optional: Bounding box matrix; [n_sub, 6]
        uint8_t max_interactions = 20,                                       // Total number of interactions per ray, 0-255
        uint8_t max_reflections = 10,                                        // Number of reflections, 0-255
        uint8_t max_transmissions = 10,                                      // Number of transmissions / refractions, 0-255
        uint8_t max_subdivisions = 2,                                        // Number of subdivisions, 0-255
        float min_gain_dB = -140.0f,                                         // Minimum gain below which a path is terminated
        float subdivision_tolerance = 3.0f,                                  // Max. beam edge length in [m] before subdivision
        float thin_slab_threshold = 0.15f,                                   // Resolve threshold on the round-trip in-slab amplitude, 0 to 1
        const arma::u32_vec &n_interact_in = {},                             // Optional: Externally computed intersection count per ray, skips the internal intersector, [n_ray]
        const arma::u32_vec &fbs_ind_in = {},                                // Optional: Externally computed 1-based FBS face index, 0 = no hit, [n_ray]
        const arma::u32_vec &sbs_ind_in = {},                                // Optional: Externally computed 1-based SBS face index, 0 = no hit, [n_ray]
        const std::vector<bool> &subdiv_flag_in = {});                       // Optional: List of beam to subdivide, [n_ray]

    // Update inside/outside ray state and correct gainN / polmatN
    template <typename dtype>
    void ray_state_update(
        int interaction_type,                                                // 0 = EM reflect, 1 = EM transmit 2 = EM refract 3 = scalar reflect, 4 = scalar transmit, 5 = scalar refract
        double center_freq,                                                  // Center frequency in [Hz]; acoustic Hz for types 3-5
        const arma::Mat<dtype> *orig,                                        // Ray origins in GCS, [n_ray, 3]
        const arma::Mat<dtype> *dest,                                        // Ray destinations in GCS, [n_ray, 3]
        const arma::Mat<dtype> *fbsN,                                        // First interaction points in GCS, [n_rayN, 3]
        const arma::Mat<dtype> *sbsN,                                        // Second interaction points in GCS, [n_rayN, 3]
        const arma::u32_vec *n_interact,                                     // Mesh-hit count between orig and dest, [n_ray]
        const arma::Col<dtype> *fbs_angleN,                                  // Incidence angle at FBS in [rad]; [n_rayN]
        const arma::Mat<dtype> *normal_vecN,                                 // FBS/SBS normals [Nx_F Ny_F Nz_F Nx_S Ny_S Nz_S]; NULL disables wedge test; [n_rayN, 6]
        const std::vector<uint8_t> *out_typeN,                               // Interaction type code from ray_mesh_interact; [n_rayN]
        const std::unordered_map<std::string, std::vector<dtype>> *mtl_prop, // Material properties keyed by column name; n_mtl materials
        const arma::Col<short> *mtl_ind_fbsN,                                // 1-based FBS material index (0 = air); [n_rayN]
        const arma::Col<short> *mtl_ind_sbsN,                                // 1-based SBS material index (0 = air); [n_rayN]
        const arma::Col<short> *mtl_ind_prev_in = nullptr,                   // In (read-only): previous medium (0 = outside), [n_ray]
        const arma::Col<short> *mtl_ind_current_in = nullptr,                // In (read-only): current medium (0 = outside), [n_ray]
        const arma::Col<short> *mtl_ind_buffer_in = nullptr,                 // In (read-only): next-transition buffer (0 = empty), [n_ray]
        const arma::Mat<dtype> *path_dir_prev = nullptr,                     // Physical ray direction entering this segment, `[n_ray, 3]`
        const arma::Col<dtype> *acc_dist_geometric = nullptr,                // Accumulated in-layer geometric distance, `[n_ray]`
        const arma::Col<dtype> *acc_dist_refracted = nullptr,                // Accumulated in-layer refracted distance, `[n_ray]`
        arma::Col<short> *mtl_ind_prev_outN = nullptr,                       // Out: previous medium (0 = outside), written at i; [n_rayN]
        arma::Col<short> *mtl_ind_current_outN = nullptr,                    // Out: current medium (0 = outside), written at i; [n_rayN]
        arma::Col<short> *mtl_ind_buffer_outN = nullptr,                     // Out: next-transition buffer (0 = empty), written at i; [n_rayN]
        arma::Col<dtype> *gainN = nullptr,                                   // In/Out: interaction gain, updated in place; [n_rayN]
        arma::Mat<dtype> *polmatN = nullptr,                                 // In/Out: polarization transfer matrix, updated in place; [8, n_rayN] or [2, n_rayN]
        arma::Mat<dtype> *path_dirN = nullptr,                               // In/Out: Continuation direction, updated in place; [n_rayN]
        arma::Col<dtype> *acc_dist_geometricN = nullptr,                     // Out: Accumulated geometric distance leaving this call, [n_rayN]
        arma::Col<dtype> *acc_dist_refractedN = nullptr,                     // Out: Accumulated refracted distance leaving this call, [n_rayN]
        std::vector<uint8_t> *resolved_typeN = nullptr,                      // Out: Resolved ray type, may be out_typeN (in place), [n_rayN]
        const arma::u32_vec *ray_indN = nullptr,                             // rayN -> ray map; NULL = identity (ray = rayN); [n_rayN]
        double eps = 0.15,                                                   // Airy resolve threshold, >= 0; 0 = always resolve
        arma::Mat<dtype> *origN = nullptr,                                   // In/Out: relaunch origin, corrected in place; [n_rayN, 3]
        arma::Mat<dtype> *destN = nullptr,                                   // In/Out: relaunch destination, corrected in place; [n_rayN, 3]
        const arma::Mat<dtype> *tridir = nullptr,                            // In: vertex-ray directions entering this segment, Cartesian; [n_ray, 9]
        arma::Mat<dtype> *tridirN = nullptr,                                 // In/Out: vertex-ray directions leaving, corrected in place; [n_rayN, 9]
        const std::vector<uint8_t> *verdict_inN = nullptr,                   // In: 1 = sum the bounce series of this event, 0 = leave it to the tracer; NULL = decide by eps; [n_rayN]
        std::vector<uint8_t> *verdict_outN = nullptr);                       // Out: 1 where this call summed a bounce series; [n_rayN]

    // Flag rays for subdivision
    // - Returns true where the ray must be split, [n_ray]
    std::vector<bool> ray_subdivide_flag(
        const arma::fmat &mesh,                       // Faces of the triangular mesh, [n_mesh, 9]
        const arma::fmat &orig,                       // Ray origins in GCS, [n_ray, 3]
        const arma::fmat &dest,                       // Ray destinations in GCS, [n_ray, 3]
        const arma::u32_vec &fbs_ind,                 // 1-based FBS face index, 0 = no hit, [n_ray]
        const arma::fmat &trivec,                     // Beam wavefront vertices relative to ray origin, [n_ray, 9]
        const arma::fmat &tridir,                     // Vertex-ray directions, Cartesian [n_ray, 9]
        const std::vector<quadriga_lib::path> &paths, // Path data storage, [n_ray]
        const arma::Col<short> &mtl_ind_current,      // Current medium (0 = outside), [n_ray]
        uint8_t max_interactions = 20,                // Total number of interactions per ray, 0-255
        uint8_t max_subdivisions = 2,                 // Number of subdivisions, 0-255
        float subdivision_tolerance = 3.0f);          // Max. beam edge length in [m] before subdivision

    // Calculates the intersection of rays and triangles in three dimensions
    // - Implements the Möller–Trumbore ray-triangle intersection algorithm
    // - Supports three compute kernels: GENERIC (scalar), AVX2 (SIMD), and CUDA (GPU)
    // - AVX2 and CUDA compute in single precision, GENERIC in the precision of dtype; for double input, the AVX2
    //   precision depends on the scene size, not on the distance from the coordinate origin (CUDA rounds the coordinates)
    template <typename dtype>
    void ray_triangle_intersect(
        const arma::Mat<dtype> &orig,           // Ray origin points in GCS, Size [ n_ray, 3 ]
        const arma::Mat<dtype> &dest,           // Ray destination points in GCS, Size [ n_ray, 3 ]
        const arma::Mat<dtype> &mesh,           // Faces of the triangular mesh, Size: [ n_mesh, 9 ]
        arma::Mat<dtype> *fbs = nullptr,        // First interaction points in GCS, Size [ n_ray, 3 ]
        arma::Mat<dtype> *sbs = nullptr,        // Second interaction points in GCS, Size [ n_ray, 3 ]
        arma::u32_vec *n_interact = nullptr,    // Number of mesh between orig and dest, Size [ n_ray ]
        arma::u32_vec *fbs_ind = nullptr,       // Index of first hit mesh element, 1-based, 0 = no hit, Size [ n_ray ]
        arma::u32_vec *sbs_ind = nullptr,       // Index of second hit mesh element, 1-based, 0 = no hit, Size [ n_ray ]
        const arma::u32_vec &sub_mesh_ind = {}, // Sub-mesh index, 0-based, (optional input), Length: [ n_sub ]
        const arma::Mat<dtype> &aabb = {},      // Axis-aligned bounding boxes for the sub-meshes, Size [ n_sub, 6 ]
        int use_kernel = 0,                     // Kernel selection: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA
        int gpu_id = 0);                        // GPU device ID for CUDA kernel, ignored otherwise

    // Subdivide rays
    // - Splits each selected beam into 4 sub-beams, writes 4*n_subdiv rays to the first output rows and returns that count
    // - All non-NULL outputs need the same number of rows: too small is re-allocated (content discarded), larger is kept and only partly overwritten, wrong column count throws
    // - Rays are selected by 'index' (all rays if it is empty), no offset is applied to the new origins (they stay in the wavefront plane)
    template <typename dtype>
    arma::uword subdivide_rays(
        const arma::Mat<dtype> &orig,        // Ray origins in GCS, [n_ray, 3]
        const arma::Mat<dtype> &trivec,      // Beam wavefront vertices relative to origin, [n_ray, 9]
        const arma::Mat<dtype> &tridir,      // Vertex-ray directions, spherical [n_ray, 6] or Cartesian [n_ray, 9]
        const flag_list &flags = {},         // Options "transpose" (all outputs transposed: [3/6/9, n_rayN]); default: none
        const arma::Mat<dtype> &dest = {},   // Optional: Ray destinations in GCS, [n_ray, 3] or empty
        arma::Mat<dtype> *origN = nullptr,   // Output: Subdivided ray origins in GCS, [n_rayN, 3]
        arma::Mat<dtype> *trivecN = nullptr, // Output: Subdivided wavefront vertices, [n_rayN, 9]
        arma::Mat<dtype> *tridirN = nullptr, // Output: Subdivided vertex-ray directions, format of 'tridir', [n_rayN, 6 or 9]
        arma::Mat<dtype> *destN = nullptr,   // Output: Subdivided destinations, untouched if 'dest' is not given, [n_rayN, 3]
        const arma::u32_vec &index = {});    // Optional: 0-based ray indices, may repeat, sets output order, [n_subdiv]

    // Subdivide triangles into smaller triangles
    // - Returns the subdivided mesh, Size: [ n_mesh * n_div^2, 9 ]
    template <typename dtype>
    arma::Mat<dtype> subdivide_triangles(
        const arma::Mat<dtype> &mesh,       // Faces of the triangular mesh, Size: [ n_mesh, 9 ]
        arma::uword n_div,                  // Number of divisions per edge, results in n_mesh * n_div^2 triangles
        const arma::uvec &mtl_ind = {},     // Material indices (input); [ n_mesh ]
        arma::uvec *mtl_ind_out = nullptr); // Material indices (output); [ n_mesh * n_div^2 ]

    // Calculate the axis-aligned bounding box (AABB) of a 3D mesh
    // - The mesh can be composed of sub-meshes, where each new sub_mesh is indicated by an index (=row number)
    // - Returns the bounding boxes {x_min, x_max, y_min, y_max, z_min, z_max}, Size: [ n_sub padded to vec_size, 6 ];
    //   padding rows are zeros
    template <typename dtype>
    arma::Mat<dtype> triangle_mesh_aabb(
        const arma::Mat<dtype> &mesh,           // Faces of the triangular mesh, Size: [ n_mesh, 9 ]
        const arma::u32_vec &sub_mesh_ind = {}, // Sub-mesh index, Length: [ n_sub ]
        arma::uword vec_size = 1);              // Vector size for SIMD processing (e.g. 8 for AVX2)

    // Reorganize a 3D mesh into smaller sub-meshes for faster processing
    template <typename dtype>
    arma::uword triangle_mesh_segmentation(
        const arma::Mat<dtype> &mesh,       // Faces of the triangular mesh (input), Size: [ n_mesh, 9 ]
        arma::Mat<dtype> &mesh_out,         // Reorganized mesh (output), Size: [ n_mesh_out, 9 ]
        arma::u32_vec &sub_mesh_ind,        // Sub-mesh index, 0-based, Length: [ n_sub ]
        arma::uword target_size = 1024,     // Target value for the sub-mesh size
        arma::uword vec_size = 1,           // Vector size for SIMD processing (e.g. 8 for AVX2, 32 for CUDA)
        const arma::uvec &mtl_ind = {},     // Material indices (input); [ n_mesh ]
        arma::uvec *mtl_ind_out = nullptr,  // Material indices (output); [ n_mesh_out ]
        arma::u32_vec *mesh_ind = nullptr); // Row in "mesh" of each row of "mesh_out", 1-based, Length: [ n_mesh_out ]

    // Write data to PNG file
    template <typename dtype>
    void write_png(
        const std::string &fn,               // Filename of the PNG file, string
        const arma::Mat<dtype> &data,        // Data matrix
        const flag_list &flags = {},         // Options "log" (transform data to log-domain, 10*log10(data)); default: none
        const std::string &colormap = "jet", // Colormap
        double min_val = NAN,                // Lower clipping bound, NaN = data minimum
        double max_val = NAN);               // Upper clipping bound, NaN = data maximum
}

#endif
