// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!SECTION_DESC
These functions handle the geometry of a site and the propagation effects that depend on it. They read and write 3D
models with their materials, build triangle meshes, sort meshes and point clouds for fast spatial searches, intersect
rays with meshes and points, and compute the reflection and transmission at surfaces and the diffraction gain of a
link. They are the building blocks of site-specific simulations, such as ray tracing in a city model or a room.

**Functions by task**:

- **Files**: [[obj_read]] reads a Wavefront OBJ model with its materials, [[obj_write]] writes one,
  [[mitsuba_xml_write]] exports a scene for Mitsuba 3 and Sionna RT, [[write_png]] saves a map of values as a
  color-coded image.
- **Meshes**: [[cube]], [[plane]] and [[icosphere]] build simple bodies, [[subdivide_triangles]] refines a mesh, and
  [[point_inside_mesh]] tests whether points lie inside objects.
- **Spatial index**: [[triangle_mesh_segmentation]] and [[point_cloud_segmentation]] sort a mesh or a point cloud into
  spatial clusters, and [[triangle_mesh_aabb]] and [[point_cloud_aabb]] give their bounding boxes. The intersection
  functions use both to skip distant geometry.
- **Rays**: [[ray_triangle_intersect]] finds where rays hit a mesh, and [[ray_point_intersect]] finds the points inside
  ray tubes.
- **Propagation**: [[calc_diffraction_gain]] gives the diffraction gain of links in a mesh, and [[ray_mesh_interact]]
  gives the reflection and transmission at the faces that rays hit.

**Terms**:

| Term | Meaning |
| --- | --- |
| Mesh | A surface made of triangles (faces), one row per face with the corners [x1, y1, z1, x2, y2, z2, x3, y3, z3] in [m]. The corners run counterclockwise when seen from the front side. |
| Object | A group of faces that forms one body, such as a wall or a building (`obj_ind`). |
| Material table | The properties of each material, a struct with one field per property name (`mtl_prop`, the `csv_prop` output of [[obj_read]]). The [material model](http://quadriga-lib.org/quadriga_lib_material_model.md) defines the properties and formulas, the [materials format](formats.html#materials) the CSV file. |
| Sheet | A face of a material with a thickness `thk` > 0. It stands for a thin layer, such as a window pane, that is not modeled as a body. |
| Sub-mesh, sub-cloud | A spatial cluster of faces or points after segmentation; `sub_mesh_ind` and `sub_cloud_ind` hold the first row of each. |
| AABB | Axis-aligned bounding box, one row [x_min, x_max, y_min, y_max, z_min, z_max] per sub-mesh or sub-cloud. |
| Ray | A straight segment from an origin `orig` to a destination `dest`. |
| Ray tube | A ray with a triangular cross-section that widens with distance: `trivec` holds the corners of the wavefront relative to the origin, `tridir` the directions of the three corner rays. |
| FBS, SBS | The first and second point where a ray hits the mesh. |
| EM mode, scalar mode | EM mode follows polarized waves with a 2×2 Jones matrix per path. Scalar mode (flag `'scalar'`) follows one complex coefficient, such as the sound pressure in acoustics. |

**Conventions**:

- Positions, points, faces and rays: one row per item, in [m] in the global Cartesian coordinate system.
- Link ends are `tx_pos` and `rx_pos`, ray segments `orig` and `dest`. For the reverse link, swap `tx_pos` and
  `rx_pos`.
- Indices are 1-based, also the material indices, with 0 for no material (air), and the hit indices `fbs_ind` and
  `sbs_ind`, with 0 for no hit.
- Polarization transfer matrix `polmat`: in EM mode 8 rows per path, interleaved complex and column-major,
  `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]`. The first letter is the receive polarization, the second the transmit
  polarization, as in the `polmat` of [[get_channels_spherical]]. In scalar mode 2 rows `[Re Im]`.
- Kernels: `use_kernel` 0 selects one automatically, 1 the generic C++ code, 2 AVX2 and 3 CUDA; a kernel that is not
  available throws.
SECTION_DESC!*/

/*!MD
# OBJ_READ
Read a Wavefront OBJ file with its geometry and materials

- The file holds triangles only, as Blender exports them with "Triangulated Mesh". The function returns the faces as
  a mesh and as a vertex list with indices, the object of each face, and two kinds of materials:
  - visual materials from the MTL file next to the OBJ file (`mtl_ind`, `mtl_names`, `bsdf`), used for display;
  - propagation materials from a material table (`csv_ind`, `csv_names`, `csv_prop`), read from a CSV file or taken
    from the built-in table of ITU-R P.2040 materials.
- A face gets the table entry whose name equals its `usemtl` name, or the part of that name before the first dot, so
  that Blender copies such as `concrete.001` map to `concrete`. Several visual materials can share one table entry.
- With an empty `fn`, only the material table is read, e.g. to inspect a CSV file or the built-in table.

## Usage:
```
[ mesh, vert_list, face_ind, obj_ind, obj_names, mtl_ind, mtl_names, bsdf, ...
    csv_ind, csv_names, csv_prop ] = quadriga_lib.obj_read( fn, fn_csv, flags );
```

## Inputs:
- **`fn`** — Path of the OBJ file; empty: only the material table is read
- **`fn_csv`** — Path of the material table (format: [materials](formats.html#materials)); default: `''`, the
  built-in table
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'strictmtl'`: a `usemtl` name without table entry throws; without it, the face gets material 0

## Outputs:
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`vert_list`** — All vertices of the file in [m]; `[n_vert, 3]`
- **`face_ind`** — Corners of each face as 1-based rows of `vert_list`; uint64; `[n_mesh, 3]`
- **`obj_ind`** — Object of each face, 1-based; uint64; `[n_mesh, 1]`
- **`obj_names`** — Names of the objects (`o` lines) in file order, also of objects without faces; `object` for faces
  before the first `o` line; cell array of strings
- **`mtl_ind`** — Visual material of each face, 1-based, 0 = none; uint64; `[n_mesh, 1]`
- **`mtl_names`** — Names of the visual materials; cell array of strings, `n_mtl` entries
- **`bsdf`** — Principled BSDF values of the visual materials from the MTL file, columns
  [R, G, B, alpha, roughness, metallic, ior, specular, emission R, G, B, sheen, clearcoat, clearcoat roughness,
  anisotropic, anisotropic rotation, transmission]; empty without an MTL file; `[n_mtl, 17]`
- **`csv_ind`** — Table material of each face, 1-based, 0 = none (used as `mtl_ind` by the propagation functions);
  uint64; `[n_mesh, 1]`
- **`csv_names`** — Names of all materials of the table; cell array of strings, `n_csv` entries
- **`csv_prop`** — The material table: a struct with one field per column name, each with `n_csv` values (used as
  `mtl_prop` by the propagation functions)

## Notes:
- **OBJ syntax**: faces may be written as `v`, `v/vt`, `v//vn` or `v/vt/vn`; a negative index counts back from the
  last vertex before the face line. Polygons with more than three corners, index 0, indices beyond the vertices
  defined so far and vertex lines with fewer than three numbers throw an error with the line number. Lines may end in
  LF or CRLF.
- **No material**: `usemtl (null)`, as [[obj_write]] writes it, gives material 0 in `mtl_ind` and `csv_ind`,
  also with `'strictmtl'`.

## See also:
- [[obj_write]], [[mitsuba_xml_write]] (write the model)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 11)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");
    const std::string fn_csv = (nrhs < 2) ? "" : qd_mex_get_string(prhs[1], "", "fn_csv");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");

    arma::mat mesh, vert_list, bsdf;
    arma::umat face_ind;
    arma::uvec obj_ind, mtl_ind, csv_ind;
    std::vector<std::string> obj_names, mtl_names, csv_names;
    std::unordered_map<std::string, std::vector<double>> csv_prop;

    arma::mat *p_vert_list = (nlhs > 1) ? &vert_list : nullptr;
    arma::umat *p_face_ind = (nlhs > 2) ? &face_ind : nullptr;
    arma::uvec *p_obj_ind = (nlhs > 3) ? &obj_ind : nullptr;
    std::vector<std::string> *p_obj_names = (nlhs > 4) ? &obj_names : nullptr;
    arma::uvec *p_mtl_ind = (nlhs > 5) ? &mtl_ind : nullptr;
    std::vector<std::string> *p_mtl_names = (nlhs > 6) ? &mtl_names : nullptr;
    arma::mat *p_bsdf = (nlhs > 7) ? &bsdf : nullptr;
    arma::uvec *p_csv_ind = (nlhs > 8) ? &csv_ind : nullptr;
    std::vector<std::string> *p_csv_names = (nlhs > 9) ? &csv_names : nullptr;
    std::unordered_map<std::string, std::vector<double>> *p_csv_prop = (nlhs > 10) ? &csv_prop : nullptr;

    CALL_QD(quadriga_lib::obj_read<double>(fn, fn_csv, flags, &mesh, p_vert_list, p_face_ind,
                                           p_obj_ind, p_obj_names, p_mtl_ind,
                                           p_mtl_names, p_bsdf, p_csv_ind, p_csv_names, p_csv_prop));

    // face_ind and obj_ind are 0-based in C++ and shifted; mtl_ind and csv_ind are 1-based (0 = no material) already
    plhs[0] = qd_mex_copy2matlab(&mesh);
    if (nlhs > 1)
        plhs[1] = qd_mex_copy2matlab(&vert_list);
    if (nlhs > 2)
    {
        face_ind += 1;
        plhs[2] = qd_mex_copy2matlab(&face_ind);
    }
    if (nlhs > 3)
    {
        obj_ind += 1;
        plhs[3] = qd_mex_copy2matlab(&obj_ind);
    }
    if (nlhs > 4)
        plhs[4] = qd_mex_copy2matlab(&obj_names);
    if (nlhs > 5)
        plhs[5] = qd_mex_copy2matlab(&mtl_ind);
    if (nlhs > 6)
        plhs[6] = qd_mex_copy2matlab(&mtl_names);
    if (nlhs > 7)
        plhs[7] = qd_mex_copy2matlab(&bsdf);
    if (nlhs > 8)
        plhs[8] = qd_mex_copy2matlab(&csv_ind);
    if (nlhs > 9)
        plhs[9] = qd_mex_copy2matlab(&csv_names);
    if (nlhs > 10)
    {
        // Stable field order: standard EM columns first, then any extra CSV columns
        std::vector<std::string> order = {"a", "b", "c", "d", "e", "f", "g", "h", "thk",
                                          "att", "attB", "alpha", "alphaB", "fRef", "m",
                                          "resF", "resQ", "resS", "coiF", "coiQ", "tf", "tfB", "tfP", "tfF", "tfQ", "side"};
        for (const auto &kv : csv_prop)
            if (std::find(order.begin(), order.end(), kv.first) == order.end())
                order.push_back(kv.first);
        plhs[10] = qd_mex_map2struct(csv_prop, order);
    }
}
