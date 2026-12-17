// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!SECTION_DESC
These functions handle the geometry of a site and the propagation effects that depend on it. They read and write 3D
models with their materials, build and check triangle meshes, sort meshes and point clouds for fast spatial searches,
intersect rays with meshes and points, and compute the diffraction gain of a link. They are the building blocks of
site-specific simulations, such as ray tracing in a city model or a room.

The functions are in the submodule `quadriga_lib.RTtools`, e.g. `quadriga_lib.RTtools.obj_read`; [[write_png]] is
in `quadriga_lib.tools`.

**Functions by task**:

- **Files**: [[obj_read]] reads a Wavefront OBJ model with its materials, [[obj_write]] writes one,
  [[mitsuba_xml_write]] exports a scene for Mitsuba 3 and Sionna RT, [[write_png]] saves a map of values as a
  color-coded image.
- **Meshes**: [[cube]], [[plane]] and [[icosphere]] build simple bodies, [[subdivide_triangles]] refines a mesh,
  [[mesh_check]] finds modeling errors, and [[point_inside_mesh]] tests whether points lie inside objects.
- **Spatial index**: [[triangle_mesh_segmentation]] and [[point_cloud_segmentation]] sort a mesh or a point cloud into
  spatial clusters, and [[triangle_mesh_aabb]] and [[point_cloud_aabb]] give their bounding boxes. The intersection
  functions use both to skip distant geometry.
- **Rays**: [[ray_triangle_intersect]] finds where rays hit a mesh, and [[ray_point_intersect]] finds the points inside
  ray tubes.
- **Propagation**: [[calc_diffraction_gain]] gives the diffraction gain of links in a mesh.

**Terms**:

| Term | Meaning |
| --- | --- |
| Mesh | A surface made of triangles (faces), one row per face with the corners [x1, y1, z1, x2, y2, z2, x3, y3, z3] in [m]. The corners run counterclockwise when seen from the front side. |
| Object | A group of faces that forms one body, such as a wall or a building (`obj_ind`). |
| Material table | The properties of each material, a `dict` with one key per property name (`mtl_prop`, the `csv_prop` output of [[obj_read]]). The [material model](http://quadriga-lib.org/quadriga_lib_material_model.md) defines the properties and formulas, the [materials format](formats.html#materials) the CSV file. |
| Sheet | A face of a material with a thickness `thk` > 0. It stands for a thin layer, such as a window pane, that is not modeled as a body. |
| Sub-mesh, sub-cloud | A spatial cluster of faces or points after segmentation; `sub_mesh_ind` and `sub_cloud_ind` hold the first row of each. |
| AABB | Axis-aligned bounding box, one row [x_min, x_max, y_min, y_max, z_min, z_max] per sub-mesh or sub-cloud. |
| Ray | A straight segment from an origin `orig` to a destination `dest`. |
| Ray tube | A ray with a triangular cross-section that widens with distance: `trivec` holds the corners of the wavefront relative to the origin, `tridir` the directions of the three corner rays. |
| FBS, SBS | The first and second point where a ray hits the mesh. |
| EM mode, scalar mode | EM mode follows polarized waves with a 2×2 Jones matrix per path. Scalar mode (flag `"scalar"`) follows one complex coefficient, such as the sound pressure in acoustics. |

**Conventions**:

- Positions, points, faces and rays: one row per item, in [m] in the global Cartesian coordinate system.
- Link ends are `tx_pos` and `rx_pos`, ray segments `orig` and `dest`. For the reverse link, swap `tx_pos` and
  `rx_pos`.
- Indices: faces, vertices, objects, sub-meshes and sub-clouds are 0-based. Material indices are 1-based, with 0 for
  no material (air). The hit indices `fbs_ind` and `sbs_ind` are 1-based, with 0 for no hit, and so are the row maps
  `forward_ind` and `mesh_ind` of the segmentation functions, with 0 for padding.
- Polarization transfer matrix `polmat`: in EM mode 8 rows per path, interleaved complex and column-major,
  `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]`. The first letter is the receive polarization, the second the transmit
  polarization, as in the `polmat` of [[channel.spherical]]. In scalar mode 2 rows `[Re Im]`.
- Kernels: `use_kernel` 0 selects one automatically, 1 the generic C++ code, 2 AVX2 and 3 CUDA; a kernel that is not
  available throws.
SECTION_DESC!*/

/*!MD
# obj_read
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
mesh, vert_list, face_ind, obj_ind, obj_names, mtl_ind, mtl_names, bsdf, csv_ind, csv_names, csv_prop = \
    quadriga_lib.RTtools.obj_read( fn, fn_csv, *, flags )
```

## Inputs:
- **`fn`** — Path of the OBJ file; empty: only the material table is read
- **`fn_csv`** — Path of the material table (format: [materials](formats.html#materials)); default: `""`, the
  built-in table
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"strictmtl"`: a `usemtl` name without table entry raises an error; without it, the face gets material 0

## Outputs:
- **`mesh`** — Triangle mesh; `(n_mesh, 9)`
- **`vert_list`** — All vertices of the file in [m]; `(n_vert, 3)`
- **`face_ind`** — Corners of each face as 0-based rows of `vert_list`; int64; `(n_mesh, 3)`
- **`obj_ind`** — Object of each face, 0-based; int64; `(n_mesh,)`
- **`obj_names`** — Names of the objects (`o` lines) in file order, also of objects without faces; `object` for faces
  before the first `o` line; list of str
- **`mtl_ind`** — Visual material of each face, 1-based, 0 = none; int64; `(n_mesh,)`
- **`mtl_names`** — Names of the visual materials; list of str, `n_mtl` entries
- **`bsdf`** — Principled BSDF values of the visual materials from the MTL file, columns
  [R, G, B, alpha, roughness, metallic, ior, specular, emission R, G, B, sheen, clearcoat, clearcoat roughness,
  anisotropic, anisotropic rotation, transmission]; empty without an MTL file; `(n_mtl, 17)`
- **`csv_ind`** — Table material of each face, 1-based, 0 = none (used as `mtl_ind` by the propagation functions);
  int64; `(n_mesh,)`
- **`csv_names`** — Names of all materials of the table; list of str, `n_csv` entries
- **`csv_prop`** — The material table: a `dict` with one key per column name, each an array of `n_csv` values (used
  as `mtl_prop` by the propagation functions)

## Notes:
- **OBJ syntax**: faces may be written as `v`, `v/vt`, `v//vn` or `v/vt/vn`; a negative index counts back from the
  last vertex before the face line. Polygons with more than three corners, index 0, indices beyond the vertices
  defined so far and vertex lines with fewer than three numbers raise a `RuntimeError` with the line number. Lines
  may end in LF or CRLF.
- **No material**: `usemtl (null)`, as [[obj_write]] writes it, gives material 0 in `mtl_ind` and `csv_ind`,
  also with `"strictmtl"`.

## See also:
- [[obj_write]], [[mitsuba_xml_write]] (write the model)
- [[mesh_check]] (finds modeling errors)
MD!*/

py::tuple obj_read(const py::handle &fn,
                   const py::handle &fn_csv,
                   py::handle flags)
{
    const std::string fn_s = qd_python_path(fn, "fn");
    const std::string fn_csv_s = qd_python_path(fn_csv, "fn_csv");

    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    arma::mat mesh, vert_list, bsdf;
    arma::umat face_ind;
    arma::uvec obj_ind, mtl_ind, csv_ind;
    std::vector<std::string> obj_names, mtl_names, csv_names;
    std::unordered_map<std::string, std::vector<double>> csv_prop;

    quadriga_lib::obj_read<double>(fn_s, fn_csv_s, flags_l, &mesh, &vert_list, &face_ind,
                                   &obj_ind, &obj_names, &mtl_ind,
                                   &mtl_names, &bsdf, &csv_ind, &csv_names, &csv_prop);

    // Stable dict key order: standard EM columns first, then any extra CSV columns
    std::vector<std::string> order = {"a", "b", "c", "d", "e", "f", "g", "h", "thk",
                                      "att", "attB", "alpha", "alphaB", "fRef", "m",
                                      "resF", "resQ", "resS", "coiF", "coiQ", "tf", "tfB", "tfP", "tfF", "tfQ", "side"};

    return py::make_tuple(
        qd_python_copy2numpy(&mesh),
        qd_python_copy2numpy(&vert_list),
        qd_python_copy2numpy<arma::uword, py::ssize_t>(&face_ind),
        qd_python_copy2numpy<arma::uword, py::ssize_t>(&obj_ind),
        qd_python_copy2list(obj_names),
        qd_python_copy2numpy<arma::uword, py::ssize_t>(&mtl_ind),
        qd_python_copy2list(mtl_names),
        qd_python_copy2numpy(&bsdf),
        qd_python_copy2numpy<arma::uword, py::ssize_t>(&csv_ind),
        qd_python_copy2list(csv_names),
        qd_python_map2dict(csv_prop, order));
}

/*!MD
# obj_write
Write a triangle mesh with its objects and materials as a Wavefront OBJ file

- The geometry is given either as a mesh or as a vertex list with face indices. The faces are written grouped by
  object. With materials, the function also writes the MTL file for display and, with `csv_names`, the material table
  as a CSV file; both are named after the OBJ file.
- With `mesh`, the corners of one object that are closer than `threshold` become one vertex; objects do not share
  vertices. With `vert_list` and `face_ind`, each object gets its own copy of the vertices it uses, so
  [[obj_read]] returns the same faces with other vertex numbers.

## Usage:
```
vert_list_out, face_ind_out = quadriga_lib.RTtools.obj_write( fn, mesh, obj_ind, mtl_ind, \
    obj_names, mtl_names, *, flags, vert_list, face_ind, bsdf, threshold, csv_ind, csv_names, csv_prop )
```

## Inputs:
- **`fn`** — Path of the OBJ file, ending in `.obj`; empty: no file is written, only the outputs
- **`mesh`** — Triangle mesh; not together with `vert_list`; `(n_mesh, 9)`; default: `None`
- **`obj_ind`** — Object of each face, 0-based; the faces of one object must follow each other; `(n_mesh,)`;
  default: `None`, one object named `object`
- **`mtl_ind`** — Visual material of each face, 1-based, 0 = none; `(n_mesh,)`; default: `None`
- **`obj_names`** — Object names, a list of str, at least `max(obj_ind) + 1` entries; needed with `obj_ind`; not
  blank, no line break; default: `None`
- **`mtl_names`** — Names of the visual materials, a list of str, at least `max(mtl_ind)` entries; no line break;
  default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"split"`: splits each object into its connected parts (faces that share a vertex), named `name.001`, `name.002`,
    ...
  - `"defaults"`: the CSV file also gets the columns of the material model that `csv_prop` lacks, with their defaults
- **`vert_list`** — Vertices in [m]; together with `face_ind`; `(n_vert, 3)`; default: `None`
- **`face_ind`** — Corners of each face as 0-based rows of `vert_list`; `(n_mesh, 3)`; default: `None`
- **`bsdf`** — Principled BSDF values of the visual materials, columns as the `bsdf` output of [[obj_read]];
  `(n_mtl, 17)`; default: `None`, gray
- **`threshold`** — Distance in [m] below which the corners of one object become one vertex; default: 0.001
- **`csv_ind`** — Table material of each face, 1-based, 0 = none (see Notes); `(n_mesh,)`; default: `None`
- **`csv_names`** — Names of all materials of the table, a list of str; unique, not empty, without comma, line break
  or leading `#` or `"`; needed for the CSV file; default: `None`
- **`csv_prop`** — Material table, a `dict` with one key per column name, each with one value per `csv_names` entry;
  default: `None`

## Outputs:
- **`vert_list_out`** — With `mesh`: the merged vertices as written in [m]; with `vert_list`: a copy of `vert_list`;
  `(n_vert, 3)`
- **`face_ind_out`** — Corners of each face as 0-based rows of `vert_list_out`; with `vert_list`: a copy of
  `face_ind`; int64; `(n_mesh, 3)`

## Notes:
- **Material names in the file**: each face gets a `usemtl` name, from which [[obj_read]] finds the table entry
  again. Without `mtl_ind` it is the `csv_names` entry of the face. With `mtl_ind` it is the `mtl_names` entry, and
  that name, or its part before the first dot, must equal the `csv_names` entry of the face (`csv_ind` 0: no entry
  may match). Without `mtl_ind` and `csv_ind`, the file has no materials and no MTL file is written.
- **Faces without material** that follow faces with one in the same object get `usemtl (null)`, which
  [[obj_read]] reads as 0; a used material named `(null)` is therefore rejected.
- **MTL entries**: equal names with equal `bsdf` rows become one entry; equal names with different rows are renamed
  `name.001`, `name.002`, ...
- **`"split"`** follows the merged vertices, so a mesh whose corners were not merged gives one part per face.
- **CSV columns**: the columns of the material model come first, in a fixed order, then the other columns of
  `csv_prop` in alphabetical order. `"defaults"` fills `a`, `e` and `fRef` with 1, `side` with 3.29 and the others
  with 0.
- **Argument order**: `flags` is keyword-only, as all options in Python, so `mesh` stays the second argument;
  in C++ and MATLAB `flags` comes right after `fn`.

## See also:
- [[obj_read]] (reads the file)
MD!*/

py::tuple obj_write(const py::handle &fn,
                    py::handle mesh,
                    py::handle obj_ind,
                    py::handle mtl_ind,
                    py::handle obj_names,
                    py::handle mtl_names,
                    py::handle flags,
                    py::handle vert_list,
                    py::handle face_ind,
                    py::handle bsdf,
                    double threshold,
                    py::handle csv_ind,
                    py::handle csv_names,
                    py::handle csv_prop)
{
    const std::string fn_s = qd_python_path(fn, "fn");

    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    // Convert inputs (empty Armadillo object when the handle is None)
    const auto mesh_a = qd_python_numpy2arma_Mat<double>(mesh, true);
    const auto obj_ind_a = qd_python_numpy2arma_Col<arma::uword>(obj_ind, true, false, "obj_ind");
    const auto mtl_ind_a = qd_python_numpy2arma_Col<arma::uword>(mtl_ind, true, false, "mtl_ind");
    const auto vert_list_a = qd_python_numpy2arma_Mat<double>(vert_list, true);
    const auto face_ind_a = qd_python_numpy2arma_Mat<arma::uword>(face_ind, true, false, "face_ind");
    const auto bsdf_a = qd_python_numpy2arma_Mat<double>(bsdf, true);
    const auto obj_names_v = qd_python_list2vector_Strings(obj_names);
    const auto mtl_names_v = qd_python_list2vector_Strings(mtl_names);
    const auto csv_ind_a = qd_python_numpy2arma_Col<arma::uword>(csv_ind, true, false, "csv_ind"); // 1-based (0 = no material), not shifted
    const auto csv_names_v = qd_python_list2vector_Strings(csv_names);

    std::unordered_map<std::string, std::vector<double>> csv_prop_m;
    if (!csv_prop.is_none())
        csv_prop_m = qd_python_dict2map<double>(csv_prop);

    arma::mat vert_list_out;
    arma::umat face_ind_out;

    quadriga_lib::obj_write<double>(fn_s, flags_l, mesh_a, obj_ind_a, mtl_ind_a, obj_names_v,
                                    mtl_names_v, vert_list_a, face_ind_a, bsdf_a,
                                    threshold, csv_ind_a, csv_names_v, csv_prop_m, &vert_list_out, &face_ind_out);

    // Face indices stay 0-based
    auto vert_list_out_py = qd_python_copy2numpy(&vert_list_out);
    auto face_ind_out_py = qd_python_copy2numpy<arma::uword, py::ssize_t>(&face_ind_out);

    return py::make_tuple(vert_list_out_py, face_ind_out_py);
}
