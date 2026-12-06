// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_tools.hpp"
#include "qd_helpers_mex.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# OBJ_FILE_WRITE
Write a Wavefront .obj file

- Supply geometry as either `mesh`, or as `vert_list` and `face_ind`; giving both, or neither, is an error
- With `mesh`, `vert_list_out` and `face_ind_out` are derived from it, merging vertices of the same
  object that are closer than `threshold` (no merging across objects)
- With `vert_list` and `face_ind`, each object gets its own block of the vertices it uses, in first-use order, so
  [[obj_file_read]] returns the same faces with renumbered vertices; unused vertices are dropped and vertices shared by
  several objects are written once per object
- Faces are written grouped by object; the faces of each object must form a contiguous block in `obj_ind`
- Without `obj_ind` and `obj_names`, a single object named `object` is written
- With `split_loose_parts`, each object is split into connected components ("separate by loose parts");
  faces sharing a vertex belong to the same part, and parts of a split object are named `name.001`, `name.002`, ...
- Without `mtl_ind` and `csv_ind`, no `usemtl` tags and no `.mtl` file are written
- A face with `mtl_ind = 0` that follows a face with a material in the same object (or part) is preceded by
  `usemtl (null)`, which [[obj_file_read]] reads back as 0; the `.mtl` gets no `(null)` entry. Face order and objects
  are unchanged; a material named `(null)` that is used by a face is rejected with an error (unused entries of
  `mtl_names` may carry the name)
- The `.mtl` file is named after the `.obj` and lists each used material; values default to a gray
  material when `bsdf` is omitted
- Duplicate entries in `mtl_names` are merged into one `.mtl` entry if their `bsdf` rows are identical (or if
  `bsdf` is omitted); duplicates with differing `bsdf` rows are written as `name.001`, `name.002`, ...
- If `csv_names` is given, the EM/acoustic material table is written to a companion `.csv` (named after the
  `.obj`); columns follow a fixed canonical order then any extra `csv_prop` fields; `csv_write_defaults` also
  emits canonical columns absent from `csv_prop`, filled with their defaults (`a`, `e`, `fRef` = 1, `side` = 3.29,
  else 0)

## Usage:
```
[ vert_list_out, face_ind_out ] = quadriga_lib.obj_file_write( fn, mesh, obj_ind, mtl_ind, ...
    obj_names, mtl_names, vert_list, face_ind, bsdf, threshold, csv_ind, csv_names, csv_prop, ...
    csv_write_defaults, split_loose_parts );
```

## Inputs:
- **`fn`** — Path to the output `.obj` file; must end in `.obj`; if empty, no file is written (outputs are still computed)
- **`mesh`** — Triangle coordinates `{X1,Y1,Z1,...,X3,Y3,Z3}` per row; `[n_mesh, 9]`; mutually exclusive with `vert_list` and `face_ind`
- **`obj_ind`** — 1-based object index per face; `[n_mesh]`; each object must form a contiguous block
- **`mtl_ind`** — 1-based material index per face (0 = no material); `[n_mesh]`; omit or pass `[]` for no materials or to take the materials from `csv_ind`
- **`obj_names`** — Object names; cell array of strings; length >= max(obj_ind); required if `obj_ind` is given; not empty or white space only, no line break
- **`mtl_names`** — Material names; cell array of strings; length >= max(mtl_ind); required if max(mtl_ind) > 0; no line break
- **`vert_list`** — Vertex positions; `[n_vert, 3]`; only valid with `face_ind`
- **`face_ind`** — 1-based vertex indices per face; `[n_mesh, 3]`; required with `vert_list`
- **`bsdf`** — Principled BSDF values for the `.mtl` file; `[n_mtl, 17]`; see [[obj_file_read]] for the column layout
- **`threshold`** — Vertex co-location distance for merging within an object; default: 0.001 (1 mm)
- **`csv_ind`** *(optional)* — 1-based EM/acoustic-material index per face (0 = no material); `[n_mesh]`; stored as the `usemtl` material names:
  - [[obj_file_read]] looks up the names in the written `.csv`
  - Without `mtl_ind`: the faces get their `csv_names` as `usemtl` names
  - With `mtl_ind`: the `usemtl` name of a face is its `mtl_names` entry; that name, or its part before the first
    dot, must be the `csv_names` entry of the face's `csv_ind` (`csv_ind` 0: no entry may match)
- **`csv_names`** *(optional)* — EM/acoustic material names, unique, not empty, without comma, line break or leading `#` or `"`; cell array of strings; required to write the `.csv`
- **`csv_prop`** *(optional)* — Material properties as a struct; each field is one CSV column holding a vector of length `numel(csv_names)`
- **`csv_write_defaults`** — If true, also write canonical columns absent from `csv_prop` using their defaults; default: false
- **`split_loose_parts`** — If true, split each object into connected components; default: false

## Outputs:
- **`vert_list_out`** — Vertices derived from `mesh`, or a copy of `vert_list`; `[n_vert, 3]`
- **`face_ind_out`** — 1-based face indices derived from `mesh`, or a copy of `face_ind`; uint64; `[n_mesh, 3]`

## See also:
- [[obj_file_read]] (for reading OBJ files and the BSDF column layout)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 15)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    std::string fn = qd_mex_get_string(prhs[0], "", "fn");

    const arma::mat mesh = (nrhs < 2) ? arma::mat() : qd_mex_get_Mat<double>(prhs[1], false, "mesh");

    // Object index: MATLAB 1-based -> C++ 0-based
    const arma::uvec obj_ind = (nrhs < 3) ? arma::uvec() : qd_mex_get_index_Col(prhs[2], "obj_ind");

    // mtl_ind is 1-based on both sides (0 = no material): no shift intended
    arma::uvec mtl_ind = (nrhs < 4) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[3], false, "mtl_ind");
    std::vector<std::string> obj_names = (nrhs < 5) ? std::vector<std::string>() : qd_mex_get_strings(prhs[4], "obj_names");
    std::vector<std::string> mtl_names = (nrhs < 6) ? std::vector<std::string>() : qd_mex_get_strings(prhs[5], "mtl_names");
    const arma::mat vert_list = (nrhs < 7) ? arma::mat() : qd_mex_get_Mat<double>(prhs[6], false, "vert_list");

    // Face indices: 1-based (MATLAB) -> 0-based (C++), read as a vector and reshaped to [n_face, 3]
    arma::umat face_ind = (nrhs < 8) ? arma::umat() : qd_mex_get_index_Col(prhs[7], "face_ind");
    if (nrhs > 7)
        face_ind.reshape(mxGetM(prhs[7]), mxGetN(prhs[7]));

    const arma::mat bsdf = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "bsdf");
    const double threshold = (nrhs < 10) ? 0.001 : qd_mex_get_scalar<double>(prhs[9], "threshold", 0.001);

    // csv_ind is 1-based on both sides (0 = no material): no shift intended
    arma::uvec csv_ind = (nrhs < 11) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[10], false, "csv_ind");
    std::vector<std::string> csv_names = (nrhs < 12) ? std::vector<std::string>() : qd_mex_get_strings(prhs[11], "csv_names");
    std::unordered_map<std::string, std::vector<double>> csv_prop;
    if (nrhs >= 13)
        csv_prop = qd_mex_struct2map<double>(prhs[12], "csv_prop");
    const bool csv_write_defaults = (nrhs < 14) ? false : qd_mex_get_scalar<bool>(prhs[13], "csv_write_defaults", false);

    const bool split_loose_parts = (nrhs < 15) ? false : qd_mex_get_scalar<bool>(prhs[14], "split_loose_parts", false);

    arma::mat vert_list_out;
    arma::umat face_ind_out;
    arma::umat *p_face_ind_out = (nlhs > 1) ? &face_ind_out : nullptr;

    CALL_QD(quadriga_lib::obj_file_write<double>(fn, mesh, obj_ind, mtl_ind, obj_names, mtl_names,
                                                 &vert_list_out, p_face_ind_out, vert_list, face_ind,
                                                 bsdf, threshold, csv_ind, csv_names, csv_prop,
                                                 csv_write_defaults, split_loose_parts));

    plhs[0] = qd_mex_copy2matlab(&vert_list_out);

    if (nlhs > 1)
    {
        face_ind_out += 1;
        plhs[1] = qd_mex_copy2matlab(&face_ind_out);
    }
}
