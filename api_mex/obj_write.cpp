// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_tools.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# OBJ_WRITE
Write a triangle mesh with its objects and materials as a Wavefront OBJ file

- The geometry is given either as a mesh or as a vertex list with face indices. The faces are written grouped by
  object. With materials, the function also writes the MTL file for display and, with `csv_names`, the material table
  as a CSV file; both are named after the OBJ file.
- With `mesh`, the corners of one object that are closer than `threshold` become one vertex; objects do not share
  vertices. With `vert_list` and `face_ind`, each object gets its own copy of the vertices it uses, so
  [[obj_read]] returns the same faces with other vertex numbers.

## Usage:
```
[ vert_list_out, face_ind_out ] = quadriga_lib.obj_write( fn, flags, mesh, obj_ind, mtl_ind, ...
    obj_names, mtl_names, vert_list, face_ind, bsdf, threshold, csv_ind, csv_names, csv_prop );
```

## Inputs:
- **`fn`** — Path of the OBJ file, ending in `.obj`; empty: no file is written, only the outputs
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'split'`: splits each object into its connected parts (faces that share a vertex), named `name.001`, `name.002`,
    ...
  - `'defaults'`: the CSV file also gets the columns of the material model that `csv_prop` lacks, with their defaults
- **`mesh`** — Triangle mesh; not together with `vert_list`; `[n_mesh, 9]`; default: `[]`
- **`obj_ind`** — Object of each face, 1-based; the faces of one object must follow each other; `[n_mesh]`;
  default: `[]`, one object named `object`
- **`mtl_ind`** — Visual material of each face, 1-based, 0 = none; `[n_mesh]`; default: `[]`
- **`obj_names`** — Object names, a cell array of strings, at least `max(obj_ind)` entries; needed with `obj_ind`; not
  blank, no line break; default: `{}`
- **`mtl_names`** — Names of the visual materials, a cell array of strings, at least `max(mtl_ind)` entries; no line
  break; default: `{}`
- **`vert_list`** — Vertices in [m]; together with `face_ind`; `[n_vert, 3]`; default: `[]`
- **`face_ind`** — Corners of each face as 1-based rows of `vert_list`; `[n_mesh, 3]`; default: `[]`
- **`bsdf`** — Principled BSDF values of the visual materials, columns as the `bsdf` output of [[obj_read]];
  `[n_mtl, 17]`; default: `[]`, gray
- **`threshold`** — Distance in [m] below which the corners of one object become one vertex; default: 0.001
- **`csv_ind`** — Table material of each face, 1-based, 0 = none (see Notes); `[n_mesh]`; default: `[]`
- **`csv_names`** — Names of all materials of the table, a cell array of strings; unique, not empty, without comma,
  line break or leading `#` or `"`; needed for the CSV file; default: `{}`
- **`csv_prop`** — Material table, a struct with one field per column name, each with one value per `csv_names`
  entry; default: `[]`

## Outputs:
- **`vert_list_out`** — With `mesh`: the merged vertices as written in [m]; with `vert_list`: a copy of `vert_list`;
  `[n_vert, 3]`
- **`face_ind_out`** — Corners of each face as 1-based rows of `vert_list_out`; with `vert_list`: a copy of
  `face_ind`; uint64; `[n_mesh, 3]`

## Notes:
- **Material names in the file**: each face gets a `usemtl` name, from which [[obj_read]] finds the table entry
  again. Without `mtl_ind` it is the `csv_names` entry of the face. With `mtl_ind` it is the `mtl_names` entry, and
  that name, or its part before the first dot, must equal the `csv_names` entry of the face (`csv_ind` 0: no entry
  may match). Without `mtl_ind` and `csv_ind`, the file has no materials and no MTL file is written.
- **Faces without material** that follow faces with one in the same object get `usemtl (null)`, which
  [[obj_read]] reads as 0; a used material named `(null)` is therefore rejected.
- **MTL entries**: equal names with equal `bsdf` rows become one entry; equal names with different rows are renamed
  `name.001`, `name.002`, ...
- **`'split'`** follows the merged vertices, so a mesh whose corners were not merged gives one part per face.
- **CSV columns**: the columns of the material model come first, in a fixed order, then the other columns of
  `csv_prop` in alphabetical order. `'defaults'` fills `a`, `e` and `fRef` with 1, `side` with 3.29 and the others
  with 0.

## See also:
- [[obj_read]] (reads the file)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 14)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    std::string fn = qd_mex_get_string(prhs[0], "", "fn");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 2) ? nullptr : prhs[1], {}, "flags");

    const arma::mat mesh = (nrhs < 3) ? arma::mat() : qd_mex_get_Mat<double>(prhs[2], false, "mesh");

    // Object index: MATLAB 1-based -> C++ 0-based
    const arma::uvec obj_ind = (nrhs < 4) ? arma::uvec() : qd_mex_get_index_Col(prhs[3], "obj_ind");

    // mtl_ind is 1-based on both sides (0 = no material): no shift intended
    arma::uvec mtl_ind = (nrhs < 5) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[4], false, "mtl_ind");
    std::vector<std::string> obj_names = (nrhs < 6) ? std::vector<std::string>() : qd_mex_get_strings(prhs[5], "obj_names");
    std::vector<std::string> mtl_names = (nrhs < 7) ? std::vector<std::string>() : qd_mex_get_strings(prhs[6], "mtl_names");
    const arma::mat vert_list = (nrhs < 8) ? arma::mat() : qd_mex_get_Mat<double>(prhs[7], false, "vert_list");

    // Face indices: 1-based (MATLAB) -> 0-based (C++), read as a vector and reshaped to [n_face, 3]
    arma::umat face_ind = (nrhs < 9) ? arma::umat() : qd_mex_get_index_Col(prhs[8], "face_ind");
    if (nrhs > 8)
        face_ind.reshape(mxGetM(prhs[8]), mxGetN(prhs[8]));

    const arma::mat bsdf = (nrhs < 10) ? arma::mat() : qd_mex_get_Mat<double>(prhs[9], false, "bsdf");
    const double threshold = (nrhs < 11) ? 0.001 : qd_mex_get_scalar<double>(prhs[10], "threshold", 0.001);

    // csv_ind is 1-based on both sides (0 = no material): no shift intended
    arma::uvec csv_ind = (nrhs < 12) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[11], false, "csv_ind");
    std::vector<std::string> csv_names = (nrhs < 13) ? std::vector<std::string>() : qd_mex_get_strings(prhs[12], "csv_names");
    std::unordered_map<std::string, std::vector<double>> csv_prop;
    if (nrhs >= 14)
        csv_prop = qd_mex_struct2map<double>(prhs[13], "csv_prop");

    arma::mat vert_list_out;
    arma::umat face_ind_out;
    arma::umat *p_face_ind_out = (nlhs > 1) ? &face_ind_out : nullptr;

    CALL_QD(quadriga_lib::obj_write<double>(fn, flags, mesh, obj_ind, mtl_ind, obj_names,
                                            mtl_names, vert_list, face_ind, bsdf,
                                            threshold, csv_ind, csv_names, csv_prop, &vert_list_out, p_face_ind_out));

    plhs[0] = qd_mex_copy2matlab(&vert_list_out);

    if (nlhs > 1)
    {
        face_ind_out += 1;
        plhs[1] = qd_mex_copy2matlab(&face_ind_out);
    }
}
