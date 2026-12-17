// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# MITSUBA_XML_WRITE
Write a triangle mesh as a Mitsuba 3 scene for Sionna RT

- The scene is an XML file and a folder `<stem>_meshes` next to it with one binary PLY file per object. The XML file
  refers to the PLY files by relative paths, so both are copied together. Sionna RT loads the scene directly.
- An object with faces of several materials becomes one object per material, named `<object>_<material>`.

## Usage:
```
quadriga_lib.mitsuba_xml_write( fn, vert_list, face_ind, obj_ind, mtl_ind, obj_names, ...
    mtl_names, flags, bsdf );
```

## Inputs:
- **`fn`** — Path of the XML file, ending in `.xml`
- **`vert_list`** — Vertices in [m] (e.g. from [[obj_read]]); `[n_vert, 3]`
- **`face_ind`** — Corners of each face as 1-based rows of `vert_list`; `[n_mesh, 3]`
- **`obj_ind`** — Object of each face, 1-based; `[n_mesh]`
- **`mtl_ind`** — Material of each face, 1-based; 0 is not allowed; `[n_mesh]`
- **`obj_names`** — Object names, a cell array of strings; `max(obj_ind)` entries
- **`mtl_names`** — Material names, a cell array of strings; `max(mtl_ind)` entries
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'itu'`: maps the material names to the ITU material presets of Sionna RT
- **`bsdf`** — Principled BSDF values for rendering in Mitsuba, columns as the `bsdf` output of
  [[obj_read]]; Sionna RT ignores them; one row per
  entry of `mtl_names`, `[n_mtl, 17]`; default: `[]`, none

## See also:
- [[obj_write]] (writes the model as an OBJ file)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    (void)plhs; // No outputs

    if (nrhs < 7 || nrhs > 9)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");
    const arma::mat vert_list = qd_mex_get_Mat<double>(prhs[1], false, "vert_list");

    // Face indices: 1-based (MATLAB) -> 0-based (C++), read as a vector and reshaped to [n_mesh, 3]
    arma::umat face_ind = qd_mex_get_index_Col(prhs[2], "face_ind");
    face_ind.reshape(mxGetM(prhs[2]), mxGetN(prhs[2]));

    // Object index: 1-based (MATLAB) -> 0-based (C++)
    const arma::uvec obj_ind = qd_mex_get_index_Col(prhs[3], "obj_ind");

    // mtl_ind is 1-based on both sides: no shift intended
    const arma::uvec mtl_ind = qd_mex_get_Col<arma::uword>(prhs[4], false, "mtl_ind");

    const std::vector<std::string> obj_names = qd_mex_get_strings(prhs[5], "obj_names");
    const std::vector<std::string> mtl_names = qd_mex_get_strings(prhs[6], "mtl_names");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 8) ? nullptr : prhs[7], {}, "flags");
    const arma::mat bsdf = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "bsdf");

    CALL_QD(quadriga_lib::mitsuba_xml_write<double>(fn, vert_list, face_ind, obj_ind, mtl_ind, obj_names,
                                                    mtl_names, flags, bsdf));
}
