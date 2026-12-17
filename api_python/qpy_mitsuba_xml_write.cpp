// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# mitsuba_xml_write
Write a triangle mesh as a Mitsuba 3 scene for Sionna RT

- The scene is an XML file and a folder `<stem>_meshes` next to it with one binary PLY file per object. The XML file
  refers to the PLY files by relative paths, so both are copied together. Sionna RT loads the scene directly.
- An object with faces of several materials becomes one object per material, named `<object>_<material>`.

## Usage:
```
quadriga_lib.RTtools.mitsuba_xml_write( fn, vert_list, face_ind, obj_ind, mtl_ind, obj_names, \
    mtl_names, *, flags, bsdf )
```

## Inputs:
- **`fn`** — Path of the XML file, ending in `.xml`; str or path-like
- **`vert_list`** — Vertices in [m] (e.g. from [[obj_read]]); `(n_vert, 3)`
- **`face_ind`** — Corners of each face as 0-based rows of `vert_list`; integer; `(n_mesh, 3)`
- **`obj_ind`** — Object of each face, 0-based; integer; `(n_mesh,)`
- **`mtl_ind`** — Material of each face, 1-based; 0 is not allowed; integer; `(n_mesh,)`
- **`obj_names`** — Object names, a list of str; `max(obj_ind) + 1` entries
- **`mtl_names`** — Material names, a list of str; `max(mtl_ind)` entries
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"itu"`: maps the material names to the ITU material presets of Sionna RT
- **`bsdf`** — Principled BSDF values for rendering in Mitsuba, columns as the `bsdf` output of
  [[obj_read]]; Sionna RT ignores them; one row per
  entry of `mtl_names`, `(n_mtl, 17)`; default: `None`, none

## See also:
- [[obj_write]] (writes the model as an OBJ file)
MD!*/

void mitsuba_xml_write(const py::handle &fn,
                       py::array_t<double> vert_list,
                       const py::handle &face_ind,
                       const py::handle &obj_ind,
                       const py::handle &mtl_ind,
                       py::list obj_names,
                       py::list mtl_names,
                       py::handle flags,
                       const py::handle &bsdf)
{
    const std::string fn_s = qd_python_path(fn, "fn");

    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    const arma::mat vert_list_a = qd_python_numpy2arma_Mat(vert_list, true);
    const arma::umat face_ind_a = qd_python_numpy2arma_Mat<arma::uword>(face_ind, true, false, "face_ind");
    const arma::uvec obj_ind_a = qd_python_numpy2arma_Col<arma::uword>(obj_ind, true, false, "obj_ind");
    const arma::uvec mtl_ind_a = qd_python_numpy2arma_Col<arma::uword>(mtl_ind, true, false, "mtl_ind");
    const std::vector<std::string> obj_names_a = qd_python_list2vector_Strings(obj_names);
    const std::vector<std::string> mtl_names_a = qd_python_list2vector_Strings(mtl_names);
    const arma::mat bsdf_a = qd_python_numpy2arma_Mat<double>(bsdf, true);

    quadriga_lib::mitsuba_xml_write(fn_s, vert_list_a, face_ind_a, obj_ind_a, mtl_ind_a, obj_names_a, mtl_names_a, flags_l, bsdf_a);
}
