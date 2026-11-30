// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# mesh_check
Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh

- Overlap: a ball of diameter `tolerance` fits into the volume shared by two solids. This includes duplicates and
  objects inside others. Contacts and glued faces are allowed, and the direction of the normals does not matter.
- Open: the surface of a solid is not closed. Inside out: the normals of a closed solid point inwards (negative volume).
- Sheets: sheet faces (`thk > 0`) of three objects share an area in which they are less than 1 mm apart. This is
  the distance below which the ray tracer takes two faces as one event; it can ignore a third sheet or count it as
  another event. Up to two sheets are allowed. Material and normals do not matter; exact copies also count.
- Objects whose faces all have `thk > 0` are not checked for the other problems. Without `mtl_ind` and `mtl_prop`, or
  without a `thk` column, all objects are solids, and open sheets are reported as open.
- An empty result means that no problem was found. It does not prove that the mesh is correct (see Notes).

## Usage:
```
findings = quadriga_lib.RTtools.mesh_check( mesh, obj_ind, mtl_ind, mtl_prop, *, tolerance )
```

## Inputs:
- **`mesh`** — Triangular mesh; each row `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; finite values up to 1e12 m; `(n_mesh, 9)`
- **`obj_ind`** — Object ID of each triangle; any values, e.g. the `obj_ind` output of [[obj_file_read]]; `(n_mesh,)`
- **`mtl_ind`** — 1-based material index of each triangle, 0 = no material, e.g. `csv_ind` of
  [[obj_file_read]]; given together with `mtl_prop`; `(n_mesh,)`; default: `None`
- **`mtl_prop`** — Material properties as a `dict`, e.g. `csv_prop` of [[obj_file_read]]; only `thk` is used, which must
  be finite and not negative; default: `None`
- **`tolerance`** — Diameter of the smallest shared ball that counts as an overlap; > 0; in [m]; default: 0.0005

## Output:
- **`findings`** — List with one `dict` per problem; first open, then inside-out objects, overlaps from large to small,
  and sheets; otherwise in the order of the object IDs. The values are Python strings, lists and numbers, so that
  `json.dumps` can write them.

  | Key | Content |
  |-----|---------|
  | `type` | `"open"`, `"inside_out"`, `"overlap"` or `"sheets"` |
  | `obj` | IDs of all objects involved, ascending |
  | `pos` | Overlap: centre of the ball; open: centre of the object's bounding box, not the hole; inside out: centre of one of its faces; sheets: a point in the shared area; in [m]; `[x, y, z]` |
  | `size` | Overlap: diameter of the largest shared ball found, a lower bound for the largest one that fits; otherwise 0; in [m] |

## Example:
```
import quadriga_lib as qd
mesh, _, _, obj_ind, obj_names, _, _, _, csv_ind, _, csv_prop = qd.RTtools.obj_file_read( 'scene.obj' )
for f in qd.RTtools.mesh_check( mesh, obj_ind, csv_ind, csv_prop ):
    print( f['type'], [ obj_names[i] for i in f['obj'] ], f['pos'], f['size'] )
```

## Notes:
- Only solids are tested for overlaps: a sheet that crosses a solid, or two crossing sheets, is not reported. An object
  with sheet and other faces is a solid, so a loose sheet in it makes it open. The default material table of
  [[obj_file_read]] has no `thk` column; sheets need a material file with thicknesses.
- Each pair of objects gives at most one overlap, also when it overlaps in several places. `size` can be much too small,
  so the order of the overlaps is only a rough guide. It is not the distance by which an object must be moved. Fix the
  problems and run the check again.
- Overlaps just above `tolerance` can be missed. Overlaps of open objects are less reliable. Rounded coordinates far
  from the origin can make touching solids overlap, e.g. `float32` data at 1000 km.
- Co-located sheets: three objects share an area in which their sheets are less than 1 mm apart. The faces must be
  parallel within about 0.8°. Strips narrower than about 1 mm are ignored; between narrow faces, the limit is lower, but
  at least 0.1 mm. The distance is measured perpendicular to the sheets; the ray tracer measures it along the ray.
- Groups of three that have an object in common are one finding. Its objects are connected, but need not all be at one
  place; `pos` is in one of the shared areas. Several layers in one object count once.
- Not found: holes with less than about 10 mm² open area, holes that cancel each other, and parts of an object that
  are inside out while its total volume is positive.
- T-junctions are not holes. If the coordinates were rounded before, e.g. `float32` data or few digits in a file, large
  objects with T-junctions can still be reported as open. Coordinates near the origin help.

## See also:
- [[obj_file_read]] (reads the mesh, the object IDs and the materials from a file)
- [[point_inside_mesh]] (tests whether points are inside an object)
MD!*/

py::list mesh_check(const py::array_t<double> &mesh,
                    const py::handle &obj_ind,
                    const py::handle &mtl_ind,
                    const py::handle &mtl_prop,
                    double tolerance)
{
    const auto mesh_a = qd_python_numpy2arma_Mat<double>(mesh, true);
    const auto obj_ind_a = qd_python_numpy2arma_Col<arma::uword>(obj_ind, true, false, "obj_ind");
    const auto mtl_ind_a = qd_python_numpy2arma_Col<arma::uword>(mtl_ind, true, false, "mtl_ind");
    const auto mtl_prop_map = qd_python_dict2map<double>(mtl_prop);

    py::list out;
    for (const auto &f : quadriga_lib::mesh_check(mesh_a, obj_ind_a, mtl_ind_a, mtl_prop_map, tolerance))
    {
        py::list obj, pos;
        for (arma::uword id : f.obj)
            obj.append(py::int_(id));
        for (double x : f.pos)
            pos.append(x);

        py::dict d;
        d["type"] = f.type;
        d["obj"] = obj;
        d["pos"] = pos;
        d["size"] = f.size;
        out.append(d);
    }
    return out;
}
