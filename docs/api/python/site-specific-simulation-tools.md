# Site-specific simulation tools

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/python_api.html#sec-site-specific-simulation-tools

| Function | Summary |
| --- | --- |
| [calc_diffraction_gain](#calc_diffraction_gain) | Calculate diffraction gain for multiple TX-RX pairs using a 3D triangular mesh |
| [cube](#cube) | Construct a triangulated cube mesh |
| [generate_diffraction_paths](#generate_diffraction_paths) | Generate elliptic propagation paths and weights for diffraction gain estimation |
| [icosphere](#icosphere) | Construct a geodesic polyhedron from recursive icosahedron subdivision |
| [mesh_check](#mesh_check) | Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh |
| [mitsuba_xml_file_write](#mitsuba_xml_file_write) | Write a triangular mesh to a Mitsuba 3 XML scene file |
| [obj_file_read](#obj_file_read) | Read a Wavefront `.obj` file and extract geometry, visual materials, and EM/acoustic materials |
| [obj_file_write](#obj_file_write) | Write a Wavefront .obj file |
| [plane](#plane) | Construct a triangulated plane mesh |
| [point_cloud_aabb](#point_cloud_aabb) | Compute the axis-aligned bounding boxes (AABB) of a 3D point cloud |
| [point_cloud_segmentation](#point_cloud_segmentation) | Reorganize a point cloud into spatial sub-clouds for efficient processing |
| [point_inside_mesh](#point_inside_mesh) | Test whether 3D points are inside a triangle mesh using raycasting |
| [ray_point_intersect](#ray_point_intersect) | Calculate intersections of ray beams with points in 3D space |
| [ray_triangle_intersect](#ray_triangle_intersect) | Compute ray-triangle intersections in 3D using the Möller–Trumbore algorithm |
| [subdivide_triangles](#subdivide_triangles) | Subdivide triangles into smaller triangles |
| [triangle_mesh_aabb](#triangle_mesh_aabb) | Calculate the axis-aligned bounding box (AABB) of a triangle mesh and its sub-meshes |
| [triangle_mesh_segmentation](#triangle_mesh_segmentation) | Reorganize a 3D triangular mesh into spatially clustered sub-meshes for faster processing |
| [write_png](#write_png) | Write a data matrix to a color-coded PNG file |

---
<a id="calc_diffraction_gain"></a>
## calc_diffraction_gain
Calculate diffraction gain for multiple TX-RX pairs using a 3D triangular mesh

Also in: [C++](../cpp/site-specific-simulation-tools.md#calc_diffraction_gain) · [MATLAB](../mex/site-specific-simulation-tools.md#calc_diffraction_gain)

- Estimates diffraction gain by evaluating Fresnel ellipsoid obstruction; each TX-RX path is divided
  into `n_path` elliptic-arc paths (controlled by `lod`), each approximated by `n_seg` line segments
- Segment attenuation is combined via weighted summation calibrated to 2D UTD coefficients,
  generalized to arbitrary 3D shapes
- Optional sub-mesh indexing (see [triangle_mesh_segmentation](#triangle_mesh_segmentation)) accelerates computation by skipping
  triangles whose bounding box does not intersect the TX-RX path
- The material model and its columns: [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md); the CSV format
  of the material table: [Data Formats](../../formats.md)

### Usage:
```python
# Output as tuple
data = quadriga_lib.RTtools.calc_diffraction_gain( orig, dest, mesh, mtl_ind, mtl_prop, \
    center_freq, *, lod, verbose, sub_mesh_ind, use_kernel, gpu_id, scalar_mode, \
    thin_slab_threshold, apply_fspl, apply_phase )

# Unpacked outputs
gain, polmat, coord = quadriga_lib.RTtools.calc_diffraction_gain( orig, dest, mesh, mtl_ind, mtl_prop, \
    center_freq, *, lod, verbose, sub_mesh_ind, use_kernel, gpu_id, scalar_mode, \
    thin_slab_threshold, apply_fspl, apply_phase )
```

### Inputs:
- **`orig`** — TX positions; `(n_pos, 3)`
- **`dest`** — RX positions; `(n_pos, 3)`
- **`mesh`** — Triangle vertices, each row `[X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3]`; `(n_mesh, 9)`
- **`mtl_ind`** — 1-based material index per face (0 = no material; the `csv_ind` output of [obj_file_read](#obj_file_read)); `(n_mesh,)`
- **`mtl_prop`** — Material properties as a `dict`; each key is one column (the `csv_prop` output of [obj_file_read](#obj_file_read)) mapping to a 1D array of length `n_mtl`
- **`center_freq`** — Center frequency in Hz; in scalar mode the acoustic frequency
- **`lod`** — Level of detail (0–7), controls `n_path` and `n_seg`: 0 = direct ray only (1 path, 1 segment);
  1 / 2 = 7 / 19 paths with 3 segments; 3 = 37 paths, 4 segments; 4 = 61 paths, 5 segments; 5 / 6 = 1 / 2 paths
  with 2 segments (debug); 7 = direct line in 10 segments; default: 2
- **`verbose`** — Verbosity level; default: 0
- **`sub_mesh_ind`** — 0-based sub-mesh index for acceleration; see [triangle_mesh_segmentation](#triangle_mesh_segmentation); `(n_sub,)` or `None`; default: `None`
- **`use_kernel`** — Kernel selection: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA; error if unavailable; auto as in [ray_triangle_intersect](#ray_triangle_intersect); default: 0
- **`gpu_id`** — CUDA device ID; ignored for non-CUDA kernels; default: 0
- **`scalar_mode`** — If `True`, uses scalar transmission (TE-only reflection coefficient,
  energy-conservation transmission) instead of EM TE/TM averaging; default: `False`
- **`thin_slab_threshold`** — Thin-slab (Fabry-Pérot) resolve threshold; 0 = resolve always, 1 = resolve
  never; default: 0
- **`apply_fspl`** — If `True`, folds the geometric spreading loss into `gain`, making it an absolute
  propagation gain instead of a value relative to FSPL. The reference distance is the direct TX-RX
  distance, matching the `path_length` used by [qrt_file_read](channel-data-and-processing.md#qrt_file_read) for a
  transmission-only path. EM mode: `32.45 + 20*log10(f_GHz) + 20*log10(d_m)` dB; scalar mode:
  `20*log10(d_m) + alpha(f)*d_m` dB, with `alpha` from ISO 9613-1 at T = 20 °C, RH = 50 %, p = 1 atm.;
  default: `False`
- **`apply_phase`** — If `True`, multiplies `polmat` by the propagation phase `exp(-j*2*pi*d/lambda)`
  using the same direct TX-RX distance. The wavelength follows from `center_freq` and the medium
  wave speed (speed of light in EM mode, speed of sound in scalar mode). The term has unit magnitude,
  so `polmat` stays normalized. This is the phase [channel.spherical](channel-generators.md#channel.spherical) would otherwise add from
  `path_length`; default: `False`

### Outputs:
- **`gain`** — Diffraction gain per TX-RX pair, linear power scale; `(n_pos,)`. Relative to FSPL by
  default (bounded by 0 and 1), absolute propagation gain when `apply_fspl = True`
- **`polmat`** — Normalized polarization transfer matrix: the amplitude carries no path gain (max column
  power is 1), only the relative polarization coupling and phase; `gain` holds the power. EM mode:
  interleaved complex, column-major `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]` with labels `<rx><tx>`:
  rows 0-1 = (V rx, V tx), rows 2-3 = (H rx, V tx), rows 4-5 = (V rx, H tx), rows 6-7 = (H rx, H tx), the row
  order of `polmat` in [channel.spherical](channel-generators.md#channel.spherical), `(8, n_pos)`; scalar
  mode: scalar pressure coefficient `[Re Im]`, `(2, n_pos)`
- **`coord`** — Diffracted path coordinates excluding endpoints; `(3, n_seg-1, n_pos)` with `n_seg` from `lod`
  (e.g. `(3, 2, n_pos)` for lod 2, `(3, 9, n_pos)` for lod 7, `(3, 0, n_pos)` for lod 0)

### See also:
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (generates `sub_mesh_ind`)
- [obj_file_read](#obj_file_read) (defines the material format)
- [qrt_file_read](channel-data-and-processing.md#qrt_file_read) (same path-loss model, used by `apply_fspl`)
- [channel.spherical](channel-generators.md#channel.spherical) (applies the same propagation phase as `apply_phase`)

---
<a id="cube"></a>
## cube
Construct a triangulated cube mesh

Also in: [C++](../cpp/site-specific-simulation-tools.md#cube) · [MATLAB](../mex/site-specific-simulation-tools.md#cube)

- Generates a Blender-style cube: a 2 x 2 x 2 box centered at the origin (vertices at +/-1)
- Each of the 6 faces is split into 2 triangles, yielding 12 triangles at n_div = 1
- Optional uniform subdivision produces 12 · n_div^2 triangles
- Triangle winding is consistent (outward-facing normals), compatible with obj_file_write
- Scale, rotation, and translation are applied in that order (scale -> rotate -> translate)
- A negative scale mirrors the cube; when the product of the scales is negative, the winding is swapped so that
  the normals stay outward (as Blender's "Apply Scale")

### Usage:
```python
mesh = quadriga_lib.RTtools.cube( scale, rotation, location, *, n_div )
```

### Inputs:
- **`scale`** — Length 1 scales all axes uniformly; length 3 scales (x, y, z) independently;
  `None` or empty = 1 (no scaling); default: `None`
- **`rotation`** — Euler angles about (x, y, z), applied as R = Rz·Ry·Rx (Blender XYZ); shape `(3,)`;
  `None` or empty = no rotation; default: `None`
- **`location`** — Translation (x, y, z); shape `(3,)`; `None` or empty = origin; default: `None`
- **`n_div`** — Number of subdivisions per edge; yields 12 · n_div^2 triangles; default: 1

### Output:
- **`mesh`** — Triangle mesh; each row holds (x1, y1, z1, x2, y2, z2, x3, y3, z3); `(12 · n_div^2, 9)`

---
<a id="generate_diffraction_paths"></a>
## generate_diffraction_paths
Generate elliptic propagation paths and weights for diffraction gain estimation

Also in: [C++](../cpp/site-specific-simulation-tools.md#generate_diffraction_paths) · [MATLAB](../mex/site-specific-simulation-tools.md#generate_diffraction_paths)

- Generates inputs required by [calc_diffraction_gain](#calc_diffraction_gain): elliptic-arc paths sampling the Fresnel ellipsoid volume
  between each TX-RX pair, plus per-segment weights
- Each ellipsoid has `n_path` paths, each with `n_seg` segments; `orig` and `dest` lie on the semi-major axis
- Weights are derived from the knife-edge diffraction model; initial weights normalized so
  `sum(prod(weight, axis=2), axis=1) = 1`

### Usage:
```python
ray_x, ray_y, ray_z, weight = quadriga_lib.RTtools.generate_diffraction_paths( orig, dest, \
    center_freq, lod, *, scalar_mode )
```

### Inputs:
- **`orig`** — TX positions; `(n_pos, 3)`
- **`dest`** — RX positions; `(n_pos, 3)`
- **`center_freq`** — Center frequency in Hz; in scalar mode the acoustic frequency
- **`lod`** — Level of detail; controls `n_path` and `n_seg`:
   | `lod` | `n_path` | `n_seg` | Note  |
   | ----- | -------- | ------- | ----- |
   | 1     | 7        | 3       | -     |
   | 2     | 19       | 3       | -     |
   | 3     | 37       | 4       | -     |
   | 4     | 61       | 5       | -     |
   | 5     | 1        | 2       | debug |
   | 6     | 2        | 2       | debug |
   | 7     | 1        | 10      | direct line in 10 segments |

- **`scalar_mode`** — `True` = acoustic: the Fresnel ellipsoids use the wavelength `343 / center_freq`;
  default: `False` (EM, `299792458 / center_freq`)

### Outputs:
- **`ray_x`** — x-coordinates of path waypoints (excluding endpoints); `(n_pos, n_path, n_seg-1)`
- **`ray_y`** — y-coordinates of path waypoints (excluding endpoints); `(n_pos, n_path, n_seg-1)`
- **`ray_z`** — z-coordinates of path waypoints (excluding endpoints); `(n_pos, n_path, n_seg-1)`
- **`weight`** — Per-segment weights; `(n_pos, n_path, n_seg)`

### See also:
- [calc_diffraction_gain](#calc_diffraction_gain) (consumes the output of this function)

---
<a id="icosphere"></a>
## icosphere
Construct a geodesic polyhedron from recursive icosahedron subdivision

Also in: [C++](../cpp/site-specific-simulation-tools.md#icosphere) · [MATLAB](../mex/site-specific-simulation-tools.md#icosphere)

- Produces 20 · n_div² triangular faces, each pointing outward from origin
- All vertices lie on a sphere of specified radius
- Suitable for uniform angular sampling (ray tracing, antenna patterns, spatial grids)

### Usage:
```python
# Output as tuple
data = quadriga_lib.RTtools.icosphere( n_div, radius, *, direction_xyz )

# Unpacked outputs
center, length, vert, direction = quadriga_lib.RTtools.icosphere( n_div, radius, *, direction_xyz )
```

### Inputs:
- **`n_div`** — Number of subdivisions; generates 20 · n_div² faces
- **`radius`** — Radius of icosphere in meters; finite and positive
- **`direction_xyz`** — Output directions in Cartesian (true) or spherical
  azimuth/elevation (false); default: false

### Outputs:
- **`center`** — Face center coordinates in Cartesian space; each vector points radially outward
  from origin with magnitude equal to the inradius of the face; `(n_faces, 3)`
- **`length`** — Distance from origin to face plane; equals the magnitude of each
  `center` vector; `(n_faces,)`
- **`vert`** — Vertex offsets from face center `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `(n_faces, 9)`
- **`direction`** — Directions of the vertex rays; spherical `{az1,el1,az2,el2,az3,el3}` or Cartesian
  `{x1,y1,z1,x2,y2,z2,x3,y3,z3}` per `direction_xyz` flag; `(n_faces, 6)` or `(n_faces, 9)`

---
<a id="mesh_check"></a>
## mesh_check
Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh

Also in: [C++](../cpp/site-specific-simulation-tools.md#mesh_check) · Not in: MATLAB

- Overlap: a ball of diameter `tolerance` fits into the volume shared by two solids. This includes duplicates and
  objects inside others. Contacts and glued faces are allowed, and the direction of the normals does not matter.
- Open: the surface of a solid is not closed. Inside out: the normals of a closed solid point inwards (negative volume).
- Sheets: sheet faces (`thk > 0`) of three objects share an area in which they are less than 1 mm apart. This is
  the distance below which the ray tracer takes two faces as one event; it can ignore a third sheet or count it as
  another event. Up to two sheets are allowed. Material and normals do not matter; exact copies also count.
- Objects whose faces all have `thk > 0` are not checked for the other problems. Without `mtl_ind` and `mtl_prop`, or
  without a `thk` column, all objects are solids, and open sheets are reported as open.
- An empty result means that no problem was found. It does not prove that the mesh is correct (see Notes).

### Usage:
```python
findings = quadriga_lib.RTtools.mesh_check( mesh, obj_ind, mtl_ind, mtl_prop, *, tolerance )
```

### Inputs:
- **`mesh`** — Triangular mesh; each row `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; finite values up to 1e12 m; `(n_mesh, 9)`
- **`obj_ind`** — Object ID of each triangle; any values, e.g. the `obj_ind` output of [obj_file_read](#obj_file_read); `(n_mesh,)`
- **`mtl_ind`** — 1-based material index of each triangle, 0 = no material, e.g. `csv_ind` of
  [obj_file_read](#obj_file_read); given together with `mtl_prop`; `(n_mesh,)`; default: `None`
- **`mtl_prop`** — Material properties as a `dict`, e.g. `csv_prop` of [obj_file_read](#obj_file_read); only `thk` is used, which must
  be finite and not negative; default: `None`
- **`tolerance`** — Diameter of the smallest shared ball that counts as an overlap; > 0; in [m]; default: 0.0005

### Output:
- **`findings`** — List with one `dict` per problem; first open, then inside-out objects, overlaps from large to small,
  and sheets; otherwise in the order of the object IDs. The values are Python strings, lists and numbers, so that
  `json.dumps` can write them.

  | Key | Content |
  |-----|---------|
  | `type` | `"open"`, `"inside_out"`, `"overlap"` or `"sheets"` |
  | `obj` | IDs of all objects involved, ascending |
  | `pos` | Overlap: centre of the ball; open: centre of the object's bounding box, not the hole; inside out: centre of one of its faces; sheets: a point in the shared area; in [m]; `[x, y, z]` |
  | `size` | Overlap: diameter of the largest shared ball found, a lower bound for the largest one that fits; otherwise 0; in [m] |

### Example:
```python
import quadriga_lib as qd
mesh, _, _, obj_ind, obj_names, _, _, _, csv_ind, _, csv_prop = qd.RTtools.obj_file_read( 'scene.obj' )
for f in qd.RTtools.mesh_check( mesh, obj_ind, csv_ind, csv_prop ):
    print( f['type'], [ obj_names[i] for i in f['obj'] ], f['pos'], f['size'] )
```

### Notes:
- Only solids are tested for overlaps: a sheet that crosses a solid, or two crossing sheets, is not reported. An object
  with sheet and other faces is a solid, so a loose sheet in it makes it open. The default material table of
  [obj_file_read](#obj_file_read) has no `thk` column; sheets need a material file with thicknesses.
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

### See also:
- [obj_file_read](#obj_file_read) (reads the mesh, the object IDs and the materials from a file)
- [point_inside_mesh](#point_inside_mesh) (tests whether points are inside an object)

---
<a id="mitsuba_xml_file_write"></a>
## mitsuba_xml_file_write
Write a triangular mesh to a Mitsuba 3 XML scene file

Also in: [C++](../cpp/site-specific-simulation-tools.md#mitsuba_xml_file_write) · [MATLAB](../mex/site-specific-simulation-tools.md#mitsuba_xml_file_write)

- The XML file can be loaded by NVIDIA Sionna RT
- Creates a subdirectory `<stem>_meshes/` next to the XML file and writes one binary PLY file per object into it;
  both the XML and the mesh folder must be distributable together; the XML refers to each PLY file by its path
  relative to the XML file (`<stem>_meshes/<object>.ply`)
- An object whose faces use more than one material is split into one object per material, named
  `<obj_name>_<mtl_name>`
- The material model and its columns: [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md); the CSV format
  of the material table: [Data Formats](../../formats.md)

### Usage:
```python
quadriga_lib.RTtools.mitsuba_xml_file_write( fn, vert_list, face_ind, obj_ind, mtl_ind, obj_names, \
    mtl_names, bsdf, *, map_to_itu_materials )
```

### Inputs:
- **`fn`** — Output file path including `.xml` extension; str or path-like
- **`vert_list`** — Vertex coordinates (x, y, z); `(n_vert, 3)`
- **`face_ind`** — Triangle definitions as 0-based vertex indices; integer; `(n_mesh, 3)`
- **`obj_ind`** — 0-based object index per triangle; integer; `(n_mesh,)`
- **`mtl_ind`** — 1-based material index per triangle; every face must reference a material (0 is rejected); integer;
  `(n_mesh,)`
- **`obj_names`** — Object names; list of str; length `max(obj_ind) + 1`
- **`mtl_names`** — Material names; list of str; length `max(mtl_ind)` (material `w` is `mtl_names[w - 1]`)
- **`bsdf`** — BSDF material parameters per material; ignored by Sionna RT, used only by the Mitsuba renderer;
  see [obj_file_read](#obj_file_read) for the field definitions; `(len(mtl_names), 17)`; default: `None` (no BSDF)
- **`map_to_itu_materials`** — If `True`, maps material names to ITU presets recognised by Sionna RT; default: `False`

### See also:
- [obj_file_read](#obj_file_read) (source for mesh data and BSDF field layout)

---
<a id="obj_file_read"></a>
## obj_file_read
Read a Wavefront `.obj` file and extract geometry, visual materials, and EM/acoustic materials

Also in: [C++](../cpp/site-specific-simulation-tools.md#obj_file_read) · [MATLAB](../mex/site-specific-simulation-tools.md#obj_file_read)

- Parses a triangulated `.obj`; quads and n-gons are rejected. Face references may be `v`, `v/vt`, `v//vn` or
  `v/vt/vn`; a negative (relative) index counts back from the last vertex defined before the face line (`-1` = that
  vertex). Index 0, or an index beyond the vertices defined before the face, raises a `RuntimeError`, for any requested outputs
- A vertex line `v x y z` needs three numbers (further values, such as `w`, are ignored); otherwise a `RuntimeError`
  with the line number
- Lines may end in LF or CRLF (`.obj`, `.mtl` and material CSV)
- Two independent material systems are returned:
  - Visual side, from the companion `.mtl`: `mtl_ind`, `mtl_names` (raw `usemtl` names), and `bsdf`.
  - EM/acoustic side, from a material table (`fn_csv`, or a built-in ITU-R P.2040 default): `csv_ind`,`csv_names`, `csv_prop`.
- A face's `usemtl` name is matched to the table by exact name, then by the base name (everything
  before the first dot, so Blender sub-materials like `concrete.gray` map to `concrete`)
- `usemtl (null)` (written by [obj_file_write](#obj_file_write)) marks the following faces as having no material: index 0 in
  `mtl_ind` and `csv_ind` (also with `csv_strict`); `(null)` is not listed in `mtl_names` or `bsdf`
- Unmatched names raise an error when `csv_strict = True`; otherwise they map to index 0 (no material)
- Geometry indices (`face_ind`, `obj_ind`) are 0-based; material indices (`mtl_ind`, `csv_ind`) are
  1-based, with 0 reserved for the outside / no-material state
- With an empty `fn`, geometry and `.mtl` outputs are empty and only the table (`csv_names`,
  `csv_prop`) is populated; if `fn_csv` is also empty, the built-in default table is returned
- The material model and its columns: [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md); the CSV format
  of the material table: [Data Formats](../../formats.md)

### Usage:
```python
mesh, vert_list, face_ind, obj_ind, obj_names, mtl_ind, mtl_names, bsdf, csv_ind, csv_names, csv_prop = \
    quadriga_lib.RTtools.obj_file_read( fn, fn_csv, *, csv_strict )
```

### Inputs:
- **`fn`** — Path to the `.obj` file; empty loads only the material table
- **`fn_csv`** — Path to an EM/acoustic material CSV; must contain a `name` column. Unmatched faces map
  to index 0 (no material) unless `csv_strict` is set; empty uses the built-in default table; default: `""`
- **`csv_strict`** — If `True`, raise when a `usemtl` material is absent from the table; otherwise map to 
  index 0 (no material); default: `False`

### Outputs:
- **`mesh`** — Triangle vertex coordinates `[X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3]` per row; `(n_mesh, 9)`
- **`vert_list`** — All vertex positions in the file; `(n_vert, 3)`
- **`face_ind`** — 0-based vertex indices into `vert_list` per triangle; int64; `(n_mesh, 3)`
- **`obj_ind`** — 0-based object index per triangle; int64; `(n_mesh,)`
- **`obj_names`** — Object names of the `o` lines in file order (`object` for faces before the first one), also of
  objects without faces; list of `str`; indexed by `obj_ind`
- **`mtl_ind`** — 1-based visual-material index per triangle (0 = no material); int64; `(n_mesh,)`
- **`mtl_names`** — Visual material names (raw `usemtl`); list of `str`; length `n_mtl`
- **`bsdf`** — Principled BSDF values from the `.mtl`; `(n_mtl, 17)`
- **`csv_ind`** — 1-based EM/acoustic-material index per triangle (0 = no material); int64; `(n_mesh,)`
- **`csv_names`** — Material names from the table; list of `str`; length `n_csv`
- **`csv_prop`** — Material properties as a `dict`; each key is one CSV column (excluding `name`)
  mapping to a 1D array of length `n_csv`

### See also:
- [obj_file_write](#obj_file_write) (for writing OBJ files)
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (used to calculate indexed mesh for faster processing)

---
<a id="obj_file_write"></a>
## obj_file_write
Write a Wavefront .obj file

Also in: [C++](../cpp/site-specific-simulation-tools.md#obj_file_write) · [MATLAB](../mex/site-specific-simulation-tools.md#obj_file_write)

- Supply geometry as either `mesh`, or as `vert_list` and `face_ind`; giving both, or neither, is an error
- With `mesh`, `vert_list_out` and `face_ind_out` are derived from it, merging vertices of the same object
  that are closer than `threshold` (no merging across objects)
- With `vert_list` and `face_ind`, each object gets its own block of the vertices it uses, in first-use order, so
  [obj_file_read](#obj_file_read) returns the same faces with renumbered vertices; unused vertices are dropped and vertices shared by
  several objects are written once per object
- Faces are written grouped by object; the faces of each object must form a contiguous block in `obj_ind`
- With `split_loose_parts`, each object is split into connected components ("separate by loose parts");
  faces sharing a vertex belong to the same part, and parts of a split object are named `name.001`, `name.002`, ...
- Without `mtl_ind` and `csv_ind`, no `usemtl` tags and no `.mtl` file are written
- A face with `mtl_ind = 0` that follows a face with a material in the same object (or part) is preceded by
  `usemtl (null)`, which [obj_file_read](#obj_file_read) reads back as 0; the `.mtl` gets no `(null)` entry. Face order and objects
  are unchanged; a material named `(null)` that is used by a face is rejected with a `ValueError` (unused entries of
  `mtl_names` may carry the name)
- The `.mtl` file is named after the `.obj` and lists each used material; values default to a gray material when `bsdf` is omitted
- Duplicate entries in `mtl_names` are merged into one `.mtl` entry if their `bsdf` rows are identical (or if `bsdf`
  is omitted); duplicates with differing `bsdf` rows are written as `name.001`, `name.002`, ...
- If `csv_names` is given, the EM/acoustic material table is written to a companion `.csv` (named after the
  `.obj`); columns follow a fixed canonical order then any extra `csv_prop` fields (alphabetical);
  `csv_write_defaults` also emits canonical columns absent from `csv_prop`, filled with their defaults
  (`a`, `e`, `fRef` = 1, `side` = 3.29, else 0)
- The material model and its columns: [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md); the CSV format
  of the material table: [Data Formats](../../formats.md)

### Usage:
```python
vert_list_out, face_ind_out = quadriga_lib.RTtools.obj_file_write( fn, mesh, obj_ind, mtl_ind, \
    obj_names, mtl_names, *, vert_list, face_ind, bsdf, threshold, csv_ind, csv_names, csv_prop, \
    csv_write_defaults, split_loose_parts )
```

### Inputs:
- **`fn`** — Path to the output `.obj` file; must end in `.obj`; if empty, no file is written (outputs are still computed)
- **`mesh`** — Triangle coordinates `{X1,Y1,Z1,...,X3,Y3,Z3}` per row; `(n_mesh, 9)`; mutually exclusive with `vert_list` and `face_ind`; default: None
- **`obj_ind`** — 0-based object index per face; `(n_mesh,)`; each object must form a contiguous block; default: None
- **`mtl_ind`** — 1-based material index per face (0 = no material; the `mtl_ind`/`csv_ind` output of [obj_file_read](#obj_file_read)); `(n_mesh,)`; omit (None) for no materials or to take the materials from `csv_ind`; default: None
- **`obj_names`** — Object names; list of str; length > max(obj_ind); required if `obj_ind` is given; not empty or white space only, no line break; default: None
- **`mtl_names`** — Material names; list of str; length >= max(mtl_ind); required if max(mtl_ind) > 0; no line break; default: None
- **`vert_list`** — Vertex positions; `(n_vert, 3)`; only valid with `face_ind`; default: None
- **`face_ind`** — 0-based vertex indices per face; `(n_mesh, 3)`; required with `vert_list`; default: None
- **`bsdf`** — Principled BSDF values for the `.mtl` file; `(n_mtl, 17)`; see [obj_file_read](#obj_file_read) for the column layout; default: None
- **`threshold`** — Vertex co-location distance for merging within an object; default: 0.001 (1 mm)
- **`csv_ind`** — 1-based EM/acoustic-material index per face (0 = no material); `(n_mesh,)`; default: None; stored as the `usemtl` material names:
  - [obj_file_read](#obj_file_read) looks up the names in the written `.csv`
  - Without `mtl_ind`: the faces get their `csv_names` as `usemtl` names
  - With `mtl_ind`: the `usemtl` name of a face is its `mtl_names` entry; that name, or its part before the first
    dot, must be the `csv_names` entry of the face's `csv_ind` (`csv_ind` 0: no entry may match)
- **`csv_names`** — EM/acoustic material names (the full table), unique, not empty, without comma, line break or leading `#` or `"`; list of str; required to write the `.csv`; default: None
- **`csv_prop`** — Material properties as a `dict`; each key is one CSV column mapping to a 1D array of length `len(csv_names)`; default: None
- **`csv_write_defaults`** — If True, also write canonical columns absent from `csv_prop` using their defaults; default: False
- **`split_loose_parts`** — If True, split each object into connected components; default: False

### Outputs:
- **`vert_list_out`** — Vertices derived from `mesh`, or a copy of `vert_list`; `(n_vert, 3)`
- **`face_ind_out`** — 0-based face indices derived from `mesh`, or a copy of `face_ind`; int64; `(n_mesh, 3)`

### See also:
- [obj_file_read](#obj_file_read) (for reading OBJ files and the BSDF column layout)
- [mitsuba_xml_file_write](#mitsuba_xml_file_write) (for exporting to Mitsuba scene file format)

---
<a id="plane"></a>
## plane
Construct a triangulated plane mesh

Also in: [C++](../cpp/site-specific-simulation-tools.md#plane) · [MATLAB](../mex/site-specific-simulation-tools.md#plane)

- Generates a Blender-style plane: a 2 x 2 quad in the xy-plane centered at the origin (vertices at +/-1, z = 0)
- The quad is split into 2 triangles, yielding 2 triangles at n_div = 1
- Optional uniform subdivision produces 2 · n_div^2 triangles
- Triangle winding is consistent (normals point in +z direction), compatible with obj_file_write
- The plane has no thickness in z-direction; scaling therefore only affects x and y
- Scale, rotation, and translation are applied in that order (scale -> rotate -> translate)
- When the product of the x and y scales is negative (mirrored plane), the winding is swapped so that the normals
  still point in +z direction before the rotation; the z scale is ignored

### Usage:
```python
mesh = quadriga_lib.RTtools.plane( scale, rotation, location, *, n_div )
```

### Inputs:
- **`scale`** — Length 1 scales x and y uniformly; length 2 scales (x, y) independently; length 3 is
  accepted for compatibility with `cube`, but the third element is ignored; `None` or empty = 1
  (no scaling); default: `None`
- **`rotation`** — Euler angles about (x, y, z), applied as R = Rz·Ry·Rx (Blender XYZ); shape `(3,)`;
  `None` or empty = no rotation; default: `None`
- **`location`** — Translation (x, y, z); shape `(3,)`; `None` or empty = origin; default: `None`
- **`n_div`** — Number of subdivisions per edge; yields 2 · n_div^2 triangles; default: 1

### Output:
- **`mesh`** — Triangle mesh; each row holds (x1, y1, z1, x2, y2, z2, x3, y3, z3); `(2 · n_div^2, 9)`

---
<a id="point_cloud_aabb"></a>
## point_cloud_aabb
Compute the axis-aligned bounding boxes (AABB) of a 3D point cloud

Also in: [C++](../cpp/site-specific-simulation-tools.md#point_cloud_aabb) · [MATLAB](../mex/site-specific-simulation-tools.md#point_cloud_aabb)

- Each row of the output contains `{x_min, x_max, y_min, y_max, z_min, z_max}` for one sub-cloud
- If `sub_cloud_ind` is empty or omitted, the entire input is treated as a single cloud; last
  index spans to end of `points`
- Output row count is zero-padded to the nearest multiple of `vec_size`; padding rows are zeros

### Usage:
```python
aabb = quadriga_lib.RTtools.point_cloud_aabb( points, sub_cloud_ind, *, vec_size )
```

### Inputs:
- **`points`** — 3D point coordinates; `(n_points, 3)`
- **`sub_cloud_ind`** — 0-based row indices marking the start of each sub-cloud;
  use [point_cloud_segmentation](#point_cloud_segmentation) to generate; `(n_sub,)`; default: `None`
- **`vec_size`** — SIMD alignment padding factor (e.g. 4, 8, 16); default: 1

### Output:
- **`aabb`** — Bounding box matrix; `(n_out, 6)` where `n_out` is `n_sub` padded to a multiple of `vec_size`

### See also:
- [point_cloud_segmentation](#point_cloud_segmentation) (generate sub-cloud indices)
- [ray_point_intersect](#ray_point_intersect) (use AABBs for intersection)

---
<a id="point_cloud_segmentation"></a>
## point_cloud_segmentation
Reorganize a point cloud into spatial sub-clouds for efficient processing

Also in: [C++](../cpp/site-specific-simulation-tools.md#point_cloud_segmentation) · [MATLAB](../mex/site-specific-simulation-tools.md#point_cloud_segmentation)

- Recursively partitions a 3D point cloud into sub-clouds by splitting along bounding box axes at the midpoint
- Sub-clouds can be padded to a multiple of `vec_size` for SIMD alignment; padding points are placed at the sub-cloud AABB center
- Produces a reorganized point array and index maps to track reordering

### Usage:
```python
# Output as tuple
data = quadriga_lib.RTtools.point_cloud_segmentation( points, *, target_size, vec_size )

# Unpacked outputs
points_out, sub_cloud_ind, forward_ind, reverse_ind = \
    quadriga_lib.RTtools.point_cloud_segmentation( points, *, target_size, vec_size )
```

### Inputs:
- **`points`** — Original 3D point cloud; `(n_points, 3)`
- **`target_size`** — Target number of points per sub-cloud before padding; a sub-cloud that cannot be split with
  at least 10 % of its points on each side stays larger; default: 1024
- **`vec_size`** — SIMD/CUDA alignment; sub-cloud size is padded to a multiple of
  this value; no padding when `1`; `ray_point_intersect` accepts any value, padding (e.g. 8 for AVX2) only
  improves its speed; default: 1

### Outputs:
- **`points_out`** — Reorganized point cloud with points grouped by sub-cloud; `(n_points_out, 3)`
- **`sub_cloud_ind`** — 0-based starting index of each sub-cloud within `points_out`; int64; `(n_sub,)`
- **`forward_ind`** — 1-based row in `points` of each row of `points_out`; padding entries are `0`; int64; `(n_points_out,)`
- **`reverse_ind`** — 0-based row in `points_out` of each row of `points`; int64; `(n_points,)`

---
<a id="point_inside_mesh"></a>
## point_inside_mesh
Test whether 3D points are inside a triangle mesh using raycasting

Also in: [C++](../cpp/site-specific-simulation-tools.md#point_inside_mesh) · [MATLAB](../mex/site-specific-simulation-tools.md#point_inside_mesh)

- Always casts 4 rays per point in near-tetrahedral directions (rotated regular tetrahedron,
  scaled to 1000 m) for inside/outside detection
- When `distance > 0`, adds icosphere-sampled rays at subdivision level ⌈distance⌉ + 1
  (e.g. subdiv 2 for distance ≤ 1 m, subdiv 3 for ≤ 2 m), substantially increasing ray count
- A point is inside if any ray hits a face with a negative incidence angle, or if the ray
  thickness at FBS is below 1 mm (surface proximity)
- Mesh must be watertight with all normals pointing outward
- If `obj_ind` is provided (0-based), returns the enclosing object as a 1-based index (so 0 stays reserved for "outside")

### Usage:
```python
result = quadriga_lib.RTtools.point_inside_mesh( points, mesh, obj_ind, *, distance )
```

### Inputs:
- **`points`** — 3D coordinates of test points; `(n_points, 3)`
- **`mesh`** — Triangle faces in row-major vertex format `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `(n_mesh, 9)`
- **`obj_ind`** — 0-based object index per mesh element; enables per-object output; `(n_mesh,)`; default: `None`
- **`distance`** — Surface proximity threshold; points within this distance
  of the mesh surface are classified as inside; increases ray count to 4 + N_icosphere(⌈distance⌉ + 1);
  range: 0–20 m; default: 0

### Output:
- **`result`** — Indicator: `0` = outside, `1` = inside any object (no `obj_ind`), or 1-based object
  index (with `obj_ind`); int64; `(n_points,)`

### See also:
- [obj_file_read](#obj_file_read) (for reading `mesh` and `obj_ind` from an .obj file)

---
<a id="ray_point_intersect"></a>
## ray_point_intersect
Calculate intersections of ray beams with points in 3D space

Also in: [C++](../cpp/site-specific-simulation-tools.md#ray_point_intersect) · [MATLAB](../mex/site-specific-simulation-tools.md#ray_point_intersect)

- Models rays as volumetric beams defined by a triangular wavefront that diverges from the origin,
  enabling energy spread simulation
- Reports, for each point, the list of ray indices whose beam intersects that point
- Results use a compressed sparse row layout: `hit_ind` holds the ray indices grouped by point and
  `hit_offset` marks where each point's block starts
- The rays hitting point `i` are `hit_ind[hit_offset[i]:hit_offset[i+1]]`, a zero-copy numpy view
- `numpy.split(hit_ind, hit_offset[1:-1])` produces a per-point list of arrays if that form is needed
- All internal computations use single precision; with `double` input, coordinates are taken relative to the
  median of the points before rounding, so the precision depends on the size of the scene, not on its distance from
  the coordinate origin (e.g. UTM coordinates)

### Usage:
```python
hit_count, hit_ind, hit_offset = quadriga_lib.RTtools.ray_point_intersect( points, orig, trivec, \
    tridir, sub_cloud_ind, *, use_kernel, gpu_id )
```

### Inputs:
- **`points`** — 3D point cloud coordinates; `(n_points, 3)`
- **`orig`** — Ray origin positions in global Cartesian coordinates; `(n_ray, 3)`
- **`trivec`** — Vectors from ray origin center to triangular wavefront vertices, order
  `{v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z}`; `(n_ray, 9)`
- **`tridir`** — Direction vectors of the three vertex-rays in Cartesian coordinates; not normalized;
  order `{d1x, d1y, d1z, d2x, d2y, d2z, d3x, d3y, d3z}`; `(n_ray, 9)`
- **`sub_cloud_ind`** — 0-based segment boundary indices for the point cloud
  (see `quadriga_lib.point_cloud_segmentation`); sub-clouds need not be aligned to the SIMD vector size (padding with
  `vec_size` is optional and only improves speed); `(n_sub,)`; default: `None`
- **`use_kernel`** — Compute kernel selector; throws if unavailable and for other values; default: 0
  - 0 = auto: CUDA for large problems (`n_points >= 1e4` and `n_points * n_ray >= 1e8`) when CUDA is available and
    can take the sub-clouds, else AVX2, else GENERIC
  - 1 = GENERIC, 2 = AVX2, 3 = CUDA (at most 65535 sub-clouds)
- **`gpu_id`** — CUDA device ID; ignored when not using CUDA; default: 0

### Outputs:
- **`hit_count`** — Number of beams intersecting each point; equals `numpy.diff(hit_offset)`; uint32;
  `(n_points,)`
- **`hit_ind`** — Flat list of 0-based ray indices, grouped by point; int64; `(n_hit,)`
- **`hit_offset`** — Start of each point's block within `hit_ind`; the last element equals `n_hit`;
  uint32; `(n_points + 1,)`

### See also:
- [icosphere](#icosphere) (for generating beams)
- [point_cloud_segmentation](#point_cloud_segmentation) (for generating point cloud segments)
- [ray_triangle_intersect](#ray_triangle_intersect) (for calculating intersection of rays and triangles)

---
<a id="ray_triangle_intersect"></a>
## ray_triangle_intersect
Compute ray-triangle intersections in 3D using the Möller–Trumbore algorithm

Also in: [C++](../cpp/site-specific-simulation-tools.md#ray_triangle_intersect) · [MATLAB](../mex/site-specific-simulation-tools.md#ray_triangle_intersect)

- Counts the total number of intersections between `orig` and `dest`
- Computes the coordinates and object IDs of the first two intersections per ray (FBS/SBS)
- The AVX2 and CUDA kernels compute in single precision, GENERIC in the precision of the input; with `double` input,
  the AVX2 kernel forms the vectors between ray origin, vertices and bounding boxes in `double` before rounding them, so
  its precision depends on the size of the scene, not on its distance from the coordinate origin (e.g. UTM coordinates);
  the CUDA kernel rounds the coordinates themselves, so its errors grow with the distance from the origin
- Triangle edges and vertices count as hits; hits at the same distance (e.g. on a shared edge) are reported in the
  order of the mesh index, the lower index first (all kernels)

### Usage:
```python
# Output as tuple
data = quadriga_lib.RTtools.ray_triangle_intersect( orig, dest, mesh, sub_mesh_ind, aabb, *, \
    use_kernel, gpu_id )

# Unpacked outputs
fbs, sbs, n_interact, fbs_ind, sbs_ind = quadriga_lib.RTtools.ray_triangle_intersect( orig, dest, mesh, \
    sub_mesh_ind, aabb, *, use_kernel, gpu_id )
```

### Inputs:
- **`orig`** — Ray origins in GCS; `(n_ray, 3)`
- **`dest`** — Ray destinations in GCS; `(n_ray, 3)`
- **`mesh`** — Triangular mesh; each row: `{x1 y1 z1 x2 y2 z2 x3 y3 z3}`; further columns are ignored; `(n_mesh, 9)`
- **`sub_mesh_ind`** — Start indices of sub-meshes in `mesh`; enables AABB-accelerated traversal; 0-based; `(n_sub,)`; default: `None`
- **`aabb`** — Pre-computed axis-aligned bounding boxes per sub-mesh; each row:
  `{x_min x_max y_min y_max z_min z_max}`; if empty or omitted, AABBs are computed from `mesh`; `(n_sub, 6)`; default: `None`
- **`use_kernel`** — Compute kernel selector; throws if unavailable and for other values; default: 0
  - 0 = auto: CUDA for large problems (`n_mesh >= 1e4` and `n_ray * n_mesh >= 2e9`) when CUDA is available and
    can take the sub-meshes, else AVX2, else GENERIC
  - 1 = GENERIC, 2 = AVX2, 3 = CUDA (at most 65535 sub-meshes)
- **`gpu_id`** — CUDA device ID; ignored when not using CUDA; default: 0

### Outputs:
- **`fbs`** — First-bounce intersection points in GCS; `(n_ray, 3)`
- **`sbs`** — Second-bounce intersection points in GCS; `(n_ray, 3)`
- **`n_interact`** — Total number of intersections per ray between `orig` and `dest`; uint32; `(n_ray,)`
- **`fbs_ind`** — 1-based index of first intersected mesh element; 0 = none; uint32; `(n_ray,)`
- **`sbs_ind`** — 1-based index of second intersected mesh element; 0 = none; uint32; `(n_ray,)`

### See also:
- [obj_file_read](#obj_file_read) (load mesh from OBJ file)
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (compute sub-mesh indices)
- [triangle_mesh_aabb](#triangle_mesh_aabb) (compute AABBs)
- [ray_point_intersect](#ray_point_intersect) (beam interactions with sampling points)
- [icosphere](#icosphere) (generate ray beams)

---
<a id="subdivide_triangles"></a>
## subdivide_triangles
Subdivide triangles into smaller triangles

Also in: [C++](../cpp/site-specific-simulation-tools.md#subdivide_triangles) · [MATLAB](../mex/site-specific-simulation-tools.md#subdivide_triangles)

- Uniformly subdivides each input triangle into `n_div x n_div` smaller triangles
- Output count: `n_triangles_out = n_triangles_in x n_div x n_div`
- Material indices are duplicated from the parent triangle to all sub-triangles

### Usage:
```python
triangles_out, mtl_ind_out = quadriga_lib.RTtools.subdivide_triangles( n_div, triangles_in, mtl_ind )
```

### Inputs:
- **`n_div`** — Number of subdivisions per edge, > 0
- **`triangles_in`** — Mesh vertices as `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `(n_triangles_in, 9)`
- **`mtl_ind`** — Material indices per triangle (the `csv_ind` output of [obj_file_read](#obj_file_read)), passed through unchanged;
  `(n_triangles_in,)`; default: `None`

### Outputs:
- **`triangles_out`** — Subdivided mesh vertices, same column layout as `triangles_in`; `(n_triangles_out, 9)`
- **`mtl_ind_out`** — Material indices for subdivided triangles; int64; `(n_triangles_out,)`; empty when `mtl_ind` is
  `None`

---
<a id="triangle_mesh_aabb"></a>
## triangle_mesh_aabb
Calculate the axis-aligned bounding box (AABB) of a triangle mesh and its sub-meshes

Also in: [C++](../cpp/site-specific-simulation-tools.md#triangle_mesh_aabb) · [MATLAB](../mex/site-specific-simulation-tools.md#triangle_mesh_aabb)

- Computes the AABB for each sub-mesh; used to accelerate ray tracing by cheaply excluding non-intersecting geometry
- Each triangle row: `{x1, y1, z1, x2, y2, z2, x3, y3, z3}`
- Output columns: `{x_min, x_max, y_min, y_max, z_min, z_max}`
- If `vec_size > 1`, output rows are padded to the next multiple of `vec_size`

### Usage:
```python
aabb = quadriga_lib.RTtools.triangle_mesh_aabb( mesh, sub_mesh_ind, *, vec_size )
```

### Inputs:
- **`mesh`** — Triangle mesh vertices in global Cartesian coordinates; further columns are ignored; `(n_triangles, 9)`
- **`sub_mesh_ind`** — 0-based start indices of sub-meshes; if omitted, the AABB
  of the entire mesh is returned; `(n_sub,)`; default: `None`
- **`vec_size`** — Alignment size for SIMD/CUDA padding (e.g., `8` for AVX2, `32` for CUDA); default: 1

### Output:
- **`aabb`** — Axis-aligned bounding boxes, one row per sub-mesh; `(n_sub_aligned, 6)`

### See also:
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (for calculating sub-meshes)

---
<a id="triangle_mesh_segmentation"></a>
## triangle_mesh_segmentation
Reorganize a 3D triangular mesh into spatially clustered sub-meshes for faster processing

Also in: [C++](../cpp/site-specific-simulation-tools.md#triangle_mesh_segmentation) · [MATLAB](../mex/site-specific-simulation-tools.md#triangle_mesh_segmentation)

- Recursively partitions mesh by axis-aligned bounding box until each sub-mesh contains no more
  than `target_size` triangles; a sub-mesh that cannot be split with at least 10 % of its triangles
  on each side stays larger
- Output mesh retains all original triangles but in reordered sequence; sub-meshes are padded with
  zero-sized dummy triangles to align row counts to `vec_size`
- Dummy triangles are placed at the AABB center of their sub-mesh; real entries in `mesh_ind` are
  1-based, with 0 reserved to mark padding entries
- If `mtl_ind` is provided, material indices are reordered and padded in the same way; padding
  entries get index 0

### Usage:
```python
# Output as tuple
data = quadriga_lib.RTtools.triangle_mesh_segmentation( mesh, *, target_size, vec_size, mtl_ind )

# Unpacked outputs
mesh_out, sub_mesh_ind, mesh_ind, mtl_ind_out = \
    quadriga_lib.RTtools.triangle_mesh_segmentation( mesh, *, target_size, vec_size, mtl_ind )
```

### Inputs:
- **`mesh`** — Triangle vertices, each row `[x1,y1,z1,x2,y2,z2,x3,y3,z3]`; `(n_mesh, 9)`
- **`target_size`** — Target triangle count per sub-mesh; for best performance set near sqrt(n_mesh); default: 1024
- **`vec_size`** — SIMD/GPU alignment size (e.g. 8 for AVX2, 32 for CUDA); each sub-mesh row count
  is rounded up to a multiple of this value; default: 1
- **`mtl_ind`** — 1-based material index per face (0 = no material; the `mtl_ind`/`csv_ind` output of
  [obj_file_read](#obj_file_read)); `(n_mesh,)` or `None`; default: `None`

### Outputs:
- **`mesh_out`** — Reordered and padded triangle vertices; `(n_mesh_out, 9)`
- **`sub_mesh_ind`** — 0-based start indices of sub-meshes in `mesh_out`; int64; `(n_sub,)`
- **`mesh_ind`** — 1-based row in the input mesh of each output triangle (0 = padding); int64; `(n_mesh_out,)`
- **`mtl_ind_out`** — Reordered and padded material indices; int64; `(n_mesh_out,)`; empty if `mtl_ind` is not provided

---
<a id="write_png"></a>
## write_png
Write a data matrix to a color-coded PNG file

Also in: [C++](../cpp/site-specific-simulation-tools.md#write_png) · [MATLAB](../mex/site-specific-simulation-tools.md#write_png)

- Values are clipped to `[min_val, max_val]` before colormap mapping; auto-detected from data if `NaN`
- The auto-detected range ignores `NaN` and `+-inf`; `inf` and `-inf` values get the last and first colour
- `NaN` values get the first colour of the map
- A degenerate range (`max <= min` after auto-detection, e.g. constant or single-value data, all-`NaN` data, or log
  input without a positive value) maps every value to the first colour
- Raises `ValueError` for `data` that is not 2D or is empty, an infinite `min_val` or `max_val`, and for `min_val > max_val` (both given)
- Uses [LodePNG](https://github.com/lvandeve/lodepng) for PNG encoding

### Usage:
```python
quadriga_lib.tools.write_png( fn, data, *, colormap, min_val, max_val, log_transform )
```

### Inputs:
- **`fn`** — Output `.png` file path; str or path-like
- **`data`** — Data matrix, a 2D array; `(n_rows, n_cols)`
- **`colormap`** — Colormap name: 'jet', 'parula', 'winter', 'hot', 'turbo', 'copper', 'spring', 'cool', 'gray',
  'autumn' or 'summer'; default: `'jet'`
- **`min_val`** — Lower clipping bound; NaN: data minimum; default: `NaN`
- **`max_val`** — Upper clipping bound; NaN: data maximum; default: `NaN`
- **`log_transform`** — Apply `10*log10(data)` before mapping; non-positive values map to the first colour; default:
  `False`
