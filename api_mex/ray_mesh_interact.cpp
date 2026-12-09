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
# RAY_MESH_INTERACT
Calculate reflection, transmission, or refraction of EM/acoustic waves at mesh surfaces

- Computes interaction of plane waves with planar interfaces between homogeneous isotropic media
- Supports beam-based modeling via triangular ray tubes (`trivec`, `tridir`)
- Face side determined by vertex order; CCW winding = front, CW = back (right-hand rule);
  front-side hit with FBS≠SBS → air-to-media; back-side hit with FBS≠SBS → media-to-air;
  FBS=SBS with opposing normals → media-to-media
- With the flag `'compact'`, rays with `fbs_ind = 0` (no interaction) are dropped, so `n_rayN ≤ n_ray`; without it
  (default) all rays are kept and no-hit rays pass through unchanged
- Output direction encoding (spherical/Cartesian) matches input `tridir` format
- Overlapping mesh geometry must be avoided (materials are transparent to radio waves)
- Thin sheets: a material with `thk > 0` makes its faces sheets, a face standing for a layer of that thickness. A
  crossing is one event with the internal multiple-reflection series summed in closed form. Two co-located sheets of
  different materials are a stack, traversed in the order their normals give (the layer hit on its front side first);
  two coincident sheets of one material are one sheet (a double-sided export). At most two co-located faces form a
  stack; a third layer is a separate event. A closed body of a sheet material is a hollow box. `thk = 0`, or no `thk`
  column, gives the traced solid.
- Types 3–5 (scalar) use a single TE-only coefficient, suitable for acoustic simulation with
  impedance-mapped material parameters (ε derived from Z); total internal reflection is handled as
  in the EM path
- The material model and its columns: <a target="_blank" rel="noopener noreferrer" href="quadriga_lib_material_model.md">The quadriga-lib Material Model and Ray-Surface Physics</a>; the CSV format
  of the material table: <a href="http://quadriga-lib.org/formats.html">Data Formats</a>

## Usage:
```
[ origN, destN, fbsN, sbsN, gainN, polmatN, trivecN, tridirN, fbs_angleN, thicknessN, ...
    edge_lengthN, normal_vecN, out_typeN, path_dirN, ray_indN ] = ...
    quadriga_lib.ray_mesh_interact( interaction_type, center_freq, orig, dest, mesh, ...
    mtl_ind, mtl_prop, fbs_ind, sbs_ind, trivec, tridir, flags );
```

## Inputs:
- **`interaction_type`** — 0 = EM reflection, 1 = EM transmission, 2 = EM refraction,
  3 = scalar reflection, 4 = scalar transmission, 5 = scalar refraction
- **`center_freq`** — Center frequency in Hz; for types 3–5 the acoustic frequency
- **`orig`**, **`dest`** — Ray origin and destination in GCS; `[n_ray, 3]`
- **`mesh`** — Triangle mesh faces; see [[obj_file_read]]; `[n_mesh, 9]`
- **`mtl_ind`** — 1-based material index per face (0 = no material; the `csv_ind` output of
  [[obj_file_read]]); `[n_mesh]`
- **`mtl_prop`** — Material properties as a struct; each field is one column (the `csv_prop` output
  of [[obj_file_read]]); each field holds a vector of length `n_mtl`
- **`fbs_ind`**, **`sbs_ind`** — 1-based mesh face indices per ray (0 = no hit); uint32; `[n_ray]`
- **`trivec`** — Beam wavefront triangle vertices relative to origin; order
  `[v1x v1y v1z v2x v2y v2z v3x v3y v3z]`; `[n_ray, 9]`; default: `[]`
- **`tridir`** — Vertex-ray directions; `[n_ray, 6]` for spherical
  `[v1az v1el v2az v2el v3az v3el]` or `[n_ray, 9]` for Cartesian; default: `[]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'compact'`: no-hit rays are dropped and `n_rayN <= n_ray`; without it, all rays are kept (`n_rayN = n_ray`) and
    no-hit rays are written as a transparent pass-through (gain 1, identity `polmat`, `out_type = 0`)

## Outputs:
- **`origN`** — New origins, nudged off the face along the travel direction by 8 float ULP of the hit point's
  coordinate magnitude (past the SBS of a co-located pair, except for reflection); `[n_rayN, 3]`
- **`destN`** — New destinations along the outgoing direction; `[n_rayN, 3]`
- **`fbsN`**, **`sbsN`** — First/second interaction points in GCS; `[n_rayN, 3]`
- **`gainN`** — Linear power gain of the interaction, derived from `polmatN`; `[n_rayN, 1]`
- **`polmatN`** — For types 0–2: polarization transfer matrix, interleaved complex, column-major
  `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]`, labels `<out><in>` (= `<rx><tx>`); includes interaction gain, TE/TM coefficients,
  incidence plane orientation; excludes the loss inside a traced solid and FSPL; `[8, n_rayN]`. For types
  3–5 (scalar): `[Re Im]` where Re+jIm is the scalar pressure coefficient; `[2, n_rayN]`. A transmitted coefficient
  includes the entered material's interface gain; a sheet's composite includes the loss and the mass term of its layer.
- **`trivecN`**, **`tridirN`** — Updated beam geometry/direction (format matches input); empty if
  `trivec`/`tridir` not provided
- **`fbs_angleN`** — Incidence angle at FBS in rad, the angle to the face (≥ 0 for a front-side hit); `[n_rayN, 1]`
- **`thicknessN`** — Geometric FBS-to-SBS distance; `[n_rayN, 1]`. Unrelated to the material `thk` column:
  this is what the mesh measured, `thk` is what the material table authored.
- **`edge_lengthN`** — Max edge length of ray tube triangle at new origin (Inf if partial hit);
  requires the `trivec` and `tridir` inputs, returns all zeros without them; `[n_rayN, 1]`
- **`normal_vecN`** — FBS and SBS normal vectors `[Nx_F Ny_F Nz_F Nx_S Ny_S Nz_S]`; `[n_rayN, 6]`
- **`out_typeN`** — Interaction type code, bit-encoded; uint32; `[n_rayN, 1]`<br><br>
   |  Bit | Meaning                                                                 |
   | :--: | ----------------------------------------------------------------------- |
   |   0  | OK flag (0 = no valid interaction / undefined)                          |
   |   1  | Front-side flag — meaning depends on bits 2 and 6, see below            |
   |   2  | Co-located FBS/SBS flag (1 = single point, required for media-to-media) |
   |   3  | Same-direction flag (FBS and SBS normals point the same way)            |
   |   4  | Corner-hit flag (FBS/SBS faces not parallel)                            |
   |   5  | Total-reflection flag (also set when a transmission factor forced it)   |
   |   6  | Thin-sheet flag (at least one of FBS/SBS is a `thk > 0` material)       |

   Bit 1 by context:<br><br>
   | Context                                     | Bit 1 = 1 means                               |
   | ------------------------------------------- | --------------------------------------------- |
   | Solid (bit 6 = 0)                           | Front-side hit on FBS (o→i, or M2 hit first)  |
   | Isolated sheet (bit 6 = 1, bit 2 = 0)       | Front-side hit on FBS; informational only     |
   | Sheet glued to a solid (exactly one sheet)  | Front-side hit on the **solid** face          |
   | Two co-located sheets                       | FBS traversed first (0 = SBS traversed first) |

   Reachable composite values (add 32 for the total-reflection variant):<br><br>
   | Code  |  TIR  | Description                                                                        |
   | :---: | :---: | ---------------------------------------------------------------------------------- |
   |   0   |   —   | No hit                                                                             |
   |   1   |  33   | Single hit, inside→outside (exit)                                                  |
   |   3   |  35   | Single hit, outside→inside (entry)                                                 |
   |   5   |  37   | Media-to-media, M1 (current, back) hit first                                       |
   |   7   |  39   | Media-to-media, M2 (next, front) hit first                                         |
   |  13   |  45   | Overlapping faces, inside-inside→outside                                           |
   |  15   |  47   | Overlapping faces, outside→inside-inside                                           |
   |  21   |  53   | Corner hit, inside→outside→inside                                                  |
   |  23   |  55   | Corner hit, outside→inside→outside                                                 |
   |  29   |  61   | Corner hit, inside-inside→outside                                                  |
   |  31   |  63   | Corner hit, outside→inside-inside                                                  |
   |  65   |   —   | Isolated sheet, back-side hit; or a sheet at a corner with SBS dropped             |
   |  67   |   —   | Isolated sheet, front-side hit; or a sheet at a corner with SBS dropped            |
   |  69   |  101  | Glued exit (solid→sheet→air); or a stack with SBS first; or a collapsed duplicate  |
   |  71   |  103  | Glued entry (air→sheet→solid); or a stack with FBS first; or a collapsed duplicate |
   |  79   |   —   | Two-sheet stack with an ill-posed order (geometric FBS→SBS fallback was used)      |

   Codes 69 and 71 each stand for three cases, told apart by the materials of the two faces. Total reflection occurs
   with bit 6 only for a glued pair. Bit 7 is unused.
- **`path_dirN`** — Refraction-correct continuation direction: mirror for types 0/3, Snell direction
  for types 1/2/4/5; for undeviated transmission (types 1/4) this is the refracted direction, which
  differs from the geometric continuation used for `origN`/`destN`; `[n_rayN, 3]`
- **`ray_indN`** — 1-based input ray index for each output ray (inverse of the compaction map,
  order-preserving); equals `1:n_ray` without `'compact'`; uint32; `[n_rayN, 1]`

## See also:
- [[obj_file_read]] (for loading `mesh` and `mtl_prop` from OBJ file)
- [[icosphere]] (for generating beams)
- [[ray_triangle_intersect]] (for computing FBS and SBS positions)
- [[ray_point_intersect]] (for calculating beam interactions with sampling points)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 9 || nrhs > 12)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 15)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const auto interaction_type = qd_mex_get_scalar<int>(prhs[0], "interaction_type", 0);
    const auto center_freq = qd_mex_get_scalar<double>(prhs[1], "center_freq", 0.0);
    const auto orig = qd_mex_get_Mat<double>(prhs[2], false, "orig");
    const auto dest = qd_mex_get_Mat<double>(prhs[3], false, "dest");
    const auto mesh = qd_mex_get_Mat<double>(prhs[4], false, "mesh");
    // 'mtl_ind', 'fbs_ind' and 'sbs_ind' are 1-based with 0 = none in C++ too; no shift intended
    const arma::uvec mtl_ind = qd_mex_get_Col<arma::uword>(prhs[5], false, "mtl_ind");
    const auto mtl_prop = qd_mex_struct2map<double>(prhs[6], "mtl_prop");
    const auto fbs_ind = qd_mex_get_Col<unsigned>(prhs[7], false, "fbs_ind");
    const auto sbs_ind = qd_mex_get_Col<unsigned>(prhs[8], false, "sbs_ind");
    const auto trivec = (nrhs < 10) ? arma::mat() : qd_mex_get_Mat<double>(prhs[9], false, "trivec");
    const auto tridir = (nrhs < 11) ? arma::mat() : qd_mex_get_Mat<double>(prhs[10], false, "tridir");
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 12) ? nullptr : prhs[11], {}, "flags");
    const bool compact = flags.has("compact");

    // Number of output rays: all rays without "compact", else only rays that hit (fbs_ind != 0)
    arma::uword n_rayN = orig.n_rows;
    if (compact)
    {
        n_rayN = 0;
        const unsigned *p_fbs = fbs_ind.memptr();
        for (arma::uword i_ray = 0; i_ray < fbs_ind.n_elem; ++i_ray)
            n_rayN += p_fbs[i_ray] ? 1 : 0;
    }

    const arma::mat *p_trivec = trivec.empty() ? nullptr : &trivec;
    const arma::mat *p_tridir = tridir.empty() ? nullptr : &tridir;
    const arma::uvec *p_mtl_ind = mtl_ind.is_empty() ? nullptr : &mtl_ind;
    const auto *p_mtl_prop = mtl_prop.empty() ? nullptr : &mtl_prop;

    // Output containers with known size (aliased to MATLAB memory via qd_mex_init_output)
    arma::mat origN, destN, fbsN, sbsN, polmatN, trivecN, tridirN, normal_vecN, path_dirN;
    arma::vec gainN, fbs_angleN, thicknessN, edge_lengthN;
    std::vector<uint8_t> out_typeN;
    arma::u32_vec ray_indN;

    // polmat: 8 rows for EM (types 0-2), 2 rows for scalar (types 3-5); one column per output ray
    const arma::uword n_xpr = (interaction_type <= 2) ? 8 : 2;

    plhs[0] = qd_mex_init_output(&origN, n_rayN, 3);
    if (nlhs > 1)
        plhs[1] = qd_mex_init_output(&destN, n_rayN, 3);
    if (nlhs > 2)
        plhs[2] = qd_mex_init_output(&fbsN, n_rayN, 3);
    if (nlhs > 3)
        plhs[3] = qd_mex_init_output(&sbsN, n_rayN, 3);
    if (nlhs > 4)
        plhs[4] = qd_mex_init_output(&gainN, n_rayN);
    if (nlhs > 5)
        plhs[5] = qd_mex_init_output(&polmatN, n_xpr, n_rayN);
    if (nlhs > 6)
        plhs[6] = p_trivec ? qd_mex_init_output(&trivecN, n_rayN, 9) : mxCreateDoubleMatrix(0, 0, mxREAL);
    if (nlhs > 7)
        plhs[7] = p_tridir ? qd_mex_init_output(&tridirN, n_rayN, tridir.n_cols) : mxCreateDoubleMatrix(0, 0, mxREAL);
    if (nlhs > 8)
        plhs[8] = qd_mex_init_output(&fbs_angleN, n_rayN);
    if (nlhs > 9)
        plhs[9] = qd_mex_init_output(&thicknessN, n_rayN);
    if (nlhs > 10)
        plhs[10] = qd_mex_init_output(&edge_lengthN, n_rayN);
    if (nlhs > 11)
        plhs[11] = qd_mex_init_output(&normal_vecN, n_rayN, 6);
    if (nlhs > 13)
        plhs[13] = qd_mex_init_output(&path_dirN, n_rayN, 3);

    arma::mat *p_origN = &origN;
    arma::mat *p_destN = (nlhs > 1) ? &destN : nullptr;
    arma::mat *p_fbsN = (nlhs > 2) ? &fbsN : nullptr;
    arma::mat *p_sbsN = (nlhs > 3) ? &sbsN : nullptr;
    arma::vec *p_gainN = (nlhs > 4) ? &gainN : nullptr;
    arma::mat *p_polmatN = (nlhs > 5) ? &polmatN : nullptr;
    arma::mat *p_trivecN = (nlhs > 6) ? &trivecN : nullptr;
    arma::mat *p_tridirN = (nlhs > 7) ? &tridirN : nullptr;
    arma::vec *p_fbs_angleN = (nlhs > 8) ? &fbs_angleN : nullptr;
    arma::vec *p_thicknessN = (nlhs > 9) ? &thicknessN : nullptr;
    arma::vec *p_edge_lengthN = (nlhs > 10) ? &edge_lengthN : nullptr;
    arma::mat *p_normal_vecN = (nlhs > 11) ? &normal_vecN : nullptr;
    std::vector<uint8_t> *p_out_typeN = (nlhs > 12) ? &out_typeN : nullptr;
    arma::mat *p_path_dirN = (nlhs > 13) ? &path_dirN : nullptr;
    arma::u32_vec *p_ray_indN = (nlhs > 14) ? &ray_indN : nullptr;

    CALL_QD(quadriga_lib::ray_mesh_interact<double>(
        interaction_type, center_freq,
        &orig, &dest, &mesh, p_mtl_ind, p_mtl_prop, &fbs_ind, &sbs_ind,
        p_trivec, p_tridir,
        p_origN, p_destN, p_fbsN, p_sbsN, p_gainN, p_polmatN,
        p_trivecN, p_tridirN,
        p_fbs_angleN, p_thicknessN, p_edge_lengthN, p_normal_vecN, p_out_typeN,
        p_path_dirN, flags, p_ray_indN));

    if (nlhs > 12) // out_typeN: bit-encoded uint8 -> uint32
    {
        arma::u32_vec out_type_u32;
        plhs[12] = qd_mex_init_output(&out_type_u32, out_typeN.size());
        for (arma::uword i = 0; i < (arma::uword)out_typeN.size(); ++i)
            out_type_u32[i] = (unsigned)out_typeN[i];
    }

    if (nlhs > 14) // ray_indN: 0-based (C++) -> 1-based (MATLAB)
    {
        ray_indN += 1;
        plhs[14] = qd_mex_copy2matlab(&ray_indN);
    }
}
