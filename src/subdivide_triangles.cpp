// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_tools.hpp"
#include "qd_helpers_shared.hpp"
#include <limits>

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# subdivide_triangles
Split each triangle of a mesh into smaller triangles

- Each triangle is split into `n_div²` triangles of equal size, which keep its material index.

## Declaration:
```
arma::Mat<dtype> quadriga_lib::subdivide_triangles(
    const arma::Mat<dtype> &mesh,
    arma::uword n_div,
    const arma::uvec &mtl_ind = {},
    arma::uvec *mtl_ind_out = nullptr);
```

## Inputs:
- **`mesh`** — Triangle mesh; `[n_mesh, 9]`
- **`n_div`** — Subdivisions per edge
- **`mtl_ind`** *(optional)* — Material index of each face (e.g. the `csv_ind` output of [[obj_read]]); `[n_mesh]`

## Outputs:
- **`mtl_ind_out`** *(optional)* — Material index of each new face; empty when `mtl_ind` is empty; `[n_mesh·n_div²]`

## Returns:
- Subdivided mesh; `[n_mesh·n_div², 9]`

## See also:
- [[cube]], [[plane]] (build meshes with subdivision)
MD!*/

// Subdivide triangles into smaller triangles
template <typename dtype>
arma::Mat<dtype> quadriga_lib::subdivide_triangles(const arma::Mat<dtype> &mesh,
                                                   arma::uword n_div,
                                                   const arma::uvec &mtl_ind,
                                                   arma::uvec *mtl_ind_out)
{
    if (n_div == 0)
        throw std::invalid_argument("Input 'n_div' cannot be 0.");

    if (mesh.n_elem == 0)
        throw std::invalid_argument("Input 'mesh' cannot be empty.");

    if (mesh.n_cols != 9)
        throw std::invalid_argument("Input 'mesh' must have 9 columns containing x,y,z coordinates of 3 vertices.");

    qd_check_alias(mtl_ind_out, "mtl_ind_out", &mtl_ind);

    arma::uword n_triangles_in = (arma::uword)mesh.n_rows;

    // The number of output values, n_triangles_in * n_div^2 * 9, must fit into 64 bits
    const arma::uword uword_max = std::numeric_limits<arma::uword>::max();
    if (n_div > uword_max / n_div || n_triangles_in > uword_max / 9 / (n_div * n_div))
        throw std::invalid_argument("Input 'n_div' is too large.");

    arma::uword n_triangles_out = n_triangles_in * n_div * n_div;

    bool process_mtl_ind = (mtl_ind.n_elem != 0) && (mtl_ind_out != nullptr);

    if (process_mtl_ind && mtl_ind.n_elem != n_triangles_in)
        throw std::invalid_argument("Number of triangles in 'mesh' and length of 'mtl_ind' do not match.");
    if (mtl_ind_out != nullptr && mtl_ind.n_elem == 0)
        mtl_ind_out->reset();

    arma::Mat<dtype> triangles_out(n_triangles_out, 9, arma::fill::none);

    if (process_mtl_ind)
        mtl_ind_out->set_size(n_triangles_out);

    // Process each triangle
    arma::uword cnt = 0;
    dtype stp = dtype(1.0) / dtype(n_div);
    const dtype *p_triangles_in = mesh.memptr();
    dtype *p_triangles_out = triangles_out.memptr();
    const arma::uword *p_mtl_ind = process_mtl_ind ? mtl_ind.memptr() : nullptr;
    arma::uword *p_mtl_ind_out = process_mtl_ind ? mtl_ind_out->memptr() : nullptr;

    auto copy_mtl = [&](arma::uword src, arma::uword dst)
    {
        p_mtl_ind_out[dst] = p_mtl_ind[src];
    };

    for (arma::uword n = 0; n < n_triangles_in; ++n)
    {
        // Read current triangle vertices
        dtype v1x = p_triangles_in[n];
        dtype v1y = p_triangles_in[n + n_triangles_in];
        dtype v1z = p_triangles_in[n + 2 * n_triangles_in];
        dtype e12x = p_triangles_in[n + 3 * n_triangles_in] - v1x;
        dtype e12y = p_triangles_in[n + 4 * n_triangles_in] - v1y;
        dtype e12z = p_triangles_in[n + 5 * n_triangles_in] - v1z;
        dtype e13x = p_triangles_in[n + 6 * n_triangles_in] - v1x;
        dtype e13y = p_triangles_in[n + 7 * n_triangles_in] - v1y;
        dtype e13z = p_triangles_in[n + 8 * n_triangles_in] - v1z;

        for (arma::uword u = 0; u < n_div; ++u)
        {
            dtype ful = dtype(u) * stp;
            dtype fuu = ful + stp;

            for (arma::uword v = 0; v < n_div - u; ++v)
            {
                dtype fvl = dtype(v) * stp;
                dtype fvu = fvl + stp;

                // Lower triangle first vertex
                p_triangles_out[cnt] = v1x + fvl * e12x + ful * e13x;                       // w1x
                p_triangles_out[cnt + n_triangles_out] = v1y + fvl * e12y + ful * e13y;     // w1y
                p_triangles_out[cnt + 2 * n_triangles_out] = v1z + fvl * e12z + ful * e13z; // w1z

                // Lower triangle second vertex
                p_triangles_out[cnt + 3 * n_triangles_out] = v1x + fvu * e12x + ful * e13x; // w2x
                p_triangles_out[cnt + 4 * n_triangles_out] = v1y + fvu * e12y + ful * e13y; // w2y
                p_triangles_out[cnt + 5 * n_triangles_out] = v1z + fvu * e12z + ful * e13z; // w2z

                // Lower triangle third vertex
                p_triangles_out[cnt + 6 * n_triangles_out] = v1x + fvl * e12x + fuu * e13x; // w3x
                p_triangles_out[cnt + 7 * n_triangles_out] = v1y + fvl * e12y + fuu * e13y; // w3y
                p_triangles_out[cnt + 8 * n_triangles_out] = v1z + fvl * e12z + fuu * e13z; // w3z

                // Material
                if (process_mtl_ind)
                    copy_mtl(n, cnt);

                ++cnt;

                if (v < n_div - u - 1)
                {
                    // Upper triangle first vertex
                    p_triangles_out[cnt] = v1x + fvl * e12x + fuu * e13x;                       // w1x
                    p_triangles_out[cnt + n_triangles_out] = v1y + fvl * e12y + fuu * e13y;     // w1y
                    p_triangles_out[cnt + 2 * n_triangles_out] = v1z + fvl * e12z + fuu * e13z; // w1z

                    // Upper triangle second vertex (stored in v3 columns)
                    p_triangles_out[cnt + 6 * n_triangles_out] = v1x + fvu * e12x + fuu * e13x; // w2x
                    p_triangles_out[cnt + 7 * n_triangles_out] = v1y + fvu * e12y + fuu * e13y; // w2y
                    p_triangles_out[cnt + 8 * n_triangles_out] = v1z + fvu * e12z + fuu * e13z; // w2z

                    // Upper triangle third vertex (stored in v2 columns)
                    p_triangles_out[cnt + 3 * n_triangles_out] = v1x + fvu * e12x + ful * e13x; // w3x
                    p_triangles_out[cnt + 4 * n_triangles_out] = v1y + fvu * e12y + ful * e13y; // w3y
                    p_triangles_out[cnt + 5 * n_triangles_out] = v1z + fvu * e12z + ful * e13z; // w3z

                    // Material
                    if (process_mtl_ind)
                        copy_mtl(n, cnt);

                    ++cnt;
                }
            }
        }
    }
    return triangles_out;
}

template arma::Mat<float> quadriga_lib::subdivide_triangles(const arma::Mat<float> &mesh, arma::uword n_div, const arma::uvec &mtl_ind,
                                                            arma::uvec *mtl_ind_out);

template arma::Mat<double> quadriga_lib::subdivide_triangles(const arma::Mat<double> &mesh, arma::uword n_div, const arma::uvec &mtl_ind,
                                                             arma::uvec *mtl_ind_out);
