// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Network layouts and mobility
SECTION!*/

/*!MD
# GENERATE_RAYS
Rays of the propagation links of a layout (stage 2 of the channel pipeline)

- Runs the chain of the section [Geometry-based stochastic model](mex_api.html#sec-geometry-based-stochastic-model) for
  the chosen links, from the link states of [[init_link_states]]: large-scale parameters, clusters, rays and, on
  request, the scatterers
- The rays have no antennas; [[get_channels_from_rays]] applies them. Edit the rays in between to study a change of the
  propagation, or pass them to [[attach_terminals]] and [[export_rays_qrt]]
- The rays of a link do not depend on the other requested links

## Usage:
```
rays = quadriga_lib.generate_rays( layout, i_link, flags );
```

## Inputs:
- **`layout`** — Layout with links from [[init_link_states]], see [[layout]]; raises an error if a field that determines
  the links changed since then, or if the sizes of its fields do not match
- **`i_link`** — Propagation links, 1-based, without repetition; `[]` = all (none for links without entries); default:
  `[]`; `[n_out]`
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'scatterers'`: solve the first- and last-bounce scatterers, needed for the path model `'drift'`

## Outputs:
- **`rays`** — Rays per link and frequency, a cell array `[n_out, 1]` of `1xN` struct arrays (see [[gbsm_rays]]),
  `N = n_freq` with one frequency each for the TR methods, `N = 1` with all frequencies for `'quadriga'` (used by
  [[get_channels_from_rays]], [[attach_terminals]], [[export_rays_qrt]])

## Notes:
- **Chain**: [[gbsm_init]] and [[gbsm_draw]] of the random sets, [[path_loss]] (for `rnd_he` and the SF standard
  deviation), [[lsp_generate]], [[ssf_clusters]], [[ssf_rays]] and, with the flag `'scatterers'`, [[ssf_scatterers]],
  once for the links of one site, image, conf and seed
- **Visibility regions and near field**: with the flags `'sns'` and `'nearfield'` of [[init_link_states]] (stored in
  the links of the layout), generate_rays draws both for each link, from the `'cluster'` set of [[random_sets]] and with the same flags
  of [[ssf_rays]]; the rays then hold `vis_region` and `nf_scale`
- **Position**: the first row of the segment of the terminal and the site (moved by its wrap image) at the same time; a
  moving site is sampled at the time of the row, without times on the Rx track at the row of the same index. A site with
  more than one row or a speed moves with both ends of its links (flag `'dual'` of [[gbsm_draw]]); the other sites are
  not affected
- **TR methods**: the sum-of-sinusoids (SOS) preset of the links (default `Exp256`), no bias removal, path loss at the
  geometric distance, one set of clusters and rays per frequency (`'38.901_MF'`, `'38.901_MF_LB'`: clusters at the
  anchor frequency, rays per frequency)
- **`'quadriga'`**: bias removal over the positions of all links of the group, the outdoor part of the distances in the
  path loss (the `d2d_in` of the links passed to [[path_loss]], see its Notes; the TR methods use the geometric
  distances), the angle and polarization models of the method `'quadriga'` ([[ssf_models]]), one ray set for all
  frequencies, always with scatterers
- **Edited link states**: the conf and the seed of a link follow from its `scenario` value and the `los` and `indoor` of
  `layout.links`; a changed conf uses its hashed seed, an edited `gbsm_seed` is used while the conf is unchanged.
  Building UTs are on the floor of the Rx nodes (else from z) at the distance of the stored O2I inputs, the others on
  floor 0 at 0 m

## See also:
- [[init_link_states]] (stage 1), [[get_channels_from_rays]] (stage 3)
- [[ssf_rays]] (the ray data)
- [[get_link_lsp]] (the large-scale parameters the rays are drawn from)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 3)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const quadriga_lib::layout layout = qd_mex_struct2layout(prhs[0], false, "layout");
    const arma::uvec i_link = (nrhs < 2) ? arma::uvec() : qd_mex_get_index_Col<arma::uword>(prhs[1], "i_link"); // 1-based -> 0-based
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 3) ? nullptr : prhs[2], {}, "flags");

    std::vector<std::vector<quadriga_lib::gbsm_rays>> rays;
    CALL_QD(rays = quadriga_lib::generate_rays(layout, i_link, flags));

    plhs[0] = qd_mex_rays2cell(std::move(rays));
}
