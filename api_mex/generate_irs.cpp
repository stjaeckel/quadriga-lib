// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_mex_types.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!MD
# GENERATE_IRS
Generate a passive reflecting surface (IRS) with a codebook

- Column i of the port weights is the codebook entry `i_irs = i` of [[get_channels_irs]]; it reflects between one Tx and
  one Rx position or direction. An end with one position or direction uses it for all entries
- Each end, Tx and Rx, is given in one of two ways, which can be mixed:
  - `tx_pos`, `rx_pos`: position in global coordinates (spherical wave, also in the near field), with `irs_pos` and
    `irs_orientation` as in [[get_channels_irs]]
  - `steer_tx`, `steer_rx`: direction in the local frame of the IRS, broadside +x (plane wave)
- The weights are reflection coefficients, not a feed network. With the gain $g$ in dB, element $k$ at the local
  position $\mathbf{r}_k$ gets

  $$w_k = 10^{g/20} \, e^{j(\varphi_{tx,k} + \varphi_{rx,k})}, \quad \varphi_k = \tfrac{2\pi}{\lambda} \left( \lvert \mathbf{p} - \mathbf{r}_k \rvert - \lvert \mathbf{p} \rvert \right) \;\text{or}\; \varphi_k = -\tfrac{2\pi}{\lambda} \, \mathbf{r}_k \cdot \mathbf{u}$$

  for an end at the local position $\mathbf{p}$ or in the direction $\mathbf{u}$. This aligns the propagation phases of
  the path pair at `center_freq`, but not sign changes of the polarization coupling across the surface (possible in the
  near field); 0 dB is $\lvert w_k \rvert = 1$, no loss at the element

## Usage:
```
irs = quadriga_lib.generate_irs( res, center_freq, element, panel, spacing, pol, tx_pos, rx_pos, ...
    irs_pos, irs_orientation, gain, steer_tx, steer_rx );
```

## Inputs:
- **`res`** — Pattern grid resolution in degrees, as in [[generate_antenna]]; NaN or <= 0: the default; default: 5
- **`element`** — Element as for type `custom` of [[generate_antenna]]; default: `[120, 120, Inf]`;
  the peak gain is limited by the cell area (Notes)
- **`center_freq`**, **`panel`**, **`spacing`**, **`pol`** — As for type `3GPP` of [[generate_antenna]], but `d_V` and
  `d_H` must be > 0
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `[3, n_codebook]`, or 3 elements for all codebook entries; for
  an NLOS path the bounce next to the IRS (Notes); default: `[]`
- **`irs_pos`** — IRS position in m; 3 elements; required with `tx_pos` or `rx_pos`, otherwise not allowed;
  default: `[]`
- **`irs_orientation`** — IRS orientation (bank, tilt, heading) in rad; 3 elements; required with `tx_pos` or
  `rx_pos`, otherwise not allowed; default: `[]`
- **`gain`** — Reflection gain in dB, -300 to 300, applied once per reflection; negative: loss; scalar or
  `[n_codebook]`; default: 0
- **`steer_tx`**, **`steer_rx`** — Directions toward the Tx and the Rx instead of their positions, `[tilt, pan]` per row as
  in `steer` of [[generate_antenna]] (azimuth `pan`, elevation `-tilt`, in degrees, -90 to 90); `[n_codebook, 2]` or
  `[1, 2]`; one column: pan 0; default: `[]`

## Output:
- **`irs`** — Antenna array ([[arrayant]]) with `P·M·N·Mg·Ng` elements and port weights
  `[n_elements, n_codebook]`; the polarizations at a position have the same weight

## Example:
```
% 32 x 32 elements at 28 GHz, one Tx and two Rx positions, 1 dB reflection loss
rx_pos = [12, 13; -4, -3; 1.5, 1.5];
irs = quadriga_lib.generate_irs( [], 28e9, [], [32, 32], [], [], [40; 10; 10], rx_pos, [10; -5; 3], [0; 0; 0.6], -1 );
```

## Notes:
- **NLOS paths**: the wave seen by the IRS comes from the bounce next to it: pass the last-bounce position of segment 1
  as `tx_pos` and the first-bounce position of segment 2 as `rx_pos`
- **Use**: only as the IRS array of [[get_channels_irs]]. The weights do not split a port power, so a Tx or Rx antenna
  with these weights has too much gain
- **Element gain**: the peak gain is the directivity of the element, but at most that of its cell, $4\pi \, a_V a_H$
  with the cell size `a_V` by `a_H` in wavelengths: `d_V` by `d_H`, or for overlapping or interleaved panels the covered
  area divided by the number of element positions (duplicates count), the same for all elements. The default element is
  capped up to about 0.53 by 0.53. With capped elements, the surface at 0 dB and normal incidence reflects each
  polarization of its elements like a metal plate of the covered area; larger cells reflect less. Other angles follow
  the element pattern: with the default element, the specular reflection stays within the projected area up to about 60°
  and exceeds it towards grazing, with wide elements or a floor earlier. Mutual coupling is not modeled; a positive
  `gain` is an active surface
- **Grid**: the patterns are smooth, so 5° is enough; very large surfaces of wide elements can use 10°

## See also:
- [[get_channels_irs]] (channels over the IRS)
- [[generate_antenna]] (Tx and Rx antennas)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs > 13)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");

    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const double res = (nrhs < 1) ? 5.0 : qd_mex_get_scalar<double>(prhs[0], "res", 5.0);
    const double center_freq = (nrhs < 2) ? 299792458.0 : qd_mex_get_scalar<double>(prhs[1], "center_freq", 299792458.0);
    const arma::vec element = (nrhs < 3) ? arma::vec() : qd_mex_get_Col<double>(prhs[2], false, "element");
    const arma::uvec panel = (nrhs < 4) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[3], false, "panel");
    const arma::vec spacing = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "spacing");
    const arma::uvec pol = (nrhs < 6) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[5], false, "pol");
    const arma::mat tx_pos = (nrhs < 7) ? arma::mat() : qd_mex_get_Mat<double>(prhs[6], false, "tx_pos");
    const arma::mat rx_pos = (nrhs < 8) ? arma::mat() : qd_mex_get_Mat<double>(prhs[7], false, "rx_pos");
    const arma::mat irs_pos = (nrhs < 9) ? arma::mat() : qd_mex_get_Mat<double>(prhs[8], false, "irs_pos");
    const arma::mat irs_orientation = (nrhs < 10) ? arma::mat() : qd_mex_get_Mat<double>(prhs[9], false, "irs_orientation");
    const arma::vec gain = (nrhs < 11) ? arma::vec() : qd_mex_get_Col<double>(prhs[10], false, "gain");
    const arma::mat steer_tx = (nrhs < 12) ? arma::mat() : qd_mex_get_Mat<double>(prhs[11], false, "steer_tx");
    const arma::mat steer_rx = (nrhs < 13) ? arma::mat() : qd_mex_get_Mat<double>(prhs[12], false, "steer_rx");

    quadriga_lib::arrayant<double> ant;
    CALL_QD(ant = quadriga_lib::generate_irs<double>(res, center_freq, element, panel, spacing, pol, tx_pos, rx_pos,
                                                     irs_pos, irs_orientation, gain, steer_tx, steer_rx));

    plhs[0] = qd_mex_arrayant2struct(ant);
}
