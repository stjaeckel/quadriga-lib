// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_mex_types.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!SECTION_DESC
The functions of this section create, inspect, transform and store antenna and acoustic arrays. They share one data
structure, [[arrayant]]: complex polarimetric patterns of the elements on an
azimuth and elevation grid, the element positions and the port weights. The channel functions take it as transmit and
receive antenna. The [tutorials](tutorials.html) introduce patterns, polarization and arrays (series "Modeling antennas
for radio channel simulations").<br><br>

**Terms**:

| Term | Meaning |
| --- | --- |
| Element | One radiator or sensor (antenna element, loudspeaker driver, microphone capsule) with a pattern, a position and one row of the port weights. |
| Grid | The azimuth angles $\phi$ in $[-\pi, \pi]$, measured from +x toward +y, and the elevation angles $\theta$ in $[-\pi/2, \pi/2]$, measured from the x-y plane, both in rad and strictly increasing. TR 38.901 uses the zenith angle $90° - \theta$. Boresight is +x. |
| Pattern | The direction-dependent far field of an element: $F_\theta$ (`e_theta`) along $\hat\theta = (\sin\theta\cos\phi, \sin\theta\sin\phi, -\cos\theta)$, the zenith-angle unit vector of TR 38.901, which points toward decreasing elevation, and $F_\phi$ (`e_phi`) along $\hat\phi = (-\sin\phi, \cos\phi, 0)$. For an antenna, $\lvert F_\theta \rvert^2 + \lvert F_\phi \rvert^2$ is the linear gain over an isotropic radiator, for a port if its weights have unit power. Ports add isolated element patterns without mutual coupling, so this value can exceed the directivity. |
| Port | One signal of the antenna array: one column of the port weights. |
| Port weights | The fixed complex feed network $w_{i,p}$ from element $i$ to port $p$, `[n_elements, n_ports]`. It is not the mutual coupling between elements. Empty means identity, one port per element. |
| Element position | The local Cartesian coordinates of the elements in m, `[3, n_elements]`. Empty means all elements at the origin. |
| Multi-frequency antenna array | A 1xN struct array, one entry per `center_freq`, with equal grids, element positions and port weight sizes. [[interpolate_pattern]] and [[apply_port_weights]] interpolate over frequency between the entries. |

The field of port $p$ in a direction is the weighted sum of the element fields, each with the phase of its position,

$$F_p = \sum_i w_{i,p} \, F_i \, e^{-j 2\pi f d_i / c}$$

where $d_i = -\hat{r} \cdot x_i$ is the distance of element $i$ at position $x_i$ from the wavefront plane through the
origin, negative for elements closer to the source, $\hat{r}$ the unit vector toward the source, $f$ the frequency and
$c$ the propagation speed.<br><br>

**Functions by task**:

| Task | Functions |
| ---- | --------- |
| Create | [[generate_antenna]], [[generate_irs]], [[generate_speaker]], [[qdant_read]] |
| Evaluate | [[interpolate_pattern]], [[calc_directivity]], [[calc_beamwidth]], [[calc_aperture]] |
| Transform | [[apply_port_weights]], [[rotate_pattern]] |
| Edit and combine | [[join_arrays]], [[copy_element]] |
| Store, show | [[qdant_write]], [[export_pattern_obj]] |

**Conventions**:

- **File format**: Antenna arrays are stored in the [QDANT file format](formats.html#qdant).
SECTION_DESC!*/

/*!SECTION_DESC
# arrayant
Arrayant struct

- An antenna or acoustic array: the patterns of its elements on an azimuth and elevation grid, the element positions
  and the port weights (see **Terms** above)
- Created by [[generate_antenna]], [[generate_irs]], [[generate_speaker]] and [[qdant_read]]; the other functions of
  this section and the channel functions take it
- A multi-frequency antenna array is a 1xN struct array of such structs (see **Multi-frequency antenna array** above)

| Field | Size | Description |
| --- | --- | --- |
| `e_theta` | `[n_elevation, n_azimuth, n_elements]` | e-theta (vertical) field component, complex |
| `e_phi` | `[n_elevation, n_azimuth, n_elements]` | e-phi (horizontal) field component, complex |
| `azimuth_grid` | `[1, n_azimuth]` | Azimuth angles in rad, in $[-\pi, \pi]$, strictly increasing |
| `elevation_grid` | `[1, n_elevation]` | Elevation angles in rad, in $[-\pi/2, \pi/2]$, strictly increasing |
| `element_pos` | `[3, n_elements]` or empty | Element (x, y, z) positions relative to the phase center, in m |
| `port_weights` | `[n_elements, n_ports]` or empty | Port weights, complex |
| `center_freq` | scalar | Center frequency in Hz, >= 0, or NaN; 0 or NaN: no phase between the elements |
| `name` | char | Name of the antenna array object |

- **Inputs**: `e_theta`, `e_phi`, `azimuth_grid` and `elevation_grid` are mandatory; the others are optional (defaults:
  identity port weights, zero positions, 299792458 Hz). Real arrays are accepted for the complex fields. Unknown fields
  are an error unless the field `strict` is `false` (see [General usage notes](mex_api.html#sec-general-usage-notes))
- **Empty fields**: all functions give the same results for an empty `element_pos` and empty port weights as for zeros
  and identity, except the IRS array of [[get_channels_irs]], whose port weights hold the IRS weights and must be given
SECTION_DESC!*/

/*!MD
# APPLY_PORT_WEIGHTS
Apply the port weights of an antenna array: one pattern per port

- Combines the elements of an array into one pattern per port, for beamforming and to speed up MIMO channel computation
- Each port pattern is the weighted sum of the element fields from the section overview, evaluated on the output grid
  and including the phase of each element position
- The result has one element per port and identity port weights; its elements are at the origin, or at the centers
  of their ports with the flag `'center'`

## Usage:
```
arrayant_out = quadriga_lib.apply_port_weights( arrayant_in, freq_new, azimuth_grid_new, ...
    elevation_grid_new, propagation_speed, flags );
```

## Inputs:
- **`arrayant_in`** — Antenna array ([[arrayant]]), or 1xN struct array for a multi-frequency antenna array; with more
  than one entry, each `center_freq` > 0
- **`freq_new`** — Output frequencies in Hz, positive; for a 1x1 struct (one pattern, so that only the phase
  of the element positions follows `freq_new`) a single value may also be 0 or NaN (no phase) and is stored as its
  `center_freq`; `[n_freq_new]`; default: the `center_freq` of the entries, one output per entry
- **`azimuth_grid_new`** — Output azimuth grid in rad; default: the input grid (of the first entry)
- **`elevation_grid_new`** — Output elevation grid in rad; default: the input grid (of the first entry)
- **`propagation_speed`** — Wave propagation speed $c$ in m/s, positive; 299792458 is the speed of light for
  radio waves, use about 343 for acoustic arrays (e.g. from [[generate_speaker]]); default: 299792458
- **`flags`** — Options, a char array or a cell array of char arrays
  ([usage notes](mex_api.html#sec-general-usage-notes)); default: none
  - `'center'`: place each port $p$ at the power-weighted center of its elements,
    $\sum_i \lvert w_{i,p} \rvert^2 x_i / \sum_i \lvert w_{i,p} \rvert^2$, with the phase referenced there; a port with
    zero weights stays at the origin; struct array: with $\lvert w_{i,p} \rvert^2$ averaged over the entries, one
    position for all output frequencies. A plane-wave channel is unchanged, and the slower phase over angle makes
    interpolation of coupled sub-arrays more accurate

## Output:
- **`arrayant_out`** — Arrayant struct with `n_ports` elements, each holding the pattern of that port; `name` is kept,
  `center_freq` is the output frequency; a 1x1 struct for one output frequency, otherwise a struct array with one
  entry per output frequency, shaped like `arrayant_in` if it has as many entries, else 1xN

## Notes:
- **Frequency interpolation** (struct array): the fields are interpolated over frequency as in [[interpolate_pattern]],
  the port weights spherically between the two entries that bracket the output frequency. Output frequencies outside the
  entries take the nearest entry. The position phase uses the output frequency

## See also:
- [[generate_antenna]] (creates arrays with port weights)
- [[interpolate_pattern]] (evaluates the element patterns without the port weights)
- [[calc_directivity]], [[calc_beamwidth]] (work per element, so they measure the port patterns of the result)
- [[rotate_pattern]] (turns the combined pattern)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");
    if (!mxIsStruct(prhs[0]) || mxGetNumberOfElements(prhs[0]) == 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'arrayant_in' must be an arrayant struct or struct array.");

    // The order differs from the C++ vector form (freq_new before the output grids): freq_new is the input given most
    // often, and MATLAB has no keyword arguments
    const arma::vec freq_new = (nrhs < 2) ? arma::vec() : qd_mex_get_Col<double>(prhs[1], false, "freq_new");
    const arma::vec az = (nrhs < 3) ? arma::vec() : qd_mex_get_Col<double>(prhs[2], false, "azimuth_grid_new");
    const arma::vec el = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "elevation_grid_new");
    const double propagation_speed = (nrhs < 5) ? 299792458.0 : qd_mex_get_scalar<double>(prhs[4], "propagation_speed", 299792458.0);
    const quadriga_lib::flag_list flags = qd_mex_get_flags((nrhs < 6) ? nullptr : prhs[5], {}, "flags");

    if (freq_new.n_elem > 1 || mxGetNumberOfElements(prhs[0]) > 1) // Multi-frequency
    {
        const auto ant_multi = qd_mex_struct2arrayant_multi(prhs[0], false, false, "arrayant_in"); // Validated by the C++ function
        std::vector<quadriga_lib::arrayant<double>> out;
        CALL_QD(out = quadriga_lib::apply_port_weights(ant_multi, az, el, freq_new, propagation_speed, flags));
        plhs[0] = (out.size() == 1) ? qd_mex_arrayant2struct(out[0]) : qd_mex_arrayant2struct_multi(out);
        if (out.size() == (size_t)mxGetNumberOfElements(prhs[0])) // One output per input entry: the form of the input
            qd_mex_copy_dims(plhs[0], prhs[0]);
        return;
    }

    auto ant = qd_mex_struct2arrayant(prhs[0], true, false, "arrayant_in"); // Errors name 'arrayant_in'
    if (freq_new.n_elem == 1) // Stored as the center_freq of the single-frequency array (0 or NaN: no phase)
    {
        if (freq_new[0] < 0.0 || std::isinf(freq_new[0]))
            mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'freq_new' must be finite and >= 0, or NaN, for a single-frequency array.");
        ant.center_freq = freq_new[0];
    }

    quadriga_lib::arrayant<double> arrayant_out;
    CALL_QD(arrayant_out = quadriga_lib::apply_port_weights(ant, az, el, propagation_speed, flags));
    plhs[0] = qd_mex_arrayant2struct(arrayant_out);
}
