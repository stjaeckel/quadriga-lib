// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!SECTION_DESC
The functions of this section create, inspect, transform and store antenna and acoustic arrays. They share one data
structure, [[arrayant]]: complex polarimetric patterns of the elements on an azimuth
and elevation grid, the element positions and the port weights. The channel functions take it as transmit and receive
antenna. The [tutorials](tutorials.html) introduce patterns, polarization and arrays (series "Modeling antennas for radio
channel simulations").<br><br>

**Terms**:

| Term | Meaning |
| --- | --- |
| Element | One radiator or sensor (antenna element, loudspeaker driver, microphone capsule) with a pattern, a position and one row of the port weights. |
| Grid | The azimuth angles $\phi$ in $[-\pi, \pi]$, measured from +x toward +y, and the elevation angles $\theta$ in $[-\pi/2, \pi/2]$, measured from the x-y plane, both in rad and strictly increasing. TR 38.901 uses the zenith angle $90° - \theta$. Boresight is +x. |
| Pattern | The direction-dependent far field of an element: $F_\theta$ (`e_theta`) along $\hat\theta = (\sin\theta\cos\phi, \sin\theta\sin\phi, -\cos\theta)$, the zenith-angle unit vector of TR 38.901, which points toward decreasing elevation, and $F_\phi$ (`e_phi`) along $\hat\phi = (-\sin\phi, \cos\phi, 0)$. For an antenna, $\lvert F_\theta \rvert^2 + \lvert F_\phi \rvert^2$ is the linear gain over an isotropic radiator, for a port if its weights have unit power. Ports add isolated element patterns without mutual coupling, so this value can exceed the directivity. |
| Port | One signal of the antenna array: one column of the port weights. |
| Port weights | The fixed complex feed network $w_{i,p}$ from element $i$ to port $p$, `(n_elements, n_ports)`. It is not the mutual coupling between elements. Empty means identity, one port per element. |
| Element position | The local Cartesian coordinates of the elements in m, `(3, n_elements)`. Empty means all elements at the origin. |
| Multi-frequency antenna array | A dict whose pattern arrays have the frequency as fourth axis, `(n_elevation, n_azimuth, n_elements, n_freq)`, with `center_freq` `(n_freq,)`, one grid and one set of element positions, and port weights `(n_elements, n_ports)` or, if they differ between frequencies, `(n_elements, n_ports, n_freq)`. [[interpolate_pattern]] and [[apply_port_weights]] interpolate over frequency between the entries. |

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
Arrayant dict

- An antenna or acoustic array: the patterns of its elements on an azimuth and elevation grid, the element positions
  and the port weights (see **Terms** above)
- Created by [[generate_antenna]], [[generate_irs]], [[generate_speaker]] and [[qdant_read]]; the other functions of
  this section and the channel functions take it
- A multi-frequency antenna array is one dict with the frequency as fourth axis of the patterns (see **Multi-frequency
  antenna array** above)

| Key | Shape | Description |
| --- | --- | --- |
| `e_theta` | `(n_elevation, n_azimuth, n_elements)` | e-theta (vertical) field component, complex |
| `e_phi` | `(n_elevation, n_azimuth, n_elements)` | e-phi (horizontal) field component, complex |
| `azimuth_grid` | `(n_azimuth,)` | Azimuth angles in rad, in $[-\pi, \pi]$, strictly increasing |
| `elevation_grid` | `(n_elevation,)` | Elevation angles in rad, in $[-\pi/2, \pi/2]$, strictly increasing |
| `element_pos` | `(3, n_elements)` or empty | Element (x, y, z) positions relative to the phase center, in m |
| `port_weights` | `(n_elements, n_ports)` or empty | Port weights, complex |
| `center_freq` | scalar; `(n_freq,)` for a multi-frequency antenna array | Center frequency in Hz, >= 0, or NaN; 0 or NaN: no phase between the elements |
| `name` | str | Name of the antenna array object |

- **Inputs**: `e_theta`, `e_phi`, `azimuth_grid` and `elevation_grid` are mandatory; the others are optional (defaults:
  identity port weights, zero positions, 299792458 Hz). Real arrays are accepted for the complex keys. Unknown keys
  raise `ValueError` unless `strict` is `False` (argument of the call or key of the dict; see
  [General usage notes](python_api.html#sec-general-usage-notes))
- **Empty keys**: all functions give the same results for an empty `element_pos` and empty port weights as for zeros
  and identity, except the IRS array of [[channel.irs]], whose port weights hold the IRS weights and must be given
SECTION_DESC!*/

/*!MD
# calc_beamwidth
Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees

- Measures the width of the main lobe of each element in azimuth and elevation at a threshold below its peak, and the
  direction of the peak
- Calculated per element, not per port: the port weights are ignored

## Usage:
```
beamwidth_az_deg, beamwidth_el_deg, az_point_ang_deg, el_point_ang_deg = \
    quadriga_lib.arrayant.calc_beamwidth( arrayant, *, i_element, threshold_dB, strict )
```

## Inputs:
- **`arrayant`** — Antenna array ([[arrayant]]); 4D pattern arrays hold a multi-frequency antenna array; only the
  pattern arrays and the grids are needed
- **`i_element`** — Element indices, 0-based, duplicates allowed; `(n_out,)`; default: `None` (all elements)
- **`threshold_dB`** — Threshold below the peak in dB, positive; use 3 for widths defined at 3 dB, as in
  TR 38.901, and 6 for the coverage angle of loudspeakers between the -6 dB points; default: 3.010299956639812 (half
  power, $10 \log_{10} 2$)
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`beamwidth_az_deg`** — Azimuth beamwidth in degrees; `(n_out,)`, 4D input `(n_out, n_freq)`
- **`beamwidth_el_deg`** — Elevation beamwidth in degrees; same shape
- **`az_point_ang_deg`** — Azimuth pointing angle of the main beam in degrees; same shape
- **`el_point_ang_deg`** — Elevation pointing angle of the main beam in degrees; same shape

## Notes:
- **Main lobe**: starting at the maximum, the search goes outward until the power drops below the threshold; side lobes
  above the threshold are not included
- **Resolution**: the cuts are interpolated as in [[interpolate_pattern]], about 100 times finer than the sampling grid
- **Azimuth cut**: at the elevation of the maximum, circular across ±180° when the grid covers the full circle; 360°
  when the whole cut is above the threshold (e.g. omni patterns or a beam pointing to a pole, where the cut is a point).
  The width is the difference in azimuth, about 1/cos(elevation) times the angle across the beam; the two cuts are not
  the principal cuts of a rolled beam
- **Elevation cut**: along the great circle through the maximum, so a lobe can extend across the poles (requires samples
  at ±90°); the result is at most 180°

## See also:
- [[calc_directivity]] (directivity in dBi of the elements)
- [[apply_port_weights]] (combines the elements into ports, to measure the beams of the ports)
- [[generate_antenna]] (creates elements with a given beamwidth)
MD!*/

py::tuple calc_beamwidth(const py::dict &arrayant,
                         py::handle i_element,
                         double threshold_dB,
                         const py::handle &strict)
{
    // Pattern arrays as views; 3D single-frequency and 4D multi-frequency arrays; validated by the C++ function
    const auto ant_multi = qd_python_dict2arrayant_multi(arrayant, "arrayant", strict, true, false, false, false);
    const arma::uvec i_el = qd_python_numpy2arma_Col<arma::uword>(i_element, true, false, "i_element");

    if (ant_multi.size() == 1) // Single frequency: 1D outputs (n_out,)
    {
        arma::vec bw_az, bw_el, az_pt, el_pt;
        quadriga_lib::calc_beamwidth(ant_multi[0], i_el, threshold_dB, &bw_az, &bw_el, &az_pt, &el_pt);
        return py::make_tuple(qd_python_copy2numpy(&bw_az), qd_python_copy2numpy(&bw_el),
                              qd_python_copy2numpy(&az_pt), qd_python_copy2numpy(&el_pt));
    }

    // Multi-frequency: 2D outputs (n_out, n_freq)
    arma::mat bw_az, bw_el, az_pt, el_pt;
    quadriga_lib::calc_beamwidth(ant_multi, i_el, threshold_dB, &bw_az, &bw_el, &az_pt, &el_pt);
    return py::make_tuple(qd_python_copy2numpy(&bw_az), qd_python_copy2numpy(&bw_el),
                          qd_python_copy2numpy(&az_pt), qd_python_copy2numpy(&el_pt));
}

/*!MD
# calc_directivity
Calculate the directivity in dBi of the elements of an antenna array

- Measures how strongly an element concentrates its power: $D = 10 \log_{10}(P_\mathrm{max} / \bar{P})$ with the peak
  radiation intensity $P_\mathrm{max}$ and its mean $\bar{P}$ over the sphere; an isotropic radiator has 0 dBi
- Calculated per element, not per port: the port weights are ignored

## Usage:
```
directivity_dBi = quadriga_lib.arrayant.calc_directivity( arrayant, *, i_element, strict )
```

## Inputs:
- **`arrayant`** — Antenna array ([[arrayant]]); 4D pattern arrays hold a multi-frequency antenna array; only the
  pattern arrays and the grids are needed
- **`i_element`** — Element indices, 0-based, duplicates allowed; `(n_out,)`; default: `None` (all elements)
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Output:
- **`directivity_dBi`** — Directivity in dBi; `(n_out,)`, 4D input `(n_out, n_freq)`

## Notes:
- **Scale**: the result does not depend on the scale of the pattern; an element whose pattern is zero everywhere gives 0
  dBi
- **Partial grids**: directions outside the grid take the values of the nearest grid edge; use a full-sphere grid for
  the directivity of the antenna

## See also:
- [[calc_beamwidth]] (beamwidth and pointing angles of the elements)
- [[apply_port_weights]] (combines the elements into ports, to measure the directivity of the ports)
MD!*/

py::array_t<double> calc_directivity(const py::dict &arrayant,
                                     py::handle i_element,
                                     const py::handle &strict)
{
    // Pattern arrays as views; 3D single-frequency and 4D multi-frequency arrays; validated by the C++ function
    const auto ant_multi = qd_python_dict2arrayant_multi(arrayant, "arrayant", strict, true, false, false, false);
    const arma::uvec i_el = qd_python_numpy2arma_Col<arma::uword>(i_element, true, false, "i_element");

    if (ant_multi.size() == 1) // Single frequency: 1D output (n_out,)
    {
        const arma::vec directivity_dBi = quadriga_lib::calc_directivity(ant_multi[0], i_el);
        return qd_python_copy2numpy(&directivity_dBi);
    }

    // Multi-frequency: 2D output (n_out, n_freq)
    const arma::mat directivity_dBi = quadriga_lib::calc_directivity(ant_multi, i_el);
    return qd_python_copy2numpy(&directivity_dBi);
}

/*!MD
# calc_aperture
Size of an antenna array in m in its horizontal and vertical dimension

- The span of the element positions between the outer element centers: `D_v` along the local z-axis, `D_h`
  along the horizontal direction in which the elements spread most (the local y-axis for an array that faces the local
  x-axis, as the generators build them; the local y-axis also when the elements spread equally, e.g. on a circle)
- A single element, row or column gives 0 in the dimension it does not extend in: the size counts the distances between
  elements, not the extent of an element
- The array size of TR 38.901 eq. (7.6-8), from which [[init_link_states]] sets the number of rays of the `_LB`
  methods

## Usage:
```
size_m = quadriga_lib.arrayant.calc_aperture( arrayant, *, strict )
```

## Inputs:
- **`arrayant`** — Antenna array ([[arrayant]]); 4D pattern arrays hold a multi-frequency antenna array
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Output:
- **`size_m`** — `[D_h, D_v]` in m; `(2,)`, 4D input `(2, n_freq)`

## Example:
```
bs = qd.arrayant.generate_antenna("3gpp", 10.0, center_freq=3.5e9, panel=[4, 4])

# 4 x 4 elements at lambda / 2: 1.5 lambda in both dimensions
size_m = qd.arrayant.calc_aperture(bs)
```

## See also:
- [[generate_antenna]] (arrays with element positions)
- [[init_link_states]] (number of rays from the bandwidth and the BS array)
MD!*/

py::array_t<double> calc_aperture(const py::dict &arrayant, const py::handle &strict)
{
    // Validated by the C++ function
    const auto ant_multi = qd_python_dict2arrayant_multi(arrayant, "arrayant", strict, true, false, false, false);
    if (ant_multi.size() == 1) // Single frequency: 1D output (2,)
    {
        const arma::vec size_m = quadriga_lib::calc_aperture(ant_multi[0]);
        return qd_python_copy2numpy(&size_m);
    }
    const arma::mat size_m = quadriga_lib::calc_aperture(ant_multi);
    return qd_python_copy2numpy(&size_m);
}

/*!MD
# apply_port_weights
Apply the port weights of an antenna array: one pattern per port

- Combines the elements of an array into one pattern per port, for beamforming and to speed up MIMO channel computation
- Each port pattern is the weighted sum of the element fields from the section overview, evaluated on the output grid
  and including the phase of each element position
- The result has one element per port and identity port weights; its elements are at the origin, or at the centers
  of their ports with the flag `"center"`

## Usage:
```
# Single frequency
arrayant_out = quadriga_lib.arrayant.apply_port_weights( arrayant )
arrayant_out = quadriga_lib.arrayant.apply_port_weights( arrayant, *, freq_new, azimuth_grid_new, \
    elevation_grid_new, strict )

# Multiple frequencies (freq_new as a 1D array, or a frequency-dependent input antenna)
arrayant_out = quadriga_lib.arrayant.apply_port_weights( arrayant, *, freq_new, azimuth_grid_new, \
    elevation_grid_new, strict )

# Acoustic array (speed of sound)
arrayant_out = quadriga_lib.arrayant.apply_port_weights( arrayant, propagation_speed=343.0 )

# Ports at the centers of their coupled elements
arrayant_out = quadriga_lib.arrayant.apply_port_weights( arrayant, flags="center" )
```

## Inputs:
- **`arrayant`** — Antenna array ([[arrayant]]); 4D pattern arrays hold a multi-frequency antenna array; with more than
  one entry, each `center_freq` > 0
- **`freq_new`** — Output frequencies in Hz, positive; for a 3D input (one pattern, so that only the phase of
  the element positions follows `freq_new`) a scalar may also be 0 or NaN (no phase) and is stored as its `center_freq`;
  scalar or `(n_freq_new,)`; default: `None` (the `center_freq` of the entries, one output per entry)
- **`azimuth_grid_new`** — Output azimuth grid in rad; `(n_azimuth_out,)`; default: `None` (the input grid)
- **`elevation_grid_new`** — Output elevation grid in rad; `(n_elevation_out,)`; default: `None` (the input grid)
- **`propagation_speed`** — Wave propagation speed $c$ in m/s, positive; the default is the speed of light
  for radio waves, use about 343 for acoustic arrays (e.g. from [[generate_speaker]]); default: 299792458.0
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"center"`: place each port $p$ at the power-weighted center of its elements,
    $\sum_i \lvert w_{i,p} \rvert^2 x_i / \sum_i \lvert w_{i,p} \rvert^2$, with the phase referenced there; a port with
    zero weights stays at the origin; 4D input: with $\lvert w_{i,p} \rvert^2$ averaged over the entries, one position
    for all output frequencies. A plane-wave channel is unchanged, and the slower phase over angle makes interpolation
    of coupled sub-arrays more accurate
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Output:
- **`arrayant_out`** — Arrayant dict with `n_ports` elements, each holding the pattern of that port; `name` is kept,
  `center_freq` is the output frequency; 3D pattern arrays for one output frequency, otherwise 4D with one entry per
  output frequency

## Notes:
- **Frequency interpolation** (4D input or several output frequencies): the fields are interpolated over frequency as in
  [[interpolate_pattern]], the port weights spherically between the two entries that bracket the output frequency.
  Output frequencies outside the entries take the nearest entry. The position phase uses the output frequency

## See also:
- [[generate_antenna]] (creates arrays with port weights)
- [[interpolate_pattern]] (evaluates the element patterns without the port weights)
- [[calc_directivity]], [[calc_beamwidth]] (work per element, so they measure the port patterns of the result)
- [[rotate_pattern]] (turns the combined pattern)
MD!*/

py::dict apply_port_weights(const py::dict &arrayant,
                            py::handle freq_new,
                            py::handle azimuth_grid_new,
                            py::handle elevation_grid_new,
                            double propagation_speed,
                            py::handle flags,
                            const py::handle &strict)
{
    // Optional output grids (empty Col = keep the input grid)
    const auto azimuth_grid_a = qd_python_numpy2arma_Col<double>(azimuth_grid_new, true);
    const auto elevation_grid_a = qd_python_numpy2arma_Col<double>(elevation_grid_new, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const arma::vec freq_new_a = qd_python_numpy2arma_Col<double>(freq_new, false); // None: not given

    // Length 1 for a single-frequency dict
    auto ant = qd_python_dict2arrayant_multi(arrayant, "arrayant", strict, true, false, false); // Validated by the C++ function

    // Multi-frequency branch: frequency-dependent input, or a freq_new vector with > 1 entry
    if (ant.size() > 1 || freq_new_a.n_elem > 1)
    {
        auto out = quadriga_lib::apply_port_weights(ant, azimuth_grid_a, elevation_grid_a, freq_new_a, propagation_speed, flags_l);
        return qd_python_arrayant2dict_multi(out);
    }

    if (freq_new_a.n_elem == 1) // Stored as the center_freq of the single-frequency array (0 or NaN: no phase)
    {
        if (freq_new_a[0] < 0.0 || std::isinf(freq_new_a[0]))
            throw std::invalid_argument("Input 'freq_new' must be finite and >= 0, or NaN, for a single-frequency array.");
        ant[0].center_freq = freq_new_a[0];
    }

    auto arrayant_out = quadriga_lib::apply_port_weights(ant[0], azimuth_grid_a, elevation_grid_a, propagation_speed, flags_l);
    return qd_python_arrayant2dict(arrayant_out);
}

/*!MD
# join_arrays
Join the elements of two antenna arrays into a new array

- Combines two arrays with identical sampling grids, e.g. the drivers of a loudspeaker; `name` and `center_freq` are
  taken from the first array
- The ports stay separate: elements of the first array connect only to its ports, and likewise for the second:<br><br>
   | Element \ Port        | P1…Pp1 (first) | Pp1+1…Pp1+p2 (second) |
   | --------------------- | :------------: | :-------------------: |
   | E1…En1 (first)        |    W1 block    |           0           |
   | En1+1…En1+n2 (second) |       0        |       W2 block        |

## Usage:
```
arrayant_out = quadriga_lib.arrayant.join_arrays( arrayant1, arrayant2, *, strict )
```

## Inputs:
- **`arrayant1`** — First array; [[arrayant]], 3D or 4D (multi-frequency) pattern arrays; its
  elements come first in the output
- **`arrayant2`** — Second array with the same sampling grids; 4D input needs as many frequency entries as the first and
  matching `center_freq` values at each index
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Output:
- **`arrayant_out`** — New arrayant dict with `n_elem1 + n_elem2` elements and `n_ports1 + n_ports2` ports, in the form
  of the inputs (3D or 4D)

## See also:
- [[copy_element]] (duplicates an element within one array)
- [[generate_speaker]] (creates the driver models to join)
- [[qdant_write]] (stores the joined model)
MD!*/

py::dict join_arrays(const py::dict &arrayant1,
                     const py::dict &arrayant2,
                     const py::handle &strict)
{
    auto ant1 = qd_python_dict2arrayant_multi(arrayant1, "arrayant1", strict, true, false, true, false);
    auto ant2 = qd_python_dict2arrayant_multi(arrayant2, "arrayant2", strict, true, false, true, false);

    if (ant1.empty() || ant2.empty())
        throw std::invalid_argument("Inputs 'arrayant1' and 'arrayant2' cannot be empty.");

    if (ant1.size() != ant2.size())
        throw std::invalid_argument("Inputs 'arrayant1' and 'arrayant2' must have the same number of frequency entries.");

    // Frequency-dependent: concatenate per entry (requires matching center_freq at each index)
    if (ant1.size() > 1)
    {
        auto out = quadriga_lib::join_arrays<double>(ant1, ant2);
        return qd_python_arrayant2dict_multi(out);
    }

    auto out = quadriga_lib::join_arrays(ant1[0], ant2[0]);
    return qd_python_arrayant2dict(out);
}

/*!MD
# copy_element
Copy a single element of an antenna array to one or more destination slots

- Copies the pattern and the position of an element, e.g. to build an array from a single element; the port weights of
  existing elements do not change
- A destination beyond the last element enlarges the array. Each added element gets its own new port with weight 1;
  added elements that are not a destination have a zero pattern and position

## Usage:
```
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, i_source, i_target, *, strict )

# Copy element 0 to position 1
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, 0, 1 )

# Copy element 0 to several positions
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, 0, [2, 3] )

# Pairwise copy — i_source and i_target must have equal length
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, [0, 1], [2, 3] )
```

## Inputs:
- **`arrayant`** — Antenna array ([[arrayant]]); 4D pattern arrays hold a multi-frequency antenna array; the same copy
  is made at every frequency
- **`i_source`** — Index of the element to copy, 0-based, below `n_elements`; int, or list or array `(n_copy,)` for
  pairwise copies from `i_source[k]` to `i_target[k]`
- **`i_target`** — Destination indices, 0-based, not empty; int, or list or array `(n_copy,)`; a single `i_source` is
  copied to each of them, several need the same length
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Output:
- **`arrayant_out`** — Arrayant dict with the copies, in the form of `arrayant` (3D or 4D)

## See also:
- [[join_arrays]] (joins two arrays)
- [[generate_antenna]] (creates the element to copy)
- [[rotate_pattern]] (turns single copies, through `i_element`)
MD!*/

py::dict copy_element(const py::dict &arrayant,
                      const py::handle &i_source,
                      const py::handle &i_target,
                      const py::handle &strict)
{
    // Index vectors (0-based)
    const auto source = qd_python_numpy2arma_Col<arma::uword>(i_source, true, false, "i_source");
    const auto dest = qd_python_numpy2arma_Col<arma::uword>(i_target, true, false, "i_target");

    if (source.n_elem == 0 || dest.n_elem == 0)
        throw std::invalid_argument("Inputs 'i_source' and 'i_target' cannot be empty.");

    if (source.n_elem > 1 && source.n_elem != dest.n_elem)
        throw std::invalid_argument("Inputs 'i_source' and 'i_target' must have the same length when 'i_source' has more than one entry.");

    auto ant = qd_python_dict2arrayant_multi(arrayant, "arrayant", strict, false, false, true, false);

    // Apply the copy to every frequency entry
    if (source.n_elem == 1)
        quadriga_lib::copy_element(ant, source.at(0), dest);
    else
        for (arma::uword i = 0; i < source.n_elem; ++i)
            quadriga_lib::copy_element(ant, source.at(i), arma::uvec{dest.at(i)});

    return qd_python_arrayant2dict_multi(ant);
}

/*!MD
# rotate_pattern
Rotate the patterns of an antenna array using Euler rotations

- Turns the patterns, the polarization and the element positions of an array, e.g. for a mechanical downtilt. The
  rotated pattern equals, at the grid points, what [[interpolate_pattern]] returns for the unrotated pattern with the
  same `orientation`
- Port weights, `center_freq` and `name` are kept

## Usage:
```
arrayant_out = quadriga_lib.arrayant.rotate_pattern( arrayant, orientation, *, usage, i_element, strict )
```

## Inputs:
- **`arrayant`** — Antenna array ([[arrayant]]); 4D pattern arrays hold a multi-frequency antenna array
- **`orientation`** — Orientation (bank, tilt, heading) in rad; a positive tilt turns the main beam down, as in 3GPP TR
  38.901; 3 elements
- **`usage`** — Rotation mode; default: 0. Modes 0 and 1 adjust the sampling grid of non-uniformly sampled patterns,
  which needs all elements: for such a pattern, a subset in `i_element` raises an error. 4D input never adjusts the
  grid, so that all entries keep the same grid: there 0 equals 3, and 1 equals 4. Element positions turn in all modes
  except 2. For scalar acoustic fields (pressure in the real part of `e_theta`), use 1 to avoid spurious polarization
  effects:<br><br>
   | Mode | Pattern | Polarization | Grid adjustment |
   | ---- | ------- | ------------ | --------------- |
   | 0    | Yes     | Yes          | Yes             |
   | 1    | Yes     | No           | Yes             |
   | 2    | No      | Yes          | No              |
   | 3    | Yes     | Yes          | No              |
   | 4    | Yes     | No           | No              |
- **`i_element`** — Element indices to rotate, 0-based, no duplicates; default: `None` (all elements)
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Output:
- **`arrayant_out`** — Rotated arrayant dict, in the form of `arrayant` (3D or 4D)

## See also:
- [[interpolate_pattern]] (evaluates a pattern for an orientation without changing it)
- [[calc_rotation_matrix]] (rotation matrix of the orientation)
- [[generate_antenna]] (electrical tilt through the port weights)
- [[join_arrays]] (joins arrays that are then rotated together)
MD!*/

py::dict rotate_pattern(const py::dict &arrayant,
                        const py::handle &orientation,
                        unsigned usage,
                        const py::handle &i_element,
                        const py::handle &strict)
{
    const arma::vec ori = qd_python_numpy2arma_Col<double>(orientation, true); // 3 elements, checked by C++

    // Element indices (0-based); empty = rotate all elements
    const arma::uvec i_el = qd_python_numpy2arma_Col<arma::uword>(i_element, true, false, "i_element");

    // A copy: the caller's arrays are not changed
    auto ant_vec = qd_python_dict2arrayant_multi(arrayant, "arrayant", strict, false, false, false, false);

    if (ant_vec.size() > 1) // Frequency-dependent: rotate every entry
    {
        const unsigned usage_multi = (usage == 3) ? 0 : ((usage == 4) ? 1 : usage);
        quadriga_lib::rotate_pattern(ant_vec, ori, usage_multi, i_el);
    }
    else // Single-frequency: usage 0/1 adjust the sampling grid
        quadriga_lib::rotate_pattern(ant_vec[0], ori, usage, i_el);

    return qd_python_arrayant2dict_multi(ant_vec);
}
