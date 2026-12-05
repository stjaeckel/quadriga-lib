# Antennas, transducers and patterns

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/python_api.html#sec-antennas-transducers-and-patterns

| Function | Summary |
| --- | --- |
| [Arrayant dict](#arrayant) | |
| [apply_port_weights](#apply_port_weights) | Apply the port weights of an antenna array: one pattern per port |
| [calc_aperture](#calc_aperture) | Size of an antenna array in m in its horizontal and vertical dimension |
| [calc_beamwidth](#calc_beamwidth) | Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees |
| [calc_directivity](#calc_directivity) | Calculate the directivity in dBi of the elements of an antenna array |
| [copy_element](#copy_element) | Copy a single element of an antenna array to one or more destination slots |
| [export_pattern_obj](#export_pattern_obj) | Export antenna pattern geometry to a Wavefront OBJ file for 3D visualization |
| [generate_antenna](#generate_antenna) | Generate an antenna array of a given type |
| [generate_irs](#generate_irs) | Generate a passive reflecting surface (IRS) with a codebook |
| [generate_speaker](#generate_speaker) | Generate a parametric frequency-dependent loudspeaker directivity model |
| [interpolate_pattern](#interpolate_pattern) | Interpolate the polarimetric field pattern of an antenna array at given azimuth and elevation angles |
| [join_arrays](#join_arrays) | Join the elements of two antenna arrays into a new array |
| [qdant_read](#qdant_read) | Read arrayant objects from a QDANT file |
| [qdant_write](#qdant_write) | Write arrayant data to a QDANT (XML) file |
| [rotate_pattern](#rotate_pattern) | Rotate the patterns of an antenna array using Euler rotations |

The functions of this section create, inspect, transform and store antenna and acoustic arrays. They share one data
structure, the arrayant dict (keys in [arrayant](#arrayant)): complex polarimetric patterns of the elements on an azimuth
and elevation grid, the element positions and the port weights. The channel functions take it as transmit and receive
antenna.

**Terms** (full list in the [Glossary](../cpp/general-usage-notes.md#glossary)):

- **Element**: one radiator or sensor (antenna element, loudspeaker driver, microphone capsule) with a pattern, a
  position and one row of the port weights
- **Grid**: azimuth $\phi$ in $[-\pi, \pi]$, measured from +x toward +y, and elevation $\theta$ in $[-\pi/2, \pi/2]$,
  measured from the x-y plane (TR 38.901 uses the zenith angle $90° - \theta$), both in rad and strictly increasing.
  Boresight is +x
- **Pattern**: the direction-dependent far field of an element: $F_\theta$ (`e_theta`) along
  $\hat\theta = (\sin\theta\cos\phi, \sin\theta\sin\phi, -\cos\theta)$, the zenith-angle unit vector of TR 38.901, which
  points toward decreasing elevation, and $F_\phi$ (`e_phi`) along $\hat\phi = (-\sin\phi, \cos\phi, 0)$. For an
  antenna, $\lvert F_\theta \rvert^2 + \lvert F_\phi \rvert^2$ is the linear gain over an isotropic radiator, for a port
  if its weights have unit power. Ports add isolated element patterns without mutual coupling, so this value can exceed
  the directivity
- **Port**: one signal of the array, one column of the port weights
- **Port weights**: the fixed complex feed network $w_{i,p}$ from element $i$ to port $p$, `(n_elements, n_ports)`. It
  is not the mutual coupling between elements. Empty means identity (one port per element)
- **Element position**: local Cartesian coordinates in m, `(3, n_elements)`; empty means all at the origin
- **Multi-frequency array**: a dict whose pattern arrays have the frequency as fourth axis,
  `(n_elevation, n_azimuth, n_elements, n_freq)`, with `center_freq` `(n_freq,)`, one grid and one set of element
  positions, and port weights `(n_elements, n_ports)` or, if they differ between frequencies,
  `(n_elements, n_ports, n_freq)`. [interpolate_pattern](#interpolate_pattern) and [apply_port_weights](#apply_port_weights) interpolate over frequency between
  the entries

The field of port $p$ in a direction is the weighted sum of the element fields, each with the phase of its position,

$$F_p = \sum_i w_{i,p} \, F_i \, e^{-j 2\pi f d_i / c}$$

where $d_i = -\hat{r} \cdot x_i$ is the distance of element $i$ at position $x_i$ from the wavefront plane through the
origin, negative for elements closer to the source, $\hat{r}$ the unit vector toward the source, $f$ the frequency and
$c$ the propagation speed.

**Functions by task:**

| Task | Functions |
| ---- | --------- |
| Create | [generate_antenna](#generate_antenna), [generate_irs](#generate_irs), [generate_speaker](#generate_speaker), [qdant_read](#qdant_read) |
| Evaluate | [interpolate_pattern](#interpolate_pattern), [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth), [calc_aperture](#calc_aperture) |
| Transform | [apply_port_weights](#apply_port_weights), [rotate_pattern](#rotate_pattern) |
| Edit and combine | [join_arrays](#join_arrays), [copy_element](#copy_element) |
| Store, show | [qdant_write](#qdant_write), [export_pattern_obj](#export_pattern_obj) |

Arrays are stored in the [QDANT file format](../../formats/qdant.md).

---
<a id="arrayant"></a>
## Arrayant dict

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#arrayant) · [MATLAB](../mex/antennas-transducers-and-patterns.md#arrayant)

- An antenna or acoustic array: the patterns of its elements on an azimuth and elevation grid, the element positions
  and the port weights (see **Terms** above)
- Created by [generate_antenna](#generate_antenna), [generate_irs](#generate_irs), [generate_speaker](#generate_speaker) and [qdant_read](#qdant_read); the other functions of
  this section and the channel functions take it
- A multi-frequency array is one dict with the frequency as fourth axis of the patterns (see **Multi-frequency array**
  above)

| Key | Shape | Description |
| --- | --- | --- |
| `e_theta` | `(n_elevation, n_azimuth, n_elements)` | e-theta (vertical) field component, complex |
| `e_phi` | `(n_elevation, n_azimuth, n_elements)` | e-phi (horizontal) field component, complex |
| `azimuth_grid` | `(n_azimuth,)` | Azimuth angles in rad, in $[-\pi, \pi]$, strictly increasing |
| `elevation_grid` | `(n_elevation,)` | Elevation angles in rad, in $[-\pi/2, \pi/2]$, strictly increasing |
| `element_pos` | `(3, n_elements)` or empty | Element (x, y, z) positions relative to the phase center, in m |
| `port_weights` | `(n_elements, n_ports)` or empty | Port weights, complex |
| `center_freq` | scalar; `(n_freq,)` for a multi-frequency array | Center frequency in Hz, finite and >= 0, or NaN; 0 or NaN: no phase between the elements |
| `name` | str | Name of the antenna array object |

- **Inputs**: `e_theta`, `e_phi`, `azimuth_grid` and `elevation_grid` are mandatory; the others are optional (defaults:
  identity port weights, zero positions, 299792458 Hz). Real arrays are accepted for the complex keys. Unknown keys
  raise `ValueError` unless `strict` is `False` (argument of the call or key of the dict; see [General usage
  notes](python_api.html#sec-general-usage-notes))
- **Empty keys**: all functions give the same results for an empty `element_pos` and empty port weights as for zeros
  and identity, except the IRS array of [channel.irs](channel-generators.md#channel.irs), whose port weights hold the IRS weights and must be given

---
<a id="apply_port_weights"></a>
## apply_port_weights
Apply the port weights of an antenna array: one pattern per port

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#apply_port_weights) · [MATLAB](../mex/antennas-transducers-and-patterns.md#apply_port_weights)

- Combines the elements of an array into one pattern per port, for beamforming and to speed up MIMO channel computation
- Each port pattern is the weighted sum of the element fields from the section overview, evaluated on the output grid
  and including the phase of each element position
- The result has one element per port and identity port weights; its elements are at the origin, or at the centers
  of their ports with `center_ports`

### Usage:
```python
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
arrayant_out = quadriga_lib.arrayant.apply_port_weights( arrayant, center_ports=True )
```

### Inputs:
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array; with more than one
  entry, each `center_freq` > 0
- **`freq_new`** — Output frequencies in Hz, positive and finite; a 3D input has one pattern, so that only the phase of
  the element positions follows `freq_new`, and a scalar is stored as its `center_freq` (finite and >= 0, or NaN; 0 or
  NaN: no phase); scalar or `(n_freq_new,)`; default: `None` (the `center_freq` of the entries, one output per entry)
- **`azimuth_grid_new`** — Output azimuth grid in rad; `(n_azimuth_out,)`; default: `None` (the input grid)
- **`elevation_grid_new`** — Output elevation grid in rad; `(n_elevation_out,)`; default: `None` (the input grid)
- **`propagation_speed`** — Wave propagation speed $c$ in m/s, positive and finite; the default is the speed of light
  for radio waves, use about 343 for acoustic arrays (e.g. from [generate_speaker](#generate_speaker)); default: 299792458.0
- **`center_ports`** — If `True`, places each port $p$ at the power-weighted center of its elements,
  $\sum_i \lvert w_{i,p} \rvert^2 x_i / \sum_i \lvert w_{i,p} \rvert^2$, with the phase referenced there; a port with
  zero weights stays at the origin; 4D input: with $\lvert w_{i,p} \rvert^2$ averaged over the entries, one position for
  all output frequencies. A plane-wave channel is unchanged, and the slower phase over angle makes interpolation of
  coupled sub-arrays more accurate; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`arrayant_out`** — Arrayant dict with `n_ports` elements, each holding the pattern of that port; `name` is kept,
  `center_freq` is the output frequency; 3D pattern arrays for one output frequency, otherwise 4D with one entry per
  output frequency

### Notes:
- **Frequency interpolation** (4D input or several output frequencies): the fields are interpolated over frequency as in
  [interpolate_pattern](#interpolate_pattern), the port weights spherically between the two entries that bracket the output frequency.
  Output frequencies outside the entries take the nearest entry. The position phase uses the output frequency

### See also:
- [generate_antenna](#generate_antenna) (creates arrays with port weights)
- [interpolate_pattern](#interpolate_pattern) (evaluates the element patterns without the port weights)
- [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth) (work per element, so they measure the port patterns of the result)
- [rotate_pattern](#rotate_pattern) (turns the combined pattern)

---
<a id="calc_aperture"></a>
## calc_aperture
Size of an antenna array in m in its horizontal and vertical dimension

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#calc_aperture) · [MATLAB](../mex/antennas-transducers-and-patterns.md#calc_aperture)

- The span of the element positions between the outer element centres: `D_h` along the local y-axis, `D_v` along the
  local z-axis; a single element gives 0
- The array size of TR 38.901 eq. (7.6-8), from which [init_link_states](network-layouts-and-mobility.md#init_link_states) sets the number of rays of the `_LB`
  methods

### Usage:
```python
size_m = quadriga_lib.arrayant.calc_aperture( arrayant, *, strict )
```

### Inputs:
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`size_m`** — `[D_h, D_v]` in m; `(2,)`, 4D input `(2, n_freq)`

### Example:
```python
bs = qd.arrayant.generate_antenna("3gpp", 10.0, center_freq=3.5e9, panel=[4, 4])

# 4 x 4 elements at lambda / 2: 1.5 lambda in both dimensions
size_m = qd.arrayant.calc_aperture(bs)
```

### See also:
- [generate_antenna](#generate_antenna) (arrays with element positions)
- [init_link_states](network-layouts-and-mobility.md#init_link_states) (number of rays from the bandwidth and the BS array)

---
<a id="calc_beamwidth"></a>
## calc_beamwidth
Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#calc_beamwidth) · [MATLAB](../mex/antennas-transducers-and-patterns.md#calc_beamwidth)

- Measures the width of the main lobe of each element in azimuth and elevation at a threshold below its peak, and the
  direction of the peak
- Calculated per element, not per port: the port weights are ignored

### Usage:
```python
beamwidth_az_deg, beamwidth_el_deg, az_point_ang_deg, el_point_ang_deg = \
    quadriga_lib.arrayant.calc_beamwidth( arrayant, *, i_element, threshold_dB, strict )
```

### Inputs:
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array; only the
  pattern arrays and the grids are needed
- **`i_element`** — Element indices, 0-based, duplicates allowed; `(n_out,)`; default: `None` (all elements)
- **`threshold_dB`** — Threshold below the peak in dB, positive and finite; use 3 for widths defined at 3 dB, as in
  TR 38.901, and 6 for the coverage angle of loudspeakers between the -6 dB points; default: 3.010299956639812 (half
  power, $10 \log_{10} 2$)
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`beamwidth_az_deg`** — Azimuth beamwidth in degrees; `(n_out,)`, 4D input `(n_out, n_freq)`
- **`beamwidth_el_deg`** — Elevation beamwidth in degrees; same shape
- **`az_point_ang_deg`** — Azimuth pointing angle of the main beam in degrees; same shape
- **`el_point_ang_deg`** — Elevation pointing angle of the main beam in degrees; same shape

### Notes:
- **Main lobe**: starting at the maximum, the search goes outward until the power drops below the threshold; side lobes
  above the threshold are not included
- **Resolution**: the cuts are interpolated as in [interpolate_pattern](#interpolate_pattern), about 100 times finer than the sampling grid
- **Azimuth cut**: at the elevation of the maximum, circular across ±180° when the grid covers the full circle; 360°
  when the whole cut is above the threshold (e.g. omni patterns or a beam pointing to a pole, where the cut is a point).
  The width is the difference in azimuth, about 1/cos(elevation) times the angle across the beam; the two cuts are not
  the principal cuts of a rolled beam
- **Elevation cut**: along the great circle through the maximum, so a lobe can extend across the poles (requires samples
  at ±90°); the result is at most 180°

### See also:
- [calc_directivity](#calc_directivity) (directivity in dBi of the elements)
- [apply_port_weights](#apply_port_weights) (combines the elements into ports, to measure the beams of the ports)
- [generate_antenna](#generate_antenna) (creates elements with a given beamwidth)

---
<a id="calc_directivity"></a>
## calc_directivity
Calculate the directivity in dBi of the elements of an antenna array

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#calc_directivity) · [MATLAB](../mex/antennas-transducers-and-patterns.md#calc_directivity)

- Measures how strongly an element concentrates its power: $D = 10 \log_{10}(P_\mathrm{max} / \bar{P})$ with the peak
  radiation intensity $P_\mathrm{max}$ and its mean $\bar{P}$ over the sphere; an isotropic radiator has 0 dBi
- Calculated per element, not per port: the port weights are ignored

### Usage:
```python
directivity_dBi = quadriga_lib.arrayant.calc_directivity( arrayant, *, i_element, strict )
```

### Inputs:
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array; only the
  pattern arrays and the grids are needed
- **`i_element`** — Element indices, 0-based, duplicates allowed; `(n_out,)`; default: `None` (all elements)
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`directivity_dBi`** — Directivity in dBi; `(n_out,)`, 4D input `(n_out, n_freq)`

### Notes:
- **Scale**: the result does not depend on the scale of the pattern; an element whose pattern is zero everywhere gives 0
  dBi
- **Partial grids**: directions outside the grid take the values of the nearest grid edge; use a full-sphere grid for
  the directivity of the antenna

### See also:
- [calc_beamwidth](#calc_beamwidth) (beamwidth and pointing angles of the elements)
- [apply_port_weights](#apply_port_weights) (combines the elements into ports, to measure the directivity of the ports)

---
<a id="copy_element"></a>
## copy_element
Copy a single element of an antenna array to one or more destination slots

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#copy_element) · [MATLAB](../mex/antennas-transducers-and-patterns.md#copy_element)

- Copies the pattern and the position of an element, e.g. to build an array from a single element; the port weights of
  existing elements do not change
- A destination beyond the last element enlarges the array. Each added element gets its own new port with weight 1;
  added elements that are not a destination have a zero pattern and position

### Usage:
```python
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, i_source, i_target, *, strict )

# Copy element 0 to position 1
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, 0, 1 )

# Copy element 0 to several positions
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, 0, [2, 3] )

# Pairwise copy — i_source and i_target must have equal length
arrayant_out = quadriga_lib.arrayant.copy_element( arrayant, [0, 1], [2, 3] )
```

### Inputs:
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array; the same copy
  is made at every frequency
- **`i_source`** — Index of the element to copy, 0-based, below `n_elements`; int, or list or array `(n_copy,)` for
  pairwise copies from `i_source[k]` to `i_target[k]`
- **`i_target`** — Destination indices, 0-based, not empty; int, or list or array `(n_copy,)`; a single `i_source` is
  copied to each of them, several need the same length
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`arrayant_out`** — Arrayant dict with the copies, in the form of `arrayant` (3D or 4D)

### See also:
- [join_arrays](#join_arrays) (joins two arrays)
- [generate_antenna](#generate_antenna) (creates the element to copy)
- [rotate_pattern](#rotate_pattern) (turns single copies, through `i_element`)

---
<a id="export_pattern_obj"></a>
## export_pattern_obj
Export antenna pattern geometry to a Wavefront OBJ file for 3D visualization

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#export_pattern_obj) · [MATLAB](../mex/antennas-transducers-and-patterns.md#export_pattern_obj)

- Writes the power pattern of each element as a colored 3D surface, one object per element, placed at its position in
  `element_pos`
- The distance of the surface from the element is linear in the level in dB: `object_radius` at the peak over all
  exported elements, 0 at `directivity_range_dB` below it. The color shows the same level

### Usage:
```python
quadriga_lib.arrayant.export_pattern_obj( fn, arrayant, *, directivity_range_dB, colormap, object_radius, \
    icosphere_n_div, i_element, i_freq, strict )
```

### Inputs:
- **`fn`** — Output OBJ file name, must end in `.obj`; the colormap is written to a `.mtl` file of the same name;
  existing files are overwritten
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array; the exported
  elements must have finite field values and must not be zero in all directions
- **`directivity_range_dB`** — Range of the plot below the peak in dB, finite and not 0; the sign is ignored; default:
  30.0
- **`colormap`** — Colormap name: `jet`, `parula`, `winter`, `hot`, `turbo`, `copper`, `spring`, `cool`, `gray`,
  `autumn` or `summer`; default: `jet`
- **`object_radius`** — Radius of the surface at the peak in m, positive and finite; default: 1.0
- **`icosphere_n_div`** — Subdivisions of the [icosphere](site-specific-simulation-tools.md#icosphere) that carries the surface; higher = finer mesh with $20 n^2$
  faces; default: 4
- **`i_element`** — Element indices to export, 0-based; list or array of int; default: `None` (all elements)
- **`i_freq`** — Frequency entry of a 4D input to export, 0-based, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### See also:
- [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth) (the same pattern as numbers)
- [export_channel_obj](channel-data-and-processing.md#export_channel_obj) (exports propagation paths to an OBJ file)

---
<a id="generate_antenna"></a>
## generate_antenna
Generate an antenna array of a given type

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#generate_antenna) · [MATLAB](../mex/antennas-transducers-and-patterns.md#generate_antenna)

- Creates every built-in antenna: single elements, uniform linear arrays, 3GPP TR 38.901 panel arrays, and the
  handheld UT and CPE devices; [generate_irs](#generate_irs) creates reflecting surfaces. `type` selects the antenna; the other
  inputs set its parameters
- The result holds one pattern per element, the element positions and the port weights. Ports stay separate from the
  elements unless `apply_weights` is set; [apply_port_weights](#apply_port_weights) combines them later
- Panel inputs use the TR notation: `P` polarizations, `M` rows, `N` columns, `Mg` and `Ng` panels, and `M_P`, `N_P`
  ports per panel and polarization
- Tuple inputs may be partial: entries left off at the end or set to NaN (0 in `panel`, `pol`, `ports`) take their
  default, e.g. `panel=[4, 8]` is one panel of 4 rows and 8 columns; in `steer`, NaN disables a beam
- An input that the selected type does not take raises an error (except `strict`)

### Usage:
```python
# iso, xpol, dipole, half-wave-dipole
ant = quadriga_lib.arrayant.generate_antenna( type, res, *, center_freq )

# Custom-shape element
ant = quadriga_lib.arrayant.generate_antenna( 'custom', res, *, center_freq, element )

# Uniform linear array (isotropic element) and TR 38.901 panel array
ant = quadriga_lib.arrayant.generate_antenna( 'ula', res, *, center_freq, panel, spacing, pol, ports, steer, \
    pattern, apply_weights, strict )
ant = quadriga_lib.arrayant.generate_antenna( '3GPP', res, *, center_freq, element, panel, spacing, pol, ports, \
    steer, pattern, apply_weights, strict )

# Handheld UT and CPE
ant = quadriga_lib.arrayant.generate_antenna( '3GPP-UT', res, *, center_freq, element, pol, device_size, \
    locations, grip, pattern, strict )
```

### Inputs:
- **`type`** — Antenna type; str:
   | `type`                       | Antenna                                                                    | Inputs besides `res`, `center_freq`                                                |
   | ---------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
   | `iso` (or `omni`)            | Isotropic element, vertical polarization                                   | none                                                                               |
   | `xpol`                       | Two isotropic elements, vertical and horizontal polarization               | none                                                                               |
   | `dipole` (or `short-dipole`) | Short dipole, vertical polarization                                        | none                                                                               |
   | `half-wave-dipole`           | Half-wave dipole, vertical polarization                                    | none                                                                               |
   | `custom`                     | One element with given beamwidths, peak gain equal to its directivity      | `element`                                                                          |
   | `ula`                        | Uniform linear array of isotropic elements                                 | `panel`, `spacing`, `pol`, `ports`, `steer`, `pattern`, `apply_weights`            |
   | `3GPP` (or `3gpp`)           | Panel array of 3GPP TR 38.901 clause 7.3                                   | `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `pattern`, `apply_weights` |
   | `3GPP-UT` (or `3gpp-ut`)     | Handheld UT of 3GPP TR 38.901 clause 7.3                                   | `element`, `pol`, `device_size`, `locations`, `grip`, `pattern`                    |
   | `3GPP-CPE` (or `3gpp-cpe`)   | CPE of 3GPP TR 38.901 clause 7.3                                           | `element`, `pol`, `device_size`, `locations`, `pattern`                            |
- **`res`** — Antenna pattern sampling grid resolution in degrees; 0.1 to 90; the grid has `floor(360 / res)` azimuth
  and `floor(180 / res)` elevation steps; NaN or <= 0: the default; ignored if `pattern` is given; default: 10 for
  `iso` and `xpol`, 1 otherwise
- **`center_freq`** — Center frequency in Hz; positive and finite; NaN: the default; default: 299792458 (wavelength 1 m)
- **`element`** — Element parameters per type; default: `None` (the defaults below):
  - `custom` `[az_3dB, el_3dB, floor_dB]`: half-power beamwidths in degrees (> 0, Inf: no taper); floor of the power
    pattern as a positive attenuation in dB below the peak (10: 10 dB below the peak; Inf: no floor); default
    `[90, 90, Inf]`
  - `3GPP` `[phi_3dB, theta_3dB, SLA_V, A_max, G_max]` of TR 38.901 Table 7.3-1: beamwidths in degrees (> 0, Inf: no
    taper); SLA_V and A_max as positive attenuations in dB below the peak, as in the TR (>= 0, Inf: no limit); G_max in
    dBi (finite or NaN); default `[65, 65, 30, 30, 8]`; not together with `pattern`
  - `3GPP-UT`: the same tuple, default `[125, 125, 22.5, 22.5, 5.3]` (Table 7.3-2); `3GPP-CPE`: default
    `[90, 90, 25, 25, 5]`; `[Inf, Inf, NaN, NaN, 0]` is isotropic
- **`panel`** — `[M, N, Mg, Ng]`: elements per column, columns per panel, panels per column, panels per row; int or
  `(n,)` of int; at most 1e7 elements per polarization (`ula`: `panel=8` is a vertical column, `[1, 8]` a horizontal
  row); default: `None` (1)
- **`spacing`** — `[d_V, d_H, d_gV, d_gH]` in wavelengths: vertical and horizontal element spacing, vertical and
  horizontal panel spacing (center to center); finite and >= 0 (0 places elements or panels at the same position);
  default: `None` (`[0.5, d_V, M·d_V, N·d_H]`)
- **`pol`** — `[polarization, model]`. Polarization: 1 = one element (ζ = 0°, vertical), 2 = two elements (ζ = 0° and
  90°), 3 = two elements (ζ = +45° and -45°). Model of TR 38.901 clause 7.3.2: 1 = the element pattern is turned by ζ
  about its boresight (Model-1, eq. 7.3-3), 2 = the power pattern is kept and the field is split by ζ (Model-2, eq.
  7.3-4, 7.3-5); int or `(n,)` of int; default: `None` (`[1, 1]`; for `3GPP-UT` with polarization 2 or 3 the default
  model is 2, which gives the reference fields of the handheld model, eq. 7.3-6)
- **`ports`** — `[M_P, N_P]`: ports (transceiver units, TXRUs) per column and per row of a panel and polarization; int
  or `(n,)` of int; must divide `M` and `N`; default: `None` (`[M, N]`, one port per element)
- **`steer`** — Beams of the sub-arrays, one `[tilt, pan, gain]` per row: azimuth `pan` and elevation `-tilt` in
  degrees, -90 to 90; gain in dB, -300 to 300, scales the port weights (0: unit power). `(n_beams, 1..3)` (a 1D input is
  one row): all panels get all beams; `(n_beams, 1..3, Mg·Ng)`: one slice per panel (order `mg`, `ng`). Omitted columns:
  0; NaN in a row disables the beam. A non-zero tilt needs `M_P < M`, a non-zero pan `N_P < N`; default: `None` (one
  beam `[0, 0, 0]`)
- **`device_size`** — `[X, Y, Z]` in m (depth, width, height); `(n,)`; NaN or left off: the default; `3GPP-UT`
  `[0.15, 0.07, 0]` with X, Y > 0 and Z = 0, `3GPP-CPE` `[0, 0.2, 0.2]` with X = 0 and Y, Z >= 0; default: `None`
- **`locations`** — TR location labels (`3GPP-UT` 1 to 8, `3GPP-CPE` 1 to 9), not array indices; any order, repeats
  allowed; `(n,)` of int; default: `None` (all)
- **`grip`** — Grip of a handheld UT (`3GPP-UT`, TR 38.901 clause 7.6.14.2): 0 = none, 1 = one hand, 2 = dual hand,
  3 = head and one hand; a code, not an index; int; default: 0
- **`pattern`** — Element dict (keys as the output) to use instead of the default element: its field patterns
  (`e_theta`, `e_phi` with their grids) are copied to every element position; its
  `element_pos`, port weights and `center_freq` are not used, the generator sets them; a one-element pattern gets the
  polarizations of `pol`, one with several elements is a polarization set used as given and needs `pol` `[1, 1]`; for
  `3GPP-UT`, a pattern on an irregular grid is first resampled to a regular one; default: `None` or an empty dict (the
  element of the type)
- **`apply_weights`** — If `True`, combine each port into one pattern at its sub-array center, without the ports of
  disabled beams; needs no memory for the element patterns; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `pattern`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Output:
- **`ant`** — Arrayant dict, keys in [arrayant](#arrayant); panel arrays have `P·M·N·Mg·Ng` elements and
  `P·M_P·N_P·n_beams·Mg·Ng` ports (`ula`, `3GPP`); with `apply_weights`, one element per active port

### Example:
```python
import numpy as np
import quadriga_lib as qd
# Two 28 GHz panels with 3 and 2 beams [tilt, pan, gain], one port per panel, beam and polarization
panel0 = np.array([[0, -30, 0], [0, 0, 0], [0, 30, 0]])
panel1 = np.array([[10, -20, 0], [10, 20, -3], [np.nan, 0, 0]])
ant = qd.arrayant.generate_antenna( '3GPP', center_freq=28e9, panel=[8, 8, 1, 2], pol=[3, 2], ports=[1, 1],
    steer=np.stack([panel0, panel1], axis=2) )    # (beam, column, panel)
w = ant['port_weights'][:, 2*(1 + 3*1):][:, :2]   # both polarizations of beam 1 of panel 1
```

### Notes:
- **Element tuple** (`3GPP`, `3GPP-UT`, `3GPP-CPE`): entries left off at the end or set to NaN take their default, where
  `theta_3dB` defaults to `phi_3dB` and `A_max` to `SLA_V` (e.g. `3GPP` with `[90]` gives `[90, 90, 30, 30, 8]`);
  `G_max` left off takes the default of the type, NaN sets the peak gain to the directivity
- **Element and port order** (panel arrays): polarization fastest, then row `m` (upward along z), column `n` (along
  +y), panel row `mg`, panel column `ng`, centered on the origin; ports: polarization, then `m_p`, `n_p`, beam, `mg`,
  `ng`
- **Beams** (`ula`, `3GPP`): every sub-array has one port per beam and polarization, all on the same elements, as a
  feed network with switched beams. A panel with fewer beams has NaN rows in its slice. A disabled beam keeps its
  ports with zero weights; `apply_weights` leaves them out, and the other ports keep their order. Which ports are
  active and how they share the power is up to the caller
- **Sub-array weights** (`ula`, `3GPP`; TR 38.901 eq. 7.3-1, extended along y): a port feeds $K = M / M_P$ by
  $L = N / N_P$ elements. With tilt $\theta_t$, pan $\varphi_p$ and gain $g$, element $(k, l)$ gets

  $$w_{k,l} = \frac{10^{g/20}}{\sqrt{K L}} \exp\left( j 2\pi \left[ \left(k - \tfrac{K-1}{2}\right) d_V \sin\theta_t - \left(l - \tfrac{L-1}{2}\right) d_H \cos\theta_t \sin\varphi_p \right] \right)$$

  This steers the array factor to azimuth $\varphi_p$ and elevation $-\theta_t$: a positive tilt points the beam down, a
  positive pan toward +y. The element pattern can shift the peak of the port pattern slightly
- **Polarization** (TR 38.901 clause 7.3.2): `pol` 2 has the slants $\zeta = 0°$ and $90°$, `pol` 3 $\zeta = +45°$ and
  $-45°$, element 0 first. Model-1 turns the element by $\zeta$ about its boresight (eq. 7.3-3). Model-2 keeps the power
  pattern $A' = \lvert F_\theta \rvert^2 + \lvert F_\phi \rvert^2$ and sets $F_\theta = \sqrt{A'} \cos\zeta$,
  $F_\phi = \sqrt{A'} \sin\zeta$ (eq. 7.3-4, 7.3-5)
- **`3GPP-UT`** (TR 38.901 clause 7.3): `P` elements at each entry of `locations` (Fig. 7.3-2), polarization fastest.
  Each element is rolled about its boresight by 90° (45° for two field patterns: `pol` 2 or a two-element `pattern`)
  and turned to the bearing $\operatorname{atan2}(y, x)$ of its location (Tables A.6-1, A.6-2). `pol` 1 and 2 with
  their default model are the TR model (eq. 7.3-6 to 7.3-8), other values are extensions. For an element symmetric
  under a 180° roll (every `element` tuple), the other z'' direction of Fig. 7.3-7 is the same antenna with a negated
  port weight
- **Grip loss** (`3GPP-UT`, TR 38.901 clause 7.6.14.2): a hand or head next to the device attenuates the antenna at
  each location by the power loss L of Table 7.6.14.2-2 for the grip and the band of `center_freq`: below 1 GHz (only
  locations 4 and 8, the two-antenna device of the TR; one of them or repeats are an extension), 1 to 8.4 GHz, or 14.5
  to 15.5 GHz, limits included. Other frequencies and, below 1 GHz, other locations raise an error. Both field
  components of each element at a location are scaled by $10^{-L/20}$, so the gain drops by L, while directivity,
  positions and port weights stay. The default `center_freq` (299792458 Hz, also for NaN) is below 1 GHz. An array
  holds the loss of its own `center_freq`; in a layout, [set_antenna](network-layouts-and-mobility.md#set_antenna) with `grip` generates one array per band. The
  device orientation of a grip is set separately; [set_grip](network-layouts-and-mobility.md#set_grip) draws the grips of a layout and sets both
- **`3GPP-CPE`**: `P` elements at each entry of `locations` (Fig. 7.3-6 seen from the front, in the y-z plane), facing
  +x. TR 38.901 defines no CPE element; the default is the UE element of TR 38.803 Table 5.2.3.3-1

### See also:
- [generate_irs](#generate_irs) (reflecting surface with its codebook)
- [apply_port_weights](#apply_port_weights) (combines the ports into patterns)
- [rotate_pattern](#rotate_pattern) (turns an antenna)
- [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth) (check the generated patterns)
- [qdant_write](#qdant_write) (stores the antenna in a file)

---
<a id="generate_irs"></a>
## generate_irs
Generate a passive reflecting surface (IRS) with a codebook

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#generate_irs) · [MATLAB](../mex/antennas-transducers-and-patterns.md#generate_irs)

- Column i of the port weights is the codebook entry `i_irs=i` of [channel.irs](channel-generators.md#channel.irs); it reflects between one Tx and
  one Rx position or direction. An end with one position or direction uses it for all entries
- Each end, Tx and Rx, is given in one of two ways, which can be mixed:
  - `tx_pos`, `rx_pos`: position in global coordinates (spherical wave, also in the near field), with `irs_pos` and
    `irs_orientation` as in [channel.irs](channel-generators.md#channel.irs)
  - `steer_tx`, `steer_rx`: direction in the local frame of the IRS, broadside +x (plane wave)
- The weights are reflection coefficients, not a feed network. With the gain $g$ in dB, element $k$ at the local position
  $\mathbf{r}_k$ gets

  $$w_k = 10^{g/20} \, e^{j(\varphi_{tx,k} + \varphi_{rx,k})}, \quad \varphi_k = \tfrac{2\pi}{\lambda} \left( \lvert \mathbf{p} - \mathbf{r}_k \rvert - \lvert \mathbf{p} \rvert \right) \;\text{or}\; \varphi_k = -\tfrac{2\pi}{\lambda} \, \mathbf{r}_k \cdot \mathbf{u}$$

  for an end at the local position $\mathbf{p}$ or in the direction $\mathbf{u}$. This aligns the propagation phases of the
  path pair at `center_freq`, but not sign changes of the polarization coupling across the surface (possible in the near
  field); 0 dB is $\lvert w_k \rvert = 1$, no loss at the element

### Usage:
```python
irs = quadriga_lib.arrayant.generate_irs( *, res, center_freq, element, panel, spacing, pol, tx_pos, rx_pos, \
    irs_pos, irs_orientation, gain, steer_tx, steer_rx )
```

### Inputs:
- **`res`** — Pattern grid resolution in degrees, as in [generate_antenna](#generate_antenna); NaN or <= 0: the default; default: 5
- **`element`** — Element as for type `custom` of [generate_antenna](#generate_antenna); default: `None` (`[120, 120, Inf]`);
  the peak gain is limited by the cell area (Notes)
- **`center_freq`**, **`panel`**, **`spacing`**, **`pol`** — As for type `3GPP` of [generate_antenna](#generate_antenna), but `d_V` and
  `d_H` must be > 0
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m, finite; `(3, n_codebook)` or `(3,)`; for an NLOS path the bounce
  next to the IRS (Notes); default: `None`
- **`irs_pos`**, **`irs_orientation`** — IRS position in m and orientation, Euler angles (bank, tilt, heading) in rad;
  finite; `(3,)`; required with `tx_pos` or `rx_pos`, otherwise not allowed; default: `None`
- **`gain`** — Reflection gain in dB, -300 to 300, applied once per reflection; negative: loss; scalar or
  `(n_codebook,)`; default: `None` (0)
- **`steer_tx`**, **`steer_rx`** — Directions toward the Tx and the Rx instead of their positions, `[tilt, pan]` per row as
  in `steer` of [generate_antenna](#generate_antenna) (azimuth `pan`, elevation `-tilt`, in degrees, -90 to 90); `(n_codebook, 2)` or
  `(2,)`; one column: pan 0; default: `None`

### Output:
- **`irs`** — Arrayant dict (keys in [arrayant](#arrayant)) with `P·M·N·Mg·Ng` elements and port weights
  `(n_elements, n_codebook)`; the polarizations at a position have the same weight

### Example:
```python
import quadriga_lib as qd
# 32 x 32 elements at 28 GHz, one Tx and two Rx positions, 1 dB reflection loss
irs = qd.arrayant.generate_irs( center_freq=28e9, panel=[32, 32], tx_pos=[40, 10, 10],
    rx_pos=[[12, 13], [-4, -3], [1.5, 1.5]], irs_pos=[10, -5, 3], irs_orientation=[0, 0, 0.6], gain=-1 )
```

### Notes:
- **NLOS paths**: the wave seen by the IRS comes from the bounce next to it: pass the last-bounce position of segment 1
  as `tx_pos` and the first-bounce position of segment 2 as `rx_pos`
- **Use**: only as the IRS array of [channel.irs](channel-generators.md#channel.irs). The weights do not split a port power, so a Tx or Rx antenna with
  these weights has too much gain
- **Element gain**: the peak gain is the directivity of the element, but at most that of its cell, $4\pi \, a_V a_H$
  with the cell size `a_V` by `a_H` in wavelengths: `d_V` by `d_H`, or for overlapping or interleaved panels the
  covered area divided by the number of element positions (duplicates count), the same for all elements. The default
  element is capped up to about 0.53 by 0.53. With capped elements, the surface at 0 dB and normal incidence reflects
  each polarization of its elements like a metal plate of the covered area; larger cells reflect less. Other angles
  follow the element pattern: with the default element, the specular reflection stays within the projected area up to
  about 60° and exceeds it towards grazing, with wide elements or a floor earlier. Mutual coupling is not modelled; a
  positive `gain` is an active surface
- **Grid**: the patterns are smooth, so 5° is enough; very large surfaces of wide elements can use 10°

### See also:
- [channel.irs](channel-generators.md#channel.irs) (channels over the IRS)
- [generate_antenna](#generate_antenna) (Tx and Rx antennas)

---
<a id="generate_speaker"></a>
## generate_speaker
Generate a parametric frequency-dependent loudspeaker directivity model

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#generate_speaker) · [MATLAB](../mex/antennas-transducers-and-patterns.md#generate_speaker)

- Creates a multi-frequency arrayant with a single element at the origin, one frequency entry per value of
  `center_freq`. Its real-valued pattern in `e_theta` is the product of the driver directivity, the enclosure
  radiation and the bandpass frequency response; a negative value is a 180° phase inversion (piston side lobes, dipole
  rear)
- Multi-driver systems (e.g. two-way) are built by calling this function per driver and combining the results with
  [join_arrays](#join_arrays) and the key `element_pos`; the crossover follows from the overlapping bandpass responses

### Usage:
```python
speaker = quadriga_lib.arrayant.generate_speaker( driver_type, *, radius, lower_cutoff, upper_cutoff, \
    lower_rolloff_slope_dB, upper_rolloff_slope_dB, sensitivity_dB, radiation_type, hor_coverage_deg, \
    ver_coverage_deg, horn_control_freq, baffle_width, baffle_height, center_freq, angular_resolution_deg )
```

### Inputs:
- **`driver_type`** — Driver directivity model: `piston` (circular piston in a baffle, narrows with increasing
  frequency), `horn` (set coverage, toward omni at low frequencies) or `omni` (independent of frequency); default:
  `piston`
- **`radius`** — Effective radiating radius in m, > 0; cone or dome radius for `piston`, mouth radius for `horn`;
  default: 0.05
- **`lower_cutoff`** — Lower -3 dB frequency of the bandpass in Hz, > 0; default: 80
- **`upper_cutoff`** — Upper -3 dB frequency of the bandpass in Hz, larger than `lower_cutoff`; default: 12000
- **`lower_rolloff_slope_dB`** — Low-frequency rolloff in dB per octave, > 0; 12 is a second-order Butterworth filter;
  default: 12
- **`upper_rolloff_slope_dB`** — High-frequency rolloff in dB per octave, > 0; default: 12
- **`sensitivity_dB`** — On-axis sensitivity in dB SPL at 1 W and 1 m, finite; 85 dB gives unity amplitude; default: 85
- **`radiation_type`** — Enclosure radiation model: `monopole` (no change), `hemisphere` (sealed box with baffle-step
  transition), `dipole` (figure-8, rear hemisphere inverted) or `cardioid`; default: `hemisphere`
- **`hor_coverage_deg`** — `horn`: horizontal coverage in degrees, below 180, between the -6 dB points at full pattern
  control; NaN or <= 0: 90°; default: NaN
- **`ver_coverage_deg`** — `horn`: vertical coverage in degrees, below 180, as above; NaN or <= 0: 60°; default: NaN
- **`horn_control_freq`** — `horn`: frequency in Hz above which the horn controls its pattern; NaN or <= 0:
  $c / (2\pi a)$ with the speed of sound $c$ and $a$ = `radius`; default: NaN
- **`baffle_width`** — Baffle width in m, > 0; used by `hemisphere`; default: 0.15
- **`baffle_height`** — Baffle height in m, > 0; used by `hemisphere`; default: 0.25
- **`center_freq`** — Frequency samples in Hz, positive and finite; `(n_freq,)`; default: `None` (third-octave bands
  `1000 · 2^(n/3)` Hz, those enclosing the cutoffs plus one more on each side, limited to 20 to 20000 Hz)
- **`angular_resolution_deg`** — Resolution of the azimuth and elevation grid in degrees; 0.1 to 90; a value r gives
  `floor(360 / r)` azimuth and `floor(180 / r)` elevation steps; default: 5

### Output:
- **`speaker`** — Arrayant dict ([arrayant](#arrayant)) with pattern arrays `(n_elevation, n_azimuth, 1, n_freq)` and
  `center_freq` `(n_freq,)`; for `n_freq = 1` the pattern arrays are 3D and `center_freq` is a float

### Notes:
- **Frequency response**: a Butterworth-style bandpass, -3 dB at the cutoffs, scaled by the sensitivity $S$ =
  `sensitivity_dB` relative to 85 dB SPL:

  $$H(f) = \frac{10^{(S - 85) / 20}}{\sqrt{1 + (f_l / f)^{2 n_l}} \, \sqrt{1 + (f / f_u)^{2 n_u}}}$$

  with $f_l$ = `lower_cutoff`, $f_u$ = `upper_cutoff` and $n_l$, $n_u$ the rolloff slopes in dB per octave divided by 6
- **Driver directivity** $D$, with the angle $\alpha$ from the forward axis +x ($\cos\alpha = \cos\theta \cos\phi$), the
  wavenumber $k = 2\pi f / c$, the speed of sound $c$ = 343 m/s and $a$ = `radius`:
  - `piston`: $D = 2 J_1(x) / x$ with $x = k a \sin\alpha$, rotationally symmetric about +x
  - `horn`: $D = 1 - b + b \cos^{m_h}\phi \, \cos^{m_v}\theta$ in the front half ($\lvert\phi\rvert < 90°$) and
    $D = 1 - b$ behind it, with $b = f^2 / (f^2 + f_c^2)$ and $f_c$ = `horn_control_freq`. The exponents follow from the
    coverage angle $\Theta$ by $\cos^m(\Theta / 2) = 1/2$
  - `omni`: $D = 1$
- **Enclosure radiation** $R$:
  - `monopole`: $R = 1$
  - `hemisphere`: $R = 1 - b + b (1 + \cos\alpha) / 2$ with $b = f^2 / (f^2 + f_b^2)$ and the baffle-step frequency
    $f_b = c / (\pi \sqrt{W H})$, $W$ = `baffle_width`, $H$ = `baffle_height`; omnidirectional at low and cardioid-like
    at high frequencies
  - `dipole`: $R = \cos\alpha$, negative in the rear hemisphere
  - `cardioid`: $R = (1 + \cos\alpha) / 2$

### See also:
- [join_arrays](#join_arrays) (builds multi-driver systems)
- [interpolate_pattern](#interpolate_pattern) (evaluates the model at any direction and frequency)
- [calc_beamwidth](#calc_beamwidth) (measures the coverage angle, with `threshold_dB = 6`)
- [qdant_write](#qdant_write) (stores the model in a file)

---
<a id="interpolate_pattern"></a>
## interpolate_pattern
Interpolate the polarimetric field pattern of an antenna array at given azimuth and elevation angles

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#interpolate_pattern) · [MATLAB](../mex/antennas-transducers-and-patterns.md#interpolate_pattern)

- Returns the complex e-theta (vertical) and e-phi (horizontal) field of the selected elements for directions in the
  global coordinate system (GCS), with the orientation of the array and the resulting polarization rotation applied
- Between the samples of the pattern, amplitude and phase are interpolated separately (spherical interpolation)
- Multi-frequency mode (4D pattern arrays, or target frequencies given): the two entries whose center frequencies
  bracket each target frequency are interpolated and blended

### Usage:
```python
# Single-frequency mode
V, H = quadriga_lib.arrayant.interpolate_pattern( arrayant, azimuth, elevation, *, i_element, orientation, \
    element_pos, use_kernel, strict )

# Single-frequency mode with the projected distance and the local angles
V, H, dist, azimuth_loc, elevation_loc, gamma = quadriga_lib.arrayant.interpolate_pattern( arrayant, azimuth, \
    elevation, ..., dist=True, local_angles=True )

# Multi-frequency mode
V, H = quadriga_lib.arrayant.interpolate_pattern( arrayant, azimuth, elevation, ..., freq_new=freqs )
```

### Inputs:
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array; entries need
  not be sorted by frequency; with more than one entry, each `center_freq` > 0
- **`azimuth`** — Azimuth angles in GCS in rad; one row: the same angles for all outputs (planar wave), `n_out` rows:
  one angle per output (spherical wave); `(1, n_ang)` or `(n_out, n_ang)`; a 1D array of length n is read as `(n, 1)`:
  one angle per output, `n = n_out`
- **`elevation`** — Elevation angles in GCS in rad; same shape as `azimuth`
- **`i_element`** — Element indices, 0-based, duplicates allowed; `(n_out,)`; default: `None` (all elements in order,
  `n_out = n_elements`)
- **`orientation`** — Euler angles (bank, tilt, heading) of the array, for all outputs and angles, per output, per
  angle, or both, applied at all frequencies; `(3, 1)` or `(1, 3)`, `(3, n_out)`, `(3, 1, n_ang)` or
  `(3, n_out, n_ang)`; default: `None` (no rotation)
- **`element_pos`** — Element positions in local antenna coordinates, used for `dist`; multi-frequency mode: checked for
  its shape only, since no output depends on the positions; `(3, n_out)`, `(1, 3)` is one position; default: `None`
  (the positions of the selected elements)
- **`freq_new`** — Target frequencies in Hz, positive and finite; selects the multi-frequency mode, in which a 3D pattern
  is the same at every frequency; ascending or descending order is fastest; `(n_freq,)`; default: `None` (the
  `center_freq` of the entries in order)
- **`dist`** — Also return the projected distance, at extra time and memory; single-frequency mode only; default:
  `False`
- **`local_angles`** — Also return the local angles and the polarization rotation angle, at extra time and memory;
  single-frequency mode only; default: `False`
- **`fast_access`** — Require the pattern arrays to be float64 and Fortran-contiguous, so that they are read without a
  copy; raises otherwise. With `False`, such arrays are read without a copy as well and others are copied; default:
  `False`
- **`use_kernel`** — Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2 (raises if unavailable or if the pattern has more than
  $2^{31} - 1$ samples); other values raise; `int`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`V`** — e-theta (vertical) field, complex; `(n_out, n_ang)`, multi-frequency mode `(n_out, n_ang, n_freq)`
- **`H`** — e-phi (horizontal) field, complex; same shape as `V`
- **`dist`** — Distance of each element from the wavefront plane through the origin of the array; negative for elements
  closer to the source; `(n_out, n_ang)`; returned when `dist` is `True`
- **`azimuth_loc`** / **`elevation_loc`** — Azimuth and elevation in the local antenna frame; `(n_out, n_ang)`; returned
  when `local_angles` is `True`
- **`gamma`** — Polarization rotation angle from the global to the local frame; `(n_out, n_ang)`; returned when
  `local_angles` is `True`

### Notes:
- **Interpolation**: linear where neighboring samples have nearly opposite phases; the azimuth grid wraps around,
  elevations outside the grid take the values of the first or last grid row
- **Frequency interpolation** (multi-frequency mode): spherical interpolation of the complex values over frequency,
  linear where the two values have nearly opposite phases or one of them is zero. Target frequencies outside the range
  of the center frequencies take the nearest entry (no extrapolation). Consecutive target frequencies with the same
  bracketing entries reuse the spatial results
- **Angles**: not range-checked; values outside $[-\pi, \pi]$ and $[-\pi/2, \pi/2]$ denote the same direction; an
  elevation beyond $\pm\pi/2$ crosses the pole, so e-theta and e-phi have the opposite sign of the same direction given
  in range. NaN or infinite angles give NaN in all outputs of that angle and output, without an error. `azimuth` of
  shape `(1, 0)` or `(n_out, 0)` gives empty outputs; `np.array([])` raises `ValueError`
- **Poles**: on a pole of the local frame (a direction along the z-axis of the oriented array) the local azimuth is
  chosen so that the local and the global theta unit vectors agree: the polarization is not rotated there
- **Kernels**: GENERIC computes in double precision; AVX2 in single precision, with angle errors of up to about 2e-6
  rad, near a pole of the local frame about 2e-7 / d rad at a distance d (in rad). The field error follows from the
  angle error and the slope of the pattern: about 2e-6 of the peak for smooth patterns, up to 2e-4 within 1e-3 rad of
  a pole. Auto currently selects GENERIC

### See also:
- [apply_port_weights](#apply_port_weights) (patterns per port instead of per element)
- [rotate_pattern](#rotate_pattern) (applies an orientation to the stored patterns)
- [join_arrays](#join_arrays), [generate_speaker](#generate_speaker) (build multi-element, multi-frequency arrays)
- [channel.spherical](channel-generators.md#channel.spherical) (channel coefficients from the interpolated patterns)

---
<a id="join_arrays"></a>
## join_arrays
Join the elements of two antenna arrays into a new array

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#join_arrays) · [MATLAB](../mex/antennas-transducers-and-patterns.md#join_arrays)

- Combines two arrays with identical sampling grids, e.g. the drivers of a loudspeaker; `name` and `center_freq` are
  taken from the first array
- The ports stay separate: elements of the first array connect only to its ports, and likewise for the second:
   | Element \ Port        | P1…Pp1 (first) | Pp1+1…Pp1+p2 (second) |
   | --------------------- | :------------: | :-------------------: |
   | E1…En1 (first)        |    W1 block    |           0           |
   | En1+1…En1+n2 (second) |       0        |       W2 block        |

### Usage:
```python
arrayant_out = quadriga_lib.arrayant.join_arrays( arrayant1, arrayant2, *, strict )
```

### Inputs:
- **`arrayant1`** — First array; arrayant dict ([arrayant](#arrayant)), 3D or 4D (multi-frequency) pattern arrays; its
  elements come first in the output
- **`arrayant2`** — Second array with the same sampling grids; 4D input needs as many frequency entries as the first and
  matching `center_freq` values at each index
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`arrayant_out`** — New arrayant dict with `n_elem1 + n_elem2` elements and `n_ports1 + n_ports2` ports, in the form
  of the inputs (3D or 4D)

### See also:
- [copy_element](#copy_element) (duplicates an element within one array)
- [generate_speaker](#generate_speaker) (creates the driver models to join)
- [qdant_write](#qdant_write) (stores the joined model)

---
<a id="qdant_read"></a>
## qdant_read
Read arrayant objects from a QDANT file

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#qdant_read) · [MATLAB](../mex/antennas-transducers-and-patterns.md#qdant_read)

- Loads arrays from a file in the [QDANT format](../../formats/qdant.md). A file can hold several arrays, each with a
  numeric ID, e.g. one per frequency of a frequency-dependent model, where `center_freq` of each entry identifies the
  frequency

### Usage:
```python
# Read the entries in the layout (a frequency-dependent arrayant when the file holds several)
ant, layout = quadriga_lib.arrayant.qdant_read( fn )

# Read a single entry
ant, layout = quadriga_lib.arrayant.qdant_read( fn, ids )

# Read several entries (list of dicts)
ant_list, layout = quadriga_lib.arrayant.qdant_read( fn, [3, 1, 3] )
```

### Inputs:
- **`fn`** — Path to the QDANT file; must not be empty
- **`ids`** — 1-based ID of the entry to read (int), or a list or array of IDs, read in this order, duplicates allowed;
  an empty list returns an empty list; default: `None` (the entries listed in the layout, each once, in order of first
  appearance (column-major scan), or all entries if the file has no layout; several entries must then form a
  multi-frequency array, otherwise an error asks to pass `ids`)

### Outputs:
- **`ant`** — Arrayant dict ([arrayant](#arrayant)) with 3D pattern arrays for an int; a list of such dicts for a list or
  array; with `ids=None`, a 3D dict for one entry and a 4D multi-frequency dict for several
- **`layout`** — The file's layout matrix of entry IDs (0 = empty slot); int64

### Notes:
- **IDs**: the number used in the layout matrix and by [qdant_write](#qdant_write). A first entry without an `id` attribute (files
  from other tools) counts as ID 1
- **Errors**: an ID that is 0 or not in the file, and a missing, unreadable or malformed file, raise an error
- **Elements without data**: elements without pattern nodes read as zeros. A file whose element count is not backed by
  its data, or that exceeds the [reader limits](../../formats/qdant.md), raises an error

### See also:
- [qdant_write](#qdant_write) (writes such files; reading all entries is the inverse of writing a 4D dict)
- [generate_antenna](#generate_antenna), [generate_speaker](#generate_speaker) (create arrays without a file)

---
<a id="qdant_write"></a>
## qdant_write
Write arrayant data to a QDANT (XML) file

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#qdant_write) · [MATLAB](../mex/antennas-transducers-and-patterns.md#qdant_write)

- Stores an array in a file in the [QDANT format](../../formats/qdant.md). A file can hold several arrays with distinct IDs
  and a layout matrix that arranges them
- 4D pattern arrays store a frequency-dependent model in a new file, each entry holding the pattern at its `center_freq`

### Usage:
```python
# Single-frequency write
id_in_file = quadriga_lib.arrayant.qdant_write( fn, arrayant )
id_in_file = quadriga_lib.arrayant.qdant_write( fn, arrayant, id, *, layout, strict )

# Frequency-dependent write (4D patterns) — all entries written sequentially
quadriga_lib.arrayant.qdant_write( fn, arrayant )
```

### Inputs:
- **`fn`** — Output QDANT file name, must not be empty; an existing file is updated; 4D input: the file must not exist
  (raises `RuntimeError` and leaves the file unchanged)
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array, written with
  the sequential IDs `1, 2, ..., n_freq` and an `(n_freq, 1)` layout of these IDs
- **`id`** — Target ID in the file; an entry with this ID is replaced; 0 appends with `max_existing_id + 1` (an error
  when the file holds ID 4294967295), or 1 in a new file; ignored for 4D input; default: 0
- **`layout`** — Integer matrix of entry IDs that arranges the file; every value must be an ID in the file (0 is not
  accepted); ignored for 4D input; default: `None`, which replaces the layout in the file by a `(1, n)` row of all IDs
  in file order, so a custom layout must be passed again with every write that should keep it
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`id_in_file`** — ID assigned to the written antenna within the file; 0 for 4D input

### Notes:
- **Pattern accuracy**: the file has single-precision-equivalent accuracy relative to the element peak. Pattern
  magnitudes (in dB) and phases (in degrees) get the fewest decimals (0 to 6) that keep the error of each complex sample
  at or below 6e-8 times the peak amplitude of its element (over `e_theta` and `e_phi`). Samples near the peak are
  accurate to about 6e-8 of their own amplitude; the relative error grows by 10 per 20 dB below the peak (about 6e-4 at
  -80 dB, 6e-2 at -120 dB), while the absolute error stays below 6e-8 of the peak. An element at a low level is
  quantized relative to its own peak
- **Other values**: element positions and port weights (magnitude, phase) are written as the shortest text that reads
  back as the same float (at most 9 significant digits); sampling grids are rounded to 0.001 degree
- **Zeros**: all non-zero pattern samples are written, at any level; exact zeros are written as `-inf` dB. An element
  that is zero in both field components is written as an all `-inf` `e_theta_mag` node

### See also:
- [qdant_read](#qdant_read) (reads the file back)
- [generate_speaker](#generate_speaker) (typical source of frequency-dependent arrays)

---
<a id="rotate_pattern"></a>
## rotate_pattern
Rotate the patterns of an antenna array using Euler rotations

Also in: [C++](../cpp/antennas-transducers-and-patterns.md#rotate_pattern) · [MATLAB](../mex/antennas-transducers-and-patterns.md#rotate_pattern)

- Turns the patterns, the polarization and the element positions of an array, e.g. for a mechanical downtilt. The
  rotated pattern equals, at the grid points, what [interpolate_pattern](#interpolate_pattern) returns for the unrotated pattern with the
  same `orientation`
- Port weights, `center_freq` and `name` are kept

### Usage:
```python
arrayant_out = quadriga_lib.arrayant.rotate_pattern( arrayant, orientation, *, usage, i_element, strict )
```

### Inputs:
- **`arrayant`** — Arrayant dict ([arrayant](#arrayant)); 4D pattern arrays hold a multi-frequency array
- **`orientation`** — Euler angles (bank, tilt, heading) in rad, finite; a positive tilt turns the main beam down, as in
  3GPP TR 38.901; 3 elements
- **`usage`** — Rotation mode; default: 0. Modes 0 and 1 adjust the sampling grid of non-uniformly sampled patterns,
  which needs all elements: for such a pattern, a subset in `i_element` raises an error. 4D input never adjusts the
  grid, so that all entries keep the same grid: there 0 equals 3, and 1 equals 4. Element positions turn in all modes
  except 2. For scalar acoustic fields (pressure in the real part of `e_theta`), use 1 to avoid spurious polarization
  effects:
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

### Output:
- **`arrayant_out`** — Rotated arrayant dict, in the form of `arrayant` (3D or 4D)

### See also:
- [interpolate_pattern](#interpolate_pattern) (evaluates a pattern for an orientation without changing it)
- [calc_rotation_matrix](math-functions.md#calc_rotation_matrix) (rotation matrix of the orientation)
- [generate_antenna](#generate_antenna) (electrical tilt through the port weights)
- [join_arrays](#join_arrays) (joins arrays that are then rotated together)
