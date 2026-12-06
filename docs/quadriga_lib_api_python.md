---
title: "Python API Documentation for Quadriga-Lib v0.12.5"
author: "Stephan Jaeckel"
lang: en-US
---

<a id="sec-general-usage-notes"></a>
# General usage notes

- Each function has a 1-line short description, optional detailed notes, a Usage block, and Inputs/Outputs sections.
- `help(quadriga_lib.channel.tdl)` and Shift-Tab in Jupyter show the same documentation as plain text, after the signature line.
- The conventions and shared quantities of the C++ [Glossary](quadriga_lib_api_cpp.md#glossary) apply; the points below are specific to Python.
- `import quadriga_lib`; all functions live in its submodules `arrayant`, `channel`, `tools`, `RTtools`, `sos`, `gbsm` and `layout`, except `version` and `components`, which are at the top level. A name drops the prefix that would repeat its submodule (`arrayant_`, `channel_` and `get_channels_`, `sos_`, `gbsm_`, `layout_`): C++ `get_channels_spherical` is `quadriga_lib.channel.spherical`. The Usage line shows the full call, e.g. `quadriga_lib.tools.acdf(...)` or `quadriga_lib.version()`.
- Array shapes follow in backticks as numpy shapes, e.g. `(n_rx, n_tx, n_path)`; `(n,)` is a 1D array.
- Array inputs take numpy arrays in any memory order; lists, scalars and other numeric dtypes are converted (copied). Index and count arrays accept integer values of any numeric dtype (`1.0` is accepted); a negative, fractional or non-finite entry raises `ValueError`. A scalar count takes a Python `int`; other values raise `TypeError`. Outputs are numpy arrays: float64 for real values, complex128 for complex values; integer outputs have the dtype stated at the output.
- Complex data: complex values are complex arrays; `polmat` keeps the real interleaved `(8, n)` form of C++; complex outputs are always complex arrays (`x.real` and `x.imag` give the parts without a copy). Each function states its form.
- Data structures (antenna arrays, channels, scenario parameters, ray data) are dicts; the function that defines one lists its keys. Each call builds a new arrayant from an arrayant dict, so its data is checked in full on every call.
- Unknown keys in the dicts of arrayants, channels, rays and layouts (with their nodes and links) raise `ValueError`, so that a misspelled key is not ignored. To keep own entries in a dict, set its key `strict` to `False`: unknown keys of this dict are then ignored (missing or `None` means `True`); each nested dict has its own `strict`. The argument `strict` of a function (`True` or `False`) replaces the keys for all dicts of the call, nested ones included; `None` uses the keys. Returned dicts contain neither `strict` nor own entries. Other dicts (e.g. `par`, `scenpar`, `options`) follow the rules of their function and have no `strict`.
- Arguments have the names and defaults of the C++ function. Optional arguments follow a `*` in the Usage line and are passed by keyword, e.g. `stack=True`; a few optional inputs that a call almost always needs, such as the slot indices of the HDF5 functions, come before the `*` and can also be passed by position. The Usage line shows the order of the positional arguments.
- Optional inputs state their default and can be omitted; an optional array can also be passed as `None`. Flags (bool options) take a `bool` or `numpy.bool_`; `None` selects the default, any other type raises `TypeError`. File names take a `str`, `bytes` or path-like object (e.g. `pathlib.Path`). Several outputs are returned as a tuple in the order of the Usage line.
- Errors: invalid inputs (shape/domain, an index outside the layout of a file) raise `ValueError`, a problem with a file's access or content (missing, unreadable, truncated, malformed, unsupported) `RuntimeError`, an index out of range of an input array `IndexError`; a call that does not match the signature (missing required argument, unknown keyword, `None` for a required array, a value of the wrong type) raises `TypeError`. Messages name the argument.

# Function Index

| Function | Section | Summary |
| --- | --- | --- |
| [apply_port_weights](#apply_port_weights) | Antennas, transducers and patterns | Apply the port weights of an antenna array: one pattern per port |
| [calc_aperture](#calc_aperture) | Antennas, transducers and patterns | Size of an antenna array in m in its horizontal and vertical dimension |
| [calc_beamwidth](#calc_beamwidth) | Antennas, transducers and patterns | Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees |
| [calc_directivity](#calc_directivity) | Antennas, transducers and patterns | Calculate the directivity in dBi of the elements of an antenna array |
| [copy_element](#copy_element) | Antennas, transducers and patterns | Copy a single element of an antenna array to one or more destination slots |
| [export_pattern_obj](#export_pattern_obj) | Antennas, transducers and patterns | Export antenna pattern geometry to a Wavefront OBJ file for 3D visualization |
| [generate_antenna](#generate_antenna) | Antennas, transducers and patterns | Generate an antenna array of a given type |
| [generate_irs](#generate_irs) | Antennas, transducers and patterns | Generate a passive reflecting surface (IRS) with a codebook |
| [generate_speaker](#generate_speaker) | Antennas, transducers and patterns | Generate a parametric frequency-dependent loudspeaker directivity model |
| [interpolate_pattern](#interpolate_pattern) | Antennas, transducers and patterns | Interpolate the polarimetric field pattern of an antenna array at given azimuth and elevation angles |
| [join_arrays](#join_arrays) | Antennas, transducers and patterns | Join the elements of two antenna arrays into a new array |
| [qdant_read](#qdant_read) | Antennas, transducers and patterns | Read arrayant objects from a QDANT file |
| [qdant_write](#qdant_write) | Antennas, transducers and patterns | Write arrayant data to a QDANT (XML) file |
| [rotate_pattern](#rotate_pattern) | Antennas, transducers and patterns | Rotate the patterns of an antenna array using Euler rotations |
| [calc_angular_spread](#calc_angular_spread) | Channel data and processing | Calculate the azimuth and elevation angular spreads of the paths of each CIR |
| [calc_delay_spread](#calc_delay_spread) | Channel data and processing | Calculate the RMS delay spread of each CIR from its path delays and powers |
| [calc_eigenvalues](#calc_eigenvalues) | Channel data and processing | Calculate the eigenvalues of the channel covariance for groups of subcarriers |
| [calc_rician_k_factor](#calc_rician_k_factor) | Channel data and processing | Calculate the Rician K-factor of each CIR, the ratio of the LOS to the NLOS power |
| [calc_xpr](#calc_xpr) | Channel data and processing | Calculate the cross-polarization ratio (XPR) of each CIR in the linear and the circular polarization basis |
| [channel.reverse](#channel.reverse) | Channel data and processing | Reverse the direction of a channel, with Tx and Rx swapped |
| [channel.spatial_correlation](#channel.spatial_correlation) | Channel data and processing | MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models |
| [crossfade_segments](#crossfade_segments) | Channel data and processing | Join the channels of consecutive segments of one link by a cross-fade |
| [export_channel_obj](#export_channel_obj) | Channel data and processing | Export propagation paths to a Wavefront OBJ file for 3D visualization |
| [freq_response](#freq_response) | Channel data and processing | Frequency response of a MIMO channel at the given subcarriers |
| [freq_response_mf](#freq_response_mf) | Channel data and processing | Frequency response of a MIMO channel from coefficients sampled at several frequencies |
| [hdf5_create_file](#hdf5_create_file) | Channel data and processing | Create a new HDF5 channel file with a given storage layout |
| [hdf5_read_channel](#hdf5_read_channel) | Channel data and processing | Read channel objects from one or several slots of an HDF5 channel file |
| [hdf5_read_dset](#hdf5_read_dset) | Channel data and processing | Read an unstructured dataset from a slot of an HDF5 channel file |
| [hdf5_read_dset_names](#hdf5_read_dset_names) | Channel data and processing | Read the names of the unstructured datasets of a slot of an HDF5 channel file |
| [hdf5_read_layout](#hdf5_read_layout) | Channel data and processing | Read the storage layout of an HDF5 channel file |
| [hdf5_reshape_layout](#hdf5_reshape_layout) | Channel data and processing | Reshape the storage layout of an existing HDF5 channel file |
| [hdf5_write_channel](#hdf5_write_channel) | Channel data and processing | Write channel objects to one or several slots of an HDF5 channel file |
| [hdf5_write_dset](#hdf5_write_dset) | Channel data and processing | Write an unstructured dataset to a slot of an HDF5 channel file |
| [qrt_file_parse](#qrt_file_parse) | Channel data and processing | Read metadata from a QRT file |
| [qrt_file_read](#qrt_file_read) | Channel data and processing | Read the paths of CIRs from a QRT file |
| [quantize_delays](#quantize_delays) | Channel data and processing | Map the path delays to a tap grid by two-tap interpolation |
| [channel.cdl](#channel.cdl) | Channel generators | Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays |
| [channel.ieee_indoor](#channel.ieee_indoor) | Channel generators | Generate indoor MIMO channels of the IEEE TGn, TGac, TGah and TGax models |
| [channel.irs](#channel.irs) | Channel generators | Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface |
| [channel.multifreq](#channel.multifreq) | Channel generators | Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies |
| [channel.planar](#channel.planar) | Channel generators | Calculate MIMO channel coefficients and delays for planar wave propagation |
| [channel.spherical](#channel.spherical) | Channel generators | Calculate MIMO channel coefficients and delays for spherical wave propagation |
| [channel.tdl](#channel.tdl) | Channel generators | Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile |
| [channel.tr38901](#channel.tr38901) | Channel generators | Generate the channels of a TR 38.901 scenario in one call |
| [conf_file_list](#conf_file_list) | Geometry-based stochastic model | List the scenarios defined by the conf files in a set of directories |
| [conf_file_read](#conf_file_read) | Geometry-based stochastic model | Read and validate a QuaDRiGa scenario configuration file |
| [conf_file_write](#conf_file_write) | Geometry-based stochastic model | Write a QuaDRiGa scenario configuration file |
| [gbsm.draw](#gbsm.draw) | Geometry-based stochastic model | Spatially correlated normalized random values of one random set at a set of links |
| [gbsm.init](#gbsm.init) | Geometry-based stochastic model | SOS phases and rotation of one random set of a BS site and scenario |
| [gbsm.rays_from_paths](#gbsm.rays_from_paths) | Geometry-based stochastic model | Ray data of one link from path data (positions, gains, lengths, polarization), e.g. read with qrt_file_read |
| [gbsm.single_link_channel](#gbsm.single_link_channel) | Geometry-based stochastic model | Channel coefficients of one link at one frequency over one segment |
| [los_probability](#los_probability) | Geometry-based stochastic model | LOS probability of a set of links, TR 38.901 Table 7.4.2-1 and other named models |
| [lsp_generate](#lsp_generate) | Geometry-based stochastic model | Large-scale parameters of a set of links from normalized random values |
| [o2i_loss](#o2i_loss) | Geometry-based stochastic model | O2I building or car penetration loss of a set of UTs, TR 38.901 clause 7.4.3 |
| [path_loss](#path_loss) | Geometry-based stochastic model | Path loss and shadow-fading standard deviation of a set of links |
| [scenpar_validate](#scenpar_validate) | Geometry-based stochastic model | Validate scenario parameters and complete them with default values |
| [screen_loss](#screen_loss) | Geometry-based stochastic model | Loss of rays by rectangular screens near the receiver (TR 38.901 clause 7.6.4.2, blockage model B) |
| [ssf_clusters](#ssf_clusters) | Geometry-based stochastic model | Cluster delays, powers and angles of a set of links (TR 38.901 clause 7.5 steps 5 to 7) |
| [ssf_paths](#ssf_paths) | Geometry-based stochastic model | Antenna-free paths of one link at one position |
| [ssf_rays](#ssf_rays) | Geometry-based stochastic model | Ray parameters of a set of links at the drop (TR 38.901 clause 7.5 steps 7 to 10, clauses 7.6.2.2 and 7.6.16) |
| [ssf_scatterers](#ssf_scatterers) | Geometry-based stochastic model | First- and last-bounce scatterers of the rays of one link (two-bounce solver) |
| [acdf](#acdf) | Math functions | Empirical cumulative distribution functions (CDF) of several data sets, their average and quantile statistics |
| [calc_rotation_matrix](#calc_rotation_matrix) | Math functions | Calculate rotation matrices from Euler angles |
| [fast_cart2geo](#fast_cart2geo) | Math functions | Convert elementwise Cartesian coordinates to azimuth/elevation angles and vector length |
| [fast_geo2cart](#fast_geo2cart) | Math functions | Convert elementwise azimuth/elevation angles to Cartesian coordinates |
| [fast_sincos](#fast_sincos) | Math functions | Compute elementwise approximate sine and cosine of a vector |
| [interp](#interp) | Math functions | Perform linear interpolation (1D or 2D) on multiple data sets |
| [components](#components) | Miscellaneous / Tools | Version numbers of all quadriga-lib sub-components |
| [version](#version) | Miscellaneous / Tools | Version number of quadriga-lib |
| [attach_terminals](#attach_terminals) | Network layouts and mobility | Serving Tx node of each terminal of a layout by the large-scale gain or by RSRP |
| [drop_terminals](#drop_terminals) | Network layouts and mobility | Drop UTs into the cells of the Tx nodes of a layout |
| [eval_antennas](#eval_antennas) | Network layouts and mobility | Generate the antenna arrays of a layout from the antenna lines |
| [export_rays_qrt](#export_rays_qrt) | Network layouts and mobility | Write the rays of a layout with their link gain to a QRT file |
| [generate_layout](#generate_layout) | Network layouts and mobility | Network layout from a preset: BS sites and a drop of UTs |
| [generate_rays](#generate_rays) | Network layouts and mobility | Rays of the propagation links of a layout (stage 2 of the channel pipeline) |
| [generate_track](#generate_track) | Network layouts and mobility | Replace the rows of nodes by a generated track or a point drop, or append a node with one |
| [get_channels_from_rays](#get_channels_from_rays) | Network layouts and mobility | Channel coefficients of a layout from given rays (stage 3 of the channel pipeline) |
| [get_channels_layout](#get_channels_layout) | Network layouts and mobility | Channel coefficients of a layout in one call |
| [get_link_lsp](#get_link_lsp) | Network layouts and mobility | Large-scale parameters of the propagation links of a layout, as drawn for their rays |
| [init_link_states](#init_link_states) | Network layouts and mobility | Draw the discrete state of the propagation links of a layout (stage 1 of the channel pipeline) |
| [layout.csv_read](#layout.csv_read) | Network layouts and mobility | Read the Tx and Rx CSV files of a layout |
| [layout.csv_write](#layout.csv_write) | Network layouts and mobility | Write a layout to the Tx and Rx CSV files |
| [sample_track](#sample_track) | Network layouts and mobility | Positions and orientations of a node at snapshot times |
| [set_antenna](#set_antenna) | Network layouts and mobility | Set the antenna of layout nodes from the arguments of generate_antenna, a QDANT file, or by index |
| [set_antenna_array](#set_antenna_array) | Network layouts and mobility | Set the antenna of layout nodes from an evaluated array |
| [set_grip](#set_grip) | Network layouts and mobility | Draw a grip for each terminal of a layout and set its 3GPP-UT antenna and orientation |
| [set_orientation](#set_orientation) | Network layouts and mobility | Set the orientation of nodes from their motion, or to a given value |
| [calc_diffraction_gain](#calc_diffraction_gain) | Site-specific simulation tools | Calculate diffraction gain for multiple TX-RX pairs using a 3D triangular mesh |
| [cube](#cube) | Site-specific simulation tools | Construct a triangulated cube mesh |
| [generate_diffraction_paths](#generate_diffraction_paths) | Site-specific simulation tools | Generate elliptic propagation paths and weights for diffraction gain estimation |
| [icosphere](#icosphere) | Site-specific simulation tools | Construct a geodesic polyhedron from recursive icosahedron subdivision |
| [mesh_check](#mesh_check) | Site-specific simulation tools | Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh |
| [mitsuba_xml_file_write](#mitsuba_xml_file_write) | Site-specific simulation tools | Write a triangular mesh to a Mitsuba 3 XML scene file |
| [obj_file_read](#obj_file_read) | Site-specific simulation tools | Read a Wavefront `.obj` file and extract geometry, visual materials, and EM/acoustic materials |
| [obj_file_write](#obj_file_write) | Site-specific simulation tools | Write a Wavefront .obj file |
| [plane](#plane) | Site-specific simulation tools | Construct a triangulated plane mesh |
| [point_cloud_aabb](#point_cloud_aabb) | Site-specific simulation tools | Compute the axis-aligned bounding boxes (AABB) of a 3D point cloud |
| [point_cloud_segmentation](#point_cloud_segmentation) | Site-specific simulation tools | Reorganize a point cloud into spatial sub-clouds for efficient processing |
| [point_inside_mesh](#point_inside_mesh) | Site-specific simulation tools | Test whether 3D points are inside a triangle mesh using raycasting |
| [ray_point_intersect](#ray_point_intersect) | Site-specific simulation tools | Calculate intersections of ray beams with points in 3D space |
| [ray_triangle_intersect](#ray_triangle_intersect) | Site-specific simulation tools | Compute ray-triangle intersections in 3D using the Möller–Trumbore algorithm |
| [subdivide_triangles](#subdivide_triangles) | Site-specific simulation tools | Subdivide triangles into smaller triangles |
| [triangle_mesh_aabb](#triangle_mesh_aabb) | Site-specific simulation tools | Calculate the axis-aligned bounding box (AABB) of a triangle mesh and its sub-meshes |
| [triangle_mesh_segmentation](#triangle_mesh_segmentation) | Site-specific simulation tools | Reorganize a 3D triangular mesh into spatially clustered sub-meshes for faster processing |
| [write_png](#write_png) | Site-specific simulation tools | Write a data matrix to a color-coded PNG file |
| [sos.acf_2d](#sos.acf_2d) | Sum-of-sinusoids random number generator | Target ACF on a 2-D grid |
| [sos.acf_approx](#sos.acf_approx) | Sum-of-sinusoids random number generator | ACF produced by a set of sinusoids |
| [sos.acf_estimate](#sos.acf_estimate) | Sum-of-sinusoids random number generator | Monte-Carlo estimate of the ACF of one generator |
| [sos.acfi](#sos.acfi) | Sum-of-sinusoids random number generator | Target ACF at given distances |
| [sos.calc_mse](#sos.calc_mse) | Sum-of-sinusoids random number generator | Approximation error of the ACF of a set of sinusoids |
| [sos.generate](#sos.generate) | Sum-of-sinusoids random number generator | Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF |
| [sos.init](#sos.init) | Sum-of-sinusoids random number generator | Draw random phases and a random rotation for a set of sum-of-sinusoids generators |
| [sos.map](#sos.map) | Sum-of-sinusoids random number generator | Spatially correlated random values on a regular grid |
| [sos.preset](#sos.preset) | Sum-of-sinusoids random number generator | Spatial frequencies and ACF of a predefined sum-of-sinusoids generator |
| [sos.rand](#sos.rand) | Sum-of-sinusoids random number generator | Spatially correlated Uniform distributed random numbers |
| [sos.randi](#sos.randi) | Sum-of-sinusoids random number generator | Spatially correlated integer random numbers |
| [sos.randn](#sos.randn) | Sum-of-sinusoids random number generator | Spatially correlated Normal distributed random numbers |
| [sos.remove_bias](#sos.remove_bias) | Sum-of-sinusoids random number generator | Remove the sample mean of sum-of-sinusoids generators over a set of positions |
| [sos.val](#sos.val) | Sum-of-sinusoids random number generator | Spatially correlated random values at given positions |

---

<a id="sec-antennas-transducers-and-patterns"></a>
# Antennas, transducers and patterns

The functions of this section create, inspect, transform and store antenna and acoustic arrays. They share one data
structure, the arrayant dict (keys in [arrayant](#arrayant)): complex polarimetric patterns of the elements on an azimuth
and elevation grid, the element positions and the port weights. The channel functions take it as transmit and receive
antenna.

**Terms** (full list in the [Glossary](quadriga_lib_api_cpp.md#glossary)):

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

Arrays are stored in the [QDANT file format](formats/qdant.md).

---
<a id="arrayant"></a>
## Arrayant dict

Also in: [C++](quadriga_lib_api_cpp.md#arrayant) · [MATLAB](quadriga_lib_api_mex.md#arrayant)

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
  and identity, except the IRS array of [channel.irs](#channel.irs), whose port weights hold the IRS weights and must be given

---
<a id="apply_port_weights"></a>
## apply_port_weights
Apply the port weights of an antenna array: one pattern per port

Also in: [C++](quadriga_lib_api_cpp.md#apply_port_weights) · [MATLAB](quadriga_lib_api_mex.md#apply_port_weights)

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
- **`freq_new`** — Output frequencies in Hz, positive and finite; for a 3D input (one pattern, so that only the phase of
  the element positions follows `freq_new`) a scalar may also be 0 or NaN (no phase) and is stored as its `center_freq`;
  scalar or `(n_freq_new,)`; default: `None` (the `center_freq` of the entries, one output per entry)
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

Also in: [C++](quadriga_lib_api_cpp.md#calc_aperture) · [MATLAB](quadriga_lib_api_mex.md#calc_aperture)

- The span of the element positions between the outer element centres: `D_h` along the local y-axis, `D_v` along the
  local z-axis; a single element gives 0
- The array size of TR 38.901 eq. (7.6-8), from which [init_link_states](#init_link_states) sets the number of rays of the `_LB`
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
- [init_link_states](#init_link_states) (number of rays from the bandwidth and the BS array)

---
<a id="calc_beamwidth"></a>
## calc_beamwidth
Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees

Also in: [C++](quadriga_lib_api_cpp.md#calc_beamwidth) · [MATLAB](quadriga_lib_api_mex.md#calc_beamwidth)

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

Also in: [C++](quadriga_lib_api_cpp.md#calc_directivity) · [MATLAB](quadriga_lib_api_mex.md#calc_directivity)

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

Also in: [C++](quadriga_lib_api_cpp.md#copy_element) · [MATLAB](quadriga_lib_api_mex.md#copy_element)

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

Also in: [C++](quadriga_lib_api_cpp.md#export_pattern_obj) · [MATLAB](quadriga_lib_api_mex.md#export_pattern_obj)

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
- **`icosphere_n_div`** — Subdivisions of the [icosphere](#icosphere) that carries the surface; higher = finer mesh with $20 n^2$
  faces; default: 4
- **`i_element`** — Element indices to export, 0-based; list or array of int; default: `None` (all elements)
- **`i_freq`** — Frequency entry of a 4D input to export, 0-based, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### See also:
- [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth) (the same pattern as numbers)
- [export_channel_obj](#export_channel_obj) (exports propagation paths to an OBJ file)

---
<a id="generate_antenna"></a>
## generate_antenna
Generate an antenna array of a given type

Also in: [C++](quadriga_lib_api_cpp.md#generate_antenna) · [MATLAB](quadriga_lib_api_mex.md#generate_antenna)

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
  holds the loss of its own `center_freq`; in a layout, [set_antenna](#set_antenna) with `grip` generates one array per band. The
  device orientation of a grip is set separately; [set_grip](#set_grip) draws the grips of a layout and sets both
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

Also in: [C++](quadriga_lib_api_cpp.md#generate_irs) · [MATLAB](quadriga_lib_api_mex.md#generate_irs)

- Column i of the port weights is the codebook entry `i_irs=i` of [channel.irs](#channel.irs); it reflects between one Tx and
  one Rx position or direction. An end with one position or direction uses it for all entries
- Each end, Tx and Rx, is given in one of two ways, which can be mixed:
  - `tx_pos`, `rx_pos`: position in global coordinates (spherical wave, also in the near field), with `irs_pos` and
    `irs_orientation` as in [channel.irs](#channel.irs)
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
- **Use**: only as the IRS array of [channel.irs](#channel.irs). The weights do not split a port power, so a Tx or Rx antenna with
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
- [channel.irs](#channel.irs) (channels over the IRS)
- [generate_antenna](#generate_antenna) (Tx and Rx antennas)

---
<a id="generate_speaker"></a>
## generate_speaker
Generate a parametric frequency-dependent loudspeaker directivity model

Also in: [C++](quadriga_lib_api_cpp.md#generate_speaker) · [MATLAB](quadriga_lib_api_mex.md#generate_speaker)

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

Also in: [C++](quadriga_lib_api_cpp.md#interpolate_pattern) · [MATLAB](quadriga_lib_api_mex.md#interpolate_pattern)

- Returns the complex e-theta (vertical) and e-phi (horizontal) field of the selected elements for directions in the
  global coordinate system (GCS), with the orientation of the array and the resulting polarization rotation applied
- Between the samples of the pattern, amplitude and phase are interpolated separately (spherical interpolation)
- Multi-frequency mode (4D pattern arrays, or target frequencies given): the two entries whose center frequencies
  bracket each target frequency are interpolated and blended

### Usage:
```python
# Single-frequency mode
V, H = quadriga_lib.arrayant.interpolate_pattern( arrayant, azimuth, elevation, *, i_element, \
    orientation, element_pos, use_kernel, strict )

# Single-frequency mode with the projected distance and the local angles
V, H, dist, azimuth_loc, elevation_loc, gamma = quadriga_lib.arrayant.interpolate_pattern( \
    arrayant, azimuth, elevation, ..., dist=True, local_angles=True )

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
  a pole. Auto selects GENERIC

### See also:
- [apply_port_weights](#apply_port_weights) (patterns per port instead of per element)
- [rotate_pattern](#rotate_pattern) (applies an orientation to the stored patterns)
- [join_arrays](#join_arrays), [generate_speaker](#generate_speaker) (build multi-element, multi-frequency arrays)
- [channel.spherical](#channel.spherical) (channel coefficients from the interpolated patterns)

---
<a id="join_arrays"></a>
## join_arrays
Join the elements of two antenna arrays into a new array

Also in: [C++](quadriga_lib_api_cpp.md#join_arrays) · [MATLAB](quadriga_lib_api_mex.md#join_arrays)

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

Also in: [C++](quadriga_lib_api_cpp.md#qdant_read) · [MATLAB](quadriga_lib_api_mex.md#qdant_read)

- Loads arrays from a file in the [QDANT format](formats/qdant.md). A file can hold several arrays, each with a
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
  its data, or that exceeds the [reader limits](formats/qdant.md), raises an error

### See also:
- [qdant_write](#qdant_write) (writes such files; reading all entries is the inverse of writing a 4D dict)
- [generate_antenna](#generate_antenna), [generate_speaker](#generate_speaker) (create arrays without a file)

---
<a id="qdant_write"></a>
## qdant_write
Write arrayant data to a QDANT (XML) file

Also in: [C++](quadriga_lib_api_cpp.md#qdant_write) · [MATLAB](quadriga_lib_api_mex.md#qdant_write)

- Stores an array in a file in the [QDANT format](formats/qdant.md). A file can hold several arrays with distinct IDs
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

Also in: [C++](quadriga_lib_api_cpp.md#rotate_pattern) · [MATLAB](quadriga_lib_api_mex.md#rotate_pattern)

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
- [calc_rotation_matrix](#calc_rotation_matrix) (rotation matrix of the orientation)
- [generate_antenna](#generate_antenna) (electrical tilt through the port weights)
- [join_arrays](#join_arrays) (joins arrays that are then rotated together)

---

<a id="sec-channel-data-and-processing"></a>
# Channel data and processing

A **channel** describes the propagation between a transmit and a receive antenna array: for each snapshot, a set of
propagation paths, each with a complex coefficient per antenna pair and a delay. The functions of this section store
channels in files, turn them into frequency responses, prepare them for link-level simulation, compute their statistics
and show the paths in 3D. The channels themselves come from the functions of section "Channel generators" or from
[get_channels_layout](#get_channels_layout).

**What a channel holds** (a dict, keys in [channel](#channel)):

- The positions and orientations of the transmitter and the receiver, per snapshot or fixed
- The complex **coefficients** `coeff` and the **delays** `delay` of each snapshot, `(n_rx, n_tx, n_path)`
- Optionally, antenna-independent path data: path gain, path length, polarization transfer matrix, angles, scatterer
  positions and the interaction points of ray-traced paths
- Unstructured metadata: named values of any type

**In Python:**

- The functions are in the submodule `quadriga_lib.channel`, e.g. `quadriga_lib.channel.hdf5_read_channel`

**Typical workflow:**

1. Generate the channels, or read them: [hdf5_read_channel](#hdf5_read_channel) from a channel file, [qrt_file_read](#qrt_file_read) from the output
   of the QRT ray tracer
2. Optionally, map the delays to a tap grid with [quantize_delays](#quantize_delays), or join the segments of a track with
   [crossfade_segments](#crossfade_segments)
3. Compute the frequency response at the subcarriers with [freq_response](#freq_response), or with [freq_response_mf](#freq_response_mf) for
   coefficients sampled at several frequencies
4. Evaluate the channels: [calc_delay_spread](#calc_delay_spread), [calc_angular_spread](#calc_angular_spread), [calc_rician_k_factor](#calc_rician_k_factor), [calc_xpr](#calc_xpr),
   or their frequency responses: [calc_eigenvalues](#calc_eigenvalues)
5. Store them with [hdf5_write_channel](#hdf5_write_channel), or show the paths with [export_channel_obj](#export_channel_obj)

**Terms** (full list in the [Glossary](quadriga_lib_api_cpp.md#glossary)):

- **Snapshot**: one sample of the channel in time or position; `n_snap` snapshots, each with its own number of paths
- **Path**: one propagation path from the transmitter to the receiver, e.g. the LOS path, a reflection or a ray of a
  cluster
- **Coefficient**: the complex amplitude $a$ of one path for one antenna pair, with the antenna patterns, the
  polarization and the path gain
- **Delay**: the propagation delay $\tau$ of a path in s, per antenna pair `(n_rx, n_tx, n_path)` or shared by all
  pairs `(1, 1, n_path)`
- **CIR**: the channel impulse response of one snapshot, its coefficients and delays
- **Frequency response**: the channel matrix at subcarrier $k$, $H_k = \sum_l a_l \, e^{-j 2\pi f_k \tau_l}$, with
  $f_k$ the offset of the subcarrier from the carrier (the absolute frequency for `_mf`)
- **Multi-frequency channel** (suffix `_mf`): coefficients sampled at several frequencies, the frequency on the 4th
  axis, as [channel.multifreq](#channel.multifreq) produces them
- **Slot**: one storage place of an HDF5 channel file, addressed by four indices `(ix, iy, iz, iw)`, e.g. Tx, Rx and
  frequency; the file holds a fixed grid of slots, its **storage layout**
- **Origin**, **destination**: a QRT file holds the paths from each origin (a Tx position) to a list of CIR positions; a
  destination (a receiver) owns a run of consecutive CIR positions, e.g. a track

**File formats.** [HDF5 channel files](formats/hdf5_channel.md) store channels with antennas, one per slot, in single
precision; [QRT files](formats/qrt.md) store propagation paths from ray tracing or the GBSM before antennas are
applied.

**Functions by task:**

| Task | Functions |
| ---- | --------- |
| Store and read channels | [hdf5_create_file](#hdf5_create_file), [hdf5_write_channel](#hdf5_write_channel), [hdf5_read_channel](#hdf5_read_channel), [hdf5_read_layout](#hdf5_read_layout), [hdf5_reshape_layout](#hdf5_reshape_layout) |
| Store and read metadata | [hdf5_write_dset](#hdf5_write_dset), [hdf5_read_dset](#hdf5_read_dset), [hdf5_read_dset_names](#hdf5_read_dset_names) |
| Path files (QRT) | [qrt_file_parse](#qrt_file_parse), [qrt_file_read](#qrt_file_read) |
| Frequency response | [freq_response](#freq_response), [freq_response_mf](#freq_response_mf) |
| Process | [quantize_delays](#quantize_delays), [crossfade_segments](#crossfade_segments) |
| Correlation matrices for TDL channels | [channel.spatial_correlation](#channel.spatial_correlation) |
| Statistics | [calc_delay_spread](#calc_delay_spread), [calc_angular_spread](#calc_angular_spread), [calc_rician_k_factor](#calc_rician_k_factor), [calc_xpr](#calc_xpr), [calc_eigenvalues](#calc_eigenvalues) |
| Show | [export_channel_obj](#export_channel_obj) |

**Conventions.** Coefficients and delays of several snapshots are lists with one array per snapshot. Indices are
0-based.

---
<a id="channel"></a>
## Channel dict

Also in: [C++](quadriga_lib_api_cpp.md#channel) · [MATLAB](quadriga_lib_api_mex.md#channel)

- MIMO channel between a transmit and a receive array: coefficients, delays and path data per snapshot (see **What a
  channel holds** above)
- Returned by [get_channels_layout](#get_channels_layout), [channel.tr38901](#channel.tr38901), [channel.cdl](#channel.cdl), [channel.tdl](#channel.tdl), [channel.ieee_indoor](#channel.ieee_indoor),
  [get_channels_from_rays](#get_channels_from_rays) and [gbsm.single_link_channel](#gbsm.single_link_channel), read from a file by [hdf5_read_channel](#hdf5_read_channel); taken by
  [hdf5_write_channel](#hdf5_write_channel), [channel.reverse](#channel.reverse), [crossfade_segments](#crossfade_segments) and [export_channel_obj](#export_channel_obj)
- A channel is a dict with the member names of the C++ class `channel`; several channels are a list of dicts. A key
  exists if the channel has the member. A member with one entry per snapshot is a list of arrays, one per snapshot, or,
  with `stack = True` of the functions that return channels, one array with the snapshot on the last axis,
  zero-padded to the largest number of paths; as input, each key may have either form
- The unstructured data (metadata) is not part of the dict: [hdf5_read_channel](#hdf5_read_channel) and [hdf5_write_channel](#hdf5_write_channel) take and
  return it as a list `par` with one dict per channel, one key per dataset

| Key | Shape, `stack = False` | Shape, `stack = True` | Description |
| --- | --- | --- | --- |
| `name` | str, at most 255 characters | as left | Name of the channel |
| `center_freq` | `(1,)` or `(n_snap,)` | as left | Center frequency in Hz |
| `tx_pos` | `(3, 1)` or `(3, n_snap)` | as left | Transmitter positions in m |
| `rx_pos` | `(3, 1)` or `(3, n_snap)` | as left | Receiver positions in m |
| `tx_orientation` | `(3, 1)` or `(3, n_snap)` | as left | Transmitter orientation, Euler angles (bank, tilt, heading) in rad |
| `rx_orientation` | `(3, 1)` or `(3, n_snap)` | as left | Receiver orientation, Euler angles (bank, tilt, heading) in rad |
| `coeff` | list of `(n_rx, n_tx, n_path)` | `(n_rx, n_tx, n_path, n_snap)` | Coefficients, complex128; `n_rx` and `n_tx` equal in all snapshots |
| `delay` | list of `(n_rx, n_tx, n_path)` or `(1, 1, n_path)` | `(n_rx, n_tx, n_path, n_snap)` or `(1, 1, n_path, n_snap)` | Delays in s, per antenna pair or shared by all pairs; a channel without coefficients has shared delays only |
| `path_gain` | list of `(n_path,)` | `(n_path, n_snap)` | Path gain, linear, without antennas |
| `path_length` | list of `(n_path,)` | `(n_path, n_snap)` | Path length in m from the Tx to the Rx phase center |
| `polmat` | list of `(8, n_path)` | `(8, n_path, n_snap)` | Polarization transfer matrices, interleaved real and imaginary parts |
| `path_angles` | list of `(n_path, 4)` | `(n_path, 4, n_snap)` | Departure and arrival angles (AOD, EOD, AOA, EOA) in rad |
| `fbs_pos` | list of `(3, n_path)` | `(3, n_path, n_snap)` | First-bounce scatterer positions in m |
| `lbs_pos` | list of `(3, n_path)` | `(3, n_path, n_snap)` | Last-bounce scatterer positions in m |
| `n_interact` | list of `(n_path,)` | `(n_path, n_snap)` | Number of interactions of each path, 0 = LOS, int64; with `interact_coord` |
| `interact_coord` | list of `(3, sum(n_interact))` | `(3, max(sum(n_interact)), n_snap)` | Interaction points of the paths in m, in path order |
| `initial_position` | int | as left | 0-based index of the reference snapshot, mainly for internal use |

- **Inputs**: all keys are optional, a missing key is an empty member; unknown keys raise `ValueError` unless
  `strict` is `False` (argument of the call or key of the dict; see [General usage
  notes](python_api.html#sec-general-usage-notes))

---
<a id="calc_angular_spread"></a>
## calc_angular_spread
Calculate the azimuth and elevation angular spreads of the paths of each CIR

Also in: [C++](quadriga_lib_api_cpp.md#calc_angular_spread) · [MATLAB](quadriga_lib_api_mex.md#calc_angular_spread)

- For one angle $\phi_l$, with the path powers $p_l$ normalized to sum 1 over the paths of a CIR and all deviations
  wrapped to $\pm\pi$, `definition` selects the spread:

  | `definition` | Spread | Source |
  | ------------ | ------ | ------ |
  | `"rms"` | $\sqrt{\sum_l p_l \, \Delta_l^2}$, the RMS deviation $\Delta_l = \arg e^{j (\phi_l - \bar\phi)}$ from the circular mean $\bar\phi = \arg \sum_l p_l \, e^{j \phi_l}$ | In neither TR |
  | `"25.996"` | The smallest RMS deviation from the linear mean, over all common shifts of the wrapped angles | 3GPP TR 25.996, Annex A; used in Table 7.8-2 of TR 38.901 |
  | `"38.901"` | $\sqrt{-2 \ln R}$ with $R = \lvert \sum_l p_l \, e^{j \phi_l} \rvert$; grows without limit for $R \to 0$ | 3GPP TR 38.901, Annex A.1, eq. A-1; used in Table 7.8-7 |

- Elevation and zenith angles have the same spread; non-finite angles or powers are not checked and may give NaN
- `wrapping = False`: the spreads of the given azimuth and elevation angles; near the poles, the azimuth spread
  overstates the angular spread
- `wrapping = True`: the paths are first rotated so that their power-weighted mean direction (the mean of the unit
  vectors) lies at azimuth 0 on the equator; `calc_bank_angle` then also rotates them about that direction so that
  the azimuth spread is largest (principal axis of the power-weighted covariance of the rotated angles); `orientation`
  is the direction of an antenna that sees the paths at the rotated angles `phi` and `theta`; the rotation does not
  depend on `definition`, which is applied to the rotated angles
- `quantize_deg` > 0: the deviations $\Delta_l$ from the circular mean are rounded to multiples of `quantize_deg` and
  the powers of equal deviations summed, for azimuth and elevation separately; `definition` is applied to the result

### Usage:
```python
azimuth_spread, elevation_spread, orientation, phi, theta = quadriga_lib.channel.calc_angular_spread( \
    az, el, powers, *, definition, wrapping, calc_bank_angle, quantize_deg )
```

### Inputs:
- **`az`** — Path azimuths in rad: list of arrays, one per CIR, each with one value per path; at least one CIR and one
  path per CIR; the number of paths may differ between the CIRs
- **`el`** — Path elevations in rad; like `az`
- **`powers`** — Path powers, linear, with a positive sum per CIR; like `az`
- **`definition`** — Definition of the two spreads: `"rms"`, `"25.996"` or `"38.901"`; default: `"rms"` (also for `""`)
- **`wrapping`** — Rotate the paths to the equator before computing the spreads; default: `False`
- **`calc_bank_angle`** — Rotate them also about the mean direction, for the largest azimuth
  spread; only with `wrapping`; default: `False`
- **`quantize_deg`** — Quantization step of the angle deviations in deg; 0 = none, else finite and >= 1e-3; default: 0.0

### Outputs:
- **`azimuth_spread`** — Azimuth spread in rad; `(n_cir,)`
- **`elevation_spread`** — Elevation spread in rad; `(n_cir,)`
- **`orientation`** — Euler angles (bank, tilt, heading) in rad of an antenna pointing at the mean
  direction (a positive tilt points down), zero without `wrapping`; `(3, n_cir)`
- **`phi`** — Path azimuths in rad in the frame of that antenna (as [interpolate_pattern](#interpolate_pattern)
  returns them), the input `az` without `wrapping`; list of arrays, one per CIR, like `az`
- **`theta`** — Path elevations in rad in that frame, the input `el` without `wrapping`; like `phi`

### See also:
- [calc_delay_spread](#calc_delay_spread) (delay spread of the same paths)
- [interpolate_pattern](#interpolate_pattern) (antenna response in the rotated frame)

---
<a id="calc_delay_spread"></a>
## calc_delay_spread
Calculate the RMS delay spread of each CIR from its path delays and powers

Also in: [C++](quadriga_lib_api_cpp.md#calc_delay_spread) · [MATLAB](quadriga_lib_api_mex.md#calc_delay_spread)

- With the path powers $p_l$ normalized to sum 1 over the paths of a CIR, the mean delay and the RMS delay spread are

  $$\bar\tau = \sum_l p_l \, \tau_l, \qquad \sigma_\tau = \sqrt{\sum_l p_l \, (\tau_l - \bar\tau)^2}$$

- Paths more than `threshold_dB` below the strongest path of their CIR are left out
- With `granularity` > 0, the delays are first rounded to the nearest multiple of `granularity`, and the powers of
  the paths with the same rounded delay are summed
- A CIR without power gives a spread and a mean delay of 0

### Usage:
```python
ds, mean_delay = quadriga_lib.channel.calc_delay_spread( delays, powers, *, threshold_dB, granularity )
```

### Inputs:
- **`delays`** — Path delays in s; list of `n_cir` arrays `(n_path,)`, at least one CIR and one path per CIR; `n_path`
  may differ between the CIRs
- **`powers`** — Path powers, linear; list of `n_cir` arrays `(n_path,)`
- **`threshold_dB`** — Power range in dB below the strongest path that is kept, > 0; Inf: all paths; default: 100.0
- **`granularity`** — Spacing of the delay grid in s, finite and >= 0; 0 = no grid; with a grid, all
  delays must be finite and their span must be below $2^{53}$ grid steps; default: 0.0

### Outputs:
- **`ds`** — RMS delay spread $\sigma_\tau$ in s; `(n_cir,)`
- **`mean_delay`** — Mean delay $\bar\tau$ in s; `(n_cir,)`

### See also:
- [quantize_delays](#quantize_delays) (delays on a tap grid with interpolation)
- [calc_angular_spread](#calc_angular_spread) (angular spreads)

---
<a id="calc_eigenvalues"></a>
## calc_eigenvalues
Calculate the eigenvalues of the channel covariance for groups of subcarriers

Also in: [C++](quadriga_lib_api_cpp.md#calc_eigenvalues) · [MATLAB](quadriga_lib_api_mex.md#calc_eigenvalues)

- The eigenvalues show how the power of a MIMO channel is spread over its spatial layers. 3GPP TR 38.901 calls them
  "PRB singular values", but they are powers, not amplitudes
- Each group holds $K$ consecutive subcarriers with the channel matrices $H_k$. Its covariance is a mean over the
  subcarriers; the mean of $H_k$ is not subtracted:

  | `tx_side` | Covariance | `n_eig` |
  | --------- | ---------- | ------- |
  | `False` (Rx side) | $\frac{1}{K} \sum_k H_k H_k^H$ | `n_rx` |
  | `True` (Tx side) | $\frac{1}{K} \sum_k H_k^H H_k$ | `n_tx` |

- All `n_eig` eigenvalues are returned, zeros included: linear powers in descending order, not normalized

### Usage:
```python
ev = quadriga_lib.channel.calc_eigenvalues( hmat, *, group_size, tx_side )
```

### Inputs:
- **`hmat`** — Complex frequency response, as [freq_response](#freq_response) and [freq_response_mf](#freq_response_mf) return it;
  `(n_rx, n_tx, n_carrier)` or `(n_rx, n_tx, n_carrier, n_snap)`, not empty; missing trailing dimensions are 1; real
  input is accepted
- **`group_size`** — Subcarriers per group, a divisor of `n_carrier`: 12 = one PRB, 1 = per subcarrier, 0 = all in one
  group; default: 12
- **`tx_side`** — `False` = Rx side, `True` = Tx side; default: `False`

### Output:
- **`ev`** — Eigenvalues; always `(n_eig, n_group, n_snap)` with `n_group = n_carrier / group_size`, or 1 for
  `group_size = 0`

### Notes:
- **Side:** for one subcarrier, both sides have the same non-zero eigenvalues; for the mean over several, they
  generally differ. Transposing the channel swaps the sides: for the uplink of [channel.tr38901](#channel.tr38901)
  (`uplink = True`), the other `tx_side` gives the downlink values
- **Rank:** a group has up to min(`n_eig`, $K$ · ports of the other side) non-zero eigenvalues, which can be more than
  min(`n_rx`, `n_tx`)
- **TR 38.901 calibration** (v19.5.0, Tables 7.8-2, 7.8-4 and 7.8-6A to C): use channels with `link_gain = False` and
  12 contiguous subcarriers per PRB, and plot 10 log10 of the values or of their ratios to the largest one; the TR does
  not name the side. Tables 7.8-6A to C use min(BS ports, UT ports) values: all of the side with fewer ports, or the same
  number of largest values of the other side (generally different values)
- NaN and Inf entries are not checked: all values of a group with such an entry are NaN, other groups are unaffected

### See also:
- [freq_response](#freq_response), [freq_response_mf](#freq_response_mf) (frequency response)
- [channel.tr38901](#channel.tr38901) (channels of the TR 38.901 scenarios)

---
<a id="calc_rician_k_factor"></a>
## calc_rician_k_factor
Calculate the Rician K-factor of each CIR, the ratio of the LOS to the NLOS power

Also in: [C++](quadriga_lib_api_cpp.md#calc_rician_k_factor) · [MATLAB](quadriga_lib_api_mex.md#calc_rician_k_factor)

- $K = P_\mathrm{LOS} / P_\mathrm{NLOS}$ with the sums of the path powers; LOS paths are those with a length
  `path_length` <= $d_\mathrm{TR}$ + `window_size`, $d_\mathrm{TR}$ the Tx-Rx distance, all others are NLOS
- Without NLOS power, $K$ is infinite, or 0 if the LOS power is zero too (also for a CIR without paths)

### Usage:
```python
kf, pg = quadriga_lib.channel.calc_rician_k_factor( powers, path_length, tx_pos, rx_pos, *, window_size )
```

### Inputs:
- **`powers`** — Path powers, linear; list of `n_cir` arrays `(n_path,)`, at least one CIR; `n_path` may differ
  between the CIRs
- **`path_length`** — Path lengths in m; list of `n_cir` arrays `(n_path,)`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `(3,)` or `(1, 3)` (fixed) or `(3, n_cir)`
- **`window_size`** — LOS window in m, >= 0; default: 0.01

### Outputs:
- **`kf`** — K-factor, linear; `(n_cir,)`
- **`pg`** — Sum of all path powers, linear; `(n_cir,)`

### See also:
- [calc_xpr](#calc_xpr) (XPR with the same LOS window)
- [calc_delay_spread](#calc_delay_spread) (delay spread of the same paths)

---
<a id="calc_xpr"></a>
## calc_xpr
Calculate the cross-polarization ratio (XPR) of each CIR in the linear and the circular polarization basis

Also in: [C++](quadriga_lib_api_cpp.md#calc_xpr) · [MATLAB](quadriga_lib_api_mex.md#calc_xpr)

- Total-power ratio: the co- and cross-polar powers of the paths of a CIR, weighted by the path powers $p_l$, are
  summed, and the XPR is their ratio; LOS paths are left out unless `include_los` is set
- Entries of the polarization transfer matrix $M$ of a path, first index receive, second transmit polarization:
  rows 0-1 of `polmat` = $M_{vv}$, 2-3 = $M_{hv}$ (H rx, V tx), 4-5 = $M_{vh}$ (V rx, H tx), 6-7 = $M_{hh}$, each as
  real and imaginary part
- Circular basis: $M_{rt} = \mathbf{r}^T M \, \mathbf{t}$ (plain transpose), as [channel.spherical](#channel.spherical)
  couples antenna patterns, with the same vectors at both ends, each in the $(e_\theta, e_\phi)$ frame of its antenna:
  $\mathbf{L} = (1, +j) / \sqrt{2}$ (LHCP) and $\mathbf{R} = (1, -j) / \sqrt{2}$ (RHCP) in (V, H), which gives

  $$M_{LL}, M_{RR} = \frac{1}{2} \left( M_{vv} - M_{hh} \pm j (M_{vh} + M_{hv}) \right)$$

  $$M_{LR}, M_{RL} = \frac{1}{2} \left( M_{vv} + M_{hh} \pm j (M_{hv} - M_{vh}) \right)$$

  (upper sign for the first entry)

- The names L and R follow the IEEE definition (rotation seen along the propagation direction) for the time
  convention $e^{+j 2\pi f t}$, which the coefficients $e^{-j 2\pi f \tau}$ of the library imply, with
  $e_\theta \times e_\phi$ the outward direction of the pattern
- Co-polar means the same circular vector at both ends: the LOS matrix $\mathrm{diag}(1, -1)$ of
  [channel.spherical](#channel.spherical) is co-polar (handedness kept), $\mathrm{diag}(1, 1)$ (one mirrored component, as
  by a single reflection) is cross-polar

### Usage:
```python
xpr, pg = quadriga_lib.channel.calc_xpr( powers, polmat, path_length, tx_pos, rx_pos, *, include_los, \
    window_size )
```

### Inputs:
- **`powers`** — Path powers $p_l$, linear; list of `n_cir` arrays `(n_path,)`; `n_path` may differ between the CIRs
- **`polmat`** — Polarization transfer matrices, magnitudes below about 1e18; list of `n_cir` arrays `(8, n_path)`
- **`path_length`** — Path lengths in m; list of `n_cir` arrays `(n_path,)`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `(3,)` or `(1, 3)` (fixed) or `(3, n_cir)`
- **`include_los`** — Include the LOS paths in the XPR; default: `False`
- **`window_size`** — LOS window in m, >= 0: paths with `path_length` <= $d_\mathrm{TR}$ +
  `window_size` are LOS, $d_\mathrm{TR}$ the Tx-Rx distance; default: 0.01

### Outputs:
- **`xpr`** — XPR, linear; `(n_cir, 6)`; columns:

  | Column | XPR |
  | ------ | --- |
  | 0 | Linear: $(P_{vv} + P_{hh}) / (P_{vh} + P_{hv})$ with $P_{rt} = \sum_l p_l \lvert M_{rt} \rvert^2$ |
  | 1 | V (receive V): $P_{vv} / P_{vh}$ |
  | 2 | H (receive H): $P_{hh} / P_{hv}$ |
  | 3 | Circular: $(P_{LL} + P_{RR}) / (P_{LR} + P_{RL})$ |
  | 4 | LHCP (receive L): $P_{LL} / P_{LR}$ |
  | 5 | RHCP (receive R): $P_{RR} / P_{RL}$ |

- **`pg`** — Path gain of all paths, LOS included,
  $\frac{1}{2} \sum_l p_l \sum_{r,t \in \{v,h\}} \lvert M_{rt} \rvert^2$; `(n_cir,)`

### Notes:
- A ratio with zero cross-polar power is infinite, or 0 if the co-polar power is zero too (also for a CIR without
  paths, which has `pg` = 0)
- A scaling of `polmat` does not change the XPR, but `pg`

### See also:
- [calc_rician_k_factor](#calc_rician_k_factor) (LOS and NLOS power with the same LOS window)
- [channel.spherical](#channel.spherical) (polarization transfer matrices of the paths)

---
<a id="channel.reverse"></a>
## channel.reverse
Reverse the direction of a channel, with Tx and Rx swapped

Also in: [C++](quadriga_lib_api_cpp.md#channel_reverse) · [MATLAB](quadriga_lib_api_mex.md#channel_reverse)

- For reciprocal channels, e.g. the uplink of a TDD system from its downlink with the same paths; for FDD, the uplink
  frequency is generated separately and then reversed
- The coefficients and delays of each path are transposed without conjugation, so the Doppler shift is the same in
  both directions. Antenna patterns are not part of the channel: the Tx array of the reversed channel is the Rx array
  of the given one
- Applying the function twice gives the original channel

### Usage:
```python
chan_out = quadriga_lib.channel.reverse( chan, *, stack, strict )
```

### Inputs:
- **`chan`** — Channel dict or list of channel dicts, valid, keys in [channel](#channel)
- **`stack`** — Snapshot layout of the output as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `chan`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Outputs:
- **`chan_out`** — The reversed channels, a dict for a dict, a list for a list

### Notes:
- **Swapped**: `tx_pos` and `rx_pos`, `tx_orientation` and `rx_orientation`, `fbs_pos` and `lbs_pos`; the
  departure and arrival columns of `path_angles`, to {AOA, EOA, AOD, EOD}; the cross-polarisation entries of
  `polmat` (the transpose of each Jones matrix); `coeff` and `delay` become `(n_tx, n_rx, n_path)`, delays
  `(1, 1, n_path)` stay
- **Reversed**: the interaction points of each path in `interact_coord`; `n_interact` stays
- **Unchanged**: `path_gain`, `path_length`, `center_freq`, `initial_position`
- **`name`**: a name with exactly one `_` is read as `<tx>_<rx>`, as [get_channels_layout](#get_channels_layout) names its channels,
  and its parts swap; other names stay
- The unstructured data `par` of [hdf5_read_channel](#hdf5_read_channel) is not part of the dict and is not swapped

### See also:
- [channel.tr38901](#channel.tr38901), [channel.ieee_indoor](#channel.ieee_indoor), [channel.cdl](#channel.cdl) and [channel.tdl](#channel.tdl) (`uplink` reverses the generated channels)
- [qrt_file_read](#qrt_file_read) (`uplink` reverses the paths while reading)

---
<a id="channel.spatial_correlation"></a>
## channel.spatial_correlation
MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models

Also in: [C++](quadriga_lib_api_cpp.md#spatial_correlation) · [MATLAB](quadriga_lib_api_mex.md#spatial_correlation)

- The spatial correlation matrix R_spat of the 3GPP test specifications (TS 36.101 and TS 38.101-4, Annex B) for
  uniform linear and cross-polarised panel arrays at the BS and the UT, as input `corr` of [channel.tdl](#channel.tdl)
  (TR 38.901 clause 7.7.5.2); the matrices of real arrays come from the output `corr` of [channel.cdl](#channel.cdl)
- Ports of each end in the order of the [generate_antenna](#generate_antenna) panels: the polarisation varies fastest, then the row
  (`M_P`), then the column (`N_P`). A port pair has the 0-based index `i_ut + n_ut · i_bs`, the order of a downlink
  `coeff` slice (`i_rx + n_rx · i_tx`, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`). The TS number
  the antennas with the polarisation slowest and, in 2D arrays, the column fastest, so their printed matrices list the
  pairs in another order
- For the pairs of the BS port (p, m, n) and the UT port (q, k, l), and of (p', m', n') and (q', k', l'), with M, N, K
  and L rows and columns at the BS and the UT:

  $$R = \alpha_V^{((m-m')/(M-1))^2} \alpha_H^{((n-n')/(N-1))^2} \beta_V^{((k-k')/(K-1))^2} \beta_H^{((l-l')/(L-1))^2} g$$

  with a factor 1 for a dimension of size 1; g = 0 for q ≠ q', g = 1 for q = q' and p = p', otherwise g = −γ for the
  first and +γ for the second UT polarisation
- The matrix describes the downlink (the BS is the Tx). The `uplink` of [channel.tdl](#channel.tdl) reverses the finished
  channel, whose pairs then have the index `i_bs + n_bs · i_ut`; this gives the uplink matrices of TS 36.104 and
  TS 38.104 with the pairs reordered

### Usage:
```python
R = quadriga_lib.channel.spatial_correlation( bs_ports, ut_ports, *, alpha, beta, gamma )
```

### Inputs:
- **`bs_ports`** — BS ports `[M_P, N_P, P]`: per column (vertical), per row (horizontal), and the number of
  polarisations, 1 or 2 (not the `pol` code of [generate_antenna](#generate_antenna)); missing or zero entries are 1; (N1, N2, P) in
  the TS; at most 4096 port pairs together with `ut_ports`
- **`ut_ports`** — UT ports `[M_P, N_P, P]`, as `bs_ports`
- **`alpha`** — BS correlation `[vertical, horizontal]` (α1 and α2 in the TS), in [0, 1]; one value
  for both; default: None (0)
- **`beta`** — UT correlation `[vertical, horizontal]`, in [0, 1]; one value for both; default: None (0)
- **`gamma`** — Cross-polar correlation γ between the two BS polarisations, in [−1, 1]; no effect with one
  BS polarisation; default: 0

### Output:
- **`R`** — Correlation matrix `(n_pair, n_pair)`, `n_pair = n_bs · n_ut`, complex with imaginary part 0

### Example:
```python
import quadriga_lib as qd

# TDLA30-10 with the cross-polarised high correlation, 8 BS and 2 UT ports
R = qd.channel.spatial_correlation( [4, 1, 2], [1, 1, 2], alpha=0.9, beta=0.9, gamma=0.3 )
chan = qd.channel.tdl( "TDLA30", 8, 2, time_grid=[1, 1e-3], max_doppler=10, corr=R )

# Uplink, medium correlation of TS 38.104, 4 BS and 2 UT ports; the inputs describe the downlink
R_ul = qd.channel.spatial_correlation( [4], [2], alpha=0.9, beta=0.3 )
ul = qd.channel.tdl( "TDL-A", 4, 2, corr=R_ul, uplink=True )
```

### Notes:
- **Levels of the TS** (α at the BS, β at the UT):

  | Level | α | β | γ | Arrays, direction | Source |
  | --- | --- | --- | --- | --- | --- |
  | Low | 0 | 0 | | linear, both | TS 36.101, 36.104, 38.101-4, 38.104 |
  | Medium | 0.3 | 0.9 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium | 0.9 | 0.3 | | linear, uplink | TS 36.104, 38.104 |
  | Medium A | 0.3 | 0.3874 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium B | 0.3 | 0.005154 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium C | 0 | 0.07179 | | linear, downlink | TS 38.101-4 |
  | High | 0.9 | 0.9 | | linear, both | TS 36.101, 36.104, 38.101-4, 38.104 |
  | Medium (TS 36.101: Medium A) | 0.3 | 0.6 | 0.2 | cross-polarised, downlink | TS 36.101, 38.101-4 |
  | High | 0.9 | 0.9 | 0.3 | cross-polarised, downlink | TS 36.101, 38.101-4 |
  | Low | 0 | 0 | 0 | cross-polarised, uplink (the only level) | TS 36.104, 38.104 |
- **Rounding**: the TS print the matrices with 4 digits and regularise some of them as (R + a I) / (1 + a), so that
  they stay positive semidefinite; the values returned here are not rounded and need no regularisation

### See also:
- [channel.tdl](#channel.tdl) (the TDL channels with this correlation)
- [channel.cdl](#channel.cdl) (the correlation of a CDL model between real arrays)
- [generate_antenna](#generate_antenna) (the port order of the panel arrays)

---
<a id="crossfade_segments"></a>
## crossfade_segments
Join the channels of consecutive segments of one link by a cross-fade

Also in: [C++](quadriga_lib_api_cpp.md#crossfade_segments) · [MATLAB](quadriga_lib_api_mex.md#crossfade_segments)

- Joins the "rays" channels of the segments of one link, e.g. of a track whose scenario or indoor state changes, into
  one channel; consecutive segments share the snapshots of a ramp, over which the clusters of the old segment are
  exchanged for those of the new one
- [get_channels_from_rays](#get_channels_from_rays) joins the segments of tracks with this function, the ramp centred on the row of the change

### Usage:
```python
channel = quadriga_lib.channel.crossfade_segments( segments, *, n_overlap, output, par, stack, strict )
```

### Inputs:
- **`segments`** — Channels of one link in track order, valid, with coefficients and path gains (`"rays"`), the same
  number of paths in every snapshot, equal `n_rx`, `n_tx` and `center_freq` (at most one value); list of channel
  dicts, keys in [channel](#channel)
- **`n_overlap`** — Number of snapshots at the start of each segment that are also the last snapshots of the preceding
  segment (computed at the same positions); they form the ramp. The first entry is 0, at most the snapshots of the
  preceding segment after its own shared ones; `None`: the snapshots whose Tx and Rx positions match (within 1 µm), an
  error where the positions repeat (e.g. ends that do not move); `(n_segment,)`; default: None
- **`output`** — `"taps"` (the paths summed per tap index) or `"rays"`; default: `"taps"`
- **`par`** — Unstructured data of the segments: list of dicts, one per segment, with the keys `tap`, `path_type` and
  `cluster` (uint32, one value per path, see Notes); a list that is given must have one of these keys (other keys are
  ignored); `None` = all paths NLOS, each its own cluster; default: None
- **`stack`** — Snapshot layout of the channel as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `segments`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Outputs:
- **`channel`** — The joined channel, dict, keys in [channel](#channel)

### Notes:
- **Snapshots**: segment $k$ starts with the `n_overlap[k]` snapshots of the ramp, which are also the last ones of
  segment $k - 1$; the output has $\sum_k (n_{\mathrm{snap},k} - n_{\mathrm{overlap},k})$ snapshots. Outside the
  ramps the snapshots are those of one segment
- **Paths**: entries of `par`: `path_type` gives the LOS and GR paths (without it, tap index 0 of `tap` and a tap index
  3 held by one path, without index 4 or 5, as [ssf_rays](#ssf_rays) numbers them), `cluster` the clusters, whose paths fade
  together (without it: the taps, without `tap`: each path)
- **Level**: at ramp snapshot $i$ of $n_r$, with $P_a$, $P_b$ the summed path gains of the old and new segment,
  $$G_i = P_{a,i}^{1 - w_i} P_{b,i}^{w_i}, \quad w_i = \frac{1}{2} \left( 1 + \sin\left( \left( \frac{i}{n_r + 1} - \frac{1}{2} \right) \pi \right) \right)$$
- **Exchange**: both cluster sets are scaled to $G$; the clusters of the old segment fade out and those of the new one
  in, one after another, each over a quarter of the exchange, in an order that keeps the delay and angular spreads close
  to those of the superposition of both sets (a segment with more than 32 clusters keeps its cluster order). The
  exchange takes the part of the ramp in which $G$ is within 10 dB of the weaker segment, so that no cluster exceeds its
  own power by more than 10 dB
- **LOS and GR**: one path each, with the data of the new segment (of the old one where the new one has no power),
  scaled to $G_i \left( (1 - q_i) g_a / P_a + q_i g_b / P_b \right)$, $g$ the path gain of the path and $q_i$ the
  exchanged share
- **A segment without power** at a ramp snapshot: all paths of the transition fade with $1 - w$ (old) and $w$ (new)
  in power
- **Taps**: the weighted paths summed per tap index, one set of tap slots for all snapshots (LOS, GR, NLOS); a new tap
  takes the slot of an old tap that has faded out before it enters. Slots without power hold zero coefficients and the
  smallest delay of the snapshot. The delay of a tap is the mean of its paths' delays weighted by their path gains
- **Other data**: delays as given (one reference for all segments); positions and orientations of the old segment;
  `name` and `center_freq` of segment 0; `"rays"` keep `path_length`, `polmat`, `path_angles`, `fbs_pos` and
  `lbs_pos` where all segments have them; `par`, `n_interact` and `interact_coord` are not carried
- **`par`**: the C++ channels carry these entries in their `par_data`; in Python they are the input `par`, as in
  [hdf5_write_channel](#hdf5_write_channel), with the entries of each segment as [gbsm.single_link_channel](#gbsm.single_link_channel) returns them

### See also:
- [get_channels_from_rays](#get_channels_from_rays) (joins the segments of tracks with this function)
- [gbsm.single_link_channel](#gbsm.single_link_channel) (channels of one segment)

---
<a id="export_channel_obj"></a>
## export_channel_obj
Export propagation paths to a Wavefront OBJ file for 3D visualization

Also in: [C++](quadriga_lib_api_cpp.md#export_channel_obj) · [MATLAB](quadriga_lib_api_mex.md#export_channel_obj)

- Writes the paths of ray-traced channels as tubes to an OBJ file and their colors to an MTL file of the same name
  (`.mtl` instead of `.obj`), e.g. for Blender; existing files are overwritten
- Path gain in dB: with coefficients the power summed over all antenna pairs, else from `polmat` (sum of the squared
  entries) times `path_gain` or, without it, times the free-space gain of the length of the drawn path
- The gain, clipped to `[gain_min_dB, gain_max_dB]`, sets the color (64 steps of `colormap`) and the radius (linear
  from 0 at `gain_min_dB` to `radius_max` at `gain_max_dB`, at least `radius_min`); a path with a radius up to
  0.1 mm is written as a polyline
- Paths below `gain_min_dB` or with a NaN gain, paths with non-finite coordinates and paths whose points all lie
  within twice their tube radius of the start point are left out

### Usage:
```python
quadriga_lib.channel.export_channel_obj( fn, chan, *, max_paths, gain_max_dB, gain_min_dB, colormap, \
    i_snap, radius_max, radius_min, n_edges, strict )
```

### Inputs:
- **`fn`** — Path of the OBJ file, ending in `.obj`; str or path-like
- **`chan`** — Channel; dict, keys in [channel](#channel), list or stacked layout; needs `rx_pos`,
  `tx_pos`, `center_freq`, `n_interact`, `interact_coord` and `coeff` with `delay`, or `polmat`; in the stacked
  layout, columns of `interact_coord` beyond `sum(n_interact)` are ignored; without `coeff` and `path_gain`,
  `center_freq` must be positive and finite
- **`max_paths`** — Number of the strongest paths per snapshot to export; 0 = all; default: 0
- **`gain_max_dB`** — Gain in dB of the largest radius and the last color, finite; default: -60.0
- **`gain_min_dB`** — Gain in dB of the first color, finite and below `gain_max_dB`; weaker paths are left out;
  default: -140.0
- **`colormap`** — Name of the colormap: jet, parula, winter, hot, turbo, copper, spring, cool, gray, autumn, summer;
  default: `"jet"`
- **`i_snap`** — 0-based indices of the snapshots to export; `(n,)`; default: `None` (all snapshots)
- **`radius_max`** — Tube radius in m at `gain_max_dB`, finite, >= 0; default: 0.05
- **`radius_min`** — Smallest tube radius in m, finite, >= 0; at most `radius_max` (a larger value is reduced to
  it); default: 0.01
- **`n_edges`** — Vertices of the tube cross-section, >= 3; default: 5
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

---
<a id="freq_response"></a>
## freq_response
Frequency response of a MIMO channel at the given subcarriers

Also in: [C++](quadriga_lib_api_cpp.md#freq_response) · [MATLAB](quadriga_lib_api_mex.md#freq_response)

- The frequency response of one snapshot at the subcarriers $k$: $H_k = \sum_l a_l \, e^{-j 2\pi f_k \tau_l}$ with the
  offset $f_k$ = `bandwidth` · `pilot_grid[k]` from the carrier
- The snapshots are list items, computed in parallel; the number of paths may differ between them
- For a multi-frequency channel and absolute carrier frequencies, use [freq_response_mf](#freq_response_mf)
- Precision: the phase is reduced to one period in double precision; sin / cos, coefficients and sums are single
  precision

### Usage:
```python
hmat = quadriga_lib.channel.freq_response( coeff, delay, pilot_grid, bandwidth, *, i_snap, use_kernel )
```

### Inputs:
- **`coeff`** — Complex coefficients; list of `n_snap` arrays `(n_rx, n_tx, n_path)`
- **`delay`** — Delays in s; list of `n_snap` arrays `(n_rx, n_tx, n_path)` or `(1, 1, n_path)`
- **`pilot_grid`** — Subcarrier positions relative to the bandwidth, finite: 0 = carrier, 1 = carrier + `bandwidth`;
  `(n_carrier,)`; `np.linspace(0, 1, n)` gives `n` evenly spaced carriers
- **`bandwidth`** — Bandwidth in Hz, finite and >= 0
- **`i_snap`** — 0-based indices of the snapshots to compute; `(n_out,)`; default: `None` (all snapshots)
- **`use_kernel`** — Kernel: 0 = auto (AVX2 if available, else GENERIC), 1 = GENERIC, 2 = AVX2 (raises if
  unavailable); default: 0

### Output:
- **`hmat`** — Complex frequency response; complex128; `(n_rx, n_tx, n_carrier, n_out)`; the selected snapshots must
  have equal `n_rx` and `n_tx`

### See also:
- [freq_response_mf](#freq_response_mf) (multi-frequency channel, absolute carrier frequencies)
- [calc_eigenvalues](#calc_eigenvalues) (eigenvalues of the channel covariance)
- [channel.spherical](#channel.spherical) (coefficients and delays)
- [quantize_delays](#quantize_delays) (delays on a tap grid, for time-domain processing)

---
<a id="freq_response_mf"></a>
## freq_response_mf
Frequency response of a MIMO channel from coefficients sampled at several frequencies

Also in: [C++](quadriga_lib_api_cpp.md#freq_response_mf) · [MATLAB](quadriga_lib_api_mex.md#freq_response_mf)

- The frequency response of one snapshot of a multi-frequency channel at the absolute carrier frequencies
  $f_k$ = `freq_new[k]`: the coefficients of each path are interpolated from the input frequencies `freq` to $f_k$
  and the delay phase is applied there, $H_k = \sum_l \tilde a_l(f_k) \, e^{-j 2\pi f_k \tau_l}$
- Interpolation between the two neighbouring input frequencies: amplitude linear, phase along the shorter arc
  (SLERP); constant outside the range of `freq`
- `remove_delay_phase = True` interpolates the envelope $a_l(f_i) \, e^{j 2\pi f_i \tau_l}$ instead of $a_l(f_i)$, so
  that the delay phase the channel generators include is not interpolated
- The snapshots are list items, computed in parallel; the number of paths may differ between them

### Usage:
```python
hmat = quadriga_lib.channel.freq_response_mf( coeff, delay, freq, freq_new, *, remove_delay_phase, \
    i_snap, use_kernel )
```

### Inputs:
- **`coeff`** — Complex coefficients; list of `n_snap` arrays `(n_rx, n_tx, n_path, n_freq)`, for `n_freq = 1` also
  `(n_rx, n_tx, n_path)`
- **`delay`** — Delays in s; list of `n_snap` arrays `(n_rx, n_tx, n_path)` or `(1, 1, n_path)` (a 4th dimension of
  length `n_freq` is allowed, only the first frequency is used)
- **`freq`** — Input frequencies in Hz, finite, strictly ascending; `(n_freq,)`
- **`freq_new`** — Output carrier frequencies in Hz, finite; `(n_carrier,)`
- **`remove_delay_phase`** — Remove the delay phase from the coefficients before the interpolation: `True` for the
  coefficients of [channel.multifreq](#channel.multifreq) and [channel.spherical](#channel.spherical), `False` for coefficients without delay phase;
  default: `True`
- **`i_snap`** — 0-based indices of the snapshots to compute; `(n_out,)`; default: `None` (all snapshots)
- **`use_kernel`** — Kernel of the sin / cos and SLERP evaluation: 0 = auto (AVX2 if available, else GENERIC),
  1 = GENERIC, 2 = AVX2 (raises if unavailable); default: 0

### Output:
- **`hmat`** — Complex frequency response; complex128; `(n_rx, n_tx, n_carrier, n_out)`; the selected snapshots must
  have equal `n_rx` and `n_tx`

### Notes:
- With `remove_delay_phase = True`, generate the channels with `use_absolute_delays = True`: their coefficients carry
  the phase of the absolute path length also when `delay` holds relative delays. With relative delays the phase of
  the Tx-Rx distance stays in the coefficients and is interpolated across `freq`, which gives wrong phases (the
  magnitudes stay right) unless the spacing of `freq` is far below $c$ / (Tx-Rx distance)
- One input frequency: the coefficients apply at all carriers; with `remove_delay_phase = True` the result is that of
  [freq_response](#freq_response) with `bandwidth` · `pilot_grid` = `freq_new - freq`
- Precision: the delay phase is reduced to one period in double precision (and removed in double precision with
  `remove_delay_phase`); sin / cos of the output phase and the interpolation are single
  precision, the sums double precision

### See also:
- [freq_response](#freq_response) (single-frequency coefficients, carriers relative to the bandwidth)
- [calc_eigenvalues](#calc_eigenvalues) (eigenvalues of the channel covariance)
- [channel.multifreq](#channel.multifreq) (multi-frequency channel)

---
<a id="hdf5_create_file"></a>
## hdf5_create_file
Create a new HDF5 channel file with a given storage layout

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_create_file) · [MATLAB](quadriga_lib_api_mex.md#hdf5_create_file)

- Creates a channel file with `nx · ny · nz · nw` empty slots; the slot count is fixed, [hdf5_reshape_layout](#hdf5_reshape_layout) changes
  only the dimensions
- [hdf5_write_channel](#hdf5_write_channel) and [hdf5_write_dset](#hdf5_write_dset) create a missing file themselves, with the layout that just holds their
  slots; this function sets any other one
- Standard HDF5 readers open the file, see [HDF5 channel file format](formats/hdf5_channel.md); change it only with
  the functions of this section

### Usage:
```python
quadriga_lib.channel.hdf5_create_file( fn, nx, ny, nz, nw )
```

### Inputs:
- **`fn`** — File name, str or path-like; the file must not exist
- **`nx`** — Number of slots along x, at least 1; default: 65536
- **`ny`**, **`nz`**, **`nw`** — Number of slots along y, z and w, each at least 1; at most 4294967295 (2^32 - 1)
  slots in total; default: 1

### See also:
- [hdf5_write_channel](#hdf5_write_channel) (writes channels into slots)
- [hdf5_read_layout](#hdf5_read_layout) (reads the layout and the occupied slots)

---
<a id="hdf5_read_channel"></a>
## hdf5_read_channel
Read channel objects from one or several slots of an HDF5 channel file

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_read_channel) · [MATLAB](quadriga_lib_api_mex.md#hdf5_read_channel)

- Returns the channels of the selected slots that hold data as a list of dicts `chan`, and their unstructured data as
  a list of dicts `par` of the same length
- `ix`, `iy`, `iz` and `iw` select the slots along each dimension; the selection is every combination, in
  column-major order (`ix` fastest), and empty slots are skipped ([hdf5_read_layout](#hdf5_read_layout) tells which slots hold data)
- `i_snap` reads only the given snapshots of every selected slot (see Notes)

### Usage:
```python
chan, par = quadriga_lib.channel.hdf5_read_channel( fn, ix, iy, iz, iw, *, i_snap, stack )
```

### Inputs:
- **`fn`** — File name of an existing channel file, str or path-like
- **`ix`**, **`iy`**, **`iz`**, **`iw`** — Slot indices along x, y, z and w, 0-based, inside the layout; int or
  array; default: `None` (all slots of the dimension)
- **`i_snap`** — Snapshot indices, 0-based, any order, repeats allowed, below `n_snap` of every selected slot that
  has snapshots; `(n_out,)`; default: `None` (all snapshots)
- **`stack`** — `False`: members with one entry per snapshot are lists of arrays; `True`: one array with the
  snapshot on the last axis, zero-padded to the largest number of paths; default: `False`

### Outputs:
- **`chan`** — Channels, one per selected slot that holds data; list of dicts, keys in [channel](#channel)
- **`par`** — Unstructured data, one dict per entry of `chan` (empty if the slot has none); keys are the dataset
  names without the prefix `par_`, values as [hdf5_read_dset](#hdf5_read_dset) returns them

### Notes:
- **Snapshot selection**: members with one entry per snapshot are sliced, also positions, orientations and
  `center_freq` stored per snapshot; values stored once and the unstructured data are kept. A slot without snapshots
  (only unstructured data) ignores `i_snap`
- **Round trip** with [hdf5_write_channel](#hdf5_write_channel): the values come back in single precision; empty orientations come back as
  `(3, 1)` zeros
- **Unstructured data**: the datasets of the slot with the prefix `par_`; datasets of another prefix are not read
- **Errors**: a missing file, an index outside the layout, an index in `i_snap` beyond the snapshots of a slot, or a
  file that is not a channel file of the [HDF5 channel file format](formats/hdf5_channel.md#hdf5-compatibility)

### See also:
- [hdf5_read_layout](#hdf5_read_layout) (finds the occupied slots)
- [hdf5_write_channel](#hdf5_write_channel) (writes channels)

---
<a id="hdf5_read_dset"></a>
## hdf5_read_dset
Read an unstructured dataset from a slot of an HDF5 channel file

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_read_dset) · [MATLAB](quadriga_lib_api_mex.md#hdf5_read_dset)

- Reads the dataset `prefix + name` of slot `(ix, iy, iz, iw)`, e.g. `par_carrier_frequency`
- The type follows the stored dataset: str for a string, a Python number for a scalar, an array `(n,)` for a 1D
  dataset (also with one element), else an array of the stored shape; dtypes float32, float64, int32, uint32, int64,
  uint64

### Usage:
```python
dset = quadriga_lib.channel.hdf5_read_dset( fn, name, ix, iy, iz, iw, *, prefix )
```

### Inputs:
- **`fn`** — File name of an existing channel file, str or path-like
- **`name`** — Dataset name without the prefix, e.g. `'carrier_frequency'`; str
- **`ix`**, **`iy`**, **`iz`**, **`iw`** — Slot index along x, y, z and w, 0-based; default: 0
- **`prefix`** — Prefix of the dataset name; `''` reads `name` as given; str; default: `'par_'`

### Output:
- **`dset`** — The dataset; `None` if the slot is empty or outside the layout or has no such dataset

### See also:
- [hdf5_read_dset_names](#hdf5_read_dset_names) (lists the datasets of a slot)
- [hdf5_write_dset](#hdf5_write_dset) (writes a dataset)

---
<a id="hdf5_read_dset_names"></a>
## hdf5_read_dset_names
Read the names of the unstructured datasets of a slot of an HDF5 channel file

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_read_dset_names) · [MATLAB](quadriga_lib_api_mex.md#hdf5_read_dset_names)

- Lists the datasets of slot `(ix, iy, iz, iw)` whose names start with `prefix`, without the prefix, in the order
  they were written

### Usage:
```python
names = quadriga_lib.channel.hdf5_read_dset_names( fn, ix, iy, iz, iw, *, prefix )
```

### Inputs:
- **`fn`** — File name of an existing channel file, str or path-like
- **`ix`**, **`iy`**, **`iz`**, **`iw`** — Slot index along x, y, z and w, 0-based; default: 0
- **`prefix`** — Prefix of the listed names; `''` lists all datasets with their full names; str; default: `'par_'`

### Output:
- **`names`** — Dataset names; list of str, empty if the slot is empty or outside the layout or has none

### See also:
- [hdf5_read_dset](#hdf5_read_dset) (reads a dataset by name)
- [hdf5_write_dset](#hdf5_write_dset) (writes a dataset)

---
<a id="hdf5_read_layout"></a>
## hdf5_read_layout
Read the storage layout of an HDF5 channel file

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_read_layout) · [MATLAB](quadriga_lib_api_mex.md#hdf5_read_layout)

- Returns the dimensions of the slot grid and the slots that hold data
- A missing file gives `[0, 0, 0, 0]`, so the function also tests whether a file exists; a file that is not a channel
  file raises an error

### Usage:
```python
storage_dims, has_data = quadriga_lib.channel.hdf5_read_layout( fn )
```

### Input:
- **`fn`** — File name, str or path-like

### Outputs:
- **`storage_dims`** — Layout `[nx, ny, nz, nw]`; int64; `(4,)`
- **`has_data`** — 1 for the slots that were written, also with an empty channel, else 0; uint32; `(nx, ny, nz, nw)`

### See also:
- [hdf5_create_file](#hdf5_create_file) (creates a file with a given layout)
- [hdf5_reshape_layout](#hdf5_reshape_layout) (changes the dimensions)

---
<a id="hdf5_reshape_layout"></a>
## hdf5_reshape_layout
Reshape the storage layout of an existing HDF5 channel file

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_reshape_layout) · [MATLAB](quadriga_lib_api_mex.md#hdf5_reshape_layout)

- Sets new dimensions `[nx, ny, nz, nw]` with the slot count `nx · ny · nz · nw` of the file
- The data stays in place: the slot with the linear index `ix + nx * (iy + ny * (iz + nz * iw))` keeps its channel,
  which gets the slot index of that position in the new layout

### Usage:
```python
quadriga_lib.channel.hdf5_reshape_layout( fn, nx, ny, nz, nw )
```

### Inputs:
- **`fn`** — File name of an existing channel file, str or path-like
- **`nx`** — New number of slots along x
- **`ny`**, **`nz`**, **`nw`** — New number of slots along y, z and w; default: 1

### See also:
- [hdf5_create_file](#hdf5_create_file) (sets the layout of a new file)
- [hdf5_read_layout](#hdf5_read_layout) (reads the layout)

---
<a id="hdf5_write_channel"></a>
## hdf5_write_channel
Write channel objects to one or several slots of an HDF5 channel file

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_write_channel) · [MATLAB](quadriga_lib_api_mex.md#hdf5_write_channel)

- Stores `chan[k]` with the unstructured data `par[k]` in slot `(ix[k], iy[k], iz[k], iw[k])`; a scalar index
  applies to all channels
- A missing file is created with the layout that just holds the slots (the largest index + 1 per dimension);
  [hdf5_create_file](#hdf5_create_file) sets another layout
- A slot that holds data is replaced completely: its old channel and all its unstructured datasets, also those added
  with [hdf5_write_dset](#hdf5_write_dset), are removed
- All inputs are checked before anything is written, so a failing check leaves the file unchanged

### Usage:
```python
code = quadriga_lib.channel.hdf5_write_channel( fn, chan, par, ix, iy, iz, iw, *, strict )
```

### Inputs:
- **`fn`** — File name, str or path-like
- **`chan`** — Channels to write, valid; a channel dict or a non-empty list of `n_chan` dicts, keys in
  [channel](#channel). Members with one entry per snapshot as a list of arrays or as one array with the snapshot on
  the last axis (`stack = True` of [hdf5_read_channel](#hdf5_read_channel)), detected per key; the coefficients as complex `coeff`
- **`par`** — Unstructured data; a dict or a list of `n_chan` dicts: a key is a dataset name (stored with the prefix
  `par_`), the values follow the type rules of [hdf5_write_dset](#hdf5_write_dset), `None` values are skipped; default: `None`
  (none)
- **`ix`** — Slot index along x, 0-based; int or `n_chan` entries; default: `None` (`0 ... n_chan - 1`)
- **`iy`**, **`iz`**, **`iw`** — Slot indices along y, z and w, 0-based; int or `n_chan` entries; default:
  `None` (0)
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `chan`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Output:
- **`code`** — `0` if the slot was empty, `1` if its data was replaced; int64; `(n_chan,)`

### Notes:
- A channel without data and without `par` entries replaces the data of an occupied slot (it then reads as an empty
  channel, and [hdf5_read_layout](#hdf5_read_layout) reports it as written); it leaves an empty slot as it is and does not create a
  missing file
- The space of replaced data is not reused, so the file does not shrink; copying the channels into a new file reclaims
  it
- Files are not locked: one writer per file at a time, also for [hdf5_write_dset](#hdf5_write_dset) and [hdf5_reshape_layout](#hdf5_reshape_layout).
  Reading is safe while no one writes

### See also:
- [hdf5_read_channel](#hdf5_read_channel) (reads the channels back)
- [hdf5_create_file](#hdf5_create_file) (creates a file with a given layout)

---
<a id="hdf5_write_dset"></a>
## hdf5_write_dset
Write an unstructured dataset to a slot of an HDF5 channel file

Also in: [C++](quadriga_lib_api_cpp.md#hdf5_write_dset) · [MATLAB](quadriga_lib_api_mex.md#hdf5_write_dset)

- Adds the dataset `prefix + name` to slot `(ix, iy, iz, iw)`; everything else stored in the slot stays. An empty
  slot gets a channel without structured data
- A missing file is created with the layout `(ix + 1, iy + 1, iz + 1, iw + 1)`; [hdf5_create_file](#hdf5_create_file) sets another
  layout
- A dataset is written once: a dataset of the same name in the slot raises an error. A later [hdf5_write_channel](#hdf5_write_channel) to
  the slot removes it with the rest of the slot
- Invalid names and types raise an error before the file is changed
- [hdf5_read_channel](#hdf5_read_channel) returns the datasets with the prefix `par_` as the unstructured data `par`; [hdf5_read_dset](#hdf5_read_dset)
  reads each one back

### Usage:
```python
quadriga_lib.channel.hdf5_write_dset( fn, name, data, ix, iy, iz, iw, *, prefix )
```

### Inputs:
- **`fn`** — File name, str or path-like
- **`name`** — Dataset name without the prefix, not empty; `prefix + name` holds only letters, digits and `_`, at
  most 65000 characters; str
- **`data`** — A str; a Python float (stored as float64), int or bool (stored as int64, a bool as 0 or 1); a numpy
  scalar, or a numpy array with 0 to 3 dimensions in any memory layout and byte order; dtypes float32, float64, int32,
  uint32, int64, uint64, other dtypes (e.g. int16, bool, complex) raise an error. A 1D array is stored as a vector and
  comes back with shape `(n,)`, also with one element; 2D and 3D arrays keep their shape, also `(n, 1)` and `(1, 1)`
- **`ix`**, **`iy`**, **`iz`**, **`iw`** — Slot index along x, y, z and w, 0-based; inside the layout of an
  existing file; default: 0
- **`prefix`** — Prefix of the dataset name; `''` stores `name` without a prefix; str; default: `'par_'`

### See also:
- [hdf5_read_dset](#hdf5_read_dset) (reads a dataset by name)
- [hdf5_read_dset_names](#hdf5_read_dset_names) (lists the datasets of a slot)

---
<a id="qrt_file_parse"></a>
## qrt_file_parse
Read metadata from a QRT file

Also in: [C++](quadriga_lib_api_cpp.md#qrt_file_parse) · [MATLAB](quadriga_lib_api_mex.md#qrt_file_parse)

- Reads the header of a QRT file: counts, names, frequencies, the positions and orientations of the CIRs and the
  origins, and the file version; no path data
- A file without destinations reports one destination `RX` that owns all CIRs
- Raises an error for a file that cannot be opened, is not a [QRT file](formats/qrt.md), or is
  truncated or corrupt

### Usage:
```python
n_cir, n_orig, n_dest, n_freq, cir_offset, orig_names, dest_names, version, center_freq, \
    cir_pos, cir_orientation, orig_pos, orig_orientation = quadriga_lib.channel.qrt_file_parse( fn )
```

### Input:
- **`fn`** — File name, str or path-like

### Outputs:
- **`n_cir`** — Number of CIRs of each origin; int
- **`n_orig`** — Number of origin slots; int
- **`n_dest`** — Number of destinations, at least 1; int
- **`n_freq`** — Number of frequencies; int
- **`cir_offset`** — Number of CIRs before each destination, i.e. the 0-based index of its first CIR; int64;
  `(n_dest,)`
- **`orig_names`** — Origin names, empty for a slot not written yet; list of str of length `n_orig`
- **`dest_names`** — Destination names; list of str of length `n_dest`
- **`version`** — File version: 5 (EM) or 6 (scalar); int
- **`center_freq`** — Frequencies in Hz; float32; `(n_freq,)`
- **`cir_pos`** — CIR positions in m; float32; `(n_cir, 3)`
- **`cir_orientation`** — CIR orientations (bank, tilt, heading) in rad; float32; `(n_cir, 3)`
- **`orig_pos`** — Origin positions in m, zeros for a slot not written yet; float32; `(n_orig, 3)`
- **`orig_orientation`** — Origin orientations (bank, tilt, heading) in rad; float32; `(n_orig, 3)`

### See also:
- [qrt_file_read](#qrt_file_read) (reads CIRs)

---
<a id="qrt_file_read"></a>
## qrt_file_read
Read the paths of CIRs from a QRT file

Also in: [C++](quadriga_lib_api_cpp.md#qrt_file_read) · [MATLAB](quadriga_lib_api_mex.md#qrt_file_read)

- Reads the paths of a list of CIRs of one origin, with the positions and orientations of both ends: the inputs of
  [channel.spherical](#channel.spherical) (`fbs_pos`, `lbs_pos`, `path_gain`, `path_length`, `polmat`) or [channel.planar](#channel.planar) (the
  angles)
- Reads in chunks of 16 CIRs: besides the outputs, at most two chunks are held in memory
- `uplink` swaps the ends: the origin becomes the receiver (see Notes)

### Usage:
```python
center_freq, tx_pos, tx_orientation, rx_pos, rx_orientation, fbs_pos, lbs_pos, path_gain, \
    path_length, polmat, aod, eod, aoa, eoa, path_coord, n_interact, coord, \
    interact_type = quadriga_lib.channel.qrt_file_read( fn, i_cir, i_orig, *, uplink, normalize_polmat )
```

### Inputs:
- **`fn`** — File name, str or path-like
- **`i_cir`** — CIR indices, 0-based, below `n_cir`; `(n_out,)`; default: `None` (all CIRs of the file)
- **`i_orig`** — Origin index, 0-based, below `n_orig`; int; default: 0
- **`uplink`** — `False`: origin = Tx, destination = Rx; `True`: origin = Rx, destination = Tx; default: `False`
- **`normalize_polmat`** — Scaling of `polmat` and `path_gain`, bool (see Notes); default: `True`

### Outputs:
- **`center_freq`** — Frequencies in Hz; `(n_freq,)`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `(3, n_out)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientations (bank, tilt, heading) in rad; `(3, n_out)`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m: the first and the last interaction
  point, the midpoint of Tx and Rx for a LOS path; list of `n_out` arrays `(3, n_path)`
- **`path_gain`** — Path gain, linear (see Notes); list of `n_out` arrays `(n_path, n_freq)`
- **`path_length`** — Length of the polyline from the Tx through the interaction points to the Rx in m; list of
  `n_out` arrays `(n_path,)`
- **`polmat`** — Polarization transfer matrix; list of `n_out` arrays `(8, n_path, n_freq)`; version 6: the
  complex scalar coefficient, `(2, n_path, n_freq)`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Azimuth and elevation of departure (at the Tx) and arrival (at the
  Rx) in rad; list of `n_out` arrays `(n_path,)`
- **`path_coord`** — Points of each path from the Tx through the interaction points to the Rx; list of `n_out` lists
  of `n_path` arrays `(3, n_interact + 2)`
- **`n_interact`** — Number of interaction points of each path, 0 = LOS; list of `n_out` int64 arrays `(n_path,)`
- **`coord`** — Interaction points of all paths, concatenated in path order; list of `n_out` float32 arrays
  `(3, sum(n_interact))`
- **`interact_type`** — Interaction type codes (see [QRT file format: stored values](formats/qrt.md#qrt-stored-values)),
  concatenated like `coord`; list of `n_out` uint8 arrays `(sum(n_interact),)`

### Notes:
- **Path gain**: the file stores per path the coefficients with the interaction (material) losses; the reader adds the
  propagation loss of the path length $d$, for EM files (version 5) the free-space loss
  $\mathrm{PL} = 32.45 + 20 \log_{10}(f / \mathrm{GHz}) + 20 \log_{10}(d / \mathrm{m})$ dB, for scalar files (version 6)
  the spherical spreading and the air absorption $\alpha(f)$ of ISO 9613-1 at 20 °C, 50 % humidity and 1 atm,
  $\mathrm{PL} = 20 \log_{10}(d / \mathrm{m}) + \alpha(f) \, d$ dB. With $p$ the larger column power of the stored
  matrix (version 6: the power of the coefficient):
  | `normalize_polmat` | `polmat` | `path_gain` |
  | ------------------ | -------- | ----------- |
  | `False` | As stored | $10^{-\mathrm{PL}/10}$ |
  | `True` | Stored matrix divided by $\sqrt{p}$: largest column power 1 (uplink: row power) | $p \cdot 10^{-\mathrm{PL}/10}$ |

- **Uplink**: `polmat` is the transpose of the downlink matrix (reciprocal channel, no conjugation) with the same
  `path_gain`; positions, orientations, angles, `fbs_pos`, `lbs_pos` and `path_coord` swap their ends.
  `n_interact`, `coord` and `interact_type` keep the stored order from the origin to the destination, and the type
  codes describe that traversal
- An origin slot that is not written yet gives zero positions and orientations and no paths
- **Errors**: an index out of range raises `ValueError`; a file that cannot be opened, is not a
  [QRT file](formats/qrt.md), or is truncated or corrupt (counts or offsets beyond the file, path
  blocks of different CIRs that overlap) raises `RuntimeError`. A message about one requested CIR starts with
  `Snapshot <k>: `, with `k` its position in `i_cir`

### See also:
- [qrt_file_parse](#qrt_file_parse) (metadata without path data)
- [channel.spherical](#channel.spherical) (coefficients from the paths)
- [channel.planar](#channel.planar) (coefficients from the angles)

---
<a id="quantize_delays"></a>
## quantize_delays
Map the path delays to a tap grid by two-tap interpolation

Also in: [C++](quadriga_lib_api_cpp.md#quantize_delays) · [MATLAB](quadriga_lib_api_mex.md#quantize_delays)

- For time-domain processing with a tapped delay line: a path with delay $\tau$ and coefficient $a$ goes to the two
  neighbouring taps $\lfloor \tau / \Delta \rfloor$ and $\lfloor \tau / \Delta \rfloor + 1$ of the grid with the
  spacing $\Delta$ = `tap_spacing`, with the coefficients $a \, (1 - \delta)^\alpha$ and $a \, \delta^\alpha$, where
  $\delta$ is the fractional offset of $\tau / \Delta$ and $\alpha$ = `power_exponent`; the coefficients change smoothly
  when a delay crosses a tap
- $\alpha = 1$ interpolates linearly (narrowband), $\alpha = 0.5$ keeps the power of each path (wideband)
- A grid holds the taps with power, at most `max_taps`: all taps of the interpolation if they fit, else the nearest
  taps of the paths, strongest first, and the remaining places for the strongest other taps. A path whose two taps
  are not both in the grid goes to its nearest tap with its full coefficient, or is dropped if that tap is not in the
  grid either
- If every delay is within 1 % of the spacing from a tap, each path goes to its nearest tap with its full coefficient
- All snapshots of the output have the same number of taps `n_taps`, the size of the largest grid; the taps beyond a
  shorter grid have zero coefficients and delay 0, taps that are zero in all snapshots at the end are removed

### Usage:
```python
coeff_q, delay_q = quadriga_lib.channel.quantize_delays( coeff, delay, *, tap_spacing, max_taps, \
    power_exponent, fix_taps, stack )
```

### Inputs:
- **`coeff`** — Complex coefficients; list of `n_snap` arrays `(n_rx, n_tx, n_path_s)`, at least one; `n_path_s` may
  differ between the snapshots, `n_rx` and `n_tx` (>= 1) not
- **`delay`** — Delays in s; list of `n_snap` arrays `(n_rx, n_tx, n_path_s)` or `(1, 1, n_path_s)`, one of the two
  forms for all snapshots; finite, above `-tap_spacing / 2` and below `2^31` · `tap_spacing`
- **`tap_spacing`** — Tap spacing in s, > 0 and finite; 5 ns is a sampling rate of 200 MHz; default: 5e-9
- **`max_taps`** — Largest number of taps of a grid; 0 = unlimited; default: 48
- **`power_exponent`** — Interpolation exponent $\alpha$, > 0; default: 1.0
- **`fix_taps`** — Which coefficients share a grid; default: 0

  | Value | Grid |
  | ----- | ---- |
  | 0 | One grid per antenna pair and snapshot |
  | 1 | One grid for all antenna pairs and snapshots |
  | 2 | One grid per snapshot for all its antenna pairs; the grids of the snapshots differ |
  | 3 | One grid per antenna pair for all snapshots |

- **`stack`** — `True`: the outputs as 4D arrays with the snapshots on the last axis; `False`: as lists with one array
  per snapshot; default: `False`

### Outputs:
- **`coeff_q`** — Complex coefficients per tap; complex128; list of `n_snap` arrays `(n_rx, n_tx, n_taps)`, or
  `(n_rx, n_tx, n_taps, n_snap)` with `stack`
- **`delay_q`** — Tap delays in s; list of `n_snap` arrays `(n_rx, n_tx, n_taps)`, or `(n_rx, n_tx, n_taps, n_snap)`
  with `stack`; `(1, 1, n_taps)` and `(1, 1, n_taps, n_snap)` for delays `(1, 1, n_path_s)` with `fix_taps` 1 or 2

### Notes:
- Negative delays: delays in `(-tap_spacing / 2, 0)` count as 0, all their power goes to tap 0 (the error is below
  `tap_spacing / 2`, as for rounding to the nearest tap)
- Relative delays (`use_absolute_delays = False` in [channel.spherical](#channel.spherical), [channel.planar](#channel.planar) and
  [channel.multifreq](#channel.multifreq)) are negative for element pairs that are closer to each other than the phase centres, by up
  to (half the Tx array size + half the Rx array size) / propagation speed. They stay above `-tap_spacing / 2` only
  while these half sizes add up to less than about 0.75 m for radio at 5 ns taps, or 3.6 mm for sound at 48 kHz
  taps, i.e. practically never for acoustic arrays: use absolute delays then
- The upper limit of `2^31` taps is e.g. 10.7 s at 5 ns or 12.4 h at 48 kHz; run time and memory depend on the
  number of paths and taps, not on the delay values

### See also:
- [freq_response](#freq_response) (frequency response of the paths or taps)
- [calc_delay_spread](#calc_delay_spread) (delay spread, with an optional delay granularity)

---

<a id="sec-channel-generators"></a>
# Channel generators

The functions of this section compute the channel coefficients of a link from its propagation paths and the antenna
arrays at both ends. They apply the antenna patterns, the polarization and the motion of the antennas, and return the
coefficients and delays that the functions of section "Channel data and processing" work with. The coefficients are
given per port pair: `n_tx` and `n_rx` count the ports of the arrays, after their port weights.

**Generators:**

- [channel.spherical](#channel.spherical): paths given by their first- and last-bounce scatterers; each antenna element sees the path
  from its own position (spherical wavefronts), so it covers large arrays and short distances
- [channel.planar](#channel.planar): paths given by their departure and arrival angles; all elements of an array see the same
  direction (planar wavefronts)
- [channel.multifreq](#channel.multifreq): as [channel.spherical](#channel.spherical), at several frequencies with frequency-dependent antennas, path gains
  and polarization, for radio and acoustic waves
- [channel.irs](#channel.irs): paths over an intelligent reflecting surface (IRS), from two path sets that meet at the IRS array
- [channel.ieee_indoor](#channel.ieee_indoor): complete channels of the IEEE TGn, TGac, TGah and TGax indoor models
- [channel.tr38901](#channel.tr38901): complete channels of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF) in one call
- [channel.cdl](#channel.cdl): channels of the CDL models of 3GPP TR 38.901 and the NTN models of TR 38.811 for link-level
  simulations, with real antenna arrays
- [channel.tdl](#channel.tdl): channels of the TDL models of 3GPP TR 38.901 and the NTN models of TR 38.811, and the test profiles
  of TS 38.101-4, TS 36.101 and TS 38.101-5 for link-level simulations, with fading per port pair, optionally correlated
  with a matrix from [channel.spatial_correlation](#channel.spatial_correlation)

The paths come from a ray tracer (e.g. [qrt_file_read](#qrt_file_read)), from the geometry-based stochastic model, or from the user.
For complete channels of a network layout, see [get_channels_layout](#get_channels_layout).

All functions of this section are in the submodule `quadriga_lib.channel`, without the prefix `get_channels_` of their
C++ and MATLAB names: `get_channels_spherical` is called as `quadriga_lib.channel.spherical`. The arrays are arrayant
dicts ([arrayant](#arrayant)); the coefficients are returned as complex arrays.

**Terms** (full list in the [Glossary](quadriga_lib_api_cpp.md#glossary)):

- **Path gain**: the linear power gain of a path without antennas, `(n_path,)`
- **Path length**: the length of a path from the Tx to the Rx phase center in m, which sets its delay
- **Polarization transfer matrix** `polmat`: the Jones matrix of each path, `(8, n_path)` with interleaved real and
  imaginary parts (Glossary, "Polarization")
- **Absolute delays**: `use_absolute_delays = True` keeps the LOS delay in all paths; otherwise the delays are
  relative to the LOS path
- **Vector form**: [channel.planar](#channel.planar) and [channel.spherical](#channel.spherical) take the path inputs of several snapshots as lists of
  arrays, one per snapshot, and return lists

---
<a id="channel.cdl"></a>
## channel.cdl
Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_cdl) · [MATLAB](quadriga_lib_api_mex.md#get_channels_cdl)

- The clustered delay line (CDL) models of 3GPP TR 38.901 clause 7.7.1 for link-level simulations: fixed clusters with
  delays, powers and angles, seen by the given Tx and Rx arrays. Each row of the model table is one path; the LOS path
  is the first one of CDL-D and CDL-E
- Also the NTN-CDL models of TR 38.811 clause 6.9.1 for satellite links, at the satellite elevation of the tables
  (50 degrees) or another one set by `mean_deg` (Notes); the LOS path is the first one of NTN-CDL-C and NTN-CDL-D
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), angle
  translation and scaling (7.7.5.1), delay window, power normalisation; rows without power are removed. Then each
  cluster gets 20 rays with a random coupling of their angles and random polarisation phases, drawn anew for each of
  the `n_drop` realisations; the ends can move
- Clause, equation and table numbers without a document are those of TR 38.901

### Usage:
```python
chan = quadriga_lib.channel.cdl( tx_array, rx_array, model, center_freq, *, n_drop, seed, ds_kf, time_grid, \
    tx_velocity, rx_velocity, tx_orientation, rx_orientation, spread_deg, mean_deg, window, uplink, normalize, \
    keep_los, scale_rays, return_corr, stack, strict )

# With the spatial correlation
chan, corr = quadriga_lib.channel.cdl( ..., return_corr=True )
```

### Inputs:
- **`tx_array`** — Tx antenna array, the BS (the departure side of the tables), arrayant dict, keys in
  [arrayant](#arrayant), `n_tx` ports
- **`rx_array`** — Rx antenna array, the UT (the arrival side), arrayant dict, `n_rx` ports
- **`model`** — `"CDL-A"` to `"CDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-CDL-A"` to `"NTN-CDL-D"` of
  TR 38.811 (C and D have a LOS path)
- **`center_freq`** — Carrier frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not checked) with a
  bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns; K-factor in
  dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model
  value (CDL-D 8.98, CDL-E 9.27, NTN-CDL-C 10.0, NTN-CDL-D 7.0 dB); -inf removes the LOS path (not with
  `normalize=False`), inf leaves only the LOS path; nan or missing: default; default: None
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `None` = one snapshot;
  default: None
- **`tx_velocity`**, **`rx_velocity`** — Cartesian velocity `[v_x, v_y, v_z]` of each end in m/s in the GCS (speed and
  direction, not angles), 3 values; the Doppler shift of a ray is positive when the end moves along its departure (Tx)
  or arrival (Rx) direction; default: None (0)
- **`tx_orientation`**, **`rx_orientation`** — Euler angles (bank, tilt, heading) of the arrays in rad, 3 values;
  default: None (0)
- **`spread_deg`** — Cluster angular spreads `[ASD, ASA, ESD, ESA]` in degrees, >= 0 (TR 38.901 Annex A.5): the angles
  are scaled around their mean to reach them; a spread the model cannot reach raises; nan or missing: not scaled;
  default: None
- **`mean_deg`** — Cluster mean angles `[AOD, AOA, EOD, EOA]` in degrees (eq. 7.7-5); a mean without a spread shifts the
  angles; nan or missing: the model mean; NTN models: the EOD entry is minus the satellite elevation (Notes); default:
  None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their power,
  both limits included (our reading of the brick-wall window of 7.7.1); default: None (none)
- **`uplink`** — Return the uplink (Notes); all inputs still describe the downlink; default: `False`
- **`normalize`** — `True`: the path powers sum to 1, LOS included; `False`: the table powers after the K-factor, also
  after the window; default: `True`
- **`keep_los`** — Keep the LOS direction while scaling the angles (eq. 7.7-6); models with a LOS path, not with
  `mean_deg` (NTN models: except its EOD entry); default: `False`
- **`scale_rays`** — Scale the cluster widths (c_ASD, c_ASA, c_ZSD, c_ZSA) by the same factors as the angles;
  `False`: the widths of the table, as in eq. 7.7-5; default: `False`
- **`return_corr`** — Also compute and return `corr` (Notes); default: `False`
- **`stack`** — Snapshot layout of the channels as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`chan`** — One channel dict per realisation, a list of `n_drop`, keys in [channel](#channel), named `"CDL-A_0"`,
  `"CDL-A_1"`, …:
  - `coeff` and `delay` lists of `n_snap` arrays `(n_rx, n_tx, n_path)` (one array with `stack`; uplink
    `(n_tx, n_rx, n_path)`, with `n_tx` and `n_rx` still the ports of `tx_array` and `rx_array`); the TR has one
    delay per cluster, here the delay of a path is the mean over its rays for each port pair and includes the travel
    time across the arrays, so it can be slightly negative
  - `path_gain` `(n_path,)` per snapshot: the path powers of the scaled table; `path_angles` `(n_path, 4)` per
    snapshot: its cluster angles in rad, in the channel order `[AOD, EOD, AOA, EOA]`; elevations are not folded and
    can exceed ±90 degrees
  - `tx_pos`, `rx_pos` `(3, n_snap)`: virtual positions that start at the origin and move with the velocities; the
    orientations `(3, n_snap)` and `center_freq`
- **`corr`** — With `return_corr`: the spatial correlation of each path between the arrays (Notes), complex
  `(n_pair, n_pair, n_path)`, `n_pair = n_rx · n_tx`: R(a, b) = E[h_a · conj(h_b)] over the path power, for the port
  pairs a = `i_rx + n_rx · i_tx` (0-based, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`) of the
  downlink, also with `uplink`; the input `corr` of [channel.tdl](#channel.tdl)

### Example:
```python
import numpy as np
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", 10.0, center_freq=3.5e9, panel=[4, 4], pol=[3, 1] )
ut = qd.arrayant.generate_antenna( "xpol" )

# CDL-C, 300 ns, 100 realisations over 10 ms, UT at 10 m/s
chan = qd.channel.cdl( bs, ut, "CDL-C", 3.5e9, n_drop=100, seed=1, ds_kf=300e-9, time_grid=[10e-3, 1e-3],
                       rx_velocity=[10, 0, 0] )

# CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
chan = qd.channel.cdl( bs, ut, "CDL-D", 3.5e9, ds_kf=[100e-9, 12], spread_deg=[5], keep_los=True )
angles = chan[0]["path_angles"][0]                     # (n_path, 4), [AOD, EOD, AOA, EOA] in rad

# NTN-CDL-C seen at a satellite elevation of 70 degrees instead of the 50 degrees of the table
chan = qd.channel.cdl( bs, ut, "NTN-CDL-C", 3.5e9, ds_kf=50e-9, mean_deg=[np.nan, np.nan, -70] )

# TDL-C with the spatial correlation of CDL-C between these arrays (32 x 2 ports)
_, R = qd.channel.cdl( bs, ut, "CDL-C", 3.5e9, ds_kf=300e-9, return_corr=True )
chan = qd.channel.tdl( "TDL-C", 32, 2, ds_kf=300e-9, time_grid=[1, 1e-3], max_doppler=10, corr=R )
```

### Notes:
- **Rays** (7.7.1 steps 1 to 4): a fading row has 20 rays of equal power at the offsets of Table 7.5-3 times the
  cluster widths, without sub-clusters. The LOS path is one ray without a random phase, so it is the same in all
  realisations. Rays continue over the poles: an elevation beyond 90 degrees is the same direction on the other side
- **K-factor**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last CDL-D delay is 416 µs.
  [calc_rician_k_factor](#calc_rician_k_factor) counts all power at the LOS delay as LOS, also the fading row at delay 0 of CDL-D and CDL-E,
  and needs the distance of the ends, which the virtual positions do not have
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift), with the ends
  swapped in all members. Keep the BS as `tx_array` and set `uplink`; swapping the arrays instead also swaps the angles
  of the model, which is not the reciprocal channel
- **NTN** (TR 38.811 clause 6.9.1): the NTN-CDL tables hold a satellite elevation α = 50 degrees; the EOD entry of
  `mean_deg` sets another as -α (0 < α <= 90 degrees):
  - Departures: all at AOD 0 and EOD -α (TR 38.811 eq. 6.9-1), without a departure spread, so an ASD or ESD in
    `spread_deg` other than 0 throws
  - Arrivals: all elevations, the LOS included, move by α - 50 degrees after the other steps (TR 38.811 eq. 6.9-2),
    e.g. 20 degrees higher at α = 70 degrees, where the LOS arrives at 70 degrees without a ZSA request or with
    `keep_los`. A given EOA mean is the final mean, without the shift (read literally, the equation would also
    subtract α - 50 degrees from it)
  - Poles: TR 38.811 mirrors a ZOA beyond 180 degrees (360 degrees - ZOA); here the rays continue over the pole as for
    TR 38.901, e.g. above a satellite elevation of about 73 degrees the cluster-2 arrivals of NTN-CDL-A pass the zenith
    (ZOA < 0), which the TR 38.811 rule does not cover, and below a satellite elevation of about 44 degrees, cluster 4
    of NTN-CDL-B passes the nadir, where the mirror rule of TR 38.811 gives another direction
  - DS, ASA, ZSA and K for a band, scenario and elevation come from TR 38.811 clause 6.7.2
  - A moving satellite gives its Doppler shift through `tx_velocity`, e.g. [v_sat · R / (R + h), 0, 0] for the value
    of TR 38.811 clause 6.9.2 (Notes of [channel.tdl](#channel.tdl))
- **Spatial correlation** `corr`: the exact mean of h · h^H / P over the random coupling and phases of the rays
  - Fading paths: for each pair of polarisations, the Kronecker product of the Tx and the Rx port covariances over the
    ray directions of the cluster, the cross-polar pairs weighted by 1 / XPR. The diagonal holds the array gains, so it
    is not 1 in general
  - LOS path: vec(l) · vec(l)^H, with l the LOS coefficients of the first snapshot over the square root of the LOS power
  - `corr` does not depend on `n_drop`, `seed`, `time_grid` or the velocities and needs n_pair² · n_path · 16 bytes,
    e.g. 25 MB for 64 x 4 ports and CDL-C
- **CDL to TDL**: [channel.tdl](#channel.tdl) with the TDL of the same letter and the same `ds_kf` and `window` takes `corr` as
  it is (Example). Its paths then have the spatial covariance of the CDL model with these arrays, but the classical
  Doppler spectrum instead of that of the cluster directions, and one delay per path
  - Models with a LOS path: also pass l of a downlink call as `los_matrix`,
    `l = chan[0]["coeff"][0][:, :, 0] / np.sqrt(chan[0]["path_gain"][0][0])`; without it, the LOS path lacks the array
    gains and the K-factor of the port pairs is wrong
  - Fixed profile, such as TDLA30 from CDL-A: pass the mean of the fading slices weighted by their path powers,
    `p = chan[0]["path_gain"][0]; R1 = (corr * p).sum(axis=2) / p.sum()` (from a model with a LOS path: without its
    first slice)

### See also:
- [channel](#channel) (the keys of the channels)
- [freq_response](#freq_response) (frequency response of the channels at given subcarriers)
- [channel.tdl](#channel.tdl) (the TDL models without antenna arrays)
- [channel.tr38901](#channel.tr38901) (channels of the TR 38.901 scenarios with a network layout)
- [channel.reverse](#channel.reverse) (the uplink)

---
<a id="channel.ieee_indoor"></a>
## channel.ieee_indoor
Generate indoor MIMO channels of the IEEE TGn, TGac, TGah and TGax models

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_ieee_indoor) · [MATLAB](quadriga_lib_api_mex.md#get_channels_ieee_indoor)

- Channels of the IEEE 802.11 indoor models A to F (TGn), with the TGac extensions (several users with offset angles,
  tap interpolation for shorter tap spacings), the floor loss of TGah below 1 GHz and the floor and wall loss of TGax
  above; one channel per user
- 2D model: azimuth angles only and motion in the horizontal plane; [channel.planar](#channel.planar) computes the coefficients with
  the AP and station arrays
- Static channels (`observation_time = 0`, one snapshot) or time-evolving channels with the Doppler shifts of the
  station and the environment

### Usage:
```python
chan = quadriga_lib.channel.ieee_indoor( ap_array, sta_array, channel_type, center_freq, *, \
    tap_spacing, n_users, observation_time, update_interval, speed_station_kmh, speed_env_kmh, \
    dist, n_floors, uplink, offset_angles_deg, n_subpath, doppler_effect, seed, \
    kf_dB, xpr_nlos_dB, sf_std_los_dB, sf_std_nlos_dB, dist_breakpoint, n_walls, wall_loss_dB, stack, strict )
```

### Inputs:
- **`ap_array`**, **`sta_array`** — AP and station array, arrayant dict, keys in [arrayant](#arrayant); `n_ap` and
  `n_sta` ports
- **`channel_type`** — Model: `"A"`, `"B"`, `"C"`, `"D"`, `"E"` or `"F"`
- **`center_freq`** — Carrier frequency in Hz, finite, above 100 MHz; default: 5.25e9
- **`tap_spacing`** — Tap spacing in s, 10 ns divided by a power of 2; default: 10e-9
- **`n_users`** — Number of users, >= 1; default: 1
- **`observation_time`** — Observation time in s, finite, >= 0; 0: one snapshot; default: 0.0
- **`update_interval`** — Time between snapshots in s, finite, > 0; default: 1e-3
- **`speed_station_kmh`** — Station speed in km/h, finite; default: 0.0
- **`speed_env_kmh`** — Speed of the environment in km/h, finite; TGn 1.2, TGac 0.089; default: 1.2
- **`dist`** — Horizontal AP-station distance in m per user, finite, > 0; one value for all users or `(n_users,)`;
  default: `None` (4.99 m)
- **`n_floors`** — Floors between AP and station per user, integers 0 to 4; one value or `(n_users,)`; default: `None`
  (0)
- **`uplink`** — Return the uplink, with the station as Tx; default: `False`
- **`offset_angles_deg`** — Offset angles in degrees per user, finite; rows: AoD LOS, AoD NLOS, AoA LOS, AoA NLOS;
  `(4, n_users)`; default: `None` (0 for one user, the pseudo-random offsets of TGac for several)
- **`n_subpath`** — Sub-paths per tap, >= 1; default: 20
- **`doppler_effect`** — Special Doppler (Notes): the mains frequency in Hz for models D and E, the vehicle speed in
  km/h for model F; finite, >= 0; 0 disables it; default: 50.0
- **`seed`** — Seed of the random numbers; -1: the system random device; other values give the same channels on all
  platforms; default: -1
- **`kf_dB`** — Ricean K-factor of the first tap in dB; -inf and inf allowed; default: `nan` (model default, Notes)
- **`xpr_nlos_dB`** — Cross-polarization ratio of the NLOS paths in dB; inf: no cross-polar power, -inf: only
  cross-polar power; default: `nan` (model default)
- **`sf_std_los_dB`**, **`sf_std_nlos_dB`** — Standard deviation of the shadow fading in dB below and above the
  breakpoint distance, finite, >= 0; default: `nan` (model default)
- **`dist_breakpoint`** — Breakpoint distance in m, finite, > 0; default: `nan` (model default)
- **`n_walls`** — Walls between AP and station per user (TGax), integers; one value or `(n_users,)`; default: `None`
  (0)
- **`wall_loss_dB`** — Loss of one wall in dB, finite; TGax: 5 or 7; default: 5.0
- **`stack`** — Snapshot layout of the channels as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`chan`** — Channels, list of `n_users` dicts, keys in [channel](#channel): `name` (`"AP1_STA<i>"`, uplink
  `"STA<i>_AP1"`, users from 1), `center_freq`, `initial_position`, the positions and orientations (station positions
  `(3, n_snap)`), `coeff` and `delay` `(n_rx, n_tx, n_path)` per snapshot (downlink `(n_sta, n_ap, n_path)`) and
  `path_gain` `(n_path,)` per snapshot: the path powers without antennas, with path loss and shadow fading, whose mean
  over the snapshots is the power of the model

### Notes:
- **Model defaults** (`NaN` in the override inputs), with the LOS shadow fading 3 dB and the NLOS XPR 3.01 dB (linear 2)
  for all models; below 1 GHz (TGah) both shadow fading values are 1 dB lower:

  | Model | A | B | C | D | E | F |
  | --- | --- | --- | --- | --- | --- | --- |
  | KF in dB (linear) | 0 (1) | 0 (1) | 0 (1) | 3.01 (2) | 6.02 (4) | 6.02 (4) |
  | Breakpoint distance in m | 5 | 5 | 5 | 10 | 20 | 30 |
  | NLOS shadow fading in dB | 4 | 4 | 5 | 5 | 6 | 6 |

- **LOS**: a user has a LOS path below the breakpoint distance on the floor of the AP, and when `kf_dB` is given;
  the KF splits the power of the first tap between the LOS path and the first NLOS cluster; a path left with
  practically no power (`kf_dB` beyond about ±130 to ±140 dB, depending on the model, e.g. -inf: the LOS path) is not
  returned
- **Paths**: one per tap of the model tables with non-zero power, plus the LOS path; each tap sums `n_subpath` sub-paths
  with Laplacian angular spreads. Below 10 ns `tap_spacing`, the taps are interpolated (TGac)
- **Path loss** in dB at the distance $d$ = `dist`: $20 \lg(4\pi f_c / c) + 20 \lg d$ below the breakpoint distance
  $d_\mathrm{BP}$, $20 \lg(4\pi f_c / c) + 20 \lg d_\mathrm{BP} + 35 \lg(d / d_\mathrm{BP})$ beyond, plus the floor
  loss (TGah below 1 GHz, TGax above) and `n_walls` times `wall_loss_dB`. The shadow fading uses the LOS value below
  the breakpoint, else the NLOS value; below 1 GHz on another floor, the TGah floor values replace it
- **Geometry**: the AP at the origin, the station at the distance `dist` in the direction of the AoD LOS offset and
  3 m higher per floor; floors add loss but no delay. The delays are relative to the LOS delay
- **Time evolution**: `1 + floor(observation_time / update_interval)` snapshots, `update_interval` apart; each sub-path
  turns by $e^{j 2\pi f_D t}$ with the Doppler shift $f_D$ of the station speed plus a random environment Doppler
  (bell-shaped spectrum, TGn). The station moves along its heading, toward the AP for an AoA LOS offset of 0; moving
  toward the AP or a scatterer gives a positive $f_D$, as [channel.spherical](#channel.spherical) along the returned station
  positions
- **Special Doppler** (`doppler_effect` > 0): models D and E modulate three taps with fluorescent light at the
  harmonics of the mains frequency, model F adds the reflection of a moving vehicle to one tap (TGn)
- **Uplink**: the coefficients and delays are the transposed downlink ones (reciprocal channel, no conjugation, the same
  Doppler shift); the positions and orientations are swapped, the station is the Tx

### See also:
- [channel.planar](#channel.planar) (computes the coefficients)
- [hdf5_write_channel](#hdf5_write_channel) (store the channels)
- [channel.cdl](#channel.cdl) (the CDL link-level models of 3GPP TR 38.901 and TR 38.811)
- [channel.tdl](#channel.tdl) (the TDL link-level models of 3GPP TR 38.901 and TR 38.811 and the TS test profiles)
- [IEEE 802.11-03/940r4 - TGn Channel Models](https://mentor.ieee.org/802.11/dcn/03/11-03-0940-04-000n-tgn-channel-models.doc)
- [IEEE 802.11-09/0308r12 - TGac Channel Model Addendum](https://mentor.ieee.org/802.11/dcn/09/11-09-0308-12-00ac-tgac-channel-model-addendum-document.doc)
- [IEEE 802.11-11/0968r4 - TGah Channel Model](https://mentor.ieee.org/802.11/dcn/11/11-11-0968-04-00ah-channel-model-text.docx)
- [IEEE 802.11-14/0882r4 - IEEE 802.11ax Channel Model](https://mentor.ieee.org/802.11/dcn/14/11-14-0882-04-00ax-tgax-channel-model-document.docx)
- [S. Jaeckel; "A modern C++ framework for the IEEE indoor channel models"; IEEE 802.11-25/2318r0; Tech. Rep., 2025](http://quadriga-lib.org/publications/11-25-2318-00-0ucm-a-modern-cpp-framework-for-the-ieee-indoor-channel-models.pdf)

---
<a id="channel.irs"></a>
## channel.irs
Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_irs) · [MATLAB](quadriga_lib_api_mex.md#get_channels_irs)

- Paths of one link over an intelligent reflecting surface (IRS) with `n_irs` elements: segment 1 from the Tx to the
  IRS and segment 2 from the IRS to the Rx, each computed by [channel.spherical](#channel.spherical) with the IRS elements as Rx and Tx
  elements; each output path combines one path of each segment
- Each IRS element $k$ reflects once with its weight $w_k$, column `i_irs` of the IRS port weights (a codebook entry):
  per path pair, $\mathbf{H} = \mathbf{B} \, \mathrm{diag}(\mathbf{w}) \, \mathbf{A}$ with the element channels
  $\mathbf{A}$ of segment 1 `(n_irs, n_tx)` and $\mathbf{B}$ of segment 2 `(n_rx, n_irs)`
- The delay of a pair is the sum of its segment delays, each the $|w_k|^2$-weighted mean over the IRS elements; the
  departure angles come from segment 1, the arrival angles from segment 2, as $|w_k|^2$-weighted mean directions
- Kept are the path pairs whose strongest coefficient has a power above `threshold_dB`, or those set in `active_path`;
  the pair of segment-1 path $i_1$ and segment-2 path $i_2$ has the index $i_1 n_{\mathrm{path},2} + i_2$ in
  `active_path` and `active_path_out`, and the output keeps this order
- The outputs come in another order than in C++: `active_path_out` comes before the angles, which only `angles=True`
  returns

### Usage:
```python
coeff, delay, active_path_out = quadriga_lib.channel.irs( tx_array, rx_array, irs_array, \
    tx_pos, tx_orientation, rx_pos, rx_orientation, irs_pos, irs_orientation, \
    fbs_pos_1, lbs_pos_1, path_gain_1, path_length_1, polmat_1, \
    fbs_pos_2, lbs_pos_2, path_gain_2, path_length_2, polmat_2, center_freq, \
    *, i_irs, threshold_dB, use_absolute_delays, angles, irs_array_2, active_path, use_kernel, strict )

# Departure and arrival angles as well
coeff, delay, active_path_out, aod, eod, aoa, eoa = quadriga_lib.channel.irs( ..., angles=True )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, arrayant dict, keys in [arrayant](#arrayant); `n_tx` and `n_rx` ports
- **`irs_array`** — IRS array with `n_irs` elements, arrayant dict, valid, with port weights `(n_irs, n_codebook)` that
  hold the reflection weights; its patterns serve both segments unless `irs_array_2` is given
- **`tx_pos`**, **`rx_pos`**, **`irs_pos`** — Tx, Rx and IRS position in m, finite; `(3,)`
- **`tx_orientation`**, **`rx_orientation`**, **`irs_orientation`** — Orientations, Euler angles (bank, tilt, heading)
  in rad, finite; `(3,)`
- **`fbs_pos_1`**, **`lbs_pos_1`** — First- and last-bounce scatterer positions of the segment-1 paths in m;
  `(3, n_path_1)`
- **`path_gain_1`** — Path gains of segment 1, linear power, finite and >= 0; `(n_path_1,)`
- **`path_length_1`** — Path lengths of segment 1 in m between the Tx and IRS phase centres, as in
  [channel.spherical](#channel.spherical); `(n_path_1,)`
- **`polmat_1`** — Jones matrices of segment 1, the IRS receiving (section description); `(8, n_path_1)`
- **`fbs_pos_2`**, **`lbs_pos_2`**, **`path_gain_2`**, **`path_length_2`**, **`polmat_2`** — The same for segment 2
  from the IRS to the Rx, the IRS transmitting; `n_path_2` paths
- **`center_freq`** — Center frequency in Hz, finite and >= 0, or NaN; 0 or NaN: no delay phase, as in
  [channel.spherical](#channel.spherical); default: 0.0
- **`i_irs`** — Codebook entry, 0-based column of the IRS port weights, below `n_codebook`; default: 0
- **`threshold_dB`** — Minimum power in dB of the strongest coefficient of a kept path pair; not used with
  `active_path`; default: -140.0
- **`use_absolute_delays`** — Keep the delay of the direct Tx-Rx distance in all delays; `False`: delays relative to it
  (Notes); default: `False`
- **`angles`** — Also return the angles; default: `False`
- **`irs_array_2`** — Patterns of the IRS for segment 2 (asymmetric IRS), arrayant dict, valid, `n_irs` elements; its
  port weights and element positions are not used; default: `None` (`irs_array`)
- **`active_path`** — Path pairs to keep, replacing `threshold_dB`; bool or numeric (nonzero = keep);
  `(n_path_1 * n_path_2,)`; default: `None` (`threshold_dB`)
- **`use_kernel`** — Kernel of both segments, as in [channel.spherical](#channel.spherical); `int`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_path_irs)` with the number of kept path pairs `n_path_irs`
- **`delay`** — Delays in s; `(n_rx, n_tx, n_path_irs)`
- **`active_path_out`** — Kept path pairs, for `active_path` of a later call; bool; `(n_path_1 * n_path_2,)`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Azimuth and elevation of departure and arrival in rad, GCS;
  `(n_rx, n_tx, n_path_irs)`; only with `angles=True`

### Notes:
- **IRS port weights**: an `irs_array` without `port_weights` raises here, unlike in the other
  functions, where they mean identity; the IRS elements are not combined into ports
- **Segments**: path lengths, LOS paths and the per-element geometry as in [channel.spherical](#channel.spherical); a segment without
  paths (all its path inputs empty) gives the outputs `(n_rx, n_tx, 0)`
- **Relative delays**: the delay of the direct Tx-Rx distance (not via the IRS) is subtracted; delays can be slightly
  negative when the IRS is close to the Tx-Rx line

### See also:
- [generate_irs](#generate_irs) (IRS array with a codebook)
- [channel.spherical](#channel.spherical) (the channel of each segment)

---
<a id="channel.multifreq"></a>
## channel.multifreq
Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_multifreq) · [MATLAB](quadriga_lib_api_mex.md#get_channels_multifreq)

- As [channel.spherical](#channel.spherical), at the output frequencies `freq_new`, with multi-frequency arrays (frequency-dependent
  patterns and port weights), path gains and Jones matrices; for radio waves and, with `propagation_speed` = 343 m/s
  and scalar `polmat`, for sound
- The geometry (element-pair path lengths, angles, LOS path) is computed once; at each output frequency, the patterns
  and port weights of the arrays and `path_gain` and `polmat` are interpolated between their two neighbouring entries
- The coefficients follow the formula of [channel.spherical](#channel.spherical) with $f_c$ = `freq_new[k]` and $c$ =
  `propagation_speed`; the frequency is the last axis of the outputs, a multi-frequency channel

### Usage:
```python
coeff, delay = quadriga_lib.channel.multifreq( tx_array, rx_array, tx_pos, tx_orientation, rx_pos, \
    rx_orientation, fbs_pos, lbs_pos, path_gain, path_length, polmat, freq, freq_new, *, \
    use_absolute_delays, add_fake_los_path, propagation_speed, use_kernel, strict )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx multi-frequency array, arrayant dict, keys in [arrayant](#arrayant): 4D
  patterns with the frequency on the last axis and `center_freq` `(n,)`, or 3D patterns for one frequency; port
  weights 2D (all frequencies) or 3D `(n_elements, n_ports, n)`; frequencies in any order; with more than one entry,
  each `center_freq` > 0; `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `(3,)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; `(3,)`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`
- **`path_gain`** — Path gains at the frequencies `freq`, linear power, finite and >= 0; `(n_path, n_freq)`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres, as in [channel.spherical](#channel.spherical); `(n_path,)`
- **`polmat`** — Jones matrices at the frequencies `freq` (section description): `(8, n_path, n_freq)`, or
  `(2, n_path, n_freq)` for a scalar coefficient (real and imaginary part, sound)
- **`freq`** — Sample frequencies of `path_gain` and `polmat` in Hz, > 0, in any order; `(n_freq,)`, at least one
- **`freq_new`** — Output frequencies in Hz, > 0; `(n_freq_new,)`, at least one
- **`use_absolute_delays`** — Keep the delay of the Tx-Rx distance in all delays; `False`: delays relative to it;
  default: `False`
- **`add_fake_los_path`** — Put the LOS path into an added slot 0, with zero power if there is none; default: `False`
- **`propagation_speed`** — Wave speed in m/s, > 0; default: 299792458.0
- **`use_kernel`** — Kernel of the antenna interpolation: 0 = auto (GENERIC in this version), 1 = GENERIC, 2 = AVX2
  (single-precision arithmetic; raises if unavailable); `int`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out, n_freq_new)`, `n_out = n_path`, or `n_path + 1` with
  `add_fake_los_path`
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out, n_freq_new)`

### Notes:
- **Interpolation**: `path_gain` linear; patterns, port weights and `polmat` per complex value, the amplitude linear and
  the phase along the shorter arc (linear for nearly opposite phases); constant outside the range of each grid
- **Scalar `polmat`**: only the $F_\theta$ patterns are used,
  $a_l = \sqrt{g_l} \, F_{\theta,r} \, m_l \, F_{\theta,t} \, e^{-j 2\pi f d / c}$ with the complex scalar $m_l$
- **Paths**: NLOS path length, LOS path, `add_fake_los_path` and 0 paths as in [channel.spherical](#channel.spherical)
- **Relative delays**: negative delays as in [channel.spherical](#channel.spherical), with $c$ = `propagation_speed`; for sound, this
  affects practically every array, so use absolute delays for [quantize_delays](#quantize_delays)
- **Delay phase**: the coefficients carry the phase of the absolute path length also with relative delays;
  [freq_response_mf](#freq_response_mf) with `remove_delay_phase = True` therefore needs `use_absolute_delays = True`

### See also:
- [channel.spherical](#channel.spherical) (one frequency)
- [freq_response_mf](#freq_response_mf) (frequency response of a multi-frequency channel)
- [join_arrays](#join_arrays) (multi-frequency arrays)
- [generate_speaker](#generate_speaker) (loudspeaker arrays)

---
<a id="channel.planar"></a>
## channel.planar
Calculate MIMO channel coefficients and delays for planar wave propagation

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_planar) · [MATLAB](quadriga_lib_api_mex.md#get_channels_planar)

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; a path is given by its
  departure and arrival angles, which all elements of an array share (planar wavefronts)
- Path $l$ of the element pair $(t, r)$ has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \quad \tau_l = d / c, \quad d = \ell_l + d_t + d_r$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  at the path angles, the path length $\ell_l$ between the phase centres (used as given), the distances $d_t$, $d_r$ of
  the elements from the wavefront planes through the phase centres (negative for elements closer to the other end of the
  path), the center frequency $f_c$ and the speed of light $c$; the port weights then combine the elements into ports
- The positions enter only through the Tx-Rx distance (relative delays, LOS path)
- Vector form: with lists of arrays as path inputs, one per snapshot, the outputs are lists; the snapshots are computed
  in parallel
- Path data of several frequencies: `path_gain`, `polmat` and `center_freq` may hold `n_freq` frequencies, of which
  `i_freq` selects one (Python only, since the C++ function takes the data of one frequency)

### Usage:
```python
coeff, delay, rx_Doppler = quadriga_lib.channel.planar( tx_array, rx_array, tx_pos, tx_orientation, \
    rx_pos, rx_orientation, aod, eod, aoa, eoa, path_gain, path_length, polmat, center_freq, *, \
    use_absolute_delays, add_fake_los_path, use_kernel, i_freq, strict )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, arrayant dict with 3D patterns, keys in [arrayant](#arrayant);
  `n_tx` and `n_rx` ports; a 4D (multi-frequency) dict raises `ValueError` (use [channel.multifreq](#channel.multifreq))
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `(3,)`; vector form: `(3,)` or `(3, 1)` (all
  snapshots) or `(3, n_snap)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; shapes as `tx_pos`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `(n_path,)`; vector form: lists with `n_snap`
  entries
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS (the direction from the Rx toward the incoming
  path); `(n_path,)`; vector form: lists
- **`path_gain`** — Path gains, linear power, finite and >= 0; `(n_path,)` or `(n_path, n_freq)`; vector form: list
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres; `(n_path,)`; vector form: list
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section description); `(8, n_path)` or
  `(8, n_path, n_freq)`; vector form: list
- **`center_freq`** — Center frequency in Hz, finite and >= 0, or NaN, `(n_freq,)`; 0, NaN or `None`: no delay phase
  (Notes); default: `None`
- **`use_absolute_delays`** — Keep the delay of the Tx-Rx distance in all delays; `False`: delays relative to it
  (Notes); default: `False`
- **`add_fake_los_path`** — Put the LOS path into an added slot 0, with zero power if there is none (Notes); default:
  `False`
- **`use_kernel`** — Kernel of the antenna interpolation: 0 = auto (GENERIC in this version), 1 = GENERIC, 2 = AVX2
  (single-precision arithmetic; raises if unavailable); `int`; default: 0
- **`i_freq`** — 0-based frequency index into `path_gain`, `polmat` and `center_freq`, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out)` with `n_out = n_path`, or `n_path + 1` with
  `add_fake_los_path`; vector form: lists of `n_snap` such arrays, as all outputs
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out)`
- **`rx_Doppler`** — Doppler weight of each path for an Rx moving along its local x-axis: the cosine of the angle
  between this axis and the arrival direction; the Doppler shift at the speed $v$ is $v f_c / c$ times this weight,
  positive when the Rx moves toward the incoming path; `(n_out,)`

### Notes:
- **LOS path** (only with `add_fake_los_path`): the strongest path whose `path_length` is within 0.1 mm of the Tx-Rx
  distance; the angles are not checked
- **`add_fake_los_path`**: slot 0 holds the LOS path, with zero power (and `rx_Doppler` 0) if there is none; a LOS path
  among the inputs moves to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths
  keep their order
- **0 paths** (all path inputs empty): outputs `(n_rx, n_tx, 0)`, or only the zero-power LOS path with
  `add_fake_los_path`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays; element pairs can then get
  negative delays, as in [channel.spherical](#channel.spherical)
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays of a port pair are means over its element pairs, weighted by the port-weight powers
- **Errors and threads**: as in [channel.spherical](#channel.spherical)

### See also:
- [channel.spherical](#channel.spherical) (paths given by scatterers, spherical wavefronts)
- [channel.ieee_indoor](#channel.ieee_indoor) (IEEE indoor channels, computed with this function)
- [freq_response](#freq_response) (frequency response of the coefficients)
- [quantize_delays](#quantize_delays) (delays on a tap grid)

---
<a id="channel.spherical"></a>
## channel.spherical
Calculate MIMO channel coefficients and delays for spherical wave propagation

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_spherical) · [MATLAB](quadriga_lib_api_mex.md#get_channels_spherical)

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; every element sees a path
  from its own position (spherical wavefronts), so delays and phases follow the geometry of each element pair
- A path runs from the Tx over its first-bounce scatterer (FBS) and last-bounce scatterer (LBS) to the Rx; the patterns
  of both arrays are interpolated at the departure and arrival angles of each element pair ([interpolate_pattern](#interpolate_pattern))
- Path $l$ of an element pair at the distance $d$ along the path has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \qquad \tau_l = d / c$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  of the Rx and Tx element, the center frequency $f_c$ and the speed of light $c$; the port weights then combine the
  elements into ports
- Vector form: with lists of arrays as path inputs, one per snapshot, the outputs are lists; the snapshots are computed
  in parallel
- Path data of several frequencies: `path_gain`, `polmat` and `center_freq` may hold `n_freq` frequencies, of which
  `i_freq` selects one (Python only, since the C++ function takes the data of one frequency)

### Usage:
```python
coeff, delay = quadriga_lib.channel.spherical( tx_array, rx_array, tx_pos, tx_orientation, rx_pos, \
    rx_orientation, fbs_pos, lbs_pos, path_gain, path_length, polmat, center_freq, *, \
    use_absolute_delays, add_fake_los_path, angles, use_kernel, i_freq, strict )

# Departure and arrival angles as well
coeff, delay, aod, eod, aoa, eoa = quadriga_lib.channel.spherical( ..., angles=True )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, arrayant dict with 3D patterns, keys in [arrayant](#arrayant);
  `n_tx` and `n_rx` ports; a 4D (multi-frequency) dict raises `ValueError` (use [channel.multifreq](#channel.multifreq))
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `(3,)`; vector form: `(3,)` or `(3, 1)` (all
  snapshots) or `(3, n_snap)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; shapes as `tx_pos`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`; vector form: lists with
  `n_snap` entries, as [qrt_file_read](#qrt_file_read) returns them
- **`path_gain`** — Path gains, linear power, finite and >= 0; `(n_path,)` or `(n_path, n_freq)`; vector form: list
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres; a value below the Tx-FBS-LBS-Rx polyline
  (e.g. 0) gives the polyline length (Notes); `(n_path,)`; vector form: list
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section description); `(8, n_path)` or
  `(8, n_path, n_freq)`; vector form: list
- **`center_freq`** — Center frequency in Hz, finite and >= 0, or NaN, `(n_freq,)`; 0, NaN or `None`: no delay phase
  (Notes); default: `None`
- **`use_absolute_delays`** — Keep the delay of the Tx-Rx distance in all delays; `False`: delays relative to it
  (Notes); default: `False`
- **`add_fake_los_path`** — Put the LOS path into an added slot 0, with zero power if there is none (Notes); default:
  `False`
- **`angles`** — Also return the angles; `False` saves their memory and, with port weights, the time to compute them for
  the ports; default: `False`
- **`use_kernel`** — Kernel of the antenna interpolation and of the coefficient computation: 0 = auto (GENERIC in this
  version), 1 = GENERIC, 2 = AVX2 (single-precision arithmetic; raises if unavailable); `int`; default: 0
- **`i_freq`** — 0-based frequency index into `path_gain`, `polmat` and `center_freq`, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out)` with `n_out = n_path`, or `n_path + 1` with
  `add_fake_los_path`; vector form: lists of `n_snap` such arrays, as all outputs
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out)`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Azimuth and elevation of departure and arrival in rad, GCS;
  `(n_rx, n_tx, n_out)`; only with `angles=True`

### Notes:
- **NLOS path length**: the length between the phase centres is $\max(\ell, d_\mathrm{poly})$ with `path_length`
  $\ell$ and the length $d_\mathrm{poly}$ of the Tx-FBS-LBS-Rx polyline; the excess, e.g. from more than two
  interactions as in [qrt_file_read](#qrt_file_read), is added to the FBS-LBS segment
- **LOS path**: the path whose length is closest to the Tx-Rx distance, within 0.1 mm; its element pairs use the
  direct line between the elements instead of the FBS and LBS
- **`add_fake_los_path`**: slot 0 holds the LOS path, with zero power if there is none; a LOS path among the inputs moves
  to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths keep their order
- **0 paths** (all path inputs empty): outputs `(n_rx, n_tx, 0)`, or only the zero-power LOS path with
  `add_fake_los_path`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays. Element pairs closer to each other
  than the phase centres then get negative delays, down to about $-(D_t + D_r) / (2c)$ with the array sizes $D$;
  [quantize_delays](#quantize_delays) rejects delays at or below `-tap_spacing / 2`, so large arrays need absolute delays
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays and angles of a port pair are means over its element pairs, weighted by the
  port-weight powers (the angles via the mean direction)
- **Errors**: an error in the path data names its snapshot (`Snapshot <i>: `, 0-based, the lowest failing one), also
  without the vector form (`Snapshot 0: `); invalid arrays and `use_kernel` raise without this prefix
- **Threads**: the GIL is released during the computation; the function keeps references to its input arrays, but
  other threads must not write into them meanwhile. List entries that are Fortran-contiguous float64 arrays are read
  without a copy

### See also:
- [channel.planar](#channel.planar) (paths given by angles, planar wavefronts)
- [channel.multifreq](#channel.multifreq) (several frequencies)
- [channel.irs](#channel.irs) (paths over an IRS)
- [qrt_file_read](#qrt_file_read) (path data of many snapshots)
- [freq_response](#freq_response) (frequency response of the coefficients)
- [quantize_delays](#quantize_delays) (delays on a tap grid)

---
<a id="channel.tdl"></a>
## channel.tdl
Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_tdl) · [MATLAB](quadriga_lib_api_mex.md#get_channels_tdl)

- The tapped delay line (TDL) models of 3GPP TR 38.901 clause 7.7.2 for link-level simulations: fixed taps with
  delays and powers, without antenna arrays. Each tap is one path with its own fading for every pair of Tx and Rx
  ports; the LOS path of TDL-D and TDL-E is the first one, if it is not removed
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), beams
  (spatial filter of 7.7.4), delay window, power normalisation; rows without power are removed. Then the fading of
  each path, port pair and realisation is a sum of waves with the classical Doppler spectrum, optionally correlated
  between the port pairs (7.7.5.2)
- Also the NTN-TDL models of TR 38.811 clause 6.9.2 for satellite links, and the fixed test profiles of TS 38.101-4,
  TS 36.101 and TS 38.101-5 (e.g. TDLA30, EPA, NTN-TDLA100) with their delays and powers as printed
- Clause, equation and table numbers without a document are those of TR 38.901

### Usage:
```python
chan = quadriga_lib.channel.tdl( model, n_tx, n_rx, *, center_freq, n_drop, seed, ds_kf, time_grid, max_doppler, \
    doppler_shift, corr, los_matrix, tx_beam_deg, rx_beam_deg, beam_dir_deg, window, n_sin, uplink, normalize, stack )
```

### Inputs:
- **`model`** — `"TDL-A"` to `"TDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-TDL-A"` to `"NTN-TDL-D"` of
  TR 38.811 (C and D have a LOS path), or a fixed profile (Notes): `"TDLA30"`, `"TDLB100"`, `"TDLC300"`, `"TDLC60"`,
  `"TDLD30"`, `"TDLA10"`, `"TDLD10"` of TS 38.101-4 (TDLD30 and TDLD10 have a LOS path), `"EPA"`, `"EVA"`, `"ETU"` of
  TS 36.101, `"NTN-TDLA100"`, `"NTN-TDLC5"` of TS 38.101-5 (NTN-TDLC5 has a LOS path)
- **`n_tx`**, **`n_rx`** — Number of Tx (BS) and Rx (UT) ports, >= 1; default: 1
- **`center_freq`** — Carrier frequency in Hz, > 0, only stored in the channels; the TR models are meant for 0.5 to
  100 GHz (not checked) with a bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns; K-factor in
  dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model
  value (TDL-D 8.98, TDL-E 9.27, NTN-TDL-C 10.0, NTN-TDL-D 7.0 dB; the K-factors in the notes of the TR tables, e.g.
  13.3 dB for TDL-D, describe the first tap only); -inf removes the LOS path (not with `normalize=False`), inf leaves
  only the LOS path; nan or missing: default; not for the fixed profiles; default: None
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `None` = one snapshot;
  default: None
- **`max_doppler`** — Maximum Doppler shift f_D = v f_c / c in Hz of a UT moving at v, >= 0: the fading paths have
  the classical spectrum within ±f_D, the LOS path the shift 0.7 f_D; 0 = static fading; default: 0
- **`doppler_shift`** — Doppler shift f_s in Hz of all paths, the LOS included, e.g. of a satellite (Notes) or a
  frequency offset; a negative value lowers the frequency; default: 0
- **`corr`** — Spatial correlation of the fading part (Notes), `(n_pair, n_pair)` for all paths or
  `(n_pair, n_pair, n_path)` per path of the returned channel, `n_pair = n_rx · n_tx`, n_tx = BS ports, as `bs_ports` of
  [channel.spatial_correlation](#channel.spatial_correlation), real or complex: R(a, b) = E[h_a · conj(h_b)] of the port pairs a =
  `i_rx + n_rx · i_tx` (0-based, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`); finite, Hermitian and
  positive semidefinite, e.g. from [channel.spatial_correlation](#channel.spatial_correlation) or the output `corr` of [channel.cdl](#channel.cdl); the slice of
  the LOS path is not used and may be zero; default: None (independent)
- **`los_matrix`** — LOS coefficients of the port pairs, `(n_rx, n_tx)`, real or complex, finite, models with a LOS
  path only; a magnitude other than 1 changes the K-factor of that pair; default: None (all ones, rank 1)
- **`tx_beam_deg`** — Tx beam (spatial filter of eq. 7.7-3): full widths `[azimuth, elevation]` in degrees, > 0, one
  value for both; at least 360 and 180 degrees set no limit. Rows of the CDL model of the same letter whose cluster
  direction is outside lose their power, edges included; TR models only; default: None (isotropic)
- **`rx_beam_deg`** — Rx beam, as `tx_beam_deg`; default: None
- **`beam_dir_deg`** — Beam directions `[AOD, AOA, EOD, EOA]` in degrees; per end both angles (AOD and EOD, AOA and
  EOA) or neither, only for an end with a beam; nan or missing: the direction of the strongest row; TR models only;
  default: None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their
  power, both limits included; default: None (none)
- **`n_sin`** — Number of waves per fading process, >= 1; default: 32
- **`uplink`** — Return the uplink (Notes); all inputs, also `n_tx`, `n_rx`, `corr` and `los_matrix`, still describe
  the downlink; default: `False`
- **`normalize`** — `True`: the path powers sum to 1, LOS included; `False`: the table powers after the K-factor,
  also after the beams and the window; default: `True`
- **`stack`** — Snapshot layout of the channels as in [channel](#channel); default: `False`

### Output:
- **`chan`** — One channel dict per realisation, a list of `n_drop`, keys in [channel](#channel), named `"TDL-A_0"`,
  `"TDL-A_1"`, … (`"TDLA30_0"`, … for TDLA30):
  - `coeff` lists of `n_snap` arrays `(n_rx, n_tx, n_path)` (one array with `stack`; uplink `(n_tx, n_rx, n_path)`)
    and `delay` arrays `(1, 1, n_path)`
  - `path_gain` `(n_path,)` per snapshot: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `(3, 1)` (zeros) and `center_freq`; no angles, polarisation or orientations

### Example:
```python
import numpy as np
import quadriga_lib as qd

# TDL-B, 300 ns, 2 x 2 ports, 10 realisations, f_D = 100 Hz over 100 ms
chan = qd.channel.tdl( "TDL-B", 2, 2, n_drop=10, seed=1, ds_kf=300e-9, time_grid=[0.1, 1e-3],
                       max_doppler=100 )

# TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
chan = qd.channel.tdl( "TDL-D", 1, 2, ds_kf=[100e-9, 12], tx_beam_deg=[60, 30] )

# TDLD30 of TS 38.101-4 with its 2 x 2 LOS matrix, f_D = 75 Hz over 100 ms
chan = qd.channel.tdl( "TDLD30", 2, 2, center_freq=28e9, time_grid=[0.1, 1e-3], max_doppler=75,
                       los_matrix=np.array([[1, 1j], [1, -1j]]) )

# NTN-TDL-A at 2 GHz: LEO satellite at 600 km seen at 50 degrees (Notes), UT at 3 km/h (f_D = 5.56 Hz)
chan = qd.channel.tdl( "NTN-TDL-A", 1, 2, center_freq=2e9, ds_kf=50e-9, time_grid=[1e-3, 1e-5],
                       max_doppler=5.56, doppler_shift=29.6e3 )
```

### Notes:
- **Fading** (7.7.2), with N = `n_sin` and the path power P:
  - A fading path of a port pair is `sqrt(P / N) · sum_k exp(j (2π f_D t cos(2π (k + u) / N) + φ_k))`, with u in
    [0, 1) and the phases φ_k drawn anew for each path, port pair and realisation, so they are uncorrelated without
    `corr`; averaged over realisations, the autocorrelation is J0(2π f_D τ)
  - The LOS path is `sqrt(P) · los_matrix · exp(j (2π 0.7 f_D t + φ))`, with one random phase φ per realisation for
    all port pairs
  - Every coefficient is then multiplied by `exp(j 2π f_s t)`
- **Spatial correlation**: with `corr`, the vector of the port pairs of each fading path is multiplied by the
  Hermitian root L of R (L · L^H = R); the LOS path is not changed
  - A diagonal other than 1 also sets the power of the port pairs, e.g. the array gains of a `corr` from
    [channel.cdl](#channel.cdl)
  - R must be Hermitian within 1e-6 times its largest diagonal value; eigenvalues down to -1e-3 times that value,
    e.g. of the TS matrices printed with 4 digits, are set to 0
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB).
  Beams together with a `corr` from [channel.cdl](#channel.cdl) count the arrays twice
- **NTN** (TR 38.811 clause 6.9.2): the NTN-TDL tables hold a satellite elevation of 50 degrees
  - `ds_kf` for a band, scenario and elevation comes from TR 38.811 clause 6.7.2
  - The beams act on the NTN-CDL rows at this elevation; all their departures are equal, so a Tx beam keeps all rows
    or none
  - The motion of the satellite shifts all paths by `doppler_shift` = (v_sat / c) · (R / (R + h)) · cos α · f_c, with
    the satellite speed v_sat, the speed of light c, the earth radius R, the altitude h, the satellite elevation α and
    the carrier frequency f_c. The formula gives the magnitude, positive for an approaching and negative for a
    receding satellite, e.g. 29.6 kHz for a LEO satellite at h = 600 km (v_sat = 7.5622 km/s, R = 6371 km) at
    50 degrees and 2 GHz (Example)
- **Fixed profiles**: the tables of TS 38.101-4 Annex B.2.1, TS 36.101 Tables B.2.1-2 to B.2.1-4 and TS 38.101-5
  Annex B.2.1, with the delays and powers as printed (`normalize` scales the powers to sum 1); `ds_kf` and the beams
  are errors, all other inputs work
  - A test case such as TDLA30-10, EVA70 or NTN-TDLA100-200 adds `max_doppler` in Hz: 10, 70 or 200
  - TS 38.101-4 derived its profiles from TDL-A to TDL-D (delays rounded to 5 ns, 2 ns for TDLA10 and TDLD10; taps
    merged; powers rounded to 0.1 dB), so TDLA30 has 12 taps, where `"TDL-A"` with `ds_kf=30e-9` has 23 at other delays
  - TS 38.101-5 derived NTN-TDLA100 and NTN-TDLC5 from NTN-TDL-A and NTN-TDL-C in the same way (delays rounded to
    5 ns); NTN-TDLC5 corresponds to NTN-TDL-C with K = 8.07 dB (8.05 dB in TS 38.101-5), not its default 10 dB
  - The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is a LOS path and a fading path at delay 0; the
    TS give no LOS Doppler shift, so the 0.7 f_D of TR 38.901 is used
  - TS 38.101-4 and TS 38.101-5 take the LOS matrix from their static channel, in TS 38.101-4 [1 j; 1 −j] for 2 x 2
    ports (Example); for more ports, reorder the TS matrix to the port order of `corr` (polarisation fastest, see
    [channel.spatial_correlation](#channel.spatial_correlation))
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift)

### See also:
- [channel](#channel) (the keys of the channels)
- [freq_response](#freq_response) (frequency response of the channels at given subcarriers)
- [channel.cdl](#channel.cdl) (the CDL models with antenna arrays)
- [channel.spatial_correlation](#channel.spatial_correlation) (the correlation matrices of TS 36.101 and TS 38.101-4 for `corr`)
- [channel.reverse](#channel.reverse) (the uplink)

---
<a id="channel.tr38901"></a>
## channel.tr38901
Generate the channels of a TR 38.901 scenario in one call

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_tr38901) · [MATLAB](quadriga_lib_api_mex.md#get_channels_tr38901)

- Channels between the UTs of a drop and the BSs of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF), with the
  given BS and UT antenna arrays; by default one channel per UT and frequency, to its serving BS sector
- The scenario sets the BS layout and the drop of the UTs as in TR 38.901 (table in Notes); optional inputs change
  single values, the time evolution and which links are returned
- Built on the layout functions ([generate_layout](#generate_layout), [init_link_states](#init_link_states), [attach_terminals](#attach_terminals), [generate_rays](#generate_rays),
  [get_channels_from_rays](#get_channels_from_rays)); `layout` returns the simulated layout, to continue there

### Usage:
```python
chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901( bs_array, ut_array, scenario, \
    center_freq, *, n_ut, seed, spacing, grid, area, bs, ut, indoor, time_grid, method, los, \
    output, attach, links, link_gain, uplink, oxygen, wrap, o2i_low, bandwidth, n_ray_max, ut_pos, \
    config_dirs, stack, strict )
```

### Inputs:
- **`bs_array`** — BS antenna array, arrayant dict, keys in [arrayant](#arrayant), or a list of them with one per frequency;
  every sector uses it, turned to the sector heading
- **`ut_array`** — UT antenna array, arrayant dict, or a list of them with one per frequency
- **`scenario`** — `"UMa"`, `"UMi"`, `"RMa"`, `"SMa"`, `"InH_Open"`, `"InH_Mixed"`, `"InF_SL"`, `"InF_DL"`,
  `"InF_SH"`, `"InF_DH"` or `"InF_HH"`; also with the prefix `"38.901_"`
- **`center_freq`** — Carrier frequencies in Hz, strictly ascending; one set of channels per frequency; default: 3.5e9;
  `(n_freq,)`
- **`n_ut`** — UTs per cell (per BS sector); 0 = only the UTs of `ut_pos`, which are then required; default: 1
- **`seed`** — Seed of the random numbers: the same seed gives the same drop and channels; -1 = a random seed,
  which `layout["seed"]` returns; default: -1

Optional changes to the scenario layout (defaults in Notes). Give only the values to change; nan keeps a default.
[generate_layout](#generate_layout) describes all values:

- **`spacing`** — Inter-site distance in m, e.g. `[200]`; indoor: BS spacing in x and y; default: None
- **`grid`** — Rings of sites around the centre site, e.g. `[0]` = one site, `[2]` = 19 sites; the
  number of sectors as third value, e.g. `[0, nan, 1]`; indoor: BSs in x and y; default: None
- **`area`** — Hall size in m, length, width, height (InH, InF); default: None
- **`bs`** — BS height in m, e.g. `[30]`; then the mechanical downtilt and an offset of the sector
  headings in degrees; default: None
- **`ut`** — UT height and minimum distance to the BS in m, speed in m/s, e.g. `[nan, nan, 30 / 3.6]` =
  all UTs at 30 km/h; then the orientation (bank, tilt, heading) in degrees; default: None
- **`indoor`** — Share of the UTs in buildings, e.g. `[0.5]` (UMa, UMi, RMa, SMa); then the range of floors
  and the floor height; default: None

Simulation settings:

- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T, while the UTs move; `dt`
  defaults to 1 ms, e.g. `[0.1]` = 101 snapshots over 100 ms; `None` = one snapshot (static channel); default: None
- **`method`** — Channel model method, see [ssf_rays](#ssf_rays): `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"`
  (large bandwidths and arrays, TR 38.901 clause 7.6.2.2) or `"quadriga"`; `""` = `"38.901"` for one frequency,
  `"38.901_MF"` for several; default: `""`
- **`los`** — `"auto"`: LOS or NLOS as drawn from the LOS probability of the scenario; `"los"` or `"nlos"`: that state for
  all links, also of the UTs in buildings and to the other sectors, so it can change the serving sector (`"InF_HH"` is
  always LOS); default: `"auto"`
- **`output`** — `"taps"`: the rays of a cluster combined into taps; `"rays"`: every ray as a path, with angles
  and path gains; default: `"taps"`
- **`attach`** — How the serving sector is chosen: `"large_scale"` (coupling gain) or `"rsrp"` (Notes); default: `"large_scale"`
- **`links`** — Which links are returned: `"serving"`, the serving sector of each UT; `"site"`, all sectors of its
  serving site; `"all"`, all BS sectors, e.g. for interference studies (Outputs); default: `"serving"`
- **`link_gain`** — `False`: without path loss, building loss and shadow fading, so that the power is that of the
  antennas and the small-scale fading; `gain_dB` and the serving sector still include them; default: `True`
- **`uplink`** — `True`: the uplink, with the UT as Tx (Notes); default: `False`
- **`oxygen`** — `True`: the oxygen absorption of TR 38.901 clause 7.6.1 (52 to 68 GHz) in `gain_dB` and the serving
  sector (first frequency) and in the channels (each frequency); it is not part of the link gain, so it stays with
  `link_gain=False`; default: `False`
- **`wrap`** — `False`: no wrap-around (`layout` without wrap vectors), each link uses the real site, e.g. for
  the power along a line from one site; the random UTs are still dropped in the cells of the site cluster; no effect for InH and
  InF; default: `True`
- **`o2i_low`** — Share of buildings with the low-loss model of the building penetration loss, in [0, 1];
  nan = the TR 38.901 value (50 % in UMa and UMi); no effect for RMa and SMa (one building model); not for InH, InF;
  default: nan
- **`bandwidth`**, **`n_ray_max`** — Bandwidth in Hz and upper limit of the rays per cluster of the `_LB` methods only (an error otherwise), from which the number of rays follows (see [init_link_states](#init_link_states)); 0 = only the
  array size counts; wide bands need `output` = `"rays"`: a tap sums rays of different delays; default: 0, 100
- **`ut_pos`** — UTs at given positions in [m], in the layout coordinates (BS1 or the hall centre at the origin), e.g. a
  line of positions from a site. They come first (`UT1`, `UT2`, … in column order), followed by the `n_ut` random UTs
  per cell; with `n_ut` = 0 there are only these. A NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a
  site (with `wrap`, also of a wrap image) has no link and raises an error; `(3, n_pos)` or `(3,)`; default: None
- **`config_dirs`** — Folders with own scenario files (`.conf`), searched before the shipped ones; default: None
- **`stack`** — Snapshot layout of the channels as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`chan`** — Channels as channel dicts, keys in [channel](#channel); what taps and rays hold: [gbsm.single_link_channel](#gbsm.single_link_channel)
  - `"serving"`: one channel per UT and frequency, all UTs at the first frequency, then at the next: `chan[i_ut + i_freq * n_ut_total]`, 0-based
  - `"site"`, `"all"`: one channel per BS sector, UT and frequency; the sectors of the first UT one after the other,
    then those of the next UT, then the next frequency; `chan_ind` names the BS sector, UT, frequency and link of
    each channel
  - UTs in order: those of `ut_pos` in column order, then the drop: the first `n_ut` were dropped in cell 0 (site BS1,
    sector 0), the next `n_ut` in cell 1, …; the serving sector is the one with the highest gain, often not the cell of
    the drop. The name says it too, e.g. `"BS5:0_UT11"` = site BS5, sector 0, UT 11
  - Coefficients and delays lists of `n_snap` arrays `(n_ut_port, n_bs_port, n_tap)` (one array with `stack`) (downlink; `uplink` swaps the first two)
- **`gain_dB`** — Coupling gain or RSRP in dB of each UT to each BS sector, e.g. for the SIR and SINR (see
  [attach_terminals](#attach_terminals)); `(n_ut_total, n_bs_node)`
- **`layout`** — The simulated layout: BS and UT positions, link states, pairing; keys in [layout](#layout)
- **`chan_ind`** — Indices of each channel, 0-based; int64; `(4, n_channel)`:
  - row 0: BS sector, the Tx node of `layout` and the column of `gain_dB`
  - row 1: UT, the Rx node of `layout` (`UT1` = 0) and the row of `gain_dB`
  - row 2: frequency, the entry of `center_freq`
  - row 3: link, the index into the arrays of `layout["links"]` (LOS and indoor state, conf name), shared by the
    sectors of a site; [get_link_lsp](#get_link_lsp) gives its large-scale parameters

### Example:
```python
import numpy as np
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", center_freq=3.5e9, panel=[4, 4, 1, 1] )
ut = qd.arrayant.generate_antenna( "xpol" )
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "UMa", 3.5e9, n_ut=10, seed=1 )  # 19 sites
lsp = qd.layout.get_link_lsp( layout )[chan_ind[3], chan_ind[2]]   # LSPs of each channel, (n_channel, 8)
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "UMi", 3.5e9, n_ut=10, seed=1, grid=[0],
                                                      time_grid=[0.1] )

# 64 subcarriers
H = qd.channel.freq_response( chan[0]["coeff"], chan[0]["delay"], np.linspace(0, 1, 64), 20e6 )

# 4 outdoor UTs on a line from the site at (0, 0), without wrap-around
P = np.array([[50.0, 100.0, 200.0, 400.0], [0.0, 0.0, 0.0, 0.0], [1.5, 1.5, 1.5, 1.5]])
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "UMa", 3.5e9, n_ut=0, seed=1, grid=[0],
                                                      indoor=[0], ut_pos=P, wrap=False )
```

### Notes:
- **Scenario defaults** (TR 38.901 Tables 7.2-1 to 7.2-5 and 7.8-7); the UTs are at 1.5 m (InH 1 m, InF_HH 3 m),
  in buildings on their floor:

  | Scenario | BS layout | BS height | UTs indoors | UT speed |
  | --- | --- | --- | --- | --- |
  | UMa | 19 sites × 3 sectors, ISD 500 m, wrap-around | 25 m | 80 % | 3 km/h |
  | UMi | 19 sites × 3 sectors, ISD 200 m, wrap-around | 10 m | 80 % | 3 km/h |
  | RMa | 19 sites × 3 sectors, ISD 1732 m, wrap-around | 35 m | 50 %, the others in cars | 3 km/h, cars 40 km/h |
  | SMa | 19 sites × 3 sectors, ISD 1299 m, wrap-around | 35 m | 80 %, the others in cars | 3 km/h, cars 40 km/h |
  | InH_Open, InH_Mixed | Hall 120 × 50 m, 12 BSs 20 m apart | 3 m | all | 3 km/h |
  | InF_SL, InF_DH | Hall 120 × 60 × 10 m, 18 BSs 20 m apart | 1.5 m (SL), 8 m (DH) | all | 3 km/h |
  | InF_DL, InF_SH, InF_HH | Hall 300 × 150 × 10 m, 18 BSs 50 m apart | 1.5 m (DL), 8 m (SH, HH) | all | 3 km/h |

  `n_ut` UTs are dropped in each cell (`n_ut_total` = `n_ut` × the number of BS sectors, plus the UTs of `ut_pos`);
  with the wrap-around, the outer cells see the interference of a large network, also with one site
- **Serving sector**: the BS sector with the highest coupling gain (`"large_scale"`, TR 38.901 Table 7.8-1) or RSRP
  (`"rsrp"`, Table 7.8-2) at the first frequency, with its arrays and the first BS port with non-zero weights (no beam selection),
  see [attach_terminals](#attach_terminals). `links` = `"all"` generates the rays of all links once; the others generate only those to
  the serving sites, and with `"rsrp"` the attachment first generates the rays of all links in batches and discards
  them: about 1/n_site more ray generation than `"all"` (5 % with 19 sites), while only the rays to the serving
  sites are held
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share, floor, heading, speed and
    direction
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance (`ut` entry 1 applies to the random UTs only) and no drop area
  - they move with `time_grid` like dropped UTs; `ut=[nan, nan, 0]` keeps them still
  - the random UTs follow with names after them, so placing UTs changes their heading, direction and floor
- **Time evolution**: the UTs move from their drop position along their direction at their speed; delays and angles of
  the clusters stay, the phases follow the motion (mobility `"phase"` of [get_channels_from_rays](#get_channels_from_rays); `"quadriga"`:
  `"drift"`, with fixed scatterers)
- **Several frequencies**: by default, the clusters come from the same random values at all frequencies, scaled by the
  spreads of each frequency (method `"38.901_MF"`, TR 38.901 clause 7.6.5)
- **Arrays per frequency**: one array is used unchanged at all frequencies (element positions in metres; a grip array
  holds the loss of its own band); one array per frequency sets each band, as [set_antenna](#set_antenna) with `center_freq`
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift), with the two ends swapped in all
  members and the name; `chan_ind` and `gain_dB` keep the downlink meaning. This is the uplink of a TDD system; for FDD,
  add the uplink frequency to `center_freq`
- **Large-scale parameters per channel**: `qd.layout.get_link_lsp(layout)[chan_ind[3], chan_ind[2]]`, one row of 8 per
  channel; the LOS state is `layout["links"]["los"][chan_ind[3]]` (1 = LOS; a UT in a building uses the
  `*_LOS_O2I` conf, which has no LOS ray: [get_link_lsp](#get_link_lsp) gives KF = 1e-10)
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `links` = `"all"` multiplies it by the number of BS sectors; `"site"` by the sectors per site (3)

### See also:
- [channel](#channel) (the keys of the channels)
- [freq_response](#freq_response) (frequency response of the channels at given subcarriers)
- [generate_layout](#generate_layout) (the scenario layouts and their inputs in full)
- [get_channels_layout](#get_channels_layout) (channels of any layout)
- [channel.ieee_indoor](#channel.ieee_indoor) (the IEEE indoor models)
- [channel.cdl](#channel.cdl) (the CDL link-level models)

---

<a id="sec-geometry-based-stochastic-model"></a>
# Geometry-based stochastic model

All functions of this section are in the submodule `quadriga_lib.gbsm`: `ssf_rays` is called as
`quadriga_lib.gbsm.ssf_rays`, `gbsm.draw` as `quadriga_lib.gbsm.draw`.

A **geometry-based stochastic model** (GBSM) generates channels from statistics of a type of environment, the *scenario*
(e.g. urban macro-cell with or without line of sight), instead of from the geometry of one site. The functions of this
section implement 3GPP TR 38.901 clause 7.5 steps 2 to 10 and the sub-cluster split of step 11 (LOS probability, path
loss, outdoor-to-indoor (O2I) penetration loss, large-scale parameters (LSPs), clusters and rays, without antennas)
with the spatial consistency of clause 7.6.3, oxygen absorption (clause 7.6.1) and polarization power variability
(clause 7.6.16); [gbsm.single_link_channel](#gbsm.single_link_channel) computes the coefficients of step 11 with the antennas.

**Scenario parameters.** A scenario is a dict of numeric keys (`scenpar`), a path-loss dict (`plpar`: the entry `model`
and the model parameters) and optional short names, read from a conf file by [conf_file_read](#conf_file_read);
[Scenario conf files](formats/conf.md) describes the format, the shipped files and the keys. The module finds the
folder of the shipped files at run time (for pip below `sys.prefix` or the user base), also after the installation was
moved. Every function that takes `scenpar` accepts the dict of [conf_file_read](#conf_file_read) or [scenpar_validate](#scenpar_validate) or any subset
of its keys (`None` = all defaults), completes a copy with the defaults of missing keys and validates it with
[scenpar_validate](#scenpar_validate), whose messages pass through, also for keys the function does not use. A key `SubpathMethod`
(QuaDRiGa's structs) must be `"legacy"`. Invalid input raises `ValueError`, a problem with a file's access or content
`RuntimeError`.

**Workflow** for one drop of a set of links (terms: see Terms below):

1. [conf_file_read](#conf_file_read): the scenarios, one per LOS and indoor state
2. Per link, by the caller with own SOS generators ([sos.init](#sos.init), [sos.rand](#sos.rand), [sos.randn](#sos.randn)): the indoor
   state, a Uniform(0,1) value at the decorrelation distance `IO_state_lambda` of the O2I files below an indoor ratio
   of the caller's choice (e.g. TR 38.901 Table 7.2-1), and for indoor UTs [o2i_loss](#o2i_loss) (`loss_dB`, `d2d_in`); then the
   LOS state, a Uniform(0,1) value at `LOS_state_lambda` of the NLOS file below `p_los` of [los_probability](#los_probability) at
   `d2d_out = max(d2D - d2d_in, 0)`. The caller chooses the `los_probability` model and the `o2i_loss` models and
   weights (TR 38.901 Tables 7.4.2-1, 7.4.3-2). The states assign each link to a scenario and give the `o2i` flags of
   [ssf_clusters](#ssf_clusters); steps 3 to 6 run per scenario
3. Per BS site and scenario, once, with one seed for all sets: [gbsm.init](#gbsm.init) of the random sets in the table
   below, with the rotation of each set (passed on to step 4); `"lsf"` with the link positions for the bias removal
4. [gbsm.draw](#gbsm.draw) of each set at the links (the shared `"ray"` set with `center_freq`, the list later passed to
   [ssf_rays](#ssf_rays)); [path_loss](#path_loss) (`pl_dB`, `sf_sigma_dB`; column 10 of the `"lsf"` set as `rnd_he`); [lsp_generate](#lsp_generate)
   with `sf_sigma_dB` (`lsp`, `abs_toa`, `gr_eps`, `eod_offset_deg`, `lsp_mu`, `lsp_sigma` for step 5)
5. [ssf_clusters](#ssf_clusters) (`n_cluster` is the caller's choice) and [ssf_rays](#ssf_rays) (one ray dict per link), called as in the
   table below
6. Per link and segment: [ssf_scatterers](#ssf_scatterers) if the mobility is `drift`; then [gbsm.single_link_channel](#gbsm.single_link_channel) with the
   link gain (see Terms) as `link_gain_dB` (TR methods: once per ray dict, which holds one frequency; `"quadriga"`:
   once per `i_freq`), or [ssf_paths](#ssf_paths) for other channel functions

| Method | Random sets (`set_id`) | Calls in step 5 |
| --- | --- | --- |
| `"38.901"` | `"lsf"`; `"cluster"` -1 and one per frequency; `"ray"` one per frequency | per frequency `k`: [ssf_clusters](#ssf_clusters) and [ssf_rays](#ssf_rays) (`i_freq = 0`) with frequency `k` of all per-frequency inputs, frequency axis kept (`lsp[:, k:k+1]`, likewise `center_freq`, `lsp_mu`, `lsp_sigma`, `eod_offset_deg`, `gr_eps`), and the sets of frequency `k` (`rnd_freq`, `rnd_ray`) as [gbsm.draw](#gbsm.draw) returns them |
| `"38.901_MF"` | as `"38.901"` | [lsp_generate](#lsp_generate) at the anchor frequency with the same `rnd` gives `lsp_anchor`; [ssf_clusters](#ssf_clusters) once; [ssf_rays](#ssf_rays) per frequency `k` with `i_freq = k` |
| `"38.901_LB"`, `"38.901_MF_LB"` | as `"38.901"` | as `"38.901"` and `"38.901_MF"`; the ray model of TR 38.901 clause 7.6.2.2 (table in [ssf_rays](#ssf_rays)), `NumSubPaths` rays per cluster |
| `"quadriga"` | `"lsf"`; `"cluster"` -1; `"ray"` -1 | [ssf_clusters](#ssf_clusters) and [ssf_rays](#ssf_rays) once for all frequencies |

For moved positions, evaluate [gbsm.draw](#gbsm.draw) (`"lsf"`), [path_loss](#path_loss), [lsp_generate](#lsp_generate) and for indoor UTs [o2i_loss](#o2i_loss)
again with the same SOS phases: they give the link gain (see Terms) and `kf_ratio` = KF(position) / KF(drop) from
slice 1 of `lsp`. Ray dicts can also come from path data, with [gbsm.rays_from_paths](#gbsm.rays_from_paths) (e.g. of [qrt_file_read](#qrt_file_read)), or
be filled directly (keys in [gbsm_rays](#gbsm_rays)); continue with step 6.

**Terms.** TR 38.901 names where they exist; QuaDRiGa names are marked:

| Term | Meaning |
| --- | --- |
| scenario | type of environment with its statistics: numeric keys `scenpar`, path-loss model, short names (one conf file) |
| link | one Tx-Rx pair of a batch (column `l` of `rx_pos`) |
| drop | one realization of LSPs, clusters and rays at the link positions; the positions the ray data refer to |
| cluster | one of the N NLOS clusters of a link: delay, power, angles (TR 38.901 clause 7.5 steps 5 to 7) |
| slot | index in the [ssf_clusters](#ssf_clusters) outputs: 0 LOS, 1 ground reflection (GR, if enabled), then the N clusters |
| sub-cluster | one of the three parts of a split cluster (step 11, Table 7.5-5) |
| ray | one of the `NumSubPaths` rays of a cluster, or the LOS or GR ray (QuaDRiGa: sub-path) |
| kept ray | a LOS or GR ray, or an NLOS ray with power > 0 at some frequency (at `i_freq` in [gbsm.single_link_channel](#gbsm.single_link_channel)) |
| path | a propagation path as `channel.spherical` / `channel.planar` take it and QRT files store it; [ssf_paths](#ssf_paths) makes one per kept ray (QuaDRiGa also says path for a cluster) |
| tap | rays summed in one output tap: the LOS ray, the GR ray, a sub-cluster (TR methods) or a cluster (`"quadriga"`) |
| snapshot | one Tx and Rx position and orientation at which coefficients are computed (QuaDRiGa) |
| segment | the snapshots of one drop over which the ray data are kept (QuaDRiGa) |
| mobility | how the paths follow moved ends within a segment: `phase` (phase rotation per ray, delays and angles fixed) or `drift` (scatterers fixed, geometry recomputed; QuaDRiGa drifting; validity in [ssf_paths](#ssf_paths)); `auto`: `phase` for the TR methods, `drift` for `"quadriga"` |
| scatterer | first-bounce (FBS) and last-bounce (LBS) interaction point of a ray; one point for LOS (direct line) and GR (ground) (QuaDRiGa) |
| coefficient power | power of a ray without link gain and oxygen loss (key `power` of the ray dict): the powers of TR 38.901 eq. (7.5-30) split over the rays, GR as [ssf_clusters](#ssf_clusters) sets it; for data from paths the path gain |
| path gain | linear power gain of a path incl. link gain and oxygen loss |
| link gain | `-pl_dB - loss_dB + 10·lg(SF)` in dB of a link at a position and frequency (`link_gain_dB`), with `pl_dB` of [path_loss](#path_loss), `loss_dB` of [o2i_loss](#o2i_loss) (0 outdoors) and SF the linear shadow fading, slice 2 of `lsp` |
| random set | the spatially correlated random values of one `set_type` and `set_id` (table in [gbsm.draw](#gbsm.draw)) |
| generator | one spatially correlated random field, a [sum-of-sinusoids (SOS)](#sec-sum-of-sinusoids-random-number-generator) generator; one column of a random set |
| SOS phases | the random phases of the sinusoids of the generators of a random set (`phase`); evaluated at positions, they give its random values. "Phase" alone is the phase of a coefficient or ray |
| block | the generators of one random quantity in a set |

**Codes.** Path type: 0 LOS, 1 GR, 2 NLOS. Tap: rays with equal value form one tap; [ssf_rays](#ssf_rays) gives 3·s + i, with s
the slot and i the sub-cluster (0, 1, 2) of a split cluster, else 0 (LOS 0, GR 3, the first NLOS cluster 3 without and
6 with GR).

**Model properties.** UTs closer than `SC_lambda` get correlated clusters and rays (TR 38.901 clause 7.6.3.1). In `"38.901"` and `"38.901_MF"`, the tap
fading of separately dropped UTs then stays correlated over metres instead of a few wavelengths
(tap-power correlation 0.5 at about 0.3·`SC_lambda`, 0.1 at 0.8·`SC_lambda`); `"quadriga"` and the `_LB` methods, whose ray delays change over
about 1.6·c·c_DS/c_ASA, avoid this from about two wavelengths on (with the preset `Exp256`, nearer UTs decorrelate
faster than a moved UT). In all methods,
the cluster delays and angles of separately dropped UTs change faster than for a moved UT, so their single-frequency
channel and Doppler are wrong at small distances: for close UTs, drop once and move them with [ssf_paths](#ssf_paths) or
[gbsm.single_link_channel](#gbsm.single_link_channel). Across bands, `"quadriga"` uses one ray set, so the fading is correlated; the TR methods draw coupling, XPR and phases per frequency
(the `_LB` methods also the ray offsets and delays), so it is independent, also with `"38.901_MF"`, which keeps the delays and
angles. The coefficients of all paths include the phase −2π·`path_length`/λ. TR 38.901 eq. (7.5-22) has no such phase
for NLOS rays, so the single-frequency channels of nearby, separately dropped UTs are less correlated than in the TR.
For metric 6 of Table 7.8-5 (TR methods), use output `"rays"` and mobility `"phase"` of [gbsm.single_link_channel](#gbsm.single_link_channel),
and multiply only the coefficients of the NLOS paths (`path_type` 2) by exp(+j·2π·`path_length`/λ) before summing the
paths. Taps have no `path_length`, and in mobility `"drift"` the factor would also remove the Doppler shift of a moving
UT. With the UT orientation of Table 7.8-2 (β = 90°, random headings), the correlation stays low also with this
factor.

**Conventions.** `N = NumClusters - 1` is the number of NLOS clusters: `NumClusters` counts the LOS slot, as in
QuaDRiGa. Positions are in m; in the batch functions one column (x, y, z) per link: `rx_pos` is `(3, n_link)` (empty: no
links), `tx_pos` is `(3,)` (one Tx for all links) or `(3, n_link)`; heights are the z coordinates. The one-link
functions take a position as a `(3,)` array, and [gbsm.single_link_channel](#gbsm.single_link_channel) one column per snapshot; scatterer
positions are `(3, n)`. Angles are elevations, not TR zenith angles (EOD, EOA, ESD for ZOD, ZOA, ZSD; also in the
conf-file keys): in rad in the GCS, azimuth in [-pi, pi), elevation in [-pi/2, pi/2] with +pi/2 up. Defaults follow TR
38.901 except two deliberate library choices: the SOS preset `Comb256` with bias removal ([gbsm.init](#gbsm.init),
[gbsm.draw](#gbsm.draw)) and `method = "quadriga"` of [gbsm.rays_from_paths](#gbsm.rays_from_paths); QuaDRiGa variants are options. Units: frequencies
in Hz, path loss in dB, DS in s, KF, SF and XPR as linear power ratios, spreads and `_deg` offsets in degrees; conf-file
keys and `scenpar` keys have the units of the file comments (e.g. `PerClusterDS` in ns).

---
<a id="gbsm_rays"></a>
## Ray dict

Also in: [C++](quadriga_lib_api_cpp.md#gbsm_rays) · [MATLAB](quadriga_lib_api_mex.md#gbsm_rays)

- Antenna-free rays of one link at one drop: delays, powers, angles and polarization transfer matrices, with the
  positions the data refer to
- Written by [ssf_rays](#ssf_rays) and [gbsm.rays_from_paths](#gbsm.rays_from_paths), completed by [ssf_scatterers](#ssf_scatterers), read by [ssf_paths](#ssf_paths) and
  [gbsm.single_link_channel](#gbsm.single_link_channel); [ssf_rays](#ssf_rays) returns a list with one dict per link, [generate_rays](#generate_rays) a list with one
  list of dicts per link (one dict per frequency object)

| Key | Type, shape | Meaning | Set by |
| --- | --- | --- | --- |
| `method` | str | `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; GR power law and default mobility | all |
| `tx_pos`, `rx_pos` | float, `(3,)` | Tx and Rx position the ray data refer to in [m] | all |
| `center_freq` | float, `(n_freq,)` | Carrier frequencies in [Hz] | all |
| `delay` | float, `(n_ray,)` | Delays in [s] relative to the LOS delay d3D / c, d3D the Tx-Rx distance | all |
| `power` | float, `(n_ray, n_freq)` | Coefficient powers (linear) without link gain; data from paths: path gain | all |
| `aod`, `eod`, `aoa`, `eoa` | float, `(n_ray,)` | Departure and arrival azimuth and elevation in [rad], GCS | all |
| `polmat` | float, `(8, n_ray, n_freq)` | Polarization transfer matrices incl. initial phases, real, rows as in [channel.planar](#channel.planar) | all |
| `path_type` | uint32, `(n_ray,)` | 0 = LOS, 1 = GR, 2 = NLOS | all |
| `tap` | uint32, `(n_ray,)` | Tap index; rays with equal index form one tap | all |
| `gr_eps` | complex, `(n_freq,)` or empty | Ground permittivity, used as `conj(gr_eps)`; needed where a GR ray is recomputed | [ssf_rays](#ssf_rays), [gbsm.rays_from_paths](#gbsm.rays_from_paths) |
| `fbs_pos`, `lbs_pos` | float, `(3, n_ray)` or empty | First- and last-bounce scatterer positions in [m] | [ssf_scatterers](#ssf_scatterers), [gbsm.rays_from_paths](#gbsm.rays_from_paths) |
| `fallback` | uint32, `(n_ray,)` or empty | 1 = ray lengthened by the solver fallback | [ssf_scatterers](#ssf_scatterers) |

- **Inputs and outputs**: on output all keys are present, empty where not set. As input, the keys set by all are
  required and the others may be missing (then empty); integer keys accept any real dtype. Unknown keys raise
  `ValueError` unless `strict` is `False` (argument of the call or key of the dict; see [General usage
  notes](python_api.html#sec-general-usage-notes))
- **Scatterers**: a dict has scatterers when `fbs_pos` has `n_ray` columns (a dict with no rays counts as having
  them). [ssf_scatterers](#ssf_scatterers) overwrites given scatterers, so solve rays without scatterers separately and concatenate
  the arrays
- **Rays from another source** take tap indices the dict does not use; at most one LOS and one GR ray and one
  `method` for all rays
- **Extreme inputs**: extreme but finite inputs (e.g. an XPR of 1000 dB, `kf_ratio` or positions near the range of
  float) can give non-finite keys or outputs; the error message of the function that reads the dict then names the
  key, not the input

---
<a id="conf_file_list"></a>
## conf_file_list
List the scenarios defined by the conf files in a set of directories

Also in: [C++](quadriga_lib_api_cpp.md#conf_file_list) · [MATLAB](quadriga_lib_api_mex.md#conf_file_list)

- Lists the [scenario conf files](formats/conf.md) in each directory: the regular files and symbolic links to regular
  files named `<scenario>.conf` (case-sensitive, non-empty scenario name), not recursive: the directories in the given
  order, the files of one directory in byte-wise sorted order of their names
- A file name found in an earlier directory is skipped, so a local folder can override the files of a shared one
- With `include_shipped = True` the folder of the conf files that come with the library is searched last, by the
  same rules, so a file in `dirs` overrides the shipped file of the same name. A short name of a shipped file that
  equals a file name or short name found in `dirs` is skipped (the user's entry wins; [conf_file_read](#conf_file_read) still reads
  the shipped file by that name)
- With `parse_shortnames = True` every line `ShortName = name` that is not a comment adds an entry right after its file,
  unless the name is that of its own file (as in a copy of a shipped file saved under its short name); other lines are
  not examined
- Raises `RuntimeError` if a short name that is not skipped equals an earlier entry, if a file name equals an earlier
  short name, if a `ShortName` value is not one name, or if a listed file cannot be opened
- A directory that does not exist, is not a directory or cannot be listed is skipped; an empty string `""` is the
  current directory

### Usage:
```python
scenarios, file_names, file_dirs = quadriga_lib.gbsm.conf_file_list( dirs, *, parse_shortnames, \
    include_shipped )
```

### Inputs:
- **`dirs`** — Directories, searched in this order; one path or a list or tuple of paths, each a str,
  bytes or path-like object (e.g. `pathlib.Path`); can be an empty list or `None`
- **`parse_shortnames`** — `True`: read the files and add their short names; `False`: list the files
  only, which is faster; default: True
- **`include_shipped`** — `True`: search the folder of the shipped conf files after `dirs`; `False`:
  only `dirs`; default: True

### Outputs:
- **`scenarios`** — Scenario names and short names; list of str; length `n_scen`
- **`file_names`** — File name including `.conf` for each entry; list of str; length `n_scen`
- **`file_dirs`** — Directory of the file for each entry, exactly as given in `dirs` (a path-like object
  converted with `os.fspath`), or the absolute path of the shipped folder; list of str; length `n_scen`

### See also:
- [conf_file_read](#conf_file_read) (read one of the files)

---
<a id="conf_file_read"></a>
## conf_file_read
Read and validate a QuaDRiGa scenario configuration file

Also in: [C++](quadriga_lib_api_cpp.md#conf_file_read) · [MATLAB](quadriga_lib_api_mex.md#conf_file_read)

- Reads a [scenario conf file](formats/conf.md): the numeric scenario keys, the path-loss parameters and the short
  names
- Raises `RuntimeError` if the file cannot be opened or is a directory
- Raises `ValueError` if `fn` is a name (see Inputs) that is not a shipped scenario
- Raises `RuntimeError` with file name and line number for a line that does not follow the
  [conf file syntax](formats/conf.md#conf-syntax), and with `validate = True` for a value that fails [scenpar_validate](#scenpar_validate)
- The outputs differ from C++: the path-loss model `pl_model` is the key `model` of `plpar`, the C++ outputs
  `key_order` and `pl_order` set the order of the keys, and `lsp_xcorr_pd` is called `lsp_xcorr_chk`

### Usage:
```python
scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys = \
    quadriga_lib.gbsm.conf_file_read( fn, *, validate )
```

### Inputs:
- **`fn`** — Path to the conf file, or the name or short name of a shipped scenario (see [conf_file_list](#conf_file_list)) if it
  does not end in `.conf` and contains no `/` or `\`; a file without the extension is read by its path, e.g.
  `./name`. The short name of a shipped file is its file name without `3GPP_38.901_v19_` and `.conf`, e.g. `UMa_NLOS`
- **`validate`** — `True`: apply the value checks of [scenpar_validate](#scenpar_validate); `False`: only the line
  grammar is checked; default: True

### Outputs:
- **`scenpar`** — Scenario parameters; dict with all scenario keys as floats in the canonical order of
  [scenpar_validate](#scenpar_validate)
- **`plpar`** — Path-loss parameters; dict with the entry `model` (str, only if the file states
  `PL_model`) first, then one entry per `PL_` key in file order, named without the prefix `PL_`; each
  is a 1D array with one or more values; `{}` if the file has no `PL_` key
- **`lsp_xcorr`** — LSP cross-correlation matrix; symmetric with unit diagonal; order of rows and
  columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` is no error here, but [lsp_generate](#lsp_generate)
  raises `ValueError` for the scenario; bool
- **`short_names`** — Values of all `ShortName` lines in file order; list of str
- **`ignored_keys`** — Unknown keys, each once, in the order of their first occurrence; list of str

### See also:
- [scenpar_validate](#scenpar_validate) (value checks and defaults)
- [conf_file_list](#conf_file_list) (find the conf files in a set of directories)
- [conf_file_write](#conf_file_write) (write a conf file)

---
<a id="conf_file_write"></a>
## conf_file_write
Write a QuaDRiGa scenario configuration file

Also in: [C++](quadriga_lib_api_cpp.md#conf_file_write) · [MATLAB](quadriga_lib_api_mex.md#conf_file_write)

- Writes scenario parameters, path-loss parameters and short names to a [scenario conf file](formats/conf.md), in the
  layout of the conf files of QuaDRiGa; every written file passes [conf_file_read](#conf_file_read) with `validate = True`, without
  ignored keys and with the same values bit for bit
- The header has the scenario name, `ref`, the validity range and the short names. Up to 10 sections follow, each with
  an optional line `% See: ref; ref_sec` and, for the LSPs and the path-loss model, the formulas as comments; the
  `plpar` keys are written in dict order. Sections by entry of `ref_sec`: 0 large-scale distributions, 1 large-scale
  decorrelation distances, 2 inter-parameter correlations, 3 model parameters, 4 small-scale decorrelation distance, 5
  ground reflection, 6 absolute TOA, 7 path-loss model, 8 EoD offset, 9 optional modelling components; 0 to 7 are those
  of QuaDRiGa, so its 8 section references can be passed unchanged
- Numbers are written independent of the locale; `Inf`, `-Inf` and `-0` are kept
- `write_defaults = False`: only keys whose value differs from the default (bit for bit); a section without a written
  key is left out
- All inputs are validated before the file is opened: the checks of [scenpar_validate](#scenpar_validate); `model`, the other keys of
  `plpar` and the short names are names, the short names distinct; every `plpar` key has at least one value and no
  `NaN`; `fn`, `ref` and `ref_sec` have no line break
- A failed call creates no file and leaves an existing file unchanged; the directory must be writable

### Usage:
```python
quadriga_lib.gbsm.conf_file_write( fn, scenpar, plpar, *, short_names, ref, ref_sec, valid_range, \
    write_defaults )
```

### Inputs:
- **`fn`** — Path of the conf file to write
- **`scenpar`** — Scenario parameters; dict with any subset of the keys returned by
  [conf_file_read](#conf_file_read); real scalars (int, float, bool or a numpy value with one element); missing keys
  have their default; `None` or `{}` writes the default set
- **`plpar`** — Path-loss parameters; dict with the entry `model` (str) and one real scalar, list or
  1D array per further entry, named without the prefix `PL_`, as returned by [conf_file_read](#conf_file_read);
  written in dict order; `None` or `{}`: no path-loss section; default: None
- **`short_names`** — Short names of the scenario; list of str or one str; each one name of the
  characters `A-Z`, `a-z`, `0-9`, `_`; distinct; default: None
- **`ref`** — Literature reference; written in the header and before each non-empty entry of
  `ref_sec`; str; default: None (no reference)
- **`ref_sec`** — Reference per section, indexed as listed above; list of up to 10 str; an empty or
  missing entry writes no reference; default: None
- **`valid_range`** — Validity range, written as comment; rows: frequency in GHz, distance, BS
  height, UT height in m; columns: lower and upper end, one value is written if both are equal; a
  row with `NaN` is not written; `(4, 2)`; default: None
- **`write_defaults`** — `True`: write all keys; `False`: write only keys that differ from their
  default; default: False

### See also:
- [conf_file_read](#conf_file_read) (read the file back)
- [scenpar_validate](#scenpar_validate) (value checks and defaults)

---
<a id="gbsm.draw"></a>
## gbsm.draw
Spatially correlated normalized random values of one random set at a set of links

Also in: [C++](quadriga_lib_api_cpp.md#gbsm_draw) · [MATLAB](quadriga_lib_api_mex.md#gbsm_draw)

- Evaluates the SOS phases of [gbsm.init](#gbsm.init) at the links as [sos.val](#sos.val), with the frequencies turned by `rotation`,
  one column per generator (`n_gen` columns, set table below). The value of a link depends neither on the other links
  of the call nor on the other columns; with `dual_mobility = False` not on `tx_pos`
- `dual_mobility = True`: Tx and Rx both move; each column is the two-device generator of [sos.val](#sos.val) with the
  decorrelation distance of the column at the Rx and that of its mirror generator at the Tx (e.g. departure and
  arrival quantities exchange). While one end stays, a column changes as in single mobility; when one end moves far,
  the link decorrelates. Swapping Tx and Rx exchanges the mirror columns; a self-mirrored column keeps its value,
  except block 14 of the shared "ray" set when `PerClusterAS_D` and `PerClusterAS_A` differ. Every column keeps
  its distribution
- 2D mode (`horizontal = True`, TR): the values are correlated in the x-y plane; links with equal `floor_id` share one
  field, fields of different floors are uncorrelated at equal horizontal positions (TR 38.901 Table 7.5-6 note 3):
  exactly for IDs in the same group of `n_coeff` consecutive IDs (0 to `n_coeff - 1`, ...), otherwise up to a random
  residual of standard deviation `1/sqrt(2·n_coeff)`. In dual mobility both devices of a link are on the link's floor
- 3D mode (legacy QuaDRiGa): the height separates the floors, so UTs on different floors are correlated by the ACF of
  their height difference. The per-link statistics are the same in both modes
- An empty set (`NumClusters = 1`) gives `(n_link, 0)` and accepts any empty `phase`

Random sets, with `N = NumClusters - 1` and `M = NumSubPaths`; a set never changes size (new random quantities come in
new sets), and a decorrelation distance of 0 is used as 0.1 m:

| `set_type`, `set_id` | `n_gen` | Columns | Decorrelation distance | Used by |
| --- | --- | --- | --- | --- |
| `"lsf"` | 11 | 0 to 7 DS, KF, SF, ASD, ASA, ESD, ESA, XPR and 8 absolute TOA, Normal(0,1); 9 ground permittivity and 10 UMa environment height hE, Uniform(0,1) | `DS_lambda` ... `XPR_lambda` (0 to 7), `absTOA_lambda` (8), `SC_lambda` (9), `SF_lambda` (10) | [lsp_generate](#lsp_generate) `rnd`, [path_loss](#path_loss) `rnd_he` (column 10) |
| `"cluster"`, -1 | `9·N` | column `b·N + n` for block `b` and NLOS cluster `n`: block 0 delay, Uniform(0,1); blocks 1 to 8 Normal(0,1): 1 to 4 sign of AOD, AOA, EOD, EOA, 5 to 8 offset of the same | `SC_lambda` | [ssf_clusters](#ssf_clusters) `rnd` |
| `"cluster"`, `k` | `N` | cluster shadowing at frequency `k`, Normal(0,1) | `SC_lambda` | [ssf_clusters](#ssf_clusters) `rnd_freq`, slice `k` |
| `"ray"`, -1 or `k` | `14·N·M + N` | blocks 0 to 14, below | `SC_lambda`; block 14: 1.6·c·c_DS / `PerClusterAS_A` (in rad), within 0.1 m to 10 km, with the c_DS of frequency `k` (set `k`) or the mean c_DS over `center_freq` (set -1); at the Tx in dual mobility `PerClusterAS_D` in place of `PerClusterAS_A` | [ssf_rays](#ssf_rays) `rnd_ray`: -1 for `"quadriga"`, `k` as slice `k` for the TR methods |

A `"ray"` set holds block `b` up to 12 for ray `m` of NLOS cluster `n` in column `b·N·M + n·M + m`: 0 to 3 coupling
ranks of AOD, AOA, EOD, EOA; 4 XPR; 5 to 8 initial phases θθ, θφ, φθ, φφ; 9 to 12 polarization power variability of
the same. Block 13, the XPR per cluster, is in column `13·N·M + n`; block 14, the ray delay of `"quadriga"` and
the `_LB` methods, in column
`13·N·M + N + n·M + m`. All blocks are Normal(0,1) except block 14, Uniform(0,1).

### Usage:
```python
rnd = quadriga_lib.gbsm.draw( scenpar, set_type, tx_pos, rx_pos, phase, *, rotation, set_id, preset, \
    floor_id, center_freq, dual_mobility, horizontal )
```

### Inputs:
- **`scenpar`** — Scenario parameters; decorrelation distances, `NumClusters`, `NumSubPaths`, `PerClusterDS*`,
  `PerClusterAS_A` and `PerClusterAS_D`
- **`set_type`** — Set type of [gbsm.init](#gbsm.init); str
- **`tx_pos`** — Tx positions in m; used in dual mobility, always validated; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`; empty = no links
- **`phase`** — SOS phases from [gbsm.init](#gbsm.init), finite; `(n_coeff, n_gen, 2)`
- **`rotation`** — Rotation of the frequency set from [gbsm.init](#gbsm.init) (`rotate = True`), orthogonal within 1e-6;
  `None` or empty = no rotation (the fixed preset); `(3, 3)`; default: None
- **`set_id`** — Set of [gbsm.init](#gbsm.init): `-1` = shared set, `k >= 0` = set of frequency `k`; ignored for `"lsf"`;
  another set with the same `n_gen` is not detected; default: -1
- **`preset`** — Preset of [gbsm.init](#gbsm.init); another preset with the same `n_coeff` is not detected; default:
  `"Comb256"`
- **`floor_id`** — Floor number of the UT per link, ground floor 0 (a label; `n_fl - 1` for the UT heights of TR 38.901
  Table 7.2-1, 0 for outdoor UTs); int or float array; `None` or empty = floor 0; 2D mode only; `(n_link,)`;
  default: None
- **`center_freq`** — Carrier frequencies in Hz; required by the `"ray"` sets, whose block 14 uses the c_DS of
  frequency `set_id` (set `k`) or their mean c_DS (shared set): pass the list of the simulation (the shared set: the same
  list as to [ssf_rays](#ssf_rays)); ignored and not checked for all other sets; `(n_freq,)`; default: None
- **`dual_mobility`** — `True`: Tx and Rx both move; default: False
- **`horizontal`** — `True`: 2D mode; `False`: 3D mode; default: True

### Output:
- **`rnd`** — Random values; `(n_link, n_gen)`

### See also:
- [gbsm.init](#gbsm.init) (the SOS phases and the rotation)
- [lsp_generate](#lsp_generate) (the large-scale parameters from the `"lsf"` set)
- [path_loss](#path_loss) (column 10 of the `"lsf"` set as `rnd_he`)
- [ssf_clusters](#ssf_clusters) (the clusters from the `"cluster"` sets)
- [ssf_rays](#ssf_rays) (the rays from the `"ray"` sets)

---
<a id="gbsm.init"></a>
## gbsm.init
SOS phases and rotation of one random set of a BS site and scenario

Also in: [C++](quadriga_lib_api_cpp.md#gbsm_init) · [MATLAB](quadriga_lib_api_mex.md#gbsm_init)

- Draws the SOS phases of one random set: the random phases of the sinusoids of its `n_gen`
  [sum-of-sinusoids (SOS)](#sec-sum-of-sinusoids-random-number-generator) generators (`n_gen` and the
  columns in the set table of [gbsm.draw](#gbsm.draw)), as [sos.init](#sos.init); [gbsm.draw](#gbsm.draw) evaluates them at the links. Store
  `phase` and `rotation`, or the seed, to evaluate the same fields again along tracks or on maps
- `rotate = True`: also returns the random rotation of the frequency set that [sos.init](#sos.init) draws for the seed of the
  set, one for all generators of the set; without it, far-apart links keep a correlation residual of rms
  `1/sqrt(2·n_coeff)` that is the same in every drop (see [sos.init](#sos.init)). `False`: no rotation. The `"lsf"` bias
  removal uses the rotated frequencies, so pass the same `rotation` to [gbsm.draw](#gbsm.draw)
- Within one drop, the columns of a set keep a sample cross-correlation of rms about `1/sqrt(2·n_coeff)` (0.04 for 256
  sinusoids, also with `rotation`), so the inter-LSP correlations of one drop of 3000 links differ from those of the
  conf file by about 0.04 rms, single pairs by up to about 0.15; this averages out over drops
- The SOS phases and the rotation are a fixed function of `seed`, `set_type` and `set_id`, equal on all platforms
  within rounding (bias-removed `"lsf"` phases within about 2e-14 rad; they also depend on whether the rotation is
  requested); the sets are independent; each scenario of a site needs its own seed
- `"lsf"` bias removal (`remove_bias`): [sos.remove_bias](#sos.remove_bias) sets the sample mean of columns 0 to 8 over the links
  (in 2D mode all on floor 0) to 0, so these means do not vary from drop to drop; in dual mobility columns 4 (ASA)
  and 6 (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- `NumClusters = 1`: all sets but `"lsf"` are empty
- TR 38.901 clause 7.4.4 literally: preset `Exp256` without bias removal

### Usage:
```python
phase = quadriga_lib.gbsm.init( scenpar, set_type, *, seed, set_id, preset, tx_pos, rx_pos, \
    dual_mobility, remove_bias, horizontal )
phase, rotation = quadriga_lib.gbsm.init( scenpar, set_type, *, seed, set_id, preset, tx_pos, rx_pos, \
    dual_mobility, remove_bias, horizontal, rotate=True )
```

### Inputs:
- **`scenpar`** — Scenario parameters; the decorrelation distances, `NumClusters` and `NumSubPaths` are used
- **`set_type`** — `"lsf"`, `"cluster"` or `"ray"`; str
- **`seed`** — Seed of the site and scenario; int from -1 to 2^63-1; -1 = system random device, new SOS phases on each
  call; default: -1
- **`set_id`** — `-1` = shared set, `k >= 0` = set of frequency `k`; ignored for `"lsf"`; default: -1
- **`preset`** — Sum-of-sinusoids preset, see [sos.preset](#sos.preset); sets `n_coeff`; default: `"Comb256"`
- **`tx_pos`**, **`rx_pos`** — Bias-removal positions in m as in [gbsm.draw](#gbsm.draw); `"lsf"` only, else `ValueError`;
  default: None
- **`dual_mobility`** — `"lsf"` with bias removal: Tx and Rx both move; as in [gbsm.draw](#gbsm.draw); default: False
- **`remove_bias`** — `"lsf"` only: remove the sample mean over the positions; needs `rx_pos` with at least 3 columns,
  else no effect; default: True
- **`horizontal`** — `"lsf"` with bias removal: `True` 2D, `False` 3D mode; as in [gbsm.draw](#gbsm.draw); default: True
- **`rotate`** — `True`: rotate the frequency set and return the rotation; default: False

### Outputs:
- **`phase`** — SOS phases in rad, in [-pi, pi), row = sinusoid, column = generator; slice 0 = Rx side, slice 1 = Tx
  side; `(n_coeff, n_gen, 2)`
- **`rotation`** — Rotation of the frequency set, `rotate = True` only; `(3, 3)`

### See also:
- [gbsm.draw](#gbsm.draw) (evaluates the SOS phases at the links)
- [sos.init](#sos.init), [sos.val](#sos.val) (SOS phases, rotation and evaluation of one generator)
- [sos.remove_bias](#sos.remove_bias) (the bias removal)

---
<a id="gbsm.rays_from_paths"></a>
## gbsm.rays_from_paths
Ray data of one link from path data (positions, gains, lengths, polarization), e.g. read with qrt_file_read

Also in: [C++](quadriga_lib_api_cpp.md#gbsm_rays_from_paths) · [MATLAB](quadriga_lib_api_mex.md#gbsm_rays_from_paths)

- Returns the ray dict ([gbsm_rays](#gbsm_rays)) (`fallback` empty) from path data in the names and order of [qrt_file_read](#qrt_file_read),
  read with `normalize_polmat = True` (`uplink = True` gives the reverse link; `normalize_polmat = False` leaves only
  the free-space gain in `power`)
- `delay` = (path length - Tx-Rx distance) / c, `power` = path gain. Angles point from the Tx to the first of
  `fbs_pos`, `lbs_pos`, `rx_pos` that differs from it and from the Rx to the first of `lbs_pos`, `fbs_pos`, `tx_pos`;
  GR angles to the image of the other end (z mirrored); 0 if `tx_pos` = `rx_pos`
- QRT stores no path types or taps. Without `path_type`: LOS where FBS = LBS on the direct line (0.1 mm), else NLOS. A
  GR path needs `path_type`: for QRT files whose paths were built from GBSM scatterers pass the `n_interact` of
  [qrt_file_read](#qrt_file_read) (interaction count = path type); for ray-traced files the user sets it (values > 2 raise
  `ValueError`)
- The GR point (`lbs_pos`) must be within 1 mm of z = 0

### Usage:
```python
rays = quadriga_lib.gbsm.rays_from_paths( center_freq, tx_pos, rx_pos, fbs_pos, lbs_pos, path_gain, \
    path_length, polmat, *, method, path_type, tap, gr_eps )
```

### Inputs:
- **`center_freq`** — Frequencies in Hz; `(n_freq,)`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `(3,)`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`
- **`path_gain`** — Path gains (linear); `(n_path, n_freq)`
- **`path_length`** — Path lengths in m; `(n_path,)`
- **`polmat`** — Polarization transfer matrices, real, rows as in [channel.planar](#channel.planar); `(8, n_path, n_freq)`
- **`method`** — Value of `rays["method"]`; sets the GR power law and the default mobility; default: `"quadriga"`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS, at most one LOS and one GR; `(n_path,)`; default: None
- **`tap`** — Tap index; `None`: LOS 0, GR 3, the others 6, 9, ... in path order (3 is kept for GR also without a GR
  path); `(n_path,)`; default: None
- **`gr_eps`** — Ground permittivity (complex), used as `conj(gr_eps)`; needed only where a GR ray is recomputed, i.e.
  in the mobility `drift` at moved ends; `(n_freq,)`; default: None (also if empty)

### Output:
- **`rays`** — Ray dict with `n_ray = n_path`, see [gbsm_rays](#gbsm_rays); use with `link_gain_dB = 0` and without `kf_ratio`

### See also:
- [qrt_file_read](#qrt_file_read) (source of the path data)
- [ssf_paths](#ssf_paths) (paths at moved positions)
- [gbsm.single_link_channel](#gbsm.single_link_channel) (channel of the link)

---
<a id="gbsm.single_link_channel"></a>
## gbsm.single_link_channel
Channel coefficients of one link at one frequency over one segment

Also in: [C++](quadriga_lib_api_cpp.md#gbsm_single_link_channel) · [MATLAB](quadriga_lib_api_mex.md#gbsm_single_link_channel)

- Computes the MIMO coefficients of one link with its antennas over the `n_snap` snapshots of one segment at
  `rays["center_freq"][i_freq]`: per snapshot, the paths of [ssf_paths](#ssf_paths) at the snapshot positions with the link
  gain and K-factor ratio of the snapshot, for the kept rays (see Terms); then `ray_loss_dB` attenuates single rays
  without changing the kept rays, the taps or their delay weights
- `"phase"`: [channel.planar](#channel.planar) with the arrays at the positions of `rays` and the orientations of the snapshot;
  delays, path lengths and angles stay those of the ray-data positions. `"drift"`: [channel.spherical](#channel.spherical) with the
  arrays at the positions and orientations of the snapshot
- `"taps"`: the rays summed per tap index, taps in ascending index, one tap per distinct index of the kept rays (fixed
  per call); LOS and GR taps are present whenever `rays` holds them, also at zero power. The delay of a tap per
  element pair is the mean of the rays' delays weighted by `rays["power"]` at `i_freq` (equal weights where they sum
  to 0)
- `"taps"` is exact at the phase center for `"38.901"` and `"38.901_MF"` (the rays of a tap share one delay); for
  `"quadriga"` and the `_LB` methods only
  at the carrier: a tap sums rays of different delays and is frequency-selective within the band, so use `"rays"` for
  wide bands. `"rays"`: one path per kept ray in ray order, exact at any bandwidth; the path data are those of
  `ssf_paths` at the snapshot for these rays
- `n_snap` is the largest column count of the positions and orientations (1 if all are omitted); each has 1 or `n_snap`
  columns, `link_gain_dB` and `kf_ratio` 1 or `n_snap` entries (per snapshot at `i_freq`, while `ssf_paths` takes one
  per frequency), `ray_loss_dB` 1 or `n_snap` columns; one column or entry applies to all snapshots. A static link
  with a gain per snapshot repeats its position
- Powers are not renormalized, and `initial_position` of `chan` stays 0. Validity limits: see `ssf_paths`
- Raises `ValueError` for an invalid `tx_array` or `rx_array`, invalid
  `rays`, `"drift"` without scatterers or with a GR ray at moved ends without permittivity or below z = 0, and a column
  or entry count other than 1 or `n_snap`

### Usage:
```python
chan, par = quadriga_lib.gbsm.single_link_channel( tx_array, rx_array, rays, link_gain_dB, *, mobility, \
    output, i_freq, tx_pos, rx_pos, tx_orientation, rx_orientation, kf_ratio, ray_loss_dB, oxygen, \
    use_absolute_delays, stack, strict )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Dicts containing the arrayant data with `n_tx` and `n_rx` ports; keys in
  [arrayant](#arrayant)
- **`rays`** — Ray dict of the link, see [gbsm_rays](#gbsm_rays)
- **`link_gain_dB`** — Link gain (see Terms) at frequency `i_freq` of `rays` in dB; float, `(1,)` or `(n_snap,)`
- **`mobility`** — `"phase"`, `"drift"` or `"auto"` (see Terms; `"auto"` is `"drift"` for `"quadriga"` rays, which then
  need [ssf_scatterers](#ssf_scatterers)); default: `"auto"`
- **`output`** — `"taps"` or `"rays"`; default: `"taps"`
- **`i_freq`** — Frequency index in `rays["center_freq"]`, 0-based; ray data of the TR methods hold one frequency:
  0; default: 0
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `None`: the positions of `rays`; `(3, n_snap)` or `(3,)`;
  default: None
- **`tx_orientation`**, **`rx_orientation`** — Euler angles (bank, tilt, heading) in rad; `None`: 0; `(3, n_snap)` or
  `(3,)`; default: None
- **`kf_ratio`** — KF(snapshot) / KF(drop) at `i_freq`, >= 0; `None`: 1; `(n_snap,)` or `(1,)`; default: None
- **`ray_loss_dB`** — Extra loss per ray at `i_freq` in dB, applied after the K-factor rescale, e.g. of [screen_loss](#screen_loss);
  positive values attenuate (a loss, unlike `link_gain_dB`), a negative value is a gain, Inf gives zero power, NaN and
  -Inf raise; one row per ray of the ray dict, also for rays that are not kept (no effect); `None`: 0;
  `(n_ray, n_snap)` or `(n_ray, 1)`; default: None
- **`oxygen`** — Oxygen absorption of TR 38.901 clause 7.6.1, see `ssf_paths`; default: `False`
- **`use_absolute_delays`** — Include the LOS delay in all delays (`"phase"`: of the ray-data positions); default:
  `False`
- **`stack`** — Snapshot layout of `chan` as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`chan`** — Channel dict, keys in [channel](#channel): `center_freq` `(1,)`;
  `tx_pos`, `rx_pos` (the snapshot positions), `tx_orientation`, `rx_orientation` `(3, n_snap)`; per
  snapshot `coeff`, `delay` `(n_rx, n_tx, n_tap)` (`"taps"`) or `(n_rx, n_tx, n_path)` (`"rays"`); `"rays"` also
  `path_gain`, `path_length`, `polmat`, `path_angles` and in `"drift"` `fbs_pos`, `lbs_pos`
- **`par`** — Dict with the keys below

### Keys of par:

| Name | Size | Content |
| --- | --- | --- |
| `tap` | `(n_tap,)` or `(n_path,)` | Tap index per output tap or per path; uint32 |
| `path_type` | `(n_tap,)` or `(n_path,)` | 0 = LOS, 1 = GR, 2 = NLOS per path; per tap the type of its rays, 2 if they differ; uint32 |
| `cluster` | `(n_tap,)` or `(n_path,)` | Cluster per tap or path: tap index / 3, the slot of [ssf_rays](#ssf_rays) (0 = LOS, 1 = GR if enabled, then the NLOS clusters); uint32 |
| `n_ray_tap` | `(n_tap,)` | Number of kept rays per tap; uint32; `"taps"` only |
| `fbs_pos`, `lbs_pos` | `(3, n_kept)` | Scatterers of the kept rays at the ray-data positions; `"drift"` with `"taps"` only; float32, the precision of path data in HDF5 files |
| `gr_pos` | `(3, n_snap)` | GR point per snapshot; `"drift"` with `"taps"` and a GR ray only; float32 |
| `link_gain_dB` | `(n_snap,)` | Link gain per snapshot |
| `b_med`, `b_eff` | `(2,)` | Of [ssf_scatterers](#ssf_scatterers) at `i_freq`, Tx and Rx; without scatterers from a solved copy (`d_min` = 2 m) |
| `limit` | `(2,)` | Validity limit per end in m (see [ssf_paths](#ssf_paths)): `sqrt(λ·b_eff/8)` in `"phase"`, `0.2·b_med` in `"drift"`; Inf where `b_eff` or `b_med` is NaN |
| `ratio` | `(2,)` | Largest distance of the end from its ray-data position over the snapshots, divided by `limit` |
| `ratio_total` | scalar | `sqrt(ratio[0]² + ratio[1]²)`; valid up to 1 |

### See also:
- [gbsm_rays](#gbsm_rays) (the ray dict)
- [ssf_paths](#ssf_paths) (paths of one link at one position, validity limits)
- [ssf_scatterers](#ssf_scatterers) (scatterers for `"drift"`, `b_med` and `b_eff`)
- [gbsm.rays_from_paths](#gbsm.rays_from_paths) (ray data from path data)

---
<a id="los_probability"></a>
## los_probability
LOS probability of a set of links, TR 38.901 Table 7.4.2-1 and other named models

Also in: [C++](quadriga_lib_api_cpp.md#los_probability) · [MATLAB](quadriga_lib_api_mex.md#los_probability)

- Evaluates the probability that a link is in line-of-sight (LOS) from its 2D distance and the BS and UT heights, and,
  when `rnd_g` and `center_freq` are given, the soft LOS state of TR 38.901 eq. (7.6-18); the LOS state itself (a draw
  against `p_los`) and its spatial correlation are the caller's
- `38.901_*`: TR 38.901 v19.5.0 Table 7.4.2-1 (`InH_Mixed`, `InH_Open`: mixed and open office). Where the table leaves
  cases open: all results are limited to [0, 1]; UMa uses `C' = 1` for `hUT > 23` m; InF-SH and InF-DH give 1 for
  `hUT >= h_clutter` and the rule of InF-SL and InF-DL for `hBS <= hUT`; SMa gives 1 for `hBS <= hUT` and uses
  `max(h_x - hUT, 0)` in all three terms (the TR only in the residential term; equal for `hUT < 15` m)
- `38.811_*`: TR 38.811 Table 6.6.1-1 over the elevation `atan2(hBS, d2d_out)`, linearly interpolated; `Suburban` and
  `Rural` share one table
- `QuaDRiGa_Industrial`: `min(1, exp(-(d2d_out + 20)/80)·exp(min(hBS, 8)/5 - 1))`; `LOS`: 1; `NLOS`: 0
- The `LOS_state_lambda` of the InF conf files is `d_clutter/2` of the TR defaults; with another `d_clutter` draw the
  LOS state at a matching decorrelation distance

### Usage:
```python
p_los, los_soft = quadriga_lib.gbsm.los_probability( model, d2d_out, h_bs, h_ut, *, d_clutter, \
    r_clutter, h_clutter, rnd_g, center_freq )
```

### Inputs:
- **`model`** — Model name: `38.901_RMa`, `38.901_UMi`, `38.901_UMa`, `38.901_InH_Mixed`, `38.901_InH_Open`,
  `38.901_InF_SL`, `38.901_InF_DL`, `38.901_InF_SH`, `38.901_InF_DH`, `38.901_InF_HH`, `38.901_SMa`,
  `38.811_DenseUrban`, `38.811_Urban`, `38.811_Suburban`, `38.811_Rural`, `QuaDRiGa_Industrial`, `LOS`, `NLOS`
- **`d2d_out`** — 2D outdoor distance in m, finite and >= 0: `d2D - d2d_in` for O2I UTs, clamped at 0 by the caller; the
  2D distance in indoor scenarios; `(n_link,)`
- **`h_bs`** — BS height in m, finite; float or `(n_link,)`
- **`h_ut`** — UT height in m, finite; float or `(n_link,)`
- **`d_clutter`** — Clutter size in m of the InF and SMa models; `None`, nan or <= 0: TR default (InF-SL and InF-SH 10
  m, InF-DL and InF-DH 2 m, SMa 30 m); default: None
- **`r_clutter`** — Clutter density of the InF models (default 0.2 for SL and SH, 0.6 for DL and DH), vegetation density
  of SMa (default 0; 0.1 sparse, 0.2 dense); in [0, 1); `None` or nan = default; default: None
- **`h_clutter`** — Clutter height in m of InF-SH (default 2 m) and InF-DH (6 m), >= 0; `None` or nan = default. The
  other models ignore the clutter arguments, which are validated for every model; default: None
- **`rnd_g`** — Normal(0,1) value per link, G of eq. (7.6-18); `(n_link,)`; default: None
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`; default: None

### Outputs:
- **`p_los`** — LOS probability in [0, 1]; `(n_link,)`
- **`los_soft`** — Soft LOS state in [0, 1]; `> 0.5` exactly when `rnd_g > -F(p_los)` of eq. (7.6-18), which has the
  probability `p_los`; `(n_link, n_freq)`; `None` if `rnd_g` or `center_freq` is `None`

### See also:
- [o2i_loss](#o2i_loss) (indoor distance for `d2d_out`)
- [sos.rand](#sos.rand), [sos.randn](#sos.randn) (spatially consistent LOS-state draw and `rnd_g`)

---
<a id="lsp_generate"></a>
## lsp_generate
Large-scale parameters of a set of links from normalized random values

Also in: [C++](quadriga_lib_api_cpp.md#lsp_generate) · [MATLAB](quadriga_lib_api_mex.md#lsp_generate)

- Turns the random values of [gbsm.draw](#gbsm.draw) (`"lsf"`) into the large-scale parameters (LSPs) of each link and frequency
  (TR 38.901 clause 7.5 step 4): the delay spread DS (how long the echoes last), the K-factor KF (the power of the
  direct path over that of the rest), the shadow fading SF (slow power changes from obstacles), the spreads of the
  departure and arrival angles in azimuth and elevation ASD, ASA, ESD, ESA (how wide the echoes leave and arrive), and
  the cross-polarization ratio XPR (co- over cross-polarized power)
- Each LSP is log-normal: its logarithm has a mean $\mu$ and a standard deviation $\sigma$ that the scenario sets as
  functions of frequency, distance and BS height (Notes), and the value of a link is
  $$ \mathrm{DS} = 10^{\mu + \sigma x}, \qquad \mathrm{KF} = 10^{0.1 (\mu + \sigma x)} $$
  the first form also for the angular spreads, the second also for SF and XPR, with standard normal $x$ from the columns
  0 to 7 of `rnd`, correlated between the LSPs; `rnd = numpy.zeros((n_link, 11))` gives the median LSPs
- Also the absolute TOA offset, the ground permittivity and the EoD offset that [ssf_clusters](#ssf_clusters) takes
- For the links of a layout, [get_link_lsp](#get_link_lsp) returns these values as [generate_rays](#generate_rays) uses them: it calls this
  function with the random values and the SF standard deviation of each link

### Usage:
```python
lsp, abs_toa, gr_eps, eod_offset_deg, lsp_mu, lsp_sigma = quadriga_lib.gbsm.lsp_generate( scenpar, \
    center_freq, tx_pos, rx_pos, rnd, *, sf_sigma_dB, cholesky, clip_spreads )
```

### Inputs:
- **`scenpar`** — Scenario parameters; the LSP cross-correlation matrix must be positive definite
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx positions in m; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`rnd`** — Random values from [gbsm.draw](#gbsm.draw) (`"lsf"`), finite; column 9 in [0, 1] (the permittivity is always
  computed); column 10 is not used; `(n_link, 11)`
- **`sf_sigma_dB`** — SF standard deviation in dB (e.g. from [path_loss](#path_loss)), finite and >= 0; replaces the value from
  `scenpar`, also in `lsp_sigma`; `None` or empty = the scenario value; `(n_link, n_freq)`; default: None
- **`cholesky`** — `True`: Cholesky root in the order of TR 38.901 clause 7.5 step 4 (SF, KF, DS, ASD, ASA, ESD, ESA;
  XPR last); `False`: symmetric square root (legacy QuaDRiGa); default: True
- **`clip_spreads`** — `True`: limit ASD and ASA to 104 deg, ESD and ESA to 52 deg (TR 38.901 clause 7.5 step 4);
  `lsp_mu` and `lsp_sigma` are not affected; default: True

### Outputs:
- **`lsp`** — Large-scale parameters (LSPs) of each link and frequency, `(n_link, n_freq, 8)`, with the slices:
  - 0: delay spread DS in s
  - 1: K-factor KF, linear power ratio
  - 2: shadow fading SF, linear power ratio
  - 3: azimuth spread of departure ASD in deg
  - 4: azimuth spread of arrival ASA in deg
  - 5: elevation spread of departure ESD in deg
  - 6: elevation spread of arrival ESA in deg
  - 7: cross-polarization ratio XPR, linear power ratio
- **`abs_toa`** — Absolute TOA offset in s, 0 if not active; `(n_link,)`
- **`gr_eps`** — Relative permittivity of the ground, imaginary part >= 0; the complex value of TR 38.901 eq.
  (7.6-40) is `gr_eps.conj()`; complex128; `(n_link, n_freq)`
- **`eod_offset_deg`** — EoD offset in deg, positive = up; `(n_link, n_freq)`
- **`lsp_mu`** — Mean `mu` in the log domain, slices as `lsp`: lg of s for DS, lg of deg for the angular spreads, dB
  for KF, SF and XPR; required by [ssf_rays](#ssf_rays); `(n_link, n_freq, 8)`
- **`lsp_sigma`** — Standard deviation `sigma` in the log domain of `lsp_mu`, >= 0; required by [ssf_rays](#ssf_rays);
  `(n_link, n_freq, 8)`

### Notes:
- **Mean and standard deviation**: per LSP with the key prefix $P$ (`DS`, `KF`, `SF`, `AS_D`, `AS_A`, `ES_D`, `ES_A`,
  `XPR`; `AS_D` is ASD, and so on), in lg for DS and the angular spreads and in dB for KF, SF and XPR:
  $$ \mu = P_\mu + P_\gamma \lg(P_\omega + f) + P_\epsilon \lg d + P_\zeta \lg h + P_\alpha \lg \theta $$
  $$ \sigma = \max\left(0, \max\left(0, P_\sigma + P_\delta \lg(P_\omega + f)\right) + P_\kappa \lg d + P_\tau \lg h + P_\beta \lg \theta\right) $$
  - $P_\gamma$ is the key `<P>_gamma`, e.g. `DS_gamma`, and so on; SF has the mean 0
  - $f$ = `center_freq` in GHz, at least `LSP_fc_min`; $d$ = 2D distance and $h$ = BS height in m, both at least
    1e-4; $\theta = \mathrm{atan}(h/d)$ in rad
  - The coefficients must be finite; a frequency term ($P_\gamma$ or $P_\delta$ not 0) requires $P_\omega + f > 0$
- **Extra terms of single LSPs**:
  - DS adds `lg(DS_VS_a·DS_VS + DS_VS_b)` if `DS_VS` > 0 (V/S of the InF hall, TR 38.901 Table 7.5-6 Part-3)
  - ESD adds `ES_D_mu_A·d/1000 + ES_D_mu_B·hUT + ES_D_mu_C·abs(hUT - h) + ES_D_mu_D·max(hUT - h, 0)` and its $\mu$ is at
    least `ES_D_mu_min` (TR 38.901 Tables 7.5-7 to 7.5-12)
- **Correlation**: $x$ are the columns 0 to 7 of `rnd` multiplied by a root of the LSP cross-correlation matrix of
  `scenpar` (see `cholesky`), the same for all frequencies (TR 38.901 clause 7.6.5)
- **Absolute TOA offset** (TR 38.901 clause 7.6.9): active if `absTOA_mu` > -30, $10^{\mu + \sigma x}$ with `absTOA_mu`,
  `absTOA_sigma` and column 8 of `rnd`, at most the time of `2·absTOA_Lmax` at the speed of light if `absTOA_Lmax` > 0
- **Hall and office size**: the InF and InH NLOS files set `absTOA_Lmax`, and the InF files `DS_VS`, for the hall or
  office of their calibration scenario; for another hall or office set these keys in `scenpar`
- **Ground permittivity**: QuaDRiGa's fits for dry, medium and wet ground, interpolated linearly over column 9 of
  `rnd` (0 dry, 0.5 medium, 1 wet), with `center_freq` not limited by `LSP_fc_min`; they are not the materials of
  TR 38.901 Table 7.6.8-1
- **EoD offset**: the negative of the ZOD offset of TR 38.901 Tables 7.5-7 to 7.5-12, in deg, with the keys
  `EoD_offset_<k>` as $k$ (e.g. `EoD_offset_a_gamma` as $a_\gamma$) and $h_\mathrm{UT}$ the UT height:
  $$ e + e_\gamma \lg f + \Delta_b + \Delta_\mathrm{cl} $$
  - $\Delta_b = 10^{(a + a_\gamma \lg f) \lg \max(b, d) + c + c_\gamma \lg f + c_\mathrm{hUT} h_\mathrm{UT}}$ if $b > 0$, else 0
  - $\Delta_\mathrm{cl} = \frac{180}{\pi} \left( \mathrm{atan}\left(\frac{h_\mathrm{cl} - h}{d}\right) - \mathrm{atan}\left(\frac{h_\mathrm{UT} - h}{d}\right) \right)$
    if $h_\mathrm{cl} > 0$ and $h_\mathrm{UT} < h_\mathrm{cl}$, else 0

### See also:
- [gbsm.draw](#gbsm.draw) (the random values `rnd`)
- [path_loss](#path_loss) (the SF standard deviation `sf_sigma_dB`)
- [ssf_clusters](#ssf_clusters) (the clusters from the LSPs)
- [ssf_rays](#ssf_rays) (takes `lsp`, `lsp_mu` and `lsp_sigma`)
- [get_link_lsp](#get_link_lsp) (the LSPs of the links of a layout)

---
<a id="o2i_loss"></a>
## o2i_loss
O2I building or car penetration loss of a set of UTs, TR 38.901 clause 7.4.3

Also in: [C++](quadriga_lib_api_cpp.md#o2i_loss) · [MATLAB](quadriga_lib_api_mex.md#o2i_loss)

- Draws for each UT one of the given penetration-loss models and evaluates its loss at each carrier frequency; the
  caller adds `loss_dB` to the path loss of the UT
- Models of TR 38.901 v19.5.0: `low`, `high`, `low_A` (Table 7.4.3-2 with the materials of Table 7.4.3-1), `legacy_6GHz`
  (Table 7.4.3-3, single-frequency UMa and UMi below 6 GHz), `car` and `car_metal` (clause 7.4.3.2, metallized windows)
- Model of UT `u`: the first model `j` with `rnd(u, 0)` below the sum of the weights up to `j`, else the last model with
  a weight > 0; a model with weight 0 is never chosen
- Indoor distance: the minimum of columns 1 and 2 of `rnd` times `d2d_in_max` (`low`, `high`, `low_A`, clause 7.4.3.1),
  column 1 times `d2d_in_max` (`legacy_6GHz`), 0 for the car models
- Draw `rnd` with [sos.rand](#sos.rand) and [sos.randn](#sos.randn) at the correlation distances of TR 38.901 clause 7.6.3.3: 50 m for
  column 0, 25 m for columns 1 and 2, 10 m for column 3
- TR applicability (Table 7.4.3-2): RMa `low` only, InF `high` only, UMa and UMi `low` and `high`, SMa `low`, `high` and
  `low_A`. SMa has 90 % residential and 10 % commercial buildings (Table 7.2-5) with different maximum indoor distances:
  call `o2i_loss` once per building type

### Usage:
```python
loss_dB, d2d_in, model_ind = quadriga_lib.gbsm.o2i_loss( center_freq, rnd, models, weights, *, \
    d2d_in_max )
```

### Inputs:
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`rnd`** — Random values per UT: columns 0 to 2 Uniform in [0, 1] (model choice, two indoor distances), column 3
  Normal(0,1), finite (deviation `sigma_P`, car loss); `(n_ut, 4)`, `n_ut = 0` allowed
- **`models`** — Models to mix, names as listed above; list of str or one str; `n_model` entries
- **`weights`** — Probability of each model, finite and >= 0, sum 1 within 1e-6; `(n_model,)`
- **`d2d_in_max`** — Maximum indoor 2D distance in m, finite and >= 0 (`scenpar["O2I_d2D_in_max"]` of the O2I conf
  files; TR: 25 m for UMa, UMi and SMa commercial buildings, 10 m for RMa and SMa residential buildings); default: 25.0

### Outputs:
- **`loss_dB`** — Penetration loss in dB; `(n_ut, n_freq)`
- **`d2d_in`** — Indoor 2D distance in m, 0 for the car models; `(n_ut,)`
- **`model_ind`** — Chosen model per UT, 0-based index into `models`; uint64; `(n_ut,)`

### See also:
- [los_probability](#los_probability) (uses the outdoor distance `d2D - d2d_in`)
- [path_loss](#path_loss) (basic path loss, legacy outdoor distance from `d2d_in`)

---
<a id="path_loss"></a>
## path_loss
Path loss and shadow-fading standard deviation of a set of links

Also in: [C++](quadriga_lib_api_cpp.md#path_loss) · [MATLAB](quadriga_lib_api_mex.md#path_loss)

- Evaluates the [path-loss model](formats/conf.md#conf-path-loss) of a conf file for every link and carrier frequency. The
  O2I penetration loss is not included (see [o2i_loss](#o2i_loss)). The models are evaluated as written for any positive
  frequency, also outside their validity range
- Where the model gives no SF std (an `SF` or `sig` key not set, or a model without one): the SF std of
  [lsp_generate](#lsp_generate) at the geometric distance, so that passing `sf_sigma_dB` to [lsp_generate](#lsp_generate) is neutral
- `rnd_he` gives the random environment height of a model with `hE_rand != 0`, which makes it spatially consistent at
  the decorrelation distance `SF_lambda` (the TR draws it independently per link). Along a track the loss beyond the
  breakpoint steps where hE changes; evaluate `rnd_he` once per track segment to avoid this
- Distances: the geometric distances of TR 38.901 eq. (7.4-1). With `d2d_in` (legacy QuaDRiGa), links with `d2d_in > 0`
  use the outdoor part of the distances instead, at least 10 m
- A required key that is missing is an error, naming `A1` for "A1 or A" and `E1` for "E1 or E"; every key that the model
  reads must have one finite value; the breakpoint factors `E`, `E1`, `E2` and `G2n` must be > 0

### Usage:
```python
pl_dB, sf_sigma_dB = quadriga_lib.gbsm.path_loss( plpar, scenpar, center_freq, tx_pos, rx_pos, *, \
    d2d_in, rnd_he )
```

### Inputs:
- **`plpar`** — Path-loss parameters; dict as returned by [conf_file_read](#conf_file_read): the entry `model` (str) and one real
  scalar or 1D array per further parameter, named without "PL_"; keys not read are ignored; `None` or `{}`: no model
  (loss 0)
- **`scenpar`** — Scenario parameters; the SF std terms and `LSP_fc_min` are used
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx positions in m; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`d2d_in`** — Indoor 2D distance in m of the UT of each link, legacy QuaDRiGa only (leave it `None` for TR 38.901,
  which uses the geometric distance); finite and >= 0; 0 = outdoor link; `(n_link,)`; default: None
- **`rnd_he`** — Uniform(0,1) value per link for the random environment height, column 10 of [gbsm.draw](#gbsm.draw) (`"lsf"`);
  `None` or empty = fixed `hE`; `(n_link,)`; default: None

### Outputs:
- **`pl_dB`** — Path loss in dB; `(n_link, n_freq)`
- **`sf_sigma_dB`** — Shadow-fading standard deviation in dB; `(n_link, n_freq)`

### Example:
```python
import quadriga_lib as qd

# Path loss of the UMa NLOS scenario at 3.5 GHz for a UT 200 m from the BS
scenpar, plpar, *_ = qd.gbsm.conf_file_read("UMa_NLOS")
pl_dB, sf_sigma_dB = qd.gbsm.path_loss(plpar, scenpar, [3.5e9], [0, 0, 25], [[200], [0], [1.5]])
```

### See also:
- [lsp_generate](#lsp_generate) (takes `sf_sigma_dB`)
- [o2i_loss](#o2i_loss) (penetration loss, added by the caller)

---
<a id="scenpar_validate"></a>
## scenpar_validate
Validate scenario parameters and complete them with default values

Also in: [C++](quadriga_lib_api_cpp.md#scenpar_validate) · [MATLAB](quadriga_lib_api_mex.md#scenpar_validate)

- Checks scenario parameters, e.g. ones built in code, and adds every missing key with its default value, so that
  `scenpar_out` has all 171 [scenario keys](formats/conf.md#conf-keys). `None` or an empty dict gives the complete default
  set
- A name that is not one of the keys is an error, also with `validate = False`
- Value checks with `validate = True`; `NaN` is an error for every key:
  - Integer from 1 to 1000: `NumClusters`, `NumSubPaths`
  - Finite and > 0: `r_DS`
  - Finite and >= 0: the 8 decorrelation distances (`DS_lambda` ... `XPR_lambda`), `SC_lambda`, `absTOA_lambda`,
    `PerClusterDS`, `PerClusterDS_min`, `PerClusterAS_D`, `PerClusterAS_A`, `PerClusterES_D`, `PerClusterES_A`,
    `LNS_ksi`, `LOS_scatter_radius`, `GR_enabled`, `LSP_fc_min`, `EoD_offset_b`, `EoD_offset_hcl`,
    `PerClusterDS_fc_min`, `PerClusterES_D_scale`, `absTOA_Lmax`, `NF_alpha`, `NF_beta`, `SNS_sigma`, `SNS_A`, `SNS_B`,
    `SNS_R`, `SNS_delta_var`, `PolVar_sigma`, `LOS_state_lambda`, `IO_state_lambda`, `O2I_d2D_in_max`, `DS_VS`,
    `DS_VS_a`, `DS_VS_b`
  - Integer from 0 to 1000: `NumClusters_min`, `NF_k1`
  - In the range from 0 to 1: `SNS_mu`
  - In the range from -1 to 1: the 28 correlations (`asD_ds` to `xpr_esa`)
  - All other numeric keys accept any value including `Inf` and `-Inf`
  - `NumClusters_min` must not exceed `NumClusters`
  - `NF_alpha` and `NF_beta` must be both 0 or both > 0
  - `DS_VS_a` and `DS_VS_b` must not both be 0 if `DS_VS` is > 0

### Usage:
```python
scenpar_out, lsp_xcorr, lsp_xcorr_chk = quadriga_lib.gbsm.scenpar_validate( scenpar_in, *, validate )
```

### Inputs:
- **`scenpar_in`** — Scenario parameters; dict with any subset of the keys returned by
  [conf_file_read](#conf_file_read); real scalars (int, float, bool or a numpy value with one element); `None` or
  `{}` returns the default set; default: None
- **`validate`** — `False`: only complete with defaults, no value checks (`NaN` is accepted); default: True

### Outputs:
- **`scenpar_out`** — Complete scenario parameters; given values are kept, missing keys have their
  default; dict with all keys as floats in the canonical order, QuaDRiGa's keys first
- **`lsp_xcorr`** — LSP cross-correlation matrix; order of rows and columns: DS, KF, SF, ASD, ASA,
  ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` also if it contains `NaN`; `False` is no
  error here, but [lsp_generate](#lsp_generate) raises `ValueError` for such parameters; bool

### See also:
- [conf_file_read](#conf_file_read) (read the parameters from a conf file)
- [conf_file_write](#conf_file_write) (applies the same checks before writing)

---
<a id="screen_loss"></a>
## screen_loss
Loss of rays by rectangular screens near the receiver (TR 38.901 clause 7.6.4.2, blockage model B)

Also in: [C++](quadriga_lib_api_cpp.md#screen_loss) · [MATLAB](quadriga_lib_api_mex.md#screen_loss)

- Computes the knife-edge loss of TR 38.901 eqs. (7.6-29) and (7.6-30) for each ray, screen and frequency, and sums
  the losses of all screens in dB. Screens model humans, vehicles and other blockers (Table 7.6.4.2-5); their
  positions, sizes and motion are inputs of the caller
- Each screen is turned about its centre to face the ray, with horizontal top and bottom edges. The edge distances
  are those of the screen centre in ray coordinates: along the direction from the Rx towards the source of the ray
  (`aoa`, `eoa`), horizontal across it (along `(-sin(aoa), cos(aoa), 0)`, also for a vertical ray), and
  perpendicular to both
- LOS rays (`path_type` 0) use the path difference over both ends, with the Tx as the source on the ray. NLOS and GR
  rays use, as in the TR, the distance to the receiver only (a plane wave: screens beyond the last scatterer also
  attenuate), or with `lbs_pos` the path difference over both ends with their last-bounce scatterer as the source
  (GR: the specular point). GR rays are not covered by the TR. A screen behind the receiver, and in the two-end
  forms one beyond the source, gives no loss
- Use with [gbsm.single_link_channel](#gbsm.single_link_channel): per snapshot, `center_freq` = `rays["center_freq"][i_freq]`, the snapshot
  positions as `tx_pos`, `rx_pos`, and as angles `rays["aoa"]`, `rays["eoa"]` (`"phase"`) or the angles of
  [ssf_paths](#ssf_paths) at the snapshot (`"drift"`; its rows are the kept rays, placed with `ray_ind`); `lbs_pos` from
  `rays["lbs_pos"]` after [ssf_scatterers](#ssf_scatterers) or from `ssf_paths` (`"drift"` only; empty: plane wave), in the order of
  the angles; the column is one snapshot of `ray_loss_dB`. Screens near the transmitter: exchange the ends (departure
  angles, positions, `fbs_pos` for `lbs_pos`)
- Raises `ValueError` for invalid input

### Usage:
```python
loss_dB = quadriga_lib.gbsm.screen_loss( center_freq, tx_pos, rx_pos, aoa, eoa, screen_pos, \
    screen_size, *, path_type, lbs_pos )
```

### Inputs:
- **`center_freq`** — Carrier frequencies in Hz, finite and > 0; `(n_freq,)`
- **`tx_pos`** — Tx position in m, used by LOS rays; `(3,)`
- **`rx_pos`** — Rx position in m; `(3,)`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS; `(n_ray,)`
- **`screen_pos`** — Screen centres in m; `(3, n_screen)`, `n_screen = 0` allowed; one screen also `(3,)` or `(1, 3)`
- **`screen_size`** — Width and height of each screen in m, finite and > 0; `(2, n_screen)`; one screen also `(2,)` or
  `(1, 2)`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; `None`: all NLOS; `(n_ray,)`; default: None
- **`lbs_pos`** — Last-bounce scatterer positions in m, one column per ray as the path data of [ssf_paths](#ssf_paths) and
  [channel](#channel); columns of LOS rays are not used; `None`: the plane-wave form of the TR; `(3, n_ray)`; default: None

### Outputs:
- **`loss_dB`** — Loss in dB, >= 0; `(n_ray, n_freq)`

### See also:
- [gbsm.single_link_channel](#gbsm.single_link_channel) (applies the loss per ray and snapshot)
- [ssf_paths](#ssf_paths) (arrival angles at moved positions)

---
<a id="ssf_clusters"></a>
## ssf_clusters
Cluster delays, powers and angles of a set of links (TR 38.901 clause 7.5 steps 5 to 7)

Also in: [C++](quadriga_lib_api_cpp.md#ssf_clusters) · [MATLAB](quadriga_lib_api_mex.md#ssf_clusters)

- Turns the LSPs of [lsp_generate](#lsp_generate) and the cluster random values of [gbsm.draw](#gbsm.draw) into the clusters of each link, by
  one of three methods:
  - `"38.901"` (default): TR 38.901 clause 7.5 steps 5 to 7 at one frequency, for drop-based calibration. Clusters
    25 dB below the strongest get power 0 (no renormalization); the K-factor in the scaling factors is
    limited to >= -5 dB. Under spatial consistency (clause 7.6.3.1) evaluate the blocks 1 to 8 of `rnd` at the drop
    or segment start and keep them along the track
  - `"38.901_MF"`: TR 38.901 clause 7.6.5.1 as written, with the anchor LSPs `lsp_anchor`; where the multi-frequency
    method of the TR is required
  - `"quadriga"`: S. Jaeckel et al., "A Spatially Consistent Geometric D2D Small-Scale Fading Model for Multiple
    Frequencies", 2019, with the LOS direction added to the cluster offsets; for tracks, several frequencies and
    device-to-device links; delays and angles depend on the frequency list, so keep it fixed to reproduce a seed

| Property | `"38.901"` | `"38.901_MF"` | `"quadriga"` |
| --- | --- | --- | --- |
| Continuous along tracks | no | NLOS only | yes |
| Same delays and angles at all frequencies | n/a | NLOS, or K the same at all frequencies | yes |
| Output spreads equal the input spreads | no | no | DS, and AS below the caps, at one frequency without ground reflection |
| Per-cluster shadowing | yes | yes, per frequency | no |

- `n_slot = NumClusters + G` slots per link (see Terms), `G = 1` if `GR_enabled > 0`. Slot `1 + G + n` belongs to
  column `n` of each block of `rnd` (no sorting). Clusters `n >= n_cluster[l]` (TR clause 7.6.15) get delay 0, power 0
  and the LOS angles. Identify the LOS path by its slot: NLOS clusters of the TR methods can have delay 0
- A scenario is LOS if `KF_mu > -30` dB. In an NLOS scenario the LOS and ground-reflection powers are 0 whatever `lsp`
  holds (`NumClusters > 1`); legacy QuaDRiGa "NLOS" files with `KF_mu > -30` run as LOS
- Delays in s relative to the LOS delay `d3D/c`; slot 0 holds the geometric LOS direction. Powers are the coefficient
  powers of TR eq. (7.5-30), LOS `K/(K+1)`, NLOS clusters `P_n/(K+1)`, without path loss and shadow fading
- Absolute TOA (TR clause 7.6.9), NLOS scenarios only: `"38.901"`, `"38.901_MF"` add `abs_toa[l]` to the NLOS delays;
  `"quadriga"` places the first NLOS cluster at `abs_toa[l]` (where `absTOA_mu <= -30`: only where `abs_toa[l] > 0`)
- Ground reflection (TR clause 7.6.8) on the plane z = 0: slot power `K/(K+1)·(d3D/d_GR)²·R²` (TR methods, on top of
  the other slots) or `K/(K+1)·R²` (`"quadriga"`), with `R²` the mean of `abs(R_par)²` and `abs(R_perp)²` of TR eqs.
  (7.6-38), (7.6-39); the coefficient is `sqrt(power)·diag(R_par, -R_perp)/R`, without polarization
  `sqrt(power)·exp(j·arg(R_par))`
- `NumClusters = 1`: the LOS path only, power 1 in all scenarios, plus the ground reflection if enabled; `rnd` must be
  empty, `rnd_freq` and `lsp_anchor` are not used
- `scenpar`, `lsp`, `rnd` and `rnd_freq` must come from the same scenario; only their sizes are checked

### Usage:
```python
delay, power, aod, eod, aoa, eoa, n_active = quadriga_lib.gbsm.ssf_clusters( scenpar, tx_pos, rx_pos, \
    lsp, rnd, *, method, rnd_freq, lsp_anchor, eod_offset_deg, abs_toa, gr_eps, o2i, n_cluster )
```

### Inputs:
- **`scenpar`** — Scenario parameters; used: `NumClusters`, `NumClusters_min`, `KF_mu`, `absTOA_mu`, `r_DS`, `LNS_ksi`,
  `GR_enabled`
- **`tx_pos`** — Tx positions in m; z >= 0 with ground reflection; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; z >= 0 with ground reflection; `(3, n_link)`
- **`lsp`** — LSPs from [lsp_generate](#lsp_generate), slices and units as there; DS, ASD, ASA, ESD, ESA (slices 0, 3 to 6) > 0,
  KF (slice 1) >= 0; `"38.901"`: one frequency, call once per frequency; `(n_link, n_freq, 8)`
- **`rnd`** — Shared cluster set of [gbsm.draw](#gbsm.draw) (`"cluster"`, `set_id = -1`), columns 0 to N-1 in [0, 1];
  `(n_link, 9·N)`
- **`method`** — `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` (clusters as `"38.901"`, `"38.901_MF"`) or
  `"quadriga"`; default: `"38.901"`
- **`rnd_freq`** — Per-frequency cluster sets of [gbsm.draw](#gbsm.draw), slice `k` from `set_id = k` (`"38.901"`: one slice,
  the set of the frequency in `lsp`, also as `(n_link, N)`); required by the TR methods; `(n_link, N, n_freq)`;
  default: None
- **`lsp_anchor`** — LSPs at the anchor frequency (e.g. 2 GHz) from [lsp_generate](#lsp_generate); required by `"38.901_MF"`;
  `(n_link, 1, 8)`; default: None
- **`eod_offset_deg`** — EoD offset in deg from [lsp_generate](#lsp_generate); used by `"38.901"` and `"quadriga"` in NLOS
  scenarios; `None` = 0; `(n_link, n_freq)`; default: None
- **`abs_toa`** — Absolute TOA offset in s from [lsp_generate](#lsp_generate), >= 0; required by `"quadriga"` in NLOS scenarios
  with `absTOA_mu > -30`; `None` = no offset; `(n_link,)`; default: None
- **`gr_eps`** — Ground permittivity as [lsp_generate](#lsp_generate) returns it (complex, real part >= 1, imaginary part >= 0,
  used as `conj(gr_eps)`; a real array = imaginary part 0); required if `GR_enabled > 0`; `(n_link, n_freq)`;
  default: None
- **`o2i`** — O2I flag per link (mean arrival elevation 0), bool or numeric array (nonzero = O2I); used by `"38.901"`
  in NLOS scenarios; `None` = none; `(n_link,)`; default: None
- **`n_cluster`** — Active NLOS clusters per link in `[min(max(1, NumClusters_min - 1), N), N]`, int or float
  array of non-negative integers; `None` = N; `(n_link,)`; default: None

### Outputs:
- **`delay`** — Delays in s; `(n_link, n_slot, n_freq)` for `"38.901_MF"`, else `(n_link, n_slot, 1)`
- **`power`** — Coefficient powers (linear); `(n_link, n_slot, n_freq)`
- **`aod`**, **`eod`** — Azimuth in [-pi, pi) and elevation in [-pi/2, pi/2] of departure in rad; shapes as `delay`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, ranges as departure; shapes as `delay`
- **`n_active`** — Number of NLOS clusters with power > 0; uint32; `(n_link,)`

### See also:
- [gbsm.draw](#gbsm.draw) (the random values `rnd` and `rnd_freq`)
- [lsp_generate](#lsp_generate) (the LSPs, EoD offset, absolute TOA and ground permittivity)
- [ssf_rays](#ssf_rays) (the rays of the clusters)
- [calc_delay_spread](#calc_delay_spread), [calc_angular_spread](#calc_angular_spread) (spreads of the output)

---
<a id="ssf_paths"></a>
## ssf_paths
Antenna-free paths of one link at one position

Also in: [C++](quadriga_lib_api_cpp.md#ssf_paths) · [MATLAB](quadriga_lib_api_mex.md#ssf_paths)

- Computes the antenna-free paths (gains, lengths, polarization matrices, angles and scatterers) of the kept rays of
  `rays` (see Terms) at new Tx and Rx positions (default: the ray-data positions), LOS and GR also at zero power; paths
  in ray order, `ray_ind` maps them to the rays (e.g. `rays["tap"][ray_ind]`)
- `"phase"`: use the outputs with [channel.planar](#channel.planar) and the arrays at the positions of `rays`; the displacement
  phase of TR 38.901 eq. (7.5-22) is in `polmat`. With the arrays at the new positions the LOS path is no longer identified
  and the displacement phase counts twice, without an error
- `"drift"`: use the outputs at the new positions with [channel.spherical](#channel.spherical) or [channel.multifreq](#channel.multifreq); needs
  the scatterers of [ssf_scatterers](#ssf_scatterers)

| Quantity | `"phase"` | `"drift"` |
| --- | --- | --- |
| Path length | Tx-Rx distance of `rays` + c·delay | Polyline Tx, FBS, LBS, Rx; LOS direct line; GR via the specular point |
| Angles | Ray data | Geometry: towards FBS and LBS, LOS direct line, GR towards the image points |
| `polmat` | Ray `polmat` times the displacement phase | Ray `polmat`; GR recomputed when an end moved |
| `fbs_pos`, `lbs_pos` | `(3, 0)` | Scatterers of the rays; LOS midpoint of the direct line; GR specular point |

- `"drift"` with an end moved (any coordinate differs from `rays`): GR power by the power law of the method of `rays`
  (`(d3D / d_GR)²` for the TR methods, 1 for `"quadriga"`), GR `polmat` the scalar multiple of `diag(R_par, -R_perp)` (TR
  38.901 eqs. (7.6-38), (7.6-39)) that best fits the stored matrix, which replaces a matrix of another form (e.g. a
  conjugated one). Fallback rays have their longer polyline, also at the positions of `rays`
- Path gain per frequency: the coefficient power; with `kf_ratio` LOS and GR are rescaled against NLOS so that the
  K-factor of the coefficient powers changes by `kf_ratio`, LOS + NLOS keep their sum; times `10^(link_gain_dB / 10)`;
  with `oxygen` times the absorption of TR 38.901 clause 7.6.1 (Table 7.6.1-1 at each frequency) over each path's own
  length, at the carrier only (no in-band variation of eq. (7.6-2))
- The offset τ_Δ of eq. (7.6-1) is not added: NLOS delays with the absolute time of arrival (`abs_toa` of
  [ssf_clusters](#ssf_clusters); [generate_rays](#generate_rays) always passes it, and all shipped v19 NLOS and O2I files define it) already
  contain it as Δτ. TR 38.901 clause 7.6.3.2 sets τ_Δ = Δτ with clause 7.6.9; its use in clause 7.6.1 is an
  interpretation. In NLOS, the loss is too low only for `"38.901"` without this delay (no `abs_toa`, or a
  scenario file without `absTOA_mu`)
- Validity per moving end, with `b_eff` and `b_med` of [ssf_scatterers](#ssf_scatterers): `"phase"` up to about `sqrt(λ · b_eff / 8)`,
  typically 0.1 to 1 m at the carrier, about 0.15 to 0.35 m at the edges of a 400 MHz band; `"drift"` up to about
  `0.2 · b_med`, typically 1.5 to 12 m, new segment from `0.5 · b_med`; in `"drift"` each path length changes by at most
  the displacement. [gbsm.single_link_channel](#gbsm.single_link_channel) reports the displacement relative to the limit
- Raises `ValueError` for invalid input; in `"drift"` also without scatterers, and for a GR ray at moved ends without
  permittivity in `rays` or with an end below z = 0

### Usage:
```python
path_gain, path_length, polmat, aod, eod, aoa, eoa, fbs_pos, lbs_pos, path_type, ray_ind = \
    quadriga_lib.gbsm.ssf_paths( rays, link_gain_dB, *, mobility, tx_pos, rx_pos, kf_ratio, oxygen, strict )
```

### Inputs:
- **`rays`** — Ray dict of the link, see [gbsm_rays](#gbsm_rays)
- **`link_gain_dB`** — Link gain (see Terms) at the position in dB, per frequency; 0 for data from paths; `(n_freq,)`
- **`mobility`** — `"phase"`, `"drift"` or `"auto"` (see Terms; `"auto"` is `"drift"` for `"quadriga"` rays, which then
  need [ssf_scatterers](#ssf_scatterers)); default: `"auto"`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `None`: the positions of `rays`; `(3,)`; default: None
- **`kf_ratio`** — KF(position) / KF(drop), >= 0, per frequency; `None`: 1; `(n_freq,)`; default: None
- **`oxygen`** — Oxygen absorption of TR 38.901 clause 7.6.1; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`path_gain`** — Path gains (linear); `(n_path, n_freq)`
- **`path_length`** — Path lengths in m; `(n_path,)`
- **`polmat`** — Polarization transfer matrices, real, rows as in [channel.planar](#channel.planar); `(8, n_path, n_freq)`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Departure and arrival angles in rad, GCS; `(n_path,)`
- **`fbs_pos`**, **`lbs_pos`** — Scatterer positions in m; `(3, n_path)`, `(3, 0)` in `"phase"`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS; int64; `(n_path,)`
- **`ray_ind`** — Index of the ray in `rays`, 0-based; int64; `(n_path,)`

### See also:
- [ssf_scatterers](#ssf_scatterers) (scatterers for `"drift"`, validity scales `b_eff` and `b_med`)
- [gbsm.single_link_channel](#gbsm.single_link_channel) (channel coefficients of one link over a segment)
- [gbsm.rays_from_paths](#gbsm.rays_from_paths) (ray data from path data, e.g. of a QRT file)

---
<a id="ssf_rays"></a>
## ssf_rays
Ray parameters of a set of links at the drop (TR 38.901 clause 7.5 steps 7 to 10, clauses 7.6.2.2 and 7.6.16)

Also in: [C++](quadriga_lib_api_cpp.md#ssf_rays) · [MATLAB](quadriga_lib_api_mex.md#ssf_rays)

- Splits the clusters of [ssf_clusters](#ssf_clusters) into rays and returns one ray dict per link (keys in [gbsm_rays](#gbsm_rays)): delays,
  coefficient powers, angles, polarization transfer matrices with initial phases, path types and tap indices; `fbs_pos`,
  `lbs_pos` and `fallback` stay empty (see [ssf_scatterers](#ssf_scatterers))
- A pure function of the clusters, the LSPs and the random values, without a seed: a link does not depend on the other
  links of the call
- Ray layout per link, fixed per scenario: index 0 LOS, 1 GR (if `GR_enabled`), then ray `m` of NLOS cluster `n` at
  `1 + G + n·M + m` (`G` = 1 with GR, `M` = `NumSubPaths`); clusters at power 0 keep their rays at power 0
- LOS and GR rays: delay, angles and power of their slot; Jones matrix diag(1, -1) (LOS), GR as in [ssf_clusters](#ssf_clusters)
- NLOS rays by the method, table below: offsets scaled by the cluster spreads `PerClusterAS_D`, `PerClusterAS_A`,
  `PerClusterES_A` and the cluster ESD of eq. (7.5-20), `PerClusterES_D_scale`·10^(`lsp_mu` of ESD), or
  `PerClusterES_D` if the scale is 0; coupling (step 8, not for the `_LB` methods): within a cluster or sub-cluster,
  the ray with the k-th smallest value of a quantity's rank block gets the k-th smallest offset, separately for AOD,
  AOA, EOD and EOA
- c_DS, the cluster DS of Table 7.5-6: `max(PerClusterDS_min, PerClusterDS + PerClusterDS_gamma·lg f')` ns with
  `f' = max(center_freq/1e9, PerClusterDS_fc_min)`; 3.91 ns where `PerClusterDS` = 0

| Method | `"38.901"`, `"38.901_MF"` | `"38.901_LB"`, `"38.901_MF_LB"` (clause 7.6.2.2) | `"quadriga"` |
| --- | --- | --- | --- |
| Frequencies per call | `i_freq` only; slice `i_freq` of `rnd_ray`; `"38.901"` takes one frequency | as `"38.901"`, `"38.901_MF"` | all; one geometry, per frequency powers, XPR and Jones matrices; the shared `"ray"` set |
| Offsets | Table 7.5-3, coupled (step 8) | c·α, α = 4·Φ(x) - 2 of blocks 0 to 3 (item 1) | Table 7.5-3, coupled |
| Angles | offsets added to azimuth and elevation, elevation folded at the poles (step 7) | as `"38.901"` | offset pattern rotated to the cluster direction; equal at elevation 0 |
| Ray delays | cluster delay; sub-clusters + 0, 1.28, 2.56 c_DS (Table 7.5-5) | cluster delay + 2·c_DS·(u - min of u in the cluster), u of block 14 (item 2) | cluster delay + 2·c_DS·(u - mean of u in the cluster), u of block 14; negative delays set to 0 |
| Ray powers | P_n / `NumSubPaths` | P_n·w_m / Σ w, w_m = exp(-2·u_m - √2·Σ\|α\|) over the four angles (item 3, eq. (7.6-6) in the form of clause 8.4) | P_n / `NumSubPaths` |
| Taps | sub-cluster of the two strongest clusters (`NumSubPaths` = 20), else cluster | cluster | cluster |
| Polarization | XPR and four initial phases per ray (steps 9, 10) | as `"38.901"` | rotation model of QuaDRiGa: one phase, XPR per ray and per cluster |
| c_DS, cluster ESD | at frequency `i_freq` | at frequency `i_freq` | mean over the frequencies |

- `NumSubPaths` other than 20 (TR offsets): the offsets of QuaDRiGa-NG (the MATLAB QuaDRiGa fork that uses this
  library) below 20 (mean 0, rms 1), Laplacian quantiles at the rms of Table 7.5-3 above 20; no sub-clusters
- Sub-clusters (step 11): the two clusters of largest power at frequency `i_freq` (equal powers: lower index first),
  rays at the positions 0-9, 10-15 and 16-19 (TR rays 1-8, 19, 20; 9-12, 17, 18; 13-16); every tap is a contiguous
  block of rays
- `_LB` methods: `NumSubPaths` is the number of rays M of eq. (7.6-8); [init_link_states](#init_link_states) sets it from the
  bandwidth and the BS array; a tap holds rays of different delays, so wide bands need the rays, not the taps
- `"quadriga"`: the polarization matrix refers to the end with the larger z, then x, then y (coordinates within 1 mm
  count as equal; the Tx if all tie), so UTs dropped separately at equal heights may get transposed matrices

### Usage:
```python
rays = quadriga_lib.gbsm.ssf_rays( scenpar, tx_pos, rx_pos, center_freq, lsp, lsp_mu, lsp_sigma, \
    delay, power, aod, eod, aoa, eoa, rnd_ray, *, method, i_freq, gr_eps, pol_variability, random_phase )
```

### Inputs:
- **`scenpar`** — Scenario parameters; used: `NumClusters`, `NumSubPaths`, the `PerCluster*` keys, `GR_enabled`,
  `PolVar_sigma`
- **`tx_pos`** — Tx positions in m; `(3,)` or `(3, n_link)`
- **`rx_pos`** — Rx positions in m; `(3, n_link)`
- **`center_freq`** — Carrier frequencies in Hz; `(n_freq,)`
- **`lsp`**, **`lsp_mu`**, **`lsp_sigma`** — LSPs, log-domain means and std from [lsp_generate](#lsp_generate), slices and units as
  there; used: the ESD mean and the XPR mean and std, the XPR LSP for `"quadriga"`; `(n_link, n_freq, 8)`
- **`delay`**, **`power`**, **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Cluster delays, powers and angles, outputs 0 to
  5 of [ssf_clusters](#ssf_clusters) in this order (`n_slot` slots); `power` `(n_link, n_slot, n_freq)`, the others
  `(n_link, n_slot, n_freq)` for `"38.901_MF"` and `"38.901_MF_LB"`, else `(n_link, n_slot, 1)`
- **`rnd_ray`** — `"ray"` sets from [gbsm.draw](#gbsm.draw) (`n_gen` columns); TR methods: slice `k` = set `k`,
  `(n_link, n_gen, n_freq)`, or only the set of `i_freq`, `(n_link, n_gen)` or `(n_link, n_gen, 1)`; `"quadriga"`: the
  shared set (`set_id = -1`), `(n_link, n_gen)` or `(n_link, n_gen, 1)`
- **`method`** — Method of [ssf_clusters](#ssf_clusters): `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`;
  see the table; default: `"38.901"`
- **`i_freq`** — TR methods: index into `center_freq`, 0-based; `"quadriga"`: must be 0; default: 0
- **`gr_eps`** — Ground permittivity as [lsp_generate](#lsp_generate) returns it (complex); required if `GR_enabled`, else
  ignored; `(n_link, n_freq)`; default: None
- **`pol_variability`** — TR methods: polarization power variability of clause 7.6.16 on the NLOS rays, with std
  `PolVar_sigma` (key default 0: no effect); default: `False`
- **`random_phase`** — `False`: all initial phases 0; default: `True`

### Output:
- **`rays`** — Ray dicts, one per link, TR methods at frequency `i_freq` only; `list` of `n_link` dicts

### See also:
- [ssf_clusters](#ssf_clusters) (the clusters)
- [ssf_scatterers](#ssf_scatterers) (scatterer positions and validity scales of one link)
- [ssf_paths](#ssf_paths) (paths of one link)
- [gbsm.single_link_channel](#gbsm.single_link_channel) (channel coefficients from a ray dict)
- [gbsm.rays_from_paths](#gbsm.rays_from_paths) (ray dict from path data)

---
<a id="ssf_scatterers"></a>
## ssf_scatterers
First- and last-bounce scatterers of the rays of one link (two-bounce solver)

Also in: [C++](quadriga_lib_api_cpp.md#ssf_scatterers) · [MATLAB](quadriga_lib_api_mex.md#ssf_scatterers)

- Places the scatterers that the mobility `drift` needs and returns the validity scales of [ssf_paths](#ssf_paths)
- NLOS rays with power > 0 at some frequency: FBS on the departure ray and LBS on the arrival ray at equal distances
  from their end, so that the polyline Tx, FBS, LBS, Rx has the length d3D + c·delay (d3D the Tx-Rx distance) and the
  angles are exact
- Where no such pair exists with both distances at least `d_min`, both scatterers are placed at `d_min` along the ray's
  own directions and `fallback` is 1: the polyline is longer than the ray, `delay` keeps its value. With `d_min` = 2 m
  this applies to up to about 23 % of the rays (most in the TR methods without absolute TOA) and lengthens them by up to
  25 ns (median below 5 ns), the DS of a link by up to 3 ns; `b_med` can then equal `d_min`
- LOS ray and NLOS rays with zero power at all frequencies: the midpoint of the direct line; GR ray: the specular point
  on z = 0, which requires both ends at z >= 0
- `rays_out` is a new dict with all keys; it shares the unchanged entries with `rays` as they are (no copy and no
  conversion: a list stays a list, and an in-place edit of `rays_out["delay"]` changes `rays["delay"]`) and has new
  arrays `fbs_pos`, `lbs_pos` and `fallback`; `rays` and its arrays are not changed, also when it already holds
  scatterers
- `b_med`, the scale of `drift`: the lower power-weighted median of the distances Tx to FBS and Rx to LBS over the NLOS
  rays with power > 0, fallback rays included; NaN without NLOS power. `b_eff`, the scale of `phase`:
  `sqrt(sum P / sum(P / b²))` over the rays with power `P > 0`, with `b` the end-to-scatterer distance (NLOS), d3D
  (LOS) or the GR path length (GR)
- One link per call: `rays[l], b_med, b_eff = quadriga_lib.gbsm.ssf_scatterers(rays[l])`

### Usage:
```python
rays_out, b_med, b_eff = quadriga_lib.gbsm.ssf_scatterers( rays, *, d_min, strict )
```

### Inputs:
- **`rays`** — Ray dict of one link, see [gbsm_rays](#gbsm_rays)
- **`d_min`** — Minimum distance of the scatterers to both ends in m, finite and > 0; default: 2.0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`rays_out`** — Ray dict with `fbs_pos`, `lbs_pos` `(3, n_ray)` and `fallback` `(n_ray,)` (uint32)
- **`b_med`**, **`b_eff`** — Validity scales in m, rows Tx and Rx, column `k` for frequency `k`; `(2, n_freq)`

### See also:
- [ssf_rays](#ssf_rays) (ray data of a set of links)
- [ssf_paths](#ssf_paths) (mobility `drift` needs the scatterers)
- [gbsm.single_link_channel](#gbsm.single_link_channel) (reports `b_med`, `b_eff` and the displacement ratios)

---

<a id="sec-math-functions"></a>
# Math functions

---
<a id="acdf"></a>
## acdf
Empirical cumulative distribution functions (CDF) of several data sets, their average and quantile statistics

Also in: [C++](quadriga_lib_api_cpp.md#acdf) · [MATLAB](quadriga_lib_api_mex.md#acdf)

- The CDF of each data set (column of `data`) at the bin centers: each finite value counts for the nearest bin (values
  outside the bins for the first or last one), and the CDF is the cumulative count divided by the number of finite
  values of the set
- Average `cdf_avg` in quantile space: for the probabilities $P = 0, 0.001, \dots, 1$, the bins at which the CDFs
  of the sets reach $P$ are averaged over the sets; `cdf_avg` at a bin is the largest $P$ whose averaged quantile
  lies below the midpoint to the next bin (last bin: 1). This averages the position of the distributions instead
  of their CDF values; for identical sets it equals their CDF to within 0.001
- `mu` and `sig`: mean and standard deviation (normalized by $N - 1$) of the quantiles at
  $P = 0.1, 0.2, \dots, 0.9$ over the sets, each taken over the 11 probabilities within $\pm 0.005$; for one set its
  quantiles and 0
- Non-finite values are left out; a set without finite values gets a NaN CDF and is left out of `cdf_avg`, `mu` and
  `sig`, which are NaN if no set has finite values (possible only with given bins)
- Generated bins: `n_bins` equally spaced bins from the smallest to the largest finite value of `data` (±10 % of the
  value, or ±1 for 0, if all are equal); `data` without finite values then throws

### Usage:
```python
cdf_per_set, bins_out, cdf_avg, mu, sig = quadriga_lib.tools.acdf( data, bins, *, n_bins )
```

### Inputs:
- **`data`** — Data sets, one per column, magnitudes below about 1e18; `(n_samples, n_sets)`
- **`bins`** — Bin centers, finite and strictly ascending; `(n_bins_in,)`; default: `None` (generated bins)
- **`n_bins`** — Number of generated bins, >= 2; not used with `bins`; default: 201

### Outputs:
- **`cdf_per_set`** — CDF of each set; `(n_bins_out, n_sets)`
- **`bins_out`** — Bin centers, `bins` or the generated ones; `(n_bins_out,)`
- **`cdf_avg`** — Average CDF; `(n_bins_out,)`
- **`mu`** — Mean of the quantiles at 0.1, ..., 0.9; `(9,)`
- **`sig`** — Standard deviation of these quantiles; `(9,)`

### See also:
- [calc_delay_spread](#calc_delay_spread) (delay spreads of many CIRs, a typical input)

---
<a id="calc_rotation_matrix"></a>
## calc_rotation_matrix
Calculate rotation matrices from Euler angles

Also in: [C++](quadriga_lib_api_cpp.md#calc_rotation_matrix) · [MATLAB](quadriga_lib_api_mex.md#calc_rotation_matrix)

- Computes 3×3 rotation matrices from Euler angles (bank, tilt, head) in column-major order (9 elements per orientation)
- R = Rz(heading)·Ry(tilt)·Rx(bank), right-handed as in 3GPP TR 38.901; a positive tilt turns the x-axis down

### Usage:
```python
rotation = quadriga_lib.tools.calc_rotation_matrix( orientation, *, transposed )
```

### Inputs:
- **`orientation`** — Euler angles (bank, tilt, head) in rad; `(3,)`, `(3, n)` or `(3, n_row, n_col)`
- **`transposed`** — Returns the transpose of the rotation matrix; default: `False`

### Output:
- **`rotation`** — Rotation matrices in column-major order; same rank as `orientation`: `(9,)`, `(9, n)` or
  `(9, n_row, n_col)`

---
<a id="fast_cart2geo"></a>
## fast_cart2geo
Convert elementwise Cartesian coordinates to azimuth/elevation angles and vector length

Also in: [C++](quadriga_lib_api_cpp.md#fast_cart2geo) · [MATLAB](quadriga_lib_api_mex.md#fast_cart2geo)

- Computes: length = sqrt(x² + y² + z²), az = atan2(y, x), el = asin(clamp(z / length, -1, 1))
- Inputs are arbitrary 3D vectors (not required to be unit length); length returns the Euclidean norm
- z / length is clamped to [-1, 1] before asin to guard against length == 0 and rounding artifacts
- Azimuth is in [-pi, pi], elevation in [-pi/2, pi/2]; elevation pi/2 points to the zenith, 0 to the horizon
- Special values of atan2 as in numpy (e.g. atan2(0, -0) = pi); NaN input gives NaN in az, el and length
- `x`, `y` and `z` have the same shape (up to 3 dimensions); the outputs have that shape; empty input gives empty outputs
- The AVX2 kernel computes the angles in single precision (length and z / length in double precision); use
  `use_kernel = 1` for full double precision

### Usage:
```python
az, el, length = quadriga_lib.tools.fast_cart2geo( x, y, z, *, use_kernel )
```

### Inputs:
- **`x`** — X-coordinates; up to 3 dimensions
- **`y`** — Y-coordinates; shape of `x`
- **`z`** — Z-coordinates; shape of `x`
- **`use_kernel`** — Kernel: 0 = auto (AVX2 if available, else GENERIC), 1 = GENERIC, 2 = AVX2 (throws if unavailable); other values raise; default: 0

### Outputs:
- **`az`** — Azimuth angles; shape of `x`
- **`el`** — Elevation angles; shape of `x`
- **`length`** — Vector length; shape of `x`

---
<a id="fast_geo2cart"></a>
## fast_geo2cart
Convert elementwise azimuth/elevation angles to Cartesian coordinates

Also in: [C++](quadriga_lib_api_cpp.md#fast_geo2cart) · [MATLAB](quadriga_lib_api_mex.md#fast_geo2cart)

- Conversion: x = cos(el)·cos(az)·len, y = cos(el)·sin(az)·len, z = sin(el)·len
- `el` and `len` have the same shape as `az` (up to 3 dimensions); the outputs have that shape; omit `len` for unit
  length; empty input gives empty outputs
- Inverse of `fast_cart2geo`
- The AVX2 kernel computes sine and cosine in single precision (angles reduced in double precision first; max. error
  about 1.3e-7 for angles up to 1e10); `len` is also rounded to single precision (relative error below 1e-6
  for about 1e-38 to 3e38); use `use_kernel = 1` for full double precision

### Usage:
```python
x, y, z = quadriga_lib.tools.fast_geo2cart( az, el, len, *, use_kernel )
```

### Inputs:
- **`az`** — Azimuth angles; up to 3 dimensions
- **`el`** — Elevation angles; shape of `az`
- **`len`** — Vector length; shape of `az`; default: None (unit length)
- **`use_kernel`** — Kernel: 0 = auto (AVX2 if available, else GENERIC), 1 = GENERIC, 2 = AVX2 (throws
  if unavailable); other values raise; default: 0

### Outputs:
- **`x`** — X-coordinates; shape of `az`
- **`y`** — Y-coordinates; shape of `az`
- **`z`** — Z-coordinates; shape of `az`

---
<a id="fast_sincos"></a>
## fast_sincos
Compute elementwise approximate sine and cosine of a vector

Also in: [C++](quadriga_lib_api_cpp.md#fast_sincos) · [MATLAB](quadriga_lib_api_mex.md#fast_sincos)

- Max absolute error about 1.3e-7 (2^-22.9) against the exact sine / cosine of the input value for |x| <= 1e10
  (the argument is reduced in double precision where single precision is not enough)
- Results stay in [-1, 1] for finite x; the GENERIC kernel can give NaN above about 1e54; inf and NaN give NaN
- Outputs are single precision: the fast_* functions are meant for very large arrays; double-precision callers use
  `numpy.sin` / `numpy.cos`

### Usage:
```python
sin_x, cos_x = quadriga_lib.tools.fast_sincos( x, *, use_kernel )
```

### Inputs:
- **`x`** — Input angles in rad; up to 3 dimensions
- **`use_kernel`** — Kernel: `0` = auto (AVX2 if available, else GENERIC), `1` = GENERIC, `2` = AVX2; throws if
  unavailable; default: `0`

### Outputs:
- **`sin_x`** — sin(x); float32; shape of `x`
- **`cos_x`** — cos(x); float32; shape of `x`

---
<a id="interp"></a>
## interp
Perform linear interpolation (1D or 2D) on multiple data sets

Also in: [C++](quadriga_lib_api_cpp.md#interp_2D) · [MATLAB](quadriga_lib_api_mex.md#interp)

- Interpolates given input data at specified output points.
- Outside the range of the input sample points, the nearest end value is returned (constant extrapolation);
  output sample points that are NaN give NaN.
- The input sample points need not be sorted; repeated values are allowed; they must be finite.
- `y = None` (or empty) selects the 1D case.

### Usage:
```python
# 2D case
output = quadriga_lib.tools.interp( x, y, input, x_new, y_new )

# 1D case
output = quadriga_lib.tools.interp( x, None, input, x_new )
```

### Inputs:
- **`x`** — Input x-axis sample points; `(nx,)`
- **`y`** — Input y-axis sample points; `(ny,)`; `None` for 1D
- **`input`** — Input data; 2D: `(ny, nx)` or `(ny, nx, ne)`; 1D: `(nx,)` or `(nx, ne)`; `ne` = number of data sets
- **`x_new`** — Output x-axis sample points; `(nx_new,)`
- **`y_new`** — Output y-axis sample points, required in 2D, `None` or empty in 1D; `(ny_new,)`; default: `None`

### Output:
- **`output`** — Interpolated data, same rank as `input`; 2D: `(ny_new, nx_new)` or `(ny_new, nx_new, ne)`;
  1D: `(nx_new,)` or `(nx_new, ne)`

---

<a id="sec-miscellaneous-tools"></a>
# Miscellaneous / Tools

---
<a id="components"></a>
## components
Version numbers of all quadriga-lib sub-components

Not in: C++, MATLAB

### Usage:
```python
components = quadriga_lib.components()
```

---
<a id="version"></a>
## version
Version number of quadriga-lib

Also in: [C++](quadriga_lib_api_cpp.md#quadriga_lib_version) · [MATLAB](quadriga_lib_api_mex.md#version)

- If Quadriga-Lib was compiled with AVX2 support and the CPU supports intrinsic AVX2 instructions,
  a suffix `_AVX2` is added after the version number

### Usage:
```python
version = quadriga_lib.version()
```

---

<a id="sec-network-layouts-and-mobility"></a>
# Network layouts and mobility

A **layout** describes a radio network for channel simulation: the transmitters (Tx) and receivers (Rx), where they are
and how they move, which antenna each one has and which scenario applies. The functions of this section create layouts,
store them in files, move the nodes along tracks and compute the channels of all Tx-Rx pairs.

**What a layout holds** (keys in [layout](#layout)):

- The **Tx nodes** in `layout["tx"]` (base stations, access points) and the **Rx nodes** in `layout["rx"]` (user
  terminals, stations), each a dict of flat arrays. A node has a name, a sector number, an antenna and one or more rows:
  positions with orientation, scenario and indoor state
- The **antennas** of the nodes and the simulation frequencies `layout["center_freq"]`
- The **link states** `layout["links"]` of one realisation: LOS and indoor state, scenario and seeds of each Tx-Rx pair
  ([init_link_states](#init_link_states))

**In Python:**

- The functions are in the submodule `quadriga_lib.layout`, e.g. `quadriga_lib.layout.generate_layout`;
  `layout_csv_read` and `layout_csv_write` are `layout.csv_read` and `layout.csv_write`. [crossfade_segments](#crossfade_segments) is in
  `quadriga_lib.channel`

**Typical workflow** (for the channels of a TR 38.901 scenario in one call, see [channel.tr38901](#channel.tr38901)):

1. Create a layout: [generate_layout](#generate_layout) from a preset of 3GPP TR 38.901, ITU-R M.2412 or 3GPP TR 37.885, or
   [layout.csv_read](#layout.csv_read) from two CSV files; [drop_terminals](#drop_terminals) drops new UTs into the cells of the Tx nodes
2. Set the frequencies `layout["center_freq"]` (or give them to [generate_layout](#generate_layout)) and the antennas ([set_antenna](#set_antenna),
   [set_antenna_array](#set_antenna_array)); [eval_antennas](#eval_antennas) generates the antennas that are not evaluated yet, or all of them for new
   frequencies
3. Optionally, move the nodes: [generate_track](#generate_track) creates tracks, [set_orientation](#set_orientation) turns the antennas along the
   motion, [sample_track](#sample_track) gives the positions at given times; [set_grip](#set_grip) gives handheld UTs the grips of TR 38.901
   (antenna and orientation) and comes after the first two, which reset tilt and bank
4. Compute the channels with [get_channels_layout](#get_channels_layout)
5. Store the layout with [layout.csv_write](#layout.csv_write)

For more control, step 4 runs in three stages: [init_link_states](#init_link_states) draws the link states, [generate_rays](#generate_rays) the rays of
the geometry-based stochastic model (GBSM), and [get_channels_from_rays](#get_channels_from_rays) applies the antennas, the motion and the link
gain. Between the stages, link states and rays can be inspected or edited, [attach_terminals](#attach_terminals) selects the serving cell
of each terminal, [export_rays_qrt](#export_rays_qrt) stores the rays in a QRT file, and [get_link_lsp](#get_link_lsp) gives the large-scale parameters
of the links.

**Antennas.** Each node has one antenna. [set_antenna](#set_antenna) sets it from the arguments of [generate_antenna](#generate_antenna), from an
entry of a QDANT file or by the index of an antenna that the layout already has, [set_antenna_array](#set_antenna_array) from an array; in
the CSV files, antenna columns describe it. [eval_antennas](#eval_antennas) generates the arrays from the descriptions. A node has one
antenna for all bands or one per band. A node without an antenna uses the generic antenna: two co-located isotropic
elements with vertical and horizontal polarization.

**Terms** (full list in the [Glossary](quadriga_lib_api_cpp.md#glossary)):

- **Tx nodes**, **Rx nodes**: the two node tables of a layout, `layout["tx"]` and `layout["rx"]`. A function that works
  on one of them takes the node dict itself or `rx` (`False`: Tx nodes, `True`: Rx nodes)
- **Node**: one transmitter or receiver, identified by its `name` and `sector`, with one antenna and one track
- **Site**: all Tx nodes of one name, e.g. the three sectors of a base station; they share position and scenario
- **Terminal**: all Rx nodes of one name, e.g. the antenna panels of one device; they share their positions
- **Row**: one position and orientation of a node, with the values that apply from there on (speed, scenario, indoor
  state)
- **Point drop**: a node with one row; it stays where it is or, with a speed, moves along its direction
- **Track**: a node with several rows; it moves along its positions
- **Snapshot**: one sample of the channel in time; without snapshot times, each row is one snapshot
- **Segment**: a part of a track with one scenario and indoor state; a new segment starts where one of them changes
- **Propagation link**: one site, one terminal and one segment, with its own LOS and indoor state, large-scale
  parameters and rays
- **Channel link**: one Tx node and one Rx node; it applies their antennas to the rays of its propagation link, which
  the sectors of a site share
- **Band**: one of the simulation frequencies `layout["center_freq"]`
- **Scenario**: a family (e.g. `UMa`), which draws the LOS and indoor state of each link, or a conf name (e.g.
  `UMa_NLOS`), which fixes them
- **Wrap-around**: copies of the sites, displaced by the lattice vectors `layout["wrap"]`, so that a cluster of cells
  tiles the plane; each link uses the copy (*image*) nearest to the first position of the terminal, kept for the whole
  track
- **Orientation**: bank, tilt and heading of the antenna; a positive tilt points down. **Direction**: azimuth and
  elevation of the motion of a point drop

**Conventions.** Angles are in radians in the dicts and in degrees in the CSV files. Indices are 0-based, as in C++,
except `i_antenna`, the antenna of a node, where 0 is the generic antenna and 1 the first antenna of the layout. Random
values follow from the seeds and the positions, not from the order of evaluation, the batches or the number of threads.
The file format is described in [Layout CSV files](formats/layout_csv.md).

---
<a id="layout"></a>
## Layout dict

Also in: [C++](quadriga_lib_api_cpp.md#layout) · [MATLAB](quadriga_lib_api_mex.md#layout)

- A network layout: the Tx nodes `layout["tx"]` and the Rx nodes `layout["rx"]`, the antennas they use, the simulation
  frequencies and the link states `layout["links"]` of one realisation (see **What a layout holds** above)
- Created by [generate_layout](#generate_layout) or [layout.csv_read](#layout.csv_read), stored by [layout.csv_write](#layout.csv_write); the other functions of this
  section take it or its node dicts `tx`, `rx`, and those that change it return it
- A dict with the member names of the C++ class `layout`. `tx` and `rx` are dicts of flat arrays, one table of nodes
  each: per-node keys have one entry per node, per-row keys one per row; the keys are the columns of the
  [Layout CSV files](formats/layout_csv.md#layout-csv-columns)
- `links` is written by [init_link_states](#init_link_states) and read by the later stages, one entry per propagation link (one site,
  one terminal, one segment); it is not stored in the CSV files; [get_link_lsp](#get_link_lsp) gives the large-scale parameters of the
  links
- `antenna` is a list with one entry per antenna, each a list of arrayant dicts, one per band (the 4D multi-frequency
  dict of [arrayant](#arrayant) cannot hold per-band geometry)

**Keys of `layout`:**

| Key | Shape | Description |
| --- | --- | --- |
| `name` | str | Name of the layout; not stored in the CSV files |
| `tx`, `rx` | dict | Tx nodes (BS, AP) and Rx nodes (UT, STA), keys below |
| `links` | dict | Link states of the current realisation, keys below; `{}` = none |
| `seed` | int | Seed of the layout, -1 = not set |
| `center_freq` | `(n_freq,)` | Simulation frequencies (bands) in [Hz], strictly ascending |
| `antenna` | list `[n_antenna]` of lists | Evaluated arrays ([arrayant](#arrayant)), one for all bands or one per band; empty = not evaluated |
| `antenna_cols` | list of str | Names of the antenna columns of the lines in `antenna_args` |
| `antenna_args` | list `[n_antenna]` of lists of str | Antenna descriptions, one line for all bands or one per band (see [eval_antennas](#eval_antennas)) |
| `wrap` | `(2, 1)` or `(2, 2)` | Lattice vectors of the wrap-around in [m], one per column (see Notes); empty = none |
| `pairing` | int64, `(2, n_pair)` | Site index and terminal index of the linked pairs, 0-based; empty = all pairs |

**Keys of the node dicts `layout["tx"]` and `layout["rx"]`:**

| Key | Shape | Description |
| --- | --- | --- |
| `name` | list of str `[n_node]` | Site or terminal name, 1 to 255 bytes, without comma, semicolon, quote and line break, and without leading or trailing blank |
| `sector` | uint32, `(n_node,)` | Sector number; (`name`, `sector`) is unique |
| `i_antenna` | uint32, `(n_node,)` | Antenna: 1-based index into the antenna lists of the layout, 0 = generic antenna |
| `offset` | int64, `(n_node,)` | First row of each node, 0-based |
| `pos` | `(3, n_row)` | Positions in [m] |
| `orientation` | `(3, n_row)` | Bank, tilt, heading in [rad] |
| `direction` | `(2, n_row)` | Azimuth, elevation of travel in [rad]; NaN azimuth = along the orientation; NaN on all rows of a track; empty = all NaN |
| `speed` | `(n_row,)` | Speed in [m/s] from this row on; empty = 0 |
| `time` | `(n_row,)` | Time in [s]; NaN on all rows of a node = not given; empty = none |
| `scenario` | list of str `[n_row]` | Scenario family or conf name, `""` = none; empty = none |
| `indoor` | int32, `(n_row,)` | -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building; empty = all -1 |
| `floor` | int32, `(n_row,)` | Floor number from 1, -1 = from z in m: round((z - 1.5) / 3) + 1 (3 m floor height), at least 1; a floor above 1000 is an error in a building; empty = all -1 |
| `d2d_in` | `(n_row,)` | Indoor 2D distance in [m], NaN = draw; empty = all NaN |
| `clutter` | `(3, n_node)` | `d_clutter`, `r_clutter` and `h_clutter`, NaN = model default; empty = all NaN |
| `scenpar_override` | dict of `(n_node,)` | Overrides of scenario parameters by key, NaN = none |
| `seed` | int64, `(n_node,)` | Seed of the site, -1 = derived from the seed of the layout; empty = all -1 |
| `relative` | uint32, `(n_node,)` | 1 = orientation relative to the direction of motion; empty = all 0 |
| `cell` | uint32, `(n_node,)` | Tx nodes only: 0 = the site has no drop cells of its own ([drop_terminals](#drop_terminals)); empty = all 1 |
| `extra_names` | list of str `[n_extra]` | Names of unknown CSV columns |
| `extra` | list `[n_extra]` of lists `[n_row]` of str | Their cells as text |

**Keys of `layout["links"]`:**

| Key | Shape | Description |
| --- | --- | --- |
| `i_tx`, `i_rx`, `i_segment` | uint32, `(n_link,)` | Site, terminal and segment of each link, 0-based |
| `image` | uint32, `(n_link,)` | Wrap image of the site, the nearest image of the lattice: 0 = the real site, 1-6 and the rings as in [init_link_states](#init_link_states) |
| `i_conf` | uint32, `(n_link,)` | Index into `conf_names`, 0-based, from scenario, LOS and indoor state |
| `conf_names` | list of str | Resolved conf names |
| `los` | uint32, `(n_link,)` | 1 = line of sight; a terminal in a building uses the `*_LOS_O2I` conf, which has no LOS ray |
| `indoor` | int32, `(n_link,)` | Indoor state at the start of the segment, as in the node dicts |
| `floor_id` | uint32, `(n_link,)` | Floor number - 1, 0 outdoors, of the drawn state |
| `d2d_in` | `(n_link,)` | Indoor 2D distance in [m] of the drawn state |
| `o2i_rnd` | `(n_terminal, 4)` | Random inputs of [o2i_loss](#o2i_loss) |
| `o2i_model` | uint32, `(n_terminal,)` | Building O2I model, 0-based index into the list of the family; for every terminal of a family with O2I, also outdoors |
| `gbsm_seed` | int64, `(n_link,)` | Seed of the random phases; equal for one site, image and conf |
| `seed` | int | Master seed, the base of the random values of all stages; -1 = not set |
| `method`, `sos_preset` | str | Method and SOS preset as used; an empty `method` means not filled |
| `anchor_freq` | float | Anchor frequency of the multi-frequency model in [Hz], default 2e9 |
| `pol_variability` | bool | Polarization power variability, default `False` |
| `bandwidth` | float | Bandwidth in Hz for the rays per cluster of the `_LB` methods, default 0 (only the array size counts) |
| `n_ray_max` | int | Upper limit of the rays per cluster of the `_LB` methods, default 100 |
| `conf_files` | list of str | Resolved paths of the conf files; empty = not resolved |
| `layout_hash` | int | Hash of the layout members that determine the links (see [init_link_states](#init_link_states)) |

- **Rows of a node**: the rows of node `i` are `offset[i]` to `offset[i + 1] - 1` (the last node to the end), so each
  node has at least one row
- **Inputs**: a key that is missing or None takes the value of an empty member. Unknown keys raise `ValueError` unless
  `strict` is `False` (argument of the call or key of the dict; see [General usage
  notes](python_api.html#sec-general-usage-notes)); each nested dict has its own `strict`
- **Wrap vectors**: two vectors form a reduced basis,
  $0 \le a_1 \cdot a_2 \le \min(\lvert a_1 \rvert^2, \lvert a_2 \rvert^2) / 2$, so that $\pm a_1$, $\pm a_2$ and
  $\pm(a_1 - a_2)$ are the shortest lattice vectors
- **Wrap-around**: a cluster of a few rings of sites is finite, so the cells at its edge lack the interferers that
  surround them in a large network. With `wrap`, the cluster is repeated periodically by the lattice vectors, and each
  link uses the copy (image) of its site nearest to the first position of the terminal, kept for the whole track, which
  the channel generation treats as a site of its own (TR 38.901 Table 7.8-1: geographical distance based wrapping;
  clause 7.5, step 1). Every terminal then has neighbours on all sides, as in the middle of a network. One vector
  repeats the cluster along one direction, e.g. along a road
- **Validity**: the functions that need a valid layout check both node dicts (sizes, `offset`, finite positions and
  orientations, names, ranges and the rules of the [columns](formats/layout_csv.md#layout-csv-columns)) and `links`, the values
  that the nodes of one site or terminal share ([Nodes and rows](formats/layout_csv.md#layout-csv-rows)), the antenna lists (a
  node with a band that is not set is reported), the frequencies, `wrap` and `pairing`

---
<a id="attach_terminals"></a>
## attach_terminals
Serving Tx node of each terminal of a layout by the large-scale gain or by RSRP

Also in: [C++](quadriga_lib_api_cpp.md#attach_terminals) · [MATLAB](quadriga_lib_api_mex.md#attach_terminals)

- Evaluates every Tx node for each terminal and returns the one with the highest coupling gain (`"large_scale"`) or the
  highest RSRP (`"rsrp"`), with its site and the gains of all nodes
- Pass the result as `i_tx_node` to [get_channels_layout](#get_channels_layout) or [get_channels_from_rays](#get_channels_from_rays) to compute only the channels of
  the serving Tx nodes, or link each terminal to its serving site in `layout["pairing"]` (see Example) for all its
  sectors
- One call attaches at one frequency, `layout["center_freq"][i_freq]`, the first band by default; this suits offloading
  scenarios, where the higher bands serve as data pipes. The result is one serving Tx node per terminal

### Usage:
```python
i_tx_node, i_site, gain_dB = quadriga_lib.layout.attach_terminals( layout, *, rule, rays, i_freq, \
    i_tx_port, oxygen, strict )
```

### Inputs:
- **`layout`** — Layout dict with links from [init_link_states](#init_link_states), Tx nodes required if there are terminals; keys in
  [layout](#layout)
- **`rule`** — `"large_scale"` or `"rsrp"`; default: `"large_scale"`
- **`rays`** — `"rsrp"`: rays of all links from [generate_rays](#generate_rays), possibly edited; `None` or `[]` = generated (Notes);
  list of `n_link` lists of `N` ray dicts (a ray dict alone for a link with one), `N = 1` or `n_freq`; default: None
- **`i_freq`** — Frequency index into `layout["center_freq"]`, 0-based; default: 0
- **`i_tx_port`** — Port of the Tx antennas, 0-based; default: 0
- **`oxygen`** — Oxygen absorption of TR 38.901 clause 7.6.1 in the gains and the choice of the node (Notes); default:
  `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`i_tx_node`** — Serving Tx node per terminal, 0-based; int64; `(n_rx_terminal,)`
- **`i_site`** — Serving site per terminal, 0-based; int64; `(n_rx_terminal,)`
- **`gain_dB`** — Coupling gain or RSRP in [dB]; `(n_rx_terminal, n_tx_node)`

### Example:
```python
import numpy as np
import quadriga_lib as qd
layout = qd.layout.generate_layout( "38.901_UMa", 1, [3.5e9] )
layout = qd.layout.init_link_states( layout )
i_tx_node, i_site, gain_dB = qd.layout.attach_terminals( layout )
chan, chan_ind = qd.layout.get_channels_layout( layout, i_tx_node=i_tx_node )   # serving sectors
layout["pairing"] = np.vstack( (i_site, np.arange( len( i_site ) )) )
chan_site, chan_ind_site = qd.layout.get_channels_layout( layout )   # all sectors of the serving sites
```

### Notes:
- **Evaluation**: at the first rows of both nodes and `layout["center_freq"][i_freq]`, with the link states of the first
  segment, the wrap image and the antennas as in [get_channels_from_rays](#get_channels_from_rays); `layout["pairing"]` is ignored
- **`"large_scale"`** (TR 38.901 Table 7.8-1): the link gain of [get_channels_from_rays](#get_channels_from_rays) plus the gain of one
  unit-gain LOS path through both antennas (port weights, element positions, orientations), as [channel.planar](#channel.planar) gives
  it; no rays
- **`"rsrp"`** (TR 36.873 eq. (8.1-1)): per Rx port the sum of $\lvert h \rvert^2$ over the rays of
  [gbsm.single_link_channel](#gbsm.single_link_channel) (`output = "rays"`, mobility `"phase"`), link gain included, transmit power 1
- **Rays**: without `rays`, `"rsrp"` generates the rays of the first segment of each link, at all frequencies of the
  layout and at the cost of one [generate_rays](#generate_rays) call, from the current `layout["links"]` (also when edited), in
  batches of up to 4096 links that it discards after use. Edited rays must be passed. Passing the rays avoids generating
  them twice when the channels need them anyway
- **Oxygen** (`oxygen`): the loss α in dB/km of TR 38.901 Table 7.6.1-1, 0 up to 52 GHz and from 68 GHz. `"rsrp"`
  attenuates each ray over its path length, as the channel functions do; rays that are already attenuated get the loss
  twice. `"large_scale"` subtracts α d3D / 1000 dB, with the LOS distance d3D in m to the wrap image of the site; the
  TR does not define the loss for this rule, so this extends it, and in NLOS d3D is a lower bound of the path length.
  Set `oxygen` the same in the channel functions
- **Ports**: both rules take $\lvert h \rvert^2$ of Tx port `i_tx_port` only (default: the first polarization, sub-array
  and beam) and average it over the Rx ports, so a dual-polarized UT (such as the generic antenna) reads 3 dB below
  one co-polarized element; a calibration sets the UT antenna of the TR. A Tx port with zero weights (a disabled beam)
  has the gain -Inf; if `i_tx_port` is such a port at all Tx nodes, the call raises an error
- **Choice**: a terminal takes the highest value of its nodes; ties go to the lowest index. A Tx node without a
  propagation link (co-located) has -Inf; a terminal without any link gets node 0
- **SIR and SINR** of a terminal with one Rx node (metric 2 of TR 38.901 Tables 7.8-1 and 7.8-2; with several Rx
  nodes, `gain_dB` holds the best one for each Tx node): with $g_n = 10^{0.1 G_n}$ for the values $G_n$ of the terminal
  in `gain_dB` (-Inf gives $g_n = 0$), its serving node $s$ and all nodes transmitting with power $P$ on
  `i_tx_port`, $\mathrm{SIR} = g_s / \sum_{n \neq s} g_n$ and $\mathrm{SINR} = g_s / (\sum_{n \neq s} g_n + N/P)$. The noise
  power $N$ in dBm is -174 + 10 log10(bandwidth in Hz) + noise figure in dB; $P$ and $N$ are linear in the same unit.
  Without links, the SIR is NaN. For unequal powers, use $P_n g_n$ for $g_n$, also to choose $s$, and $N$ for $N/P$
- **Pairing**: `layout["pairing"]` holds pairs of site and terminal, so the Example links all sectors of the serving
  site, while `i_tx_node` of the channel functions selects the serving sector; given together, the pairs of a terminal
  must include the site of its Tx node. For multi-connectivity, `layout["pairing"]` may list several sites per terminal,
  e.g. all sites within a margin of the best value in `gain_dB`, and without `i_tx_node` the channel functions compute the
  links to all of them

### See also:
- [init_link_states](#init_link_states), [generate_rays](#generate_rays) (link states and rays)
- [get_channels_from_rays](#get_channels_from_rays) (channels of the linked pairs)

---
<a id="drop_terminals"></a>
## drop_terminals
Drop UTs into the cells of the Tx nodes of a layout

Also in: [C++](quadriga_lib_api_cpp.md#drop_terminals) · [MATLAB](quadriga_lib_api_mex.md#drop_terminals)

- Replaces the Rx nodes by new UTs `UT1`, `UT2`, ..., dropped uniformly into the cells of the sites with the rules of
  the scenario of each site (minimum distance, height, speed, indoor state), as [generate_layout](#generate_layout) drops them
- Use it to drop UTs for any set of Tx nodes, e.g. sites read from a CSV file or edited after [generate_layout](#generate_layout)
- `ut_pos` places UTs at given positions with the same rules, before the dropped ones
- The Tx nodes, the antenna lists and `layout["seed"]` stay; `pairing` and `links` are emptied. The new UTs get the
  antenna that all old Rx nodes shared (`i_antenna`, with its bands), else the generic antenna

### Usage:
```python
layout_out = quadriga_lib.layout.drop_terminals( layout_in, n_ut, *, bounds, ut, indoor, options, \
    per_cell, seed, ut_pos, strict )
```

### Inputs:
- **`layout_in`** — Valid layout dict, keys in [layout](#layout); the sectors of one site need different headings
- **`n_ut`** — UTs per cell (`per_cell`) or in total, at most 10<sup>7</sup> in total; 0 = no random UTs; int
- **`bounds`** — `(x_min, x_max, y_min, y_max)` in [m], finite, `x_min < x_max`, `y_min < y_max`; required unless
  `layout_in["wrap"]` has two vectors or `n_ut` is 0; default: `None`
- **`ut`**, **`indoor`**, **`options`**, **`per_cell`** — As in [generate_layout](#generate_layout); an entry or option that no family
  of the sites uses raises an error; defaults: None, None, None, True
- **`seed`** — Seed >= 0; -1 = `layout_in["seed"]` if it is set, else the system random device; default: -1
- **`ut_pos`** — UTs at given positions in [m], in the coordinates of the Tx nodes, e.g. a line of positions from a site. They
  come first (`UT1`, `UT2`, … in column order), followed by the `n_ut` random UTs; with `n_ut` = 0 there are only these.
  A NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a site or of its wrap images has no link and raises
  an error; `(3, n_pos)` or `(3,)`; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Outputs:
- **`layout_out`** — The layout with the Rx nodes replaced by the dropped UTs

### Notes:
- **Cells**: the Voronoi regions of the sites (the Tx nodes of one name, at the position of their first row), with the
  wrap images when `layout["wrap"]` is set. A site with several sectors is split into wedges by the nearest sector
  heading (±60° around each boresight for three sectors at equal spacing)
- **Drop area**: with two wrap vectors, the wrapped cluster, i.e. the points nearest to image 0 of a site among the
  images 0, $\pm a_1$, $\pm a_2$ and $\pm(a_1 - a_2)$; else `bounds`, which is then required. Given bounds limit the
  drop in both cases
- **Sites without a scenario family** (no scenario, or a conf name): height 1.5 m, no minimum distance unless `ut` entry
  1 gives one, speed 0, no O2I state; their UTs get `indoor` -1, `floor` -1 and `d2d_in` NaN when other UTs have states
- **Sites with `cell` = 0**, e.g. the micro sites of `M.2412_DenseUrban` config 3, form no cells: with `per_cell`, each
  of their Tx nodes adds `n_ut` UTs to the cell that holds its position, and the UTs keep the minimum distance of the
  site's own family (`ut` entry 1 if given) from them. A site closer than twice the minimum distance to another one can
  leave a cell too little room; such a cell raises an error
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share, floor, `d2d_in`, heading, speed
    and direction
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance and no drop area
- **Order and reproducibility**: the UTs of `ut_pos` first, then the dropped ones, with `per_cell` ordered by cell.
  The drop is a function of the seed and does not depend on the thread count; each UT draws its heading, direction and
  floor from its own random stream, keyed by its name: a placed UT depends only on its position and column, and placing
  UTs renames the random ones after them
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

### See also:
- [generate_layout](#generate_layout) (layouts from presets, with this drop)
- [generate_track](#generate_track) (tracks for the UTs)

---
<a id="eval_antennas"></a>
## eval_antennas
Generate the antenna arrays of a layout from the antenna lines

Also in: [C++](quadriga_lib_api_cpp.md#layout) · [MATLAB](quadriga_lib_api_mex.md#eval_antennas)

- Generates the arrays of `antenna` that are not evaluated yet from the antenna descriptions `antenna_args`, e.g. after
  [layout.csv_read](#layout.csv_read) or [set_antenna](#set_antenna) without evaluation
- A frequency list `center_freq` replaces `layout_in["center_freq"]` and regenerates all arrays. Arrays without
  description are kept; the new list must fit them: the same number of bands and, for a band that holds such an
  array, the same frequency
- This is the member function `eval_antennas` of the C++ layout class

### Usage:
```python
layout_out = quadriga_lib.layout.eval_antennas( layout_in, *, center_freq, strict )
```

### Inputs:
- **`layout_in`** — Layout dict, keys in [layout](#layout)
- **`center_freq`** — Simulation frequencies in [Hz], strictly ascending and positive; `None` = keep
  `layout_in["center_freq"]`; `(n_freq,)`; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`layout_out`** — The layout with evaluated `antenna`

### Notes:
- **Antenna descriptions**: a line of `antenna_args` holds the cells of the antenna columns `antenna_cols` as in the
  [Layout CSV files](formats/layout_csv.md#layout-csv-antennas). Nodes with equal lines share one antenna; `i_antenna` of a node
  is its 1-based index, 0 the generic antenna. No line or an empty line is an array without description (set with
  [set_antenna_array](#set_antenna_array)); a line without antenna type is a band that is not set yet
- **Evaluation**: a line for all bands is generated once per band at its frequency, so that an array spaced in
  wavelengths keeps its spacing (an array of co-located elements is stored once for all bands, unless it has a `grip`,
  whose loss depends on the band); a line of a band at the frequency of that band; a `qdant` line is read as stored.
  Until an antenna is evaluated (its entry of `antenna` holds no arrays, or an array without elements), its nodes use
  the generic antenna, except `ula` and `3GPP` arrays and antennas with a `grip`, which the channel functions and
  [attach_terminals](#attach_terminals) reject
- **Errors**: a band without description, and an array spaced in wavelengths or an antenna with a `grip` in a layout
  without frequencies raise an error; the message names the node
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

### See also:
- [layout.csv_read](#layout.csv_read) (reads a layout, optionally with evaluated antennas)
- [set_antenna](#set_antenna) (sets the antennas of nodes)

---
<a id="export_rays_qrt"></a>
## export_rays_qrt
Write the rays of a layout with their link gain to a QRT file

Also in: [C++](quadriga_lib_api_cpp.md#export_rays_qrt) · [MATLAB](quadriga_lib_api_mex.md#export_rays_qrt)

- Stores the rays of the linked pairs with their link gain as CIRs: one origin per site, one destination per terminal
  and one CIR per row of the terminal
- Separates the ray generation from the antennas: [qrt_file_read](#qrt_file_read), [gbsm.rays_from_paths](#gbsm.rays_from_paths) and
  [gbsm.single_link_channel](#gbsm.single_link_channel) turn a CIR into channels for any arrays, orientations and positions, without the GBSM
  chain
- Positions in the file are local (see [QRT file format: precision](formats/qrt.md#qrt-precision)); add the returned shift
  to the positions read back

### Usage:
```python
shift = quadriga_lib.layout.export_rays_qrt( fn, layout, *, rays, strict )
```

### Inputs:
- **`fn`** — QRT file, str or path-like, replaced if it exists
- **`layout`** — Layout dict with links from [init_link_states](#init_link_states): one frequency for the TR methods (`"quadriga"`: 1 to
  127), Tx nodes with one row and no speed, no wrap-around, each terminal paired with a site and no row of a terminal at
  a site position; keys in [layout](#layout)
- **`rays`** — Rays of all links from [generate_rays](#generate_rays), possibly edited, one object with all frequencies per link;
  `None` = generated for batches of sites with up to 256 links, which bounds the memory; list of `n_link` lists of one
  ray dict (or the ray dicts alone); default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`shift`** — Shift of the local coordinates in x and y in [m]; `(2,)`

### Notes:
- **Origins and destinations**: an origin at each site, with the orientation of sector 0 (else of the first node of the
  site) and the site name; a destination per terminal with its name and one CIR per row, with the orientation of the
  first node of the terminal (its nodes share their positions)
- **Content of a CIR**: the rays of the link and of the segment that holds the row (scatterers added where missing), the
  link gain and the K-factor ratio of [get_channels_from_rays](#get_channels_from_rays) at the row, [ssf_paths](#ssf_paths) with `"drift"` and the C++
  function `qrt_paths_from_scatterers`. A CIR read back gives the channel of [get_channels_from_rays](#get_channels_from_rays)
  (`output = "rays"`, `mobility = "drift"`) at the row within float32 accuracy, outside the cross-fade ramps
  between segments
- **Reading back**: [gbsm.rays_from_paths](#gbsm.rays_from_paths) with the method of the links and the `n_interact` of the file as
  `path_type`, then [gbsm.single_link_channel](#gbsm.single_link_channel) with link gain 0 and mobility `"drift"`
- **Point drops with speed**: one CIR; the motion is applied at the evaluation, at the link gain of the drop
- **Pairs**: only the pairs of `layout["pairing"]` (empty: all) are written; the other CIRs of an origin hold no paths
- **Shift**: the centroid of the site and CIR positions in x and y is subtracted; z is unchanged
- **Limits of the [QRT file format](formats/qrt.md)**: no tap index and no ground permittivity, so a CIR gives rays,
  not the taps of the TR, and moving a ground-reflection ray from a file raises an error
- The file is written to `fn + ".part"` and renamed at the end; a failed call leaves an existing file unchanged

### See also:
- [generate_rays](#generate_rays), [get_channels_from_rays](#get_channels_from_rays) (the rays and the link gain)
- [qrt_file_read](#qrt_file_read), [gbsm.rays_from_paths](#gbsm.rays_from_paths), [gbsm.single_link_channel](#gbsm.single_link_channel) (evaluation of the file)

---
<a id="generate_layout"></a>
## generate_layout
Network layout from a preset: BS sites and a drop of UTs

Also in: [C++](quadriga_lib_api_cpp.md#generate_layout) · [MATLAB](quadriga_lib_api_mex.md#generate_layout)

- Creates a standard evaluation layout with the values of its tables: the hexagonal and indoor layouts of 3GPP TR
  38.901, the test environments of ITU-R M.2412 and the road layouts of 3GPP TR 37.885
- The result has the sites `BS1`, `BS2`, ... with one Tx node per sector and the UTs `UT1`, `UT2`, ... as point drops;
  set the antennas next ([set_antenna](#set_antenna)), until then the nodes use the generic antenna
- The other inputs change single values of the preset: an entry of a tuple that is NaN or omitted keeps the value of the
  preset; an entry or option that the preset does not use raises an error

### Usage:
```python
layout = quadriga_lib.layout.generate_layout( type, n_ut, center_freq, *, spacing, grid, area, bs, ut, \
    indoor, options, per_cell, seed )
```

### Inputs:
- **`type`** — Preset name, str, not case sensitive:
  | `type` | Layout |
  | ------ | ------ |
  | `38.901_UMi`, `38.901_UMa`, `38.901_RMa`, `38.901_SMa` | Hexagonal, 19 sites of 3 sectors, ISD 200, 500, 1732, 1299 m, BS height 10, 25, 35, 35 m |
  | `38.901_InH_Open`, `38.901_InH_Mixed` | Hall of 120 × 50 m, 6 × 2 BSs at 20 m spacing, BS height 3 m |
  | `38.901_InF_SL`, `38.901_InF_DH` | Hall of 120 × 60 × 10 m, 6 × 3 BSs at 20 m spacing, BS height 1.5 m (SL), 8 m (DH) |
  | `38.901_InF_DL`, `38.901_InF_SH`, `38.901_InF_HH` | Hall of 300 × 150 × 10 m, 6 × 3 BSs at 50 m spacing, BS height 1.5 m (DL), 8 m (SH, HH) |
  | `M.2412_InH`, `M.2412_DenseUrban`, `M.2412_Rural`, `M.2412_UrbanMacro` | Test environments of Report ITU-R M.2412-0 (see Notes) |
  | `37.885_Urban`, `37.885_Highway` | Roads and vehicles of TR 37.885, no BSs (see Notes) |
- **`n_ut`** — UTs per cell (`per_cell`) or in total, at most 1e7 in total; 0 = no UTs; int; default: 0
- **`center_freq`** — Simulation frequencies (bands) in [Hz], finite, positive and strictly ascending, stored as
  `layout["center_freq"]`; `(n_freq,)`; default: None (not set)
- **`spacing`** — `[d_x, d_y]` in [m], > 0: the ISD of a hexagonal preset (`d_y` not used), the spacing of the indoor
  grid or of the urban road grid; default: `None`
- **`grid`** — `[n_x, n_y, n_sector]`, whole numbers: rings of a hexagonal preset (0 to 50, 0 = one site; `n_y` not
  used) or the size of the indoor grid (1 to 100); sectors per site (1 to 12), with the boresights 30° (indoor 0°) + k ·
  360° / `n_sector`; default: `None`
- **`area`** — `[length, width, height]` of the hall or road area along x, y and z in [m], > 0; indoor and road presets,
  the height InF only, the width not for the highway; the BS grid must fit into it; default: `None`
- **`bs`** — `[height, tilt, azimuth offset]` of the BSs in [m], [deg], [deg]: the mechanical tilt (positive down) and
  an offset added to the boresights; default: `None`
- **`ut`** — `[height, min distance, speed, bank, tilt, heading]` of the UTs in [m], [m], [m/s], [deg], [deg], [deg]; a
  value replaces the rule of the preset for all UTs (building UTs get the floor from a given height, which must give
  floor 1000 or less; the speed of the lanes also sets the gaps); min distance (not for roads) and speed >= 0;
  default: `None`
- **`indoor`** — `[indoor ratio, min floors, max floors, floor height]`: share of building UTs in [0, 1] (presets with
  O2I states); range of `N_fl`, whole numbers in [1, 1000] (UMi, UMa, Dense Urban); floor height in [m], > 0 (UMi, UMa,
  SMa, Dense Urban); default: `None`
- **`options`** — Dict with one value per key: `p_residential` (SMa), the share of residential buildings in [0, 1];
  `config` (M.2412), `service` (`M.2412_UrbanMacro`), `h_micro` (`M.2412_DenseUrban` config 3) in [m]; `lane_width` in
  [m], `n_lane` (1 to 100), `p_truck` in [0, 1] (TR 37.885); other keys raise an error; default: `None`
- **`per_cell`** — `True`: `n_ut` UTs in each cell; `False`: `n_ut` UTs uniform over all cells; no effect for the TR
  37.885 presets; default: `True`
- **`seed`** — Seed >= 0; -1 = system random device; default: -1

### Outputs:
- **`layout`** — Layout dict, keys in [layout](#layout)

### Example:
```python
import quadriga_lib as qd
layout = qd.layout.generate_layout( "38.901_UMa", 10, [3.5e9], ut=[float("nan")] * 3 + [0, 90], seed=42 )
layout = qd.layout.set_antenna( layout, "3GPP", {"panel": [4, 4, 1, 2]} )
```

### Notes:
- **Hexagonal presets** (2 rings, 3 sectors, wrap-around): site $(q, r)$ with
  $\max(\lvert q \rvert, \lvert r \rvert, \lvert q + r \rvert) \le n$ for $n$ rings is at $x = \sqrt{3}\, q d / 2$,
  $y = (q / 2 + r)\, d$ with the ISD $d$, ordered by ring and then by azimuth in (-30°, 330°]. The wrap vectors
  $a_1 = (\sqrt{3}\, n d / 2, \ (3 n / 2 + 1)\, d)$ and $a_2$, $a_1$ turned by 60°, make the cluster tile the plane.
  With the wrap-around, each link uses the copy of its site nearest to the first position of the terminal, kept for the
  whole track, so that the cells at the edge get the interference of a large network (TR 38.901 Table 7.8-1; see
  [layout](#layout))
- **`38.901_SMa`**: mechanical tilt 5° at ISD 1299 m and 2° at 1732 m (other ISDs: that of the nearer one); option
  `p_residential` (0.9)
- **Indoor presets**: centred at the origin, one sector, no wrap-around; the BSs form a lattice centred in the hall,
  ordered by y and then by x. The InF presets set the scenario parameters `DS_VS` (V/S of the hall) and `absTOA_Lmax`
  (its largest dimension) on the Tx rows, the TR 38.901 InH presets `absTOA_Lmax` (the largest of length, width and the
  office height 3 m). `38.901_InF_HH` has the layout of SH, since the TR has no calibration layout for it
- **Scenario**: the Tx rows of the TR 38.901 presets get the scenario family (the preset name without `38.901_`); the
  other presets set no scenario
- **ITU-R M.2412 presets** (Report M.2412-0, section 8.3 and Table 5): geometry and drop only, mechanical tilt 0; option
  `config` 1, 2, 3 for the configurations A, B, C (default 1); the minimum distance and O2I fields of the TR 38.901
  model that the Report maps the environment to. `d2d_in` is the TR 38.901 minimum of two uniforms (a library choice;
  the Report's model A at or below 6 GHz uses one uniform). The building-loss shares of Table 5 are set with `o2i_low`
  of [init_link_states](#init_link_states), not by the preset: 0.8 (20 % high, 80 % low loss) for Dense Urban and Urban Macro mMTC, 1.0
  (100 % low loss) for Urban Macro URLLC and Rural (no effect there: RMa has only the low-loss model)
  - `M.2412_InH`: as `38.901_InH_Open` with UT height 1.5 m, without scenario and scenario parameters
  - `M.2412_DenseUrban`: as `38.901_UMa` with ISD 200 m; 80 % in buildings with floors, 20 % in cars at 30 km/h. Config
    3 adds 3 micro sites per macro TRxP, uniform in its cell, one TRxP each, `h_micro` high (option, 10 m), at least 35
    m from the macro sites and 20 m from each other; they form no cells (`cell` = 0): a macro TRxP cell receives `n_ut`
    UTs for itself and for each of its micro TRxPs, at least 10 m from the micro sites, over the whole macro layer
    (Table 5 b: within a cluster)
  - `M.2412_Rural`: as `38.901_RMa` with UT height 1.5 m; configs 1 and 2: 50 % in buildings, 50 % in cars at 120 km/h;
    config 3: ISD 6000 m, 40 % in buildings, 40 % outdoors, 20 % in cars at 30 km/h. With a given indoor ratio, config 3
    keeps one third of the other UTs in cars
  - `M.2412_UrbanMacro`: BS height 25 m, UT height 1.5 m; option `service` 1 (mMTC, default): ISD 500 m (config 1) or
    1732 m (config 2), 80 % in buildings, 3 km/h; 2 (URLLC, configs 1 and 2): ISD 500 m, 20 % in buildings, outdoors 30
    km/h
  - The M.2412 layouts carry no scenario, so a new drop with [drop_terminals](#drop_terminals) reproduces the distances of the preset
    only with `ut` entry 1 (e.g. 35 m) or with the scenario `UMa` on the macro rows and `UMi` on the micro rows
- **TR 37.885 presets** (Table A-1, clause 6.1.2, option A): roads and vehicles, no BSs; `n_ut` must be 0, the vehicles
  follow from the gaps
  - `37.885_Urban`: road grid of `spacing` 433 × 250 m in an `area` of 1299 × 750 m, centred, 2 lanes per direction of
    3.5 m, sidewalks 3 m, 60 km/h
  - `37.885_Highway`: `area` length 2000 m along x, 3 lanes per direction of 4 m, 140 km/h, wrap-around along the road
  - Lanes on the right side of their direction; options `lane_width`, `n_lane` (per direction) and `p_truck` (0);
    passenger vehicles 5 m long with the antenna at 1.6 m, trucks 13 m and 3 m. Along a lane, the gap from the front of
    a vehicle to the rear of the next one is max(2 m, Exp(mean = speed · 2 s)); vehicles head along their lane
- **UT drop**: point drops, `n_ut` per cell or in total, uniform over the cells (the sector part of a site hexagon, the
  hexagon without sectors, the lattice cell around an indoor BS):
  - Minimum 2D distance to the nearest image of the nearest site: UMi 10 m, UMa 35 m (indoor UTs: to d2D-out, TR 36.873
    Table 6-1), RMa and SMa 35 m, InH 0, InF 1 m. A rejected UT is drawn again with its O2I state, so the d2D-out rule
    lowers the building share slightly below its nominal value; a building UT of UMi and UMa needs d2D >= d2D-in also at
    `ut` min distance 0
  - Height 1.5 m (InH 1 m, InF-HH 3 m); in UMi and UMa buildings $3 (n_\mathrm{fl} - 1) + 1.5$ m with
    $n_\mathrm{fl} \sim U(1, N_\mathrm{fl})$, $N_\mathrm{fl} \sim U(4, 8)$; SMa residential buildings 1 or 2 floors,
    commercial 1 to 5
  - Speed 3 km/h, in cars (RMa, SMa) 40 km/h; heading uniform in [0°, 360°), bank and tilt 0; direction uniform in
    azimuth, elevation 0. Calibration orientations by `ut`: TR Table 7.8-2 is tilt 90°, Table 7.8-2A configs B and C
    tilt 45°, config D tilt 0° and heading 0°
  - O2I states (`indoor`, `floor`, `d2d_in`) for UMi, UMa (80 % in buildings, the others outdoors), RMa (50 % in
    buildings, 50 % in cars) and SMa (80 % in buildings, 90 % of them residential, 20 % in cars), from spatially
    correlated fields at the UT positions (TR 38.901 clause 7.6.3.3); `d2d_in` up to 25 m (UMi, UMa, SMa commercial) or
    10 m (RMa, SMa residential)
- **Reproducibility**: the layout is a function of the seed and does not depend on the thread count; seed -1 draws a
  seed, which is stored in `layout["seed"]`

### See also:
- [drop_terminals](#drop_terminals) (the same drop for any set of Tx nodes)
- [generate_track](#generate_track) (tracks for the UTs)
- [set_antenna](#set_antenna) (antennas of the nodes)
- [layout](#layout) (the keys of the layout dict)

---
<a id="generate_rays"></a>
## generate_rays
Rays of the propagation links of a layout (stage 2 of the channel pipeline)

Also in: [C++](quadriga_lib_api_cpp.md#generate_rays) · [MATLAB](quadriga_lib_api_mex.md#generate_rays)

- Runs the chain of the section "Geometry-based stochastic model" for the chosen links, from the link states of
  [init_link_states](#init_link_states): large-scale parameters, clusters, rays and, on request, the scatterers
- The rays have no antennas; [get_channels_from_rays](#get_channels_from_rays) applies them. Edit the rays in between to study a change of the
  propagation, or pass them to [attach_terminals](#attach_terminals) and [export_rays_qrt](#export_rays_qrt)
- The rays of a link do not depend on the other requested links

### Usage:
```python
rays = quadriga_lib.layout.generate_rays( layout, *, i_link, scatterers, strict )
```

### Inputs:
- **`layout`** — Layout dict with links from [init_link_states](#init_link_states); keys in [layout](#layout); raises an error if a
  member that determines the links changed since then, or if the sizes of its members do not match
- **`i_link`** — Propagation links, 0-based, without repetition; `None` = all (none for links without entries); default:
  None; `(n_out,)`
- **`scatterers`** — Solve the first- and last-bounce scatterers, needed for the mobility `"drift"`; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`rays`** — Rays per link and frequency, a list of `n_out` lists of `N` ray dicts, keys in [gbsm_rays](#gbsm_rays),
  `N = n_freq` with one frequency each for the TR methods, `N = 1` with all frequencies for `"quadriga"`

### Notes:
- **Chain**: [gbsm.init](#gbsm.init) and [gbsm.draw](#gbsm.draw) of the random sets, [path_loss](#path_loss) (for `rnd_he` and the SF standard
  deviation), [lsp_generate](#lsp_generate), [ssf_clusters](#ssf_clusters), [ssf_rays](#ssf_rays) and, with `scatterers`, [ssf_scatterers](#ssf_scatterers), once for the
  links of one site, image, conf and seed
- **Position**: the first row of the segment of the terminal and the site (moved by its wrap image) at the same time; a
  moving site is sampled at the time of the row, without times on the Rx track at the row of the same index. A site with
  more than one row or a speed uses dual mobility; the other sites are not affected
- **TR methods**: the SOS preset of the links (default `Exp256`), no bias removal, path loss at the geometric distance,
  one set of clusters and rays per frequency (`"38.901_MF"`, `"38.901_MF_LB"`: clusters at the anchor frequency, rays
  per frequency)
- **`"quadriga"`**: bias removal over the positions of all links of the group, the legacy outdoor distance,
  the angle and polarization models of QuaDRiGa ([ssf_rays](#ssf_rays)), one ray set for all frequencies, always with scatterers
- **Edited link states**: the conf and the seed of a link follow from its scenario and the `los` and `indoor` of
  `layout["links"]`; a changed conf uses its hashed seed, an edited `gbsm_seed` is used while the conf is unchanged.
  Building UTs are on the floor of the Rx nodes (else from z) at the distance of the stored O2I inputs, the others on
  floor 0 at 0 m

### See also:
- [init_link_states](#init_link_states) (stage 1), [get_channels_from_rays](#get_channels_from_rays) (stage 3)
- [ssf_rays](#ssf_rays) (the ray data)
- [get_link_lsp](#get_link_lsp) (the large-scale parameters the rays are drawn from)

---
<a id="generate_track"></a>
## generate_track
Replace the rows of nodes by a generated track or a point drop, or append a node with one

Also in: [C++](quadriga_lib_api_cpp.md#generate_track) · [MATLAB](quadriga_lib_api_mex.md#generate_track)

- Gives nodes a straight, circular or street-like track, or makes them point drops with a speed and a direction, the
  short-term mobility of 3GPP TR 38.901
- All nodes with the name of a given node (the sectors of a site, the panels of a terminal) get the same track. It
  starts at the first position of the node and is horizontal at the height of the first row
- The antennas look along the motion, as [set_orientation](#set_orientation) turns them; [sample_track](#sample_track) gives the positions at
  snapshot times
- An empty `i_node` appends a new node at `start` and gives it the track (see Notes)

### Usage:
```python
nodes_out = quadriga_lib.layout.generate_track( nodes_in, i_node, type, *, length, speed, direction, spacing, \
    options, seed, name, start, strict )
```

### Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout["tx"]` or `layout["rx"]`); dict, keys in
  [layout](#layout)
- **`i_node`** — Node indices, 0-based; int or `(n,)`; `None` or empty: append a new node
- **`type`** — Type of the track, str, not case sensitive:
  - `point`: a point drop with `speed` and a horizontal `direction`; the rows after the first are removed; `length` is
    not used
  - `linear`: a straight track of `length` (default 1 m) in the start direction
  - `circular`: a closed circle of circumference `length` (default 20π m, radius 10 m); the first and the last point are
    equal
  - `street`: the route of a car through a city grid of straight streets and crossings, of `length` (default 1000 m),
    see Notes
- **`length`** — Length in [m], finite and >= 0; 0 = default of the type; default: 0
- **`speed`** — Speed in [m/s], finite and >= 0, and > 0 for tracks; NaN = the speed of the first row of the node if it
  is valid (> 0 for a track); without one, `point` gets 0 and the other types raise an error; default: NaN
- **`direction`** — Start direction (azimuth) in [rad], finite; float, one value for all nodes, or `(n,)` with one per
  entry of `i_node` (nodes of one name need equal values); `None` = uniform random in [0, 2π); default: `None`
- **`spacing`** — Point spacing in [m], > 0; NaN = two points (`linear`), 129 points (`circular`), 1 m (`street`);
  default: NaN
- **`options`** — Dict of options of `street`, one value per key: `street_length_min` = 50, `street_length_mu` = 187,
  `street_length_std` = 83 (all in [m], >= 0; with a std of 0, mu must be >= min and > 0), `curve_radius` = 10 [m],
  `turn_probability` = 0.5 (in [0, 1]); other keys, and these keys for the other types, raise an error; default: `None`
- **`seed`** — Seed, >= 0 for reproducible draws; -1 = system random device; below -1 raises an error; default: -1
- **`name`** — Name of the new node (empty `i_node` only), str; `""` = the next free name; default: `""`
- **`start`** — First position `[x, y, z]` of the new node in [m] (empty `i_node` only); `(3,)`; `None` = the origin;
  default: `None`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `nodes_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Outputs:
- **`nodes_out`** — The nodes with the generated rows; dict

### Example:
```python
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "", "rx.csv" )
layout["rx"] = qd.layout.generate_track( layout["rx"], 0, "street", length=500, speed=10, \
    options={"turn_probability": 0.3}, seed=42 )
layout["rx"] = qd.layout.generate_track( layout["rx"], None, "linear", length=100, speed=1.5, direction=0, \
    seed=42, name="walker", start=[10, 20, 1.5] )
```

### Notes:
- **Points**: `linear` has two points, or `ceil(length / spacing) + 1` equidistant points; `circular` 129 points, or
  `max(3, ceil(length / spacing)) + 1`; `street` is sampled with the point spacing `spacing`, and the chords between the
  points are slightly shorter than the route at the corners
- **Direction of a circle**: the angle of the start point seen from the centre of the circle. A positive value runs
  counter-clockwise, a negative one clockwise: 0 starts in the east of the circle and runs north, -π/2 starts in the
  south and runs west. A random direction is drawn in [0, 2π), so random circles run counter-clockwise
- **Street route** (as `qd_track.generate` of the NG library): straight streets of random length (normal distribution,
  drawn again below `street_length_min`) are separated by crossings. At a crossing the car turns with the probability
  `turn_probability` by about 90° (standard deviation 15°) to the left or right, cutting the corner along a path of
  length $2 r \cos(\varphi / 2)$ for the turn angle $\varphi$ and the `curve_radius` $r$. The direction stays within
  105° of the start direction, so that the car does not drive in circles
- **Values of the new rows**: `linear`, `circular` and `street` give tracks of equal `speed` without `direction`,
  oriented along the motion as [set_orientation](#set_orientation) with `force = False`; nodes with `relative = 1` keep the orientation
  of their first row on all rows. `point` keeps the orientation of the node. `scenario`, `indoor`, `floor`, `d2d_in` and
  the extra columns take the values of the first row; `time` is cleared
- **Reproducibility**: a seed >= 0 gives the same track on all platforms. Each name (all its nodes) has its own random
  stream, so the track does not depend on the other nodes or the order in `i_node`
- **Append mode**: with an empty `i_node`, a new node is appended with one row at `start` and the default values (sector
  0, the generic antenna, orientation 0, speed 0, no scenario), and gets the track; a track type therefore needs
  `speed`. It is the last node of `nodes_out`. The default name is the common prefix of the names before their number
  with the next number (`UT3` after `UT1`, `UT2`), else `N<n>`. `name` or `start` with a non-empty `i_node` raises a
  `ValueError`
- **`nodes_in` / `nodes_out`**: the C++ in/out argument `nodes` is split, so that the input stays unchanged

### See also:
- [sample_track](#sample_track) (snapshots of a track)
- [set_orientation](#set_orientation) (orientation from the motion)
- [layout](#layout) (the keys of a node dict)

---
<a id="get_channels_from_rays"></a>
## get_channels_from_rays
Channel coefficients of a layout from given rays (stage 3 of the channel pipeline)

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_from_rays) · [MATLAB](quadriga_lib_api_mex.md#get_channels_from_rays)

- Stage 3 alone, from given rays, e.g. for edited link states or rays; [get_channels_layout](#get_channels_layout) computes the channels
  from the layout in one call. Applies the antennas of the nodes, the motion along their tracks and the link gain to the
  rays of [generate_rays](#generate_rays), and returns one channel per Tx node, Rx node and frequency
- Only the channel links of the given propagation links and of the pairs in `layout["pairing"]` (empty: all) are
  computed; the sectors of a site share the rays of their propagation link; `i_tx_node` selects one Tx node per terminal
- Tracks with several segments are joined by the cross-fade of [crossfade_segments](#crossfade_segments), over a ramp centred on the
  first row of each new segment

### Usage:
```python
channels, chan_ind = quadriga_lib.layout.get_channels_from_rays( layout, rays, *, i_link, i_tx_node, \
    times, output, mobility, overlap, oxygen, use_absolute_delays, link_gain, stack, strict )
```

### Inputs:
- **`layout`** — Layout dict with links from [init_link_states](#init_link_states); keys in [layout](#layout); raises an error if a
  member that determines the links changed since then
- **`rays`** — Rays of the links from [generate_rays](#generate_rays), possibly edited, with the frequencies of the layout; list of
  `n_out` lists of `N` ray dicts (a ray dict alone for a link with one), `N = 1` or `n_freq`
- **`i_link`** — The propagation links of `rays`, 0-based; `None` = all links; default: None; `(n_out,)`
- **`i_tx_node`** — Tx node of each Rx terminal, 0-based, e.g. from [attach_terminals](#attach_terminals); `None` = all Tx nodes; default:
  None; `(n_rx_terminal,)`
- **`times`** — Snapshot times in [s], finite, the same for all nodes; `None` = one snapshot per row; default: None;
  `(n_snap,)`
- **`output`** — `"taps"` or `"rays"`, see [gbsm.single_link_channel](#gbsm.single_link_channel); default: `"taps"`
- **`mobility`** — `"phase"`, `"drift"` (needs rays with scatterers) or `"auto"` (phase for the TR methods, drift for
  `"quadriga"`); default: `"auto"`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centred on the first row of the new segment; 0 = a switch at that row, see [crossfade_segments](#crossfade_segments); default: 0.5
- **`oxygen`** — Oxygen absorption of TR 38.901 clause 7.6.1; default: `False`
- **`use_absolute_delays`** — Include the LOS delay in all delays; default: `False`
- **`link_gain`** — `False`: the link gain is left out (0 dB), so the coefficients have no path loss, O2I loss and
  shadow fading; the K-factor ratio stays; default: `True`
- **`stack`** — Snapshot layout of the channels as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`channels`** — Channels; list of channel dicts, keys in [channel](#channel)
- **`chan_ind`** — Indices of each channel, 0-based; int64; `(3, n_channel)`:
  - row 0: Tx node, the entry of `layout["tx"]`
  - row 1: Rx node, the entry of `layout["rx"]`
  - row 2: frequency, the entry of `layout["center_freq"]`

### Notes:
- **Order and names**: Tx node fastest, then Rx node, then frequency; name `<tx>:<sector>_<rx>:<sector>`, without the
  sector where all Tx nodes (or all Rx nodes) have sector 0
- **No link row** in `chan_ind`: a terminal on a track has one propagation link per segment, so one channel can span
  several links, those of its site and terminal in `layout["links"]`
- **Snapshots** of both ends from [sample_track](#sample_track) over `times`; a node with one snapshot is repeated to the count of
  the other; two tracks without `times` need equal row counts
- **Link gain** per snapshot, $G = -\mathrm{PL} - L_\mathrm{O2I} + 10 \log_{10} \mathrm{SF}$ in dB: the path loss PL of
  [path_loss](#path_loss) with the random environment height `rnd_he` held at the start of the segment, the shadow fading SF and
  the K-factor ratio of [lsp_generate](#lsp_generate) from [gbsm.draw](#gbsm.draw) of the `"lsf"` set at the snapshot, and the O2I loss of
  [o2i_loss](#o2i_loss) for building and car UTs with the model of the link state (the deviation of a building UT at the
  snapshot, that of a car UT at the first row of the terminal for its whole track, TR 38.901 eq. 7.4-4). A link whose
  ends do not move is evaluated once
- **Antennas**: [gbsm.single_link_channel](#gbsm.single_link_channel) with the node antennas at the frequency (entry `i_freq` of the list of
  bands of the antenna in `layout["antenna"]`, or entry 0 for all bands) and the Tx positions moved by the wrap image
  of the link. Nodes without an antenna and antennas that are not evaluated use the generic antenna; an antenna spaced
  in wavelengths or with a `grip` that is not evaluated raises an error
- **Frequencies**: rays with `n_freq` entries are used as entry `i_freq` (TR methods), rays with one entry at frequency
  `i_freq` (`"quadriga"`)
- **Segments**: the snapshots of a segment are those whose row (see [sample_track](#sample_track)) is in it; each segment also covers
  the snapshots of the preceding one, with its link gain, rays and K-factor ratio referred to its first row. The
  selected segments of a channel link must be consecutive (segments without snapshots are skipped), with increasing
  `times`
- **Relative delays**: in `"phase"` the paths of each segment relative to its own LOS, in `"drift"` relative to the LOS
  at the snapshot
- **Selected Tx nodes**: `i_tx_node` keeps only the channels between the Tx node of each terminal and all its Rx nodes,
  for the whole track (no handover), and combines with `i_link` and `layout["pairing"]`. A terminal without pairs in a
  non-empty `layout["pairing"]`, or without a given propagation link to the site of its Tx node, has no channel; a
  terminal with pairs, but none with that site, raises an error. For several Tx nodes per terminal, call the function
  once for each with the same rays

### See also:
- [generate_rays](#generate_rays) (stage 2)
- [get_channels_layout](#get_channels_layout) (all stages in one call)

---
<a id="get_channels_layout"></a>
## get_channels_layout
Channel coefficients of a layout in one call

Also in: [C++](quadriga_lib_api_cpp.md#get_channels_layout) · [MATLAB](quadriga_lib_api_mex.md#get_channels_layout)

- Computes the channels in one call from the layout: one channel per Tx node, Rx node and frequency, for the pairs in
  `layout["pairing"]` (empty: all pairs); `i_tx_node` selects one Tx node per terminal; [get_channels_from_rays](#get_channels_from_rays) is the
  third stage alone, from given rays
- Supports tracks (with times or speeds), point drops that move with their speed, tracks of several segments, joined by
  the cross-fade of [crossfade_segments](#crossfade_segments), and both output forms, `"taps"` and `"rays"`
- Runs the stages [init_link_states](#init_link_states), [generate_rays](#generate_rays) and [get_channels_from_rays](#get_channels_from_rays) with their default settings;
  the results are those of the stages called one by one
- Without link states in `layout["links"]`, draws them for this call only and leaves the layout unchanged; with link
  states, uses them, also when they were edited

### Usage:
```python
channels, chan_ind = quadriga_lib.layout.get_channels_layout( layout, *, i_tx_node, times, output, \
    mobility, overlap, oxygen, link_gain, method, seed, config_dirs, stack, strict )
```

### Inputs:
- **`layout`** — Layout dict with `center_freq`; keys in [layout](#layout); antennas as evaluated in
  `layout["antenna"]`, nodes without one use the generic antenna (see [get_channels_from_rays](#get_channels_from_rays))
- **`i_tx_node`** — Tx node of each Rx terminal, 0-based, e.g. from [attach_terminals](#attach_terminals); `None` = all Tx nodes; default:
  None; `(n_rx_terminal,)`
- **`times`** — Snapshot times in [s]; `None` = one snapshot per row; default: None; `(n_snap,)`
- **`output`** — `"taps"` or `"rays"`; default: `"taps"`
- **`mobility`** — `"phase"`, `"drift"` or `"auto"`; default: `"auto"`
- **`overlap`** — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centred on the first row of the new segment; 0 = a switch at that row, see [crossfade_segments](#crossfade_segments); default: 0.5
- **`oxygen`** — Oxygen absorption of TR 38.901 clause 7.6.1; it is not part of the link gain, so it stays with
  `link_gain=False`; default: `False`
- **`link_gain`** — `False`: without the link gain, as in [get_channels_from_rays](#get_channels_from_rays); default: `True`
- **`method`** — `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; `""` = the method of filled links, else `"38.901"`; another
  method than that of filled links raises an error; default: `""`
- **`seed`** — Master seed for empty links, as in [init_link_states](#init_link_states); with filled links only -1; default: -1
- **`config_dirs`** — Folders of user conf files for empty links, searched before the shipped folder; str or list of
  str; default: None
- **`stack`** — Snapshot layout of the channels as in [channel](#channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`channels`** — Channels, Tx node fastest, then Rx node, then frequency; list of channel dicts, keys in
  [channel](#channel)
- **`chan_ind`** — Indices of each channel, 0-based; int64; `(3, n_channel)`:
  - row 0: Tx node, the entry of `layout["tx"]`
  - row 1: Rx node, the entry of `layout["rx"]`
  - row 2: frequency, the entry of `layout["center_freq"]`

### Example:
```python
import quadriga_lib as qd
layout = qd.layout.generate_layout( "38.901_UMa", 1, [3.5e9] )
channels, chan_ind = qd.layout.get_channels_layout( layout )
```

### Notes:
- **Memory**: the links are processed in batches of at most 256 propagation links (the segments of a track in one
  batch), so that the rays of one batch bound the memory; the results do not depend on the batches
- **Link states**: `layout["links"]` holds none when `layout["links"]["method"]` is empty, e.g. after
  `layout["links"] = {}`. With link states, `seed` and `config_dirs` are not used. A layout without linked pairs gives
  an empty result
- **Scatterers**: the mobility `"drift"` (also `"auto"` with `"quadriga"`) solves the scatterers
- **Selected Tx nodes**: `i_tx_node` selects the channels as in [get_channels_from_rays](#get_channels_from_rays); rays are generated only for
  the links of each terminal to the site of its Tx node. With `i_tx_node` from [attach_terminals](#attach_terminals), pass the same
  layout with its link states; link states drawn in this call can differ, e.g. with another seed
- **No link row** in `chan_ind`: a terminal on a track has one propagation link per segment, so one channel can span
  several links, those of its site and terminal in `layout["links"]`

### See also:
- [init_link_states](#init_link_states), [generate_rays](#generate_rays), [get_channels_from_rays](#get_channels_from_rays) (the three stages)
- [generate_layout](#generate_layout) (layouts of the TR scenarios)
- [get_link_lsp](#get_link_lsp) (large-scale parameters of the links; it needs the link states, so call [init_link_states](#init_link_states) first and
  pass that layout to both functions)

---
<a id="get_link_lsp"></a>
## get_link_lsp
Large-scale parameters of the propagation links of a layout, as drawn for their rays

Also in: [C++](quadriga_lib_api_cpp.md#get_link_lsp) · [MATLAB](quadriga_lib_api_mex.md#get_link_lsp)

- The delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that [generate_rays](#generate_rays) draws
  for each link from its conf file before it draws the clusters and rays, without drawing the rays: the output of
  [lsp_generate](#lsp_generate) for the random values ([gbsm.draw](#gbsm.draw), `"lsf"`) and the SF standard deviation ([path_loss](#path_loss)) of each
  link
- The values at the drop: the first row of the segment of the terminal and the site at its wrap image, as in
  [generate_rays](#generate_rays); the values of a link do not depend on the other requested links

### Usage:
```python
lsp = quadriga_lib.layout.get_link_lsp( layout, *, i_link, strict )
```

### Inputs:
- **`layout`** — Layout dict with links from [init_link_states](#init_link_states); keys in [layout](#layout); raises an error if a
  member that determines the links changed since then, or if the sizes of its members do not match
- **`i_link`** — Propagation links, 0-based, without repetition; `None` = all; default: None; `(n_out,)`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`lsp`** — LSPs per link (in the order of `i_link`) and frequency, the last axis as in [lsp_generate](#lsp_generate): delay spread
  DS in [s], K-factor KF and shadow fading SF as power ratios, azimuth spreads of departure and arrival ASD, ASA and
  elevation spreads ESD, ESA in [deg], cross-polarization ratio XPR (power ratio); `(n_out, n_freq, 8)`

### Example:
```python
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", 10.0, center_freq=3.5e9 )
ut = qd.arrayant.generate_antenna( "xpol" )
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "UMa", 3.5e9, n_ut=10, seed=1 )
lsp = qd.layout.get_link_lsp( layout )[chan_ind[3], chan_ind[2]]     # one row of 8 per channel
los = layout["links"]["los"][chan_ind[3]]                       # LOS state per channel, 1 = LOS
```

### Notes:
- **KF**: the power of the LOS ray over that of the other rays; 1e-10 for links whose conf file has no LOS ray
  (`KF_mu` = -100 dB: NLOS and O2I). **SF**: the shadow fading of the link gain at the drop, $10 \log_{10} \mathrm{SF}$ in dB
- **Drawn and measured**: how the rays reproduce these values
  - `"quadriga"`: the drawn KF and DS, at one frequency (several frequencies share the delays)
  - TR methods: random cluster delays and powers; the DS is 0.75 to 1.2 times the drawn value for 80 % of the UMa NLOS
    links, their KF slightly higher where clusters 25 dB below the strongest are dropped; the `_MF` methods shape the
    clusters with the LSPs at the anchor frequency
  - The angular spreads agree only statistically

### See also:
- [generate_rays](#generate_rays) (the rays drawn from these values)
- [channel.tr38901](#channel.tr38901) (`chan_ind` names the link of each channel)
- [lsp_generate](#lsp_generate) (the model of the values)

---
<a id="init_link_states"></a>
## init_link_states
Draw the discrete state of the propagation links of a layout (stage 1 of the channel pipeline)

Also in: [C++](quadriga_lib_api_cpp.md#init_link_states) · [MATLAB](quadriga_lib_api_mex.md#init_link_states)

- Draws for each propagation link (one site, one terminal, one segment) the state that the later stages need: the wrap
  image, the scenario and conf file, the LOS and indoor state and the seeds, stored in `layout["links"]` (keys in
  [layout](#layout))
- The states follow from the seeds and the positions, so adding a terminal does not change the states of the others
- `layout["pairing"]` does not limit the links; it selects at the output of the channel functions

### Usage:
```python
layout_out = quadriga_lib.layout.init_link_states( layout_in, *, method, o2i_low, pol_variability, \
    anchor_freq, bandwidth, n_ray_max, sos_preset, seed, config_dirs, strict )
```

### Inputs:
- **`layout_in`** — Layout dict, valid, with `center_freq`; keys in [layout](#layout)
- **`method`** — `"38.901"`, `"38.901_MF"` (TR 38.901 clause 7.6.5.1), `"38.901_LB"`, `"38.901_MF_LB"` (clause 7.6.2.2)
  or `"quadriga"`, see [ssf_rays](#ssf_rays) and [generate_rays](#generate_rays); default: `"38.901"`
- **`o2i_low`** — Share of the low-loss model among the building UTs of UMa and UMi, in [0, 1], `(1,)`; the other
  families have one building model; `None` = the share of TR 38.901 Table 7.8-1 (0.5); default: None
- **`pol_variability`** — Polarization power variability of TR 38.901 clause 7.6.16; TR methods only; default: `False`
- **`anchor_freq`** — Anchor frequency of `"38.901_MF"` and `"38.901_MF_LB"` in Hz; default: 2e9
- **`bandwidth`** — Bandwidth in Hz for the number of rays per cluster of the `_LB` methods; 0: only the array size
  counts; default: 0
- **`n_ray_max`** — Upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq. (7.6-8)), 1 to
  1000; other methods only 100; default: 100
- **`sos_preset`** — SOS preset of the GBSM random sets, see [sos.preset](#sos.preset); `""` = `Exp256` (TR methods), `Comb256`
  (`"quadriga"`); default: `""`
- **`seed`** — Master seed, >= -1; -1 = `layout_in["seed"]`, if that is -1 one draw of the system random device. The
  seed used is written to `layout_out["seed"]`; default: -1
- **`config_dirs`** — Folders of user conf files, searched before the shipped folder; str or list of str; default: None
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`layout_out`** — The layout with `links` and `seed` set; the rest is unchanged

### Notes:
- **Links**: one per site, terminal and segment, for pairs farther apart than 1e-4 m at the first row, terminal-major
  (all sites of terminal 0 first). Co-located pairs have no link; a later segment that starts at the site raises an
  error. A layout without any pair farther apart gives links without entries, and the later stages return empty results
- **Scenario** of a link: the value of the terminal, else that of the site. A scenario family (e.g. `UMa`) draws the LOS
  and indoor state, a conf name of the family table (e.g. `UMa_NLOS_O2I`, also with the prefix `3GPP_38.901_v19_`) fixes
  them, and any other name is a user conf file, used in either state without O2I loss. A conf that several families list
  (`InH_LOS`, `InF_LOS`) belongs to the family of the site if that lists it, else to the first. Conf files are found
  with [conf_file_list](#conf_file_list), the folders of `config_dirs` first; a conf name of the family table reads the shipped file,
  which a file in `config_dirs` replaces only under its full name (e.g. `3GPP_38.901_v19_UMa_NLOS.conf`)
- **Wrap image** (`layout["links"]["image"]`): the lattice image $m a_1 + n a_2$ of the site (`layout["wrap"]`; one
  vector: $m a_1$) nearest in 2D to the first position of the terminal; all distances of the link use this virtual site
  position, the `tx_pos` of its rays and channels
  - Ties go to the lower index
  - Indices 0-6: 0, $+a_1$, $-a_1$, $+a_2$, $-a_2$, $+(a_1 - a_2)$, $-(a_1 - a_2)$
  - Then ring by ring: ring $k = \max(|m|, |n|, |m + n|)$ starts at index $1 + 3k(k - 1)$ and lists the points
    $(m, n) = (k - j, j)$ for $j = 0 \ldots k - 1$, $(-j, k)$ for $j = 0 \ldots k - 1$ and $(k, -j)$ for $j = 1 \ldots k$,
    each followed by its negative
  - One vector: $2k - 1$ is $+k a_1$, $2k$ is $-k a_1$
- **O2I state** per terminal, from spatially correlated fields at its first position (TR 38.901 clause 7.6.3.3):
  building UTs with the share of TR 38.901 Table 7.2-1 (0.8 in UMa and UMi), Table 7.2-3 (0.5 in RMa) and Table 7.8-1A
  (0.8 in SMa), the other UTs outdoors or, in RMa and SMa, in cars; residential or commercial building in SMa (0.9); the
  O2I model and `d2d_in` as in [o2i_loss](#o2i_loss). The values `indoor`, `floor` and `d2d_in` of the Rx nodes fix them; an
  exact conf name that contradicts a fixed `indoor` raises an error
- **One O2I state per terminal** (TR 38.901: all the links from a UT have the same indoor/outdoor state): a terminal
  linked to sites of several families has the state of the first family with O2I in site order, and an exact name on a
  site fixes it for the links to all sites; InH and InF have none
- **LOS state** per link: a uniform field per site, image and family at the first position of the segment, at the
  `LOS_state_lambda` of the NLOS conf (InF with `d_clutter`: `d_clutter / 2`), below [los_probability](#los_probability) at
  $d_\mathrm{2D,out} = \max(d_\mathrm{2D} - d_\mathrm{2D,in}, 0)$; InF-HH is always LOS
- **Segments**: on the Rx nodes, a row whose `scenario` or `indoor` differs from the row before it starts a segment (an
  empty `scenario` differs from an explicit one). A segment has its own propagation links (order: terminal, site,
  segment), LOS state, indoor state, conf and seed, drawn at its first row, with the distances to a moving site at the
  time of the segment start. The wrap image and the O2I random values (`o2i_rnd`, `o2i_model`, a drawn indoor state) are
  those of the first row of the track; a fixed `d2d_in` must be equal at all segment starts. A segment keeps its LOS
  state along its length, so long tracks need explicit segments
- **Random values**: [sos.rand](#sos.rand) with the preset `Exp256`; each field has its own seed, hashed from the site seed (else
  the layout seed) and a key of its purpose, site, image and family or conf. `gbsm_seed` is the seed of
  [gbsm.init](#gbsm.init)
- **Rays per cluster** of the `_LB` methods follow TR 38.901 eq. (7.6-8), per site, scenario and
  frequency:
  $$ M = \min\left(\max\left(M_t M_\mathrm{AOD}, M_\mathrm{min}\right), M_\mathrm{max}\right), \quad
  M_t = \lceil 2 c_\mathrm{DS} B \rceil, \quad M_\mathrm{AOD} = \lceil 2 c_\mathrm{ASD} D_h / \lambda \rceil $$
  - $c_\mathrm{DS}$ in s and $c_\mathrm{ASD}$ in rad from the scenario (Table 7.5-6), $B$ = `bandwidth` in Hz,
    sparseness 0.5; each factor at least 1
  - $D_h$: the largest horizontal size ([calc_aperture](#calc_aperture)) of the arrays of the site's nodes; an antenna spaced in
    wavelengths must be evaluated first (`eval_antennas`), nodes without an array count as 0
  - $M_\mathrm{min}$ = `NumSubPaths`, $M_\mathrm{max}$ = `n_ray_max`
  - $M_\mathrm{ZOD}$ is taken as 1: it depends on the link (its ZSD), and in the TR calibration setups it was 1 or did
    not change $M$; so the count does not depend on the other terminals
- **Memory** of the ray generation grows with the links per group, $M$ and the number of frequencies: one UMi site with
  450 links at three frequencies took about 0.7 GB on one thread at $M$ = 100 and 2.2 GB at $M$ = 400
- **Frequencies**: the TR methods draw the cluster and ray sets of frequency `k` with the index `k` into
  `layout["center_freq"]`, so a frequency inserted below another changes the rays of the higher bands
- **Layout hash**: covers the positions, names, sectors, frequencies, site seeds, scenarios, the O2I columns, clutter,
  scenario overrides, wrap vectors and whether a site moves. The later stages raise an error when it no longer matches
  the layout; `layout["links"] = {}` discards the links. Orientations, antennas and `pairing` may change without new
  links
- **Forced states**: editing `los` or `indoor` of `layout["links"]` before [generate_rays](#generate_rays) forces that state; the conf
  and its seed follow from it. `floor_id` and `d2d_in` stay those of the drawn state; the later stages derive the values
  of the forced state from `indoor`
- **Restoring**: the links hold the master seed they were drawn with, so a copy of `layout["links"]` can be restored
  after another realisation
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

### See also:
- [generate_rays](#generate_rays), [get_channels_from_rays](#get_channels_from_rays) (stages 2 and 3)
- [get_channels_layout](#get_channels_layout) (all stages in one call)
- [layout](#layout) (the keys of `layout["links"]`)

---
<a id="layout.csv_read"></a>
## layout.csv_read
Read the Tx and Rx CSV files of a layout

Also in: [C++](quadriga_lib_api_cpp.md#layout_csv_read) · [MATLAB](quadriga_lib_api_mex.md#layout_csv_read)

- Reads the Tx file and the Rx file of a layout in the [Layout CSV format](formats/layout_csv.md) and returns the
  layout, with angles in rad
- Generates the antennas of the nodes from their antenna columns, unless `eval_antennas` is `False`
- Keeps unknown columns and returns their names, so that a typo in a column name is visible

### Usage:
```python
layout, extra_tx, extra_rx = quadriga_lib.layout.csv_read( fn_tx, fn_rx, *, center_freq, eval_antennas )
```

### Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files, str or path-like; `""` = no Tx nodes or no Rx nodes
- **`center_freq`** — Simulation frequencies in [Hz], strictly ascending and positive; `None` = from the files;
  `(n_freq,)`; default: None
- **`eval_antennas`** — `True`: generate the antennas; `False`: `antenna` stays empty, `antenna_args` and `i_antenna`
  are kept, and the nodes use the generic antenna until [eval_antennas](#eval_antennas) is called, except `ula` and `3GPP` arrays
  and antennas with a `grip`, which the channel functions and [attach_terminals](#attach_terminals) reject; default: `True`

### Outputs:
- **`layout`** — The layout dict, keys in [layout](#layout); `name` and `links` are empty
- **`extra_tx`**, **`extra_rx`** — Names of the unknown columns of the Tx and Rx file, in file order; list of str

### Notes:
- **Errors**: a violation of the format and a layout that is not valid raise a `RuntimeError` with the file name, the
  line and the column (see [Reading](formats/layout_csv.md#layout-csv-reading)); with `eval_antennas`, so do a line that
  [generate_antenna](#generate_antenna) rejects, a QDANT file that cannot be read, and an array spaced in wavelengths or an antenna
  with a `grip` in a layout without frequencies
- **Antennas**: equal descriptions share one entry of the antenna lists, Tx nodes first; a relative `qdant_file` is
  stored as a normalised absolute path
- **Memory**: large arrays on the default 1° grid need much memory ([Antennas](formats/layout_csv.md#layout-csv-antennas)); give
  a `res` column or read with `eval_antennas=False`

### See also:
- [layout.csv_write](#layout.csv_write) (stores a layout)
- [eval_antennas](#eval_antennas) (generates the antennas later)
- [generate_antenna](#generate_antenna) (the antenna types and arguments of the antenna columns)

---
<a id="layout.csv_write"></a>
## layout.csv_write
Write a layout to the Tx and Rx CSV files

Also in: [C++](quadriga_lib_api_cpp.md#layout_csv_write) · [MATLAB](quadriga_lib_api_mex.md#layout_csv_write)

- Writes the Tx nodes to the Tx file and the Rx nodes to the Rx file in the
  [Layout CSV format](formats/layout_csv.md); reading the files back gives the same layout within the written digits
  (9 significant digits, positions 1 µm, times 1 ns), except for `name` and `links`, which are not stored
- Antennas without a description, e.g. a measured array set with [set_antenna_array](#set_antenna_array), are written to QDANT files next
  to the CSV file
- A failed call leaves the existing files unchanged

### Usage:
```python
quadriga_lib.layout.csv_write( fn_tx, fn_rx, layout, *, compact, strict )
```

### Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files, str or path-like; `""` = not written; different files (also if the
  paths are spelled differently)
- **`layout`** — Layout dict, must be valid; keys in [layout](#layout)
- **`compact`** — `True`: cells that the reader fills in are left empty; `False`: every cell is written; default: `True`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Notes:
- **Rules of the writer**: the columns written, the number format, the compact form, the names of the QDANT files and
  what cannot be written are described in [Writing](formats/layout_csv.md#layout-csv-writing)
- **QDANT files**: one file `<stem>_<k>.qdant` per antenna without description, with one entry per band. Files of this
  name pattern next to a written CSV file that the new files do not refer to are deleted. The arrays must be evaluated:
  a layout whose `antenna` does not hold them raises an error. An antenna set from a QDANT file ([set_antenna](#set_antenna)) is
  written as a reference to its file, not exported

### See also:
- [layout.csv_read](#layout.csv_read) (reads a layout)

---
<a id="sample_track"></a>
## sample_track
Positions and orientations of a node at snapshot times

Also in: [C++](quadriga_lib_api_cpp.md#sample_track) · [MATLAB](quadriga_lib_api_mex.md#sample_track)

- Returns the position and the orientation of one node at each snapshot time, for point drops and tracks;
  [get_channels_from_rays](#get_channels_from_rays) samples both ends of each link this way
- Without `times`, each row of the node is one snapshot
- The orientation includes the rotation of mounted antennas (`relative = 1`), so it is the orientation in the GCS

### Usage:
```python
pos, orientation, i_row = quadriga_lib.layout.sample_track( nodes, i_node, times, *, strict )
```

### Inputs:
- **`nodes`** — The Tx nodes or the Rx nodes of a layout (`layout["tx"]` or `layout["rx"]`); dict, keys in
  [layout](#layout)
- **`i_node`** — Node index, 0-based; int
- **`times`** — Snapshot times in [s], finite; `(n_snap,)`; empty = one snapshot per row
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`pos`** — Positions in [m]; `(3, n_snap)`
- **`orientation`** — Orientations (bank, tilt, heading) in [rad] in the GCS, including the mounting rotation;
  `(3, n_snap)`
- **`i_row`** — Row at or before each snapshot, 0-based, index into the arrays of `nodes` (not into the rows of the
  node); int64; `(n_snap,)`

### Example:
```python
import numpy as np, quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
pos, ori, i_row = qd.layout.sample_track( layout["rx"], 0, np.arange(0, 1.01, 0.1) )
```

### Notes:
- **Point drop** (one row): $p(t) = p_0 + v t \hat{d}$ with the speed $v$ of the row and the unit vector $\hat{d}$ of
  its direction (azimuth, elevation; an elevation of NaN is 0). Without a direction (NaN azimuth),
  $\hat{d} = (\cos\beta \cos\alpha, \cos\beta \sin\alpha, -\sin\beta)$ with the tilt $\beta$ and the heading $\alpha$ of
  the orientation; the bank has no effect. The orientation is constant
- **Track** (several rows): the time of row $i$ is `time`, else it follows from the speed $v_i$ of the row, $t_0 = 0$,
  $t_{i+1} = t_i + \lvert p_{i+1} - p_i \rvert / v_i$; a step of zero length with speed 0 takes no time. The position is
  interpolated linearly in time, bank and heading along the shorter way and the tilt linearly; before the first and
  after the last time, the first and the last row hold. If several rows have the same time, the later row holds at that
  time. The times in `times` need not increase. A track with neither `time` nor a speed raises an error if `times` is
  given; a moving step with speed 0 raises an error
- **Mounted antennas** (`relative = 1`): the orientation is relative to the direction of motion, and the output is
  $R_\mathrm{motion} R_\mathrm{orientation}$, with bank 0 in $R_\mathrm{motion}$. For a point drop, the motion is its
  direction, which must be given. For a track, it is the direction of the step from the row at or before the snapshot to
  the next row (the last step repeated at the end); a step of zero length takes the previous direction, at the start the
  next one that exists. The stored orientation is interpolated first, then rotated by the motion
- **Checks**: members of `nodes` with sizes that do not fit, and a `direction` on a track, raise a `ValueError`;
  the other rules of a valid layout ([layout](#layout)) are not checked

### See also:
- [generate_track](#generate_track) (creates tracks)
- [set_orientation](#set_orientation) (orientation from the motion)
- [layout](#layout) (the keys of a node dict)

---
<a id="set_antenna"></a>
## set_antenna
Set the antenna of layout nodes from the arguments of generate_antenna, a QDANT file, or by index

Also in: [C++](quadriga_lib_api_cpp.md#set_antenna) · [MATLAB](quadriga_lib_api_mex.md#set_antenna)

- Sets the antenna of Tx nodes or Rx nodes from the arguments of [generate_antenna](#generate_antenna) or from an entry of a QDANT file,
  or, with a numeric `type`, to antennas that the layout already has, by their index; [set_antenna_array](#set_antenna_array) sets it from
  an array, e.g. a measured pattern read with [qdant_read](#qdant_read)
- Without `center_freq`, the antenna applies to all bands; with `center_freq`, it is the antenna of that band
- Stores an antenna description, which [layout.csv_write](#layout.csv_write) writes as antenna columns (a QDANT file as a reference,
  without a copy)

### Usage:
```python
layout_out = quadriga_lib.layout.set_antenna( layout_in, type, args, *, rx, i_node, center_freq, \
    evaluate, strict )
```

### Inputs:
- **`layout_in`** — Layout dict, keys in [layout](#layout); its antenna lists must fit its nodes and frequencies
- **`type`** — Antenna type of [generate_antenna](#generate_antenna), str, e.g. `"3GPP"`, `"dipole"`; a QDANT file, str or path-like,
  i.e. a name ending in `.qdant` (any case), absolute or relative to the current folder; `"none"` (no antenna, for all
  bands, without `args`); or antenna entries of the layout, int or `(n,)`, 1-based as `i_antenna` of the nodes, 0 =
  generic antenna, one value for all chosen nodes or one per node in the order of `i_node`, an empty list = 0 (then
  `args` must be None and `evaluate` is not used)
- **`args`** — Dict with the arguments of [generate_antenna](#generate_antenna) as keys, with the meaning given there: `res`,
  `center_freq`, `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `device_size`, `locations`, `grip` as
  numbers, vectors or matrices in the shapes given there (`steer`: one matrix for all panels), `apply_weights` as
  bool or 0 or 1; a key that the type does not use raises an error; `pattern` is not available (an array built with it
  is set with [set_antenna_array](#set_antenna_array)); the key `center_freq` is the same as the argument; e.g.
  `{"panel": [4, 4, 1, 2], "pol": 3}`. For a QDANT file only `id`, the 1-based entry of the file (default 1). Default:
  None (none)
- **`rx`** — `False`: set the antenna of Tx nodes (`layout_in["tx"]`); `True`: of Rx nodes (`layout_in["rx"]`); default:
  `False`
- **`i_node`** — Indices of the Tx nodes or Rx nodes chosen by `rx`, 0-based; int or `(n,)`; `None`: all of them;
  default: `None`
- **`center_freq`** — Band in [Hz], positive; NaN: one antenna for all bands; with antenna entries, a band of the
  layout, which the nodes take from the given entries; default: NaN
- **`evaluate`** — `True`: generate all antennas of the layout that are not evaluated yet; `False`: none, the nodes of
  new antennas use the generic antenna until [eval_antennas](#eval_antennas) is called, except `ula` and `3GPP` arrays and antennas
  with a `grip`, which the channel functions and [attach_terminals](#attach_terminals) reject; default: `True`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Outputs:
- **`layout_out`** — The layout with the new antenna lists and `i_antenna`

### Example:
```python
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
layout = qd.layout.set_antenna( layout, "3GPP", {"panel": [4, 4, 1, 2], "pol": 3}, center_freq=3.5e9 )
layout = qd.layout.set_antenna( layout, "measured/handset.qdant", {"id": 2}, rx=True )
layout = qd.layout.set_antenna( layout, 2, rx=True, i_node=[0, 1] )
```

### Notes:
- **Bands**: with `center_freq`, only that band of the antenna of the nodes is set. A frequency that is not in
  `layout["center_freq"]` is added; the other bands of the nodes keep their antenna (nodes on the generic antenna keep
  it as an `xpol` line), and nodes that shared the old entry keep it. Until all bands of a node are set, the layout is
  not valid, and the functions that check it name the node
- **Bands set one by one**: such a node keeps one line per band, also when the lines are equal, so a band added later is
  reported as not set for it. In a layout with one band, the line of a node set for that band also covers bands added
  later
- **Antenna lists**: after the call, equal descriptions share one entry, entries are numbered in order of first use (Tx
  nodes first), and entries that no node uses are removed, so `i_antenna` of other nodes can change
- **Deferred evaluation**: an array spaced in wavelengths (`ula`, `3GPP` with several element positions) or an antenna
  with a `grip` in a layout without frequencies is generated only when a frequency is set; until then, the channel
  functions and [attach_terminals](#attach_terminals) reject its nodes. An antenna with a `grip` has one array per band, also when its
  elements are co-located
- **QDANT file**: stored as a normalised absolute path; [layout.csv_write](#layout.csv_write) writes it relative to the CSV file. The
  array is used as stored, not rescaled to the frequency of a band. A missing or unreadable file raises a
  `RuntimeError`; without evaluation, an entry that the file does not have raises an error when the antennas are
  evaluated
- **Index form**: with `center_freq`, that band of the antenna of each node becomes the band of its entry, copied as in
  the other forms; the generic antenna (0) applies to all bands only. A node listed twice in `i_node` with different
  entries raises an error. The C++ index form is an overload of `set_antenna`; here the type of `type` selects it
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged
- **Grips** (TR 38.901 clause 7.6.14.2): [set_grip](#set_grip) draws them for the terminals of a layout and sets their
  orientations; `grip` in `args` gives the chosen nodes one grip

### See also:
- [generate_antenna](#generate_antenna) (the meaning of the arguments)
- [set_grip](#set_grip) (draws UT grips)
- [qdant_read](#qdant_read) (reads the entries of a QDANT file)
- [eval_antennas](#eval_antennas) (generates antennas that are not evaluated yet)
- [layout.csv_write](#layout.csv_write) (writes the lines and exports the arrays)
- [set_antenna_array](#set_antenna_array) (sets an evaluated array)

---
<a id="set_antenna_array"></a>
## set_antenna_array
Set the antenna of layout nodes from an evaluated array

Also in: [MATLAB](quadriga_lib_api_mex.md#set_antenna_array) · Not in: C++

- Sets the antenna of Tx nodes or Rx nodes to an array, e.g. a measured pattern read with [qdant_read](#qdant_read)
- Without `center_freq`, the array applies to all bands; with `center_freq`, it is the antenna of that band
- Stores the array without description, which [layout.csv_write](#layout.csv_write) exports to a QDANT file

### Usage:
```python
layout_out = quadriga_lib.layout.set_antenna_array( layout_in, array, *, rx, i_node, center_freq, strict )
```

### Inputs:
- **`layout_in`** — Layout dict, keys in [layout](#layout); its antenna lists must fit its nodes and frequencies
- **`array`** — Valid single-frequency array, dict, keys in [arrayant](#arrayant)
- **`rx`** — `False`: set the antenna of Tx nodes (`layout_in["tx"]`); `True`: of Rx nodes (`layout_in["rx"]`);
  default: `False`
- **`i_node`** — Indices of the Tx nodes or Rx nodes chosen by `rx`, 0-based; int or `(n,)`; `None`: all of them;
  default: `None`
- **`center_freq`** — Band in [Hz], positive; NaN: one antenna for all bands; default: NaN
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`layout_out`** — The layout with the new antenna lists and `i_antenna`

### Example:
```python
import quadriga_lib as qd
layout, _, _ = qd.layout.csv_read( "tx.csv", "rx.csv" )
array, _ = qd.arrayant.qdant_read( "handset.qdant" )
layout = qd.layout.set_antenna_array( layout, array, rx=True )
```

### Notes:
- **Bands and antenna lists**: the rules of [set_antenna](#set_antenna) apply
- **Name**: this is the second form of the C++ function `set_antenna`, which takes an array; it has a name of its own
  because Python does not overload by type
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

### See also:
- [set_antenna](#set_antenna) (sets the antenna from the arguments of generate_antenna)
- [qdant_read](#qdant_read) (reads an array from a QDANT file)
- [layout.csv_write](#layout.csv_write) (exports the array to a QDANT file)

---
<a id="set_grip"></a>
## set_grip
Draw a grip for each terminal of a layout and set its 3GPP-UT antenna and orientation

Also in: [C++](quadriga_lib_api_cpp.md#set_grip) · [MATLAB](quadriga_lib_api_mex.md#set_grip)

- Draws one of the grips of TR 38.901 clause 7.6.14.2 for each terminal (the Rx nodes of one name): none, one hand,
  dual hand, or head and one hand. The antenna of its nodes becomes a `3GPP-UT` handheld with the loss of that grip
  ([generate_antenna](#generate_antenna)), and optionally its tilt and bank become those that the TR assumes for the grip
- One antenna line for all bands: all bands of a terminal have the same grip, each band the losses of its frequency

### Usage:
```python
layout_out, grip = quadriga_lib.layout.set_grip( layout_in, args, *, i_node, share, orientation, seed, strict )
```

### Inputs:
- **`layout_in`** — Layout dict, keys in [layout](#layout)
- **`args`** — Dict with the arguments of the `3GPP-UT` antenna, as in [set_antenna](#set_antenna), e.g.
  `{"locations": [1, 7, 3, 5]}`; without `grip` and `center_freq`; default: `None`
- **`i_node`** — Rx node indices, 0-based, int or `(n,)`; all nodes with the name of a given node are set;
  `None`: all; default: `None`
- **`share`** — Weights of no grip, one hand, dual hand, and head and one hand, `(4,)`, >= 0 with a positive sum,
  normalised; `None`: 0.1, 0.522, 0.261, 0.117 (Table 7.6.14.2-1: 90 % with a grip, of these 58 %, 29 %, 13 %);
  e.g. `[0, 0, 1, 0]` gives all terminals the dual-hand grip; default: `None`
- **`orientation`** — `True`: tilt and bank of the grip on all rows of the nodes, heading kept; `False`:
  orientations unchanged; default: `True`
- **`seed`** — Seed >= 0; -1 = `layout_in["seed"]` if it is set, else the system random device; default: -1
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `layout_in`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

### Outputs:
- **`layout_out`** — The layout with the new antennas and orientations
- **`grip`** — Grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand, `(n_rx_node,)`; nodes
  that the call does not set report the grip of their antenna line (of the first band), 0 if it has none

### Example:
```python
import quadriga_lib as qd
layout = qd.layout.generate_layout( "38.901_UMi", 10, [7e9], seed=1 )   # UT side non-stationarity, Table 7.8-6C
layout, grip = qd.layout.set_grip( layout, {"locations": [1, 7, 3, 5]} )
```

### Notes:
- **Orientation**: tilt (β) and bank (γ) of TR 38.901 clause 7.3 and Table 7.8-6C, which assume them for the
  calibration; the heading stays, e.g. the uniform heading of [generate_layout](#generate_layout). On a node with `relative = 1`, they
  are relative to the direction of motion

| Grip | Tilt | Bank |
| ---- | ---- | ---- |
| 0, none | 45° | 0° |
| 1, one hand | 45° | 0° |
| 2, dual hand | 0° | 45° |
| 3, head and one hand | 90° | 0° |

- **Draws**: one uniform draw per terminal from a stream of its own, seeded with the seed and the terminal name, so a
  terminal keeps its grip when others are added or left out. The grip stays the same along a track
- **Bands**: grips 1 to 3 need frequencies in the bands of TR Table 7.6.14.2-2 ([generate_antenna](#generate_antenna)); other bands
  raise an error (the message names the input `grip` of generate_antenna); grip 0 has no loss and works at any frequency. In a layout
  without frequencies, the antennas are generated when a frequency is set
- **Device**: the losses belong to the handheld of clause 7.3 (15 cm × 7 cm); another `device_size` keeps the losses of
  each location
- Replaces the antennas of the chosen terminals. Antennas and orientations are not part of the link states: call it
  before [attach_terminals](#attach_terminals) with rule `"rsrp"` and before the channel stage; existing links stay valid
- **Order**: [generate_track](#generate_track) and [set_orientation](#set_orientation) reset tilt and bank, so call set_grip after them; like
  [set_antenna](#set_antenna), it also generates the other antennas of the layout that are not evaluated yet
- **`layout_in` / `layout_out`**: the C++ in/out argument `layout` is split, so that the input stays unchanged

### See also:
- [generate_antenna](#generate_antenna) (the grip losses)
- [set_antenna](#set_antenna) (sets one antenna, also with a fixed grip)
- [set_orientation](#set_orientation) (orientation from the motion)

---
<a id="set_orientation"></a>
## set_orientation
Set the orientation of nodes from their motion, or to a given value

Also in: [C++](quadriga_lib_api_cpp.md#set_orientation) · [MATLAB](quadriga_lib_api_mex.md#set_orientation)

- Turns the antennas of tracks along their motion, e.g. for a UT held in the direction of travel, or sets all rows of
  the nodes to a fixed orientation
- `force = False`: tracks get bank 0 and the tilt and heading of the steps between their rows, plus `orientation` as an
  offset; point drops keep their orientation plus the offset
- `force = True`: every row of the nodes gets exactly `orientation`

### Usage:
```python
nodes_out = quadriga_lib.layout.set_orientation( nodes_in, *, orientation, i_node, force, strict )
```

### Inputs:
- **`nodes_in`** — The Tx nodes or the Rx nodes of a layout (`layout["tx"]` or `layout["rx"]`); dict, keys in
  [layout](#layout)
- **`orientation`** — Bank, tilt, heading in [rad], 3 finite values, `(3,)`; `None` = 0; default: None
- **`i_node`** — Node indices, 0-based; int or `(n,)`; `None` = all nodes; default: None
- **`force`** — `False`: orientation from the motion of tracks, plus `orientation` as offset; `True`: `orientation` on
  all rows; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`nodes_out`** — The nodes with the new orientations; dict

### Example:
```python
import quadriga_lib as qd
layout["rx"] = qd.layout.set_orientation( layout["rx"] )                          # The antennas look along the motion
layout["rx"] = qd.layout.set_orientation( layout["rx"], orientation=[0, 0, 0.5] )  # The same, turned by 0.5 rad
```

### Notes:
- **Tracks** (`force = False`): forward differences between the rows, the last step repeated, or for a closed track the
  step to the first row, as `qd_track.calc_orientation` of the NG library does; the angles are wrapped to [-π, π]. A
  step of zero length keeps the previous orientation, at the start the next one that exists. A vertical step has the
  tilt -90° (up) or 90° (down) and keeps the previous heading (a deliberate deviation from NG, where it is 0). A rising
  track has a negative tilt; a track that does not move keeps its orientation (plus the offset)
- **Point drops** (`force = False`): without an offset, the orientation is not touched; random orientations are not
  generated here
- **Mounted antennas**: `force = False` leaves nodes with `relative = 1` unchanged, offset included, since their
  orientation is relative to the motion, which [sample_track](#sample_track) applies at each snapshot; `force = True` sets them too
- **`nodes_in` / `nodes_out`**: the C++ in/out argument `nodes` is split, so that the input stays unchanged

### See also:
- [generate_track](#generate_track) (creates tracks with this orientation)
- [sample_track](#sample_track) (applies the motion to mounted antennas)

---

<a id="sec-site-specific-simulation-tools"></a>
# Site-specific simulation tools

---
<a id="calc_diffraction_gain"></a>
## calc_diffraction_gain
Calculate diffraction gain for multiple TX-RX pairs using a 3D triangular mesh

Also in: [C++](quadriga_lib_api_cpp.md#calc_diffraction_gain) · [MATLAB](quadriga_lib_api_mex.md#calc_diffraction_gain)

- Estimates diffraction gain by evaluating Fresnel ellipsoid obstruction; each TX-RX path is divided
  into `n_path` elliptic-arc paths (controlled by `lod`), each approximated by `n_seg` line segments
- Segment attenuation is combined via weighted summation calibrated to 2D UTD coefficients,
  generalized to arbitrary 3D shapes
- Optional sub-mesh indexing (see [triangle_mesh_segmentation](#triangle_mesh_segmentation)) accelerates computation by skipping
  triangles whose bounding box does not intersect the TX-RX path
- The material model and its columns: [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md); the CSV format
  of the material table: [Data Formats](formats.md)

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
  distance, matching the `path_length` used by [qrt_file_read](#qrt_file_read) for a
  transmission-only path. EM mode: `32.45 + 20*log10(f_GHz) + 20*log10(d_m)` dB; scalar mode:
  `20*log10(d_m) + alpha(f)*d_m` dB, with `alpha` from ISO 9613-1 at T = 20 °C, RH = 50 %, p = 1 atm.;
  default: `False`
- **`apply_phase`** — If `True`, multiplies `polmat` by the propagation phase `exp(-j*2*pi*d/lambda)`
  using the same direct TX-RX distance. The wavelength follows from `center_freq` and the medium
  wave speed (speed of light in EM mode, speed of sound in scalar mode). The term has unit magnitude,
  so `polmat` stays normalized. This is the phase [channel.spherical](#channel.spherical) would otherwise add from
  `path_length`; default: `False`

### Outputs:
- **`gain`** — Diffraction gain per TX-RX pair, linear power scale; `(n_pos,)`. Relative to FSPL by
  default (bounded by 0 and 1), absolute propagation gain when `apply_fspl = True`
- **`polmat`** — Normalized polarization transfer matrix: the amplitude carries no path gain (max column
  power is 1), only the relative polarization coupling and phase; `gain` holds the power. EM mode:
  interleaved complex, column-major `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]` with labels `<rx><tx>`:
  rows 0-1 = (V rx, V tx), rows 2-3 = (H rx, V tx), rows 4-5 = (V rx, H tx), rows 6-7 = (H rx, H tx), the row
  order of `polmat` in [channel.spherical](#channel.spherical), `(8, n_pos)`; scalar
  mode: scalar pressure coefficient `[Re Im]`, `(2, n_pos)`
- **`coord`** — Diffracted path coordinates excluding endpoints; `(3, n_seg-1, n_pos)` with `n_seg` from `lod`
  (e.g. `(3, 2, n_pos)` for lod 2, `(3, 9, n_pos)` for lod 7, `(3, 0, n_pos)` for lod 0)

### See also:
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (generates `sub_mesh_ind`)
- [obj_file_read](#obj_file_read) (defines the material format)
- [qrt_file_read](#qrt_file_read) (same path-loss model, used by `apply_fspl`)
- [channel.spherical](#channel.spherical) (applies the same propagation phase as `apply_phase`)

---
<a id="cube"></a>
## cube
Construct a triangulated cube mesh

Also in: [C++](quadriga_lib_api_cpp.md#cube) · [MATLAB](quadriga_lib_api_mex.md#cube)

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

Also in: [C++](quadriga_lib_api_cpp.md#generate_diffraction_paths) · [MATLAB](quadriga_lib_api_mex.md#generate_diffraction_paths)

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

Also in: [C++](quadriga_lib_api_cpp.md#icosphere) · [MATLAB](quadriga_lib_api_mex.md#icosphere)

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

Also in: [C++](quadriga_lib_api_cpp.md#mesh_check) · Not in: MATLAB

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

Also in: [C++](quadriga_lib_api_cpp.md#mitsuba_xml_file_write) · [MATLAB](quadriga_lib_api_mex.md#mitsuba_xml_file_write)

- The XML file can be loaded by NVIDIA Sionna RT
- Creates a subdirectory `<stem>_meshes/` next to the XML file and writes one binary PLY file per object into it;
  both the XML and the mesh folder must be distributable together; the XML refers to each PLY file by its path
  relative to the XML file (`<stem>_meshes/<object>.ply`)
- An object whose faces use more than one material is split into one object per material, named
  `<obj_name>_<mtl_name>`
- The material model and its columns: [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md); the CSV format
  of the material table: [Data Formats](formats.md)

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

Also in: [C++](quadriga_lib_api_cpp.md#obj_file_read) · [MATLAB](quadriga_lib_api_mex.md#obj_file_read)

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
  of the material table: [Data Formats](formats.md)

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

Also in: [C++](quadriga_lib_api_cpp.md#obj_file_write) · [MATLAB](quadriga_lib_api_mex.md#obj_file_write)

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
  of the material table: [Data Formats](formats.md)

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

Also in: [C++](quadriga_lib_api_cpp.md#plane) · [MATLAB](quadriga_lib_api_mex.md#plane)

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

Also in: [C++](quadriga_lib_api_cpp.md#point_cloud_aabb) · [MATLAB](quadriga_lib_api_mex.md#point_cloud_aabb)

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

Also in: [C++](quadriga_lib_api_cpp.md#point_cloud_segmentation) · [MATLAB](quadriga_lib_api_mex.md#point_cloud_segmentation)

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

Also in: [C++](quadriga_lib_api_cpp.md#point_inside_mesh) · [MATLAB](quadriga_lib_api_mex.md#point_inside_mesh)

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

Also in: [C++](quadriga_lib_api_cpp.md#ray_point_intersect) · [MATLAB](quadriga_lib_api_mex.md#ray_point_intersect)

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

Also in: [C++](quadriga_lib_api_cpp.md#ray_triangle_intersect) · [MATLAB](quadriga_lib_api_mex.md#ray_triangle_intersect)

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

Also in: [C++](quadriga_lib_api_cpp.md#subdivide_triangles) · [MATLAB](quadriga_lib_api_mex.md#subdivide_triangles)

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

Also in: [C++](quadriga_lib_api_cpp.md#triangle_mesh_aabb) · [MATLAB](quadriga_lib_api_mex.md#triangle_mesh_aabb)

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

Also in: [C++](quadriga_lib_api_cpp.md#triangle_mesh_segmentation) · [MATLAB](quadriga_lib_api_mex.md#triangle_mesh_segmentation)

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

Also in: [C++](quadriga_lib_api_cpp.md#write_png) · [MATLAB](quadriga_lib_api_mex.md#write_png)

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

---

<a id="sec-sum-of-sinusoids-random-number-generator"></a>
# Sum-of-sinusoids random number generator

These functions generate **spatially correlated random numbers**: values that are random, but similar at
nearby positions. Two positions that are much closer than the *decorrelation distance* get almost the same
value, two positions that are far apart get uncorrelated values (see the presets below for the limit of one
realisation). The decorrelation distance is the distance
at which the correlation has fallen to `exp(-1)`, about 0.37. Typical uses are shadow fading maps and the
spatially consistent parameters of the 3GPP TR 38.901 channel model.

The values are a sum of sinusoids, `s(x) = sqrt(2/N) · sum_n cos( 2·pi · f_n·x + phi_n )`. The frequencies
`f_n` set how the correlation falls with the distance, i.e. the autocorrelation function (ACF). The random
phases `phi_n` select one realisation of the random field. The generator needs no map and no grid:
positions can be anywhere, in 1, 2 or 3 dimensions, and the same frequencies and phases always give the
same field.

The functions are in the submodule `quadriga_lib.sos`: [sos.val](#sos.val) is called as `quadriga_lib.sos.val`. In the
examples, `np` is numpy.

**Quick start**\
[sos.randn](#sos.randn) sets up the generators, draws the phases and returns the values in one call. [sos.rand](#sos.rand)
and [sos.randi](#sos.randi) do the same for Uniform and integer values.

```python
# 1000 positions; one row per position, columns are (x, y, z) in meters
pos = np.random.default_rng(0).random((1000, 3)) * 100

# One independent generator per decorrelation distance: 10 m and 50 m
dist_decorr = [10, 50]

# Normal distributed values with zero mean and unit variance, shape (1000, 2)
val = quadriga_lib.sos.randn(dist_decorr, pos, seed=42)

# Uniform values between 0 and 1, and integers from 1 to 6
uni = quadriga_lib.sos.rand(dist_decorr, pos, seed=42)
dice = quadriga_lib.sos.randi(dist_decorr, pos, 6, seed=42)
```

The argument `seed` is the seed. With the same seed, decorrelation distances and preset, a later call returns the same
field, also at other positions. Without a seed every call gives a new field. The functions have their own
random stream; the random state of numpy has no effect on them.

A seed selects a set of phases and a rotation, not a field. Calls with the same seed but another decorrelation
distance or another preset return related fields: they are equal at the coordinate origin and correlated around it.
Quantities that must be independent of each other, such as shadow fading and delay spread, therefore need
different seeds, or one call with one entry of `dist_decorr` per quantity: the generators of one call are
independent.\
**Keeping a generator**\
A generator is the frequencies from [sos.preset](#sos.preset), turned by the rotation from [sos.init](#sos.init), and the phases from
[sos.init](#sos.init).
[sos.val](#sos.val) evaluates them. Each column of the phase array is one independent generator. Evaluating many
generators in one call is much cheaper than one call per generator, because the sines and cosines of the
positions are shared: 20 generators take less than twice as long as one.

```python
# Frequencies of a predefined generator for a decorrelation distance of 10 m
spatial_freq, acf, dist = quadriga_lib.sos.preset("Comb256", 10)

# Phases of 20 generators, each column one independent random field, and the rotation of the frequencies
phase, rotation = quadriga_lib.sos.init(spatial_freq.shape[0], 20, seed=42, rotate=True)
spatial_freq = spatial_freq @ rotation.T

# Values of all 20 generators at the positions, shape (1000, 20)
val_all = quadriga_lib.sos.val(spatial_freq, phase, pos)

# The same fields at other positions, at any later time
pos_new = pos + 2.5
val_new = quadriga_lib.sos.val(spatial_freq, phase, pos_new)

# Uniform distributed output
val_uni = quadriga_lib.sos.val(spatial_freq, phase, pos, uniform=True)

# Map on a regular grid, shape (n_y, n_x, 1, 20); the first generator is saved as an image
x = np.arange(0, 250.5, 0.5)
y = np.arange(0, 100.5, 0.5)
grid = quadriga_lib.sos.map(spatial_freq, phase, x, y)
quadriga_lib.tools.write_png("map.png", grid[:, :, 0, 0])
```

- **Positions:** one row per position, `(n_pos, 3)`. Results have one row per position and one column per
  generator, `(n_pos, n_gen)`. A one-dimensional array is one coordinate per position: `[x, y, z]` is three
  positions on the x-axis; one position is a two-dimensional array with one row.
- **Presets:** `Exp`, `Gauss` and `Comb`, each with 128, 256, 512 or 1024 sinusoids, e.g. `"Exp512"`. `Exp`
  is the exponential ACF `exp(-d/d0)`, `Gauss` is `exp(-(d/d0)^2)`, and `Comb` follows `Gauss` up to the
  decorrelation distance `d0` and `Exp` beyond it. Each doubling of the number of sinusoids doubles the
  computing time and lowers the error of the ACF by 3 to 4 dB: [sos.calc_mse](#sos.calc_mse) reports 28, 31, 34 and
  38 dB for `Exp128` to `Exp1024` and 31, 35, 39 and 42 dB for `Comb128` to `Comb1024`. `"Comb256"` is a
  good default; take a larger table if the shape of the ACF matters, a smaller one if speed does.
- **Far apart:** the errors above cover the fitted range, up to 5 decorrelation distances. Beyond it, the ACF of
  one realisation does not fall to zero but keeps a residual of rms `1/sqrt(2·n_coeff)`, 0.044 for 256 sinusoids.
  With fixed frequencies it is the same in every realisation. The rotation of [sos.init](#sos.init), new for each seed,
  turns it into a random residual that averages out over realisations; [sos.randn](#sos.randn), [sos.rand](#sos.rand),
  [sos.randi](#sos.randi) and the layout functions use it, [gbsm.init](#gbsm.init) returns it on request.
- **Both ends mobile:** if a value belongs to a link between two moving devices, pass both positions.
  The value then changes smoothly when either device moves, keeps the correlation of one device while the
  other stays, and does not change when the two ends swap.

```python
# Positions of the two ends of 1000 links; one value per link and generator, shape (1000, 20)
pos_tx = pos
pos_rx = np.random.default_rng(1).random((1000, 3)) * 100
val_link = quadriga_lib.sos.val(spatial_freq, phase, pos_tx, pos_rx)
```

- **Mean over an area:** the values at positions that lie within a few decorrelation distances of each
  other are similar, so their average is not zero for a single realisation. This is how a correlated
  field behaves. [sos.remove_bias](#sos.remove_bias) can force the average to zero if an application needs it. This
  removes variance: for 200 positions in a square with an edge of 20 decorrelation distances 2.5 %, for
  an edge of 5 decorrelation distances 14 %, for 2 already 44 %. It is meant for positions that spread
  over many decorrelation distances.
- **Coordinates:** use local coordinates. The argument `f_n·x` of a sinusoid is computed in double
  precision and is known to about 1e-16 of its size, so the values lose accuracy with the distance from
  the origin counted in wavelengths. Up to 1e9 wavelengths (more than 1e9 m for a decorrelation distance
  of 10 m) the results stay within the tolerance stated in [sos.val](#sos.val).
- **Threads and memory:** the functions that take noticeable time use the OpenMP threads of the process,
  except [sos.generate](#sos.generate), which runs on one thread. No result depends on the number of threads,
  except the last digits of the errors of [sos.calc_mse](#sos.calc_mse).
  [sos.val](#sos.val) computes in its output: it needs no further memory of that size for one device and one more
  array of that size for two reciprocal devices.

**Own autocorrelation functions**\
[sos.generate](#sos.generate) finds the frequencies for any ACF that is given as a table over the distance, and
[sos.calc_mse](#sos.calc_mse) reports how well the result fits. The table should reach to about 5 decorrelation
distances.

```python
# Target ACF from 0 to 5 decorrelation distances, here a Gaussian shape with 5 m
dist_own = np.arange(200) * 0.125
acf_own = np.exp(-np.square(dist_own / 5))

# 256 sinusoids in 3-D, 300 test directions, wavelengths up to 20 decorrelation distances (100 m)
freq_own, ase, test_dir = quadriga_lib.sos.generate(acf_own, dist_own, 256, n_dir=300, spatial_freq_min=0.01, seed=1)

# Approximation error in dB, larger is better; about 35 dB for this example
mse_dB, mse_core_dB, mse_all_dB, acf_tail, test_dir = quadriga_lib.sos.calc_mse(freq_own, acf_own, dist_own)
```

The result is used like a preset: draw phases with [sos.init](#sos.init) and evaluate with [sos.val](#sos.val). To
change the decorrelation distance afterwards, divide the frequencies and multiply the distances by the
same factor.

**Reference**\
S. Jaeckel, L. Raschkowski, F. Burkhardt, L. Thiele; "Efficient Sum-of-Sinusoids-Based Spatial Consistency
for the 3GPP New-Radio Channel Model"; 2018 IEEE Globecom Workshops (GC Wkshps); 2018; Available:
[IEEE Xplore](https://ieeexplore.ieee.org/document/8644265) (Original version),
[PDF version](http://quadriga-lib.org/publications/2018_sum_of_sinusoids.pdf),
[Markdown version](http://quadriga-lib.org/publications/2018_sum_of_sinusoids.md)

---
<a id="sos.acf_2d"></a>
## sos.acf_2d
Target ACF on a 2-D grid

Also in: [C++](quadriga_lib_api_cpp.md#sos_acf_2d) · [MATLAB](quadriga_lib_api_mex.md#sos_acf_2d)

- Evaluates a rotationally symmetric autocorrelation function (ACF), given as a table over the
  distance, on a square grid
- Grid axis: from `-2·Dmax` to `2·Dmax` with the spacing of `dist`, where `Dmax` is the last sample
  point; `n_grid = 4·n_acf - 3`, the center is at index `2·n_acf - 2`
- Linear interpolation of the table at the radial distance; 0 at radial distances above `Dmax`
- The result is the reference for [sos.acf_approx](#sos.acf_approx)
- Equally spaced means that every sample point lies within 1e-4 of the step from its place on
  the regular axis

### Usage:
```python
acf_2d, dist_2d = quadriga_lib.sos.acf_2d( acf, dist )
```

### Inputs:
- **`acf`** — Target ACF; at least 2 elements; `(n_acf,)`
- **`dist`** — Sample points of the ACF; must start at 0, be equally spaced and finite; `(n_acf,)`

### Outputs:
- **`acf_2d`** — ACF on the grid; `(n_grid, n_grid)`
- **`dist_2d`** — Grid axis; `(n_grid,)`

### See also:
- [sos.acf_approx](#sos.acf_approx) (ACF produced by a set of sinusoids on the same grid)
- [sos.calc_mse](#sos.calc_mse) (difference between the two)

---
<a id="sos.acf_approx"></a>
## sos.acf_approx
ACF produced by a set of sinusoids

Also in: [C++](quadriga_lib_api_cpp.md#sos_acf_approx) · [MATLAB](quadriga_lib_api_mex.md#sos_acf_approx)

- Autocorrelation function (ACF) of the values of [sos.val](#sos.val) over uniformly random phases:
  `R(dx) = (1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`
- Evaluated on the grid axis of [sos.acf_2d](#sos.acf_2d): from `-2·Dmax` to `2·Dmax` with the spacing of
  `dist`, `n_grid = 4·n_acf - 3`
- The output is always 3-dimensional
- `n_dim = 1`: along the axis; `(n_grid, 1, 1)`
- `n_dim = 2`: on the x-y plane; `(n_grid, n_grid, 1)`; element `[iy, ix, 0]`
- `n_dim = 3`: on the x-y, x-z and y-z plane (index 0, 1, 2 of the last axis); `(n_grid, n_grid, 3)`;
  the row index belongs to the second axis of the plane, the column index to the first
- Only the sample points `dist` are used, not the ACF values
- `R(-dx) = R(dx)`: each plane is point-symmetric about its center, exactly
- Equally spaced has the meaning given in [sos.acf_2d](#sos.acf_2d)

### Usage:
```python
acf_approx, dist_2d = quadriga_lib.sos.acf_approx( spatial_freq, dist )
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_coeff, n_dim)`
- **`dist`** — Sample points of the ACF; must start at 0, be equally spaced and finite; at least
  2 elements; `(n_acf,)`

### Outputs:
- **`acf_approx`** — Approximated ACF; shape depends on `n_dim`, see above
- **`dist_2d`** — Grid axis; `(n_grid,)`

### See also:
- [sos.acf_2d](#sos.acf_2d) (target ACF on the same grid)
- [sos.calc_mse](#sos.calc_mse) (difference between the two)

---
<a id="sos.acf_estimate"></a>
## sos.acf_estimate
Monte-Carlo estimate of the ACF of one generator

Also in: [C++](quadriga_lib_api_cpp.md#sos_acf_estimate) · [MATLAB](quadriga_lib_api_mex.md#sos_acf_estimate)

- Estimates the autocorrelation function (ACF) of one realisation of a generator from its values at
  random positions
- Draws `2·n_pos` positions, uniformly in a cube with half edge `0.4·max(bins)` around the origin,
  evaluates the generator there, and for each distance bin computes the mean of the product of the
  two values of all position pairs whose distance falls into the bin. This uses the zero mean and
  unit variance of the generator, so the estimate is not limited to [-1, 1]
- Positions: an array `(2·n_pos, 3)` is filled column by column (all x, then all y, then all z)
  with `( 2·u - 1 ) · 0.4·max(bins)`, where `u` comes from the random stream described in
  [sos.init](#sos.init)
- Bin `n` covers the distances from the midpoint between `bins[n-1]` and `bins[n]` (excluded) to
  the midpoint between `bins[n]` and `bins[n+1]` (included). The first bin starts at 1e-5 m, the
  last bin ends half a mean bin spacing above `bins[-1]`
- Bins with fewer than 6 pairs return NaN in `acf_est` and `dist_est`; `acf_est_dual` applies the limit to its own pairs
- `acf_est_dual`: the same for two devices, reciprocal as in [sos.val](#sos.val). The first `n_pos` positions are the
  first device, the second `n_pos` positions the second device, and the value of a link is [sos.val](#sos.val) with both
  positions. Two links form a pair if the distances between their first devices and between their second devices
  fall into the same bin; for the two-device generator of [sos.val](#sos.val) the estimate approximates the square of
  the ACF
- The estimate describes one realisation and scatters around the ACF of the sinusoids, by about 0.25
  at one decorrelation distance when `max(bins)` is 5 decorrelation distances; the mean over many
  realisations (phases) approaches that ACF
- Run time grows with `n_pos^2`; the result does not depend on the number of threads

### Usage:
```python
acf_est, dist_est, acf_est_dual = quadriga_lib.sos.acf_estimate( spatial_freq, phase, bins, n_pos, \
    *, seed )
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies; `(n_coeff, 3)`
- **`phase`** — Phases of the generator; `(n_coeff,)` or `(n_coeff, 1)`
- **`bins`** — Bin centers; must be >= 0, increase strictly and be finite; at least 2
  elements; `(n_bin,)`
- **`n_pos`** — Number of random positions per device; `int`; must be > 1
- **`seed`** — Seed for the positions; `int`; must be >= -1; -1 seeds from the system random device;
  default: -1

### Outputs:
- **`acf_est`** — Estimated ACF; `(n_bin,)`
- **`dist_est`** — Mean distance of the pairs in each bin; `(n_bin,)`
- **`acf_est_dual`** — Estimated ACF for two devices; `(n_bin,)`

### See also:
- [sos.acf_approx](#sos.acf_approx) (ACF of the sinusoids in closed form)
- [sos.val](#sos.val) (evaluation of the generator)

---
<a id="sos.acfi"></a>
## sos.acfi
Target ACF at given distances

Also in: [C++](quadriga_lib_api_cpp.md#sos_acfi) · [MATLAB](quadriga_lib_api_mex.md#sos_acfi)

- Linear interpolation of the autocorrelation function (ACF) given as a table
- Distances beyond the last sample point return the last value of the table

### Usage:
```python
val = quadriga_lib.sos.acfi( acf, dist, d )
```

### Inputs:
- **`acf`** — Target ACF; at least 2 elements; `(n_acf,)`
- **`dist`** — Sample points of the ACF; must start at 0, increase strictly and be finite; `(n_acf,)`
- **`d`** — Distances; must be >= 0; `(n_d,)`

### Output:
- **`val`** — ACF at the distances `d`; `(n_d,)`

### See also:
- [sos.preset](#sos.preset) (ACF tables of the predefined models)

---
<a id="sos.calc_mse"></a>
## sos.calc_mse
Approximation error of the ACF of a set of sinusoids

Also in: [C++](quadriga_lib_api_cpp.md#sos_calc_mse) · [MATLAB](quadriga_lib_api_mex.md#sos_calc_mse)

- Compares the autocorrelation function (ACF) produced by the sinusoids,
  `R(dx) = (1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`, with the target ACF
- All errors are returned as `-10·log10( mean squared error )`; larger is better
- `mse_dB`: error along the test directions on the sample points `dist`. `n_dim = 1`: one direction;
  `n_dim = 2`: `n_dir` directions equally spaced on the half circle, azimuth `pi · i / n_dir`;
  `n_dim = 3`: `n_dir` directions on a spiral (Fibonacci) lattice on the upper hemisphere,
  `sin(elevation) = ( i + 0.5 ) / n_dir`, azimuth `i · pi · ( 3 - sqrt(5) )`, with `i` counted
  from 0. A direction and its opposite give the same ACF
- `mse_core_dB`: error on the grid of [sos.acf_approx](#sos.acf_approx) against [sos.acf_2d](#sos.acf_2d), for the grid points
  within a radius of `n_acf` grid steps around the center; for `n_dim = 3` the mean squared error
  is averaged over the three planes
- `mse_all_dB`: same on the complete grid, which extends to `2·Dmax` and has a target of 0 beyond
  `Dmax`
- For `n_dim = 1`, `mse_core_dB` is evaluated on the sample points `dist`, `mse_all_dB` on the axis from
  `-2·Dmax` to `2·Dmax`, and `mse_dB` equals `mse_core_dB`
- `acf_tail`: approximated ACF, averaged over the test directions, at 2, 4, 10 and 20 times `Dmax`.
  The target is 0 there; sinusoids with a frequency near zero show up as a plateau of height
  `n_low / n_coeff`, which adds a constant offset to all values of a large area
- All outputs are always computed, including the 2-D grids behind `mse_core_dB` and `mse_all_dB`
- A perfect fit has a mean squared error of 0 and is returned as `inf`; this happens for a target
  that the sinusoids reproduce exactly at all sample points
- Equally spaced has the meaning given in [sos.acf_2d](#sos.acf_2d)

### Usage:
```python
mse_dB, mse_core_dB, mse_all_dB, acf_tail, test_dir = quadriga_lib.sos.calc_mse( spatial_freq, acf, \
    dist, *, n_dir )
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_coeff, n_dim)`
- **`acf`** — Target ACF; at least 2 elements; `(n_acf,)`
- **`dist`** — Sample points of the ACF; must start at 0, be equally spaced and finite; `(n_acf,)`
- **`n_dir`** — Number of test directions; `int`; must be > 0; ignored for `n_dim = 1`; default: 10

### Outputs:
- **`mse_dB`** — Error along the test directions in [dB]; `float`
- **`mse_core_dB`** — Error within the core radius in [dB]; `float`
- **`mse_all_dB`** — Error on the complete grid in [dB]; `float`
- **`acf_tail`** — Approximated ACF beyond the fitted range; `(4,)`
- **`test_dir`** — Test directions; `(n_dir, 2)` with columns `(azimuth, elevation)` for
  `n_dim = 3`; `(n_dir, 1)` with the azimuth for `n_dim = 2`; empty `(0, 0)` for `n_dim = 1`

### See also:
- [sos.generate](#sos.generate) (finds the frequencies; minimises the error returned here, in 1-D plus a tail term)
- [sos.acf_approx](#sos.acf_approx), [sos.acf_2d](#sos.acf_2d) (the two grids that are compared)

---
<a id="sos.generate"></a>
## sos.generate
Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF

Also in: [C++](quadriga_lib_api_cpp.md#sos_generate) · [MATLAB](quadriga_lib_api_mex.md#sos_generate)

- Searches `n_coeff` frequencies such that the autocorrelation function (ACF) of the sinusoids,
  `R(dx) = (1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`, approximates the target ACF in all directions
- Each sinusoid has a fixed direction and a signed frequency along it. `n_dim = 1`: no direction;
  `n_dim = 2`: directions on the half circle; `n_dim = 3`: directions on the upper hemisphere.
  `uniform_smp = True` places them regularly (equally spaced azimuth, spiral lattice, as the test
  directions of [sos.calc_mse](#sos.calc_mse)), `False` draws them at random
- Iteration: in each pass every sinusoid is re-fitted once. Its frequency is chosen to fit the
  residual between the target and the contribution of all other sinusoids along its own direction:
  coarse search over a grid with a spacing of `0.1 / max(dist)`, then a step refinement; with the
  tail term (see below), a second refinement starts at the current frequency. The new frequency is
  kept only if the cost decreases, i.e. the mean squared error over the test directions plus the
  tail term. The iteration stops after a pass that changes nothing or lowers the cost by less than
  a factor of 1e-6 (1e-3 with the tail term), or after 1000 passes
- `random_init = True` starts from uniformly random frequencies; `False` builds the set up
  sinusoid by sinusoid in the first pass
- Sinusoids with nearly the same frequency look alike inside the range of `dist`, but add up beyond
  it, and the values stay correlated there (see `acf_tail` of [sos.calc_mse](#sos.calc_mse))
- `n_dim = 1`: the tail term `tail_weight · mean( R(dx)^2 )`, with `dx` from `max(dist)` to
  `50·max(dist)`, lets the ACF fall to an rms of about `1/sqrt( 2·n_coeff )`. Set
  `tail_weight = 0` for targets that stay correlated beyond the range, e.g. periodic ones or ones
  with a constant part. `spatial_freq_min` does not help here: sinusoids can collect at
  this limit
- The tail term increases the error inside the range, with the largest relative increase for smooth
  targets such as Gaussian or Bessel (Jakes) ACFs. A smaller `tail_weight` usually reduces this
  increase, but leaves more correlation beyond the range
- `n_dim = 2, 3`: sinusoids with a frequency near zero keep the ACF above zero at all larger
  distances. To prevent this, set `spatial_freq_min`; the tables of [sos.preset](#sos.preset) use `0.05 / d`
  with the decorrelation distance `d`
- `spatial_freq_min` and `spatial_freq_max` limit the magnitude of the frequency along the direction of each
  sinusoid; by default there is no lower limit, and the upper limit is `15 / max(dist)`
- The search grid has `( spatial_freq_max - spatial_freq_min ) · max(dist) / 0.1 + 1` points, and its cosines are
  stored for all sample points. It must not have more than 100000 points (the default has 151),
  which limits `spatial_freq_max - spatial_freq_min` to less than `10000 / max(dist)`
- The function runs on one thread
- Use enough test directions: with few (e.g. 10) the result fits those directions and is worse
  in others; the predefined tables of [sos.preset](#sos.preset) were made with 300
- A seed >= 0 makes the result repeatable on one platform. The search takes accept/reject
  decisions, so a difference in the last bit of the input or of the math library can lead to
  another table of equivalent quality

### Usage:
```python
spatial_freq, ase, test_dir = quadriga_lib.sos.generate( acf, dist, n_coeff, n_dim, *, uniform_smp, \
    n_dir, random_init, spatial_freq_min, spatial_freq_max, tail_weight, seed )
```

### Inputs:
- **`acf`** — Target ACF; at least 2 elements; `(n_acf,)`
- **`dist`** — Sample points of the ACF; must start at 0, increase strictly and be finite; `(n_acf,)`
- **`n_coeff`** — Number of sinusoids; `int`; must be > 0
- **`n_dim`** — Number of dimensions; `int`; 1, 2 or 3; default: 3
- **`uniform_smp`** — Regular (`True`) or random (`False`) directions of the sinusoids;
  default: `True`
- **`n_dir`** — Number of test directions; `int`; must be > 0; ignored for `n_dim = 1`; default: 10
- **`random_init`** — Start from random frequencies (`True`) or build up sinusoid by sinusoid
  (`False`); default: `True`
- **`spatial_freq_min`** — Lower limit of the frequency magnitude; must be >= 0; 0 = none;
  default: 0.0
- **`spatial_freq_max`** — Upper limit of the frequency magnitude; NaN or <= 0: default `15 / max(dist)`;
  must be larger than `spatial_freq_min`; limited by the size of the search grid, see above;
  default: NaN
- **`tail_weight`** — Weight of the tail term; must be finite and >= 0; 0 = off; only used for
  `n_dim = 1`; default: 0.1
- **`seed`** — Seed; `int`; must be >= -1; -1 seeds from the system random device; default: -1

### Outputs:
- **`spatial_freq`** — Spatial frequencies; `(n_coeff, n_dim)`
- **`ase`** — Mean squared error over the test directions after each pass, linear scale; does not
  include the tail term and may rise between passes when that is used; `(n_pass,)`
- **`test_dir`** — Test directions; `(n_dir, 2)` with columns `(azimuth, elevation)` for
  `n_dim = 3`; `(n_dir, 1)` with the azimuth for `n_dim = 2`; empty `(0, 0)` for `n_dim = 1`

### See also:
- [sos.calc_mse](#sos.calc_mse) (error of a frequency table)
- [sos.preset](#sos.preset) (precomputed tables)

---
<a id="sos.init"></a>
## sos.init
Draw random phases and a random rotation for a set of sum-of-sinusoids generators

Also in: [C++](quadriga_lib_api_cpp.md#sos_init) · [MATLAB](quadriga_lib_api_mex.md#sos_init)

- Each column of `phase` is one realisation of the random field of a generator; see [sos.val](#sos.val)
- Phases are uniform in the interval from -pi (included) to pi (excluded)
- Random stream: 64-bit Mersenne Twister (`std::mt19937_64`) seeded with `seed`; each value is
  `2·pi · ( u - 0.5 )`, where `u` is the upper 53 bits of one generator output divided by 2^53.
  A seed >= 0 gives the same phases on all platforms; the random state of numpy is not used
- The matrix is filled column by column from one stream: for the same seed, column `g` does not
  depend on `n_gen`
- `rotation` (`rotate = True`): a random rotation, uniformly distributed over all rotations, for the frequency
  table of the generators (`spatial_freq @ rotation.T` for [sos.val](#sos.val)); drawn from a stream of its own, so the
  phases do not depend on it. With fixed frequencies the ACF of one realisation keeps a residual of rms
  `1/sqrt(2·n_coeff)` beyond the fitted range, the same in every realisation; with a new rotation per realisation
  it averages out
- A seed stands for a set of phases and a rotation. Generators that use them with different
  frequencies (another decorrelation distance or preset) produce related fields, which are equal
  at the coordinate origin and correlated around it; draw independent quantities as columns of
  one call or with different seeds

### Usage:
```python
phase = quadriga_lib.sos.init( n_coeff, n_gen, *, seed )
phase, rotation = quadriga_lib.sos.init( n_coeff, n_gen, *, seed, rotate=True )
```

### Inputs:
- **`n_coeff`** — Number of sinusoids; `int`; must be > 0
- **`n_gen`** — Number of generators; `int`; must be > 0
- **`seed`** — Seed of the random streams; `int`; must be >= -1; -1 seeds from the system random
  device and gives different values on each call; default: -1
- **`rotate`** — `True`: also return the rotation; default: False

### Outputs:
- **`phase`** — Phases; `(n_coeff, n_gen)`
- **`rotation`** — Rotation matrix of the frequency set, `rotate = True` only; `(3, 3)`

### See also:
- [sos.val](#sos.val) (evaluates the generators)
- [sos.preset](#sos.preset) (frequencies that belong to the phases)

---
<a id="sos.map"></a>
## sos.map
Spatially correlated random values on a regular grid

Also in: [C++](quadriga_lib_api_cpp.md#sos_map) · [MATLAB](quadriga_lib_api_mex.md#sos_map)

- Evaluates the generators of [sos.val](#sos.val) for one device at all combinations of the grid vectors
- Output in meshgrid order: element `[iy, ix, iz, g]` belongs to the position
  `(x[ix], y[iy], z[iz])` and to generator `g`, i.e. column `g` of `phase`
- The number of grid vectors given must not exceed the number of columns of `spatial_freq`; a `y` or `z`
  that is `None` or empty means a single sample at 0 on that axis
- `z` can be given without `y` if `spatial_freq` has 3 columns
- The values are those of [sos.val](#sos.val) at the grid points, bit for bit; kernels, accuracy and the
  Uniform mapping are described there

### Usage:
```python
map = quadriga_lib.sos.map( spatial_freq, phase, x, y, z, *, uniform, use_kernel )
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_coeff, n_dim)`
- **`phase`** — Phases; one column per generator; `(n_coeff, n_gen)`
- **`x`** — Grid points on the x-axis; `(nx,)`
- **`y`** — Grid points on the y-axis; requires `n_dim >= 2`; `None` = one sample at 0, `ny = 1`;
  `(ny,)`; default: `None`
- **`z`** — Grid points on the z-axis; requires `n_dim = 3`; `None` = one sample at 0, `nz = 1`;
  `(nz,)`; default: `None`
- **`uniform`** — Output distribution: `False` = Normal(0,1), `True` = Uniform between 0 and 1;
  default: `False`
- **`use_kernel`** — Compute kernel: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2 (throws if
  unavailable); `int`; default: 0

### Output:
- **`map`** — Values; `(ny, nx, nz, n_gen)`

### See also:
- [sos.val](#sos.val) (evaluation at arbitrary positions, two devices)

---
<a id="sos.preset"></a>
## sos.preset
Spatial frequencies and ACF of a predefined sum-of-sinusoids generator

Also in: [C++](quadriga_lib_api_cpp.md#sos_preset) · [MATLAB](quadriga_lib_api_mex.md#sos_preset)

- Returns a precomputed frequency table for [sos.val](#sos.val) together with the autocorrelation
  function (ACF) it was fitted to
- Presets: "Exp128", "Exp256", "Exp512", "Exp1024", "Gauss128", "Gauss256", "Gauss512",
  "Gauss1024", "Comb128", "Comb256", "Comb512", "Comb1024". The number is the number of
  sinusoids, `n_coeff`. The name is matched exactly, including upper and lower case
- ACF types, with the distance `D` and the decorrelation distance `d`: `Exp`: `R = exp( -D/d )`;
  `Gauss`: `R = exp( -(D/d)^2 )`; `Comb`: `Gauss` for `D <= d`, `Exp` beyond.
  All three have `R(d) = exp(-1)`
- The sinusoids reach this ACF only approximately: at `D = d` their direction-averaged ACF is
  0.39 to 0.41 instead of `exp(-1)` = 0.37 for the Comb tables and Exp128, so it falls to `exp(-1)`
  about 5 to 8 % beyond `d`; for the other tables within 2.5 % of `d`
- The ACF is returned as a table with 200 samples from 0 to `4.975·d` in steps of `0.025·d`
- The tables are stored for `d = 10 m`. For another decorrelation distance the distances are
  multiplied by `d/10` and the frequencies by `10/d`
- All tables are 3-dimensional and can be used with positions of 1, 2 or 3 columns
- No sinusoid has a wavelength above 20 decorrelation distances. The ACF of the tables stays near
  zero beyond the fitted range, and the mean of the generator over a large area is not offset by
  sinusoids of nearly zero frequency

### Usage:
```python
spatial_freq, acf, dist = quadriga_lib.sos.preset( name, dist_decorr )
```

### Inputs:
- **`name`** — Name of the preset, e.g. "Comb256"; `str`
- **`dist_decorr`** — Decorrelation distance; must be > 0; default: 10.0

### Outputs:
- **`spatial_freq`** — Spatial frequencies; `(n_coeff, 3)`
- **`acf`** — Target ACF; `(200,)`
- **`dist`** — Sample points of the ACF; `(200,)`

### See also:
- [sos.init](#sos.init) (random phases for the generator)
- [sos.val](#sos.val) (evaluation)
- [sos.generate](#sos.generate) (frequencies for other ACFs)

---
<a id="sos.rand"></a>
## sos.rand
Spatially correlated Uniform distributed random numbers

Also in: [C++](quadriga_lib_api_cpp.md#sos_rand) · [MATLAB](quadriga_lib_api_mex.md#sos_rand)

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a
  preset, draws its phases and evaluates it at the given positions; see [sos.val](#sos.val) for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `quadriga_lib.sos.init( n_coeff, n_gen, seed=seed )`,
  with or without a second device; the phases of a generator therefore do not depend on the number of
  generators
- Frequencies: the preset rotated by the rotation of `quadriga_lib.sos.init( ..., rotate=True )`, one rotation
  per seed for all generators of the call. The presets are isotropic, so the direction-averaged ACF does not
  change; beyond the fitted range, one realisation keeps a residual of rms `1/sqrt(2·n_coeff)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [sos.val](#sos.val); with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) `reciprocal = True`, the value does
  not change when the devices swap positions; with different ones `reciprocal = False` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- The Normal distributed value `s` of the generator is mapped to `0.5 · erfc( -s / sqrt(2) )`
- Each call with `seed = -1` gives a new realisation. With a seed >= 0 the phases are the same on
  all platforms: the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and
  without AVX2 differ by the tolerance stated in [sos.val](#sos.val). The random state of numpy is not used
- A seed selects the phases, not the field: calls with the same seed but other decorrelation
  distances or another preset return related fields, equal at the coordinate origin and
  correlated around it. Use different seeds, or several entries of `dist_decorr` in one call, for
  quantities that must be independent
- An optional array that is `None` or empty counts as not given

### Usage:
```python
val = quadriga_lib.sos.rand( dist_decorr, pos, pos_b, *, dist_decorr_b, preset, seed )
```

### Inputs:
- **`dist_decorr`** — Decorrelation distances; one generator per entry; must be >= 0; `(n_gen,)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; a 1-D array is one column, i.e. one x-coordinate per
  position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device; requires `pos_b`; must
  be >= 0; `None` = same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [sos.preset](#sos.preset); `str`; default: "Comb256"
- **`seed`** — Seed of the phases; `int`; must be >= -1; -1 seeds from the system random device;
  default: -1

### Output:
- **`val`** — Values, approximately Uniform distributed between 0 and 1; one row per position, one
  column per generator; `(n_pos, n_gen)`

### See also:
- [sos.val](#sos.val) (evaluation with given frequencies and phases)
- [sos.preset](#sos.preset), [sos.init](#sos.init) (the two steps this function combines)
- [sos.randn](#sos.randn), [sos.randi](#sos.randi) (Normal and integer values)

---
<a id="sos.randi"></a>
## sos.randi
Spatially correlated integer random numbers

Also in: [C++](quadriga_lib_api_cpp.md#sos_randi) · [MATLAB](quadriga_lib_api_mex.md#sos_randi)

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a
  preset, draws its phases and evaluates it at the given positions; see [sos.val](#sos.val) for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `quadriga_lib.sos.init( n_coeff, n_gen, seed=seed )`,
  with or without a second device; the phases of a generator therefore do not depend on the number of
  generators
- Frequencies: the preset rotated by the rotation of `quadriga_lib.sos.init( ..., rotate=True )`, one rotation
  per seed for all generators of the call. The presets are isotropic, so the direction-averaged ACF does not
  change; beyond the fitted range, one realisation keeps a residual of rms `1/sqrt(2·n_coeff)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [sos.val](#sos.val); with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) `reciprocal = True`, the value does
  not change when the devices swap positions; with different ones `reciprocal = False` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- The Uniform value `u` of [sos.rand](#sos.rand) is mapped to `ceil( u · imax )`, limited to 1 ... `imax`
- Each call with `seed = -1` gives a new realisation. With a seed >= 0 the phases are the same on
  all platforms: the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and
  without AVX2 differ by the tolerance stated in [sos.val](#sos.val), and an integer can then differ by 1
  where the Uniform value lies at a step. The random state of numpy is not used
- A seed selects the phases, not the field: calls with the same seed but other decorrelation
  distances or another preset return related fields, equal at the coordinate origin and
  correlated around it. Use different seeds, or several entries of `dist_decorr` in one call, for
  quantities that must be independent
- An optional array that is `None` or empty counts as not given

### Usage:
```python
val = quadriga_lib.sos.randi( dist_decorr, pos, imax, pos_b, *, dist_decorr_b, preset, seed )
```

### Inputs:
- **`dist_decorr`** — Decorrelation distances; one generator per entry; must be >= 0; `(n_gen,)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; a 1-D array is one column, i.e. one x-coordinate per
  position
- **`imax`** — Largest value; `int`; must be > 0
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device; requires `pos_b`; must
  be >= 0; `None` = same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [sos.preset](#sos.preset); `str`; default: "Comb256"
- **`seed`** — Seed of the phases; `int`; must be >= -1; -1 seeds from the system random device;
  default: -1

### Output:
- **`val`** — Integer values from 1 to `imax`, each with approximately the same probability;
  returned as `float64`; one row per position, one column per generator; `(n_pos, n_gen)`

### See also:
- [sos.val](#sos.val) (evaluation with given frequencies and phases)
- [sos.preset](#sos.preset), [sos.init](#sos.init) (the two steps this function combines)
- [sos.randn](#sos.randn), [sos.rand](#sos.rand) (Normal and Uniform values)

---
<a id="sos.randn"></a>
## sos.randn
Spatially correlated Normal distributed random numbers

Also in: [C++](quadriga_lib_api_cpp.md#sos_randn) · [MATLAB](quadriga_lib_api_mex.md#sos_randn)

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a
  preset, draws its phases and evaluates it at the given positions; see [sos.val](#sos.val) for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `quadriga_lib.sos.init( n_coeff, n_gen, seed=seed )`,
  with or without a second device; the phases of a generator therefore do not depend on the number of
  generators
- Frequencies: the preset rotated by the rotation of `quadriga_lib.sos.init( ..., rotate=True )`, one rotation
  per seed for all generators of the call. The presets are isotropic, so the direction-averaged ACF does not
  change; beyond the fitted range, one realisation keeps a residual of rms `1/sqrt(2·n_coeff)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [sos.val](#sos.val); with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) `reciprocal = True`, the value does
  not change when the devices swap positions; with different ones `reciprocal = False` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- Each call with `seed = -1` gives a new realisation. With a seed >= 0 the phases are the same on
  all platforms: the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and
  without AVX2 differ by the tolerance stated in [sos.val](#sos.val). The random state of numpy is not used
- A seed selects the phases, not the field: calls with the same seed but other decorrelation
  distances or another preset return related fields, equal at the coordinate origin and
  correlated around it. Use different seeds, or several entries of `dist_decorr` in one call, for
  quantities that must be independent
- An optional array that is `None` or empty counts as not given

### Usage:
```python
val = quadriga_lib.sos.randn( dist_decorr, pos, pos_b, *, dist_decorr_b, preset, seed )
```

### Inputs:
- **`dist_decorr`** — Decorrelation distances; one generator per entry; must be >= 0; `(n_gen,)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; a 1-D array is one column, i.e. one x-coordinate per
  position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`dist_decorr_b`** — Decorrelation distances of the second device; requires `pos_b`; must
  be >= 0; `None` = same as `dist_decorr`; `(n_gen,)`; default: `None`
- **`preset`** — Name of the preset, see [sos.preset](#sos.preset); `str`; default: "Comb256"
- **`seed`** — Seed of the phases; `int`; must be >= -1; -1 seeds from the system random device;
  default: -1

### Output:
- **`val`** — Values, approximately Normal distributed with zero mean and unit variance; one row
  per position, one column per generator; `(n_pos, n_gen)`

### See also:
- [sos.val](#sos.val) (evaluation with given frequencies and phases)
- [sos.preset](#sos.preset), [sos.init](#sos.init) (the two steps this function combines)
- [sos.rand](#sos.rand), [sos.randi](#sos.randi) (Uniform and integer values)

---
<a id="sos.remove_bias"></a>
## sos.remove_bias
Remove the sample mean of sum-of-sinusoids generators over a set of positions

Also in: [C++](quadriga_lib_api_cpp.md#sos_remove_bias) · [MATLAB](quadriga_lib_api_mex.md#sos_remove_bias)

- One realisation of a spatially correlated random field has a non-zero mean over a finite set of
  positions. Its variance over the realisations is the mean of the autocorrelation function (ACF)
  over all pairs of positions, which is much larger than `1 / n_pos` when the positions lie within
  a few decorrelation distances of each other. This is a property of any correlated field, not an
  error of the generator
- This function adds one offset to all phases of a generator such that the mean of the Normal
  distributed values of [sos.val](#sos.val) over the given positions becomes zero
- Closed form, no iteration: with `z_n = mean over the positions of exp( j·2·pi · f_n·x )` and
  `Z = sum_n z_n · exp( j·phi_n )`, the mean is `sqrt(2/n_coeff) · Re( exp( j·offset ) · Z )`,
  which vanishes for `offset = pi/2 - arg(Z)` and for that value minus pi; the one with the
  smaller magnitude is applied, so the offset lies between -pi/2 and pi/2
- One offset per generator; with two devices (`pos_b` given) it zeroes the mean of the two-device value
  of [sos.val](#sos.val) with the same `spatial_freq_scale_b` and `reciprocal`
- Two reciprocal devices at a position where the normalization of [sos.val](#sos.val) is singular (`c = -1`) throw
- Effect on the statistics: the result is the field conditioned on a zero mean over the positions.
  The variance at a position drops from 1 to `1 - c^2 / v`, where `v` is the variance of the
  sample mean and `c` the mean ACF between that position and all positions; on average over the
  positions the loss is at least `v`. It is small only if the positions spread over many
  decorrelation distances. For positions within about one decorrelation distance most of the
  variance is removed
- The zero mean holds for exactly these positions and frequencies. It is lost when the phases are
  used with other frequencies (another decorrelation distance) or positions
- Rule of thumb, measured for 200 positions in a square with the edge `L` and the decorrelation
  distance `d` (`Comb256`): the variance drops by 74 % for `L = d`, 44 % for `L = 2·d`, 14 % for
  `L = 5·d`, 5 % for `L = 10·d`, 2.5 % for `L = 20·d` and less than 1 % from `L = 50·d` on
- Phases are returned in the interval from -pi (included) to pi (excluded). A generator whose
  `abs(Z)` is below `1e-14 · n_coeff` already has a zero mean for every offset and is returned
  unchanged, also if its phases lie outside that interval
- The C++ in/out argument `phase` is split into `phase_in` and `phase_out`: the input array is not modified,
  the corrected phases are a new array; C++ messages name it `phase`
- An optional array that is `None` or empty counts as not given

### Usage:
```python
phase_out, offset, mean_before = quadriga_lib.sos.remove_bias( spatial_freq, phase_in, pos, pos_b, \
    *, spatial_freq_scale_b, reciprocal )
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_coeff, n_dim)`
- **`phase_in`** — Phases; one column per generator; `(n_coeff, n_gen)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; not more columns than `spatial_freq`; a 1-D array is one column,
  i.e. one x-coordinate per position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; default: `None`
- **`spatial_freq_scale_b`** — Spatial-frequency scale of the second device as in [sos.val](#sos.val); must be > 0;
  other than 1 requires `pos_b` and `reciprocal = False`; default: 1.0
- **`reciprocal`** — Two devices: the mode of [sos.val](#sos.val); default: `True`

### Outputs:
- **`phase_out`** — Corrected phases; `(n_coeff, n_gen)`
- **`offset`** — Offsets added to the phases; `(n_gen, 1)`
- **`mean_before`** — Sample mean of the values of [sos.val](#sos.val) for the given arguments before the
  correction; `(n_gen, 1)`

### See also:
- [sos.val](#sos.val) (the values whose mean is removed)

---
<a id="sos.val"></a>
## sos.val
Spatially correlated random values at given positions

Also in: [C++](quadriga_lib_api_cpp.md#sos_val) · [MATLAB](quadriga_lib_api_mex.md#sos_val)

- Sum-of-sinusoids generator: at position `x` a generator with `n_coeff` sinusoids produces
  `s(x) = sqrt(2/n_coeff) · sum_n cos( 2·pi · f_n·x + phi_n )`, with the frequencies `f_n` (rows of
  `spatial_freq`, in cycles per meter) and the phases `phi_n` (one column of `phase`)
- For uniformly random phases, `s` has zero mean, unit variance and the autocorrelation function
  (ACF) `(1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`, which approximates the target ACF the
  frequencies were fitted to; with many sinusoids the values are approximately Normal distributed
- All generators of one call share the frequencies; each column of `phase` is one generator. The
  sines and cosines of the positions are computed once and reused for all generators
- Positions are given as one row per position with the columns `(x, y, z)`; they may have fewer
  columns than `spatial_freq`; missing coordinates are 0
- One device (`pos_b` omitted): `val = s(pos)`
- Two devices (`pos_b` given): one generator over the positions of both,
  `s(x, y) = sqrt(2/n_coeff) · sum_n cos( 2·pi · (f_n·x + b·f_p(n)·y) + phi_n )`, with
  `b = spatial_freq_scale_b` and `p` a fixed pseudo-random permutation of the sinusoids that depends only on
  `n_coeff` and pairs no sinusoid with itself. The correlation of two links approximates the product of the
  ACFs of the two moves; while one device stays at its position, it is the ACF of one device (with
  `reciprocal = True` for devices more than about one decorrelation distance apart)
- `reciprocal = True` (requires `b = 1`): `val = ( s(pos, pos_b) + s(pos_b, pos) ) / sqrt( 2 + 2·c )` with
  `c = (1/n_coeff) · sum_n cos( 2·pi · (f_n - f_p(n))·(pos - pos_b) )`. The value does not change when the
  two devices swap their positions; for devices closer than about one decorrelation distance the
  correlation of two links contains the term this symmetry requires
- `reciprocal = False`: `val = s(pos, pos_b)`. With `pos` and `pos_b` exchanged, the same phases give a
  second field with the same statistics, for example the arrival value of a link whose departure value
  is `val`
- For large moves of both devices the correlation keeps a residual with rms `1/sqrt(2·n_coeff)`
- With `reciprocal = True`, a position where `c = -1` (possible only for tables with few sinusoids) gives NaN
- `uniform = True` maps the values to `0.5 · erfc( -val / sqrt(2) )`, which is uniform between 0 and
  1 as far as `val` is Normal distributed. The limits 0 and 1 are included: a value far out in the
  tail is rounded to them
- Kernels: GENERIC computes in double precision. AVX2 evaluates sine and cosine in single
  precision; its values differ from GENERIC by less than `4e-7 · sqrt( 2·n_coeff )`, typically by
  less than 1e-6; with two devices and `reciprocal = True` the difference is scaled by
  `2 / sqrt( 2 + 2·c )`, at most about 1.7 for the presets; with 2 sinusoids the difference can
  exceed this scaled bound, measured up to about 20 times
- Accuracy far from the origin: the argument `f_n·x` is known to about 1e-16 of its size. The
  bound between the kernels holds up to about 1e9 periods of the sinusoids; beyond that both
  kernels lose accuracy at the same rate
- A NaN or infinite coordinate gives NaN at that position and does not affect other positions
- The value at a position does not depend on the other positions or generators of the call, nor
  on the number of threads
- An optional array that is `None` or empty counts as not given

### Usage:
```python
val = quadriga_lib.sos.val( spatial_freq, phase, pos, pos_b, *, spatial_freq_scale_b, reciprocal, \
    uniform, use_kernel )
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies; `n_dim` = 1, 2 or 3; `(n_coeff, n_dim)`
- **`phase`** — Phases; one column per generator; `(n_coeff, n_gen)`
- **`pos`** — Positions of the first device; one row per position; the number of columns sets the
  number of dimensions: `(n_pos, 1)` = `(x)`, `(n_pos, 2)` = `(x, y)` or `(n_pos, 3)` = `(x, y, z)`;
  coordinates that are not given are 0; not more columns than `spatial_freq`; a 1-D array is one column,
  i.e. one x-coordinate per position
- **`pos_b`** — Positions of the second device; `None` = one device; `(n_pos, 1)`, `(n_pos, 2)` or
  `(n_pos, 3)` as for `pos`; the number of columns may differ from `pos`; default: `None`
- **`spatial_freq_scale_b`** — Spatial-frequency scale of the second device, i.e. decorrelation distance of the
  first device divided by that of the second; must be > 0; other than 1 requires `pos_b` and
  `reciprocal = False`; default: 1.0
- **`reciprocal`** — Two devices: `True` = the value does not change when the devices swap positions;
  default: `True`
- **`uniform`** — Output distribution: `False` = Normal(0,1), `True` = Uniform between 0 and 1;
  default: `False`
- **`use_kernel`** — Compute kernel: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2 (throws if
  unavailable); `int`; default: 0

### Output:
- **`val`** — Values; one row per position, one column per generator; `(n_pos, n_gen)`

### See also:
- [sos.preset](#sos.preset) (frequencies and ACF of the predefined models)
- [sos.init](#sos.init) (random phases)
- [sos.map](#sos.map) (evaluation on a grid)
- [sos.randn](#sos.randn) (generator set-up and evaluation in one call)
