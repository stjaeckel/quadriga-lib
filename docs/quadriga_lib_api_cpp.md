---
title: "C++ API Documentation for Quadriga-Lib v0.12.5"
author: "Stephan Jaeckel"
lang: en-US
---

<a id="sec-general-usage-notes"></a>
# General usage notes

- Each function has a 1-line short description, optional detailed notes, a Declaration block, and Inputs/Outputs/Returns sections.
- Array sizes follow in backticks, e.g. `[n_rx, n_tx, n_path]`.
- All functions and classes live in the `quadriga_lib` namespace.
- Default include: `#include "quadriga_lib.hpp"`.
- Template parameter `dtype` is `float` or `double` unless stated. It is deduced from the data arguments; where no mandatory argument fixes it, it defaults to `double`. Real-valued scalar options are `double` for both types and are converted to `dtype` inside the function.
- Mandatory arguments are references. Optional inputs are references with an empty default; an empty container (`{}`) means "not given". Optional outputs are pointers with a `nullptr` default (not computed). The few optional inputs whose empty value has its own meaning are pointers with a `nullptr` default; their documentation says so. `ray_mesh_interact` and `ray_state_update` still take mandatory arguments by pointer and throw on `nullptr`.
- Output containers are resized automatically unless they already have the correct shape; this invalidates any prior pointers into their memory.
- An output argument cannot be the same object as an input or another output, nor share memory with one; such a call throws `std::invalid_argument`. Exceptions are stated in the function documentation. A returned result is a new object and may be assigned to an input.
- Invalid inputs (shape/domain, an index outside the layout of a file) cause a `std::invalid_argument`; a problem with a file's access or content (missing, unreadable, truncated, malformed, unsupported) a `std::runtime_error`.
- OpenMP: functions with large loops run them in parallel. Call them from serial code or from an active parallel region; inside a region that runs on one thread (`if` false, `num_threads(1)`), their own parallel regions start new threads on every call.
- Conventions and the names of shared quantities: see the [Glossary](#glossary).

<a id="glossary"></a>
## Glossary

The conventions and shared quantities of all three APIs; the MATLAB / Octave and Python usage notes give what is specific to them.

**General conventions**

- Shapes: `[a, b, c]` means `[rows, cols, slices]`, `[rows, cols]` a matrix and `[n]` a vector; arrays are column-major (C++: `arma::Cube`, `arma::Mat`, `arma::Col` / `arma::Row`).
- Index base: 0-based unless the field is explicitly called "1-based" (which applies to `mtl_ind`, `fbs_ind`, `sbs_ind`, `point_ind`, `forward_ind`, `mesh_ind`, `i_antenna` and QDANT `id`).
- Units: SI units, angles in radians, powers and gains linear. A value in dB, dBi or degrees carries the unit in its name (`threshold_dB`, `directivity_dBi`, `quantize_deg`); a value in the default unit carries no suffix. Other non-SI units keep their suffix, e.g. `speed_station_kmh`.
- Coordinate system: GCS = right-handed Cartesian, meters. Euler angles are intrinsic Tait-Bryan in the order (bank=x, tilt=y, heading=z), applied as Rz·Ry·Rx, each a right-handed rotation; (bank, tilt, heading) are the angles (γ, β, α) of 3GPP TR 38.901, called (slant, downtilt, bearing) there, so that orientations from TR 38.901 are entered as published: a positive heading turns the x-axis (boresight) toward y, a positive tilt turns it down (the aviation pitch is -tilt), a positive bank turns the y-axis toward z.
- Complex data: `std::complex` arrays (e.g. `coeff`, `e_theta`, `gr_eps`); real values interleaved along the rows where documented (e.g. `polmat`). The MATLAB / Octave and Python interfaces take and return one complex array.
- Speed of light/sound: `299792458.0` m/s (EM), `343.0` m/s (acoustic; the one value the library uses for sound: the acoustic frequency mapping, acoustic wavelengths and `generate_speaker`).
- Counts: `n_<thing>`, e.g. `n_path`, `n_snap`, `n_interact` (interaction points per path; mesh intersections per ray in the ray-tracing functions).
- Limits: `max_<things>` / `min_<things>` limit a count, e.g. `max_interactions`, `max_paths`, `min_segments`; a limit on a value names the quantity, e.g. `max_path_length`.
- Selectors: `i_<dimension>`, the index or indices of the items to use along one dimension, e.g. `i_element`, `i_snap`, `i_freq`, `i_cir`; for a copy, `i_source` and `i_target`. C++: selectors and the count and code tuples (below) are `quadriga_lib::uint_list`, which takes a `uvec`, a single value (`0` is index 0), a brace list, or a `std::vector` or Armadillo vector of any integer or floating-point type; a negative, fractional or non-finite value throws.
- Real-valued lists (C++): parameter tuples, frequency lists and values given once or per item are `quadriga_lib::double_list`, which takes a `vec`, a single value (`3.5e9`), a brace list, or a `std::vector` or Armadillo vector of any integer or floating-point type; the values are kept as they are, NaN and Inf included; functions that compute in float round them to float. Positions, orientations and small tables are `quadriga_lib::double_mat`, and with slices, such as `steer` of `generate_antenna`, `quadriga_lib::double_cube`. They take an Armadillo matrix or expression of any number type (`double_cube`: also a cube), a brace list (one row) or nested brace lists (rows of equal length, else they throw); a `vec` is a column, i.e. one value per row. A position or orientation of size `[3, n]` can also be one row `[1, 3]`, e.g. `{0, 0, 1.5}`. Float and double matrices are used without a copy where the function computes in that type.
- Index arrays: `<thing>_ind`, indices into other data, e.g. `obj_ind`, `mtl_ind`, `sub_mesh_ind`, `hit_ind`. The per-item indices of a layout use the `i_` form instead: `layout.links.i_tx`, `i_rx` and `i_segment`, and `i_tx_node` and `i_site` of the layout functions.
- Identifiers: `<thing>_id`, e.g. `channel_id`, `gpu_id`.
- Flags: a `bool` is named for what `true` does, never negated, and one concept has one name, e.g. `wrapping`, `uplink` (`true` = reverse link, e.g. in `qrt_file_read` the origin is the receiver; `channel_reverse` reverses a channel).
- Not given / all: an omitted optional input (C++ an empty container, or `nullptr` for an input passed by pointer, MATLAB / Octave `[]`, Python `None`), never a value inside an index or ID range. Special values kept: `seed = -1` (system random device), `set_id = -1` (shared set; MATLAB / Octave `0`, the 1-based form of -1), `qdant_write` `id = 0` (append with a new ID), and `0` = unlimited for count limits.
- Non-finite inputs: NaN and Inf throw. Exceptions: a function for which a scan of its large data arrays would cost noticeable time may leave them unchecked and then states what non-finite values give; a scalar whose default depends on other inputs defaults to `NaN`, which selects that default; where the quantity is a setting for which <= 0 means "not set" (a size, an angle range, a frequency limit), values <= 0 select it too; a value in dB may be -Inf or Inf where the linear values 0 and Inf are valid (a K-factor, an XPR). A physical model parameter (a ratio, a distance, a spread) throws for values outside its range instead. Each such input documents the rule and the default, e.g. "NaN or <= 0: default 90°".
- Modes: integer codes (e.g. `usage`, `pol`, `interaction_type`, `normalize_polmat`, `fix_taps`, `axis`) or strings, each documented by its function.
- Results (C++): a function with one mandatory result returns it, e.g. `arma::vec ds = calc_delay_spread(delays, powers);`; its optional results are pointer arguments. Large results (e.g. `gbsm_draw`, `sos_val`, the `get_channels_*` functions) and the results of functions with several mandatory results are output arguments, so that the wrappers can write into MATLAB / numpy memory without a copy. Also returned are objects from readers, generators and factories (`arrayant`, `channel`, meshes, colormaps, path lists), a count, status or read object (also next to output arguments, e.g. `obj_file_read`, `qdant_read`, `hdf5_read_layout`), and a single computed scalar (e.g. `sos_calc_mse`).

**Frequencies**

- `center_freq`: carrier frequency in Hz; scalar, or one value per snapshot or per frequency entry `[n_freq]`.
- `freq`: short name for a frequency in Hz; a value that must stay in GHz is named `freq_GHz`. For a frequency grid, `freq` holds the sample frequencies and `freq_new` the target frequencies.
- Valid frequencies (arrays and channel functions); negative and infinite values always throw:
  - Phase only: a frequency that only sets a phase (the stored `center_freq` of an array, `center_freq` of `get_channels_spherical`, `get_channels_planar` and `get_channels_irs`) takes 0 or NaN as "no phase"
  - Loss, lookup or interpolation: a frequency needed for a loss, or used to look up or interpolate between entries (`freq` and `freq_new` of `get_channels_multifreq`, `freq_new` of the vector forms of `apply_port_weights` and `interpolate_pattern`, the `center_freq` of each entry of a multi-frequency array with more than one entry) must be positive and finite
  - Exceptions: `center_freq` of `set_antenna` selects a band (NaN: all bands); in MATLAB and Python, a single `freq_new` of `apply_port_weights` for a single-frequency array is stored as its `center_freq`; `freq_response_mf` takes any finite frequency; generators such as `generate_antenna` and QRT and channel files state their own rules
- `_mf` (multi-frequency): a function with this suffix takes channel coefficients sampled at several frequencies, one entry per frequency, as `get_channels_multifreq` produces them.
- Acoustic frequency: in scalar (acoustic) mode every function takes the acoustic frequency in Hz. The ray-tracing core and the material model work with the EM-equivalent frequency `f · 299792458 / 343`, which has the same wavelength; the frequency columns of a material table (`fRef`, `resF`, `coiF`, `tfF`) are in EM-equivalent GHz (1 kHz = 0.87403 GHz).
- `spatial_freq`: spatial frequencies of a sum-of-sinusoids generator in 1/m, `[n_coeff, n_dim]`; limits `spatial_freq_min`, `spatial_freq_max`.

**Delays**

- `tap_spacing`: spacing of the delay taps in seconds; scalar.

**Link-level channel models (TR 38.901 clause 7.7, TR 38.811 clause 6.9)**

- Model table: the fixed clusters of a CDL model or taps of a TDL model with their delays, powers and angles (a TDL model has the angles of the CDL model of the same letter); a call scales it and returns one path per row, the LOS path first where the model has one. A fixed profile (the TDL test profiles of TS 38.101-4, TS 36.101 and TS 38.101-5, e.g. TDLA30, EPA, NTN-TDLA100) has the delays and powers as printed and no angles, and is not scaled.
- Angle tuples (`spread_deg`, `mean_deg`, `beam_dir_deg`): the order {AOD, AOA, EOD, EOA} of the TR tables, in degrees, elevation = 90° − zenith angle; `channel::path_angles` uses {AOD, EOD, AOA, EOA} in rad. NaN or a missing trailing entry: not given.
- Port pair: one pair of a Tx and an Rx port of a CDL or TDL channel, index `i_rx + n_rx · i_tx` (0-based), the order of the elements of one downlink `coeff` slice; the spatial correlation `corr` holds R(a, b) = E[h_a · conj(h_b)] of the pairs a and b.
- `ds_kf`: the scalar parameters {ds, kf_dB}, the RMS delay spread in s and the K-factor in dB (LOS power over the sum of all fading powers), without a unit suffix in the name, like the antenna tuples. NaN or a missing entry selects the model default.

**Positions and orientations**

- `tx_pos`, `rx_pos`, `irs_pos`, `orig_pos`: positions in GCS in meters; `tx_orientation`, `rx_orientation`, `irs_orientation`, `orig_orientation`: Euler angles (bank, tilt, heading) in rad. C++: `double_mat` inputs and `arma::Mat` outputs, `[3, 1]` for one item (inputs also take `[1, 3]`), `[3, n]` for many (e.g. one per snapshot); MATLAB / Octave and Python: a 3-element vector for one item. Exceptions with one row per item, `[n, 3]`: the ray-tracing state, meshes, point clouds, QRT CIR and origin position lists (`qrt_file_init`, `qrt_file_parse`), and sum-of-sinusoids positions.

**Polarization**

- `polmat`: polarization transfer matrix, the 2×2 polarization matrix of TR 38.901 per path or ray, rows rx, columns tx, stored column-major; `[8, n]` real interleaved: rows 0–1 (rx V, tx V), 2–3 (rx H, tx V), 4–5 (rx V, tx H), 6–7 (rx H, tx H). In scalar (acoustic) mode `[2, n]` holds the real and imaginary part of the complex scalar coefficient. Labels such as `ReHV` name the rx polarization first.

**Antenna arrays: elements, ports and port weights**

- Array: the whole `arrayant` object, an array of antenna or acoustic elements (an antenna array, a loudspeaker or a microphone array), with the radiation pattern (antennas) or directivity pattern (loudspeakers, microphones) of each element, the element positions and the port weights.
- Element: one radiator or sensor (antenna element, loudspeaker driver, microphone capsule), with a pattern, a position and one row of the port weights.
- Pattern: the direction-dependent field of an element, or of a port after `apply_port_weights`, sampled on an azimuth and elevation grid (`e_theta`, `e_phi`).
- Port: one column of the port weights; `apply_port_weights` turns ports into elements. `n_ports()` is the number of ports.
- Port weights: the fixed complex feed network that maps the elements to the ports, `[n_elements, n_ports]` (`port_weights`, complex); empty means identity (one port per element). It is not the mutual coupling between elements.

**Antenna array generators (TR 38.901 tuples)**

- Tuples: the panel parameters of TR 38.901 clause 7.3 are short arrays (C++: `uint_list` for counts and codes, `double_list` / `double_mat` / `double_cube` for real values). Trailing entries may be omitted; 0 (counts and codes) or NaN (real values) selects the default of that entry; more entries than defined throw. Entries in degrees or dB carry no `_deg` / `_dB` suffix (a decided deviation from the unit rule); the unit is given per entry here and in each function.
- `panel`: `[M, N, Mg, Ng]`: elements per column (along z), columns per panel (along y), panels per column, panels per row; default 1.
- `spacing`: `[d_V, d_H, d_gV, d_gH]` in wavelengths: vertical and horizontal element spacing, vertical and horizontal panel spacing (centre to centre); defaults 0.5, `d_V`, `M d_V`, `N d_H`.
- `ports`: `[M_P, N_P]`: ports (TXRUs) per column and per row of a panel and polarization; they divide `M` and `N`; default `[M, N]` (one port per element).
- `pol`: `[polarization, model]`: polarization 1 (vertical), 2 (H/V) or 3 (±45°), 4 to 6 reserved; model 1 or 2 (Model-1 or Model-2 of TR 38.901 clause 7.3.2); default `[1, 1]`.
- `steer`: beams, one `[tilt, pan, gain]` per row: the direction with azimuth `pan` (positive towards +y) and elevation `-tilt` (positive tilt: down) in degrees, and a gain in dB; one slice for all panels or one slice per panel; omitted columns are 0. Unlike in the other tuples, NaN does not select the default but disables the beam.
- `element`: the element parameters of a generator type, unit per entry in its documentation, e.g. `[phi_3dB, theta_3dB, SLA_V, A_max, G_max]` in degrees, degrees, dB, dB and dBi for the TR element. Attenuations (`SLA_V`, `A_max`, `floor_dB`) are positive dB values below the peak, as in TR 38.901 (30 dB), and Inf removes the limit; an infinite beamwidth gives a flat cut.
- `steer_tx`, `steer_rx`: directions `[tilt, pan]` of the two ends of an IRS link as in `steer`, in the local frame of the IRS, one row per codebook entry.
- `device_size`: `[X, Y, Z]` in m: depth, width and height of a UT device (TR 38.901 clause 7.3.0); the default depends on the device type.
- `locations`: candidate antenna locations of a UT device as the labels of the TR figures, 1-based in all APIs because they are names, not indices; default all.
- `grip`: the grip of a handheld UT (TR 38.901 clause 7.6.14.2) as a code, not an index: 0 none, 1 one hand, 2 dual hand, 3 head and one hand; it attenuates each antenna location by the loss of the band, so a layout holds one array per band for it.

**Network layouts and mobility**

- `layout`: the nodes of a radio network and how they move, in two tables, the Tx nodes (BS, AP) and the Rx nodes (UT, STA), with their antennas, the link states of one realisation and the lattice of the wrap-around; the two [layout CSV files](formats/layout_csv.md) hold the same tables.
- Tx nodes, Rx nodes: the two node tables of a layout, `layout.tx` and `layout.rx`; a function that works on one of them takes the table or `rx` (`false`: Tx nodes, `true`: Rx nodes).
- Node: one transmitter or receiver of a layout, identified by its `name` and `sector`, with one antenna and one track. Site: all Tx nodes with one name (its sectors share position and scenario). Terminal: all Rx nodes with one name, e.g. the panels of one device.
- Row: a position with orientation and the values that apply from it on; the rows of a node are consecutive, the first at `offset`. Snapshot: one sample of the channel in time and space; without snapshot times, each row of a node is one snapshot.
- Track: a node with several rows, which moves along its positions. Point drop: a node with one row, which stays at its position or moves along its `direction` with its `speed`.
- Segment: the part of a track with one scenario and indoor state; a change of `scenario` or `indoor` at a row starts a new segment, which has its own links and is joined to the preceding one by `crossfade_segments`.
- Propagation link: one site, one terminal and one segment (with the wrap image of the site), with its LOS and indoor state, conf file and seeds, stored in `layout.links`. Channel link: one Tx node and one Rx node of a propagation link (and one frequency); the sectors of a site share the rays of their propagation link.
- LSP (large-scale parameters): the values of a propagation link that its clusters and rays are drawn from, in the order and units of `lsp_generate` and `get_link_lsp`: delay spread DS [s], K-factor KF and shadow fading SF (power ratios), azimuth spreads of departure and arrival ASD, ASA and elevation spreads ESD, ESA [deg], cross-polarization ratio XPR (power ratio); drawn at the first row of the segment of the link.
- Band: one simulation frequency of `center_freq` of a layout; the antenna of a node has one description for all bands or one per band.
- Scenario family, conf name: a family (`UMa`, `InH`, ...) selects the conf file of a link from its LOS and indoor state; a conf name (e.g. `UMa_NLOS_O2I`, or a user conf file) names one file and fixes the state.
- Wrap image: the site displaced by lattice vectors `wrap` of the layout; each link uses the image of the site that is nearest to the first position of the terminal, kept for the whole track (`image` = 0: the site itself).
- `i_antenna`: 1-based index into the antenna lists of a layout, 0 = the generic antenna with two co-located isotropic elements of vertical and horizontal polarization.
- Angles: degrees in the CSV files and in the tuples typed by hand (`bs`, `ut` of `generate_layout`, the arguments of `generate_antenna` in `set_antenna`), radians in all class members, `orientation` and `direction`.

**Kernel selection**

- `use_kernel`: compute kernel of a function with more than one kernel; `0` = auto, `1` = GENERIC, `2` = AVX2, `3` = CUDA (only where a CUDA kernel exists). Auto selects per function, as stated in each function; where it is not the fastest kernel, the function says so. Throws if the requested kernel is unavailable.
- `gpu_id`: CUDA device ID; only read when `use_kernel` resolves to CUDA.

# Function Index

| Function | Section | Summary |
| --- | --- | --- |
| [arrayant](#arrayant) | Antennas, transducers and patterns | Class for storing and manipulating an array of antenna or acoustic elements |
| [apply_port_weights](#apply_port_weights) | Antennas, transducers and patterns | Apply the port weights of an antenna array: one pattern per port |
| [calc_aperture](#calc_aperture) | Antennas, transducers and patterns | Size of an antenna array in [m] in its horizontal and vertical dimension |
| [calc_beamwidth](#calc_beamwidth) | Antennas, transducers and patterns | Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees |
| [calc_directivity](#calc_directivity) | Antennas, transducers and patterns | Calculate the directivity in dBi of the elements of an antenna array |
| [copy_element](#copy_element) | Antennas, transducers and patterns | Copy a single element of an antenna array to one or more destination slots |
| [export_pattern_obj](#export_pattern_obj) | Antennas, transducers and patterns | Export antenna pattern geometry to a Wavefront OBJ file for 3D visualization |
| [generate_antenna](#generate_antenna) | Antennas, transducers and patterns | Generate an antenna array of a given type |
| [generate_irs](#generate_irs) | Antennas, transducers and patterns | Generate a passive reflecting surface (IRS) with a codebook |
| [generate_speaker](#generate_speaker) | Antennas, transducers and patterns | Generate a parametric frequency-dependent loudspeaker directivity model |
| [interpolate_pattern](#interpolate_pattern) | Antennas, transducers and patterns | Interpolate the polarimetric field pattern of an antenna array at given azimuth and elevation angles |
| [is_valid](#is_valid) | Antennas, transducers and patterns | Validate a vector of arrayant objects for multi-frequency consistency |
| [join_arrays](#join_arrays) | Antennas, transducers and patterns | Join the elements of two antenna arrays into a new array |
| [qdant_read](#qdant_read) | Antennas, transducers and patterns | Read arrayant objects from a QDANT file |
| [qdant_write](#qdant_write) | Antennas, transducers and patterns | Write arrayant data to a QDANT (XML) file |
| [rotate_pattern](#rotate_pattern) | Antennas, transducers and patterns | Rotate the patterns of an antenna array using Euler rotations, in place |
| [set_element_pos](#set_element_pos) | Antennas, transducers and patterns | Set element positions for all entries in a multi-frequency arrayant vector |
| [trim_pattern](#trim_pattern) | Antennas, transducers and patterns | Remove zero-valued entries from antenna pattern data, reducing its size |
| [channel](#channel) | Channel data and processing | MIMO channel between a transmit and a receive array: coefficients, delays and path data per snapshot, and metadata |
| [calc_angular_spread](#calc_angular_spread) | Channel data and processing | Calculate the azimuth and elevation angular spreads of the paths of each CIR |
| [calc_channel_gain](#calc_channel_gain) | Channel data and processing | Calculate the channel gain of each snapshot, the power summed over all paths and antenna pairs |
| [calc_delay_spread](#calc_delay_spread) | Channel data and processing | Calculate the RMS delay spread of each CIR from its path delays and powers |
| [calc_eigenvalues](#calc_eigenvalues) | Channel data and processing | Calculate the eigenvalues of the channel covariance for groups of subcarriers |
| [calc_rician_k_factor](#calc_rician_k_factor) | Channel data and processing | Calculate the Rician K-factor of each CIR, the ratio of the LOS to the NLOS power |
| [calc_xpr](#calc_xpr) | Channel data and processing | Calculate the cross-polarization ratio (XPR) of each CIR in the linear and the circular polarization basis |
| [channel_reverse](#channel_reverse) | Channel data and processing | Reverse the direction of a channel, with Tx and Rx swapped |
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
| [qrt_file_append](#qrt_file_append) | Channel data and processing | Append the paths of one origin to an existing QRT file |
| [qrt_file_init](#qrt_file_init) | Channel data and processing | Create a new QRT file and write its metadata header |
| [qrt_file_parse](#qrt_file_parse) | Channel data and processing | Read metadata from a QRT file |
| [qrt_file_read](#qrt_file_read) | Channel data and processing | Read the paths of CIRs from a QRT file |
| [qrt_file_read_raw](#qrt_file_read_raw) | Channel data and processing | Read the stored paths of one origin of a QRT file as path objects |
| [qrt_paths_from_scatterers](#qrt_paths_from_scatterers) | Channel data and processing | Path objects of one CIR from spherical path data, for qrt_file_append |
| [qrt_read_cache_init](#qrt_read_cache_init) | Channel data and processing | Read the metadata of a QRT file into a cache for repeated reads |
| [quantize_delays](#quantize_delays) | Channel data and processing | Map the path delays to a tap grid by two-tap interpolation |
| [spatial_correlation](#spatial_correlation) | Channel data and processing | MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models |
| [get_channels_cdl](#get_channels_cdl) | Channel generators | Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays |
| [get_channels_ieee_indoor](#get_channels_ieee_indoor) | Channel generators | Generate indoor MIMO channels of the IEEE TGn, TGac, TGah and TGax models |
| [get_channels_irs](#get_channels_irs) | Channel generators | Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface |
| [get_channels_multifreq](#get_channels_multifreq) | Channel generators | Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies |
| [get_channels_planar](#get_channels_planar) | Channel generators | Calculate MIMO channel coefficients and delays for planar wave propagation |
| [get_channels_spherical](#get_channels_spherical) | Channel generators | Calculate MIMO channel coefficients and delays for spherical wave propagation |
| [get_channels_tdl](#get_channels_tdl) | Channel generators | Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile |
| [get_channels_tr38901](#get_channels_tr38901) | Channel generators | Generate the channels of a TR 38.901 scenario in one call |
| [gbsm_rays](#gbsm_rays) | Geometry-based stochastic model | Class for the ray data of one link (geometry-based stochastic model) |
| [conf_file_list](#conf_file_list) | Geometry-based stochastic model | List the scenarios defined by the conf files in a set of directories |
| [conf_file_read](#conf_file_read) | Geometry-based stochastic model | Read and validate a QuaDRiGa scenario configuration file |
| [conf_file_write](#conf_file_write) | Geometry-based stochastic model | Write a QuaDRiGa scenario configuration file |
| [gbsm_draw](#gbsm_draw) | Geometry-based stochastic model | Spatially correlated normalized random values of one random set at a set of links |
| [gbsm_init](#gbsm_init) | Geometry-based stochastic model | SOS phases and rotation of one random set of a BS site and scenario |
| [gbsm_rays_from_paths](#gbsm_rays_from_paths) | Geometry-based stochastic model | Ray data of one link from path data (positions, gains, lengths, polarization), e.g. read with qrt_file_read |
| [gbsm_single_link_channel](#gbsm_single_link_channel) | Geometry-based stochastic model | Channel coefficients of one link at one frequency over one segment |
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
| [fast_acos](#fast_acos) | Math functions | Compute elementwise approximate arc-cosine of a vector |
| [fast_asin](#fast_asin) | Math functions | Compute elementwise approximate arc-sine of a vector |
| [fast_atan2](#fast_atan2) | Math functions | Compute elementwise approximate two-argument arc-tangent of two vectors |
| [fast_cart2geo](#fast_cart2geo) | Math functions | Convert elementwise Cartesian coordinates to azimuth/elevation angles and vector length |
| [fast_geo2cart](#fast_geo2cart) | Math functions | Convert elementwise azimuth/elevation angles to Cartesian coordinates |
| [fast_sincos](#fast_sincos) | Math functions | Compute elementwise approximate sine and/or cosine of a vector |
| [fast_slerp](#fast_slerp) | Math functions | Compute elementwise approximate SLERP interpolation between two complex-valued vectors |
| [interp_2D](#interp_2D) | Math functions | Perform linear interpolation (1D or 2D) on multiple data sets |
| [any_type_id](#any_type_id) | Miscellaneous / Tools | Get the type ID and the shape of the value in a `std::any` object |
| [quadriga_lib_has_AVX2](#quadriga_lib_has_AVX2) | Miscellaneous / Tools | Check whether AVX2 kernels can be used |
| [quadriga_lib_has_CUDA](#quadriga_lib_has_CUDA) | Miscellaneous / Tools | Check whether CUDA kernels can be used |
| [quadriga_lib_version](#quadriga_lib_version) | Miscellaneous / Tools | Version number of quadriga-lib |
| [layout](#layout) | Network layouts and mobility | Class for a network layout: Tx and Rx nodes, antennas, frequencies and link states |
| [layout_links](#layout_links) | Network layouts and mobility | State of the propagation links of one realisation of a layout |
| [layout_nodes](#layout_nodes) | Network layouts and mobility | The Tx nodes or the Rx nodes of a layout, as a table of flat arrays |
| [attach_terminals](#attach_terminals) | Network layouts and mobility | Serving Tx node of each terminal of a layout by the large-scale gain or by RSRP |
| [drop_terminals](#drop_terminals) | Network layouts and mobility | Drop UTs into the cells of the Tx nodes of a layout |
| [export_rays_qrt](#export_rays_qrt) | Network layouts and mobility | Write the rays of a layout with their link gain to a QRT file |
| [generate_layout](#generate_layout) | Network layouts and mobility | Network layout from a preset: BS sites and a drop of UTs |
| [generate_rays](#generate_rays) | Network layouts and mobility | Rays of the propagation links of a layout (stage 2 of the channel pipeline) |
| [generate_track](#generate_track) | Network layouts and mobility | Replace the rows of nodes by a generated track or a point drop, or append a node with one |
| [get_channels_from_rays](#get_channels_from_rays) | Network layouts and mobility | Channel coefficients of a layout from given rays (stage 3 of the channel pipeline) |
| [get_channels_layout](#get_channels_layout) | Network layouts and mobility | Channel coefficients of a layout in one call |
| [get_link_lsp](#get_link_lsp) | Network layouts and mobility | Large-scale parameters of the propagation links of a layout, as drawn for their rays |
| [init_link_states](#init_link_states) | Network layouts and mobility | Draw the discrete state of the propagation links of a layout (stage 1 of the channel pipeline) |
| [layout_csv_read](#layout_csv_read) | Network layouts and mobility | Read the Tx and Rx CSV files of a layout |
| [layout_csv_write](#layout_csv_write) | Network layouts and mobility | Write a layout to the Tx and Rx CSV files |
| [sample_track](#sample_track) | Network layouts and mobility | Positions and orientations of a node at snapshot times |
| [set_antenna](#set_antenna) | Network layouts and mobility | Set the antenna of layout nodes from the arguments of generate_antenna, a QDANT file, an array, or by index |
| [set_grip](#set_grip) | Network layouts and mobility | Draw a grip for each terminal of a layout and set its 3GPP-UT antenna and orientation |
| [set_orientation](#set_orientation) | Network layouts and mobility | Set the orientation of nodes from their motion, or to a given value |
| [path](#path) | Site-specific simulation tools | Class for one propagation path: interaction points, transfer coefficients and interaction types |
| [calc_diffraction_gain](#calc_diffraction_gain) | Site-specific simulation tools | Calculate diffraction gain for multiple TX-RX pairs using a 3D triangular mesh |
| [colormap](#colormap) | Site-specific simulation tools | Generate a colormap matrix with RGB values |
| [combine_irs_coord](#combine_irs_coord) | Site-specific simulation tools | Combine path interaction coordinates for IRS-assisted TX → RX channels |
| [coord2path](#coord2path) | Site-specific simulation tools | Convert path interaction coordinates into FBS/LBS positions, path length, and angles |
| [cube](#cube) | Site-specific simulation tools | Construct a triangulated cube mesh |
| [generate_diffraction_paths](#generate_diffraction_paths) | Site-specific simulation tools | Generate elliptic propagation paths and weights for diffraction gain estimation |
| [icosphere](#icosphere) | Site-specific simulation tools | Construct a geodesic polyhedron from recursive icosahedron subdivision |
| [interface_gain](#interface_gain) | Site-specific simulation tools | Linear gain of the lumped penetration loss of entering a material |
| [medium_gain](#medium_gain) | Site-specific simulation tools | Linear gain of a ray traversing a homogeneous lossy medium |
| [mesh_check](#mesh_check) | Site-specific simulation tools | Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh |
| [mitsuba_xml_file_write](#mitsuba_xml_file_write) | Site-specific simulation tools | Write a triangular mesh to a Mitsuba 3 XML scene file |
| [obj_file_read](#obj_file_read) | Site-specific simulation tools | Read a Wavefront `.obj` file and extract geometry, visual materials, and EM/acoustic materials |
| [obj_file_write](#obj_file_write) | Site-specific simulation tools | Write a triangulated Wavefront .obj (and .mtl) file |
| [path_to_tube](#path_to_tube) | Site-specific simulation tools | Convert a 3D path into a tube surface mesh for visualization |
| [plane](#plane) | Site-specific simulation tools | Construct a triangulated plane mesh |
| [point_cloud_aabb](#point_cloud_aabb) | Site-specific simulation tools | Compute the axis-aligned bounding boxes (AABB) of a 3D point cloud |
| [point_cloud_segmentation](#point_cloud_segmentation) | Site-specific simulation tools | Reorganize a point cloud into spatial sub-clouds for efficient processing |
| [point_cloud_split](#point_cloud_split) | Site-specific simulation tools | Split a point cloud into two sub-clouds along a spatial axis |
| [point_inside_mesh](#point_inside_mesh) | Site-specific simulation tools | Test whether 3D points are inside a triangle mesh using raycasting |
| [polmat_update](#polmat_update) | Site-specific simulation tools | Thread a polarization transfer (Jones) matrix along a ray path |
| [ray_commit](#ray_commit) | Site-specific simulation tools | Commit the paths of a launch configuration that reach a receiver |
| [ray_init](#ray_init) | Site-specific simulation tools | Seed a sphere of rays from a point source |
| [ray_mesh_interact](#ray_mesh_interact) | Site-specific simulation tools | Calculate reflection, transmission, or refraction of EM/acoustic waves at mesh surfaces |
| [ray_point_intersect](#ray_point_intersect) | Site-specific simulation tools | Calculate intersections of ray beams with points in 3D space |
| [ray_progress](#ray_progress) | Site-specific simulation tools | Advance a ray set by one interaction, spawning reflected, transmitted, and subdivided rays |
| [ray_state_update](#ray_state_update) | Site-specific simulation tools | Per-ray medium state machine with closed-form thin-slab (Fabry-Pérot) resolution |
| [ray_subdivide_flag](#ray_subdivide_flag) | Site-specific simulation tools | Compute the per-ray subdivision decision from the beam-tube footprint at the first bounce |
| [ray_triangle_intersect](#ray_triangle_intersect) | Site-specific simulation tools | Compute ray-triangle intersections in 3D using the Möller–Trumbore algorithm |
| [refractive_index](#refractive_index) | Site-specific simulation tools | Real refractive index of a homogeneous medium |
| [subdivide_rays](#subdivide_rays) | Site-specific simulation tools | Subdivide ray beams into four smaller sub-beams |
| [subdivide_triangles](#subdivide_triangles) | Site-specific simulation tools | Subdivide triangles into smaller triangles |
| [triangle_mesh_aabb](#triangle_mesh_aabb) | Site-specific simulation tools | Calculate the axis-aligned bounding box (AABB) of a triangle mesh and its sub-meshes |
| [triangle_mesh_segmentation](#triangle_mesh_segmentation) | Site-specific simulation tools | Reorganize a 3D triangular mesh into spatially clustered sub-meshes for faster processing |
| [triangle_mesh_split](#triangle_mesh_split) | Site-specific simulation tools | Split a 3D triangular mesh into two sub-meshes along a given axis |
| [write_png](#write_png) | Site-specific simulation tools | Write a data matrix to a color-coded PNG file |
| [sos_acf_2d](#sos_acf_2d) | Sum-of-sinusoids random number generator | Target ACF on a 2-D grid |
| [sos_acf_approx](#sos_acf_approx) | Sum-of-sinusoids random number generator | ACF produced by a set of sinusoids |
| [sos_acf_estimate](#sos_acf_estimate) | Sum-of-sinusoids random number generator | Monte-Carlo estimate of the ACF of one generator |
| [sos_acfi](#sos_acfi) | Sum-of-sinusoids random number generator | Target ACF at given distances |
| [sos_calc_mse](#sos_calc_mse) | Sum-of-sinusoids random number generator | Approximation error of the ACF of a set of sinusoids |
| [sos_generate](#sos_generate) | Sum-of-sinusoids random number generator | Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF |
| [sos_init](#sos_init) | Sum-of-sinusoids random number generator | Draw random phases and a random rotation for a set of sum-of-sinusoids generators |
| [sos_map](#sos_map) | Sum-of-sinusoids random number generator | Spatially correlated random values on a regular grid |
| [sos_preset](#sos_preset) | Sum-of-sinusoids random number generator | Spatial frequencies and ACF of a predefined sum-of-sinusoids generator |
| [sos_rand](#sos_rand) | Sum-of-sinusoids random number generator | Spatially correlated Uniform distributed random numbers |
| [sos_randi](#sos_randi) | Sum-of-sinusoids random number generator | Spatially correlated integer random numbers |
| [sos_randn](#sos_randn) | Sum-of-sinusoids random number generator | Spatially correlated Normal distributed random numbers |
| [sos_remove_bias](#sos_remove_bias) | Sum-of-sinusoids random number generator | Remove the sample mean of sum-of-sinusoids generators over a set of positions |
| [sos_val](#sos_val) | Sum-of-sinusoids random number generator | Spatially correlated random values at given positions |

---

<a id="sec-antennas-transducers-and-patterns"></a>
# Antennas, transducers and patterns

The functions of this section create, inspect, transform and store antenna and acoustic arrays. They share one data
structure, [arrayant](#arrayant): complex polarimetric patterns of the elements on an azimuth and elevation grid, the element
positions and the port weights. The channel functions take it as transmit and receive antenna.

**Terms** (full list in the [Glossary](#glossary)):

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
- **Port weights**: the fixed complex feed network $w_{i,p}$ from element $i$ to port $p$, `[n_elements, n_ports]`. It
  is not the mutual coupling between elements. Empty means identity (one port per element)
- **Element position**: local Cartesian coordinates in m, `[3, n_elements]`; empty means all at the origin
- **Multi-frequency array**: a `std::vector` of arrayants, one entry per `center_freq`, with equal grids, element
  positions and port weight sizes ([is_valid](#is_valid)). [interpolate_pattern](#interpolate_pattern) and [apply_port_weights](#apply_port_weights) interpolate over
  frequency between the entries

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
| Transform | [apply_port_weights](#apply_port_weights), [rotate_pattern](#rotate_pattern), [trim_pattern](#trim_pattern) |
| Edit and combine | [join_arrays](#join_arrays), [copy_element](#copy_element), [set_element_pos](#set_element_pos) |
| Check, store, show | [is_valid](#is_valid), [qdant_write](#qdant_write), [export_pattern_obj](#export_pattern_obj) |

Arrays are stored in the [QDANT file format](formats/qdant.md).

---
<a id="arrayant"></a>
## arrayant
Class for storing and manipulating an array of antenna or acoustic elements

Also in: [MATLAB](quadriga_lib_api_mex.md#arrayant) · [Python](quadriga_lib_api_python.md#arrayant)

- An antenna or acoustic array: the patterns of its elements on an azimuth and elevation grid, the element positions
  and the port weights (section overview, "Terms")
- Created by [generate_antenna](#generate_antenna), [generate_irs](#generate_irs), [generate_speaker](#generate_speaker) and [qdant_read](#qdant_read); the other functions of
  this section and the channel functions take it; a multi-frequency array is a `std::vector` of arrayants

### Attributes:
| Attribute                                     | Size                                   | Description                                                    |
| --------------------------------------------- | -------------------------------------- | -------------------------------------------------------------- |
| `arma::Cube<std::complex<dtype>> e_theta`     | `[n_elevation, n_azimuth, n_elements]` | e-theta (vertical) field                                       |
| `arma::Cube<std::complex<dtype>> e_phi`       | `[n_elevation, n_azimuth, n_elements]` | e-phi (horizontal) field                                       |
| `arma::Col<dtype> azimuth_grid`               | `[n_azimuth]`                          | Azimuth angles in rad, in $[-\pi, \pi]$, strictly increasing |
| `arma::Col<dtype> elevation_grid`             | `[n_elevation]`                        | Elevation angles in rad, in $[-\pi/2, \pi/2]$, strictly increasing |
| `arma::Mat<dtype> element_pos`                | `[3, n_elements]` or empty             | Element positions relative to the phase center, in m           |
| `arma::Mat<std::complex<dtype>> port_weights` | `[n_elements, n_ports]` or empty       | Port weights                                                   |
| `dtype center_freq`                           | scalar                                 | Center frequency in Hz, finite and >= 0, or NaN; 0 or NaN: no phase between the elements; default 299792458 |
| `std::string name`                            | string                                 | Name of the antenna array object                               |

### Member functions:
| Function                                                  | Description                                                                                                                                                         |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `.n_elevation()`                                          | Number of elevation angles                                                                                                                                          |
| `.n_azimuth()`                                            | Number of azimuth angles                                                                                                                                            |
| `.n_elements()`                                           | Number of antenna elements                                                                                                                                          |
| `.n_ports()`                                              | Number of ports (columns of port weights)                                                                                                                        |
| `.reset()`                                                | Empties all data; `center_freq` returns to its default, `name` is kept                                                                                              |
| `.set_size(n_elevation, n_azimuth, n_elements, n_ports)` | Resizes all members (`arma::uword` sizes); no-op if they match; after a resize `element_pos` is zero, `port_weights` identity, field data undefined |
| `.is_valid()`                                             | `std::string`: empty if the object is valid, else an error message                                                                                                  |

### Notes:
- **Empty members**: all functions give the same results for an empty `element_pos` and empty port weights as for
  zeros and identity, except the IRS array of [get_channels_irs](#get_channels_irs), whose port weights hold the IRS weights and must be
  given
- **Multi-frequency**: in a multi-frequency vector all entries use the same form, either empty or given (see
  [is_valid](#is_valid))
- **Value range**: field values and port weights must be finite with magnitudes below about 1e18; larger values overflow
  in the interpolation and in the channel functions and give NaN results
- **Validation**: `is_valid()` always checks the data: sizes of all members, ranges and order of the angle grids, sizes
  of element positions and port weights, and `center_freq`. A passing check marks the object as validated: the library
  functions then skip the full check, except for `center_freq`, which is always tested, as long as no data member was
  reallocated or resized; values changed in place after the check are not seen by them
- **Threads and copies**: the mark is updated atomically, so `is_valid()` may be called while other threads read the
  object; a copy is marked if its source passes the full check, a moved-to object takes over the mark of its source

### See also:
- [is_valid](#is_valid) (checks a multi-frequency vector)
- [generate_antenna](#generate_antenna), [generate_speaker](#generate_speaker) (create arrays)
- [qdant_read](#qdant_read), [qdant_write](#qdant_write) (load and store arrays)

---
<a id="apply_port_weights"></a>
## apply_port_weights
Apply the port weights of an antenna array: one pattern per port

Also in: [MATLAB](quadriga_lib_api_mex.md#apply_port_weights) · [Python](quadriga_lib_api_python.md#apply_port_weights)

- Combines the elements of an array into one pattern per port, for beamforming and to speed up MIMO channel computation
- Each port pattern is the weighted sum of the element fields from the section overview, evaluated on the output grid
  and including the phase of each element position
- The result has one element per port and identity port weights; its elements are at the origin, or at the centers
  of their ports with `center_ports`

### Declarations:
```cpp
quadriga_lib::arrayant<dtype> quadriga_lib::apply_port_weights(
    const arrayant<dtype> &ant,
    const double_list &azimuth_grid_new = {},
    const double_list &elevation_grid_new = {},
    double propagation_speed = 299792458.0,
    bool center_ports = false);

std::vector<quadriga_lib::arrayant<dtype>> quadriga_lib::apply_port_weights(
    const std::vector<arrayant<dtype>> &arrayant_vec,
    const double_list &azimuth_grid_new = {},
    const double_list &elevation_grid_new = {},
    const double_list &freq_new = {},
    double propagation_speed = 299792458.0,
    bool center_ports = false);
```

### Inputs:
- **`ant`** — Valid arrayant
- **`arrayant_vec`** — Vector form: non-empty vector of arrayant objects that passes [is_valid](#is_valid); with more than one
  entry, each `center_freq` > 0
- **`azimuth_grid_new`** *(optional)* — Output azimuth grid in rad; empty: the input grid (of the first entry)
- **`elevation_grid_new`** *(optional)* — Output elevation grid in rad; empty: the input grid (of the first entry)
- **`freq_new`** *(optional)* — Vector form: output frequencies in Hz, positive and finite; empty: the `center_freq` of
  the entries, one output per input entry; `[n_freq_new]`
- **`propagation_speed`** *(optional)* — Wave propagation speed $c$ in m/s, positive and finite; the default is the
  speed of light for radio waves, use about 343 for acoustic arrays (e.g. from [generate_speaker](#generate_speaker))
- **`center_ports`** *(optional)* — If `true`, places each port $p$ at the power-weighted center of its elements,
  $\sum_i \lvert w_{i,p} \rvert^2 x_i / \sum_i \lvert w_{i,p} \rvert^2$, with the phase referenced there; a port with
  zero weights stays at the origin; vector form: with $\lvert w_{i,p} \rvert^2$ averaged over the entries, one position
  for all output frequencies. A plane-wave channel is unchanged, and the slower phase over angle makes interpolation
  of coupled sub-arrays more accurate

### Returns:
- New `arrayant` with `n_ports` elements, each holding the pattern of that port; `name` is kept, and so is `center_freq`
  in the single form; vector form: `n_freq_new` such entries, each with its output frequency as `center_freq`

### Notes:
- **Frequency interpolation** (vector form): the fields are interpolated over frequency as in [interpolate_pattern](#interpolate_pattern),
  the port weights spherically between the two entries that bracket the output frequency. Output frequencies outside the
  entries take the nearest entry. The position phase uses the output frequency

### See also:
- [generate_antenna](#generate_antenna) (creates arrays with port weights)
- [interpolate_pattern](#interpolate_pattern) (evaluates the element patterns without the port weights)
- [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth) (work per element, so they measure the port patterns of the result)
- [rotate_pattern](#rotate_pattern) (turns the combined pattern)

---
<a id="calc_aperture"></a>
## calc_aperture
Size of an antenna array in [m] in its horizontal and vertical dimension

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_aperture) · [Python](quadriga_lib_api_python.md#calc_aperture)

- The span of the element positions between the outer element centres: `D_h` along the local y-axis, `D_v` along the
  local z-axis; a single element gives 0
- The array size of TR 38.901 eq. (7.6-8), from which [init_link_states](#init_link_states) sets the number of rays of the `_LB`
  methods

### Declarations:
```cpp
arma::Col<dtype> quadriga_lib::calc_aperture(
    const arrayant<dtype> &ant);

arma::Mat<dtype> quadriga_lib::calc_aperture(
    const std::vector<arrayant<dtype>> &arrayant_vec);
```

### Inputs:
- **`ant`** — Valid arrayant
- **`arrayant_vec`** — Vector form: non-empty vector of `n_freq` arrayant objects that passes [is_valid](#is_valid); column
  `i_freq` of the output holds the size of `arrayant_vec[i_freq]`

### Returns:
- `[D_h, D_v]` in [m]; `[2]`, vector form `[2, n_freq]`

### Example:
```cpp
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 4});

// 4 x 4 elements at lambda / 2: 1.5 lambda in both dimensions
arma::vec size_m = quadriga_lib::calc_aperture(bs);
```

### See also:
- [generate_antenna](#generate_antenna) (arrays with element positions)
- [init_link_states](#init_link_states) (number of rays from the bandwidth and the BS array)

---
<a id="calc_beamwidth"></a>
## calc_beamwidth
Calculate the beamwidth and pointing angles of the elements of an antenna array in degrees

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_beamwidth) · [Python](quadriga_lib_api_python.md#calc_beamwidth)

- Measures the width of the main lobe of each element in azimuth and elevation at a threshold below its peak, and the
  direction of the peak
- Calculated per element, not per port: the port weights are ignored

### Declarations:
```cpp
void quadriga_lib::calc_beamwidth(
    const arrayant<dtype> &ant,
    const uint_list &i_element = {},
    double threshold_dB = 3.010299956639812,
    arma::Col<dtype> *beamwidth_az_deg = nullptr,
    arma::Col<dtype> *beamwidth_el_deg = nullptr,
    arma::Col<dtype> *az_point_ang_deg = nullptr,
    arma::Col<dtype> *el_point_ang_deg = nullptr);

void quadriga_lib::calc_beamwidth(
    const std::vector<arrayant<dtype>> &arrayant_vec,
    const uint_list &i_element = {},
    double threshold_dB = 3.010299956639812,
    arma::Mat<dtype> *beamwidth_az_deg = nullptr,
    arma::Mat<dtype> *beamwidth_el_deg = nullptr,
    arma::Mat<dtype> *az_point_ang_deg = nullptr,
    arma::Mat<dtype> *el_point_ang_deg = nullptr);
```

### Inputs:
- **`ant`** — Valid arrayant
- **`arrayant_vec`** — Vector form: non-empty vector of `n_freq` arrayant objects that passes [is_valid](#is_valid); column
  `i_freq` of each output holds the results of `arrayant_vec[i_freq]`
- **`i_element`** *(optional)* — Element indices, 0-based, duplicates allowed; empty: all elements; `[n_out]`
- **`threshold_dB`** *(optional)* — Threshold below the peak in dB, positive and finite; the default is
  half power, $10 \log_{10} 2 = 3.0103$ dB; use 3 for widths defined at 3 dB, as in TR 38.901, and 6 for the coverage
  angle of loudspeakers between the -6 dB points

### Outputs:
- **`beamwidth_az_deg`** *(optional)* — Azimuth beamwidth in degrees; `[n_out]`, vector form `[n_out, n_freq]`
- **`beamwidth_el_deg`** *(optional)* — Elevation beamwidth in degrees; `[n_out]`, vector form `[n_out, n_freq]`
- **`az_point_ang_deg`** *(optional)* — Azimuth pointing angle of the main beam in degrees; `[n_out]`, vector form
  `[n_out, n_freq]`
- **`el_point_ang_deg`** *(optional)* — Elevation pointing angle of the main beam in degrees; `[n_out]`, vector form
  `[n_out, n_freq]`

### Example:
```cpp
auto ant = quadriga_lib::generate_antenna<double>("custom", 1.0, NAN, {30.0, 20.0});
arma::vec bw_az, bw_el;
quadriga_lib::calc_beamwidth(ant, {}, 3.0103, &bw_az, &bw_el); // half power: about 30 and 20 degrees
```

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

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_directivity) · [Python](quadriga_lib_api_python.md#calc_directivity)

- Measures how strongly an element concentrates its power: $D = 10 \log_{10}(P_\mathrm{max} / \bar{P})$ with the peak
  radiation intensity $P_\mathrm{max}$ and its mean $\bar{P}$ over the sphere; an isotropic radiator has 0 dBi
- Calculated per element, not per port: the port weights are ignored

### Declarations:
```cpp
arma::Col<dtype> quadriga_lib::calc_directivity(
    const arrayant<dtype> &ant,
    const uint_list &i_element = {});

arma::Mat<dtype> quadriga_lib::calc_directivity(
    const std::vector<arrayant<dtype>> &arrayant_vec,
    const uint_list &i_element = {});
```

### Inputs:
- **`ant`** — Valid arrayant
- **`arrayant_vec`** — Vector form: non-empty vector of `n_freq` arrayant objects that passes [is_valid](#is_valid); column
  `i_freq` of the output holds the results of `arrayant_vec[i_freq]`
- **`i_element`** *(optional)* — Element indices, 0-based, duplicates allowed; empty: all elements; `[n_out]`

### Returns:
- Directivity in dBi; `[n_out]`, vector form `[n_out, n_freq]`

### Example:
```cpp
auto ant = quadriga_lib::generate_antenna<double>("dipole");
arma::vec directivity_dBi = quadriga_lib::calc_directivity(ant); // about 1.76 dBi
```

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

Also in: [MATLAB](quadriga_lib_api_mex.md#copy_element) · [Python](quadriga_lib_api_python.md#copy_element)

- Copies the pattern and the position of one element in place, e.g. to build an array from a single element; the port
  weights of existing elements do not change
- A destination beyond the last element enlarges the array. Each added element gets its own new port with weight 1;
  added elements that are not a destination have a zero pattern and position

### Declarations:
```cpp
void quadriga_lib::copy_element(
    arrayant<dtype> &ant,
    arma::uword i_source,
    const uint_list &i_target);

void quadriga_lib::copy_element(
    std::vector<arrayant<dtype>> &arrayant_vec,
    arma::uword i_source,
    const uint_list &i_target);
```

### Inputs:
- **`ant`** — Valid arrayant; updated in place
- **`arrayant_vec`** — Vector form: non-empty vector of valid arrayant objects; the same copy is made in every entry;
  updated in place
- **`i_source`** — Index of the element to copy, 0-based; must be below `n_elements`
- **`i_target`** — Destination indices, 0-based, not empty; a single index is passed as `{i}`; the largest `arma::uword`
  (e.g. `-1` cast to unsigned) throws

### Example:
```cpp
auto ant = quadriga_lib::generate_antenna<double>("dipole");
quadriga_lib::copy_element(ant, 0, {1, 2, 3}); // 4 identical elements
ant.element_pos.row(1) = arma::rowvec({-0.75, -0.25, 0.25, 0.75});
```

### Notes:
- **Empty members**: when the array grows, an empty `element_pos` and empty port weights are first written out as zeros
  and identity, so that all elements can be edited afterward; otherwise they stay empty

### See also:
- [set_element_pos](#set_element_pos) (sets the positions of the copies in all entries of a vector)
- [join_arrays](#join_arrays) (joins two arrays)

---
<a id="export_pattern_obj"></a>
## export_pattern_obj
Export antenna pattern geometry to a Wavefront OBJ file for 3D visualization

Also in: [MATLAB](quadriga_lib_api_mex.md#export_pattern_obj) · [Python](quadriga_lib_api_python.md#export_pattern_obj)

- Writes the power pattern of each element as a colored 3D surface, one object per element, placed at its position in
  `element_pos`
- The distance of the surface from the element is linear in the level in dB: `object_radius` at the peak over all
  exported elements, 0 at `directivity_range_dB` below it. The color shows the same level

### Declaration:
```cpp
void quadriga_lib::export_pattern_obj(
    const std::string &fn,
    const arrayant<dtype> &ant,
    double directivity_range_dB = 30.0,
    const std::string &colormap = "jet",
    double object_radius = 1.0,
    arma::uword icosphere_n_div = 4,
    const uint_list &i_element = {});
```

### Inputs:
- **`fn`** — Output OBJ file name, must end in `.obj`; the colormap is written to a `.mtl` file of the same name;
  existing files are overwritten
- **`ant`** — Valid arrayant; the exported elements must have finite field values and must not be zero in all directions
- **`directivity_range_dB`** *(optional)* — Range of the plot below the peak in dB, finite and not 0; the sign is
  ignored
- **`colormap`** *(optional)* — Colormap name; see [colormap](#colormap) for the supported maps
- **`object_radius`** *(optional)* — Radius of the surface at the peak in m, positive and finite
- **`icosphere_n_div`** *(optional)* — Subdivisions of the [icosphere](#icosphere) that carries the surface; higher = finer mesh
  with $20 n^2$ faces
- **`i_element`** *(optional)* — Element indices to export, 0-based; empty: all elements

### See also:
- [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth) (the same pattern as numbers)
- [colormap](#colormap) (the available color scales)
- [export_channel_obj](#export_channel_obj) (exports propagation paths to an OBJ file)

---
<a id="generate_antenna"></a>
## generate_antenna
Generate an antenna array of a given type

Also in: [MATLAB](quadriga_lib_api_mex.md#generate_antenna) · [Python](quadriga_lib_api_python.md#generate_antenna)

- Creates every built-in antenna: single elements, uniform linear arrays, 3GPP TR 38.901 panel arrays, and the
  handheld UT and CPE devices; [generate_irs](#generate_irs) creates reflecting surfaces. `type` selects the antenna; the other
  inputs set its parameters
- The result is an [arrayant](#arrayant) with one pattern per element, the element positions and the port weights. Ports stay
  separate from the elements unless `apply_weights` is set; [apply_port_weights](#apply_port_weights) combines them later
- Panel inputs use the TR notation: `P` polarizations, `M` rows, `N` columns, `Mg` and `Ng` panels, and `M_P`, `N_P`
  ports per panel and polarization
- Tuple inputs may be partial: entries left off at the end or set to NaN (0 in `panel`, `pol`, `ports`) take their
  default, e.g. `panel = {4, 8}` is one panel of 4 rows and 8 columns; in `steer`, NaN disables a beam
- An input that the selected type does not take throws

### Declaration:
```cpp
quadriga_lib::arrayant<dtype> quadriga_lib::generate_antenna(
    const std::string &type,
    double res = NAN,
    double center_freq = 299792458.0,
    const double_list &element = {},
    const uint_list &panel = {},
    const double_list &spacing = {},
    const uint_list &pol = {},
    const uint_list &ports = {},
    const double_cube &steer = {},
    const double_list &device_size = {},
    const uint_list &locations = {},
    arma::uword grip = 0,
    const quadriga_lib::arrayant<dtype> &pattern = quadriga_lib::arrayant<dtype>(),
    bool apply_weights = false);
```

### Inputs:
- **`type`** — Antenna type:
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
- **`res`** *(optional)* — Antenna pattern sampling grid resolution in degrees; 0.1 to 90; the grid has
  `floor(360 / res)` azimuth and `floor(180 / res)` elevation steps; NaN or <= 0: 10° for `iso` and `xpol`, 1°
  otherwise; ignored if `pattern` is given
- **`center_freq`** *(optional)* — Center frequency in Hz; positive and finite; NaN: 299792458 (wavelength 1 m)
- **`element`** *(optional)* — Element parameters per type:
  - `custom` `[az_3dB, el_3dB, floor_dB]`: half-power beamwidths in degrees (> 0, Inf: no taper); floor of the power
    pattern as a positive attenuation in dB below the peak (10: 10 dB below the peak; Inf: no floor); default
    `[90, 90, Inf]`
  - `3GPP` `[phi_3dB, theta_3dB, SLA_V, A_max, G_max]` of TR 38.901 Table 7.3-1: beamwidths in degrees (> 0, Inf: no
    taper); SLA_V and A_max as positive attenuations in dB below the peak, as in the TR (>= 0, Inf: no limit); G_max in
    dBi (finite or NaN); default `[65, 65, 30, 30, 8]`; not together with `pattern`
  - `3GPP-UT`: the same tuple, default `[125, 125, 22.5, 22.5, 5.3]` (Table 7.3-2); `3GPP-CPE`: default
    `[90, 90, 25, 25, 5]`; `[Inf, Inf, NaN, NaN, 0]` is isotropic
- **`panel`** *(optional)* — `[M, N, Mg, Ng]`: elements per column, columns per panel, panels per column, panels per
  row; default 1; at most 1e7 elements per polarization (`ula`: `panel = 8` is a vertical column, `[1, 8]` a horizontal
  row)
- **`spacing`** *(optional)* — `[d_V, d_H, d_gV, d_gH]` in wavelengths: vertical and horizontal element spacing,
  vertical and horizontal panel spacing; finite and >= 0 (0 places elements or panels at the same position); default
  `[0.5, d_V, M·d_V, N·d_H]`
- **`pol`** *(optional)* — `[polarization, model]`. Polarization: 1 = one element (ζ = 0°, vertical), 2 = two elements
  (ζ = 0° and 90°), 3 = two elements (ζ = +45° and -45°). Model of TR 38.901 clause 7.3.2: 1 = the element pattern is
  turned by ζ about its boresight (Model-1, eq. 7.3-3), 2 = the power pattern is kept and the field is split by ζ
  (Model-2, eq. 7.3-4, 7.3-5). Default `[1, 1]`; for `3GPP-UT` with polarization 2 or 3 the default model is 2, which
  gives the reference fields of the handheld model (eq. 7.3-6).
- **`ports`** *(optional)* — `[M_P, N_P]`: ports (transceiver units, TXRUs) per column and per row of a panel and
  polarization; must divide `M` and `N`; default `[M, N]` (one port per element)
- **`steer`** *(optional)* — Beams of the sub-arrays, one `[tilt, pan, gain]` per row: azimuth `pan` and elevation
  `-tilt` in degrees, -90 to 90; gain in dB, -300 to 300, scales the port weights (0: unit power). `[n_beams, 1..3]`:
  all panels get all beams; `[n_beams, 1..3, Mg·Ng]`: one slice per panel (order `mg`, `ng`). Omitted columns: 0; NaN
  in a row disables the beam; default: one beam `[0, 0, 0]`. A non-zero tilt needs `M_P < M`, a non-zero pan `N_P < N`
- **`device_size`** *(optional)* — `[X, Y, Z]` in m (depth, width, height); NaN or left off: the default; `3GPP-UT`
  `[0.15, 0.07, 0]` with X, Y > 0 and Z = 0, `3GPP-CPE` `[0, 0.2, 0.2]` with X = 0 and Y, Z >= 0
- **`locations`** *(optional)* — TR location labels (`3GPP-UT` 1 to 8, `3GPP-CPE` 1 to 9), not 0-based indices; any
  order, repeats allowed; default all
- **`grip`** *(optional)* — Grip of a handheld UT (`3GPP-UT`, TR 38.901 clause 7.6.14.2): 0 = none, 1 = one hand,
  2 = dual hand, 3 = head and one hand; a code, not an index; default 0
- **`pattern`** *(optional)* — Element to use instead of the default element: its field patterns (`e_theta`,
  `e_phi` with their grids) are copied to every element position; its `element_pos`, port
  weights and `center_freq` are not used, the generator sets them; a one-element pattern gets the polarizations of
  `pol`, one with several elements is a polarization set used as given and needs `pol` [1, 1]; empty (no elements): the
  element of the type; for `3GPP-UT`, a `pattern` on an irregular grid is first resampled to a regular one
- **`apply_weights`** *(optional)* — If `true`, combine each port into one pattern at its sub-array center, without the
  ports of disabled beams; needs no memory for the element patterns

### Returns:
- `quadriga_lib::arrayant<dtype>` — Antenna array object; panel arrays have `P·M·N·Mg·Ng` elements and
  `P·M_P·N_P·n_beams·Mg·Ng` ports (`ula`, `3GPP`); with `apply_weights`, one element per active port

### Example:
```cpp
// Vertically polarized isotropic antenna, 1 degree grid; custom element with 30 x 20 degree beamwidth at 299792458 Hz
auto iso = quadriga_lib::generate_antenna("iso", 1.0);
auto beam = quadriga_lib::generate_antenna("custom", 1.0, NAN, {30.0, 20.0});

// Table 7.8-2, BS config 1: two 4 x 4 panels 2.5 wavelengths apart, +/-45 deg Model-2, one port per polarization
// and panel, 12 degree electrical downtilt
auto bs = quadriga_lib::generate_antenna("3GPP", 1.0, 6.0e9, {}, {4, 4, 1, 2}, {0.5, 0.5, 2.5, 2.5}, {3, 2}, {1, 1}, {12.0, 0.0});

// FR2 panel with 8 beams per polarization and one stored pattern per port
arma::mat beams = {{0, -45}, {0, -15}, {0, 15}, {0, 45}, {15, -45}, {15, -15}, {15, 15}, {15, 45}};
auto fr2 = quadriga_lib::generate_antenna("3GPP", 1.0, 28.0e9, {}, {16, 16}, {}, {3, 2}, {1, 1}, beams, {}, {}, 0, {}, true);

// Handheld UT at the locations (1, 7, 3, 5) of Table 7.8-2A, Config B
auto ut = quadriga_lib::generate_antenna("3GPP-UT", 1.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {1, 7, 3, 5});

// The same UT held in one hand (TR 38.901 clause 7.6.14.2)
auto ut_hand = quadriga_lib::generate_antenna("3GPP-UT", 1.0, 7.0e9, {}, {}, {}, {}, {}, {}, {}, {1, 7, 3, 5}, 1);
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
  to 15.5 GHz, limits included. Other frequencies and, below 1 GHz, other locations throw. Both field components of
  each element at a location are scaled by $10^{-L/20}$, so the gain drops by L, while directivity, positions and port
  weights stay. The default `center_freq` (299792458 Hz, also for NaN) is below 1 GHz. An array holds the loss of its
  own `center_freq`; in a layout, [set_antenna](#set_antenna) with `grip` generates one array per band. The device orientation of
  a grip is set separately; [set_grip](#set_grip) draws the grips of a layout and sets both
- **`3GPP-CPE`**: `P` elements at each entry of `locations` (Fig. 7.3-6 seen from the front, in the y-z plane), facing
  +x. TR 38.901 defines no CPE element; the default is the UE element of TR 38.803 Table 5.2.3.3-1

### See also:
- [arrayant](#arrayant) (the returned data structure)
- [generate_irs](#generate_irs) (reflecting surface with its codebook)
- [apply_port_weights](#apply_port_weights) (combines the ports into patterns)
- [rotate_pattern](#rotate_pattern) (turns an antenna)
- [calc_directivity](#calc_directivity), [calc_beamwidth](#calc_beamwidth) (check the generated patterns)
- [qdant_write](#qdant_write) (stores the antenna in a file)

---
<a id="generate_irs"></a>
## generate_irs
Generate a passive reflecting surface (IRS) with a codebook

Also in: [MATLAB](quadriga_lib_api_mex.md#generate_irs) · [Python](quadriga_lib_api_python.md#generate_irs)

- Column i of the port weights is the codebook entry `i_irs = i` of [get_channels_irs](#get_channels_irs); it reflects between one Tx and
  one Rx position or direction. An end with one position or direction uses it for all entries
- Each end, Tx and Rx, is given in one of two ways, which can be mixed:
  - `tx_pos`, `rx_pos`: position in global coordinates (spherical wave, also in the near field), with `irs_pos` and
    `irs_orientation` as in [get_channels_irs](#get_channels_irs)
  - `steer_tx`, `steer_rx`: direction in the local frame of the IRS, broadside +x (plane wave)
- The weights are reflection coefficients, not a feed network. With the gain $g$ in dB, element $k$ at the local position
  $\mathbf{r}_k$ gets

  $$w_k = 10^{g/20} \, e^{j(\varphi_{tx,k} + \varphi_{rx,k})}, \quad \varphi_k = \tfrac{2\pi}{\lambda} \left( \lvert \mathbf{p} - \mathbf{r}_k \rvert - \lvert \mathbf{p} \rvert \right) \;\text{or}\; \varphi_k = -\tfrac{2\pi}{\lambda} \, \mathbf{r}_k \cdot \mathbf{u}$$

  for an end at the local position $\mathbf{p}$ or in the direction $\mathbf{u}$. This aligns the propagation phases of the
  path pair at `center_freq`, but not sign changes of the polarization coupling across the surface (possible in the near
  field); 0 dB is $\lvert w_k \rvert = 1$, no loss at the element

### Declaration:
```cpp
quadriga_lib::arrayant<dtype> quadriga_lib::generate_irs(
    double res = 5.0,
    double center_freq = 299792458.0,
    const double_list &element = {},
    const uint_list &panel = {},
    const double_list &spacing = {},
    const uint_list &pol = {},
    const double_mat &tx_pos = {},
    const double_mat &rx_pos = {},
    const double_mat &irs_pos = {},
    const double_mat &irs_orientation = {},
    const double_list &gain = {},
    const double_mat &steer_tx = {},
    const double_mat &steer_rx = {});
```

### Inputs:
- **`res`** *(optional)* — Pattern grid resolution in degrees, as in [generate_antenna](#generate_antenna); NaN or <= 0: 5
- **`element`** *(optional)* — Element as for type `custom` of [generate_antenna](#generate_antenna); default `[120, 120, Inf]`;
  the peak gain is limited by the cell area (Notes)
- **`center_freq`**, **`panel`**, **`spacing`**, **`pol`** *(optional)* — As for type `3GPP` of [generate_antenna](#generate_antenna), but
  `d_V` and `d_H` must be > 0
- **`tx_pos`**, **`rx_pos`** *(optional)* — Tx and Rx positions in m, finite; `[3, n_codebook]`, `[3, 1]` or `[1, 3]`; for an
  NLOS path the bounce next to the IRS (Notes)
- **`irs_pos`**, **`irs_orientation`** *(optional)* — IRS position in m and orientation, Euler angles (bank, tilt, heading)
  in rad; finite; `[3, 1]` or `[1, 3]`; required with `tx_pos` or `rx_pos`, otherwise not allowed
- **`gain`** *(optional)* — Reflection gain in dB, -300 to 300, applied once per reflection; negative: loss; one value or
  `[n_codebook]`; empty: 0
- **`steer_tx`**, **`steer_rx`** *(optional)* — Directions toward the Tx and the Rx instead of their positions,
  `[tilt, pan]` per row as in `steer` of [generate_antenna](#generate_antenna) (azimuth `pan`, elevation `-tilt`, in degrees, -90 to 90);
  `[n_codebook, 2]` or `[1, 2]`; one column: pan 0

### Returns:
- `quadriga_lib::arrayant<dtype>` — IRS array with `P·M·N·Mg·Ng` elements and port weights `[n_elements, n_codebook]`; the
  polarizations at a position have the same weight

### Example:
```cpp
// 32 x 32 elements at 28 GHz, one Tx and two Rx positions, 1 dB reflection loss
arma::mat rx_pos = {{12.0, 13.0}, {-4.0, -3.0}, {1.5, 1.5}};
auto irs = quadriga_lib::generate_irs(5.0, 28.0e9, {}, {32, 32}, {}, {}, {40.0, 10.0, 10.0}, rx_pos,
                                      {10.0, -5.0, 3.0}, {0.0, 0.0, 0.6}, -1.0);
```

### Notes:
- **NLOS paths**: the wave seen by the IRS comes from the bounce next to it: pass the last-bounce position of segment 1
  as `tx_pos` and the first-bounce position of segment 2 as `rx_pos`
- **Use**: only as the IRS array of [get_channels_irs](#get_channels_irs). The weights do not split a port power, so a Tx or Rx antenna
  with these weights has too much gain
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
- [get_channels_irs](#get_channels_irs) (channels over the IRS)
- [generate_antenna](#generate_antenna) (Tx and Rx antennas)

---
<a id="generate_speaker"></a>
## generate_speaker
Generate a parametric frequency-dependent loudspeaker directivity model

Also in: [MATLAB](quadriga_lib_api_mex.md#generate_speaker) · [Python](quadriga_lib_api_python.md#generate_speaker)

- Creates one [arrayant](#arrayant) per frequency with a single element at the origin. Its real-valued pattern in `e_theta` is
  the product of the driver directivity, the enclosure radiation and the bandpass frequency response; a negative value
  is a 180° phase inversion (piston side lobes, dipole rear)
- Multi-driver systems (e.g. two-way) are built by calling this function per driver and combining the results with
  [join_arrays](#join_arrays) and [set_element_pos](#set_element_pos); the crossover follows from the overlapping bandpass responses

### Declaration:
```cpp
std::vector<quadriga_lib::arrayant<dtype>> quadriga_lib::generate_speaker(
        const std::string &driver_type = "piston",
        double radius = 0.05,
        double lower_cutoff = 80.0,
        double upper_cutoff = 12000.0,
        double lower_rolloff_slope_dB = 12.0,
        double upper_rolloff_slope_dB = 12.0,
        double sensitivity_dB = 85.0,
        const std::string &radiation_type = "hemisphere",
        double hor_coverage_deg = NAN,
        double ver_coverage_deg = NAN,
        double horn_control_freq = NAN,
        double baffle_width = 0.15,
        double baffle_height = 0.25,
        const double_list &center_freq = {},
        double angular_resolution_deg = 5.0);
```

### Inputs:
- **`driver_type`** *(optional)* — Driver directivity model: `"piston"` (circular piston in a baffle, narrows with
  increasing frequency), `"horn"` (set coverage, toward omni at low frequencies) or `"omni"` (independent of frequency)
- **`radius`** *(optional)* — Effective radiating radius in m, > 0; cone or dome radius for `"piston"`, mouth radius for
  `"horn"`
- **`lower_cutoff`** *(optional)* — Lower -3 dB frequency of the bandpass in Hz, > 0
- **`upper_cutoff`** *(optional)* — Upper -3 dB frequency of the bandpass in Hz, larger than `lower_cutoff`
- **`lower_rolloff_slope_dB`** *(optional)* — Low-frequency rolloff in dB per octave, > 0; 12 is a second-order
  Butterworth filter
- **`upper_rolloff_slope_dB`** *(optional)* — High-frequency rolloff in dB per octave, > 0
- **`sensitivity_dB`** *(optional)* — On-axis sensitivity in dB SPL at 1 W and 1 m, finite; 85 dB gives unity amplitude
- **`radiation_type`** *(optional)* — Enclosure radiation model: `"monopole"` (no change), `"hemisphere"` (sealed box
  with baffle-step transition), `"dipole"` (figure-8, rear hemisphere inverted) or `"cardioid"`
- **`hor_coverage_deg`** *(optional)* — `"horn"`: horizontal coverage in degrees, below 180, between the -6 dB points at
  full pattern control; NaN or <= 0: 90°
- **`ver_coverage_deg`** *(optional)* — `"horn"`: vertical coverage in degrees, below 180, as above; NaN or <= 0: 60°
- **`horn_control_freq`** *(optional)* — `"horn"`: frequency in Hz above which the horn controls its pattern; NaN or <=
  0: $c / (2\pi a)$ with the speed of sound $c$ and $a$ = `radius`
- **`baffle_width`, `baffle_height`** *(optional)* — Baffle size in m, > 0; used by `"hemisphere"`
- **`center_freq`** *(optional)* — Frequency samples in Hz, positive and finite; `[n_freq]`; empty: third-octave bands
  `1000 · 2^(n/3)` Hz, those enclosing the cutoffs plus one more on each side, limited to 20 to 20000 Hz
- **`angular_resolution_deg`** *(optional)* — Resolution of the azimuth and elevation grid in degrees; 0.1 to 90; a
  value r gives `floor(360 / r)` azimuth and `floor(180 / r)` elevation steps

### Returns:
- `std::vector<quadriga_lib::arrayant<dtype>>` — One arrayant per frequency, with `center_freq` set to that frequency

### Example:
```cpp
arma::vec freqs = {100.0, 500.0, 1000.0, 5000.0, 10000.0};
auto spk = quadriga_lib::generate_speaker<double>("piston", 0.05, 80.0, 12000.0,
               12.0, 12.0, 85.0, "hemisphere", 0.0, 0.0, 0.0, 0.15, 0.25, freqs, 5.0);
auto horn = quadriga_lib::generate_speaker<double>("horn");
arma::vec sub_freqs = {30.0, 50.0, 80.0, 120.0, 200.0};
auto sub = quadriga_lib::generate_speaker<double>("omni", 0.13, 30.0, 200.0,
               12.0, 24.0, 92.0, "monopole", 0.0, 0.0, 0.0, 0.15, 0.25, sub_freqs, 10.0);
```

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
- [join_arrays](#join_arrays), [set_element_pos](#set_element_pos) (build multi-driver systems)
- [interpolate_pattern](#interpolate_pattern) (evaluates the model at any direction and frequency)
- [calc_beamwidth](#calc_beamwidth) (measures the coverage angle, with `threshold_dB = 6`)
- [qdant_write](#qdant_write) (stores the model in a file)

---
<a id="interpolate_pattern"></a>
## interpolate_pattern
Interpolate the polarimetric field pattern of an antenna array at given azimuth and elevation angles

Also in: [MATLAB](quadriga_lib_api_mex.md#interpolate_pattern) · [Python](quadriga_lib_api_python.md#interpolate_pattern)

- Returns the complex e-theta (vertical) and e-phi (horizontal) field of the selected elements for directions in the
  global coordinate system (GCS), with the orientation of the array and the resulting polarization rotation applied
- Between the samples of the pattern, amplitude and phase are interpolated separately (spherical interpolation)
- Vector form: for a multi-frequency array, the two entries whose center frequencies bracket each target frequency are
  interpolated and blended

### Declarations:
```cpp
void quadriga_lib::interpolate_pattern(
    const arrayant<dtype> &ant,
    const arma::Mat<dtype> &azimuth,
    const arma::Mat<dtype> &elevation,
    arma::Mat<std::complex<dtype>> &V,
    arma::Mat<std::complex<dtype>> &H,
    const uint_list &i_element = {},
    const double_cube &orientation = {},
    const double_mat &element_pos = {},
    arma::Mat<dtype> *dist = nullptr,
    arma::Mat<dtype> *azimuth_loc = nullptr,
    arma::Mat<dtype> *elevation_loc = nullptr,
    arma::Mat<dtype> *gamma = nullptr,
    int use_kernel = 0);

void quadriga_lib::interpolate_pattern(
    const std::vector<arrayant<dtype>> &arrayant_vec,
    const arma::Mat<dtype> &azimuth,
    const arma::Mat<dtype> &elevation,
    arma::Cube<std::complex<dtype>> &V,
    arma::Cube<std::complex<dtype>> &H,
    const double_list &freq_new = {},
    const uint_list &i_element = {},
    const double_cube &orientation = {},
    const double_mat &element_pos = {},
    int use_kernel = 0);
```

### Inputs:
- **`ant`** — Antenna array with `n_elements` elements
- **`arrayant_vec`** — Vector form: multi-frequency array that passes [is_valid](#is_valid), not empty; entries need not be
  sorted by frequency; with more than one entry, each `center_freq` > 0
- **`azimuth`** — Azimuth angles in GCS in rad; one row: the same angles for all outputs (planar wave), `n_out` rows:
  one angle per output (spherical wave); `[1, n_ang]` or `[n_out, n_ang]`
- **`elevation`** — Elevation angles in GCS in rad; same size as `azimuth`
- **`freq_new`** *(optional)* — Vector form: target frequencies in Hz, positive and finite; empty: the center
  frequencies of the entries in vector order; ascending or descending order is fastest; `[n_freq]`
- **`i_element`** *(optional)* — Element indices, 0-based, duplicates allowed; empty: all elements in order
  (`n_out = n_elements`); `[n_out]`
- **`orientation`** *(optional)* — Euler angles (bank, tilt, heading) of the array, for all outputs and angles, per
  output, per angle, or both, applied at all frequencies; empty: no rotation; `[3, 1, 1]` or `[1, 3, 1]`,
  `[3, n_out, 1]`, `[3, 1, n_ang]` or `[3, n_out, n_ang]`
- **`element_pos`** *(optional)* — Element positions in local antenna coordinates, used for `dist`; empty: the columns
  `i_element` of `ant.element_pos`, zeros if that is empty; vector form: checked for its size only, since no output
  depends on the positions; `[3, n_out]`; `[1, 3]` is one position
- **`use_kernel`** *(optional)* — Kernel: 0 = auto, 1 = GENERIC, 2 = AVX2 (throws if unavailable or if the pattern has
  more than `INT_MAX / 2` samples); other values throw

### Outputs:
- **`V`** — e-theta (vertical) field; `[n_out, n_ang]`, vector form `[n_out, n_ang, n_freq]`
- **`H`** — e-phi (horizontal) field; `[n_out, n_ang]`, vector form `[n_out, n_ang, n_freq]`
- **`dist`** *(optional)* — Distance of each element from the wavefront plane through the origin of the array; negative
  for elements closer to the source; `[n_out, n_ang]` (single form only)
- **`azimuth_loc`** / **`elevation_loc`** *(optional)* — Azimuth and elevation in the local antenna frame;
  `[n_out, n_ang]` (single form only)
- **`gamma`** *(optional)* — Polarization rotation angle from the global to the local frame; `[n_out, n_ang]` (single
  form only)

### Example:
```cpp
auto ant = quadriga_lib::generate_antenna<double>("custom");
arma::mat azimuth = {0.0, 0.5 * arma::datum::pi, -0.5 * arma::datum::pi, arma::datum::pi};
arma::mat elevation(1, azimuth.n_elem, arma::fill::zeros);
arma::cx_mat V, H;
quadriga_lib::interpolate_pattern(ant, azimuth, elevation, V, H);

auto speaker = quadriga_lib::join_arrays(woofer, tweeter); // Vectors from generate_speaker
arma::vec freq = {250.0, 1500.0, 8000.0};
arma::cx_cube Vf, Hf;
quadriga_lib::interpolate_pattern(speaker, azimuth, elevation, Vf, Hf, freq);
```

### Notes:
- **Interpolation**: linear where neighboring samples have nearly opposite phases; the azimuth grid wraps around,
  elevations outside the grid take the values of the first or last grid row
- **Frequency interpolation** (vector form): spherical interpolation of the complex values over frequency, linear where
  the two values have nearly opposite phases or one of them is zero. Target frequencies outside the range of the center
  frequencies take the nearest entry (no extrapolation). Consecutive target frequencies with the same bracketing entries
  reuse the spatial results
- **Angles**: not range-checked; values outside $[-\pi, \pi]$ and $[-\pi/2, \pi/2]$ denote the same direction; an
  elevation beyond $\pm\pi/2$ crosses the pole, so e-theta and e-phi have the opposite sign of the same direction given
  in range. NaN or infinite angles give NaN in all outputs of that angle and output, without an exception. `n_ang = 0`
  gives outputs of size `[n_out, 0]` (vector form `[n_out, 0, n_freq]`)
- **Poles**: on a pole of the local frame (a direction along the z-axis of the oriented array) the local azimuth is
  chosen so that the local and the global theta unit vectors agree: the polarization is not rotated there
- **Outputs** are resized only when their size differs, so pre-allocated outputs are written in place
- **Kernels**: GENERIC computes in the precision of `dtype`; AVX2 in single precision also for `double`, with angle errors
  of up to about 2e-6 rad, near a pole of the local frame about 2e-7 / d rad at a distance d (in rad). The field error
  follows from the angle error and the slope of the pattern: about 2e-6 of the peak for smooth patterns, up to 2e-4
  within 1e-3 rad of a pole. Auto selects GENERIC
- **Exceptions**: `std::invalid_argument` for an invalid `ant` or `arrayant_vec`, sizes that do not match, element
  indices `>= n_elements`, an unknown or unavailable kernel, and outputs that are an input, a data member of `ant` or
  another output, or share memory with one; vector form also for an empty `arrayant_vec`, target frequencies that are
  not positive and finite, and a `center_freq` of 0 or NaN in an `arrayant_vec` with more than one entry

### See also:
- [apply_port_weights](#apply_port_weights) (patterns per port instead of per element)
- [rotate_pattern](#rotate_pattern) (applies an orientation to the stored patterns)
- [join_arrays](#join_arrays), [generate_speaker](#generate_speaker) (build multi-element, multi-frequency arrays)
- [get_channels_spherical](#get_channels_spherical) (channel coefficients from the interpolated patterns)

---
<a id="is_valid"></a>
## is_valid
Validate a vector of arrayant objects for multi-frequency consistency

Not in: MATLAB, Python

- Checks that the entries can be used together as one multi-frequency array and stops at the first error
- Each entry gets the full check of its `is_valid` member, which marks a passing entry as validated. It is then compared
  with the first entry: size and values of the angle grids, number of elements, element positions, size of the port
  weights
- All entries must use the same form for `element_pos` and `port_weights`: all empty or all given;
  a mix of empty members and explicit zeros or identity is rejected
- Pattern data, `center_freq` and port weight values are not compared, since they vary with frequency

### Declaration:
```cpp
std::string quadriga_lib::is_valid(
        const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec);
```

### Input:
- **`arrayant_vec`** — Vector of arrayant objects to validate; an empty vector is reported as invalid

### Returns:
- Empty string if valid; otherwise a message that names the failing entry and property, such as
  `"Entry 3: Azimuth grid values do not match the first entry."`

### See also:
- [arrayant](#arrayant) (its `is_valid()` member checks a single object)
- [set_element_pos](#set_element_pos) (keeps the positions of all entries equal)
- [generate_speaker](#generate_speaker) (typical source of multi-frequency arrayant vectors)

---
<a id="join_arrays"></a>
## join_arrays
Join the elements of two antenna arrays into a new array

Also in: [MATLAB](quadriga_lib_api_mex.md#join_arrays) · [Python](quadriga_lib_api_python.md#join_arrays)

- Combines two arrays with identical sampling grids, e.g. the drivers of a loudspeaker; `name` and `center_freq` are
  taken from the first array
- The ports stay separate: elements of the first array connect only to its ports, and likewise for the second:
   | Element \ Port        | P1…Pp1 (first) | Pp1+1…Pp1+p2 (second) |
   | --------------------- | :------------: | :-------------------: |
   | E1…En1 (first)        |    W1 block    |           0           |
   | En1+1…En1+n2 (second) |       0        |       W2 block        |

### Declarations:
```cpp
quadriga_lib::arrayant<dtype> quadriga_lib::join_arrays(
    const arrayant<dtype> &ant_1,
    const arrayant<dtype> &ant_2);

std::vector<quadriga_lib::arrayant<dtype>> quadriga_lib::join_arrays(
    const std::vector<arrayant<dtype>> &arrayant_vec1,
    const std::vector<arrayant<dtype>> &arrayant_vec2);
```

### Inputs:
- **`ant_1`** / **`arrayant_vec1`** — First array; its elements come first in the output; vector form: must pass
  [is_valid](#is_valid)
- **`ant_2`** / **`arrayant_vec2`** — Second array with the same sampling grids; vector form: must pass [is_valid](#is_valid),
  with as many entries as the first and matching `center_freq` values at each index

### Returns:
- New `arrayant` with `n_elem1 + n_elem2` elements and `n_ports1 + n_ports2` ports; vector form: one such entry per
  frequency

### See also:
- [set_element_pos](#set_element_pos) (positions the drivers of a multi-frequency array)
- [copy_element](#copy_element) (duplicates an element within one array)
- [generate_speaker](#generate_speaker) (creates the driver models to join)
- [qdant_write](#qdant_write) (stores the joined model)

---
<a id="qdant_read"></a>
## qdant_read
Read arrayant objects from a QDANT file

Also in: [MATLAB](quadriga_lib_api_mex.md#qdant_read) · [Python](quadriga_lib_api_python.md#qdant_read)

- Loads arrays from a file in the [QDANT format](formats/qdant.md). A file can hold several arrays, each with a
  numeric ID, e.g. one per frequency of a frequency-dependent model, where `center_freq` of each entry identifies the
  frequency

### Declaration:
```cpp
std::vector<quadriga_lib::arrayant<dtype>> quadriga_lib::qdant_read(
        const std::string &fn,
        const uint_list &ids = {},
        arma::u32_mat *layout = nullptr);
```

### Inputs:
- **`fn`** — Path to the QDANT file; must not be empty
- **`ids`** *(optional)* — 1-based IDs of the entries to read, duplicates allowed; empty: the entries listed in the
  layout, each once, in order of first appearance (column-major scan), or all entries if the file has no layout

### Output:
- **`layout`** *(optional)* — The file's layout matrix of entry IDs (0 = empty slot)

### Returns:
- `std::vector<quadriga_lib::arrayant<dtype>>` — One validated arrayant per requested ID, in the order of `ids`

### Notes:
- **IDs**: the number used in the layout matrix and by [qdant_write](#qdant_write). A first entry without an `id` attribute (files
  from other tools) counts as ID 1
- **Exceptions**: `std::invalid_argument` if an ID is 0 or the file has no entry with it; `std::runtime_error` naming
  the file for a missing, unreadable or malformed file
- **Elements without data**: elements without pattern nodes read as zeros. A file whose element count is not backed by
  its data, or that exceeds the [reader limits](formats/qdant.md), throws

### See also:
- [qdant_write](#qdant_write) (writes such files)
- [generate_antenna](#generate_antenna), [generate_speaker](#generate_speaker) (create arrays without a file)

---
<a id="qdant_write"></a>
## qdant_write
Write arrayant data to a QDANT (XML) file

Also in: [MATLAB](quadriga_lib_api_mex.md#qdant_write) · [Python](quadriga_lib_api_python.md#qdant_write)

- Stores an array in a file in the [QDANT format](formats/qdant.md). A file can hold several arrays with distinct IDs
  and a layout matrix that arranges them
- Vector form: stores a frequency-dependent model in a new file, each entry holding the pattern at its `center_freq`

### Declarations:
```cpp
unsigned quadriga_lib::qdant_write(
    const std::string &fn,
    const arrayant<dtype> &ant,
    unsigned id = 0,
    const arma::u32_mat &layout = arma::u32_mat());

void quadriga_lib::qdant_write(
    const std::string &fn,
    const std::vector<arrayant<dtype>> &arrayant_vec);
```

### Inputs:
- **`fn`** — Output QDANT file name, must not be empty; an existing file is updated; vector form: must not exist (throws
  `std::runtime_error` and leaves the file unchanged)
- **`ant`** — Valid arrayant
- **`arrayant_vec`** — Vector form: non-empty vector of valid arrayant objects, written with the sequential IDs
  `1, 2, ..., n_entries` and a `[n_entries, 1]` layout of these IDs
- **`id`** *(optional)* — Target ID in the file; an entry with this ID is replaced; `0` appends with
  `max_existing_id + 1` (an error when the file holds ID 4294967295), or 1 in a new file
- **`layout`** *(optional)* — Matrix of entry IDs that arranges the file; every value must be an ID in the file (0 is
  not accepted); empty: the layout in the file is replaced by a `[1, n]` row of all IDs in file order, so a custom
  layout must be passed again with every write that should keep it

### Returns:
- ID assigned to the written antenna within the file (single form)

### Notes:
- **Pattern accuracy**: the file has single-precision-equivalent accuracy relative to the element peak, also for
  double-precision data. Pattern magnitudes (in dB) and phases (in degrees) get the fewest decimals (0 to 6) that keep
  the error of each complex sample at or below 6e-8 times the peak amplitude of its element (over `e_theta` and
  `e_phi`). Samples near the peak are accurate to about 6e-8 of their own amplitude; the relative error grows by 10 per
  20 dB below the peak (about 6e-4 at -80 dB, 6e-2 at -120 dB), while the absolute error stays below 6e-8 of the peak.
  An element at a low level is quantized relative to its own peak
- **Other values**: element positions and port weights (magnitude, phase) are written as the shortest text that reads
  back as the same float (at most 9 significant digits); sampling grids are rounded to 0.001 degree
- **Empty members**: an empty `element_pos` or empty port weights are not written; [qdant_read](#qdant_read) returns zeros and
  identity for them. Above 4096 elements the identity port weights are written, because the reader requires them in the
  file
- **Zeros**: all non-zero pattern samples are written, at any level; exact zeros are written as `-inf` dB. An element
  that is zero in both field components is written as an all `-inf` `e_theta_mag` node

### See also:
- [qdant_read](#qdant_read) (reads the file back)
- [generate_speaker](#generate_speaker) (typical source of frequency-dependent arrayant vectors)

---
<a id="rotate_pattern"></a>
## rotate_pattern
Rotate the patterns of an antenna array using Euler rotations, in place

Also in: [MATLAB](quadriga_lib_api_mex.md#rotate_pattern) · [Python](quadriga_lib_api_python.md#rotate_pattern)

- Turns the patterns, the polarization and the element positions of an array, e.g. for a mechanical downtilt. The
  rotated pattern equals, at the grid points, what [interpolate_pattern](#interpolate_pattern) returns for the unrotated pattern with the
  same `orientation`
- Port weights, `center_freq` and `name` are kept

### Declarations:
```cpp
void quadriga_lib::rotate_pattern(
    arrayant<dtype> &ant,
    const double_mat &orientation,
    unsigned usage = 0,
    const uint_list &i_element = {});

void quadriga_lib::rotate_pattern(
    std::vector<arrayant<dtype>> &arrayant_vec,
    const double_mat &orientation,
    unsigned usage = 0,
    const uint_list &i_element = {});
```

### Inputs:
- **`ant`** — Valid arrayant; updated in place
- **`arrayant_vec`** — Vector form: non-empty vector of arrayant objects; updated in place; the grid is never adjusted,
  so that all entries keep the same grid
- **`orientation`** — Euler angles (bank, tilt, heading) in rad, finite; a positive tilt turns the main beam down, as in
  3GPP TR 38.901; `[3, 1]` or `[1, 3]`
- **`usage`** *(optional)* — Rotation mode; vector form: 0 to 2, where 0 and 1 act as 3 and 4. In the single form, modes
  0 and 1 adjust the sampling grid of non-uniformly sampled patterns, which needs all elements: a subset in `i_element`
  then throws. Element positions turn in all modes except 2. For scalar acoustic fields (pressure in the real part of `e_theta` only),
  use 1 to avoid spurious polarization effects:
   | Mode | Pattern | Polarization | Grid adjustment |
   | ---- | ------- | ------------ | --------------- |
   | 0    | Yes     | Yes          | Yes             |
   | 1    | Yes     | No           | Yes             |
   | 2    | No      | Yes          | No              |
   | 3    | Yes     | Yes          | No              |
   | 4    | Yes     | No           | No              |
- **`i_element`** *(optional)* — Element indices to rotate, 0-based, no duplicates; empty: all elements

### Example:
```cpp
auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, NAN, {}, {4});
arma::vec downtilt = {0.0, 10.0 * arma::datum::pi / 180.0, 0.0}; // 10 degree mechanical downtilt
quadriga_lib::rotate_pattern(ant, downtilt);
```

### See also:
- [interpolate_pattern](#interpolate_pattern) (evaluates a pattern for an orientation without changing it)
- [calc_rotation_matrix](#calc_rotation_matrix) (rotation matrix of the orientation)
- [generate_antenna](#generate_antenna) (electrical tilt through the port weights)
- [join_arrays](#join_arrays) (joins arrays that are then rotated together)

---
<a id="set_element_pos"></a>
## set_element_pos
Set element positions for all entries in a multi-frequency arrayant vector

Not in: MATLAB, Python

- Writes the same positions to every entry in place, since [is_valid](#is_valid) requires equal positions in all entries

### Declaration:
```cpp
void quadriga_lib::set_element_pos(
        std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec,
        const double_mat &element_pos,
        const uint_list &i_element = {});
```

### Inputs:
- **`arrayant_vec`** — Non-empty vector of arrayant objects with equal element counts; updated in place; an empty
  `element_pos` of an entry is filled with zeros first
- **`element_pos`** — New (x, y, z) positions in m; `[3, n_update]` with `n_update` the length of `i_element`, or
  `n_elements` if `i_element` is empty; `[1, 3]` is one position
- **`i_element`** *(optional)* — Indices of the elements to update, 0-based; empty: all elements

### See also:
- [copy_element](#copy_element) (adds elements before their positions are set)
- [join_arrays](#join_arrays) (joins arrays, e.g. the drivers of a loudspeaker)
- [generate_speaker](#generate_speaker) (typical source of multi-frequency arrayant vectors)

---
<a id="trim_pattern"></a>
## trim_pattern
Remove zero-valued entries from antenna pattern data, reducing its size

Not in: MATLAB, Python

- Removes the azimuth columns and elevation rows without power from the sampling grid and the patterns, in place
- Positions, port weights, name and frequency are unchanged

### Declaration:
```cpp
void quadriga_lib::trim_pattern(arrayant<dtype> &ant);
```

### Input:
- **`ant`** — Valid arrayant; updated in place; to keep the original, call it on a copy (`auto b = ant;`)

### Notes:
- **Threshold**: a column or row is removed if its total power, summed over all field components and elements, does not
  exceed $10^{-12}$ times the peak power of a single sample (summed over field components and elements). The result does
  not depend on the scale of the pattern; an all-zero pattern is left unchanged
- **Neighbors**: the immediate neighbors of retained entries are also kept, unless the local grid spacing is strongly
  asymmetric (by a factor above 1.5)

### See also:
- [rotate_pattern](#rotate_pattern) (trims the grid it adjusts)
- [qdant_write](#qdant_write) (stores the reduced pattern)

---

<a id="sec-channel-data-and-processing"></a>
# Channel data and processing

A **channel** describes the propagation between a transmit and a receive antenna array: for each snapshot, a set of
propagation paths, each with a complex coefficient per antenna pair and a delay. The functions of this section store
channels in files, turn them into frequency responses, prepare them for link-level simulation, compute their statistics
and show the paths in 3D. The channels themselves come from the functions of section "Channel generators" or from
[get_channels_layout](#get_channels_layout).

**What a channel holds** ([channel](#channel)):

- The positions and orientations of the transmitter and the receiver, per snapshot or fixed
- The **coefficients** `coeff` and the **delays** `delay` of each snapshot, `[n_rx, n_tx, n_path]`
- Optionally, antenna-independent path data: path gain, path length, polarization transfer matrix, angles, scatterer
  positions and the interaction points of ray-traced paths
- Unstructured metadata: named values of any type in `par_names` / `par_data`

**Typical workflow:**

1. Generate the channels, or read them: [hdf5_read_channel](#hdf5_read_channel) from a channel file, [qrt_file_read](#qrt_file_read) from the output
   of the QRT ray tracer
2. Optionally, map the delays to a tap grid with [quantize_delays](#quantize_delays), or join the segments of a track with
   [crossfade_segments](#crossfade_segments)
3. Compute the frequency response at the subcarriers with [freq_response](#freq_response), or with [freq_response_mf](#freq_response_mf) for
   coefficients sampled at several frequencies
4. Evaluate the channels: [calc_channel_gain](#calc_channel_gain), [calc_delay_spread](#calc_delay_spread), [calc_angular_spread](#calc_angular_spread),
   [calc_rician_k_factor](#calc_rician_k_factor), [calc_xpr](#calc_xpr), or their frequency responses: [calc_eigenvalues](#calc_eigenvalues)
5. Store them with [hdf5_write_channel](#hdf5_write_channel), or show the paths with [export_channel_obj](#export_channel_obj)

**Terms** (full list in the [Glossary](#glossary)):

- **Snapshot**: one sample of the channel in time or position; `n_snap` snapshots, each with its own number of paths
- **Path**: one propagation path from the transmitter to the receiver, e.g. the LOS path, a reflection or a ray of a
  cluster
- **Coefficient**: the complex amplitude $a$ of one path for one antenna pair, with the antenna patterns, the
  polarization and the path gain
- **Delay**: the propagation delay $\tau$ of a path in s, per antenna pair `[n_rx, n_tx, n_path]` or shared by all
  pairs `[1, 1, n_path]`
- **CIR**: the channel impulse response of one snapshot, its coefficients and delays
- **Frequency response**: the channel matrix at subcarrier $k$, $H_k = \sum_l a_l \, e^{-j 2\pi f_k \tau_l}$, with
  $f_k$ the offset of the subcarrier from the carrier (the absolute frequency for `_mf`)
- **Multi-frequency channel** (suffix `_mf`): coefficients sampled at several frequencies, one entry per frequency, as
  [get_channels_multifreq](#get_channels_multifreq) produces them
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
| Path files (QRT) | [qrt_file_init](#qrt_file_init), [qrt_file_append](#qrt_file_append), [qrt_paths_from_scatterers](#qrt_paths_from_scatterers), [qrt_file_parse](#qrt_file_parse), [qrt_file_read](#qrt_file_read), [qrt_file_read_raw](#qrt_file_read_raw), [qrt_read_cache_init](#qrt_read_cache_init) |
| Frequency response | [freq_response](#freq_response), [freq_response_mf](#freq_response_mf) |
| Process | [quantize_delays](#quantize_delays), [crossfade_segments](#crossfade_segments) |
| Correlation matrices for TDL channels | [spatial_correlation](#spatial_correlation) |
| Statistics | [calc_channel_gain](#calc_channel_gain), [calc_delay_spread](#calc_delay_spread), [calc_angular_spread](#calc_angular_spread), [calc_rician_k_factor](#calc_rician_k_factor), [calc_xpr](#calc_xpr), [calc_eigenvalues](#calc_eigenvalues) |
| Show | [export_channel_obj](#export_channel_obj) |

**Conventions.** Coefficients and delays are given per snapshot as a `std::vector` of cubes. [freq_response](#freq_response),
[freq_response_mf](#freq_response_mf), [hdf5_read_channel](#hdf5_read_channel) and [hdf5_write_channel](#hdf5_write_channel) have vector forms, same-name overloads with one
entry per snapshot or slot.

---
<a id="channel"></a>
## channel
MIMO channel between a transmit and a receive array: coefficients, delays and path data per snapshot, and metadata

Also in: [MATLAB](quadriga_lib_api_mex.md#channel) · [Python](quadriga_lib_api_python.md#channel)

- The data of one link (section description, "What a channel holds"); the fields are public and set directly, e.g.
  from [get_channels_spherical](#get_channels_spherical), or read with [hdf5_read_channel](#hdf5_read_channel) and [qrt_file_read](#qrt_file_read)
- Returned by [get_channels_layout](#get_channels_layout), [get_channels_tr38901](#get_channels_tr38901), [get_channels_cdl](#get_channels_cdl), [get_channels_tdl](#get_channels_tdl),
  [get_channels_ieee_indoor](#get_channels_ieee_indoor), [get_channels_from_rays](#get_channels_from_rays) and [gbsm_single_link_channel](#gbsm_single_link_channel), read by
  [hdf5_read_channel](#hdf5_read_channel); taken by [hdf5_write_channel](#hdf5_write_channel), [channel_reverse](#channel_reverse), [crossfade_segments](#crossfade_segments),
  [export_channel_obj](#export_channel_obj) and [calc_channel_gain](#calc_channel_gain)
- Snapshot fields are `std::vector` with one entry per snapshot; an empty field is not present. `n_snap` is the largest
  number of entries of any field; positions and orientations with one column apply to all snapshots
- `.is_valid()` checks the sizes; the functions that take a channel check it first

### Attributes:
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `std::string name` | at most 255 characters | Name of the channel, default `"empty"` |
| `arma::Col<dtype> center_freq` | `[1]`, `[n_snap]` or `[]` | Center frequency in Hz |
| `arma::Mat<dtype> tx_pos` | `[3, 1]` or `[3, n_snap]` | Transmitter positions in m |
| `arma::Mat<dtype> rx_pos` | `[3, 1]` or `[3, n_snap]` | Receiver positions in m |
| `arma::Mat<dtype> tx_orientation` | `[3, 1]`, `[3, n_snap]` or `[]` | Transmitter orientation, Euler angles (bank, tilt, heading) in rad |
| `arma::Mat<dtype> rx_orientation` | `[3, 1]`, `[3, n_snap]` or `[]` | Receiver orientation, Euler angles (bank, tilt, heading) in rad |
| `std::vector<arma::Cube<std::complex<dtype>>> coeff` | per snapshot `[n_rx, n_tx, n_path]` | Coefficients; `n_rx` and `n_tx` equal in all snapshots |
| `std::vector<arma::Cube<dtype>> delay` | per snapshot `[n_rx, n_tx, n_path]` or `[1, 1, n_path]` | Delays in s, per antenna pair or shared by all pairs; a channel without coefficients has shared delays only |
| `std::vector<arma::Col<dtype>> path_gain` | per snapshot `[n_path]` | Path gain, linear, without antennas |
| `std::vector<arma::Col<dtype>> path_length` | per snapshot `[n_path]` | Path length in m from the Tx to the Rx phase center |
| `std::vector<arma::Mat<dtype>> polmat` | per snapshot `[8, n_path]` | Polarization transfer matrices, interleaved real and imaginary parts |
| `std::vector<arma::Mat<dtype>> path_angles` | per snapshot `[n_path, 4]` | Departure and arrival angles (AOD, EOD, AOA, EOA) in rad |
| `std::vector<arma::Mat<dtype>> fbs_pos` | per snapshot `[3, n_path]` | First-bounce scatterer positions in m |
| `std::vector<arma::Mat<dtype>> lbs_pos` | per snapshot `[3, n_path]` | Last-bounce scatterer positions in m |
| `std::vector<arma::Col<unsigned>> n_interact` | per snapshot `[n_path]` | Number of interactions of each path, 0 = LOS; with `interact_coord` |
| `std::vector<arma::Mat<dtype>> interact_coord` | per snapshot `[3, sum(n_interact)]` | Interaction points of the paths in m, in path order |
| `std::vector<std::string> par_names` | `[n_par]` | Names of the metadata fields |
| `std::vector<std::any> par_data` | `[n_par]` | Metadata values, of a type [any_type_id](#any_type_id) knows |
| `int initial_position` | scalar | 0-based index of the reference snapshot, mainly for internal use |

### Simple member functions:
| Method | Description |
| ------ | ----------- |
| `.n_snap()` | Number of snapshots |
| `.n_rx()` | Number of receive antennas; 0 without coefficients |
| `.n_tx()` | Number of transmit antennas; 0 without coefficients |
| `.n_path()` | Number of paths of each snapshot, `[n_snap]` |
| `.empty()` | True if the channel holds no structured data |
| `.is_valid()` | Empty string if the channel is valid, else an error message |

Computations and file I/O on a channel are free functions in this section, e.g. [calc_channel_gain](#calc_channel_gain),
[export_channel_obj](#export_channel_obj), [hdf5_write_channel](#hdf5_write_channel) and [quantize_delays](#quantize_delays).

---
<a id="calc_angular_spread"></a>
## calc_angular_spread
Calculate the azimuth and elevation angular spreads of the paths of each CIR

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_angular_spread) · [Python](quadriga_lib_api_python.md#calc_angular_spread)

- For one angle $\phi_l$, with the path powers $p_l$ normalized to sum 1 over the paths of a CIR and all deviations
  wrapped to $\pm\pi$, `definition` selects the spread:

  | `definition` | Spread | Source |
  | ------------ | ------ | ------ |
  | `"rms"` | $\sqrt{\sum_l p_l \, \Delta_l^2}$, the RMS deviation $\Delta_l = \arg e^{j (\phi_l - \bar\phi)}$ from the circular mean $\bar\phi = \arg \sum_l p_l \, e^{j \phi_l}$ | In neither TR |
  | `"25.996"` | The smallest RMS deviation from the linear mean, over all common shifts of the wrapped angles | 3GPP TR 25.996, Annex A; used in Table 7.8-2 of TR 38.901 |
  | `"38.901"` | $\sqrt{-2 \ln R}$ with $R = \lvert \sum_l p_l \, e^{j \phi_l} \rvert$; grows without limit for $R \to 0$ | 3GPP TR 38.901, Annex A.1, eq. A-1; used in Table 7.8-7 |

- Elevation and zenith angles have the same spread; non-finite angles or powers are not checked and may give NaN
- `wrapping = false`: the spreads of the given azimuth and elevation angles; near the poles, the azimuth spread
  overstates the angular spread
- `wrapping = true`: the paths are first rotated so that their power-weighted mean direction (the mean of the unit
  vectors) lies at azimuth 0 on the equator; `calc_bank_angle` then also rotates them about that direction so that
  the azimuth spread is largest (principal axis of the power-weighted covariance of the rotated angles); `orientation`
  is the direction of an antenna that sees the paths at the rotated angles `phi` and `theta`; the rotation does not
  depend on `definition`, which is applied to the rotated angles
- `quantize_deg` > 0: the deviations $\Delta_l$ from the circular mean are rounded to multiples of `quantize_deg` and
  the powers of equal deviations summed, for azimuth and elevation separately; `definition` is applied to the result

### Declaration:
```cpp
void quadriga_lib::calc_angular_spread(
    const std::vector<arma::Col<dtype>> &az,
    const std::vector<arma::Col<dtype>> &el,
    const std::vector<arma::Col<dtype>> &powers,
    const std::string &definition = "rms",
    arma::Col<dtype> *azimuth_spread = nullptr,
    arma::Col<dtype> *elevation_spread = nullptr,
    arma::Mat<dtype> *orientation = nullptr,
    std::vector<arma::Col<dtype>> *phi = nullptr,
    std::vector<arma::Col<dtype>> *theta = nullptr,
    bool wrapping = false,
    bool calc_bank_angle = false,
    double quantize_deg = 0.0);
```

### Inputs:
- **`az`** — Path azimuths in rad: one vector per CIR, each with one value per path; at least one CIR and one path per
  CIR; the number of paths may differ between the CIRs
- **`el`** — Path elevations in rad; like `az`
- **`powers`** — Path powers, linear, with a positive sum per CIR; like `az`
- **`definition`** *(optional)* — Definition of the two spreads: `"rms"`, `"25.996"` or `"38.901"`; default `"rms"` (also for `""`)
- **`wrapping`** *(optional)* — Rotate the paths to the equator before computing the spreads
- **`calc_bank_angle`** *(optional)* — Rotate them also about the mean direction, for the largest azimuth
  spread; only with `wrapping`
- **`quantize_deg`** *(optional)* — Quantization step of the angle deviations in deg; 0 = none, else finite and >= 1e-3

### Outputs:
- **`azimuth_spread`** *(optional)* — Azimuth spread in rad; `[n_cir]`
- **`elevation_spread`** *(optional)* — Elevation spread in rad; `[n_cir]`
- **`orientation`** *(optional)* — Euler angles (bank, tilt, heading) in rad of an antenna pointing at the mean
  direction (a positive tilt points down), zero without `wrapping`; `[3, n_cir]`
- **`phi`** *(optional)* — Path azimuths in rad in the frame of that antenna (as [interpolate_pattern](#interpolate_pattern)
  returns them), the input `az` without `wrapping`; one vector per CIR, like `az`
- **`theta`** *(optional)* — Path elevations in rad in that frame, the input `el` without `wrapping`; like `phi`

### See also:
- [calc_delay_spread](#calc_delay_spread) (delay spread of the same paths)
- [interpolate_pattern](#interpolate_pattern) (antenna response in the rotated frame)

---
<a id="calc_channel_gain"></a>
## calc_channel_gain
Calculate the channel gain of each snapshot, the power summed over all paths and antenna pairs

Not in: MATLAB, Python

- With coefficients: $G = \sum_{r,t,l} \lvert a_{r,t,l} \rvert^2$ over all receive and transmit antennas and paths
- Without coefficients, from `polmat` for ideal dual-polarized antennas (V and H, unit gain) at both ends:
  $G = \sum_l g_l \sum_{i} \lvert M_{l,i} \rvert^2$ over the four entries of the polarization transfer matrix of each
  path; $g_l$ is `path_gain`, else the free-space gain
  $10^{-(32.45 + 20 \log_{10}(f / \mathrm{GHz}) + 20 \log_{10}(d_l / \mathrm{m})) / 10}$ from `path_length` $d_l$ at
  `center_freq` $f$ (per snapshot if it has `n_snap` entries, 1 GHz if empty); $f$ and $d_l$ must be positive and finite.
  Without `path_gain` and `path_length`, $g_l = 1$

### Declaration:
```cpp
arma::Col<dtype> quadriga_lib::calc_channel_gain(const channel<dtype> &chan);
```

### Input:
- **`chan`** — Channel, valid (see [channel](#channel)), with `coeff` or `polmat`; a channel without snapshots
  gives an empty result

### Returns:
- Channel gain, linear, 0 for a snapshot without paths; `[n_snap]`

### See also:
- [calc_xpr](#calc_xpr) (path gain and XPR from `polmat`)
- [calc_rician_k_factor](#calc_rician_k_factor) (gain split into LOS and NLOS power)

---
<a id="calc_delay_spread"></a>
## calc_delay_spread
Calculate the RMS delay spread of each CIR from its path delays and powers

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_delay_spread) · [Python](quadriga_lib_api_python.md#calc_delay_spread)

- With the path powers $p_l$ normalized to sum 1 over the paths of a CIR, the mean delay and the RMS delay spread are

  $$\bar\tau = \sum_l p_l \, \tau_l, \qquad \sigma_\tau = \sqrt{\sum_l p_l \, (\tau_l - \bar\tau)^2}$$

- Paths more than `threshold_dB` below the strongest path of their CIR are left out
- With `granularity` > 0, the delays are first rounded to the nearest multiple of `granularity`, and the powers of
  the paths with the same rounded delay are summed
- A CIR without power gives a spread and a mean delay of 0

### Declaration:
```cpp
arma::Col<dtype> quadriga_lib::calc_delay_spread(
    const std::vector<arma::Col<dtype>> &delays,
    const std::vector<arma::Col<dtype>> &powers,
    double threshold_dB = 100.0,
    double granularity = 0.0,
    arma::Col<dtype> *mean_delay = nullptr);
```

### Inputs:
- **`delays`** — Path delays in s; `[n_cir]` vectors `[n_path]`, at least one CIR and one path per CIR; `n_path` may
  differ between the CIRs
- **`powers`** — Path powers, linear; `[n_cir]` vectors `[n_path]`
- **`threshold_dB`** *(optional)* — Power range in dB below the strongest path that is kept, > 0; Inf: all paths
- **`granularity`** *(optional)* — Spacing of the delay grid in s, finite and >= 0; 0 = no grid; with a grid, all
  delays must be finite and their span must be below $2^{53}$ grid steps

### Output:
- **`mean_delay`** *(optional)* — Mean delay $\bar\tau$ in s; `[n_cir]`

### Returns:
- RMS delay spread $\sigma_\tau$ in s; `[n_cir]`

### See also:
- [quantize_delays](#quantize_delays) (delays on a tap grid with interpolation)
- [calc_angular_spread](#calc_angular_spread) (angular spreads)

---
<a id="calc_eigenvalues"></a>
## calc_eigenvalues
Calculate the eigenvalues of the channel covariance for groups of subcarriers

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_eigenvalues) · [Python](quadriga_lib_api_python.md#calc_eigenvalues)

- The eigenvalues show how the power of a MIMO channel is spread over its spatial layers. 3GPP TR 38.901 calls them
  "PRB singular values", but they are powers, not amplitudes
- Each group holds $K$ consecutive subcarriers with the channel matrices $H_k$. Its covariance is a mean over the
  subcarriers; the mean of $H_k$ is not subtracted:

  | `tx_side` | Covariance | `n_eig` |
  | --------- | ---------- | ------- |
  | `false` (Rx side) | $\frac{1}{K} \sum_k H_k H_k^H$ | `n_rx` |
  | `true` (Tx side) | $\frac{1}{K} \sum_k H_k^H H_k$ | `n_tx` |

- All `n_eig` eigenvalues are returned, zeros included: linear powers in descending order, not normalized

### Declaration:
```cpp
arma::Cube<dtype> quadriga_lib::calc_eigenvalues(
        const std::vector<arma::Cube<std::complex<dtype>>> &hmat,
        arma::uword group_size = 12,
        bool tx_side = false);
```

### Inputs:
- **`hmat`** — Frequency response, as [freq_response](#freq_response) and [freq_response_mf](#freq_response_mf) return it; `n_snap` cubes
  `[n_rx, n_tx, n_carrier]` of the same size, not empty
- **`group_size`** *(optional)* — Subcarriers per group, a divisor of `n_carrier`: 12 = one PRB, 1 = per subcarrier,
  0 = all in one group
- **`tx_side`** *(optional)* — `false` = Rx side, `true` = Tx side

### Returns:
- Eigenvalues; `[n_eig, n_group, n_snap]` with `n_group = n_carrier / group_size`, or 1 for `group_size = 0`

### Notes:
- **Side:** for one subcarrier, both sides have the same non-zero eigenvalues; for the mean over several, they
  generally differ. Transposing the channel swaps the sides: for the uplink of [get_channels_tr38901](#get_channels_tr38901)
  (`uplink = true`), the other `tx_side` gives the downlink values
- **Rank:** a group has up to min(`n_eig`, $K$ · ports of the other side) non-zero eigenvalues, which can be more than
  min(`n_rx`, `n_tx`)
- **TR 38.901 calibration** (v19.5.0, Tables 7.8-2, 7.8-4 and 7.8-6A to C): use channels with `link_gain = false` and
  12 contiguous subcarriers per PRB, and plot 10 log10 of the values or of their ratios to the largest one; the TR does
  not name the side. Tables 7.8-6A to C use min(BS ports, UT ports) values: all of the side with fewer ports, or the same
  number of largest values of the other side (generally different values)
- Covariances and eigenvalues are computed in double precision
- NaN and Inf entries are not checked: all values of a group with such an entry are NaN, other groups are unaffected

### See also:
- [freq_response](#freq_response), [freq_response_mf](#freq_response_mf) (frequency response)
- [get_channels_tr38901](#get_channels_tr38901) (channels of the TR 38.901 scenarios)

---
<a id="calc_rician_k_factor"></a>
## calc_rician_k_factor
Calculate the Rician K-factor of each CIR, the ratio of the LOS to the NLOS power

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_rician_k_factor) · [Python](quadriga_lib_api_python.md#calc_rician_k_factor)

- $K = P_\mathrm{LOS} / P_\mathrm{NLOS}$ with the sums of the path powers; LOS paths are those with a length
  `path_length` <= $d_\mathrm{TR}$ + `window_size`, $d_\mathrm{TR}$ the Tx-Rx distance, all others are NLOS
- Without NLOS power, $K$ is infinite, or 0 if the LOS power is zero too (also for a CIR without paths)

### Declaration:
```cpp
void quadriga_lib::calc_rician_k_factor(
    const std::vector<arma::Col<dtype>> &powers,
    const std::vector<arma::Col<dtype>> &path_length,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    arma::Col<dtype> *kf = nullptr,
    arma::Col<dtype> *pg = nullptr,
    double window_size = 0.01);
```

### Inputs:
- **`powers`** — Path powers, linear; `[n_cir]` vectors `[n_path]`, at least one CIR; `n_path` may differ between the
  CIRs
- **`path_length`** — Path lengths in m; `[n_cir]` vectors `[n_path]`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `[3, 1]` or `[1, 3]` (fixed) or `[3, n_cir]`
- **`window_size`** *(optional)* — LOS window in m, >= 0

### Outputs:
- **`kf`** *(optional)* — K-factor, linear; `[n_cir]`
- **`pg`** *(optional)* — Sum of all path powers, linear; `[n_cir]`

### See also:
- [calc_xpr](#calc_xpr) (XPR with the same LOS window)
- [calc_delay_spread](#calc_delay_spread) (delay spread of the same paths)

---
<a id="calc_xpr"></a>
## calc_xpr
Calculate the cross-polarization ratio (XPR) of each CIR in the linear and the circular polarization basis

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_xpr) · [Python](quadriga_lib_api_python.md#calc_xpr)

- Total-power ratio: the co- and cross-polar powers of the paths of a CIR, weighted by the path powers $p_l$, are
  summed, and the XPR is their ratio; LOS paths are left out unless `include_los` is set
- Entries of the polarization transfer matrix $M$ of a path, first index receive, second transmit polarization:
  rows 0-1 of `polmat` = $M_{vv}$, 2-3 = $M_{hv}$ (H rx, V tx), 4-5 = $M_{vh}$ (V rx, H tx), 6-7 = $M_{hh}$, each as
  real and imaginary part
- Circular basis: $M_{rt} = \mathbf{r}^T M \, \mathbf{t}$ (plain transpose), as [get_channels_spherical](#get_channels_spherical)
  couples antenna patterns, with the same vectors at both ends, each in the $(e_\theta, e_\phi)$ frame of its antenna:
  $\mathbf{L} = (1, +j) / \sqrt{2}$ (LHCP) and $\mathbf{R} = (1, -j) / \sqrt{2}$ (RHCP) in (V, H), which gives

  $$M_{LL}, M_{RR} = \frac{1}{2} \left( M_{vv} - M_{hh} \pm j (M_{vh} + M_{hv}) \right)$$

  $$M_{LR}, M_{RL} = \frac{1}{2} \left( M_{vv} + M_{hh} \pm j (M_{hv} - M_{vh}) \right)$$

  (upper sign for the first entry)

- The names L and R follow the IEEE definition (rotation seen along the propagation direction) for the time
  convention $e^{+j 2\pi f t}$, which the coefficients $e^{-j 2\pi f \tau}$ of the library imply, with
  $e_\theta \times e_\phi$ the outward direction of the pattern
- Co-polar means the same circular vector at both ends: the LOS matrix $\mathrm{diag}(1, -1)$ of
  [get_channels_spherical](#get_channels_spherical) is co-polar (handedness kept), $\mathrm{diag}(1, 1)$ (one mirrored component, as
  by a single reflection) is cross-polar

### Declaration:
```cpp
void quadriga_lib::calc_xpr(
    const std::vector<arma::Col<dtype>> &powers,
    const std::vector<arma::Mat<dtype>> &polmat,
    const std::vector<arma::Col<dtype>> &path_length,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    arma::Mat<dtype> *xpr = nullptr,
    arma::Col<dtype> *pg = nullptr,
    bool include_los = false,
    double window_size = 0.01);
```

### Inputs:
- **`powers`** — Path powers $p_l$, linear; `[n_cir]` vectors `[n_path]`, at least one; `n_path` may differ between
  the CIRs
- **`polmat`** — Polarization transfer matrices, magnitudes below about 1e18; `[n_cir]` matrices `[8, n_path]`
- **`path_length`** — Path lengths in m; `[n_cir]` vectors `[n_path]`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx positions in m; `[3, 1]` or `[1, 3]` (fixed) or `[3, n_cir]`
- **`include_los`** *(optional)* — Include the LOS paths in the XPR
- **`window_size`** *(optional)* — LOS window in m, >= 0: paths with `path_length` <= $d_\mathrm{TR}$ +
  `window_size` are LOS, $d_\mathrm{TR}$ the Tx-Rx distance

### Outputs:
- **`xpr`** *(optional)* — XPR, linear; `[n_cir, 6]`; columns:

  | Column | XPR |
  | ------ | --- |
  | 0 | Linear: $(P_{vv} + P_{hh}) / (P_{vh} + P_{hv})$ with $P_{rt} = \sum_l p_l \lvert M_{rt} \rvert^2$ |
  | 1 | V (receive V): $P_{vv} / P_{vh}$ |
  | 2 | H (receive H): $P_{hh} / P_{hv}$ |
  | 3 | Circular: $(P_{LL} + P_{RR}) / (P_{LR} + P_{RL})$ |
  | 4 | LHCP (receive L): $P_{LL} / P_{LR}$ |
  | 5 | RHCP (receive R): $P_{RR} / P_{RL}$ |

- **`pg`** *(optional)* — Path gain of all paths, LOS included,
  $\frac{1}{2} \sum_l p_l \sum_{r,t \in \{v,h\}} \lvert M_{rt} \rvert^2$; `[n_cir]`

### Notes:
- A ratio with zero cross-polar power is infinite, or 0 if the co-polar power is zero too (also for a CIR without
  paths, which has `pg` = 0)
- A scaling of `polmat` does not change the XPR, but `pg`

### See also:
- [calc_rician_k_factor](#calc_rician_k_factor) (LOS and NLOS power with the same LOS window)
- [get_channels_spherical](#get_channels_spherical) (polarization transfer matrices of the paths)

---
<a id="channel_reverse"></a>
## channel_reverse
Reverse the direction of a channel, with Tx and Rx swapped

Also in: [MATLAB](quadriga_lib_api_mex.md#channel_reverse) · [Python](quadriga_lib_api_python.md#channel.reverse)

- For reciprocal channels, e.g. the uplink of a TDD system from its downlink with the same paths; for FDD, the uplink
  frequency is generated separately and then reversed
- The coefficients and delays of each path are transposed without conjugation, so the Doppler shift is the same in
  both directions. Antenna patterns are not part of the channel: the Tx array of the reversed channel is the Rx array
  of the given one
- Applying the function twice gives the original channel

### Declaration:
```cpp
void quadriga_lib::channel_reverse(channel<dtype> &chan);
```

### Input:
- **`chan`** — Channel, valid (see [channel](#channel)), reversed in place

### Notes:
- **Swapped**: `tx_pos` and `rx_pos`, `tx_orientation` and `rx_orientation`, `fbs_pos` and `lbs_pos`; the
  departure and arrival columns of `path_angles`, to {AOA, EOA, AOD, EOD}; the cross-polarisation entries of
  `polmat` (the transpose of each Jones matrix); `coeff` and `delay` become `[n_tx, n_rx, n_path]`, delays
  `[1, 1, n_path]` stay
- **Reversed**: the interaction points of each path in `interact_coord`; `n_interact` stays
- **Unchanged**: `path_gain`, `path_length`, `center_freq`, `initial_position`
- **`name`**: a name with exactly one `_` is read as `<tx>_<rx>`, as [get_channels_layout](#get_channels_layout) names its channels,
  and its parts swap; other names stay
- **`par_data`**: the entries with one value per end, `[Tx, Rx]`, swap their values (`b_med`, `b_eff`, `limit`,
  `ratio` of [gbsm_single_link_channel](#gbsm_single_link_channel)), and the entries `fbs_pos` and `lbs_pos` swap; other entries stay

### See also:
- [get_channels_tr38901](#get_channels_tr38901), [get_channels_ieee_indoor](#get_channels_ieee_indoor), [get_channels_cdl](#get_channels_cdl) and [get_channels_tdl](#get_channels_tdl) (`uplink` reverses the generated channels)
- [qrt_file_read](#qrt_file_read) (`uplink` reverses the paths while reading)

---
<a id="crossfade_segments"></a>
## crossfade_segments
Join the channels of consecutive segments of one link by a cross-fade

Also in: [MATLAB](quadriga_lib_api_mex.md#crossfade_segments) · [Python](quadriga_lib_api_python.md#crossfade_segments)

- Joins the "rays" channels of the segments of one link, e.g. of a track whose scenario or indoor state changes, into
  one channel; consecutive segments share the snapshots of a ramp, over which the clusters of the old segment are
  exchanged for those of the new one
- [get_channels_from_rays](#get_channels_from_rays) joins the segments of tracks with this function, the ramp centred on the row of the change

### Declaration:
```cpp
channel<double> quadriga_lib::crossfade_segments(
    const std::vector<channel<double>> &segments,
    const arma::uvec &n_overlap = {},
    const std::string &output = "taps");
```

### Inputs:
- **`segments`** — Channels of one link in track order, valid, with coefficients and path gains (`"rays"`), the same
  number of paths in every snapshot, equal `n_rx`, `n_tx` and `center_freq` (at most one value); `[n_segment]`
- **`n_overlap`** *(optional)* — Number of snapshots at the start of each segment that are also the last snapshots of
  the preceding segment (computed at the same positions); they form the ramp. The first entry is 0, at most the
  snapshots of the preceding segment after its own shared ones; omitted: the snapshots whose Tx and Rx positions match
  (within 1 µm), an error where the positions repeat (e.g. ends that do not move); `[n_segment]`
- **`output`** *(optional)* — `"taps"` (the paths summed per tap index) or `"rays"`

### Returns:
- The joined channel, see [channel](#channel)

### Notes:
- **Snapshots**: segment $k$ starts with the `n_overlap[k]` snapshots of the ramp, which are also the last ones of
  segment $k - 1$; the output has $\sum_k (n_{\mathrm{snap},k} - n_{\mathrm{overlap},k})$ snapshots. Outside the
  ramps the snapshots are those of one segment
- **Paths**: `par_data` entries of [gbsm_single_link_channel](#gbsm_single_link_channel): `path_type` gives the LOS and GR paths (without it, tap
  index 0 of `tap` and a tap index 3 held by one path, without index 4 or 5, as [ssf_rays](#ssf_rays) numbers them), `cluster`
  the clusters, whose paths fade together (without it: the taps, without `tap`: each path)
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
  `lbs_pos` where all segments have them; `par_data`, `n_interact` and `interact_coord` are not carried

### See also:
- [get_channels_from_rays](#get_channels_from_rays) (joins the segments of tracks with this function)
- [gbsm_single_link_channel](#gbsm_single_link_channel) (channels of one segment)

---
<a id="export_channel_obj"></a>
## export_channel_obj
Export propagation paths to a Wavefront OBJ file for 3D visualization

Also in: [MATLAB](quadriga_lib_api_mex.md#export_channel_obj) · [Python](quadriga_lib_api_python.md#export_channel_obj)

- Writes the paths of ray-traced channels as tubes to an OBJ file and their colors to an MTL file of the same name
  (`.mtl` instead of `.obj`), e.g. for Blender; existing files are overwritten
- Path gain in dB: with coefficients $10 \log_{10} \sum_{r,t} \lvert a_{r,t} \rvert^2$ over all antenna pairs, else
  from `polmat` (sum of the squared entries) times `path_gain` as in [calc_channel_gain](#calc_channel_gain) or, without it, times the
  free-space gain of the length of the drawn path
- The gain, clipped to `[gain_min_dB, gain_max_dB]`, sets the color (64 steps of `colormap`) and the radius (linear
  from 0 at `gain_min_dB` to `radius_max` at `gain_max_dB`, at least `radius_min`); a path with a radius up to
  0.1 mm is written as a polyline
- Paths below `gain_min_dB` or with a NaN gain, paths with non-finite coordinates and paths whose points all lie
  within twice their tube radius of the start point are left out

### Declaration:
```cpp
void quadriga_lib::export_channel_obj(
    const std::string &fn,
    const channel<dtype> &chan,
    arma::uword max_paths = 0,
    double gain_max_dB = -60.0,
    double gain_min_dB = -140.0,
    const std::string &colormap = "jet",
    const uint_list &i_snap = {},
    double radius_max = 0.05,
    double radius_min = 0.01,
    arma::uword n_edges = 5);
```

### Inputs:
- **`fn`** — Path of the OBJ file, ending in `.obj`
- **`chan`** — Channel, valid and not empty (see [channel](#channel)), with `center_freq`, `n_interact`, `interact_coord` and
  `coeff` or `polmat`; without `coeff` and `path_gain`, `center_freq` must be positive and finite
- **`max_paths`** *(optional)* — Number of the strongest paths per snapshot to export; 0 = all
- **`gain_max_dB`** *(optional)* — Gain in dB of the largest radius and the last color, finite
- **`gain_min_dB`** *(optional)* — Gain in dB of the first color, finite and below `gain_max_dB`; weaker paths are
  left out
- **`colormap`** *(optional)* — Name of the colormap, see [colormap](#colormap)
- **`i_snap`** *(optional)* — 0-based indices of the snapshots to export, each below `n_snap`; omitted = all
- **`radius_max`** *(optional)* — Tube radius in m at `gain_max_dB`, finite, >= 0
- **`radius_min`** *(optional)* — Smallest tube radius in m, finite, >= 0; at most `radius_max` (a larger value is
  reduced to it)
- **`n_edges`** *(optional)* — Vertices of the tube cross-section, >= 3

### See also:
- [path_to_tube](#path_to_tube) (tube geometry of one path)
- [colormap](#colormap) (the colors)
- [qrt_file_read](#qrt_file_read) (ray-traced channels with interaction points)

---
<a id="freq_response"></a>
## freq_response
Frequency response of a MIMO channel at the given subcarriers

Also in: [MATLAB](quadriga_lib_api_mex.md#freq_response) · [Python](quadriga_lib_api_python.md#freq_response)

- The frequency response of one snapshot at the subcarriers $k$ (section description, "Frequency response"):
  $H_k = \sum_l a_l \, e^{-j 2\pi f_k \tau_l}$ with the offset $f_k$ = `bandwidth` · `pilot_grid[k]` from the carrier
- Vector form: one cube per snapshot; the snapshots are computed in parallel, `i_snap` selects them
- For a multi-frequency channel and absolute carrier frequencies, use [freq_response_mf](#freq_response_mf)

### Declarations:
```cpp
void quadriga_lib::freq_response(
    const arma::Cube<std::complex<dtype>> &coeff,
    const arma::Cube<dtype> &delay,
    const double_list &pilot_grid,
    const double bandwidth,
    arma::Cube<std::complex<dtype>> &hmat,
    int use_kernel = 0);

void quadriga_lib::freq_response(
    const std::vector<arma::Cube<std::complex<dtype>>> &coeff,
    const std::vector<arma::Cube<dtype>> &delay,
    const double_list &pilot_grid,
    const double bandwidth,
    std::vector<arma::Cube<std::complex<dtype>>> &hmat,
    const uint_list &i_snap = {},
    int use_kernel = 0);
```

### Inputs:
- **`coeff`** — Channel coefficients; `[n_rx, n_tx, n_path]`; vector form: one cube per snapshot, `[n_snap]`, at
  least one
- **`delay`** — Delays in s; `[n_rx, n_tx, n_path]` or `[1, 1, n_path]`; vector form: one cube per snapshot
- **`pilot_grid`** — Subcarrier positions relative to the bandwidth, finite: 0 = carrier, 1 = carrier + `bandwidth`;
  `[n_carrier]`, at least one
- **`bandwidth`** — Bandwidth in Hz, finite and >= 0
- **`i_snap`** *(optional)* — Vector form: 0-based indices of the snapshots to compute, each below `n_snap`; omitted =
  all; `[n_out]`
- **`use_kernel`** *(optional)* — Kernel: 0 = auto (AVX2 if available, else GENERIC), 1 = GENERIC, 2 = AVX2; throws if
  unavailable

### Outputs:
- **`hmat`** — Frequency response; `[n_rx, n_tx, n_carrier]`; vector form: one cube per selected snapshot,
  `[n_out]`

### Notes:
- Precision: the phase $f_k \tau_l$ in cycles is computed and reduced to one period in double precision, so long
  (absolute) delays keep their accuracy; sin / cos, coefficients and sums are single precision in both kernels, also
  for `dtype = double`
- A snapshot without paths gives a zero frequency response
- Vector form: the snapshots may differ in `n_rx`, `n_tx` and `n_path`; an error names the first failing snapshot, and
  the outputs may then be partly written

### See also:
- [freq_response_mf](#freq_response_mf) (multi-frequency channel, absolute carrier frequencies)
- [calc_eigenvalues](#calc_eigenvalues) (eigenvalues of the channel covariance)
- [get_channels_spherical](#get_channels_spherical) (coefficients and delays)
- [quantize_delays](#quantize_delays) (delays on a tap grid, for time-domain processing)

---
<a id="freq_response_mf"></a>
## freq_response_mf
Frequency response of a MIMO channel from coefficients sampled at several frequencies

Also in: [MATLAB](quadriga_lib_api_mex.md#freq_response_mf) · [Python](quadriga_lib_api_python.md#freq_response_mf)

- The frequency response of one snapshot of a multi-frequency channel at the absolute carrier frequencies
  $f_k$ = `freq_new[k]`: the coefficients of each path are interpolated from the input frequencies `freq` to $f_k$
  and the delay phase is applied there, $H_k = \sum_l \tilde a_l(f_k) \, e^{-j 2\pi f_k \tau_l}$
- Interpolation between the two neighbouring input frequencies: amplitude linear, phase along the shorter arc
  ([fast_slerp](#fast_slerp)); constant outside the range of `freq`
- `remove_delay_phase = true` interpolates the envelope $a_l(f_i) \, e^{j 2\pi f_i \tau_l}$ instead of $a_l(f_i)$, so
  that the delay phase the channel generators include is not interpolated
- Vector form: one vector per snapshot, indexed `[snapshot][input frequency]`; the snapshots are computed in parallel,
  `i_snap` selects them

### Declarations:
```cpp
void quadriga_lib::freq_response_mf(
    const std::vector<arma::Cube<std::complex<dtype>>> &coeff,
    const std::vector<arma::Cube<dtype>> &delay,
    const double_list &freq,
    const double_list &freq_new,
    arma::Cube<std::complex<dtype>> &hmat,
    bool remove_delay_phase = true,
    int use_kernel = 0);

void quadriga_lib::freq_response_mf(
    const std::vector<std::vector<arma::Cube<std::complex<dtype>>>> &coeff,
    const std::vector<std::vector<arma::Cube<dtype>>> &delay,
    const double_list &freq,
    const double_list &freq_new,
    std::vector<arma::Cube<std::complex<dtype>>> &hmat,
    bool remove_delay_phase = true,
    const uint_list &i_snap = {},
    int use_kernel = 0);
```

### Inputs:
- **`coeff`** — Channel coefficients, one cube per input frequency, all of one size; `[n_freq]` cubes
  `[n_rx, n_tx, n_path]`, `n_rx` and `n_tx` >= 1; vector form: one such vector per snapshot, `[n_snap]`, at least one
- **`delay`** — Delays in s, one cube per input frequency, `[n_freq]`; only `delay[0]` is used, `[n_rx, n_tx, n_path]`
  or `[1, 1, n_path]`, the others may be empty; vector form: one such vector per snapshot
- **`freq`** — Input frequencies in Hz, finite, strictly ascending; `[n_freq]`, at least one
- **`freq_new`** — Output carrier frequencies in Hz, finite; `[n_carrier]`, at least one
- **`remove_delay_phase`** *(optional)* — Remove the delay phase from the coefficients before the interpolation:
  `true` for the coefficients of [get_channels_multifreq](#get_channels_multifreq) and [get_channels_spherical](#get_channels_spherical), `false` for coefficients
  without delay phase
- **`i_snap`** *(optional)* — Vector form: 0-based indices of the snapshots to compute, each below `n_snap`; omitted =
  all; `[n_out]`
- **`use_kernel`** *(optional)* — Kernel of the sin / cos and SLERP evaluation: 0 = auto (AVX2 if available, else
  GENERIC), 1 = GENERIC, 2 = AVX2; throws if unavailable

### Outputs:
- **`hmat`** — Frequency response; `[n_rx, n_tx, n_carrier]`; vector form: one cube per selected snapshot,
  `[n_out]`

### Notes:
- With `remove_delay_phase = true`, generate the channels with `use_absolute_delays = true`: their coefficients carry
  the phase of the absolute path length also when `delay` holds relative delays. With relative delays the phase of
  the Tx-Rx distance stays in the coefficients and is interpolated across `freq`, which gives wrong phases (the
  magnitudes stay right) unless the spacing of `freq` is far below $c$ / (Tx-Rx distance)
- One input frequency: the coefficients apply at all carriers; with `remove_delay_phase = true` the result is that of
  [freq_response](#freq_response) with `bandwidth` · `pilot_grid` = `freq_new - freq`
- Precision: the delay phase is reduced to one period in double precision (and removed in double precision with
  `remove_delay_phase`); sin / cos of the output phase and the interpolation are single
  precision, the sums double precision
- A snapshot without paths gives a zero frequency response
- Vector form: an error names the first failing snapshot, and the outputs may then be partly written

### See also:
- [freq_response](#freq_response) (single-frequency coefficients, carriers relative to the bandwidth)
- [calc_eigenvalues](#calc_eigenvalues) (eigenvalues of the channel covariance)
- [get_channels_multifreq](#get_channels_multifreq) (multi-frequency channel)

---
<a id="hdf5_create_file"></a>
## hdf5_create_file
Create a new HDF5 channel file with a given storage layout

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_create_file) · [Python](quadriga_lib_api_python.md#hdf5_create_file)

- Creates a channel file with `nx · ny · nz · nw` empty slots; the slot count is fixed, [hdf5_reshape_layout](#hdf5_reshape_layout) changes
  only the dimensions
- [hdf5_write_channel](#hdf5_write_channel) and [hdf5_write_dset](#hdf5_write_dset) create a missing file themselves, with the layout that just holds their
  slots; this function sets any other one
- Standard HDF5 readers open the file, see [HDF5 channel file format](formats/hdf5_channel.md); change it only with
  the functions of this section

### Declaration:
```cpp
void quadriga_lib::hdf5_create_file(
    const std::string &fn,
    unsigned nx = 65536,
    unsigned ny = 1,
    unsigned nz = 1,
    unsigned nw = 1);
```

### Inputs:
- **`fn`** — File name; the file must not exist
- **`nx`**, **`ny`**, **`nz`**, **`nw`** *(optional)* — Number of slots along x, y, z and w, each at least 1; at most
  4294967295 (2^32 - 1) slots in total

### See also:
- [hdf5_write_channel](#hdf5_write_channel) (writes a channel into a slot)
- [hdf5_read_layout](#hdf5_read_layout) (reads the layout and the occupied slots)

---
<a id="hdf5_read_channel"></a>
## hdf5_read_channel
Read channel objects from one or several slots of an HDF5 channel file

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_read_channel) · [Python](quadriga_lib_api_python.md#hdf5_read_channel)

- Returns the channel of slot `(ix, iy, iz, iw)` in `dtype`; an empty slot or a slot outside the layout gives an
  empty channel (`n_snap() == 0`)
- The vector form reads the slots in the columns of `slots` with one opening of the file and returns one channel per
  column
- `i_snap` reads only the given snapshots (see Notes)

### Declarations:
```cpp
quadriga_lib::channel<dtype> quadriga_lib::hdf5_read_channel(
    const std::string &fn,
    unsigned ix = 0,
    unsigned iy = 0,
    unsigned iz = 0,
    unsigned iw = 0,
    const uint_list &i_snap = {});

std::vector<quadriga_lib::channel<dtype>> quadriga_lib::hdf5_read_channel(
    const std::string &fn,
    const arma::u32_mat &slots,
    const uint_list &i_snap = {});
```

### Inputs:
- **`fn`** — File name of an existing channel file
- **`ix`**, **`iy`**, **`iz`**, **`iw`** *(optional)* — Slot index, 0-based
- **`slots`** — Slot indices `(ix, iy, iz, iw)` (vector form), 0-based, one column per slot; `[4, n_slot]`
- **`i_snap`** *(optional)* — Snapshot indices, 0-based, any order, repeats allowed, below `n_snap` of every slot
  that has snapshots; empty = all; `[n_out]`

### Returns:
- The channel; vector form: one channel per column of `slots`, `[n_slot]`

### Notes:
- **Snapshot selection**: only the selected snapshots are read. Members with one entry per snapshot are sliced, also
  positions, orientations and `center_freq` stored per snapshot; values stored once and the unstructured data are
  kept. A slot without snapshots (only unstructured data) ignores `i_snap`
- **Round trip** with [hdf5_write_channel](#hdf5_write_channel): every member with one entry per snapshot comes back with one entry per
  snapshot, also for snapshots without paths; a channel written without `center_freq` comes back with an empty one;
  empty orientations come back as `[3, 1]` zeros
- **Unstructured data**: the datasets of the slot with the prefix `par_`, in the order they were written and in their
  stored type ([hdf5_read_dset](#hdf5_read_dset) lists the types); datasets of another prefix are not read
- **Errors**: a missing file, a file that is not a channel file of the
  [supported format](formats/hdf5_channel.md#hdf5-compatibility), or a malformed file (e.g. a dataset whose size does not match
  the attributes of the channel, or a missing dataset) throws `std::runtime_error`

### See also:
- [hdf5_read_layout](#hdf5_read_layout) (finds the occupied slots)
- [hdf5_write_channel](#hdf5_write_channel) (writes channels)

---
<a id="hdf5_read_dset"></a>
## hdf5_read_dset
Read an unstructured dataset from a slot of an HDF5 channel file

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_read_dset) · [Python](quadriga_lib_api_python.md#hdf5_read_dset)

- Reads the dataset `prefix + name` of slot `(ix, iy, iz, iw)`, e.g. `par_carrier_frequency`
- The type follows the stored dataset: a scalar dataset gives a scalar, a 1D dataset an `arma::Col` (also with one
  element, so an `arma::Row` comes back as `arma::Col`), a 2D dataset an `arma::Mat`, a 3D dataset an `arma::Cube`,
  with the element type float, double, unsigned, int, unsigned long long or long long; a string comes back without
  trailing NUL characters
- [any_type_id](#any_type_id) gives the type and the shape, `std::any_cast` to that type the value

### Declaration:
```cpp
std::any quadriga_lib::hdf5_read_dset(
    const std::string &fn,
    const std::string &name,
    unsigned ix = 0,
    unsigned iy = 0,
    unsigned iz = 0,
    unsigned iw = 0,
    const std::string &prefix = "par_");
```

### Inputs:
- **`fn`** — File name of an existing channel file
- **`name`** — Dataset name without the prefix, e.g. `carrier_frequency`
- **`ix`**, **`iy`**, **`iz`**, **`iw`** *(optional)* — Slot index, 0-based
- **`prefix`** *(optional)* — Prefix of the dataset name; `""` reads `name` as given

### Returns:
- The dataset; an empty `std::any` if the slot is empty or outside the layout or has no such dataset

### Example:
```cpp
std::any data = quadriga_lib::hdf5_read_dset("channels.hdf5", "noise_figure", 2, 5);
if (quadriga_lib::any_type_id(&data) == 21) // arma::Mat<double>
{
    arma::mat nf = std::any_cast<arma::mat>(data);
    // ...
}
```

### See also:
- [hdf5_read_dset_names](#hdf5_read_dset_names) (lists the datasets of a slot)
- [hdf5_write_dset](#hdf5_write_dset) (writes a dataset)

---
<a id="hdf5_read_dset_names"></a>
## hdf5_read_dset_names
Read the names of the unstructured datasets of a slot of an HDF5 channel file

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_read_dset_names) · [Python](quadriga_lib_api_python.md#hdf5_read_dset_names)

- Lists the datasets of slot `(ix, iy, iz, iw)` whose names start with `prefix`, without the prefix, in the order
  they were written

### Declaration:
```cpp
std::vector<std::string> quadriga_lib::hdf5_read_dset_names(
    const std::string &fn,
    unsigned ix = 0,
    unsigned iy = 0,
    unsigned iz = 0,
    unsigned iw = 0,
    const std::string &prefix = "par_");
```

### Inputs:
- **`fn`** — File name of an existing channel file
- **`ix`**, **`iy`**, **`iz`**, **`iw`** *(optional)* — Slot index, 0-based
- **`prefix`** *(optional)* — Prefix of the listed names; `""` lists all datasets with their full names

### Returns:
- Dataset names; empty if the slot is empty or outside the layout or has none

### See also:
- [hdf5_read_dset](#hdf5_read_dset) (reads a dataset by name)
- [hdf5_write_dset](#hdf5_write_dset) (writes a dataset)

---
<a id="hdf5_read_layout"></a>
## hdf5_read_layout
Read the storage layout of an HDF5 channel file

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_read_layout) · [Python](quadriga_lib_api_python.md#hdf5_read_layout)

- Returns the dimensions of the slot grid and, optionally, the slots that hold data
- A missing file gives `{0, 0, 0, 0}`, so the function also tests whether a file exists; a file that is not a channel
  file throws

### Declaration:
```cpp
arma::u32_vec quadriga_lib::hdf5_read_layout(
    const std::string &fn,
    arma::u32_vec *channel_id = nullptr);
```

### Input:
- **`fn`** — File name

### Output:
- **`channel_id`** *(optional)* — Channel ID of each slot, 0 = never written; slot `(ix, iy, iz, iw)` is entry
  `ix + nx * (iy + ny * (iz + nz * iw))`; `[nx · ny · nz · nw]`; not changed for a missing file

### Returns:
- Layout `{nx, ny, nz, nw}`; `[4]`

### See also:
- [hdf5_create_file](#hdf5_create_file) (creates a file with a given layout)
- [hdf5_reshape_layout](#hdf5_reshape_layout) (changes the dimensions)

---
<a id="hdf5_reshape_layout"></a>
## hdf5_reshape_layout
Reshape the storage layout of an existing HDF5 channel file

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_reshape_layout) · [Python](quadriga_lib_api_python.md#hdf5_reshape_layout)

- Sets new dimensions `{nx, ny, nz, nw}` with the slot count `nx · ny · nz · nw` of the file
- The data stays in place: the slot with the linear index `ix + nx * (iy + ny * (iz + nz * iw))` of [hdf5_read_layout](#hdf5_read_layout)
  keeps its channel, which gets the slot index of that position in the new layout

### Declaration:
```cpp
void quadriga_lib::hdf5_reshape_layout(
    const std::string &fn,
    unsigned nx,
    unsigned ny = 1,
    unsigned nz = 1,
    unsigned nw = 1);
```

### Inputs:
- **`fn`** — File name of an existing channel file
- **`nx`** — New number of slots along x
- **`ny`**, **`nz`**, **`nw`** *(optional)* — New number of slots along y, z and w

### See also:
- [hdf5_create_file](#hdf5_create_file) (sets the layout of a new file)
- [hdf5_read_layout](#hdf5_read_layout) (reads the layout)

---
<a id="hdf5_write_channel"></a>
## hdf5_write_channel
Write channel objects to one or several slots of an HDF5 channel file

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_write_channel) · [Python](quadriga_lib_api_python.md#hdf5_write_channel)

- Stores `chan` in slot `(ix, iy, iz, iw)`; the vector form stores `chan_vec[i]` in the slot of column `i` of `slots`
- A missing file is created with the layout that just holds the slots, `(ix + 1) × (iy + 1) × (iz + 1) × (iw + 1)`
  (vector form: the largest index + 1 per dimension); [hdf5_create_file](#hdf5_create_file) sets another layout
- A slot that holds data is replaced completely: its old channel and all its unstructured datasets, also those added
  with [hdf5_write_dset](#hdf5_write_dset), are removed

### Declarations:
```cpp
int quadriga_lib::hdf5_write_channel(
    const std::string &fn,
    const quadriga_lib::channel<dtype> &chan,
    unsigned ix = 0,
    unsigned iy = 0,
    unsigned iz = 0,
    unsigned iw = 0);

arma::s32_vec quadriga_lib::hdf5_write_channel(
    const std::string &fn,
    const std::vector<quadriga_lib::channel<dtype>> &chan_vec,
    const arma::u32_mat &slots);
```

### Inputs:
- **`fn`** — File name
- **`chan`** — Channel to write; valid (`.is_valid()` of [channel](#channel)), at most 4294967295 snapshots; the names in
  `par_names` unique, names and types as in [hdf5_write_dset](#hdf5_write_dset)
- **`ix`**, **`iy`**, **`iz`**, **`iw`** *(optional)* — Slot index, 0-based; inside the layout of an existing file
- **`chan_vec`** — Channels to write (vector form), each as `chan`; `[n_slot]`
- **`slots`** — Slot indices `(ix, iy, iz, iw)` (vector form), 0-based, one column per channel, each slot once,
  inside the layout of an existing file; `[4, n_slot]`

### Returns:
- `0` if the slot was empty, `1` if its data was replaced; vector form: one value per slot, `[n_slot]`

### Notes:
- Vector form: all inputs are checked before anything is written, so a failing check leaves the file unchanged
- A channel without data (`chan.empty()` and no `par_names`) replaces the data of an occupied slot (it then reads as an
  empty channel, and [hdf5_read_layout](#hdf5_read_layout) reports it as written); it leaves an empty slot as it is and does not create a
  missing file
- The space of replaced data is not reused, so the file does not shrink; copying the channels into a new file reclaims
  it
- Files are not locked: one writer per file at a time, also for [hdf5_write_dset](#hdf5_write_dset) and [hdf5_reshape_layout](#hdf5_reshape_layout).
  Reading is safe while no one writes; different files can be read and written from parallel threads

### See also:
- [hdf5_read_channel](#hdf5_read_channel) (reads the channels back)
- [hdf5_create_file](#hdf5_create_file) (creates a file with a given layout)

---
<a id="hdf5_write_dset"></a>
## hdf5_write_dset
Write an unstructured dataset to a slot of an HDF5 channel file

Also in: [MATLAB](quadriga_lib_api_mex.md#hdf5_write_dset) · [Python](quadriga_lib_api_python.md#hdf5_write_dset)

- Adds the dataset `prefix + name` to slot `(ix, iy, iz, iw)`; everything else stored in the slot stays. An empty
  slot gets a channel without structured data
- A missing file is created with the layout `(ix + 1) × (iy + 1) × (iz + 1) × (iw + 1)`; [hdf5_create_file](#hdf5_create_file) sets
  another layout
- A dataset is written once: a dataset of the same name in the slot throws. A later [hdf5_write_channel](#hdf5_write_channel) to the slot
  removes it with the rest of the slot
- Invalid names and types throw before the file is changed
- [hdf5_read_channel](#hdf5_read_channel) returns the datasets with the prefix `par_` as the unstructured data of the channel;
  [hdf5_read_dset](#hdf5_read_dset) reads each one back, an `arma::Row` as `arma::Col`

### Declaration:
```cpp
void quadriga_lib::hdf5_write_dset(
    const std::string &fn,
    const std::string &name,
    const std::any &data,
    unsigned ix = 0,
    unsigned iy = 0,
    unsigned iz = 0,
    unsigned iw = 0,
    const std::string &prefix = "par_");
```

### Inputs:
- **`fn`** — File name
- **`name`** — Dataset name without the prefix, not empty; `prefix + name` holds only letters, digits and `_`, at
  most 65000 characters
- **`data`** — A value of a type of [any_type_id](#any_type_id): a string, a scalar, an `arma::Col`, `arma::Row`, `arma::Mat`
  or `arma::Cube`
- **`ix`**, **`iy`**, **`iz`**, **`iw`** *(optional)* — Slot index, 0-based; inside the layout of an existing file
- **`prefix`** *(optional)* — Prefix of the dataset name

### Example:
```cpp
arma::mat nf = {{6.0, 7.0}, {6.5, 7.5}};
quadriga_lib::hdf5_write_dset("channels.hdf5", "noise_figure", nf, 2, 5); // dataset par_noise_figure of slot (2, 5, 0, 0)
```

### See also:
- [hdf5_read_dset](#hdf5_read_dset) (reads a dataset by name)
- [hdf5_read_dset_names](#hdf5_read_dset_names) (lists the datasets of a slot)

---
<a id="qrt_file_append"></a>
## qrt_file_append
Append the paths of one origin to an existing QRT file

Not in: MATLAB, Python

- Writes the paths of one origin (e.g. a Tx) into the next free origin slot of a file of [qrt_file_init](#qrt_file_init), with the
  name, position and orientation of the origin
- A path belongs to the CIR of its index `i_cir`; the paths of one CIR keep their order in `path_data`
- `length` and the counters `n_ref`, `n_tra`, `n_sub`, `n_sct` of [path](#path) are not stored
  (see [QRT file format: stored values](formats/qrt.md#qrt-stored-values))
- All inputs are checked before anything is written; a file whose origin slots are all written, or whose origin table
  does not store all three angles (see [QRT file format: byte layout](formats/qrt.md#qrt-byte-layout)), throws
  `std::runtime_error`

### Declaration:
```cpp
size_t quadriga_lib::qrt_file_append(
    const std::string &fn,
    const std::vector<quadriga_lib::path> &path_data,
    const double_mat &orig_pos,
    const double_mat &orig_orientation = {},
    const std::string &orig_name = "TX");
```

### Inputs:
- **`fn`** — File name of a QRT file of version 5 or 6
- **`path_data`** — Paths of the origin; `i_cir` below `n_cir` of the file, `n_freq()` and the mode
  (`is_scalar()`) as in the file
- **`orig_pos`** — Origin position in m, finite; `[3, 1]` or `[1, 3]`
- **`orig_orientation`** *(optional)* — Origin orientation (bank, tilt, heading) in rad, finite; `[3, 1]` or
  `[1, 3]`; empty = zeros
- **`orig_name`** *(optional)* — Origin name, at most 255 characters

### Returns:
- Number of paths written

### See also:
- [qrt_paths_from_scatterers](#qrt_paths_from_scatterers) (paths from spherical path data)
- [qrt_file_read_raw](#qrt_file_read_raw) (reads the paths back)

---
<a id="qrt_file_init"></a>
## qrt_file_init
Create a new QRT file and write its metadata header

Not in: MATLAB, Python

- Writes the header of a QRT file: the frequencies, the CIR positions and orientations, the destinations and `n_orig`
  empty origin slots; [qrt_file_append](#qrt_file_append) then writes the paths of one origin per call
- An EM file (version 5) stores a polarization transfer matrix per path and frequency, a scalar file (version 6, e.g.
  acoustic) one complex coefficient (see [QRT file format](formats/qrt.md))
- All inputs are checked before the file is opened, so an invalid input leaves an existing file unchanged

### Declaration:
```cpp
void quadriga_lib::qrt_file_init(
    const std::string &fn,
    const double_list &center_freq,
    const double_mat &cir_pos,
    const double_mat &cir_orientation,
    const std::vector<std::string> &dest_names = {"RX"},
    const uint_list &cir_offset = {0},
    unsigned n_orig = 1,
    bool scalar_mode = false);
```

### Inputs:
- **`fn`** — File name; an existing file is overwritten
- **`center_freq`** — Frequencies in Hz, finite and > 0, at least 1 kHz for an EM file; `[n_freq]`, 1 to 127 entries
- **`cir_pos`** — CIR positions in m, one row per CIR; `[n_cir, 3]`, `n_cir = 0` allowed
- **`cir_orientation`** — CIR orientations (bank, tilt, heading) in rad; `[n_cir, 3]`; empty = zeros
- **`dest_names`** *(optional)* — Destination names, at most 255 characters each; `[n_dest]`; omitted: one destination
  `RX` with `cir_offset` `{0}`
- **`cir_offset`** *(optional)* — Number of CIRs before each destination, i.e. the 0-based index of its first CIR; the
  first entry 0, non-decreasing, at most `n_cir` (a destination may have no CIRs); `[n_dest]`
- **`n_orig`** *(optional)* — Number of origin slots, at least 1
- **`scalar_mode`** *(optional)* — `true`: scalar file (version 6); `false`: EM file (version 5)

### See also:
- [qrt_file_append](#qrt_file_append) (writes the paths of an origin)
- [qrt_file_read](#qrt_file_read) (reads CIRs)

---
<a id="qrt_file_parse"></a>
## qrt_file_parse
Read metadata from a QRT file

Also in: [MATLAB](quadriga_lib_api_mex.md#qrt_file_parse) · [Python](quadriga_lib_api_python.md#qrt_file_parse)

- Reads the header of a QRT file: counts, names, frequencies, the positions and orientations of the CIRs and the
  origins, and the file version; no path data
- All outputs are optional (`nullptr` skips one) and must be distinct objects; they are set after the whole header is
  read
- A file without destinations reports one destination `RX` that owns all CIRs
- Throws `std::runtime_error` for a file that cannot be opened, is not a [QRT file](formats/qrt.md), or is truncated
  or corrupt

### Declaration:
```cpp
void quadriga_lib::qrt_file_parse(
    const std::string &fn,
    arma::uword *n_cir = nullptr,
    arma::uword *n_orig = nullptr,
    arma::uword *n_dest = nullptr,
    arma::uword *n_freq = nullptr,
    arma::uvec *cir_offset = nullptr,
    std::vector<std::string> *orig_names = nullptr,
    std::vector<std::string> *dest_names = nullptr,
    int *version = nullptr,
    arma::fvec *center_freq = nullptr,
    arma::fmat *cir_pos = nullptr,
    arma::fmat *cir_orientation = nullptr,
    arma::fmat *orig_pos = nullptr,
    arma::fmat *orig_orientation = nullptr,
    std::ifstream *file = nullptr);
```

### Inputs:
- **`fn`** — File name; not used when `file` is given
- **`file`** *(optional)* — Open binary stream of the file in a good state, left open; `nullptr` opens and closes the
  file

### Outputs:
- **`n_cir`** *(optional)* — Number of CIRs of each origin
- **`n_orig`** *(optional)* — Number of origin slots
- **`n_dest`** *(optional)* — Number of destinations, at least 1
- **`n_freq`** *(optional)* — Number of frequencies
- **`cir_offset`** *(optional)* — Number of CIRs before each destination, i.e. the 0-based index of its first CIR;
  `[n_dest]`
- **`orig_names`** *(optional)* — Origin names, empty for a slot not written yet; `[n_orig]`
- **`dest_names`** *(optional)* — Destination names; `[n_dest]`
- **`version`** *(optional)* — File version: 5 (EM) or 6 (scalar)
- **`center_freq`** *(optional)* — Frequencies in Hz; `[n_freq]`
- **`cir_pos`** *(optional)* — CIR positions in m; `[n_cir, 3]`
- **`cir_orientation`** *(optional)* — CIR orientations (bank, tilt, heading) in rad; `[n_cir, 3]`
- **`orig_pos`** *(optional)* — Origin positions in m, zeros for a slot not written yet; `[n_orig, 3]`
- **`orig_orientation`** *(optional)* — Origin orientations (bank, tilt, heading) in rad; `[n_orig, 3]`

### See also:
- [qrt_file_read](#qrt_file_read) (reads CIRs)
- [qrt_read_cache_init](#qrt_read_cache_init) (the same metadata as a cache for repeated reads)

---
<a id="qrt_file_read"></a>
## qrt_file_read
Read the paths of CIRs from a QRT file

Also in: [MATLAB](quadriga_lib_api_mex.md#qrt_file_read) · [Python](quadriga_lib_api_python.md#qrt_file_read)

- Reads the paths of a list of CIRs of one origin, with the positions and orientations of both ends: the inputs of
  [get_channels_spherical](#get_channels_spherical) (`fbs_pos`, `lbs_pos`, `path_gain`, `path_length`, `polmat`) or
  [get_channels_planar](#get_channels_planar) (the angles)
- All outputs are optional (`nullptr` skips one) and must be distinct objects. Per-CIR outputs have one entry per
  requested CIR, positions and orientations one column; the path data is read only when a path output (`fbs_pos` to
  `interact_type`) is requested
- `uplink` swaps the ends: the origin becomes the receiver (see Notes)
- Without a `cache`, each call reads the whole file header first. To read a file in parts (e.g. in chunks of CIRs, to
  bound the memory), pass an open stream and a cache of [qrt_read_cache_init](#qrt_read_cache_init) (Example)

### Declaration:
```cpp
void quadriga_lib::qrt_file_read(
    const std::string &fn,
    const uint_list &i_cir = {},
    arma::uword i_orig = 0,
    bool uplink = false,
    bool normalize_polmat = true,
    arma::Col<dtype> *center_freq = nullptr,
    arma::Mat<dtype> *tx_pos = nullptr,
    arma::Mat<dtype> *tx_orientation = nullptr,
    arma::Mat<dtype> *rx_pos = nullptr,
    arma::Mat<dtype> *rx_orientation = nullptr,
    std::vector<arma::Mat<dtype>> *fbs_pos = nullptr,
    std::vector<arma::Mat<dtype>> *lbs_pos = nullptr,
    std::vector<arma::Mat<dtype>> *path_gain = nullptr,
    std::vector<arma::Col<dtype>> *path_length = nullptr,
    std::vector<arma::Cube<dtype>> *polmat = nullptr,
    std::vector<arma::Col<dtype>> *aod = nullptr,
    std::vector<arma::Col<dtype>> *eod = nullptr,
    std::vector<arma::Col<dtype>> *aoa = nullptr,
    std::vector<arma::Col<dtype>> *eoa = nullptr,
    std::vector<std::vector<arma::Mat<dtype>>> *path_coord = nullptr,
    std::vector<arma::u32_vec> *n_interact = nullptr,
    std::vector<arma::fmat> *coord = nullptr,
    std::vector<std::vector<uint8_t>> *interact_type = nullptr,
    std::ifstream *file = nullptr,
    const qrt_read_cache *cache = nullptr);
```

### Inputs:
- **`fn`** — File name; not used when `file` is given
- **`i_cir`** *(optional)* — CIR indices, 0-based, below `n_cir`; empty = all CIRs of the file; `[n_out]`
- **`i_orig`** *(optional)* — Origin index, 0-based, below `n_orig`
- **`uplink`** *(optional)* — `false`: origin = Tx, destination = Rx; `true`: origin = Rx, destination = Tx
- **`normalize_polmat`** *(optional)* — Scaling of `polmat` and `path_gain` (see Notes)
- **`file`** *(optional)* — Open binary stream of the file, left open
- **`cache`** *(optional)* — Metadata of the file from [qrt_read_cache_init](#qrt_read_cache_init)

### Outputs:
- **`center_freq`** *(optional)* — Frequencies in Hz; `[n_freq]`
- **`tx_pos`**, **`rx_pos`** *(optional)* — Tx and Rx positions in m; `[3, n_out]`
- **`tx_orientation`**, **`rx_orientation`** *(optional)* — Tx and Rx orientations (bank, tilt, heading) in rad;
  `[3, n_out]`
- **`fbs_pos`**, **`lbs_pos`** *(optional)* — First- and last-bounce scatterer positions in m: the first and the
  last interaction point, the midpoint of Tx and Rx for a LOS path; `[n_out]` of `[3, n_path]`
- **`path_gain`** *(optional)* — Path gain, linear (see Notes); `[n_out]` of `[n_path, n_freq]`
- **`path_length`** *(optional)* — Length of the polyline from the Tx through the interaction points to the Rx in m;
  `[n_out]` of `[n_path]`
- **`polmat`** *(optional)* — Polarization transfer matrix, `[n_out]` of `[8, n_path, n_freq]`; version 6: the
  complex scalar coefficient, `[n_out]` of `[2, n_path, n_freq]`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** *(optional)* — Azimuth and elevation of departure (at the Tx) and
  arrival (at the Rx) in rad; `[n_out]` of `[n_path]`
- **`path_coord`** *(optional)* — Points of each path from the Tx through the interaction points to the Rx;
  `[n_out]` of `[n_path]` of `[3, n_interact + 2]`
- **`n_interact`** *(optional)* — Number of interaction points of each path, 0 = LOS; `[n_out]` of `[n_path]`
- **`coord`** *(optional)* — Interaction points of all paths, concatenated in path order; `[n_out]` of
  `[3, sum(n_interact)]`
- **`interact_type`** *(optional)* — Interaction type codes ([ray_state_update](#ray_state_update); GBSM paths: see
  [QRT file format: stored values](formats/qrt.md#qrt-stored-values)), concatenated like `coord`; `[n_out]` of
  `[sum(n_interact)]`

### Example:
```cpp
// Read all CIRs of origin 0 in chunks of 256, so that only one chunk is in memory at a time
std::ifstream stream("scene.qrt", std::ios::in | std::ios::binary);
auto cache = quadriga_lib::qrt_read_cache_init("scene.qrt", &stream);
std::vector<arma::mat> path_gain;
std::vector<arma::vec> path_length;
for (arma::uword i0 = 0; i0 < cache.n_cir; i0 += 256)
{
    arma::uvec i_cir = arma::regspace<arma::uvec>(i0, std::min(i0 + 256, (arma::uword)cache.n_cir) - 1);
    quadriga_lib::qrt_file_read<double>("", i_cir, 0, false, true,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &path_gain, &path_length,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        &stream, &cache);

    // ... use path_gain[k], path_length[k] of CIR i_cir[k]
}
```

### Notes:
- **Path gain**: the file stores per path the coefficients with the interaction (material) losses; the reader adds the
  propagation loss of the path length $d$, for EM files (version 5) the free-space loss
  $\mathrm{PL} = 32.45 + 20 \log_{10}(f / \mathrm{GHz}) + 20 \log_{10}(d / \mathrm{m})$ dB, for scalar files (version 6)
  the spherical spreading and the air absorption $\alpha(f)$ of ISO 9613-1 at 20 °C, 50 % humidity and 1 atm,
  $\mathrm{PL} = 20 \log_{10}(d / \mathrm{m}) + \alpha(f) \, d$ dB. With $p$ the larger column power of the stored
  matrix (version 6: the power of the coefficient):
  | `normalize_polmat` | `polmat` | `path_gain` |
  | ------------------ | -------- | ----------- |
  | `false` | As stored | $10^{-\mathrm{PL}/10}$ |
  | `true` | Stored matrix divided by $\sqrt{p}$: largest column power 1 (uplink: row power) | $p \cdot 10^{-\mathrm{PL}/10}$ |

- **Uplink**: `polmat` is the transpose of the downlink matrix (reciprocal channel, no conjugation) with the same
  `path_gain`; positions, orientations, angles, `fbs_pos`, `lbs_pos` and `path_coord` swap their ends.
  `n_interact`, `coord` and `interact_type` keep the stored order from the origin to the destination, and the type
  codes describe that traversal
- An origin slot that is not written yet gives zero positions and orientations and no paths
- **Errors**: an index out of range throws `std::invalid_argument` before any output is changed. A file that cannot be
  opened, is not a [QRT file](formats/qrt.md), or is truncated or corrupt (counts or offsets beyond
  the file, path blocks of different CIRs that overlap; path data only when it is read) throws `std::runtime_error`, and
  outputs may then be partly written. A message about one requested CIR starts with `Snapshot <k>: `, with `k` its
  position in `i_cir`

### See also:
- [qrt_read_cache_init](#qrt_read_cache_init) (cache for reading a file in parts)
- [qrt_file_parse](#qrt_file_parse) (metadata without path data)
- [qrt_file_read_raw](#qrt_file_read_raw) (the stored paths as path objects)

---
<a id="qrt_file_read_raw"></a>
## qrt_file_read_raw
Read the stored paths of one origin of a QRT file as path objects

Not in: MATLAB, Python

- Returns the paths that [qrt_file_append](#qrt_file_append) wrote for origin `i_orig` as [path](#path) objects, CIR by CIR, each with its
  CIR index `i_cir`, interaction points, coefficients and interaction type codes; [qrt_file_read](#qrt_file_read) returns the same
  data as CIR data
- `length` and the counters `n_ref`, `n_tra`, `n_sub`, `n_sct` of [path](#path) are not stored and stay 0
- An origin slot that is not written yet gives an empty vector
- To read many origins, pass an open stream and a cache of [qrt_read_cache_init](#qrt_read_cache_init), so that the header is read once
- Throws `std::runtime_error` for file errors as [qrt_file_read](#qrt_file_read)

### Declaration:
```cpp
std::vector<quadriga_lib::path> quadriga_lib::qrt_file_read_raw(
    const std::string &fn,
    arma::uword i_orig = 0,
    std::ifstream *file = nullptr,
    const qrt_read_cache *cache = nullptr);
```

### Inputs:
- **`fn`** — File name; not used when `file` is given
- **`i_orig`** *(optional)* — Origin index, 0-based, below `n_orig`
- **`file`** *(optional)* — Open binary stream of the file in a good state, left open; `nullptr` opens and closes the
  file
- **`cache`** *(optional)* — Metadata of the file from [qrt_read_cache_init](#qrt_read_cache_init)

### Returns:
- Paths of the origin in CIR order; `[n_path]`

### See also:
- [qrt_file_append](#qrt_file_append) (writes the paths)
- [qrt_file_read](#qrt_file_read) (reads the paths as CIR data)

---
<a id="qrt_paths_from_scatterers"></a>
## qrt_paths_from_scatterers
Path objects of one CIR from spherical path data, for qrt_file_append

Not in: MATLAB, Python

- Converts the paths of one Tx-Rx pair (e.g. of [ssf_paths](#ssf_paths) with `drift` mobility) into [path](#path) objects for
  [qrt_file_append](#qrt_file_append); one call per CIR, the objects of all CIRs of one origin appended together
- Interactions: LOS none; GR one reflection at `lbs_pos` (code 129, `n_ref` = 1); NLOS two point scatterers at
  `fbs_pos`, `lbs_pos` (code 193, `n_sct` = 2); `length` = polyline from the Tx to the last interaction. Counters
  and `length` exist on the returned objects only, files store the codes ([qrt_file_read_raw](#qrt_file_read_raw) returns 0)
- The path gain and the inverse free-space loss of the polyline are folded into the stored Jones matrices, so that
  [qrt_file_read](#qrt_file_read) (`uplink = false`, either `normalize_polmat`) returns sqrt(`path_gain`)·`polmat` per complex entry
  within float32 accuracy, the polyline as `path_length` and `path_type` as `n_interact`
- `tx_pos` must be the `orig_pos` of [qrt_file_append](#qrt_file_append) and `rx_pos` the CIR position of [qrt_file_init](#qrt_file_init), since
  [qrt_file_read](#qrt_file_read) recomputes the lengths from the stored positions; not checked
- Float32 storage: use local coordinates, shifted in x and y only (ground at z = 0); errors: see
  [QRT file format: precision](formats/qrt.md#qrt-precision)
- Memory: 80 to 105 bytes per path object at one frequency, e.g. 3 to 4 GB for 1000 UTs, 100 snapshots, 381 rays
- Throws for a path of length 0 in float32 (e.g. LOS with `tx_pos` = `rx_pos`) and for values beyond float32

### Declaration:
```cpp
std::vector<quadriga_lib::path> quadriga_lib::qrt_paths_from_scatterers(
    const double_list &center_freq,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::mat &fbs_pos,
    const arma::mat &lbs_pos,
    const arma::mat &path_gain,
    const arma::cube &polmat,
    const arma::u32_vec &path_type,
    arma::uword i_cir = 0);
```

### Inputs:
- **`center_freq`** — Frequencies in Hz, finite and > 0, 1 to 127 entries; `[n_freq]`
- **`tx_pos`** — Tx (origin) position in m, finite; `[3, 1]` or `[1, 3]`
- **`rx_pos`** — Rx position of the CIR in m, finite; `[3, 1]` or `[1, 3]`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m, finite (GR: `lbs_pos`);
  `[3, n_path]`
- **`path_gain`** — Path gains, linear, finite and >= 0; `[n_path, n_freq]`
- **`polmat`** — Polarization transfer matrices, finite; `[8, n_path, n_freq]`
- **`path_type`** — Path type, 0 = LOS, 1 = GR, 2 = NLOS, at most one LOS and one GR; `[n_path]`
- **`i_cir`** *(optional)* — CIR index, 0-based, stored in `path::i_cir`, < 2^32

### Returns:
- Path objects in input order, EM layout with `n_freq` frequencies; `[n_path]`

### See also:
- [qrt_file_append](#qrt_file_append) (writes the paths)
- [gbsm_rays_from_paths](#gbsm_rays_from_paths) (ray data from the paths read back)

---
<a id="qrt_read_cache_init"></a>
## qrt_read_cache_init
Read the metadata of a QRT file into a cache for repeated reads

Not in: MATLAB, Python

- Reads the header of a QRT file once and precomputes the byte offsets of the path data, so that [qrt_file_read](#qrt_file_read) and
  [qrt_file_read_raw](#qrt_file_read_raw) with this cache and an open stream read only the requested data, 2 seeks and 4 reads per CIR
- Use it to read a file in parts, e.g. in chunks of CIRs or one origin after another (Example of [qrt_file_read](#qrt_file_read))
- The cache describes the file as it was read: create a new one after [qrt_file_append](#qrt_file_append)
- Throws `std::runtime_error` for a file that cannot be opened, is not a [QRT file](formats/qrt.md), or is truncated
  or corrupt (counts or offsets beyond the file, two origins with one data block)

### Declaration:
```cpp
quadriga_lib::qrt_read_cache quadriga_lib::qrt_read_cache_init(
    const std::string &fn,
    std::ifstream *file = nullptr);
```

### Inputs:
- **`fn`** — File name; not used when `file` is given
- **`file`** *(optional)* — Open binary stream of the file in a good state, left open; `nullptr` opens and closes the
  file

### Returns:
- The cache, a `quadriga_lib::qrt_read_cache` with the members:
  | Member | Type | Description |
  | ------ | ---- | ----------- |
  | `version` | `int` | File version, 5 or 6 |
  | `n_orig`, `n_cir`, `n_dest`, `n_freq` | `unsigned` | Numbers of origin slots, CIRs, destinations (0 if the file lists none) and frequencies |
  | `freq` | `arma::fvec` | Frequencies in Hz as [qrt_file_parse](#qrt_file_parse) returns them; `[n_freq]` |
  | `cir_pos`, `cir_orientation` | `arma::fmat` | CIR positions in m and orientations in rad; `[n_cir, 3]` |
  | `orig_pos_all`, `orig_orientation` | `arma::fmat` | Origin positions in m and orientations in rad; `[n_orig, 3]` |
  | `orig_index` | `arma::u64_vec` | Byte offset of the data block of each origin, 0 = slot not written yet; `[n_orig]` |
  | `path_data_offset` | `arma::u64_vec` | Byte offset of the CIR index table of each origin, 0 = slot not written yet; `[n_orig]` |

### See also:
- [qrt_file_read](#qrt_file_read) (reads CIRs with the cache)
- [qrt_file_read_raw](#qrt_file_read_raw) (reads the paths of an origin with the cache)

---
<a id="quantize_delays"></a>
## quantize_delays
Map the path delays to a tap grid by two-tap interpolation

Also in: [MATLAB](quadriga_lib_api_mex.md#quantize_delays) · [Python](quadriga_lib_api_python.md#quantize_delays)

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

### Declaration:
```cpp
void quadriga_lib::quantize_delays(
    const std::vector<arma::Cube<std::complex<dtype>>> &coeff,
    const std::vector<arma::Cube<dtype>> &delay,
    std::vector<arma::Cube<std::complex<dtype>>> &coeff_quant,
    std::vector<arma::Cube<dtype>> &delay_quant,
    double tap_spacing = 5.0e-9,
    arma::uword max_taps = 48,
    double power_exponent = 1.0,
    int fix_taps = 0);
```

### Inputs:
- **`coeff`** — Channel coefficients; `[n_snap]` cubes
  `[n_rx, n_tx, n_path_s]`, at least one; `n_path_s` may differ between the snapshots, `n_rx` and `n_tx` (>= 1) not
- **`delay`** — Delays in s; `[n_snap]` cubes `[n_rx, n_tx, n_path_s]` or `[1, 1, n_path_s]`, one of the two forms for
  all snapshots; finite, above `-tap_spacing / 2` and below `2^31` · `tap_spacing`
- **`tap_spacing`** *(optional)* — Tap spacing in s, > 0 and finite; 5 ns is a sampling rate of 200 MHz
- **`max_taps`** *(optional)* — Largest number of taps of a grid; 0 = unlimited
- **`power_exponent`** *(optional)* — Interpolation exponent $\alpha$, > 0
- **`fix_taps`** *(optional)* — Which coefficients share a grid:

  | Value | Grid |
  | ----- | ---- |
  | 0 | One grid per antenna pair and snapshot |
  | 1 | One grid for all antenna pairs and snapshots |
  | 2 | One grid per snapshot for all its antenna pairs; the grids of the snapshots differ |
  | 3 | One grid per antenna pair for all snapshots |

### Outputs:
- **`coeff_quant`** — Coefficients per tap; `[n_snap]` cubes
  `[n_rx, n_tx, n_taps]`
- **`delay_quant`** — Tap delays in s; `[n_snap]` cubes `[n_rx, n_tx, n_taps]`, or `[1, 1, n_taps]` for delays
  `[1, 1, n_path_s]` with `fix_taps` 1 or 2

### Notes:
- Negative delays: delays in `(-tap_spacing / 2, 0)` count as 0, all their power goes to tap 0 (the error is below
  `tap_spacing / 2`, as for rounding to the nearest tap)
- Relative delays (`use_absolute_delays = false` in [get_channels_spherical](#get_channels_spherical), [get_channels_planar](#get_channels_planar) and
  [get_channels_multifreq](#get_channels_multifreq)) are negative for element pairs that are closer to each other than the phase centres,
  by up to (half the Tx array size + half the Rx array size) / propagation speed. They stay above
  `-tap_spacing / 2` only while these half sizes add up to less than about 0.75 m for radio at 5 ns taps, or 3.6 mm
  for sound at 48 kHz taps, i.e. practically never for acoustic arrays: use absolute delays then
- The upper limit of `2^31` taps is e.g. 10.7 s at 5 ns or 12.4 h at 48 kHz; run time and memory depend on the
  number of paths and taps, not on the delay values

### See also:
- [freq_response](#freq_response) (frequency response of the paths or taps)
- [calc_delay_spread](#calc_delay_spread) (delay spread, with an optional delay granularity)

---
<a id="spatial_correlation"></a>
## spatial_correlation
MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models

Also in: [MATLAB](quadriga_lib_api_mex.md#spatial_correlation) · [Python](quadriga_lib_api_python.md#channel.spatial_correlation)

- The spatial correlation matrix R_spat of the 3GPP test specifications (TS 36.101 and TS 38.101-4, Annex B) for
  uniform linear and cross-polarised panel arrays at the BS and the UT, as input `corr` of [get_channels_tdl](#get_channels_tdl)
  (TR 38.901 clause 7.7.5.2); the matrices of real arrays come from the output `corr` of [get_channels_cdl](#get_channels_cdl)
- Ports of each end in the order of the [generate_antenna](#generate_antenna) panels: the polarisation varies fastest, then the row
  (`M_P`), then the column (`N_P`). A port pair has the 0-based index `i_ut + n_ut · i_bs`, the order of a downlink
  `coeff` slice (`i_rx + n_rx · i_tx`). The TS number the antennas with the polarisation slowest and, in 2D arrays,
  the column fastest, so their printed matrices list the pairs in another order
- For the pairs of the BS port (p, m, n) and the UT port (q, k, l), and of (p', m', n') and (q', k', l'), with M, N, K
  and L rows and columns at the BS and the UT:

  $$R = \alpha_V^{((m-m')/(M-1))^2} \alpha_H^{((n-n')/(N-1))^2} \beta_V^{((k-k')/(K-1))^2} \beta_H^{((l-l')/(L-1))^2} g$$

  with a factor 1 for a dimension of size 1; g = 0 for q ≠ q', g = 1 for q = q' and p = p', otherwise g = −γ for the
  first and +γ for the second UT polarisation
- The matrix describes the downlink (the BS is the Tx). The `uplink` of [get_channels_tdl](#get_channels_tdl) reverses the finished
  channel, whose pairs then have the index `i_bs + n_bs · i_ut`; this gives the uplink matrices of TS 36.104 and
  TS 38.104 with the pairs reordered

### Declaration:
```cpp
arma::cx_cube quadriga_lib::spatial_correlation(
    const uint_list &bs_ports,
    const uint_list &ut_ports,
    const double_list &alpha = {},
    const double_list &beta = {},
    double gamma = 0.0);
```

### Inputs:
- **`bs_ports`** — BS ports `{M_P, N_P, P}`: per column (vertical), per row (horizontal), and the number of
  polarisations, 1 or 2 (not the `pol` code of [generate_antenna](#generate_antenna)); missing or zero entries are 1; (N1, N2, P) in
  the TS; at most 4096 port pairs together with `ut_ports`
- **`ut_ports`** — UT ports `{M_P, N_P, P}`, as `bs_ports`
- **`alpha`** *(optional)* — BS correlation `{vertical, horizontal}` (α1 and α2 in the TS), in [0, 1]; one value
  for both; omitted = 0
- **`beta`** *(optional)* — UT correlation `{vertical, horizontal}`, in [0, 1]; one value for both; omitted = 0
- **`gamma`** *(optional)* — Cross-polar correlation γ between the two BS polarisations, in [−1, 1]; no effect with one
  BS polarisation

### Returns:
- Correlation matrix `[n_pair, n_pair, 1]`, `n_pair = n_bs · n_ut`, with imaginary part 0

### Example:
```cpp
// TDLA30-10 with the cross-polarised high correlation, 8 BS and 2 UT ports
const arma::cx_cube R = quadriga_lib::spatial_correlation({4, 1, 2}, {1, 1, 2}, 0.9, 0.9, 0.3);
auto chan = quadriga_lib::get_channels_tdl("TDLA30", 8, 2, 3.5e9, 1, 1, {}, {1.0, 1e-3}, 10.0, 0.0, R);

// Uplink, medium correlation of TS 38.104, 4 BS and 2 UT ports; the inputs describe the downlink
const arma::cx_cube R_ul = quadriga_lib::spatial_correlation({4}, {2}, 0.9, 0.3);
auto ul = quadriga_lib::get_channels_tdl("TDL-A", 4, 2, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, R_ul, {}, {}, {},
                                         {}, {}, 32, true);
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
- [get_channels_tdl](#get_channels_tdl) (the TDL channels with this correlation)
- [get_channels_cdl](#get_channels_cdl) (the correlation of a CDL model between real arrays)
- [generate_antenna](#generate_antenna) (the port order of the panel arrays)

---

<a id="sec-channel-generators"></a>
# Channel generators

The functions of this section compute the channel coefficients of a link from its propagation paths and the antenna
arrays at both ends. They apply the antenna patterns, the polarization and the motion of the antennas, and return the
coefficients and delays that the functions of section "Channel data and processing" work with. The coefficients are
given per port pair: `n_tx` and `n_rx` count the ports of the arrays, after their port weights.

**Generators:**

- [get_channels_spherical](#get_channels_spherical): paths given by their first- and last-bounce scatterers; each antenna element sees the path
  from its own position (spherical wavefronts), so it covers large arrays and short distances
- [get_channels_planar](#get_channels_planar): paths given by their departure and arrival angles; all elements of an array see the same
  direction (planar wavefronts)
- [get_channels_multifreq](#get_channels_multifreq): as [get_channels_spherical](#get_channels_spherical), at several frequencies with frequency-dependent antennas,
  path gains and polarization, for radio and acoustic waves
- [get_channels_irs](#get_channels_irs): paths over an intelligent reflecting surface (IRS), from two path sets that meet at the IRS array
- [get_channels_ieee_indoor](#get_channels_ieee_indoor): complete channels of the IEEE TGn, TGac, TGah and TGax indoor models
- [get_channels_tr38901](#get_channels_tr38901): complete channels of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF) in one call
- [get_channels_cdl](#get_channels_cdl): channels of the CDL models of 3GPP TR 38.901 and the NTN models of TR 38.811 for link-level
  simulations, with real antenna arrays
- [get_channels_tdl](#get_channels_tdl): channels of the TDL models of 3GPP TR 38.901 and the NTN models of TR 38.811, and the test
  profiles of TS 38.101-4, TS 36.101 and TS 38.101-5 for link-level simulations, with fading per port pair, optionally
  correlated with a matrix from [spatial_correlation](#spatial_correlation)

The paths come from a ray tracer (e.g. [qrt_file_read](#qrt_file_read)), from the geometry-based stochastic model, or from the user.
For complete channels of a network layout, see [get_channels_layout](#get_channels_layout).

**Terms** (full list in the [Glossary](#glossary)):

- **Path gain**: the linear power gain of a path without antennas, `[n_path]`
- **Path length**: the length of a path from the Tx to the Rx phase center in m, which sets its delay
- **Polarization transfer matrix** `polmat`: the Jones matrix of each path, `[8, n_path]` with interleaved real and
  imaginary parts (Glossary, "Polarization")
- **Absolute delays**: `use_absolute_delays = true` keeps the LOS delay in all paths; otherwise the delays are
  relative to the LOS path
- **Vector form**: [get_channels_planar](#get_channels_planar) and [get_channels_spherical](#get_channels_spherical) have same-name overloads that compute
  several snapshots at once, one entry per snapshot

---
<a id="get_channels_cdl"></a>
## get_channels_cdl
Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_cdl) · [Python](quadriga_lib_api_python.md#channel.cdl)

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

### Declaration:
```cpp
std::vector<channel<double>> quadriga_lib::get_channels_cdl(
    const arrayant<double> &tx_array,
    const arrayant<double> &rx_array,
    const std::string &model,
    double center_freq = 3.5e9,
    arma::uword n_drop = 1,
    arma::sword seed = -1,
    const double_list &ds_kf = {},
    const double_list &time_grid = {},
    const double_mat &tx_velocity = {},
    const double_mat &rx_velocity = {},
    const double_mat &tx_orientation = {},
    const double_mat &rx_orientation = {},
    const double_list &spread_deg = {},
    const double_list &mean_deg = {},
    const double_list &window = {},
    bool uplink = false,
    bool normalize = true,
    bool keep_los = false,
    bool scale_rays = false,
    arma::cx_cube *corr = nullptr);
```

### Inputs:
- **`tx_array`** — Tx antenna array, the BS (the departure side of the tables), valid ([arrayant](#arrayant)), `n_tx` ports
- **`rx_array`** — Rx antenna array, the UT (the arrival side), `n_rx` ports
- **`model`** — `"CDL-A"` to `"CDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-CDL-A"` to `"NTN-CDL-D"` of
  TR 38.811 (C and D have a LOS path)
- **`center_freq`** *(optional)* — Carrier frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not
  checked) with a bandwidth of up to 2 GHz
- **`n_drop`** *(optional)* — Number of independent realisations, >= 1
- **`seed`** *(optional)* — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system
  random device
- **`ds_kf`** *(optional)* — `{ds, kf_dB}`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns;
  K-factor in dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default
  the model value (CDL-D 8.98, CDL-E 9.27, NTN-CDL-C 10.0, NTN-CDL-D 7.0 dB); -Inf removes the LOS path (not with
  `normalize` = false), Inf leaves only the LOS path; NaN or missing: default
- **`time_grid`** *(optional)* — `{T, dt}` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; omitted =
  one snapshot
- **`tx_velocity`**, **`rx_velocity`** *(optional)* — Cartesian velocity `[v_x, v_y, v_z]` of each end in m/s in the
  GCS (speed and direction, not angles), `[3, 1]`; the Doppler shift of a ray is positive when the end moves along its
  departure (Tx) or arrival (Rx) direction; omitted = 0
- **`tx_orientation`**, **`rx_orientation`** *(optional)* — Euler angles (bank, tilt, heading) of the arrays in rad,
  `[3, 1]`; omitted = 0
- **`spread_deg`** *(optional)* — Cluster angular spreads `{ASD, ASA, ESD, ESA}` in degrees, >= 0 (TR 38.901 Annex A.5):
  the angles are scaled around their mean to reach them; a spread the model cannot reach throws; NaN or missing: not
  scaled
- **`mean_deg`** *(optional)* — Cluster mean angles `{AOD, AOA, EOD, EOA}` in degrees (eq. 7.7-5); a mean without a
  spread shifts the angles; NaN or missing: the model mean; NTN models: the EOD entry is minus the satellite elevation
  (Notes)
- **`window`** *(optional)* — Delay window `{start, end}` in s, 0 <= start <= end: rows with a scaled delay outside
  lose their power, both limits included (our reading of the brick-wall window of 7.7.1); omitted = none
- **`uplink`** *(optional)* — Return the uplink (Notes); all inputs still describe the downlink
- **`normalize`** *(optional)* — true: the path powers sum to 1, LOS included; false: the table powers after the
  K-factor, also after the window
- **`keep_los`** *(optional)* — Keep the LOS direction while scaling the angles (eq. 7.7-6); models with a LOS path, not
  with `mean_deg` (NTN models: except its EOD entry)
- **`scale_rays`** *(optional)* — Scale the cluster widths (c_ASD, c_ASA, c_ZSD, c_ZSA) by the same factors as the
  angles; false: the widths of the table, as in eq. 7.7-5

### Output:
- **`corr`** *(optional)* — Spatial correlation of each path between the arrays (Notes), `[n_pair, n_pair, n_path]`,
  `n_pair = n_rx · n_tx`: R(a, b) = E[h_a · conj(h_b)] over the path power, for the port pairs a = `i_rx + n_rx · i_tx`
  (0-based) of the downlink, also with `uplink`; the input `corr` of [get_channels_tdl](#get_channels_tdl); omitted = not computed

### Returns:
- One [channel](#channel) per realisation, `[n_drop]`, named `"CDL-A_0"`, `"CDL-A_1"`, …:
  - `coeff` and `delay` per snapshot `[n_rx, n_tx, n_path]` (uplink `[n_tx, n_rx, n_path]`, with `n_tx` and `n_rx`
    still the ports of `tx_array` and `rx_array`); the TR has one delay per cluster, here the delay of a path is the
    mean over its rays for each port pair and includes the travel time across the arrays, so it can be slightly
    negative
  - `path_gain` `[n_path]`: the path powers of the scaled table; `path_angles` `[n_path, 4]`: its cluster angles in
    rad, in the channel order `{AOD, EOD, AOA, EOA}`; elevations are not folded and can exceed ±90 degrees
  - `tx_pos`, `rx_pos` `[3, n_snap]`: virtual positions that start at the origin and move with the velocities; the
    orientations `[3, n_snap]` and `center_freq`

### Example:
```cpp
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 4}, {}, {3, 1});
const auto ut = quadriga_lib::generate_antenna<double>("xpol");

// CDL-C, 300 ns, 100 realisations over 10 ms, UT at 10 m/s
auto chan = quadriga_lib::get_channels_cdl(bs, ut, "CDL-C", 3.5e9, 100, 1, {300e-9}, {10e-3, 1e-3}, {},
                                           {10.0, 0.0, 0.0});

// CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
auto c2 = quadriga_lib::get_channels_cdl(bs, ut, "CDL-D", 3.5e9, 1, 1, {100e-9, 12.0}, {}, {}, {}, {},
                                         {}, {5.0}, {}, {}, false, true, true);

// NTN-CDL-C seen at a satellite elevation of 70 degrees instead of the 50 degrees of the table
auto c3 = quadriga_lib::get_channels_cdl(bs, ut, "NTN-CDL-C", 3.5e9, 1, 1, {50e-9}, {}, {}, {}, {}, {},
                                         {}, {arma::datum::nan, arma::datum::nan, -70.0});

// TDL-C with the spatial correlation of CDL-C between these arrays (32 x 2 ports)
arma::cx_cube R;
quadriga_lib::get_channels_cdl(bs, ut, "CDL-C", 3.5e9, 1, 1, {300e-9}, {}, {}, {}, {}, {}, {}, {}, {},
                               false, true, false, false, &R);
auto c4 = quadriga_lib::get_channels_tdl("TDL-C", 32, 2, 3.5e9, 1, 1, {300e-9},
                                         {1.0, 1e-3}, 10.0, 0.0, R);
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
    of TR 38.811 clause 6.9.2 (Notes of [get_channels_tdl](#get_channels_tdl))
- **Spatial correlation** `corr`: the exact mean of h · h^H / P over the random coupling and phases of the rays
  - Fading paths: for each pair of polarisations, the Kronecker product of the Tx and the Rx port covariances over the
    ray directions of the cluster, the cross-polar pairs weighted by 1 / XPR. The diagonal holds the array gains, so it
    is not 1 in general
  - LOS path: vec(l) · vec(l)^H, with l the LOS coefficients of the first snapshot over the square root of the LOS power
  - `corr` does not depend on `n_drop`, `seed`, `time_grid` or the velocities and needs n_pair² · n_path · 16 bytes,
    e.g. 25 MB for 64 x 4 ports and CDL-C
- **CDL to TDL**: [get_channels_tdl](#get_channels_tdl) with the TDL of the same letter and the same `ds_kf` and `window` takes
  `corr` as it is (Example). Its paths then have the spatial covariance of the CDL model with these arrays, but the
  classical Doppler spectrum instead of that of the cluster directions, and one delay per path
  - Models with a LOS path: also pass l of a downlink call as `los_matrix`,
    `chan[0].coeff[0].slice(0) / std::sqrt(chan[0].path_gain[0][0])`; without it, the LOS path lacks the array gains
    and the K-factor of the port pairs is wrong
  - Fixed profile, such as TDLA30 from CDL-A: pass one slice `[n_pair, n_pair, 1]`, the mean of the slices of the
    fading paths weighted by their `path_gain`

### See also:
- [channel](#channel) (the returned objects)
- [freq_response](#freq_response) (frequency response of the channels at given subcarriers)
- [get_channels_tdl](#get_channels_tdl) (the TDL models without antenna arrays)
- [get_channels_tr38901](#get_channels_tr38901) (channels of the TR 38.901 scenarios with a network layout)
- [channel_reverse](#channel_reverse) (the uplink)

---
<a id="get_channels_ieee_indoor"></a>
## get_channels_ieee_indoor
Generate indoor MIMO channels of the IEEE TGn, TGac, TGah and TGax models

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_ieee_indoor) · [Python](quadriga_lib_api_python.md#channel.ieee_indoor)

- Channels of the IEEE 802.11 indoor models A to F (TGn), with the TGac extensions (several users with offset angles,
  tap interpolation for shorter tap spacings), the floor loss of TGah below 1 GHz and the floor and wall loss of TGax
  above; one channel per user
- 2D model: azimuth angles only and motion in the horizontal plane; [get_channels_planar](#get_channels_planar) computes the coefficients
  with the AP and station arrays
- Static channels (`observation_time = 0`, one snapshot) or time-evolving channels with the Doppler shifts of the
  station and the environment

### Declaration:
```cpp
std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_ieee_indoor(
    const quadriga_lib::arrayant<double> &ap_array,
    const quadriga_lib::arrayant<double> &sta_array,
    const std::string &channel_type,
    double center_freq = 5.25e9,
    double tap_spacing = 10.0e-9,
    arma::uword n_users = 1,
    double observation_time = 0.0,
    double update_interval = 1.0e-3,
    double speed_station_kmh = 0.0,
    double speed_env_kmh = 1.2,
    const double_list &dist = {},
    const uint_list &n_floors = {},
    bool uplink = false,
    const double_mat &offset_angles_deg = {},
    arma::uword n_subpath = 20,
    double doppler_effect = 50.0,
    arma::sword seed = -1,
    double kf_dB = NAN,
    double xpr_nlos_dB = NAN,
    double sf_std_los_dB = NAN,
    double sf_std_nlos_dB = NAN,
    double dist_breakpoint = NAN,
    const uint_list &n_walls = {},
    double wall_loss_dB = 5.0);
```

### Inputs:
- **`ap_array`**, **`sta_array`** — AP and station array, valid ([arrayant](#arrayant)); `n_ap` and `n_sta` ports
- **`channel_type`** — Model: `"A"`, `"B"`, `"C"`, `"D"`, `"E"` or `"F"`
- **`center_freq`** *(optional)* — Carrier frequency in Hz, finite, above 100 MHz
- **`tap_spacing`** *(optional)* — Tap spacing in s, 10 ns divided by a power of 2
- **`n_users`** *(optional)* — Number of users, >= 1
- **`observation_time`** *(optional)* — Observation time in s, finite, >= 0; 0: one snapshot
- **`update_interval`** *(optional)* — Time between snapshots in s, finite, > 0
- **`speed_station_kmh`** *(optional)* — Station speed in km/h, finite
- **`speed_env_kmh`** *(optional)* — Speed of the environment in km/h, finite; TGn 1.2, TGac 0.089
- **`dist`** *(optional)* — Horizontal AP-station distance in m per user, finite, > 0; one value for all users or
  `[n_users]`; empty: 4.99 m
- **`n_floors`** *(optional)* — Floors between AP and station per user, 0 to 4; one value or `[n_users]`; empty: 0
- **`uplink`** *(optional)* — Return the uplink, with the station as Tx
- **`offset_angles_deg`** *(optional)* — Offset angles in degrees per user, finite; rows: AoD LOS, AoD NLOS, AoA LOS,
  AoA NLOS; `[4, n_users]`; empty: 0 for one user, the pseudo-random offsets of TGac for several
- **`n_subpath`** *(optional)* — Sub-paths per tap, >= 1
- **`doppler_effect`** *(optional)* — Special Doppler (Notes): the mains frequency in Hz for models D and E, the vehicle
  speed in km/h for model F; finite, >= 0; 0 disables it
- **`seed`** *(optional)* — Seed of the random numbers; -1: the system random device; other values give the same
  channels on all platforms
- **`kf_dB`** *(optional)* — Ricean K-factor of the first tap in dB; -Inf and Inf allowed; NaN: model default (Notes)
- **`xpr_nlos_dB`** *(optional)* — Cross-polarization ratio of the NLOS paths in dB; Inf: no cross-polar power,
  -Inf: only cross-polar power; NaN: model default
- **`sf_std_los_dB`**, **`sf_std_nlos_dB`** *(optional)* — Standard deviation of the shadow fading in dB below and above
  the breakpoint distance, finite, >= 0; NaN: model default
- **`dist_breakpoint`** *(optional)* — Breakpoint distance in m, finite, > 0; NaN: model default
- **`n_walls`** *(optional)* — Walls between AP and station per user (TGax); one value or `[n_users]`; empty: 0
- **`wall_loss_dB`** *(optional)* — Loss of one wall in dB, finite; TGax: 5 or 7

### Returns:
- One [channel](#channel) per user, `[n_users]`, with `name` (`"AP1_STA<i>"`, uplink `"STA<i>_AP1"`, users from 1),
  `center_freq`, the positions and orientations (station positions `[3, n_snap]`), and per snapshot `coeff`, `delay`
  `[n_rx, n_tx, n_path]` (downlink `[n_sta, n_ap, n_path]`) and `path_gain` `[n_path]`: the path powers without
  antennas, with path loss and shadow fading, whose mean over the snapshots is the power of the model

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
  practically no power (`kf_dB` beyond about ±130 to ±140 dB, depending on the model, e.g. -Inf: the LOS path) is not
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
  toward the AP or a scatterer gives a positive $f_D$, as [get_channels_spherical](#get_channels_spherical) along the returned station
  positions
- **Special Doppler** (`doppler_effect` > 0): models D and E modulate three taps with fluorescent light at the
  harmonics of the mains frequency, model F adds the reflection of a moving vehicle to one tap (TGn)
- **Uplink**: the coefficients and delays are the transposed downlink ones (reciprocal channel, no conjugation, the same
  Doppler shift); the positions and orientations are swapped, the station is the Tx

### See also:
- [get_channels_planar](#get_channels_planar) (computes the coefficients)
- [get_channels_cdl](#get_channels_cdl) (the CDL link-level models of 3GPP TR 38.901 and TR 38.811)
- [get_channels_tdl](#get_channels_tdl) (the TDL link-level models of 3GPP TR 38.901 and TR 38.811 and the TS test profiles)
- [IEEE 802.11-03/940r4 - TGn Channel Models](https://mentor.ieee.org/802.11/dcn/03/11-03-0940-04-000n-tgn-channel-models.doc)
- [IEEE 802.11-09/0308r12 - TGac Channel Model Addendum](https://mentor.ieee.org/802.11/dcn/09/11-09-0308-12-00ac-tgac-channel-model-addendum-document.doc)
- [IEEE 802.11-11/0968r4 - TGah Channel Model](https://mentor.ieee.org/802.11/dcn/11/11-11-0968-04-00ah-channel-model-text.docx)
- [IEEE 802.11-14/0882r4 - IEEE 802.11ax Channel Model](https://mentor.ieee.org/802.11/dcn/14/11-14-0882-04-00ax-tgax-channel-model-document.docx)
- [S. Jaeckel; "A modern C++ framework for the IEEE indoor channel models"; IEEE 802.11-25/2318r0; Tech. Rep., 2025](http://quadriga-lib.org/publications/11-25-2318-00-0ucm-a-modern-cpp-framework-for-the-ieee-indoor-channel-models.pdf)

---
<a id="get_channels_irs"></a>
## get_channels_irs
Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_irs) · [Python](quadriga_lib_api_python.md#channel.irs)

- Paths of one link over an intelligent reflecting surface (IRS) with `n_irs` elements: segment 1 from the Tx to the
  IRS and segment 2 from the IRS to the Rx, each computed by [get_channels_spherical](#get_channels_spherical) with the IRS elements as Rx and
  Tx elements; each output path combines one path of each segment
- Each IRS element $k$ reflects once with its weight $w_k$, column `i_irs` of the IRS port weights (a codebook entry):
  per path pair, $\mathbf{H} = \mathbf{B} \, \mathrm{diag}(\mathbf{w}) \, \mathbf{A}$ with the element channels
  $\mathbf{A}$ of segment 1 `[n_irs, n_tx]` and $\mathbf{B}$ of segment 2 `[n_rx, n_irs]`
- The delay of a pair is the sum of its segment delays, each the $|w_k|^2$-weighted mean over the IRS elements; the
  departure angles come from segment 1, the arrival angles from segment 2, as $|w_k|^2$-weighted mean directions
- Kept are the path pairs whose strongest coefficient has a power above `threshold_dB`, or those set in `active_path`;
  the pair of segment-1 path $i_1$ and segment-2 path $i_2$ has the index $i_1 n_{\mathrm{path},2} + i_2$ in
  `active_path` and `active_path_out`, and the output keeps this order

### Declaration:
```cpp
void quadriga_lib::get_channels_irs(
    const quadriga_lib::arrayant<dtype> &tx_array,
    const quadriga_lib::arrayant<dtype> &rx_array,
    const quadriga_lib::arrayant<dtype> &irs_array,
    const double_mat &tx_pos,
    const double_mat &tx_orientation,
    const double_mat &rx_pos,
    const double_mat &rx_orientation,
    const double_mat &irs_pos,
    const double_mat &irs_orientation,
    const arma::Mat<dtype> &fbs_pos_1,
    const arma::Mat<dtype> &lbs_pos_1,
    const arma::Col<dtype> &path_gain_1,
    const arma::Col<dtype> &path_length_1,
    const arma::Mat<dtype> &polmat_1,
    const arma::Mat<dtype> &fbs_pos_2,
    const arma::Mat<dtype> &lbs_pos_2,
    const arma::Col<dtype> &path_gain_2,
    const arma::Col<dtype> &path_length_2,
    const arma::Mat<dtype> &polmat_2,
    arma::Cube<std::complex<dtype>> &coeff,
    arma::Cube<dtype> &delay,
    arma::uword i_irs = 0,
    double threshold_dB = -140.0,
    double center_freq = 0.0,
    bool use_absolute_delays = false,
    arma::Cube<dtype> *aod = nullptr,
    arma::Cube<dtype> *eod = nullptr,
    arma::Cube<dtype> *aoa = nullptr,
    arma::Cube<dtype> *eoa = nullptr,
    const quadriga_lib::arrayant<dtype> &irs_array_2 = quadriga_lib::arrayant<dtype>(),
    const std::vector<bool> &active_path = std::vector<bool>(),
    std::vector<bool> *active_path_out = nullptr,
    int use_kernel = 0);
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, valid ([arrayant](#arrayant)); `n_tx` and `n_rx` ports
- **`irs_array`** — IRS array with `n_irs` elements, valid, with port weights `[n_irs, n_codebook]` that hold the
  reflection weights; its patterns serve both segments unless `irs_array_2` is given
- **`tx_pos`**, **`rx_pos`**, **`irs_pos`** — Tx, Rx and IRS position in m, finite; `[3, 1]` or `[1, 3]`
- **`tx_orientation`**, **`rx_orientation`**, **`irs_orientation`** — Orientations, Euler angles (bank, tilt, heading)
  in rad, finite; `[3, 1]` or `[1, 3]`
- **`fbs_pos_1`**, **`lbs_pos_1`** — First- and last-bounce scatterer positions of the segment-1 paths in m;
  `[3, n_path_1]`
- **`path_gain_1`** — Path gains of segment 1, linear power, finite and >= 0; `[n_path_1]`
- **`path_length_1`** — Path lengths of segment 1 in m between the Tx and IRS phase centres, as in
  [get_channels_spherical](#get_channels_spherical); `[n_path_1]`
- **`polmat_1`** — Jones matrices of segment 1, the IRS receiving ([Glossary](#glossary), "Polarization");
  `[8, n_path_1]`
- **`fbs_pos_2`**, **`lbs_pos_2`**, **`path_gain_2`**, **`path_length_2`**, **`polmat_2`** — The same for segment 2
  from the IRS to the Rx, the IRS transmitting; `n_path_2` paths
- **`i_irs`** *(optional)* — Codebook entry, 0-based column of the IRS port weights, below `n_codebook`
- **`threshold_dB`** *(optional)* — Minimum power in dB of the strongest coefficient of a kept path pair; not used with
  `active_path`
- **`center_freq`** *(optional)* — Center frequency in Hz, finite and >= 0, or NaN; 0 or NaN: no delay phase, as in
  [get_channels_spherical](#get_channels_spherical)
- **`use_absolute_delays`** *(optional)* — Keep the delay of the direct Tx-Rx distance in all delays; `false`: delays
  relative to it (Notes)
- **`irs_array_2`** *(optional)* — Patterns of the IRS for segment 2 (asymmetric IRS), valid, `n_irs` elements; its
  port weights and element positions are not used; empty: `irs_array`
- **`active_path`** *(optional)* — Path pairs to keep, replacing `threshold_dB`; empty: `threshold_dB`;
  `[n_path_1 * n_path_2]`
- **`use_kernel`** *(optional)* — Kernel of both segments, as in [get_channels_spherical](#get_channels_spherical)

### Outputs:
- **`coeff`** — Channel coefficients; `[n_rx, n_tx, n_path_irs]` with the number of kept path pairs `n_path_irs`
- **`delay`** — Delays in s; `[n_rx, n_tx, n_path_irs]`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** *(optional)* — Azimuth and elevation of departure and arrival in rad, GCS;
  `[n_rx, n_tx, n_path_irs]`
- **`active_path_out`** *(optional)* — Kept path pairs, for `active_path` of a later call or [combine_irs_coord](#combine_irs_coord);
  `[n_path_1 * n_path_2]`

### Notes:
- **IRS port weights**: empty port weights throw here, unlike in the other functions, where they mean identity; the
  IRS elements are not combined into ports
- **Segments**: path lengths, LOS paths and the per-element geometry as in [get_channels_spherical](#get_channels_spherical); a segment
  without paths (all its path inputs empty) gives the outputs `[n_rx, n_tx, 0]`
- **Relative delays**: the delay of the direct Tx-Rx distance (not via the IRS) is subtracted; delays can be slightly
  negative when the IRS is close to the Tx-Rx line

### See also:
- [generate_irs](#generate_irs) (IRS array with a codebook)
- [get_channels_spherical](#get_channels_spherical) (the channel of each segment)
- [combine_irs_coord](#combine_irs_coord) (interaction coordinates of the kept path pairs)

---
<a id="get_channels_multifreq"></a>
## get_channels_multifreq
Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_multifreq) · [Python](quadriga_lib_api_python.md#channel.multifreq)

- As [get_channels_spherical](#get_channels_spherical), at the output frequencies `freq_new`, with multi-frequency arrays (frequency-dependent
  patterns and port weights), path gains and Jones matrices; for radio waves and, with `propagation_speed` = 343 m/s and
  scalar `polmat`, for sound
- The geometry (element-pair path lengths, angles, LOS path) is computed once; at each output frequency, the patterns
  and port weights of the arrays and `path_gain` and `polmat` are interpolated between their two neighbouring entries
- The coefficients follow the formula of [get_channels_spherical](#get_channels_spherical) with $f_c$ = `freq_new[k]` and $c$ =
  `propagation_speed`; the output has one cube per output frequency, a multi-frequency channel

### Declaration:
```cpp
void quadriga_lib::get_channels_multifreq(
    const std::vector<arrayant<dtype>> &tx_array,
    const std::vector<arrayant<dtype>> &rx_array,
    const double_mat &tx_pos,
    const double_mat &tx_orientation,
    const double_mat &rx_pos,
    const double_mat &rx_orientation,
    const arma::Mat<dtype> &fbs_pos,
    const arma::Mat<dtype> &lbs_pos,
    const arma::Mat<dtype> &path_gain,
    const arma::Col<dtype> &path_length,
    const arma::Cube<dtype> &polmat,
    const double_list &freq,
    const double_list &freq_new,
    std::vector<arma::Cube<std::complex<dtype>>> &coeff,
    std::vector<arma::Cube<dtype>> &delay,
    bool use_absolute_delays = false,
    bool add_fake_los_path = false,
    double propagation_speed = 299792458.0,
    int use_kernel = 0);
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx multi-frequency array, valid ([is_valid](#is_valid)), at least one entry, in any
  frequency order; with more than one entry, each `center_freq` > 0; `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `[3, 1]` or `[1, 3]`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; `[3, 1]` or `[1, 3]`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `[3, n_path]`
- **`path_gain`** — Path gains at the frequencies `freq`, linear power, finite and >= 0; `[n_path, n_freq]`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres, as in [get_channels_spherical](#get_channels_spherical);
  `[n_path]`
- **`polmat`** — Jones matrices at the frequencies `freq` ([Glossary](#glossary), "Polarization"):
  `[8, n_path, n_freq]`, or `[2, n_path, n_freq]` for a scalar coefficient (real and imaginary part, sound)
- **`freq`** — Sample frequencies of `path_gain` and `polmat` in Hz, > 0, in any order; `[n_freq]`, at least one
- **`freq_new`** — Output frequencies in Hz, > 0; `[n_freq_new]`, at least one
- **`use_absolute_delays`** *(optional)* — Keep the delay of the Tx-Rx distance in all delays; `false`: delays relative
  to it
- **`add_fake_los_path`** *(optional)* — Put the LOS path into an added slot 0, with zero power if there is none
- **`propagation_speed`** *(optional)* — Wave speed in m/s, > 0
- **`use_kernel`** *(optional)* — Kernel of the antenna interpolation: 0 = auto (GENERIC in this version), 1 = GENERIC,
  2 = AVX2 (single-precision arithmetic, also for `double`; throws if unavailable)

### Outputs:
- **`coeff`** — Channel coefficients; `[n_freq_new]` cubes `[n_rx, n_tx, n_out]`, `n_out = n_path`, or `n_path + 1`
  with `add_fake_los_path`
- **`delay`** — Delays in s; sizes as `coeff`

### Notes:
- **Interpolation**: `path_gain` linear; patterns, port weights and `polmat` per complex value, the amplitude linear and
  the phase along the shorter arc (linear for nearly opposite phases); constant outside the range of each grid
- **Scalar `polmat`**: only the $F_\theta$ patterns are used,
  $a_l = \sqrt{g_l} \, F_{\theta,r} \, m_l \, F_{\theta,t} \, e^{-j 2\pi f d / c}$ with the complex scalar $m_l$
- **Paths**: NLOS path length, LOS path, `add_fake_los_path` and 0 paths as in [get_channels_spherical](#get_channels_spherical)
- **Relative delays**: negative delays as in [get_channels_spherical](#get_channels_spherical), with $c$ = `propagation_speed`; for sound, this
  affects practically every array, so use absolute delays for [quantize_delays](#quantize_delays)
- **Delay phase**: the coefficients carry the phase of the absolute path length also with relative delays;
  [freq_response_mf](#freq_response_mf) with `remove_delay_phase = true` therefore needs `use_absolute_delays = true`

### See also:
- [get_channels_spherical](#get_channels_spherical) (one frequency)
- [freq_response_mf](#freq_response_mf) (frequency response of a multi-frequency channel)
- [join_arrays](#join_arrays) (multi-frequency arrays)
- [generate_speaker](#generate_speaker) (loudspeaker arrays)

---
<a id="get_channels_planar"></a>
## get_channels_planar
Calculate MIMO channel coefficients and delays for planar wave propagation

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_planar) · [Python](quadriga_lib_api_python.md#channel.planar)

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; a path is given by its
  departure and arrival angles, which all elements of an array share (planar wavefronts)
- Path $l$ of the element pair $(t, r)$ has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \quad \tau_l = d / c, \quad d = \ell_l + d_t + d_r$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  at the path angles, the path length $\ell_l$ between the phase centres (used as given), the distances $d_t$, $d_r$ of
  the elements from the wavefront planes through the phase centres (`dist` of [interpolate_pattern](#interpolate_pattern)), the center
  frequency $f_c$ and the speed of light $c$; the port weights then combine the elements into ports
- The positions enter only through the Tx-Rx distance (relative delays, LOS path)
- Vector form: the path inputs and the outputs have one entry per snapshot; the snapshots are computed in parallel

### Declarations:
```cpp
void quadriga_lib::get_channels_planar(
    const quadriga_lib::arrayant<dtype> &tx_array,
    const quadriga_lib::arrayant<dtype> &rx_array,
    const double_mat &tx_pos,
    const double_mat &tx_orientation,
    const double_mat &rx_pos,
    const double_mat &rx_orientation,
    const arma::Col<dtype> &aod,
    const arma::Col<dtype> &eod,
    const arma::Col<dtype> &aoa,
    const arma::Col<dtype> &eoa,
    const arma::Col<dtype> &path_gain,
    const arma::Col<dtype> &path_length,
    const arma::Mat<dtype> &polmat,
    arma::Cube<std::complex<dtype>> &coeff,
    arma::Cube<dtype> &delay,
    double center_freq = 0.0,
    bool use_absolute_delays = false,
    bool add_fake_los_path = false,
    arma::Col<dtype> *rx_Doppler = nullptr,
    int use_kernel = 0);

void quadriga_lib::get_channels_planar(
    const quadriga_lib::arrayant<dtype> &tx_array,
    const quadriga_lib::arrayant<dtype> &rx_array,
    const double_mat &tx_pos,
    const double_mat &tx_orientation,
    const double_mat &rx_pos,
    const double_mat &rx_orientation,
    const std::vector<arma::Col<dtype>> &aod,
    const std::vector<arma::Col<dtype>> &eod,
    const std::vector<arma::Col<dtype>> &aoa,
    const std::vector<arma::Col<dtype>> &eoa,
    const std::vector<arma::Col<dtype>> &path_gain,
    const std::vector<arma::Col<dtype>> &path_length,
    const std::vector<arma::Mat<dtype>> &polmat,
    std::vector<arma::Cube<std::complex<dtype>>> &coeff,
    std::vector<arma::Cube<dtype>> &delay,
    double center_freq = 0.0,
    bool use_absolute_delays = false,
    bool add_fake_los_path = false,
    std::vector<arma::Col<dtype>> *rx_Doppler = nullptr,
    int use_kernel = 0);
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, valid ([arrayant](#arrayant)); `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `[3, 1]` or `[1, 3]` (vector form: for all
  snapshots) or, vector form, `[3, n_snap]`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; sizes as `tx_pos`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `[n_path]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS (the direction from the Rx toward the incoming
  path); `[n_path]`
- **`path_gain`** — Path gains, linear power, finite and >= 0; `[n_path]`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres; `[n_path]`
- **`polmat`** — Jones matrices, real and imaginary parts interleaved ([Glossary](#glossary),
  "Polarization"); `[8, n_path]`
- **`center_freq`** *(optional)* — Center frequency in Hz, finite and >= 0, or NaN; 0 or NaN: no delay phase (Notes)
- **`use_absolute_delays`** *(optional)* — Keep the delay of the Tx-Rx distance in all delays; `false`: delays relative
  to it (Notes)
- **`add_fake_los_path`** *(optional)* — Put the LOS path into an added slot 0, with zero power if there is none (Notes)
- **`use_kernel`** *(optional)* — Kernel of the antenna interpolation: 0 = auto (GENERIC in this version), 1 = GENERIC,
  2 = AVX2 (single-precision arithmetic, also for `double`; throws if unavailable)

### Outputs:
- **`coeff`** — Channel coefficients; `[n_rx, n_tx, n_out]` with
  `n_out = n_path`, or `n_path + 1` with `add_fake_los_path`
- **`delay`** — Delays in s; `[n_rx, n_tx, n_out]`
- **`rx_Doppler`** *(optional)* — Doppler weight of each path for an Rx moving along its local x-axis: the cosine of the
  angle between this axis and the arrival direction; the Doppler shift at the speed $v$ is $v f_c / c$ times this
  weight, positive when the Rx moves toward the incoming path; `[n_out]`

### Notes:
- **LOS path** (only with `add_fake_los_path`): the strongest path whose `path_length` is within 0.1 mm of the Tx-Rx
  distance (`float`: about $10^{-6}$ of the distance beyond about 100 m); the angles are not checked
- **`add_fake_los_path`**: slot 0 holds the LOS path, with zero power (and `rx_Doppler` 0) if there is none; a LOS path
  among the inputs moves to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths
  keep their order
- **0 paths** (all path inputs empty): outputs `[n_rx, n_tx, 0]`, or only the zero-power LOS path with
  `add_fake_los_path`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays; element pairs can then get
  negative delays, as in [get_channels_spherical](#get_channels_spherical)
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays of a port pair are means over its element pairs, weighted by the port-weight powers
- **Vector form**: as in [get_channels_spherical](#get_channels_spherical)

### See also:
- [get_channels_spherical](#get_channels_spherical) (paths given by scatterers, spherical wavefronts)
- [get_channels_ieee_indoor](#get_channels_ieee_indoor) (IEEE indoor channels, computed with this function)
- [freq_response](#freq_response) (frequency response of the coefficients)
- [quantize_delays](#quantize_delays) (delays on a tap grid)

---
<a id="get_channels_spherical"></a>
## get_channels_spherical
Calculate MIMO channel coefficients and delays for spherical wave propagation

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_spherical) · [Python](quadriga_lib_api_python.md#channel.spherical)

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; every element sees a path
  from its own position (spherical wavefronts), so delays and phases follow the geometry of each element pair
- A path runs from the Tx over its first-bounce scatterer (FBS) and last-bounce scatterer (LBS) to the Rx; the patterns
  of both arrays are interpolated at the departure and arrival angles of each element pair ([interpolate_pattern](#interpolate_pattern))
- Path $l$ of an element pair at the distance $d$ along the path has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \qquad \tau_l = d / c$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  of the Rx and Tx element, the center frequency $f_c$ and the speed of light $c$; the port weights then combine the
  elements into ports
- Vector form: the path inputs and the outputs have one entry per snapshot; the snapshots are computed in parallel

### Declarations:
```cpp
void quadriga_lib::get_channels_spherical(
    const quadriga_lib::arrayant<dtype> &tx_array,
    const quadriga_lib::arrayant<dtype> &rx_array,
    const double_mat &tx_pos,
    const double_mat &tx_orientation,
    const double_mat &rx_pos,
    const double_mat &rx_orientation,
    const arma::Mat<dtype> &fbs_pos,
    const arma::Mat<dtype> &lbs_pos,
    const arma::Col<dtype> &path_gain,
    const arma::Col<dtype> &path_length,
    const arma::Mat<dtype> &polmat,
    arma::Cube<std::complex<dtype>> &coeff,
    arma::Cube<dtype> &delay,
    double center_freq = 0.0,
    bool use_absolute_delays = false,
    bool add_fake_los_path = false,
    arma::Cube<dtype> *aod = nullptr,
    arma::Cube<dtype> *eod = nullptr,
    arma::Cube<dtype> *aoa = nullptr,
    arma::Cube<dtype> *eoa = nullptr,
    int use_kernel = 0);

void quadriga_lib::get_channels_spherical(
    const quadriga_lib::arrayant<dtype> &tx_array,
    const quadriga_lib::arrayant<dtype> &rx_array,
    const double_mat &tx_pos,
    const double_mat &tx_orientation,
    const double_mat &rx_pos,
    const double_mat &rx_orientation,
    const std::vector<arma::Mat<dtype>> &fbs_pos,
    const std::vector<arma::Mat<dtype>> &lbs_pos,
    const std::vector<arma::Col<dtype>> &path_gain,
    const std::vector<arma::Col<dtype>> &path_length,
    const std::vector<arma::Mat<dtype>> &polmat,
    std::vector<arma::Cube<std::complex<dtype>>> &coeff,
    std::vector<arma::Cube<dtype>> &delay,
    double center_freq = 0.0,
    bool use_absolute_delays = false,
    bool add_fake_los_path = false,
    std::vector<arma::Cube<dtype>> *aod = nullptr,
    std::vector<arma::Cube<dtype>> *eod = nullptr,
    std::vector<arma::Cube<dtype>> *aoa = nullptr,
    std::vector<arma::Cube<dtype>> *eoa = nullptr,
    int use_kernel = 0);
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, valid ([arrayant](#arrayant)); `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `[3, 1]` or `[1, 3]` (vector form: for all
  snapshots) or, vector form, `[3, n_snap]`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; sizes as `tx_pos`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `[3, n_path]`
- **`path_gain`** — Path gains, linear power, finite and >= 0; `[n_path]`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres; a value below the Tx-FBS-LBS-Rx polyline
  (e.g. 0) gives the polyline length (Notes); `[n_path]`
- **`polmat`** — Jones matrices, real and imaginary parts interleaved ([Glossary](#glossary),
  "Polarization"); `[8, n_path]`
- **`center_freq`** *(optional)* — Center frequency in Hz, finite and >= 0, or NaN; 0 or NaN: no delay phase (Notes)
- **`use_absolute_delays`** *(optional)* — Keep the delay of the Tx-Rx distance in all delays; `false`: delays relative
  to it (Notes)
- **`add_fake_los_path`** *(optional)* — Put the LOS path into an added slot 0, with zero power if there is none (Notes)
- **`use_kernel`** *(optional)* — Kernel of the antenna interpolation and of the coefficient computation: 0 = auto
  (GENERIC in this version), 1 = GENERIC, 2 = AVX2 (single-precision arithmetic, also for `double`; throws if
  unavailable)

### Outputs:
- **`coeff`** — Channel coefficients; `[n_rx, n_tx, n_out]` with
  `n_out = n_path`, or `n_path + 1` with `add_fake_los_path`
- **`delay`** — Delays in s; `[n_rx, n_tx, n_out]`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** *(optional)* — Azimuth and elevation of departure and arrival in rad, GCS;
  `[n_rx, n_tx, n_out]`

### Notes:
- **NLOS path length**: the length between the phase centres is $\max(\ell, d_\mathrm{poly})$ with `path_length`
  $\ell$ and the length $d_\mathrm{poly}$ of the Tx-FBS-LBS-Rx polyline; the excess, e.g. from more than two
  interactions as in [qrt_file_read](#qrt_file_read) or [coord2path](#coord2path), is added to the FBS-LBS segment
- **LOS path**: the path whose length is closest to the Tx-Rx distance, within 0.1 mm (`float`: about $10^{-6}$ of
  the distance beyond about 100 m); its element pairs use the direct line between the elements instead of the FBS and
  LBS
- **`add_fake_los_path`**: slot 0 holds the LOS path, with zero power if there is none; a LOS path among the inputs moves
  to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths keep their order
- **0 paths** (all path inputs empty): outputs `[n_rx, n_tx, 0]`, or only the zero-power LOS path with
  `add_fake_los_path`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays. Element pairs closer to each other
  than the phase centres then get negative delays, down to about $-(D_t + D_r) / (2c)$ with the array sizes $D$;
  [quantize_delays](#quantize_delays) rejects delays at or below `-tap_spacing / 2`, so large arrays need absolute delays
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays and angles of a port pair are means over its element pairs, weighted by the
  port-weight powers (the angles via the mean direction)
- **Vector form**: `n_snap` is the length of the path inputs; entries of the output vectors that already have the output
  size are written in place. An error names the lowest failing snapshot (`Snapshot <i>: `, 0-based); invalid arrays and
  `use_kernel` throw without this prefix, also for `n_snap = 0`

### See also:
- [get_channels_planar](#get_channels_planar) (paths given by angles, planar wavefronts)
- [get_channels_multifreq](#get_channels_multifreq) (several frequencies)
- [get_channels_irs](#get_channels_irs) (paths over an IRS)
- [qrt_file_read](#qrt_file_read) (path data of many snapshots)
- [freq_response](#freq_response) (frequency response of the coefficients)
- [quantize_delays](#quantize_delays) (delays on a tap grid)

---
<a id="get_channels_tdl"></a>
## get_channels_tdl
Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_tdl) · [Python](quadriga_lib_api_python.md#channel.tdl)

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

### Declaration:
```cpp
std::vector<channel<double>> quadriga_lib::get_channels_tdl(
    const std::string &model,
    arma::uword n_tx = 1,
    arma::uword n_rx = 1,
    double center_freq = 3.5e9,
    arma::uword n_drop = 1,
    arma::sword seed = -1,
    const double_list &ds_kf = {},
    const double_list &time_grid = {},
    double max_doppler = 0.0,
    double doppler_shift = 0.0,
    const arma::cx_cube &corr = arma::cx_cube(),
    const arma::cx_mat &los_matrix = arma::cx_mat(),
    const double_list &tx_beam_deg = {},
    const double_list &rx_beam_deg = {},
    const double_list &beam_dir_deg = {},
    const double_list &window = {},
    arma::uword n_sin = 32,
    bool uplink = false,
    bool normalize = true);
```

### Inputs:
- **`model`** — `"TDL-A"` to `"TDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-TDL-A"` to `"NTN-TDL-D"` of
  TR 38.811 (C and D have a LOS path), or a fixed profile (Notes): `"TDLA30"`, `"TDLB100"`, `"TDLC300"`, `"TDLC60"`,
  `"TDLD30"`, `"TDLA10"`, `"TDLD10"` of TS 38.101-4 (TDLD30 and TDLD10 have a LOS path), `"EPA"`, `"EVA"`, `"ETU"` of
  TS 36.101, `"NTN-TDLA100"`, `"NTN-TDLC5"` of TS 38.101-5 (NTN-TDLC5 has a LOS path)
- **`n_tx`**, **`n_rx`** *(optional)* — Number of Tx (BS) and Rx (UT) ports, >= 1
- **`center_freq`** *(optional)* — Carrier frequency in Hz, > 0, only stored in the channels; the TR models are meant
  for 0.5 to 100 GHz (not checked) with a bandwidth of up to 2 GHz
- **`n_drop`** *(optional)* — Number of independent realisations, >= 1
- **`seed`** *(optional)* — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system
  random device
- **`ds_kf`** *(optional)* — `{ds, kf_dB}`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns;
  K-factor in dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default
  the model value (TDL-D 8.98, TDL-E 9.27, NTN-TDL-C 10.0, NTN-TDL-D 7.0 dB; the K-factors in the notes of the TR
  tables, e.g. 13.3 dB for TDL-D, describe the first tap only); -Inf removes the LOS path (not with `normalize` =
  false), Inf leaves only the LOS path; NaN or missing: default; not for the fixed profiles
- **`time_grid`** *(optional)* — `{T, dt}` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; omitted =
  one snapshot
- **`max_doppler`** *(optional)* — Maximum Doppler shift f_D = v f_c / c in Hz of a UT moving at v, >= 0: the fading
  paths have the classical spectrum within ±f_D, the LOS path the shift 0.7 f_D; 0 = static fading
- **`doppler_shift`** *(optional)* — Doppler shift f_s in Hz of all paths, the LOS included, e.g. of a satellite (Notes)
  or a frequency offset; a negative value lowers the frequency
- **`corr`** *(optional)* — Spatial correlation of the fading part (Notes), `[n_pair, n_pair, 1]` for all paths or
  `[n_pair, n_pair, n_path]` per path of the returned channel, `n_pair = n_rx · n_tx`, n_tx = BS ports, as `bs_ports` of
  [spatial_correlation](#spatial_correlation): R(a, b) = E[h_a · conj(h_b)] of the port pairs a = `i_rx + n_rx · i_tx` (0-based); finite,
  Hermitian and positive semidefinite, e.g. from [spatial_correlation](#spatial_correlation) or the output `corr` of [get_channels_cdl](#get_channels_cdl);
  the slice of the LOS path is not used and may be zero; omitted = independent
- **`los_matrix`** *(optional)* — LOS coefficients of the port pairs, `[n_rx, n_tx]`, finite, models with a LOS path only;
  a magnitude other than 1 changes the K-factor of that pair; omitted = all ones (rank 1)
- **`tx_beam_deg`** *(optional)* — Tx beam (spatial filter of eq. 7.7-3): full widths `{azimuth, elevation}` in
  degrees, > 0, one value for both; at least 360 and 180 degrees set no limit. Rows of the CDL model of the same
  letter whose cluster direction is outside lose their power, edges included; omitted = isotropic; TR models only
- **`rx_beam_deg`** *(optional)* — Rx beam, as `tx_beam_deg`
- **`beam_dir_deg`** *(optional)* — Beam directions `{AOD, AOA, EOD, EOA}` in degrees; per end both angles (AOD and
  EOD, AOA and EOA) or neither, only for an end with a beam; NaN or missing: the direction of the strongest row; TR
  models only
- **`window`** *(optional)* — Delay window `{start, end}` in s, 0 <= start <= end: rows with a scaled delay outside
  lose their power, both limits included; omitted = none
- **`n_sin`** *(optional)* — Number of waves per fading process, >= 1
- **`uplink`** *(optional)* — Return the uplink (Notes); all inputs, also `n_tx`, `n_rx`, `corr` and `los_matrix`, still
  describe the downlink
- **`normalize`** *(optional)* — true: the path powers sum to 1, LOS included; false: the table powers after the
  K-factor, also after the beams and the window

### Returns:
- One [channel](#channel) per realisation, `[n_drop]`, named `"TDL-A_0"`, `"TDL-A_1"`, … (`"TDLA30_0"`, … for TDLA30):
  - `coeff` per snapshot `[n_rx, n_tx, n_path]` (uplink `[n_tx, n_rx, n_path]`) and `delay` `[1, 1, n_path]`
  - `path_gain` `[n_path]`: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `[3, 1]` (zeros) and `center_freq`; no angles, polarisation or orientations

### Example:
```cpp
// TDL-B, 300 ns, 2 x 2 ports, 10 realisations, f_D = 100 Hz over 100 ms
auto chan = quadriga_lib::get_channels_tdl("TDL-B", 2, 2, 3.5e9, 10, 1, {300e-9}, {0.1, 1e-3}, 100.0);

// TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
auto c2 = quadriga_lib::get_channels_tdl("TDL-D", 1, 2, 3.5e9, 1, 1, {100e-9, 12.0}, {}, 0.0, 0.0, {},
                                         {}, {60.0, 30.0});

// TDLD30 of TS 38.101-4 with its 2 x 2 LOS matrix, f_D = 75 Hz over 100 ms
const arma::cx_mat H = {{1.0, arma::cx_double(0.0, 1.0)}, {1.0, arma::cx_double(0.0, -1.0)}};
auto c3 = quadriga_lib::get_channels_tdl("TDLD30", 2, 2, 28e9, 1, 1, {}, {0.1, 1e-3}, 75.0, 0.0, {}, H);

// NTN-TDL-A at 2 GHz: LEO satellite at 600 km seen at 50 degrees (Notes), UT at 3 km/h (f_D = 5.56 Hz)
auto c4 = quadriga_lib::get_channels_tdl("NTN-TDL-A", 1, 2, 2e9, 1, 1, {50e-9},
                                         {1e-3, 1e-5}, 5.56, 29.6e3);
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
    [get_channels_cdl](#get_channels_cdl)
  - R must be Hermitian within 1e-6 times its largest diagonal value; eigenvalues down to -1e-3 times that value,
    e.g. of the TS matrices printed with 4 digits, are set to 0
  - A complex matrix `R` `[n, n]` is passed as `arma::cx_cube(R.memptr(), n, n, 1)`
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB).
  Beams together with a `corr` from [get_channels_cdl](#get_channels_cdl) count the arrays twice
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
    merged; powers rounded to 0.1 dB), so TDLA30 has 12 taps, where `"TDL-A"` with `ds_kf` = 30 ns has 23 at other
    delays
  - TS 38.101-5 derived NTN-TDLA100 and NTN-TDLC5 from NTN-TDL-A and NTN-TDL-C in the same way (delays rounded to
    5 ns); NTN-TDLC5 corresponds to NTN-TDL-C with K = 8.07 dB (8.05 dB in TS 38.101-5), not its default 10 dB
  - The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is a LOS path and a fading path at delay 0; the
    TS give no LOS Doppler shift, so the 0.7 f_D of TR 38.901 is used
  - TS 38.101-4 and TS 38.101-5 take the LOS matrix from their static channel, in TS 38.101-4 [1 j; 1 −j] for 2 x 2
    ports (Example); for more ports, reorder the TS matrix to the port order of `corr` (polarisation fastest, see
    [spatial_correlation](#spatial_correlation))
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift)

### See also:
- [channel](#channel) (the returned objects)
- [freq_response](#freq_response) (frequency response of the channels at given subcarriers)
- [get_channels_cdl](#get_channels_cdl) (the CDL models with antenna arrays)
- [spatial_correlation](#spatial_correlation) (the correlation matrices of TS 36.101 and TS 38.101-4 for `corr`)
- [channel_reverse](#channel_reverse) (the uplink)

---
<a id="get_channels_tr38901"></a>
## get_channels_tr38901
Generate the channels of a TR 38.901 scenario in one call

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_tr38901) · [Python](quadriga_lib_api_python.md#channel.tr38901)

- Channels between the UTs of a drop and the BSs of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF), with the
  given BS and UT antenna arrays; by default one channel per UT and frequency, to its serving BS sector
- The scenario sets the BS layout and the drop of the UTs as in TR 38.901 (table in Notes); optional inputs change
  single values, the time evolution and which links are returned
- Built on the layout functions ([generate_layout](#generate_layout), [init_link_states](#init_link_states), [attach_terminals](#attach_terminals), [generate_rays](#generate_rays),
  [get_channels_from_rays](#get_channels_from_rays)); `layout_out` returns the simulated layout, to continue there

### Declaration:
```cpp
std::vector<channel<double>> quadriga_lib::get_channels_tr38901(
    const std::vector<arrayant<double>> &bs_array,
    const std::vector<arrayant<double>> &ut_array,
    const std::string &scenario,
    const double_list &center_freq = {3.5e9},
    arma::uword n_ut = 1,
    arma::sword seed = -1,
    const double_list &spacing = {},
    const double_list &grid = {},
    const double_list &area = {},
    const double_list &bs = {},
    const double_list &ut = {},
    const double_list &indoor = {},
    const double_list &time_grid = {},
    const std::string &method = "",
    const std::string &los = "auto",
    const std::string &output = "taps",
    const std::string &attach = "large_scale",
    const std::string &links = "serving",
    bool link_gain = true,
    bool uplink = false,
    bool oxygen = false,
    bool wrap = true,
    double o2i_low = NAN,
    double bandwidth = 0.0,
    arma::uword n_ray_max = 100,
    const double_mat &ut_pos = {},
    const std::vector<std::string> &config_dirs = {},
    arma::mat *gain_dB = nullptr,
    layout *layout_out = nullptr,
    arma::umat *chan_ind = nullptr);
```

### Inputs:
- **`bs_array`** — BS antenna array, valid ([arrayant](#arrayant)), or one per frequency; every sector uses it, turned to the sector
  heading; `[1 or n_freq]`
- **`ut_array`** — UT antenna array, valid, or one per frequency; `[1 or n_freq]`
- **`scenario`** — `"UMa"`, `"UMi"`, `"RMa"`, `"SMa"`, `"InH_Open"`, `"InH_Mixed"`, `"InF_SL"`, `"InF_DL"`,
  `"InF_SH"`, `"InF_DH"` or `"InF_HH"`; also with the prefix `"38.901_"`
- **`center_freq`** *(optional)* — Carrier frequencies in Hz, strictly ascending; one set of channels per frequency;
  `[n_freq]`
- **`n_ut`** *(optional)* — UTs per cell (per BS sector); 0 = only the UTs of `ut_pos`, which are then required
- **`seed`** *(optional)* — Seed of the random numbers: the same seed gives the same drop and channels; -1 = a random seed,
  which `layout_out.seed` returns

Optional changes to the scenario layout (defaults in Notes). Give only the values to change; NAN keeps a default.
[generate_layout](#generate_layout) describes all values:

- **`spacing`** *(optional)* — Inter-site distance in m, e.g. `200`; indoor: BS spacing in x and y
- **`grid`** *(optional)* — Rings of sites around the centre site, e.g. `0` = one site, `2` = 19 sites; the
  number of sectors as third value, e.g. `{0, NAN, 1}`; indoor: BSs in x and y
- **`area`** *(optional)* — Hall size in m, length, width, height (InH, InF)
- **`bs`** *(optional)* — BS height in m, e.g. `30`; then the mechanical downtilt and an offset of the sector
  headings in degrees
- **`ut`** *(optional)* — UT height and minimum distance to the BS in m, speed in m/s, e.g. `{NAN, NAN, 30 / 3.6}` =
  all UTs at 30 km/h; then the orientation (bank, tilt, heading) in degrees
- **`indoor`** *(optional)* — Share of the UTs in buildings, e.g. `0.5` (UMa, UMi, RMa, SMa); then the range of floors
  and the floor height

Simulation settings:

- **`time_grid`** *(optional)* — `{T, dt}` in s: snapshots at 0, dt, 2 dt, … up to T, while the UTs move; `dt`
  defaults to 1 ms, e.g. `0.1` = 101 snapshots over 100 ms; omitted = one snapshot (static channel)
- **`method`** *(optional)* — Channel model method, see [ssf_rays](#ssf_rays): `"38.901"`, `"38.901_MF"`, `"38.901_LB"`,
  `"38.901_MF_LB"` (large bandwidths and arrays, TR 38.901 clause 7.6.2.2) or `"quadriga"`; `""` = `"38.901"` for one
  frequency, `"38.901_MF"` for several
- **`los`** *(optional)* — `"auto"`: LOS or NLOS as drawn from the LOS probability of the scenario; `"los"` or `"nlos"`: that state for
  all links, also of the UTs in buildings and to the other sectors, so it can change the serving sector (`"InF_HH"` is
  always LOS)
- **`output`** *(optional)* — `"taps"`: the rays of a cluster combined into taps; `"rays"`: every ray as a path, with angles
  and path gains
- **`attach`** *(optional)* — How the serving sector is chosen: `"large_scale"` (coupling gain) or `"rsrp"` (Notes)
- **`links`** *(optional)* — Which links are returned: `"serving"`, the serving sector of each UT; `"site"`, all sectors of its
  serving site; `"all"`, all BS sectors, e.g. for interference studies (Returns)
- **`link_gain`** *(optional)* — false: without path loss, building loss and shadow fading, so that the power is that of the
  antennas and the small-scale fading; `gain_dB` and the serving sector still include them
- **`uplink`** *(optional)* — true: the uplink, with the UT as Tx (Notes)
- **`oxygen`** *(optional)* — true: the oxygen absorption of TR 38.901 clause 7.6.1 (52 to 68 GHz) in `gain_dB` and the serving
  sector (first frequency) and in the channels (each frequency); it is not part of the link gain, so it stays with
  `link_gain` = false
- **`wrap`** *(optional)* — false: no wrap-around (`layout_out` without wrap vectors), each link uses the real site,
  e.g. for the power along a line from one site; the random UTs are still dropped in the cells of the site cluster; no effect for
  InH and InF
- **`o2i_low`** *(optional)* — Share of buildings with the low-loss model of the building penetration loss, in [0, 1];
  NAN = the TR 38.901 value (50 % in UMa and UMi); no effect for RMa and SMa (one building model); not for InH, InF
- **`bandwidth`**, **`n_ray_max`** *(optional)* — Bandwidth in Hz and upper limit of the rays per cluster of the `_LB`
  methods only (an error otherwise), from which the number of rays follows (see [init_link_states](#init_link_states)); 0 = only the
  array size counts; wide bands need `output` = `"rays"`: a tap sums rays of different delays
- **`ut_pos`** *(optional)* — UTs at given positions in [m], in the layout coordinates (BS1 or the hall centre at the
  origin), e.g. a line of positions from a site. They come first (`UT1`, `UT2`, … in column order), followed by the
  `n_ut` random UTs per cell; with `n_ut` = 0 there are only these. A NaN z gets the usual UT height (Notes); a UT
  within 1e-4 m of a site (with `wrap`, also of a wrap image) has no link and throws; `[3, n_pos]`
- **`config_dirs`** *(optional)* — Folders with own scenario files (`.conf`), searched before the shipped ones

### Outputs:
- **`gain_dB`** *(optional)* — Coupling gain or RSRP in dB of each UT to each BS sector, e.g. for the SIR and SINR (see
  [attach_terminals](#attach_terminals)); `[n_ut_total, n_bs_node]`
- **`layout_out`** *(optional)* — The simulated layout: BS and UT positions, link states, pairing; see [layout](#layout)
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based; `[4, n_channel]`:
  - row 0: BS sector, the Tx node of `layout_out` and the column of `gain_dB`
  - row 1: UT, the Rx node of `layout_out` (`UT1` = 0) and the row of `gain_dB`
  - row 2: frequency, the entry of `center_freq`
  - row 3: link, the index into the arrays of `layout_out.links` (LOS and indoor state, conf name), shared by the
    sectors of a site; [get_link_lsp](#get_link_lsp) gives its large-scale parameters

### Returns:
- Channels as [channel](#channel) objects; what taps and rays hold: [gbsm_single_link_channel](#gbsm_single_link_channel)
  - `"serving"`: one channel per UT and frequency, all UTs at the first frequency, then at the next: `chan[i_ut + i_freq * n_ut_total]`, 0-based
  - `"site"`, `"all"`: one channel per BS sector, UT and frequency; the sectors of the first UT one after the other,
    then those of the next UT, then the next frequency; `chan_ind` names the BS sector, UT, frequency and link of
    each channel
  - UTs in order: those of `ut_pos` in column order, then the drop: the first `n_ut` were dropped in cell 0 (site BS1,
    sector 0), the next `n_ut` in cell 1, …; the serving sector is the one with the highest gain, often not the cell of
    the drop. The name says it too, e.g. `"BS5:0_UT11"` = site BS5, sector 0, UT 11
  - Coefficients and delays per snapshot `[n_ut_port, n_bs_port, n_tap]` (downlink; `uplink` swaps the first two)

### Example:
```cpp
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 4, 1, 1});
const auto ut = quadriga_lib::generate_antenna<double>("xpol");

// 19 sites, 10 UTs per cell
auto chan = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", {3.5e9}, 10, 1);

// One site, 100 ms
auto c2 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMi", 3.5e9, 10, 1, {}, 0, {}, {}, {}, {},
                                             0.1);

// 4 outdoor UTs on a line from the site at (0, 0) (input 26, ut_pos), without wrap-around (input 22)
const arma::mat P = {{50.0, 100.0, 200.0, 400.0}, {0.0, 0.0, 0.0, 0.0}, {1.5, 1.5, 1.5, 1.5}};
auto c3 = quadriga_lib::get_channels_tr38901({bs}, {ut}, "UMa", 3.5e9, 0, 1, {}, 0, {}, {}, {},
                                             {0.0}, {}, "", "auto", "taps", "large_scale", "serving",
                                             true, false, false, false, NAN, 0.0, 100, P);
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
  - they move with `time_grid` like dropped UTs; `ut` = `{NAN, NAN, 0}` keeps them still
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
- **Large-scale parameters per channel**: `get_link_lsp(*layout_out).tube(chan_ind(3, c), chan_ind(2, c))` holds the 8
  values of channel `c`; its LOS state is `layout_out->links.los[chan_ind(3, c)]` (1 = LOS; a UT in a building uses
  the `*_LOS_O2I` conf, which has no LOS ray: [get_link_lsp](#get_link_lsp) gives KF = 1e-10)
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `links` = `"all"` multiplies it by the number of BS sectors; `"site"` by the sectors per site (3)

### See also:
- [channel](#channel) (the returned objects)
- [freq_response](#freq_response) (frequency response of the channels at given subcarriers)
- [generate_layout](#generate_layout) (the scenario layouts and their inputs in full)
- [get_channels_layout](#get_channels_layout) (channels of any layout)
- [get_channels_ieee_indoor](#get_channels_ieee_indoor) (the IEEE indoor models)
- [get_channels_cdl](#get_channels_cdl) (the CDL link-level models)

---

<a id="sec-geometry-based-stochastic-model"></a>
# Geometry-based stochastic model

A **geometry-based stochastic model** (GBSM) generates channels from statistics of a type of environment, the
*scenario* (e.g. urban macro-cell with or without line of sight), instead of from the geometry of one site. The
functions of this section implement 3GPP TR 38.901 clause 7.5 steps 2 to 10 and the sub-cluster split of step 11
(LOS probability, path loss, O2I penetration loss, large-scale parameters (LSPs), clusters and rays, without antennas)
with the spatial consistency of clause 7.6.3, oxygen absorption (clause 7.6.1) and polarization power variability
(clause 7.6.16); [gbsm_single_link_channel](#gbsm_single_link_channel) computes the coefficients of step 11 with the antennas.

**Scenario parameters.** A scenario is a set of numeric keys (`scenpar`), a path-loss model with its parameters and
optional short names, read from a conf file by [conf_file_read](#conf_file_read); [Scenario conf files](formats/conf.md) describes
the format, the shipped files and the keys. The library looks for the folder of the shipped files at its path at build
time, so a library moved after the installation does not find it. The functions that read `scenpar` complete a copy with
the defaults of missing keys and validate it with [scenpar_validate](#scenpar_validate), whose messages pass through, also for keys the
function does not use.

**Workflow** for one drop of a set of links (terms: see Terms below):

1. [conf_file_read](#conf_file_read): the scenarios, one per LOS and indoor state
2. Per link, by the caller with own SOS generators ([sos_init](#sos_init), [sos_rand](#sos_rand), [sos_randn](#sos_randn)): the indoor
   state, a Uniform(0,1) value at the decorrelation distance `IO_state_lambda` of the O2I files below an indoor ratio
   of the caller's choice (e.g. TR 38.901 Table 7.2-1), and for indoor UTs [o2i_loss](#o2i_loss) (`loss_dB`, `d2d_in`); then the
   LOS state, a Uniform(0,1) value at `LOS_state_lambda` of the NLOS file below `p_los` of [los_probability](#los_probability) at
   `d2d_out = max(d2D - d2d_in, 0)`. The caller chooses the `los_probability` model and the `o2i_loss` models and
   weights (TR 38.901 Tables 7.4.2-1, 7.4.3-2). The states assign each link to a scenario and give the `o2i` flags of
   [ssf_clusters](#ssf_clusters); steps 3 to 6 run per scenario
3. Per BS site and scenario, once, with one seed for all sets: [gbsm_init](#gbsm_init) of the random sets in the table
   below, with the rotation of each set (passed on to step 4); `"lsf"` with the link positions for the bias removal
4. [gbsm_draw](#gbsm_draw) of each set at the links (the shared `"ray"` set with `center_freq`, the list later passed to
   [ssf_rays](#ssf_rays)); [path_loss](#path_loss) (`pl_dB`, `sf_sigma_dB`; column 10 of the `"lsf"` set as `rnd_he`); [lsp_generate](#lsp_generate)
   with `sf_sigma_dB` (`lsp`, `abs_toa`, `gr_eps`, `eod_offset_deg`, `lsp_mu`, `lsp_sigma` for step 5)
5. [ssf_clusters](#ssf_clusters) (`n_cluster` is the caller's choice) and [ssf_rays](#ssf_rays) (one [gbsm_rays](#gbsm_rays) object per link), called
   as in the table below
6. Per link and segment: [ssf_scatterers](#ssf_scatterers) if the mobility is `drift`; then [gbsm_single_link_channel](#gbsm_single_link_channel) with the
   link gain (see Terms) as `link_gain_dB` (TR methods: once per object, which holds one frequency; `"quadriga"`:
   once per `i_freq`), or [ssf_paths](#ssf_paths) for other channel functions and the QRT route ([qrt_paths_from_scatterers](#qrt_paths_from_scatterers),
   [qrt_file_append](#qrt_file_append))

| Method | Random sets | Calls in step 5 |
| --- | --- | --- |
| `"38.901"` | `"lsf"`; `"cluster"` -1 and one per frequency; `"ray"` one per frequency | per frequency `k`: [ssf_clusters](#ssf_clusters) and [ssf_rays](#ssf_rays) (`i_freq = 0`) with slice `k` of all per-frequency inputs (`center_freq`, `lsp`, `lsp_mu`, `lsp_sigma`, `rnd_freq`, `rnd_ray`, `eod_offset_deg`, `gr_eps`) |
| `"38.901_MF"` | as `"38.901"` | [lsp_generate](#lsp_generate) at the anchor frequency with the same `rnd` gives `lsp_anchor`; [ssf_clusters](#ssf_clusters) once; [ssf_rays](#ssf_rays) per frequency `k` with `i_freq = k` |
| `"38.901_LB"`, `"38.901_MF_LB"` | as `"38.901"` | as `"38.901"` and `"38.901_MF"`; the ray model of TR 38.901 clause 7.6.2.2 (table in [ssf_rays](#ssf_rays)), `NumSubPaths` rays per cluster |
| `"quadriga"` | `"lsf"`; `"cluster"` -1; `"ray"` -1 | [ssf_clusters](#ssf_clusters) and [ssf_rays](#ssf_rays) once for all frequencies |

For moved positions, evaluate [gbsm_draw](#gbsm_draw) (`"lsf"`), [path_loss](#path_loss), [lsp_generate](#lsp_generate) and for indoor UTs
[o2i_loss](#o2i_loss) again with the same SOS phases: they give the link gain (see Terms) and `kf_ratio` = KF(position) /
KF(drop) from slice 1 of `lsp`. Ray data can also come from path data, with [gbsm_rays_from_paths](#gbsm_rays_from_paths) (e.g. of
[qrt_file_read](#qrt_file_read)), or fill a [gbsm_rays](#gbsm_rays) object directly; continue with step 6.

**Terms.** TR 38.901 names where they exist; QuaDRiGa names are marked:

| Term | Meaning |
| --- | --- |
| scenario | type of environment with its statistics: numeric keys `scenpar`, path-loss model, short names (one conf file) |
| link | one Tx-Rx pair of a batch (column `l` of `rx_pos`) |
| drop | one realization of LSPs, clusters and rays at the link positions; the positions the ray data refer to |
| cluster | one of the N NLOS clusters of a link: delay, power, angles (TR 38.901 clause 7.5 steps 5 to 7) |
| slot | index in the [ssf_clusters](#ssf_clusters) outputs: 0 LOS, 1 GR (if enabled), then the N clusters |
| sub-cluster | one of the three parts of a split cluster (step 11, Table 7.5-5) |
| ray | one of the `NumSubPaths` rays of a cluster, or the LOS or GR ray (QuaDRiGa: sub-path) |
| path | a propagation path as `get_channels_*` and QRT take it; [ssf_paths](#ssf_paths) makes one per kept ray (QuaDRiGa also says path for a cluster) |
| tap | rays summed in one output tap: the LOS ray, the GR ray, a sub-cluster (TR methods) or a cluster (`"quadriga"`) |
| snapshot | one Tx and Rx position and orientation at which coefficients are computed (QuaDRiGa) |
| segment | the snapshots of one drop over which the ray data are kept (QuaDRiGa) |
| mobility | how the paths follow moved ends within a segment: `phase` (phase rotation per ray, delays and angles fixed) or `drift` (scatterers fixed, geometry recomputed; QuaDRiGa drifting; validity in [ssf_paths](#ssf_paths)); `auto`: `phase` for the TR methods, `drift` for `"quadriga"` |
| scatterer | first-bounce (FBS) and last-bounce (LBS) interaction point of a ray; one point for LOS (direct line) and GR (ground) (QuaDRiGa) |
| coefficient power | power of a ray without link gain and oxygen loss (`gbsm_rays.power`): the powers of TR 38.901 eq. (7.5-30) split over the rays, GR as [ssf_clusters](#ssf_clusters) sets it; for data from paths the path gain |
| path gain | linear power gain of a path incl. link gain and oxygen loss |
| link gain | `-pl_dB - loss_dB + 10·lg(SF)` in dB of a link at a position and frequency (`link_gain_dB`), with `pl_dB` of [path_loss](#path_loss), `loss_dB` of [o2i_loss](#o2i_loss) (0 outdoors) and SF the linear shadow fading, slice 2 of `lsp` |
| random set | the spatially correlated random values of one `set_type` and `set_id` (table in [gbsm_draw](#gbsm_draw)) |
| generator | one spatially correlated random field, a [sum-of-sinusoids (SOS)](#sec-sum-of-sinusoids-random-number-generator) generator; one column of a random set |
| SOS phases | the random phases of the sinusoids of the generators of a random set (`phase`); evaluated at positions, they give its random values. "Phase" alone is the phase of a coefficient or ray |
| block | the generators of one random quantity in a set |

**Codes.** Path type: 0 LOS, 1 GR, 2 NLOS. Tap index: rays with equal index form one tap; [ssf_rays](#ssf_rays) gives 3·slot +
i, with i the sub-cluster (0, 1, 2) of a split cluster and 0 otherwise: LOS 0, GR 3 if enabled, NLOS cluster `n` (from
0) 3·(1 + G + n) + i with G = 1 if GR is enabled (without GR the first cluster has 3).

**Model properties.** UTs closer than `SC_lambda` get correlated clusters and rays (TR 38.901 clause 7.6.3.1). In `"38.901"` and `"38.901_MF"`, the tap
fading of separately dropped UTs then stays correlated over metres instead of a few wavelengths
(tap-power correlation 0.5 at about 0.3·`SC_lambda`, 0.1 at 0.8·`SC_lambda`); `"quadriga"` and the `_LB` methods, whose ray delays change over
about 1.6·c·c_DS/c_ASA, avoid this from about two wavelengths on (with the preset `Exp256`, nearer UTs decorrelate
faster than a moved UT). In all methods, the cluster delays and angles of separately dropped UTs change faster than for a moved UT, so their
single-frequency channel and Doppler are wrong at small distances: for close UTs, drop once and move them with
[ssf_paths](#ssf_paths) or [gbsm_single_link_channel](#gbsm_single_link_channel). Across bands, `"quadriga"` uses one ray set, so the fading is correlated;
the TR methods draw coupling, XPR and phases per frequency
(the `_LB` methods also the ray offsets and delays), so it is independent, also with `"38.901_MF"`, which keeps
the delays and angles. The coefficients of all paths include the phase −2π·`path_length`/λ. TR 38.901 eq. (7.5-22) has
no such phase for NLOS rays, so the single-frequency channels of nearby, separately dropped UTs are less correlated than
in the TR. For metric 6 of Table 7.8-5 (TR methods), use output `"rays"` and mobility `"phase"` of
[gbsm_single_link_channel](#gbsm_single_link_channel), and multiply only the coefficients of the NLOS paths (`path_type` 2) by
exp(+j·2π·`path_length`/λ) before summing the paths. Taps have no `path_length`, and in mobility `"drift"` the factor
would also remove the Doppler shift of a moving UT. With the UT orientation of Table 7.8-2 (β = 90°, random headings),
the correlation stays low also with this factor.

**Conventions.** `N = NumClusters - 1` is the number of NLOS clusters: `NumClusters` counts the LOS slot, as in
QuaDRiGa. Positions are in m; in the batch functions one column (x, y, z) per link: `rx_pos` is `[3, n_link]` (empty: no
links), `tx_pos` is `[3, 1]` (one Tx for all links) or `[3, n_link]`; heights are the z coordinates. The one-link
functions take a position as a `[3]` vector, and [gbsm_single_link_channel](#gbsm_single_link_channel) one column per snapshot; scatterer
positions are `[3, n]`. Angles are elevations, not TR zenith angles (EOD, EOA, ESD for ZOD, ZOA, ZSD; also in the
conf-file keys): in rad in the GCS, azimuth in [-pi, pi), elevation in [-pi/2, pi/2] with +pi/2 up. Defaults follow TR
38.901 except two deliberate library choices: the SOS preset `Comb256` with bias removal ([gbsm_init](#gbsm_init),
[gbsm_draw](#gbsm_draw)) and `method = "quadriga"` of [gbsm_rays_from_paths](#gbsm_rays_from_paths); QuaDRiGa variants are options. Units: frequencies
in Hz, path loss in dB, DS in s, KF, SF and XPR as linear power ratios, spreads and `_deg` offsets in degrees.

---
<a id="gbsm_rays"></a>
## gbsm_rays
Class for the ray data of one link (geometry-based stochastic model)

Also in: [MATLAB](quadriga_lib_api_mex.md#gbsm_rays) · [Python](quadriga_lib_api_python.md#gbsm_rays)

- Antenna-free rays of one link at one drop: delays, powers, angles and polarization transfer matrices, with the
  positions the data refer to; written by [ssf_rays](#ssf_rays) and [gbsm_rays_from_paths](#gbsm_rays_from_paths), completed by
  [ssf_scatterers](#ssf_scatterers), read by [ssf_paths](#ssf_paths) and [gbsm_single_link_channel](#gbsm_single_link_channel), which call `is_valid()` first
- Plain data: the class does not normalize or reorder; later versions append attributes, so set them by name

### Attributes:
| Attribute | Type, size | Meaning | Set by |
| --- | --- | --- | --- |
| `method` | `std::string`, default `"38.901"` | `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; GR power law and default mobility | all |
| `tx_pos`, `rx_pos` | `arma::mat`, 3 elements; `[3, 1]` as written by the library | Tx and Rx position the ray data refer to in [m] | all |
| `center_freq` | `arma::vec`, `[n_freq]` | Carrier frequencies in [Hz] | all |
| `delay` | `arma::vec`, `[n_ray]` | Delays in [s] relative to the LOS delay d3D / c, d3D the Tx-Rx distance | all |
| `power` | `arma::mat`, `[n_ray, n_freq]` | Coefficient powers (linear) without link gain; data from paths: path gain | all |
| `aod`, `eod`, `aoa`, `eoa` | `arma::vec`, `[n_ray]` | Departure and arrival azimuth and elevation in [rad], GCS | all |
| `polmat` | `arma::cube`, `[8, n_ray, n_freq]` | Polarization transfer matrices incl. initial phases, rows as in [get_channels_planar](#get_channels_planar) | all |
| `path_type` | `arma::u32_vec`, `[n_ray]` | 0 = LOS, 1 = GR, 2 = NLOS | all |
| `tap` | `arma::u32_vec`, `[n_ray]` | Tap index; rays with equal index form one tap | all |
| `gr_eps` | `arma::cx_vec`, `[n_freq]` or empty | Ground permittivity, used as `conj(gr_eps)`; needed where a GR ray is recomputed | [ssf_rays](#ssf_rays), [gbsm_rays_from_paths](#gbsm_rays_from_paths) |
| `fbs_pos`, `lbs_pos` | `arma::mat`, `[3, n_ray]` or empty | First- and last-bounce scatterer positions in [m] | [ssf_scatterers](#ssf_scatterers), [gbsm_rays_from_paths](#gbsm_rays_from_paths) |
| `fallback` | `arma::u32_vec`, `[n_ray]` or empty | 1 = ray lengthened by the solver fallback | [ssf_scatterers](#ssf_scatterers) |

### Member functions:
| Member | Returns |
| --- | --- |
| `n_ray()` | Number of rays, length of `delay` |
| `n_freq()` | Number of frequencies, length of `center_freq` |
| `empty()` | `true` if `n_ray() == 0` |
| `is_valid()` | Empty string if the object is valid, else the message of the first failed check |
| `b_med(i_freq = 0)` | `arma::vec` `[2]`, Tx and Rx in [m]: lower power-weighted median of the distances Tx to FBS and Rx to LBS over the NLOS rays with power > 0 at frequency `i_freq` (0-based), fallback rays included; validity scale of the mobility `drift`; NaN without scatterers or without NLOS power |
| `b_eff(i_freq = 0)` | `arma::vec` `[2]`, Tx and Rx in [m]: `sqrt(sum P / sum(P / b²))` over the rays with power `P > 0` at frequency `i_freq`, with `b` the end-to-scatterer distance (NLOS), d3D (LOS) or the GR path length (GR); validity scale of the mobility `phase`; NaN without scatterers or power |

- `b_med` and `b_eff` throw the `is_valid()` message for an invalid object and an error for `i_freq >= n_freq()`

### Notes:
- **Scatterers**: an object has scatterers when `fbs_pos` has `n_ray` columns (an empty object counts as having
  them). [ssf_scatterers](#ssf_scatterers) overwrites given scatterers, so solve rays without scatterers in a separate object and
  concatenate the attributes
- **Rays from another source** take tap indices the object does not use; at most one LOS and one GR ray (checked by
  `is_valid()`) and one `method` for all rays
- **Extreme inputs**: extreme but finite inputs (e.g. an XPR of 1000 dB, `kf_ratio` or positions near the range of
  double) can give non-finite attributes or outputs; the consumer's `is_valid()` message then names the attribute, not
  the input

### See also:
- [ssf_rays](#ssf_rays) (ray data of a set of links)
- [gbsm_rays_from_paths](#gbsm_rays_from_paths) (ray data from path data)
- [ssf_scatterers](#ssf_scatterers) (scatterers for the mobility `drift`)
- [ssf_paths](#ssf_paths) (paths of one link at one position)
- [gbsm_single_link_channel](#gbsm_single_link_channel) (channel of the link)

---
<a id="conf_file_list"></a>
## conf_file_list
List the scenarios defined by the conf files in a set of directories

Also in: [MATLAB](quadriga_lib_api_mex.md#conf_file_list) · [Python](quadriga_lib_api_python.md#conf_file_list)

- Lists the [scenario conf files](formats/conf.md) in each directory: the regular files and symbolic links to
  regular files named `<scenario>.conf` (case-sensitive, non-empty scenario name), not recursive: the directories in
  the given order, the files of one directory in byte-wise sorted order of their names
- A file name found in an earlier directory is skipped, so a local folder can override the files of a shared one
- With `include_shipped = true` the folder of the conf files that come with the library is searched last, by the
  same rules, so a file in `dirs` overrides the shipped file of the same name. A short name of a shipped file that
  equals a file name or short name found in `dirs` is skipped (the user's entry wins; [conf_file_read](#conf_file_read) still reads
  the shipped file by that name)
- With `parse_shortnames = true` every line `ShortName = name` that is not a comment adds an entry right after its
  file, unless the name is that of its own file (as in a copy of a shipped file saved under its short name); other
  lines are not examined
- Throws `std::runtime_error` if a short name that is not skipped equals an earlier entry, if a file name equals an
  earlier short name, if a `ShortName` value is not one name, or if a listed file cannot be opened
- A directory that does not exist, is not a directory or cannot be listed is skipped; an empty string is the
  current directory. A failed call leaves the outputs untouched

### Declaration:
```cpp
std::vector<std::string> quadriga_lib::conf_file_list(
    const std::vector<std::string> &dirs,
    std::vector<std::string> *file_names = nullptr,
    std::vector<std::string> *file_dirs = nullptr,
    bool parse_shortnames = true,
    bool include_shipped = true);
```

### Inputs:
- **`dirs`** — Directories, searched in this order; can be empty
- **`parse_shortnames`** *(optional)* — `true`: read the files and add their short names; `false`: list the
  files only, which is faster
- **`include_shipped`** *(optional)* — `true`: search the folder of the shipped conf files after `dirs`;
  `false`: only `dirs`

### Outputs:
- **`file_names`** *(optional)* — File name including `.conf` for each entry; `[n_scen]`
- **`file_dirs`** *(optional)* — Directory of the file for each entry, exactly as given in `dirs`, or the absolute
  path of the shipped folder; `[n_scen]`

### Returns:
- Scenario names and short names; `[n_scen]`

### See also:
- [conf_file_read](#conf_file_read) (read one of the files)

---
<a id="conf_file_read"></a>
## conf_file_read
Read and validate a QuaDRiGa scenario configuration file

Also in: [MATLAB](quadriga_lib_api_mex.md#conf_file_read) · [Python](quadriga_lib_api_python.md#conf_file_read)

- Reads a [scenario conf file](formats/conf.md): the `n_key` numeric scenario keys, the path-loss model and its
  parameters, and the short names
- Throws `std::runtime_error` if the file cannot be opened or is a directory
- Throws `std::invalid_argument` if `fn` is a name (see Inputs) that is not a shipped scenario
- Throws `std::runtime_error` with file name and line number for a line that does not follow the
  [conf file syntax](formats/conf.md#conf-syntax), and with `validate = true` for a value that fails [scenpar_validate](#scenpar_validate)
- A failed call leaves all outputs untouched

### Declaration:
```cpp
std::unordered_map<std::string, double> quadriga_lib::conf_file_read(
    const std::string &fn,
    std::string *pl_model = nullptr,
    std::unordered_map<std::string, std::vector<double>> *plpar = nullptr,
    arma::mat *lsp_xcorr = nullptr,
    bool *lsp_xcorr_pd = nullptr,
    std::vector<std::string> *key_order = nullptr,
    std::vector<std::string> *pl_order = nullptr,
    std::vector<std::string> *short_names = nullptr,
    std::vector<std::string> *ignored_keys = nullptr,
    bool validate = true);
```

### Inputs:
- **`fn`** — Path to the conf file, or the name or short name of a shipped scenario (see [conf_file_list](#conf_file_list)) if it
  does not end in `.conf` and contains no `/` or `\`; a file without the extension is read by its path, e.g.
  `./name`. The short name of a shipped file is its file name without `3GPP_38.901_v19_` and `.conf`, e.g. `UMa_NLOS`
- **`validate`** *(optional)* — `true`: apply the value checks of [scenpar_validate](#scenpar_validate); `false`: only the line
  grammar is checked

### Outputs:
- **`pl_model`** *(optional)* — Value of `PL_model`; empty if not in the file
- **`plpar`** *(optional)* — Path-loss parameters: the `PL_` keys other than `PL_model`, without the prefix, with
  one or more values each; `n_pl` entries
- **`lsp_xcorr`** *(optional)* — LSP cross-correlation matrix, see [scenpar_validate](#scenpar_validate); `[8, 8]`
- **`lsp_xcorr_pd`** *(optional)* — `true` if `lsp_xcorr` is positive definite; `false` is no error here, but
  [lsp_generate](#lsp_generate) throws for the scenario
- **`key_order`** *(optional)* — Canonical order of the keys in `scenpar`, see [scenpar_validate](#scenpar_validate); `[n_key]`
- **`pl_order`** *(optional)* — Keys of `plpar` in the order of their first occurrence in the file; `[n_pl]`
- **`short_names`** *(optional)* — Values of all `ShortName` lines in file order; `[n_short]`
- **`ignored_keys`** *(optional)* — Unknown keys, each once, in the order of their first occurrence; `[n_ignored]`

### Returns:
- Numeric scenario parameters; `n_key` entries

### See also:
- [scenpar_validate](#scenpar_validate) (value checks and defaults)
- [conf_file_list](#conf_file_list) (find the conf files in a set of directories)
- [conf_file_write](#conf_file_write) (write a conf file)

---
<a id="conf_file_write"></a>
## conf_file_write
Write a QuaDRiGa scenario configuration file

Also in: [MATLAB](quadriga_lib_api_mex.md#conf_file_write) · [Python](quadriga_lib_api_python.md#conf_file_write)

- Writes scenario parameters, path-loss parameters and short names to a [scenario conf file](formats/conf.md), in the
  layout of the conf files of QuaDRiGa; every written file passes [conf_file_read](#conf_file_read) with `validate = true`, without
  ignored keys and with the same values bit for bit
- The header has the scenario name, `ref`, the validity range and the short names. Up to 10 sections follow, each with
  an optional line `% See: ref; ref_sec` and, for the LSPs and the path-loss model, the formulas as comments. Sections
  by index in `ref_sec`: 0 large-scale distributions, 1 large-scale decorrelation distances, 2 inter-parameter
  correlations, 3 model parameters, 4 small-scale decorrelation distance, 5 ground reflection, 6 absolute TOA, 7
  path-loss model, 8 EoD offset, 9 optional modelling components; 0 to 7 are those of QuaDRiGa, so its 8 section
  references can be passed unchanged
- Numbers are written independent of the global locale; `Inf`, `-Inf` and `-0` are kept
- `write_defaults = false`: only keys whose value differs from the default (bit for bit); a section without a
  written key is left out
- All inputs are validated before the file is opened: the checks of [scenpar_validate](#scenpar_validate); `pl_model`, the keys of
  `plpar` and the short names are names, the short names distinct; `plpar` has no key `model`, and every key has at
  least one value and no `NaN`; `pl_order` names each key of `plpar` once; `fn`, `ref` and `ref_sec` have no line
  break
- The text is written to a temporary file in the same directory, which must be writable, and renamed to `fn`: a
  failed call creates no file and leaves an existing file unchanged; an existing file keeps its permissions, a
  symbolic link `fn` is written through
- Throws `std::invalid_argument` for invalid input; `std::runtime_error` if the file cannot be written, or if `fn`
  exists and is not a regular file that can be opened for writing

### Declaration:
```cpp
void quadriga_lib::conf_file_write(
    const std::string &fn,
    const std::unordered_map<std::string, double> &scenpar,
    const std::string &pl_model = "",
    const std::unordered_map<std::string, std::vector<double>> &plpar = std::unordered_map<std::string, std::vector<double>>(),
    const std::vector<std::string> &pl_order = std::vector<std::string>(),
    const std::vector<std::string> &short_names = std::vector<std::string>(),
    const std::string &ref = "",
    const std::vector<std::string> &ref_sec = std::vector<std::string>(),
    const double_mat &valid_range = {},
    bool write_defaults = false);
```

### Inputs:
- **`fn`** — Path of the conf file to write
- **`scenpar`** — Numeric scenario parameters; any subset of the `n_key` keys; missing keys have their default
- **`pl_model`** *(optional)* — Value of `PL_model`; empty: not written
- **`plpar`** *(optional)* — Path-loss parameters; keys without the prefix `PL_`, one or more values each; `[n_pl]`
- **`pl_order`** *(optional)* — Order in which the keys of `plpar` are written; omitted: sorted by name; `[n_pl]`
- **`short_names`** *(optional)* — Values of the `ShortName` lines
- **`ref`** *(optional)* — Literature reference; written in the header and before each non-empty entry of
  `ref_sec`
- **`ref_sec`** *(optional)* — Reference per section, indexed as listed above; an empty or missing entry writes no
  reference; up to 10 entries
- **`valid_range`** *(optional)* — Validity range, written as comment; rows: frequency in GHz, distance, BS
  height, UT height in m; columns: lower and upper end, one value is written if both are equal; a row with `NaN`
  is not written; empty: no validity range; `[4, 2]`
- **`write_defaults`** *(optional)* — `true`: write all keys; `false`: write only keys that differ from their default

### See also:
- [conf_file_read](#conf_file_read) (read the file back)

---
<a id="gbsm_draw"></a>
## gbsm_draw
Spatially correlated normalized random values of one random set at a set of links

Also in: [MATLAB](quadriga_lib_api_mex.md#gbsm_draw) · [Python](quadriga_lib_api_python.md#gbsm.draw)

- Evaluates the SOS phases of [gbsm_init](#gbsm_init) at the links as [sos_val](#sos_val), with the frequencies turned by `rotation`,
  one column per generator (`n_gen` columns, set table below). The value of a link depends neither on the other
  links nor on the other columns; with `dual_mobility = false` not on `tx_pos`
- `dual_mobility = true`: Tx and Rx both move; each column is the two-device generator of [sos_val](#sos_val) with the
  decorrelation distance of the column at the Rx and that of its mirror generator at the Tx (e.g. departure and
  arrival quantities exchange). While one end stays, a column changes as in single mobility; when one end moves far,
  the link decorrelates. Swapping Tx and Rx exchanges the mirror columns; a self-mirrored column keeps its value,
  except block 14 of the shared `"ray"` set when `PerClusterAS_D` and `PerClusterAS_A` differ. Every column keeps
  its distribution
- 2D mode (`horizontal = true`, TR): the values are correlated in the x-y plane; links with equal `floor_id` share one
  field, fields of different floors are uncorrelated at equal horizontal positions (TR 38.901 Table 7.5-6 note 3):
  exactly for IDs in the same group of `n_coeff` consecutive IDs (0 to `n_coeff - 1`, ...), otherwise up to a random
  residual of standard deviation `1/sqrt(2·n_coeff)`. In dual mobility both devices of a link are on the link's floor
- 3D mode (legacy QuaDRiGa): the height separates the floors, so UTs on different floors are correlated by the ACF of
  their height difference. The per-link statistics are the same in both modes
- The values are within `4e-7 · sqrt(2·n_coeff)` of a double-precision evaluation, the self-mirrored columns in dual
  mobility within about 1.7 times that
- An empty set (`NumClusters = 1`) accepts any empty `phase`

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

### Declaration:
```cpp
arma::mat quadriga_lib::gbsm_draw(
    const std::unordered_map<std::string, double> &scenpar,
    const std::string &set_type,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::cube &phase,
    const double_mat &rotation = {},
    arma::sword set_id = -1,
    const std::string &preset = "Comb256",
    const arma::u32_vec &floor_id = arma::u32_vec(),
    const double_list &center_freq = {},
    bool dual_mobility = false,
    bool horizontal = true);
```

### Inputs:
- **`scenpar`** — Scenario parameters; decorrelation distances, `NumClusters`, `NumSubPaths`, `PerClusterDS*`,
  `PerClusterAS_A` and `PerClusterAS_D`
- **`set_type`** — Set type of [gbsm_init](#gbsm_init)
- **`tx_pos`** — Tx positions in [m]; used in dual mobility, always validated; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`; empty = no links
- **`phase`** — SOS phases from [gbsm_init](#gbsm_init), finite; `[n_coeff, n_gen, 2]`
- **`rotation`** *(optional)* — Rotation of the frequency set from [gbsm_init](#gbsm_init), orthogonal within 1e-6; omitted or
  empty = no rotation (the fixed preset); `[3, 3]`
- **`set_id`** *(optional)* — Set of [gbsm_init](#gbsm_init); ignored for `"lsf"`
- **`preset`** *(optional)* — Preset of [gbsm_init](#gbsm_init); another preset with the same `n_coeff` is not detected
- **`floor_id`** *(optional)* — Floor number of the UT per link, ground floor 0 (`n_fl - 1` for the UT heights of
  TR 38.901 Table 7.2-1, 0 for outdoor UTs); omitted = floor 0; 2D mode only; `[n_link]`
- **`center_freq`** *(optional)* — Carrier frequencies in [Hz]; required by the `"ray"` sets, whose block 14 uses the
  c_DS of frequency `set_id` (set `k`) or their mean c_DS (shared set): pass the list of the simulation (the shared set:
  the same list as to [ssf_rays](#ssf_rays)); ignored and not checked for all other sets; `[n_freq]`
- **`dual_mobility`** *(optional)* — `true`: Tx and Rx both move
- **`horizontal`** *(optional)* — `true`: 2D mode; `false`: 3D mode

### Returns:
- Random values `rnd`; `[n_link, n_gen]`

### See also:
- [gbsm_init](#gbsm_init) (the SOS phases and the rotation)
- [lsp_generate](#lsp_generate) (the large-scale parameters from the `"lsf"` set)
- [path_loss](#path_loss) (column 10 of the `"lsf"` set as `rnd_he`)
- [ssf_clusters](#ssf_clusters) (the clusters from the `"cluster"` sets)
- [ssf_rays](#ssf_rays) (the rays from the `"ray"` sets)

---
<a id="gbsm_init"></a>
## gbsm_init
SOS phases and rotation of one random set of a BS site and scenario

Also in: [MATLAB](quadriga_lib_api_mex.md#gbsm_init) · [Python](quadriga_lib_api_python.md#gbsm.init)

- Draws the SOS phases of one random set: the random phases of the sinusoids of its `n_gen`
  [sum-of-sinusoids (SOS)](#sec-sum-of-sinusoids-random-number-generator) generators (`n_gen` and the
  columns in the set table of [gbsm_draw](#gbsm_draw)), as [sos_init](#sos_init); [gbsm_draw](#gbsm_draw) evaluates them at the links. Store
  `phase` and `rotation`, or the seed, to evaluate the same fields again along tracks or on maps
- `rotation` (requested): the random rotation of the frequency set that [sos_init](#sos_init) draws for the seed of the set,
  one for all generators of the set; without it, far-apart links keep a correlation residual of rms
  `1/sqrt(2·n_coeff)` that is the same in every drop (see [sos_init](#sos_init)). Not requested: no rotation. The `"lsf"`
  bias removal uses the rotated frequencies, so pass the same `rotation` to [gbsm_draw](#gbsm_draw)
- Within one drop, the columns of a set keep a sample cross-correlation of rms about `1/sqrt(2·n_coeff)` (0.04 for 256
  sinusoids, also with `rotation`), so the inter-LSP correlations of one drop of 3000 links differ from those of the
  conf file by about 0.04 rms, single pairs by up to about 0.15; this averages out over drops
- The SOS phases and the rotation are a fixed function of `seed`, `set_type` and `set_id`, equal on all platforms
  within rounding (bias-removed `"lsf"` phases within about 2e-14 rad; they also depend on whether the rotation is
  requested); the sets are independent; each scenario of a site needs its own seed
- `"lsf"` bias removal (`remove_bias`): [sos_remove_bias](#sos_remove_bias) sets the sample mean of columns 0 to 8 over the links
  (in 2D mode all on floor 0) to 0, so these means do not vary from drop to drop; in dual mobility columns 4 (ASA)
  and 6 (ESA), the ASD and ESD fields with Tx and Rx exchanged, are not corrected
- `NumClusters = 1`: all sets but `"lsf"` are empty
- TR 38.901 clause 7.4.4 literally: preset `Exp256` without bias removal

### Declaration:
```cpp
arma::cube quadriga_lib::gbsm_init(
    const std::unordered_map<std::string, double> &scenpar,
    const std::string &set_type,
    arma::sword seed = -1,
    arma::sword set_id = -1,
    const std::string &preset = "Comb256",
    const double_mat &tx_pos = {},
    const double_mat &rx_pos = {},
    bool dual_mobility = false,
    bool remove_bias = true,
    bool horizontal = true,
    arma::mat *rotation = nullptr);
```

### Inputs:
- **`scenpar`** — Scenario parameters; the decorrelation distances, `NumClusters` and `NumSubPaths` are used
- **`set_type`** — `"lsf"`, `"cluster"` or `"ray"`
- **`seed`** *(optional)* — Seed of the site and scenario, >= -1; -1 = system random device, new SOS phases on each call
- **`set_id`** *(optional)* — `-1` = shared set, `k >= 0` = set of frequency `k`; ignored for `"lsf"`
- **`preset`** *(optional)* — Sum-of-sinusoids preset, see [sos_preset](#sos_preset); sets `n_coeff`
- **`tx_pos`**, **`rx_pos`** *(optional)* — Bias-removal positions in [m] as in [gbsm_draw](#gbsm_draw); `"lsf"` only, else throws
- **`dual_mobility`** *(optional)* — `"lsf"` with bias removal: Tx and Rx both move; as in [gbsm_draw](#gbsm_draw)
- **`remove_bias`** *(optional)* — `"lsf"` only: remove the sample mean over the positions; needs `rx_pos` with at
  least 3 columns, else no effect
- **`horizontal`** *(optional)* — `"lsf"` with bias removal: `true` 2D, `false` 3D mode; as in [gbsm_draw](#gbsm_draw)

### Output:
- **`rotation`** *(optional)* — Rotation of the frequency set; `[3, 3]`

### Returns:
- SOS phases `phase` in [rad], in [-pi, pi), row = sinusoid, column = generator; slice 0 = Rx side, slice 1 = Tx
  side; `[n_coeff, n_gen, 2]`

### See also:
- [gbsm_draw](#gbsm_draw) (evaluates the SOS phases at the links)
- [sos_init](#sos_init), [sos_val](#sos_val) (SOS phases, rotation and evaluation of one generator)
- [sos_remove_bias](#sos_remove_bias) (the bias removal)

---
<a id="gbsm_rays_from_paths"></a>
## gbsm_rays_from_paths
Ray data of one link from path data (positions, gains, lengths, polarization), e.g. read with qrt_file_read

Also in: [MATLAB](quadriga_lib_api_mex.md#gbsm_rays_from_paths) · [Python](quadriga_lib_api_python.md#gbsm.rays_from_paths)

- Fills a [gbsm_rays](#gbsm_rays) object (`fallback` cleared; members of the right size keep their memory) from path data in the
  names and order of [qrt_file_read](#qrt_file_read), read as `qrt_file_read<double>` with `normalize_polmat = true` (`uplink = true`
  gives the reverse link; `normalize_polmat = false` leaves only the free-space gain in `power`)
- `delay` = (path length - Tx-Rx distance) / c, `power` = path gain. Angles point from the Tx to the first of
  `fbs_pos`, `lbs_pos`, `rx_pos` that differs from it and from the Rx to the first of `lbs_pos`, `fbs_pos`, `tx_pos`;
  GR angles to the image of the other end (z mirrored); 0 if `tx_pos` = `rx_pos`
- QRT stores no path types or taps. Without `path_type`: LOS where FBS = LBS on the direct line (0.1 mm), else NLOS. A
  GR path needs `path_type`: for files of [qrt_paths_from_scatterers](#qrt_paths_from_scatterers) pass the `n_interact` of [qrt_file_read](#qrt_file_read)
  (interaction count = path type); for ray-traced files the user sets it (values > 2 throw)
- The GR point (`lbs_pos`) must be within 1 mm of z = 0

### Declaration:
```cpp
void quadriga_lib::gbsm_rays_from_paths(
    const double_list &center_freq,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::mat &fbs_pos,
    const arma::mat &lbs_pos,
    const arma::mat &path_gain,
    const arma::vec &path_length,
    const arma::cube &polmat,
    gbsm_rays &rays,
    const std::string &method = "quadriga",
    const arma::u32_vec &path_type = arma::u32_vec(),
    const arma::u32_vec &tap = arma::u32_vec(),
    const arma::cx_vec &gr_eps = arma::cx_vec());
```

### Inputs:
- **`center_freq`** — Frequencies in [Hz]; `[n_freq]`
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in [m]; `[3, 1]` or `[1, 3]`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in [m]; `[3, n_path]`
- **`path_gain`** — Path gains (linear); `[n_path, n_freq]`
- **`path_length`** — Path lengths in [m]; `[n_path]`
- **`polmat`** — Polarization transfer matrices; `[8, n_path, n_freq]`
- **`method`** *(optional)* — Value of `rays.method`; sets the GR power law and the default mobility
- **`path_type`** *(optional)* — Path type, 0 = LOS, 1 = GR, 2 = NLOS, at most one LOS and one GR; `[n_path]`
- **`tap`** *(optional)* — Tap index; omitted: LOS 0, GR 3, the others 6, 9, ... in path order; `[n_path]`
- **`gr_eps`** *(optional)* — Ground permittivity, used as `conj(gr_eps)`, e.g. `{{5.0, 0.3}}`; needed only where a GR
  ray is recomputed, i.e. in the mobility `drift` at moved ends; `[n_freq]`

### Output:
- **`rays`** — Ray data with `n_ray = n_path`, see [gbsm_rays](#gbsm_rays); use with `link_gain_dB = 0` and without `kf_ratio`

### See also:
- [qrt_file_read](#qrt_file_read) (source of the path data)
- [qrt_paths_from_scatterers](#qrt_paths_from_scatterers) (write the paths of [ssf_paths](#ssf_paths) to a QRT file)
- [ssf_paths](#ssf_paths) (paths at moved positions)
- [gbsm_single_link_channel](#gbsm_single_link_channel) (channel of the link)

---
<a id="gbsm_single_link_channel"></a>
## gbsm_single_link_channel
Channel coefficients of one link at one frequency over one segment

Also in: [MATLAB](quadriga_lib_api_mex.md#gbsm_single_link_channel) · [Python](quadriga_lib_api_python.md#gbsm.single_link_channel)

- Computes the MIMO coefficients of one link with its antennas over the `n_snap` snapshots of one segment at
  `rays.center_freq(i_freq)`: per snapshot, the paths of [ssf_paths](#ssf_paths) at the snapshot positions with the link
  gain and K-factor ratio of the snapshot, for the kept rays (power > 0 at `i_freq`, plus LOS and GR); then
  `ray_loss_dB` attenuates single rays without changing the kept rays, the taps or their delay weights
- `"phase"`: [get_channels_planar](#get_channels_planar) with the arrays at the positions of `rays` and the orientations of the snapshot;
  delays, path lengths and angles stay those of the ray-data positions. `"drift"`: [get_channels_spherical](#get_channels_spherical) with the
  arrays at the positions and orientations of the snapshot
- `"taps"`: the rays summed per tap index, taps in ascending index, one tap per distinct index of the kept rays (fixed
  per call); LOS and GR taps are present whenever `rays` holds them, also at zero power. The delay of a tap per
  element pair is the mean of the rays' delays weighted by `rays.power` at `i_freq` (equal weights where they sum to
  0)
- `"taps"` is exact at the phase center for `"38.901"` and `"38.901_MF"` (the rays of a tap share one delay); for
  `"quadriga"` and the `_LB` methods only
  at the carrier: a tap sums rays of different delays and is frequency-selective within the band, so use `"rays"` for
  wide bands. `"rays"`: one path per kept ray in ray order, exact at any bandwidth, the form of the QRT route; the
  path data are those of `ssf_paths` at the snapshot for these rays
- `n_snap` is the largest column count of the positions and orientations (1 if all are omitted); each has 1 or `n_snap`
  columns, `link_gain_dB` and `kf_ratio` 1 or `n_snap` entries (per snapshot at `i_freq`, while `ssf_paths` takes one
  per frequency), `ray_loss_dB` 1 or `n_snap` columns; one column or entry applies to all snapshots. A static link
  with a gain per snapshot repeats its position
- Powers are not renormalized, and `initial_position` of the result stays 0. Validity limits: see `ssf_paths`
- Throws `std::invalid_argument` for an invalid `tx_array` or `rx_array`,
  invalid `rays` (the `is_valid()` message), `"drift"` without scatterers or with a GR ray at moved ends without
  permittivity or below z = 0, and a column or entry count other than 1 or `n_snap`

### Declaration:
```cpp
channel<double> quadriga_lib::gbsm_single_link_channel(
    const arrayant<double> &tx_array,
    const arrayant<double> &rx_array,
    const gbsm_rays &rays,
    const double_list &link_gain_dB,
    const std::string &mobility = "auto",
    const std::string &output = "taps",
    arma::uword i_freq = 0,
    const double_mat &tx_pos = {},
    const double_mat &rx_pos = {},
    const double_mat &tx_orientation = {},
    const double_mat &rx_orientation = {},
    const double_list &kf_ratio = {},
    const double_mat &ray_loss_dB = {},
    bool oxygen = false,
    bool use_absolute_delays = false);
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx antenna array with `n_tx` and `n_rx` ports
- **`rays`** — Ray data of the link, see [gbsm_rays](#gbsm_rays)
- **`link_gain_dB`** — Link gain (see Terms) at `rays.center_freq(i_freq)` in [dB]; `[n_snap]` or `[1]`
- **`mobility`** *(optional)* — `"phase"`, `"drift"` or `"auto"` (see Terms)
- **`output`** *(optional)* — `"taps"` or `"rays"`
- **`i_freq`** *(optional)* — Frequency index in `rays.center_freq`, 0-based; ray data of the TR methods hold
  one frequency: 0
- **`tx_pos`**, **`rx_pos`** *(optional)* — Tx and Rx positions in [m]; omitted: the positions of `rays`;
  `[3, n_snap]`, `[3, 1]` or `[1, 3]`
- **`tx_orientation`**, **`rx_orientation`** *(optional)* — Euler angles (bank, tilt, heading) in [rad]; omitted: 0;
  `[3, n_snap]`, `[3, 1]` or `[1, 3]`
- **`kf_ratio`** *(optional)* — KF(snapshot) / KF(drop) at `i_freq`, >= 0; omitted: 1; `[n_snap]` or `[1]`
- **`ray_loss_dB`** *(optional)* — Extra loss per ray at `i_freq` in [dB], applied after the K-factor rescale, e.g. of
  [screen_loss](#screen_loss); positive values attenuate (a loss, unlike `link_gain_dB`), a negative value is a gain, Inf gives
  zero power, NaN and -Inf throw; one row per ray of `rays`, also for rays that are not kept (no effect); omitted: 0;
  `[n_ray, n_snap]` or `[n_ray, 1]`
- **`oxygen`** *(optional)* — Oxygen absorption of TR 38.901 clause 7.6.1, see `ssf_paths`
- **`use_absolute_delays`** *(optional)* — Include the LOS delay in all delays (`"phase"`: of the ray-data positions)

### Returns:
- Channel object: `center_freq` `[1]`; `tx_pos`, `rx_pos` (the snapshot positions), `tx_orientation`,
  `rx_orientation` `[3, n_snap]`; per snapshot `coeff`, `delay` `[n_rx, n_tx, n_tap]` (`"taps"`) or
  `[n_rx, n_tx, n_path]` (`"rays"`); `"rays"` also `path_gain`, `path_length`, `polmat`, `path_angles`
  and in `"drift"` `fbs_pos`, `lbs_pos`; `par_names`, `par_data` with the entries below

### Entries of `par_names` / `par_data`:

| Name | Type, size | Content |
| --- | --- | --- |
| `tap` | `arma::u32_vec`, `[n_tap]` or `[n_path]` | Tap index per output tap or per path |
| `path_type` | `arma::u32_vec`, `[n_tap]` or `[n_path]` | 0 = LOS, 1 = GR, 2 = NLOS per path; per tap the type of its rays, 2 if they differ |
| `cluster` | `arma::u32_vec`, `[n_tap]` or `[n_path]` | Cluster per tap or path: tap index / 3, the slot of [ssf_rays](#ssf_rays) (0 = LOS, 1 = GR if enabled, then the NLOS clusters) |
| `n_ray_tap` | `arma::u32_vec`, `[n_tap]` | Number of kept rays per tap; `"taps"` only |
| `fbs_pos`, `lbs_pos` | `arma::fmat`, `[3, n_kept]` | Scatterers of the kept rays at the ray-data positions; `"drift"` with `"taps"` only; float32, the precision of path data in HDF5 files |
| `gr_pos` | `arma::fmat`, `[3, n_snap]` | GR point per snapshot; `"drift"` with `"taps"` and a GR ray only |
| `link_gain_dB` | `arma::vec`, `[n_snap]` | Link gain per snapshot |
| `b_med`, `b_eff` | `arma::vec`, `[2]` | Of [gbsm_rays](#gbsm_rays) at `i_freq`, Tx and Rx; without scatterers from a solved copy (`d_min` = 2 m) |
| `limit` | `arma::vec`, `[2]` | Validity limit per end in [m] (see [ssf_paths](#ssf_paths)): `sqrt(λ·b_eff/8)` in `"phase"`, `0.2·b_med` in `"drift"`; Inf where `b_eff` or `b_med` is NaN |
| `ratio` | `arma::vec`, `[2]` | Largest distance of the end from its ray-data position over the snapshots, divided by `limit` |
| `ratio_total` | `double` | `sqrt(ratio(0)² + ratio(1)²)`; valid up to 1 |

### See also:
- [ssf_paths](#ssf_paths) (paths of one link at one position, validity limits)
- [gbsm_rays](#gbsm_rays) (input data, `b_med` and `b_eff`)
- [ssf_scatterers](#ssf_scatterers) (scatterers for `"drift"`)
- [gbsm_rays_from_paths](#gbsm_rays_from_paths) (ray data from path data)
- [channel](#channel) (the returned object)

---
<a id="los_probability"></a>
## los_probability
LOS probability of a set of links, TR 38.901 Table 7.4.2-1 and other named models

Also in: [MATLAB](quadriga_lib_api_mex.md#los_probability) · [Python](quadriga_lib_api_python.md#los_probability)

- Evaluates the probability that a link is in line-of-sight (LOS) from its 2D distance and the BS and UT heights,
  and on request the soft LOS state of TR 38.901 eq. (7.6-18); the LOS state itself (a draw against `p_los`) and
  its spatial correlation are the caller's
- `38.901_*`: TR 38.901 v19.5.0 Table 7.4.2-1 (`InH_Mixed`, `InH_Open`: mixed and open office). Where the table
  leaves cases open: all results are limited to [0, 1]; UMa uses `C' = 1` for `hUT > 23` m; InF-SH and InF-DH give 1
  for `hUT >= h_clutter` and the rule of InF-SL and InF-DL for `hBS <= hUT`; SMa gives 1 for `hBS <= hUT` and uses
  `max(h_x - hUT, 0)` in all three terms (the TR only in the residential term; equal for `hUT < 15` m)
- `38.811_*`: TR 38.811 Table 6.6.1-1 over the elevation `atan2(hBS, d2d_out)`, linearly interpolated;
  `Suburban` and `Rural` share one table
- `QuaDRiGa_Industrial`: `min(1, exp(-(d2d_out + 20)/80)·exp(min(hBS, 8)/5 - 1))`; `LOS`: 1; `NLOS`: 0
- The `LOS_state_lambda` of the InF conf files is `d_clutter/2` of the TR defaults; with another `d_clutter` pass a
  matching correlation distance

### Declaration:
```cpp
arma::vec quadriga_lib::los_probability(
    const std::string &model,
    const arma::vec &d2d_out,
    const double_list &h_bs,
    const double_list &h_ut,
    double d_clutter = NAN,
    double r_clutter = NAN,
    double h_clutter = NAN,
    const arma::vec &rnd_g = arma::vec(),
    const double_list &center_freq = {},
    arma::mat *los_soft = nullptr);
```

### Inputs:
- **`model`** — Model name: `38.901_RMa`, `38.901_UMi`, `38.901_UMa`, `38.901_InH_Mixed`, `38.901_InH_Open`,
  `38.901_InF_SL`, `38.901_InF_DL`, `38.901_InF_SH`, `38.901_InF_DH`, `38.901_InF_HH`, `38.901_SMa`,
  `38.811_DenseUrban`, `38.811_Urban`, `38.811_Suburban`, `38.811_Rural`, `QuaDRiGa_Industrial`, `LOS`, `NLOS`
- **`d2d_out`** — 2D outdoor distance in [m], finite and >= 0: `d2D - d2d_in` for O2I UTs, clamped at 0 by the
  caller; the 2D distance in indoor scenarios; `[n_link]`
- **`h_bs`** — BS height in [m], finite; `[n_link]` or `[1]` for all links
- **`h_ut`** — UT height in [m], finite; `[n_link]` or `[1]` for all links
- **`d_clutter`** *(optional)* — Clutter size in [m] of the InF and SMa models; NaN or <= 0: TR default (InF-SL and
  InF-SH 10 m, InF-DL and InF-DH 2 m, SMa 30 m); infinite values throw
- **`r_clutter`** *(optional)* — Clutter density of the InF models (default 0.2 for SL and SH, 0.6 for DL and DH),
  vegetation density of SMa (default 0; 0.1 sparse, 0.2 dense); in [0, 1); NaN = default
- **`h_clutter`** *(optional)* — Clutter height in [m] of InF-SH (default 2 m) and InF-DH (6 m), >= 0; NaN =
  default. The other models ignore the clutter arguments, which are validated for every model
- **`rnd_g`** *(optional)* — Normal(0,1) value per link, G of eq. (7.6-18); required with `los_soft`; `[n_link]`
- **`center_freq`** *(optional)* — Carrier frequencies in [Hz], finite and > 0; required with `los_soft`;
  `[n_freq]`

### Output:
- **`los_soft`** *(optional)* — Soft LOS state in [0, 1]; `> 0.5` exactly when `rnd_g > -F(p_los)` of eq. (7.6-18),
  which has the probability `p_los`; `[n_link, n_freq]`

### Returns:
- LOS probability `p_los` in [0, 1]; `[n_link]`

### See also:
- [o2i_loss](#o2i_loss) (indoor distance for `d2d_out`)
- [sos_rand](#sos_rand), [sos_randn](#sos_randn) (spatially consistent LOS-state draw and `rnd_g`)

---
<a id="lsp_generate"></a>
## lsp_generate
Large-scale parameters of a set of links from normalized random values

Also in: [MATLAB](quadriga_lib_api_mex.md#lsp_generate) · [Python](quadriga_lib_api_python.md#lsp_generate)

- Turns the random values of [gbsm_draw](#gbsm_draw) (`"lsf"`) into the large-scale parameters (LSPs) of each link and frequency
  (TR 38.901 clause 7.5 step 4): the delay spread DS (how long the echoes last), the K-factor KF (the power of the
  direct path over that of the rest), the shadow fading SF (slow power changes from obstacles), the spreads of the
  departure and arrival angles in azimuth and elevation ASD, ASA, ESD, ESA (how wide the echoes leave and arrive), and
  the cross-polarization ratio XPR (co- over cross-polarized power)
- Each LSP is log-normal: its logarithm has a mean $\mu$ and a standard deviation $\sigma$ that the scenario sets as
  functions of frequency, distance and BS height (Notes), and the value of a link is
  $$ \mathrm{DS} = 10^{\mu + \sigma x}, \qquad \mathrm{KF} = 10^{0.1 (\mu + \sigma x)} $$
  the first form also for the angular spreads, the second also for SF and XPR, with standard normal $x$ from the columns
  0 to 7 of `rnd`, correlated between the LSPs; `rnd = 0` gives the median LSPs
- On request also the absolute TOA offset, the ground permittivity and the EoD offset that [ssf_clusters](#ssf_clusters) takes
- For the links of a layout, [get_link_lsp](#get_link_lsp) returns these values as [generate_rays](#generate_rays) uses them: it calls this
  function with the random values and the SF standard deviation of each link

### Declaration:
```cpp
arma::cube quadriga_lib::lsp_generate(
    const std::unordered_map<std::string, double> &scenpar,
    const double_list &center_freq,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::mat &rnd,
    const arma::mat &sf_sigma_dB = arma::mat(),
    arma::vec *abs_toa = nullptr,
    arma::cx_mat *gr_eps = nullptr,
    arma::mat *eod_offset_deg = nullptr,
    arma::cube *lsp_mu = nullptr,
    arma::cube *lsp_sigma = nullptr,
    bool cholesky = true,
    bool clip_spreads = true);
```

### Inputs:
- **`scenpar`** — Scenario parameters; the LSP cross-correlation matrix must be positive definite
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`rnd`** — Random values from [gbsm_draw](#gbsm_draw) (`"lsf"`), finite; column 9 in [0, 1] when the ground permittivity
  is requested; column 10 is not used; `[n_link, 11]`
- **`sf_sigma_dB`** *(optional)* — SF standard deviation in [dB] (e.g. from [path_loss](#path_loss)), finite and >= 0; replaces
  the value from `scenpar`, also in `lsp_sigma`; `[n_link, n_freq]`
- **`cholesky`** *(optional)* — `true`: Cholesky root in the order of TR 38.901 clause 7.5 step 4 (SF, KF, DS, ASD,
  ASA, ESD, ESA; XPR last); `false`: symmetric square root (legacy QuaDRiGa)
- **`clip_spreads`** *(optional)* — `true`: limit ASD and ASA to 104 deg, ESD and ESA to 52 deg (TR 38.901 clause 7.5
  step 4); `lsp_mu` and `lsp_sigma` are not affected

### Outputs:
- **`abs_toa`** *(optional)* — Absolute TOA offset in [s], 0 if not active; `[n_link]`
- **`gr_eps`** *(optional)* — Complex relative permittivity of the ground, imaginary part >= 0; the complex value of
  TR 38.901 eq. (7.6-40) is `conj(gr_eps)`; `[n_link, n_freq]`
- **`eod_offset_deg`** *(optional)* — EoD offset in [deg], positive = up; `[n_link, n_freq]`
- **`lsp_mu`** *(optional)* — Mean `mu` in the log domain, slices as the LSPs: lg of [s] for DS, lg of [deg] for the
  angular spreads, [dB] for KF, SF and XPR; required by [ssf_rays](#ssf_rays); `[n_link, n_freq, 8]`
- **`lsp_sigma`** *(optional)* — Standard deviation `sigma` in the log domain of `lsp_mu`, >= 0; required by
  [ssf_rays](#ssf_rays); `[n_link, n_freq, 8]`

### Returns:
- Large-scale parameters (LSPs) of each link and frequency, `[n_link, n_freq, 8]`, with the slices:
  - 0: delay spread DS in [s]
  - 1: K-factor KF, linear power ratio
  - 2: shadow fading SF, linear power ratio
  - 3: azimuth spread of departure ASD in [deg]
  - 4: azimuth spread of arrival ASA in [deg]
  - 5: elevation spread of departure ESD in [deg]
  - 6: elevation spread of arrival ESA in [deg]
  - 7: cross-polarization ratio XPR, linear power ratio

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
- [gbsm_draw](#gbsm_draw) (the random values `rnd`)
- [path_loss](#path_loss) (the SF standard deviation `sf_sigma_dB`)
- [ssf_clusters](#ssf_clusters) (the clusters from the LSPs)
- [ssf_rays](#ssf_rays) (takes `lsp`, `lsp_mu` and `lsp_sigma`)
- [get_link_lsp](#get_link_lsp) (the LSPs of the links of a layout)

---
<a id="o2i_loss"></a>
## o2i_loss
O2I building or car penetration loss of a set of UTs, TR 38.901 clause 7.4.3

Also in: [MATLAB](quadriga_lib_api_mex.md#o2i_loss) · [Python](quadriga_lib_api_python.md#o2i_loss)

- Draws for each UT one of the given penetration-loss models and evaluates its loss at each carrier frequency; the
  caller adds `loss_dB` to the path loss of the UT
- Models of TR 38.901 v19.5.0: `low`, `high`, `low_A` (Table 7.4.3-2 with the materials of Table 7.4.3-1),
  `legacy_6GHz` (Table 7.4.3-3, single-frequency UMa and UMi below 6 GHz), `car` and `car_metal` (clause 7.4.3.2,
  metallized windows)
- Model of UT `u`: the smallest `j` with `rnd(u, 0) < w_0 + ... + w_j`, else the last model with a weight > 0; a model
  with weight 0 is never chosen
- Indoor distance: the minimum of columns 1 and 2 of `rnd` times `d2d_in_max` (`low`, `high`, `low_A`, clause
  7.4.3.1), column 1 times `d2d_in_max` (`legacy_6GHz`), 0 for the car models
- Draw `rnd` with [sos_rand](#sos_rand) and [sos_randn](#sos_randn) at the correlation distances of TR 38.901 clause 7.6.3.3: 50 m
  for column 0, 25 m for columns 1 and 2, 10 m for column 3
- TR applicability (Table 7.4.3-2): RMa `low` only, InF `high` only, UMa and UMi `low` and `high`, SMa `low`,
  `high` and `low_A`. SMa has 90 % residential and 10 % commercial buildings (Table 7.2-5) with different maximum
  indoor distances: call `o2i_loss` once per building type

### Declaration:
```cpp
arma::mat quadriga_lib::o2i_loss(
    const double_list &center_freq,
    const arma::mat &rnd,
    const std::vector<std::string> &models,
    const double_list &weights,
    double d2d_in_max = 25.0,
    arma::vec *d2d_in = nullptr,
    arma::uvec *model_ind = nullptr);
```

### Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`rnd`** — Random values per UT: columns 0 to 2 Uniform in [0, 1] (model choice, two indoor distances), column
  3 Normal(0,1), finite (deviation `sigma_P`, car loss); `[n_ut, 4]`, `n_ut = 0` allowed
- **`models`** — Models to mix, names as listed above; `[n_model]`
- **`weights`** — Probability of each model, finite and >= 0, sum 1 within 1e-6; `[n_model]`
- **`d2d_in_max`** *(optional)* — Maximum indoor 2D distance in [m], finite and >= 0 (key `O2I_d2D_in_max`; TR: 25 m
  for UMa, UMi and SMa commercial buildings, 10 m for RMa and SMa residential buildings)

### Outputs:
- **`d2d_in`** *(optional)* — Indoor 2D distance in [m], 0 for the car models; `[n_ut]`
- **`model_ind`** *(optional)* — Chosen model per UT, 0-based index into `models`; `[n_ut]`

### Returns:
- Penetration loss `loss_dB` in [dB]; `[n_ut, n_freq]`

### See also:
- [los_probability](#los_probability) (uses the outdoor distance `d2D - d2d_in`)
- [path_loss](#path_loss) (basic path loss, legacy outdoor distance from `d2d_in`)

---
<a id="path_loss"></a>
## path_loss
Path loss and shadow-fading standard deviation of a set of links

Also in: [MATLAB](quadriga_lib_api_mex.md#path_loss) · [Python](quadriga_lib_api_python.md#path_loss)

- Evaluates the [path-loss model](formats/conf.md#conf-path-loss) of a conf file for every link and carrier frequency. The
  O2I penetration loss is not included (see [o2i_loss](#o2i_loss)). The models are evaluated as written for any positive
  frequency, also outside their validity range
- Where the model gives no SF std (an `SF` or `sig` key not set, or a model without one): the SF std of
  [lsp_generate](#lsp_generate) at the geometric distance, so that passing `sf_sigma_dB` to [lsp_generate](#lsp_generate) is neutral
- `rnd_he` gives the random environment height of a model with `hE_rand != 0`, which makes it spatially consistent at
  the decorrelation distance `SF_lambda` (the TR draws it independently per link). Along a track the loss beyond the
  breakpoint steps where hE changes; evaluate `rnd_he` once per track segment to avoid this
- Distances: the geometric distances of TR 38.901 eq. (7.4-1). With `d2d_in` (legacy QuaDRiGa), links with
  `d2d_in > 0` use the outdoor part of the distances instead, at least 10 m
- A required key that is missing throws, naming `A1` for "A1 or A" and `E1` for "E1 or E"; every key that the model
  reads must have one finite value; the breakpoint factors `E`, `E1`, `E2` and `G2n` must be > 0

### Declaration:
```cpp
arma::mat quadriga_lib::path_loss(
    const std::string &pl_model,
    const std::unordered_map<std::string, std::vector<double>> &plpar,
    const std::unordered_map<std::string, double> &scenpar,
    const double_list &center_freq,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    arma::mat *sf_sigma_dB = nullptr,
    const arma::vec &d2d_in = arma::vec(),
    const arma::vec &rnd_he = arma::vec());
```

### Inputs:
- **`pl_model`** — Path-loss model, value of `PL_model` from [conf_file_read](#conf_file_read); empty = zero loss
- **`plpar`** — Path-loss parameters, keys without "PL_", from [conf_file_read](#conf_file_read); keys not read are ignored
- **`scenpar`** — Scenario parameters; the SF std terms and `LSP_fc_min` are used
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`d2d_in`** *(optional)* — Indoor 2D distance in [m] of the UT of each link (e.g. from [o2i_loss](#o2i_loss)), finite
  and >= 0; given = legacy outdoor distance; 0 = outdoor link; `[n_link]`
- **`rnd_he`** *(optional)* — Uniform(0,1) value per link for the random environment height, column 10 of
  [gbsm_draw](#gbsm_draw) (`"lsf"`); empty = fixed `hE`; `[n_link]`

### Output:
- **`sf_sigma_dB`** *(optional)* — Shadow-fading standard deviation in [dB]; `[n_link, n_freq]`

### Returns:
- Path loss `pl_dB` in [dB]; `[n_link, n_freq]`

### Example:
```cpp
// Path loss of the UMa NLOS scenario at 3.5 GHz for a UT 200 m from the BS
std::string pl_model;
std::unordered_map<std::string, std::vector<double>> plpar;
const auto scenpar = quadriga_lib::conf_file_read("UMa_NLOS", &pl_model, &plpar);
const arma::vec tx_pos = {0.0, 0.0, 25.0}, rx_pos = {200.0, 0.0, 1.5};
const arma::mat pl_dB = quadriga_lib::path_loss(pl_model, plpar, scenpar, {3.5e9}, tx_pos, rx_pos);
```

### See also:
- [lsp_generate](#lsp_generate) (takes `sf_sigma_dB`)
- [o2i_loss](#o2i_loss) (penetration loss and indoor distance)

---
<a id="scenpar_validate"></a>
## scenpar_validate
Validate scenario parameters and complete them with default values

Also in: [MATLAB](quadriga_lib_api_mex.md#scenpar_validate) · [Python](quadriga_lib_api_python.md#scenpar_validate)

- Checks scenario parameters, e.g. ones built in code, and adds every missing key with its default value, so that
  `scenpar` has all `n_key = 171` [scenario keys](formats/conf.md#conf-keys) on return. An empty `scenpar` gives the
  complete default set
- A name that is not one of the keys is an error, also with `validate = false`
- Value checks with `validate = true`; `NaN` is an error for every key:
  - Integer from 1 to 1000: `NumClusters`, `NumSubPaths`
  - Finite and > 0: `r_DS`
  - Finite and >= 0: the 8 decorrelation distances (`DS_lambda` ... `XPR_lambda`), `SC_lambda`,
    `absTOA_lambda`, `PerClusterDS`, `PerClusterDS_min`, `PerClusterAS_D`, `PerClusterAS_A`, `PerClusterES_D`,
    `PerClusterES_A`, `LNS_ksi`, `LOS_scatter_radius`, `GR_enabled`, `LSP_fc_min`, `EoD_offset_b`,
    `EoD_offset_hcl`, `PerClusterDS_fc_min`, `PerClusterES_D_scale`, `absTOA_Lmax`, `NF_alpha`, `NF_beta`,
    `SNS_sigma`, `SNS_A`, `SNS_B`, `SNS_R`, `SNS_delta_var`, `PolVar_sigma`, `LOS_state_lambda`,
    `IO_state_lambda`, `O2I_d2D_in_max`, `DS_VS`, `DS_VS_a`, `DS_VS_b`
  - Integer from 0 to 1000: `NumClusters_min`, `NF_k1`
  - In the range from 0 to 1: `SNS_mu`
  - In the range from -1 to 1: the 28 correlations (`asD_ds` to `xpr_esa`)
  - All other keys accept any value including `Inf` and `-Inf`
  - `NumClusters_min` must not exceed `NumClusters`
  - `NF_alpha` and `NF_beta` must be both 0 or both > 0
  - `DS_VS_a` and `DS_VS_b` must not both be 0 if `DS_VS` is > 0
- Throws `std::invalid_argument`; a failed call leaves `scenpar` and the outputs untouched

### Declaration:
```cpp
bool quadriga_lib::scenpar_validate(
    std::unordered_map<std::string, double> &scenpar,
    arma::mat *lsp_xcorr = nullptr,
    std::vector<std::string> *key_order = nullptr,
    bool validate = true);
```

### Inputs:
- **`scenpar`** — Numeric scenario parameters; updated in-place: given values are kept, missing keys are
  added with their default; `n_key` entries on return
- **`validate`** *(optional)* — `false`: only complete with defaults, no value checks (`NaN` is accepted)

### Outputs:
- **`lsp_xcorr`** *(optional)* — LSP cross-correlation matrix from the 28 correlation keys, symmetric with unit
  diagonal; order of rows and columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `[8, 8]`
- **`key_order`** *(optional)* — Canonical order of the keys in `scenpar`: the QuaDRiGa order, then the 33 new
  keys; `[n_key]`

### Returns:
- `true` if `lsp_xcorr` is positive definite (all pivots of its Cholesky factorization > 0); `false` also if it
  contains `NaN`; `false` is no error here, but [lsp_generate](#lsp_generate) throws for such parameters

### See also:
- [conf_file_read](#conf_file_read) (read the parameters from a conf file)
- [conf_file_write](#conf_file_write) (applies the same checks before writing)

---
<a id="screen_loss"></a>
## screen_loss
Loss of rays by rectangular screens near the receiver (TR 38.901 clause 7.6.4.2, blockage model B)

Also in: [MATLAB](quadriga_lib_api_mex.md#screen_loss) · [Python](quadriga_lib_api_python.md#screen_loss)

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
- Use with [gbsm_single_link_channel](#gbsm_single_link_channel): per snapshot, `center_freq` = `rays.center_freq(i_freq)`, the snapshot
  positions as `tx_pos`, `rx_pos`, and as angles `rays.aoa`, `rays.eoa` (`"phase"`) or the angles of [ssf_paths](#ssf_paths) at
  the snapshot (`"drift"`; its rows are the kept rays, placed with `ray_ind`); `lbs_pos` from `rays.lbs_pos` after
  [ssf_scatterers](#ssf_scatterers) or from `ssf_paths` (`"drift"` only; empty: plane wave), in the order of the angles; the column
  is one snapshot of `ray_loss_dB`. Screens near the transmitter: exchange the ends (departure angles, positions,
  `fbs_pos` for `lbs_pos`)
- Throws `std::invalid_argument` for invalid input

### Declaration:
```cpp
arma::mat quadriga_lib::screen_loss(
    const double_list &center_freq,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::vec &aoa,
    const arma::vec &eoa,
    const double_mat &screen_pos,
    const double_mat &screen_size,
    const arma::u32_vec &path_type = {},
    const arma::mat &lbs_pos = {});
```

### Inputs:
- **`center_freq`** — Carrier frequencies in [Hz], finite and > 0; `[n_freq]`
- **`tx_pos`** — Tx position in [m], used by LOS rays; `[3, 1]` or `[1, 3]`
- **`rx_pos`** — Rx position in [m]; `[3, 1]` or `[1, 3]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in [rad], GCS; `[n_ray]`
- **`screen_pos`** — Screen centres in [m]; `[3, n_screen]`, `n_screen = 0` allowed; one screen also `[1, 3]`
- **`screen_size`** — Width and height of each screen in [m], finite and > 0; `[2, n_screen]`; one screen also `[1, 2]`
- **`path_type`** *(optional)* — Path type, 0 = LOS, 1 = GR, 2 = NLOS; omitted: all NLOS; `[n_ray]`
- **`lbs_pos`** *(optional)* — Last-bounce scatterer positions in [m], one column per ray as the path data of
  [ssf_paths](#ssf_paths) and [channel](#channel); columns of LOS rays are not used; omitted: the plane-wave form of the TR;
  `[3, n_ray]`

### Returns:
- Loss `loss_dB` in [dB], >= 0; `[n_ray, n_freq]`

### See also:
- [gbsm_single_link_channel](#gbsm_single_link_channel) (applies the loss per ray and snapshot)
- [ssf_paths](#ssf_paths) (arrival angles at moved positions)

---
<a id="ssf_clusters"></a>
## ssf_clusters
Cluster delays, powers and angles of a set of links (TR 38.901 clause 7.5 steps 5 to 7)

Also in: [MATLAB](quadriga_lib_api_mex.md#ssf_clusters) · [Python](quadriga_lib_api_python.md#ssf_clusters)

- Turns the LSPs of [lsp_generate](#lsp_generate) and the cluster random values of [gbsm_draw](#gbsm_draw) into the clusters of each link,
  by one of three methods:
  - `"38.901"` (default): TR 38.901 clause 7.5 steps 5 to 7 at one frequency, for drop-based calibration. Clusters
    25 dB below the strongest get power 0 (no renormalization); the K-factor in the scaling factors is limited
    to >= -5 dB. Under spatial consistency (clause 7.6.3.1) evaluate the blocks 1 to 8 of `rnd` at the drop or segment
    start and keep them along the track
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
  column `n` of each block of `rnd` (no sorting). Clusters `n >= n_cluster(l)` (TR clause 7.6.15) get delay 0, power
  0 and the LOS angles. Identify the LOS path by its slot: NLOS clusters of the TR methods can have delay 0
- A scenario is LOS if `KF_mu > -30` dB. In an NLOS scenario the LOS and ground-reflection powers are 0 whatever
  `lsp` holds (`NumClusters > 1`); legacy QuaDRiGa "NLOS" files with `KF_mu > -30` run as LOS
- Delays in [s] relative to the LOS delay `d3D/c`; slot 0 holds the geometric LOS direction. Powers are the
  coefficient powers of TR eq. (7.5-30), LOS `K/(K+1)`, NLOS clusters `P_n/(K+1)`, without path loss and shadow fading
- Absolute TOA (TR clause 7.6.9), NLOS scenarios only: `"38.901"`, `"38.901_MF"` add `abs_toa(l)` to the NLOS
  delays; `"quadriga"` places the first NLOS cluster at `abs_toa(l)` (where `absTOA_mu <= -30`: only where
  `abs_toa(l) > 0`)
- Ground reflection (TR clause 7.6.8) on the plane z = 0: slot power `K/(K+1)·(d3D/d_GR)²·R²` (TR methods, on top of
  the other slots) or `K/(K+1)·R²` (`"quadriga"`), with `R²` the mean of `abs(R_par)²` and `abs(R_perp)²` of TR
  eqs. (7.6-38), (7.6-39); the coefficient is `sqrt(power)·diag(R_par, -R_perp)/R`, without polarization
  `sqrt(power)·exp(j·arg(R_par))`
- `NumClusters = 1`: the LOS path only, power 1 in all scenarios, plus the ground reflection if enabled; `rnd` must
  be empty, `rnd_freq` and `lsp_anchor` are not used
- `scenpar`, `lsp`, `rnd` and `rnd_freq` must come from the same scenario; only their sizes are checked

### Declaration:
```cpp
void quadriga_lib::ssf_clusters(
    const std::unordered_map<std::string, double> &scenpar,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::cube &lsp,
    const arma::mat &rnd,
    arma::cube &delay,
    arma::cube &power,
    arma::cube &aod,
    arma::cube &eod,
    arma::cube &aoa,
    arma::cube &eoa,
    const std::string &method = "38.901",
    const arma::cube &rnd_freq = arma::cube(),
    const arma::cube &lsp_anchor = arma::cube(),
    const arma::mat &eod_offset_deg = arma::mat(),
    const arma::vec &abs_toa = arma::vec(),
    const arma::cx_mat &gr_eps = arma::cx_mat(),
    const std::vector<bool> &o2i = std::vector<bool>(),
    const arma::u32_vec &n_cluster = arma::u32_vec(),
    arma::u32_vec *n_active = nullptr);
```

### Inputs:
- **`scenpar`** — Scenario parameters; used: `NumClusters`, `NumClusters_min`, `KF_mu`, `absTOA_mu`, `r_DS`,
  `LNS_ksi`, `GR_enabled`
- **`tx_pos`** — Tx positions in [m]; z >= 0 with ground reflection; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; z >= 0 with ground reflection; `[3, n_link]`
- **`lsp`** — LSPs from [lsp_generate](#lsp_generate), slices and units as there; DS, ASD, ASA, ESD, ESA (slices 0, 3 to 6) > 0,
  KF (slice 1) >= 0; `"38.901"`: one frequency, call once per frequency; `[n_link, n_freq, 8]`
- **`rnd`** — Shared cluster set of [gbsm_draw](#gbsm_draw) (`"cluster"`, `set_id = -1`), columns 0 to N-1 in [0, 1];
  `[n_link, 9·N]`
- **`method`** *(optional)* — `"38.901"` (default), `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` (clusters as `"38.901"`, `"38.901_MF"`) or
  `"quadriga"`
- **`rnd_freq`** *(optional)* — Per-frequency cluster sets of [gbsm_draw](#gbsm_draw), slice `k` from `set_id = k`
  (`"38.901"`: one slice, the set of the frequency in `lsp`); required by the TR methods; `[n_link, N, n_freq]`
- **`lsp_anchor`** *(optional)* — LSPs at the anchor frequency (e.g. 2 GHz) from [lsp_generate](#lsp_generate); required by
  `"38.901_MF"`; `[n_link, 1, 8]`
- **`eod_offset_deg`** *(optional)* — EoD offset in [deg] from [lsp_generate](#lsp_generate); used by `"38.901"` and
  `"quadriga"` in NLOS scenarios; omitted = 0; `[n_link, n_freq]`
- **`abs_toa`** *(optional)* — Absolute TOA offset in [s] from [lsp_generate](#lsp_generate), >= 0; required by `"quadriga"` in
  NLOS scenarios with `absTOA_mu > -30`; omitted = no offset; `[n_link]`
- **`gr_eps`** *(optional)* — Ground permittivity from [lsp_generate](#lsp_generate), used as `conj(gr_eps)`, real part >= 1,
  imaginary part >= 0; required if `GR_enabled > 0`; `[n_link, n_freq]`
- **`o2i`** *(optional)* — O2I flag per link (mean arrival elevation 0); used by `"38.901"` in NLOS scenarios; omitted =
  none; `[n_link]`
- **`n_cluster`** *(optional)* — Active NLOS clusters per link in `[min(max(1, NumClusters_min - 1), N), N]`;
  omitted = N; `[n_link]`

### Outputs:
- **`delay`** — Delays in [s]; `[n_link, n_slot, n_freq]` for `"38.901_MF"`, else `[n_link, n_slot, 1]`
- **`power`** — Coefficient powers (linear); `[n_link, n_slot, n_freq]`
- **`aod`**, **`aoa`** — Azimuth of departure and arrival in [rad], in [-pi, pi); sizes as `delay`
- **`eod`**, **`eoa`** — Elevation of departure and arrival in [rad], in [-pi/2, pi/2]; sizes as `delay`
- **`n_active`** *(optional)* — Number of NLOS clusters with power > 0; `[n_link]`

### See also:
- [gbsm_draw](#gbsm_draw) (the random values `rnd` and `rnd_freq`)
- [lsp_generate](#lsp_generate) (the LSPs, EoD offset, absolute TOA and ground permittivity)
- [ssf_rays](#ssf_rays) (the rays of the clusters)
- [calc_delay_spread](#calc_delay_spread), [calc_angular_spread](#calc_angular_spread) (spreads of the output)

---
<a id="ssf_paths"></a>
## ssf_paths
Antenna-free paths of one link at one position

Also in: [MATLAB](quadriga_lib_api_mex.md#ssf_paths) · [Python](quadriga_lib_api_python.md#ssf_paths)

- Computes the antenna-free paths (gains, lengths, polarization matrices, optionally angles and scatterers) of the
  kept rays of `rays` at new Tx and Rx positions (default: the ray-data positions). Kept are LOS and GR rays always
  (also at zero power) and NLOS rays with power > 0 at some frequency; paths in ray order, `ray_ind` maps them to
  the rays (e.g. `rays.tap(ray_ind)`)
- `"phase"`: use the outputs with [get_channels_planar](#get_channels_planar) and the arrays at the positions of `rays`; the displacement
  phase of TR 38.901 eq. (7.5-22) is in `polmat`. With the arrays at the new positions the LOS path is no longer
  identified and the displacement phase counts twice, without an error
- `"drift"`: use the outputs at the new positions with [get_channels_spherical](#get_channels_spherical) or [get_channels_multifreq](#get_channels_multifreq), or
  pass them to [qrt_paths_from_scatterers](#qrt_paths_from_scatterers); needs the scatterers of [ssf_scatterers](#ssf_scatterers)

| Quantity | `"phase"` | `"drift"` |
| --- | --- | --- |
| Path length | Tx-Rx distance of `rays` + c·delay | Polyline Tx, FBS, LBS, Rx; LOS direct line; GR via the specular point |
| Angles | Ray data | Geometry: towards FBS and LBS, LOS direct line, GR towards the image points |
| `polmat` | Ray `polmat` times the displacement phase | Ray `polmat`; GR recomputed when an end moved |
| `fbs_pos`, `lbs_pos` | `[3, 0]` | Scatterers of the rays; LOS midpoint of the direct line; GR specular point |

- `"drift"` with an end moved (any coordinate differs from `rays`): GR power by the power law of `rays.method`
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
- Validity per moving end, with `b_eff` and `b_med` of [gbsm_rays](#gbsm_rays): `"phase"` up to about `sqrt(λ · b_eff / 8)`,
  typically 0.1 to 1 m at the carrier, about 0.15 to 0.35 m at the edges of a 400 MHz band; `"drift"` up to about
  `0.2 · b_med`, typically 1.5 to 12 m, new segment from `0.5 · b_med`; in `"drift"` each path length changes by at most
  the displacement. [gbsm_single_link_channel](#gbsm_single_link_channel) reports the displacement relative to the limit
- Throws `std::invalid_argument` for invalid input; in `"drift"` also without scatterers, and for a GR ray at moved
  ends without permittivity in `rays` or with an end below z = 0

### Declaration:
```cpp
void quadriga_lib::ssf_paths(
    const gbsm_rays &rays,
    const double_list &link_gain_dB,
    arma::mat &path_gain,
    arma::vec &path_length,
    arma::cube &polmat,
    const std::string &mobility = "auto",
    const double_mat &tx_pos = {},
    const double_mat &rx_pos = {},
    const double_list &kf_ratio = {},
    arma::vec *aod = nullptr,
    arma::vec *eod = nullptr,
    arma::vec *aoa = nullptr,
    arma::vec *eoa = nullptr,
    arma::mat *fbs_pos = nullptr,
    arma::mat *lbs_pos = nullptr,
    arma::u32_vec *path_type = nullptr,
    arma::uvec *ray_ind = nullptr,
    bool oxygen = false);
```

### Inputs:
- **`rays`** — Ray data of the link
- **`link_gain_dB`** — Link gain (see Terms) at the position in [dB], per frequency; 0 for data from paths; `[n_freq]`
- **`mobility`** *(optional)* — `"phase"`, `"drift"` or `"auto"` (see Terms)
- **`tx_pos`**, **`rx_pos`** *(optional)* — Tx and Rx position in [m]; omitted: the positions of `rays`; `[3, 1]` or `[1, 3]`
- **`kf_ratio`** *(optional)* — KF(position) / KF(drop), >= 0, per frequency; omitted: 1; `[n_freq]`
- **`oxygen`** *(optional)* — Oxygen absorption of TR 38.901 clause 7.6.1

### Outputs:
- **`path_gain`** — Path gains (linear); `[n_path, n_freq]`
- **`path_length`** — Path lengths in [m]; `[n_path]`
- **`polmat`** — Polarization transfer matrices, rows as in [get_channels_planar](#get_channels_planar); `[8, n_path, n_freq]`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** *(optional)* — Departure and arrival angles in [rad], GCS; `[n_path]`
- **`fbs_pos`**, **`lbs_pos`** *(optional)* — Scatterer positions in [m]; `[3, n_path]`, `[3, 0]` in `"phase"`
- **`path_type`** *(optional)* — Path type, 0 = LOS, 1 = GR, 2 = NLOS; `[n_path]`
- **`ray_ind`** *(optional)* — Index of the ray in `rays`, 0-based; `[n_path]`

### See also:
- [gbsm_rays](#gbsm_rays) (input data, validity scales `b_eff` and `b_med`)
- [gbsm_single_link_channel](#gbsm_single_link_channel) (channel coefficients of one link over a segment)
- [gbsm_rays_from_paths](#gbsm_rays_from_paths) (ray data from path data, e.g. of a QRT file)
- [ssf_scatterers](#ssf_scatterers) (scatterers for `"drift"`)

---
<a id="ssf_rays"></a>
## ssf_rays
Ray parameters of a set of links at the drop (TR 38.901 clause 7.5 steps 7 to 10, clauses 7.6.2.2 and 7.6.16)

Also in: [MATLAB](quadriga_lib_api_mex.md#ssf_rays) · [Python](quadriga_lib_api_python.md#ssf_rays)

- Splits the clusters of [ssf_clusters](#ssf_clusters) into rays and writes one [gbsm_rays](#gbsm_rays) object per link: delays, coefficient
  powers, angles, polarization transfer matrices with initial phases, path types and tap indices; `fbs_pos`, `lbs_pos`
  and `fallback` stay empty (see [ssf_scatterers](#ssf_scatterers))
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
| Frequencies per call | `i_freq` only; slice `i_freq` of `rnd_ray`; `"38.901"` takes one frequency | as `"38.901"`, `"38.901_MF"` | all; one geometry, per frequency powers, XPR and Jones matrices; the shared "ray" set |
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

### Declaration:
```cpp
void quadriga_lib::ssf_rays(
    const std::unordered_map<std::string, double> &scenpar,
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const double_list &center_freq,
    const arma::cube &lsp,
    const arma::cube &lsp_mu,
    const arma::cube &lsp_sigma,
    const arma::cube &delay,
    const arma::cube &power,
    const arma::cube &aod,
    const arma::cube &eod,
    const arma::cube &aoa,
    const arma::cube &eoa,
    const arma::cube &rnd_ray,
    std::vector<gbsm_rays> &rays,
    const std::string &method = "38.901",
    arma::uword i_freq = 0,
    const arma::cx_mat &gr_eps = arma::cx_mat(),
    bool pol_variability = false,
    bool random_phase = true);
```

### Inputs:
- **`scenpar`** — Scenario parameters; used: `NumClusters`, `NumSubPaths`, the `PerCluster*` keys, `GR_enabled`,
  `PolVar_sigma`
- **`tx_pos`** — Tx positions in [m]; `[3, 1]`, `[1, 3]` or `[3, n_link]`
- **`rx_pos`** — Rx positions in [m]; `[3, n_link]`
- **`center_freq`** — Carrier frequencies in [Hz]; `[n_freq]`
- **`lsp`**, **`lsp_mu`**, **`lsp_sigma`** — LSPs, log-domain means and std from [lsp_generate](#lsp_generate), slices and units as
  there; used: the ESD mean and the XPR mean and std, the XPR LSP for `"quadriga"`; `[n_link, n_freq, 8]`
- **`delay`**, **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Cluster delays and angles from [ssf_clusters](#ssf_clusters)
  (`n_slot` slots); `[n_link, n_slot, n_freq]` for the multi-frequency methods `"38.901_MF"` and `"38.901_MF_LB"`,
  else `[n_link, n_slot, 1]`
- **`power`** — Cluster powers from [ssf_clusters](#ssf_clusters); `[n_link, n_slot, n_freq]`
- **`rnd_ray`** — `"ray"` sets from [gbsm_draw](#gbsm_draw) (`n_gen` columns); TR methods: slice `k` = set `k`,
  `[n_link, n_gen, n_freq]`, or only the set of `i_freq`, `[n_link, n_gen, 1]`; `"quadriga"`: the shared set,
  `[n_link, n_gen, 1]`
- **`method`** *(optional)* — Method of [ssf_clusters](#ssf_clusters): `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or
  `"quadriga"`; see the table
- **`i_freq`** *(optional)* — TR methods: index into `center_freq`, 0-based; `"quadriga"`: must be 0
- **`gr_eps`** *(optional)* — Ground permittivity from [lsp_generate](#lsp_generate); required if
  `GR_enabled`, else ignored; `[n_link, n_freq]`
- **`pol_variability`** *(optional)* — TR methods: polarization power variability of clause 7.6.16 on the NLOS rays,
  with std `PolVar_sigma` (key default 0: no effect)
- **`random_phase`** *(optional)* — `false`: all initial phases 0

### Output:
- **`rays`** — Ray data, one entry per link, TR methods at frequency `i_freq` only; resized to `n_link`, existing
  entries are overwritten (their memory is reused); `[n_link]`

### See also:
- [ssf_clusters](#ssf_clusters) (the clusters)
- [gbsm_rays](#gbsm_rays) (attributes of the output)
- [ssf_paths](#ssf_paths) (paths of one link)

---
<a id="ssf_scatterers"></a>
## ssf_scatterers
First- and last-bounce scatterers of the rays of one link (two-bounce solver)

Also in: [MATLAB](quadriga_lib_api_mex.md#ssf_scatterers) · [Python](quadriga_lib_api_python.md#ssf_scatterers)

- Places the scatterers of a [gbsm_rays](#gbsm_rays) object that the mobility `drift` needs, in place
- NLOS rays with power > 0 at some frequency: FBS on the departure ray and LBS on the arrival ray at equal
  distances from their end, so that the polyline Tx, FBS, LBS, Rx has the length d3D + c·delay (d3D the Tx-Rx
  distance) and the angles are exact
- Where no such pair exists with both distances at least `d_min`, both scatterers are placed at `d_min` along the ray's
  own directions and `fallback` is 1: the polyline is longer than the ray, `delay` keeps its value. With `d_min` = 2 m
  this applies to up to about 23 % of the rays (most in the TR methods without absolute TOA) and lengthens them by up to
  25 ns (median below 5 ns), the DS of a link by up to 3 ns; `b_med` can then equal `d_min`
- LOS ray and NLOS rays with zero power at all frequencies: the midpoint of the direct line; GR ray: the specular
  point on z = 0, which requires both ends at z >= 0
- Writes `fbs_pos`, `lbs_pos` and `fallback` of all rays and overwrites given scatterers; nothing else changes;
  afterwards `b_med()` and `b_eff()` give the validity scales of [ssf_paths](#ssf_paths)
- One link per call; batch callers loop over the objects of [ssf_rays](#ssf_rays). Throws `std::invalid_argument` with the
  `is_valid()` message for an invalid object, which stays unchanged

### Declaration:
```cpp
void quadriga_lib::ssf_scatterers(gbsm_rays &rays, double d_min = 2.0);
```

### Inputs:
- **`rays`** — Ray data of one link, see [gbsm_rays](#gbsm_rays); `fbs_pos`, `lbs_pos` and `fallback` are written
- **`d_min`** *(optional)* — Minimum distance of the scatterers to both ends in [m], finite and > 0

### See also:
- [gbsm_rays](#gbsm_rays) (attributes and members)
- [ssf_paths](#ssf_paths) (mobility `drift` needs the scatterers)

---

<a id="sec-math-functions"></a>
# Math functions

---
<a id="acdf"></a>
## acdf
Empirical cumulative distribution functions (CDF) of several data sets, their average and quantile statistics

Also in: [MATLAB](quadriga_lib_api_mex.md#acdf) · [Python](quadriga_lib_api_python.md#acdf)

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

### Declaration:
```cpp
void quadriga_lib::acdf(
    const arma::Mat<dtype> &data,
    arma::Col<dtype> *bins = nullptr,
    arma::Mat<dtype> *cdf_per_set = nullptr,
    arma::Col<dtype> *cdf_avg = nullptr,
    arma::Col<dtype> *mu = nullptr,
    arma::Col<dtype> *sig = nullptr,
    arma::uword n_bins = 201);
```

### Inputs:
- **`data`** — Data sets, one per column, magnitudes below about 1e18; `[n_samples, n_sets]`
- **`bins`** *(optional, in/out)* — Bin centers: non-empty = used, finite and strictly ascending; empty = generated and
  stored; `nullptr` = generated, not returned; `[n_bins]`
- **`n_bins`** *(optional)* — Number of generated bins, >= 2; not used with given bins

### Outputs:
- **`cdf_per_set`** *(optional)* — CDF of each set; `[n_bins, n_sets]`
- **`cdf_avg`** *(optional)* — Average CDF; `[n_bins]`
- **`mu`** *(optional)* — Mean of the quantiles at 0.1, ..., 0.9; `[9]`
- **`sig`** *(optional)* — Standard deviation of these quantiles; `[9]`

### See also:
- [calc_delay_spread](#calc_delay_spread) (delay spreads of many CIRs, a typical input)

---
<a id="calc_rotation_matrix"></a>
## calc_rotation_matrix
Calculate rotation matrices from Euler angles

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_rotation_matrix) · [Python](quadriga_lib_api_python.md#calc_rotation_matrix)

- Computes 3×3 rotation matrices from Euler angles (bank, tilt, head) in column-major order (9 elements per orientation)
- R = Rz(heading)·Ry(tilt)·Rx(bank), right-handed as in 3GPP TR 38.901; a positive tilt turns the x-axis down
- Internally uses double precision regardless of `dtype`
- A matrix of orientations `[3, n]` is the cube `[3, n, 1]`; wrap it without a copy:
  `arma::Cube<dtype>(const_cast<dtype *>(mat.memptr()), 3, n, 1, false, true)`

### Declaration:
```cpp
void quadriga_lib::calc_rotation_matrix(
    const arma::Cube<dtype> &orientation,
    arma::Cube<dtype> &rotation,
    bool transposed = false);
```

### Inputs:
- **`orientation`** — Euler angles (bank, tilt, head) in [rad]; `[3, n_row, n_col]`
- **`transposed`** *(optional)* — Returns the transpose of the rotation matrix

### Output:
- **`rotation`** — Rotation matrices in column-major order; `[9, n_row, n_col]`

---
<a id="fast_acos"></a>
## fast_acos
Compute elementwise approximate arc-cosine of a vector

Not in: MATLAB, Python

- Max error for x in [-1, 1]: ~2 ULP (~2.4e-7), both kernels; values outside [-1, 1] produce NaN
- Double input is rounded to float first; near ±1 this adds up to 6e-8 / sqrt(1 - x²) (at most 3.5e-4 rad)
- Single-precision output also for double input, as [fast_sincos](#fast_sincos)

### Declaration:
```cpp
void quadriga_lib::fast_acos(const arma::fvec &x, arma::fvec &acos_x, int use_kernel = 0);
void quadriga_lib::fast_acos(const arma::vec &x,  arma::fvec &acos_x, int use_kernel = 0);
```

### Inputs:
- **`x`** — Input values in [-1, 1]; `[n_elem]`
- **`use_kernel`** *(optional)* — Kernel, as in [fast_sincos](#fast_sincos)

### Output:
- **`acos_x`** — acos(x); `[n_elem]`

---
<a id="fast_asin"></a>
## fast_asin
Compute elementwise approximate arc-sine of a vector

Not in: MATLAB, Python

- Max error for x in [-1, 1]: ~2 ULP (~2.4e-7), both kernels; values outside [-1, 1] produce NaN
- Double input is rounded to float first; near ±1 this adds up to 6e-8 / sqrt(1 - x²) (at most 3.5e-4 rad)
- Single-precision output also for double input, as [fast_sincos](#fast_sincos)

### Declaration:
```cpp
void quadriga_lib::fast_asin(const arma::fvec &x, arma::fvec &asin_x, int use_kernel = 0);
void quadriga_lib::fast_asin(const arma::vec &x,  arma::fvec &asin_x, int use_kernel = 0);
```

### Inputs:
- **`x`** — Input values in [-1, 1]; `[n_elem]`
- **`use_kernel`** *(optional)* — Kernel, as in [fast_sincos](#fast_sincos)

### Output:
- **`asin_x`** — asin(x); `[n_elem]`

---
<a id="fast_atan2"></a>
## fast_atan2
Compute elementwise approximate two-argument arc-tangent of two vectors

Not in: MATLAB, Python

- Returns angles in [-pi, pi]; max error ~3 ULP (~3.6e-7), both kernels
- Double input is rounded to single precision first: magnitudes above about 3e38 or below about 1e-38 give wrong or
  less accurate angles
- Special values as std::atan2 (both kernels): atan2(±0, +0) = ±0, atan2(±0, -0) = ±pi, atan2(±0, x < 0) = ±pi,
  atan2(±inf, ±inf) = ±pi/4 or ±3pi/4; NaN in x or y gives NaN
- Single-precision output also for double input, as [fast_sincos](#fast_sincos)

### Declaration:
```cpp
void quadriga_lib::fast_atan2(const arma::fvec &y, const arma::fvec &x, arma::fvec &atan2_yx,
                              int use_kernel = 0);
void quadriga_lib::fast_atan2(const arma::vec &y,  const arma::vec &x,  arma::fvec &atan2_yx,
                              int use_kernel = 0);
```

### Inputs:
- **`y`** — Y-coordinates (numerator); `[n_elem]`
- **`x`** — X-coordinates (denominator); `[n_elem]`
- **`use_kernel`** *(optional)* — Kernel, as in [fast_sincos](#fast_sincos)

### Output:
- **`atan2_yx`** — atan2(y, x); `[n_elem]`

---
<a id="fast_cart2geo"></a>
## fast_cart2geo
Convert elementwise Cartesian coordinates to azimuth/elevation angles and vector length

Also in: [MATLAB](quadriga_lib_api_mex.md#fast_cart2geo) · [Python](quadriga_lib_api_python.md#fast_cart2geo)

- Conversion: len = sqrt(x² + y² + z²), az = atan2(y, x), el = asin(clamp(z / len, -1, 1))
- Inputs are arbitrary 3D vectors (not required to be unit-length); `len` returns the Euclidean norm
- z/len is clamped to [-1, 1] before asin to guard against len == 0 and FMA rounding artefacts pushing abs(z/len) slightly above 1
- All inputs must have the same length
- AVX2 kernel computes the angles in single precision (double outputs are cast back from float); for `dtype=double`,
  `len` and z / len are computed in double precision, so very small or very large vectors keep their direction;
  GENERIC kernel preserves full `dtype` precision
- Azimuth in [-pi, pi] (atan2 special values as in [fast_atan2](#fast_atan2)); NaN input gives NaN in `az`, `el` and `len`

### Declaration:
```cpp
void quadriga_lib::fast_cart2geo(const arma::fvec &x, const arma::fvec &y, const arma::fvec &z,
                                 arma::fvec &az, arma::fvec &el, arma::fvec *len = nullptr, int use_kernel = 0);

void quadriga_lib::fast_cart2geo(const arma::vec &x, const arma::vec &y, const arma::vec &z,
                                 arma::vec &az, arma::vec &el, arma::vec *len = nullptr, int use_kernel = 0);
```

### Inputs:
- **`x`** — X-coordinates; `[n_elem]`
- **`y`** — Y-coordinates; `[n_elem]`
- **`z`** — Z-coordinates; `[n_elem]`
- **`use_kernel`** *(optional)* — Kernel selection: `0` = auto (AVX2 if available, else GENERIC), `1` = GENERIC, `2` = AVX2 (throws if AVX2 unavailable); other values throw

### Outputs:
- **`az`** — Azimuth angles; `[n_elem]`
- **`el`** — Elevation angles; `[n_elem]`
- **`len`** *(optional)* — Euclidean vector length sqrt(x² + y² + z²); `[n_elem]`

### See also:
- [fast_geo2cart](#fast_geo2cart) (inverse conversion)

---
<a id="fast_geo2cart"></a>
## fast_geo2cart
Convert elementwise azimuth/elevation angles to Cartesian coordinates

Also in: [MATLAB](quadriga_lib_api_mex.md#fast_geo2cart) · [Python](quadriga_lib_api_python.md#fast_geo2cart)

- Conversion: x = cos(el)*cos(az)*len, y = cos(el)*sin(az)*len, z = sin(el)*len
- Optional pointer outputs `sin_az`, `cos_az`, `sin_el`, `cos_el` return intermediate sin/cos values; pass `nullptr` to skip
- Precision: GENERIC kernel uses full `dtype` precision (double or float).
- AVX2 kernel computes sine and cosine in single precision (max. error about 1.3e-7 for angles up to 1e10;
  `dtype=double` angles are reduced in double precision first), results widened back; `len` is also rounded to single
  precision (relative error below 1e-6 for about 1e-38 to 3e38). Use `use_kernel=1` to force GENERIC if full double
  precision is required.

### Declaration:
```cpp
void quadriga_lib::fast_geo2cart(
    const arma::Col<dtype> &az,
    const arma::Col<dtype> &el,
    arma::Col<dtype> &x,
    arma::Col<dtype> &y,
    arma::Col<dtype> &z,
    arma::Col<dtype> *sin_az = nullptr,
    arma::Col<dtype> *cos_az = nullptr,
    arma::Col<dtype> *sin_el = nullptr,
    arma::Col<dtype> *cos_el = nullptr,
    const arma::Col<dtype> &len = arma::Col<dtype>(),
    int use_kernel = 0);
```

### Inputs:
- **`az`** — Azimuth angles; `[n_elem]`
- **`el`** — Elevation angles; `[n_elem]`
- **`len`** *(optional)* — Euclidean vector length sqrt(x² + y² + z²); `[n_elem]`
- **`use_kernel`** *(optional)* — Kernel selection: `0` = auto (AVX2 if available, else GENERIC), `1` = GENERIC, `2` = AVX2 (throws if AVX2 unavailable); other values throw

### Outputs:
- **`x`** — X-coordinates; `[n_elem]`
- **`y`** — Y-coordinates; `[n_elem]`
- **`z`** — Z-coordinates; `[n_elem]`
- **`sin_az`** *(optional)* — sin(az); `[n_elem]` or `nullptr`
- **`cos_az`** *(optional)* — cos(az); `[n_elem]` or `nullptr`
- **`sin_el`** *(optional)* — sin(el); `[n_elem]` or `nullptr`
- **`cos_el`** *(optional)* — cos(el); `[n_elem]` or `nullptr`

### See also:
- [fast_cart2geo](#fast_cart2geo) (inverse conversion)

---
<a id="fast_sincos"></a>
## fast_sincos
Compute elementwise approximate sine and/or cosine of a vector

Also in: [MATLAB](quadriga_lib_api_mex.md#fast_sincos) · [Python](quadriga_lib_api_python.md#fast_sincos)

- Max absolute error about 1.3e-7 (2^-22.9) against the exact sine / cosine of the input value for |x| <= 1e10
  (both kernels; the argument is reduced in double precision where single precision is not enough)
- Results stay in [-1, 1] for finite x; with double input the GENERIC kernel can give NaN above about 1e54; inf and
  NaN give NaN
- The AVX2 kernel is fastest for |x| <= 2^22 (4.2e6); larger arguments take about 1.5 times as long
- Either `sin_x` or `cos_x` may be `nullptr` to skip that computation
- Outputs are single precision also for double input: the fast_* functions are meant for very large arrays, where a
  double output would add a pass and a copy that doubles the peak memory; double-precision callers use the standard library

### Declaration:
```cpp
void quadriga_lib::fast_sincos(const arma::fvec &x, arma::fvec *sin_x = nullptr,
                               arma::fvec *cos_x = nullptr, int use_kernel = 0);
void quadriga_lib::fast_sincos(const arma::vec &x,  arma::fvec *sin_x = nullptr,
                               arma::fvec *cos_x = nullptr, int use_kernel = 0);
```

### Inputs:
- **`x`** — Input angles; `[n_elem]`
- **`use_kernel`** *(optional)* — Kernel: `0` = auto (AVX2 if available, else GENERIC), `1` = GENERIC, `2` = AVX2; throws if unavailable

### Outputs:
- **`sin_x`** *(optional)* — sin(x); `[n_elem]` or `nullptr`
- **`cos_x`** *(optional)* — cos(x); `[n_elem]` or `nullptr`

---
<a id="fast_slerp"></a>
## fast_slerp
Compute elementwise approximate SLERP interpolation between two complex-valued vectors

Not in: MATLAB, Python

- Interpolates phase via SLERP on normalized directions; amplitudes are linearly interpolated
- Weight `w=0` returns A, `w=1` returns B; per-element weights in [0, 1]
- Near-antipodal inputs (phase difference close to pi) fall back to linear interpolation smoothly
- If both input amplitudes are negligible (below 1.19e-7), output is zero
- Max relative error vs. double-precision reference about 5e-7 for phase differences up to 2 rad, 1.2e-5 up to
  3 rad (both kernels); larger towards the near-antipodal transition to linear interpolation
- Amplitudes up to about 1.8e19 (the squared amplitude is formed in single precision); larger ones give NaN or wrong
  values
- The result of an element does not depend on the other elements
- Single-precision output also for double input, as [fast_sincos](#fast_sincos)

### Declaration:
```cpp
void quadriga_lib::fast_slerp(const arma::cx_fvec &A, const arma::cx_fvec &B, const arma::fvec &w,
                              arma::cx_fvec &X, int use_kernel = 0);

void quadriga_lib::fast_slerp(const arma::cx_vec &A, const arma::cx_vec &B, const arma::vec &w,
                              arma::cx_fvec &X, int use_kernel = 0);
```

### Inputs:
- **`A`** — Source A; `[n_elem]`
- **`B`** — Source B; `[n_elem]`
- **`w`** — Per-element interpolation weight in [0, 1]; `[n_elem]`
- **`use_kernel`** *(optional)* — Kernel, as in [fast_sincos](#fast_sincos)

### Output:
- **`X`** — Interpolated result; `[n_elem]`

---
<a id="interp_2D"></a>
## interp_2D
Perform linear interpolation (1D or 2D) on multiple data sets

Also in: [MATLAB](quadriga_lib_api_mex.md#interp) · [Python](quadriga_lib_api_python.md#interp)

- Interpolates given input data at specified output points.
- Outside the range of the input sample points, the nearest end value is returned (constant extrapolation);
  output sample points that are NaN give NaN.
- The input sample points need not be sorted (they are sorted internally); repeated values are allowed;
  they must be finite.
- `interp_1D` interpolates the columns of a matrix; a single data set is a matrix with one column.
- Data types (`dtype`): `float` or `double`

### Declaration:
```cpp
void quadriga_lib::interp_2D(
    const arma::Col<dtype> &x,
    const arma::Col<dtype> &y,
    const arma::Cube<dtype> &input,
    const arma::Col<dtype> &x_new,
    const arma::Col<dtype> &y_new,
    arma::Cube<dtype> &output);

void quadriga_lib::interp_1D(
    const arma::Col<dtype> &x,
    const arma::Mat<dtype> &input,
    const arma::Col<dtype> &x_new,
    arma::Mat<dtype> &output);
```

### Inputs:
- **`x`** — Input x-axis sample points; `[nx]`
- **`y`** — Input y-axis sample points (2D only); `[ny]`
- **`input`** — Input data; 2D: `[ny, nx, ne]`; 1D: `[nx, ne]`; `ne` = number of data sets
- **`x_new`** — Output x-axis sample points; `[nx_new]`
- **`y_new`** — Output y-axis sample points (2D only); `[ny_new]`

### Output:
- **`output`** — Interpolated data; 2D: `[ny_new, nx_new, ne]`; 1D: `[nx_new, ne]`

### Examples:
- 2D interpolation example:
```cpp
arma::cube input(5, 5, 2, arma::fill::randu); // example input data
arma::vec x = arma::linspace(0, 4, 5);
arma::vec y = arma::linspace(0, 4, 5);
arma::vec x_new = arma::linspace(0, 4, 10);
arma::vec y_new = arma::linspace(0, 4, 10);

arma::cube output;
quadriga_lib::interp_2D(x, y, input, x_new, y_new, output);
```
- 1D interpolation example:
```cpp
arma::vec input = arma::linspace(0, 1, 5);
arma::vec x = arma::linspace(0, 4, 5);
arma::vec x_new = arma::linspace(0, 4, 10);

arma::mat output;
quadriga_lib::interp_1D(x, input, x_new, output);
```

---

<a id="sec-miscellaneous-tools"></a>
# Miscellaneous / Tools

---
<a id="any_type_id"></a>
## any_type_id
Get the type ID and the shape of the value in a `std::any` object

Not in: MATLAB, Python

- Tells which of the supported types a `std::any` holds, e.g. an unstructured dataset of [hdf5_read_dset](#hdf5_read_dset) or an
  entry of `par_data` of a [channel](#channel), so that `std::any_cast` to that type gives the value
- The ID of a numeric value is $10 m + k$ with the container $m$ and the element type $k$:
  | $m$ | Container | $k$ | Element type |
  | --- | --------- | --- | ------------ |
  | 1 | scalar | 0 | `float` |
  | 2 | `arma::Mat` | 1 | `double` |
  | 3 | `arma::Cube` | 2 | `unsigned long long` (`arma::uword`) |
  | 4 | `arma::Col` | 3 | `long long` (`arma::sword`) |
  | 5 | `arma::Row` | 4 | `unsigned` |
  | | | 5 | `int` |

  e.g. 21 is `arma::Mat<double>`; 9 is `std::string`, -1 a type not listed, -2 no value

### Declaration:
```cpp
int quadriga_lib::any_type_id(
    const std::any *data,
    unsigned long long *dims = nullptr);
```

### Input:
- **`data`** — Object to inspect; `nullptr` gives -2

### Output:
- **`dims`** *(optional)* — Shape `[rows, cols, slices]`: `[1, 1, 1]` for a scalar or a type not listed,
  `[n_elem, 1, 1]` for `arma::Col` and `arma::Row`, `[length, 0, 0]` for a string; not changed for -2; 3 values

### Returns:
- Type ID

### See also:
- [hdf5_read_dset](#hdf5_read_dset) (returns such objects)
- [hdf5_write_dset](#hdf5_write_dset) (stores them)

---
<a id="quadriga_lib_has_AVX2"></a>
## quadriga_lib_has_AVX2
Check whether AVX2 kernels can be used

Also in: [MATLAB](quadriga_lib_api_mex.md#version) · [Python](quadriga_lib_api_python.md#version)

- True if the library was built with AVX2 support and the CPU runs the AVX2 test kernel correctly
- The test kernel runs once; later calls return the stored result

### Declaration:
```cpp
bool quadriga_lib::quadriga_lib_has_AVX2();
```

### Returns:
- `true` if AVX2 kernels can be used, else `false`

---
<a id="quadriga_lib_has_CUDA"></a>
## quadriga_lib_has_CUDA
Check whether CUDA kernels can be used

Also in: [MATLAB](quadriga_lib_api_mex.md#version) · [Python](quadriga_lib_api_python.md#version)

- True if the library was built with CUDA support and a CUDA-capable GPU runs the test kernel correctly
- The test kernel runs once; later calls return the stored result

### Declaration:
```cpp
bool quadriga_lib::quadriga_lib_has_CUDA();
```

### Returns:
- `true` if CUDA kernels can be used, else `false`

---
<a id="quadriga_lib_version"></a>
## quadriga_lib_version
Version number of quadriga-lib

Also in: [MATLAB](quadriga_lib_api_mex.md#version) · [Python](quadriga_lib_api_python.md#version)

### Declaration:
```cpp
std::string quadriga_lib::quadriga_lib_version();
```

### Returns:
- Version number in the format `x.y.z`

### See also:
- [quadriga_lib_has_AVX2](#quadriga_lib_has_AVX2) (AVX2 support of library and CPU)
- [quadriga_lib_has_CUDA](#quadriga_lib_has_CUDA) (CUDA support of library and GPU)

---

<a id="sec-network-layouts-and-mobility"></a>
# Network layouts and mobility

A **layout** describes a radio network for channel simulation: the transmitters (Tx) and receivers (Rx), where they are
and how they move, which antenna each one has and which scenario applies. The functions of this section create layouts,
store them in files, move the nodes along tracks and compute the channels of all Tx-Rx pairs.

**What a layout holds** ([layout](#layout)):

- The **Tx nodes** in `layout.tx` (base stations, access points) and the **Rx nodes** in `layout.rx` (user terminals,
  stations), each a [layout_nodes](#layout_nodes) table. A node has a name, a sector number, an antenna and one or more rows:
  positions with orientation, scenario and indoor state
- The **antennas** of the nodes and the simulation frequencies `layout.center_freq`
- The **link states** `layout.links` of one realisation: LOS and indoor state, scenario and seeds of each Tx-Rx pair
  ([layout_links](#layout_links))

**Typical workflow** (for the channels of a TR 38.901 scenario in one call, see [get_channels_tr38901](#get_channels_tr38901)):

1. Create a layout: [generate_layout](#generate_layout) from a preset of 3GPP TR 38.901, ITU-R M.2412 or 3GPP TR 37.885, or
   [layout_csv_read](#layout_csv_read) from two CSV files; [drop_terminals](#drop_terminals) drops new UTs into the cells of the Tx nodes
2. Set the frequencies `layout.center_freq` (or give them to [generate_layout](#generate_layout)) and the antennas ([set_antenna](#set_antenna))
3. Optionally, move the nodes: [generate_track](#generate_track) creates tracks, [set_orientation](#set_orientation) turns the antennas along the
   motion, [sample_track](#sample_track) gives the positions at given times; [set_grip](#set_grip) gives handheld UTs the grips of TR 38.901
   (antenna and orientation) and comes after the first two, which reset tilt and bank
4. Compute the channels with [get_channels_layout](#get_channels_layout)
5. Store the layout with [layout_csv_write](#layout_csv_write)

For more control, step 4 runs in three stages: [init_link_states](#init_link_states) draws the link states, [generate_rays](#generate_rays) the rays of
the geometry-based stochastic model (GBSM), and [get_channels_from_rays](#get_channels_from_rays) applies the antennas, the motion and the link
gain. Between the stages, link states and rays can be inspected or edited, [attach_terminals](#attach_terminals) selects the serving cell
of each terminal, [export_rays_qrt](#export_rays_qrt) stores the rays in a QRT file, and [get_link_lsp](#get_link_lsp) gives the large-scale parameters
of the links.

**Antennas.** Each node has one antenna. [set_antenna](#set_antenna) sets it from the arguments of [generate_antenna](#generate_antenna), from an
entry of a QDANT file, from an array or by the index of an antenna that the layout already has; in the CSV files,
antenna columns describe it. A node has one antenna for all bands or one per band. A node without an antenna uses the
generic antenna: two co-located isotropic elements with vertical and horizontal polarization.

**Terms** (full list in the [Glossary](#glossary)):

- **Tx nodes**, **Rx nodes**: the two node tables of a layout, `layout.tx` and `layout.rx`. A function that works on one
  of them takes the table itself or `rx` (`false`: Tx nodes, `true`: Rx nodes)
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
- **Band**: one of the simulation frequencies `layout.center_freq`
- **Scenario**: a family (e.g. `UMa`), which draws the LOS and indoor state of each link, or a conf name (e.g.
  `UMa_NLOS`), which fixes them
- **Wrap-around**: copies of the sites, displaced by the lattice vectors `layout.wrap`, so that a cluster of cells tiles
  the plane; each link uses the copy (*image*) nearest to the first position of the terminal, kept for the whole track
- **Orientation**: bank, tilt and heading of the antenna; a positive tilt points down. **Direction**: azimuth and
  elevation of the motion of a point drop

**Conventions.** Angles are in radians in the classes and in degrees in the CSV files. Indices are 0-based, except
`i_antenna`, the antenna of a node, where 0 is the generic antenna and 1 the first antenna of the layout. Random values
follow from the seeds and the positions, not from the order of evaluation, the batches or the number of threads. The
file format is described in [Layout CSV files](formats/layout_csv.md).

---
<a id="layout"></a>
## layout
Class for a network layout: Tx and Rx nodes, antennas, frequencies and link states

Also in: [MATLAB](quadriga_lib_api_mex.md#layout) · [Python](quadriga_lib_api_python.md#layout)

- Holds the Tx nodes `tx` and the Rx nodes `rx` (each a [layout_nodes](#layout_nodes) table), the antennas they use, the simulation
  frequencies and the link states of one realisation
- Created by [generate_layout](#generate_layout) or [layout_csv_read](#layout_csv_read), stored by [layout_csv_write](#layout_csv_write); the section introduction
  describes the model

### Attributes:
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `std::string name` | string | Name of the layout; not stored in the CSV files |
| `layout_nodes tx`, `layout_nodes rx` | | Tx nodes (BS, AP) and Rx nodes (UT, STA) |
| `layout_links links` | | Link states of the current realisation, see [layout_links](#layout_links) |
| `arma::sword seed` | scalar | Seed of the layout, -1 = not set |
| `arma::vec center_freq` | `[n_freq]` | Simulation frequencies (bands) in [Hz], strictly ascending |
| `std::vector<std::vector<arrayant<double>>> antenna` | `[n_antenna][0, 1 or n_freq]` | Evaluated arrays, one for all bands or one per band; empty = not evaluated |
| `std::vector<std::string> antenna_cols` | `[n_col]` | Names of the antenna columns of the lines in `antenna_args` |
| `std::vector<std::vector<std::string>> antenna_args` | `[n_antenna][0, 1 or n_freq]` | Antenna descriptions, one line for all bands or one per band (see Notes) |
| `arma::mat wrap` | `[2, 1]` or `[2, 2]` | Lattice vectors of the wrap-around in [m], one per column (see Notes); empty = none |
| `arma::umat pairing` | `[2, n_pair]` | Site index and terminal index of the linked pairs, 0-based; empty = all pairs |

### Member functions:
| Function | Description |
| -------- | ----------- |
| `.n_antenna()` | Number of antennas: length of `antenna_args`, or of `antenna` if there are no descriptions |
| `.eval_antennas(center_freq)` | Generates the arrays of `antenna` that are not evaluated yet; a frequency list in [Hz] (optional; finite, positive, strictly ascending) replaces `center_freq` and regenerates all (see Notes) |
| `.is_valid()` | `std::string`: empty if the object is valid, else an error message (see Notes) |

### Notes:
- **Antenna descriptions**: a line of `antenna_args` holds the cells of the antenna columns `antenna_cols` as in the
  [Layout CSV files](formats/layout_csv.md#layout-csv-antennas). Nodes with equal lines share one antenna; `i_antenna` of a node
  is its 1-based index, 0 the generic antenna. No line or an empty line is an array without description (array form of
  [set_antenna](#set_antenna)); a line without antenna type is a band that is not set yet
- **Evaluation** (`eval_antennas`): a line for all bands is generated once per band at its frequency, so that an array
  spaced in wavelengths keeps its spacing (an array of co-located elements is stored once for all bands, unless it has
  a `grip`, whose loss depends on the band); a line of a band at the frequency of that band; a `qdant` line is read as
  stored. Until an antenna is evaluated (its entry of `antenna` holds no arrays, or an array without elements), its
  nodes use the generic antenna, except `ula` and `3GPP` arrays and antennas with a `grip`, which the channel
  functions and [attach_terminals](#attach_terminals) reject. Throws for a band without description and for an array spaced in
  wavelengths or an antenna with a `grip` in a layout without frequencies
- **New frequencies** (`eval_antennas` with a list): arrays without description are kept; the new list must fit them:
  the same number of bands and, for a band that holds such an array, the same frequency
- **Wrap-around**: a cluster of a few rings of sites is finite, so the cells at its edge lack the interferers that
  surround them in a large network. With `wrap`, the cluster is repeated periodically by the lattice vectors, and each
  link uses the copy (image) of its site nearest to the first position of the terminal, kept for the whole track, which
  the channel generation treats as a site of its own (TR 38.901 Table 7.8-1: geographical distance based wrapping;
  clause 7.5, step 1). Every terminal then has neighbours on all sides, as in the middle of a network. One vector
  repeats the cluster along one direction, e.g. along a road
- **Wrap vectors**: two vectors form a reduced basis,
  $0 \le a_1 \cdot a_2 \le \min(\lvert a_1 \rvert^2, \lvert a_2 \rvert^2) / 2$, so that $\pm a_1$, $\pm a_2$ and
  $\pm(a_1 - a_2)$ are the shortest lattice vectors
- **Validity** (`is_valid()`): checks both node tables and `links`, the values that the nodes of one site or terminal
  share ([Layout CSV files](formats/layout_csv.md#layout-csv-rows)), the antenna lists (a node with a band that is not set is
  reported), the frequencies, `wrap` and `pairing`

### See also:
- [layout_nodes](#layout_nodes) (the Tx nodes and the Rx nodes)
- [layout_links](#layout_links) (link states)
- [get_link_lsp](#get_link_lsp) (large-scale parameters of the links)
- [layout_csv_read](#layout_csv_read), [layout_csv_write](#layout_csv_write) (load and store a layout)
- [set_antenna](#set_antenna) (sets the antennas of nodes)

---
<a id="layout_links"></a>
## layout_links
State of the propagation links of one realisation of a layout

Not in: MATLAB, Python

- Written by [init_link_states](#init_link_states), read by the later stages; one entry per propagation link (one site, one terminal, one
  segment)
- Holds the discrete state of the links (LOS and indoor state, scenario, seeds), from which the later stages regenerate
  the large-scale parameters, phases and rays; not stored in the CSV files

### Attributes:
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `arma::u32_vec i_tx`, `i_rx`, `i_segment` | `[n_link]` | Site, terminal and segment of each link, 0-based |
| `arma::u32_vec image` | `[n_link]` | Wrap image of the site, the nearest image of the lattice: 0 = the real site, 1-6 and the rings as in [init_link_states](#init_link_states) |
| `arma::u32_vec i_conf` | `[n_link]` | Index into `conf_names`, 0-based, from scenario, LOS and indoor state |
| `std::vector<std::string> conf_names` | `[n_conf]` | Resolved conf names |
| `arma::u32_vec los` | `[n_link]` | 1 = line of sight; a terminal in a building uses the `*_LOS_O2I` conf, which has no LOS ray |
| `arma::s32_vec indoor` | `[n_link]` | Indoor state at the start of the segment, as in [layout_nodes](#layout_nodes) |
| `arma::u32_vec floor_id` | `[n_link]` | Floor number - 1, 0 outdoors, of the drawn state |
| `arma::vec d2d_in` | `[n_link]` | Indoor 2D distance in [m] of the drawn state |
| `arma::mat o2i_rnd` | `[n_terminal, 4]` | Random inputs of [o2i_loss](#o2i_loss) |
| `arma::u32_vec o2i_model` | `[n_terminal]` | Building O2I model, 0-based index into the list of the family; for every terminal of a family with O2I, also outdoors |
| `arma::s64_vec gbsm_seed` | `[n_link]` | Seed of the random phases; equal for one site, image and conf |
| `arma::sword seed` | scalar | Master seed, the base of the random values of all stages; -1 = not set |
| `std::string method`, `sos_preset` | | Method and SOS preset as used; an empty `method` means not filled |
| `double anchor_freq` | scalar | Anchor frequency of the multi-frequency model in [Hz], default 2e9 |
| `bool pol_variability` | scalar | Polarization power variability, default false |
| `double bandwidth` | scalar | Bandwidth in [Hz] for the rays per cluster of the `_LB` methods, default 0 (only the array size counts) |
| `arma::uword n_ray_max` | scalar | Upper limit of the rays per cluster of the `_LB` methods, default 100 |
| `std::vector<std::string> conf_files` | `[n_conf]` | Resolved paths of the conf files; empty = not resolved |
| `unsigned long long layout_hash` | scalar | Hash of the layout members that determine the links (see Notes) |

### Member functions:
| Function | Description |
| -------- | ----------- |
| `.n_link()` | Number of links |
| `.empty()` | `true` if there are no links |
| `.reset()` | Empties all members and restores the defaults |
| `.is_valid()` | `std::string`: empty if the object is valid, else an error message; checks the sizes, the indices into `conf_names` and the ranges |

### Notes:
- **Layout hash**: covers the positions, names, sectors, frequencies, site seeds, scenarios, the O2I columns, clutter,
  scenario overrides, wrap vectors and whether a site moves. The later stages throw when it no longer matches the
  layout; `layout.links.reset()` discards the links. Orientations, antennas and `pairing` may change without new links
- **Forced states**: editing `los` or `indoor` before [generate_rays](#generate_rays) forces that state; the conf and its seed follow
  from it. `floor_id` and `d2d_in` stay those of the drawn state; the later stages derive the values of the forced state
  from `indoor`
- **Restoring**: the links hold the master seed they were drawn with, so a copy of `layout.links` can be restored after
  another realisation

### See also:
- [layout](#layout) (holds the links as `links`)
- [init_link_states](#init_link_states) (draws the links)
- [o2i_loss](#o2i_loss) (uses `o2i_rnd`)

---
<a id="layout_nodes"></a>
## layout_nodes
The Tx nodes or the Rx nodes of a layout, as a table of flat arrays

Not in: MATLAB, Python

- `layout.tx` holds the Tx nodes, `layout.rx` the Rx nodes. Per-node members have one entry per node, per-row members
  one per row; the members are the columns of the [Layout CSV files](formats/layout_csv.md#layout-csv-columns), with angles in
  rad
- The rows of node `i` are `offset(i)` to `offset(i+1) - 1` (the last node to the end), so each node has at least one
  row
- Optional members may be empty, with the meaning given below

### Attributes:
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `std::vector<std::string> name` | `[n_node]` | Site or terminal name, 1 to 255 bytes, without comma, semicolon, quote and line break, and without leading or trailing blank |
| `arma::u32_vec sector` | `[n_node]` | Sector number; (`name`, `sector`) is unique |
| `arma::u32_vec i_antenna` | `[n_node]` | Antenna: 1-based index into the antenna lists of the layout, 0 = generic antenna |
| `arma::uvec offset` | `[n_node]` | First row of each node, 0-based |
| `arma::mat pos` | `[3, n_row]` | Positions in [m] |
| `arma::mat orientation` | `[3, n_row]` | Bank, tilt, heading in [rad] |
| `arma::mat direction` | `[2, n_row]` | Azimuth, elevation of travel in [rad]; NaN azimuth = along the orientation; NaN on all rows of a track; empty = all NaN |
| `arma::vec speed` | `[n_row]` | Speed in [m/s] from this row on; empty = 0 |
| `arma::vec time` | `[n_row]` | Time in [s]; NaN on all rows of a node = not given; empty = none |
| `std::vector<std::string> scenario` | `[n_row]` | Scenario family or conf name, "" = none; empty = none |
| `arma::s32_vec indoor` | `[n_row]` | -1 = draw, 0 outdoor, 1 building, 2 car, 3 residential building; empty = all -1 |
| `arma::s32_vec floor` | `[n_row]` | Floor number from 1, -1 = from z in m: round((z - 1.5) / 3) + 1 (3 m floor height), at least 1; a floor above 1000 is an error in a building; empty = all -1 |
| `arma::vec d2d_in` | `[n_row]` | Indoor 2D distance in [m], NaN = draw; empty = all NaN |
| `arma::mat clutter` | `[3, n_node]` | `d_clutter`, `r_clutter` and `h_clutter`, NaN = model default; empty = all NaN |
| `std::unordered_map<std::string, arma::vec> scenpar_override` | each `[n_node]` | Overrides of scenario parameters by key, NaN = none |
| `arma::s64_vec seed` | `[n_node]` | Seed of the site, -1 = derived from the seed of the layout; empty = all -1 |
| `arma::u32_vec relative` | `[n_node]` | 1 = orientation relative to the direction of motion; empty = all 0 |
| `arma::u32_vec cell` | `[n_node]` | Tx nodes only: 0 = the site has no drop cells of its own ([drop_terminals](#drop_terminals)); empty = all 1 |
| `std::vector<std::string> extra_names` | `[n_extra]` | Names of unknown CSV columns |
| `std::vector<std::vector<std::string>> extra` | `[n_extra][n_row]` | Their cells as text |

### Member functions:
| Function | Description |
| -------- | ----------- |
| `.n_node()` | Number of nodes |
| `.n_row()` | Number of rows of all nodes |
| `.n_row(i_node)` | Number of rows of one node (0-based, throws `std::invalid_argument` for an index outside the nodes) |
| `.is_valid()` | `std::string`: empty if the object is valid, else an error message; checks the sizes, `offset`, finite positions and orientations, names, ranges and the rules for `time`, `speed`, `direction`, `floor` and `d2d_in` of the [Layout CSV files](formats/layout_csv.md#layout-csv-columns) |

### See also:
- [layout](#layout) (the class that holds the Tx nodes and the Rx nodes)
- [layout_csv_read](#layout_csv_read) (fills the members from a CSV file)

---
<a id="attach_terminals"></a>
## attach_terminals
Serving Tx node of each terminal of a layout by the large-scale gain or by RSRP

Also in: [MATLAB](quadriga_lib_api_mex.md#attach_terminals) · [Python](quadriga_lib_api_python.md#attach_terminals)

- Evaluates every Tx node for each terminal and returns the one with the highest coupling gain (`"large_scale"`) or the
  highest RSRP (`"rsrp"`), with its site and the gains of all nodes
- Pass the result as `i_tx_node` to [get_channels_layout](#get_channels_layout) or [get_channels_from_rays](#get_channels_from_rays) to compute only the channels of
  the serving Tx nodes, or link each terminal to its serving site in `layout.pairing` (see Example) for all its sectors
- One call attaches at one frequency, `layout.center_freq[i_freq]`, the first band by default; this suits offloading
  scenarios, where the higher bands serve as data pipes. The result is one serving Tx node per terminal

### Declaration:
```cpp
arma::uvec quadriga_lib::attach_terminals(
    const layout &layout,
    const std::string &rule = "large_scale",
    const std::vector<std::vector<gbsm_rays>> &rays = {},
    arma::uword i_freq = 0,
    arma::uword i_tx_port = 0,
    bool oxygen = false,
    arma::uvec *i_site = nullptr,
    arma::mat *gain_dB = nullptr);
```

### Inputs:
- **`layout`** — Layout with links from [init_link_states](#init_link_states); Tx nodes required if there are terminals
- **`rule`** *(optional)* — `"large_scale"` or `"rsrp"`
- **`rays`** *(optional)* — `"rsrp"`: rays of all links from [generate_rays](#generate_rays), possibly edited; omitted = generated
  (Notes); `[n_link][1 or n_freq]`
- **`i_freq`** *(optional)* — Frequency index, 0-based
- **`i_tx_port`** *(optional)* — Port of the Tx antennas, 0-based
- **`oxygen`** *(optional)* — Oxygen absorption of TR 38.901 clause 7.6.1 in the gains and the choice of the node (Notes)

### Outputs:
- **`i_site`** *(optional)* — Serving site per terminal, 0-based; `[n_rx_terminal]`
- **`gain_dB`** *(optional)* — Coupling gain or RSRP in [dB]; `[n_rx_terminal, n_tx_node]`

### Returns:
- Serving Tx node per terminal, `i_tx_node`, 0-based; `[n_rx_terminal]`

### Example:
```cpp
quadriga_lib::layout L = quadriga_lib::generate_layout("38.901_UMa", 1, {3.5e9});
quadriga_lib::init_link_states(L);
arma::uvec i_site;
arma::uvec i_tx_node = quadriga_lib::attach_terminals(L, "large_scale", {}, 0, 0, false, &i_site);
auto chan = quadriga_lib::get_channels_layout(L, i_tx_node);   // serving sectors
L.pairing = arma::join_cols(i_site.t(), arma::regspace<arma::urowvec>(0, i_site.n_elem - 1));
auto chan_site = quadriga_lib::get_channels_layout(L);   // all sectors of the serving sites
```

### Notes:
- **Evaluation**: at the first rows of both nodes and `layout.center_freq[i_freq]`, with the link states of the first
  segment, the wrap image and the antennas as in [get_channels_from_rays](#get_channels_from_rays); `layout.pairing` is ignored
- **`"large_scale"`** (TR 38.901 Table 7.8-1): the link gain of [get_channels_from_rays](#get_channels_from_rays) plus the gain of one
  unit-gain LOS path through both antennas (port weights, element positions, orientations), as [get_channels_planar](#get_channels_planar)
  gives it; no rays
- **`"rsrp"`** (TR 36.873 eq. (8.1-1)): per Rx port the sum of $\lvert h \rvert^2$ over the rays of
  [gbsm_single_link_channel](#gbsm_single_link_channel) (`output = "rays"`, mobility `"phase"`), link gain included, transmit power 1
- **Rays**: without `rays`, `"rsrp"` generates the rays of the first segment of each link, at all frequencies of the
  layout and at the cost of one [generate_rays](#generate_rays) call, from the current `layout.links` (also when edited), in batches
  of up to 4096 links that it discards after use. Edited rays must be passed. Passing the rays avoids generating them
  twice when the channels need them anyway
- **Oxygen** (`oxygen`): the loss α in dB/km of TR 38.901 Table 7.6.1-1, 0 up to 52 GHz and from 68 GHz. `"rsrp"`
  attenuates each ray over its path length, as the channel functions do; rays that are already attenuated get the loss
  twice. `"large_scale"` subtracts α d3D / 1000 dB, with the LOS distance d3D in m to the wrap image of the site; the
  TR does not define the loss for this rule, so this extends it, and in NLOS d3D is a lower bound of the path length.
  Set `oxygen` the same in the channel functions
- **Ports**: both rules take $\lvert h \rvert^2$ of Tx port `i_tx_port` only (default: the first polarization, sub-array
  and beam) and average it over the Rx ports, so a dual-polarized UT (such as the generic antenna) reads 3 dB below
  one co-polarized element; a calibration sets the UT antenna of the TR. A Tx port with zero weights (a disabled beam)
  has the gain -Inf; if `i_tx_port` is such a port at all Tx nodes, the call throws
- **Choice**: a terminal takes the highest value of its nodes; ties go to the lowest index. A Tx node without a
  propagation link (co-located) has -Inf; a terminal without any link gets node 0
- **SIR and SINR** of a terminal with one Rx node (metric 2 of TR 38.901 Tables 7.8-1 and 7.8-2; with several Rx
  nodes, `gain_dB` holds the best one for each Tx node): with $g_n = 10^{0.1 G_n}$ for the values $G_n$ of the terminal
  in `gain_dB` (-Inf gives $g_n = 0$), its serving node $s$ and all nodes transmitting with power $P$ on
  `i_tx_port`, $\mathrm{SIR} = g_s / \sum_{n \neq s} g_n$ and $\mathrm{SINR} = g_s / (\sum_{n \neq s} g_n + N/P)$. The noise
  power $N$ in dBm is -174 + 10 log10(bandwidth in Hz) + noise figure in dB; $P$ and $N$ are linear in the same unit.
  Without links, the SIR is NaN. For unequal powers, use $P_n g_n$ for $g_n$, also to choose $s$, and $N$ for $N/P$
- **Pairing**: `layout.pairing` holds pairs of site and terminal, so the Example links all sectors of the serving site,
  while `i_tx_node` of the channel functions selects the serving sector; given together, the pairs of a terminal must
  include the site of its Tx node. For multi-connectivity, `layout.pairing` may list several sites per terminal, e.g.
  all sites within a margin of the best value in `gain_dB`, and without `i_tx_node` the channel functions compute the
  links to all of them

### See also:
- [init_link_states](#init_link_states), [generate_rays](#generate_rays) (link states and rays)
- [get_channels_from_rays](#get_channels_from_rays) (channels of the linked pairs)

---
<a id="drop_terminals"></a>
## drop_terminals
Drop UTs into the cells of the Tx nodes of a layout

Also in: [MATLAB](quadriga_lib_api_mex.md#drop_terminals) · [Python](quadriga_lib_api_python.md#drop_terminals)

- Replaces the Rx nodes by new UTs `UT1`, `UT2`, ..., dropped uniformly into the cells of the sites with the rules of
  the scenario of each site (minimum distance, height, speed, indoor state), as [generate_layout](#generate_layout) drops them
- Use it to drop UTs for any set of Tx nodes, e.g. sites read from a CSV file or edited after [generate_layout](#generate_layout)
- `ut_pos` places UTs at given positions with the same rules, before the dropped ones
- The Tx nodes, the antenna lists and `layout.seed` stay; `pairing` and `links` are emptied. The new UTs get the antenna
  that all old Rx nodes shared (`i_antenna`, with its bands), else the generic antenna

### Declaration:
```cpp
void quadriga_lib::drop_terminals(
    quadriga_lib::layout &layout,
    arma::uword n_ut,
    const double_list &bounds = {},
    const double_list &ut = {},
    const double_list &indoor = {},
    const std::unordered_map<std::string, std::vector<double>> &options = {},
    bool per_cell = true,
    arma::sword seed = -1,
    const double_mat &ut_pos = {});
```

### Inputs:
- **`layout`** — Valid layout, updated in place; the sectors of one site need different headings
- **`n_ut`** — UTs per cell (`per_cell`) or in total, at most 1e7 in total; 0 = no random UTs
- **`bounds`** *(optional)* — `[x_min, x_max, y_min, y_max]` in [m], finite, `x_min < x_max`, `y_min < y_max`; required
  unless `layout.wrap` has two vectors or `n_ut` is 0
- **`ut`**, **`indoor`**, **`options`**, **`per_cell`** *(optional)* — As in [generate_layout](#generate_layout); an entry or option
  that no family of the sites uses throws
- **`seed`** *(optional)* — Seed >= 0; -1 = `layout.seed` if it is set, else the system random device
- **`ut_pos`** *(optional)* — UTs at given positions in [m], in the coordinates of the Tx nodes, e.g. a line of positions from a
  site. They come first (`UT1`, `UT2`, … in column order), followed by the `n_ut` random UTs; with `n_ut` = 0 there are
  only these. A NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a site or of its wrap images has no
  link and throws; `[3, n_pos]`

### Notes:
- **Cells**: the Voronoi regions of the sites (the Tx nodes of one name, at the position of their first row), with the
  wrap images when `layout.wrap` is set. A site with several sectors is split into wedges by the nearest sector heading
  (±60° around each boresight for three sectors at equal spacing)
- **Drop area**: with two wrap vectors, the wrapped cluster, i.e. the points nearest to image 0 of a site among the
  images 0, $\pm a_1$, $\pm a_2$ and $\pm(a_1 - a_2)$; else `bounds`, which is then required. Given bounds limit the
  drop in both cases
- **Sites without a scenario family** (no scenario, or a conf name): height 1.5 m, no minimum distance unless `ut` entry
  1 gives one, speed 0, no O2I state; their UTs get `indoor` -1, `floor` -1 and `d2d_in` NaN when other UTs have states
- **Sites with `cell` = 0**, e.g. the micro sites of `M.2412_DenseUrban` config 3, form no cells: with `per_cell`, each
  of their Tx nodes adds `n_ut` UTs to the cell that holds its position, and the UTs keep the minimum distance of the
  site's own family (`ut` entry 1 if given) from them. A site closer than twice the minimum distance to another one can
  leave a cell too little room; such a cell throws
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
- A failed call leaves the layout unchanged

### See also:
- [generate_layout](#generate_layout) (layouts from presets, with this drop)
- [generate_track](#generate_track) (tracks for the UTs)

---
<a id="export_rays_qrt"></a>
## export_rays_qrt
Write the rays of a layout with their link gain to a QRT file

Also in: [MATLAB](quadriga_lib_api_mex.md#export_rays_qrt) · [Python](quadriga_lib_api_python.md#export_rays_qrt)

- Stores the rays of the linked pairs with their link gain as CIRs: one origin per site, one destination per terminal
  and one CIR per row of the terminal
- Separates the ray generation from the antennas: [qrt_file_read](#qrt_file_read), [gbsm_rays_from_paths](#gbsm_rays_from_paths) and
  [gbsm_single_link_channel](#gbsm_single_link_channel) turn a CIR into channels for any arrays, orientations and positions, without the GBSM
  chain
- Positions in the file are local (see [QRT file format: precision](formats/qrt.md#qrt-precision)); add the returned shift
  to the positions read back

### Declaration:
```cpp
arma::vec quadriga_lib::export_rays_qrt(
    const std::string &fn,
    const layout &layout,
    const std::vector<std::vector<gbsm_rays>> &rays = {});
```

### Inputs:
- **`fn`** — QRT file, replaced if it exists
- **`layout`** — Layout with links from [init_link_states](#init_link_states): one frequency for the TR methods (`"quadriga"`: 1 to 127),
  Tx nodes with one row and no speed, no wrap-around, each terminal paired with a site and no row of a terminal at a
  site position
- **`rays`** *(optional)* — Rays of all links from [generate_rays](#generate_rays), possibly edited, one object with all frequencies
  per link; omitted = generated for batches of sites with up to 256 links, which bounds the memory; `[n_link][1]`

### Returns:
- Shift of the local coordinates in x and y in [m]; `[2]`

### Notes:
- **Origins and destinations**: an origin at each site, with the orientation of sector 0 (else of the first node of the
  site) and the site name; a destination per terminal with its name and one CIR per row, with the orientation of the
  first node of the terminal (its nodes share their positions)
- **Content of a CIR**: the rays of the link and of the segment that holds the row (scatterers added where missing), the
  link gain and the K-factor ratio of [get_channels_from_rays](#get_channels_from_rays) at the row, [ssf_paths](#ssf_paths) with `"drift"`,
  [qrt_paths_from_scatterers](#qrt_paths_from_scatterers). A CIR read back gives the channel of [get_channels_from_rays](#get_channels_from_rays) (`output = "rays"`,
  `mobility = "drift"`) at the row within float32 accuracy, outside the
  cross-fade ramps between segments
- **Reading back**: [gbsm_rays_from_paths](#gbsm_rays_from_paths) with the method of the links and the `n_interact` of the file as
  `path_type`, then [gbsm_single_link_channel](#gbsm_single_link_channel) with link gain 0 and mobility `"drift"`
- **Point drops with speed**: one CIR; the motion is applied at the evaluation, at the link gain of the drop
- **Pairs**: only the pairs of `layout.pairing` (empty: all) are written; the other CIRs of an origin hold no paths
- **Shift**: the centroid of the site and CIR positions in x and y is subtracted; z is unchanged
- **Limits of the [QRT file format](formats/qrt.md)**: no tap index and no ground permittivity, so a CIR gives rays,
  not the taps of the TR, and moving a ground-reflection ray from a file throws
- The file is written to `fn + ".part"` and renamed at the end; a failed call leaves an existing file unchanged

### See also:
- [generate_rays](#generate_rays), [get_channels_from_rays](#get_channels_from_rays) (the rays and the link gain)
- [qrt_file_read](#qrt_file_read), [gbsm_rays_from_paths](#gbsm_rays_from_paths), [gbsm_single_link_channel](#gbsm_single_link_channel) (evaluation of the file)
- [qrt_paths_from_scatterers](#qrt_paths_from_scatterers) (the stored paths)

---
<a id="generate_layout"></a>
## generate_layout
Network layout from a preset: BS sites and a drop of UTs

Also in: [MATLAB](quadriga_lib_api_mex.md#generate_layout) · [Python](quadriga_lib_api_python.md#generate_layout)

- Creates a standard evaluation layout with the values of its tables: the hexagonal and indoor layouts of 3GPP TR
  38.901, the test environments of ITU-R M.2412 and the road layouts of 3GPP TR 37.885
- The result has the sites `BS1`, `BS2`, ... with one Tx node per sector and the UTs `UT1`, `UT2`, ... as point drops;
  set the antennas next ([set_antenna](#set_antenna)), until then the nodes use the generic antenna
- The other inputs change single values of the preset: an entry of a tuple that is NaN or omitted keeps the value of the
  preset; an entry or option that the preset does not use throws

### Declaration:
```cpp
quadriga_lib::layout quadriga_lib::generate_layout(
    const std::string &type,
    arma::uword n_ut = 0,
    const double_list &center_freq = {},
    const double_list &spacing = {},
    const double_list &grid = {},
    const double_list &area = {},
    const double_list &bs = {},
    const double_list &ut = {},
    const double_list &indoor = {},
    const std::unordered_map<std::string, std::vector<double>> &options = {},
    bool per_cell = true,
    arma::sword seed = -1);
```

### Inputs:
- **`type`** — Preset name, not case sensitive:
  | `type` | Layout |
  | ------ | ------ |
  | `38.901_UMi`, `38.901_UMa`, `38.901_RMa`, `38.901_SMa` | Hexagonal, 19 sites of 3 sectors, ISD 200, 500, 1732, 1299 m, BS height 10, 25, 35, 35 m |
  | `38.901_InH_Open`, `38.901_InH_Mixed` | Hall of 120 × 50 m, 6 × 2 BSs at 20 m spacing, BS height 3 m |
  | `38.901_InF_SL`, `38.901_InF_DH` | Hall of 120 × 60 × 10 m, 6 × 3 BSs at 20 m spacing, BS height 1.5 m (SL), 8 m (DH) |
  | `38.901_InF_DL`, `38.901_InF_SH`, `38.901_InF_HH` | Hall of 300 × 150 × 10 m, 6 × 3 BSs at 50 m spacing, BS height 1.5 m (DL), 8 m (SH, HH) |
  | `M.2412_InH`, `M.2412_DenseUrban`, `M.2412_Rural`, `M.2412_UrbanMacro` | Test environments of Report ITU-R M.2412-0 (see Notes) |
  | `37.885_Urban`, `37.885_Highway` | Roads and vehicles of TR 37.885, no BSs (see Notes) |
- **`n_ut`** *(optional)* — UTs per cell (`per_cell`) or in total, at most 1e7 in total; 0 = no UTs
- **`center_freq`** *(optional)* — Simulation frequencies (bands) in [Hz], finite, positive and strictly ascending,
  stored as `layout.center_freq`; empty: not set
- **`spacing`** *(optional)* — `[d_x, d_y]` in [m], > 0: the ISD of a hexagonal preset (`d_y` not used), the spacing of
  the indoor grid or of the urban road grid
- **`grid`** *(optional)* — `[n_x, n_y, n_sector]`, whole numbers: rings of a hexagonal preset (0 to 50, 0 = one site;
  `n_y` not used) or the size of the indoor grid (1 to 100); sectors per site (1 to 12), with the boresights 30° (indoor
  0°) + k · 360° / `n_sector`
- **`area`** *(optional)* — `[length, width, height]` of the hall or road area along x, y and z in [m], > 0; indoor and
  road presets, the height InF only, the width not for the highway; the BS grid must fit into it
- **`bs`** *(optional)* — `[height, tilt, azimuth offset]` of the BSs in [m], [deg], [deg]: the mechanical tilt
  (positive down) and an offset added to the boresights
- **`ut`** *(optional)* — `[height, min distance, speed, bank, tilt, heading]` of the UTs in [m], [m], [m/s], [deg],
  [deg], [deg]; a value replaces the rule of the preset for all UTs (building UTs get the floor from a given height,
  which must give floor 1000 or less; the speed of the lanes also sets the gaps); min distance (not for roads) and
  speed >= 0
- **`indoor`** *(optional)* — `[indoor ratio, min floors, max floors, floor height]`: share of building UTs in [0, 1]
  (presets with O2I states); range of `N_fl`, whole numbers in [1, 1000] (UMi, UMa, Dense Urban); floor height in [m], >
  0 (UMi, UMa, SMa, Dense Urban)
- **`options`** *(optional)* — One value per key: `p_residential` (SMa), the share of residential buildings in [0, 1];
  `config` (M.2412), `service` (`M.2412_UrbanMacro`), `h_micro` (`M.2412_DenseUrban` config 3) in [m]; `lane_width` in
  [m], `n_lane` (1 to 100), `p_truck` in [0, 1] (TR 37.885); other keys throw
- **`per_cell`** *(optional)* — true: `n_ut` UTs in each cell; false: `n_ut` UTs uniform over all cells; no effect for
  the TR 37.885 presets
- **`seed`** *(optional)* — Seed >= 0; -1 = system random device

### Returns:
- The layout, see [layout](#layout)

### Example:
```cpp
quadriga_lib::layout L = quadriga_lib::generate_layout("38.901_UMa", 10, {3.5e9}, {}, {}, {}, {},
    {NAN, NAN, NAN, 0.0, 90.0}, {}, {}, true, 42);
quadriga_lib::set_antenna(L, "3gpp", {{"panel", {4, 4, 1, 2}}});
```

### Notes:
- **Hexagonal presets** (2 rings, 3 sectors, wrap-around): site $(q, r)$ with
  $\max(\lvert q \rvert, \lvert r \rvert, \lvert q + r \rvert) \le n$ for $n$ rings is at $x = \sqrt{3}\, q d / 2$,
  $y = (q / 2 + r)\, d$ with the ISD $d$, ordered by ring and then by azimuth in (-30°, 330°]. The wrap vectors
  $a_1 = (\sqrt{3}\, n d / 2, \ (3 n / 2 + 1)\, d)$ and $a_2$, $a_1$ turned by 60°, make the cluster tile the plane.
  With the wrap-around, each link uses the copy of its site nearest to the first position of the terminal, kept for the
  whole track, so that the cells at the edge get the interference of a large network (TR 38.901 Table 7.8-1; see the
  Notes of [layout](#layout))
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
  seed, which is stored in `layout.seed`

### See also:
- [drop_terminals](#drop_terminals) (the same drop for any set of Tx nodes)
- [generate_track](#generate_track) (tracks for the UTs)
- [set_antenna](#set_antenna) (antennas of the nodes)
- [layout](#layout) (the members)

---
<a id="generate_rays"></a>
## generate_rays
Rays of the propagation links of a layout (stage 2 of the channel pipeline)

Also in: [MATLAB](quadriga_lib_api_mex.md#generate_rays) · [Python](quadriga_lib_api_python.md#generate_rays)

- Runs the chain of the section "Geometry-based stochastic model" for the chosen links, from the link states of
  [init_link_states](#init_link_states): large-scale parameters, clusters, rays and, on request, the scatterers
- The rays have no antennas; [get_channels_from_rays](#get_channels_from_rays) applies them. Edit the rays in between to study a change of the
  propagation, or pass them to [attach_terminals](#attach_terminals) and [export_rays_qrt](#export_rays_qrt)
- The rays of a link do not depend on the other requested links

### Declaration:
```cpp
std::vector<std::vector<gbsm_rays>> quadriga_lib::generate_rays(
    const layout &layout,
    const uint_list &i_link = {},
    bool scatterers = false);
```

### Inputs:
- **`layout`** — Layout with links from [init_link_states](#init_link_states); throws if a member that determines the links changed since
  then, or if the sizes of its members do not match
- **`i_link`** *(optional)* — Propagation links, 0-based, without repetition; omitted = all (none for links without
  entries); `[n_out]`
- **`scatterers`** *(optional)* — Solve the first- and last-bounce scatterers, needed for the mobility `"drift"`

### Returns:
- Rays per link and frequency, `[n_out][n_freq]` with one frequency each for the TR methods, `[n_out][1]` with all
  frequencies for `"quadriga"`

### Notes:
- **Chain**: [gbsm_init](#gbsm_init) and [gbsm_draw](#gbsm_draw) of the random sets, [path_loss](#path_loss) (for `rnd_he` and the SF standard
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
  `layout.links`; a changed conf uses its hashed seed, an edited `gbsm_seed` is used while the conf is unchanged.
  Building UTs are on the floor of the Rx nodes (else from z) at the distance of the stored O2I inputs, the others on
  floor 0 at 0 m

### See also:
- [init_link_states](#init_link_states) (stage 1), [get_channels_from_rays](#get_channels_from_rays) (stage 3)
- [gbsm_rays](#gbsm_rays) (the ray data)
- [get_link_lsp](#get_link_lsp) (the large-scale parameters the rays are drawn from)

---
<a id="generate_track"></a>
## generate_track
Replace the rows of nodes by a generated track or a point drop, or append a node with one

Also in: [MATLAB](quadriga_lib_api_mex.md#generate_track) · [Python](quadriga_lib_api_python.md#generate_track)

- Gives nodes a straight, circular or street-like track, or makes them point drops with a speed and a direction, the
  short-term mobility of 3GPP TR 38.901
- All nodes with the name of a given node (the sectors of a site, the panels of a terminal) get the same track. It
  starts at the first position of the node and is horizontal at the height of the first row
- The antennas look along the motion, as [set_orientation](#set_orientation) turns them; [sample_track](#sample_track) gives the positions at
  snapshot times
- An empty `i_node` appends a new node at `start` and gives it the track (see Notes)

### Declaration:
```cpp
void quadriga_lib::generate_track(
    quadriga_lib::layout_nodes &nodes,
    const uint_list &i_node,
    const std::string &type,
    double length = 0.0,
    double speed = NAN,
    const double_list &direction = {},
    double spacing = NAN,
    const std::unordered_map<std::string, std::vector<double>> &options = {},
    arma::sword seed = -1,
    const std::string &name = "",
    const double_list &start = {});
```

### Inputs:
- **`nodes`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`), updated in place
- **`i_node`** — Node indices, 0-based; empty: append a new node
- **`type`** — Type of the track, not case sensitive:
  - `point`: a point drop with `speed` and a horizontal `direction`; the rows after the first are removed; `length` is
    not used
  - `linear`: a straight track of `length` (default 1 m) in the start direction
  - `circular`: a closed circle of circumference `length` (default 20π m, radius 10 m); the first and the last point are
    equal
  - `street`: the route of a car through a city grid of straight streets and crossings, of `length` (default 1000 m),
    see Notes
- **`length`** *(optional)* — Length in [m], finite and >= 0; 0 = default of the type
- **`speed`** *(optional)* — Speed in [m/s], finite and >= 0, and > 0 for tracks; NaN = the speed of the first row of
  the node if it is valid (> 0 for a track); without one, `point` gets 0 and the other types throw
- **`direction`** *(optional)* — Start direction (azimuth) in [rad], finite; one value for all nodes, or one per entry
  of `i_node` (nodes of one name need equal values); empty = uniform random in [0, 2π)
- **`spacing`** *(optional)* — Point spacing in [m], > 0; NaN = two points (`linear`), 129 points (`circular`), 1 m
  (`street`)
- **`options`** *(optional)* — Options of `street`, one value each: `street_length_min` = 50, `street_length_mu` = 187,
  `street_length_std` = 83 (all in [m], >= 0; with a std of 0, mu must be >= min and > 0), `curve_radius` = 10 [m],
  `turn_probability` = 0.5 (in [0, 1]); other keys, and these keys for the other types, throw
- **`seed`** *(optional)* — Seed, >= 0 for reproducible draws; -1 = system random device; below -1 throws
- **`name`** *(optional)* — Name of the new node (empty `i_node` only); empty: the next free name
- **`start`** *(optional)* — First position `[x, y, z]` of the new node in [m] (empty `i_node` only); empty: the origin

### Example:
```cpp
quadriga_lib::layout L = quadriga_lib::layout_csv_read("", "rx.csv");
quadriga_lib::generate_track(L.rx, {0}, "street", 500.0, 10.0, {}, NAN, {{"turn_probability", {0.3}}}, 42);
quadriga_lib::generate_track(L.rx, {}, "linear", 100.0, 1.5, {0.0}, NAN, {}, 42, "walker", {10.0, 20.0, 1.5});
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
  oriented along the motion as [set_orientation](#set_orientation) with `force = false`; nodes with `relative = 1` keep the orientation
  of their first row on all rows. `point` keeps the orientation of the node. `scenario`, `indoor`, `floor`, `d2d_in` and
  the extra columns take the values of the first row; `time` is cleared
- **Reproducibility**: a seed >= 0 gives the same track on all platforms. Each name (all its nodes) has its own random
  stream, so the track does not depend on the other nodes or the order in `i_node`
- **Append mode**: with an empty `i_node`, a new node is appended with one row at `start` and the default values (sector
  0, the generic antenna, orientation 0, speed 0, no scenario), and gets the track; a track type therefore needs
  `speed`. Its index is `nodes.n_node() - 1` after the call. The default name is the common prefix of the names before
  their number with the next number (`UT3` after `UT1`, `UT2`), else `N<n>`. `name` or `start` with a non-empty `i_node`
  throws
- A failed call leaves `nodes` unchanged

### See also:
- [sample_track](#sample_track) (snapshots of a track)
- [set_orientation](#set_orientation) (orientation from the motion)
- [layout](#layout) (the members of a node)

---
<a id="get_channels_from_rays"></a>
## get_channels_from_rays
Channel coefficients of a layout from given rays (stage 3 of the channel pipeline)

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_from_rays) · [Python](quadriga_lib_api_python.md#get_channels_from_rays)

- Stage 3 alone, from given rays, e.g. for edited link states or rays; [get_channels_layout](#get_channels_layout) computes the channels
  from the layout in one call. Applies the antennas of the nodes, the motion along their tracks and the link gain to the
  rays of [generate_rays](#generate_rays), and returns one channel per Tx node, Rx node and frequency
- Only the channel links of the given propagation links and of the pairs in `layout.pairing` (empty: all) are computed;
  the sectors of a site share the rays of their propagation link; `i_tx_node` selects one Tx node per terminal
- Tracks with several segments are joined by the cross-fade of [crossfade_segments](#crossfade_segments), over a ramp centred on the
  first row of each new segment

### Declaration:
```cpp
std::vector<channel<double>> quadriga_lib::get_channels_from_rays(
    const layout &layout,
    const std::vector<std::vector<gbsm_rays>> &rays,
    const uint_list &i_link = {},
    const uint_list &i_tx_node = {},
    const double_list &times = {},
    const std::string &output = "taps",
    const std::string &mobility = "auto",
    double overlap = 0.5,
    bool oxygen = false,
    bool use_absolute_delays = false,
    bool link_gain = true,
    arma::umat *chan_ind = nullptr);
```

### Inputs:
- **`layout`** — Layout with links from [init_link_states](#init_link_states); throws if a member that determines the links changed since
  then
- **`rays`** — Rays of the links from [generate_rays](#generate_rays), possibly edited, with the frequencies of the layout;
  `[n_out][1 or n_freq]`
- **`i_link`** *(optional)* — The propagation links of `rays`, 0-based; omitted = all links; `[n_out]`
- **`i_tx_node`** *(optional)* — Tx node of each Rx terminal, 0-based, e.g. from [attach_terminals](#attach_terminals); omitted = all Tx
  nodes; `[n_rx_terminal]`
- **`times`** *(optional)* — Snapshot times in [s], finite, the same for all nodes; omitted = one snapshot per row;
  `[n_snap]`
- **`output`** *(optional)* — `"taps"` or `"rays"`, see [gbsm_single_link_channel](#gbsm_single_link_channel)
- **`mobility`** *(optional)* — `"phase"`, `"drift"` (needs rays with scatterers) or `"auto"` (phase for the TR methods,
  drift for `"quadriga"`)
- **`overlap`** *(optional)* — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centred on the first row of the new segment; 0 = a switch at that row, see [crossfade_segments](#crossfade_segments)
- **`oxygen`** *(optional)* — Oxygen absorption of TR 38.901 clause 7.6.1
- **`use_absolute_delays`** *(optional)* — Include the LOS delay in all delays
- **`link_gain`** *(optional)* — false: the link gain is left out (0 dB), so the coefficients have no path loss, O2I loss
  and shadow fading; the K-factor ratio stays

### Output:
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based; `[3, n_channel]`:
  - row 0: Tx node, the entry of `layout.tx`
  - row 1: Rx node, the entry of `layout.rx`
  - row 2: frequency, the entry of `layout.center_freq`

### Returns:
- Channels, see [gbsm_single_link_channel](#gbsm_single_link_channel); `[n_channel]`

### Notes:
- **Order and names**: Tx node fastest, then Rx node, then frequency; name `<tx>:<sector>_<rx>:<sector>`, without the
  sector where all Tx nodes (or all Rx nodes) have sector 0
- **No link row** in `chan_ind`: a terminal on a track has one propagation link per segment, so one channel can span
  several links, those of its site and terminal in `layout.links`
- **Snapshots** of both ends from [sample_track](#sample_track) over `times`; a node with one snapshot is repeated to the count of
  the other; two tracks without `times` need equal row counts
- **Link gain** per snapshot, $G = -\mathrm{PL} - L_\mathrm{O2I} + 10 \log_{10} \mathrm{SF}$ in dB: the path loss PL of
  [path_loss](#path_loss) with the random environment height `rnd_he` held at the start of the segment, the shadow fading SF and
  the K-factor ratio of [lsp_generate](#lsp_generate) from [gbsm_draw](#gbsm_draw) of the `"lsf"` set at the snapshot, and the O2I loss of
  [o2i_loss](#o2i_loss) for building and car UTs with the model of the link state (the deviation of a building UT at the
  snapshot, that of a car UT at the first row of the terminal for its whole track, TR 38.901 eq. 7.4-4). A link whose
  ends do not move is evaluated once
- **Antennas**: [gbsm_single_link_channel](#gbsm_single_link_channel) with the antenna of each node at the frequency (its band `i_freq` in
  `layout.antenna`, or its only entry for all bands) and the Tx positions moved by the wrap image of the link. Nodes
  without an antenna and antennas that are not evaluated use the generic antenna; an antenna spaced in wavelengths or
  with a `grip` that is not evaluated throws
- **Frequencies**: rays with `n_freq` entries are used as entry `i_freq` (TR methods), rays with one entry at frequency
  `i_freq` (`"quadriga"`)
- **Segments**: the snapshots of a segment are those whose row (see [sample_track](#sample_track)) is in it; each segment also covers
  the snapshots of the preceding one, with its link gain, rays and K-factor ratio referred to its first row. The
  selected segments of a channel link must be consecutive (segments without snapshots are skipped), with increasing
  `times`
- **Relative delays**: in `"phase"` the paths of each segment relative to its own LOS, in `"drift"` relative to the LOS
  at the snapshot
- **Selected Tx nodes**: `i_tx_node` keeps only the channels between the Tx node of each terminal and all its Rx nodes,
  for the whole track (no handover), and combines with `i_link` and `layout.pairing`. A terminal without pairs in a
  non-empty `layout.pairing`, or without a given propagation link to the site of its Tx node, has no channel; a terminal
  with pairs, but none with that site, throws. For several Tx nodes per terminal, call the function once for each with
  the same rays

### See also:
- [generate_rays](#generate_rays) (stage 2)
- [get_channels_layout](#get_channels_layout) (all stages in one call)

---
<a id="get_channels_layout"></a>
## get_channels_layout
Channel coefficients of a layout in one call

Also in: [MATLAB](quadriga_lib_api_mex.md#get_channels_layout) · [Python](quadriga_lib_api_python.md#get_channels_layout)

- Computes the channels in one call from the layout: one channel per Tx node, Rx node and frequency, for the pairs in
  `layout.pairing` (empty: all pairs); `i_tx_node` selects one Tx node per terminal; [get_channels_from_rays](#get_channels_from_rays) is the
  third stage alone, from given rays
- Supports tracks (with times or speeds), point drops that move with their speed, tracks of several segments, joined by
  the cross-fade of [crossfade_segments](#crossfade_segments), and both output forms, `"taps"` and `"rays"`
- Runs the stages [init_link_states](#init_link_states), [generate_rays](#generate_rays) and [get_channels_from_rays](#get_channels_from_rays) with their default settings;
  the results are those of the stages called one by one
- Without link states in `layout.links`, draws them for this call only and leaves the layout unchanged; with link
  states, uses them, also when they were edited

### Declaration:
```cpp
std::vector<channel<double>> quadriga_lib::get_channels_layout(
    const layout &layout,
    const uint_list &i_tx_node = {},
    const double_list &times = {},
    const std::string &output = "taps",
    const std::string &mobility = "auto",
    double overlap = 0.5,
    bool oxygen = false,
    bool link_gain = true,
    const std::string &method = "",
    arma::sword seed = -1,
    const std::vector<std::string> &config_dirs = {},
    arma::umat *chan_ind = nullptr);
```

### Inputs:
- **`layout`** — Layout with `center_freq`; antennas as evaluated in `layout.antenna`, nodes without one use the generic
  antenna (see [get_channels_from_rays](#get_channels_from_rays))
- **`i_tx_node`** *(optional)* — Tx node of each Rx terminal, 0-based, e.g. from [attach_terminals](#attach_terminals); omitted = all Tx
  nodes; `[n_rx_terminal]`
- **`times`** *(optional)* — Snapshot times in [s]; omitted = one snapshot per row; `[n_snap]`
- **`output`** *(optional)* — `"taps"` or `"rays"`
- **`mobility`** *(optional)* — `"phase"`, `"drift"` or `"auto"`
- **`overlap`** *(optional)* — Length of the cross-fade ramp between consecutive segments as a part of the shorter one, in [0, 1],
  centred on the first row of the new segment; 0 = a switch at that row, see [crossfade_segments](#crossfade_segments)
- **`oxygen`** *(optional)* — Oxygen absorption of TR 38.901 clause 7.6.1; it is not part of the link gain, so it stays
  with `link_gain` = false
- **`link_gain`** *(optional)* — false: without the link gain, as in [get_channels_from_rays](#get_channels_from_rays)
- **`method`** *(optional)* — `"38.901"`, `"38.901_MF"`, `"38.901_LB"`, `"38.901_MF_LB"` or `"quadriga"`; omitted = the method of filled links, else
  `"38.901"`; another method than that of filled links throws
- **`seed`** *(optional)* — Master seed for empty links, as in [init_link_states](#init_link_states); with filled links only -1
- **`config_dirs`** *(optional)* — Folders of user conf files for empty links, searched before the shipped folder

### Output:
- **`chan_ind`** *(optional)* — Indices of each channel, 0-based; `[3, n_channel]`:
  - row 0: Tx node, the entry of `layout.tx`
  - row 1: Rx node, the entry of `layout.rx`
  - row 2: frequency, the entry of `layout.center_freq`

### Returns:
- Channels, Tx node fastest, then Rx node, then frequency; `[n_channel]`

### Example:
```cpp
quadriga_lib::layout L = quadriga_lib::generate_layout("38.901_UMa", 1, {3.5e9});
auto channels = quadriga_lib::get_channels_layout(L);
```

### Notes:
- **Memory**: the links are processed in batches of at most 256 propagation links (the segments of a track in one
  batch), so that the rays of one batch bound the memory; the results do not depend on the batches
- **Link states**: `layout.links` holds none when `layout.links.method` is empty, e.g. after `layout.links.reset()`.
  With link states, `seed` and `config_dirs` are not used. A layout without linked pairs gives an empty result
- **Scatterers**: the mobility `"drift"` (also `"auto"` with `"quadriga"`) solves the scatterers
- **Selected Tx nodes**: `i_tx_node` selects the channels as in [get_channels_from_rays](#get_channels_from_rays); rays are generated only for
  the links of each terminal to the site of its Tx node. With `i_tx_node` from [attach_terminals](#attach_terminals), pass the same
  layout with its link states; link states drawn in this call can differ, e.g. with another seed
- **No link row** in `chan_ind`: a terminal on a track has one propagation link per segment, so one channel can span
  several links, those of its site and terminal in `layout.links`

### See also:
- [init_link_states](#init_link_states), [generate_rays](#generate_rays), [get_channels_from_rays](#get_channels_from_rays) (the three stages)
- [generate_layout](#generate_layout) (layouts of the TR scenarios)
- [get_link_lsp](#get_link_lsp) (large-scale parameters of the links; it needs the link states, so call [init_link_states](#init_link_states) first and
  pass that layout to both functions)

---
<a id="get_link_lsp"></a>
## get_link_lsp
Large-scale parameters of the propagation links of a layout, as drawn for their rays

Also in: [MATLAB](quadriga_lib_api_mex.md#get_link_lsp) · [Python](quadriga_lib_api_python.md#get_link_lsp)

- The delay spread, K-factor, shadow fading, angular spreads and cross-polarization ratio that [generate_rays](#generate_rays) draws
  for each link from its conf file before it draws the clusters and rays, without drawing the rays: the output of
  [lsp_generate](#lsp_generate) for the random values ([gbsm_draw](#gbsm_draw), `"lsf"`) and the SF standard deviation ([path_loss](#path_loss)) of each
  link
- The values at the drop: the first row of the segment of the terminal and the site at its wrap image, as in
  [generate_rays](#generate_rays); the values of a link do not depend on the other requested links

### Declaration:
```cpp
arma::cube quadriga_lib::get_link_lsp(
    const layout &layout,
    const uint_list &i_link = {});
```

### Inputs:
- **`layout`** — Layout with links from [init_link_states](#init_link_states); throws if a member that determines the links changed since
  then, or if the sizes of its members do not match
- **`i_link`** *(optional)* — Propagation links, 0-based, without repetition; omitted = all; `[n_out]`

### Returns:
- LSPs per link (in the order of `i_link`) and frequency, the last dimension as in [lsp_generate](#lsp_generate): delay spread DS in
  [s], K-factor KF and shadow fading SF as power ratios, azimuth spreads of departure and arrival ASD, ASA and elevation
  spreads ESD, ESA in [deg], cross-polarization ratio XPR (power ratio); `[n_out, n_freq, 8]`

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
- [get_channels_tr38901](#get_channels_tr38901) (`chan_ind` names the link of each channel)
- [lsp_generate](#lsp_generate) (the model of the values)

---
<a id="init_link_states"></a>
## init_link_states
Draw the discrete state of the propagation links of a layout (stage 1 of the channel pipeline)

Also in: [MATLAB](quadriga_lib_api_mex.md#init_link_states) · [Python](quadriga_lib_api_python.md#init_link_states)

- Draws for each propagation link (one site, one terminal, one segment) the state that the later stages need: the wrap
  image, the scenario and conf file, the LOS and indoor state and the seeds, stored in `layout.links` ([layout_links](#layout_links))
- The states follow from the seeds and the positions, so adding a terminal does not change the states of the others
- `layout.pairing` does not limit the links; it selects at the output of the channel functions

### Declaration:
```cpp
void quadriga_lib::init_link_states(
    layout &layout,
    const std::string &method = "38.901",
    const double_list &o2i_low = {},
    bool pol_variability = false,
    double anchor_freq = 2.0e9,
    double bandwidth = 0.0,
    arma::uword n_ray_max = 100,
    const std::string &sos_preset = "",
    arma::sword seed = -1,
    const std::vector<std::string> &config_dirs = {});
```

### Inputs:
- **`layout`** — Layout, valid, with `center_freq`; `layout.links` and `layout.seed` are written, the rest is unchanged
- **`method`** *(optional)* — `"38.901"`, `"38.901_MF"` (TR 38.901 clause 7.6.5.1), `"38.901_LB"`, `"38.901_MF_LB"`
  (clause 7.6.2.2) or `"quadriga"`, see [ssf_rays](#ssf_rays) and [generate_rays](#generate_rays)
- **`o2i_low`** *(optional)* — Share of the low-loss model among the building UTs of UMa and UMi, in [0, 1]; omitted:
  the share of TR 38.901 Table 7.8-1 (0.5); the other families have one building model; `[1]`
- **`pol_variability`** *(optional)* — Polarization power variability of TR 38.901 clause 7.6.16; TR methods only
- **`anchor_freq`** *(optional)* — Anchor frequency of `"38.901_MF"` and `"38.901_MF_LB"` in [Hz]
- **`bandwidth`** *(optional)* — Bandwidth in [Hz] for the number of rays per cluster of the `_LB` methods; 0: only the
  array size counts
- **`n_ray_max`** *(optional)* — Upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq.
  (7.6-8)), 1 to 1000; other methods only 100
- **`sos_preset`** *(optional)* — SOS preset of the GBSM random sets, see [sos_preset](#sos_preset); omitted: `Exp256` (TR
  methods), `Comb256` (`"quadriga"`)
- **`seed`** *(optional)* — Master seed, >= -1; -1 = `layout.seed`, if that is -1 one draw of the system random device.
  The seed used is written to `layout.seed`
- **`config_dirs`** *(optional)* — Folders of user conf files, searched before the shipped folder

### Notes:
- **Links**: one per site, terminal and segment, for pairs farther apart than 1e-4 m at the first row, terminal-major
  (all sites of terminal 0 first). Co-located pairs have no link; a later segment that starts at the site throws. A
  layout without any pair farther apart gives links without entries, and the later stages return empty results
- **Scenario** of a link: the value of the terminal, else that of the site. A scenario family (e.g. `UMa`) draws the LOS
  and indoor state, a conf name of the family table (e.g. `UMa_NLOS_O2I`, also with the prefix `3GPP_38.901_v19_`) fixes
  them, and any other name is a user conf file, used in either state without O2I loss. A conf that several families list
  (`InH_LOS`, `InF_LOS`) belongs to the family of the site if that lists it, else to the first. Conf files are found
  with [conf_file_list](#conf_file_list), the folders of `config_dirs` first; a conf name of the family table reads the shipped file,
  which a file in `config_dirs` replaces only under its full name (e.g. `3GPP_38.901_v19_UMa_NLOS.conf`)
- **Wrap image** (`layout.links.image`): the lattice image $m a_1 + n a_2$ of the site (`layout.wrap`; one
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
  exact conf name that contradicts a fixed `indoor` throws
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
- **Random values**: [sos_rand](#sos_rand) with the preset `Exp256`; each field has its own seed, hashed from the site seed (else
  the layout seed) and a key of its purpose, site, image and family or conf. `gbsm_seed` is the seed of
  [gbsm_init](#gbsm_init)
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
  `layout.center_freq`, so a frequency inserted below another changes the rays of the higher bands

### See also:
- [layout_links](#layout_links) (the link states)
- [generate_rays](#generate_rays), [get_channels_from_rays](#get_channels_from_rays) (stages 2 and 3)
- [get_channels_layout](#get_channels_layout) (all stages in one call)

---
<a id="layout_csv_read"></a>
## layout_csv_read
Read the Tx and Rx CSV files of a layout

Also in: [MATLAB](quadriga_lib_api_mex.md#layout_csv_read) · [Python](quadriga_lib_api_python.md#layout.csv_read)

- Reads the Tx file and the Rx file of a layout in the [Layout CSV format](formats/layout_csv.md) and returns the
  layout, with angles in rad
- Generates the antennas of the nodes from their antenna columns, unless `eval_antennas` is `false`
- Keeps unknown columns and returns their names, so that a typo in a column name is visible

### Declaration:
```cpp
quadriga_lib::layout quadriga_lib::layout_csv_read(
    const std::string &fn_tx,
    const std::string &fn_rx,
    const double_list &center_freq = {},
    bool eval_antennas = true,
    std::vector<std::string> *extra_tx = nullptr,
    std::vector<std::string> *extra_rx = nullptr);
```

### Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files; "" = no Tx nodes or no Rx nodes
- **`center_freq`** *(optional)* — Simulation frequencies in [Hz], strictly ascending and positive; empty = from the
  files; `[n_freq]`
- **`eval_antennas`** *(optional)* — `true`: generate the antennas; `false`: `antenna` stays empty, `antenna_args` and
  `i_antenna` are kept, and the nodes use the generic antenna until `layout.eval_antennas()` is called, except `ula`
  and `3GPP` arrays and antennas with a `grip`, which the channel functions and [attach_terminals](#attach_terminals) reject

### Outputs:
- **`extra_tx`**, **`extra_rx`** *(optional)* — Names of the unknown columns of the Tx and Rx file, in file order;
  written only if the call succeeds

### Returns:
- `quadriga_lib::layout` — The layout; `name` and `links` are empty

### Notes:
- **Errors**: a violation of the format and a layout that is not valid ([layout](#layout)) throw `std::runtime_error` with
  the file name, the line and the column (see [Reading](formats/layout_csv.md#layout-csv-reading)); with `eval_antennas`, so do
  a line that [generate_antenna](#generate_antenna) rejects, a QDANT file that cannot be read, and an array spaced in wavelengths or an
  antenna with a `grip` in a layout without frequencies
- **Antennas**: equal descriptions share one entry of the antenna lists, Tx nodes first; a relative `qdant_file` is
  stored as a normalised absolute path
- **Memory**: large arrays on the default 1° grid need much memory ([Antennas](formats/layout_csv.md#layout-csv-antennas)); give
  a `res` column or read with `eval_antennas = false`

### See also:
- [layout_csv_write](#layout_csv_write) (stores a layout)
- [layout](#layout) (the returned class)
- [generate_antenna](#generate_antenna) (the antenna types and arguments of the antenna columns)

---
<a id="layout_csv_write"></a>
## layout_csv_write
Write a layout to the Tx and Rx CSV files

Also in: [MATLAB](quadriga_lib_api_mex.md#layout_csv_write) · [Python](quadriga_lib_api_python.md#layout.csv_write)

- Writes the Tx nodes to the Tx file and the Rx nodes to the Rx file in the
  [Layout CSV format](formats/layout_csv.md); reading the files back gives the same layout within the written digits
  (9 significant digits, positions 1 µm, times 1 ns), except for `name` and `links`, which are not stored
- Antennas without a description, e.g. a measured array set with the array form of [set_antenna](#set_antenna), are written to QDANT
  files next to the CSV file
- A failed call leaves the existing files unchanged

### Declaration:
```cpp
void quadriga_lib::layout_csv_write(
    const std::string &fn_tx,
    const std::string &fn_rx,
    const quadriga_lib::layout &layout,
    bool compact = true);
```

### Inputs:
- **`fn_tx`**, **`fn_rx`** — Tx and Rx CSV files; "" = not written; different files (also if the paths are spelled
  differently)
- **`layout`** — Layout; must be valid ([layout](#layout))
- **`compact`** *(optional)* — `true`: cells that the reader fills in are left empty; `false`: every cell is written

### Notes:
- **Rules of the writer**: the columns written, the number format, the compact form, the names of the QDANT files and
  what cannot be written are described in [Writing](formats/layout_csv.md#layout-csv-writing)
- **QDANT files**: one file `<stem>_<k>.qdant` per antenna without description, with one entry per band. Files of this
  name pattern next to a written CSV file that the new files do not refer to are deleted. The arrays must be evaluated:
  a layout whose `antenna` does not hold them throws. An antenna set from a QDANT file ([set_antenna](#set_antenna)) is written as a
  reference to its file, not exported

### See also:
- [layout_csv_read](#layout_csv_read) (reads a layout)
- [layout](#layout) (the class that is written)

---
<a id="sample_track"></a>
## sample_track
Positions and orientations of a node at snapshot times

Also in: [MATLAB](quadriga_lib_api_mex.md#sample_track) · [Python](quadriga_lib_api_python.md#sample_track)

- Returns the position and the orientation of one node at each snapshot time, for point drops and tracks;
  [get_channels_from_rays](#get_channels_from_rays) samples both ends of each link this way
- Without `times`, each row of the node is one snapshot
- The orientation includes the rotation of mounted antennas (`relative = 1`), so it is the orientation in the GCS

### Declaration:
```cpp
void quadriga_lib::sample_track(
    const quadriga_lib::layout_nodes &nodes,
    arma::uword i_node,
    const double_list &times,
    arma::mat &pos,
    arma::mat &orientation,
    arma::uvec *i_row = nullptr);
```

### Inputs:
- **`nodes`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`)
- **`i_node`** — Node index, 0-based
- **`times`** — Snapshot times in [s], finite; `[n_snap]`; empty = one snapshot per row

### Outputs:
- **`pos`** — Positions in [m]; `[3, n_snap]`
- **`orientation`** — Orientations (bank, tilt, heading) in [rad] in the GCS, including the mounting rotation;
  `[3, n_snap]`
- **`i_row`** *(optional)* — Row at or before each snapshot, 0-based, index into the arrays of `nodes` (not into the
  rows of the node); `[n_snap]`

### Example:
```cpp
quadriga_lib::layout L = quadriga_lib::layout_csv_read("tx.csv", "rx.csv");
arma::mat pos, ori;
quadriga_lib::sample_track(L.rx, 0, arma::linspace(0.0, 1.0, 11), pos, ori);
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
  time. The times in `times` need not increase. A track with neither `time` nor a speed throws if `times` is given; a
  moving step with speed 0 throws
- **Mounted antennas** (`relative = 1`): the orientation is relative to the direction of motion, and the output is
  $R_\mathrm{motion} R_\mathrm{orientation}$, with bank 0 in $R_\mathrm{motion}$. For a point drop, the motion is its
  direction, which must be given. For a track, it is the direction of the step from the row at or before the snapshot to
  the next row (the last step repeated at the end); a step of zero length takes the previous direction, at the start the
  next one that exists. The stored orientation is interpolated first, then rotated by the motion
- **Checks**: members of `nodes` with sizes that do not fit, and a `direction` on a track, throw
  `std::invalid_argument`; the other rules of [layout](#layout) are not checked

### See also:
- [generate_track](#generate_track) (creates tracks)
- [set_orientation](#set_orientation) (orientation from the motion)
- [layout](#layout) (the members of a node)

---
<a id="set_antenna"></a>
## set_antenna
Set the antenna of layout nodes from the arguments of generate_antenna, a QDANT file, an array, or by index

Also in: [MATLAB](quadriga_lib_api_mex.md#set_antenna) · [Python](quadriga_lib_api_python.md#set_antenna)

- Sets the antenna of Tx nodes or Rx nodes from the arguments of [generate_antenna](#generate_antenna) or from an entry of a QDANT file
  (first form), from an array (second form), e.g. a measured pattern read with [qdant_read](#qdant_read), or to antennas that the
  layout already has, by their index (third form)
- Without `center_freq`, the antenna applies to all bands; with `center_freq`, it is the antenna of that band
- The first form stores an antenna description, which [layout_csv_write](#layout_csv_write) writes as antenna columns (a QDANT file as a
  reference, without a copy); the second form stores the array, which the writer exports to a QDANT file

### Declarations:
```cpp
void quadriga_lib::set_antenna(
    quadriga_lib::layout &layout,
    const std::string &type,
    const std::unordered_map<std::string, arma::mat> &args = {},
    bool rx = false,
    const uint_list &i_node = {},
    double center_freq = NAN,
    bool evaluate = true);

void quadriga_lib::set_antenna(
    quadriga_lib::layout &layout,
    const arrayant<double> &array,
    bool rx = false,
    const uint_list &i_node = {},
    double center_freq = NAN);

void quadriga_lib::set_antenna(
    quadriga_lib::layout &layout,
    const uint_list &i_antenna,
    bool rx = false,
    const uint_list &i_node = {},
    double center_freq = NAN);
```

### Inputs:
- **`layout`** — Layout, updated in place; its antenna lists must fit its nodes and frequencies
- **`type`** — Antenna type of [generate_antenna](#generate_antenna), e.g. `3GPP`, `dipole`; a QDANT file, i.e. a name ending in `.qdant`
  (any case), absolute or relative to the current folder; or `none` (no antenna, for all bands, without `args`)
- **`args`** *(optional)* — Arguments of [generate_antenna](#generate_antenna) by name, with the meaning given there: `res`,
  `center_freq`, `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `device_size`, `locations`, `grip` as
  numbers, vectors or matrices in the shapes given there (`steer`: one matrix for all panels), `apply_weights` as
  0 or 1; a name that the type does not use throws; `pattern` is not available (an array built with it is set with the
  second form); `center_freq` here is the same as the argument. For a QDANT file only `id`, the 1-based entry of the
  file (default 1)
- **`array`** — Valid single-frequency array
- **`i_antenna`** — Antenna entries of the layout, 1-based as `i_antenna` of the nodes, 0 = generic antenna; one value
  for all picked nodes or one per node in the order of `i_node`; empty: 0
- **`rx`** *(optional)* — `false`: set the antenna of Tx nodes (`layout.tx`); `true`: of Rx nodes (`layout.rx`)
- **`i_node`** *(optional)* — Indices of the Tx nodes or Rx nodes chosen by `rx`, 0-based; empty: all of them
- **`center_freq`** *(optional)* — Band in [Hz], positive; NaN: one antenna for all bands. Third form: a band of the
  layout, which the nodes take from the given entries
- **`evaluate`** *(optional)* — `true`: generate all antennas of the layout that are not evaluated yet; `false`: none,
  the nodes of new antennas use the generic antenna until `layout.eval_antennas()` is called, except `ula` and `3GPP`
  arrays and antennas with a `grip`, which the channel functions and [attach_terminals](#attach_terminals) reject

### Example:
```cpp
quadriga_lib::layout L = quadriga_lib::layout_csv_read("tx.csv", "rx.csv");
quadriga_lib::set_antenna(L, "3GPP", {{"panel", {4, 4, 1, 2}}, {"pol", {3}}}, false, {}, 3.5e9);
quadriga_lib::set_antenna(L, "measured/handset.qdant", {{"id", {2}}}, true);
quadriga_lib::set_antenna(L, quadriga_lib::qdant_read<double>("handset.qdant")[0], true);
quadriga_lib::set_antenna(L, arma::uvec{2}, true, {0, 1});
```

### Notes:
- **Bands**: with `center_freq`, only that band of the antenna of the nodes is set. A frequency that is not in
  `layout.center_freq` is added; the other bands of the nodes keep their antenna (nodes on the generic antenna keep it
  as an `xpol` line), and nodes that shared the old entry keep it. Until all bands of a node are set,
  `layout.is_valid()` reports it
- **Bands set one by one**: such a node keeps one line per band, also when the lines are equal, so a band added later is
  reported as not set for it. In a layout with one band, the line of a node set for that band also covers bands added
  later
- **Antenna lists**: after the call, equal descriptions share one entry, entries are numbered in order of first use (Tx
  nodes first), and entries that no node uses are removed, so `i_antenna` of other nodes can change
- **Deferred evaluation**: an array spaced in wavelengths (`ula`, `3GPP` with several element positions) or an antenna
  with a `grip` in a layout without frequencies is generated only when a frequency is set; until then, the channel
  functions and [attach_terminals](#attach_terminals) reject its nodes. An antenna with a `grip` has one array per band, also when its
  elements are co-located
- **QDANT file**: stored as a normalised absolute path; [layout_csv_write](#layout_csv_write) writes it relative to the CSV file. The
  array is used as stored, not rescaled to the frequency of a band. A missing or unreadable file throws
  `std::runtime_error`; without evaluation, an entry that the file does not have throws when the antennas are evaluated
- **Index form**: with `center_freq`, that band of the antenna of each node becomes the band of its entry, copied as in
  the other forms; the generic antenna (0) applies to all bands only. A node listed twice in `i_node` with different
  entries throws. In C++, a brace list such as `{2}` also builds a `std::string` and makes the call ambiguous, and so
  does a literal `0` or `{}` with only two arguments; pass a number, a variable, an `arma::uvec` or a `uint_list`, e.g.
  `uint_list(0)` or `arma::uvec{0}` to reset nodes to the generic antenna
- A failed call leaves the layout unchanged
- **Grips** (TR 38.901 clause 7.6.14.2): [set_grip](#set_grip) draws them for the terminals of a layout and sets their
  orientations; `grip` in `args` gives the chosen nodes one grip

### See also:
- [generate_antenna](#generate_antenna) (the meaning of the arguments)
- [set_grip](#set_grip) (draws UT grips)
- [qdant_read](#qdant_read) (reads the entries of a QDANT file)
- [layout](#layout) (the antenna lists and the member function `eval_antennas`)
- [layout_csv_write](#layout_csv_write) (writes the lines and exports the arrays)

---
<a id="set_grip"></a>
## set_grip
Draw a grip for each terminal of a layout and set its 3GPP-UT antenna and orientation

Also in: [MATLAB](quadriga_lib_api_mex.md#set_grip) · [Python](quadriga_lib_api_python.md#set_grip)

- Draws one of the grips of TR 38.901 clause 7.6.14.2 for each terminal (the Rx nodes of one name): none, one hand,
  dual hand, or head and one hand. The antenna of its nodes becomes a `3GPP-UT` handheld with the loss of that grip
  ([generate_antenna](#generate_antenna)), and optionally its tilt and bank become those that the TR assumes for the grip
- One antenna line for all bands: all bands of a terminal have the same grip, each band the losses of its frequency
- Returns the grip of each Rx node

### Declaration:
```cpp
arma::uvec quadriga_lib::set_grip(
    quadriga_lib::layout &layout,
    const std::unordered_map<std::string, arma::mat> &args = {},
    const uint_list &i_node = {},
    const double_list &share = {},
    bool orientation = true,
    arma::sword seed = -1);
```

### Inputs:
- **`layout`** — Layout, updated in place
- **`args`** *(optional)* — Arguments of the `3GPP-UT` antenna by name, as in [set_antenna](#set_antenna), e.g.
  `{{"locations", {1, 7, 3, 5}}}`; without `grip` and `center_freq`
- **`i_node`** *(optional)* — Rx node indices, 0-based; all nodes with the name of a given node are set; empty: all
- **`share`** *(optional)* — Weights of no grip, one hand, dual hand, and head and one hand, 4 values >= 0 with a
  positive sum, normalised; empty: 0.1, 0.522, 0.261, 0.117 (Table 7.6.14.2-1: 90 % with a grip, of these 58 %, 29 %,
  13 %); e.g. `{0, 0, 1, 0}` gives all terminals the dual-hand grip
- **`orientation`** *(optional)* — `true`: tilt and bank of the grip on all rows of the nodes, heading kept;
  `false`: orientations unchanged
- **`seed`** *(optional)* — Seed >= 0; -1 = `layout.seed` if it is set, else the system random device

### Output:
- **`grip`** — Grip of each Rx node, 0 = none, 1 = one hand, 2 = dual hand, 3 = head and one hand, `[n_rx_node]`;
  nodes that the call does not set report the grip of their antenna line (of the first band), 0 if it has none

### Example:
```cpp
// UT side spatial non-stationarity of TR 38.901 Table 7.8-6C, config A
auto layout = quadriga_lib::generate_layout("38.901_UMi", 10, {7e9}, {}, {}, {}, {}, {}, {}, {}, true, 1);
arma::uvec grip = quadriga_lib::set_grip(layout, {{"locations", {1, 7, 3, 5}}});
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
  throw (the message names the input `grip` of generate_antenna); grip 0 has no loss and works at any frequency. In a layout
  without frequencies, the antennas are generated when a frequency is set
- **Device**: the losses belong to the handheld of clause 7.3 (15 cm × 7 cm); another `device_size` keeps the losses of
  each location
- Replaces the antennas of the chosen terminals. Antennas and orientations are not part of the link states: call it
  before [attach_terminals](#attach_terminals) with rule `rsrp` and before the channel stage; existing `layout.links` stay valid
- **Order**: [generate_track](#generate_track) and [set_orientation](#set_orientation) reset tilt and bank, so call set_grip after them; like
  [set_antenna](#set_antenna), it also generates the other antennas of the layout that are not evaluated yet
- A failed call leaves the layout unchanged

### See also:
- [generate_antenna](#generate_antenna) (the grip losses)
- [set_antenna](#set_antenna) (sets one antenna, also with a fixed grip)
- [set_orientation](#set_orientation) (orientation from the motion)

---
<a id="set_orientation"></a>
## set_orientation
Set the orientation of nodes from their motion, or to a given value

Also in: [MATLAB](quadriga_lib_api_mex.md#set_orientation) · [Python](quadriga_lib_api_python.md#set_orientation)

- Turns the antennas of tracks along their motion, e.g. for a UT held in the direction of travel, or sets all rows of
  the nodes to a fixed orientation
- `force = false`: tracks get bank 0 and the tilt and heading of the steps between their rows, plus `orientation` as an
  offset; point drops keep their orientation plus the offset
- `force = true`: every row of the nodes gets exactly `orientation`

### Declaration:
```cpp
void quadriga_lib::set_orientation(
    quadriga_lib::layout_nodes &nodes,
    const double_list &orientation = {},
    const uint_list &i_node = {},
    bool force = false);
```

### Inputs:
- **`nodes`** — The Tx nodes or the Rx nodes of a layout (`layout.tx` or `layout.rx`), updated in place
- **`orientation`** *(optional)* — Bank, tilt, heading in [rad], 3 finite values; empty = 0
- **`i_node`** *(optional)* — Node indices, 0-based; empty = all nodes
- **`force`** *(optional)* — `false`: orientation from the motion of tracks, plus `orientation` as offset; `true`:
  `orientation` on all rows

### Example:
```cpp
quadriga_lib::layout L = quadriga_lib::layout_csv_read("tx.csv", "rx.csv");
quadriga_lib::set_orientation(L.rx);                                  // The antennas look along the motion
quadriga_lib::set_orientation(L.rx, {0.0, 0.0, 0.5});                 // The same, turned by 0.5 rad
```

### Notes:
- **Tracks** (`force = false`): forward differences between the rows, the last step repeated, or for a closed track the
  step to the first row, as `qd_track.calc_orientation` of the NG library does; the angles are wrapped to [-π, π]. A
  step of zero length keeps the previous orientation, at the start the next one that exists. A vertical step has the
  tilt -90° (up) or 90° (down) and keeps the previous heading (a deliberate deviation from NG, where it is 0). A rising
  track has a negative tilt; a track that does not move keeps its orientation (plus the offset)
- **Point drops** (`force = false`): without an offset, the orientation is not touched; random orientations are not
  generated here
- **Mounted antennas**: `force = false` leaves nodes with `relative = 1` unchanged, offset included, since their
  orientation is relative to the motion, which [sample_track](#sample_track) applies at each snapshot; `force = true` sets them too
- A failed call leaves `nodes` unchanged

### See also:
- [generate_track](#generate_track) (creates tracks with this orientation)
- [sample_track](#sample_track) (applies the motion to mounted antennas)

---

<a id="sec-site-specific-simulation-tools"></a>
# Site-specific simulation tools

---
<a id="path"></a>
## path
Class for one propagation path: interaction points, transfer coefficients and interaction types

Not in: MATLAB, Python

- Holds one path from an origin to a destination through up to 255 interaction points (segments); the origin and the
  destination themselves are not stored
- Per frequency (1 to 127) one transfer coefficient: in EM mode the polarization transfer matrix (8 floats, Glossary
  "Polarization"), in scalar mode (e.g. acoustic) one complex pressure coefficient (2 floats); per interaction point
  one interaction type code ([ray_state_update](#ray_state_update) lists the codes)
- Compact for large path sets: the 56-byte object holds the counters, the first 2 type codes and the coefficients of
  frequency 0 (scalar mode: frequencies 0 to 3); a buffer on the heap holds the points and the other coefficients and
  codes
- The ray tracer ([ray_progress](#ray_progress)) builds paths, [qrt_file_append](#qrt_file_append) stores them in QRT files and
  [qrt_file_read_raw](#qrt_file_read_raw) reads them back
- Copyable and movable; a moved-from object has 0 points, 1 frequency and EM mode

### Attributes:
| Attribute | Size | Description |
| --------- | ---- | ----------- |
| `unsigned i_cir` | scalar | CIR index: the CIR the path belongs to |
| `uint8_t n_ref` | scalar | Number of reflections |
| `uint8_t n_tra` | scalar | Number of transmissions (refractions) |
| `uint8_t n_sub` | scalar | Number of subdivisions |
| `uint8_t n_sct` | scalar | Number of scattering events |

### Member functions:
| Function | Description |
| -------- | ----------- |
| `path()` | EM path without points, 1 frequency |
| `path(segments, frequencies, scalar)` | Path as set by `.init()` |
| `.init(segments = 0, frequencies = 1, scalar = false)` | Resets the path: `segments` points at (0, 0, 0) (at most 255), `frequencies` coefficients (1 to 127) of value one (identity matrix in EM mode), type codes, counters, `i_cir` and length 0 |
| `.free()` | Releases the buffer: 0 points, 1 frequency, EM mode; the other members keep their values |
| `.n_seg()`, `.n_freq()`, `.is_scalar()` | Number of points, number of frequencies, `true` in scalar mode |
| `.coord(seg = 0)` | Pointer to `[x, y, z]` of point `seg` in m (0-based, below `n_seg()`) |
| `operator()(i)` | Coordinate `i` (0 = x, 1 = y, 2 = z) of the last point; NaN for a path without points or `i` > 2 |
| `.polmat(i_freq = 0)` | Pointer to the coefficients of frequency `i_freq` (0-based, below `n_freq()`): 8 floats (EM, column-major, real and imaginary parts interleaved) or 2 (scalar) |
| `.length()`, `.set_length(len)` | Stored length in m, from the origin to the last point |
| `.interaction_type_codes()` | Type codes, one per point; `std::vector<uint8_t>` |
| `.set_interaction_type_codes(codes)` | Sets the type codes; `n_seg()` codes |
| `.calc_length()`, `.calc_gain()`, `.polmat_update()`, `.duplicate()`, `.extend()` | See below |

### Function 'calc_length':
Length of the path from the origin through the interaction points to the destination `D`

```cpp
float calc_length(float Dx, float Dy, float Dz) const;
float calc_length(float Dx, float Dy, float Dz, float Ox, float Oy, float Oz);
float calc_length(const float *D, const float *O = nullptr);
```
- Without the origin `O`: the stored length plus the distance from the last point to `D`; NaN for a path without
  points
- With `O`: computes all legs from `O`, stores the length from `O` to the last point and returns the total; for a
  path without points the distance from `O` to `D`
- `D`, `O`: positions `[x, y, z]` in m

### Function 'calc_gain':
Power gain of the path at one frequency

```cpp
float calc_gain(float freq = 0.0f, size_t i_freq = 0, float len = 0.0f) const;
```
- The coefficient power $P$: in EM mode the larger column power of the matrix, in scalar mode $\lvert c \rvert^2$. A
  path whose coefficients hold NaN or whose column powers sum to less than the smallest normal float gets 0, so that it
  can be pruned
- With `freq` > 0 and a length $d$ > 0, the free-space loss is applied: $P \, (\lambda / (4 \pi d))^2$ with
  $\lambda = c / f$ in EM mode, $P / d^2$ in scalar mode (the value of `freq` is not used there)
- `freq` in Hz; `i_freq` frequency index, 0-based, below `n_freq()`; `len` in m: > 0 replaces the stored length as
  $d$

### Function 'polmat_update':
Apply an interaction to the coefficients of one frequency and return the new gain

```cpp
float polmat_update(const float *coeff_update = nullptr, float gain_update = 1.0f, size_t i_freq = 0,
                    float freq = 0.0f, float len = 0.0f);
```
- Left-multiplies the coefficients $M$ of frequency `i_freq` by the interaction $U$ and scales them by the amplitude
  of the power gain $g$: $M \leftarrow \sqrt{\lvert g \rvert} \, U M$
- `coeff_update`: $U$, 8 floats (EM) or 2 (scalar), not overlapping the coefficients of the path; `nullptr` = no
  multiplication. `gain_update`: $g$; 1 = no scaling
- Returns `calc_gain(freq, i_freq, len)` of the new coefficients; with path loss after the last `extend`, when the
  stored length is final

### Function 'duplicate':
Copy the path into another object

```cpp
float duplicate(path &target) const;
```
- `target` (not the path itself) gets an independent copy; returns the stored length

### Function 'extend':
Copy the path with one more interaction point into another object

```cpp
float extend(path &target, float x, float y, float z, uint8_t type = 0) const;
```
- `target` (not the path itself) gets a copy with the point `[x, y, z]` in m and its type code `type` appended; the
  counters are copied unchanged, the caller updates them
- The stored length grows by the distance from the last point to the new one; the first point adds nothing, since the
  origin is not stored (`calc_length` with the origin or `set_length` sets it)
- Returns the new stored length; a path with 255 points throws `std::runtime_error`

---
<a id="calc_diffraction_gain"></a>
## calc_diffraction_gain
Calculate diffraction gain for multiple TX-RX pairs using a 3D triangular mesh

Also in: [MATLAB](quadriga_lib_api_mex.md#calc_diffraction_gain) · [Python](quadriga_lib_api_python.md#calc_diffraction_gain)

- Estimates diffraction gain by evaluating Fresnel ellipsoid obstruction; each TX-RX path is divided into `n_path` elliptic-arc paths (controlled by `lod`), each approximated by `n_seg` line segments
- Segment attenuation is combined via weighted summation calibrated to 2D UTD coefficients, generalized to arbitrary 3D shapes
- Optional sub-mesh indexing (see [triangle_mesh_segmentation](#triangle_mesh_segmentation)) accelerates computation by skipping triangles whose bounding box does not intersect the TX-RX path

### Declaration:
```cpp
void calc_diffraction_gain(
    const arma::Mat<dtype> &orig,
    const arma::Mat<dtype> &dest,
    const arma::Mat<dtype> &mesh,
    const arma::uvec &mtl_ind,
    const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop,
    double center_freq,
    int lod = 2,
    arma::Col<dtype> *gain = nullptr,
    arma::Mat<dtype> *polmat = nullptr,
    arma::Cube<dtype> *coord = nullptr,
    int verbose = 0,
    const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),
    int use_kernel = 0,
    int gpu_id = 0,
    bool scalar_mode = false,
    double thin_slab_threshold = 0.0,
    bool apply_fspl = false,
    bool apply_phase = false);
```

### Inputs:
- **`orig`** — TX positions; `[n_pos, 3]`
- **`dest`** — RX positions; `[n_pos, 3]`
- **`mesh`** — Triangle vertices, each row `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `[n_mesh, 9]`
- **`mtl_ind`** — 1-based material index per face, 0 = no material (the `csv_ind` output of [obj_file_read](#obj_file_read)); `[n_mesh]`
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read)); each value has length `n_mtl`
- **`center_freq`** — Center frequency in [Hz]; in scalar mode the acoustic frequency
- **`lod`** *(optional)* — Level of detail (0–7), controls `n_path` and `n_seg`; 0 = direct ray only (`n_path = 1`, `n_seg = 1`);
  1–7 as in the table of [generate_diffraction_paths](#generate_diffraction_paths)
- **`verbose`** *(optional)* — Verbosity level
- **`sub_mesh_ind`** *(optional)* — 0-based sub-mesh index for acceleration; see [triangle_mesh_segmentation](#triangle_mesh_segmentation); `[n_sub]`
- **`use_kernel`** *(optional)* — Kernel selection: 0 = auto, 1 = GENERIC, 2 = AVX2, 3 = CUDA; error if unavailable; auto as in [ray_triangle_intersect](#ray_triangle_intersect)
- **`gpu_id`** *(optional)* — CUDA device ID; ignored for non-CUDA kernels
- **`scalar_mode`** *(optional)* — If `true`, uses scalar transmission (TE-only reflection coefficient,
  energy-conservation transmission) instead of EM TE/TM averaging. Default `false` (EM mode). Selects
  interaction type passed to [ray_mesh_interact](#ray_mesh_interact) (4 vs. 1).
- **`thin_slab_threshold`** *(optional)* — Thin-slab (Fabry-Pérot) resolve threshold on the round-trip in-slab amplitude `ρ`: a series is summed where `ρ ≥ eps`; 0 = resolve always (default); `eps ≥ 1` re-emits every series whose `ρ` is below one, and a round trip at or above one is always summed; see [ray_state_update](#ray_state_update)
- **`apply_fspl`** *(optional)* — If `true`, folds the geometric spreading loss into `gain`, so that `gain` becomes an
  absolute propagation gain instead of a value relative to FSPL. Default `false`. The reference distance is
  the direct TX-RX distance, matching the `path_length` definition used by [qrt_file_read](#qrt_file_read) for a transmission-only 
  path. In EM mode the loss is `32.45 + 20·log10(f_GHz) + 20·log10(d_m)` [dB]; in scalar mode it is 
  `20·log10(d_m) + α(f)·d_m` [dB], with `α` from ISO 9613-1 at T = 20 °C, RH = 50 %, p = 1 atm, evaluated at
  `center_freq`.
- **`apply_phase`** *(optional)* — If `true`, multiplies `polmat` by the propagation phase term `exp(-j·2π·d/λ)`, using the
  same direct TX-RX distance `d`. Default `false`. The wavelength is `λ = c / center_freq` with the speed
  of light (EM) or the speed of sound, 343 m/s (scalar mode). Since the term has unit
  magnitude, `polmat` stays normalized. This is the phase contribution that
  [get_channels_spherical](#get_channels_spherical) would otherwise add from `path_length`; enabling it here gives the complete
  omni-radiator coefficient without running the channel generator.

### Outputs:
- **`gain`** *(optional)* — Diffraction gain per TX-RX pair, linear power scale; `[n_pos]`. Relative to FSPL by default,
  i.e. bounded by 0 and 1; absolute propagation gain when `apply_fspl = true`.
- **`polmat`** *(optional)* — Normalized polarization transfer matrix: the amplitude carries no path gain (max column
  power is 1), only the relative polarization coupling and phase. The `gain` output holds the power.
  For EM mode: interleaved complex, col-major `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]` with labels `<rx><tx>`:
  rows 0-1 = (V rx, V tx), rows 2-3 = (H rx, V tx), rows 4-5 = (V rx, H tx), rows 6-7 = (H rx, H tx), the row order
  of `polmat` in [get_channels_spherical](#get_channels_spherical); `[8, n_pos]`;
  For scalar mode: scalar pressure coefficient `[Re Im]`; `[2, n_pos]`.
  With `apply_phase = true`, the propagation phase `exp(-j·2π·d/λ)` is applied on top; the normalization
  is unaffected because that term has unit magnitude.
- **`coord`** *(optional)* — Diffracted path coordinates excluding endpoints; `[3, n_seg-1, n_pos]` with `n_seg` from `lod`
  (e.g. `[3, 2, n_pos]` for lod 2, `[3, 9, n_pos]` for lod 7, `[3, 0, n_pos]` for lod 0)

### See also:
- [generate_diffraction_paths](#generate_diffraction_paths) (controls path/segment count via `lod`)
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (generates `sub_mesh_ind`)
- [obj_file_read](#obj_file_read) (defines mtl_prop format)
- [ray_mesh_interact](#ray_mesh_interact) (used for media interactions)
- [qrt_file_read](#qrt_file_read) (same path-loss model, used by `apply_fspl`)
- [get_channels_spherical](#get_channels_spherical) (applies the same propagation phase as `apply_phase`)

---
<a id="colormap"></a>
## colormap
Generate a colormap matrix with RGB values

Not in: MATLAB, Python

- Returns a `[64, 3]` or `[256, 3]` matrix of unsigned char RGB values (range 0–255)
- Available maps: `"jet"`, `"parula"`, `"winter"`, `"hot"`, `"turbo"`, `"copper"`, `"spring"`, `"cool"`, `"gray"`, `"autumn"`, `"summer"`

### Declaration:
```cpp
arma::uchar_mat quadriga_lib::colormap(const std::string &map, bool high_res = false);
```

### Inputs:
- **`map`** — Name of the colormap
- **`high_res`** *(optional)* — If true, returns 256 rows instead of 64

### Returns:
- RGB colormap matrix; `[64, 3]` or `[256, 3]`

---
<a id="combine_irs_coord"></a>
## combine_irs_coord
Combine path interaction coordinates for IRS-assisted TX → RX channels

Not in: MATLAB, Python

- Merges two propagation segments (TX → IRS and IRS → RX) into complete path interaction coordinate sequences
- Interaction coordinates use a compressed format: `n_interact` counts interactions per path, `interact_coord` stores all coordinates sequentially in path order
- Each combined path appends segment 1 coordinates (optionally reversed) then the IRS position then segment 2 coordinates (optionally reversed); reversing affects coordinate order only, not endpoint positions
- Output contains at most `n_path_1 × n_path_2` paths; `active_path` (typically the `active_path_out` output of [get_channels_irs](#get_channels_irs)) reduces this to active combinations only
- Typically used after [get_channels_irs](#get_channels_irs) to produce interaction data for path visualization (e.g. in Blender) via [coord2path](#coord2path)

### Declaration:
```cpp
void quadriga_lib::combine_irs_coord(
    const double_mat &irs_pos,
    const arma::u32_vec &n_interact_1,
    const arma::Mat<dtype> &interact_coord_1,
    const arma::u32_vec &n_interact_2,
    const arma::Mat<dtype> &interact_coord_2,
    arma::u32_vec &n_interact,
    arma::Mat<dtype> &interact_coord,
    bool reverse_segment_1 = false,
    bool reverse_segment_2 = false,
    const std::vector<bool> &active_path = std::vector<bool>());
```

### Inputs:
- **`irs_pos`** — IRS position in Cartesian coordinates; `[3, 1]` or `[1, 3]`
- **`n_interact_1`** — Number of interaction points per path for segment 1 (TX → IRS); `[n_path_1]`
- **`interact_coord_1`** — Interaction coordinates for segment 1; `[3, sum(n_interact_1)]`; any other size throws
  `std::invalid_argument` (an empty matrix is accepted when `sum(n_interact_1)` is 0)
- **`n_interact_2`** — Number of interaction points per path for segment 2 (IRS → RX); `[n_path_2]`
- **`interact_coord_2`** — Interaction coordinates for segment 2; `[3, sum(n_interact_2)]`; same check as for
  `interact_coord_1`
- **`reverse_segment_1`** *(optional)* — If `true`, reverses interaction coordinate order within segment 1
- **`reverse_segment_2`** *(optional)* — If `true`, reverses interaction coordinate order within segment 2
- **`active_path`** *(optional)* — Boolean mask selecting path combinations to include; pass the `active_path_out` output of [get_channels_irs](#get_channels_irs) directly; `[n_path_1 × n_path_2]`

### Outputs:
- **`n_interact`** — Number of interaction points per combined path; `[n_path_irs]`
- **`interact_coord`** — Combined interaction coordinates for all output paths; `[3, sum(n_interact)]`

### See also:
- [get_channels_irs](#get_channels_irs) (generates `active_path` and channel coefficients for IRS channels)
- [coord2path](#coord2path) (consumes interaction coordinates to compute angles and path geometry)

---
<a id="coord2path"></a>
## coord2path
Convert path interaction coordinates into FBS/LBS positions, path length, and angles

Not in: MATLAB, Python

- `n_interact` is a vector of length `n_path` with the number of interactions per path
- `interact_coord` stores all coordinates concatenated in path order, size `[3, sum(n_interact)]`
- LOS paths (`n_interact[i] == 0`) get a virtual FBS/LBS at the midpoint between TX and RX
- Set `reverse_path = true` to swap TX/RX and reverse all interaction sequences

### Declaration:
```cpp
void quadriga_lib::coord2path(
    const double_mat &tx_pos,
    const double_mat &rx_pos,
    const arma::u32_vec &n_interact,
    const arma::Mat<dtype> &interact_coord,
    arma::Col<dtype> *path_length = nullptr,
    arma::Mat<dtype> *fbs_pos = nullptr,
    arma::Mat<dtype> *lbs_pos = nullptr,
    arma::Mat<dtype> *path_angles = nullptr,
    std::vector<arma::Mat<dtype>> *path_coord = nullptr,
    bool reverse_path = false);
```

### Inputs:
- **`tx_pos`** — Transmitter position in Cartesian coordinates; `[3, 1]` or `[1, 3]`
- **`rx_pos`** — Receiver position in Cartesian coordinates; `[3, 1]` or `[1, 3]`
- **`n_interact`** — Number of interactions per path (0 = LOS); `[n_path]`
- **`interact_coord`** — Interaction coordinates in path order; must have 3 rows; `[3, sum(n_interact)]`
- **`reverse_path`** *(optional)* — If `true`, swaps TX/RX and reverses interaction sequences

### Outputs:
- **`path_length`** *(optional)* — Absolute path length TX to RX; `[n_path]`
- **`fbs_pos`** *(optional)* — First-bounce scatterer positions; `[3, n_path]`
- **`lbs_pos`** *(optional)* — Last-bounce scatterer positions; `[3, n_path]`
- **`path_angles`** *(optional)* — Departure and arrival angles {AOD, EOD, AOA, EOA}; `[n_path, 4]`
- **`path_coord`** *(optional)* — Full path coordinates including TX and RX; vector of `n_path` matrices, each `[3, n_interact+2]`

---
<a id="cube"></a>
## cube
Construct a triangulated cube mesh

Also in: [MATLAB](quadriga_lib_api_mex.md#cube) · [Python](quadriga_lib_api_python.md#cube)

- Generates a Blender-style cube: a 2 x 2 x 2 box centered at the origin (vertices at +/-1) before scaling
- Each of the 6 faces is split into 2 triangles, yielding 12 triangles at n_div = 1
- Optional uniform subdivision produces 12 * n_div^2 triangles
- Triangle winding is consistent (outward-facing normals), compatible with [obj_file_write](#obj_file_write); a negative scale mirrors
  the cube, and when the product of the scales is negative the winding is swapped so that the normals stay outward
  (as Blender's "Apply Scale")
- Scale, Euler rotation, and translation are applied in that order (scale -> rotate -> translate)

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::cube(
    const double_list &scale = {1.0},
    const double_list &rotation = {0.0, 0.0, 0.0},
    const double_list &location = {0.0, 0.0, 0.0},
    const arma::uword n_div = 1);
```

### Inputs:
- **`scale`** *(optional)* — Length 1 scales all axes uniformly; length 3 scales `{x,y,z}` independently; empty = 1 (no scaling)
- **`rotation`** *(optional)* — Euler angles in [rad] about {x,y,z}, applied as `R = Rz*Ry*Rx` (Blender XYZ);
  length 3 or empty (no rotation)
- **`location`** *(optional)* — Translation {x,y,z} in [m]; length 3 or empty (origin)
- **`n_div`** *(optional)* — Number of subdivisions per edge; results in `12 * n_div^2` triangles

### Returns:
- Triangle mesh; each row holds `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `[12 * n_div^2, 9]`

### See also:
- [icosphere](#icosphere)
- [subdivide_triangles](#subdivide_triangles)
- [obj_file_write](#obj_file_write)

---
<a id="generate_diffraction_paths"></a>
## generate_diffraction_paths
Generate elliptic propagation paths and weights for diffraction gain estimation

Also in: [MATLAB](quadriga_lib_api_mex.md#generate_diffraction_paths) · [Python](quadriga_lib_api_python.md#generate_diffraction_paths)

- Generates inputs required by [calc_diffraction_gain](#calc_diffraction_gain): elliptic-arc paths sampling the Fresnel ellipsoid volume between each TX-RX pair, plus per-segment weights
- Each ellipsoid has `n_path` paths, each with `n_seg` segments; `orig` and `dest` lie on the semi-major axis
- Weights are derived from the knife-edge diffraction model; initial weights normalized so `sum(prod(weights,3),2) = 1`

### Declaration:
```cpp
void generate_diffraction_paths(
    const arma::Mat<dtype> &orig,
    const arma::Mat<dtype> &dest,
    double center_freq,
    int lod,
    arma::Cube<dtype> &ray_x,
    arma::Cube<dtype> &ray_y,
    arma::Cube<dtype> &ray_z,
    arma::Cube<dtype> &weight,
    bool scalar_mode = false);
```

### Inputs:
- **`orig`** — TX positions; `[n_pos, 3]`
- **`dest`** — RX positions; `[n_pos, 3]`
- **`center_freq`** — Center frequency in [Hz]; in scalar mode the acoustic frequency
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

- **`scalar_mode`** *(optional)* — `true` = acoustic: the Fresnel ellipsoids use the wavelength `343 / center_freq`; default `false` (EM, `299792458 / center_freq`)

### Outputs:
- **`ray_x`** — x-coordinates of path waypoints (excluding endpoints); `[n_pos, n_path, n_seg-1]`
- **`ray_y`** — y-coordinates of path waypoints (excluding endpoints); `[n_pos, n_path, n_seg-1]`
- **`ray_z`** — z-coordinates of path waypoints (excluding endpoints); `[n_pos, n_path, n_seg-1]`
- **`weight`** — Per-segment weights; `[n_pos, n_path, n_seg]`

### See also:
- [calc_diffraction_gain](#calc_diffraction_gain) (consumes the output of this function)

---
<a id="icosphere"></a>
## icosphere
Construct a geodesic polyhedron from recursive icosahedron subdivision

Also in: [MATLAB](quadriga_lib_api_mex.md#icosphere) · [Python](quadriga_lib_api_python.md#icosphere)

- Produces 20 × n_div² triangular faces, each pointing outward from origin
- All vertices lie on a sphere of specified radius
- Suitable for uniform angular sampling (ray tracing, antenna patterns, spatial grids)

### Declaration:
```cpp
arma::uword quadriga_lib::icosphere(
    arma::uword n_div,
    double radius,
    arma::Mat<dtype> &center,
    arma::Col<dtype> *length = nullptr,
    arma::Mat<dtype> *vert = nullptr,
    arma::Mat<dtype> *direction = nullptr,
    bool direction_xyz = false);
```

### Inputs:
- **`n_div`** — Number of subdivisions; generates 20 × n_div² faces
- **`radius`** — Radius of icosphere in meters; finite and positive
- **`direction_xyz`** *(optional)* — Output directions in Cartesian (true) or spherical azimuth/elevation (false)

### Outputs:
- **`center`** — Face center coordinates in Cartesian space; each vector points radially outward from origin with magnitude equal to the inradius of the face; `[n_faces, 3]`
- **`length`** *(optional)* — Distance from origin to face plane; equals the magnitude of each `center` vector; `[n_faces]`
- **`vert`** *(optional)* — Vertex offsets from face center [x1,y1,z1,x2,y2,z2,x3,y3,z3]; `[n_faces, 9]`
- **`direction`** *(optional)* — Directions of the vertex rays; spherical [az1,el1,az2,el2,az3,el3] or Cartesian [x1,y1,z1,x2,y2,z2,x3,y3,z3] per `direction_xyz` flag; `[n_faces, 6]` or `[n_faces, 9]`

### Returns:
- Number of generated triangular faces (20 × n_div²)

---
<a id="interface_gain"></a>
## interface_gain
Linear gain of the lumped penetration loss of entering a material

Not in: MATLAB, Python

- Computes `g = 10^(-A/10)` with `A = att·(f/fRef)^attB` [dB], the loss applied once where a ray enters material
  `iM`, on top of the Fresnel term of the face (e.g. a building-entry loss of 3GPP TR 38.901). `att` must be
  `≥ 0` (the material table is checked when it is read), so `g` is in `[0, 1]`.
- Only `att`, `attB` and `fRef` are read; the face reflection is computed by [ray_mesh_interact](#ray_mesh_interact) and
  [ray_state_update](#ray_state_update), the distance-dependent loss by [medium_gain](#medium_gain). Columns the material model does not know
  are ignored.

### Declaration:
```cpp
dtype quadriga_lib::interface_gain(
    const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop,
    arma::uword iM,
    double center_freq,
    bool scalar_mode = false);
```

### Inputs:
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read)); each value has length `n_mtl`
- **`iM`** — 1-based material index (0 = no material / air)
- **`center_freq`** — Center frequency in [Hz]; in scalar mode the acoustic frequency
- **`scalar_mode`** *(optional)* — `true` = acoustic: `center_freq` is mapped to the EM-equivalent frequency of the material table; default `false`

### Returns:
- Linear interface gain in `[0, 1]`; multiply by the incident field/power gain to get the value after the interface

### See also:
- [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md) (the formulas and the columns)
- [medium_gain](#medium_gain) (for the distance-dependent in-medium loss)
- [ray_mesh_interact](#ray_mesh_interact) (for complex ray-material interactions)
- [obj_file_read](#obj_file_read) (defines mtl_prop format)

---
<a id="medium_gain"></a>
## medium_gain
Linear gain of a ray traversing a homogeneous lossy medium

Not in: MATLAB, Python

- Computes `g = 10^(-A/10)` for a path of length `dist` inside material `iM`, where `A` [dB] sums:
  - the conductivity loss of the ITU-R P.2040 model, `8.686·k₀·|Im √(ε_r·μ_r)|` dB/m, with
    `ε_r = a·(f/fRef)^b − j·17.98·σ/f[GHz]`, `σ = c·(f/fRef)^d`, `μ_r` from `e`, `f`, `g`, `h` in the same form,
    and for a material without the mass column the permittivity resonance (`resF`, `resQ`, `resS`);
  - the distance absorption `alpha·(f/fRef)^alphaB` dB/m (excess loss not captured by `σ`, e.g. foliage);
  - for a mass-law material (`m > 0`, the acoustic switch) the mass term, added once and not per meter where
    `dist` exceeds 1.5 mm: `20·log10((f/fRef)·dist)` dB with `dist` as the normal thickness, the resonance and
    coincidence columns acting on it, zero where it would be negative. With a panel size `side > 0` (√area in m,
    3.29 where the column is absent) Davy's radiation efficiency of a finite panel enters: a panel small in
    wavelengths insulates more than the infinite plate (`side = 0`).
- One path length at normal incidence: the angle dependence of the mass term, the bonded plate of several
  bodies and the refracted path inside a traced solid are applied by [ray_state_update](#ray_state_update), not here.
- The penetration-loss columns `att`, `attB` are not used here ([interface_gain](#interface_gain)).

### Declaration:
```cpp
dtype quadriga_lib::medium_gain(
    const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop,
    arma::uword iM,
    double dist,
    double center_freq,
    bool scalar_mode = false);
```

### Inputs:
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read)); each value has length `n_mtl`
- **`iM`** —  1-based material index (0 = no material / air)
- **`dist`** — Path length of the ray inside the medium in [m], ≥ 0
- **`center_freq`** — Center frequency in [Hz]; in scalar mode the acoustic frequency
- **`scalar_mode`** *(optional)* — `true` = acoustic: `center_freq` is mapped to the EM-equivalent frequency of the material table; default `false`

### Returns:
- Linear in-medium gain in `[0, 1]`; multiply by the incident field/power gain to get the value after the medium

### See also:
- [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md) (the formulas and the columns)
- [ray_mesh_interact](#ray_mesh_interact) (for complex ray-material interactions)
- [obj_file_read](#obj_file_read) (defines mtl_prop format)

---
<a id="mesh_check"></a>
## mesh_check
Find overlaps, stacked sheets, and open or inside-out objects in a triangular mesh

Also in: [Python](quadriga_lib_api_python.md#mesh_check) · Not in: MATLAB

- Overlap: a ball of diameter `tolerance` fits into the volume shared by two solids. This includes duplicates and
  objects inside others. Contacts and glued faces are allowed, and the direction of the normals does not matter.
- Open: the surface of a solid is not closed. Inside out: the normals of a closed solid point inwards (negative volume).
- Sheets: sheet faces (`thk > 0`) of three objects share an area in which they are less than 1 mm apart. This is
  the distance below which the ray tracer takes two faces as one event; it can ignore a third sheet or count it as
  another event. Up to two sheets are allowed. Material and normals do not matter; exact copies also count.
- Objects whose faces all have `thk > 0` are not checked for the other problems. Without `mtl_ind` and `mtl_prop`, or
  without a `thk` column, all objects are solids, and open sheets are reported as open.
- An empty result means that no problem was found. It does not prove that the mesh is correct (see Notes).

### Declaration:
```cpp
std::vector<mesh_finding> quadriga_lib::mesh_check(
    const arma::Mat<dtype> &mesh,
    const arma::uvec &obj_ind,
    const arma::uvec &mtl_ind = arma::uvec(),
    const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop = {},
    double tolerance = 0.0005);
```

### Inputs:
- **`mesh`** — Triangular mesh; each row `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; finite values up to 1e12 m; `[n_mesh, 9]`
- **`obj_ind`** — Object ID of each triangle; any values, e.g. the `obj_ind` output of [obj_file_read](#obj_file_read); `[n_mesh]`
- **`mtl_ind`** *(optional)* — 1-based material index of each triangle, 0 = no material, e.g. `csv_ind` of
  [obj_file_read](#obj_file_read); given together with `mtl_prop`; `[n_mesh]`
- **`mtl_prop`** *(optional)* — Material properties, e.g. `csv_prop` of [obj_file_read](#obj_file_read); only `thk` is used, which
  must be finite and not negative
- **`tolerance`** *(optional)* — Diameter of the smallest shared ball that counts as an overlap; > 0; in [m]

### Returns:
- One `mesh_finding` per problem; first open, then inside-out objects, overlaps from large to small, and sheets;
  otherwise in the order of the object IDs

  | Member | Content |
  |--------|---------|
  | `.type` | `"open"`, `"inside_out"`, `"overlap"` or `"sheets"` |
  | `.obj` | IDs of all objects involved, ascending |
  | `.pos` | Overlap: centre of the ball; open: centre of the object's bounding box, not the hole; inside out: centre of one of its faces; sheets: a point in the shared area; in [m]; `[3]` |
  | `.size` | Overlap: diameter of the largest shared ball found, a lower bound for the largest one that fits; otherwise 0; in [m] |

### Notes:
- Only solids are tested for overlaps: a sheet that crosses a solid, or two crossing sheets, is not reported. An object
  with sheet and other faces is a solid, so a loose sheet in it makes it open. The default material table of
  [obj_file_read](#obj_file_read) has no `thk` column; sheets need a material file with thicknesses.
- Each pair of objects gives at most one overlap, also when it overlaps in several places. `size` can be much too small,
  so the order of the overlaps is only a rough guide. It is not the distance by which an object must be moved. Fix the
  problems and run the check again.
- Overlaps just above `tolerance` can be missed. Overlaps of open objects are less reliable. Rounded coordinates far
  from the origin can make touching solids overlap, e.g. `float` data at 1000 km.
- Co-located sheets: three objects share an area in which their sheets are less than 1 mm apart. The faces must be
  parallel within about 0.8°. Strips narrower than about 1 mm are ignored; between narrow faces, the limit is lower, but
  at least 0.1 mm. The distance is measured perpendicular to the sheets; the ray tracer measures it along the ray.
- Groups of three that have an object in common are one finding. Its objects are connected, but need not all be at one
  place; `pos` is in one of the shared areas. Several layers in one object count once.
- Not found: small holes, holes that cancel each other, and parts of an object that are inside out while its total
  volume is positive. The limit for the open area is 1e-5 m² + 4 · eps · (largest coordinate) · (longest side of the
  object's bounding box), with the machine epsilon of `dtype`; for `float` and a 10 m object at 100 m, this is 4.9 cm².
- T-junctions are not holes. If the coordinates were rounded before, e.g. `float` data converted to `double` or few
  digits in a file, large objects with T-junctions can still be reported as open. Coordinates near the origin help.

### See also:
- [obj_file_read](#obj_file_read) (reads the mesh, the object IDs and the materials from a file)
- [point_inside_mesh](#point_inside_mesh) (tests whether points are inside an object)

---
<a id="mitsuba_xml_file_write"></a>
## mitsuba_xml_file_write
Write a triangular mesh to a Mitsuba 3 XML scene file

Also in: [MATLAB](quadriga_lib_api_mex.md#mitsuba_xml_file_write) · [Python](quadriga_lib_api_python.md#mitsuba_xml_file_write)

- The XML file can be loaded by NVIDIA Sionna RT
- Creates a subdirectory `<stem>_meshes/` next to the XML file and writes one binary PLY file per object into it;
  both the XML and the mesh folder must be distributable together; the XML refers to each PLY file by its path
  relative to the XML file (`<stem>_meshes/<object>.ply`)
- An object whose faces use more than one material is split into one object per material, named
  `<obj_name>_<mtl_name>`

### Declaration:
```cpp
void quadriga_lib::mitsuba_xml_file_write(
    const std::string &fn,
    const arma::Mat<dtype> &vert_list,
    const arma::umat &face_ind,
    const arma::uvec &obj_ind,
    const arma::uvec &mtl_ind,
    const std::vector<std::string> &obj_names,
    const std::vector<std::string> &mtl_names,
    const arma::Mat<dtype> &bsdf = arma::Mat<dtype>(),
    bool map_to_itu_materials = false);
```

### Inputs:
- **`fn`** — Output file path including `.xml` extension
- **`vert_list`** — Vertex coordinates (x, y, z); `[n_vert, 3]`
- **`face_ind`** — Triangle definitions as 0-based vertex indices; `[n_mesh, 3]`
- **`obj_ind`** — 0-based object index per triangle; `[n_mesh]`
- **`mtl_ind`** — 1-based material index per triangle; every face must reference a material (0 is rejected); `[n_mesh]`
- **`obj_names`** — Object names; length must equal `max(obj_ind)+1`
- **`mtl_names`** — Material names; length must equal `max(mtl_ind)` (mtl_ind is 1-based)
- **`bsdf`** *(optional)* — BSDF material parameters per material; ignored by Sionna RT, used only by Mitsuba renderer; see [obj_file_read](#obj_file_read) for field definitions; `[mtl_names.size(), 17]`; empty: none
- **`map_to_itu_materials`** *(optional)* — If `true`, maps material names to ITU presets recognised by Sionna RT

### See also:
- [obj_file_read](#obj_file_read) (source for mesh data and BSDF field layout)

---
<a id="obj_file_read"></a>
## obj_file_read
Read a Wavefront `.obj` file and extract geometry, visual materials, and EM/acoustic materials

Also in: [MATLAB](quadriga_lib_api_mex.md#obj_file_read) · [Python](quadriga_lib_api_python.md#obj_file_read)

- Parses a triangulated `.obj`; quads and n-gons are rejected. Face references may be `v`, `v/vt`, `v//vn` or
  `v/vt/vn`; a negative (relative) index counts back from the last vertex defined before the face line (`-1` = that
  vertex). Index 0, or an index beyond the vertices defined before the face, throws `std::runtime_error`. The file is
  parsed and validated for any combination of requested outputs, also when no output is requested.
- A vertex line `v x y z` needs three numbers (further values, such as `w`, are ignored); otherwise
  `std::runtime_error` with the line number.
- Lines may end in LF or CRLF (`.obj`, `.mtl` and material CSV).
- In the material CSV, a cell may be quoted with `"` (`""` is a quote inside), lines starting with `#` and blank lines are skipped, and a number is one decimal number (no hexadecimal).
- Two independent material systems are returned:
  - Visual side, from the companion `.mtl`: `mtl_ind`, `mtl_names` (raw `usemtl` names), and `bsdf`.
  - EM/acoustic side, from a material table (`fn_csv`, or a built-in ITU-R P.2040 default): `csv_ind`,`csv_names`, `csv_prop`.
- A face's `usemtl` name is matched to the table by exact name, then by the base name (everything
  before the first dot, so Blender sub-materials like `concrete.gray` map to `concrete`). Unmatched names
  throw when `csv_strict = true`; otherwise they map to index 0 (no material). The two index spaces are
  decoupled, so several visual materials (e.g. `wall.001`, `wall.002`) may resolve to a single EM material.
- `usemtl (null)` (written by [obj_file_write](#obj_file_write)) marks the following faces as having no material: index 0 in `mtl_ind`
  and `csv_ind` (also with `csv_strict`); `(null)` is not listed in `mtl_names` or `bsdf`.
- Geometry indices (`face_ind`, `obj_ind`) are 0-based. Material indices (`mtl_ind`, `csv_ind`) are
  1-based, with 0 reserved for the outside / no-material state (faces with no assigned material;
  for `csv_ind` in non-strict mode, also materials absent from the table).
- With an empty `fn`, geometry and `.mtl` outputs are empty and only the table (`csv_names`, `csv_prop`) 
  is populated — useful for inspecting a CSV or the default library. If `fn_csv` is also empty, the built-in default table is returned.
- The material model and its columns: [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md); the CSV format
  of the material table: [Data Formats](formats.md)

### Declaration:
```cpp
arma::uword quadriga_lib::obj_file_read(
    const std::string &fn,
    arma::Mat<dtype> *mesh = nullptr,
    arma::Mat<dtype> *vert_list = nullptr,
    arma::umat *face_ind = nullptr,
    arma::uvec *obj_ind = nullptr,
    std::vector<std::string> *obj_names = nullptr,
    arma::uvec *mtl_ind = nullptr,
    std::vector<std::string> *mtl_names = nullptr,
    arma::Mat<dtype> *bsdf = nullptr,
    const std::string &fn_csv = "",
    arma::uvec *csv_ind = nullptr,
    std::vector<std::string> *csv_names = nullptr,
    std::unordered_map<std::string, std::vector<dtype>> *csv_prop = nullptr,
    bool csv_strict = false);
```

### Inputs:
- **`fn`** — Path to the `.obj` file; empty loads only the material table
- **`fn_csv`** *(optional)* — Path to an EM/acoustic material CSV; must contain a `name` column. Unmatched faces map
  to index 0 (no material) unless `csv_strict` is set. Empty uses the built-in ITU-R P.2040 default table.
- **`csv_strict`** *(optional)* — If `true`, throw when a `usemtl` material is absent from the table; otherwise map to index 0 (no material)

### Outputs:
- **`mesh`** *(optional)* — Triangle vertex coordinates `{x1,y1,z1,x2,y2,z2,x3,y3,z3}` per row; `[n_mesh, 9]`
- **`vert_list`** *(optional)* — All vertex positions in the file; `[n_vert, 3]`
- **`face_ind`** *(optional)* — 0-based vertex indices into `vert_list` per triangle; `[n_mesh, 3]`
- **`obj_ind`** *(optional)* — 0-based object index per triangle; `[n_mesh]`
- **`obj_names`** *(optional)* — Object names of the `o` lines in file order (`object` for faces before the first one),
  also of objects without faces; indexed by `obj_ind`
- **`mtl_ind`** *(optional)* — 1-based visual-material index per triangle (0 = no material); `[n_mesh]`
- **`mtl_names`** *(optional)* — Visual material names (raw `usemtl`); length `n_mtl`
- **`bsdf`** *(optional)* — Principled BSDF values from the `.mtl`; `[n_mtl, 17]`
- **`csv_ind`** *(optional)* — 1-based EM/acoustic-material index per triangle (0 = no material); `[n_mesh]`
- **`csv_names`** *(optional)* — Material names from the table; length `n_csv` (the full table)
- **`csv_prop`** *(optional)* — Material properties keyed by CSV column name (excluding `name`); each value has
  length `n_csv`. Columns absent from the table are defaulted by consumers; empty cells parse as 0.

### Returns:
- Number of triangular mesh elements (`n_mesh`)

### See also:
- [obj_file_write](#obj_file_write) (for writing OBJ files)
- [mesh_check](#mesh_check) (finds overlaps, stacked sheets, and open or inside-out objects)
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (used to calculate indexed mesh for faster processing)
- [ray_mesh_interact](#ray_mesh_interact) (calculating interactions between rays and the triangular mesh)
- [mitsuba_xml_file_write](#mitsuba_xml_file_write) (for exporting to Mitsuba scene file format)

---
<a id="obj_file_write"></a>
## obj_file_write
Write a triangulated Wavefront .obj (and .mtl) file

Also in: [MATLAB](quadriga_lib_api_mex.md#obj_file_write) · [Python](quadriga_lib_api_python.md#obj_file_write)

- Supply geometry as either `mesh`, or as `vert_list` + `face_ind`; giving both, or neither, is an error
- With `mesh`: `vert_list_out` + `face_ind_out` are derived from it, merging vertices of the same object that
  are closer than `threshold` (no merging across objects). With `vert_list`/`face_ind`: each object gets its own block of
  the vertices it uses, in first-use order, so [obj_file_read](#obj_file_read) returns the same faces with renumbered vertices;
  unused vertices are dropped and vertices shared by several objects are written once per object
- Faces are written grouped by object; the faces of each object must form a contiguous block in `obj_ind`
- Without `obj_ind`/`obj_names`: a single object named `object` is written
- With `split_loose_parts`: objects are separated into connected components ("separate by loose parts"); connectivity
  follows the welded vertex list, so unwelded input geometry yields one part per face
- Without `mtl_ind` and `csv_ind`: no `usemtl` tags and no `.mtl` file are written. With `mtl_ind`, each face carries a
  1-based material index (0 = no material, leaving that face unassigned); leave `mtl_ind` and `csv_ind` empty to omit materials entirely
- A face with `mtl_ind = 0` that follows a face with a material in the same object (or part) is preceded by
  `usemtl (null)`, which [obj_file_read](#obj_file_read) reads back as 0; the `.mtl` gets no `(null)` entry. Face order and objects
  are unchanged. A material named `(null)` that is used by a face is therefore rejected (`std::invalid_argument`);
  unused entries of `mtl_names` may carry the name
- The `.mtl` (named after the `.obj`) lists each used material; values default to a gray material when `bsdf` is omitted
- Duplicate entries in `mtl_names` are merged into one `.mtl` entry if their `bsdf` rows are identical (or if `bsdf`
  is omitted); duplicates with differing `bsdf` rows are disambiguated as `name.001`, `name.002`, ...
- If `csv_names` is given, the EM/acoustic material table is written to a companion `.csv` (named after the `.obj`):
  columns follow a fixed canonical order, then any extra `csv_prop` columns (alphabetical); `csv_write_defaults`
  additionally emits canonical columns absent from `csv_prop`, filled with their defaults (`a`, `e`, `fRef` = 1,
  `side` = 3.29, else 0)

### Declaration:
```cpp
void obj_file_write(
    const std::string &fn,
    const arma::Mat<dtype> &mesh = arma::Mat<dtype>(),
    const arma::uvec &obj_ind = arma::uvec(),
    const arma::uvec &mtl_ind = arma::uvec(),
    const std::vector<std::string> &obj_names = std::vector<std::string>(),
    const std::vector<std::string> &mtl_names = std::vector<std::string>(),
    arma::Mat<dtype> *vert_list_out = nullptr,
    arma::umat *face_ind_out = nullptr,
    const arma::Mat<dtype> &vert_list = arma::Mat<dtype>(),
    const arma::umat &face_ind = arma::umat(),
    const arma::Mat<dtype> &bsdf = arma::Mat<dtype>(),
    double threshold = 0.001,
    const arma::uvec &csv_ind = arma::uvec(),
    const std::vector<std::string> &csv_names = std::vector<std::string>(),
    const std::unordered_map<std::string, std::vector<dtype>> &csv_prop =
        std::unordered_map<std::string, std::vector<dtype>>(),
    bool csv_write_defaults = false,
    bool split_loose_parts = false);
```

### Inputs:
- **`fn`** — Output path; must end in `.obj`; if empty, no files are written (outputs are still computed)
- **`mesh`** *(optional)* — Triangle coordinates `{x1,y1,z1,...,x3,y3,z3}` per row; `[n_mesh, 9]`; mutually exclusive with `vert_list`/`face_ind`
- **`obj_ind`** *(optional)* — 0-based object index per face; `[n_mesh]`; each object must be a contiguous block
- **`mtl_ind`** *(optional)* — 1-based material index per face (0 = no material); `[n_mesh]`; empty for no materials or to take the materials from `csv_ind`
- **`obj_names`** *(optional)* — Object names; length > `max(obj_ind)`; required if `obj_ind` is given; not empty or white space only, no line break
- **`mtl_names`** *(optional)* — Material names; length ≥ `max(mtl_ind)` (1-based); required if `max(mtl_ind)` > 0; no line break
- **`vert_list`** *(optional)* — Vertex positions; `[n_vert, 3]`; only with `face_ind`
- **`face_ind`** *(optional)* — 0-based vertex indices per face; `[n_mesh, 3]`; required with `vert_list`
- **`bsdf`** *(optional)* — Principled BSDF for the `.mtl`; `[n_mtl, 17]`; see [obj_file_read](#obj_file_read) for columns
- **`threshold`** *(optional)* — Vertex co-location distance for merging within an object; default 1 mm
- **`csv_ind`** *(optional)* — 1-based EM/acoustic-material index per face (0 = no material); `[n_mesh]`; stored as the `usemtl` material names:
  - [obj_file_read](#obj_file_read) looks up the names in the written `.csv`
  - Without `mtl_ind`: the faces get their `csv_names` as `usemtl` names
  - With `mtl_ind`: the `usemtl` name of a face is its `mtl_names` entry; that name, or its part before the first
    dot, must be the `csv_names` entry of the face's `csv_ind` (`csv_ind` 0: no entry may match)
- **`csv_names`** *(optional)* — EM/acoustic material names (the full table), unique, not empty, without comma, line break or leading `#` or `"`; writing the `.csv` requires this
- **`csv_prop`** *(optional)* — Material properties keyed by column name; each vector must have one value per `csv_names` entry
- **`csv_write_defaults`** *(optional)* — If `true`, also write canonical columns absent from `csv_prop`, using their defaults
- **`split_loose_parts`** *(optional)* — If `true`, split each object into connected components (faces sharing a vertex); parts of a split object are named `name.001`, `name.002`, ...

### Outputs:
- **`vert_list_out`** *(optional)* — Vertices derived from `mesh`, or a copy of `vert_list`; `[n_vert, 3]`
- **`face_ind_out`** *(optional)* — 0-based face indices derived from `mesh`, or a copy of `face_ind`; `[n_mesh, 3]`

### See also:
- [obj_file_read](#obj_file_read) (for reading OBJ files and the BSDF column layout)
- [mitsuba_xml_file_write](#mitsuba_xml_file_write) (for exporting to Mitsuba scene file format)

---
<a id="path_to_tube"></a>
## path_to_tube
Convert a 3D path into a tube surface mesh for visualization

Not in: MATLAB, Python

- Converts an ordered sequence of 3D points into a tubular quad mesh with circular cross-sections
- Where the path turns by more than 160° (the two segments enclose an angle below 20°), the tube is split and an
  extra vertex ring is inserted to avoid intersection
- Cross-section orientation uses continuous frame alignment between segments to minimize twisting
- Rings closer than 2 × `radius` would overlap, so the tube uses only path points at least that far from the
  previous point used; the end point is always used. A finely sampled path therefore gives a coarser, smoother tube.
  `n_kept` is the number of points used; a path whose points all lie within 2 × `radius` of its start throws
- Output `faces` indices are directly usable in `.obj` or `.ply` export

### Declaration:
```cpp
void quadriga_lib::path_to_tube(
    const arma::Mat<dtype> &path_coord,
    arma::Mat<dtype> &vert,
    arma::umat &faces,
    double radius = 1.0,
    arma::uword n_edges = 5);
```

### Inputs:
- **`path_coord`** — Ordered 3D path coordinates, finite; `[3, n_coord]`
- **`radius`** *(optional)* — Tube cross-section radius, finite and > 0
- **`n_edges`** *(optional)* — Number of vertices per circular cross-section; must be ≥ 3

### Outputs:
- **`vert`** — Tube vertex positions; `[3, (n_kept + n_split) × n_edges]` where `n_split` is the number of turns > 160°
- **`faces`** — Quad face indices into `vert`, 4 indices per quad; `[4, (n_kept - 1) × n_edges]`

---
<a id="plane"></a>
## plane
Construct a triangulated plane mesh

Also in: [MATLAB](quadriga_lib_api_mex.md#plane) · [Python](quadriga_lib_api_python.md#plane)

- Generates a Blender-style plane: a 2 x 2 quad in the xy-plane centered at the origin (vertices at +/-1, z = 0) before scaling
- The quad is split into 2 triangles, yielding 2 triangles at n_div = 1
- Optional uniform subdivision produces 2 * n_div^2 triangles
- Triangle winding is consistent (normals point in +z direction), compatible with [obj_file_write](#obj_file_write); when the product
  of the x and y scales is negative (mirrored plane), the winding is swapped so that the normals still point in +z
  direction before the rotation
- The plane has no thickness in z-direction; scaling therefore only affects x and y
- Scale, Euler rotation, and translation are applied in that order (scale -> rotate -> translate)

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::plane(
    const double_list &scale = {1.0},
    const double_list &rotation = {0.0, 0.0, 0.0},
    const double_list &location = {0.0, 0.0, 0.0},
    const arma::uword n_div = 1);
```

### Inputs:
- **`scale`** *(optional)* — Length 1 scales x and y uniformly; length 2 scales `{x,y}` independently; length 3 is accepted for
  compatibility with [cube](#cube), but the third element is ignored; empty = 1 (no scaling)
- **`rotation`** *(optional)* — Euler angles in [rad] about {x,y,z}, applied as `R = Rz*Ry*Rx` (Blender XYZ);
  length 3 or empty (no rotation)
- **`location`** *(optional)* — Translation {x,y,z} in [m]; length 3 or empty (origin)
- **`n_div`** *(optional)* — Number of subdivisions per edge; results in `2 * n_div^2` triangles

### Returns:
- Triangle mesh; each row holds `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `[2 * n_div^2, 9]`

### See also:
- [cube](#cube)
- [icosphere](#icosphere)
- [subdivide_triangles](#subdivide_triangles)
- [obj_file_write](#obj_file_write)

---
<a id="point_cloud_aabb"></a>
## point_cloud_aabb
Compute the axis-aligned bounding boxes (AABB) of a 3D point cloud

Also in: [MATLAB](quadriga_lib_api_mex.md#point_cloud_aabb) · [Python](quadriga_lib_api_python.md#point_cloud_aabb)

- Each row of the output contains `[x_min, x_max, y_min, y_max, z_min, z_max]` for one sub-cloud
- If `sub_cloud_ind` is empty, the entire input is treated as a single cloud; last index spans to end of `points`
- Output row count is zero-padded to the nearest multiple of `vec_size`; padding rows are zeros

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::point_cloud_aabb(
    const arma::Mat<dtype> &points,
    const arma::u32_vec &sub_cloud_ind = arma::u32_vec(),
    arma::uword vec_size = 1);
```

### Inputs:
- **`points`** — 3D point coordinates; `[n_points, 3]`
- **`sub_cloud_ind`** *(optional)* — Row indices marking the start of each sub-cloud; use [point_cloud_segmentation](#point_cloud_segmentation) to generate; `[n_sub]`
- **`vec_size`** *(optional)* — SIMD alignment padding factor (e.g. 4, 8, 16)

### Returns:
- Bounding boxes `aabb`, one row per sub-cloud; `[n_out, 6]` where `n_out` is `n_sub` padded to a multiple of `vec_size`

### See also:
- [point_cloud_segmentation](#point_cloud_segmentation) (generate sub-cloud indices)
- [point_cloud_split](#point_cloud_split) (split point cloud)
- [ray_point_intersect](#ray_point_intersect) (use AABBs for intersection)

---
<a id="point_cloud_segmentation"></a>
## point_cloud_segmentation
Reorganize a point cloud into spatial sub-clouds for efficient processing

Also in: [MATLAB](quadriga_lib_api_mex.md#point_cloud_segmentation) · [Python](quadriga_lib_api_python.md#point_cloud_segmentation)

- Recursively partitions a 3D point cloud into sub-clouds by splitting along bounding box axes at the midpoint.
- Sub-clouds can be padded to a multiple of `vec_size` for SIMD alignment; padding points are placed at the sub-cloud AABB center.
- Produces a reorganized point array and index maps to track reordering.

### Declaration:
```cpp
arma::uword quadriga_lib::point_cloud_segmentation(
    const arma::Mat<dtype> &points,
    arma::Mat<dtype> &points_out,
    arma::u32_vec &sub_cloud_ind,
    arma::uword target_size = 1024,
    arma::uword vec_size = 1,
    arma::u32_vec *forward_ind = nullptr,
    arma::u32_vec *reverse_ind = nullptr);
```

### Inputs:
- **`points`** — Original 3D point cloud; `[n_points, 3]`
- **`target_size`** *(optional)* — Target number of points per sub-cloud before padding; a sub-cloud that cannot be
  split with at least 10 % of its points on each side stays larger
- **`vec_size`** *(optional)* — SIMD/CUDA alignment; sub-cloud size is padded to a multiple of this value; no padding when `1`;
  [ray_point_intersect](#ray_point_intersect) accepts any value, padding (e.g. 8 for AVX2) only improves its speed

### Outputs:
- **`points_out`** — Reorganized point cloud with points grouped by sub-cloud; `[n_points_out, 3]`
- **`sub_cloud_ind`** — 0-based starting index of each sub-cloud within `points_out`; `[n_sub]`
- **`forward_ind`** *(optional)* — 1-based row in `points` of each row of `points_out`; padding entries are `0`; `[n_points_out]`
- **`reverse_ind`** *(optional)* — 0-based row in `points_out` of each row of `points`; `[n_points]`

### Returns:
- Number of generated sub-clouds `n_sub`

### See also:
- [point_cloud_aabb](#point_cloud_aabb) (bounding box computation)
- [point_cloud_split](#point_cloud_split) (related spatial splitting)
- [ray_point_intersect](#ray_point_intersect) (downstream use case)

---
<a id="point_cloud_split"></a>
## point_cloud_split
Split a point cloud into two sub-clouds along a spatial axis

Not in: MATLAB, Python

- Splits at the bounding box midpoint along the chosen axis (not the statistical median); 
  the split may be unbalanced if points are non-uniformly distributed.
- If `axis == 0`, the longest bounding box extent is used.
- Returns a negative axis value if the split failed (all points on one side); outputs are not modified in that case.

### Declaration:
```cpp
int quadriga_lib::point_cloud_split(
    const arma::Mat<dtype> &points,
    arma::Mat<dtype> &pointsA,
    arma::Mat<dtype> &pointsB,
    int axis = 0,
    arma::Col<int> *split_ind = nullptr);
```

### Inputs:
- **`points`** — Input point cloud; `[n_points, 3]`
- **`axis`** *(optional)* — Split axis: `0` = longest extent, `1` = x, `2` = y, `3` = z

### Outputs:
- **`pointsA`** — First sub-cloud; `[n_pointsA, 3]`
- **`pointsB`** — Second sub-cloud; `[n_pointsB, 3]`
- **`split_ind`** *(optional)* — Per-point destination: `1` = pointsA, `2` = pointsB; `[n_points]`

### Returns:
- Axis used: `1` = x, `2` = y, `3` = z; negative (`-1`, `-2`, `-3`) if split failed

### See also:
- [point_cloud_aabb](#point_cloud_aabb) (bounding box computation)
- [point_cloud_segmentation](#point_cloud_segmentation) (recursive partitioning using this function)
- [ray_point_intersect](#ray_point_intersect) (downstream use case)

---
<a id="point_inside_mesh"></a>
## point_inside_mesh
Test whether 3D points are inside a triangle mesh using raycasting

Also in: [MATLAB](quadriga_lib_api_mex.md#point_inside_mesh) · [Python](quadriga_lib_api_python.md#point_inside_mesh)

- Always casts 4 rays per point in near-tetrahedral directions (rotated regular tetrahedron,
  scaled to 1000 m) for inside/outside detection
- When `distance > 0`, adds icosphere-sampled rays at subdivision level ⌈distance⌉ + 1
  (e.g. subdiv 2 for distance ≤ 1 m, subdiv 3 for ≤ 2 m), substantially increasing ray count
- A point is inside if any ray hits a face with a negative incidence angle, or if the ray
  thickness at FBS is below 1 mm (surface proximity)
- Mesh must be watertight with all normals pointing outward
- If `obj_ind` is provided, `result` holds the 1-based enclosing object index instead of binary 0/1

### Declaration:
```cpp
arma::uvec quadriga_lib::point_inside_mesh(
    const arma::Mat<dtype> &points,
    const arma::Mat<dtype> &mesh,
    const arma::uvec &obj_ind = arma::uvec(),
    double distance = 0.0);
```

### Inputs:
- **`points`** — 3D coordinates of test points; `[n_points, 3]`
- **`mesh`** — Triangle faces in row-major vertex format  `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `[n_mesh, 9]`
- **`obj_ind`** *(optional)* — 0-based object index per mesh element; enables per-object output; `[n_mesh]`
- **`distance`** *(optional)* — Surface proximity threshold; points within this distance
  of the mesh surface are classified as inside; increases ray count to 4 + N_icosphere(⌈distance⌉ + 1);
  range: 0–20 m (default: 0)

### Returns:
- `result`: `0` = outside, `1` = inside any object (no `obj_ind`), or 1-based object index (with `obj_ind`); `[n_points]`

### See also:
- [obj_file_read](#obj_file_read) (for reading `mesh` and `obj_ind` from an .obj file)

---
<a id="polmat_update"></a>
## polmat_update
Thread a polarization transfer (Jones) matrix along a ray path

Not in: MATLAB, Python

- Left-multiplies each per-ray state matrix by a new interaction matrix, vectorized across up to
  hundreds of millions of rays, then optionally normalizes the touched columns and re-imposes a
  separately tracked scalar gain — all in a single pass
- One entry point covers every operation needed while threading a chain: initialization, updating,
  gain extraction, normalization, and gain application. They are selected independently through
  `initialize`, `update`, `normalize`, `gain`, and `apply_gain`, so a call can do any combination
  (see Usage)
- An optional `ray_ind` lets the update set be a subset of the global state, scattered into
  `polmat` by column. Without it the mapping is 1:1 and `n_ray == n_rayU`
- Storage is interleaved complex, column-major, matching the `polmat` output of
  [calc_diffraction_gain](#calc_diffraction_gain). EM mode carries the full 2x2 Jones matrix; scalar mode carries a
  single complex pressure coefficient

### Declaration:
```cpp
void polmat_update(
    arma::Mat<dtype> &polmat,
    const arma::Mat<dtype> &update = arma::Mat<dtype>(),
    arma::Col<dtype> *gain = nullptr,
    bool initialize = false,
    bool normalize = false,
    bool apply_gain = false,
    const arma::uvec *ray_ind = nullptr);
```

### Arguments:
- **`polmat`** — Polarization transfer matrix, updated in place. EM mode `[8, n_ray]`, scalar mode
  `[2, n_ray]`. If empty on entry it is sized from `update` and seeded to unity (see Usage). A
  pre-sized (non-empty) buffer is treated as accumulated state unless `initialize` is set. When
  `ray_ind` is given, `polmat` must already exist, because the extent of the global set cannot be
  inferred from a subset.
- **`update`** — Interaction matrix left-multiplied onto each ray of the update set. Layout must
  match `polmat` (8 or 2 rows). Shapes: `[8 or 2, n_rayU]` applies one matrix per update; `[8 or 2, 1]`
  broadcasts one matrix to every update, except with an empty `polmat` and no `ray_ind`, where it is one ray
  (`n_ray = 1`); empty applies the identity (no multiply).
- **`gain`** — Dual-purpose, length `n_rayU`; direction set by `apply_gain`. The gain of a ray is a power,
  the max column power `max(|col 0|², |col 1|²)`, in both directions:
  - `apply_gain == false` (output): resized to `[n_rayU]` and filled with each ray's gain *before*
    normalization. With `normalize == false` this measures the gain without modifying the matrix
    part of `polmat` (gain extraction); with `normalize == true` it reports the gain that was
    removed. A value of 0 flags a degenerate (zero / non-finite) matrix the caller should prune.
  - `apply_gain == true` (input): read, not resized; each touched column is multiplied by the square
    root of the corresponding `gain` value *after* normalization. Must be non-null, length `n_rayU`,
    finite and `>= 0`.
- **`initialize`** — If `true`, each touched column is set to unity (identity for EM, `[1,0]` for
  scalar) before the update. With an `update` this is a copy-through (the column becomes the
  update, prior contents discarded); without an `update` it is a pure reset. Use this to
  (re)initialize a pre-sized or reused buffer without reallocating.
- **`normalize`** — If `true`, each touched column is scaled to unit gain after the update.
  Untouched columns of `polmat` are left alone.
- **`apply_gain`** — Flips `gain` from output to input (see above). Applying a gain requires a `gain` vector.
- **`ray_ind`** — Optional map from update index (`0..n_rayU-1`) to global column of `polmat`.
  Length `n_rayU`. Default (`nullptr`) is the identity map, which requires `n_ray == n_rayU`; an empty
  `ray_ind` means zero updates (`n_rayU = 0`), which is why it stays a pointer. Values must be
  `< n_ray`. Duplicate values are allowed: the updates of a column are then applied one after the other
  in update-index order (each with the full initialize -> update -> normalize -> apply_gain sequence),
  so the result is the same as a single-threaded run for any thread count. With duplicates the call
  runs single-threaded; unique indices keep the parallel loop.

### Usage:
The flags are composable in one call; the per-column order is always
initialize -> update -> normalize -> apply_gain. Argument order is
`(polmat, update, gain, initialize, normalize, apply_gain, ray_ind)`.
```cpp
// Rows (EM): ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH, labels <out><in>
arma::Mat<dtype> polmat;

// (1) Initialization
polmat_update(polmat, U0);                          // empty polmat: sized from U0, seeded, polmat := U0
polmat_update(polmat, {}, nullptr, true);           // pre-sized polmat: reset every column to unity
polmat_update(polmat, U0, nullptr, true);           // pre-sized polmat: copy-through, polmat := U0

// (2) Updating (accumulate onto existing state)
polmat_update(polmat, U);                           // polmat := U * polmat

// scatter: polmat[:,idx[k]] := Usub[:,k] * polmat[:,idx[k]]
polmat_update(polmat, Usub, nullptr, false, false, false, &idx);

// (3) Gain extraction (measure, leave the matrix part untouched)
arma::Col<dtype> g;
polmat_update(polmat, {}, &g);                      // g[k] = gain( polmat[:,k] )
polmat_update(polmat, U, &g);                       // apply U, then measure into g (no normalize)

// (4) Normalizing (scale each column to unit gain; optionally update first)
polmat_update(polmat, {}, nullptr, false, true);    // polmat[:,k] /= sqrt( gain( polmat[:,k] ) )
polmat_update(polmat, U, nullptr, false, true);     // update, then normalize, one pass

// (5) Normalizing + gain application: 'g' is read (apply_gain); a 'g' from (3) restores the original
polmat_update(polmat, {}, &g, false, true, true);   // polmat[:,k] *= sqrt( g[k] / gain( polmat[:,k] ) )
polmat_update(polmat, U, &g, false, true, true, &idx); // full chain step: scatter+update+normalize+apply
```

### Storage layout (column-major, interleaved complex):
- **EM mode**, 8 values per ray: `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]`, so column 0 of the
  2x2 is `[VV; HV]` (response to a V input) and column 1 is `[VH; HH]` (response to an H input).
  The labels are `<out><in>`: the first letter is the output (receive) polarisation, the second the input
  (transmit) polarisation, so rows 0-1 = (V out, V in), rows 2-3 = (H out, V in), rows 4-5 = (V out, H in),
  rows 6-7 = (H out, H in). This is the row order of `polmat` in [get_channels_spherical](#get_channels_spherical) (rows = RX, columns = TX).
- **Scalar mode**, 2 values per ray: `[Re Im]`.
- The update is `M_out = M_update * M_state` (new interaction left-multiplies), consistent with
  `E_out = polmat * E_in` for column vectors and Armadillo/MATLAB column-major storage.

### See also:
- [calc_diffraction_gain](#calc_diffraction_gain) (produces `polmat` in this exact layout)

---
<a id="ray_commit"></a>
## ray_commit
Commit the paths of a launch configuration that reach a receiver

Not in: MATLAB, Python

- Intersects the current beam set with the receive point cloud ([ray_point_intersect](#ray_point_intersect)) and appends one
  [path](#path) object to `paths_commit` for every ray-point pair that survives the gates below.
- A pair is committed when the receiver is not shaded by the ray's own first-bounce face, the total path
  length stays below `max_path_length`, and the gain at `center_freq[0]` stays above `min_gain_dB`.
- Shading is a half-space test against the plane of the first-bounce face: the receiver must lie on the
  same side of that plane as the ray origin. The face is treated as an infinite plane, so a receiver just
  past the edge of a small face is conservatively dropped.
- Rays flagged in `subdiv_flag_in` are skipped entirely — they reappear as sub-beams in the next
  generation and would otherwise be committed twice. Subdivision is not detected internally.
- A ray travelling inside a medium is committed with the in-layer attenuation of the final leg folded into
  its coefficients, per frequency, via [medium_gain](#medium_gain) on `mtl_ind_current & 0x3FFF`.
- In EM mode a receive-side mirror (`VV = 1`, `HH = -1`) is applied per frequency; in SCALAR mode only the gain is applied.
- The receiver index is written to the committed path's `i_cir`, 0-based. Without `point_ind` it indexes
  `rx_points` as passed in; with `point_ind` it indexes the caller's original, unsegmented point list, so a
  cloud reordered by [point_cloud_segmentation](#point_cloud_segmentation) needs no remapping afterwards.
- Padding points inserted by [point_cloud_segmentation](#point_cloud_segmentation) for SIMD alignment sit at the center of their
  sub-cloud AABB and are therefore hit often. They are dropped when `point_ind` is supplied and committed
  as if they were receivers when it is not.
- `min_segments` suppresses commits from rays that have not interacted often enough. The launch-sphere
  beams of the first generation carry `nSEG = 0` and are far too wide for a point-in-tube test to be
  meaningful, so a beam-traced run passes 1 here.
- The committed path is not extended by a segment: the receiver is not an interaction point, so `nSEG` and
  `length` are those of the in-flight ray and the caller recovers the total with `path::calc_length`.

### Declaration:
```cpp
arma::uword quadriga_lib::ray_commit(
    const std::vector<quadriga_lib::path> &paths,
    std::vector<quadriga_lib::path> &paths_commit,
    const arma::fmat &mesh,
    const std::unordered_map<std::string, std::vector<float>> &mtl_prop,
    const arma::fvec &center_freq,
    const arma::fmat &orig,
    const arma::u32_vec &fbs_ind,
    const arma::fmat &trivec,
    const arma::fmat &tridir,
    const arma::Col<short> &mtl_ind_current,
    const arma::fmat &rx_points,
    const arma::u32_vec &sub_cloud_ind = arma::u32_vec(),
    const arma::u32_vec &point_ind = arma::u32_vec(),
    const std::vector<bool> &subdiv_flag_in = std::vector<bool>(),
    float max_path_length = 10e3,
    float min_gain_dB = -140.0f,
    uint8_t min_segments = 0,
    bool ignore_direct_path = false);
```

### Inputs:
- **`paths`** — In-flight per-ray [path](#path) objects; `[n_ray]`. Frequency count and layout define those of the committed paths; not modified
- **`mesh`** — Faces of the triangular mesh; each row `{x1 y1 z1 x2 y2 z2 x3 y3 z3}`; `[n_mesh, 9]`. Only the
  faces named by `fbs_ind` are read, for the shading plane
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read));
  each value has length `n_mtl` (max 16383)
- **`center_freq`** — Center frequencies in [Hz], in scalar mode the acoustic frequencies; `[n_freq]`, 1 to 127
  entries, must match the layout of `paths`. `center_freq[0]` is the reference frequency for the gain gate
- **`orig`** — Ray origins in GCS; `[n_ray, 3]`. Defines `n_ray`; must be non-empty
- **`fbs_ind`** — 1-based index of the first intersected mesh element, 0 = no hit; `[n_ray]`. Obtained from
  [ray_triangle_intersect](#ray_triangle_intersect) for the same launch configuration
- **`trivec`** — Beam wavefront triangle vertices relative to the ray origin; `[n_ray, 9]`
- **`tridir`** — Vertex-ray directions, Cartesian; `[n_ray, 9]`. Need not be unit length
- **`mtl_ind_current`** — Current medium state word, 0 = outside (bit-masked: `mat = w & 0x3FFF`,
  flags in bits 14 and 15); `[n_ray]`
- **`rx_points`** — Receive points in 3D space; `[n_point, 3]`
- **`sub_cloud_ind`** *(optional)* — Sub-cloud partition offsets for the point cloud (see
  [point_cloud_segmentation](#point_cloud_segmentation)); `[n_sub]`. Empty → no partitioning
- **`point_ind`** *(optional)* — 1-based map from each row of `rx_points` back to the caller's original point
  list, 0 = padding inserted for SIMD alignment; `[n_point]`. Pass the `forward_ind` output of
  [point_cloud_segmentation](#point_cloud_segmentation) for the same cloud — not `reverse_ind`, which runs the other way and has
  length `n_point` of the *unsegmented* cloud. Padded rows are skipped and `i_cir` is written in the original
  indexing. Empty → `rx_points` is used as passed in and `i_cir` indexes it directly
- **`subdiv_flag_in`** *(optional)* — Rays that will be split in the next generation and must not be
  committed now; `[n_ray]`, indexed in the full ray set. Pass the output of [ray_subdivide_flag](#ray_subdivide_flag) for the
  same launch configuration. Empty → no ray is excluded on these grounds
- **`max_path_length`** *(optional)* — Maximum total path length including the leg to the receiver [m]
- **`min_gain_dB`** *(optional)* — Gain at `center_freq[0]` below which a path is not committed, in dB;
  evaluated with free-space path loss and the in-medium loss of the final leg included
- **`min_segments`** *(optional)* — Minimum number of interaction segments (`nSEG`) a ray must carry
  before it can commit, 0 to 255. 0 = no restriction. 1 excludes the launch-sphere beams of the first
  generation, including the sub-beams they spawn, which keep `nSEG = 0` until their first interaction
- **`ignore_direct_path`** *(optional)* — Drop every path that arrives by transmission only
  (`n_ref == 0 && n_sct == 0`, which includes pure LOS); these are covered by [calc_diffraction_gain](#calc_diffraction_gain).
  The test is unconditional: under refraction the traced path is longer than the straight line, so a
  length-based test would let it through and double-count against the diffraction model

### Output:
- **`paths_commit`** — Committed paths, appended to whatever the vector already holds; extended by
  `n_commit` entries. Each carries the 0-based receiver index in `i_cir`, the interaction history of its ray, and the
  transfer coefficients with the receive-side mirror and any in-medium loss applied. Existing entries are
  not modified; if the vector is non-empty its layout must match `paths`

### Returns:
- Number of newly committed paths, `n_commit`

### See also:
- [ray_point_intersect](#ray_point_intersect) (ray-point intersection, produces the pair list)
- [ray_subdivide_flag](#ray_subdivide_flag) (produces `subdiv_flag_in`)
- [ray_progress](#ray_progress) (advance the launch configuration to the next generation)
- [point_cloud_segmentation](#point_cloud_segmentation) (generate `sub_cloud_ind` and `point_ind`)
- [calc_diffraction_gain](#calc_diffraction_gain) (covers the paths removed by `ignore_direct_path`)
- [path](#path) (the per-ray storage object)

---
<a id="ray_init"></a>
## ray_init
Seed a sphere of rays from a point source

Not in: MATLAB, Python

- Launches `n_ray` rays from a point source `O` onto an [icosphere](#icosphere) tessellation, giving near-uniform
  angular coverage of the full sphere (4π sr).
- `n_ray` is quantized to the icosphere grid: `n_div = round(sqrt(n_ray_target / 20))` (min 1) and
  `n_ray = 20 · n_div²`, so the returned count is the closest tessellation to `n_ray_target`, not exact.
- Ray origins sit on a small launch sphere of radius `r0` centered at `O`, not at `O` itself, so the beam
  triangles (`trivec`) have finite extent from the first segment.
- When `mesh` or `rx_points` is supplied, `r0` is auto-sized to 0.8× the distance to the nearest obstacle
  (found along a coarse probe sphere) or receive point, whichever is closer, clamped to ≥ 0.01 m. A receive
  point inside the launch sphere would never be hit by any ray, so it bounds `r0` the same way an obstacle
  does. If neither is within `max_path_length`, or with both omitted, `r0 = 0.01 m`.
- Emits the per-ray medium-state words and distance accumulators consumed by [ray_state_update](#ray_state_update), all
  initialized to the outside-air / zero-distance start state. `path_dir_prev` and the refracted half of
  `acc_dist` are tracked per frequency, since the Snell bend that defines them depends on the material at
  the evaluation frequency. A launched ray is outside a medium, so the initial direction is the geometric
  one and is replicated across all `n_freq` slices of `path_dir_prev`.
- Beam wavefront (`trivec`) and directions (`tridir`, Cartesian) match the [ray_mesh_interact](#ray_mesh_interact) input format.

### Declaration:
```cpp
arma::uword ray_init(
    arma::uword n_ray_target,
    arma::uword n_freq,
    const arma::fmat &orig_pos,
    float max_path_length,
    arma::fmat *orig = nullptr,
    arma::fmat *dest = nullptr,
    arma::fmat *trivec = nullptr,
    arma::fmat *tridir = nullptr,
    arma::Col<short> *mtl_ind_prev = nullptr,
    arma::Col<short> *mtl_ind_current = nullptr,
    arma::Col<short> *mtl_ind_buffer = nullptr,
    arma::fcube *path_dir_prev = nullptr,
    arma::fmat *acc_dist = nullptr,
    std::vector<quadriga_lib::path> *paths = nullptr,
    const arma::fmat &mesh = arma::fmat(),
    const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),
    const arma::fmat &aabb = arma::fmat(),
    const arma::fmat &rx_points = arma::fmat(),
    bool scalar_mode = false);
```

### Inputs:
- **`n_ray_target`** — Desired ray count; quantized to the nearest icosphere grid (see above)
- **`n_freq`** — Number of frequency bins allocated per path in `paths`; must be ≥ 1, and at most 127 when `paths`
  is requested (the [path](#path) layout)
- **`orig_pos`** — Point-source (transmitter) position in GCS [m]; `[3, 1]` or `[1, 3]`
- **`max_path_length`** — Maximum ray length [m]; sets `dest` and bounds the launch-sphere probe (floored at 0.01 m)
- **`mesh`** *(optional)* — Triangle mesh faces; see [obj_file_read](#obj_file_read); `[n_mesh, 9]`. Used only to auto-size
  the launch sphere `r0`. Empty → the mesh does not bound `r0`.
- **`sub_mesh_ind`** *(optional)* — Sub-mesh partition offsets for the accelerated intersect; 0-based,
  strictly increasing, first entry 0; passed to [ray_triangle_intersect](#ray_triangle_intersect); `[n_sub]`. Empty → no partitioning
- **`aabb`** *(optional)* — Axis-aligned bounding box per sub-mesh; `[n_sub, 6]`. Requires `sub_mesh_ind`.
  Unlike [ray_progress](#ray_progress), boxes are *not* computed internally when omitted: the probe is a fixed 2880 rays,
  so building them here would usually cost more than it saves. Pass the [triangle_mesh_aabb](#triangle_mesh_aabb) result the
  caller already holds for the tracing loop.
- **`rx_points`** *(optional)* — Receive points in 3D space; `[n_point, 3]`. Used only to bound the launch
  sphere `r0`, so that no receiver starts inside it. Empty → receivers are not considered.
- **`scalar_mode`** *(optional)* — Path storage layout passed to `paths`: `true` = SCALAR (acoustic, one pressure
  coefficient per frequency), `false` = EM (2×2 Jones matrix per frequency)

### Outputs:
- **`orig`** *(optional)* — Ray origins on the launch sphere, `O + r0·d̂`; `[n_ray, 3]`
- **`dest`** *(optional)* — Ray destinations at `max_path_length` from `O`; `[n_ray, 3]`
- **`trivec`** *(optional)* — Beam wavefront triangle vertices relative to origin; `[n_ray, 9]`, matches [ray_mesh_interact](#ray_mesh_interact)
- **`tridir`** *(optional)* — Per-vertex ray directions, Cartesian; `[n_ray, 9]`
- **`mtl_ind_prev`**, **`mtl_ind_current`**, **`mtl_ind_buffer`** *(optional)* — Initial medium-state words for
  [ray_state_update](#ray_state_update), all zeroed (outside air, no flags); `[n_ray]`
- **`path_dir_prev`** *(optional)* — Initial physical ray direction (unit vectors from `O`), one slice per frequency;
  `[n_ray, 3, n_freq]`. Every slice is seeded with the same launch direction. Slice `f` is contiguous, so a
  consumer can alias it as an `[n_ray, 3]` matrix without copying
- **`acc_dist`** *(optional)* — Accumulated in-layer distance, zeroed; `[n_ray, 1 + n_freq]`; col 0 = geometric distance
  (frequency-independent, shared), col `1+f` = refracted distance at frequency `f`
- **`paths`** *(optional)* — Per-ray [path](#path) objects, one per ray; each reinitialized to 0 segments with `n_freq`
  frequency bins in the `scalar_mode` layout, and `length` seeded to `orig_length` (the `O`-to-origin offset);
  `n_ray` entries

### Returns:
- Number of rays generated, `n_ray = 20 · n_div²`

### See also:
- [icosphere](#icosphere) (generates the ray fan, beam wavefront, and directions)
- [ray_triangle_intersect](#ray_triangle_intersect) (launch-sphere sizing and per-segment intersection)
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (generates `sub_mesh_ind`)
- [triangle_mesh_aabb](#triangle_mesh_aabb) (generates `aabb`)
- [ray_mesh_interact](#ray_mesh_interact) (consumes `orig` / `dest` / `trivec` / `tridir`)
- [ray_state_update](#ray_state_update) (consumes the medium-state words, `path_dir_prev`, and `acc_dist`)
- [ray_commit](#ray_commit) (consumes the same `rx_points` when committing paths that reach a receiver)
- [path](#path) (the per-ray storage object populated in `paths`)

---
<a id="ray_mesh_interact"></a>
## ray_mesh_interact
Calculate reflection, transmission, or refraction of EM/acoustic waves at mesh surfaces

Also in: [MATLAB](quadriga_lib_api_mex.md#ray_mesh_interact) · Not in: Python

- One face event per ray: from the first and second hit (FBS, SBS) of [ray_triangle_intersect](#ray_triangle_intersect), the interface
  coefficients between homogeneous isotropic media (TE/TM Fresnel; one scalar pressure coefficient for types 3–5,
  the acoustic simulation with impedance-mapped materials), the outgoing direction and the relaunch segment, and
  optionally the ray tube (`trivec`, `tridir`; the output format matches the input).
- Face sides follow the vertex order: counter-clockwise is the front (right-hand rule). A front-side hit with
  FBS ≠ SBS is air-to-medium, a back-side hit medium-to-air; co-located FBS and SBS with opposing normals are a
  medium-to-medium boundary. Overlapping geometry must be avoided.
- The function sees faces only and assumes air on every side the mesh does not name; [ray_state_update](#ray_state_update) knows
  the medium a ray is in and corrects the result.
- Thin sheets: a material with `thk > 0` makes its faces sheets, a face standing for a layer of that thickness.
  A crossing is one event with the internal multiple-reflection series summed in closed form. Two co-located
  sheets of different materials are a stack, traversed in the order their normals give (the layer hit on its
  front side first); two coincident sheets of one material are one sheet (a double-sided export). At most two
  co-located faces form a stack; a third layer is a separate event. A closed body of a sheet material is a
  hollow box. `thk = 0`, or no `thk` column, gives the traced solid.
- Past the critical angle into a lossless medium (a lossy one has none) the face reflects fully where no `tf` is
  set; with `tf` it passes the leak of its pad. With a ray tube and types 2 or 5, a tube with any vertex past the
  critical angle passes undeviated as a whole.
- The loss inside a traced solid is not applied here ([ray_state_update](#ray_state_update) applies it where the leg closes); a sheet's
  composite includes the loss and the mass term of its layer. No spreading loss is applied.
- The material model, its columns, the rules of use and the limits: the companion page under See also; the CSV format
  of the material table: [Data Formats](formats.md)

### Declaration:
```cpp
void quadriga_lib::ray_mesh_interact(
    int interaction_type,
    double center_freq,
    const arma::Mat<dtype> *orig,
    const arma::Mat<dtype> *dest,
    const arma::Mat<dtype> *mesh,
    const arma::uvec *mtl_ind,
    const std::unordered_map<std::string, std::vector<dtype>> *mtl_prop,
    const arma::u32_vec *fbs_ind,
    const arma::u32_vec *sbs_ind,
    const arma::Mat<dtype> *trivec = nullptr,
    const arma::Mat<dtype> *tridir = nullptr,
    arma::Mat<dtype> *origN = nullptr,
    arma::Mat<dtype> *destN = nullptr,
    arma::Mat<dtype> *fbsN = nullptr,
    arma::Mat<dtype> *sbsN = nullptr,
    arma::Col<dtype> *gainN = nullptr,
    arma::Mat<dtype> *polmatN = nullptr,
    arma::Mat<dtype> *trivecN = nullptr,
    arma::Mat<dtype> *tridirN = nullptr,
    arma::Col<dtype> *fbs_angleN = nullptr,
    arma::Col<dtype> *thicknessN = nullptr,
    arma::Col<dtype> *edge_lengthN = nullptr,
    arma::Mat<dtype> *normal_vecN = nullptr,
    std::vector<uint8_t> *out_typeN = nullptr,
    arma::Mat<dtype> *path_dirN = nullptr,
    bool compact = false,
    arma::u32_vec *ray_indN = nullptr);
```

### Inputs:
- **`interaction_type`** — 0 = EM reflection, 1 = EM transmission, 2 = EM refraction, 3 = scalar reflection, 4 = scalar transmission, 5 = scalar refraction
- **`center_freq`** — Center frequency in [Hz]; for types 3–5 the acoustic frequency
- **`orig`**, **`dest`** — Ray origin and destination in GCS; `[n_ray, 3]`
- **`mesh`** — Triangle mesh faces; see [obj_file_read](#obj_file_read); `[n_mesh, 9]`
- **`mtl_ind`** — 1-based material index per face (the `csv_ind` output of [obj_file_read](#obj_file_read)); `[n_mesh]`.
  0 = face has no material (air). NULL → all faces treated as air.
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read));
  each value has length `n_mtl`. NULL → air defaults used.
- **`fbs_ind`**, **`sbs_ind`** — 1-based mesh face indices per ray (0 = no hit); `[n_ray]`
- **`trivec`** *(optional)* — Beam wavefront triangle vertices relative to origin; `[n_ray, 9]`, order `[v1x v1y v1z v2x v2y v2z v3x v3y v3z]`
- **`tridir`** *(optional)* — Vertex-ray directions; `[n_ray, 6]` for spherical `[v1az v1el v2az v2el v3az v3el]` or `[n_ray, 9]` for Cartesian
- **`compact`** *(optional)* — If `true`, no-hit rays are dropped and `n_rayN ≤ n_ray`. If
  `false` (default), all rays are kept (`n_rayN = n_ray`) and no-hit rays are written as a transparent pass-through
  (gain 1, identity `polmat`, `out_type = 0`).

### Outputs:
- **`origN`** *(optional)* — New origins, nudged off the face along the travel direction by 8 float ULP of the hit point's
  coordinate magnitude (past the SBS of a co-located pair, except for reflection); `[n_rayN, 3]`
- **`destN`** *(optional)* — New destinations along the outgoing direction; `[n_rayN, 3]`
- **`fbsN`**, **`sbsN`** *(optional)* — First/second interaction points in GCS; `[n_rayN, 3]`
- **`gainN`** *(optional)* — Linear power gain of the interaction, derived from `polmatN`; `[n_rayN]`
- **`polmatN`** *(optional)* — Polarization transfer matrix of amplitude coefficients that carry the interaction gain. Types 0–2:
  interleaved complex, col-major `[ReVV ImVV ReHV ImHV ReVH ImVH ReHH ImHH]`, labels `<out><in>` (= `<rx><tx>`), the Jones matrix `J = [VV VH; HV HH]`
  acting as `e_out = J · e_in`, the incoming V/H basis from the incident direction and the outgoing one from
  `path_dirN` (`eH = ẑ × k̂` normalized, `eV = eH × k̂`); `[8, n_rayN]`. Types 3–5: `[Re Im]` of the scalar pressure
  coefficient; `[2, n_rayN]`. A transmitted coefficient includes the entered material's `interface_gain`.
- **`trivecN`**, **`tridirN`** *(optional)* — Updated beam geometry/direction (format matches input); empty if inputs not provided
- **`fbs_angleN`** *(optional)* — Incidence angle at FBS in rad, the angle to the face (≥ 0 for a front-side hit); `[n_rayN]`
- **`thicknessN`** *(optional)* — Geometric FBS-to-SBS distance; `[n_rayN]`. Unrelated to the material `thk` column:
  this is what the mesh measured, `thk` is what the material table authored.
- **`edge_lengthN`** *(optional)* — Max edge length of ray tube triangle at new origin (∞ if partial hit); `[n_rayN]`
- **`normal_vecN`** *(optional)* — FBS and SBS normal vectors `[Nx_F Ny_F Nz_F Nx_S Ny_S Nz_S]`; `[n_rayN, 6]`
- **`out_typeN`** *(optional)* — Interaction type code, bit-encoded (`qd::bits<uint8_t>`); `[n_rayN]`
   |  Bit | Meaning                                                                 |
   | :--: | ----------------------------------------------------------------------- |
   |   0  | OK flag (0 = no valid interaction / undefined)                          |
   |   1  | Front-side flag — meaning depends on bits 2 and 6, see below            |
   |   2  | Co-located FBS/SBS flag (1 = single point, required for media-to-media) |
   |   3  | Same-direction flag (FBS and SBS normals point the same way)            |
   |   4  | Corner-hit flag (FBS/SBS faces not parallel)                            |
   |   5  | Total-reflection flag (also set when a transmission factor forced it)   |
   |   6  | Thin-sheet flag (at least one of FBS/SBS is a `thk > 0` material)       |

   Bit 1 by context:
   | Context                                     | Bit 1 = 1 means                               |
   | ------------------------------------------- | --------------------------------------------- |
   | Solid (bit 6 = 0)                           | Front-side hit on FBS (o→i, or M2 hit first)  |
   | Isolated sheet (bit 6 = 1, bit 2 = 0)       | Front-side hit on FBS; informational only     |
   | Sheet glued to a solid (exactly one sheet)  | Front-side hit on the **solid** face          |
   | Two co-located sheets                       | FBS traversed first (0 = SBS traversed first) |

   Reachable composite values (add 32 for the total-reflection variant):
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

   Codes 69 and 71 each stand for three cases, which [ray_state_update](#ray_state_update) tells apart from the materials of the two
   faces. Total reflection occurs with bit 6 only for a glued pair. Bit 7 is unused.
- **`path_dirN`** *(optional)* — Refraction-correct path direction: mirror for types 0/3, Snell direction for types 1/2/4/5; `[n_rayN, 3]`.
  For undeviated transmission (types 1/4) this is the *refracted* direction, which differs from the geometric continuation
  (along the incoming ray) used for `origN`/`destN`; it lets downstream code recover the true transmission angle.
  No ray bends into a mass-law medium (`m > 0`). The wave in it is held: into air or another mass-law body it keeps its
  direction, into a medium without the mass column it is refracted as a wave from air.
- **`ray_indN`** *(optional)* — 0-based input ray index for each output ray (inverse of the internal compaction map; order-preserving); `[n_rayN]`

### See also:
- [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md) (companion document)
- [obj_file_read](#obj_file_read) (for loading `mesh` and `mtl_prop` from OBJ file)
- [ray_state_update](#ray_state_update) (inside/outside state machine)
- [icosphere](#icosphere) (for generating beams)
- [ray_triangle_intersect](#ray_triangle_intersect) (for computing FBS and SBS positions)
- [ray_point_intersect](#ray_point_intersect) (for calculating beam interactions with sampling points)

---
<a id="ray_point_intersect"></a>
## ray_point_intersect
Calculate intersections of ray beams with points in 3D space

Also in: [MATLAB](quadriga_lib_api_mex.md#ray_point_intersect) · [Python](quadriga_lib_api_python.md#ray_point_intersect)

- Models rays as volumetric beams defined by a triangular wavefront that diverges from the origin, enabling energy spread simulation.
- Reports, for each point, the list of 0-based ray indices whose beam intersects that point.
- The primary output is a flat CSR pair (`hit_ind`, `hit_offset`); the ray indices of point `i` are `hit_ind[hit_offset[i] .. hit_offset[i+1]-1]`.
- All outputs are optional and are only computed when a non-NULL pointer is passed.
- All internal computations use single precision; with `double` input, coordinates are taken relative to the
  median of the points before rounding, so the precision depends on the size of the scene, not on its distance from
  the coordinate origin (e.g. UTM coordinates)

### Declaration:
```cpp
void quadriga_lib::ray_point_intersect(
    const arma::Mat<dtype> &points,
    const arma::Mat<dtype> &orig,
    const arma::Mat<dtype> &trivec,
    const arma::Mat<dtype> &tridir,
    std::vector<unsigned> *hit_ind = nullptr,
    arma::u32_vec *hit_offset = nullptr,
    arma::u32_vec *hit_count = nullptr,
    std::vector<arma::u32_vec> *hits_per_point = nullptr,
    const arma::u32_vec &sub_cloud_ind = arma::u32_vec(),
    int use_kernel = 0,
    int gpu_id = 0);
```

### Inputs:
- **`points`** — 3D point cloud coordinates; `[n_points, 3]`
- **`orig`** — Ray origin positions in global Cartesian coordinates; `[n_ray, 3]`
- **`trivec`** — Vectors from ray origin center to triangular wavefront vertices, order `[v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z]`; `[n_ray, 9]`
- **`tridir`** — Direction vectors of the three vertex-rays in Cartesian coordinates (need not be normalized), order `[d1x, d1y, d1z, d2x, d2y, d2z, d3x, d3y, d3z]`; `[n_ray, 9]`
- **`sub_cloud_ind`** *(optional)* — Segment boundary indices for the point cloud (see [point_cloud_segmentation](#point_cloud_segmentation)); sub-clouds
  need not be aligned to the SIMD vector size (padding with `vec_size` is optional and only improves speed); `[n_sub]`
- **`use_kernel`** *(optional)* — Compute kernel selector; throws if unavailable and for other values:
  - 0 = auto: CUDA for large problems (`n_points >= 1e4` and `n_points * n_ray >= 1e8`) when CUDA is available and
    can take the sub-clouds, else AVX2, else GENERIC
  - 1 = GENERIC, 2 = AVX2, 3 = CUDA (at most 65535 sub-clouds)
- **`gpu_id`** *(optional)* — CUDA device ID; ignored when not using CUDA

### Outputs:
- **`hit_ind`** *(optional)* — Flat list of 0-based ray indices, grouped by point; written by the compute kernel without an intermediate copy; `[n_hit]`
- **`hit_offset`** *(optional)* — Start of each point's block within `hit_ind`, last element is `n_hit`; `[n_points + 1]`
- **`hit_count`** *(optional)* — Number of rays intersecting each point, equals `hit_offset[i+1] - hit_offset[i]`; `[n_points]`
- **`hits_per_point`** *(optional)* — Per-point list of 0-based ray indices; allocates one `arma::u32_vec` per non-empty point, so only request it when the split form is actually needed; `[n_points]`

### See also:
- [icosphere](#icosphere) (generate ray beams)
- [point_cloud_segmentation](#point_cloud_segmentation) (generate sub-cloud index)
- [subdivide_rays](#subdivide_rays) (subdivide beams into sub-beams)
- [ray_triangle_intersect](#ray_triangle_intersect) (ray–triangle intersection)
- [ray_mesh_interact](#ray_mesh_interact) (beam–mesh interaction)

---
<a id="ray_progress"></a>
## ray_progress
Advance a ray set by one interaction, spawning reflected, transmitted, and subdivided rays

Not in: MATLAB, Python

- Consumes a launch configuration (origins, destinations, per-ray medium state, and [path](#path) storage) and
  returns the next iteration: for every ray that hits the mesh, its reflected and/or transmitted
  continuation(s), plus the four sub-beams of any ray flagged for subdivision. Rays that miss, fall below
  `min_gain_dB`, or reach an interaction, reflection or transmission limit are terminated — unless they
  are flagged for subdivision, which takes precedence and is evaluated first.
- The full pipeline per call is: intersect ([ray_triangle_intersect](#ray_triangle_intersect)) → subdivision flag ([ray_subdivide_flag](#ray_subdivide_flag))
  → subdivision ([subdivide_rays](#subdivide_rays)) → compaction → interaction ([ray_mesh_interact](#ray_mesh_interact)) → state resolve
  ([ray_state_update](#ray_state_update)) for a reflection pass and a transmission/refraction pass → assembly.
- The subdivision decision is taken on the full ray set, before the interaction is evaluated and before the
  launch configuration is compacted. A flagged ray is split and does not take part in the interaction passes
  this generation; its sub-beams are re-intersected in the next one.
- The function returns per-stage counts (see Returns); the new configuration holds `n_out = 4·n_subdiv + n_reflect + n_transmit`
  rays, which may exceed or fall short of the `n_ray` passed in.
- An empty returned launch configuration (`orig.n_rows == 0`) signals end of trace; a subsequent call with an empty orig throws.
- Memory is sized for the worst case but committed lazily: the output is built in a worst-case-sized buffer
  committed on first write, the launch configuration is compacted once — on the intersect result and the
  subdivision flag together — before the expensive passes, and dead intermediates are released as the
  function proceeds, so peak footprint stays close to one generation.
  Designed for `n_ray` up to ~10^8; the ray index is 32-bit, so `n_ray` is capped at 2^32-1.
- Geometry is traced once, at the reference frequency `center_freq[0]`. For the remaining frequencies
  only the polarization/gain coefficient is recomputed and folded into each [path](#path); the per-frequency
  refracted direction and in-medium distance are approximated by the reference-frequency values (see the
  note on `center_freq`).
- Beam subdivision and beam-front updates are active only when `trivec` and `tridir` are supplied;
  otherwise rays are traced as infinitesimal.
- The ray-mesh intersection can be delegated: pass `n_interact_in`, `fbs_ind_in` and `sbs_ind_in`
  to reuse a [ray_triangle_intersect](#ray_triangle_intersect) result. When the intersection is delegated, `sub_mesh_ind` and `aabb` are unused —
  they only accelerate the internal intersector — validation is skipped in this case and the parameters may be omitted.
- The subdivision decision can likewise be delegated via `subdiv_flag_in`, which a shading pass needs so it
  does not commit beams that reappear as sub-beams. When supplied it is the authority on what gets split;
  see the input description for what that overrides.
- [ray_subdivide_flag](#ray_subdivide_flag) never flags a ray with `fbs_ind` = 0, because there is no face to project the beam
  tube onto. The internal decision therefore never subdivides a ray that missed the mesh; only a delegated
  flag reaches that case.

### Declaration:
```cpp
std::array<unsigned, 4> quadriga_lib::ray_progress(
    const arma::fmat &mesh,
    const arma::uvec &mtl_ind,
    const std::unordered_map<std::string, std::vector<float>> &mtl_prop,
    const arma::fvec &center_freq,
    const arma::fmat &orig_pos,
    arma::fmat &orig,
    arma::fmat &dest,
    arma::Col<short> &mtl_ind_prev,
    arma::Col<short> &mtl_ind_current,
    arma::Col<short> &mtl_ind_buffer,
    arma::fcube &path_dir_prev,
    arma::fmat &acc_dist,
    std::vector<quadriga_lib::path> &paths,
    arma::fmat *trivec = nullptr,
    arma::fmat *tridir = nullptr,
    const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),
    const arma::fmat &aabb = arma::fmat(),
    uint8_t max_interactions = 20,
    uint8_t max_reflections = 10,
    uint8_t max_transmissions = 10,
    uint8_t max_subdivisions = 2,
    float min_gain_dB = -140.0f,
    float subdivision_tolerance = 3.0f,
    float thin_slab_threshold = 0.15f,
    bool refraction_mode = true,
    bool scalar_mode = false,
    const arma::u32_vec &n_interact_in = arma::u32_vec(),
    const arma::u32_vec &fbs_ind_in = arma::u32_vec(),
    const arma::u32_vec &sbs_ind_in = arma::u32_vec(),
    const std::vector<bool> &subdiv_flag_in = std::vector<bool>());
```

### Inputs:
- **`mesh`** — Triangle mesh faces; see [obj_file_read](#obj_file_read); `[n_mesh, 9]`
- **`mtl_ind`** — 1-based material index per face (the `csv_ind` output of [obj_file_read](#obj_file_read)); `[n_mesh]`. 0 = air
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read)); each value has length `n_mtl` (max 16383)
- **`center_freq`** — Center frequencies in [Hz], in scalar mode the acoustic frequencies; `[n_freq]`, 1 to 127 entries. `center_freq[0]` is the reference frequency that defines the traced geometry
- **`orig_pos`** — Point-source (transmitter) position in GCS [m]; `[3, 1]` or `[1, 3]`; used to recompute path length at new sub-beam origins
- **`sub_mesh_ind`** *(optional)* — Sub-mesh partition offsets for the accelerated intersect; 0-based, strictly increasing,
  first entry 0; passed to [ray_triangle_intersect](#ray_triangle_intersect); `[n_sub]`. Empty → no partitioning
- **`aabb`** *(optional)* — Axis-aligned bounding box per sub-mesh; `[n_sub, 6]`. Requires `sub_mesh_ind`.
  Empty with a partition present → boxes are computed internally via [triangle_mesh_aabb](#triangle_mesh_aabb)
- **`max_interactions`** *(optional)* — Total interactions (segments) per ray before termination, 0 to 255. 0 disables tracing (returns 0 rays)
- **`max_reflections`** *(optional)* — Reflections per ray, 0 to 255. 0 skips the reflection pass
- **`max_transmissions`** *(optional)* — Transmissions / refractions per ray, 0 to 255. 0 skips the transmission pass
- **`max_subdivisions`** *(optional)* — Beam subdivisions per ray, 0 to 255. 0 (or no beam mode) disables subdivision.
  Not applied when `subdiv_flag_in` is given — the caller owns termination in that case, and the per-path
  counter `n_sub` saturates at 255 instead of wrapping
- **`min_gain_dB`** *(optional)* — Path gain below which a continuation is not launched, in dB; the gain is the accumulated
  per-path gain times the interaction gain, at `center_freq[0]` and including the free-space loss of the path length
- **`subdivision_tolerance`** *(optional)* — Maximum beam-tube edge length before a ray is subdivided, in [m]; must be > 0
- **`thin_slab_threshold`** *(optional)* — Thin-slab (Fabry-Pérot) resolve threshold forwarded to [ray_state_update](#ray_state_update) as its `eps`, 0 to 1; see there. Default 0.15
- **`refraction_mode`** *(optional)* — `true` = refraction (Snell-bent transmission), `false` = straight-path transmission
- **`scalar_mode`** *(optional)* — `true` = scalar (acoustic) layout, `false` = EM (2×2 Jones). Must match the layout of `paths`
- **`n_interact_in`** *(optional)* — Externally computed intersection count per ray from [ray_triangle_intersect](#ray_triangle_intersect); `[n_ray]`.
  When given, the internal intersector is skipped and `fbs_ind_in` and `sbs_ind_in` become mandatory
- **`fbs_ind_in`** *(optional)* — Externally computed 1-based index of the first intersected mesh element, 0 = none; `[n_ray]`.
  Must be non-zero wherever `n_interact_in` is non-zero.
- **`sbs_ind_in`** *(optional)* — Externally computed 1-based index of the second intersected mesh element, 0 = none; `[n_ray]`
- **`subdiv_flag_in`** *(optional)* — Flags that mark rays for subdivision; `[n_ray]`, indexed in the full ray
  set (unlike everything else, which is compacted first). When supplied it is the authority on what gets
  subdivided: a flagged ray is split regardless of whether it hit the mesh, how often it has already been
  subdivided, or whether it is travelling inside a medium, and `subdivision_tolerance` is unused. Pass the
  output of [ray_subdivide_flag](#ray_subdivide_flag) to reproduce the internal decision exactly; a hand-built list overrides it.
  Requires beam mode; conflicts with `max_subdivisions` = 0

### In/out (launch configuration, updated in place; [n_ray, …] on entry, [n_out, …] on return):
- **`orig`** — Ray origins in GCS; `[n_ray, 3]`. Defines `n_ray`; must be non-empty
- **`dest`** — Ray destinations in GCS; `[n_ray, 3]`
- **`mtl_ind_prev`**, **`mtl_ind_current`**, **`mtl_ind_buffer`** — Medium-state words (bit-masked: `mat = w & 0x3FFF`, flags in bits 14 and 15, see [ray_state_update](#ray_state_update)); `[n_ray]`
- **`path_dir_prev`** — Physical ray direction entering the current segment (unit vectors), one slice per
  frequency; `[n_ray, 3, n_freq]`. The Snell bend that defines this direction depends on the material at the
  evaluation frequency, so a dispersive medium gives a different direction in every slice. Outside a medium
  all slices hold the same geometric direction
- **`acc_dist`** — Accumulated in-layer distance; `[n_ray, 1 + n_freq]`; col 0 = geometric distance,
  col `1+f` = refracted distance at frequency `f`. The geometric column is shared because the traced polyline
  is the base-frequency geometry by construction; only the refracted length varies with frequency. Inside a
  medium both include the relaunch offset of the last event (a few float ulp of the coordinate, about 1 µm
  per metre), so the leg the next event measures from `orig` adds up to the leg from the hit point
- **`paths`** — Per-ray [path](#path) objects; `n_ray` entries. Frequency count and layout must match
  `center_freq` and `scalar_mode`. Terminated paths are freed; surviving paths carry the appended
  interaction segment and the updated polarization product
- **`trivec`** *(optional)* — Beam wavefront triangle vertices relative to origin; `[n_ray, 9]`. Must be supplied together with `tridir`; empty / NULL disables beam tracing
- **`tridir`** *(optional)* — Vertex-ray directions, Cartesian; `[n_ray, 9]`

### Returns:
- Per-stage ray counts `{n_hit, n_subdiv, n_reflect, n_transmit}`:
  - **`n_hit`** — rays that hit the mesh, i.e. `n_interact != 0`, counted before any compaction
  - **`n_subdiv`** — rays flagged for subdivision, each expanded into 4 sub-beams. Not a subset of
    `n_hit`: a delegated flag may mark rays that missed the mesh, so the two counts are independent
  - **`n_reflect`** — reflected continuations launched
  - **`n_transmit`** — transmitted / refracted continuations launched
- Only rays that hit the mesh *and* were not subdivided reach the interaction passes, so
  `n_reflect + n_transmit` is bounded by twice that number, not by `2·n_hit`.

### See also:
- [ray_init](#ray_init) (produces the initial launch configuration this function advances)
- [ray_triangle_intersect](#ray_triangle_intersect) (first/second interaction points)
- [ray_mesh_interact](#ray_mesh_interact) (per-interaction Fresnel/Jones result)
- [ray_state_update](#ray_state_update) (inside/outside state machine and thin-slab resolution)
- [ray_subdivide_flag](#ray_subdivide_flag) (per-ray subdivision decision, delegated via `subdiv_flag_in`)
- [subdivide_rays](#subdivide_rays) (adaptive beam-tube refinement)
- [path](#path) (per-ray storage object accumulated across generations)

---
<a id="ray_state_update"></a>
## ray_state_update
Per-ray medium state machine with closed-form thin-slab (Fabry-Pérot) resolution

Not in: MATLAB, Python

- Corrects the per-event `gainN` / `polmatN` of [ray_mesh_interact](#ray_mesh_interact) with the medium each ray is known to be in,
  and carries that state from event to event in three state words per ray (table below) and the in-medium path
  lengths (`acc_dist_*`):
  - the face is re-evaluated at the incidence of the direction the wave has (`path_dir_prev`) instead of the
    traced segment (the virtual hit point, VBS), with total reflection and the continuation direction;
  - the in-medium attenuation and excess phase of the leg the ray leaves are applied;
  - the internal bounce series of a traced parallel layer is summed in closed form, `S = 1/(1 − r_near·r_far·φ²)`
    per polarization, where its round-trip amplitude `ρ = |r_near·r_far|·|φ|²` is at least `eps`; otherwise the
    bounces are left to the tracer as further events. A body's verdict is taken once, at the first event that
    closes a leg in it;
  - a thin-sheet crossing is re-resolved against the media the state reports (a sheet inside a medium has that
    medium on both sides; [ray_mesh_interact](#ray_mesh_interact) assumed air).
- Called twice per event by the tracer ([ray_progress](#ray_progress), [calc_diffraction_gain](#calc_diffraction_gain)): for the reflect pass
  (`interaction_type` 0 or 3) and for the transmit pass (1, 2, 4, 5), each with the outputs of
  [ray_mesh_interact](#ray_mesh_interact) for that type.
- Without state words every ray starts in air and each event is corrected on its own.

### Declaration:
```cpp
void quadriga_lib::ray_state_update(
    int interaction_type,
    double center_freq,
    const arma::Mat<dtype> *orig,
    const arma::Mat<dtype> *dest,
    const arma::Mat<dtype> *fbsN,
    const arma::Mat<dtype> *sbsN,
    const arma::u32_vec *n_interact,
    const arma::Col<dtype> *fbs_angleN,
    const arma::Mat<dtype> *normal_vecN,
    const std::vector<uint8_t> *out_typeN,
    const std::unordered_map<std::string, std::vector<dtype>> *mtl_prop,
    const arma::Col<short> *mtl_ind_fbsN,
    const arma::Col<short> *mtl_ind_sbsN,
    const arma::Col<short> *mtl_ind_prev_in = nullptr,
    const arma::Col<short> *mtl_ind_current_in = nullptr,
    const arma::Col<short> *mtl_ind_buffer_in = nullptr,
    const arma::Mat<dtype> *path_dir_prev = nullptr,
    const arma::Col<dtype> *acc_dist_geometric = nullptr,
    const arma::Col<dtype> *acc_dist_refracted = nullptr,
    arma::Col<short> *mtl_ind_prev_outN = nullptr,
    arma::Col<short> *mtl_ind_current_outN = nullptr,
    arma::Col<short> *mtl_ind_buffer_outN = nullptr,
    arma::Col<dtype> *gainN = nullptr,
    arma::Mat<dtype> *polmatN = nullptr,
    arma::Mat<dtype> *path_dirN = nullptr,
    arma::Col<dtype> *acc_dist_geometricN = nullptr,
    arma::Col<dtype> *acc_dist_refractedN = nullptr,
    std::vector<uint8_t> *resolved_typeN = nullptr,
    const arma::u32_vec *ray_indN = nullptr,
    double eps = 0.15,
    arma::Mat<dtype> *origN = nullptr,
    arma::Mat<dtype> *destN = nullptr,
    const arma::Mat<dtype> *tridir = nullptr,
    arma::Mat<dtype> *tridirN = nullptr,
    const std::vector<uint8_t> *verdict_inN = nullptr,
    std::vector<uint8_t> *verdict_outN = nullptr);
```

### Inputs:
- **`interaction_type`** — 0 EM reflection, 1 EM transmission, 2 EM refraction, 3 scalar reflection, 4 scalar transmission, 5 scalar refraction
- **`center_freq`** — Center frequency in [Hz]; for types 3–5 the acoustic frequency
- **`orig`**, **`dest`** — Ray origin, destination, full ray set; `[n_ray, 3]`, read at `g = ray_indN[i]`
- **`fbsN`**, **`sbsN`**  — First and second interaction points, compact set; `[n_rayN, 3]`
- **`n_interact`** — Mesh-hit count per ray, full ray set; `[n_ray]`
- **`fbs_angleN`** — Incidence angle at FBS (the angle to the face, as [ray_mesh_interact](#ray_mesh_interact) writes it), compact set; `[n_rayN]`
- **`normal_vecN`** — FBS and SBS normals `[Nx_F Ny_F Nz_F Nx_S Ny_S Nz_S]`, compact set; `[n_rayN, 6]`; required.
  The plane of the VBS, and the test whether the two faces of an entry are parallel.
- **`out_typeN`** — Interaction type code from [ray_mesh_interact](#ray_mesh_interact), compact set; `[n_rayN]`. Its total-reflection
  bit is re-evaluated at the VBS angle; a thin-sheet code takes the sheet path.
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read)); at most
  16383 materials.
- **`mtl_ind_fbsN`**, **`mtl_ind_sbsN`** — Material indices of the FBS / SBS faces, compact set; `[n_rayN]` (0 = air).
  The sheet case of a hit is re-derived from the code and the two faces' materials.
- **`mtl_ind_prev_in`**, **`mtl_ind_current_in`**, **`mtl_ind_buffer_in`** *(optional)* — State words, full ray set; `[n_ray]`,
  read at `g`, never written. NULL reads as state `0` (in air, no flags). Pass the words an earlier call wrote
  through unchanged.
   | Word                 | Bits 0-13                          | Bit 14                                        | Bit 15                    |
   | -------------------- | ---------------------------------- | --------------------------------------------- | ------------------------- |
   | `mtl_ind_current`    | medium the ray is in, 0 = air      | bent: the leg follows a bend traced with type 2 or 5; zero in air | the leg's series was summed |
   | `mtl_ind_prev`       | medium the leg was entered from, or the sheet crossed or reflected off | a sheet in this word lies inside the current medium; with a solid, the face into the current medium was evaluated at a real-invariant cosine | the leg's faces are not parallel |
   | `mtl_ind_buffer`     | deferred medium                    | followed, with a zero index: the leg began at a reflection that left the series to the tracer. With an index: the layer of an ordered stack behind the ray that the previous-medium word does not name | clear |
   | `mtl_ind_buffer`     | thickness code, bits 0-14          | (part of the code)                            | set: mass-crossed         |

   Under bit 15 the buffer word is the normal thickness, as a logarithmic code, of a mass-law leg closed on the way
   into the current one (bonded mass-law bodies are one plate); it is exempt from the material range check.
- **`path_dir_prev`** *(optional)* — Physical ray direction entering this segment, full ray set; `[n_ray, 3]`
- **`acc_dist_geometric`** *(optional)* — Accumulated geometric in-layer distance carried into this call, full ray set; `[n_ray]`.
  NULL reads as 0. Frequency-independent, so a multi-frequency caller keeps one instance.
- **`acc_dist_refracted`** *(optional)* — Accumulated refracted (VBS) in-layer distance carried into this call, full ray set; `[n_ray]`.
  NULL reads as 0. Frequency-dependent (the bend follows the material at `center_freq`), so a
  multi-frequency caller keeps one instance per frequency.
- **`ray_indN`** *(optional)* — Compact-to-full ray index map; `[n_rayN]` to `[n_ray]`; NULL = identity (`n_ray == n_rayN`)
- **`eps`** *(optional)* — Threshold on the round-trip amplitude `ρ` (`ρ ≥ 0`, not bounded by one: next to a lossy or
  evanescent layer a face can reflect more than one in amplitude): a series is summed where `ρ ≥ eps` and left to
  the tracer where `ρ < eps`. `eps = 0` always sums (for callers that cannot re-emit); `eps ≥ 1` leaves every series
  with `ρ < eps` to the tracer. A layer whose faces are known not to be parallel is left to the tracer for any
  `eps > 0`. A thin sheet's own series is always summed (there is no interior to trace); `eps` gates the host layer
  a sheet lies in. Default `0.15`.
- **`verdict_inN`** *(optional)* — The verdict of each event as an earlier call on the same events wrote it to
  `verdict_outN`, compact set; `[n_rayN]`. Where given, a series is summed exactly where the entry is nonzero and
  `eps` is not read: a multi-frequency caller hands the base frequency's verdicts to the other frequencies, whose
  traced paths are the base frequency's. NULL: this call decides by `eps`.
- **`tridir`** *(optional)* — Vertex-ray directions of the beam entering this segment, Cartesian, as handed to
  [ray_mesh_interact](#ray_mesh_interact); `[n_ray, 9]`. Given together with `tridirN`; requires `origN` and `destN`

### Outputs:
- **`mtl_ind_prev_outN`**, **`mtl_ind_current_outN`**, **`mtl_ind_buffer_outN`** *(optional)* — Updated state words (layout
  above), compact set; `[n_rayN]`. The previous-medium word may hold a sheet: the boundary behind the ray, never a
  medium it travels in. NULL skips the write.
- **`gainN`** *(optional, in/out)* — Per-interaction linear power gain, updated in place; `[n_rayN]`. Kept consistent
  with `polmatN`. A killed ray (`resolved_typeN == 0`) has `gainN = 0` and an all-zero `polmatN`.
- **`polmatN`** *(optional, in/out)* — Polarization transfer matrix, updated in place; `[8, n_rayN]` for EM mode,
  `[2, n_rayN]` for scalar mode, layout and basis as in [ray_mesh_interact](#ray_mesh_interact). On return it also carries the
  in-medium attenuation and excess phase of the leg the ray leaves and, where the series was summed, the factor
  `S`. Spreading loss stays excluded, so the matrix is the complete per-event Jones factor. Where the series is
  left to the tracer the matrix carries the first pass only, and the bounces arrive as further events. At a
  thin-sheet crossing the matrix is replaced by the composite for the media the state reports.
- **`path_dirN`** *(optional, in/out)* — Continuation direction, corrected in place by the VBS construction, compact set; `[n_rayN, 3]`
- **`origN`**, **`destN`** *(optional, in/out)* — The relaunch segment [ray_mesh_interact](#ray_mesh_interact) built, compact set;
  `[n_rayN, 3]`, given together. With a refracting type (2, 5) that segment was bent at a real angle in the
  medium the ray leaves. Where this function writes the direction of a wave out of a lossy medium whose
  in-medium cosine it recovered (a bare exit, a glued exit, a transition into another solid), both points
  are put on one line along `path_dirN`, through the SBS of a co-located pair and the FBS otherwise. Every
  other ray, and every other type, is left untouched. A multi-frequency caller passes them on the call that
  defines the geometry only.
- **`tridirN`** *(optional, in/out)* — Vertex-ray directions leaving, Cartesian, compact set; `[n_rayN, 9]`.
  Corrected together with `origN` and `destN`: each vertex ray gets the construction of the spine from its
  own direction in `tridir`. If one of the three cannot be formed, the ray keeps the geometry it had.
- **`verdict_outN`** *(optional)* — Per event, 1 where this call summed a bounce series and 0 where it left the
  bounces to the tracer, compact set; `[n_rayN]`. NULL skips the write.
- **`acc_dist_geometricN`** *(optional)* — Accumulated geometric distance leaving this call, compact set; `[n_rayN]`. NULL skips the write.
  Where the ray goes on inside a medium it includes the relaunch offset of [ray_mesh_interact](#ray_mesh_interact) (`origN` lies that
  far past the point the ray left at), so the next leg, measured from `origN`, adds up to the leg from the hit point.
- **`acc_dist_refractedN`** *(optional)* — Accumulated refracted (VBS) distance leaving this call, compact set; `[n_rayN]`. NULL skips the write.
  It includes the relaunch offset the same way, projected onto the direction the wave has (exact for parallel faces).
- **`resolved_typeN`** *(optional)* — Resolved interaction-type code, bit-encoded (`qd::bits<uint8_t>`),
  compact set; `[n_rayN]`. 0 = ray killed. NULL skips the write. May be `out_typeN`, which is then updated in place.
   | Bit  | Flag        | Meaning                                                                        |
   | :--: | :---------: | ------------------------------------------------------------------------------ |
   |   0  | ok          | OK flag (0 = a deferred medium is pending in the buffer word)                  |
   |   1  | vbs         | VBS correction (gain/polmat corrected at the VBS instead of FBS/SBS)           |
   |   2  | resolve     | Internal multi-bounce series accounted for (expect no further internal bounces) |
   |   3  | inside      | Inside-object flag (1 = ray continues inside, 0 = continues outside)           |
   |   4  | fix         | Fix flag (the exit face names another medium than the state, or a sheet event met a deferred medium) |
   |   5  | tir         | Total-reflection flag (also set when a transmission factor forced reflection)  |
   |   6  | trans/sheet | See the qualification below                                                    |
   |   7  | refl        | Reflection flag (0 = transmission/refraction, 1 = reflection/scattering)       |

   Bit 6 is qualified by bit 2 (a transparent interface sums no series, and scattering is not implemented):
   | Bit 6 | Bit 2 | Meaning                                                                       |
   | :---: | :---: | ----------------------------------------------------------------------------- |
   |   1   |   0   | Transparent interface (transmission) / scatter (reflection)                   |
   |   1   |   1   | **Thin-sheet crossing**                                                       |

   In the thin-sheet region bit 1 carries the glued verdict instead of the VBS flag (a sheet is always
   re-resolved at the VBS angle):
   | Bit 1 (sheet region) | Meaning                                                                |
   | :------------------: | ---------------------------------------------------------------------- |
   |          0           | Isolated — the same medium bounds both sides of the sheet              |
   |          1           | Glued — the two bounding media differ                                  |

   The sheet region reports the resolved state, not the sheet topology. The codes 69 and 71 below are unrelated
   to the `out_typeN` codes of the same value.
   Reachable composite values for transmission / refraction:
   |  Dec | Hex  | FIX  |   TIR   | Flags set                  | Meaning                                            |
   | :--: | :--: | :--: | :-----: | -------------------------- | -------------------------------------------------- |
   |    9 | 0x09 |   —  |    41   | inside, ok                 | o-i entry, OR i-i transition (refr. 2/5, FBS==VBS) |
   |    8 | 0x08 |   —  |    40   | inside                     | o-i entry, deferred buffer set (overlap/edge)      |
   |   11 | 0x0B |  27  |  43, 59 | inside, vbs, ok            | i-i transition (undev. 1/4, VBS relocated)         |
   |   13 | 0x0D |  29  |  45, 61 | inside, resolve, ok        | i-i transition + slab series (refr. 2/5, FBS==VBS) |
   |   15 | 0x0F |  31  |  47, 63 | inside, resolve, vbs, ok   | i-i transition + slab series (undev. 1/4, VBS)     |
   |    1 | 0x01 |  17  |  33, 49 | ok                         | i-o exit (refr. 2/5, FBS==VBS)                     |
   |    3 | 0x03 |  19  |  35, 51 | vbs, ok                    | i-o exit (undev. 1/4, VBS relocated)               |
   |    5 | 0x05 |  21  |  37, 53 | resolve, ok                | i-o exit + slab series (refr. 2/5, FBS==VBS)       |
   |    7 | 0x07 |  23  |  39, 55 | resolve, vbs, ok           | i-o exit + slab series (undev. 1/4, VBS)           |
   |   73 | 0x49 |  89  |     —   | trans, inside, ok          | ignore-hit / same-medium pass, no gain change      |
   |   72 | 0x48 |  88  |     —   | trans, inside              | nested pass-through, buffer deferred               |
   |   65 | 0x41 |   —  |     —   | trans, ok                  | advance to ray destination, identity interface     |
   |   69 | 0x45 |   85 |   101   | sheet, resolve, ok         | isolated sheet crossed in air                      |
   |   77 | 0x4D |   93 |   109   | sheet, resolve, inside, ok | isolated sheet crossed inside a medium (embedded)  |
   |   71 | 0x47 |   87 |   103   | sheet, glued, resolve, ok  | glued exit, solid \| sheet \| air                  |
   |   79 | 0x4F |   95 |   111   | sheet, glued, resolve, inside, ok | glued entry, host \| sheet \| solid         |

   Reachable composite values for reflection:
   |  Dec | Hex  |  FIX |   TIR   | Flags set                       | Meaning                                                      |
   | :--: | :--: | :--: | :-----: | ------------------------------- |------------------------------------------------------------- |
   |  129 | 0x81 |    — |   161   | refl, ok                        | eager front reflection (R0), outside (FBS==VBS)              |
   |  137 | 0x89 |  153 | 169,185 | refl, inside, ok                | internal back-reflection (incoming refr. 2/5, FBS==VBS)      |
   |  139 | 0x8B |  155 | 171,187 | refl, inside, vbs, ok           | internal back-reflection (incoming undev. 1/4, VBS)          |
   |  141 | 0x8D |  157 | 173,189 | refl, inside, resolve, ok       | internal back-reflection + slab series (incoming refr. 2/5)  |
   |  143 | 0x8F |  159 | 175,191 | refl, inside, resolve, vbs, ok  | internal back-reflection + slab series (incoming undev. 1/4) |
   |  197 | 0xC5 |  213 |   229   | refl, sheet, resolve, ok        | reflection off an isolated sheet, ray outside                |
   |  205 | 0xCD |  221 |   237   | refl, sheet, resolve, inside, ok | reflection off an isolated sheet, ray inside a medium       |
   |  199 | 0xC7 |  215 |   231   | refl, sheet, glued, resolve, ok | reflection off a glued sheet from the host side              |
   |  207 | 0xCF |  223 |   239   | refl, sheet, glued, resolve, inside, ok | reflection off a glued sheet from the solid side    |
   |  193 | 0xC1 |    — |    —    | refl, scatter, ok               | point scatterer of a GBSM path ([qrt_paths_from_scatterers](#qrt_paths_from_scatterers)); ray-traced scattering is not implemented |

   A stack of two different sheets is crossed as one event with the codes of a sheet; a singular stack kills the ray.

### See also:
- [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md) (companion document)
- [ray_mesh_interact](#ray_mesh_interact) (computes the per-interaction Fresnel/Jones result this function corrects)
- [calc_diffraction_gain](#calc_diffraction_gain) (uses this function for its media)
- [ray_progress](#ray_progress) (the tracer that calls it)

---
<a id="ray_subdivide_flag"></a>
## ray_subdivide_flag
Compute the per-ray subdivision decision from the beam-tube footprint at the first bounce

Not in: MATLAB, Python

- Projects the three vertex rays of each beam tube onto the plane of the first-bounce face and
  measures the longest edge of the resulting wavefront triangle
- Flags a ray when that edge exceeds `subdivision_tolerance` and the ray is still eligible to be
  split, i.e. it travels outside a medium and has not reached its subdivision or interaction limit
- The decision is purely geometric: the vertex origins on the face are the same for reflection,
  transmission and refraction, so no material data, second-bounce index or frequency is needed
- This is the single source of truth for the subdivision decision. [ray_progress](#ray_progress) consumes the
  result when it is passed in and calls this function itself otherwise, so a caller that needs to
  know the outcome in advance — a shading pass that must not commit beams which will reappear as
  sub-beams — gets exactly the set that will actually be split

### Declaration:
```cpp
void quadriga_lib::ray_subdivide_flag(
    const arma::fmat &mesh,
    const arma::fmat &orig,
    const arma::fmat &dest,
    const arma::u32_vec &fbs_ind,
    const arma::fmat &trivec,
    const arma::fmat &tridir,
    const std::vector<quadriga_lib::path> &paths,
    const arma::Col<short> &mtl_ind_current,
    std::vector<bool> &subdiv_flag,
    uint8_t max_interactions = 20,
    uint8_t max_subdivisions = 2,
    float subdivision_tolerance = 3.0f);
```

### Inputs:
- **`mesh`** — Faces of the triangular mesh; each row: `{x1 y1 z1 x2 y2 z2 x3 y3 z3}`; `[n_mesh, 9]`
- **`orig`** — Ray origins in GCS; `[n_ray, 3]`. Defines `n_ray`; must be non-empty
- **`dest`** — Ray destinations in GCS; `[n_ray, 3]`
- **`fbs_ind`** — 1-based index of the first intersected mesh element, 0 = no hit; `[n_ray]`. Obtained from [ray_triangle_intersect](#ray_triangle_intersect) for the same `orig` / `dest` pair
- **`trivec`** — Beam wavefront triangle vertices relative to the ray origin; `[n_ray, 9]`
- **`tridir`** — Vertex-ray directions, Cartesian; `[n_ray, 9]`. Need not be unit length
- **`paths`** — Per-ray [path](#path) objects; `n_ray` entries. Only the subdivision counter `n_sub` and the segment count are read
- **`mtl_ind_current`** — Current medium state word, 0 = outside; `[n_ray]`. A ray inside a medium is
  never split: the sub-beams restart their in-layer accumulator and recompute their direction
  geometrically, which is only valid outside
- **`max_interactions`** *(optional)* — Total interactions per ray, 0 to 255. A ray that has already reached the limit 
  is not split, so it does not expand into four sub-beams that all terminate in the next generation
- **`max_subdivisions`** *(optional)* — Number of subdivisions per ray, 0 to 255. 0 disables subdivision and 
  all flags are `false`
- **`subdivision_tolerance`** *(optional)* — Maximum beam-tube edge length before a ray is split, in
  metres; must be greater than 0

### Output:
- **`subdiv_flag`** — `true` where the ray must be split; `n_ray` entries. Rays that miss the mesh
  (`fbs_ind = 0`) are always `false`. A beam whose tube only partially covers the face — a vertex ray
  running parallel to it, pointing away from it, or intersecting absurdly far away — is treated as
  having an infinite edge and is always flagged

### See also:
- [ray_progress](#ray_progress) (advance one generation of a beam-traced ray set)
- [ray_triangle_intersect](#ray_triangle_intersect) (compute `fbs_ind`)
- [subdivide_rays](#subdivide_rays) (split the flagged beams into sub-beams)
- [ray_mesh_interact](#ray_mesh_interact) (reports the same edge length as `edge_lengthN`)

---
<a id="ray_triangle_intersect"></a>
## ray_triangle_intersect
Compute ray-triangle intersections in 3D using the Möller–Trumbore algorithm

Also in: [MATLAB](quadriga_lib_api_mex.md#ray_triangle_intersect) · [Python](quadriga_lib_api_python.md#ray_triangle_intersect)

- Counts the total number of intersections between `orig` and `dest`
- Computes the coordinates and object IDs of the first two intersections per ray (FBS/SBS)
- The AVX2 and CUDA kernels compute in single precision, GENERIC in the precision of the input; with `double` input,
  the AVX2 kernel forms the vectors between ray origin, vertices and bounding boxes in `double` before rounding them, so
  its precision depends on the size of the scene, not on its distance from the coordinate origin (e.g. UTM coordinates);
  the CUDA kernel rounds the coordinates themselves, so its errors grow with the distance from the origin
- Triangle edges and vertices count as hits; hits at the same distance (e.g. on a shared edge) are reported in the
  order of the mesh index, the lower index first (all kernels)

### Declaration:
```cpp
void quadriga_lib::ray_triangle_intersect(
    const arma::Mat<dtype> &orig,
    const arma::Mat<dtype> &dest,
    const arma::Mat<dtype> &mesh,
    arma::Mat<dtype> *fbs = nullptr,
    arma::Mat<dtype> *sbs = nullptr,
    arma::u32_vec *n_interact = nullptr,
    arma::u32_vec *fbs_ind = nullptr,
    arma::u32_vec *sbs_ind = nullptr,
    const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),
    const arma::Mat<dtype> &aabb = arma::Mat<dtype>(),
    int use_kernel = 0,
    int gpu_id = 0);
```

### Inputs:
- **`orig`** — Ray origins in GCS; `[n_ray, 3]`
- **`dest`** — Ray destinations in GCS; `[n_ray, 3]`
- **`mesh`** — Triangular mesh; each row: `{x1 y1 z1 x2 y2 z2 x3 y3 z3}`; further columns are ignored; `[n_mesh, 9]`
- **`sub_mesh_ind`** *(optional)* — Start indices of sub-meshes in `mesh`; enables AABB-accelerated traversal; `[n_sub]`
- **`aabb`** *(optional)* — Pre-computed axis-aligned bounding boxes per sub-mesh; each row: `{x_min x_max y_min y_max z_min z_max}`; if empty, AABBs are computed from `mesh`; `[n_sub, 6]`
- **`use_kernel`** *(optional)* — Compute kernel selector; throws if unavailable and for other values:
  - 0 = auto: CUDA for large problems (`n_mesh >= 1e4` and `n_ray * n_mesh >= 2e9`) when CUDA is available and can
    take the sub-meshes, else AVX2, else GENERIC
  - 1 = GENERIC, 2 = AVX2, 3 = CUDA (at most 65535 sub-meshes)
- **`gpu_id`** *(optional)* — CUDA device ID; ignored when not using CUDA

### Outputs:
- **`fbs`** *(optional)* — First-bounce intersection points in GCS; `[n_ray, 3]`
- **`sbs`** *(optional)* — Second-bounce intersection points in GCS; `[n_ray, 3]`
- **`n_interact`** *(optional)* — Total number of intersections per ray between `orig` and `dest`; `[n_ray]`
- **`fbs_ind`** *(optional)* — 1-based index of first intersected mesh element; 0 = none; `[n_ray]`
- **`sbs_ind`** *(optional)* — 1-based index of second intersected mesh element; 0 = none; `[n_ray]`

### See also:
- [obj_file_read](#obj_file_read) (load mesh from OBJ file)
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (compute sub-mesh indices and AABBs)
- [ray_point_intersect](#ray_point_intersect) (beam interactions with sampling points)
- [icosphere](#icosphere) (generate ray beams)
- [subdivide_rays](#subdivide_rays) (split ray beams into sub-beams)

---
<a id="refractive_index"></a>
## refractive_index
Real refractive index of a homogeneous medium

Not in: MATLAB, Python

- Returns `n = Re √(ε_r·μ_r)` of material `iM`, with the ITU-R P.2040 model `ε_r = a·(f/fRef)^b − j·17.98·σ/f[GHz]`,
  `σ = c·(f/fRef)^d`, and `μ_r` from `e`, `f`, `g`, `h` in the same form. For a material without the mass column
  the permittivity resonance (`resF`, `resQ`, `resS`) is part of `ε_r`.
- For a mass-law material (`m > 0`) `ε_r` and `μ_r` are an impedance mapping and `n` is not a propagation index.
- Air (`iM = 0`) returns `1`.

### Declaration:
```cpp
dtype quadriga_lib::refractive_index(
    const std::unordered_map<std::string, std::vector<dtype>> &mtl_prop,
    arma::uword iM,
    double center_freq,
    bool scalar_mode = false);
```

### Inputs:
- **`mtl_prop`** — Material properties keyed by column name (the `csv_prop` output of [obj_file_read](#obj_file_read)); each value has length `n_mtl`
- **`iM`** — 1-based material index (0 = no material / air)
- **`center_freq`** — Center frequency in [Hz]; in scalar mode the acoustic frequency
- **`scalar_mode`** *(optional)* — `true` = acoustic: `center_freq` is mapped to the EM-equivalent frequency of the material table; default `false`

### Returns:
- Real refractive index of the medium relative to air

### See also:
- [The quadriga-lib Material Model and Ray-Surface Physics](http://quadriga-lib.org/quadriga_lib_material_model.md) (the formulas and the columns)
- [medium_gain](#medium_gain) (for the distance-dependent in-medium loss)
- [ray_mesh_interact](#ray_mesh_interact) (for complex ray-material interactions)
- [obj_file_read](#obj_file_read) (defines mtl_prop format)

---
<a id="subdivide_rays"></a>
## subdivide_rays
Subdivide ray beams into four smaller sub-beams

Not in: MATLAB, Python

- Each triangular beam is split into 4 sub-beams, `n_rayN = 4 * n_subdiv` rays are written to the output
- Rays can be selected by `index` (0-based list), all rays are subdivided if it is not given
- `n_subdiv` is the number of selected rays
- `tridir` format is auto-detected: spherical `[n_ray, 6]` or Cartesian `[n_ray, 9]`, output matches the input format
- Pre-allocated outputs that can hold all new rays are reused as they are and must have the same number of rows,
  the new rays are written to the first `n_rayN` rows, leaving the remaining rows untouched. Smaller buffers are
  re-allocated to that size, discarding their content.
- Internal math is done in double precision, the new origins stay within 1 ULP of the wavefront plane
  spanned by `orig` and `trivec`, no offset is applied along the propagation direction
- The direction values of the 3 original vertices are passed through unchanged, only the 3 new edge-midpoint
  directions are calculated, hence repeated subdivision does not accumulate rounding errors at the corners
- If `transposed_output` is true, all outputs are written transposed, i.e. the rays are in the columns
  and the components in the rows, e.g. `origN` becomes `[3, n_rayN]`

### Declaration:
```cpp
arma::uword quadriga_lib::subdivide_rays(
    const arma::Mat<dtype> &orig,
    const arma::Mat<dtype> &trivec,
    const arma::Mat<dtype> &tridir,
    const arma::Mat<dtype> &dest = arma::Mat<dtype>(),
    arma::Mat<dtype> *origN = nullptr,
    arma::Mat<dtype> *trivecN = nullptr,
    arma::Mat<dtype> *tridirN = nullptr,
    arma::Mat<dtype> *destN = nullptr,
    const arma::u32_vec &index = arma::u32_vec(),
    bool transposed_output = false);
```

### Inputs:
- **`orig`** — Ray origin points in GCS; `[n_ray, 3]`
- **`trivec`** — Vectors from origin to the wavefront vertices, columns `[x1 y1 z1 x2 y2 z2 x3 y3 z3]`; `[n_ray, 9]`
- **`tridir`** — Vertex-ray directions, spherical `[v1az v1el v2az v2el v3az v3el]` or Cartesian
  `[v1x v1y v1z v2x v2y v2z v3x v3y v3z]`; `[n_ray, 6]` or `[n_ray, 9]`
- **`dest`** *(optional)* — Ray destination points, ignored if empty; `[n_ray, 3]`
- **`index`** *(optional)* — 0-based indices of the rays that should be subdivided, may repeat indices and
  determines the output order; Invalid indices raise an exception after the loop has finished,
  outputs may be partially written by then; `[n_subdiv]`
- **`transposed_output`** *(optional)* — If true, the outputs are written transposed with the rays in the
  columns, e.g. `origN` becomes `[3, n_rayN]`; default = `false`

### Outputs:
- **`origN`** *(optional)* — Subdivided ray origins, centroids of the sub-beam wavefronts; `[n_rayN, 3]` or `[3, n_rayN]` for `transposed_output`
- **`trivecN`** *(optional)* — Subdivided wavefront vectors, relative to `origN`; `[n_rayN, 9]` or `[9, n_rayN]` for `transposed_output`
- **`tridirN`** *(optional)* — Subdivided vertex-ray directions, same format as `tridir`; `[n_rayN, 6]` or `[n_rayN, 9]` or `[6/9, n_rayN]` for `transposed_output`
- **`destN`** *(optional)* — Subdivided destinations, left untouched if `dest` is empty; `[n_rayN, 3]` or `[3, n_rayN]` for `transposed_output`

### Returns:
- `n_rayN` — Number of rays written to the output, `4 * n_subdiv`

### See also:
- [icosphere](#icosphere) (generate initial beams)
- [ray_point_intersect](#ray_point_intersect) (beam-sample-point interaction)
- [ray_triangle_intersect](#ray_triangle_intersect) (beam-triangle interaction)

---
<a id="subdivide_triangles"></a>
## subdivide_triangles
Subdivide triangles into smaller triangles

Also in: [MATLAB](quadriga_lib_api_mex.md#subdivide_triangles) · [Python](quadriga_lib_api_python.md#subdivide_triangles)

- Uniformly subdivides each input triangle into `n_div x n_div` smaller triangles
- Output count: `n_triangles_out = n_triangles_in x n_div x n_div`
- Material indices are duplicated from the parent triangle to all sub-triangles
- Throws `std::invalid_argument` when `n_div` is so large that the number of output values exceeds 64 bits

### Declaration:
```cpp
arma::uword quadriga_lib::subdivide_triangles(
    arma::uword n_div,
    const arma::Mat<dtype> &triangles_in,
    arma::Mat<dtype> &triangles_out,
    const arma::uvec &mtl_ind = arma::uvec(),
    arma::uvec *mtl_ind_out = nullptr);
```

### Inputs:
- **`n_div`** — Number of subdivisions per edge
- **`triangles_in`** — Mesh vertices as `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `[n_triangles_in, 9]`
- **`mtl_ind`** *(optional)* — Material indices per triangle (the `csv_ind` output of [obj_file_read](#obj_file_read)); `[n_triangles_in]`

### Outputs:
- **`triangles_out`** — Subdivided mesh vertices, same column layout as `triangles_in`; `[n_triangles_out, 9]`
- **`mtl_ind_out`** *(optional)* — Material indices for subdivided triangles; empty when `mtl_ind` is empty;
  `[n_triangles_out]`

### Returns:
- `n_triangles_out` — Number of generated triangles

---
<a id="triangle_mesh_aabb"></a>
## triangle_mesh_aabb
Calculate the axis-aligned bounding box (AABB) of a triangle mesh and its sub-meshes

Also in: [MATLAB](quadriga_lib_api_mex.md#triangle_mesh_aabb) · [Python](quadriga_lib_api_python.md#triangle_mesh_aabb)

- Computes the AABB for each sub-mesh; used to accelerate ray tracing by cheaply excluding non-intersecting geometry
- Each triangle row: `{x1, y1, z1, x2, y2, z2, x3, y3, z3}`
- Output columns: `{x_min, x_max, y_min, y_max, z_min, z_max}`
- If `vec_size > 1`, output rows are padded to the next multiple of `vec_size`

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::triangle_mesh_aabb(
    const arma::Mat<dtype> &mesh,
    const arma::u32_vec &sub_mesh_ind = arma::u32_vec(),
    arma::uword vec_size = 1);
```

### Inputs:
- **`mesh`** — Triangle mesh vertices in global Cartesian coordinates; further columns are ignored; `[n_triangles, 9]`
- **`sub_mesh_ind`** *(optional)* — 0-based start indices of sub-meshes; if omitted, the AABB of the entire mesh is returned; `[n_sub]`
- **`vec_size`** *(optional)* — Alignment size for SIMD/CUDA padding (e.g., `8` for AVX2, `32` for CUDA)

### Returns:
- Bounding boxes `aabb`, one row per sub-mesh; `[n_out, 6]` where `n_out` is `n_sub` padded to a multiple of `vec_size`

### See also:
- [ray_triangle_intersect](#ray_triangle_intersect) (consumer of the output)

---
<a id="triangle_mesh_segmentation"></a>
## triangle_mesh_segmentation
Reorganize a 3D triangular mesh into spatially clustered sub-meshes for faster processing

Also in: [MATLAB](quadriga_lib_api_mex.md#triangle_mesh_segmentation) · [Python](quadriga_lib_api_python.md#triangle_mesh_segmentation)

- Recursively partitions mesh by axis-aligned bounding box until each sub-mesh contains no more than `target_size`
  triangles; a sub-mesh that cannot be split with at least 10 % of its triangles on each side stays larger
- Output mesh retains all original triangles but in reordered sequence; sub-meshes are padded with zero-sized dummy triangles to align row counts to `vec_size`
- Dummy triangles are placed at the AABB center of their sub-mesh; `mesh_ind` uses 0 to mark padding entries
- If `mtl_ind` is provided, material indices are reordered and padded the same way (padding uses index 0)

### Declaration:
```cpp
arma::uword triangle_mesh_segmentation(
    const arma::Mat<dtype> &mesh,
    arma::Mat<dtype> &mesh_out,
    arma::u32_vec &sub_mesh_ind,
    arma::uword target_size = 1024,
    arma::uword vec_size = 1,
    const arma::uvec &mtl_ind = arma::uvec(),
    arma::uvec *mtl_ind_out = nullptr,
    arma::u32_vec *mesh_ind = nullptr);
```

### Inputs:
- **`mesh`** — Triangle vertices, each row `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; `[n_mesh, 9]`
- **`target_size`** *(optional)* — Target triangle count per sub-mesh; for best performance set near `sqrt(n_mesh)`
- **`vec_size`** *(optional)* — SIMD/GPU alignment size (e.g. 8 for AVX2, 32 for CUDA); each sub-mesh row count rounded up to a multiple of this value
- **`mtl_ind`** *(optional)* — Material indices per triangle (the `csv_ind` output of [obj_file_read](#obj_file_read)); `[n_mesh]`

### Outputs:
- **`mesh_out`** — Reordered and padded triangle vertices; `[n_mesh_out, 9]`
- **`sub_mesh_ind`** — 0-based start indices of sub-meshes in `mesh_out`; `[n_sub]`
- **`mtl_ind_out`** *(optional)* — Reordered and padded material indices (padding = 0); empty when `mtl_ind` is
  empty; `[n_mesh_out]`
- **`mesh_ind`** *(optional)* — 1-based row in `mesh` of each row of `mesh_out` (0 = padding); `[n_mesh_out]`

### Returns:
- Number of created sub-meshes `n_sub`

### See also:
- [calc_diffraction_gain](#calc_diffraction_gain) (uses `sub_mesh_ind` for acceleration)
- [obj_file_read](#obj_file_read) (defines `mtl_ind` / `csv_ind`)

---
<a id="triangle_mesh_split"></a>
## triangle_mesh_split
Split a 3D triangular mesh into two sub-meshes along a given axis

Not in: MATLAB, Python

- Splits at the bounding box center of the selected axis; triangles where all vertices lie within the 
  lower half go to `meshA`; any triangle with at least one vertex exceeding the threshold goes to `meshB`
- `axis = 0` selects the axis with the longest bounding box extent automatically
- On failure (all triangles fall to one side), `meshA` and `meshB` are left unchanged and the return value is negative
- Used internally by [triangle_mesh_segmentation](#triangle_mesh_segmentation)

### Declaration:
```cpp
int triangle_mesh_split(
    const arma::Mat<dtype> &mesh,
    arma::Mat<dtype> &meshA,
    arma::Mat<dtype> &meshB,
    int axis = 0,
    arma::Col<int> *split_ind = nullptr);
```

### Inputs:
- **`mesh`** — Triangle vertices, each row `{x1,y1,z1,x2,y2,z2,x3,y3,z3}`; further columns are ignored and not copied to the outputs; `[n_mesh, 9]`
- **`axis`** *(optional)* — Split axis: 0 = longest extent, 1 = x, 2 = y, 3 = z

### Outputs:
- **`meshA`** — Triangles with all vertices within the lower half of the bounding box; `[n_meshA, 9]`
- **`meshB`** — Triangles with at least one vertex exceeding the split threshold; `[n_meshB, 9]`
- **`split_ind`** *(optional)* — Per-triangle assignment: 1 = meshA, 2 = meshB; `[n_mesh]`

### Returns:
- Axis used for the split (1, 2, or 3); negative (-1, -2, or -3) on failure

### See also:
- [triangle_mesh_segmentation](#triangle_mesh_segmentation) (calls this function recursively)

---
<a id="write_png"></a>
## write_png
Write a data matrix to a color-coded PNG file

Also in: [MATLAB](quadriga_lib_api_mex.md#write_png) · [Python](quadriga_lib_api_python.md#write_png)

- Values are clipped to `[min_val, max_val]` before colormap mapping; auto-detected from data if `NAN`
- The auto-detected range ignores `NaN` and `+-Inf`; `+Inf` and `-Inf` values get the last and first colour
- `NaN` values get the first colour of the map
- A degenerate range (`max <= min` after auto-detection, e.g. constant or single-value data, all-`NaN` data, or log
  input without a positive value) maps every value to the first colour
- Throws `std::invalid_argument` for an empty `data` matrix, an infinite `min_val` or `max_val`, and for
  `min_val > max_val` (both given)
- Uses [LodePNG](https://github.com/lvandeve/lodepng) for PNG encoding

### Declaration:
```cpp
void quadriga_lib::write_png(
    const std::string &fn,
    const arma::Mat<dtype> &data,
    const std::string &colormap = "jet",
    double min_val = NAN,
    double max_val = NAN,
    bool log_transform = false);
```

### Inputs:
- **`fn`** — Output `.png` file path
- **`data`** — Input data matrix
- **`colormap`** *(optional)* — Colormap name; see [colormap](#colormap) for valid values
- **`min_val`** *(optional)* — Lower clipping bound; NaN (the default): data minimum
- **`max_val`** *(optional)* — Upper clipping bound; NaN (the default): data maximum
- **`log_transform`** *(optional)* — Apply 10*log10(data) before mapping; non-positive values map to the minimum color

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

**Quick start**\
[sos_randn](#sos_randn) sets up the generators, draws the phases and returns the values in one call. [sos_rand](#sos_rand)
and [sos_randi](#sos_randi) do the same for Uniform and integer values.

```cpp
#include "quadriga_lib.hpp"

// 1000 positions; one row per position, columns are {x, y, z} in meters
arma::mat pos(1000, 3, arma::fill::randu);
pos *= 100.0;

// One independent generator per decorrelation distance: 10 m and 50 m
arma::vec dist_decorr = {10.0, 50.0};

// Normal distributed values with zero mean and unit variance, size [1000, 2]
arma::mat val;
quadriga_lib::sos_randn<double>(dist_decorr, pos, val, {}, {}, "Comb256", 42);

// Uniform values between 0 and 1, and integers from 1 to 6
arma::mat uni, dice;
quadriga_lib::sos_rand<double>(dist_decorr, pos, uni, {}, {}, "Comb256", 42);
quadriga_lib::sos_randi<double>(dist_decorr, pos, 6, dice, {}, {}, "Comb256", 42);
```

The last argument is the seed. With the same seed, decorrelation distances and preset, a later call returns the same
field, also at other positions. Without a seed every call gives a new field.

A seed selects a set of phases and a rotation, not a field. Calls with the same seed but another decorrelation
distance or another preset return related fields: they are equal at the coordinate origin and correlated around it.
Quantities that must be independent of each other, such as shadow fading and delay spread, therefore need
different seeds, or one call with one entry of `dist_decorr` per quantity: the generators of one call are
independent.\
**Keeping a generator**\
A generator is the frequencies from [sos_preset](#sos_preset), turned by the rotation from [sos_init](#sos_init), and the phases from
[sos_init](#sos_init).
[sos_val](#sos_val) evaluates them. Each column of the phase matrix is one independent generator. Evaluating many
generators in one call is much cheaper than one call per generator, because the sines and cosines of the
positions are shared: 20 generators take less than twice as long as one.

```cpp
// Frequencies of a predefined generator for a decorrelation distance of 10 m
arma::vec acf, dist;
arma::mat spatial_freq = quadriga_lib::sos_preset<double>("Comb256", &acf, &dist, 10.0);

// Phases of 20 generators, each column one independent random field, and the rotation of the frequencies
arma::mat rotation;
arma::mat phase = quadriga_lib::sos_init<double>(spatial_freq.n_rows, 20, 42, &rotation);
spatial_freq = spatial_freq * rotation.t();

// Values of all 20 generators at the positions, size [1000, 20]
arma::mat val_all;
quadriga_lib::sos_val(spatial_freq, phase, pos, val_all);

// The same fields at other positions, at any later time
arma::mat pos_new = pos + 2.5, val_new;
quadriga_lib::sos_val(spatial_freq, phase, pos_new, val_new);

// Uniform distributed output
arma::mat val_uni;
quadriga_lib::sos_val<double>(spatial_freq, phase, pos, val_uni, {}, 1.0, true, true);

// Map on a regular grid, one cube of size [n_y, n_x, 1] per generator
arma::vec x = arma::regspace(0.0, 0.5, 250.0), y = arma::regspace(0.0, 0.5, 100.0);
std::vector<arma::cube> grid;
quadriga_lib::sos_map<double>(spatial_freq, phase, x, grid, y);
```

- **Presets:** `Exp`, `Gauss` and `Comb`, each with 128, 256, 512 or 1024 sinusoids, e.g. `"Exp512"`. `Exp`
  is the exponential ACF `exp(-d/d0)`, `Gauss` is `exp(-(d/d0)^2)`, and `Comb` follows `Gauss` up to the
  decorrelation distance `d0` and `Exp` beyond it. Each doubling of the number of sinusoids doubles the
  computing time and lowers the error of the ACF by 3 to 4 dB: [sos_calc_mse](#sos_calc_mse) reports 28, 31, 34 and
  38 dB for `Exp128` to `Exp1024` and 31, 35, 39 and 42 dB for `Comb128` to `Comb1024`. `"Comb256"` is a
  good default; take a larger table if the shape of the ACF matters, a smaller one if speed does.
- **Far apart:** the errors above cover the fitted range, up to 5 decorrelation distances. Beyond it, the ACF of
  one realisation does not fall to zero but keeps a residual of rms `1/sqrt(2·n_coeff)`, 0.044 for 256 sinusoids.
  With fixed frequencies it is the same in every realisation. The rotation of [sos_init](#sos_init), new for each seed,
  turns it into a random residual that averages out over realisations; [sos_randn](#sos_randn), [sos_rand](#sos_rand),
  [sos_randi](#sos_randi) and the layout functions use it, [gbsm_init](#gbsm_init) returns it on request.
- **Both ends mobile:** if a value belongs to a link between two moving devices, pass both positions.
  The value then changes smoothly when either device moves, keeps the correlation of one device while the
  other stays, and does not change when the two ends swap.

```cpp
// Positions of the two ends of 1000 links; one value per link and generator, size [1000, 20]
arma::mat pos_tx = pos, pos_rx(1000, 3, arma::fill::randu), val_link;
pos_rx *= 100.0;
quadriga_lib::sos_val<double>(spatial_freq, phase, pos_tx, val_link, pos_rx);
```

- **Mean over an area:** the values at positions that lie within a few decorrelation distances of each
  other are similar, so their average is not zero for a single realisation. This is how a correlated
  field behaves. [sos_remove_bias](#sos_remove_bias) can force the average to zero if an application needs it. This
  removes variance: for 200 positions in a square with an edge of 20 decorrelation distances 2.5 %, for
  an edge of 5 decorrelation distances 14 %, for 2 already 44 %. It is meant for positions that spread
  over many decorrelation distances.
- **Coordinates:** use local coordinates. The argument `f_n·x` of a sinusoid is computed in double
  precision and is known to about 1e-16 of its size, so the values lose accuracy with the distance from
  the origin counted in wavelengths. Up to 1e9 wavelengths (more than 1e9 m for a decorrelation distance
  of 10 m) the results stay within the tolerance stated in [sos_val](#sos_val). The `float` versions of the
  functions read positions in single precision, i.e. rounded to about 1 mm at a distance of 10 km.
- **Threads and memory:** the functions that take noticeable time use the OpenMP threads of the process,
  except [sos_generate](#sos_generate), which runs on one thread. No result depends on the number of threads,
  except the last digits of the errors of [sos_calc_mse](#sos_calc_mse).
  [sos_val](#sos_val) computes in its output: for `double` it needs no further memory of that size for one device
  and one more array of that size for two devices; for `float` one array in double precision is added.

**Own autocorrelation functions**\
[sos_generate](#sos_generate) finds the frequencies for any ACF that is given as a table over the distance, and
[sos_calc_mse](#sos_calc_mse) reports how well the result fits. The table should reach to about 5 decorrelation
distances.

```cpp
// Target ACF from 0 to 5 decorrelation distances, here a Gaussian shape with 5 m
arma::vec dist_own = arma::regspace(0.0, 0.125, 24.875);
arma::vec acf_own = arma::exp(-arma::square(dist_own / 5.0));

// 256 sinusoids in 3-D, 300 test directions, wavelengths up to 20 decorrelation distances (100 m)
arma::mat freq_own = quadriga_lib::sos_generate<double>(acf_own, dist_own, 256, nullptr, nullptr, 3, true, 300, true,
                                                        0.01, 0.0, 0.1, 1);

// Approximation error in dB, larger is better; about 35 dB for this example
double mse = quadriga_lib::sos_calc_mse(freq_own, acf_own, dist_own);
```

The result is used like a preset: draw phases with [sos_init](#sos_init) and evaluate with [sos_val](#sos_val). To
change the decorrelation distance afterwards, divide the frequencies and multiply the distances by the
same factor.

**Reference**\
S. Jaeckel, L. Raschkowski, F. Burkhardt, L. Thiele; "Efficient Sum-of-Sinusoids-Based Spatial Consistency
for the 3GPP New-Radio Channel Model"; 2018 IEEE Globecom Workshops (GC Wkshps); 2018; Available:
[IEEE Xplore](https://ieeexplore.ieee.org/document/8644265) (Original version),
[PDF version](http://quadriga-lib.org/publications/2018_sum_of_sinusoids.pdf),
[Markdown version](http://quadriga-lib.org/publications/2018_sum_of_sinusoids.md)

---
<a id="sos_acf_2d"></a>
## sos_acf_2d
Target ACF on a 2-D grid

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_acf_2d) · [Python](quadriga_lib_api_python.md#sos.acf_2d)

- Evaluates a rotationally symmetric autocorrelation function (ACF), given as a table over the distance,
  on a square grid
- Grid axis: from `-2·Dmax` to `2·Dmax` with the spacing of `dist`, where `Dmax` is the last sample point;
  `n_grid = 4·n_acf - 3`, the center is element `2·n_acf - 2` (0-based)
- Linear interpolation of the table at the radial distance; 0 at radial distances above `Dmax`
- The result is the reference for [sos_acf_approx](#sos_acf_approx)
- Equally spaced means that every sample point lies within 1e-4 of the step from its place on the regular
  axis; for long single-precision tables the rounding of the sample points themselves is allowed for

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::sos_acf_2d(
    const arma::Col<dtype> &acf,
    const arma::Col<dtype> &dist,
    arma::Col<dtype> *dist_2d = nullptr);
```

### Inputs:
- **`acf`** — Target ACF; at least 2 elements; `[n_acf]`
- **`dist`** — Sample points of the ACF in [m]; must start at 0, be equally spaced and finite; `[n_acf]`

### Output:
- **`dist_2d`** *(optional)* — Grid axis in [m]; `[n_grid]`

### Returns:
- ACF `acf_2d` on the grid; `[n_grid, n_grid]`

### See also:
- [sos_acf_approx](#sos_acf_approx) (ACF produced by a set of sinusoids on the same grid)
- [sos_calc_mse](#sos_calc_mse) (difference between the two)

---
<a id="sos_acf_approx"></a>
## sos_acf_approx
ACF produced by a set of sinusoids

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_acf_approx) · [Python](quadriga_lib_api_python.md#sos.acf_approx)

- Autocorrelation function (ACF) of the values of [sos_val](#sos_val) over uniformly random phases:
  `R(dx) = (1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`
- Evaluated on the grid axis of [sos_acf_2d](#sos_acf_2d): from `-2·Dmax` to `2·Dmax` with the spacing of `dist`,
  `n_grid = 4·n_acf - 3`
- `n_dim = 1`: along the axis; `[n_grid, 1, 1]`
- `n_dim = 2`: on the x-y plane; `[n_grid, n_grid, 1]`; element `(iy, ix)`
- `n_dim = 3`: on the x-y, x-z and y-z plane (slices 0, 1, 2); `[n_grid, n_grid, 3]`; the row index belongs
  to the second axis of the plane, the column index to the first
- Only the sample points `dist` are used, not the ACF values
- `R(-dx) = R(dx)`: each plane is point-symmetric about its center. One half is computed and the other
  half is its mirror image, so the symmetry is exact
- Equally spaced has the meaning given in [sos_acf_2d](#sos_acf_2d)

### Declaration:
```cpp
arma::Cube<dtype> quadriga_lib::sos_acf_approx(
    const arma::Mat<dtype> &spatial_freq,
    const arma::Col<dtype> &dist,
    arma::Col<dtype> *dist_2d = nullptr);
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m]; `n_dim` = 1, 2 or 3; `[n_coeff, n_dim]`
- **`dist`** — Sample points of the ACF in [m]; must start at 0, be equally spaced and finite; at least
  2 elements; `[n_acf]`

### Output:
- **`dist_2d`** *(optional)* — Grid axis in [m]; `[n_grid]`

### Returns:
- Approximated ACF `acf_approx`; size depends on `n_dim`, see above

### See also:
- [sos_acf_2d](#sos_acf_2d) (target ACF on the same grid)
- [sos_calc_mse](#sos_calc_mse) (difference between the two)

---
<a id="sos_acf_estimate"></a>
## sos_acf_estimate
Monte-Carlo estimate of the ACF of one generator

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_acf_estimate) · [Python](quadriga_lib_api_python.md#sos.acf_estimate)

- Estimates the autocorrelation function (ACF) of one realisation of a generator from its values at random
  positions, without using the frequencies other than through [sos_val](#sos_val)
- Draws `2·n_pos` positions, uniformly in a cube with half edge `0.4·max(bins)` around the origin, evaluates
  the generator there, and for each distance bin computes the mean of the product of the two values of all
  position pairs whose distance falls into the bin. This uses the zero mean and unit variance of the generator,
  so the estimate is not limited to [-1, 1]
- Positions: a matrix `[2·n_pos, 3]` is filled column by column (all x, then all y, then all z) with
  `( 2·u - 1 ) · 0.4·max(bins)`, where `u` comes from the random stream described in [sos_init](#sos_init)
- Bin `n` covers the distances from the midpoint between `bins(n-1)` and `bins(n)` (excluded) to the midpoint
  between `bins(n)` and `bins(n+1)` (included). The first bin starts at 1e-5 m, the last bin ends half a mean
  bin spacing above `bins(end)`
- Bins with fewer than 6 pairs return NaN in `acf_est` and `dist_est`; `acf_est_dual` applies the limit to its own pairs
- `acf_est_dual`: the same for two devices, reciprocal as in [sos_val](#sos_val). The first `n_pos` positions are the
  first device, the second `n_pos` positions the second device, and the value of a link is [sos_val](#sos_val) with both
  positions. Two links form a pair if the distances between their first devices and between their second devices
  fall into the same bin; for the two-device generator of [sos_val](#sos_val) the estimate approximates the square of
  the ACF
- The estimate describes one realisation and scatters around the ACF of the sinusoids, by about 0.25 at one
  decorrelation distance when `max(bins)` is 5 decorrelation distances; the mean over many realisations (phases)
  approaches that ACF
- The pairs are searched in parallel and added in a fixed order; the result does not depend on the number
  of threads. Run time and memory: `2·n_pos^2` pairs for one device, at most 36 MB for the pairs of a block
  of rows

### Declaration:
```cpp
arma::Col<dtype> quadriga_lib::sos_acf_estimate(
    const arma::Mat<dtype> &spatial_freq,
    const arma::Col<dtype> &phase,
    const arma::Col<dtype> &bins,
    arma::uword n_pos,
    arma::Col<dtype> *dist_est = nullptr,
    arma::Col<dtype> *acf_est_dual = nullptr,
    arma::sword seed = -1);
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m]; `[n_coeff, 3]`
- **`phase`** — Phases of the generator in [rad]; `[n_coeff]`
- **`bins`** — Bin centers in [m]; must be >= 0, increase strictly and be finite; at least 2 elements;
  `[n_bin]`
- **`n_pos`** — Number of random positions per device; must be > 1
- **`seed`** *(optional)* — Seed for the positions; must be >= -1; `-1` seeds from the system random device

### Outputs:
- **`dist_est`** *(optional)* — Mean distance of the pairs in each bin in [m]; `[n_bin]`
- **`acf_est_dual`** *(optional)* — Estimated ACF for two devices; `[n_bin]`

### Returns:
- Estimated ACF `acf_est`; `[n_bin]`

### See also:
- [sos_acf_approx](#sos_acf_approx) (ACF of the sinusoids in closed form)
- [sos_val](#sos_val) (evaluation of the generator)

---
<a id="sos_acfi"></a>
## sos_acfi
Target ACF at given distances

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_acfi) · [Python](quadriga_lib_api_python.md#sos.acfi)

- Linear interpolation of the autocorrelation function (ACF) given as a table
- Distances beyond the last sample point return the last value of the table
- An empty `d` returns an empty `val`

### Declaration:
```cpp
arma::Col<dtype> quadriga_lib::sos_acfi(
    const arma::Col<dtype> &acf,
    const arma::Col<dtype> &dist,
    const double_list &d);
```

### Inputs:
- **`acf`** — Target ACF; at least 2 elements; `[n_acf]`
- **`dist`** — Sample points of the ACF in [m]; must start at 0, increase strictly and be finite; `[n_acf]`
- **`d`** — Distances in [m]; must be >= 0; `[n_d]`

### Returns:
- ACF `val` at the distances `d`; `[n_d]`

### See also:
- [sos_preset](#sos_preset) (ACF tables of the predefined models)

---
<a id="sos_calc_mse"></a>
## sos_calc_mse
Approximation error of the ACF of a set of sinusoids

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_calc_mse) · [Python](quadriga_lib_api_python.md#sos.calc_mse)

- Compares the autocorrelation function (ACF) produced by the sinusoids,
  `R(dx) = (1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`, with the target ACF
- All errors are returned as `-10·log10( mean squared error )`; larger is better
- Return value: error along the test directions on the sample points `dist`. `n_dim = 1`: one direction;
  `n_dim = 2`: `n_dir` directions equally spaced on the half circle, azimuth `pi · i / n_dir`;
  `n_dim = 3`: `n_dir` directions on a spiral (Fibonacci) lattice on the upper hemisphere,
  `sin(elevation) = ( i + 0.5 ) / n_dir`, azimuth `i · pi · ( 3 - sqrt(5) )`. A direction and its opposite
  give the same ACF
- `mse_core_dB`: error on the grid of [sos_acf_approx](#sos_acf_approx) against [sos_acf_2d](#sos_acf_2d), for the grid points within a
  radius of `n_acf` grid steps around the center; for `n_dim = 3` the mean squared error is averaged over
  the three planes
- `mse_all_dB`: same on the complete grid, which extends to `2·Dmax` and has a target of 0 beyond `Dmax`
- For `n_dim = 1`, `mse_core_dB` is evaluated on the sample points `dist`, `mse_all_dB` on the axis from
  `-2·Dmax` to `2·Dmax`, and the return value equals `mse_core_dB`
- `acf_tail`: approximated ACF, averaged over the test directions, at 2, 4, 10 and 20 times `Dmax`. The
  target is 0 there; sinusoids with a frequency near zero show up as a plateau of height
  `n_low / n_coeff`, which adds a constant offset to all values of a large area
- `mse_core_dB` and `mse_all_dB` need the 2-D grids and are only computed when requested
- A perfect fit has a mean squared error of 0 and is returned as +Inf dB; this happens for a target that
  the sinusoids reproduce exactly at all sample points, e.g. sinusoids at zero frequency and a target of 1
- The test directions are summed in parallel; the errors along them (the return value, and `mse_core_dB` for
  `n_dim = 1`) may differ in the last digits with the number of threads
- Equally spaced has the meaning given in [sos_acf_2d](#sos_acf_2d)

### Declaration:
```cpp
dtype quadriga_lib::sos_calc_mse(
    const arma::Mat<dtype> &spatial_freq,
    const arma::Col<dtype> &acf,
    const arma::Col<dtype> &dist,
    dtype *mse_core_dB = nullptr,
    dtype *mse_all_dB = nullptr,
    arma::Col<dtype> *acf_tail = nullptr,
    arma::Mat<dtype> *test_dir = nullptr,
    arma::uword n_dir = 10);
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m]; `n_dim` = 1, 2 or 3; `[n_coeff, n_dim]`
- **`acf`** — Target ACF; at least 2 elements; `[n_acf]`
- **`dist`** — Sample points of the ACF in [m]; must start at 0, be equally spaced and finite; `[n_acf]`
- **`n_dir`** *(optional)* — Number of test directions; must be > 0; ignored for `n_dim = 1`

### Outputs:
- **`mse_core_dB`** *(optional)* — Error within the core radius in [dB]
- **`mse_all_dB`** *(optional)* — Error on the complete grid in [dB]
- **`acf_tail`** *(optional)* — Approximated ACF beyond the fitted range; `[4]`
- **`test_dir`** *(optional)* — Test directions in [rad]; `[n_dir, 2]` with columns `{azimuth, elevation}`
  for `n_dim = 3`; `[n_dir, 1]` with the azimuth for `n_dim = 2`; empty for `n_dim = 1`

### Returns:
- Error along the test directions in [dB]

### See also:
- [sos_generate](#sos_generate) (finds the frequencies; minimises the error returned here, in 1-D plus a tail term)
- [sos_acf_approx](#sos_acf_approx), [sos_acf_2d](#sos_acf_2d) (the two grids that are compared)

---
<a id="sos_generate"></a>
## sos_generate
Find the spatial frequencies of a sum-of-sinusoids generator for a given ACF

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_generate) · [Python](quadriga_lib_api_python.md#sos.generate)

- Searches `n_coeff` frequencies such that the autocorrelation function (ACF) of the sinusoids,
  `R(dx) = (1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`, approximates the target ACF in all directions
- Each sinusoid has a fixed direction and a signed frequency along it. `n_dim = 1`: no direction;
  `n_dim = 2`: directions on the half circle; `n_dim = 3`: directions on the upper hemisphere.
  `uniform_smp = true` places them regularly (equally spaced azimuth, spiral lattice, as the test directions
  of [sos_calc_mse](#sos_calc_mse)), `false` draws them at random
- Iteration: in each pass every sinusoid is re-fitted once. Its frequency is chosen to fit the residual
  between the target and the contribution of all other sinusoids along its own direction: coarse search
  over a grid with a spacing of `0.1 / max(dist)`, then a step refinement; with the tail term (see below), a
  second refinement starts at the current frequency. The new frequency is kept only if the cost decreases, i.e.
  the mean squared error over the test directions plus the tail term. The iteration stops after a pass that
  changes nothing or lowers the cost by less than a factor of 1e-6 (1e-3 with the tail term), or after 1000
  passes
- `random_init = true` starts from uniformly random frequencies; `false` builds the set up sinusoid by
  sinusoid in the first pass
- Sinusoids with nearly the same frequency look alike inside the range of `dist`, but add up beyond it, and the
  values stay correlated there (see `acf_tail` of [sos_calc_mse](#sos_calc_mse))
- `n_dim = 1`: the tail term `tail_weight · mean( R(dx)^2 )`, with `dx` from `max(dist)` to `50·max(dist)`, lets
  the ACF fall to an rms of about `1/sqrt( 2·n_coeff )`. Set `tail_weight = 0` for targets that stay correlated
  beyond the range, e.g. periodic ones or ones with a constant part. `spatial_freq_min` does not help here:
  sinusoids can collect at this limit
- The tail term increases the error inside the range, with the largest relative increase for smooth targets such
  as Gaussian or Bessel (Jakes) ACFs. A smaller `tail_weight` usually reduces this increase, but leaves more
  correlation beyond the range
- `n_dim = 2, 3`: sinusoids with a frequency near zero keep the ACF above zero at all larger distances. To prevent
  this, set `spatial_freq_min`; the tables of [sos_preset](#sos_preset) use `0.05 / d` with the decorrelation distance `d`
- Use enough test directions: with few (e.g. 10) the result fits those directions and is worse in
  others; the tables of [sos_preset](#sos_preset) were made with 300
- `spatial_freq_min` and `spatial_freq_max` limit the magnitude of the frequency along the direction of each sinusoid;
  by default there is no lower limit, and the upper limit is `15 / max(dist)`
- The search grid has `( spatial_freq_max - spatial_freq_min ) · max(dist) / 0.1 + 1` points, and its cosines are stored for
  all sample points. It must not have more than 100000 points (the default has 151), which limits
  `spatial_freq_max - spatial_freq_min` to less than `10000 / max(dist)`
- The function runs on one thread
- `test_dir` and the reported error use the same test directions as [sos_calc_mse](#sos_calc_mse) with the same `n_dir`
- All computations are done in double precision for both instantiations
- A seed >= 0 makes the result repeatable on one platform. The search takes accept/reject decisions, so a
  difference in the last bit of the input or of the math library can lead to another table of equivalent
  quality

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::sos_generate(
    const arma::Col<dtype> &acf,
    const arma::Col<dtype> &dist,
    arma::uword n_coeff,
    arma::Col<dtype> *ase = nullptr,
    arma::Mat<dtype> *test_dir = nullptr,
    arma::uword n_dim = 3,
    bool uniform_smp = true,
    arma::uword n_dir = 10,
    bool random_init = true,
    double spatial_freq_min = 0.0,
    double spatial_freq_max = NAN,
    double tail_weight = 0.1,
    arma::sword seed = -1);
```

### Inputs:
- **`acf`** — Target ACF; at least 2 elements; `[n_acf]`
- **`dist`** — Sample points of the ACF in [m]; must start at 0, increase strictly and be finite; `[n_acf]`
- **`n_coeff`** — Number of sinusoids; must be > 0
- **`n_dim`** *(optional)* — Number of dimensions; 1, 2 or 3
- **`uniform_smp`** *(optional)* — Regular (`true`) or random (`false`) directions of the sinusoids
- **`n_dir`** *(optional)* — Number of test directions; must be > 0; ignored for `n_dim = 1`
- **`random_init`** *(optional)* — Start from random frequencies (`true`) or build up sinusoid by sinusoid
  (`false`)
- **`spatial_freq_min`** *(optional)* — Lower limit of the spatial-frequency magnitude in [1/m]; must be >= 0; 0 = none
- **`spatial_freq_max`** *(optional)* — Upper limit of the spatial-frequency magnitude in [1/m]; NaN or <= 0: default
  `15 / max(dist)`; must be larger than `spatial_freq_min`; limited by the size of the search grid, see above
- **`tail_weight`** *(optional)* — Weight of the tail term; must be finite and >= 0; 0 = off; only used for
  `n_dim = 1`
- **`seed`** *(optional)* — Seed; must be >= -1; `-1` seeds from the system random device

### Outputs:
- **`ase`** *(optional)* — Mean squared error over the test directions after each pass, linear scale; does not
  include the tail term and may rise between passes when that is used; `[n_pass]`
- **`test_dir`** *(optional)* — Test directions in [rad]; `[n_dir, 2]` with columns `{azimuth, elevation}`
  for `n_dim = 3`; `[n_dir, 1]` with the azimuth for `n_dim = 2`; empty for `n_dim = 1`

### Returns:
- Spatial frequencies `spatial_freq` in [1/m]; `[n_coeff, n_dim]`

### See also:
- [sos_calc_mse](#sos_calc_mse) (error of a frequency table)
- [sos_preset](#sos_preset) (precomputed tables)

---
<a id="sos_init"></a>
## sos_init
Draw random phases and a random rotation for a set of sum-of-sinusoids generators

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_init) · [Python](quadriga_lib_api_python.md#sos.init)

- Each column of `phase` is one realisation of the random field of a generator; see [sos_val](#sos_val)
- Phases are uniform in the interval from -pi (included) to pi (excluded). Random stream: `std::mt19937_64`
  seeded with `seed`; each value is `2·pi · ( u - 0.5 )`, where `u` is the upper 53 bits of one generator
  output divided by 2^53; no distribution class of the standard library is used, so a seed >= 0 gives the same
  phases on all platforms
- The matrix is filled column by column from one stream: for the same seed, column `g` does not depend on
  `n_gen`
- `rotation`: a random rotation, uniformly distributed over all rotations, for the frequency table of the
  generators (`spatial_freq * rotation.t()` for [sos_val](#sos_val)); drawn from a stream of its own, so the phases do not
  depend on it. With fixed frequencies the ACF of one realisation keeps a residual of rms `1/sqrt(2·n_coeff)`
  beyond the fitted range, the same in every realisation; with a new rotation per realisation it averages out
- For `dtype = float` the values are rounded from double; a phase that rounds to pi is returned as -pi
- A seed stands for a set of phases and a rotation. Generators that use them with different frequencies
  (another decorrelation distance or preset) produce related fields, which are equal at the coordinate origin and
  correlated around it; draw independent quantities as columns of one call or with different seeds

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::sos_init(
    arma::uword n_coeff,
    arma::uword n_gen,
    arma::sword seed = -1,
    arma::Mat<dtype> *rotation = nullptr);
```

### Inputs:
- **`n_coeff`** — Number of sinusoids; must be > 0
- **`n_gen`** — Number of generators; must be > 0
- **`seed`** *(optional)* — Seed of the random streams; must be >= -1; `-1` seeds from the system random
  device and gives different values on each call

### Output:
- **`rotation`** *(optional)* — Rotation matrix of the frequency set; `[3, 3]`

### Returns:
- Phases `phase` in [rad]; `[n_coeff, n_gen]`

### See also:
- [sos_val](#sos_val) (evaluates the generators)
- [sos_preset](#sos_preset) (frequencies that belong to the phases)

---
<a id="sos_map"></a>
## sos_map
Spatially correlated random values on a regular grid

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_map) · [Python](quadriga_lib_api_python.md#sos.map)

- Evaluates the generators of [sos_val](#sos_val) for one device at all combinations of the grid vectors
- Output in meshgrid order: element `(iy, ix, iz)` of a cube belongs to the position `{x(ix), y(iy), z(iz)}`
- One cube per generator, i.e. per column of `phase`
- The number of grid vectors given must not exceed the number of columns of `spatial_freq`; an omitted or empty
  `y` or `z` means a single sample at 0 on that axis
- `z` can be given without `y` if `spatial_freq` has 3 columns
- The values are those of [sos_val](#sos_val) at the grid points, bit for bit; kernels, accuracy and the Uniform
  mapping are described there
- Cubes of the correct size keep their memory. If they lie one after the other in memory (one block of
  `n_gen` cubes, as the MATLAB and Python interfaces allocate it), the values are computed in place;
  otherwise they are computed in a matrix `[ny·nx·nz, n_gen]` and copied

### Declaration:
```cpp
void quadriga_lib::sos_map(
    const arma::Mat<dtype> &spatial_freq,
    const arma::Mat<dtype> &phase,
    const double_list &x,
    std::vector<arma::Cube<dtype>> &map,
    const double_list &y = {},
    const double_list &z = {},
    bool uniform = false,
    int use_kernel = 0);
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m]; `n_dim` = 1, 2 or 3; `[n_coeff, n_dim]`
- **`phase`** — Phases in [rad]; one column per generator; `[n_coeff, n_gen]`
- **`x`** — Grid points on the x-axis in [m]; `[nx]`
- **`y`** *(optional)* — Grid points on the y-axis in [m]; requires `n_dim >= 2`; omitted = one sample at 0,
  `ny = 1`; `[ny]`
- **`z`** *(optional)* — Grid points on the z-axis in [m]; requires `n_dim = 3`; omitted = one sample at 0,
  `nz = 1`; `[nz]`
- **`uniform`** *(optional)* — Output distribution: `false` = Normal(0,1), `true` = Uniform between 0 and 1
- **`use_kernel`** *(optional)* — Compute kernel: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2;
  throws if the requested kernel is unavailable

### Output:
- **`map`** — Values; vector of length `n_gen` with one cube of size `[ny, nx, nz]` per generator

### See also:
- [sos_val](#sos_val) (evaluation at arbitrary positions, two devices)

---
<a id="sos_preset"></a>
## sos_preset
Spatial frequencies and ACF of a predefined sum-of-sinusoids generator

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_preset) · [Python](quadriga_lib_api_python.md#sos.preset)

- Returns a precomputed frequency table for [sos_val](#sos_val) together with the autocorrelation function (ACF)
  it was fitted to
- Presets: `Exp128`, `Exp256`, `Exp512`, `Exp1024`, `Gauss128`, `Gauss256`, `Gauss512`, `Gauss1024`,
  `Comb128`, `Comb256`, `Comb512`, `Comb1024`. The number is the number of sinusoids, `n_coeff`. The name is
  matched exactly, including upper and lower case
- ACF types, with the distance `D` and the decorrelation distance `d`: `Exp`: `R = exp( -D/d )`;
  `Gauss`: `R = exp( -(D/d)^2 )`; `Comb`: `Gauss` for `D <= d`, `Exp` beyond. All three have `R(d) = exp(-1)`
- The sinusoids reach this ACF only approximately: at `D = d` their direction-averaged ACF is 0.39 to 0.41 instead
  of `exp(-1)` = 0.37 for the Comb tables and Exp128, so it falls to `exp(-1)` about 5 to 8 % beyond `d`; for the
  other tables within 2.5 % of `d`
- The ACF is returned as a table with 200 samples from 0 to `4.975·d` in steps of `0.025·d`
- The tables are stored for `d = 10 m`. For another decorrelation distance the distances are multiplied by
  `d/10` and the frequencies by `10/d`
- All tables are 3-dimensional and can be used with positions of 1, 2 or 3 columns
- How the tables were made: [sos_generate](#sos_generate) with the 200-sample ACF for 10 m, `n_dim = 3`,
  `uniform_smp = true`, `n_dir = 300`, `random_init = true`, `spatial_freq_min = 0.005`, `spatial_freq_max = 15 / 49.75`,
  and the seeds 39, 3, 2, 5 (Exp), 13, 32, 6, 21 (Gauss), 13, 25, 37, 47 (Comb) for 128, 256, 512 and 1024
  sinusoids. Sinusoid `n` points in direction `n` of the spiral lattice described in [sos_calc_mse](#sos_calc_mse)
- The lower frequency limit means that no sinusoid has a wavelength above 20 decorrelation distances. The
  direction-averaged ACF of the tables therefore stays near zero beyond the fitted range (magnitude below 0.015 at
  10, 20, 50 and 100 decorrelation distances; the ACF of one realisation keeps a residual, see [sos_val](#sos_val)), and the
  mean of the generator over a large area is not offset by sinusoids of nearly zero frequency

### Declaration:
```cpp
arma::Mat<dtype> quadriga_lib::sos_preset(
    const std::string &name,
    arma::Col<dtype> *acf = nullptr,
    arma::Col<dtype> *dist = nullptr,
    double dist_decorr = 10.0);
```

### Inputs:
- **`name`** — Name of the preset, e.g. `"Comb256"`
- **`dist_decorr`** *(optional)* — Decorrelation distance in [m]; must be > 0

### Outputs:
- **`acf`** *(optional)* — Target ACF; `[200]`
- **`dist`** *(optional)* — Sample points of the ACF in [m]; `[200]`

### Returns:
- Spatial frequencies `spatial_freq` in [1/m]; `[n_coeff, 3]`

### See also:
- [sos_init](#sos_init) (random phases for the generator)
- [sos_val](#sos_val) (evaluation)
- [sos_generate](#sos_generate) (frequencies for other ACFs)

---
<a id="sos_rand"></a>
## sos_rand
Spatially correlated Uniform distributed random numbers

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_rand) · [Python](quadriga_lib_api_python.md#sos.rand)

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a preset,
  draws its phases and evaluates it at the given positions; see [sos_val](#sos_val) for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `sos_init( n_coeff, n_gen, seed, &rotation )`, with or without a second
  device; the phases of a generator therefore do not depend on the number of generators
- Frequencies: the preset rotated by `rotation`, one rotation per seed for all generators of the call. The presets
  are isotropic, so the direction-averaged ACF does not change; beyond the fitted range, one realisation keeps a residual of
  rms `1/sqrt(2·n_coeff)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [sos_val](#sos_val); with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) `reciprocal = true`, the value does not
  change when the devices swap positions; with different ones `reciprocal = false` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- The Normal distributed value `s` of the generator is mapped to `0.5 · erfc( -s / sqrt(2) )`
- Each call with `seed = -1` gives a new realisation. With a seed >= 0 the phases are the same on all
  platforms: the same positions give the same values and nearby positions similar values, also in
  separate calls. The kernel is chosen automatically, so values from machines with and without AVX2
  differ by the tolerance stated in [sos_val](#sos_val)
- A seed selects the phases, not the field: calls with the same seed but other decorrelation distances
  or another preset return related fields, equal at the coordinate origin and correlated around it. Use
  different seeds, or several entries of `dist_decorr` in one call, for quantities that must be independent

### Declaration:
```cpp
void quadriga_lib::sos_rand(
    const double_list &dist_decorr,
    const arma::Mat<dtype> &pos,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &pos_b = arma::Mat<dtype>(),
    const double_list &dist_decorr_b = {},
    const std::string &preset = "Comb256",
    arma::sword seed = -1);
```

### Inputs:
- **`dist_decorr`** — Decorrelation distances in [m]; one generator per entry; must be >= 0; `[n_gen]`
- **`pos`** — Positions of the first device in [m]; one row per position; the number of columns sets the
  number of dimensions: `[n_pos, 1]` = `{x}`, `[n_pos, 2]` = `{x, y}` or `[n_pos, 3]` = `{x, y, z}`;
  coordinates that are not given are 0
- **`pos_b`** *(optional)* — Positions of the second device in [m]; omitted or empty = one device;
  `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]` as for `pos`; the number of columns may differ from `pos`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in [m]; requires `pos_b`;
  must be >= 0; omitted or empty = same as `dist_decorr`; `[n_gen]`
- **`preset`** *(optional)* — Name of the preset, see [sos_preset](#sos_preset)
- **`seed`** *(optional)* — Seed of the phases; must be >= -1; `-1` seeds from the system random device

### Output:
- **`val`** — Values, approximately Uniform distributed between 0 and 1; one row per position, one
  column per generator; `[n_pos, n_gen]`

### See also:
- [sos_val](#sos_val) (evaluation with given frequencies and phases)
- [sos_preset](#sos_preset), [sos_init](#sos_init) (the two steps this function combines)
- [sos_randn](#sos_randn), [sos_randi](#sos_randi) (Normal and integer values)

---
<a id="sos_randi"></a>
## sos_randi
Spatially correlated integer random numbers

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_randi) · [Python](quadriga_lib_api_python.md#sos.randi)

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a preset,
  draws its phases and evaluates it at the given positions; see [sos_val](#sos_val) for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `sos_init( n_coeff, n_gen, seed, &rotation )`, with or without a second
  device; the phases of a generator therefore do not depend on the number of generators
- Frequencies: the preset rotated by `rotation`, one rotation per seed for all generators of the call. The presets
  are isotropic, so the direction-averaged ACF does not change; beyond the fitted range, one realisation keeps a residual of
  rms `1/sqrt(2·n_coeff)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [sos_val](#sos_val); with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) `reciprocal = true`, the value does not
  change when the devices swap positions; with different ones `reciprocal = false` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- The Uniform value `u` of [sos_rand](#sos_rand) is mapped to `ceil( u · imax )`, limited to 1 ... `imax`
- Each call with `seed = -1` gives a new realisation. With a seed >= 0 the phases are the same on all
  platforms: the same positions give the same values and nearby positions similar values, also in
  separate calls. The kernel is chosen automatically, so values from machines with and without AVX2
  differ by the tolerance stated in [sos_val](#sos_val), and
  an integer can then differ by 1 where the Uniform value lies at a step
- A seed selects the phases, not the field: calls with the same seed but other decorrelation distances
  or another preset return related fields, equal at the coordinate origin and correlated around it. Use
  different seeds, or several entries of `dist_decorr` in one call, for quantities that must be independent

### Declaration:
```cpp
void quadriga_lib::sos_randi(
    const double_list &dist_decorr,
    const arma::Mat<dtype> &pos,
    arma::uword imax,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &pos_b = arma::Mat<dtype>(),
    const double_list &dist_decorr_b = {},
    const std::string &preset = "Comb256",
    arma::sword seed = -1);
```

### Inputs:
- **`dist_decorr`** — Decorrelation distances in [m]; one generator per entry; must be >= 0; `[n_gen]`
- **`pos`** — Positions of the first device in [m]; one row per position; the number of columns sets the
  number of dimensions: `[n_pos, 1]` = `{x}`, `[n_pos, 2]` = `{x, y}` or `[n_pos, 3]` = `{x, y, z}`;
  coordinates that are not given are 0
- **`imax`** — Largest value; must be > 0
- **`pos_b`** *(optional)* — Positions of the second device in [m]; omitted or empty = one device;
  `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]` as for `pos`; the number of columns may differ from `pos`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in [m]; requires `pos_b`;
  must be >= 0; omitted or empty = same as `dist_decorr`; `[n_gen]`
- **`preset`** *(optional)* — Name of the preset, see [sos_preset](#sos_preset)
- **`seed`** *(optional)* — Seed of the phases; must be >= -1; `-1` seeds from the system random device

### Output:
- **`val`** — Integer values from 1 to `imax`, each with approximately the same probability; one row per
  position, one column per generator; `[n_pos, n_gen]`

### See also:
- [sos_val](#sos_val) (evaluation with given frequencies and phases)
- [sos_preset](#sos_preset), [sos_init](#sos_init) (the two steps this function combines)
- [sos_randn](#sos_randn), [sos_rand](#sos_rand) (Normal and Uniform values)

---
<a id="sos_randn"></a>
## sos_randn
Spatially correlated Normal distributed random numbers

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_randn) · [Python](quadriga_lib_api_python.md#sos.randn)

- Convenience function: sets up one sum-of-sinusoids generator per entry of `dist_decorr` from a preset,
  draws its phases and evaluates it at the given positions; see [sos_val](#sos_val) for the model
- The generators are independent of each other and may have different decorrelation distances
- Phases: generator `g` uses column `g` of `sos_init( n_coeff, n_gen, seed, &rotation )`, with or without a second
  device; the phases of a generator therefore do not depend on the number of generators
- Frequencies: the preset rotated by `rotation`, one rotation per seed for all generators of the call. The presets
  are isotropic, so the direction-averaged ACF does not change; beyond the fitted range, one realisation keeps a residual of
  rms `1/sqrt(2·n_coeff)`, which averages out over seeds
- A decorrelation distance of 0 is replaced by 0.1 m
- One device (`pos_b` omitted): values of the generator at `pos`
- Two devices (`pos_b` given): the two-device generator of [sos_val](#sos_val); with the same decorrelation distance
  (`dist_decorr_b` omitted, or equal to `dist_decorr` for that generator) `reciprocal = true`, the value does not
  change when the devices swap positions; with different ones `reciprocal = false` and
  `spatial_freq_scale_b = dist_decorr / dist_decorr_b`
- Each call with `seed = -1` gives a new realisation. With a seed >= 0 the phases are the same on all
  platforms: the same positions give the same values and nearby positions similar values, also in
  separate calls. The kernel is chosen automatically, so values from machines with and without AVX2
  differ by the tolerance stated in [sos_val](#sos_val)
- A seed selects the phases, not the field: calls with the same seed but other decorrelation distances
  or another preset return related fields, equal at the coordinate origin and correlated around it. Use
  different seeds, or several entries of `dist_decorr` in one call, for quantities that must be independent

### Declaration:
```cpp
void quadriga_lib::sos_randn(
    const double_list &dist_decorr,
    const arma::Mat<dtype> &pos,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &pos_b = arma::Mat<dtype>(),
    const double_list &dist_decorr_b = {},
    const std::string &preset = "Comb256",
    arma::sword seed = -1);
```

### Inputs:
- **`dist_decorr`** — Decorrelation distances in [m]; one generator per entry; must be >= 0; `[n_gen]`
- **`pos`** — Positions of the first device in [m]; one row per position; the number of columns sets the
  number of dimensions: `[n_pos, 1]` = `{x}`, `[n_pos, 2]` = `{x, y}` or `[n_pos, 3]` = `{x, y, z}`;
  coordinates that are not given are 0
- **`pos_b`** *(optional)* — Positions of the second device in [m]; omitted or empty = one device;
  `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]` as for `pos`; the number of columns may differ from `pos`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in [m]; requires `pos_b`;
  must be >= 0; omitted or empty = same as `dist_decorr`; `[n_gen]`
- **`preset`** *(optional)* — Name of the preset, see [sos_preset](#sos_preset)
- **`seed`** *(optional)* — Seed of the phases; must be >= -1; `-1` seeds from the system random device

### Output:
- **`val`** — Values, approximately Normal distributed with zero mean and unit variance; one row per
  position, one column per generator; `[n_pos, n_gen]`

### See also:
- [sos_val](#sos_val) (evaluation with given frequencies and phases)
- [sos_preset](#sos_preset), [sos_init](#sos_init) (the two steps this function combines)
- [sos_rand](#sos_rand), [sos_randi](#sos_randi) (Uniform and integer values)

---
<a id="sos_remove_bias"></a>
## sos_remove_bias
Remove the sample mean of sum-of-sinusoids generators over a set of positions

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_remove_bias) · [Python](quadriga_lib_api_python.md#sos.remove_bias)

- One realisation of a spatially correlated random field has a non-zero mean over a finite set of
  positions. Its variance over the realisations is the mean of the autocorrelation function (ACF) over all
  pairs of positions, which is much larger than `1 / n_pos` when the positions lie within a few
  decorrelation distances of each other. This is a property of any correlated field, not an error of the
  generator
- This function adds one offset to all phases of a generator such that the mean of the Normal distributed
  values of [sos_val](#sos_val) over the given positions becomes zero
- Closed form, no iteration: with `z_n = mean over the positions of exp( j·2·pi · f_n·x )` and
  `Z = sum_n z_n · exp( j·phi_n )`, the mean is `sqrt(2/n_coeff) · Re( exp( j·offset ) · Z )`, which
  vanishes for `offset = pi/2 - arg(Z)` and for that value minus pi; the one with the smaller magnitude is
  applied, so the offset lies between -pi/2 and pi/2
- One offset per generator; with two devices (`pos_b` given) it zeroes the mean of the two-device value of
  [sos_val](#sos_val) with the same `spatial_freq_scale_b` and `reciprocal`
- Two reciprocal devices at a position where the normalization of [sos_val](#sos_val) is singular (`c = -1`) throw
- Effect on the statistics: the result is the field conditioned on a zero mean over the positions. The
  variance at a position drops from 1 to `1 - c^2 / v`, where `v` is the variance of the sample mean and
  `c` the mean ACF between that position and all positions; on average over the positions the loss is at
  least `v`. It is small only if the positions spread over many decorrelation distances. For positions
  within about one decorrelation distance most of the variance is removed
- Rule of thumb, measured for 200 positions in a square with the edge `L` and the decorrelation distance
  `d` (`Comb256`): the variance drops by 74 % for `L = d`, 44 % for `L = 2·d`, 14 % for `L = 5·d`, 5 % for
  `L = 10·d`, 2.5 % for `L = 20·d` and less than 1 % from `L = 50·d` on
- The zero mean holds for exactly these positions and frequencies. It is lost when the phases are used
  with other frequencies (another decorrelation distance) or positions
- The mean of the Uniform output of [sos_val](#sos_val) is not exactly 0.5 afterwards
- Phases are returned in the interval from -pi (included) to pi (excluded). A generator whose `abs(Z)` is
  below `1e-14 · n_coeff` already has a zero mean for every offset and is left unchanged, also if its
  phases lie outside that interval
- The sums over the positions are computed in parallel over the sinusoids; the result does not depend
  on the number of threads

### Declaration:
```cpp
void quadriga_lib::sos_remove_bias(
    const arma::Mat<dtype> &spatial_freq,
    arma::Mat<dtype> &phase,
    const arma::Mat<dtype> &pos,
    const arma::Mat<dtype> &pos_b = arma::Mat<dtype>(),
    double spatial_freq_scale_b = 1.0,
    bool reciprocal = true,
    arma::Mat<dtype> *offset = nullptr,
    arma::Mat<dtype> *mean_before = nullptr);
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m]; `n_dim` = 1, 2 or 3; `[n_coeff, n_dim]`
- **`phase`** — Phases in [rad]; one column per generator; updated in-place; `[n_coeff, n_gen]`
- **`pos`** — Positions of the first device in [m]; one row per position; the number of columns sets the
  number of dimensions: `[n_pos, 1]` = `{x}`, `[n_pos, 2]` = `{x, y}` or `[n_pos, 3]` = `{x, y, z}`;
  coordinates that are not given are 0; not more columns than `spatial_freq`
- **`pos_b`** *(optional)* — Positions of the second device in [m]; omitted or empty = one device;
  `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]` as for `pos`
- **`spatial_freq_scale_b`** *(optional)* — Spatial-frequency scale of the second device as in [sos_val](#sos_val); must be > 0;
  other than 1 requires `pos_b` and `reciprocal = false`
- **`reciprocal`** *(optional)* — Two devices: the mode of [sos_val](#sos_val)

### Outputs:
- **`offset`** *(optional)* — Offsets added to the phases in [rad]; `[n_gen, 1]`
- **`mean_before`** *(optional)* — Sample mean of the values of [sos_val](#sos_val) for the given arguments before the
  correction; `[n_gen, 1]`

### See also:
- [sos_val](#sos_val) (the values whose mean is removed)

---
<a id="sos_val"></a>
## sos_val
Spatially correlated random values at given positions

Also in: [MATLAB](quadriga_lib_api_mex.md#sos_val) · [Python](quadriga_lib_api_python.md#sos.val)

- Sum-of-sinusoids generator: at position `x` a generator with `n_coeff` sinusoids produces
  `s(x) = sqrt(2/n_coeff) · sum_n cos( 2·pi · f_n·x + phi_n )`, with the frequencies `f_n` (rows of `spatial_freq`)
  and the phases `phi_n` (one column of `phase`)
- For uniformly random phases, `s` has zero mean, unit variance and the autocorrelation function (ACF)
  `(1/n_coeff) · sum_n cos( 2·pi · f_n·dx )`, which approximates the target ACF the frequencies were
  fitted to; with many sinusoids the values are approximately Normal distributed
- All generators of one call share the frequencies; each column of `phase` is one generator. The sines and
  cosines of the positions are computed once and reused for all generators
- Positions may have fewer columns than `spatial_freq`; missing coordinates are 0
- One device (`pos_b` omitted): `val = s(pos)`
- Two devices (`pos_b` given): one generator over the positions of both,
  `s(x, y) = sqrt(2/n_coeff) · sum_n cos( 2·pi · (f_n·x + b·f_p(n)·y) + phi_n )`, with `b = spatial_freq_scale_b` and
  `p` a fixed pseudo-random permutation of the sinusoids that depends only on `n_coeff` and pairs no sinusoid with
  itself. The correlation of two links approximates the product of the ACFs of the two moves; while one device
  stays at its position, it is the ACF of one device (with `reciprocal = true` for devices more than about one
  decorrelation distance apart)
- `reciprocal = true` (requires `b = 1`): `val = ( s(pos, pos_b) + s(pos_b, pos) ) / sqrt( 2 + 2·c )` with
  `c = (1/n_coeff) · sum_n cos( 2·pi · (f_n - f_p(n))·(pos - pos_b) )`. The value does not change when the two
  devices swap their positions; for devices closer than about one decorrelation distance the correlation of two
  links contains the term this symmetry requires
- `reciprocal = false`: `val = s(pos, pos_b)`. With `pos` and `pos_b` exchanged, the same phases give a second
  field with the same statistics, for example the arrival value of a link whose departure value is `val`
- For large moves of both devices the correlation keeps a residual with rms `1/sqrt(2·n_coeff)`
- With `reciprocal = true`, a position where `c = -1` (possible only for tables with few sinusoids) gives NaN
- `uniform = true` maps the values to `0.5 · erfc( -val / sqrt(2) )`, which is uniform between 0 and 1
  as far as `val` is Normal distributed. The limits 0 and 1 are included: a value far out in the tail is
  rounded to them, for `dtype = float` every value above about 5.42 gives 1
- Kernels: GENERIC computes in double precision. AVX2 reduces the argument `f_n·x` to one period in
  double precision, evaluates sine and cosine in single precision and accumulates in double precision;
  its values differ from GENERIC by less than `4e-7 · sqrt( 2·n_coeff )`, typically by less than 1e-6; with two
  devices and `reciprocal = true` the difference is scaled by `2 / sqrt( 2 + 2·c )`, at most about 1.7 for the presets;
  with 2 sinusoids the difference can exceed this scaled bound, measured up to about 20 times
- Accuracy far from the origin: the argument `f_n·x` is known to about 1e-16 of its size. The bound
  between the kernels holds up to about 1e9 periods of the sinusoids; beyond that both kernels lose
  accuracy at the same rate, and from 2^53 periods on every position returns the value at the origin
- A NaN or infinite coordinate gives NaN at that position and does not affect other positions
- The value at a position does not depend on the other positions or generators of the call, nor on the
  number of threads
- For `dtype = float` the inputs are converted to double, the computation is the same and the result is
  rounded to single precision
- Memory: for `dtype = double` the values are computed in `val`; two devices with `reciprocal = true` need one
  more array of the size of `val`, and `dtype = float` one array of that size in double precision

### Declaration:
```cpp
void quadriga_lib::sos_val(
    const arma::Mat<dtype> &spatial_freq,
    const arma::Mat<dtype> &phase,
    const arma::Mat<dtype> &pos,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &pos_b = arma::Mat<dtype>(),
    double spatial_freq_scale_b = 1.0,
    bool reciprocal = true,
    bool uniform = false,
    int use_kernel = 0);
```

### Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m]; `n_dim` = 1, 2 or 3; `[n_coeff, n_dim]`
- **`phase`** — Phases in [rad]; one column per generator; `[n_coeff, n_gen]`
- **`pos`** — Positions of the first device in [m]; one row per position; the number of columns sets the
  number of dimensions: `[n_pos, 1]` = `{x}`, `[n_pos, 2]` = `{x, y}` or `[n_pos, 3]` = `{x, y, z}`;
  coordinates that are not given are 0; not more columns than `spatial_freq`
- **`pos_b`** *(optional)* — Positions of the second device in [m]; omitted or empty = one device;
  `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]` as for `pos`; the number of columns may differ from `pos`
- **`spatial_freq_scale_b`** *(optional)* — Spatial-frequency scale of the second device, i.e. decorrelation distance of
  the first device divided by that of the second; must be > 0; other than 1 requires `pos_b` and `reciprocal = false`
- **`reciprocal`** *(optional)* — Two devices: `true` = the value does not change when the devices swap positions
- **`uniform`** *(optional)* — Output distribution: `false` = Normal(0,1), `true` = Uniform between 0 and 1
- **`use_kernel`** *(optional)* — Compute kernel: 0 = auto (AVX2 if available), 1 = GENERIC, 2 = AVX2;
  throws if the requested kernel is unavailable

### Output:
- **`val`** — Values; one row per position, one column per generator; `[n_pos, n_gen]`

### See also:
- [sos_preset](#sos_preset) (frequencies and ACF of the predefined models)
- [sos_init](#sos_init) (random phases)
- [sos_map](#sos_map) (evaluation on a grid)
- [sos_randn](#sos_randn) (generator set-up and evaluation in one call)
