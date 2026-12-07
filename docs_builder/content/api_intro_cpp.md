+++
title = "C++ API"
description = "%%GAP: C++ API reference for Quadriga-Lib: antenna arrays, channel generation, statistics, the 3GPP stochastic model and site-specific simulation tools.%%"
lead = "%%GAP: Reference for the C++17 library, version {{ version }}. All functions live in the `quadriga_lib` namespace.%%"
+++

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
- Flags: named on/off options, one argument `flags` of type `quadriga_lib::flag_list`. A name says what the option does when it is set, never negated, and one concept has one name, e.g. `uplink` (reverse link), `use_absolute_delays`, `oxygen`. Each function lists its names and its default list; a given list replaces the default list, so a default-on option is switched off by leaving it out of a given list. C++: one name (`"uplink"`), a brace list (`{"oxygen", "link_gain"}`) or a `std::vector<std::string>`; `{}` = no flag, an omitted argument = the default list. Python: `None` or omitted = the default list, a `str` = one flag, a list or tuple of `str`, `[]` = no flag. MATLAB / Octave: omitted, `[]` or `''` = the default list, a char array = one flag, a cell array of char arrays, `{}` = no flag. Unknown and repeated names throw. A single `bool` option of other functions follows the same naming rule, named for what `true` does, e.g. `wrapping`, `uplink` (`true` = reverse link, e.g. in `qrt_file_read` the origin is the receiver; `channel_reverse` reverses a channel).
- Not given / all: an omitted optional input (C++ an empty container, or `nullptr` for an input passed by pointer, MATLAB / Octave `[]`, Python `None`), never a value inside an index or ID range. Exception: for a `flags` argument with a default list, `{}` in C++ (and `[]` in Python, `{}` in MATLAB / Octave) sets no flag; only an omitted argument gives the default list ("Flags"). Special values kept: `seed = -1` (system random device), `set_id = -1` (shared set; MATLAB / Octave `0`, the 1-based form of -1), `qdant_write` `id = 0` (append with a new ID), and `0` = unlimited for count limits.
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

- `layout`: the nodes of a radio network and how they move, in two tables, the Tx nodes (BS, AP) and the Rx nodes (UT, STA), with their antennas, the link states of one realisation and the lattice of the wrap-around; the two [layout CSV files](formats.html#layout_csv) hold the same tables.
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
