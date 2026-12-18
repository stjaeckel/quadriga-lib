// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_mex_types.hpp"
#include "qd_helpers_wrappers.hpp"

/*!SECTION
Channel data and processing
SECTION!*/

/*!SECTION_DESC
A **channel** describes the propagation between a transmit and a receive antenna array: for each snapshot, a set of
paths or rays, each with a complex coefficient per antenna pair and a delay. The functions of this section store
channels in files, turn them into frequency responses, prepare them for link-level simulation, compute their statistics
and show the paths in 3D. The channels themselves come from the functions of section "Channel generators" or from
[[get_channels_layout]].<br><br>

A channel struct ([[channel]]) contains:

- The positions and orientations of the transmitter and the receiver, per snapshot or fixed
- The complex **coefficients** `coeff` and the **delays** `delay`, `[n_rx, n_tx, n_path, n_snap]`
- Optionally, antenna-independent path data: path gain, path length, polarization transfer matrix, angles, scatterer
  positions and the interaction points of ray-traced paths
- Unstructured metadata: named values of any type

**Terms**:

| Term | Meaning |
| --- | --- |
| Snapshot | One sample of the channel at one time or position. Each of the `n_snap` snapshots has its own number of paths. |
| Path | The route a wave takes from the Tx to the Rx, e.g. via a reflection at a wall, as a ray tracer finds it. |
| Ray | A wave of a channel model such as TR 38.901, described only by its power, its delay and its directions at both ends, without a route in between. |
| Path dimension | A channel holds the paths of a ray tracer or the rays of a channel model along the dimension `n_path`, and names their data `path_` in both cases. |
| Coefficient | The complex amplitude $a$ of one path for one antenna pair. It includes the antenna patterns, the polarization and the path gain. |
| Delay | The propagation delay $\tau$ of a path in s, given per antenna pair `[n_rx, n_tx, n_path]` or once for all pairs `[1, 1, n_path]`. |
| CIR | The channel impulse response of one snapshot: its coefficients and delays. |
| Frequency response | The channel matrix $H_k = \sum_l a_l \, e^{-j 2\pi f_k \tau_l}$ at subcarrier $k$, with $f_k$ the offset of the subcarrier from the carrier (the absolute frequency for `_mf`). |
| Multi-frequency channel | Coefficients sampled at several frequencies, one entry per frequency, as [[get_channels_multifreq]] produces them. Its functions have the suffix `_mf`. |
| Slot | One storage place of an HDF5 channel file, addressed by four indices `(ix, iy, iz, iw)`, e.g. for Tx, Rx and frequency. |
| Storage layout | The fixed grid of slots of an HDF5 channel file. |
| Origin, destination | A QRT file holds the paths from each origin (a Tx position) to a list of CIR positions. A destination (a receiver) owns a run of consecutive CIR positions, e.g. a track. |

**Workflow**:

1. Generate the channels, or read them: [[hdf5_read_channel]] from a channel file, [[qrt_read]] from the output
   of the QRT ray tracer
2. Optionally, map the delays to a tap grid with [[quantize_delays]], or join the segments of a track with
   [[crossfade_segments]]
3. Compute the frequency response at the subcarriers with [[freq_response]], or with [[freq_response_mf]] for
   coefficients sampled at several frequencies
4. Evaluate the channels: [[calc_delay_spread]], [[calc_angular_spread]], [[calc_k_factor]], [[calc_xpr]],
   [[calc_capacity]], or their frequency responses: [[calc_eigenvalues]]
5. Store them with [[hdf5_write_channel]], or show the paths with [[export_channel_obj]]

**Functions by task**:

| Task | Functions |
| ---- | --------- |
| Store and read channels | [[hdf5_create_file]], [[hdf5_write_channel]], [[hdf5_read_channel]], [[hdf5_read_layout]], [[hdf5_reshape_layout]] |
| Store and read metadata | [[hdf5_write_dset]], [[hdf5_read_dset]], [[hdf5_read_dset_names]] |
| Path files (QRT) | [[qrt_parse]], [[qrt_read]] |
| Frequency response | [[freq_response]], [[freq_response_mf]] |
| Process | [[quantize_delays]], [[crossfade_segments]] |
| Correlation matrices for TDL channels | [[spatial_correlation]] |
| Statistics | [[calc_delay_spread]], [[calc_angular_spread]], [[calc_k_factor]], [[calc_xpr]], [[calc_eigenvalues]], [[calc_capacity]] |
| Show | [[export_channel_obj]] |

**Conventions**:

- **Snapshots**: Coefficients and delays of several snapshots are one array with the snapshot on the last dimension, as
  in the channel struct, or cell arrays with one array per snapshot ([[freq_response]]).
- **Indices**: 1-based, also the slot indices of the HDF5 files and the CIR and origin indices of the QRT files.
- **File formats**: [HDF5 channel files](formats.html#hdf5_channel) store channels with antennas, one per slot, in
  single precision; [QRT files](formats.html#qrt) store the paths of a ray tracer or the rays of the GBSM before the
  antennas are applied.
SECTION_DESC!*/

/*!SECTION_DESC
# channel
Channel struct

- MIMO channel between a transmit and a receive antenna array: coefficients, delays and path data per snapshot (see
  **What a channel holds** above)
- Returned by [[get_channels_layout]], [[get_channels_tr38901]], [[get_channels_cdl]], [[get_channels_tdl]],
  [[get_channels_ieee_indoor]], [[get_channels_from_rays]] and [[gbsm_channel]], read from a file by
  [[hdf5_read_channel]]; taken by [[hdf5_write_channel]], [[channel_reverse]], [[crossfade_segments]] and
  [[export_channel_obj]]
- Several channels are a 1xN struct array. A field with one entry per snapshot is one array with the snapshot on the
  last dimension, zero-padded where the number of paths differs between snapshots; `n_path` is the largest number of
  paths of the snapshots. A field exists if a channel of the array has the member; the other channels get an empty value
- The unstructured data (metadata) is not part of the struct: [[hdf5_read_channel]] and [[hdf5_write_channel]] take
  and return it as a struct array `par` of the size of the channel struct array, one field per dataset

| Field | Size | Description |
| --- | --- | --- |
| `name` | char, at most 255 characters | Name of the channel |
| `center_freq` | scalar or `[n_snap, 1]` | Center frequency in Hz |
| `tx_pos` | `[3, 1]` or `[3, n_snap]` | Transmitter positions in m |
| `rx_pos` | `[3, 1]` or `[3, n_snap]` | Receiver positions in m |
| `tx_orientation` | `[3, 1]`, `[3, n_snap]` or `[]` | Transmitter orientation (bank, tilt, heading) in rad |
| `rx_orientation` | `[3, 1]`, `[3, n_snap]` or `[]` | Receiver orientation (bank, tilt, heading) in rad |
| `coeff` | `[n_rx, n_tx, n_path, n_snap]` | Coefficients, complex |
| `delay` | `[n_rx, n_tx, n_path, n_snap]` or `[1, 1, n_path, n_snap]` | Delays in s, per antenna pair or shared by all pairs; a channel without coefficients has shared delays only |
| `path_gain` | `[n_path, n_snap]` | Path gain, linear, without antennas |
| `path_length` | `[n_path, n_snap]` | Path length in m from the Tx to the Rx phase center |
| `polmat` | `[8, n_path, n_snap]` | Polarization transfer matrices, interleaved real and imaginary parts |
| `path_angles` | `[n_path, 4, n_snap]` | Departure and arrival angles (AOD, EOD, AOA, EOA) in rad |
| `fbs_pos` | `[3, n_path, n_snap]` | First-bounce scatterer positions in m |
| `lbs_pos` | `[3, n_path, n_snap]` | Last-bounce scatterer positions in m |
| `n_interact` | uint32, `[n_path, n_snap]` | Number of interactions of each path, 0 = LOS; with `interact_coord` |
| `interact_coord` | `[3, max(sum(n_interact)), n_snap]` | Interaction points of the paths in m, in path order |
| `initial_position` | int32 scalar | 1-based index of the reference snapshot, mainly for internal use; a missing field means 1 |

- **Inputs**: all fields are optional, a missing field is an empty member; unknown fields are an error unless the field
  `strict` is `false` (see [General usage notes](mex_api.html#sec-general-usage-notes))
SECTION_DESC!*/

/*!MD
# HDF5_READ_CHANNEL
Read channel objects from one or several slots of an HDF5 channel file

- Returns the channels of the selected slots that hold data as a struct array `chan`, and their unstructured data as
  a struct array `par` of the same size
- `ix`, `iy`, `iz` and `iw` select the slots along each dimension; the selection is every combination, in
  column-major order (`ix` fastest), and empty slots are skipped ([[hdf5_read_layout]] tells which slots hold data)
- `i_snap` reads only the given snapshots of every selected slot (see Notes)
- No data in the selection gives `0x0` structs

## Usage:
```
[ chan, par ] = quadriga_lib.hdf5_read_channel( fn, ix, iy, iz, iw, i_snap );
```

## Inputs:
- **`fn`** — File name of an existing channel file
- **`ix`**, **`iy`**, **`iz`**, **`iw`** — Slot indices along x, y, z and w, 1-based, inside the layout; scalar
  or vector; default: `[]` (all slots of the dimension)
- **`i_snap`** — Snapshot indices, 1-based, any order, repeats allowed, at most `n_snap` of every selected slot that
  has snapshots; `[n_out, 1]`; default: `[]` (all snapshots)

## Outputs:
- **`chan`** — Channels, one per selected slot that holds data; struct array `[1, n_chan]`, see [[channel]]. A
  field exists if a channel of the selection has it; the other channels get an empty value
- **`par`** — Unstructured data; struct array `[1, n_chan]` whose fields are the dataset names of all channels
  (without the prefix `par_`); a channel without a dataset gets an empty value; `0x0` struct if no channel has
  unstructured data

## Notes:
- **Snapshot selection**: fields with one entry per snapshot are sliced, also positions, orientations and
  `center_freq` stored per snapshot; values stored once and the unstructured data are kept. A slot without snapshots
  (only unstructured data) ignores `i_snap`
- **Round trip** with [[hdf5_write_channel]]: the values come back in single precision; empty orientations come back as
  `[3, 1]` zeros
- **Unstructured data**: the datasets of the slot with the prefix `par_`, in their stored class and shape
  ([[hdf5_read_dset]]); datasets of another prefix are not read
- **Errors**: a missing file, an index outside the layout, an index in `i_snap` beyond the snapshots of a slot, or a
  file that is not a channel file of the [HDF5 channel file format](formats.html#hdf5-compatibility)

## See also:
- [[hdf5_read_layout]] (finds the occupied slots)
- [[hdf5_write_channel]] (writes channels)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs < 1 || nrhs > 6)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string fn = qd_mex_get_string(prhs[0], "", "fn");

    // Slot indices (1-based -> 0-based); omitted or [] selects the full extent
    auto get_idx = [&](int arg_idx, const char *name) -> arma::u32_vec
    {
        if (arg_idx >= nrhs || mxGetNumberOfElements(prhs[arg_idx]) == 0)
            return arma::u32_vec();
        return qd_mex_get_index_Col<unsigned>(prhs[arg_idx], name);
    };
    const arma::u32_vec ix = get_idx(1, "ix"), iy = get_idx(2, "iy"), iz = get_idx(3, "iz"), iw = get_idx(4, "iw");
    const arma::uvec i_snap = (nrhs < 6) ? arma::uvec() : qd_mex_get_index_Col(prhs[5], "i_snap"); // 1-based -> 0-based

    // Occupied slots of the selection, then their channels
    std::vector<quadriga_lib::channel<double>> channels;
    arma::u32_vec dims, channel_id;
    CALL_QD(dims = quadriga_lib::hdf5_read_layout(fn, &channel_id));
    CALL_QD(channels = quadriga_lib::hdf5_read_channel<double>(fn, qd_hdf5_select_slots(fn, dims, channel_id, ix, iy, iz, iw), i_snap));

    // Keep par-only channels (c.empty() ignores par_data); check the structured data
    channels.erase(std::remove_if(channels.begin(), channels.end(), [](const quadriga_lib::channel<double> &c)
                                  { return c.empty() && c.par_names.empty(); }),
                   channels.end());
    for (const auto &c : channels)
        if (!c.empty())
        {
            const std::string error_msg = c.is_valid();
            if (!error_msg.empty())
                qd_mex_cpp_error(error_msg);
        }

    // Output 1: chan struct array (qd_mex_channel2struct handles empty vector)
    plhs[0] = qd_mex_channel2struct(channels, false);

    // Output 2: par struct array with the union of par_names across all channels
    if (nlhs > 1)
    {
        // Collect union of field names, preserving first-seen order
        std::vector<std::string> par_field_names;
        for (const auto &c : channels)
            for (const auto &n : c.par_names)
                if (std::find(par_field_names.begin(), par_field_names.end(), n) == par_field_names.end())
                    par_field_names.push_back(n);

        if (par_field_names.empty() || channels.empty())
        {
            std::vector<std::string> none;
            plhs[1] = qd_mex_make_struct(none, 0);
        }
        else
        {
            plhs[1] = qd_mex_make_struct(par_field_names, channels.size());
            for (size_t k = 0; k < channels.size(); ++k)
            {
                const auto &c = channels[k];
                for (size_t n = 0; n < c.par_names.size(); ++n)
                    qd_mex_set_field(plhs[1], c.par_names[n], qd_mex_any2matlab(c.par_data[n]), k);
            }
        }
    }
}
