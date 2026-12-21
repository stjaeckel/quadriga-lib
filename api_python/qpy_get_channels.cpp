// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

// Path inputs of the channel functions: true if 'h' is a list of numpy arrays (batch mode) or an empty list
static inline bool qd_python_is_array_list(const py::handle &h)
{
    if (!py::isinstance<py::list>(h))
        return false;
    py::list lst = py::reinterpret_borrow<py::list>(h);
    return lst.size() == 0 || py::isinstance<py::array>(lst[0]);
}

// Aliases the arrays of a list (batch mode), or a single input as a one-entry vector, without copying the data (arrays
// that are not Fortran-contiguous float64 are copied, as are lists and scalars of a single input). T is
// arma::Col<double>, arma::Mat<double> or arma::Cube<double>.
// Every entry is added to 'keep_alive': the aliased memory must stay valid while the GIL is released, even if another
// thread removes the entry from the list.
template <typename T>
static inline std::vector<T> qd_python_alias_list(const py::handle &h, bool batch, std::vector<py::object> &keep_alive)
{
    std::vector<T> out;
    auto add = [&](const py::handle &item)
    {
        keep_alive.push_back(py::reinterpret_borrow<py::object>(item));
        if constexpr (std::is_same_v<T, arma::Col<double>>)
            out.push_back(qd_python_numpy2arma_Col<double>(keep_alive.back(), true));
        else if constexpr (std::is_same_v<T, arma::Mat<double>>)
            out.push_back(qd_python_numpy2arma_Mat<double>(keep_alive.back(), true));
        else
            out.push_back(qd_python_numpy2arma_Cube<double>(keep_alive.back(), true));
    };
    if (batch)
    {
        py::list lst = py::reinterpret_borrow<py::list>(h);
        out.reserve(lst.size());
        for (auto item : lst)
            add(item);
    }
    else
        out.reserve(1), add(h);
    return out;
}

// Adds all values of a dict (e.g. an arrayant whose patterns are aliased) to 'keep_alive'
static inline void qd_python_keep_dict_values(const py::dict &dict, std::vector<py::object> &keep_alive)
{
    for (auto item : dict)
        keep_alive.push_back(py::reinterpret_borrow<py::object>(item.second));
}

// Frequency selection of the channel wrappers: all snapshots must have the same number of frequencies 'n_freq' in
// 'path_gain' [n_path, n_freq] and 'polmat' [8, n_path, n_freq], 'center_freq' is empty or has 'n_freq' entries, and
// 'i_freq' < n_freq (unless there are no snapshots). The slice 'i_freq' of every snapshot is aliased into 'path_gain_f'
// and 'polmat_f'; returns the selected center frequency (0 for an empty 'center_freq').
static inline double qd_python_select_freq(const std::vector<arma::Mat<double>> &path_gain, const std::vector<arma::Cube<double>> &polmat,
                                    const arma::Col<double> &center_freq, arma::uword i_freq,
                                    std::vector<arma::vec> &path_gain_f, std::vector<arma::mat> &polmat_f)
{
    const size_t n_snap = path_gain.size();
    arma::uword n_freq = 0ULL;
    for (size_t i = 0; i < n_snap; ++i)
    {
        const arma::uword n_freq_i = path_gain[i].n_cols;
        if (i == 0)
            n_freq = n_freq_i;
        else if (n_freq_i != n_freq)
            throw std::invalid_argument("All entries of 'path_gain' must have the same number of frequencies.");

        if (polmat[i].n_slices != n_freq_i)
            throw std::invalid_argument("Inputs 'path_gain' and 'polmat' must have the same number of frequencies.");
    }

    if (!center_freq.empty() && center_freq.n_elem != n_freq)
        throw std::invalid_argument("Input 'center_freq' must have one entry per frequency of 'path_gain'.");

    if (n_snap != 0 && i_freq >= n_freq)
        throw std::out_of_range("Input 'i_freq' exceeds the number of frequencies.");

    path_gain_f.clear(), polmat_f.clear();
    path_gain_f.reserve(n_snap), polmat_f.reserve(n_snap);
    for (size_t i = 0; i < n_snap; ++i)
    {
        path_gain_f.emplace_back(const_cast<double *>(path_gain[i].colptr(i_freq)), path_gain[i].n_rows, false, true);
        polmat_f.emplace_back(const_cast<double *>(polmat[i].slice_memptr(i_freq)), polmat[i].n_rows, polmat[i].n_cols, false, true);
    }
    return center_freq.empty() ? 0.0 : center_freq.at(i_freq);
}

// Position or orientation input of the planar and spherical wrappers: in batch mode a [3, n_snap] matrix or one column
// for all snapshots (checked by the C++ core), else any 3-element array, returned as [3, 1]
static inline arma::Mat<double> qd_python_get_xyz(const py::handle &h, const char *name, bool batch)
{
    return batch ? qd_python_numpy2arma_Mat<double>(h, true)
                 : arma::Mat<double>(qd_python_numpy2arma_Col<double>(h.cast<py::array_t<double>>(), false, false, name, 3));
}

// IRS arrayant dict: the port weights hold the IRS weights; without one, C++ raises instead of using identity
static inline quadriga_lib::arrayant<double> qd_irs_dict2arrayant(const py::dict &irs, const std::string &var_name,
                                                                    const py::handle &strict)
{
    auto ant = qd_python_dict2arrayant(irs, var_name, strict, true);
    auto given = [&](const char *key)
    { return irs.contains(key) && !irs[key].is_none() && py::array::ensure(irs[key]).size() != 0; };
    if (!given("port_weights"))
        ant.port_weights.reset();
    return ant;
}

/*!SECTION
Channel generators
SECTION!*/

/*!SECTION_DESC
The functions of this section compute the channel coefficients of a link from its paths or rays and the antenna
arrays at both ends. They apply the antenna patterns, the polarization and the motion of the antennas, and return the
coefficients and delays that the functions of section "Channel data and processing" work with. The coefficients are
given per port pair: `n_tx` and `n_rx` count the ports of the antenna arrays, after their port weights.<br><br>

Paths come from a ray tracer (e.g. [[qrt_read]]), rays from the geometry-based stochastic model, both also from the
user. For complete channels of a network layout, see [[get_channels_layout]]. The [tutorials](tutorials.html) introduce
the channel models (series "Introduction to wireless channel modeling").<br><br>

All functions of this section are in the submodule `quadriga_lib.channel`, without the prefix `get_channels_` of their
C++ and MATLAB names: `get_channels_spherical` is called as `quadriga_lib.channel.spherical`. The arrays are
as in [[arrayant]]; the coefficients are returned as complex arrays.<br><br>

**Terms**:

| Term | Meaning |
| --- | --- |
| Path dimension | The dimension `n_path` holds the paths of a ray tracer or the rays, clusters or taps of a channel model, as defined in [Channel data and processing](python_api.html#sec-channel-data-and-processing). A tap is the sum of rays with nearly the same delay. |
| Path gain | The linear power gain of a path without antennas, `(n_path,)`. |
| Path length | The length of a path from the Tx to the Rx phase center in m, which sets its delay. |
| Polarization transfer matrix (`polmat`) | The Jones matrix of each path, `(8, n_path)` with interleaved real and imaginary parts, rows 0-1 (rx V, tx V), 2-3 (rx H, tx V), 4-5 (rx V, tx H), 6-7 (rx H, tx H). |
| Absolute delays | The flag `"absolute"` keeps the LOS delay in all paths. Without it, the delays are relative to the LOS path. |
| Vector form | [[channel.planar]] and [[channel.spherical]] take the path inputs of several snapshots as lists of arrays, one per snapshot, and return lists. |
| Model table | The fixed clusters (CDL) or taps (TDL) of a link-level model with their delays, powers and angles. A call scales it and returns one path per row, the LOS path first where the model has one. The test profiles of TS 38.101-4, TS 36.101 and TS 38.101-5 have no angles and are not scaled. |
| Port pair | One Tx and one Rx port of a CDL or TDL channel, in the order of the elements of one `coeff` slice. |

**Functions by task**:

| Task | Functions |
| --- | --- |
| Channels from paths given by their scatterers; every element sees each path from its own position (spherical wavefronts), for large antenna arrays and short distances | [[channel.spherical]] |
| Channels from paths given by their departure and arrival angles; all elements see the same direction (planar wavefronts) | [[channel.planar]] |
| As [[channel.spherical]], at several frequencies with frequency-dependent antennas, path gains and polarization, for radio and acoustic waves | [[channel.multifreq]] |
| Channels over an intelligent reflecting surface (IRS), from two path sets that meet at the IRS | [[channel.irs]] |
| Complete channels of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF) in one call | [[channel.tr38901]] |
| Complete channels of the IEEE TGn, TGac, TGah and TGax indoor models | [[channel.ieee_indoor]] |
| Link-level channels of the CDL models of TR 38.901 and the NTN models of TR 38.811, with real antenna arrays | [[channel.cdl]] |
| Link-level channels of the TDL models of TR 38.901 and TR 38.811 and the test profiles of TS 38.101-4, TS 36.101 and TS 38.101-5, with fading per port pair, optionally correlated with a matrix from [[channel.spatial_correlation]] | [[channel.tdl]] |
SECTION_DESC!*/

/*!MD
# channel.planar
Calculate MIMO channel coefficients and delays for planar wave propagation

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; a path is given by its
  departure and arrival angles, which all elements of an array share (planar wavefronts)
- Path $l$ of the element pair $(t, r)$ has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \quad \tau_l = d / c, \quad d = \ell_l + d_t + d_r$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  at the path angles, the path length $\ell_l$ between the phase centers (used as given), the distances $d_t$, $d_r$ of
  the elements from the wavefront planes through the phase centers (negative for elements closer to the other end of the
  path), the center frequency $f_c$ and the speed of light $c$; the port weights then combine the elements into ports
- The positions enter only through the Tx-Rx distance (relative delays, LOS path)
- Vector form: with lists of arrays as path inputs, one per snapshot, the outputs are lists; the snapshots are computed
  in parallel
- Path data of several frequencies: `path_gain`, `polmat` and `center_freq` may hold `n_freq` frequencies, of which
  `i_freq` selects one (Python only, since the C++ function takes the data of one frequency)

## Usage:
```
coeff, delay, rx_Doppler = quadriga_lib.channel.planar( tx_array, rx_array, tx_pos, tx_orientation, \
    rx_pos, rx_orientation, aod, eod, aoa, eoa, path_gain, path_length, polmat, center_freq, *, \
    flags, tx_element_gain, use_kernel, i_freq, strict )
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx antenna array ([[arrayant]]) with 3D patterns and `n_tx` and `n_rx` ports;
  a 4D (multi-frequency) dict raises `ValueError` (use [[channel.multifreq]])
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `(3,)`; vector form: `(3, n_snap)`, or `(3,)` or `(3, 1)` for
  all snapshots
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation (bank, tilt, heading) in rad; shapes as `tx_pos`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `(n_path,)`; vector form: lists with `n_snap`
  entries
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS (the direction from the Rx toward the incoming
  path); `(n_path,)`; vector form: lists
- **`path_gain`** — Path gains, linear power, >= 0; `(n_path,)` or `(n_path, n_freq)`; vector form: list
- **`path_length`** — Path lengths in m between the Tx and Rx phase centers; `(n_path,)`; vector form: list
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section description); `(8, n_path)` or
  `(8, n_path, n_freq)`; vector form: list
- **`center_freq`** — Center frequency in Hz, >= 0, or NaN, `(n_freq,)`; 0, NaN or `None`: no delay phase
  (Notes); default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"absolute"`: keep the delay of the Tx-Rx distance in all delays; else delays relative to it (Notes)
  - `"losfirst"`: put the LOS path into an added slot 0, with zero power if there is none (Notes)
- **`tx_element_gain`** — Complex gain of each Tx element for each input path, a factor on the coefficients of its
  element pairs before the port weights (e.g. the visibility regions of [[gbsm.channel]]) (Notes);
  `(n_tx_elements, n_path)`; vector form: the same for all snapshots; default: `None` = 1
- **`use_kernel`** — Kernel of the antenna interpolation ([usage notes](python_api.html#sec-general-usage-notes)); 0 =
  auto; AVX2 computes in single precision; `int`; default: 0
- **`i_freq`** — 0-based frequency index into `path_gain`, `polmat` and `center_freq`, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out)` with `n_out = n_path`, or `n_path + 1` with
  `"losfirst"`; vector form: lists of `n_snap` such arrays, as all outputs
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out)`
- **`rx_Doppler`** — Doppler weight of each path for an Rx moving along its local x-axis: the cosine of the angle
  between this axis and the arrival direction; the Doppler shift at the speed $v$ is $v f_c / c$ times this weight,
  positive when the Rx moves toward the incoming path; `(n_out,)`

## Notes:
- **LOS path** (only with `"losfirst"`): the strongest path whose `path_length` is within 0.1 mm of the Tx-Rx
  distance; the angles are not checked
- **`"losfirst"`**: slot 0 holds the LOS path, with zero power (and `rx_Doppler` 0) if there is none; a LOS path
  among the inputs moves to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths
  keep their order; with `tx_element_gain`, the LOS slot takes the gains of the LOS path found among the inputs, an
  empty LOS slot none
- **0 paths** (all path inputs empty): outputs `(n_rx, n_tx, 0)`, or only the zero-power LOS path with
  `"losfirst"`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays; element pairs can then get
  negative delays, as in [[channel.spherical]]
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays of a port pair are means over its element pairs, weighted by the port-weight powers;
  with `tx_element_gain`, by the port-weight powers times $\lvert g \rvert^2$ of the path, where a Tx port whose
  weighted sum vanishes keeps the unweighted powers
- **Errors and threads**: as in [[channel.spherical]]

## See also:
- [[channel.spherical]] (paths given by scatterers, spherical wavefronts)
- [[channel.ieee_indoor]] (IEEE indoor channels, computed with this function)
- [[freq_response]] (frequency response of the coefficients)
- [[quantize_delays]] (delays on a tap grid)
MD!*/

py::tuple get_channels_planar(const py::dict &tx_array,
                              const py::dict &rx_array,
                              py::handle tx_pos,
                              py::handle tx_orientation,
                              py::handle rx_pos,
                              py::handle rx_orientation,
                              py::handle aod,
                              py::handle eod,
                              py::handle aoa,
                              py::handle eoa,
                              py::handle path_gain,
                              py::handle path_length,
                              py::handle polmat,
                              py::handle center_freq,
                              py::handle flags,
                              py::handle tx_element_gain,
                              const int use_kernel,
                              const arma::uword i_freq,
                              const py::handle &strict)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool losfirst_b = flags_l.has("losfirst");
    const arma::cx_mat tx_element_gain_a = tx_element_gain.is_none() ? arma::cx_mat() : qd_python_numpy2arma_Mat<std::complex<double>>(tx_element_gain, false);

    // References to every aliased Python array, held until the function returns (the GIL is released below)
    std::vector<py::object> keep_alive;
    qd_python_keep_dict_values(tx_array, keep_alive);
    qd_python_keep_dict_values(rx_array, keep_alive);

    const auto ant_tx_a = qd_python_dict2arrayant(tx_array, "tx_array", strict, true);
    const auto ant_rx_a = qd_python_dict2arrayant(rx_array, "rx_array", strict, true);
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const arma::uword n_ports_tx = ant_tx_a.n_ports(), n_ports_rx = ant_rx_a.n_ports();

    // Batch mode for lists of path arrays; a single snapshot is processed as a batch of one
    const bool batch = qd_python_is_array_list(aod);
    if (batch && (!qd_python_is_array_list(eod) || !qd_python_is_array_list(aoa) || !qd_python_is_array_list(eoa) ||
                  !qd_python_is_array_list(path_gain) || !qd_python_is_array_list(path_length) || !qd_python_is_array_list(polmat)))
        throw std::invalid_argument("Inputs 'aod', 'eod', 'aoa', 'eoa', 'path_gain', 'path_length' and 'polmat' must all be lists.");

    // Alias the path data, no data is copied
    const auto aod_a = qd_python_alias_list<arma::Col<double>>(aod, batch, keep_alive);
    const auto eod_a = qd_python_alias_list<arma::Col<double>>(eod, batch, keep_alive);
    const auto aoa_a = qd_python_alias_list<arma::Col<double>>(aoa, batch, keep_alive);
    const auto eoa_a = qd_python_alias_list<arma::Col<double>>(eoa, batch, keep_alive);
    const auto path_gain_a = qd_python_alias_list<arma::Mat<double>>(path_gain, batch, keep_alive);
    const auto path_length_a = qd_python_alias_list<arma::Col<double>>(path_length, batch, keep_alive);
    const auto polmat_a = qd_python_alias_list<arma::Cube<double>>(polmat, batch, keep_alive);
    const arma::uword n_snap = (arma::uword)aod_a.size();

    // Needed before the frequency check below, which indexes the lists
    if (eod_a.size() != n_snap || aoa_a.size() != n_snap || eoa_a.size() != n_snap ||
        path_gain_a.size() != n_snap || path_length_a.size() != n_snap || polmat_a.size() != n_snap)
        throw std::invalid_argument("Inputs 'aod', 'eod', 'aoa', 'eoa', 'path_gain', 'path_length' and 'polmat' must have the same length.");

    const arma::Mat<double> tx_pos_a = qd_python_get_xyz(tx_pos, "tx_pos", batch);
    const arma::Mat<double> tx_orientation_a = qd_python_get_xyz(tx_orientation, "tx_orientation", batch);
    const arma::Mat<double> rx_pos_a = qd_python_get_xyz(rx_pos, "rx_pos", batch);
    const arma::Mat<double> rx_orientation_a = qd_python_get_xyz(rx_orientation, "rx_orientation", batch);

    // Frequency slice of every snapshot, aliased without copying; path counts are validated by the C++ core
    std::vector<arma::vec> path_gain_f;
    std::vector<arma::mat> polmat_f;
    const double center_freq_sel = qd_python_select_freq(path_gain_a, polmat_a, center_freq_a, i_freq, path_gain_f, polmat_f);

    // Outputs: numpy memory is mapped to the Armadillo objects, which C++ writes in place
    std::vector<arma::cube> delay(n_snap);
    std::vector<arma::cx_cube> coeff(n_snap);
    std::vector<arma::vec> rx_Doppler(n_snap);
    py::list coeff_py, delay_py, rx_Doppler_py;
    for (arma::uword i = 0ULL; i < n_snap; ++i)
    {
        const arma::uword n_path = losfirst_b ? aod_a[i].n_elem + 1ULL : aod_a[i].n_elem;
        coeff_py.append(qd_python_init_output(n_ports_rx, n_ports_tx, n_path, &coeff[i]));
        delay_py.append(qd_python_init_output<double>(n_ports_rx, n_ports_tx, n_path, &delay[i]));
        rx_Doppler_py.append(qd_python_init_output<double>(n_path, &rx_Doppler[i]));
    }

    {
        py::gil_scoped_release release;
        quadriga_lib::get_channels_planar<double>(ant_tx_a, ant_rx_a, tx_pos_a, tx_orientation_a, rx_pos_a, rx_orientation_a,
                                                  aod_a, eod_a, aoa_a, eoa_a, path_gain_f, path_length_a, polmat_f,
                                                  coeff, delay,
                                                  center_freq_sel, flags_l, tx_element_gain_a,
                                                  &rx_Doppler, use_kernel);
    }

    // Lists in batch mode, the arrays of the one snapshot otherwise
    if (batch)
        return py::make_tuple(coeff_py, delay_py, rx_Doppler_py);
    return py::make_tuple(coeff_py[0], delay_py[0], rx_Doppler_py[0]);
}

/*!MD
# channel.spherical
Calculate MIMO channel coefficients and delays for spherical wave propagation

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; every element sees a path
  from its own position (spherical wavefronts), so delays and phases follow the geometry of each element pair
- A path runs from the Tx over its first-bounce scatterer (FBS) and last-bounce scatterer (LBS) to the Rx; the patterns
  of both arrays are interpolated at the departure and arrival angles of each element pair ([[interpolate_pattern]])
- Path $l$ of an element pair at the distance $d$ along the path has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \qquad \tau_l = d / c$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  of the Rx and Tx element, the center frequency $f_c$ and the speed of light $c$; the port weights then combine the
  elements into ports
- Vector form: with lists of arrays as path inputs, one per snapshot, the outputs are lists; the snapshots are computed
  in parallel
- Path data of several frequencies: `path_gain`, `polmat` and `center_freq` may hold `n_freq` frequencies, of which
  `i_freq` selects one (Python only, since the C++ function takes the data of one frequency)

## Usage:
```
coeff, delay = quadriga_lib.channel.spherical( tx_array, rx_array, tx_pos, tx_orientation, rx_pos, \
    rx_orientation, fbs_pos, lbs_pos, path_gain, path_length, polmat, center_freq, *, \
    flags, tx_element_gain, angles, use_kernel, i_freq, strict )

# Departure and arrival angles as well
coeff, delay, aod, eod, aoa, eoa = quadriga_lib.channel.spherical( ..., angles=True )
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx antenna array ([[arrayant]]) with 3D patterns and `n_tx` and `n_rx` ports;
  a 4D (multi-frequency) dict raises `ValueError` (use [[channel.multifreq]])
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `(3,)`; vector form: `(3, n_snap)`, or `(3,)` or `(3, 1)` for
  all snapshots
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation (bank, tilt, heading) in rad; shapes as `tx_pos`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`; vector form: lists with
  `n_snap` entries, as [[qrt_read]] returns them
- **`path_gain`** — Path gains, linear power, >= 0; `(n_path,)` or `(n_path, n_freq)`; vector form: list
- **`path_length`** — Path lengths in m between the Tx and Rx phase centers; a value below the Tx-FBS-LBS-Rx polyline
  (e.g. 0) gives the polyline length (Notes); `(n_path,)`; vector form: list
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section description); `(8, n_path)` or
  `(8, n_path, n_freq)`; vector form: list
- **`center_freq`** — Center frequency in Hz, >= 0, or NaN, `(n_freq,)`; 0, NaN or `None`: no delay phase
  (Notes); default: `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"absolute"`: keep the delay of the Tx-Rx distance in all delays; else delays relative to it (Notes)
  - `"losfirst"`: put the LOS path into an added slot 0, with zero power if there is none (Notes)
- **`tx_element_gain`** — Complex gain of each Tx element for each input path, a factor on the coefficients of its
  element pairs before the port weights (e.g. the visibility regions of [[gbsm.channel]]) (Notes);
  `(n_tx_elements, n_path)`; vector form: the same for all snapshots; default: `None` = 1
- **`angles`** — Also return the angles; `False` saves their memory and, with port weights, the time to compute them for
  the ports; default: `False`
- **`use_kernel`** — Kernel of the antenna interpolation and of the coefficient computation
  ([usage notes](python_api.html#sec-general-usage-notes)); 0 = auto; AVX2 computes in single precision; `int`; default:
  0
- **`i_freq`** — 0-based frequency index into `path_gain`, `polmat` and `center_freq`, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out)` with `n_out = n_path`, or `n_path + 1` with
  `"losfirst"`; vector form: lists of `n_snap` such arrays, as all outputs
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out)`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `(n_rx, n_tx, n_out)`; only with `angles=True`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS; `(n_rx, n_tx, n_out)`; only with `angles=True`

## Notes:
- **NLOS path length**: the length between the phase centers is $\max(\ell, d_\mathrm{poly})$ with `path_length`
  $\ell$ and the length $d_\mathrm{poly}$ of the Tx-FBS-LBS-Rx polyline; the excess, e.g. from more than two
  interactions as in [[qrt_read]], is added to the FBS-LBS segment
- **LOS path**: the path whose length is closest to the Tx-Rx distance, within 0.1 mm; its element pairs use the
  direct line between the elements instead of the FBS and LBS
- **Ground reflection**: a path whose FBS and LBS are one point, the specular point on the ground z = 0 between the Tx and
  Rx phase centers (neither below the ground), and whose length is that of the image path, both within the LOS
  tolerance; each element pair then uses the image of its Tx element below the ground (length, departure and arrival
  angles) instead of that point
- **`"losfirst"`**: slot 0 holds the LOS path, with zero power if there is none; a LOS path among the inputs moves
  to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths keep their order; with
  `tx_element_gain`, the LOS slot takes the gains of the LOS path found among the inputs, an empty LOS slot none
- **0 paths** (all path inputs empty): outputs `(n_rx, n_tx, 0)`, or only the zero-power LOS path with
  `"losfirst"`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays. Element pairs closer to each other
  than the phase centers then get negative delays, down to about $-(D_t + D_r) / (2c)$ with the array sizes $D$;
  [[quantize_delays]] rejects delays at or below `-tap_spacing / 2`, so large arrays need absolute delays
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays and angles of a port pair are means over its element pairs, weighted by the
  port-weight powers (the angles via the mean direction); with `tx_element_gain`, by the port-weight powers times
  $\lvert g \rvert^2$ of the path, where a Tx port whose weighted sum vanishes keeps the unweighted powers
- **Errors**: an error in the path data names its snapshot (`Snapshot <i>: `, 0-based, the lowest failing one), also
  without the vector form (`Snapshot 0: `); invalid arrays and `use_kernel` raise without this prefix
- **Threads**: the GIL is released during the computation; the function keeps references to its input arrays, but
  other threads must not write into them meanwhile. List entries that are Fortran-contiguous float64 arrays are read
  without a copy

## See also:
- [[channel.planar]] (paths given by angles, planar wavefronts)
- [[channel.multifreq]] (several frequencies)
- [[channel.irs]] (paths over an IRS)
- [[qrt_read]] (path data of many snapshots)
- [[freq_response]] (frequency response of the coefficients)
- [[quantize_delays]] (delays on a tap grid)
MD!*/

py::tuple get_channels_spherical(const py::dict &tx_array,
                                 const py::dict &rx_array,
                                 py::handle tx_pos,
                                 py::handle tx_orientation,
                                 py::handle rx_pos,
                                 py::handle rx_orientation,
                                 py::handle fbs_pos,
                                 py::handle lbs_pos,
                                 py::handle path_gain,
                                 py::handle path_length,
                                 py::handle polmat,
                                 py::handle center_freq,
                                 py::handle flags,
                                 py::handle tx_element_gain,
                                 py::handle angles,
                                 const int use_kernel,
                                 const arma::uword i_freq,
                                 const py::handle &strict)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool losfirst_b = flags_l.has("losfirst");
    const arma::cx_mat tx_element_gain_a = tx_element_gain.is_none() ? arma::cx_mat() : qd_python_numpy2arma_Mat<std::complex<double>>(tx_element_gain, false);
    const bool angles_b = qd_python_flag(angles, false, "angles");

    // References to every aliased Python array, held until the function returns (the GIL is released below)
    std::vector<py::object> keep_alive;
    qd_python_keep_dict_values(tx_array, keep_alive);
    qd_python_keep_dict_values(rx_array, keep_alive);

    const auto ant_tx_a = qd_python_dict2arrayant(tx_array, "tx_array", strict, true);
    const auto ant_rx_a = qd_python_dict2arrayant(rx_array, "rx_array", strict, true);
    const auto center_freq_a = qd_python_numpy2arma_Col<double>(center_freq, true);
    const arma::uword n_ports_tx = ant_tx_a.n_ports(), n_ports_rx = ant_rx_a.n_ports();

    // Batch mode for lists of path arrays; a single snapshot is processed as a batch of one
    const bool batch = qd_python_is_array_list(fbs_pos);
    if (batch && (!qd_python_is_array_list(lbs_pos) || !qd_python_is_array_list(path_gain) ||
                  !qd_python_is_array_list(path_length) || !qd_python_is_array_list(polmat)))
        throw std::invalid_argument("Inputs 'fbs_pos', 'lbs_pos', 'path_gain', 'path_length' and 'polmat' must all be lists.");

    // Alias the path data, no data is copied
    const auto fbs_pos_a = qd_python_alias_list<arma::Mat<double>>(fbs_pos, batch, keep_alive);
    const auto lbs_pos_a = qd_python_alias_list<arma::Mat<double>>(lbs_pos, batch, keep_alive);
    const auto path_gain_a = qd_python_alias_list<arma::Mat<double>>(path_gain, batch, keep_alive);
    const auto path_length_a = qd_python_alias_list<arma::Col<double>>(path_length, batch, keep_alive);
    const auto polmat_a = qd_python_alias_list<arma::Cube<double>>(polmat, batch, keep_alive);
    const arma::uword n_snap = (arma::uword)fbs_pos_a.size();

    // Needed before the frequency check below, which indexes all five lists
    if (lbs_pos_a.size() != n_snap || path_gain_a.size() != n_snap ||
        path_length_a.size() != n_snap || polmat_a.size() != n_snap)
        throw std::invalid_argument("Inputs 'fbs_pos', 'lbs_pos', 'path_gain', 'path_length' and 'polmat' must have the same length.");

    const arma::Mat<double> tx_pos_a = qd_python_get_xyz(tx_pos, "tx_pos", batch);
    const arma::Mat<double> tx_orientation_a = qd_python_get_xyz(tx_orientation, "tx_orientation", batch);
    const arma::Mat<double> rx_pos_a = qd_python_get_xyz(rx_pos, "rx_pos", batch);
    const arma::Mat<double> rx_orientation_a = qd_python_get_xyz(rx_orientation, "rx_orientation", batch);

    // Frequency slice of every snapshot, aliased without copying; path counts are validated by the C++ core
    std::vector<arma::vec> path_gain_f;
    std::vector<arma::mat> polmat_f;
    const double center_freq_sel = qd_python_select_freq(path_gain_a, polmat_a, center_freq_a, i_freq, path_gain_f, polmat_f);

    // Outputs: numpy memory is mapped to the Armadillo cubes, which C++ writes in place
    std::vector<arma::cube> delay(n_snap), aod(n_snap), eod(n_snap), aoa(n_snap), eoa(n_snap);
    std::vector<arma::cx_cube> coeff(n_snap);
    py::list coeff_py, delay_py, aod_py, eod_py, aoa_py, eoa_py;
    for (arma::uword i = 0ULL; i < n_snap; ++i)
    {
        const arma::uword n_path = losfirst_b ? fbs_pos_a[i].n_cols + 1ULL : fbs_pos_a[i].n_cols;
        coeff_py.append(qd_python_init_output(n_ports_rx, n_ports_tx, n_path, &coeff[i]));
        delay_py.append(qd_python_init_output<double>(n_ports_rx, n_ports_tx, n_path, &delay[i]));
        if (angles_b) // Without angles, the core skips their conversion to the ports
        {
            aod_py.append(qd_python_init_output<double>(n_ports_rx, n_ports_tx, n_path, &aod[i]));
            eod_py.append(qd_python_init_output<double>(n_ports_rx, n_ports_tx, n_path, &eod[i]));
            aoa_py.append(qd_python_init_output<double>(n_ports_rx, n_ports_tx, n_path, &aoa[i]));
            eoa_py.append(qd_python_init_output<double>(n_ports_rx, n_ports_tx, n_path, &eoa[i]));
        }
    }

    {
        py::gil_scoped_release release;
        quadriga_lib::get_channels_spherical<double>(ant_tx_a, ant_rx_a, tx_pos_a, tx_orientation_a, rx_pos_a, rx_orientation_a,
                                                     fbs_pos_a, lbs_pos_a, path_gain_f, path_length_a, polmat_f,
                                                     coeff, delay,
                                                     center_freq_sel, flags_l, tx_element_gain_a,
                                                     angles_b ? &aod : nullptr, angles_b ? &eod : nullptr,
                                                     angles_b ? &aoa : nullptr, angles_b ? &eoa : nullptr, use_kernel);
    }

    // Lists in batch mode, the arrays of the one snapshot otherwise
    py::list out;
    auto put = [&](const py::list &l)
    { out.append(batch ? py::object(l) : py::object(l[0])); };
    put(coeff_py), put(delay_py);
    if (angles_b)
        put(aod_py), put(eod_py), put(aoa_py), put(eoa_py);
    return py::tuple(out);
}

/*!MD
# channel.multifreq
Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies

- As [[channel.spherical]], at the output frequencies `freq_new`, with multi-frequency antenna arrays
  (frequency-dependent patterns and port weights), path gains and Jones matrices; for radio waves and, with
  `propagation_speed` = 343 m/s and scalar `polmat`, for sound
- The geometry (element-pair path lengths, angles, LOS path) is computed once; at each output frequency, the patterns
  and port weights of the arrays and `path_gain` and `polmat` are interpolated between their two neighboring entries
- The coefficients follow the formula of [[channel.spherical]] with $f_c$ = `freq_new[k]` and $c$ =
  `propagation_speed`; the frequency is the last axis of the outputs, a multi-frequency channel

## Usage:
```
coeff, delay = quadriga_lib.channel.multifreq( tx_array, rx_array, tx_pos, tx_orientation, rx_pos, \
    rx_orientation, fbs_pos, lbs_pos, path_gain, path_length, polmat, freq, freq_new, *, \
    flags, propagation_speed, use_kernel, strict )
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx multi-frequency antenna array ([[arrayant]]): 4D
  patterns with the frequency on the last axis and `center_freq` `(n,)`, or 3D patterns for one frequency; port
  weights 2D (all frequencies) or 3D `(n_elements, n_ports, n)`; frequencies in any order; with more than one entry,
  each `center_freq` > 0; `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `(3,)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation (bank, tilt, heading) in rad; `(3,)`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`
- **`path_gain`** — Path gains at the frequencies `freq`, linear power, >= 0; `(n_path, n_freq)`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centers, as in [[channel.spherical]]; `(n_path,)`
- **`polmat`** — Jones matrices at the frequencies `freq` (section description): `(8, n_path, n_freq)`, or
  `(2, n_path, n_freq)` for a scalar coefficient (real and imaginary part, sound)
- **`freq`** — Sample frequencies of `path_gain` and `polmat` in Hz, > 0, in any order; `(n_freq,)`, at least one
- **`freq_new`** — Output frequencies in Hz, > 0; `(n_freq_new,)`, at least one
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"absolute"`: keep the delay of the Tx-Rx distance in all delays; else delays relative to it
  - `"losfirst"`: put the LOS path into an added slot 0, with zero power if there is none
- **`propagation_speed`** — Wave speed in m/s, > 0; default: 299792458.0
- **`use_kernel`** — Kernel of the antenna interpolation ([usage notes](python_api.html#sec-general-usage-notes)); 0 =
  auto; AVX2 computes in single precision; `int`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out, n_freq_new)`, `n_out = n_path`, or `n_path + 1` with
  `"losfirst"`
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out, n_freq_new)`

## Notes:
- **Interpolation**: `path_gain` linear; patterns, port weights and `polmat` per complex value, the amplitude linear and
  the phase along the shorter arc (linear for nearly opposite phases); constant outside the range of each grid
- **Scalar `polmat`**: only the $F_\theta$ patterns are used,
  $a_l = \sqrt{g_l} \, F_{\theta,r} \, m_l \, F_{\theta,t} \, e^{-j 2\pi f d / c}$ with the complex scalar $m_l$
- **Paths**: NLOS path length, LOS path, ground reflection, `"losfirst"` and 0 paths as in [[channel.spherical]]
- **Relative delays**: negative delays as in [[channel.spherical]], with $c$ = `propagation_speed`; for sound, this
  affects nearly every array, so use absolute delays for [[quantize_delays]]
- **Delay phase**: the coefficients carry the phase of the absolute path length also with relative delays;
  [[freq_response_mf]] without the flag `"dephased"` therefore needs the flag `"absolute"`

## See also:
- [[channel.spherical]] (one frequency)
- [[freq_response_mf]] (frequency response of a multi-frequency channel)
- [[join_arrays]] (multi-frequency antenna arrays)
- [[generate_speaker]] (loudspeaker arrays)
MD!*/

py::tuple get_channels_multifreq(const py::dict &tx_array,
                                 const py::dict &rx_array,
                                 const py::array_t<double> &tx_pos,
                                 const py::array_t<double> &tx_orientation,
                                 const py::array_t<double> &rx_pos,
                                 const py::array_t<double> &rx_orientation,
                                 const py::array_t<double> &fbs_pos,
                                 const py::array_t<double> &lbs_pos,
                                 const py::array_t<double> &path_gain,
                                 const py::array_t<double> &path_length,
                                 const py::array_t<double> &polmat,
                                 const py::array_t<double> &freq,
                                 const py::array_t<double> &freq_new,
                                 py::handle flags,
                                 const double propagation_speed,
                                 const int use_kernel,
                                 const py::handle &strict)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool losfirst_b = flags_l.has("losfirst");

    auto ant_tx_vec = qd_python_dict2arrayant_multi(tx_array, "tx_array", strict, true);
    auto ant_rx_vec = qd_python_dict2arrayant_multi(rx_array, "rx_array", strict, true);

    const auto fbs_pos_a = qd_python_numpy2arma_Mat(fbs_pos, true);
    const auto lbs_pos_a = qd_python_numpy2arma_Mat(lbs_pos, true);
    const auto path_gain_a = qd_python_numpy2arma_Mat(path_gain, true);
    const auto path_length_a = qd_python_numpy2arma_Col(path_length, true);
    const auto polmat_a = qd_python_numpy2arma_Cube(polmat, true);
    const auto tx_pos_a = qd_python_numpy2arma_Col(tx_pos, true, false, "tx_pos", 3);
    const auto tx_orientation_a = qd_python_numpy2arma_Col(tx_orientation, true, false, "tx_orientation", 3);
    const auto rx_pos_a = qd_python_numpy2arma_Col(rx_pos, true, false, "rx_pos", 3);
    const auto rx_orientation_a = qd_python_numpy2arma_Col(rx_orientation, true, false, "rx_orientation", 3);
    const auto freq_a = qd_python_numpy2arma_Col(freq, true);
    const auto freq_new_a = qd_python_numpy2arma_Col(freq_new, true);

    arma::uword n_ports_tx = ant_tx_vec[0].n_ports();
    arma::uword n_ports_rx = ant_rx_vec[0].n_ports();
    arma::uword n_path = losfirst_b ? fbs_pos_a.n_cols + 1 : fbs_pos_a.n_cols;
    arma::uword n_freq_new = freq_new_a.n_elem;

    // Complex output written in place by C++ (0 paths: the zero-power LOS path with losfirst, else empty
    // outputs)
    std::vector<arma::cube> delay;
    std::vector<arma::cx_cube> coeff;
    auto coeff_py = qd_python_init_output(n_ports_rx, n_ports_tx, n_path, n_freq_new, &coeff);
    auto delay_py = qd_python_init_output(n_ports_rx, n_ports_tx, n_path, n_freq_new, &delay);
    quadriga_lib::get_channels_multifreq<double>(ant_tx_vec, ant_rx_vec,
                                                 tx_pos_a, tx_orientation_a, rx_pos_a, rx_orientation_a,
                                                 fbs_pos_a, lbs_pos_a, path_gain_a, path_length_a, polmat_a,
                                                 freq_a, freq_new_a,
                                                 coeff, delay,
                                                 flags_l, propagation_speed, use_kernel);
    return py::make_tuple(coeff_py, delay_py);
}

/*!MD
# channel.irs
Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface

- Paths of one link over an intelligent reflecting surface (IRS) with `n_irs` elements: segment 1 from the Tx to the
  IRS and segment 2 from the IRS to the Rx, each computed by [[channel.spherical]] with the IRS elements as Rx and Tx
  elements; each output path combines one path of each segment
- Each IRS element $k$ reflects once with its weight $w_k$, column `i_irs` of the IRS port weights (a codebook entry):
  per path pair, $\mathbf{H} = \mathbf{B} \, \mathrm{diag}(\mathbf{w}) \, \mathbf{A}$ with the element channels
  $\mathbf{A}$ of segment 1 `(n_irs, n_tx)` and $\mathbf{B}$ of segment 2 `(n_rx, n_irs)`
- The delay of a pair is the sum of its segment delays, each the $\lvert w_k \rvert^2$-weighted mean over the IRS
  elements; the departure angles come from segment 1, the arrival angles from segment 2, as
  $\lvert w_k \rvert^2$-weighted mean directions
- Kept are the path pairs whose strongest coefficient has a power above `threshold_dB`, or those set in `active_path`;
  the pair of segment-1 path $i_1$ and segment-2 path $i_2$ has the index $i_1 n_{\mathrm{path},2} + i_2$ in
  `active_path` and `active_path_out`, and the output keeps this order
- The outputs come in another order than in C++: `active_path_out` comes before the angles, which only `angles=True`
  returns

## Usage:
```
coeff, delay, active_path_out = quadriga_lib.channel.irs( tx_array, rx_array, irs_array, \
    tx_pos, tx_orientation, rx_pos, rx_orientation, irs_pos, irs_orientation, \
    fbs_pos_1, lbs_pos_1, path_gain_1, path_length_1, polmat_1, \
    fbs_pos_2, lbs_pos_2, path_gain_2, path_length_2, polmat_2, center_freq, \
    *, i_irs, threshold_dB, flags, angles, irs_array_2, active_path, use_kernel, strict )

# Departure and arrival angles as well
coeff, delay, active_path_out, aod, eod, aoa, eoa = quadriga_lib.channel.irs( ..., angles=True )
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx antenna array ([[arrayant]]) with `n_tx` and `n_rx` ports
- **`irs_array`** — IRS array with `n_irs` elements, arrayant dict, valid, with port weights `(n_irs, n_codebook)` that
  hold the reflection weights; its patterns serve both segments unless `irs_array_2` is given
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `(3,)`
- **`irs_pos`** — IRS position in m; `(3,)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation (bank, tilt, heading) in rad; `(3,)`
- **`irs_orientation`** — IRS orientation (bank, tilt, heading) in rad; `(3,)`
- **`fbs_pos_1`**, **`lbs_pos_1`** — First- and last-bounce scatterer positions of the segment-1 paths in m;
  `(3, n_path_1)`
- **`path_gain_1`** — Path gains of segment 1, linear power, >= 0; `(n_path_1,)`
- **`path_length_1`** — Path lengths of segment 1 in m between the Tx and IRS phase centers, as in
  [[channel.spherical]]; `(n_path_1,)`
- **`polmat_1`** — Jones matrices of segment 1, the IRS receiving (section description); `(8, n_path_1)`
- **`fbs_pos_2`**, **`lbs_pos_2`** — First- and last-bounce scatterer positions of the segment-2 paths in m, from the
  IRS to the Rx; `(3, n_path_2)`
- **`path_gain_2`** — Path gains of segment 2, linear power, >= 0; `(n_path_2,)`
- **`path_length_2`** — Path lengths of segment 2 in m between the IRS and Rx phase centers, as in
  [[channel.spherical]]; `(n_path_2,)`
- **`polmat_2`** — Jones matrices of segment 2, the IRS transmitting (section overview, "Terms"); `(8, n_path_2)`
- **`center_freq`** — Center frequency in Hz, >= 0, or NaN; 0 or NaN: no delay phase, as in
  [[channel.spherical]]; default: 0.0
- **`i_irs`** — Codebook entry, 0-based column of the IRS port weights, below `n_codebook`; default: 0
- **`threshold_dB`** — Minimum power in dB of the strongest coefficient of a kept path pair; not used with
  `active_path`; default: -140.0
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"absolute"`: keep the delay of the direct Tx-Rx distance in all delays; else delays relative to it (Notes)
- **`angles`** — Also return the angles; default: `False`
- **`irs_array_2`** — Patterns of the IRS for segment 2 (asymmetric IRS), arrayant dict, valid, `n_irs` elements; its
  port weights and element positions are not used; default: `None` (`irs_array`)
- **`active_path`** — Path pairs to keep, replacing `threshold_dB`; bool or numeric (nonzero = keep);
  `(n_path_1 * n_path_2,)`; default: `None` (`threshold_dB`)
- **`use_kernel`** — Kernel of both segments, as in [[channel.spherical]]; `int`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_path_irs)` with the number of kept path pairs `n_path_irs`
- **`delay`** — Delays in s; `(n_rx, n_tx, n_path_irs)`
- **`active_path_out`** — Kept path pairs, for `active_path` of a later call; bool; `(n_path_1 * n_path_2,)`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `(n_rx, n_tx, n_path_irs)`; only with
  `angles=True`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS; `(n_rx, n_tx, n_path_irs)`; only with
  `angles=True`

## Notes:
- **IRS port weights**: an `irs_array` without `port_weights` raises here, unlike in the other
  functions, where they mean identity; the IRS elements are not combined into ports
- **Segments**: path lengths, LOS paths and the per-element geometry as in [[channel.spherical]]; a segment without
  paths (all its path inputs empty) gives the outputs `(n_rx, n_tx, 0)`
- **Relative delays**: the delay of the direct Tx-Rx distance (not via the IRS) is subtracted; delays can be slightly
  negative when the IRS is close to the Tx-Rx line

## See also:
- [[generate_irs]] (IRS array with a codebook)
- [[channel.spherical]] (the channel of each segment)
MD!*/

py::tuple get_channels_irs(const py::dict &tx_array,
                           const py::dict &rx_array,
                           const py::dict &irs_array,
                           const py::array_t<double> &tx_pos,
                           const py::array_t<double> &tx_orientation,
                           const py::array_t<double> &rx_pos,
                           const py::array_t<double> &rx_orientation,
                           const py::array_t<double> &irs_pos,
                           const py::array_t<double> &irs_orientation,
                           const py::array_t<double> &fbs_pos_1,
                           const py::array_t<double> &lbs_pos_1,
                           const py::array_t<double> &path_gain_1,
                           const py::array_t<double> &path_length_1,
                           const py::array_t<double> &polmat_1,
                           const py::array_t<double> &fbs_pos_2,
                           const py::array_t<double> &lbs_pos_2,
                           const py::array_t<double> &path_gain_2,
                           const py::array_t<double> &path_length_2,
                           const py::array_t<double> &polmat_2,
                           const double center_freq,
                           const arma::uword i_irs,
                           const double threshold_dB,
                           py::handle flags,
                           py::handle angles,
                           py::handle irs_array_2,
                           py::handle active_path,
                           const int use_kernel,
                           const py::handle &strict)
{
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const bool want_angles = qd_python_flag(angles, false, "angles");

    const auto tx_array_a = qd_python_dict2arrayant(tx_array, "tx_array", strict, true);
    const auto rx_array_a = qd_python_dict2arrayant(rx_array, "rx_array", strict, true);
    const auto irs_array_a = qd_irs_dict2arrayant(irs_array, "irs_array", strict);

    quadriga_lib::arrayant<double> irs_array_2_a;
    if (!irs_array_2.is_none())
    {
        if (!py::isinstance<py::dict>(irs_array_2))
            throw py::type_error("Input 'irs_array_2' must be a dict or None.");
        irs_array_2_a = qd_irs_dict2arrayant(py::reinterpret_borrow<py::dict>(irs_array_2), "irs_array_2", strict);
    }

    const auto tx_pos_a = qd_python_numpy2arma_Col(tx_pos, true, false, "tx_pos", 3);
    const auto tx_orientation_a = qd_python_numpy2arma_Col(tx_orientation, true, false, "tx_orientation", 3);
    const auto rx_pos_a = qd_python_numpy2arma_Col(rx_pos, true, false, "rx_pos", 3);
    const auto rx_orientation_a = qd_python_numpy2arma_Col(rx_orientation, true, false, "rx_orientation", 3);
    const auto irs_pos_a = qd_python_numpy2arma_Col(irs_pos, true, false, "irs_pos", 3);
    const auto irs_orientation_a = qd_python_numpy2arma_Col(irs_orientation, true, false, "irs_orientation", 3);

    // Path data of both segments, sizes are validated by the C++ core
    const auto fbs_pos_1_a = qd_python_numpy2arma_Mat(fbs_pos_1, true);
    const auto lbs_pos_1_a = qd_python_numpy2arma_Mat(lbs_pos_1, true);
    const auto path_gain_1_a = qd_python_numpy2arma_Col(path_gain_1, true);
    const auto path_length_1_a = qd_python_numpy2arma_Col(path_length_1, true);
    const auto polmat_1_a = qd_python_numpy2arma_Mat(polmat_1, true);
    const auto fbs_pos_2_a = qd_python_numpy2arma_Mat(fbs_pos_2, true);
    const auto lbs_pos_2_a = qd_python_numpy2arma_Mat(lbs_pos_2, true);
    const auto path_gain_2_a = qd_python_numpy2arma_Col(path_gain_2, true);
    const auto path_length_2_a = qd_python_numpy2arma_Col(path_length_2, true);
    const auto polmat_2_a = qd_python_numpy2arma_Mat(polmat_2, true);

    // Active path mask: nonzero = active
    const auto active_path_in = qd_python_numpy2arma_Col<double>(active_path, true);
    std::vector<bool> active_path_a(active_path_in.n_elem);
    for (arma::uword i = 0; i < active_path_in.n_elem; ++i)
        active_path_a[i] = active_path_in[i] != 0.0;

    // Output sizes depend on the path selection: copied after the call
    arma::cx_cube coeff;
    arma::cube delay, aod, eod, aoa, eoa;
    std::vector<bool> active_path_out;

    quadriga_lib::get_channels_irs<double>(tx_array_a, rx_array_a, irs_array_a,
                                           tx_pos_a, tx_orientation_a, rx_pos_a, rx_orientation_a,
                                           irs_pos_a, irs_orientation_a,
                                           fbs_pos_1_a, lbs_pos_1_a, path_gain_1_a, path_length_1_a, polmat_1_a,
                                           fbs_pos_2_a, lbs_pos_2_a, path_gain_2_a, path_length_2_a, polmat_2_a,
                                           coeff, delay,
                                           i_irs, threshold_dB, center_freq, flags_l,
                                           want_angles ? &aod : nullptr, want_angles ? &eod : nullptr,
                                           want_angles ? &aoa : nullptr, want_angles ? &eoa : nullptr,
                                           irs_array_2_a, active_path_a, &active_path_out, use_kernel);

    py::array_t<bool> active_path_out_py((py::ssize_t)active_path_out.size());
    bool *p_out = active_path_out_py.mutable_data();
    for (size_t i = 0; i < active_path_out.size(); ++i)
        p_out[i] = active_path_out[i];

    py::list out;
    out.append(qd_python_copy2numpy(&coeff));
    out.append(qd_python_copy2numpy(&delay));
    out.append(active_path_out_py);
    if (want_angles)
        for (const auto *c : {&aod, &eod, &aoa, &eoa})
            out.append(qd_python_copy2numpy(c));

    return py::tuple(out);
}

/*!MD
# channel.ieee_indoor
Generate the channels of the IEEE 802.11 indoor models in one call

- Returns the channels of the IEEE 802.11 indoor models A to F between stations and access points with given
  antenna arrays, by default one per station to its serving access point.
- Access points (AP) and stations (STA) are the BS and UT of the 3GPP functions.
- The model is two-dimensional: all paths and the motion lie in the horizontal plane and the arrays are evaluated at
  zero elevation; the path loss uses the 3D distance.
- TGn defines the models; TGac adds several users and shorter tap spacings, TGah the floor loss below 1 GHz and TGax
  the floor loss above 1 GHz and the wall loss.
- The outputs are like those of [[channel.tr38901]], so the same code processes both models.

## Usage:
```
chan, gain_dB, chan_ind = quadriga_lib.channel.ieee_indoor( ap_array, sta_array, channel_type, \
    center_freq, *, n_sta, seed, flags, tap_spacing, n_subpath, n_floors, n_walls, time_grid, doppler, \
    sta_pos, ap_pos, sta_angles_deg, modelpar, stack, strict )
```

## Inputs:
- **`ap_array`** — AP antenna array ([[arrayant]]); all APs use it
- **`sta_array`** — STA antenna array ([[arrayant]])
- **`channel_type`** — TGn model and its environment: `"A"` flat fading, one tap, for stress tests only;
  `"B"` residential, 15 ns rms delay spread; `"C"` residential or small office, 30 ns; `"D"` typical
  office, 50 ns; `"E"` large office, 100 ns; `"F"` large space, indoors and outdoors, 150 ns
- **`center_freq`** — Center frequency in Hz, above 100 MHz; below 1 GHz the TGah values apply; default: 5.25e9
- **`n_sta`** — STAs placed at each AP (Notes), after those of `sta_pos`; 0 = only those of `sta_pos`; default: 1
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device; the same seed gives the same
  channels on all platforms; default: -1
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  none
  - `"all"`: the channels to all APs, not only to the serving AP
  - `"uplink"`: the uplink, with the STA as Tx (Notes)
  - `"los"`, `"nlos"`: all links LOS (also beyond the breakpoint and on other floors) or NLOS; not both
  - `"nolinkgain"`: the channels without path loss, floor and wall loss and shadow fading; `gain_dB` keeps them
- **`tap_spacing`** — Tap spacing in s, 10 ns divided by a power of 2; below 10 ns, the taps are
  interpolated (TGac); default: 10e-9
- **`n_subpath`** — Sub-paths per tap, >= 1; default: 20

Per STA or link; one value for all, `(n_sta_total,)` or `(n_sta_total, n_ap)`:

- **`n_floors`** — Floors between AP and STA, whole numbers 0 to 4; default: None (0)
- **`n_walls`** — Walls between AP and STA (TGax), whole numbers >= 0; default: None (0)

Simulation settings:

- **`time_grid`** — Time steps; `None` = one snapshot; `[observation_time, update_interval]`; default: None:
  - `observation_time`: duration in s, >= 0; snapshots every `update_interval` from 0 to at most this time
  - `update_interval`: time between snapshots in s, > 0; default: 1 ms
- **`doppler`** — Motion and modulation; omitted or NaN values keep the TGn value;
  `[speed_sta, speed_env, speed_vehicle, mains_freq]`; default: None:
  - `speed_sta`: STA speed in m/s, along its heading; default: 0
  - `speed_env`: speed of the environment in m/s; TGn: 0.333 m/s (1.2 km/h); TGac: 0.0247 m/s (0.089 km/h)
  - `speed_vehicle`: speed of the vehicle in model F in m/s; default: 11.1 m/s (40 km/h); 0 = off
  - `mains_freq`: mains frequency of the fluorescent light in models D and E in Hz; default: 50 Hz; 0 = off

Placement; columns of `sta_pos` and `sta_angles_deg` belong together:

- **`sta_pos`** — STAs at given positions in m, e.g. the `ut_pos` of [[channel.tr38901]];
  they come first (`STA1`, `STA2`, … in column order; with `n_sta` = 0 only these);
  a missing or NaN z = 3 m per floor above the first AP;
  `(2 or 3, n_pos)`, one position also `(3,)` or `(1, 3)`; default: None
- **`ap_pos`** — AP positions in m; a missing or NaN z = 0; `None` = one AP at the origin;
  `(2 or 3, n_ap)`, `(3,)` or `(1, 3)`; default: None
- **`sta_angles_deg`** — Angles of the STAs of `sta_pos` in degrees; omitted rows or NaN keep the
  default (Notes); `[heading, aod_nlos_offset, aoa_nlos_offset]`, `(1 to 3, n_pos)`; default: None:
  - `heading`: where the STA faces; default: it sees its nearest AP at the cluster-1 AoA plus the TGac offset
  - `aod_nlos_offset`: added to the AoDs of the NLOS clusters; default: TGac
  - `aoa_nlos_offset`: added to the AoAs of the NLOS clusters; default: TGac

Model overrides; omitted values or NaN keep the model default (Notes):

- **`modelpar`** — `[kf_dB, xpr_nlos_dB, xpr_los_dB, sf_los_dB, sf_nlos_dB, d_bp, wall_loss_dB]`; default: None:
  - `kf_dB`: Ricean K-factor of the first tap of LOS links in dB; -inf or inf leaves the LOS path or the first
    NLOS tap without power, and a path without power is not returned
  - `xpr_nlos_dB`: cross-polarization ratio of the NLOS paths in dB; inf: no cross-polar power
  - `xpr_los_dB`: cross-polarization ratio of the LOS path in dB; inf: no cross-polar power
  - `sf_los_dB`, `sf_nlos_dB`: standard deviation of the shadow fading of LOS and NLOS links in dB, >= 0
  - `d_bp`: breakpoint distance in m, > 0
  - `wall_loss_dB`: loss of one wall in dB; TGax: 5 (residential, default) or 7 (enterprise)
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`chan`** — Channels, a list, see [[channel]]:
  - by default: one per STA, to its serving AP, `chan[i_sta]`
  - with `"all"`: one per AP and STA; all APs of the first STA, then those of the next STA
  - STAs in order: those of `sta_pos`, then the `n_sta` of AP 1, those of AP 2, …; names `"AP<j>_STA<i>"`
    (from 1; uplink `"STA<i>_AP<j>"`)
  - per snapshot `coeff` and `delay` `(n_sta_port, n_ap_port, n_path)` (downlink; `"uplink"` swaps the first two)
    and `path_gain` `(n_path,)`: the expected path power (path loss, shadow fading, tap power) without
    antennas; co-polarized links receive it on average
- **`gain_dB`** — Coupling gain of each STA from each AP in dB: path loss, floor and wall loss, shadow
  fading and the gains of a LOS path through both arrays (first AP port with non-zero weights, averaged over the STA
  ports), without small-scale fading; the serving AP of a STA is the column with the highest value;
  `(n_sta_total, n_ap)`
- **`chan_ind`** — Indices of each channel, 0-based, as [[channel.tr38901]]; int64; `(5, n_channel)`:
  - row 0: AP, the column of `gain_dB`
  - row 1: STA, the row of `gain_dB`
  - row 2: frequency, always 0
  - row 3: link, `i_sta * n_ap + i_ap`
  - row 4: serving AP of the STA

## Example:
```
import numpy as np
import quadriga_lib as qd
ap = qd.arrayant.generate_antenna( "xpol" )
sta = qd.arrayant.generate_antenna( "xpol" )

# TGn model D, one STA
chan, gain_dB, chan_ind = qd.channel.ieee_indoor( ap, sta, "D" )

# TGac: 4 STAs with the TGac offsets, 100 ms, TGac environment speed
chan, gain_dB, chan_ind = qd.channel.ieee_indoor( ap, sta, "D", n_sta=4, seed=1, time_grid=[0.1],
                                                  doppler=[0.0, 0.089 / 3.6] )

# Two APs and three STAs at given positions, channels to both APs, for calc_capacity
AP = np.array([[-5.0, 5.0], [0.0, 0.0], [3.0, 3.0]])
STA = np.array([[-8.0, 0.0, 8.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]])
chan, gain_dB, chan_ind = qd.channel.ieee_indoor( ap, sta, "D", n_sta=0, seed=1, flags="all",
                                                  sta_pos=STA, ap_pos=AP )

# TGax residential scenario: model D fading with the path loss of model B, all links NLOS, 5 dB walls
chan, gain_dB, chan_ind = qd.channel.ieee_indoor( ap, sta, "D", 5.0e9, n_sta=0, seed=1, flags="nlos",
                                                  n_walls=2, sta_pos=STA, ap_pos=AP,
                                                  modelpar=[np.nan] * 4 + [4.0, 5.0] )
```

## Notes:
- **Model defaults** (TGn Tables I and II; below 1 GHz both shadow fading values are 1 dB lower, TGah); XPR NLOS
  3 dB, XPR LOS 10 dB, LOS shadow fading 3 dB for all models:

  | Model | A | B | C | D | E | F |
  | --- | --- | --- | --- | --- | --- | --- |
  | KF in dB | 0 | 0 | 0 | 3 | 6 | 6 |
  | Breakpoint distance in m | 5 | 5 | 5 | 10 | 20 | 30 |
  | NLOS shadow fading in dB | 4 | 4 | 5 | 5 | 6 | 6 |

- **Placed STAs** (`n_sta`) stand 4.99 m horizontally from their AP, 3 m higher per floor:
  - in the direction of the cluster-1 AoD plus the TGac LOS AoD offset
  - facing so that they see the AP at the cluster-1 AoA plus the TGac LOS AoA offset
  - one STA in total gets no offsets (TGn); several get the TGac offsets in STA order, also for their NLOS clusters
- **LOS** per link: below the breakpoint distance (3D distance) on the same floor, or by flag:
  - the shadow-fading STD follows the LOS state of the link (TGah and TGax tie it to the distance before or after the
    breakpoint)
  - the K-factor splits the power of the first tap between the LOS path and the first NLOS cluster (TGn eq. (3));
    TGn clause 4.1 would add the LOS power on top
- **Path loss** in dB at the 3D distance $d$, below and beyond the breakpoint distance $d_\mathrm{BP}$:

  $$PL = 20 \log_{10}(4\pi f_c / c) + 20 \log_{10} d$$

  $$PL = 20 \log_{10}(4\pi f_c / c) + 20 \log_{10} d_\mathrm{BP} + 35 \log_{10}(d / d_\mathrm{BP})$$

  - plus the floor loss: TGah (IEEE 802.11-11/0968r4) Table 3 below 1 GHz, at all distances and for all models; TGax
    (IEEE 802.11-14/0882r4) clause 3.1.1 above
  - plus `n_walls` times `wall_loss_dB` at all frequencies (TGax)
  - below 1 GHz on another floor, the TGah floor values replace the shadow fading, also the overrides `sf_los_dB` and
    `sf_nlos_dB`
- **Fading and polarization** (TGn eq. (3) and (31), TGac clause 6):
  - each tap fades around its table power, also in a single snapshot
  - co-polarized links receive the path power on average, cross-polarized ones the power over the XPR; the four
    entries of each sub-path have independent phases
- **Time evolution**:
  - each NLOS sub-path turns with the Doppler shift of the STA motion plus a random environment Doppler
    (bell-shaped spectrum, TGn); the LOS path only with that of the STA motion (TGn clause 4.7.1)
  - the STA moves along its heading; moving toward the AP or a scatterer gives a positive Doppler shift, as
    [[channel.spherical]]
  - models D and E modulate three taps with the fluorescent light, also in a single snapshot (at a random phase);
    model F adds a vehicle reflection to one tap: 14 % of its power at 40 km/h (TGn eq. (24) at 1.2 km/h
    environment speed; with 2 or more sub-paths per tap)
- **Several APs**: each link has its own random draws, so it gets the same channel with or without `"all"`; the NLOS
  offsets of a STA apply to all its links
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift):
  - the two ends are swapped in all members and the name
  - `chan_ind` and `gain_dB` keep the downlink meaning

## See also:
- [[channel.tr38901]] (the 3GPP scenarios, same outputs)
- [[calc_capacity]] (uses `chan_ind`)
- [[channel.planar]] (computes the coefficients)
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/03/11-03-0940-04-000n-tgn-channel-models.doc">IEEE 802.11-03/940r4 - TGn Channel Models</a>
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/09/11-09-0308-12-00ac-tgac-channel-model-addendum-document.doc">IEEE 802.11-09/0308r12 - TGac Channel Model Addendum</a>
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/11/11-11-0968-04-00ah-channel-model-text.docx">IEEE 802.11-11/0968r4 - TGah Channel Model</a>
- <a target="_blank" rel="noopener noreferrer" href="https://mentor.ieee.org/802.11/dcn/14/11-14-0882-04-00ax-tgax-channel-model-document.docx">IEEE 802.11-14/0882r4 - IEEE 802.11ax Channel Model</a>
- <a target="_blank" rel="noopener noreferrer" href="publications/11-25-2318-00-0ucm-a-modern-cpp-framework-for-the-ieee-indoor-channel-models.pdf">S. Jaeckel; "A modern C++ framework for the IEEE indoor channel models"; IEEE 802.11-25/2318r0; Tech. Rep., 2025</a>
MD!*/

py::tuple get_channels_ieee_indoor(const py::dict &ap_array,
                                   const py::dict &sta_array,
                                   const std::string &channel_type,
                                   const double center_freq,
                                   const arma::uword n_sta,
                                   const arma::sword seed,
                                   const py::handle &flags,
                                   const double tap_spacing,
                                   const arma::uword n_subpath,
                                   const py::handle &n_floors,
                                   const py::handle &n_walls,
                                   const py::handle &time_grid,
                                   const py::handle &doppler,
                                   const py::handle &sta_pos,
                                   const py::handle &ap_pos,
                                   const py::handle &sta_angles_deg,
                                   const py::handle &modelpar,
                                   const py::handle &stack,
                                   const py::handle &strict)
{
    // None gives an empty container, which selects the C++ default
    const auto ap_a = qd_python_dict2arrayant(ap_array, "ap_array", strict, true);
    const auto sta_a = qd_python_dict2arrayant(sta_array, "sta_array", strict, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const auto vec = [](const py::handle &h) { return qd_python_numpy2arma_Col<double>(h, true); };
    const auto mat = [](const py::handle &h) { return qd_python_numpy2arma_Mat<double>(h, true); };
    const auto count = [](const py::handle &h, const char *name) // Whole numbers; bools raise ValueError
    { return arma::conv_to<arma::mat>::from(qd_python_numpy2arma_Mat<arma::uword>(h, false, false, name)); };
    const bool stack_b = qd_python_flag(stack, false, "stack");

    arma::mat gain_dB;
    arma::umat chan_ind;
    const auto chan = quadriga_lib::get_channels_ieee_indoor(ap_a, sta_a, channel_type, center_freq, n_sta, seed, flags_l, tap_spacing,
                                                             n_subpath, count(n_floors, "n_floors"), count(n_walls, "n_walls"), vec(time_grid), vec(doppler),
                                                             mat(sta_pos), mat(ap_pos), mat(sta_angles_deg), vec(modelpar),
                                                             &gain_dB, &chan_ind);
    return py::make_tuple(qd_python_channel2list(chan, false, stack_b), qd_python_copy2numpy(&gain_dB),
                          qd_python_copy2numpy<arma::uword, py::ssize_t>(&chan_ind));
}

/*!MD
# channel.tr38901
Generate the channels of a TR 38.901 scenario in one call

- Channels between the UTs of a drop and the BSs of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF), with the
  given BS and UT antenna arrays; by default one channel per UT and frequency, to its serving BS sector
- The scenario sets the BS layout and the drop of the UTs as in TR 38.901 (table in Notes); optional inputs change
  single values, the time evolution and which links are returned
- Built on the layout functions ([[generate_layout]], [[init_link_states]], [[attach_terminals]], [[generate_rays]],
  [[get_channels_from_rays]]); `layout` returns the simulated layout, to continue there

## Usage:
```
chan, gain_dB, layout, chan_ind = quadriga_lib.channel.tr38901( bs_array, ut_array, scenario, \
    center_freq, *, n_ut, seed, flags, spacing, grid, area, bs, ut, indoor, time_grid, anchor, \
    method, o2i_low, ut_pos, bs_pos, scenpar, config_dirs, stack, strict )
```

## Inputs:
- **`bs_array`** — BS antenna array ([[arrayant]]), or a list of them with one per frequency;
  every sector uses it, turned to the sector heading
- **`ut_array`** — UT antenna array ([[arrayant]]), or a list of them with one per frequency
- **`scenario`** — `"UMa"`, `"UMi"`, `"RMa"`, `"SMa"`, `"InH_Open"`, `"InH_Mixed"`, `"InF_SL"`, `"InF_DL"`,
  `"InF_SH"`, `"InF_DH"` or `"InF_HH"`
- **`center_freq`** — Center frequencies in Hz, strictly ascending; one set of channels per frequency; default: 3.5e9;
  `(n_freq,)`
- **`n_ut`** — UTs per cell (per BS sector), or in total with the flag `"global"`; 0 = only the UTs of `ut_pos`, which
  are then required; default: 1
- **`seed`** — Seed of the random numbers, >= 0; -1: drawn from the system random device, returned in `layout["seed"]`;
  the same seed gives the same drop and channels; default: -1
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)), see
  **Flags** under Notes; default: none

Changes to the scenario layout. Each input is a list of values in the order below; give only the values to change: an
omitted value or NaN keeps the value of the scenario, which follows each value below. A value the scenario does not use
raises an error. [[generate_layout]] takes the same inputs.

- **`spacing`** — Distances between the BSs in m; `[d_x, d_y]`; default: None:
  - `d_x`: inter-site distance (ISD) of the hexagonal scenarios, BS spacing along x indoors; UMa: 500 m; UMi: 200 m;
    RMa: 1732 m; SMa: 1299 m; [InH, InF_SL, InF_DH]: 20 m; [InF_DL, InF_SH, InF_HH]: 50 m
  - `d_y`: BS spacing along y, indoor scenarios only; [InH, InF_SL, InF_DH]: 20 m; [InF_DL, InF_SH, InF_HH]: 50 m
- **`grid`** — Size of the BS layout, whole numbers; `[n_x, n_y, n_sector]`; default: None:
  - `n_x`: hexagonal scenarios: rings of sites around the center site, 0 to 50 (0: 1 site, 1: 7 sites, 2: 19 sites);
    indoor: BSs along x, 1 to 100; [UMa, UMi, RMa, SMa]: 2; [InH, InF]: 6
  - `n_y`: BSs along y, indoor scenarios only, 1 to 100; InH: 2; InF: 3
  - `n_sector`: sectors per site, 1 to 12, boresights at 30° + k · 360° / `n_sector` (indoor: 0° + …);
    [UMa, UMi, RMa, SMa]: 3; [InH, InF]: 1
- **`area`** — Size of the hall in m, centered at the origin, indoor scenarios only; with `bs_pos` also outdoors, as
  the drop area of the random UTs (`length`, `width`); `[length, width, height]`; default: None:
  - `length`: along x; [InH, InF_SL, InF_DH]: 120 m; [InF_DL, InF_SH, InF_HH]: 300 m
  - `width`: along y; InH: 50 m; [InF_SL, InF_DH]: 60 m; [InF_DL, InF_SH, InF_HH]: 150 m
  - `height`: InF only; InF: 10 m
- **`bs`** — The BSs; `[height, tilt, azimuth_offset]`; default: None:
  - `height`: UMa: 25 m; UMi: 10 m; [RMa, SMa]: 35 m; InH: 3 m; [InF_SL, InF_DL]: 1.5 m; [InF_DH, InF_SH, InF_HH]: 8 m
  - `tilt`: mechanical downtilt in degrees, positive down; SMa: 5° at ISD 1299 m, 2° at ISD 1732 m; others: 0°
  - `azimuth_offset`: in degrees, added to all sector headings; default: 0°
- **`ut`** — The UTs, the same values for all, also for those of `ut_pos`;
  `[height, min_distance, speed, bank, tilt, heading, direction]`; default: None:
  - `height`: in m; outdoors: 1.5 m; InH: 1 m; InF_HH: 3 m. In buildings (UMa, UMi, SMa), each UT is on a random
    floor n_fl at 3 m · (n_fl − 1) + 1.5 m; a given height puts all UTs in buildings on the floor at that height
  - `min_distance`: smallest 2D distance of the random UTs to the BS in m; UMi: 10 m; [UMa, RMa, SMa]: 35 m; InH: 0 m;
    InF: 1 m. In UMa and UMi buildings, only the part outside the building counts
  - `speed`: in m/s; walking: 3 km/h (0.83 m/s); in cars (RMa, SMa): 40 km/h (11.1 m/s)
  - `bank`: in degrees; default: 0°
  - `tilt`: in degrees; default: 0°; e.g. 90° for the calibration of TR 38.901 Table 7.8-2
  - `heading`: in degrees, where the UT faces; default: random, uniform over 0° to 360°
  - `direction`: in degrees, the azimuth of the movement; default: random, uniform, independent of the heading
- **`indoor`** — The UTs in buildings, hexagonal scenarios only (indoors, all UTs are inside);
  `[indoor_ratio, min_floors, max_floors, floor_height]`; default: None:
  - `indoor_ratio`: share of the UTs in buildings, 0 to 1; [UMa, UMi, SMa]: 0.8; RMa: 0.5; the rest are outdoors
    (UMa, UMi) or in cars (RMa, SMa)
  - `min_floors`, `max_floors`: range of the number of floors N_fl of a building, whole numbers from 1 to 1000, UMa and
    UMi only; [UMa, UMi]: 4, 8
  - `floor_height`: in m, UMa, UMi and SMa only; [UMa, UMi, SMa]: 3 m

Simulation settings:

- **`time_grid`** — Time steps of moving UTs; `None` = one static snapshot;
  `[observation_time, update_interval]`; default: None:
  - `observation_time`: duration in s, >= 0; snapshots every `update_interval` from 0 to at most this time
  - `update_interval`: time between snapshots in s, > 0; omitted: 1 ms
- **`anchor`** — Ray models of the `_MF` and `_LB` methods, as in [[init_link_states]];
  `[anchor_freq, bandwidth, n_ray_max]`; default: None:
  - `anchor_freq`: anchor frequency of `"38.901_MF"` and `"38.901_MF_LB"` in Hz; default: 2 GHz
  - `bandwidth`: in Hz, for the number of rays per cluster of the `_LB` methods; default: 0, only the array size counts.
    Wide bands need the flag `"rays"`: a tap sums rays of different delays
  - `n_ray_max`: upper limit of the rays per cluster of the `_LB` methods (M_max of TR 38.901 eq. (7.6-8)), 1 to
    1000; default: 100, the only value of the other methods
- **`method`** — Channel model method, see [[ssf_rays]]: `"38.901"`, `"38.901_MF"`, `"38.901_LB"`,
  `"38.901_MF_LB"` (large bandwidths and arrays, TR 38.901 clause 7.6.2.2) or `"quadriga"`; `""` = `"38.901"` for one
  frequency, `"38.901_MF"` for several; default: `""`
- **`o2i_low`** — Share of the buildings with the low-loss model of the building penetration loss, 0 to 1;
  nan = the TR 38.901 value (50 % in UMa and UMi); no effect in RMa and SMa (one building model); not for InH, InF;
  default: nan
- **`ut_pos`** — UTs at given positions in m, in the layout coordinates (BS1 or the hall center at the origin, or
  those of `bs_pos`), e.g. a line of positions along a street. They come first (`UT1`, `UT2`, … in column order),
  followed by the `n_ut` random UTs; with `n_ut` = 0 there are only these. `ut` sets their speed, orientation and
  direction of movement; a NaN z gets the usual UT height (Notes); a UT within 1e-4 m of a site or of a wrap image
  raises an error; `(3, n_pos)` or `(3,)`; default: None
- **`bs_pos`** — BS sites at given positions in m, instead of the grid of the scenario, e.g. measured sites or APs in
  a room; a NaN z gets the BS height; names, drop area and errors: Notes of [[generate_layout]]; `(3, n_site)` or
  `(3,)`; default: None
- **`scenpar`** — Dict of overrides of scenario parameters at all BS nodes, as in [[generate_layout]]; e.g. with
  the flag `"los"`, `{"GR_enabled": 1, "NumClusters": 1, "SF_sigma": 0}` gives the LOS path and its ground
  reflection without shadow fading. The reflection is in the channels and the RSRP, not in the coupling gain;
  default: None
- **`config_dirs`** — Folders with own scenario files (`.conf`), searched before the shipped ones; default: None
- **`stack`** — Snapshot layout of the channels as in [[channel]]; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

## Outputs:
- **`chan`** — Channels, a list, see [[channel]]; what taps and rays hold: [[gbsm.channel]]
  - by default: one channel per UT and frequency, to its serving sector; all UTs at the first frequency, then at the
    next: `chan[i_ut + i_freq * n_ut_total]`, 0-based
  - with `"site"` or `"all"`: one channel per BS sector, UT and frequency; the sectors of the first UT one after
    the other, then those of the next UT, then the next frequency; `chan_ind` names the BS sector, UT, frequency,
    link and serving sector of each channel
  - UTs in order: those of `ut_pos` in column order, then the drop (without `"global"`): the first `n_ut` were dropped
    in cell 0 (site BS1, sector 0), the next `n_ut` in cell 1, …; the serving sector is the one with the highest gain,
    often not the cell of the drop. The channel name encodes it, e.g. `"BS5:0_UT11"` = site BS5, sector 0, UT 11
  - Coefficients and delays lists of `n_snap` arrays `(n_ut_port, n_bs_port, n_tap)` (one array with `stack`) (downlink;
    `"uplink"` swaps the first two)
- **`gain_dB`** — Received power over transmitted power in dB, of each UT from each BS sector;
  `(n_ut_total, n_bs_node)`
  - without `"rsrp"`: the coupling gain of TR 38.901 Table 7.8-1: path loss, shadow fading, building loss and the
    antenna gains along the LOS direction, without small-scale fading. With directional antennas it can differ from the
    power of the channels by more than 10 dB, e.g. for a UT that faces away from the BS, since the channels collect the
    power of all path directions
  - with `"rsrp"`: the RSRP for a transmit power of 1: the antenna gains weighted over the rays, with their
    small-scale fading for the first BS port, averaged over the UT ports
  - the serving sector of a UT is the column with the highest value; the SIR and SINR follow from the row of the UT
    ([[attach_terminals]], Notes)
- **`layout`** — The simulated layout: BS and UT positions, link states, pairing; see [[layout]]
- **`chan_ind`** — Indices of each channel, 0-based; int64; `(5, n_channel)`:
  - row 0: BS sector, the Tx node of `layout` and the column of `gain_dB`
  - row 1: UT, the Rx node of `layout` (`UT1` = 0) and the row of `gain_dB`
  - row 2: frequency, the entry of `center_freq`
  - row 3: link, the index into the arrays of `layout["links"]` (LOS and indoor state, conf name), shared by the
    sectors of a site; [[get_link_lsp]] gives its large-scale parameters
  - row 4: serving BS sector of the UT, the column of the highest value in its row of `gain_dB`; without `"site"` and
    `"all"` equal to row 0

## Example:
```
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

# 4 outdoor UTs on a line from the site at (0, 0), walking along x (0°) at 5 km/h for 1 s
P = np.array([[50.0, 100.0, 200.0, 400.0], [0.0, 0.0, 0.0, 0.0], [1.5, 1.5, 1.5, 1.5]])
walk = [np.nan, np.nan, 5 / 3.6, np.nan, np.nan, np.nan, 0.0]          # speed in m/s, direction 0°
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "UMa", 3.5e9, n_ut=0, seed=1, grid=[0],
                                                      indoor=[0], ut_pos=P, time_grid=[1.0], ut=walk )

# The same UTs: the LOS path and its ground reflection (TR 38.901 clause 7.6.8) without shadow fading
sp = {"GR_enabled": 1, "NumClusters": 1, "SF_sigma": 0}
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "UMa", 3.5e9, n_ut=0, seed=1, grid=[0],
                                                      indoor=[0], ut_pos=P, flags="los", scenpar=sp )

# Handheld UTs with grips, blockers and self-blocking, serving sector by RSRP (TR 38.901 clause 7.6.4.1)
hh = qd.arrayant.generate_antenna( "3GPP-UT", center_freq=7e9, locations=[1, 7, 3, 5] )
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, hh, "UMi", 7e9, n_ut=10, seed=1,
                                                      flags=["grip", "blockage", "selfblock", "rsrp"] )

# Two APs at given positions in a room of 20 x 10 m, 4 UTs, channels to both APs
ap = np.array([[-5.0, 5.0], [-4.0, -4.0], [np.nan, np.nan]])
sta = np.array([[-9.0, -9.0, 9.0, 9.0], [-2.0, 0.0, -2.0, 0.0], [np.nan] * 4])
chan, gain_dB, layout, chan_ind = qd.channel.tr38901( bs, ut, "InH_Mixed", 3.5e9, n_ut=0, seed=1,
                                                      area=[20, 10], ut_pos=sta, bs_pos=ap, flags="all" )
```

## Notes:
- **Flags** (input `flags`), grouped by purpose; the TR 38.901 features are described in [[ssf_models]]:

  | Group | Flag | Effect | TR clause |
  | --- | --- | --- | --- |
  | Returned channels | site | Returns the channels to all sectors of the serving site of each UT, not only to the serving sector. |  |
  |  | all | Returns the channels to all BS sectors, e.g. for interference studies; not together with `"site"`. |  |
  |  | rays | Returns every ray as a path with its angles and path gain, instead of taps that sum the rays of a cluster. |  |
  |  | uplink | Returns the uplink, with the UT as Tx (Notes). |  |
  | Drop and link states | global | Drops `n_ut` UTs in total, uniformly over all cells, instead of `n_ut` in each cell. |  |
  |  | wrap | Uses the wrap-around images of the sites, as the TR 38.901 calibration does; without it, each link uses the real site. No effect for InH and InF; not with `bs_pos`. |  |
  |  | los | Sets all links to LOS, also those of UTs in buildings and to other sectors, which can change the serving sector. Without `"los"` and `"nlos"`, the LOS probability of the scenario decides. |  |
  |  | nlos | Sets all links to NLOS; not together with `"los"`, and not for `"InF_HH"`, which is always LOS. |  |
  | Serving sector | rsrp | Chooses the serving sector by the RSRP of the rays instead of the coupling gain (Notes). |  |
  | Gain | nolinkgain | Leaves path loss, building loss and shadow fading out of the channel coefficients; `gain_dB` and the choice of the serving sector still use them. |  |
  | TR 38.901 features | oxygen | Attenuates each path by oxygen absorption over its length: in the channels at each frequency, in `gain_dB` and the serving sector at the first one; also with `"nolinkgain"`. | 7.6.1 |
  |  | blockage | Adds random blockers around each UT (blockage model A) to the channels and, with `"rsrp"`, to the choice of the serving sector. It uses the defaults of [[init_link_states]] (four blockers); to change them, use the layout functions with the input `blockage` of [[init_link_states]]. | 7.6.4.1 |
  |  | selfblock | Adds the self-blocking region of each UT, like `"blockage"`; its mode follows the grip of the UT (with `"grip"` the drawn one, else that of `ut_array`; no grip: landscape). | 7.6.4.1 |
  |  | nearfield | Curves the wavefronts at the BS arrays (near field) in the channels and, with `"rsrp"`, in the choice of the serving sector; TR methods only. | 7.6.13 |
  |  | sns | Adds visibility regions at the BS arrays (spatial non-stationarity) to the channels and, with `"rsrp"`, to the choice of the serving sector. | 7.6.14.1.3 |
  |  | grip | Draws a grip per UT (none 10 %, one hand 52 %, dual hand 26 %, head and one hand 12 %) and applies its loss and orientation as [[set_grip]] does; `ut_array` must be a `"3GPP-UT"` array of [[generate_antenna]] without a grip, and `ut` must not set bank and tilt. | 7.6.14.2 |
- **Scenario defaults** (TR 38.901 Tables 7.2-1 to 7.2-5 and 7.8-7); the UTs are at 1.5 m (InH 1 m, InF_HH 3 m),
  in buildings on their floor:

  | Scenario | BS layout | BS height | UTs indoors | UT speed |
  | --- | --- | --- | --- | --- |
  | UMa | 19 sites × 3 sectors, ISD 500 m | 25 m | 80 % | 3 km/h |
  | UMi | 19 sites × 3 sectors, ISD 200 m | 10 m | 80 % | 3 km/h |
  | RMa | 19 sites × 3 sectors, ISD 1732 m | 35 m | 50 %, the others in cars | 3 km/h, cars 40 km/h |
  | SMa | 19 sites × 3 sectors, ISD 1299 m | 35 m | 80 %, the others in cars | 3 km/h, cars 40 km/h |
  | InH_Open, InH_Mixed | Hall 120 × 50 m, 12 BSs 20 m apart | 3 m | all | 3 km/h |
  | InF_SL, InF_DH | Hall 120 × 60 × 10 m, 18 BSs 20 m apart | 1.5 m (SL), 8 m (DH) | all | 3 km/h |
  | InF_DL, InF_SH, InF_HH | Hall 300 × 150 × 10 m, 18 BSs 50 m apart | 1.5 m (DL), 8 m (SH, HH) | all | 3 km/h |

  `n_ut` UTs are dropped in each cell (`n_ut_total` = `n_ut` × the number of BS sectors, plus the UTs of `ut_pos`;
  with `"global"`, `n_ut` plus the UTs of `ut_pos`);
  with the flag `"wrap"`, the outer cells see the interference of a large network, also with one site
- **Serving sector**: the BS sector with the highest coupling gain (TR 38.901 Table 7.8-1) or, with `"rsrp"`, the RSRP
  (Table 7.8-2) at the first frequency, with its arrays and the first BS port with non-zero weights (no beam selection),
  see [[attach_terminals]]. With `"all"`, the rays of all links are generated once; else only those to
  the serving sites, and with `"rsrp"` the attachment first generates the rays of all links in batches and discards
  them: about 1/n_site more ray generation than `"all"` (5 % with 19 sites), while only the rays to the serving
  sites are held
- **UTs at given positions** get the drop rules of the site with the nearest wrap image:
  - indoor or car state from the O2I fields at their position with the `indoor` share
  - speed, heading and direction from `ut` if given, else as for the random UTs (drawn heading and direction)
  - height: a finite z is used as given (in a building: its floor, which must be at most 1000); NaN = the `ut` height
    if given, else that of the scenario (in a building: a drawn floor)
  - no minimum distance (`ut` entry 1 applies to the random UTs only) and no drop area
  - they move with `time_grid` like dropped UTs; `ut=[nan, nan, 0]` keeps them still
  - the random UTs follow with names after them, so placing UTs changes their drawn heading, direction and floor
- **Time evolution**: the UTs move from their drop position along their direction at their speed; delays and angles of
  the clusters stay, the phases follow the motion (mobility `"phase"` of [[get_channels_from_rays]]; `"quadriga"`:
  `"drift"`, with fixed scatterers)
- **Several frequencies**: by default, the clusters come from the same random values at all frequencies, scaled by the
  spreads of each frequency (method `"38.901_MF"`, TR 38.901 clause 7.6.5)
- **Arrays per frequency**: one array is used unchanged at all frequencies (element positions in meters; a grip array
  holds the loss of its own band); one array per frequency sets each band, as [[set_antenna]] with `center_freq`
- **Blockage and grips**: see [[ssf_models]] (Blockage); grips need the bands of TR 38.901 Table 7.6.14.2-2
  (below 1 GHz, 1 to 8.4 GHz, 14.5 to 15.5 GHz)
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift), with the two ends swapped in all
  members and the name; `chan_ind` and `gain_dB` keep the downlink meaning. This is the uplink of a TDD system; for FDD,
  add the uplink frequency to `center_freq`
- **Large-scale parameters per channel**: `qd.layout.get_link_lsp(layout)[chan_ind[3], chan_ind[2]]`, one row of 8 per
  channel; the LOS state is `layout["links"]["los"][chan_ind[3]]` (1 = LOS; a UT in a building uses the
  `*_LOS_O2I` conf, which has no LOS ray: [[get_link_lsp]] gives KF = 1e-10)
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `"all"` multiplies it by the number of BS sectors, `"site"` by the sectors per site (3)

## See also:
- [[channel]] (the keys of the channels)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[generate_layout]] (the scenario layouts and their inputs in full)
- [[get_channels_layout]] (channels of any layout)
- [[channel.ieee_indoor]] (the IEEE indoor models)
- [[channel.cdl]] (the CDL link-level models)
MD!*/
py::tuple get_channels_tr38901(const py::handle &bs_array,
                               const py::handle &ut_array,
                               const std::string &scenario,
                               py::handle center_freq,
                               const arma::uword n_ut,
                               const long long seed,
                               py::handle flags,
                               py::handle spacing,
                               py::handle grid,
                               py::handle area,
                               py::handle bs,
                               py::handle ut,
                               py::handle indoor,
                               py::handle time_grid,
                               py::handle anchor,
                               const std::string &method,
                               const double o2i_low,
                               py::handle ut_pos,
                               py::handle bs_pos,
                               py::handle scenpar,
                               py::handle config_dirs,
                               py::handle stack,
                               const py::handle &strict)
{
    auto arrays = [&](const py::handle &h, const std::string &name) // A dict, or a list or tuple of dicts, one per frequency
    {
        std::vector<quadriga_lib::arrayant<double>> a;
        if (py::isinstance<py::dict>(h))
            a.push_back(qd_python_dict2arrayant(py::reinterpret_borrow<py::dict>(h), name, strict, true));
        else if (py::isinstance<py::list>(h) || py::isinstance<py::tuple>(h))
            for (py::handle e : py::reinterpret_borrow<py::sequence>(h))
            {
                if (!py::isinstance<py::dict>(e))
                    throw std::invalid_argument("Input '" + name + "' must be an arrayant dict or a list of arrayant dicts, one per frequency.");
                a.push_back(qd_python_dict2arrayant(py::reinterpret_borrow<py::dict>(e), name + "[" + std::to_string(a.size()) + "]", strict, true));
            }
        else
            throw std::invalid_argument("Input '" + name + "' must be an arrayant dict or a list of arrayant dicts, one per frequency.");
        return a;
    };
    const auto bs_a = arrays(bs_array, "bs_array");
    const auto ut_a = arrays(ut_array, "ut_array");
    const auto vec = [](py::handle h) { return qd_python_numpy2arma_Col<double>(h, true); };
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const auto ut_pos_a = qd_python_numpy2arma_Mat<double>(ut_pos, true);
    const auto bs_pos_a = qd_python_numpy2arma_Mat<double>(bs_pos, true);
    const auto scenpar_m = qd_python_dict2scenpar(scenpar, "scenpar");
    const auto config_dirs_v = qd_pl_config_dirs(config_dirs);
    const bool stack_b = qd_python_flag(stack, false, "stack");

    arma::mat gain_dB;
    quadriga_lib::layout lay;
    arma::umat chan_ind;
    const auto chan = quadriga_lib::get_channels_tr38901(bs_a, ut_a, scenario, center_freq.is_none() ? arma::vec{3.5e9} : vec(center_freq), n_ut, (arma::sword)seed, flags_l,
                                                         vec(spacing), vec(grid), vec(area), vec(bs), vec(ut), vec(indoor), vec(time_grid), vec(anchor), method, o2i_low,
                                                         ut_pos_a, bs_pos_a, scenpar_m, config_dirs_v, &gain_dB, &lay, &chan_ind);
    return py::make_tuple(qd_python_channel2list(chan, false, stack_b), qd_python_copy2numpy(&gain_dB), qd_python_layout2dict(lay),
                          qd_python_copy2numpy<arma::uword, py::ssize_t>(&chan_ind));
}
