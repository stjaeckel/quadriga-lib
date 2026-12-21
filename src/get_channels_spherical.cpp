// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>

#include "quadriga_generators.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_arrayant.hpp"
#include "qd_helpers_channel.hpp"

// Cartesian unit vectors (x, y, z) from azimuth and elevation angles
template <typename dtype>
static inline void qd_geo2cart(size_t N, const dtype *az, const dtype *el, dtype *x, dtype *y, dtype *z)
{
    for (size_t i = 0; i < N; ++i)
    {
        const double ca = std::cos((double)az[i]), sa = std::sin((double)az[i]);
        const double ce = std::cos((double)el[i]), se = std::sin((double)el[i]);
        x[i] = dtype(ce * ca), y[i] = dtype(ce * sa), z[i] = dtype(se);
    }
}

// Azimuth and elevation angles of the vectors (x, y, z); az or el may be nullptr
template <typename dtype>
static inline void qd_cart2geo(size_t N, const dtype *x, const dtype *y, const dtype *z, dtype *az, dtype *el)
{
    for (size_t i = 0; i < N; ++i)
    {
        const double xx = (double)x[i], yy = (double)y[i], zz = (double)z[i];
        const double le = 1.0 / std::sqrt(xx * xx + yy * yy + zz * zz);
        if (az != nullptr)
            az[i] = (dtype)std::atan2(yy * le, xx * le);
        if (el != nullptr)
        {
            const double zn = zz * le;
            el[i] = (dtype)std::asin(zn > 1.0 ? 1.0 : zn);
        }
    }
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

**Terms**:

| Term | Meaning |
| --- | --- |
| Path dimension | The dimension `n_path` holds the paths of a ray tracer or the rays, clusters or taps of a channel model, as defined in [Channel data and processing](cpp_api.html#sec-channel-data-and-processing). A tap is the sum of rays with nearly the same delay. |
| Path gain | The linear power gain of a path without antennas, `[n_path]`. |
| Path length | The length of a path from the Tx to the Rx phase center in m, which sets its delay. |
| Polarization transfer matrix (`polmat`) | The Jones matrix of each path, `[8, n_path]` with interleaved real and imaginary parts, rows 0-1 (rx V, tx V), 2-3 (rx H, tx V), 4-5 (rx V, tx H), 6-7 (rx H, tx H). In scalar (acoustic) mode it is `[2, n_path]`, the real and imaginary part of one coefficient. |
| Absolute delays | The flag `"absolute"` keeps the LOS delay in all paths. Without it, the delays are relative to the LOS path. |
| Vector form | [[get_channels_planar]] and [[get_channels_spherical]] have same-name overloads that compute several snapshots at once, one entry per snapshot. |
| Model table | The fixed clusters (CDL) or taps (TDL) of a link-level model with their delays, powers and angles. A call scales it and returns one path per row, the LOS path first where the model has one. The test profiles of TS 38.101-4, TS 36.101 and TS 38.101-5 have no angles and are not scaled. |
| Port pair | One Tx and one Rx port of a CDL or TDL channel, in the order of the elements of one `coeff` slice. |

**Functions by task**:

| Task | Functions |
| --- | --- |
| Channels from paths given by their scatterers; every element sees each path from its own position (spherical wavefronts), for large antenna arrays and short distances | [[get_channels_spherical]] |
| Channels from paths given by their departure and arrival angles; all elements see the same direction (planar wavefronts) | [[get_channels_planar]] |
| As [[get_channels_spherical]], at several frequencies with frequency-dependent antennas, path gains and polarization, for radio and acoustic waves | [[get_channels_multifreq]] |
| Channels over an intelligent reflecting surface (IRS), from two path sets that meet at the IRS | [[get_channels_irs]] |
| Complete channels of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF) in one call | [[get_channels_tr38901]] |
| Complete channels of the IEEE TGn, TGac, TGah and TGax indoor models | [[get_channels_ieee_indoor]] |
| Link-level channels of the CDL models of TR 38.901 and the NTN models of TR 38.811, with real antenna arrays | [[get_channels_cdl]] |
| Link-level channels of the TDL models of TR 38.901 and TR 38.811 and the test profiles of TS 38.101-4, TS 36.101 and TS 38.101-5, with fading per port pair, optionally correlated with a matrix from [[spatial_correlation]] | [[get_channels_tdl]] |
SECTION_DESC!*/

/*!MD
# get_channels_spherical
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
- Vector form: the path inputs and the outputs have one entry per snapshot; the snapshots are computed in parallel

## Declarations:
```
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
    const flag_list &flags = {},
    const arma::Mat<std::complex<dtype>> &tx_element_gain = {},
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
    const flag_list &flags = {},
    const arma::Mat<std::complex<dtype>> &tx_element_gain = {},
    std::vector<arma::Cube<dtype>> *aod = nullptr,
    std::vector<arma::Cube<dtype>> *eod = nullptr,
    std::vector<arma::Cube<dtype>> *aoa = nullptr,
    std::vector<arma::Cube<dtype>> *eoa = nullptr,
    int use_kernel = 0);
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx antenna array ([[arrayant]]) with `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m; `[3, 1]` or `[1, 3]`; vector form: `[3, n_snap]`, or `[3, 1]` or
  `[1, 3]` for all snapshots
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation (bank, tilt, heading) in rad; sizes as `tx_pos`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `[3, n_path]`
- **`path_gain`** — Path gains, linear power, >= 0; `[n_path]`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centers; a value below the Tx-FBS-LBS-Rx polyline
  (e.g. 0) gives the polyline length (Notes); `[n_path]`
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section overview, "Terms"); `[8, n_path]`
- **`center_freq`** *(optional)* — Center frequency in Hz, >= 0, or NaN; 0 or NaN: no delay phase (Notes)
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"absolute"`: keep the delay of the Tx-Rx distance in all delays; else delays relative to it (Notes)
  - `"losfirst"`: put the LOS path into an added slot 0, with zero power if there is none (Notes)
- **`tx_element_gain`** *(optional)* — Complex gain of each Tx element for each input path, a factor on the
  coefficients of its element pairs before the port weights (e.g. the visibility regions of
  [[gbsm_channel]]); omitted or empty: 1 (Notes); `[n_tx_elements, n_path]`; vector form: one
  matrix for all snapshots
- **`use_kernel`** *(optional)* — Kernel of the antenna interpolation and of the coefficient computation
  ([usage notes](cpp_api.html#sec-general-usage-notes)); 0 = auto; AVX2 computes in single precision, also for `double`

## Outputs:
- **`coeff`** — Channel coefficients; `[n_rx, n_tx, n_out]` with
  `n_out = n_path`, or `n_path + 1` with `"losfirst"`
- **`delay`** — Delays in s; `[n_rx, n_tx, n_out]`
- **`aod`**, **`eod`** *(optional)* — Azimuth and elevation of departure in rad, GCS; `[n_rx, n_tx, n_out]`
- **`aoa`**, **`eoa`** *(optional)* — Azimuth and elevation of arrival in rad, GCS; `[n_rx, n_tx, n_out]`

## Notes:
- **NLOS path length**: the length between the phase centers is $\max(\ell, d_\mathrm{poly})$ with `path_length`
  $\ell$ and the length $d_\mathrm{poly}$ of the Tx-FBS-LBS-Rx polyline; the excess, e.g. from more than two
  interactions as in [[qrt_read]] or [[coord2path]], is added to the FBS-LBS segment
- **LOS path**: the path whose length is closest to the Tx-Rx distance, within 0.1 mm (`float`: about $10^{-6}$ of
  the distance beyond about 100 m); its element pairs use the direct line between the elements instead of the FBS and
  LBS
- **Ground reflection**: a path whose FBS and LBS are one point, the specular point on the ground z = 0 between the Tx and
  Rx phase centers (neither below the ground), and whose length is that of the image path, both within the LOS
  tolerance; each element pair then uses the image of its Tx element below the ground (length, departure and arrival
  angles) instead of that point
- **`"losfirst"`**: slot 0 holds the LOS path, with zero power if there is none; a LOS path among the inputs moves
  to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths keep their order; with
  `tx_element_gain`, the LOS slot takes the gains of the LOS path found among the inputs, an empty LOS slot none
- **0 paths** (all path inputs empty): outputs `[n_rx, n_tx, 0]`, or only the zero-power LOS path with
  `"losfirst"`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays. Element pairs closer to each other
  than the phase centers then get negative delays, down to about $-(D_t + D_r) / (2c)$ with the array sizes $D$;
  [[quantize_delays]] rejects delays at or below `-tap_spacing / 2`, so large arrays need absolute delays
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays and angles of a port pair are means over its element pairs, weighted by the
  port-weight powers (the angles via the mean direction); with `tx_element_gain`, by the port-weight powers times
  $\lvert g \rvert^2$ of the path, where a Tx port whose weighted sum vanishes keeps the unweighted powers
- **Vector form**: `n_snap` is the length of the path inputs; entries of the output vectors that already have the output
  size are written in place. An error names the lowest failing snapshot (`Snapshot <i>: `, 0-based); invalid arrays and
  `use_kernel` throw without this prefix, also for `n_snap = 0`

## See also:
- [[get_channels_planar]] (paths given by angles, planar wavefronts)
- [[get_channels_multifreq]] (several frequencies)
- [[get_channels_irs]] (paths over an IRS)
- [[qrt_read]] (path data of many snapshots)
- [[freq_response]] (frequency response of the coefficients)
- [[quantize_delays]] (delays on a tap grid)
MD!*/

template <typename dtype>
void quadriga_lib::get_channels_spherical(const quadriga_lib::arrayant<dtype> &tx_array, const quadriga_lib::arrayant<dtype> &rx_array,
                                          const double_mat &tx_pos_in, const double_mat &tx_orientation_in,
                                          const double_mat &rx_pos_in, const double_mat &rx_orientation_in,
                                          const arma::Mat<dtype> &fbs_pos, const arma::Mat<dtype> &lbs_pos,
                                          const arma::Col<dtype> &path_gain, const arma::Col<dtype> &path_length, const arma::Mat<dtype> &polmat,
                                          arma::Cube<std::complex<dtype>> &coeff, arma::Cube<dtype> &delay,
                                          double center_freq_in, const flag_list &flags, const arma::Mat<std::complex<dtype>> &tx_element_gain,
                                          arma::Cube<dtype> *aod, arma::Cube<dtype> *eod, arma::Cube<dtype> *aoa, arma::Cube<dtype> *eoa,
                                          int use_kernel)
{
    const arma::Mat<dtype> tx_pos = tx_pos_in.view<dtype>();
    const arma::Mat<dtype> tx_orientation = tx_orientation_in.view<dtype>();
    const arma::Mat<dtype> rx_pos = rx_pos_in.view<dtype>();
    const arma::Mat<dtype> rx_orientation = rx_orientation_in.view<dtype>();
    const dtype center_freq = qd_phase_center_freq<dtype>(center_freq_in);
    constexpr dtype zero = (dtype)0.0;
    constexpr dtype rC = dtype(1.0 / qd_speed_of_light);
    dtype wavelength = (center_freq > zero) ? (dtype)qd_speed_of_light / center_freq : (dtype)1.0;
    dtype wave_number = dtype(2.0 * arma::datum::pi / qd_speed_of_light) * center_freq;

    // Positions and orientations
    const dtype *p_tp = qd_xyz(tx_pos, "tx_pos"), *p_to = qd_xyz(tx_orientation, "tx_orientation");
    const dtype *p_rp = qd_xyz(rx_pos, "rx_pos"), *p_ro = qd_xyz(rx_orientation, "rx_orientation");
    const dtype Tx = p_tp[0], Ty = p_tp[1], Tz = p_tp[2];
    const dtype Rx = p_rp[0], Ry = p_rp[1], Rz = p_rp[2];

    // Kernel of the antenna interpolation and the coefficient computation, checked before any early return
    const int kernel = qd_interpolate_pattern_kernel(use_kernel, std::max(tx_array.e_theta.n_elem, rx_array.e_theta.n_elem));
    flags.check({"absolute", "losfirst"});
    const bool absolute = flags.has("absolute"), losfirst = flags.has("losfirst");

    qd_check_alias_list({&delay, aod, eod, aoa, eoa}, {"delay", "aod", "eod", "aoa", "eoa"},
                        &fbs_pos, &lbs_pos, &path_gain, &path_length, &polmat);
    qd_check_alias(&coeff, "coeff", &fbs_pos, &lbs_pos, &path_gain, &path_length, &polmat);
    for (const auto *out : {&delay, aod, eod, aoa, eoa})
        qd_check_alias_outputs(&coeff, "coeff", out, "delay, aod, eod, aoa or eoa");

    // 0 paths with losfirst: the output holds only the zero-power LOS path. Its slot (delays and angles from
    // the TX-RX geometry) does not depend on the path data, so a dummy NLOS path (1 m longer than the LOS path, never
    // detected as LOS) fills the input; its own slot is dropped.
    if (losfirst && fbs_pos.n_elem == 0 && lbs_pos.n_elem == 0 && path_gain.n_elem == 0 &&
        path_length.n_elem == 0 && polmat.n_elem == 0)
    {
        const arma::Mat<dtype> pos_d = {(Tx + Rx) * (dtype)0.5, (Ty + Ry) * (dtype)0.5, (Tz + Rz) * (dtype)0.5};
        const arma::Mat<dtype> fbs_d = pos_d.t();
        const arma::Col<dtype> gain_d = {(dtype)1.0}, length_d = {qd_calc_length(Tx, Ty, Tz, Rx, Ry, Rz) + (dtype)1.0};
        arma::Mat<dtype> M_d(8, 1, arma::fill::zeros);
        M_d.at(0) = (dtype)1.0, M_d.at(6) = (dtype)-1.0;

        arma::Cube<std::complex<dtype>> c;
        arma::Cube<dtype> dl, ad, ed, aa, ea;
        quadriga_lib::get_channels_spherical<dtype>(tx_array, rx_array, tx_pos, tx_orientation, rx_pos, rx_orientation,
                                                    fbs_d, fbs_d, gain_d, length_d, M_d, c, dl,
                                                    center_freq, flags, {},
                                                    aod == nullptr ? nullptr : &ad, eod == nullptr ? nullptr : &ed,
                                                    aoa == nullptr ? nullptr : &aa, eoa == nullptr ? nullptr : &ea,
                                                    use_kernel);

        // Copy slot 0 to the outputs
        auto copy_slot = [](const auto &src, auto *dst)
        {
            if (dst == nullptr)
                return;
            dst->set_size(src.n_rows, src.n_cols, 1ULL);
            std::memcpy((void *)dst->memptr(), src.memptr(), src.n_rows * src.n_cols * sizeof(src[0]));
        };
        copy_slot(c, &coeff), copy_slot(dl, &delay);
        copy_slot(ad, aod), copy_slot(ed, eod), copy_slot(aa, aoa), copy_slot(ea, eoa);
        return;
    }

    qd_arrayant_check_tx_rx(tx_array, rx_array);

    // 0 paths without losfirst: empty outputs of size [n_rx_ports, n_tx_ports, 0]
    if (fbs_pos.n_elem == 0 && lbs_pos.n_elem == 0 && path_gain.n_elem == 0 && path_length.n_elem == 0 && polmat.n_elem == 0)
    {
        const arma::uword n_tx_ports = tx_array.n_ports(), n_rx_ports = rx_array.n_ports();
        coeff.set_size(n_rx_ports, n_tx_ports, 0ULL);
        for (arma::Cube<dtype> *out : {&delay, aod, eod, aoa, eoa})
            if (out != nullptr)
                out->set_size(n_rx_ports, n_tx_ports, 0ULL);
        return;
    }

    // Check if the number of paths is consistent in all inputs
    if (fbs_pos.n_elem == 0 || lbs_pos.n_elem == 0 || path_gain.n_elem == 0 || path_length.n_elem == 0 || polmat.n_elem == 0)
        throw std::invalid_argument("Inputs 'fbs_pos', 'lbs_pos', 'path_gain', 'path_length' and 'polmat' cannot be empty.");
    if (fbs_pos.n_rows != 3 || lbs_pos.n_rows != 3 || polmat.n_rows != 8)
        throw std::invalid_argument("Inputs 'fbs_pos' and 'lbs_pos' must have 3 rows; 'polmat' must have 8 rows.");

    const arma::uword n_path = fbs_pos.n_cols;                         // Number of paths
    const arma::uword n_out = losfirst ? n_path + 1 : n_path; // Number of output paths
    const arma::uword n_tx = tx_array.e_theta.n_slices;                // Number of TX antenna elements before the port weights
    const arma::uword n_rx = rx_array.e_theta.n_slices;                // Number of RX antenna elements before the port weights
    const arma::uword n_links = n_rx * n_tx;                           // Number of MIMO channel coefficients per path (n_rx * n_tx)
    const arma::uword n_tx_ports = tx_array.n_ports();                 // Number of TX antenna elements after the port weights
    const arma::uword n_rx_ports = rx_array.n_ports();                 // Number of RX antenna elements after the port weights
    const arma::uword n_ports = n_tx_ports * n_rx_ports;               // Total number of ports

    if (lbs_pos.n_cols != n_path || path_gain.n_elem != n_path || path_length.n_elem != n_path || polmat.n_cols != n_path)
        throw std::invalid_argument("Inputs 'fbs_pos', 'lbs_pos', 'path_gain', 'path_length' and 'polmat' must have the same number of columns (n_paths).");
    qd_check_tx_element_gain(tx_element_gain, n_tx, n_path);
    const bool element_gain = tx_element_gain.n_elem != 0;
    qd_check_finite_nonneg(path_gain.memptr(), n_path, "path_gain");

    // Set the output size
    coeff.set_size(n_rx_ports, n_tx_ports, n_out);
    for (arma::Cube<dtype> *out : {&delay, aod, eod, aoa, eoa})
        if (out != nullptr)
            out->set_size(n_rx_ports, n_tx_ports, n_out);

    // Map output memory to internal representation
    arma::Cube<std::complex<dtype>> C;   // Internal map for the coefficients
    arma::Cube<dtype> DL;                // Internal map for the delays
    arma::Mat<dtype> AOD, EOD, AOA, EOA; // Angles [n_links, n_out], used when not written to the outputs

    bool different_output_size = n_tx != n_tx_ports || n_rx != n_rx_ports;
    if (different_output_size) // Temporary internal data storage
    {
        C.set_size(n_rx, n_tx, n_out);
        DL.set_size(n_rx, n_tx, n_out);
    }
    if (different_output_size || aod == nullptr)
        AOD.set_size(n_links, n_out);
    if (different_output_size || eod == nullptr)
        EOD.set_size(n_links, n_out);
    if (different_output_size || aoa == nullptr)
        AOA.set_size(n_links, n_out);
    if (different_output_size || eoa == nullptr)
        EOA.set_size(n_links, n_out);

    std::complex<dtype> *p_coeff = different_output_size ? C.memptr() : coeff.memptr();
    dtype *p_delays = different_output_size ? DL.memptr() : delay.memptr();
    dtype *p_aod = (different_output_size || aod == nullptr) ? AOD.memptr() : aod->memptr();
    dtype *p_eod = (different_output_size || eod == nullptr) ? EOD.memptr() : eod->memptr();
    dtype *p_aoa = (different_output_size || aoa == nullptr) ? AOA.memptr() : aoa->memptr();
    dtype *p_eoa = (different_output_size || eoa == nullptr) ? EOA.memptr() : eoa->memptr();

    // Angles and element-pair path lengths, element index lists for the interpolation
    arma::uvec i_tx_element, i_rx_element;
    arma::Mat<dtype> tx_element_pos_interp, rx_element_pos_interp;
    dtype dist_rx_tx;
    const arma::uword true_los_path = qd_channels_spherical_geometry(tx_array.element_pos, rx_array.element_pos, n_tx, n_rx,
                                                                     p_tp, p_to, p_rp, p_ro, fbs_pos.memptr(), lbs_pos.memptr(),
                                                                     path_length.memptr(), n_out, losfirst,
                                                                     p_aod, p_eod, p_aoa, p_eoa, p_delays,
                                                                     i_tx_element, tx_element_pos_interp,
                                                                     i_rx_element, rx_element_pos_interp, dist_rx_tx);
    const dtype *p_gain = path_gain.memptr();

    // Port weights, skipped when it is the identity
    const bool apply_element_port_weights = different_output_size ||
                                        !qd_port_weights_is_identity(tx_array.port_weights) ||
                                        !qd_port_weights_is_identity(rx_array.port_weights);

    // Port-weight powers abs(cpl)^2, each column (port) normalized to sum 1
    arma::Mat<dtype> tx_port_weights_pwr(n_tx, n_tx_ports, arma::fill::none);
    arma::Mat<dtype> rx_port_weights_pwr(n_rx, n_rx_ports, arma::fill::none);
    if (apply_element_port_weights)
    {
        qd_power_mat(n_tx, n_tx_ports, tx_port_weights_pwr.memptr(), true, tx_array.port_weights.memptr());
        qd_power_mat(n_rx, n_rx_ports, rx_port_weights_pwr.memptr(), true, rx_array.port_weights.memptr());
    }

    // Batch-interpolate antenna responses for all paths at once
    // Angles are already stored as [n_links, n_out] in p_aod/p_eod/p_aoa/p_eoa; wrap zero-copy
    const arma::Mat<dtype> AOD_all(p_aod, n_links, n_out, false, true);
    const arma::Mat<dtype> EOD_all(p_eod, n_links, n_out, false, true);
    const arma::Mat<dtype> AOA_all(p_aoa, n_links, n_out, false, true);
    const arma::Mat<dtype> EOA_all(p_eoa, n_links, n_out, false, true);

    arma::Mat<std::complex<dtype>> Vt(n_links, n_out, arma::fill::none), Ht(n_links, n_out, arma::fill::none);
    arma::Mat<std::complex<dtype>> Vr(n_links, n_out, arma::fill::none), Hr(n_links, n_out, arma::fill::none);

    const arma::Cube<dtype> tx_ori(const_cast<dtype *>(p_to), 3, 1, 1), rx_ori(const_cast<dtype *>(p_ro), 3, 1, 1);
    qd_interpolate_pattern_dispatch<dtype>(tx_array, AOD_all, EOD_all, i_tx_element, tx_ori, tx_element_pos_interp,
                                           Vt, Ht, nullptr, nullptr, nullptr, nullptr, kernel);
    qd_interpolate_pattern_dispatch<dtype>(rx_array, AOA_all, EOA_all, i_rx_element, rx_ori, rx_element_pos_interp,
                                           Vr, Hr, nullptr, nullptr, nullptr, nullptr, kernel);

    // Calculate the MIMO channel coefficients for each path
    const int n_out_i = (int)n_out;
#pragma omp parallel for if (n_out > 1 && n_out * n_links >= 512) num_threads(qd_omp_threads())
    for (int i_out = 0; i_out < n_out_i; ++i_out)
    {
        const arma::uword j = (arma::uword)i_out;
        const arma::uword i = losfirst ? (j == 0 ? 0 : j - 1) : j;
        const arma::uword o_slice = j * n_links; // Slice offset

        // Get column pointers into the precomputed interpolation results
        const dtype *pM = polmat.colptr(i);
        const std::complex<dtype> *pVr = Vr.colptr(j), *pHr = Hr.colptr(j), *pVt = Vt.colptr(j), *pHt = Ht.colptr(j);
        const dtype path_amplitude = (losfirst && j == 0) ? zero : std::sqrt(p_gain[i]);

        // Compute MIMO coefficients (Jones product + phase rotation)
#if BUILD_WITH_AVX2
        if (kernel == 2)
            qd_coeff_combine_avx2(pVr, pHr, pVt, pHt,
                                  pM, &p_delays[o_slice], wave_number, wavelength, path_amplitude,
                                  &p_coeff[o_slice], n_links);
        else
#endif
            qd_coeff_combine(pVr, pHr, pVt, pHt,
                             pM, &p_delays[o_slice], wave_number, wavelength, path_amplitude,
                             &p_coeff[o_slice], n_links);

        // Tx element gains of the path; the added LOS slot (zero power) takes the delay weights of the LOS path it
        // receives below
        if (element_gain && !(losfirst && j == 0))
            for (arma::uword t = 0ULL; t < n_tx; ++t)
            {
                const std::complex<dtype> g = tx_element_gain(t, i);
                for (arma::uword r = 0ULL; r < n_rx; ++r)
                    p_coeff[o_slice + t * n_rx + r] *= g;
            }
        const long long gain_path = !element_gain ? -1LL
                                    : !(losfirst && j == 0) ? (long long)i
                                    : (true_los_path != 0ULL ? (long long)(true_los_path - 1ULL) : -1LL);

        // Convert per-link path lengths [m] to propagation delays [s]
        for (arma::uword R = 0ULL; R < n_links; ++R)
        {
            dtype dl = absolute ? p_delays[o_slice + R] : p_delays[o_slice + R] - dist_rx_tx;
            p_delays[o_slice + R] = dl * rC;
        }

        // Apply port weights
        if (apply_element_port_weights)
        {
            const arma::uword N = (n_ports > n_links) ? n_ports : n_links;
            std::vector<dtype> temp(4 * N);
            std::vector<std::complex<dtype>> temp_c;
            dtype *tempX = temp.data(), *tempY = tempX + N, *tempZ = tempY + N, *tempT = tempZ + N;

            // Tx port-weight powers of the slot: weighted by the element gains of its path
            std::vector<dtype> tx_pwr_slot;
            const dtype *tx_pw = tx_port_weights_pwr.memptr();
            if (gain_path >= 0 && tx_array.port_weights.n_elem != 0)
            {
                tx_pwr_slot.resize(n_tx * n_tx_ports);
                qd_tx_gain_port_powers(tx_element_gain.colptr((arma::uword)gain_path), n_tx, n_tx_ports,
                                       tx_array.port_weights.memptr(), tx_port_weights_pwr.memptr(), tx_pwr_slot.data());
                tx_pw = tx_pwr_slot.data();
            }

            // Without different_output_size the data is in the outputs and the port weights run in place
            qd_port_weights_apply_slot(rx_array.port_weights.memptr(), tx_array.port_weights.memptr(),
                                       rx_port_weights_pwr.memptr(), tx_pw, n_rx, n_rx_ports, n_tx, n_tx_ports,
                                       &p_coeff[o_slice], &p_delays[o_slice],
                                       different_output_size ? coeff.slice_memptr(j) : &p_coeff[o_slice],
                                       different_output_size ? delay.slice_memptr(j) : &p_delays[o_slice], temp_c);

            // Angles: the port weights apply to the x, y, z components of the unit direction vectors
            auto couple_angles = [&](const dtype *p_az, const dtype *p_el, arma::Cube<dtype> *az, arma::Cube<dtype> *el)
            {
                if (az == nullptr && el == nullptr)
                    return;
                qd_geo2cart(n_links, &p_az[o_slice], &p_el[o_slice], tempX, tempY, tempZ);
                qd_multiply_3_mat(rx_port_weights_pwr.memptr(), tempX, tx_pw, tempT, n_rx, n_rx_ports, n_tx, n_tx_ports);
                qd_multiply_3_mat(rx_port_weights_pwr.memptr(), tempY, tx_pw, tempX, n_rx, n_rx_ports, n_tx, n_tx_ports);
                qd_multiply_3_mat(rx_port_weights_pwr.memptr(), tempZ, tx_pw, tempY, n_rx, n_rx_ports, n_tx, n_tx_ports);

                // Without different_output_size, p_az / p_el are the outputs (or internal memory)
                dtype *az_out = different_output_size ? (az ? az->slice_memptr(j) : nullptr) : const_cast<dtype *>(&p_az[o_slice]);
                dtype *el_out = different_output_size ? (el ? el->slice_memptr(j) : nullptr) : const_cast<dtype *>(&p_el[o_slice]);
                qd_cart2geo(n_ports, tempT, tempX, tempY, az_out, el_out);
            };
            couple_angles(p_aod, p_eod, aod, eod);
            couple_angles(p_aoa, p_eoa, aoa, eoa);
        }
    }

    // Set the true LOS path as the first path
    if (losfirst && true_los_path != 0ULL)
    {
        coeff.slice(0) = coeff.slice(true_los_path);
        coeff.slice(true_los_path).zeros();
    }
}

template void quadriga_lib::get_channels_spherical(const quadriga_lib::arrayant<float> &tx_array, const quadriga_lib::arrayant<float> &rx_array,
                                                   const double_mat &tx_pos, const double_mat &tx_orientation,
                                                   const double_mat &rx_pos, const double_mat &rx_orientation,
                                                   const arma::Mat<float> &fbs_pos, const arma::Mat<float> &lbs_pos,
                                                   const arma::Col<float> &path_gain, const arma::Col<float> &path_length, const arma::Mat<float> &polmat,
                                                   arma::Cube<std::complex<float>> &coeff, arma::Cube<float> &delay,
                                                   double center_freq, const flag_list &flags, const arma::Mat<std::complex<float>> &tx_element_gain,
                                                   arma::Cube<float> *aod, arma::Cube<float> *eod, arma::Cube<float> *aoa, arma::Cube<float> *eoa,
                                                   int use_kernel);

template void quadriga_lib::get_channels_spherical(const quadriga_lib::arrayant<double> &tx_array, const quadriga_lib::arrayant<double> &rx_array,
                                                   const double_mat &tx_pos, const double_mat &tx_orientation,
                                                   const double_mat &rx_pos, const double_mat &rx_orientation,
                                                   const arma::Mat<double> &fbs_pos, const arma::Mat<double> &lbs_pos,
                                                   const arma::Col<double> &path_gain, const arma::Col<double> &path_length, const arma::Mat<double> &polmat,
                                                   arma::Cube<std::complex<double>> &coeff, arma::Cube<double> &delay,
                                                   double center_freq, const flag_list &flags, const arma::Mat<std::complex<double>> &tx_element_gain,
                                                   arma::Cube<double> *aod, arma::Cube<double> *eod, arma::Cube<double> *aoa, arma::Cube<double> *eoa,
                                                   int use_kernel);


template <typename dtype>
void quadriga_lib::get_channels_spherical(const quadriga_lib::arrayant<dtype> &tx_array, const quadriga_lib::arrayant<dtype> &rx_array,
                                          const double_mat &tx_pos_in, const double_mat &tx_orientation_in,
                                          const double_mat &rx_pos_in, const double_mat &rx_orientation_in,
                                          const std::vector<arma::Mat<dtype>> &fbs_pos, const std::vector<arma::Mat<dtype>> &lbs_pos,
                                          const std::vector<arma::Col<dtype>> &path_gain, const std::vector<arma::Col<dtype>> &path_length,
                                          const std::vector<arma::Mat<dtype>> &polmat,
                                          std::vector<arma::Cube<std::complex<dtype>>> &coeff,
                                          std::vector<arma::Cube<dtype>> &delay,
                                          double center_freq_in, const flag_list &flags, const arma::Mat<std::complex<dtype>> &tx_element_gain,
                                          std::vector<arma::Cube<dtype>> *aod, std::vector<arma::Cube<dtype>> *eod,
                                          std::vector<arma::Cube<dtype>> *aoa, std::vector<arma::Cube<dtype>> *eoa,
                                          int use_kernel)
{
    const arma::Mat<dtype> tx_pos = tx_pos_in.view<dtype>(true);
    const arma::Mat<dtype> tx_orientation = tx_orientation_in.view<dtype>(true);
    const arma::Mat<dtype> rx_pos = rx_pos_in.view<dtype>(true);
    const arma::Mat<dtype> rx_orientation = rx_orientation_in.view<dtype>(true);
    const dtype center_freq = qd_phase_center_freq<dtype>(center_freq_in);
    const size_t n_snap = fbs_pos.size();
    if (lbs_pos.size() != n_snap || path_gain.size() != n_snap || path_length.size() != n_snap || polmat.size() != n_snap)
        throw std::invalid_argument("Inputs 'fbs_pos', 'lbs_pos', 'path_gain', 'path_length' and 'polmat' must have the same length.");
    flags.check({"absolute", "losfirst"});

    const bool parallel = qd_channels_vec_check(tx_array, rx_array, tx_pos, tx_orientation, rx_pos, rx_orientation, n_snap, [&](size_t s)
                                                { return fbs_pos[s].n_cols; }, use_kernel);

    // Resizing keeps the existing entries, which the single call writes in place if they have the output size
    for (std::vector<arma::Cube<dtype>> *out : {&delay, aod, eod, aoa, eoa})
        if (out != nullptr && out->size() != n_snap)
            out->resize(n_snap);

    qd_channels_snapshot_loop<dtype>(n_snap, parallel, coeff,
                                     [&](size_t s, arma::Cube<std::complex<dtype>> &c)
                                     {
                                         auto col = [s](const arma::Mat<dtype> &m)
                                         { return qd_channels_vec_col(m, s); };
                                         quadriga_lib::get_channels_spherical<dtype>(tx_array, rx_array, col(tx_pos), col(tx_orientation), col(rx_pos), col(rx_orientation),
                                                                                     fbs_pos[s], lbs_pos[s], path_gain[s], path_length[s], polmat[s],
                                                                                     c, delay[s], center_freq, flags, tx_element_gain,
                                                                                     aod ? &aod->at(s) : nullptr, eod ? &eod->at(s) : nullptr,
                                                                                     aoa ? &aoa->at(s) : nullptr, eoa ? &eoa->at(s) : nullptr, use_kernel);
                                     });
}

template void quadriga_lib::get_channels_spherical(const quadriga_lib::arrayant<float> &tx_array, const quadriga_lib::arrayant<float> &rx_array,
                                                   const double_mat &tx_pos, const double_mat &tx_orientation,
                                                   const double_mat &rx_pos, const double_mat &rx_orientation,
                                                   const std::vector<arma::Mat<float>> &fbs_pos, const std::vector<arma::Mat<float>> &lbs_pos,
                                                   const std::vector<arma::Col<float>> &path_gain, const std::vector<arma::Col<float>> &path_length,
                                                   const std::vector<arma::Mat<float>> &polmat,
                                                   std::vector<arma::Cube<std::complex<float>>> &coeff,
                                                   std::vector<arma::Cube<float>> &delay,
                                                   double center_freq, const flag_list &flags, const arma::Mat<std::complex<float>> &tx_element_gain,
                                                   std::vector<arma::Cube<float>> *aod, std::vector<arma::Cube<float>> *eod,
                                                   std::vector<arma::Cube<float>> *aoa, std::vector<arma::Cube<float>> *eoa,
                                                   int use_kernel);

template void quadriga_lib::get_channels_spherical(const quadriga_lib::arrayant<double> &tx_array, const quadriga_lib::arrayant<double> &rx_array,
                                                   const double_mat &tx_pos, const double_mat &tx_orientation,
                                                   const double_mat &rx_pos, const double_mat &rx_orientation,
                                                   const std::vector<arma::Mat<double>> &fbs_pos, const std::vector<arma::Mat<double>> &lbs_pos,
                                                   const std::vector<arma::Col<double>> &path_gain, const std::vector<arma::Col<double>> &path_length,
                                                   const std::vector<arma::Mat<double>> &polmat,
                                                   std::vector<arma::Cube<std::complex<double>>> &coeff,
                                                   std::vector<arma::Cube<double>> &delay,
                                                   double center_freq, const flag_list &flags, const arma::Mat<std::complex<double>> &tx_element_gain,
                                                   std::vector<arma::Cube<double>> *aod, std::vector<arma::Cube<double>> *eod,
                                                   std::vector<arma::Cube<double>> *aoa, std::vector<arma::Cube<double>> *eoa,
                                                   int use_kernel);
