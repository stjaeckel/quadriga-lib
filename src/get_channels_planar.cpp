// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>

#include "quadriga_channel.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_arrayant.hpp"
#include "qd_helpers_channel.hpp"

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# get_channels_planar
Calculate MIMO channel coefficients and delays for planar wave propagation

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; a path is given by its
  departure and arrival angles, which all elements of an array share (planar wavefronts)
- Path $l$ of the element pair $(t, r)$ has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \quad \tau_l = d / c, \quad d = \ell_l + d_t + d_r$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  at the path angles, the path length $\ell_l$ between the phase centers (used as given), the distances $d_t$, $d_r$ of
  the elements from the wavefront planes through the phase centers (`dist` of [[interpolate_pattern]]), the center
  frequency $f_c$ and the speed of light $c$; the port weights then combine the elements into ports
- The positions enter only through the Tx-Rx distance (relative delays, LOS path)
- Vector form: the path inputs and the outputs have one entry per snapshot; the snapshots are computed in parallel

## Declarations:
```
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
    const flag_list &flags = {},
    const arma::Mat<std::complex<dtype>> &tx_element_gain = {},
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
    const flag_list &flags = {},
    const arma::Mat<std::complex<dtype>> &tx_element_gain = {},
    std::vector<arma::Col<dtype>> *rx_Doppler = nullptr,
    int use_kernel = 0);
```

## Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, valid ([[arrayant]]); `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `[3, 1]` or `[1, 3]` (vector form: for all
  snapshots) or, vector form, `[3, n_snap]`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; sizes as `tx_pos`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `[n_path]`
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS (the direction from the Rx toward the incoming
  path); `[n_path]`
- **`path_gain`** — Path gains, linear power, finite and >= 0; `[n_path]`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centers; `[n_path]`
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section overview, "Terms"); `[8, n_path]`
- **`center_freq`** *(optional)* — Center frequency in Hz, finite and >= 0, or NaN; 0 or NaN: no delay phase (Notes)
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"absolute"`: keep the delay of the Tx-Rx distance in all delays; else delays relative to it (Notes)
  - `"losfirst"`: put the LOS path into an added slot 0, with zero power if there is none (Notes)
- **`tx_element_gain`** *(optional)* — Complex gain of each Tx element for each input path, a factor on the
  coefficients of its element pairs before the port weights (e.g. the visibility regions of
  [[gbsm_channel]]); finite; omitted or empty: 1 (Notes); `[n_tx_elements, n_path]`; vector form: one
  matrix for all snapshots
- **`use_kernel`** *(optional)* — Kernel of the antenna interpolation: 0 = auto (AVX2 if available), 1 = GENERIC,
  2 = AVX2 (single-precision arithmetic, also for `double`; throws if unavailable)

## Outputs:
- **`coeff`** — Channel coefficients; `[n_rx, n_tx, n_out]` with
  `n_out = n_path`, or `n_path + 1` with `"losfirst"`
- **`delay`** — Delays in s; `[n_rx, n_tx, n_out]`
- **`rx_Doppler`** *(optional)* — Doppler weight of each path for an Rx moving along its local x-axis: the cosine of the
  angle between this axis and the arrival direction; the Doppler shift at the speed $v$ is $v f_c / c$ times this
  weight, positive when the Rx moves toward the incoming path; `[n_out]`

## Notes:
- **LOS path** (only with `"losfirst"`): the strongest path whose `path_length` is within 0.1 mm of the Tx-Rx
  distance (`float`: about $10^{-6}$ of the distance beyond about 100 m); the angles are not checked
- **`"losfirst"`**: slot 0 holds the LOS path, with zero power (and `rx_Doppler` 0) if there is none; a LOS path
  among the inputs moves to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths
  keep their order; with `tx_element_gain`, the LOS slot takes the gains of the LOS path found among the inputs, an
  empty LOS slot none
- **0 paths** (all path inputs empty): outputs `[n_rx, n_tx, 0]`, or only the zero-power LOS path with
  `"losfirst"`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays; element pairs can then get
  negative delays, as in [[get_channels_spherical]]
- **`center_freq` 0 or NaN**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays of a port pair are means over its element pairs, weighted by the port-weight powers;
  with `tx_element_gain`, by the port-weight powers times $\lvert g \rvert^2$ of the path, where a Tx port whose
  weighted sum vanishes keeps the unweighted powers
- **Vector form**: as in [[get_channels_spherical]]

## See also:
- [[get_channels_spherical]] (paths given by scatterers, spherical wavefronts)
- [[get_channels_ieee_indoor]] (IEEE indoor channels, computed with this function)
- [[freq_response]] (frequency response of the coefficients)
- [[quantize_delays]] (delays on a tap grid)
MD!*/

template <typename dtype>
void quadriga_lib::get_channels_planar(const quadriga_lib::arrayant<dtype> &tx_array, const quadriga_lib::arrayant<dtype> &rx_array,
                                       const double_mat &tx_pos_in, const double_mat &tx_orientation_in,
                                       const double_mat &rx_pos_in, const double_mat &rx_orientation_in,
                                       const arma::Col<dtype> &aod, const arma::Col<dtype> &eod, const arma::Col<dtype> &aoa, const arma::Col<dtype> &eoa,
                                       const arma::Col<dtype> &path_gain, const arma::Col<dtype> &path_length, const arma::Mat<dtype> &polmat,
                                       arma::Cube<std::complex<dtype>> &coeff, arma::Cube<dtype> &delay,
                                       double center_freq_in, const flag_list &flags, const arma::Mat<std::complex<dtype>> &tx_element_gain,
                                       arma::Col<dtype> *rx_Doppler, int use_kernel)
{
    const arma::Mat<dtype> tx_pos = tx_pos_in.view<dtype>();
    const arma::Mat<dtype> tx_orientation = tx_orientation_in.view<dtype>();
    const arma::Mat<dtype> rx_pos = rx_pos_in.view<dtype>();
    const arma::Mat<dtype> rx_orientation = rx_orientation_in.view<dtype>();
    const dtype center_freq = qd_phase_center_freq<dtype>(center_freq_in);
    constexpr dtype zero = dtype(0.0);
    constexpr dtype one = dtype(1.0);
    constexpr dtype rC = dtype(1.0 / qd_speed_of_light);
    dtype wavelength = center_freq > zero ? dtype(qd_speed_of_light) / center_freq : one;
    dtype wave_number = dtype(2.0 * arma::datum::pi / qd_speed_of_light) * center_freq;

    // Positions and orientations
    const dtype *p_tp = qd_xyz(tx_pos, "tx_pos"), *p_to = qd_xyz(tx_orientation, "tx_orientation");
    const dtype *p_rp = qd_xyz(rx_pos, "rx_pos"), *p_ro = qd_xyz(rx_orientation, "rx_orientation");
    const dtype Tx = p_tp[0], Ty = p_tp[1], Tz = p_tp[2];
    const dtype Rx = p_rp[0], Ry = p_rp[1], Rz = p_rp[2];

    // Kernel of the antenna interpolation, checked before any early return
    const int kernel = qd_interpolate_pattern_kernel(use_kernel, std::max(tx_array.e_theta.n_elem, rx_array.e_theta.n_elem));
    flags.check({"absolute", "losfirst"});
    const bool absolute = flags.has("absolute"), losfirst = flags.has("losfirst");

    qd_check_alias(rx_Doppler, "rx_Doppler", &aod, &eod, &aoa, &eoa, &path_gain, &path_length, &polmat);
    qd_check_alias_outputs(&coeff, "coeff", &delay, "delay");
    qd_check_alias(&coeff, "coeff", &aod, &eod, &aoa, &eoa, &path_gain, &path_length, &polmat);
    qd_check_alias_list({&delay}, {"delay"},
                        &aod, &eod, &aoa, &eoa, &path_gain, &path_length, &polmat);
    qd_check_alias_outputs(&coeff, "coeff", rx_Doppler, "rx_Doppler");
    qd_check_alias_outputs(&delay, "delay", rx_Doppler, "rx_Doppler");

    // 0 paths with losfirst: the output holds only the zero-power LOS path. Its slot does not depend on the
    // path data, except that its delays use the antenna response in the direction of path 0: a dummy NLOS path in the
    // LOS direction (1 m longer, never detected as LOS) gives the delays of a LOS path; its own slot is dropped.
    if (losfirst && aod.n_elem == 0 && eod.n_elem == 0 && aoa.n_elem == 0 && eoa.n_elem == 0 &&
        path_gain.n_elem == 0 && path_length.n_elem == 0 && polmat.n_cols == 0)
    {
        const dtype x = Rx - Tx, y = Ry - Ty, z = Rz - Tz;
        const dtype d_xy = std::sqrt(x * x + y * y);
        const arma::Col<dtype> aod_d = {std::atan2(y, x)}, eod_d = {std::atan2(z, d_xy)};
        const arma::Col<dtype> aoa_d = {std::atan2(-y, -x)}, eoa_d = {-eod_d.at(0)};
        const arma::Col<dtype> gain_d = {one}, length_d = {qd_calc_length(Tx, Ty, Tz, Rx, Ry, Rz) + one};
        arma::Mat<dtype> M_d(8, 1, arma::fill::zeros);
        M_d.at(0) = one, M_d.at(6) = -one;

        arma::Cube<std::complex<dtype>> c;
        arma::Cube<dtype> dl;
        arma::Col<dtype> doppler;
        quadriga_lib::get_channels_planar<dtype>(tx_array, rx_array, tx_pos, tx_orientation, rx_pos, rx_orientation,
                                                 aod_d, eod_d, aoa_d, eoa_d, gain_d, length_d, M_d,
                                                 c, dl, center_freq, flags, {},
                                                 rx_Doppler == nullptr ? nullptr : &doppler, kernel);

        // Copy slot 0 to the outputs
        auto copy_slot = [](const auto &src, auto &dst)
        {
            dst.set_size(src.n_rows, src.n_cols, 1ULL);
            std::memcpy((void *)dst.memptr(), src.memptr(), src.n_rows * src.n_cols * sizeof(src[0]));
        };
        copy_slot(c, coeff), copy_slot(dl, delay);
        if (rx_Doppler != nullptr)
        {
            rx_Doppler->set_size(1ULL);
            rx_Doppler->at(0) = doppler.at(0);
        }
        return;
    }

    qd_arrayant_check_tx_rx(tx_array, rx_array);

    arma::uword n_path = aod.n_elem;                                // Number of paths
    arma::uword n_out = losfirst ? n_path + 1ULL : n_path; // Number of output paths
    arma::uword n_tx = tx_array.e_theta.n_slices;                   // Number of TX antenna elements before the port weights
    arma::uword n_rx = rx_array.e_theta.n_slices;                   // Number of RX antenna elements before the port weights
    arma::uword n_links = n_rx * n_tx;                              // Number of MIMO channel coefficients per path (n_rx * n_tx)
    arma::uword n_tx_ports = tx_array.n_ports();                    // Number of TX antenna elements after the port weights
    arma::uword n_rx_ports = rx_array.n_ports();                    // Number of RX antenna elements after the port weights

    // Check if the number of paths is consistent in all inputs
    if (eod.n_elem != n_path || aoa.n_elem != n_path || eoa.n_elem != n_path || path_gain.n_elem != n_path || path_length.n_elem != n_path || polmat.n_cols != n_path)
        throw std::invalid_argument("Inputs 'aod', 'eod', 'aoa', 'eoa', 'path_gain', 'path_length' and 'polmat' must have the same number of columns (n_paths).");
    if (polmat.n_rows != 8ULL && n_path != 0ULL)
        throw std::invalid_argument("Input 'polmat' must have 8 rows.");
    qd_check_finite_nonneg(path_gain.memptr(), n_path, "path_gain");
    qd_check_tx_element_gain(tx_element_gain, n_tx, n_path);
    const bool element_gain = tx_element_gain.n_elem != 0ULL;

    // Set the output size
    coeff.set_size(n_rx_ports, n_tx_ports, n_out);
    delay.set_size(n_rx_ports, n_tx_ports, n_out);

    // 0 paths without losfirst: empty outputs of size [n_rx_ports, n_tx_ports, 0]
    if (n_out == 0ULL)
    {
        if (rx_Doppler != nullptr)
            rx_Doppler->set_size(0ULL);
        return;
    }

    // Map output memory to internal representation
    arma::Cube<std::complex<dtype>> C;
    arma::Cube<dtype> DL;

    bool different_output_size = n_tx != n_tx_ports || n_rx != n_rx_ports;
    if (different_output_size) // Temporary internal data storage
    {
        C.set_size(n_rx, n_tx, n_out);
        DL.set_size(n_rx, n_tx, n_out);
    }

    std::complex<dtype> *p_coeff = different_output_size ? C.memptr() : coeff.memptr();
    dtype *p_delays = different_output_size ? DL.memptr() : delay.memptr();

    // Antenna interpolation requires matrix of size [1, n_ang], 1 angle per path
    // Angles are mapped to correct value ranges during antenna interpolation
    const arma::Mat<dtype> AOD = arma::Mat<dtype>(const_cast<dtype *>(aod.memptr()), 1, n_path, false, true);
    const arma::Mat<dtype> EOD = arma::Mat<dtype>(const_cast<dtype *>(eod.memptr()), 1, n_path, false, true);
    const arma::Mat<dtype> AOA = arma::Mat<dtype>(const_cast<dtype *>(aoa.memptr()), 1, n_path, false, true);
    const arma::Mat<dtype> EOA = arma::Mat<dtype>(const_cast<dtype *>(eoa.memptr()), 1, n_path, false, true);

    const dtype *p_gain = path_gain.memptr();
    const dtype *p_length = path_length.memptr();

    const arma::Cube<dtype> tx_ori(const_cast<dtype *>(p_to), 3, 1, 1), rx_ori(const_cast<dtype *>(p_ro), 3, 1, 1);
    const dtype dist_rx_tx = qd_calc_length(Tx, Ty, Tz, Rx, Ry, Rz);

    const dtype los_tol = qd_los_tolerance(dist_rx_tx);

    // Interpolate the antenna patterns for all paths
    arma::Mat<std::complex<dtype>> Vt(n_tx, n_path, arma::fill::none), Ht(n_tx, n_path, arma::fill::none),
        Vr(n_rx, n_path, arma::fill::none), Hr(n_rx, n_path, arma::fill::none);
    arma::Mat<dtype> Pt(n_tx, n_path, arma::fill::none), Pr(n_rx, n_path, arma::fill::none);
    arma::Mat<dtype> AOA_loc, EOA_loc;

    // To calculate the Doppler weights, we need the arrival in local antenna-coordinates
    if (rx_Doppler != nullptr)
    {
        AOA_loc.set_size(n_rx, n_path);
        EOA_loc.set_size(n_rx, n_path);
        rx_Doppler->set_size(n_out); // Every path slot is written below
        if (losfirst)
            rx_Doppler->at(0) = zero;
    }

    arma::uvec i_element = arma::regspace<arma::uvec>(0, n_tx - 1);
    arma::Mat<dtype> element_pos_interp(3ULL, n_tx, arma::fill::zeros);
    if (tx_array.element_pos.n_elem != 0ULL)
        std::memcpy(element_pos_interp.memptr(), tx_array.element_pos.memptr(), 3ULL * n_tx * sizeof(dtype));

    // Projected element distances [n_elements, n_path] in the precision of dtype; the AVX2 interpolation gives them
    // in single precision, which limits the element phases of distant elements
    auto project = [n_path](const arma::Mat<dtype> &pos, const dtype *ori, const arma::Mat<dtype> &az,
                            const arma::Mat<dtype> &el, arma::Mat<dtype> &P)
    {
        arma::Mat<dtype> R(3, 3, arma::fill::none), D(3, n_path, arma::fill::none);
        qd_rotation_matrix(ori, R.memptr());
        for (arma::uword a = 0ULL; a < n_path; ++a)
        {
            const dtype c = std::cos(el[a]);
            D(0, a) = c * std::cos(az[a]), D(1, a) = c * std::sin(az[a]), D(2, a) = std::sin(el[a]);
        }
        P = -(R * pos).t() * D;
    };

    qd_interpolate_pattern_dispatch<dtype>(tx_array, AOD, EOD, i_element, tx_ori, element_pos_interp,
                                           Vt, Ht, nullptr, nullptr, nullptr, nullptr, kernel);
    project(element_pos_interp, p_to, AOD, EOD, Pt);

    i_element = arma::regspace<arma::uvec>(0, n_rx - 1);
    element_pos_interp.zeros(3ULL, n_rx);
    if (rx_array.element_pos.n_elem != 0ULL)
        std::memcpy(element_pos_interp.memptr(), rx_array.element_pos.memptr(), 3ULL * n_rx * sizeof(dtype));

    qd_interpolate_pattern_dispatch<dtype>(rx_array, AOA, EOA, i_element, rx_ori, element_pos_interp,
                                           Vr, Hr, nullptr, rx_Doppler == nullptr ? nullptr : &AOA_loc,
                                           rx_Doppler == nullptr ? nullptr : &EOA_loc, nullptr, kernel);
    project(element_pos_interp, p_ro, AOA, EOA, Pr);

    element_pos_interp.reset();

    // Calculate the Doppler weights
    if (rx_Doppler != nullptr)
    {
        dtype *pAz = AOA_loc.memptr(), *pEl = EOA_loc.memptr();
        dtype *pD = losfirst ? rx_Doppler->memptr() + 1 : rx_Doppler->memptr();
        for (auto i = 0ULL; i < n_path; ++i)
            pD[i] = std::cos(pAz[i * n_rx]) * std::cos(pEl[i * n_rx]);
    }

    // Calculate the MIMO channel coefficients for each path
    arma::uword true_los_path = 0ULL;
    dtype true_los_power = zero;
    for (arma::uword j = 0ULL; j < n_out; ++j)
    {
        arma::uword i = losfirst ? (j == 0ULL ? 0ULL : j - 1ULL) : j;

        const dtype *pM = polmat.colptr(i);
        const std::complex<dtype> *pVr = Vr.colptr(i), *pHr = Hr.colptr(i), *pVt = Vt.colptr(i), *pHt = Ht.colptr(i);

        dtype *pPt = Pt.colptr(i), *pPr = Pr.colptr(i);

        dtype path_amplitude = losfirst && j == 0ULL ? zero : std::sqrt(p_gain[i]);
        dtype path_length_local = losfirst && j == 0ULL ? dist_rx_tx : p_length[i];

        // LOS path detection
        if (std::abs(path_length_local - dist_rx_tx) < los_tol && losfirst && j != 0ULL && p_gain[i] > true_los_power)
            true_los_path = j, true_los_power = p_gain[i];

        // Tx element gains of the path (none for the added LOS slot)
        const std::complex<dtype> *pG = (element_gain && !(losfirst && j == 0ULL)) ? tx_element_gain.colptr(i) : nullptr;

        arma::uword O = j * n_links; // Slice offset
        for (arma::uword t = 0ULL; t < n_tx; ++t)
            for (arma::uword r = 0ULL; r < n_rx; ++r)
            {
                arma::uword R = t * n_rx + r;

                dtype dl = pPt[t] + path_length_local + pPr[r];
                p_coeff[O + R] = qd_path_phase(qd_jones(pVr[r], pHr[r], pVt[t], pHt[t], pM), dl, wave_number, wavelength, path_amplitude);
                if (pG != nullptr)
                    p_coeff[O + R] *= pG[t];

                dl = absolute ? dl : dl - dist_rx_tx;
                p_delays[O + R] = dl * rC;
            }
    }

    // Set the true LOS path as the first path
    if (losfirst && true_los_path != 0ULL)
    {
        // Coefficients
        std::complex<dtype> *ptr = different_output_size ? C.slice_memptr(true_los_path) : coeff.slice_memptr(true_los_path);
        std::memcpy((void *)p_coeff, ptr, n_links * sizeof(std::complex<dtype>));
        for (arma::uword i = 0ULL; i < n_links; ++i)
            ptr[i] = std::complex<dtype>(zero, zero);

        // Delays
        dtype *ptrD = different_output_size ? DL.slice_memptr(true_los_path) : delay.slice_memptr(true_los_path);
        std::vector<dtype> tmp(p_delays, p_delays + n_links);
        std::memcpy(p_delays, ptrD, n_links * sizeof(dtype));
        std::memcpy(ptrD, tmp.data(), n_links * sizeof(dtype));

        // Doppler weights
        if (rx_Doppler != nullptr)
            std::swap(rx_Doppler->at(0), rx_Doppler->at(true_los_path));
    }

    // Apply port weights; without different_output_size the data is in the outputs and the port weights run
    // in place
    if (rx_array.port_weights.n_elem != 0ULL || tx_array.port_weights.n_elem != 0ULL)
    {
        // Port-weight powers abs(cpl)^2, each column (port) normalized to sum 1
        std::vector<dtype> rx_cpl(n_rx * n_rx_ports), tx_cpl(n_tx * n_tx_ports);
        std::vector<std::complex<dtype>> temp;
        qd_power_mat(n_rx, n_rx_ports, rx_cpl.data(), true, rx_array.port_weights.memptr());
        qd_power_mat(n_tx, n_tx_ports, tx_cpl.data(), true, tx_array.port_weights.memptr());

        // With Tx element gains, the delays of a port are weighted by the element powers of the path in the slot: the
        // path of each output slot (the added LOS slot holds the LOS path found among the inputs, if any)
        std::vector<dtype> tx_cpl_j(element_gain ? n_tx * n_tx_ports : 0);
        std::vector<long long> slot_path(element_gain ? n_out : 0);
        for (arma::uword j = 0ULL; j < slot_path.size(); ++j)
            slot_path[j] = (losfirst && j == 0ULL) ? -1LL : (long long)(losfirst ? j - 1ULL : j);
        if (element_gain && losfirst && true_los_path != 0ULL)
            slot_path[0] = slot_path[true_los_path], slot_path[true_los_path] = -1LL;

        for (arma::uword j = 0ULL; j < n_out; ++j)
        {
            const arma::uword o = j * n_links; // Slice offset
            const dtype *tx_pw = tx_cpl.data();
            if (element_gain && tx_array.port_weights.n_elem != 0ULL && slot_path[j] >= 0)
            {
                qd_tx_gain_port_powers(tx_element_gain.colptr((arma::uword)slot_path[j]), n_tx, n_tx_ports,
                                       tx_array.port_weights.memptr(), tx_cpl.data(), tx_cpl_j.data());
                tx_pw = tx_cpl_j.data();
            }
            qd_port_weights_apply_slot(rx_array.port_weights.memptr(), tx_array.port_weights.memptr(),
                                       rx_cpl.data(), tx_pw, n_rx, n_rx_ports, n_tx, n_tx_ports,
                                       &p_coeff[o], &p_delays[o],
                                       different_output_size ? coeff.slice_memptr(j) : &p_coeff[o],
                                       different_output_size ? delay.slice_memptr(j) : &p_delays[o], temp);
        }
    }
}

template void quadriga_lib::get_channels_planar(const quadriga_lib::arrayant<float> &tx_array, const quadriga_lib::arrayant<float> &rx_array,
                                                const double_mat &tx_pos, const double_mat &tx_orientation,
                                                const double_mat &rx_pos, const double_mat &rx_orientation,
                                                const arma::Col<float> &aod, const arma::Col<float> &eod, const arma::Col<float> &aoa, const arma::Col<float> &eoa,
                                                const arma::Col<float> &path_gain, const arma::Col<float> &path_length, const arma::Mat<float> &polmat,
                                                arma::Cube<std::complex<float>> &coeff, arma::Cube<float> &delay,
                                                double center_freq, const flag_list &flags, const arma::Mat<std::complex<float>> &tx_element_gain,
                                                arma::Col<float> *rx_Doppler, int use_kernel);

template void quadriga_lib::get_channels_planar(const quadriga_lib::arrayant<double> &tx_array, const quadriga_lib::arrayant<double> &rx_array,
                                                const double_mat &tx_pos, const double_mat &tx_orientation,
                                                const double_mat &rx_pos, const double_mat &rx_orientation,
                                                const arma::Col<double> &aod, const arma::Col<double> &eod, const arma::Col<double> &aoa, const arma::Col<double> &eoa,
                                                const arma::Col<double> &path_gain, const arma::Col<double> &path_length, const arma::Mat<double> &polmat,
                                                arma::Cube<std::complex<double>> &coeff, arma::Cube<double> &delay,
                                                double center_freq, const flag_list &flags, const arma::Mat<std::complex<double>> &tx_element_gain,
                                                arma::Col<double> *rx_Doppler, int use_kernel);


template <typename dtype>
void quadriga_lib::get_channels_planar(const quadriga_lib::arrayant<dtype> &tx_array, const quadriga_lib::arrayant<dtype> &rx_array,
                                       const double_mat &tx_pos_in, const double_mat &tx_orientation_in,
                                       const double_mat &rx_pos_in, const double_mat &rx_orientation_in,
                                       const std::vector<arma::Col<dtype>> &aod, const std::vector<arma::Col<dtype>> &eod,
                                       const std::vector<arma::Col<dtype>> &aoa, const std::vector<arma::Col<dtype>> &eoa,
                                       const std::vector<arma::Col<dtype>> &path_gain, const std::vector<arma::Col<dtype>> &path_length,
                                       const std::vector<arma::Mat<dtype>> &polmat,
                                       std::vector<arma::Cube<std::complex<dtype>>> &coeff,
                                       std::vector<arma::Cube<dtype>> &delay,
                                       double center_freq_in, const flag_list &flags, const arma::Mat<std::complex<dtype>> &tx_element_gain,
                                       std::vector<arma::Col<dtype>> *rx_Doppler,
                                       int use_kernel)
{
    const arma::Mat<dtype> tx_pos = tx_pos_in.view<dtype>(true);
    const arma::Mat<dtype> tx_orientation = tx_orientation_in.view<dtype>(true);
    const arma::Mat<dtype> rx_pos = rx_pos_in.view<dtype>(true);
    const arma::Mat<dtype> rx_orientation = rx_orientation_in.view<dtype>(true);
    const dtype center_freq = qd_phase_center_freq<dtype>(center_freq_in);
    const size_t n_snap = aod.size();
    if (eod.size() != n_snap || aoa.size() != n_snap || eoa.size() != n_snap ||
        path_gain.size() != n_snap || path_length.size() != n_snap || polmat.size() != n_snap)
        throw std::invalid_argument("Inputs 'aod', 'eod', 'aoa', 'eoa', 'path_gain', 'path_length' and 'polmat' must have the same length.");
    flags.check({"absolute", "losfirst"});

    const bool parallel = qd_channels_vec_check(tx_array, rx_array, tx_pos, tx_orientation, rx_pos, rx_orientation, n_snap, [&](size_t s)
                                                { return aod[s].n_elem; }, use_kernel);

    // Resizing keeps the existing entries, which the single call writes in place if they have the output size
    if (delay.size() != n_snap)
        delay.resize(n_snap);
    if (rx_Doppler != nullptr && rx_Doppler->size() != n_snap)
        rx_Doppler->resize(n_snap);

    qd_channels_snapshot_loop<dtype>(n_snap, parallel, coeff,
                                     [&](size_t s, arma::Cube<std::complex<dtype>> &c)
                                     {
                                         auto col = [s](const arma::Mat<dtype> &m)
                                         { return qd_channels_vec_col(m, s); };
                                         quadriga_lib::get_channels_planar<dtype>(tx_array, rx_array, col(tx_pos), col(tx_orientation), col(rx_pos), col(rx_orientation),
                                                                                  aod[s], eod[s], aoa[s], eoa[s], path_gain[s], path_length[s], polmat[s],
                                                                                  c, delay[s], center_freq, flags, tx_element_gain,
                                                                                  rx_Doppler ? &rx_Doppler->at(s) : nullptr, use_kernel);
                                     });
}

template void quadriga_lib::get_channels_planar(const quadriga_lib::arrayant<float> &tx_array, const quadriga_lib::arrayant<float> &rx_array,
                                                const double_mat &tx_pos, const double_mat &tx_orientation,
                                                const double_mat &rx_pos, const double_mat &rx_orientation,
                                                const std::vector<arma::Col<float>> &aod, const std::vector<arma::Col<float>> &eod,
                                                const std::vector<arma::Col<float>> &aoa, const std::vector<arma::Col<float>> &eoa,
                                                const std::vector<arma::Col<float>> &path_gain, const std::vector<arma::Col<float>> &path_length,
                                                const std::vector<arma::Mat<float>> &polmat,
                                                std::vector<arma::Cube<std::complex<float>>> &coeff,
                                                std::vector<arma::Cube<float>> &delay,
                                                double center_freq, const flag_list &flags, const arma::Mat<std::complex<float>> &tx_element_gain,
                                                std::vector<arma::Col<float>> *rx_Doppler,
                                                int use_kernel);

template void quadriga_lib::get_channels_planar(const quadriga_lib::arrayant<double> &tx_array, const quadriga_lib::arrayant<double> &rx_array,
                                                const double_mat &tx_pos, const double_mat &tx_orientation,
                                                const double_mat &rx_pos, const double_mat &rx_orientation,
                                                const std::vector<arma::Col<double>> &aod, const std::vector<arma::Col<double>> &eod,
                                                const std::vector<arma::Col<double>> &aoa, const std::vector<arma::Col<double>> &eoa,
                                                const std::vector<arma::Col<double>> &path_gain, const std::vector<arma::Col<double>> &path_length,
                                                const std::vector<arma::Mat<double>> &polmat,
                                                std::vector<arma::Cube<std::complex<double>>> &coeff,
                                                std::vector<arma::Cube<double>> &delay,
                                                double center_freq, const flag_list &flags, const arma::Mat<std::complex<double>> &tx_element_gain,
                                                std::vector<arma::Col<double>> *rx_Doppler,
                                                int use_kernel);
