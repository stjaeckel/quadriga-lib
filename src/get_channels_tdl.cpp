// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_generators.hpp"
#include "qd_helpers_channel.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# get_channels_tdl
Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile

- The tapped delay line (TDL) models of 3GPP TR 38.901 clause 7.7.2 for link-level simulations: fixed taps with
  delays and powers, without antenna arrays. Each tap is one path with its own fading for every pair of Tx and Rx
  ports; the LOS path of TDL-D and TDL-E is the first one, if it is not removed
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), beams
  (spatial filter of 7.7.4), delay window, power normalization; rows without power are removed. Then the fading of
  each path, port pair and realization is a sum of waves with the classical Doppler spectrum, optionally correlated
  between the port pairs (7.7.5.2)
- Also the NTN-TDL models of TR 38.811 clause 6.9.2 for satellite links, and the fixed test profiles of TS 38.101-4,
  TS 36.101 and TS 38.101-5 (e.g. TDLA30, EPA, NTN-TDLA100) with their delays and powers as printed
- Clause, equation and table numbers without a document are those of TR 38.901

## Declaration:
```
std::vector<channel<double>> quadriga_lib::get_channels_tdl(
    const std::string &model,
    arma::uword n_tx = 1,
    arma::uword n_rx = 1,
    double center_freq = 3.5e9,
    arma::uword n_drop = 1,
    arma::sword seed = -1,
    const flag_list &flags = {},
    const double_list &ds_kf = {},
    const double_list &time_grid = {},
    const double_list &doppler = {},
    const arma::cx_cube &corr = arma::cx_cube(),
    const arma::cx_mat &los_matrix = arma::cx_mat(),
    const double_list &tx_beam_deg = {},
    const double_list &rx_beam_deg = {},
    const double_list &beam_dir_deg = {},
    const double_list &window = {},
    arma::uword n_sin = 32);
```

## Inputs:
- **`model`** — `"TDL-A"` to `"TDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-TDL-A"` to `"NTN-TDL-D"` of
  TR 38.811 (C and D have a LOS path), or a fixed profile (Notes): `"TDLA30"`, `"TDLB100"`, `"TDLC300"`, `"TDLC60"`,
  `"TDLD30"`, `"TDLA10"`, `"TDLD10"` of TS 38.101-4 (TDLD30 and TDLD10 have a LOS path), `"EPA"`, `"EVA"`, `"ETU"` of
  TS 36.101, `"NTN-TDLA100"`, `"NTN-TDLC5"` of TS 38.101-5 (NTN-TDLC5 has a LOS path)
- **`n_tx`**, **`n_rx`** *(optional)* — Number of Tx (BS) and Rx (UT) ports, >= 1
- **`center_freq`** *(optional)* — Center frequency in Hz, > 0, only stored in the channels; the TR models are meant for
  0.5 to 100 GHz (not checked) with a bandwidth of up to 2 GHz
- **`n_drop`** *(optional)* — Number of independent realizations, >= 1
- **`seed`** *(optional)* — Seed of the random numbers, >= 0; -1: drawn from the system random device; realization i
  does not depend on `n_drop`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"uplink"`: return the uplink (Notes); all inputs, also `n_tx`, `n_rx`, `corr` and `los_matrix`, still describe
    the downlink
  - `"raw"`: the table powers after the K-factor, also after the beams and the window; without it, the path powers
    sum to 1, LOS included
- **`ds_kf`** *(optional)* — `{ds, kf_dB}`: RMS delay spread in s, > 0 and at most 1e-4 (100 µs), default 100 ns;
  K-factor in dB, the LOS power over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default
  the model value (TDL-D 8.98, TDL-E 9.27, NTN-TDL-C 10.0, NTN-TDL-D 7.0 dB; the K-factors in the notes of the TR
  tables, e.g. 13.3 dB for TDL-D, describe the first tap only); -Inf removes the LOS path (not with
  `"raw"`), Inf leaves only the LOS path; NaN or missing: default; not for the fixed profiles
- **`time_grid`** *(optional)* — Time steps; omitted = one snapshot; `{observation_time, update_interval}`:
  - `observation_time`: duration in s, >= 0; snapshots every `update_interval` from 0 to at most this time
  - `update_interval`: time between snapshots in s, > 0; default: 1 ms
- **`doppler`** *(optional)* — Doppler shifts in Hz; `{max_doppler, doppler_shift}`:
  - `max_doppler`: maximum Doppler shift $f_\mathrm{D} = v f_c / c$ of a UT moving at $v$, >= 0: the fading paths have
    the classical spectrum within $\pm f_\mathrm{D}$, the LOS path the shift $0.7 f_\mathrm{D}$; default: 0 (static
    fading)
  - `doppler_shift`: shift $f_\mathrm{s}$ of all paths, the LOS included, e.g. of a satellite (Notes) or a frequency
    offset; a negative value lowers the frequency; default: 0
- **`corr`** *(optional)* — Spatial correlation of the fading part (Notes), `[n_pair, n_pair, 1]` for all paths or
  `[n_pair, n_pair, n_path]` per path of the returned channel, `n_pair = n_rx · n_tx`, n_tx = BS ports, as `bs_ports` of
  [[spatial_correlation]]: $R(a, b) = \mathrm{E}[h_a h_b^*]$ of the port pairs a = `i_rx + n_rx · i_tx` (0-based);
  Hermitian and positive semidefinite, e.g. from [[spatial_correlation]] or the output `corr` of [[get_channels_cdl]];
  the slice of the LOS path is not used and may be zero; omitted = independent
- **`los_matrix`** *(optional)* — LOS coefficients of the port pairs, `[n_rx, n_tx]`, models with a LOS path only;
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

## Returns:
- One [[channel]] per realization, `[n_drop]`, named `"TDL-A_0"`, `"TDL-A_1"`, … (`"TDLA30_0"`, … for TDLA30):
  - `coeff` per snapshot `[n_rx, n_tx, n_path]` (uplink `[n_tx, n_rx, n_path]`) and `delay` `[1, 1, n_path]`
  - `path_gain` `[n_path]`: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `[3, 1]` (zeros) and `center_freq`; no angles, polarization or orientations

## Example:
```
// TDL-B, 300 ns, 2 x 2 ports, 10 realizations, f_D = 100 Hz over 100 ms
auto chan = quadriga_lib::get_channels_tdl("TDL-B", 2, 2, 3.5e9, 10, 1, {}, {300e-9}, {0.1, 1e-3},
                                           {100.0});

// TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
auto c2 = quadriga_lib::get_channels_tdl("TDL-D", 1, 2, 3.5e9, 1, 1, {}, {100e-9, 12.0}, {}, {}, {}, {},
                                         {60.0, 30.0});

// TDLD30 of TS 38.101-4 with its 2 x 2 LOS matrix, f_D = 75 Hz over 100 ms
const arma::cx_mat H = {{1.0, arma::cx_double(0.0, 1.0)}, {1.0, arma::cx_double(0.0, -1.0)}};
auto c3 = quadriga_lib::get_channels_tdl("TDLD30", 2, 2, 28e9, 1, 1, {}, {}, {0.1, 1e-3}, {75.0}, {}, H);

// NTN-TDL-A at 2 GHz: LEO satellite at 600 km seen at 50 degrees (Notes), UT at 3 km/h (f_D = 5.56 Hz)
auto c4 = quadriga_lib::get_channels_tdl("NTN-TDL-A", 1, 2, 2e9, 1, 1, {}, {50e-9}, {1e-3, 1e-5},
                                         {5.56, 29.6e3});
```

## Notes:
- **Fading** (7.7.2), with $N$ = `n_sin` and the path power $P$:
  - A fading path of a port pair is
    $\sqrt{P / N} \sum_k \exp(j (2\pi f_\mathrm{D} t \cos(2\pi (k + u) / N) + \varphi_k))$, with $u$ in [0, 1) and the
    phases $\varphi_k$ drawn anew for each path, port pair and realization, so they are uncorrelated without `corr`;
    averaged over realizations, the autocorrelation is $J_0(2\pi f_\mathrm{D} \tau)$
  - The LOS path is $\sqrt{P}$ times `los_matrix` times $\exp(j (2\pi \cdot 0.7 f_\mathrm{D} t + \varphi))$, with one
    random phase $\varphi$ per realization for all port pairs
  - Every coefficient is then multiplied by $\exp(j 2\pi f_\mathrm{s} t)$
- **Spatial correlation**: with `corr`, the vector of the port pairs of each fading path is multiplied by the
  Hermitian root $L$ of $R$ ($L L^H = R$); the LOS path is not changed
  - A diagonal other than 1 also sets the power of the port pairs, e.g. the array gains of a `corr` from
    [[get_channels_cdl]]
  - R must be Hermitian within 1e-6 times its largest diagonal value; eigenvalues down to -1e-3 times that value,
    e.g. of the TS matrices printed with 4 digits, are set to 0
  - A complex matrix `R` `[n, n]` is passed as `arma::cx_cube(R.memptr(), n, n, 1)`
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB).
  Beams together with a `corr` from [[get_channels_cdl]] count the arrays twice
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
  Annex B.2.1, with the delays and powers as printed (without the flag `"raw"`, the powers are scaled to sum 1); `ds_kf` and
  the beams are errors, all other inputs work
  - A test case such as TDLA30-10, EVA70 or NTN-TDLA100-200 adds `max_doppler` in Hz: 10, 70 or 200
  - TS 38.101-4 derived its profiles from TDL-A to TDL-D (delays rounded to 5 ns, 2 ns for TDLA10 and TDLD10; taps
    merged; powers rounded to 0.1 dB), so TDLA30 has 12 taps, where `"TDL-A"` with `ds_kf` = 30 ns has 23 at other
    delays
  - TS 38.101-5 derived NTN-TDLA100 and NTN-TDLC5 from NTN-TDL-A and NTN-TDL-C in the same way (delays rounded to
    5 ns); NTN-TDLC5 corresponds to NTN-TDL-C with K = 8.07 dB (8.05 dB in TS 38.101-5), not its default 10 dB
  - The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is a LOS path and a fading path at delay 0; the
    TS give no LOS Doppler shift, so the $0.7 f_\mathrm{D}$ of TR 38.901 is used
  - TS 38.101-4 and TS 38.101-5 take the LOS matrix from their static channel, in TS 38.101-4 [1 j; 1 −j] for 2 x 2
    ports (Example); for more ports, reorder the TS matrix to the port order of `corr` (polarization fastest, see
    [[spatial_correlation]])
- **Uplink**: the transposed downlink (the same realization with the same seed, the same Doppler shift)

## See also:
- [[channel]] (the returned objects)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[get_channels_cdl]] (the CDL models with antenna arrays)
- [[spatial_correlation]] (the correlation matrices of TS 36.101 and TS 38.101-4 for `corr`)
- [[channel_reverse]] (the uplink)
MD!*/


std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_tdl(const std::string &model, arma::uword n_tx, arma::uword n_rx,
                                                                         double center_freq, arma::uword n_drop, arma::sword seed,
                                                                         const flag_list &flags, const double_list &ds_kf,
                                                                         const double_list &time_grid, const double_list &doppler,
                                                                         const arma::cx_cube &corr, const arma::cx_mat &los_matrix,
                                                                         const double_list &tx_beam_deg, const double_list &rx_beam_deg,
                                                                         const double_list &beam_dir_deg, const double_list &window,
                                                                         arma::uword n_sin)
{
    flags.check({"uplink", "raw"});
    const bool uplink = flags.has("uplink"), normalize = !flags.has("raw");
    if (n_tx == 0)
        throw std::invalid_argument("Input 'n_tx' must be at least 1.");
    if (n_rx == 0)
        throw std::invalid_argument("Input 'n_rx' must be at least 1.");
    if (!std::isfinite(center_freq) || center_freq <= 0.0)
        throw std::invalid_argument("Input 'center_freq' must be finite and > 0.");
    if (n_drop == 0)
        throw std::invalid_argument("Input 'n_drop' must be at least 1.");
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= 0, or -1 for the system random device.");
    const arma::vec times = qd_time_grid(time_grid.vec());
    const arma::vec &dop = doppler.vec();
    if (dop.n_elem > 2)
        throw std::invalid_argument("Input 'doppler' must have at most 2 entries: [max_doppler, doppler_shift].");
    const double max_doppler = dop.n_elem > 0 ? dop[0] : 0.0, doppler_shift = dop.n_elem > 1 ? dop[1] : 0.0;
    if (!std::isfinite(max_doppler) || max_doppler < 0.0 || !std::isfinite(doppler_shift))
        throw std::invalid_argument("Input 'doppler' must hold a finite max_doppler >= 0 and a finite doppler_shift.");
    if (n_sin == 0)
        throw std::invalid_argument("Input 'n_sin' must be at least 1.");

    const qd_link_level_table t = qd_link_level_get_table(model, true, ds_kf.vec(), tx_beam_deg.vec(), rx_beam_deg.vec(),
                                                          beam_dir_deg.vec(), {}, {}, window.vec(), normalize, false, false);
    if (los_matrix.n_elem != 0)
    {
        if (!t.los_model)
            throw std::invalid_argument("Input 'los_matrix' must be empty for '" + model + "', which has no LOS path.");
        if (los_matrix.n_rows != n_rx || los_matrix.n_cols != n_tx)
            throw std::invalid_argument("Input 'los_matrix' must be empty or of size [n_rx, n_tx].");
        if (!los_matrix.is_finite())
            throw std::invalid_argument("Input 'los_matrix' must hold finite values.");
    }

    const double pi = arma::datum::pi;
    const arma::uword n_path = t.power.n_elem, n_pair = n_rx * n_tx, n_snap = times.n_elem > 0 ? times.n_elem : 1;
    const arma::vec T = times.n_elem > 0 ? times : arma::vec{0.0};

    // Spatial correlation (7.7.5.2): the Hermitian root L of each slice, L L^H = R, for the fading paths; the slice of
    // the LOS path is only checked
    std::vector<arma::cx_mat> L_corr; // Empty: independent fading; else one root for all paths or one per path
    if (corr.n_elem != 0)
    {
        if (corr.n_rows != n_pair || corr.n_cols != n_pair || (corr.n_slices != 1 && corr.n_slices != n_path))
        {
            const std::string n = std::to_string(n_pair);
            throw std::invalid_argument("Input 'corr' must be empty or of size [" + n + ", " + n + ", 1] or [" + n + ", " + n +
                                        ", " + std::to_string(n_path) + "] (port pairs, paths).");
        }
        for (arma::uword s = 0; s < corr.n_slices; ++s)
        {
            const bool los = corr.n_slices == n_path && t.type[s] == 0;
            const std::string input = corr.n_slices > 1 ? "Entry " + std::to_string(s) + ": Input 'corr'" : "Input 'corr'";
            arma::cx_mat L = qd_hermitian_root(corr.slice_memptr(s), n_pair, input, los);
            L_corr.push_back(los ? arma::cx_mat() : L);
        }
    }

    // Random numbers: one seed per realization (the raw outputs of one generator in order, so that realization i does
    // not depend on n_drop); per realization, the LOS phase first, then one seed per row of the printed table, so that
    // a tap keeps its fading when the beams or the window remove other rows. Each path of a realization has its own
    // generator, so the result does not depend on the number of threads
    std::mt19937_64 rng0 = qd_rng(seed);
    std::vector<double> los_phase(n_drop);
    std::vector<arma::sword> path_seed(n_drop * n_path), row_seed(t.row.max() + 1);
    for (arma::uword r = 0; r < n_drop; ++r)
    {
        std::mt19937_64 rng = qd_rng((arma::sword)(rng0() & 0x7FFFFFFFFFFFFFFFULL));
        los_phase[r] = 2.0 * pi * qd_rng_uniform(rng) - pi;
        for (auto &s : row_seed)
            s = (arma::sword)(rng() & 0x7FFFFFFFFFFFFFFFULL);
        for (arma::uword p = 0; p < n_path; ++p)
            path_seed[r * n_path + p] = row_seed[t.row[p]];
    }
    const arma::cx_mat L = los_matrix.n_elem == 0 ? arma::cx_mat(n_rx, n_tx, arma::fill::ones) : los_matrix;

    std::vector<channel<double>> out(n_drop);
    for (auto &c : out)
    {
        c.center_freq = {center_freq};
        c.tx_pos.zeros(3, 1), c.rx_pos.zeros(3, 1);
        c.coeff.assign(n_snap, arma::cx_cube(n_rx, n_tx, n_path, arma::fill::none));
        c.delay.assign(n_snap, arma::cube(t.delay.memptr(), 1, 1, n_path));
        c.path_gain.assign(n_snap, t.power);
    }

    // Coefficients per realization and path (7.7.2): a fading path is a sum of n_sin waves per port pair with the
    // angles 2 pi (k + u) / N and random phases; the LOS path rotates with 0.7 f_D and the random phase of the
    // realization; every coefficient is multiplied by exp(j 2 pi f_s t). With corr, the vector of the port pairs of a
    // fading path is multiplied by L at each snapshot. Not the sos_* generators: all their processes of one call share
    // the frequencies and stay correlated over long records. In parallel from 1e4 wave samples or products by L
    // (measured: about 27 ns per sample on one thread, 32 threads 10 to 20 times faster from about 3000 samples)
    const double w_s = 2.0 * pi * doppler_shift, w_los = 2.0 * pi * 0.7 * max_doppler;
    const double work = (double)n_drop * (double)n_path * (double)n_pair * (double)n_snap *
                        ((double)n_sin + (L_corr.empty() ? 0.0 : (double)n_pair));
    qd_batch_loop(n_drop * n_path, n_drop * n_path > 1 && work >= 1.0e4, nullptr, [&](size_t k)
    {
        const arma::uword r = k / n_path, p = k % n_path;
        std::vector<arma::cx_cube> &coeff = out[r].coeff;
        if (t.type[p] == 0) // LOS
        {
            const double a = std::sqrt(t.power[p]);
            for (arma::uword s = 0; s < n_snap; ++s)
            {
                const std::complex<double> c = std::polar(a, (w_los + w_s) * T[s] + los_phase[r]);
                std::complex<double> *x = coeff[s].slice_memptr(p);
                for (arma::uword q = 0; q < n_pair; ++q)
                    x[q] = c * L[q];
            }
            return;
        }
        const double a = std::sqrt(t.power[p] / (double)n_sin);
        std::mt19937_64 rng = qd_rng(path_seed[k]);
        std::vector<double> w(n_sin), phi(n_sin);
        for (arma::uword q = 0; q < n_pair; ++q)
        {
            const double u = qd_rng_uniform(rng);
            for (arma::uword i = 0; i < n_sin; ++i)
            {
                w[i] = 2.0 * pi * max_doppler * std::cos(2.0 * pi * ((double)i + u) / (double)n_sin) + w_s;
                phi[i] = 2.0 * pi * qd_rng_uniform(rng) - pi;
            }
            for (arma::uword s = 0; s < n_snap; ++s)
            {
                std::complex<double> h = 0.0;
                for (arma::uword i = 0; i < n_sin; ++i)
                    h += std::polar(1.0, w[i] * T[s] + phi[i]);
                coeff[s].slice_memptr(p)[q] = a * h;
            }
        }
        if (L_corr.empty())
            return;
        const arma::cx_mat &Lp = L_corr[L_corr.size() == 1 ? 0 : p];
        std::vector<std::complex<double>> h(n_pair);
        for (arma::uword s = 0; s < n_snap; ++s) // x = L h
        {
            std::complex<double> *x = coeff[s].slice_memptr(p);
            std::copy(x, x + n_pair, h.begin());
            std::fill(x, x + n_pair, std::complex<double>(0.0));
            for (arma::uword b = 0; b < n_pair; ++b)
            {
                const std::complex<double> *l = Lp.colptr(b);
                for (arma::uword a = 0; a < n_pair; ++a)
                    x[a] += qd_cmul(l[a], h[b]);
            }
        }
    });

    for (arma::uword i = 0; i < n_drop; ++i)
    {
        if (uplink)
            channel_reverse(out[i]);
        out[i].name = model + "_" + std::to_string(i); // After the reversal, which swaps the two parts of a name
    }
    return out;
}
