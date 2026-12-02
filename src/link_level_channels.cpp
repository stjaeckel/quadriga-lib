// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Link-level channel models of TR 38.901 clause 7.7 (CDL and TDL): model tables and the table of a call

#include "quadriga_tools.hpp"
#include "qd_helpers_channel.hpp"

#include <cmath>
#include <complex>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

// ---- Model tables of TR 38.901 v19.5.0 ----
// Each row: normalized delay, power in [dB], AOD, AOA, ZOD, ZOA in [deg]. The TDL tables 7.7.2-1 to 7.7.2-5 have the
// same rows (delays, powers, LOS row) as the CDL tables, except the last delay of TDL-E (see qd_link_level_get_table).

// Table 7.7.1-1, CDL-A
static const double qd_cdl_a[23][6] = {
    {0, -13.4, -178.1, 51.3, 50.2, 125.4},
    {0.3819, 0, -4.2, -152.7, 93.2, 91.3},
    {0.4025, -2.2, -4.2, -152.7, 93.2, 91.3},
    {0.5868, -4, -4.2, -152.7, 93.2, 91.3},
    {0.461, -6, 90.2, 76.6, 122, 94},
    {0.5375, -8.2, 90.2, 76.6, 122, 94},
    {0.6708, -9.9, 90.2, 76.6, 122, 94},
    {0.575, -10.5, 121.5, -1.8, 150.2, 47.1},
    {0.7618, -7.5, -81.7, -41.9, 55.2, 56},
    {1.5375, -15.9, 158.4, 94.2, 26.4, 30.1},
    {1.8978, -6.6, -83, 51.9, 126.4, 58.8},
    {2.2242, -16.7, 134.8, -115.9, 171.6, 26},
    {2.1718, -12.4, -153, 26.6, 151.4, 49.2},
    {2.4942, -15.2, -172, 76.6, 157.2, 143.1},
    {2.5119, -10.8, -129.9, -7, 47.2, 117.4},
    {3.0582, -11.3, -136, -23, 40.4, 122.7},
    {4.081, -12.7, 165.4, -47.2, 43.3, 123.2},
    {4.4579, -16.2, 148.4, 110.4, 161.8, 32.6},
    {4.5695, -18.3, 132.7, 144.5, 10.8, 27.2},
    {4.7966, -18.9, -118.6, 155.3, 16.7, 15.2},
    {5.0066, -16.6, -154.1, 102, 171.7, 146},
    {5.3043, -19.9, 126.5, -151.8, 22.7, 150.7},
    {9.6586, -29.7, -56.2, 55.2, 144.9, 156.1},
};

// Table 7.7.1-2, CDL-B
static const double qd_cdl_b[23][6] = {
    {0, 0, 9.3, -173.3, 105.8, 78.9},
    {0.1072, -2.2, 9.3, -173.3, 105.8, 78.9},
    {0.2155, -4, 9.3, -173.3, 105.8, 78.9},
    {0.2095, -3.2, -34.1, 125.5, 115.3, 63.3},
    {0.287, -9.8, -65.4, -88, 119.3, 59.9},
    {0.2986, -1.2, -11.4, 155.1, 103.2, 67.5},
    {0.3752, -3.4, -11.4, 155.1, 103.2, 67.5},
    {0.5055, -5.2, -11.4, 155.1, 103.2, 67.5},
    {0.3681, -7.6, -67.2, -89.8, 118.2, 82.6},
    {0.3697, -3, 52.5, 132.1, 102, 66.3},
    {0.57, -8.9, -72, -83.6, 100.4, 61.6},
    {0.5283, -9, 74.3, 95.3, 98.3, 58},
    {1.1021, -4.8, -52.2, 103.7, 103.4, 78.2},
    {1.2756, -5.7, -50.5, -87.8, 102.5, 82},
    {1.5474, -7.5, 61.4, -92.5, 101.4, 62.4},
    {1.7842, -1.9, 30.6, -139.1, 103, 78},
    {2.0169, -7.6, -72.5, -90.6, 100, 60.9},
    {2.8294, -12.2, -90.6, 58.6, 115.2, 82.9},
    {3.0219, -9.8, -77.6, -79, 100.5, 60.8},
    {3.6187, -11.4, -82.6, 65.8, 119.6, 57.3},
    {4.1067, -14.9, -103.6, 52.7, 118.7, 59.9},
    {4.279, -9.2, 75.6, 88.7, 117.8, 60.1},
    {4.7834, -11.3, -77.6, -60.4, 115.7, 62.3},
};

// Table 7.7.1-3, CDL-C
static const double qd_cdl_c[24][6] = {
    {0, -4.4, -46.6, -101, 97.2, 87.6},
    {0.2099, -1.2, -22.8, 120, 98.6, 72.1},
    {0.2219, -3.5, -22.8, 120, 98.6, 72.1},
    {0.2329, -5.2, -22.8, 120, 98.6, 72.1},
    {0.2176, -2.5, -40.7, -127.5, 100.6, 70.1},
    {0.6366, 0, 0.3, 170.4, 99.2, 75.3},
    {0.6448, -2.2, 0.3, 170.4, 99.2, 75.3},
    {0.656, -3.9, 0.3, 170.4, 99.2, 75.3},
    {0.6584, -7.4, 73.1, 55.4, 105.2, 67.4},
    {0.7935, -7.1, -64.5, 66.5, 95.3, 63.8},
    {0.8213, -10.7, 80.2, -48.1, 106.1, 71.4},
    {0.9336, -11.1, -97.1, 46.9, 93.5, 60.5},
    {1.2285, -5.1, -55.3, 68.1, 103.7, 90.6},
    {1.3083, -6.8, -64.3, -68.7, 104.2, 60.1},
    {2.1704, -8.7, -78.5, 81.5, 93, 61},
    {2.7105, -13.2, 102.7, 30.7, 104.2, 100.7},
    {4.2589, -13.9, 99.2, -16.4, 94.9, 62.3},
    {4.6003, -13.9, 88.8, 3.8, 93.1, 66.7},
    {5.4902, -15.8, -101.9, -13.7, 92.2, 52.9},
    {5.6077, -17.1, 92.2, 9.7, 106.7, 61.8},
    {6.3065, -16, 93.3, 5.6, 93, 51.9},
    {6.6374, -15.7, 106.6, 0.7, 92.9, 61.7},
    {7.0427, -21.6, 119.5, -21.9, 105.2, 58},
    {8.6523, -22.8, -123.8, 33.6, 107.8, 57},
};

// Table 7.7.1-4, CDL-D (row 0: LOS)
static const double qd_cdl_d[14][6] = {
    {0, -0.2, 0, -180, 98.5, 81.5},
    {0, -13.5, 0, -180, 98.5, 81.5},
    {0.035, -18.8, 89.2, 89.2, 85.5, 86.9},
    {0.612, -21, 89.2, 89.2, 85.5, 86.9},
    {1.363, -22.8, 89.2, 89.2, 85.5, 86.9},
    {1.405, -17.9, 13, 163, 97.5, 79.4},
    {1.804, -20.1, 13, 163, 97.5, 79.4},
    {2.596, -21.9, 13, 163, 97.5, 79.4},
    {1.775, -22.9, 34.6, -137, 98.5, 78.2},
    {4.042, -27.8, -64.5, 74.5, 88.4, 73.6},
    {7.937, -23.6, -32.9, 127.7, 91.3, 78.3},
    {9.424, -24.8, 52.6, -119.6, 103.8, 87},
    {9.708, -30, -132.1, -9.1, 80.3, 70.6},
    {12.525, -27.7, 77.2, -83.8, 86.5, 72.9},
};

// Table 7.7.1-5, CDL-E (row 0: LOS)
static const double qd_cdl_e[15][6] = {
    {0, -0.03, 0, -180, 99.6, 80.4},
    {0, -22.03, 0, -180, 99.6, 80.4},
    {0.5133, -15.8, 57.5, 18.2, 104.2, 80.4},
    {0.544, -18.1, 57.5, 18.2, 104.2, 80.4},
    {0.563, -19.8, 57.5, 18.2, 104.2, 80.4},
    {0.544, -22.9, -20.1, 101.8, 99.4, 80.8},
    {0.7112, -22.4, 16.2, 112.9, 100.8, 86.3},
    {1.9092, -18.6, 9.3, -155.5, 98.8, 82.7},
    {1.9293, -20.8, 9.3, -155.5, 98.8, 82.7},
    {1.9589, -22.6, 9.3, -155.5, 98.8, 82.7},
    {2.6426, -22.3, 19, -143.3, 100.8, 82.9},
    {3.7136, -25.6, 32.7, -94.7, 96.4, 88},
    {5.4524, -20.2, 0.5, 147, 98.9, 81},
    {12.0034, -29.8, 55.9, -36.2, 95.6, 88.6},
    {20.6419, -29.2, 57.6, -26, 104.6, 78.3},
};

struct qd_ll_model
{
    char letter;
    const double (*row)[6];
    arma::uword n_row;
    bool los;        // Row 0 is the LOS path (specular component)
    double width[4]; // Cluster parameters c_ASD, c_ASA, c_ZSD, c_ZSA in [deg]
    double xpr_dB;   // Cluster XPR in [dB]
};

static const qd_ll_model qd_ll_models[5] = {
    {'A', qd_cdl_a, 23, false, {5.0, 11.0, 3.0, 3.0}, 10.0},
    {'B', qd_cdl_b, 23, false, {10.0, 22.0, 3.0, 7.0}, 8.0},
    {'C', qd_cdl_c, 24, false, {2.0, 15.0, 3.0, 7.0}, 7.0},
    {'D', qd_cdl_d, 14, true, {5.0, 8.0, 3.0, 3.0}, 11.0},
    {'E', qd_cdl_e, 15, true, {5.0, 11.0, 3.0, 7.0}, 8.0}};

// Widths {azimuth, elevation} in [deg] of a beam input; 0 = no beam
static inline void qd_ll_beam_widths(const arma::vec &b, const char *name, double &w_az, double &w_el)
{
    w_az = 0.0, w_el = 0.0;
    if (b.n_elem == 0)
        return;
    if (b.n_elem > 2 || !b.is_finite() || arma::any(b <= 0.0))
        throw std::invalid_argument("Input '" + std::string(name) + "' must be empty or hold 1 or 2 finite widths > 0 in [deg].");
    w_az = b[0], w_el = b[b.n_elem - 1];
}

// Copies a tuple input of at most 4 values to x, missing values as NaN; 'list' names the entries in the message
static inline void qd_ll_tuple4(const arma::vec &v, const char *name, const char *list, double x[4])
{
    if (v.n_elem > 4)
        throw std::invalid_argument("Input '" + std::string(name) + "' must have at most 4 entries: " + list + ".");
    for (arma::uword k = 0; k < 4; ++k)
        x[k] = k < v.n_elem ? v[k] : arma::datum::nan;
}

static inline std::string qd_ll_num(double x) // Number for error messages, 6 digits, independent of the locale
{
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << x;
    return s.str();
}

// Power-weighted mean phasor of the angles x * a [deg], normalised by the total power: its argument is the mean angle
// of Annex A.4, its magnitude r gives the angular spread of Annex A.3, sqrt(-2 ln r), in [rad]
static inline std::complex<double> qd_ll_phasor(const arma::vec &a, const arma::vec &p, double x)
{
    const double d = x * arma::datum::pi / 180.0;
    std::complex<double> z = 0.0;
    for (arma::uword i = 0; i < a.n_elem; ++i)
        z += p[i] * std::polar(1.0, d * a[i]);
    return z / arma::accu(p);
}

static inline double qd_ll_mean(const arma::vec &a, const arma::vec &p) // Annex A.4, [deg]
{
    return std::arg(qd_ll_phasor(a, p, 1.0)) * 180.0 / arma::datum::pi;
}

static inline double qd_ll_spread(const arma::vec &a, const arma::vec &p, double x) // Annex A.3 / eq. A-6, [deg]
{
    const double r = std::min(1.0, std::abs(qd_ll_phasor(a, p, x))); // r may pass 1 by rounding
    return std::sqrt(-2.0 * std::log(r)) * 180.0 / arma::datum::pi;
}

// Scale factor s of Annex A.5: the smallest x >= 0 with AS(x) = target (eq. A-6), for the centred angles d [deg].
// AS(x) is not monotonic, so a plain bisection may find a later crossing or none. Instead, x is sampled in steps of
// 0.002, and the first step that reaches the target is refined by bisection. The search ends at x = 60 (Table
// 7.7.5.1-1 needs up to 27.3, other K-factors more); then -1 is returned, with the largest spread found in as_max.
static inline double qd_ll_scale_factor(const arma::vec &d, const arma::vec &p, double target, double &as_max)
{
    as_max = 0.0;
    if (target == 0.0)
        return 0.0;
    const double step = 0.002;
    for (int i = 1; i <= 30000; ++i)
    {
        const double as = qd_ll_spread(d, p, i * step);
        as_max = std::max(as_max, as);
        if (as < target)
            continue;
        double lo = (i - 1) * step, hi = i * step;
        for (int j = 0; j < 60; ++j)
        {
            const double mid = 0.5 * (lo + hi);
            (qd_ll_spread(d, p, mid) < target ? lo : hi) = mid;
        }
        return hi;
    }
    return -1.0;
}

// Sets the power of the rows outside a beam to 0: each row direction (cluster angles in [deg], columns c_az and c_el
// of 'angles') is turned into the frame of the beam (heading = azimuth, tilt = -elevation, bank = 0), and the row is
// inside if both local angles are within half the widths (with a tolerance of 1e-9 rad), edges included (eq. 7.7-3)
// - An elevation beyond +-90 deg needs no fold: the frame of the folded direction differs by a 180 deg roll about the
//   beam axis, which maps the local angles (a, e) to (-a, -e), and the mask uses only their absolute values
static inline void qd_ll_beam_mask(const arma::mat &angles, arma::uword c_az, arma::uword c_el, double az, double el,
                                   double w_az, double w_el, arma::vec &power)
{
    const double d = arma::datum::pi / 180.0, tol = 1e-9;
    const double lim_az = 0.5 * w_az * d + tol, lim_el = 0.5 * w_el * d + tol; // 360 and 180 deg set no limit
    const double O[3] = {0.0, -el * d, az * d};
    double R[9]; // Columns: beam axes in the global frame
    qd_rotation_matrix(O, R);
    for (arma::uword i = 0; i < power.n_elem; ++i)
    {
        const double a = angles(i, c_az) * d, e = angles(i, c_el) * d;
        const double v[3] = {std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e)};
        const double x = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
        const double y = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
        const double z = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
        const double zc = z > 1.0 ? 1.0 : (z < -1.0 ? -1.0 : z); // z may pass +-1 by rounding
        const double la = std::atan2(y, x), le = std::asin(zc);
        if (std::abs(la) > lim_az || std::abs(le) > lim_el)
            power[i] = 0.0;
    }
}

qd_link_level_table qd_link_level_get_table(const std::string &model, bool tdl, const arma::vec &ds_kf,
                                            const arma::vec &tx_beam_deg, const arma::vec &rx_beam_deg,
                                            const arma::vec &beam_dir_deg, const arma::vec &spread_deg,
                                            const arma::vec &mean_deg, const arma::vec &window, bool normalize,
                                            bool keep_los, bool scale_rays)
{
    const double nan = arma::datum::nan, inf = arma::datum::inf;

    // Model
    const std::string prefix = tdl ? "TDL-" : "CDL-";
    const qd_ll_model *m = nullptr;
    std::string names;
    for (const qd_ll_model &x : qd_ll_models)
    {
        const std::string name = prefix + x.letter;
        m = model == name ? &x : m;
        names += (names.empty() ? "'" : ", '") + name + "'";
    }
    if (m == nullptr)
        throw std::invalid_argument("Input 'model' must be one of " + names + ".");

    // Beams act on TDL models only, angle scaling on CDL models only; the two never meet
    if (!tdl && (tx_beam_deg.n_elem != 0 || rx_beam_deg.n_elem != 0 || beam_dir_deg.n_elem != 0))
        throw std::logic_error("Beams apply to TDL models only.");
    if (tdl && (spread_deg.n_elem != 0 || mean_deg.n_elem != 0 || keep_los || scale_rays))
        throw std::logic_error("Angle scaling applies to CDL models only.");

    // ds_kf = {ds, kf_dB}; NaN or missing = model default
    if (ds_kf.n_elem > 2)
        throw std::invalid_argument("Input 'ds_kf' must have at most 2 entries: {ds, kf_dB}.");
    double ds = ds_kf.n_elem > 0 ? ds_kf[0] : nan;
    ds = std::isnan(ds) ? 100.0e-9 : ds;
    if (!std::isfinite(ds) || ds <= 0.0)
        throw std::invalid_argument("Input 'ds_kf' must hold a finite delay spread 'ds' > 0, or NaN.");
    const double kf_dB = ds_kf.n_elem > 1 ? ds_kf[1] : nan;
    if (!std::isnan(kf_dB) && !m->los)
        throw std::invalid_argument("Input 'ds_kf' must not set 'kf_dB' for '" + model + "', which has no LOS path.");

    // Angle inputs: spreads {ASD, ASA, ESD, ESA} and means {AOD, AOA, EOD, EOA} in [deg]; NaN or missing = not given
    double spread[4], mean[4];
    qd_ll_tuple4(spread_deg, "spread_deg", "{ASD, ASA, ESD, ESA}", spread);
    for (double x : spread)
        if (!std::isnan(x) && (!std::isfinite(x) || x < 0.0))
            throw std::invalid_argument("Input 'spread_deg' must hold finite values >= 0 in [deg], or NaN.");
    qd_ll_tuple4(mean_deg, "mean_deg", "{AOD, AOA, EOD, EOA}", mean);
    for (double x : mean)
        if (std::isinf(x))
            throw std::invalid_argument("Input 'mean_deg' must hold finite values in [deg], or NaN.");
    if (keep_los && !m->los)
        throw std::invalid_argument("Input 'keep_los' must be false for '" + model + "', which has no LOS path.");
    if (keep_los && !(std::isnan(mean[0]) && std::isnan(mean[1]) && std::isnan(mean[2]) && std::isnan(mean[3])))
        throw std::invalid_argument("Inputs 'keep_los' and 'mean_deg' cannot be combined: 'keep_los' keeps the LOS direction.");

    // Window
    if (window.n_elem != 0 && (window.n_elem != 2 || !window.is_finite() || window[0] < 0.0 || window[0] > window[1]))
        throw std::invalid_argument("Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end.");

    // Beams and their directions {AOD, AOA, EOD, EOA}; NaN or missing = strongest row
    double tx_az, tx_el, rx_az, rx_el, dir[4];
    qd_ll_beam_widths(tx_beam_deg, "tx_beam_deg", tx_az, tx_el);
    qd_ll_beam_widths(rx_beam_deg, "rx_beam_deg", rx_az, rx_el);
    qd_ll_tuple4(beam_dir_deg, "beam_dir_deg", "{AOD, AOA, EOD, EOA}", dir);
    for (double x : dir)
        if (std::isinf(x))
            throw std::invalid_argument("Input 'beam_dir_deg' must hold finite values or NaN.");
    if (std::isnan(dir[0]) != std::isnan(dir[2]))
        throw std::invalid_argument("Input 'beam_dir_deg' must give AOD and EOD together.");
    if (std::isnan(dir[1]) != std::isnan(dir[3]))
        throw std::invalid_argument("Input 'beam_dir_deg' must give AOA and EOA together.");
    if (!std::isnan(dir[0]) && tx_az == 0.0)
        throw std::invalid_argument("Input 'beam_dir_deg' gives a Tx direction, but 'tx_beam_deg' is empty.");
    if (!std::isnan(dir[1]) && rx_az == 0.0)
        throw std::invalid_argument("Input 'beam_dir_deg' gives an Rx direction, but 'rx_beam_deg' is empty.");

    // Table as printed; elevation = 90 deg - zenith angle
    const arma::uword n = m->n_row;
    qd_link_level_table t;
    t.type.set_size(n), t.delay.set_size(n), t.power.set_size(n), t.angles.set_size(n, 4);
    for (arma::uword i = 0; i < n; ++i)
    {
        const double *r = m->row[i];
        t.type[i] = (m->los && i == 0) ? 0 : 2;
        t.delay[i] = r[0], t.power[i] = std::pow(10.0, 0.1 * r[1]);
        t.angles(i, 0) = r[2], t.angles(i, 1) = r[3], t.angles(i, 2) = 90.0 - r[4], t.angles(i, 3) = 90.0 - r[5];
    }
    // TR 38.901 prints the last delay of E as 20.6419 in Table 7.7.1-5 (CDL) and as 20.6519 in Table 7.7.2-5 (TDL)
    if (tdl && m->letter == 'E')
        t.delay[n - 1] = 20.6519;
    t.width = arma::vec(m->width, 4);
    t.xpr_dB = m->xpr_dB;

    // K-factor (eq. 7.7.6-1): the fading powers change by K_model - K in dB, the LOS power stays. If one side is at
    // most 2^-53 times the other (|K| >= 10 lg 2^53 = 159.5 dB), it is set to 0. With normalize, the common factor of
    // the fading powers drops out, so they keep the table values when the LOS is removed.
    if (!std::isnan(kf_dB))
    {
        const double limit_dB = 530.0 * std::log10(2.0);
        const double k_model = 10.0 * std::log10(t.power[0] / (arma::accu(t.power) - t.power[0]));
        double f = std::pow(10.0, 0.1 * (k_model - kf_dB));
        if (kf_dB >= limit_dB)
            f = 0.0;
        else if (normalize && kf_dB <= -limit_dB)
            f = 1.0;
        t.power.tail(n - 1) *= f;
        if (kf_dB <= -limit_dB)
            t.power[0] = 0.0;
        if (!std::isfinite(arma::accu(t.power)))
            throw std::invalid_argument("Input 'ds_kf' gives a 'kf_dB' that makes the fading power infinite with 'normalize' = false.");
    }

    // Delays: divided by the RMS delay spread over all rows (LOS included), times ds; with only the LOS left, there is
    // no delay spread to normalise
    const double ds_model = quadriga_lib::calc_delay_spread<double>({t.delay}, {t.power}, inf)[0];
    if (ds_model > 0.0)
        t.delay *= ds / ds_model;

    // Angle translation and scaling (7.7.5.1), each angle on its own, with the powers after K and the LOS row (row 0)
    // included; elevation (= 90 - zenith) is not wrapped, so rays may continue over the poles
    for (arma::uword k = 0; k < 4; ++k)
    {
        if (std::isnan(spread[k]) && std::isnan(mean[k])) // Table angle; with keep_los, also without a spread
            continue;
        arma::vec a = t.angles.col(k);
        const double mu = qd_ll_mean(a, t.power); // Model mean
        arma::vec d = a - mu;
        d -= 360.0 * arma::ceil((d - 180.0) / 360.0); // WrapTo180: (-180, 180]

        double s = 1.0; // Mean only
        if (!std::isnan(spread[k]))
        {
            double as_max;
            s = qd_ll_scale_factor(d, t.power, spread[k], as_max);
            if (s < 0.0)
            {
                static const char *name[4] = {"ASD", "ASA", "ESD", "ESA"};
                const bool los_only = arma::accu(t.power > 0.0) == 1; // kf_dB = Inf
                throw std::invalid_argument("Input 'spread_deg' asks for an " + std::string(name[k]) + " of " +
                                            qd_ll_num(spread[k]) + " deg, but '" + model + "' reaches at most " +
                                            qd_ll_num(as_max) + " deg" +
                                            (los_only ? "; the LOS path alone has no spread." : "."));
            }
            if (scale_rays)
                t.width[k] *= s;
        }
        d *= s; // Intermediate angles (eq. 7.7-5b, 7.7-5c)
        if (keep_los) // eq. 7.7-6
            a = d - d[0] + a[0];
        else // eq. 7.7-5, with the requested or the model mean
            a = d - qd_ll_mean(d, t.power) + (std::isnan(mean[k]) ? mu : mean[k]);
        if (k < 2) // Azimuth to [-180, 180)
            a -= 360.0 * arma::floor((a + 180.0) / 360.0);
        t.angles.col(k) = a;
    }

    // Beams: the default direction is that of the strongest row (the first of equal ones), for both ends
    if (tx_az != 0.0 || rx_az != 0.0)
    {
        const arma::uword s = t.power.index_max();
        for (arma::uword k = 0; k < 4; ++k)
            dir[k] = std::isnan(dir[k]) ? t.angles(s, k) : dir[k];
        if (tx_az != 0.0)
            qd_ll_beam_mask(t.angles, 0, 2, dir[0], dir[2], tx_az, tx_el, t.power);
        if (rx_az != 0.0)
            qd_ll_beam_mask(t.angles, 1, 3, dir[1], dir[3], rx_az, rx_el, t.power);
        if (arma::accu(t.power) <= 0.0)
            throw std::invalid_argument("Inputs 'tx_beam_deg' and 'rx_beam_deg' leave no path with power > 0.");
    }

    // Window, both limits included
    if (window.n_elem == 2)
    {
        for (arma::uword i = 0; i < n; ++i)
            t.power[i] = (t.delay[i] < window[0] || t.delay[i] > window[1]) ? 0.0 : t.power[i];
        if (arma::accu(t.power) <= 0.0)
            throw std::invalid_argument("Input 'window' leaves no path with power > 0.");
    }

    // Power: sum 1, then rows with zero power removed
    if (normalize)
        t.power /= arma::accu(t.power);
    const arma::uvec keep = arma::find(t.power > 0.0);
    t.type = t.type.elem(keep), t.delay = t.delay.elem(keep), t.power = t.power.elem(keep), t.angles = t.angles.rows(keep);
    return t;
}
