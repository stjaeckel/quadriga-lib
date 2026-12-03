// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Link-level channel models of TR 38.901 clause 7.7 and TR 38.811 clause 6.9 (CDL and TDL): model tables and the
// table of a call

#include "quadriga_channel.hpp"
#include "quadriga_gbsm.hpp"
#include "quadriga_tools.hpp"
#include "qd_helpers_channel.hpp"
#include "qd_helpers_gbsm.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <random>
#include <string>
#include <vector>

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

// ---- Model tables of TR 38.811 v15.4.0 (NTN) ----
// Tables 6.9.1-1 to 6.9.1-4 (NTN-CDL) in the same form; Tables 6.9.2-1 to 6.9.2-4 (NTN-TDL) have the same rows. The
// tables hold a satellite elevation of 50 deg: all departures at AOD 0 and ZOD 140 = 90 + 50 deg (clause 6.9.1, eq.
// 6.9-1; its text says the tables give ZODs of 190 deg, which they do not). The departure spreads c_ASD and c_ZSD are 0.

// Table 6.9.1-1, NTN-CDL-A
static const double qd_ntn_cdl_a[3][6] = {
    {0, 0, 0, 178.8, 140, 35.6},
    {1.0811, -4.675, 0, -115.7, 140, 22.9},
    {2.8416, -6.482, 0, 111.5, 140, 127.4},
};

// Table 6.9.1-2, NTN-CDL-B
static const double qd_ntn_cdl_b[4][6] = {
    {0, 0, 0, -174.6, 140, 42.2},
    {0.7249, -1.973, 0, 144.9, 140, 63.4},
    {0.7410, -4.332, 0, -119.8, 140, 89.7},
    {5.7392, -11.914, 0, -88.8, 140, 174.1},
};

// Table 6.9.1-3, NTN-CDL-C (row 0: LOS)
static const double qd_ntn_cdl_c[3][6] = {
    {0, -0.394, 0, -180, 140, 40},
    {0, -10.618, 0, -180, 140, 40},
    {14.8124, -23.373, 0, -75.9, 140, 87.1},
};

// Table 6.9.1-4, NTN-CDL-D (row 0: LOS)
static const double qd_ntn_cdl_d[4][6] = {
    {0, -0.284, 0, -180, 140, 40},
    {0, -11.991, 0, -180, 140, 40},
    {0.5596, -9.887, 0, -135.4, 140, 146.2},
    {7.3340, -16.771, 0, -121.5, 140, 136.0},
};

struct qd_ll_model
{
    bool ntn;        // NTN model of TR 38.811 ("NTN-CDL-A", ...)
    char letter;
    const double (*row)[6];
    arma::uword n_row;
    bool los;        // Row 0 is the LOS path (specular component)
    double width[4]; // Cluster parameters c_ASD, c_ASA, c_ZSD, c_ZSA in [deg]
    double xpr_dB;   // Cluster XPR in [dB]
};

static const qd_ll_model qd_ll_models[9] = {
    {false, 'A', qd_cdl_a, 23, false, {5.0, 11.0, 3.0, 3.0}, 10.0},
    {false, 'B', qd_cdl_b, 23, false, {10.0, 22.0, 3.0, 7.0}, 8.0},
    {false, 'C', qd_cdl_c, 24, false, {2.0, 15.0, 3.0, 7.0}, 7.0},
    {false, 'D', qd_cdl_d, 14, true, {5.0, 8.0, 3.0, 3.0}, 11.0},
    {false, 'E', qd_cdl_e, 15, true, {5.0, 11.0, 3.0, 7.0}, 8.0},
    {true, 'A', qd_ntn_cdl_a, 3, false, {0.0, 15.0, 0.0, 7.0}, 10.0},
    {true, 'B', qd_ntn_cdl_b, 4, false, {0.0, 15.0, 0.0, 7.0}, 10.0},
    {true, 'C', qd_ntn_cdl_c, 3, true, {0.0, 11.0, 0.0, 7.0}, 16.0},
    {true, 'D', qd_ntn_cdl_d, 4, true, {0.0, 11.0, 0.0, 7.0}, 16.0}};

// ---- Fixed TDL profiles of the 3GPP test specifications ----
// Each row: delay in [ns], power in [dB], as printed. They are used as they are: no delay scaling and no K-factor, and
// they have no angles. The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is stored as a LOS row and a
// fading row.

// TS 38.101-4 v19.4.0, Table B.2.1.1-2 (FR1); Table B.2.1.2-2 (FR2) prints the same values
static const double qd_tdla30[12][2] = {
    {0, -15.5}, {10, 0}, {15, -5.1}, {20, -5.1}, {25, -9.6}, {50, -8.2}, {65, -13.1}, {75, -11.5}, {105, -11},
    {135, -16.2}, {150, -16.6}, {290, -26.2}};

// TS 38.101-4 v19.4.0, Table B.2.1.1-3
static const double qd_tdlb100[12][2] = {
    {0, 0}, {10, -2.2}, {20, -0.6}, {30, -0.6}, {35, -0.3}, {45, -1.2}, {55, -5.9}, {120, -2.2}, {170, -0.8},
    {245, -6.3}, {330, -7.5}, {480, -7.1}};

// TS 38.101-4 v19.4.0, Table B.2.1.1-4
static const double qd_tdlc300[12][2] = {
    {0, -6.9}, {65, 0}, {70, -7.7}, {190, -2.5}, {195, -2.4}, {200, -9.9}, {240, -8}, {325, -6.6}, {520, -7.1},
    {1045, -13}, {1510, -14.2}, {2595, -16}};

// TS 38.101-4 v19.4.0, Table B.2.1.2-3
static const double qd_tdlc60[12][2] = {
    {0, -7.8}, {15, -0.3}, {40, 0}, {50, -8.9}, {55, -14.5}, {75, -8.5}, {80, -10.2}, {130, -12.1}, {210, -13.9},
    {300, -15.2}, {360, -16.9}, {520, -19.4}};

// TS 38.101-4 v19.4.0, Table B.2.1.1-5 (FR1); Table B.2.1.2-4 (FR2) prints the same values. Row 0: LOS
static const double qd_tdld30[11][2] = {
    {0, -0.2}, {0, -12.4}, {20, -21}, {40, -16.7}, {55, -18.3}, {80, -21.9}, {120, -27.8}, {240, -23.6}, {285, -24.8},
    {290, -30}, {375, -27.6}};

// TS 38.101-4 v19.4.0, Table B.2.1.2-5
static const double qd_tdla10[16][2] = {
    {0, -16.1}, {4, 0}, {6, -4}, {8, -10.2}, {16, -18.6}, {18, -9.3}, {22, -13.7}, {24, -17.9}, {26, -13.5},
    {30, -14}, {40, -15.4}, {44, -18.9}, {46, -21}, {48, -21.6}, {50, -19.3}, {96, -25.9}};

// TS 38.101-4 v19.4.0, Table B.2.1.2-6. Row 0: LOS. Tap 3 (row 3) is -16.7 dB as in TS 38.101-4; TS 38.104 v19.6.0
// Table G.2.1.2-4 prints -16.75 dB
static const double qd_tdld10[11][2] = {
    {0, -0.2}, {0, -12.4}, {6, -21.1}, {14, -16.7}, {18, -18.3}, {26, -22}, {40, -27.9}, {80, -23.7}, {94, -24.9},
    {98, -30}, {126, -27.7}};

// TS 36.101 v19.6.0, Table B.2.1-2, Extended Pedestrian A
static const double qd_epa[7][2] = {
    {0, 0}, {30, -1}, {70, -2}, {90, -3}, {110, -8}, {190, -17.2}, {410, -20.8}};

// TS 36.101 v19.6.0, Table B.2.1-3, Extended Vehicular A
static const double qd_eva[9][2] = {
    {0, 0}, {30, -1.5}, {150, -1.4}, {310, -3.6}, {370, -0.6}, {710, -9.1}, {1090, -7}, {1730, -12}, {2510, -16.9}};

// TS 36.101 v19.6.0, Table B.2.1-4, Extended Typical Urban
static const double qd_etu[9][2] = {
    {0, -1}, {50, -1}, {120, -1}, {200, 0}, {230, 0}, {500, 0}, {1600, -3}, {2300, -5}, {5000, -7}};

// TS 38.101-5 v20.1.0, Table B.2.1-2, derived from NTN-TDL-A of TR 38.811; TS 38.108 v20.0.0 Table D.2.1.1-2 and
// TS 38.181 v19.4.0 Table G.2.1.1-2 print the same values. Their derivation steps (TS 38.108 D.2.1, TS 38.181 G.2.1)
// cite clause 7.7.2 of TR 38.901 for the delay scaling, which is clause 7.7.3
static const double qd_ntn_tdla100[3][2] = {{0, 0}, {110, -4.7}, {285, -6.5}};

// TS 38.101-5 v20.1.0, Table B.2.1-3, derived from NTN-TDL-C; TS 38.108 Tables D.2.1.1-3 and D.2.1.2-2 and TS 38.181
// Tables G.2.1.1-3 and G.2.1.2-2 print the same values. Row 0: LOS. TS 38.181 notes K = 8.05 dB for the first tap; the
// printed powers give 8.30 dB for the first tap and 8.07 dB over all fading power
static const double qd_ntn_tdlc5[3][2] = {{0, -0.6}, {0, -8.9}, {60, -21.5}};

struct qd_ll_profile
{
    const char *name;
    const double (*row)[2];
    arma::uword n_row;
    bool los; // Row 0 is the LOS path
};

static const qd_ll_profile qd_ll_profiles[12] = {
    {"TDLA30", qd_tdla30, 12, false}, {"TDLB100", qd_tdlb100, 12, false}, {"TDLC300", qd_tdlc300, 12, false},
    {"TDLC60", qd_tdlc60, 12, false}, {"TDLD30", qd_tdld30, 11, true}, {"TDLA10", qd_tdla10, 16, false},
    {"TDLD10", qd_tdld10, 11, true}, {"EPA", qd_epa, 7, false}, {"EVA", qd_eva, 9, false}, {"ETU", qd_etu, 9, false},
    {"NTN-TDLA100", qd_ntn_tdla100, 3, false}, {"NTN-TDLC5", qd_ntn_tdlc5, 3, true}};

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

    // Model: a TR model (TR 38.901 or, with "NTN-", TR 38.811), or for TDL a fixed profile
    const std::string prefix = tdl ? "TDL-" : "CDL-";
    const qd_ll_model *m = nullptr;
    const qd_ll_profile *f = nullptr;
    std::string names;
    for (const qd_ll_model &x : qd_ll_models)
    {
        const std::string name = (x.ntn ? "NTN-" : "") + prefix + x.letter;
        m = model == name ? &x : m;
        names += (names.empty() ? "'" : ", '") + name + "'";
    }
    if (tdl)
        for (const qd_ll_profile &x : qd_ll_profiles)
        {
            f = model == x.name ? &x : f;
            names += ", '" + std::string(x.name) + "'";
        }
    if (m == nullptr && f == nullptr)
        throw std::invalid_argument("Input 'model' must be one of " + names + ".");
    const bool los = f ? f->los : m->los, ntn = m && m->ntn;

    // Beams act on TDL models only, angle scaling on CDL models only; the two never meet
    if (!tdl && (tx_beam_deg.n_elem != 0 || rx_beam_deg.n_elem != 0 || beam_dir_deg.n_elem != 0))
        throw std::logic_error("Beams apply to TDL models only.");
    if (tdl && (spread_deg.n_elem != 0 || mean_deg.n_elem != 0 || keep_los || scale_rays))
        throw std::logic_error("Angle scaling applies to CDL models only.");

    // ds_kf = {ds, kf_dB}; NaN or missing = model default
    if (ds_kf.n_elem > 2)
        throw std::invalid_argument("Input 'ds_kf' must have at most 2 entries: {ds, kf_dB}.");
    double ds = ds_kf.n_elem > 0 ? ds_kf[0] : nan;
    const double kf_dB = ds_kf.n_elem > 1 ? ds_kf[1] : nan;
    if (f && !std::isnan(ds))
        throw std::invalid_argument("Input 'ds_kf' must not set 'ds' for '" + model + "', which keeps its printed delays.");
    if (f && !std::isnan(kf_dB))
        throw std::invalid_argument("Input 'ds_kf' must not set 'kf_dB' for '" + model + "', which keeps its printed powers.");
    ds = std::isnan(ds) ? 100.0e-9 : ds;
    if (!std::isfinite(ds) || ds <= 0.0)
        throw std::invalid_argument("Input 'ds_kf' must hold a finite delay spread 'ds' > 0, or NaN.");
    if (!std::isnan(kf_dB) && !los)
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
    if (keep_los && !los)
        throw std::invalid_argument("Input 'keep_los' must be false for '" + model + "', which has no LOS path.");
    if (keep_los && !(std::isnan(mean[0]) && std::isnan(mean[1]) && (ntn || std::isnan(mean[2])) && std::isnan(mean[3])))
        throw std::invalid_argument("Inputs 'keep_los' and 'mean_deg' cannot be combined: 'keep_los' keeps the LOS direction.");
    if (ntn && !std::isnan(mean[2]) && !(mean[2] >= -90.0 && mean[2] < 0.0)) // NTN: EOD = minus the satellite elevation
        throw std::invalid_argument("Input 'mean_deg' must hold an EOD in [-90, 0) deg for '" + model +
                                    "': minus the satellite elevation, which must be in (0, 90] deg.");

    // Window
    if (window.n_elem != 0 && (window.n_elem != 2 || !window.is_finite() || window[0] < 0.0 || window[0] > window[1]))
        throw std::invalid_argument("Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end.");

    // Beams and their directions {AOD, AOA, EOD, EOA}; NaN or missing = strongest row; the fixed profiles have no angles
    for (const auto &b : {std::make_pair(&tx_beam_deg, "tx_beam_deg"), std::make_pair(&rx_beam_deg, "rx_beam_deg"),
                          std::make_pair(&beam_dir_deg, "beam_dir_deg")})
        if (f && std::any_of(b.first->begin(), b.first->end(), [](double x) { return !std::isnan(x); }))
            throw std::invalid_argument("Input '" + std::string(b.second) + "' must be empty for '" + model + "', which has no angles.");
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

    // Table as printed; elevation = 90 deg - zenith angle. Fixed profiles: delays in [ns], divided by 1e9 so that a
    // printed delay equals the value typed in seconds (e.g. as a window limit); no angles (NaN), widths 0
    const arma::uword n = f ? f->n_row : m->n_row;
    qd_link_level_table t;
    t.type.set_size(n), t.delay.set_size(n), t.power.set_size(n), t.angles.set_size(n, 4);
    t.los_model = los;
    if (f)
    {
        for (arma::uword i = 0; i < n; ++i)
        {
            t.type[i] = (los && i == 0) ? 0 : 2;
            t.delay[i] = f->row[i][0] / 1.0e9, t.power[i] = std::pow(10.0, 0.1 * f->row[i][1]);
        }
        t.angles.fill(nan), t.width.zeros(4);
    }
    else
    {
        for (arma::uword i = 0; i < n; ++i)
        {
            const double *r = m->row[i];
            t.type[i] = (los && i == 0) ? 0 : 2;
            t.delay[i] = r[0], t.power[i] = std::pow(10.0, 0.1 * r[1]);
            t.angles(i, 0) = r[2], t.angles(i, 1) = r[3], t.angles(i, 2) = 90.0 - r[4], t.angles(i, 3) = 90.0 - r[5];
        }
        // TR 38.901 prints the last delay of E as 20.6419 in Table 7.7.1-5 (CDL) and as 20.6519 in Table 7.7.2-5 (TDL)
        if (tdl && m->letter == 'E')
            t.delay[n - 1] = 20.6519;
        t.width = arma::vec(m->width, 4), t.xpr_dB = m->xpr_dB;
    }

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
    // no delay spread to normalise. The fixed profiles keep their delays.
    if (!f)
    {
        const double ds_model = quadriga_lib::calc_delay_spread<double>({t.delay}, {t.power}, inf)[0];
        if (ds_model > 0.0)
            t.delay *= ds / ds_model;
    }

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

    // NTN (TR 38.811 clause 6.9.1): the EOD entry e of mean_deg is minus the satellite elevation alpha. All EOD become e
    // (eq. 6.9-1), also with keep_los. Without an EOA mean, all EOA (the LOS included) move by alpha - 50 deg, the
    // elevation of the tables (eq. 6.9-2: the ZOA decrease by alpha - 50 deg). A given EOA mean is the final mean
    // (eq. 7.7-5); eq. 6.9-2 read literally would subtract alpha - 50 deg from it too. TR 38.811 mirrors a ZOA in
    // [180, 360] deg back into [0, 180] (360 deg - ZOA); here, as for TR 38.901, rays continue over the poles.
    if (ntn && !std::isnan(mean[2]))
    {
        t.angles.col(2).fill(mean[2]);
        if (std::isnan(mean[3]))
            t.angles.col(3) += -mean[2] - 50.0;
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
    t.type = t.type.elem(keep), t.delay = t.delay.elem(keep), t.power = t.power.elem(keep), t.angles = t.angles.rows(keep), t.row = keep;
    return t;
}

std::vector<quadriga_lib::channel<double>> qd_link_level_cdl(const quadriga_lib::arrayant<double> &tx_array,
                                                             const quadriga_lib::arrayant<double> &rx_array,
                                                             const qd_link_level_table &t, double center_freq,
                                                             arma::uword n_drop, arma::sword seed, const arma::vec &times,
                                                             const arma::vec &tx_velocity, const arma::vec &rx_velocity,
                                                             const arma::vec &tx_orientation,
                                                             const arma::vec &rx_orientation,
                                                             arma::cx_cube *corr)
{
    const double d = arma::datum::pi / 180.0, pi = arma::datum::pi;
    const arma::uword n_row = t.power.n_elem, n_snap = times.n_elem > 0 ? times.n_elem : 1;
    assert(t.delay.n_elem == n_row && t.type.n_elem == n_row && t.angles.n_rows == n_row && t.width.n_elem == 4);
    assert(arma::accu(t.type == 0) <= 1);

    // Virtual positions of the ends: from the origin with their velocities
    const arma::vec T = times.n_elem > 0 ? times : arma::vec{0.0};
    arma::mat tx_pos(3, n_snap, arma::fill::zeros), rx_pos(3, n_snap, arma::fill::zeros);
    for (arma::uword s = 0; s < n_snap; ++s)
        for (arma::uword j = 0; j < 3 && tx_velocity.n_elem == 3; ++j)
            tx_pos(j, s) = tx_velocity[j] * T[s];
    for (arma::uword s = 0; s < n_snap; ++s)
        for (arma::uword j = 0; j < 3 && rx_velocity.n_elem == 3; ++j)
            rx_pos(j, s) = rx_velocity[j] * T[s];

    // Ray offsets of Table 7.5-3 (+a_k, -a_k) and the amplitude of the cross-polar entries, sqrt(1 / kappa)
    double o[20];
    for (int k = 0; k < 10; ++k)
        o[2 * k] = qd_table_7_5_3[k], o[2 * k + 1] = -qd_table_7_5_3[k];
    const double a_x = std::sqrt(std::pow(10.0, -0.1 * t.xpr_dB)); // XPR = Inf: 0
    arma::uword n_ray = 0;
    for (arma::uword i = 0; i < n_row; ++i)
        n_ray += t.type[i] == 0 ? 1 : 20;

    // Per-snapshot data of all realisations: profile powers and cluster angles {AOD, EOD, AOA, EOA} in [rad]
    arma::mat path_angles(n_row, 4);
    path_angles.col(0) = t.angles.col(0) * d, path_angles.col(1) = t.angles.col(2) * d;
    path_angles.col(2) = t.angles.col(1) * d, path_angles.col(3) = t.angles.col(3) * d;

    // One seed per realisation: the raw outputs of one generator in order, so that realisation i does not depend on
    // n_drop
    std::mt19937_64 rng0 = qd_rng(seed);
    std::vector<arma::sword> seeds(n_drop);
    for (auto &s : seeds)
        s = (arma::sword)(rng0() & 0x7FFFFFFFFFFFFFFFULL);

    // Realisations in parallel from 4 on (measured: 0.5 ms each with 1 x 1 ports and CDL-A, 2.2 times faster with 4
    // than serial; 6.5 ms each with 32 x 2 ports and CDL-C); each has its own generator, so the result does not
    // depend on the number of threads
    std::vector<quadriga_lib::channel<double>> out(n_drop);
    qd_batch_loop(n_drop, n_drop >= 4, nullptr, [&](size_t r)
    {
        std::mt19937_64 rng = qd_rng(seeds[r]);
        quadriga_lib::gbsm_rays R;
        R.method = "38.901", R.tx_pos.zeros(3, 1), R.rx_pos.zeros(3, 1), R.center_freq = {center_freq};
        R.delay.set_size(n_ray), R.power.set_size(n_ray, 1), R.aod.set_size(n_ray), R.eod.set_size(n_ray);
        R.aoa.set_size(n_ray), R.eoa.set_size(n_ray), R.polmat.zeros(8, n_ray, 1), R.path_type.set_size(n_ray);
        R.tap.set_size(n_ray);
        arma::uword q = 0;
        for (arma::uword i = 0; i < n_row; ++i)
        {
            const double aod = t.angles(i, 0), aoa = t.angles(i, 1), eod = t.angles(i, 2), eoa = t.angles(i, 3);
            if (t.type[i] == 0) // LOS: one ray, diag(1, -1), no random phase
            {
                R.delay[q] = t.delay[i], R.power(q, 0) = t.power[i], R.path_type[q] = 0, R.tap[q] = (unsigned)i;
                R.aod[q] = qd_gbsm_wrap(aod * d), R.aoa[q] = qd_gbsm_wrap(aoa * d), R.eod[q] = eod * d, R.eoa[q] = eoa * d;
                R.polmat(0, q, 0) = 1.0, R.polmat(6, q, 0) = -1.0;
                ++q;
                continue;
            }

            // Random coupling (step 2): AOA keeps the order of the offsets, AOD, EOD and EOA are shuffled independently
            int p_aod[20], p_eod[20], p_eoa[20];
            for (int m = 0; m < 20; ++m)
                p_aod[m] = m, p_eod[m] = m, p_eoa[m] = m;
            qd_rng_shuffle(rng, p_aod, 20), qd_rng_shuffle(rng, p_eod, 20), qd_rng_shuffle(rng, p_eoa, 20);
            for (int m = 0; m < 20; ++m, ++q)
            {
                // Step 1: offsets times the cluster widths; elevation = 90 - zenith, so a zenith offset counts negative
                R.delay[q] = t.delay[i], R.power(q, 0) = t.power[i] / 20.0, R.path_type[q] = 2, R.tap[q] = (unsigned)i;
                R.aod[q] = qd_gbsm_wrap((aod + t.width[0] * o[p_aod[m]]) * d);
                R.aoa[q] = qd_gbsm_wrap((aoa + t.width[1] * o[m]) * d);
                R.eod[q] = (eod - t.width[2] * o[p_eod[m]]) * d; // Not folded: rays may continue over the poles
                R.eoa[q] = (eoa - t.width[3] * o[p_eoa[m]]) * d;

                // Step 3: four random phases in [-pi, pi), XPR on the cross-polar entries (eq. 7.5-28)
                const double amp[4] = {1.0, a_x, a_x, 1.0};
                for (int e = 0; e < 4; ++e)
                {
                    const double ph = 2.0 * pi * qd_rng_uniform(rng) - pi;
                    R.polmat(2 * e, q, 0) = amp[e] * std::cos(ph), R.polmat(2 * e + 1, q, 0) = amp[e] * std::sin(ph);
                }
            }
        }

        // Step 4: coefficients of the moving ends, rays summed per row
        quadriga_lib::channel<double> &c = out[r];
        c = quadriga_lib::gbsm_single_link_channel(tx_array, rx_array, R, {0.0}, "phase", "taps", 0, tx_pos, rx_pos,
                                                   tx_orientation, rx_orientation);
        c.par_names.clear(), c.par_data.clear(); // The validity report does not apply to a CDL model
        c.path_gain.assign(n_snap, t.power);
        c.path_angles.assign(n_snap, path_angles);
    });
    if (corr == nullptr)
        return out;
    assert(n_drop > 0); // The LOS slice reads realisation 0

    // Spatial correlation (see get_channels_cdl): for each fading row, the mean of h h^H / P over the random coupling
    // and the random phases. The phases make the rays, the four polarisation entries and the two polarisations of
    // each end uncorrelated, and the coupling gives each ray independent departure (AOD, EOD) and arrival (AOA, EOA)
    // offsets, each uniform over the 20 x 20 combinations of Table 7.5-3. So the mean is sum over x, y of
    // w_xy kron(T_y, R_x), with T_y = G_y G_y^H / 400 of the Tx ports in polarisation y over the 400 departure
    // directions, R_x likewise at the Rx, and w_xy = 1 for x = y, 1 / kappa otherwise.
    // G_y comes from get_channels_planar, the call that gives the coefficients in gbsm_single_link_channel: one end
    // with its orientation, the other a vertical isotropic element at the origin (V = 1, H = 0 in every direction,
    // no element phase), and a polarisation matrix that passes only polarisation y of the end. The patterns, element
    // phases, port weights and directions beyond the poles are then those of the channel. The isotropic end and the
    // phases common to all ports of one direction (path length, Doppler, random phases) drop out of G_y G_y^H.
    const arma::uword n_tx = tx_array.n_ports(), n_rx = rx_array.n_ports(), n_dir = 400;
    const quadriga_lib::arrayant<double> iso = quadriga_lib::generate_antenna<double>("iso", 90.0);
    const arma::vec zero3(3, arma::fill::zeros), zero(2 * n_dir, arma::fill::zeros), one(2 * n_dir, arma::fill::ones);
    const arma::vec tx_o = tx_orientation.n_elem == 3 ? tx_orientation : zero3;
    const arma::vec rx_o = rx_orientation.n_elem == 3 ? rx_orientation : zero3;
    const double w_x = std::pow(10.0, -0.1 * t.xpr_dB); // 1 / kappa; XPR = Inf: 0
    auto cov = [&](bool tx_end, double az, double el, double c_az, double c_el, arma::cx_mat &C_v, arma::cx_mat &C_h)
    {
        arma::vec a(2 * n_dir), e(2 * n_dir);
        for (arma::uword k = 0; k < 20; ++k)
            for (arma::uword m = 0; m < 20; ++m)
            {
                a[m + 20 * k] = qd_gbsm_wrap((az + c_az * o[m]) * d); // As the rays above
                e[m + 20 * k] = (el - c_el * o[k]) * d;
            }
        a.tail(n_dir) = a.head(n_dir), e.tail(n_dir) = e.head(n_dir);
        arma::mat M(8, 2 * n_dir, arma::fill::zeros); // Entries 0, 1 = VV, 2, 3 = HV, 4, 5 = VH (qd_jones)
        M.row(0).head(n_dir).ones();                  // First half: polarisation V (theta) of the end
        M.row(tx_end ? 4 : 2).tail(n_dir).ones();      // Second half: H (phi)
        arma::cx_cube c;
        arma::cube dl;
        if (tx_end)
            quadriga_lib::get_channels_planar(tx_array, iso, zero3, tx_o, zero3, zero3, a, e, zero, zero, one, zero, M, c,
                                              dl, center_freq);
        else
            quadriga_lib::get_channels_planar(iso, rx_array, zero3, zero3, zero3, rx_o, zero, zero, a, e, one, zero, M, c,
                                              dl, center_freq);
        const arma::uword n = tx_end ? n_tx : n_rx;
        const arma::cx_mat G(c.memptr(), n, 2 * n_dir, false, true); // [1, n_tx, 800] or [n_rx, 1, 800]
        C_v = G.head_cols(n_dir) * G.head_cols(n_dir).t() / (double)n_dir;
        C_h = G.tail_cols(n_dir) * G.tail_cols(n_dir).t() / (double)n_dir;
    };
    // Rows in parallel (measured with 64 x 4 ports and CDL-C: about 20 ms per row, mostly get_channels_planar); each
    // writes its own slice through a pointer, since Cube::slice() takes a lock
    const arma::uword n_pair = n_tx * n_rx;
    corr->set_size(n_pair, n_pair, n_row);
    qd_batch_loop(n_row, n_row > 1, nullptr, [&](size_t i)
    {
        arma::cx_mat S(corr->slice_memptr(i), n_pair, n_pair, false, true);
        if (t.type[i] == 0) // LOS: vec(l) vec(l)^H, l the coefficients at the first snapshot over sqrt(P_LOS)
        {
            const arma::cx_vec l(out[0].coeff[0].slice_memptr(i), n_pair);
            S = l * l.t() / t.power[i];
            return;
        }
        arma::cx_mat T_v, T_h, R_v, R_h;
        cov(true, t.angles(i, 0), t.angles(i, 2), t.width[0], t.width[2], T_v, T_h);
        cov(false, t.angles(i, 1), t.angles(i, 3), t.width[1], t.width[3], R_v, R_h);
        S = arma::kron(T_v + w_x * T_h, R_v) + arma::kron(T_h + w_x * T_v, R_h); // Pair index i_rx + n_rx * i_tx
    });
    return out;
}

/*!SECTION
Channel generators
SECTION!*/

/*!MD
# get_channels_cdl
Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays

- The clustered delay line (CDL) models of 3GPP TR 38.901 clause 7.7.1 for link-level simulations: fixed clusters with
  delays, powers and angles, seen by the given Tx and Rx arrays. Each row of the model table is one path; the LOS path
  is the first one of CDL-D and CDL-E
- Also the NTN-CDL models of TR 38.811 clause 6.9.1 for satellite links, at the satellite elevation of the tables
  (50 degrees) or another one set by `mean_deg` (Notes); the LOS path is the first one of NTN-CDL-C and NTN-CDL-D
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), angle
  translation and scaling (7.7.5.1), delay window, power normalisation; rows without power are removed. Then each
  cluster gets 20 rays with a random coupling of their angles and random polarisation phases, drawn anew for each of
  the `n_drop` realisations; the ends can move

## Declaration:
```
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

## Inputs:
- **`tx_array`** — Tx antenna array, the BS (the departure side of the tables), valid ([[arrayant]]), `n_tx` ports
- **`rx_array`** — Rx antenna array, the UT (the arrival side), `n_rx` ports
- **`model`** — `"CDL-A"` to `"CDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-CDL-A"` to `"NTN-CDL-D"` of
  TR 38.811 (C and D have a LOS path)
- **`center_freq`** *(optional)* — Carrier frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not
  checked) with a bandwidth of up to 2 GHz
- **`n_drop`** *(optional)* — Number of independent realisations, >= 1
- **`seed`** *(optional)* — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system
  random device
- **`ds_kf`** *(optional)* — `{ds, kf_dB}`: RMS delay spread in s, > 0, default 100 ns; K-factor in dB, the LOS power
  over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model value (CDL-D 8.98,
  CDL-E 9.27, NTN-CDL-C 10.0, NTN-CDL-D 7.0 dB); -Inf removes the LOS path (not with `normalize` = false), Inf leaves
  only the LOS path; NaN or missing: default
- **`time_grid`** *(optional)* — `{T, dt}` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; omitted =
  one snapshot
- **`tx_velocity`**, **`rx_velocity`** *(optional)* — Velocity of each end in m/s, `[3, 1]`; the Doppler shift of a ray
  is positive when the end moves along its departure (Tx) or arrival (Rx) direction; omitted = 0
- **`tx_orientation`**, **`rx_orientation`** *(optional)* — Euler angles (bank, tilt, heading) of the arrays in rad,
  `[3, 1]`; omitted = 0
- **`spread_deg`** *(optional)* — Cluster angular spreads `{ASD, ASA, ESD, ESA}` in degrees, >= 0 (Annex A.5): the
  angles are scaled around their mean to reach them; a spread the model cannot reach throws; NaN or missing: not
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

## Output:
- **`corr`** *(optional)* — Spatial correlation of each path between the arrays (Notes), `[n_pair, n_pair, n_path]`,
  `n_pair = n_rx · n_tx`: R(a, b) = E[h_a · conj(h_b)] over the path power, for the port pairs a = `i_rx + n_rx · i_tx`
  (0-based) of the downlink, also with `uplink`; the input `corr` of [[get_channels_tdl]]; omitted = not computed

## Returns:
- One [[channel]] per realisation, `[n_drop]`, named `"CDL-A_0"`, `"CDL-A_1"`, …:
  - `coeff` and `delay` per snapshot `[n_rx, n_tx, n_path]` (uplink `[n_tx, n_rx, n_path]`, with `n_tx` and `n_rx`
    still the ports of `tx_array` and `rx_array`); the TR has one delay per cluster, here the delay of a path is the
    mean over its rays for each port pair and includes the travel time across the arrays, so it can be slightly
    negative
  - `path_gain` `[n_path]`: the path powers of the scaled table; `path_angles` `[n_path, 4]`: its cluster angles in
    rad, in the channel order `{AOD, EOD, AOA, EOA}`; elevations are not folded and can exceed ±90 degrees
  - `tx_pos`, `rx_pos` `[3, n_snap]`: virtual positions that start at the origin and move with the velocities; the
    orientations `[3, n_snap]` and `center_freq`

## Example:
```
const auto bs = quadriga_lib::generate_antenna<double>("3gpp", 10.0, 3.5e9, {}, {4, 4}, {}, {3, 1});
const auto ut = quadriga_lib::generate_antenna<double>("xpol");
// CDL-C, 300 ns, 100 realisations over 10 ms, UT at 10 m/s
auto chan = quadriga_lib::get_channels_cdl(bs, ut, "CDL-C", 3.5e9, 100, 1, {300e-9}, {10e-3, 1e-3}, {}, {10.0, 0.0, 0.0});
// CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
auto c2 = quadriga_lib::get_channels_cdl(bs, ut, "CDL-D", 3.5e9, 1, 1, {100e-9, 12.0}, {}, {}, {}, {}, {}, {5.0}, {}, {},
                                         false, true, true);
// NTN-CDL-C seen at a satellite elevation of 70 degrees instead of the 50 degrees of the table
auto c3 = quadriga_lib::get_channels_cdl(bs, ut, "NTN-CDL-C", 3.5e9, 1, 1, {50e-9}, {}, {}, {}, {}, {}, {},
                                         {arma::datum::nan, arma::datum::nan, -70.0});
// TDL-C with the spatial correlation of CDL-C between these arrays (32 x 2 ports)
arma::cx_cube R;
quadriga_lib::get_channels_cdl(bs, ut, "CDL-C", 3.5e9, 1, 1, {300e-9}, {}, {}, {}, {}, {}, {}, {}, {}, false, true, false,
                               false, &R);
auto c4 = quadriga_lib::get_channels_tdl("TDL-C", 32, 2, 3.5e9, 1, 1, {300e-9}, {1.0, 1e-3}, 10.0, 0.0, R);
```

## Notes:
- **Rays** (7.7.1 steps 1 to 4): a fading row has 20 rays of equal power at the offsets of Table 7.5-3 times the
  cluster widths, without sub-clusters. The LOS path is one ray without a random phase, so it is the same in all
  realisations. Rays continue over the poles: an elevation beyond 90 degrees is the same direction on the other side
- **K-factor**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last CDL-D delay is 416 µs.
  [[calc_rician_k_factor]] counts all power at the LOS delay as LOS, also the fading row at delay 0 of CDL-D and CDL-E,
  and needs the distance of the ends, which the virtual positions do not have
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift), with the ends
  swapped in all members. Keep the BS as `tx_array` and set `uplink`; swapping the arrays instead also swaps the angles
  of the model, which is not the reciprocal channel
- **NTN** (TR 38.811 clause 6.9.1): the NTN-CDL tables hold a satellite elevation α of 50 degrees: all departures at
  AOD 0 and EOD -50 degrees, without a departure spread, so an ASD or ESD in `spread_deg` other than 0 throws. The EOD
  entry of `mean_deg` is -α, with 0 < α <= 90 degrees: all departure elevations become -α (eq. 6.9-1), and all arrival
  elevations, the LOS included, move by α - 50 degrees after the other steps (eq. 6.9-2). For example, at 70 degrees all
  EOD are -70 degrees and the arrivals 20 degrees higher; without a ZSA request, or with `keep_los`, the LOS arrives at
  70 degrees. A given EOA mean is the final mean, without the shift (eq. 6.9-2 read literally would subtract
  α - 50 degrees from it too). TR 38.811 mirrors a ZOA beyond 180 degrees (360 degrees - ZOA); here the rays continue
  over the pole as for TR 38.901; e.g. above about 73 degrees satellite elevation, the cluster-2 arrivals of NTN-CDL-A
  pass the zenith (ZOA < 0), which the TR 38.811 rule does not cover. DS, ASA, ZSA and K for a band, scenario and
  elevation come from TR 38.811 clause 6.7.2; a moving satellite gives its Doppler shift through `tx_velocity`, e.g.
  [v_sat · R / (R + h), 0, 0] for the value of TR 38.811 clause 6.9.2 (Notes of
  [[get_channels_tdl]])
- **Spatial correlation** `corr`: the exact mean of h · h^H / P over the random coupling and phases of the rays: for
  each pair of polarisations, the Kronecker product of the Tx and the Rx port covariances over the ray directions of
  the cluster, the cross-polar pairs weighted by 1 / XPR. The diagonal holds the array gains, so it is not 1 in
  general. The LOS slice is vec(l) · vec(l)^H, with l the LOS coefficients of the first snapshot over the square root
  of the LOS power. `corr` does not depend on `n_drop`, `seed`, `time_grid` or the velocities and needs
  n_pair² · n_path · 16 bytes, e.g. 25 MB for 64 x 4 ports and CDL-C
- **CDL to TDL**: [[get_channels_tdl]] with the TDL of the same letter and the same `ds_kf` and `window` takes
  `corr` as it is (Example). Its paths then have the spatial covariance of the CDL model with these arrays, but the classical
  Doppler spectrum instead of that of the cluster directions, and one delay per path. For a model with a LOS path,
  also pass l of a downlink call as `los_matrix`, `chan[0].coeff[0].slice(0) / std::sqrt(chan[0].path_gain[0][0])`;
  without it, the LOS path lacks the array gains and the K-factor of the port pairs is wrong. For a fixed profile,
  such as TDLA30 from CDL-A, pass one slice `[n_pair, n_pair, 1]`: the mean of the slices of the fading paths
  weighted by their `path_gain`

## See also:
- [[channel]] (the returned objects)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[get_channels_tdl]] (the TDL models without antenna arrays)
- [[get_channels_tr38901]] (channels of the TR 38.901 scenarios with a network layout)
- [[channel_reverse]] (the uplink)
MD!*/

std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_cdl(const arrayant<double> &tx_array, const arrayant<double> &rx_array,
                                                                         const std::string &model, double center_freq, arma::uword n_drop,
                                                                         arma::sword seed, const double_list &ds_kf, const double_list &time_grid,
                                                                         const double_mat &tx_velocity, const double_mat &rx_velocity,
                                                                         const double_mat &tx_orientation, const double_mat &rx_orientation,
                                                                         const double_list &spread_deg, const double_list &mean_deg,
                                                                         const double_list &window, bool uplink, bool normalize, bool keep_los,
                                                                         bool scale_rays, arma::cx_cube *corr)
{
    qd_arrayant_check_tx_rx(tx_array, rx_array);
    if (!std::isfinite(center_freq) || center_freq <= 0.0)
        throw std::invalid_argument("Input 'center_freq' must be finite and > 0.");
    if (n_drop == 0)
        throw std::invalid_argument("Input 'n_drop' must be at least 1.");
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= 0, or -1 for the system random device.");
    const arma::vec times = qd_time_grid(time_grid.vec());
    auto xyz = [](const double_mat &x, const char *name) // Empty or 3 finite values
    {
        const arma::mat m = x.view<double>();
        if (m.n_elem != 0 && (m.n_elem != 3 || (m.n_rows != 1 && m.n_cols != 1) || !m.is_finite()))
            throw std::invalid_argument("Input '" + std::string(name) + "' must be empty or hold 3 finite values, [3, 1] or [1, 3].");
        return m.n_elem == 0 ? arma::vec() : arma::vec(m.memptr(), 3);
    };
    const arma::vec tx_v = xyz(tx_velocity, "tx_velocity"), rx_v = xyz(rx_velocity, "rx_velocity");
    const arma::vec tx_o = xyz(tx_orientation, "tx_orientation"), rx_o = xyz(rx_orientation, "rx_orientation");

    const qd_link_level_table t = qd_link_level_get_table(model, false, ds_kf.vec(), {}, {}, {}, spread_deg.vec(), mean_deg.vec(),
                                                          window.vec(), normalize, keep_los, scale_rays);
    std::vector<channel<double>> out = qd_link_level_cdl(tx_array, rx_array, t, center_freq, n_drop, seed, times, tx_v, rx_v, tx_o, rx_o, corr);
    for (arma::uword i = 0; i < n_drop; ++i)
    {
        if (uplink)
            channel_reverse(out[i]);
        out[i].name = model + "_" + std::to_string(i); // After the reversal, which swaps the two parts of a name
    }
    return out;
}

/*!MD
# get_channels_tdl
Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile

- The tapped delay line (TDL) models of 3GPP TR 38.901 clause 7.7.2 for link-level simulations: fixed taps with
  delays and powers, without antenna arrays. Each tap is one path with its own fading for every pair of Tx and Rx
  ports; the LOS path of TDL-D and TDL-E is the first one, if it is not removed
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), beams
  (spatial filter of 7.7.4), delay window, power normalisation; rows without power are removed. Then the fading of
  each path, port pair and realisation is a sum of waves with the classical Doppler spectrum, optionally correlated
  between the port pairs (7.7.5.2)
- Also the NTN-TDL models of TR 38.811 clause 6.9.2 for satellite links, and the fixed test profiles of TS 38.101-4,
  TS 36.101 and TS 38.101-5 (e.g. TDLA30, EPA, NTN-TDLA100) with their delays and powers as printed

## Declaration:
```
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

## Inputs:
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
- **`ds_kf`** *(optional)* — `{ds, kf_dB}`: RMS delay spread in s, > 0, default 100 ns; K-factor in dB, the LOS power
  over the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model value (TDL-D 8.98,
  TDL-E 9.27, NTN-TDL-C 10.0, NTN-TDL-D 7.0 dB; the K-factors in the notes of the TR tables, e.g. 13.3 dB for TDL-D,
  describe the first tap only); -Inf removes the LOS path (not with `normalize` = false), Inf leaves only the LOS path;
  NaN or missing: default; not for the fixed profiles
- **`time_grid`** *(optional)* — `{T, dt}` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; omitted =
  one snapshot
- **`max_doppler`** *(optional)* — Maximum Doppler shift f_D = v f_c / c in Hz of a UT moving at v, >= 0: the fading
  paths have the classical spectrum within ±f_D, the LOS path the shift 0.7 f_D; 0 = static fading
- **`doppler_shift`** *(optional)* — Doppler shift f_s in Hz of all paths, the LOS included, e.g. of a satellite (Notes)
  or a frequency offset; a negative value lowers the frequency
- **`corr`** *(optional)* — Spatial correlation of the fading part (Notes), `[n_pair, n_pair, 1]` for all paths or
  `[n_pair, n_pair, n_path]` per path of the returned channel, `n_pair = n_rx · n_tx`: R(a, b) = E[h_a · conj(h_b)] of the
  port pairs a = `i_rx + n_rx · i_tx` (0-based); finite, Hermitian and positive semidefinite, e.g. from [[spatial_correlation]]
  or the output `corr` of [[get_channels_cdl]]; the slice of the LOS path is not used and may be zero; omitted = independent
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

## Returns:
- One [[channel]] per realisation, `[n_drop]`, named `"TDL-A_0"`, `"TDL-A_1"`, … (`"TDLA30_0"`, … for TDLA30):
  - `coeff` per snapshot `[n_rx, n_tx, n_path]` (uplink `[n_tx, n_rx, n_path]`) and `delay` `[1, 1, n_path]`
  - `path_gain` `[n_path]`: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `[3, 1]` (zeros) and `center_freq`; no angles, polarisation or orientations

## Example:
```
// TDL-B, 300 ns, 2 x 2 ports, 10 realisations, f_D = 100 Hz over 100 ms
auto chan = quadriga_lib::get_channels_tdl("TDL-B", 2, 2, 3.5e9, 10, 1, {300e-9}, {0.1, 1e-3}, 100.0);
// TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
auto c2 = quadriga_lib::get_channels_tdl("TDL-D", 1, 2, 3.5e9, 1, 1, {100e-9, 12.0}, {}, 0.0, 0.0, {}, {}, {60.0, 30.0});
// TDLD30 of TS 38.101-4 with its 2 x 2 LOS matrix, f_D = 75 Hz over 100 ms
const arma::cx_mat H = {{1.0, arma::cx_double(0.0, 1.0)}, {1.0, arma::cx_double(0.0, -1.0)}};
auto c3 = quadriga_lib::get_channels_tdl("TDLD30", 2, 2, 28e9, 1, 1, {}, {0.1, 1e-3}, 75.0, 0.0, {}, H);
// NTN-TDL-A at 2 GHz: a LEO satellite at 600 km seen at 50 degrees (Notes) and a UT at 3 km/h (f_D = 5.56 Hz)
auto c4 = quadriga_lib::get_channels_tdl("NTN-TDL-A", 1, 2, 2e9, 1, 1, {50e-9}, {1e-3, 1e-5}, 5.56, 29.6e3);
```

## Notes:
- **Fading** (7.7.2): with N = `n_sin` and the path power P, a fading path of a port pair is
  `sqrt(P / N) · sum_k exp(j (2π f_D t cos(2π (k + u) / N) + φ_k))`, with u in [0, 1) and the phases φ_k
  drawn anew for each path, port pair and realisation, so they are uncorrelated without `corr`; averaged over
  realisations, the autocorrelation is J0(2π f_D τ). The LOS path is `sqrt(P) · los_matrix · exp(j (2π 0.7 f_D t + φ))`, with one random phase φ per
  realisation for all port pairs. Every coefficient is then multiplied by `exp(j 2π f_s t)`
- **Spatial correlation**: with `corr`, the vector of the port pairs of each fading path is multiplied by the
  Hermitian root L of R (L · L^H = R); the LOS path is not changed. A diagonal other than 1 also sets the power
  of the port pairs, e.g. the array gains of a `corr` from [[get_channels_cdl]]. R must be Hermitian within 1e-6 times its
  largest diagonal value; eigenvalues down to -1e-3 times
  that value, e.g. of the TS matrices printed with 4 digits, are set to 0. A complex matrix `R` `[n, n]` is passed as
  `arma::cx_cube(R.memptr(), n, n, 1)`
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB).
  Beams together with a `corr` from [[get_channels_cdl]] count the arrays twice
- **NTN** (TR 38.811 clause 6.9.2): the NTN-TDL tables hold a satellite elevation of 50 degrees; `ds_kf` for a band,
  scenario and elevation comes from TR 38.811 clause 6.7.2. The beams act on the NTN-CDL rows at this elevation; all
  their departures are equal, so a Tx beam keeps all rows or none. The motion of the satellite shifts all paths by
  `doppler_shift` = (v_sat / c) · (R / (R + h)) · cos α · f_c, with the satellite speed v_sat, the speed of light c, the
  earth radius R, the altitude h, the satellite elevation α and the carrier frequency f_c; the formula gives the
  magnitude, positive for an approaching and negative for a receding satellite, e.g. 29.6 kHz for a LEO satellite at
  h = 600 km (v_sat = 7.5622 km/s, R = 6371 km) at 50 degrees and 2 GHz (Example)
- **Fixed profiles**: the tables of TS 38.101-4 Annex B.2.1, TS 36.101 Tables B.2.1-2 to B.2.1-4 and TS 38.101-5 Annex
  B.2.1, with the delays and powers as printed (`normalize` scales the powers to sum 1); `ds_kf` and the beams are
  errors, all other inputs work. A test case such as TDLA30-10, EVA70 or NTN-TDLA100-200 adds the maximum Doppler shift
  in Hz: `max_doppler` = 10, 70 or 200. TS 38.101-4 derived its profiles from TDL-A to TDL-D with delays rounded to 5 ns
  (2 ns for TDLA10 and TDLD10), merged taps and powers rounded to 0.1 dB, so TDLA30 has 12 taps, where `"TDL-A"` with
  `ds_kf` = 30 ns has 23 at other delays. TS 38.101-5 derived NTN-TDLA100 and NTN-TDLC5 from NTN-TDL-A and NTN-TDL-C in
  the same way, with delays rounded to 5 ns; NTN-TDLC5 corresponds to NTN-TDL-C with K = 8.07 dB (TS 38.101-5
  derived it at 8.05 dB), not its default 10 dB.
  The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is a LOS path and a fading path at delay 0; the TS
  give no LOS Doppler shift, so the 0.7 f_D of TR 38.901 is used. TS 38.101-4 and TS 38.101-5 take the LOS matrix from
  their static channel, in TS 38.101-4 [1 j; 1 −j] for 2 x 2 ports (Example); for more ports, reorder the TS matrix to
  the port order of `corr` (polarisation fastest, see [[spatial_correlation]])
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift)

## See also:
- [[channel]] (the returned objects)
- [[freq_response]] (frequency response of the channels at given subcarriers)
- [[get_channels_cdl]] (the CDL models with antenna arrays)
- [[spatial_correlation]] (the correlation matrices of TS 36.101 and TS 38.101-4 for `corr`)
- [[channel_reverse]] (the uplink)
MD!*/


std::vector<quadriga_lib::channel<double>> quadriga_lib::get_channels_tdl(const std::string &model, arma::uword n_tx, arma::uword n_rx,
                                                                         double center_freq, arma::uword n_drop, arma::sword seed,
                                                                         const double_list &ds_kf, const double_list &time_grid,
                                                                         double max_doppler, double doppler_shift, const arma::cx_cube &corr,
                                                                         const arma::cx_mat &los_matrix, const double_list &tx_beam_deg,
                                                                         const double_list &rx_beam_deg, const double_list &beam_dir_deg,
                                                                         const double_list &window, arma::uword n_sin, bool uplink,
                                                                         bool normalize)
{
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
    if (!std::isfinite(max_doppler) || max_doppler < 0.0)
        throw std::invalid_argument("Input 'max_doppler' must be finite and >= 0.");
    if (!std::isfinite(doppler_shift))
        throw std::invalid_argument("Input 'doppler_shift' must be finite.");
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

    // Random numbers: one seed per realisation (the raw outputs of one generator in order, so that realisation i does
    // not depend on n_drop); per realisation, the LOS phase first, then one seed per row of the printed table, so that
    // a tap keeps its fading when the beams or the window remove other rows. Each path of a realisation has its own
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

    // Coefficients per realisation and path (7.7.2): a fading path is a sum of n_sin waves per port pair with the
    // angles 2 pi (k + u) / N and random phases; the LOS path rotates with 0.7 f_D and the random phase of the
    // realisation; every coefficient is multiplied by exp(j 2 pi f_s t). With corr, the vector of the port pairs of a
    // fading path is multiplied by L at each snapshot. In parallel from 1e4 wave samples or products by L (measured:
    // about 27 ns per sample on one thread, 32 threads 10 to 20 times faster from about 3000 samples)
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

/*!MD
# spatial_correlation
MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models

- The spatial correlation matrix R_spat of the 3GPP test specifications (TS 36.101 and TS 38.101-4, Annex B) for
  uniform linear and cross-polarised panel arrays at the BS and the UT, as input `corr` of [[get_channels_tdl]]
  (TR 38.901 clause 7.7.5.2); the matrices of real arrays come from the output `corr` of [[get_channels_cdl]]
- Ports of each end in the order of the [[generate_antenna]] panels: the polarisation varies fastest, then the row
  (`M_P`), then the column (`N_P`). A port pair has the 0-based index `i_ut + n_ut · i_bs`, the order of a downlink
  `coeff` slice (`i_rx + n_rx · i_tx`). The TS number the antennas with the polarisation slowest and, in 2D arrays,
  the column fastest, so their printed matrices list the pairs in another order
- For the pairs of the BS port (p, m, n) and the UT port (q, k, l), and of (p', m', n') and (q', k', l'), with M, N, K
  and L rows and columns at the BS and the UT:
  $R = \alpha_V^{((m-m')/(M-1))^2} \alpha_H^{((n-n')/(N-1))^2} \beta_V^{((k-k')/(K-1))^2} \beta_H^{((l-l')/(L-1))^2} g$,
  with a factor 1 for a dimension of size 1; g = 0 for q ≠ q', g = 1 for q = q' and p = p', otherwise g = −γ for the
  first and +γ for the second UT polarisation
- The matrix describes the downlink (the BS is the Tx). The `uplink` of [[get_channels_tdl]] reverses the finished
  channel, whose pairs then have the index `i_bs + n_bs · i_ut`; this gives the uplink matrices of TS 36.104 and
  TS 38.104 with the pairs reordered

## Declaration:
```
arma::cx_cube quadriga_lib::spatial_correlation(
    const uint_list &bs_ports,
    const uint_list &ut_ports,
    const double_list &alpha = {},
    const double_list &beta = {},
    double gamma = 0.0);
```

## Inputs:
- **`bs_ports`** — BS ports `{M_P, N_P, P}`: per column (vertical), per row (horizontal), and the number of
  polarisations, 1 or 2 (not the `pol` code of [[generate_antenna]]); missing or zero entries are 1; (N1, N2, P) in
  the TS; at most 4096 port pairs together with `ut_ports`
- **`ut_ports`** — UT ports `{M_P, N_P, P}`, as `bs_ports`
- **`alpha`** *(optional)* — BS correlation `{vertical, horizontal}` (α1 and α2 in the TS), in [0, 1]; one value
  for both; omitted = 0
- **`beta`** *(optional)* — UT correlation `{vertical, horizontal}`, in [0, 1]; one value for both; omitted = 0
- **`gamma`** *(optional)* — Cross-polar correlation γ between the two BS polarisations, in [−1, 1]; no effect with one
  BS polarisation

## Returns:
- Correlation matrix `[n_pair, n_pair, 1]`, `n_pair = n_bs · n_ut`, with imaginary part 0

## Example:
```
// TDLA30-10 with the cross-polarised high correlation, 8 BS and 2 UT ports
const arma::cx_cube R = quadriga_lib::spatial_correlation({4, 1, 2}, {1, 1, 2}, 0.9, 0.9, 0.3);
auto chan = quadriga_lib::get_channels_tdl("TDLA30", 8, 2, 3.5e9, 1, 1, {}, {1.0, 1e-3}, 10.0, 0.0, R);
// Uplink with the medium correlation of TS 38.104, 4 BS ports and 2 UT ports: the inputs describe the downlink
const arma::cx_cube R_ul = quadriga_lib::spatial_correlation({4}, {2}, 0.9, 0.3);
auto ul = quadriga_lib::get_channels_tdl("TDL-A", 4, 2, 3.5e9, 1, 1, {}, {}, 0.0, 0.0, R_ul, {}, {}, {}, {}, {}, 32, true);
```

## Notes:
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

## See also:
- [[get_channels_tdl]] (the TDL channels with this correlation)
- [[get_channels_cdl]] (the correlation of a CDL model between real arrays)
- [[generate_antenna]] (the port order of the panel arrays)
MD!*/

arma::cx_cube quadriga_lib::spatial_correlation(const uint_list &bs_ports, const uint_list &ut_ports, const double_list &alpha,
                                                const double_list &beta, double gamma)
{
    // Ports {M_P, N_P, P} of an end, missing or zero entries are 1; correlations {vertical, horizontal}, one value: both
    auto ports = [](const uint_list &x, const char *name)
    {
        const arma::uvec &v = x.vec();
        arma::uvec p = {1, 1, 1};
        for (arma::uword i = 0; i < v.n_elem && i < 3; ++i)
            p[i] = v[i] == 0 ? 1 : v[i];
        if (v.n_elem > 3 || p[2] > 2)
            throw std::invalid_argument("Input '" + std::string(name) + "' must hold at most 3 entries {M_P, N_P, P}, with P = 1 or 2.");
        return p;
    };
    auto corr = [](const double_list &x, const char *name)
    {
        const arma::vec &v = x.vec();
        if (v.n_elem > 2 || arma::any(v < 0.0 || v > 1.0) || v.has_nan())
            throw std::invalid_argument("Input '" + std::string(name) + "' must be empty or hold 1 or 2 values in [0, 1].");
        return v.n_elem == 0 ? arma::vec{0.0, 0.0} : arma::vec{v[0], v[v.n_elem - 1]};
    };
    const arma::uvec bs = ports(bs_ports, "bs_ports"), ut = ports(ut_ports, "ut_ports");
    if ((double)bs[0] * (double)bs[1] * (double)bs[2] * (double)ut[0] * (double)ut[1] * (double)ut[2] > 4096.0) // 256 MiB
        throw std::invalid_argument("Inputs 'bs_ports' and 'ut_ports' must give at most 4096 port pairs.");
    const arma::vec a = corr(alpha, "alpha"), b = corr(beta, "beta");
    if (!(gamma >= -1.0 && gamma <= 1.0))
        throw std::invalid_argument("Input 'gamma' must be finite and in [-1, 1].");

    // Correlation of the indices i and j of a dimension of size N: c^(((i - j) / (N - 1))^2), 1 for i = j (0^0 = 1)
    auto f = [](double c, arma::uword i, arma::uword j, arma::uword N)
    {
        if (i == j)
            return 1.0;
        const double d = ((double)i - (double)j) / (double)(N - 1);
        return std::pow(c, d * d);
    };

    // Port i of an end {M, N, P} in the order of generate_antenna: polarisation i % P, row (i / P) % M, column i / (P M).
    // R of the pairs (BS port x, UT port y) and (x', y'), pair index y + n_ut x, is the product of the four Toeplitz
    // factors and g: 0 for different UT polarisations, 1 for equal BS polarisations, else -gamma for the first UT
    // polarisation and +gamma for the second (TS 38.101-4 and TS 36.101, cross-polarised arrays)
    const arma::uword n_bs = bs[0] * bs[1] * bs[2], n_ut = ut[0] * ut[1] * ut[2], n = n_bs * n_ut;
    arma::cx_cube R(n, n, 1, arma::fill::zeros);
    for (arma::uword x2 = 0; x2 < n_bs; ++x2)
        for (arma::uword y2 = 0; y2 < n_ut; ++y2)
            for (arma::uword x = 0; x < n_bs; ++x)
                for (arma::uword y = 0; y < n_ut; ++y)
                {
                    const arma::uword p = x % bs[2], p2 = x2 % bs[2], q = y % ut[2], q2 = y2 % ut[2];
                    if (q != q2)
                        continue;
                    const double g = p == p2 ? 1.0 : (q == 0 ? -gamma : gamma);
                    R(y + n_ut * x, y2 + n_ut * x2, 0) =
                        g * f(a[0], (x / bs[2]) % bs[0], (x2 / bs[2]) % bs[0], bs[0]) * f(a[1], x / (bs[2] * bs[0]), x2 / (bs[2] * bs[0]), bs[1]) *
                        f(b[0], (y / ut[2]) % ut[0], (y2 / ut[2]) % ut[0], ut[0]) * f(b[1], y / (ut[2] * ut[0]), y2 / (ut[2] * ut[0]), ut[1]);
                }
    return R;
}
