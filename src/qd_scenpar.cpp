// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_gbsm.hpp"
#include "qd_csv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Validation classes of the scenario parameters
enum qd_scenpar_class : unsigned char
{
    QD_ANY,        // Any value except NaN
    QD_REAL,       // Any value except NaN; same rule as QD_ANY, kept apart to mirror the MATLAB reference
    QD_NONNEG,     // Finite and >= 0
    QD_POS,        // Finite and > 0
    QD_INT_POS,    // Integer from 1 to 1000
    QD_INT_NONNEG, // Integer from 0 to 1000
    QD_CORR,       // In [-1, 1]
    QD_UNIT,       // In [0, 1]
    QD_BOOL        // 0 or 1
};

// One entry of the key table
struct qd_scenpar_key
{
    const char *name;     // Key name as written in the conf file
    double def;           // Default value
    qd_scenpar_class cls; // Validation class
    signed char row, col; // Position in the upper triangle of the LSP cross-correlation matrix, -1 = none
    unsigned char sec;    // Section in a written conf file, see 'qd_conf_sections'
    unsigned char par;    // Paragraph within the section; written in table order, separated by a blank line
    const char *comment;  // Comment after the value in a written conf file, with the unit in brackets
};

static const double QD_INF = std::numeric_limits<double>::infinity();

// Key table: the single source of truth for names, canonical order, defaults and validation classes
// - 138 numeric legacy keys in the order of QuaDRiGa's 'set_scenario_table.m', then the 33 keys for TR 38.901 v19.5.0
// - The legacy key 'GR_epsilon' is not supported: a real value has no use, the relative permittivity of the ground is complex
// - 'SubpathMethod' is not a key: conf_file_read accepts the line 'SubpathMethod = legacy' of QuaDRiGa's files and
//   ignores it
// - LSP order of the cross-correlation matrix: DS, KF, SF, ASD, ASA, ESD, ESA, XPR
static const qd_scenpar_key qd_scenpar_keys[] = {
    {"NumClusters", 6.0, QD_INT_POS, -1, -1, 3, 1, "number of clusters"},
    {"NumSubPaths", 20.0, QD_INT_POS, -1, -1, 3, 1, "number of paths per (NLOS) cluster"},
    {"DS_mu", -6.0, QD_REAL, -1, -1, 0, 1, "delay spread [log10(s)]"},
    {"DS_sigma", 0.5, QD_REAL, -1, -1, 0, 1, "delay spread STD [log10(s)]"},
    {"DS_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "DS decorrelation distance [m]"},
    {"DS_omega", 0.0, QD_ANY, -1, -1, 0, 1, "reference frequency offset for the DS [GHz]"},
    {"DS_gamma", 0.0, QD_REAL, -1, -1, 0, 1, "freq.-dep. of DS [log10(s)/log10(GHz)]"},
    {"DS_epsilon", 0.0, QD_ANY, -1, -1, 0, 1, "TX-RX 2D dist.-dep. of DS [log10(s)/log10(m)]"},
    {"DS_zeta", 0.0, QD_ANY, -1, -1, 0, 1, "TX height-dep. of DS [log10(s)/log10(m)]"},
    {"DS_alpha", 0.0, QD_ANY, -1, -1, 0, 1, "elevation-dep. of DS [log10(s)/log10(rad)]"},
    {"DS_delta", 0.0, QD_REAL, -1, -1, 0, 1, "freq.-dep. of DS STD [log10(s)/log10(GHz)]"},
    {"DS_kappa", 0.0, QD_ANY, -1, -1, 0, 1, "TX-RX 2D dist.-dep. of DS STD [log10(s)/log10(m)]"},
    {"DS_tau", 0.0, QD_ANY, -1, -1, 0, 1, "TX height-dep. of DS STD [log10(s)/log10(m)]"},
    {"DS_beta", 0.0, QD_ANY, -1, -1, 0, 1, "elevation-dep. of DS STD [log10(s)/log10(rad)]"},
    {"AS_D_mu", 1.0, QD_REAL, -1, -1, 0, 4, "azimuth of departure angle spread [log10(deg)]"},
    {"AS_D_sigma", 0.2, QD_REAL, -1, -1, 0, 4, "azimuth of departure angle spread STD [log10(deg)]"},
    {"AS_D_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "ASD decorrelation distance [m]"},
    {"AS_D_omega", 0.0, QD_ANY, -1, -1, 0, 4, "reference frequency offset for the ASD [GHz]"},
    {"AS_D_gamma", 0.0, QD_REAL, -1, -1, 0, 4, "freq.-dep. of ASD [log10(deg)/log10(GHz)]"},
    {"AS_D_epsilon", 0.0, QD_ANY, -1, -1, 0, 4, "TX-RX 2D dist.-dep. of ASD [log10(deg)/log10(m)]"},
    {"AS_D_zeta", 0.0, QD_ANY, -1, -1, 0, 4, "TX height-dep. of ASD [log10(deg)/log10(m)]"},
    {"AS_D_alpha", 0.0, QD_ANY, -1, -1, 0, 4, "elevation-dep. of ASD [log10(deg)/log10(rad)]"},
    {"AS_D_delta", 0.0, QD_REAL, -1, -1, 0, 4, "freq.-dep. of ASD STD [log10(deg)/log10(GHz)]"},
    {"AS_D_kappa", 0.0, QD_ANY, -1, -1, 0, 4, "TX-RX 2D dist.-dep. of ASD STD [log10(deg)/log10(m)]"},
    {"AS_D_tau", 0.0, QD_ANY, -1, -1, 0, 4, "TX height-dep. of ASD STD [log10(deg)/log10(m)]"},
    {"AS_D_beta", 0.0, QD_ANY, -1, -1, 0, 4, "elevation-dep. of ASD STD [log10(deg)/log10(rad)]"},
    {"AS_A_mu", 1.0, QD_REAL, -1, -1, 0, 5, "azimuth of arrival angle spread [log10(deg)]"},
    {"AS_A_sigma", 0.2, QD_REAL, -1, -1, 0, 5, "azimuth of arrival angle spread STD [log10(deg)]"},
    {"AS_A_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "ASA decorrelation distance [m]"},
    {"AS_A_omega", 0.0, QD_ANY, -1, -1, 0, 5, "reference frequency offset for the ASA [GHz]"},
    {"AS_A_gamma", 0.0, QD_REAL, -1, -1, 0, 5, "freq.-dep. of ASA [log10(deg)/log10(GHz)]"},
    {"AS_A_epsilon", 0.0, QD_ANY, -1, -1, 0, 5, "TX-RX 2D dist.-dep. of ASA [log10(deg)/log10(m)]"},
    {"AS_A_zeta", 0.0, QD_ANY, -1, -1, 0, 5, "TX height-dep. of ASA [log10(deg)/log10(m)]"},
    {"AS_A_alpha", 0.0, QD_ANY, -1, -1, 0, 5, "elevation-dep. of ASA [log10(deg)/log10(rad)]"},
    {"AS_A_delta", 0.0, QD_REAL, -1, -1, 0, 5, "freq.-dep. of ASA STD [log10(deg)/log10(GHz)]"},
    {"AS_A_kappa", 0.0, QD_ANY, -1, -1, 0, 5, "TX-RX 2D dist.-dep. of ASA STD [log10(deg)/log10(m)]"},
    {"AS_A_tau", 0.0, QD_ANY, -1, -1, 0, 5, "TX height-dep. of ASA STD [log10(deg)/log10(m)]"},
    {"AS_A_beta", 0.0, QD_ANY, -1, -1, 0, 5, "elevation-dep. of ASA STD [log10(deg)/log10(rad)]"},
    {"ES_D_mu", 0.3, QD_REAL, -1, -1, 0, 6, "elevation of departure angle spread [log10(deg)]"},
    {"ES_D_sigma", 0.2, QD_REAL, -1, -1, 0, 6, "elevation of departure angle spread STD [log10(deg)]"},
    {"ES_D_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "ESD decorrelation distance [m]"},
    {"ES_D_omega", 0.0, QD_ANY, -1, -1, 0, 6, "reference frequency offset for the ESD [GHz]"},
    {"ES_D_gamma", 0.0, QD_REAL, -1, -1, 0, 6, "freq.-dep. of ESD [log10(deg)/log10(GHz)]"},
    {"ES_D_epsilon", 0.0, QD_ANY, -1, -1, 0, 6, "TX-RX 2D dist.-dep. of ESD [log10(deg)/log10(m)]"},
    {"ES_D_zeta", 0.0, QD_ANY, -1, -1, 0, 6, "TX height-dep. of ESD [log10(deg)/log10(m)]"},
    {"ES_D_alpha", 0.0, QD_ANY, -1, -1, 0, 6, "elevation-dep. of ESD [log10(deg)/log10(rad)]"},
    {"ES_D_delta", 0.0, QD_REAL, -1, -1, 0, 6, "freq.-dep. of ESD STD [log10(deg)/log10(GHz)]"},
    {"ES_D_kappa", 0.0, QD_ANY, -1, -1, 0, 6, "TX-RX 2D dist.-dep. of ESD STD [log10(deg)/log10(m)]"},
    {"ES_D_tau", 0.0, QD_ANY, -1, -1, 0, 6, "TX height-dep. of ESD STD [log10(deg)/log10(m)]"},
    {"ES_D_beta", 0.0, QD_ANY, -1, -1, 0, 6, "elevation-dep. of ESD STD [log10(deg)/log10(rad)]"},
    {"ES_D_mu_A", 0.0, QD_REAL, -1, -1, 0, 6, "TX-RX 2D dist.-dep. of ESD [log10(deg)/km]"},
    {"ES_D_mu_min", -QD_INF, QD_REAL, -1, -1, 0, 6, "minimum ESD reference value [log10(deg)]"},
    {"ES_A_mu", 0.3, QD_REAL, -1, -1, 0, 7, "elevation of arrival angle spread [log10(deg)]"},
    {"ES_A_sigma", 0.2, QD_REAL, -1, -1, 0, 7, "elevation of arrival angle spread STD [log10(deg)]"},
    {"ES_A_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "ESA decorrelation distance [m]"},
    {"ES_A_omega", 0.0, QD_ANY, -1, -1, 0, 7, "reference frequency offset for the ESA [GHz]"},
    {"ES_A_gamma", 0.0, QD_REAL, -1, -1, 0, 7, "freq.-dep. of ESA [log10(deg)/log10(GHz)]"},
    {"ES_A_epsilon", 0.0, QD_ANY, -1, -1, 0, 7, "TX-RX 2D dist.-dep. of ESA [log10(deg)/log10(m)]"},
    {"ES_A_zeta", 0.0, QD_ANY, -1, -1, 0, 7, "TX height-dep. of ESA [log10(deg)/log10(m)]"},
    {"ES_A_alpha", 0.0, QD_ANY, -1, -1, 0, 7, "elevation-dep. of ESA [log10(deg)/log10(rad)]"},
    {"ES_A_delta", 0.0, QD_REAL, -1, -1, 0, 7, "freq.-dep. of ESA STD [log10(deg)/log10(GHz)]"},
    {"ES_A_kappa", 0.0, QD_ANY, -1, -1, 0, 7, "TX-RX 2D dist.-dep. of ESA STD [log10(deg)/log10(m)]"},
    {"ES_A_tau", 0.0, QD_ANY, -1, -1, 0, 7, "TX height-dep. of ESA STD [log10(deg)/log10(m)]"},
    {"ES_A_beta", 0.0, QD_ANY, -1, -1, 0, 7, "elevation-dep. of ESA STD [log10(deg)/log10(rad)]"},
    {"SF_sigma", 8.0, QD_REAL, -1, -1, 0, 3, "Shadow Fading STD [dB]"},
    {"SF_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "SF decorrelation distance [m]"},
    {"SF_omega", 0.0, QD_ANY, -1, -1, 0, 3, "reference frequency offset for the SF [GHz]"},
    {"SF_delta", 0.0, QD_REAL, -1, -1, 0, 3, "freq.-dep. of SF STD [dB/log10(GHz)]"},
    {"SF_kappa", 0.0, QD_ANY, -1, -1, 0, 3, "TX-RX 2D dist.-dep. of SF STD [dB/log10(m)]"},
    {"SF_tau", 0.0, QD_ANY, -1, -1, 0, 3, "TX height-dep. of SF STD [dB/log10(m)]"},
    {"SF_beta", 0.0, QD_ANY, -1, -1, 0, 3, "elevation-dep. of SF STD [dB/log10(rad)]"},
    {"KF_mu", 0.0, QD_REAL, -1, -1, 0, 2, "Ricean K-factor [dB]"},
    {"KF_sigma", 0.0, QD_REAL, -1, -1, 0, 2, "Ricean K-factor STD [dB]"},
    {"KF_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "KF decorrelation distance [m]"},
    {"KF_omega", 0.0, QD_ANY, -1, -1, 0, 2, "reference frequency offset for the KF [GHz]"},
    {"KF_gamma", 0.0, QD_REAL, -1, -1, 0, 2, "freq.-dep. of KF [dB/log10(GHz)]"},
    {"KF_epsilon", 0.0, QD_ANY, -1, -1, 0, 2, "TX-RX 2D dist.-dep. of KF [dB/log10(m)]"},
    {"KF_zeta", 0.0, QD_ANY, -1, -1, 0, 2, "TX height-dep. of KF [dB/log10(m)]"},
    {"KF_alpha", 0.0, QD_ANY, -1, -1, 0, 2, "elevation-dep. of KF [dB/log10(rad)]"},
    {"KF_delta", 0.0, QD_REAL, -1, -1, 0, 2, "freq.-dep. of KF STD [dB/log10(GHz)]"},
    {"KF_kappa", 0.0, QD_ANY, -1, -1, 0, 2, "TX-RX 2D dist.-dep. of KF STD [dB/log10(m)]"},
    {"KF_tau", 0.0, QD_ANY, -1, -1, 0, 2, "TX height-dep. of KF STD [dB/log10(m)]"},
    {"KF_beta", 0.0, QD_ANY, -1, -1, 0, 2, "elevation-dep. of KF STD [dB/log10(rad)]"},
    {"XPR_mu", 0.0, QD_REAL, -1, -1, 0, 8, "cross-polarization ratio [dB]"},
    {"XPR_sigma", 10.0, QD_REAL, -1, -1, 0, 8, "cross-polarization ratio STD [dB]"},
    {"XPR_lambda", 20.0, QD_NONNEG, -1, -1, 1, 1, "XPR decorrelation distance [m]"},
    {"XPR_omega", 0.0, QD_ANY, -1, -1, 0, 8, "reference frequency offset for the XPR [GHz]"},
    {"XPR_gamma", 0.0, QD_REAL, -1, -1, 0, 8, "freq.-dep. of XPR [dB/log10(GHz)]"},
    {"XPR_epsilon", 0.0, QD_ANY, -1, -1, 0, 8, "TX-RX 2D dist.-dep. of XPR [dB/log10(m)]"},
    {"XPR_zeta", 0.0, QD_ANY, -1, -1, 0, 8, "TX height-dep. of XPR [dB/log10(m)]"},
    {"XPR_alpha", 0.0, QD_ANY, -1, -1, 0, 8, "elevation-dep. of XPR [dB/log10(rad)]"},
    {"XPR_delta", 0.0, QD_REAL, -1, -1, 0, 8, "freq.-dep. of XPR STD [dB/log10(GHz)]"},
    {"XPR_kappa", 0.0, QD_ANY, -1, -1, 0, 8, "TX-RX 2D dist.-dep. of XPR STD [dB/log10(m)]"},
    {"XPR_tau", 0.0, QD_ANY, -1, -1, 0, 8, "TX height-dep. of XPR STD [dB/log10(m)]"},
    {"XPR_beta", 0.0, QD_ANY, -1, -1, 0, 8, "elevation-dep. of XPR STD [dB/log10(rad)]"},
    {"r_DS", 2.0, QD_POS, -1, -1, 3, 2, "delay scaling factor"},
    {"PerClusterDS", 0.0, QD_NONNEG, -1, -1, 3, 3, "cluster delay spread [ns]"},
    {"PerClusterDS_gamma", 0.0, QD_REAL, -1, -1, 3, 3, "freq.-dep. of cluster delay spread [ns/log10(GHz)]"},
    {"PerClusterDS_min", 0.0, QD_NONNEG, -1, -1, 3, 3, "minimum cluster delay spread [ns]"},
    {"PerClusterAS_D", 0.0, QD_NONNEG, -1, -1, 3, 3, "cluster azimuth of departure angle spread [deg]"},
    {"PerClusterAS_A", 0.0, QD_NONNEG, -1, -1, 3, 3, "cluster azimuth of arrival angle spread [deg]"},
    {"PerClusterES_D", 0.0, QD_NONNEG, -1, -1, 3, 3, "cluster elevation of departure angle spread [deg]"},
    {"PerClusterES_A", 0.0, QD_NONNEG, -1, -1, 3, 3, "cluster elevation of arrival angle spread [deg]"},
    {"absTOA_mu", -100.0, QD_REAL, -1, -1, 6, 1, "absolute time of arrival offset reference value [log10(s)]"},
    {"absTOA_sigma", 0.0, QD_REAL, -1, -1, 6, 1, "absolute time of arrival offset reference STD [log10(s)]"},
    {"absTOA_lambda", 0.0, QD_NONNEG, -1, -1, 6, 1, "absolute time of arrival offset decorrelation distance [m]"},
    {"LOS_scatter_radius", 0.0, QD_NONNEG, -1, -1, 3, 1, "not used"},
    {"SC_lambda", 0.0, QD_NONNEG, -1, -1, 4, 1, "decorrelation distance [m]; 0 = 0.1 m"},
    {"LNS_ksi", 3.0, QD_NONNEG, -1, -1, 3, 2, "per cluster shadowing STD [dB]"},
    {"GR_enabled", 0.0, QD_BOOL, -1, -1, 5, 1, "Enables the explicit ground reflection model"},
    {"asD_ds", 0.0, QD_CORR, 0, 3, 2, 1, "DS vs. ASD"},
    {"asA_ds", 0.0, QD_CORR, 0, 4, 2, 1, "DS vs. ASA"},
    {"asA_sf", 0.0, QD_CORR, 2, 4, 2, 1, "SF vs. ASA"},
    {"asD_sf", 0.0, QD_CORR, 2, 3, 2, 1, "SF vs. ASD"},
    {"ds_sf", 0.0, QD_CORR, 0, 2, 2, 1, "DS vs. SF"},
    {"asD_asA", 0.0, QD_CORR, 3, 4, 2, 1, "ASD vs. ASA"},
    {"asD_kf", 0.0, QD_CORR, 1, 3, 2, 1, "KF vs. ASD"},
    {"asA_kf", 0.0, QD_CORR, 1, 4, 2, 1, "KF vs. ASA"},
    {"ds_kf", 0.0, QD_CORR, 0, 1, 2, 1, "DS vs. KF"},
    {"sf_kf", 0.0, QD_CORR, 1, 2, 2, 1, "KF vs. SF"},
    {"esD_ds", 0.0, QD_CORR, 0, 5, 2, 1, "DS vs. ESD"},
    {"esA_ds", 0.0, QD_CORR, 0, 6, 2, 1, "DS vs. ESA"},
    {"esA_sf", 0.0, QD_CORR, 2, 6, 2, 1, "SF vs. ESA"},
    {"esD_sf", 0.0, QD_CORR, 2, 5, 2, 1, "SF vs. ESD"},
    {"esD_esA", 0.0, QD_CORR, 5, 6, 2, 1, "ESD vs. ESA"},
    {"esD_asD", 0.0, QD_CORR, 3, 5, 2, 1, "ASD vs. ESD"},
    {"esD_asA", 0.0, QD_CORR, 4, 5, 2, 1, "ASA vs. ESD"},
    {"esA_asD", 0.0, QD_CORR, 3, 6, 2, 1, "ASD vs. ESA"},
    {"esA_asA", 0.0, QD_CORR, 4, 6, 2, 1, "ASA vs. ESA"},
    {"esD_kf", 0.0, QD_CORR, 1, 5, 2, 1, "KF vs. ESD"},
    {"esA_kf", 0.0, QD_CORR, 1, 6, 2, 1, "KF vs. ESA"},
    {"xpr_ds", 0.0, QD_CORR, 0, 7, 2, 1, "DS vs. XPR"},
    {"xpr_kf", 0.0, QD_CORR, 1, 7, 2, 1, "KF vs. XPR"},
    {"xpr_sf", 0.0, QD_CORR, 2, 7, 2, 1, "SF vs. XPR"},
    {"xpr_asd", 0.0, QD_CORR, 3, 7, 2, 1, "ASD vs. XPR"},
    {"xpr_asa", 0.0, QD_CORR, 4, 7, 2, 1, "ASA vs. XPR"},
    {"xpr_esd", 0.0, QD_CORR, 5, 7, 2, 1, "ESD vs. XPR"},
    {"xpr_esa", 0.0, QD_CORR, 6, 7, 2, 1, "ESA vs. XPR"},
    // New keys for 3GPP TR 38.901 v19.5.0
    {"LSP_fc_min", 0.0, QD_NONNEG, -1, -1, 0, 9, "lower limit of fc for the frequency-dependent terms [GHz]"},
    {"ES_D_mu_B", 0.0, QD_REAL, -1, -1, 0, 6, "RX height-dep. of ESD [log10(deg)/m]"},
    {"ES_D_mu_C", 0.0, QD_REAL, -1, -1, 0, 6, "dep. of ESD on abs(hUT - hBS) [log10(deg)/m]"},
    {"ES_D_mu_D", 0.0, QD_REAL, -1, -1, 0, 6, "dep. of ESD on max(hUT - hBS, 0) [log10(deg)/m]"},
    {"EoD_offset_e", 0.0, QD_REAL, -1, -1, 8, 1, "constant of the EoD offset [deg]; TR value with opposite sign"},
    {"EoD_offset_e_gamma", 0.0, QD_REAL, -1, -1, 8, 1, "freq.-dep. of the constant [deg/log10(GHz)]; TR value with opposite sign"},
    {"EoD_offset_a", 0.0, QD_REAL, -1, -1, 8, 1, "distance exponent"},
    {"EoD_offset_a_gamma", 0.0, QD_REAL, -1, -1, 8, 1, "freq.-dep. of the distance exponent [1/log10(GHz)]"},
    {"EoD_offset_b", 0.0, QD_NONNEG, -1, -1, 8, 1, "minimum 2D distance [m]; 0 = no power term"},
    {"EoD_offset_c", 0.0, QD_REAL, -1, -1, 8, 1, "constant of the exponent"},
    {"EoD_offset_c_gamma", 0.0, QD_REAL, -1, -1, 8, 1, "freq.-dep. of the exponent [1/log10(GHz)]"},
    {"EoD_offset_c_hUT", 0.0, QD_REAL, -1, -1, 8, 1, "RX height-dep. of the exponent [1/m]"},
    {"EoD_offset_hcl", 0.0, QD_NONNEG, -1, -1, 8, 1, "clutter height [m] of the geometric EoD offset; 0 = disabled"},
    {"PerClusterDS_fc_min", 0.0, QD_NONNEG, -1, -1, 3, 3, "lower limit of fc for the cluster delay spread [GHz]"},
    {"PerClusterES_D_scale", 0.0, QD_NONNEG, -1, -1, 3, 3, "cluster ESD as fraction of 10^(ESD mean); 0 = use PerClusterES_D"},
    {"absTOA_Lmax", 0.0, QD_NONNEG, -1, -1, 6, 1, "largest room dimension L [m]; the excess delay is bounded by 2L/c; 0 = no bound"},
    {"NumClusters_min", 0.0, QD_INT_NONNEG, -1, -1, 3, 1, "lower end of the cluster-count range, counted like NumClusters"},
    {"NF_k1", 0.0, QD_INT_NONNEG, -1, -1, 9, 1, "number of strongest clusters with scaling factor 1"},
    {"NF_alpha", 0.0, QD_NONNEG, -1, -1, 9, 1, "parameter alpha of the Beta distribution"},
    {"NF_beta", 0.0, QD_NONNEG, -1, -1, 9, 1, "parameter beta of the Beta distribution"},
    {"SNS_mu", 0.0, QD_UNIT, -1, -1, 9, 2, "mean of the probability Pr_sns"},
    {"SNS_sigma", 0.0, QD_NONNEG, -1, -1, 9, 2, "STD of the probability Pr_sns"},
    {"SNS_A", 0.0, QD_NONNEG, -1, -1, 9, 2, "visibility region parameter A"},
    {"SNS_B", 0.0, QD_NONNEG, -1, -1, 9, 2, "visibility region parameter B"},
    {"SNS_R", 0.0, QD_NONNEG, -1, -1, 9, 2, "visibility region parameter R [dB]"},
    {"SNS_delta_var", 0.0, QD_NONNEG, -1, -1, 9, 2, "variance of the visibility region parameter delta"},
    {"PolVar_sigma", 0.0, QD_NONNEG, -1, -1, 9, 3, "STD of the polarization variability powers [dB]"},
    // TR 38.901 v19.5.0: LOS/indoor state correlation distances, maximum indoor distance, InF delay-spread terms
    {"LOS_state_lambda", 0.0, QD_NONNEG, -1, -1, 4, 2, "decorrelation distance of the LOS/NLOS state [m], stated in the NLOS file of a scenario; 0 = not stated here"},
    {"IO_state_lambda", 0.0, QD_NONNEG, -1, -1, 4, 2, "decorrelation distance of the indoor/outdoor state [m], stated in the O2I files of a scenario; 0 = not stated here"},
    {"O2I_d2D_in_max", 0.0, QD_NONNEG, -1, -1, 3, 4, "maximum indoor 2D distance of O2I UTs [m]; 0 = not stated"},
    {"DS_VS", 0.0, QD_NONNEG, -1, -1, 0, 1, "volume-to-surface ratio V/S of the hall [m]; 0 = no V/S term"},
    {"DS_VS_a", 0.0, QD_NONNEG, -1, -1, 0, 1, "factor a of the DS term log10(a V/S + b) [1/m]"},
    {"DS_VS_b", 0.0, QD_NONNEG, -1, -1, 0, 1, "offset b of the DS term log10(a V/S + b)"},
};

static const arma::uword qd_scenpar_n_key = sizeof(qd_scenpar_keys) / sizeof(qd_scenpar_keys[0]);

// Index of a key in the key table, qd_scenpar_n_key if the name is not known
static arma::uword qd_scenpar_find(const std::string &name)
{
    for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
        if (name == qd_scenpar_keys[i].name)
            return i;
    return qd_scenpar_n_key;
}

// Value check of one key; returns the rule as text if the value violates it, nullptr if it passes
static const char *qd_scenpar_check_value(qd_scenpar_class cls, double v)
{
    switch (cls)
    {
    case QD_ANY:
    case QD_REAL:
        return std::isnan(v) ? "must not be NaN" : nullptr;
    case QD_NONNEG:
        return (v >= 0.0 && std::isfinite(v)) ? nullptr : "must be finite and >= 0";
    case QD_POS:
        return (v > 0.0 && std::isfinite(v)) ? nullptr : "must be finite and > 0";
    case QD_INT_POS:
        return (v >= 1.0 && v <= 1000.0 && std::floor(v) == v) ? nullptr : "must be an integer from 1 to 1000";
    case QD_INT_NONNEG:
        return (v >= 0.0 && v <= 1000.0 && std::floor(v) == v) ? nullptr : "must be an integer from 0 to 1000";
    case QD_CORR:
        return (v >= -1.0 && v <= 1.0) ? nullptr : "must be in the range from -1 to 1";
    case QD_UNIT:
        return (v >= 0.0 && v <= 1.0) ? nullptr : "must be in the range from 0 to 1";
    case QD_BOOL:
        return (v == 0.0 || v == 1.0) ? nullptr : "must be 0 or 1";
    }
    return nullptr;
}

// Value checks of a complete parameter set, 'val' has qd_scenpar_n_key elements in table order
// - 'fn' and 'line' (1-based line per key, 0 = not in the file) are used for the messages of the file reader
// - Throws at the first violation: std::invalid_argument for a parameter set from the arguments, std::runtime_error
//   with file name and line for one read from a file
static void qd_scenpar_check(const double *val, const std::string &fn = "", const arma::uword *line = nullptr)
{
    // From the reader a failing key always has a line: defaults pass every check, the cross-key checks name a key
    // that was set in the file
    auto fail = [&fn, line](arma::uword i_key, const std::string &msg)
    {
        if (fn.empty())
            throw std::invalid_argument(msg);
        throw std::runtime_error(fn + ", line " + std::to_string(line == nullptr ? 0 : line[i_key]) + ": " + msg);
    };

    for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
    {
        const char *rule = qd_scenpar_check_value(qd_scenpar_keys[i].cls, val[i]);
        if (rule != nullptr)
            fail(i, std::string("Value of '") + qd_scenpar_keys[i].name + "' " + rule + ".");
    }

    // Checks that involve two keys
    const arma::uword i_ncl = qd_scenpar_find("NumClusters"), i_min = qd_scenpar_find("NumClusters_min");
    if (val[i_min] > val[i_ncl])
        fail(i_min, "Value of 'NumClusters_min' must not exceed 'NumClusters'.");

    const arma::uword i_alpha = qd_scenpar_find("NF_alpha"), i_beta = qd_scenpar_find("NF_beta");
    if ((val[i_alpha] > 0.0) != (val[i_beta] > 0.0))
        fail(val[i_alpha] > 0.0 ? i_alpha : i_beta, "Values of 'NF_alpha' and 'NF_beta' must be both 0 or both > 0.");

    const arma::uword i_vs = qd_scenpar_find("DS_VS"), i_vsa = qd_scenpar_find("DS_VS_a"), i_vsb = qd_scenpar_find("DS_VS_b");
    if (val[i_vs] > 0.0 && val[i_vsa] == 0.0 && val[i_vsb] == 0.0)
        fail(i_vs, "Values of 'DS_VS_a' and 'DS_VS_b' must not both be 0 if 'DS_VS' is > 0.");
}

// LSP cross-correlation matrix from a complete parameter set, 'X' has 64 elements (8 x 8, symmetric)
// - Returns true if the matrix is positive definite: all 8 pivots of the Cholesky factorization are > 0
static bool qd_scenpar_xcorr(const double *val, double *X)
{
    for (int i = 0; i < 64; ++i)
        X[i] = (i % 9 == 0) ? 1.0 : 0.0;

    for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
        if (qd_scenpar_keys[i].row >= 0)
        {
            const int r = qd_scenpar_keys[i].row, c = qd_scenpar_keys[i].col;
            X[c * 8 + r] = val[i];
            X[r * 8 + c] = val[i];
        }

    // Cholesky factorization; a NaN pivot fails the test
    double L[64];
    return qd_gbsm_chol8(X, L);
}

// Write the optional outputs that both validators share
static void qd_scenpar_write(const double *X, arma::mat *lsp_xcorr, std::vector<std::string> *key_order)
{
    if (lsp_xcorr != nullptr)
    {
        lsp_xcorr->set_size(8, 8);
        std::memcpy(lsp_xcorr->memptr(), X, 64 * sizeof(double));
    }
    if (key_order != nullptr)
    {
        key_order->resize(qd_scenpar_n_key);
        for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
            (*key_order)[i] = qd_scenpar_keys[i].name;
    }
}

static inline bool qd_conf_is_space(char c) { return c == ' ' || c == '\t'; }

static inline bool qd_conf_is_name_char(char c)
{
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}

// True if 's' is one token of the characters A-Z, a-z, 0-9 and '_' (letters only if 'letters_only')
static bool qd_conf_is_name(const std::string &s, bool letters_only = false)
{
    if (s.empty())
        return false;
    for (char c : s)
        if (!qd_conf_is_name_char(c) || (letters_only && ((c >= '0' && c <= '9') || c == '_')))
            return false;
    return true;
}

static std::string qd_conf_trim(const std::string &s, size_t b, size_t e)
{
    while (b < e && qd_conf_is_space(s[b]))
        ++b;
    while (e > b && qd_conf_is_space(s[e - 1]))
        --e;
    return s.substr(b, e - b);
}

// Split a file into lines at '\n' and remove one trailing '\r' per line; a UTF-8 byte order mark at the start of the
// file is removed
static std::vector<std::string> qd_conf_read_lines(const std::string &fn)
{
    std::error_code ec;
    std::ifstream file(fn, std::ios::in | std::ios::binary);
    if (!file.is_open() || std::filesystem::is_directory(fn, ec))
        throw std::runtime_error("Cannot open file '" + fn + "'.");

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        lines.push_back(line);
    }
    if (!lines.empty() && lines[0].compare(0, 3, "\xEF\xBB\xBF") == 0)
        lines[0].erase(0, 3);
    return lines;
}

// Split one line into key and value
// - Returns 0 for a blank or comment line, 1 for an assignment, 2 if there is no '=', 3 if the text before the
//   '=' is not exactly one name
// - The comment (from the first '%') is removed first; 'value' is the trimmed text after the first '='
static int qd_conf_split_line(const std::string &line, std::string &key, std::string &value)
{
    size_t end = line.find('%');
    if (end == std::string::npos)
        end = line.size();

    const std::string text = qd_conf_trim(line, 0, end);
    if (text.empty())
        return 0;

    const size_t eq = text.find('=');
    if (eq == std::string::npos)
        return 2;

    key = qd_conf_trim(text, 0, eq);
    value = qd_conf_trim(text, eq + 1, text.size());
    return qd_conf_is_name(key) ? 1 : 3;
}

// Split a value at white space
static std::vector<std::string> qd_conf_tokens(const std::string &value)
{
    std::vector<std::string> tok;
    size_t i = 0;
    while (i < value.size())
    {
        while (i < value.size() && qd_conf_is_space(value[i]))
            ++i;
        size_t j = i;
        while (j < value.size() && !qd_conf_is_space(value[j]))
            ++j;
        if (j > i)
            tok.push_back(value.substr(i, j - i));
        i = j;
    }
    return tok;
}

// Result of 'qd_conf_parse_number'
enum qd_conf_num : unsigned char
{
    QD_NUM_OK,      // A number; 'v' is set
    QD_NUM_INVALID, // Not a number by the grammar
    QD_NUM_RANGE    // Beyond the range of a double
};

// Parse one number token (grammar and conversion in qd_csv.hpp): [+-] digits [. digits] [e|E [+-] digits], with at
// least one digit before the exponent, or [+-] Inf in any case; anything else (NaN, complex, hex, trailing text) is
// QD_NUM_INVALID
// - A number beyond the range of a double is QD_NUM_RANGE; a number below the smallest subnormal is the 0 with its
//   sign, which is what strtod returns in the C locale
// - 'v' is written only for QD_NUM_OK
static qd_conf_num qd_conf_parse_number(const std::string &s, double &v)
{
    switch (qd_csv::parse_number(s, v, false))
    {
    case qd_csv::number_status::ok:
        return QD_NUM_OK;
    case qd_csv::number_status::range:
        return QD_NUM_RANGE;
    default:
        return QD_NUM_INVALID;
    }
}

// Values of a parameter set in table order; keys that are not in 'scenpar' have their default
// - 'given' (optional, qd_scenpar_n_key elements) marks the keys that are in 'scenpar'
// - Throws std::invalid_argument for a name that is not in the key table
static void qd_scenpar_values(const std::unordered_map<std::string, double> &scenpar, double *val, bool *given = nullptr)
{
    for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
    {
        val[i] = qd_scenpar_keys[i].def;
        if (given != nullptr)
            given[i] = false;
    }
    for (const auto &entry : scenpar)
    {
        const arma::uword ind = qd_scenpar_find(entry.first);
        if (ind == qd_scenpar_n_key)
            throw std::invalid_argument("Unknown key '" + entry.first + "' in 'scenpar'.");
        val[ind] = entry.second;
        if (given != nullptr)
            given[ind] = true;
    }
}

// Sections of a written conf file; the index is the position in 'ref_sec', the write order is 'qd_conf_section_order'
static const char *const qd_conf_sections[] = {
    "Large scale distributions",
    "Large-Scale fading decorrelation distances",
    "Inter-parameter correlations",
    "Model parameters",
    "Decorrelation distance for the small-scale fading spatial consistency",
    "Parameters for the ground reflection extension",
    "Absolute time of arrival offset",
    "Path-loss model",
    "EoD offset (elevation of departure, TR: ZOD offset)",
    "Optional modelling components"};

static const unsigned char qd_conf_section_order[] = {0, 1, 2, 3, 8, 4, 5, 6, 9, 7};
static const unsigned char QD_CONF_SEC_CORR = 2, QD_CONF_SEC_PL = 7, QD_CONF_N_SEC = 10;

// LSPs in the order of the cross-correlation matrix: key prefix, label, name of the random variable
static const char *const qd_conf_lsp[8][3] = {{"DS", "DS", "Xds"}, {"KF", "KF", "Xkf"}, {"SF", "SF", "Xsf"}, {"AS_D", "ASD", "Xasd"}, {"AS_A", "ASA", "Xasa"}, {"ES_D", "ESD", "Xesd"}, {"ES_A", "ESA", "Xesa"}, {"XPR", "XPR", "Xxpr"}};

// Comments of the path-loss keys; the first row whose name matches and whose model is empty or equal to 'PL_model' wins
static const char *const qd_conf_pl_comments[][3] = {
    {"A", "constant", "Reference PL in [dB]"},
    {"A", "", "TX-RX 3D dist.-dep. of the PL [dB/log10(m)]"},
    {"A1", "nlos", "TX-RX 3D dist.-dep. of the LOS-PL before break-point [dB/log10(m)]"},
    {"A1", "", "TX-RX 3D dist.-dep. of the PL before break-point [dB/log10(m)]"},
    {"A2", "nlos", "TX-RX 3D dist.-dep. of the LOS-PL after break-point [dB/log10(m)]"},
    {"A2", "", "TX-RX 3D dist.-dep. of the PL after break-point [dB/log10(m)]"},
    {"A3", "", "TX-RX 3D dist.-dep. of the PL after second break-point [dB/log10(m)]"},
    {"An", "", "TX-RX 3D dist.-dep. of NLOS-PL [dB/log10(m)]"},
    {"B", "nlos", "Reference LOS-PL in [dB] @ 1 GHz, 1 m TX-RX dist."},
    {"B", "", "Reference PL in [dB] @ 1 GHz, 1 m TX-RX dist."},
    {"Bn", "", "Reference NLOS-PL in [dB] @ 1 GHz, 1 m TX-RX dist."},
    {"C", "nlos", "Freq.-dep. of the LOS-PL in [dB/log10(GHz)]"},
    {"C", "", "Freq.-dep. of the PL in [dB/log10(GHz)]"},
    {"Cn", "", "Freq.-dep. of the NLOS-PL in [dB/log10(GHz)]"},
    {"D", "nlos", "TX-RX 3D dist.-dep. of LOS-PL [dB/m]"},
    {"D", "satellite", "Elevation angle dep. of PL [dB/rad]"},
    {"D", "", "TX-RX 3D dist.-dep. of PL [dB/m]"},
    {"Dn", "", "TX height-dep. of the NLOS-PL in [dB/log10(m)]"},
    {"D1n", "", "TX height-dep. of the NLOS-PL in [dB/log10(m)/m]"},
    {"D2n", "", "TX height-dep. of the NLOS-PL in [dB/log10(m)/m^2]"},
    {"D3n", "", "TX height-dep. of the NLOS-PL in [dB/m]"},
    {"E", "", "Breakpoint scaling factor"},
    {"E1", "", "Breakpoint scaling factor for first BP in [s/m]"},
    {"E2", "", "Breakpoint scaling factor for second BP in [s/m]"},
    {"En", "", "RX height-dep. of the NLOS-PL in [dB/log10(m)]"},
    {"E1n", "", "RX height-dep. of the NLOS-PL in [dB/log10(m)/m]"},
    {"E2n", "", "RX height-dep. of the NLOS-PL in [dB/log10(m)/m^2]"},
    {"E3n", "", "RX height-dep. of the NLOS-PL in [dB/m]"},
    {"Fn", "", "Combined TX-height and freq.-dep. of the NLOS-PL in [dB/(log10(m)*log10(GHz))]"},
    {"G1n", "", "RX height-dep. of the NLOS-PL on the square of the MT height [dB/(log10(m))^2]"},
    {"G2n", "", "RX height-dep. factor"},
    {"hE", "", "Environment height in [m]"},
    {"hE1", "", "Environment height for first BP in [m]"},
    {"hE2", "", "Environment height for second BP in [m]"},
    {"sig1", "", "Shadow Fading STD before breakpoint [dB]"},
    {"sig2", "", "Shadow Fading STD after breakpoint [dB]"},
    {"sig3", "", "Shadow Fading STD after second breakpoint [dB]"},
    {"hE_rand", "", "1 = random environment height (TR 38.901 Table 7.4.1-1, note 1); 0 = fixed hE"},
    {"LOSmax", "", "0 = no maximum with the LOS-PL; 1 = PL = max( PL_LOS, PLn )"},
    {"Ax", "", "TX-RX 3D dist.-dep. of the additional PL term in the maximum [dB/log10(m)]"},
    {"Bx", "", "Reference PL of the additional term in [dB] @ 1 GHz, 1 m TX-RX dist."},
    {"Cx", "", "Freq.-dep. of the additional PL term in [dB/log10(GHz)]"},
    {"usePLa", "", "Enable/disable attenuation by atmospheric gases"}};

// Formula blocks of the path-loss section, written in this order; first entry: the models, each enclosed in '|'
static const char *const qd_conf_pl_formulas[][2] = {
    {"|logdist|",
     "% Formula for Hata pathloss model:\n"
     "% (Distance in meters, frequency in GHz)\n"
     "%\n"
     "%    PL = A * log10( d3D ) + B + C * log10( fGHz )\n"},
    {"|dual_slope|nlos|",
     "% Formula for dual-slope (LOS) pathloss model:\n"
     "% (Distance in meters, frequency in GHz)\n"
     "%\n"
     "%     PL = PL1 for d2D <= dBP | PL2 for d2D > dBP\n"
     "%    PL1 = A1 * log10( d3D ) + B + C * log10( fGHz ) + D * d3D\n"
     "%    PL2 = PL1( dBP ) + A2 * log10( d3D / dBP )\n"
     "%    dBP = E * ( hBS-hE ) * ( hMS-hE ) * fGHz\n"},
    {"|tripple_slope|",
     "% Formula for triple-slope (LOS+GR) pathloss model:\n"
     "% (Distance in meters, frequency in GHz)\n"
     "%\n"
     "%     PL = PL1 for d2D <= dBP1 | PL2 for dBP1 < d2D <= dBP2 | PL3 for d2D > dBP2\n"
     "%    PL1 = A1 * log10( d3D ) + B + C * log10( fGHz ) + D * d3D\n"
     "%    PL2 = PL1( dBP1 ) + A2 * log10( d3D / dBP1 )\n"
     "%    PL3 = PL2( dBP2 ) + A3 * log10( d3D / dBP2 )\n"
     "%   dBP1 = E1 * ( hBS-hE1 ) * ( hMS-hE1 ) * fGHz\n"
     "%   dBP2 = E2 * ( hBS-hE2 ) * ( hMS-hE2 ) * fGHz\n"},
    {"|nlos|",
     "% Formula for 3GPP NLOS pathloss model:\n"
     "% (Distances and heights in meters, frequency in GHz)\n"
     "%\n"
     "%    PLn =  An * log10( d3D )\n"
     "%        +  Bn\n"
     "%        +  Cn * log10( fGHz )\n"
     "%        +  Dn * log10( hBS )\n"
     "%        + D1n * log10( hBS ) / hBS\n"
     "%        + D2n * log10( hBS ) / hBS^2\n"
     "%        + D3n * hBS\n"
     "%        +  En * log10( hUT )\n"
     "%        + E1n * log10( hUT ) / hUT\n"
     "%        + E2n * log10( hUT ) / hUT^2\n"
     "%        + E3n * hUT\n"
     "%        +  Fn * log10( hBS ) * log10( d3d )\n"
     "%        + G1n * log10^2( G2n * hUT )\n"
     "%\n"
     "%     PL = max( PL_LOS, PLn )\n"}};

// One assignment line: name padded to 19 characters, value padded to 13, comment
static std::string qd_conf_line(const std::string &name, const std::string &value, const std::string &comment)
{
    const std::string v = (!value.empty() && value[0] == '-') ? value : " " + value;
    std::string s = name + " = " + std::string(name.size() < 19 ? 19 - name.size() : 0, ' ') + v;
    if (!comment.empty())
        s += std::string(v.size() < 13 ? 13 - v.size() : 0, ' ') + " % " + comment;
    return s + "\n";
}

// True if 's' contains a line break
static bool qd_conf_has_newline(const std::string &s)
{
    return s.find('\n') != std::string::npos || s.find('\r') != std::string::npos;
}

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!SECTION_DESC
A **geometry-based stochastic model** (GBSM) generates channels from the statistics of a type of environment, the
*scenario* (e.g. urban macro-cell without line of sight), instead of from the geometry of one site. The functions of
this section implement 3GPP TR 38.901 clause 7.5 steps 2 to 11 (LOS probability, path loss, O2I penetration loss,
large-scale parameters, clusters, rays and the channel coefficients with the antennas), with the spatial consistency of
clause 7.6.3 and further components of clause 7.6.<br><br>

Most users get GBSM channels through [[get_channels_tr38901]] or the layout functions ([[get_channels_layout]],
[[generate_rays]]), which run these steps for a whole network. The functions of this section are the building blocks:
for own pipelines, for checks against the TR, or to inspect and edit intermediate results.<br><br>

**Main objects**:

- **Scenario parameters** `scenpar`: the statistics of a scenario as numeric keys, with its path-loss model, read from a
  conf file by [[conf_file_read]]
- **Random sets**: spatially correlated random values for the LSPs, clusters and rays, so that nearby links get similar
  channels ([[gbsm_init]], [[gbsm_draw]])
- **Large-scale parameters** (LSPs) per link and frequency: delay and angular spreads, K-factor, shadow fading, XPR
  ([[lsp_generate]])
- **Clusters** per link: the LOS path, the ground reflection and the NLOS clusters, each with delay, power and angles
  ([[ssf_clusters]])
- **Rays** of one link in a [[gbsm_rays]] object ([[ssf_rays]]); with the antennas they give the channel
  ([[gbsm_single_link_channel]])

**Scenarios.** A scenario is read from a [scenario configuration file](formats.html#conf) (conf file), which describes
the format, the shipped files and the keys. The library looks for the folder of the shipped files at its path at build
time, so a library moved after the installation does not find it. The functions that read `scenpar` complete a copy with
the defaults of missing keys and validate it with [[scenpar_validate]], whose messages pass through, also for keys the
function does not use.<br><br>

**Workflow** for one drop of a set of links:

1. [[conf_file_read]]: the scenarios, one per LOS and indoor state
2. Per link, by the caller with own SOS generators ([[sos_init]], [[sos_rand]], [[sos_randn]]): the indoor
   state, a Uniform(0,1) value at the decorrelation distance `IO_state_lambda` of the O2I files below an indoor ratio
   of the caller's choice (e.g. TR 38.901 Table 7.2-1), and for indoor UTs [[o2i_loss]] (`loss_dB`, `d2d_in`); then the
   LOS state, a Uniform(0,1) value at `LOS_state_lambda` of the NLOS file below `p_los` of [[los_probability]] at
   `d2d_out = max(d2D - d2d_in, 0)`. The caller chooses the `los_probability` model and the `o2i_loss` models and
   weights (TR 38.901 Tables 7.4.2-1, 7.4.3-2). The states assign each link to a scenario and give the `o2i` flags of
   [[ssf_clusters]]; steps 3 to 6 run per scenario
3. Per BS site and scenario, once, with one seed for all sets: [[gbsm_init]] of the random sets ([[random_sets]])
   in the table below, with the rotation of each set (passed on to step 4); `"lsf"` with the link positions for the
   bias removal
4. [[gbsm_draw]] of each set at the links (the `"ray"` set of `i_freq = -1` with `center_freq`, the list later passed to
   [[ssf_rays]]); [[path_loss]] (`pl_dB`, `sf_sigma_dB`; column 10 of the `"lsf"` set as `rnd_he`); [[lsp_generate]]
   with `sf_sigma_dB` (`lsp`, `abs_toa`, `gr_eps`, `eod_offset_deg`, `lsp_mu`, `lsp_sigma` for step 5)
5. [[ssf_clusters]] (`n_cluster` is the caller's choice) and [[ssf_rays]] (one [[gbsm_rays]] object per link), called
   as in the table below
6. Per link and segment: [[ssf_scatterers]] if the mobility is `drift`; then [[gbsm_single_link_channel]] with the
   link gain (see Terms) as `link_gain_dB` (TR methods: once per object, which holds one frequency; `"quadriga"`:
   once per `i_freq`), or [[ssf_paths]] for other channel functions and the QRT route ([[qrt_paths_from_scatterers]],
   [[qrt_file_append]])

| Method | Random sets (`set_type`, `i_freq`) | Calls in step 5 |
| --- | --- | --- |
| `"38.901"` | `"lsf"`; `"cluster"` (`"sns"` for visibility regions); `"clsf"` and `"ray"` per frequency `k` | per frequency `k`: [[ssf_clusters]] and [[ssf_rays]] (`i_freq = 0`) with slice `k` of all per-frequency inputs (`center_freq`, `lsp`, `lsp_mu`, `lsp_sigma`, `rnd_freq`, `rnd_ray`, `eod_offset_deg`, `gr_eps`) |
| `"38.901_MF"` | as `"38.901"` | [[lsp_generate]] at the anchor frequency with the same `rnd` gives `lsp_anchor`; [[ssf_clusters]] once; [[ssf_rays]] per frequency `k` with `i_freq = k` |
| `"38.901_LB"`, `"38.901_MF_LB"` | as `"38.901"` | as `"38.901"` and `"38.901_MF"`; the ray model of TR 38.901 clause 7.6.2.2 (table in [[ssf_rays]]), `NumSubPaths` rays per cluster |
| `"quadriga"` | `"lsf"`; `"cluster"` (or `"sns"`); `"ray"` with `i_freq = -1` | [[ssf_clusters]] and [[ssf_rays]] once for all frequencies |

For moved positions, evaluate [[gbsm_draw]] (`"lsf"`), [[path_loss]], [[lsp_generate]] and for indoor UTs
[[o2i_loss]] again with the same SOS phases: they give the link gain (see Terms) and `kf_ratio` = KF(position) /
KF(drop) from slice 1 of `lsp`. Ray data can also come from path data, with [[gbsm_rays_from_paths]] (e.g. of
[[qrt_file_read]]), or fill a [[gbsm_rays]] object directly; continue with step 6.<br><br>

**Terms**, with the TR 38.901 names where they exist:

- **Scenario**: type of environment with its statistics: numeric keys `scenpar`, path-loss model, short names (one conf
  file)
- **Link**: one Tx-Rx pair of a batch (column `l` of `rx_pos`)
- **Drop**: one realization of LSPs, clusters and rays at the link positions; the positions the ray data refer to
- **Cluster**: one of the N NLOS clusters of a link: delay, power, angles (TR 38.901 clause 7.5 steps 5 to 7)
- **Slot**: index in the [[ssf_clusters]] outputs: 0 LOS, 1 GR (if enabled), then the N clusters
- **Sub-cluster**: one of the three parts of a split cluster (step 11, Table 7.5-5)
- **Ray**: one of the `NumSubPaths` rays of a cluster, or the LOS or GR ray
- **Kept ray**: a LOS or GR ray, or an NLOS ray with power > 0 at some frequency (at `i_freq` in
  [[gbsm_single_link_channel]])
- **Path**: a propagation path as `get_channels_*` and QRT take it; [[ssf_paths]] makes one per kept ray
- **Tap**: rays summed in one output tap: the LOS ray, the GR ray, a sub-cluster (TR methods) or a cluster
  (`"quadriga"`)
- **Snapshot**: one Tx and Rx position and orientation at which coefficients are computed
- **Segment**: the snapshots of one drop over which the ray data are kept
- **Mobility**: how the paths follow moved ends within a segment: `"phase"` (plane waves; the phase of each ray turns,
  delays and angles stay fixed) or `"drift"` (spherical waves; the scatterers stay fixed, delays and angles follow the
  ends). Default: `"phase"` for the TR methods, `"drift"` for `"quadriga"`; how far an end may move:
  [[ssf_paths]]
- **Scatterer**: first-bounce (FBS) and last-bounce (LBS) interaction point of a ray; one point for LOS (direct line)
  and GR (ground)
- **Coefficient power**: power of a ray without link gain and oxygen loss (`gbsm_rays.power`): the powers of TR 38.901
  eq. (7.5-30) split over the rays, GR as [[ssf_clusters]] sets it; for data from paths the path gain
- **Path gain**: linear power gain of a path including link gain and oxygen loss
- **Link gain**: `-pl_dB - loss_dB + 10·lg(SF)` in dB of a link at a position and frequency (`link_gain_dB`), with
  `pl_dB` of [[path_loss]], `loss_dB` of [[o2i_loss]] (0 outdoors) and SF the linear shadow fading, slice 2 of `lsp`
- **Random set**: the spatially correlated random values of one `set_type` and `i_freq` ([[random_sets]])
- **Generator**: one spatially correlated random field, a
  [sum-of-sinusoids (SOS)](cpp_api.html#sec-sum-of-sinusoids-random-number-generator)
  generator; one column of a random set
- **SOS phases**: the random phases of the sinusoids of the generators of a random set (`sos_phase`); evaluated at
  positions, they give its random values. "Phase" alone is the phase of a coefficient, path or ray
- **Block**: the generators of one random quantity in a set

**Model properties**:

- **Close UTs**: UTs closer than `SC_lambda` get correlated clusters and rays (TR 38.901 clause 7.6.3.1). In `"38.901"`
  and `"38.901_MF"`, the tap fading of separately dropped UTs then stays correlated over metres instead of a few
  wavelengths (tap-power correlation 0.5 at about 0.3·`SC_lambda`, 0.1 at 0.8·`SC_lambda`); `"quadriga"` and the `_LB`
  methods, whose ray delays change over about 1.6·c·c_DS/c_ASA, avoid this from about two wavelengths on (with the
  preset `Exp256`, nearer UTs decorrelate faster than a moved UT)
- **Separate drops and motion**: in all methods, the cluster delays and angles of separately dropped UTs change faster
  than for a moved UT, so their single-frequency channel and Doppler are wrong at small distances: for close UTs, drop
  once and move them with [[ssf_paths]] or [[gbsm_single_link_channel]]
- **Several bands**: `"quadriga"` uses one ray set, so the fading is correlated across bands; the TR methods draw
  coupling, XPR and phases per frequency (the `_LB` methods also the ray offsets and delays), so it is independent, also
  with `"38.901_MF"`, which keeps the delays and angles
- **Path phase**: the coefficients of all paths include the phase −2π·`path_length`/λ. TR 38.901 eq. (7.5-22) has no
  such phase for NLOS rays, so the single-frequency channels of nearby, separately dropped UTs are less correlated than
  in the TR. For metric 6 of Table 7.8-5 (TR methods), use the flags `"rays"` and `"phase"` of
  [[gbsm_single_link_channel]], and multiply only the coefficients of the NLOS paths (`path_type` 2) by
  exp(+j·2π·`path_length`/λ) before summing the paths. Taps have no `path_length`, and in mobility `"drift"` the factor
  would also remove the Doppler shift of a moving UT. With the UT orientation of Table 7.8-2 (β = 90°, random headings),
  the correlation stays low also with this factor

**Conventions.** `N = NumClusters - 1` is the number of NLOS clusters: `NumClusters` counts the LOS slot. Positions are
in m; in the batch functions one column (x, y, z) per link: `rx_pos` is `[3, n_link]` (empty: no links), `tx_pos` is
`[3, 1]` (one Tx for all links) or `[3, n_link]`; heights are the z coordinates. The one-link functions take a position
as a `[3]` vector, and [[gbsm_single_link_channel]] one column per snapshot; scatterer positions are `[3, n]`. Angles
are elevations, not TR zenith angles (EOD, EOA, ESD for ZOD, ZOA, ZSD; also in the conf-file keys): in rad in the GCS,
azimuth in [-pi, pi), elevation in [-pi/2, pi/2] with +pi/2 up. Path types: 0 LOS, 1 GR, 2 NLOS. Tap index: rays with
equal index form one tap; [[ssf_rays]] gives 3·slot + i, with i the sub-cluster (0, 1, 2) of a split cluster and 0
otherwise: LOS 0, GR 3 if enabled, NLOS cluster `n` (from 0) 3·(1 + G + n) + i with G = 1 if GR is enabled (without GR
the first cluster has 3). Defaults follow TR 38.901 except two deliberate library choices: the SOS preset `Comb256`
([[gbsm_init]], [[gbsm_draw]]) and `method = "quadriga"` of [[gbsm_rays_from_paths]]; the other variants are options.
Units: frequencies in Hz, path loss in dB, DS in s, KF, SF and XPR as linear power ratios, spreads and `_deg` offsets in
degrees; conf-file and `scenpar` keys have the units of the file comments (e.g. `PerClusterDS` in ns).
SECTION_DESC!*/

/*!MD
# conf_file_read
Read and validate a scenario configuration file

- A scenario, e.g. urban macro-cell without line of sight, is described by a
  [scenario configuration file](formats.html#conf) (conf file): its statistics as numeric keys, the path-loss model with
  its parameters, and short names. Reading it is the first step of a GBSM simulation
- The TR 38.901 scenarios ship with the library and are found by name, e.g. `"UMa_NLOS"` ([[conf_file_list]] lists
  them); own files are found by name in `dirs` or read by their path
- Returns the numeric keys (`scenpar`), which the other functions of this section take; on request the path-loss model
  and parameters for [[path_loss]]

## Declaration:
```
std::unordered_map<std::string, double> quadriga_lib::conf_file_read(
    const std::string &fn,
    const flag_list &flags = {},
    const std::vector<std::string> &dirs = {},
    std::string *pl_model = nullptr,
    std::unordered_map<std::string, std::vector<double>> *plpar = nullptr,
    arma::mat *lsp_xcorr = nullptr,
    bool *lsp_xcorr_pd = nullptr,
    std::vector<std::string> *key_order = nullptr,
    std::vector<std::string> *pl_order = nullptr,
    std::vector<std::string> *short_names = nullptr,
    std::vector<std::string> *ignored_keys = nullptr);
```

## Inputs:
- **`fn`** — Path to a conf file, or the name or short name of a scenario, e.g. `"UMa_NLOS"` (see [[conf_file_list]]); a
  value without `.conf` and without a folder is a name (Notes)
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"nocheck"`: only the line grammar is checked; without it, also the values, as in [[scenpar_validate]]
- **`dirs`** *(optional)* — Folders searched for a name before the folder of the shipped files, in this order; omitted:
  only the shipped files

## Outputs:
- **`pl_model`** *(optional)* — Value of `PL_model`; empty if not in the file
- **`plpar`** *(optional)* — Path-loss parameters: the `PL_` keys other than `PL_model`, without the prefix, with one or
  more values each; `n_pl` entries
- **`lsp_xcorr`** *(optional)* — LSP cross-correlation matrix, see [[scenpar_validate]]; `[8, 8]`
- **`lsp_xcorr_pd`** *(optional)* — `true` if `lsp_xcorr` is positive definite; `false` is no error here, but
  [[lsp_generate]] throws for the scenario
- **`key_order`** *(optional)* — Canonical order of the keys in `scenpar`, see [[scenpar_validate]]; `[n_key]`
- **`pl_order`** *(optional)* — Keys of `plpar` in the order of their first occurrence in the file; `[n_pl]`
- **`short_names`** *(optional)* — Values of all `ShortName` lines in file order; `[n_short]`
- **`ignored_keys`** *(optional)* — Unknown keys, each once, in the order of their first occurrence; `[n_ignored]`

## Returns:
- Numeric scenario parameters; `n_key` entries

## Notes:
- **Names**: a name finds the file `<name>.conf` in the folders of `dirs`, then in the folder of the shipped files (the
  first folder wins); else a short name of a shipped file, which stands for the name of that file, found the same way;
  else the first file in `dirs` with that short name, the files of a folder in byte-wise sorted order. So a file
  `UMa_NLOS.conf` in `dirs` replaces the shipped file of that short name, as does a copy under the full name of the
  shipped file; a renamed copy does not
- **Errors**: throws `std::runtime_error` if the file, or a conf file searched for a short name, cannot be opened or is
  a directory, and with file name and line number for a line that does not follow the
  [conf file syntax](formats.html#conf-syntax) or, without the flag `"nocheck"`, for a value that fails
  [[scenpar_validate]]; `std::invalid_argument` for a name that no file has
- **Failed calls** leave all outputs untouched

## See also:
- [[conf_file_list]] (the scenarios and their files)
- [[conf_file_write]] (write a conf file)
- [[scenpar_validate]] (value checks and defaults)
- [[path_loss]] (takes `pl_model` and `plpar`)
MD!*/

std::unordered_map<std::string, double> quadriga_lib::conf_file_read(const std::string &fn,
                                                                     const flag_list &flags,
                                                                     const std::vector<std::string> &dirs,
                                                                     std::string *pl_model,
                                                                     std::unordered_map<std::string, std::vector<double>> *plpar,
                                                                     arma::mat *lsp_xcorr,
                                                                     bool *lsp_xcorr_pd,
                                                                     std::vector<std::string> *key_order,
                                                                     std::vector<std::string> *pl_order,
                                                                     std::vector<std::string> *short_names,
                                                                     std::vector<std::string> *ignored_keys)
{
    flags.check({"nocheck"});
    const bool validate = !flags.has("nocheck");
    qd_check_alias(pl_model, "pl_model", &fn);
    qd_check_alias_outputs(key_order, "key_order", pl_order, "pl_order");
    qd_check_alias_outputs(key_order, "key_order", short_names, "short_names");
    qd_check_alias_outputs(key_order, "key_order", ignored_keys, "ignored_keys");
    qd_check_alias_outputs(pl_order, "pl_order", short_names, "short_names");
    qd_check_alias_outputs(pl_order, "pl_order", ignored_keys, "ignored_keys");
    qd_check_alias_outputs(short_names, "short_names", ignored_keys, "ignored_keys");

    const std::string path = qd_conf_file_path(fn, dirs, []
                                               { return qd_conf_shipped_dir(); });
    const std::vector<std::string> lines = qd_conf_read_lines(path);

    // Parse into local variables
    std::vector<double> val(qd_scenpar_n_key);
    std::vector<arma::uword> val_line(qd_scenpar_n_key, 0);
    for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
        val[i] = qd_scenpar_keys[i].def;

    std::string l_pl_model;
    std::unordered_map<std::string, std::vector<double>> l_plpar;
    std::vector<std::string> l_pl_order, l_short_names, l_ignored_keys;
    std::unordered_set<std::string> ignored_set, short_set;

    // Number of a key, with the error message for a text that is not a number or out of range
    auto number = [](const std::string &text, double &v, const std::string &where, const std::string &key)
    {
        const qd_conf_num res = qd_conf_parse_number(text, v);
        if (res == QD_NUM_RANGE)
            throw std::runtime_error(where + "Value of '" + key + "' is out of range.");
        if (res != QD_NUM_OK)
            throw std::runtime_error(where + "Value of '" + key + "' is not a number.");
    };

    std::string key, value;
    for (arma::uword i_line = 0; i_line < lines.size(); ++i_line)
    {
        const std::string where = path + ", line " + std::to_string(i_line + 1) + ": ";

        const int kind = qd_conf_split_line(lines[i_line], key, value);
        if (kind == 0)
            continue;
        if (kind == 2)
            throw std::runtime_error(where + "Line is not a comment and has no '='.");
        if (kind == 3)
            throw std::runtime_error(where + "Text before the '=' must be one key name.");

        if (key == "ShortName")
        {
            if (!qd_conf_is_name(value))
                throw std::runtime_error(where + "Value of 'ShortName' must be one name.");
            if (!short_set.insert(value).second)
                throw std::runtime_error(where + "ShortName '" + value + "' is stated twice.");
            l_short_names.push_back(value);
        }
        else if (key.compare(0, 3, "PL_") == 0)
        {
            const std::string name = key.substr(3);
            if (name.empty())
                throw std::runtime_error(where + "Key 'PL_' has no parameter name.");

            if (name == "model")
            {
                if (!qd_conf_is_name(value))
                    throw std::runtime_error(where + "Value of 'PL_model' must be one name.");
                l_pl_model = value;
                continue;
            }

            const std::vector<std::string> tok = qd_conf_tokens(value);
            if (tok.empty())
                throw std::runtime_error(where + "Value of '" + key + "' is missing.");

            std::vector<double> v(tok.size());
            for (size_t i = 0; i < tok.size(); ++i)
                number(tok[i], v[i], where, key);

            if (l_plpar.count(name) == 0)
                l_pl_order.push_back(name);
            l_plpar[name] = v;
        }
        else if (key == "SubpathMethod") // Line of QuaDRiGa's files, accepted and ignored
        {
            if (value != "legacy")
                throw std::runtime_error(where + "Value '" + value +
                                         "' of 'SubpathMethod' is not supported; only 'legacy' is accepted.");
        }
        else
        {
            const arma::uword ind = qd_scenpar_find(key);
            if (ind == qd_scenpar_n_key) // Unknown key, value is not examined
            {
                if (ignored_set.insert(key).second)
                    l_ignored_keys.push_back(key);
                continue;
            }
            if (value.empty())
                throw std::runtime_error(where + "Value of '" + key + "' is missing.");
            number(value, val[ind], where, key);
            val_line[ind] = i_line + 1;
        }
    }

    if (validate)
        qd_scenpar_check(val.data(), path, val_line.data());

    double X[64];
    const bool positive_definite = qd_scenpar_xcorr(val.data(), X);

    // All checks passed, write the outputs
    std::unordered_map<std::string, double> scenpar;
    for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
        scenpar[qd_scenpar_keys[i].name] = val[i];

    if (pl_model != nullptr)
        *pl_model = l_pl_model;
    if (plpar != nullptr)
        *plpar = l_plpar;
    if (pl_order != nullptr)
        *pl_order = l_pl_order;
    if (short_names != nullptr)
        *short_names = l_short_names;
    if (ignored_keys != nullptr)
        *ignored_keys = l_ignored_keys;

    qd_scenpar_write(X, lsp_xcorr, key_order);
    if (lsp_xcorr_pd != nullptr)
        *lsp_xcorr_pd = positive_definite;

    return scenpar;
}

/*!MD
# scenpar_validate
Validate scenario parameters and complete them with default values

- Checks scenario parameters, e.g. ones built or changed in code, and adds every missing key with its default value, so
  that `scenpar` has all `n_key = 171` [scenario keys](formats.html#conf-keys) on return. An empty `scenpar` gives the
  complete default set
- The functions that read `scenpar` check a completed copy themselves; call this function to see the completed set, to
  check parameters early, or to get the LSP cross-correlation matrix

## Declaration:
```
bool quadriga_lib::scenpar_validate(
    std::unordered_map<std::string, double> &scenpar,
    const flag_list &flags = {},
    arma::mat *lsp_xcorr = nullptr,
    std::vector<std::string> *key_order = nullptr);
```

## Inputs:
- **`scenpar`** — Numeric scenario parameters; updated in-place: given values are kept, missing keys are added with
  their default; `n_key` entries on return
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"nocheck"`: only complete with defaults (`NaN` is accepted); without it, also check the values

## Outputs:
- **`lsp_xcorr`** *(optional)* — LSP cross-correlation matrix from the 28 correlation keys, symmetric with unit
  diagonal; order of rows and columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `[8, 8]`
- **`key_order`** *(optional)* — Canonical order of the keys in `scenpar`, the order in which [[conf_file_write]] writes
  them; `[n_key]`

## Returns:
- `true` if `lsp_xcorr` is positive definite (all pivots of its Cholesky factorization > 0); `false` also if it contains
  `NaN`; `false` is no error here, but [[lsp_generate]] throws for such parameters

## Notes:
- **Value checks** (without `"nocheck"`): the valid values of each key are listed with the
  [scenario keys](formats.html#conf-keys); `NaN` is an error for every key
- **Unknown keys**: a name that is not one of the keys is an error, also with `"nocheck"`
- **Errors**: throws `std::invalid_argument`; a failed call leaves `scenpar` and the outputs untouched

## See also:
- [[conf_file_read]] (read the parameters from a conf file)
- [[conf_file_write]] (applies the same checks before writing)
- [[lsp_generate]] (needs a positive definite `lsp_xcorr`)
MD!*/

bool quadriga_lib::scenpar_validate(std::unordered_map<std::string, double> &scenpar,
                                    const flag_list &flags,
                                    arma::mat *lsp_xcorr,
                                    std::vector<std::string> *key_order)
{
    flags.check({"nocheck"});
    const bool validate = !flags.has("nocheck");
    double val[sizeof(qd_scenpar_keys) / sizeof(qd_scenpar_keys[0])];
    bool given[sizeof(qd_scenpar_keys) / sizeof(qd_scenpar_keys[0])];
    qd_scenpar_values(scenpar, val, given);

    if (validate)
        qd_scenpar_check(val);

    double X[64];
    const bool positive_definite = qd_scenpar_xcorr(val, X);

    // All checks passed, write the outputs
    for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
        if (!given[i])
            scenpar[qd_scenpar_keys[i].name] = val[i];

    qd_scenpar_write(X, lsp_xcorr, key_order);

    return positive_definite;
}

/*!MD
# conf_file_list
List the scenarios defined by the conf files in a set of directories

- Lists the scenarios that [[conf_file_read]] can load: the [scenario configuration files](formats.html#conf) (conf
  files) in the given directories and those that come with the library, each followed by its short names
- A file found in an earlier directory hides one of the same name in a later directory or in the shipped folder, so a
  local folder can override shared or shipped files

## Declaration:
```
std::vector<std::string> quadriga_lib::conf_file_list(
    const std::vector<std::string> &dirs,
    const flag_list &flags = {},
    std::vector<std::string> *file_names = nullptr,
    std::vector<std::string> *file_dirs = nullptr);
```

## Inputs:
- **`dirs`** — Directories, searched in this order; can be empty
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"files"`: list the files only, without their short names, which is faster
  - `"nobuiltin"`: search only `dirs`, not the folder of the shipped conf files

## Outputs:
- **`file_names`** *(optional)* — File name including `.conf` for each entry; `[n_scen]`
- **`file_dirs`** *(optional)* — Directory of the file for each entry, exactly as given in `dirs`, or the absolute path
  of the shipped folder; `[n_scen]`

## Returns:
- Scenario names and short names; `[n_scen]`

## Notes:
- **Files**: the regular files and symbolic links to regular files named `<scenario>.conf` (case-sensitive, non-empty
  scenario name), not recursive: the directories in the given order, the files of one directory in byte-wise sorted
  order of their names
- **Shipped files** (without `"nobuiltin"`): their folder is searched last, by the same rules, so a file in `dirs`
  overrides the shipped file of the same name. A short name of a shipped file that equals a file name or short name
  found in `dirs` is skipped. [[conf_file_read]] reads a file of that name in `dirs` by it, but the shipped file where
  `dirs` only has a short name of that name
- **Short names** (without `"files"`): every line `ShortName = name` that is not a comment adds an entry right after its
  file, unless the name is that of its own file (as in a copy of a shipped file saved under its short name); other lines
  are not examined
- **Errors**: throws `std::runtime_error` if a short name that is not skipped equals an earlier entry, if a file name
  equals an earlier short name, if a `ShortName` value is not one name, or if a listed file cannot be opened
- **Directories**: one that does not exist, is not a directory or cannot be listed is skipped; an empty string is the
  current directory. A failed call leaves the outputs untouched

## See also:
- [[conf_file_read]] (read one of the files)
- [[conf_file_write]] (write a conf file)
MD!*/

std::vector<std::string> quadriga_lib::conf_file_list(const std::vector<std::string> &dirs,
                                                      const flag_list &flags,
                                                      std::vector<std::string> *file_names,
                                                      std::vector<std::string> *file_dirs)
{
    flags.check({"files", "nobuiltin"});
    return qd_conf_file_list(dirs, file_names, file_dirs, !flags.has("files"),
                             flags.has("nobuiltin") ? std::string() : qd_conf_shipped_dir());
}

// The first file of 'dir' (byte-wise sorted names, as conf_file_list) with the short name 'name'; empty if none.
// Throws std::runtime_error for a file that cannot be opened, as conf_file_list
static std::string qd_conf_short_in(const std::string &dir, const std::string &name)
{
    std::error_code ec;
    const std::filesystem::path path = dir.empty() ? std::filesystem::path(".") : std::filesystem::path(dir);
    if (!std::filesystem::is_directory(path, ec))
        return std::string();
    std::vector<std::string> names;
    for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec))
    {
        std::error_code ec_file;
        const std::string file = it->path().filename().string();
        if (it->is_regular_file(ec_file) && file.size() > 5 && file.compare(file.size() - 5, 5, ".conf") == 0)
            names.push_back(file);
    }
    std::sort(names.begin(), names.end());
    for (const std::string &file : names)
    {
        const std::string fn = dir.empty() ? file : (std::filesystem::path(dir) / file).string();
        const std::vector<std::string> lines = qd_conf_read_lines(fn); // Throws for a file that cannot be opened
        std::string key, value;
        for (const std::string &line : lines)
            if (qd_conf_split_line(line, key, value) == 1 && key == "ShortName" && value == name)
                return fn;
    }
    return std::string();
}

std::string qd_conf_lookup(const std::string &name, const std::vector<std::string> &dirs, const std::string &shipped_dir)
{
    std::vector<std::string> search = dirs; // The shipped folder last
    if (!shipped_dir.empty())
        search.push_back(shipped_dir);

    // The file '<stem>.conf' in the first folder that has it
    auto file_in = [&](const std::string &stem)
    {
        std::error_code ec;
        for (const std::string &dir : search)
        {
            const std::string fn = dir.empty() ? stem + ".conf" : (std::filesystem::path(dir) / (stem + ".conf")).string();
            if (std::filesystem::is_regular_file(fn, ec))
                return fn;
        }
        return std::string();
    };

    // 1. A file of that name; 2. a short name of a shipped file stands for the name of that file, which a file in 'dirs'
    // replaces; 3. the short names of the files in 'dirs'
    std::string fn = file_in(name);
    if (fn.empty() && !shipped_dir.empty())
    {
        const std::string shipped = qd_conf_short_in(shipped_dir, name);
        if (!shipped.empty())
        {
            const std::string stem = std::filesystem::path(shipped).stem().string();
            fn = file_in(stem);
        }
    }
    for (size_t i = 0; fn.empty() && i < dirs.size(); ++i)
        fn = qd_conf_short_in(dirs[i], name);
    return fn;
}

std::vector<std::string> qd_conf_file_list(const std::vector<std::string> &dirs,
                                           std::vector<std::string> *file_names,
                                           std::vector<std::string> *file_dirs,
                                           bool parse_shortnames,
                                           const std::string &shipped_dir)
{
    qd_check_alias(file_names, "file_names", &dirs);
    qd_check_alias(file_dirs, "file_dirs", &dirs);
    qd_check_alias_outputs(file_names, "file_names", file_dirs, "file_dirs");

    std::vector<std::string> l_scenarios, l_file_names, l_file_dirs;
    std::unordered_set<std::string> file_set, short_set;
    std::unordered_set<std::string> given; // Entries of 'dirs', filled when the shipped folder is reached

    std::vector<std::string> search = dirs; // The shipped folder last
    if (!shipped_dir.empty())
        search.push_back(shipped_dir);

    for (size_t i_dir = 0; i_dir < search.size(); ++i_dir)
    {
        const std::string &dir = search[i_dir];
        if (i_dir == dirs.size()) // The shipped folder
            given.insert(l_scenarios.begin(), l_scenarios.end());

        const std::filesystem::path path = dir.empty() ? std::filesystem::path(".") : std::filesystem::path(dir);

        std::error_code ec;
        if (!std::filesystem::is_directory(path, ec))
            continue;

        // Names of the regular files that end in ".conf", byte-wise sorted
        std::vector<std::string> names;
        for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec))
        {
            std::error_code ec_file;
            if (!it->is_regular_file(ec_file))
                continue;
            const std::string name = it->path().filename().string();
            if (name.size() > 5 && name.compare(name.size() - 5, 5, ".conf") == 0)
                names.push_back(name);
        }
        std::sort(names.begin(), names.end());

        for (const std::string &name : names)
        {
            const std::string scen = name.substr(0, name.size() - 5);
            if (file_set.count(scen) != 0) // Defined by an earlier directory
                continue;
            if (short_set.count(scen) != 0)
                throw std::runtime_error("File name '" + name + "' is ambiguous, an earlier file defines '" +
                                         scen + "' as its short name.");

            file_set.insert(scen);
            l_scenarios.push_back(scen);
            l_file_names.push_back(name);
            l_file_dirs.push_back(dir);

            if (!parse_shortnames)
                continue;

            const std::string fn = (path / name).string();
            const std::vector<std::string> lines = qd_conf_read_lines(fn);
            std::string key, value;
            for (arma::uword i_line = 0; i_line < lines.size(); ++i_line)
            {
                if (qd_conf_split_line(lines[i_line], key, value) != 1 || key != "ShortName")
                    continue;

                const std::string where = fn + ", line " + std::to_string(i_line + 1) + ": ";
                if (!qd_conf_is_name(value))
                    throw std::runtime_error(where + "Value of 'ShortName' must be one name.");
                if (value == scen || given.count(value) != 0) // Its own name; a shipped short name: the entry of 'dirs' wins
                    continue;
                if (file_set.count(value) != 0 || short_set.count(value) != 0)
                    throw std::runtime_error(where + "ShortName '" + value + "' is ambiguous.");

                short_set.insert(value);
                l_scenarios.push_back(value);
                l_file_names.push_back(name);
                l_file_dirs.push_back(dir);
            }
        }
    }

    if (file_names != nullptr)
        *file_names = std::move(l_file_names);
    if (file_dirs != nullptr)
        *file_dirs = std::move(l_file_dirs);

    return l_scenarios;
}

/*!MD
# conf_file_write
Write a scenario configuration file

- Writes scenario parameters, path-loss parameters and short names to a [scenario configuration file](formats.html#conf)
  (conf file), e.g. to save a scenario changed in code; [[conf_file_read]] reads it back with the same values in single
  precision
- Without the flag `"defaults"` only keys whose value differs from the default are written; the layout of the file is
  described on the [Formats page](formats.html#conf)

## Declaration:
```
void quadriga_lib::conf_file_write(
    const std::string &fn,
    const std::unordered_map<std::string, double> &scenpar,
    const flag_list &flags = {},
    const std::string &pl_model = "",
    const std::unordered_map<std::string, std::vector<double>> &plpar = {},
    const std::vector<std::string> &pl_order = {},
    const std::vector<std::string> &short_names = {},
    const std::string &ref = "",
    const std::vector<std::string> &ref_sec = {},
    const double_mat &valid_range = {});
```

## Inputs:
- **`fn`** — Path of the conf file to write
- **`scenpar`** — Numeric scenario parameters; any subset of the `n_key` keys; missing keys have their default
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"defaults"`: write all keys; without it, only keys that differ from their default
- **`pl_model`** *(optional)* — Value of `PL_model`, one of the [path-loss models](formats.html#conf-path-loss); empty:
  not written
- **`plpar`** *(optional)* — Path-loss parameters, the keys of the [model](formats.html#conf-path-loss) without the
  prefix `PL_`, one or more values each; `[n_pl]`
- **`pl_order`** *(optional)* — Order in which the keys of `plpar` are written; omitted: sorted by name; `[n_pl]`
- **`short_names`** *(optional)* — Values of the `ShortName` lines
- **`ref`** *(optional)* — Reference of the parameters, e.g. `"3GPP TR 38.901 V19.5.0"`; written in the header as
  `% See: <ref>`
- **`ref_sec`** *(optional)* — References per section, e.g. table numbers; a non-empty entry `k` is written at the start
  of section `k` as `% See: <ref>; <ref_sec[k]>`, e.g. `% See: 3GPP TR 38.901 V19.5.0; Table 7.5-6`; up to 10 entries:
  - 0: large-scale distributions
  - 1: large-scale decorrelation distances
  - 2: inter-parameter correlations
  - 3: model parameters
  - 4: small-scale decorrelation distance
  - 5: ground reflection
  - 6: absolute TOA
  - 7: path-loss model
  - 8: EoD offset
  - 9: optional modelling components
- **`valid_range`** *(optional)* — Validity range, written as header comments, e.g.
  `% Valid frequency range: 0.5 to 100 GHz`; one row per quantity, columns lower and upper end; equal ends are written
  once, a row with `NaN` is left out; omitted: no range lines; `[4, 2]`:
  - row 0: frequency in GHz
  - row 1: distance in m
  - row 2: BS height in m
  - row 3: UT height in m

## Notes:
- **Sections**: a section without a written key is left out
- **Read back**: every written file passes [[conf_file_read]] with its value checks, without ignored keys
- **Numbers** are written independent of the global locale; `Inf` and `-Inf` are kept, `-0` is written as `0`; a key
  counts as default if it equals the default in single precision
- **Validation** before the file is opened: the checks of [[scenpar_validate]]; `pl_model`, the keys of `plpar` and the
  short names are names, the short names distinct; `plpar` has no key `model`, and every key has at least one value and
  no `NaN`; `pl_order` names each key of `plpar` once; `fn`, `ref` and `ref_sec` have no line break
- **Safe write**: the text is written to a temporary file in the same directory, which must be writable, and renamed to
  `fn`: a failed call creates no file and leaves an existing file unchanged; an existing file keeps its permissions, a
  symbolic link `fn` is written through
- **Errors**: throws `std::invalid_argument` for invalid input; `std::runtime_error` if the file cannot be written, or
  if `fn` exists and is not a regular file that can be opened for writing

## See also:
- [[conf_file_read]] (read the file back)
- [[scenpar_validate]] (the value checks)
MD!*/

void quadriga_lib::conf_file_write(const std::string &fn,
                                   const std::unordered_map<std::string, double> &scenpar,
                                   const flag_list &flags,
                                   const std::string &pl_model,
                                   const std::unordered_map<std::string, std::vector<double>> &plpar,
                                   const std::vector<std::string> &pl_order,
                                   const std::vector<std::string> &short_names,
                                   const std::string &ref,
                                   const std::vector<std::string> &ref_sec,
                                   const double_mat &valid_range_in)
{
    flags.check({"defaults"});
    const bool write_defaults = flags.has("defaults");
    const arma::mat valid_range = valid_range_in.view<double>();
    // Layout of the written file (that of the shipped conf files): within a section, keys in paragraphs separated by a blank
    // line, correlations in the row order of the matrix, all other keys in the order of key_order; each
    // line 'name = value % comment' with the name padded to 19 and the value to 13
    // characters, the comment giving the unit and, for the mean and STD of an LSP, the reference point of its terms
    // (e.g. '@ 1 GHz'). The overview formula of an LSP shows its frequency (max(fGHz, fc_min) with LSP_fc_min > 0),
    // distance, height and elevation terms, for ESD also ES_D_mu_A to _D and the lower limit, for DS the V/S term.
    // The path-loss section has the formula blocks of logdist, dual_slope, nlos and tripple_slope, then PL_model and
    // the plpar keys with the prefix PL_, known keys with a comment that can depend on the model.

    // Input validation; an empty file name cannot be opened (checked here, before a temporary file is written)
    if (fn.empty())
        throw std::runtime_error("Cannot open file '' for writing.");

    // Scenario name in the header: the file name without the extension ".conf"
    std::string scenario = std::filesystem::path(fn).filename().string();
    if (scenario.size() > 5 && scenario.compare(scenario.size() - 5, 5, ".conf") == 0)
        scenario.resize(scenario.size() - 5);
    if (qd_conf_has_newline(scenario))
        throw std::invalid_argument("Input 'fn' must not contain a line break in the file name.");

    double val[sizeof(qd_scenpar_keys) / sizeof(qd_scenpar_keys[0])];
    qd_scenpar_values(scenpar, val);
    qd_scenpar_check(val);
    qd_num::check_range(val, sizeof(val) / sizeof(val[0]), "scenpar"); // the file holds single precision

    if (!pl_model.empty() && !qd_conf_is_name(pl_model))
        throw std::invalid_argument("Input 'pl_model' must be empty or one name.");

    std::vector<std::string> pl_keys; // Path-loss keys in write order
    for (const auto &entry : plpar)
    {
        if (!qd_conf_is_name(entry.first) || entry.first == "model")
            throw std::invalid_argument("Key '" + entry.first + "' in 'plpar' is not a valid parameter name.");
        if (entry.second.empty())
            throw std::invalid_argument("Key '" + entry.first + "' in 'plpar' has no value.");
        for (double v : entry.second)
            if (std::isnan(v))
                throw std::invalid_argument("Value of '" + entry.first + "' in 'plpar' must not be NaN.");
        qd_num::check_range(entry.second.data(), entry.second.size(), "plpar");
        pl_keys.push_back(entry.first);
    }

    if (pl_order.empty())
        std::sort(pl_keys.begin(), pl_keys.end());
    else
    {
        std::unordered_set<std::string> seen;
        for (const auto &key : pl_order)
            if (plpar.empty() || plpar.count(key) == 0 || !seen.insert(key).second)
                throw std::invalid_argument("Input 'pl_order' must name each key of 'plpar' once.");
        if (seen.size() != pl_keys.size())
            throw std::invalid_argument("Input 'pl_order' must name each key of 'plpar' once.");
        pl_keys = pl_order;
    }

    std::unordered_set<std::string> seen_short;
    for (const auto &name : short_names)
    {
        if (!qd_conf_is_name(name))
            throw std::invalid_argument("Entries of 'short_names' must be one name each.");
        if (!seen_short.insert(name).second)
            throw std::invalid_argument("Entries of 'short_names' must be distinct.");
    }

    if (qd_conf_has_newline(ref))
        throw std::invalid_argument("Input 'ref' must not contain a line break.");
    if (ref_sec.size() > QD_CONF_N_SEC)
        throw std::invalid_argument("Input 'ref_sec' can have at most 10 entries.");
    for (const auto &s : ref_sec)
        if (qd_conf_has_newline(s))
            throw std::invalid_argument("Entries of 'ref_sec' must not contain a line break.");

    if (!valid_range.empty() && (valid_range.n_rows != 4 || valid_range.n_cols != 2))
        throw std::invalid_argument("Input 'valid_range' must have size [4, 2].");
    qd_num::check_range(valid_range.memptr(), valid_range.n_elem, "valid_range");

    // Header: scenario name, reference, validity range, short names
    std::string out = "% Config file for scenario \"" + scenario + "\"\n";
    if (!ref.empty())
        out += "% See: " + ref + "\n";

    if (!valid_range.empty())
    {
        const char *label[4][2] = {{"% Valid frequency range:        ", " GHz\n"},
                                   {"% Valid distance range:         ", " m\n"},
                                   {"% Valid BS antenna height:      ", " m\n"},
                                   {"% Valid MT antenna height:      ", " m\n"}};
        std::string block;
        for (arma::uword r = 0; r < 4; ++r)
        {
            const double lo = valid_range.at(r, 0), hi = valid_range.at(r, 1);
            if (!std::isnan(lo) && !std::isnan(hi))
                block += label[r][0] + qd_num::format(lo) + (lo == hi ? "" : " to " + qd_num::format(hi)) + label[r][1];
        }
        if (!block.empty())
            out += "\n" + block;
    }

    if (!short_names.empty())
    {
        out += "\n";
        for (const auto &name : short_names)
            out += qd_conf_line("ShortName", name, "You can use this short name to load the file");
    }

    // Value of a key, 0 if the name is not in the table (SF has no mean and no mean-related keys)
    auto get = [&val](const std::string &name)
    {
        const arma::uword i = qd_scenpar_find(name);
        return i == qd_scenpar_n_key ? 0.0 : val[i];
    };

    // Frequency in the overview formulas; with 'LSP_fc_min' > 0 lower frequencies are raised to it
    const double fc_min = get("LSP_fc_min");
    const std::string f_ghz = fc_min > 0.0 ? "max( fGHz, " + qd_num::format(fc_min) + " )" : "fGHz";

    // Append the term ± abs(c) · var to 's'; nothing if c is 0
    auto add = [](std::string &s, double c, const std::string &var)
    {
        if (c != 0.0)
            s += (c < 0.0 ? " - " : " + ") + qd_num::format(std::abs(c)) + " * " + var;
    };

    // Overview term: m ± g · log10( omega + fGHz ) ± e · log10( d2D ) ± z · log10( hBS ) ± a · log10( alpha_rad )
    auto term = [&add, &f_ghz](double m, double g, double omega, double e, double z, double a)
    {
        std::string s = qd_num::format(m);
        add(s, g, "log10( " + (omega != 0.0 ? qd_num::format(omega) + " + " : std::string()) + f_ghz + " )");
        add(s, e, "log10( d2D )"), add(s, z, "log10( hBS )"), add(s, a, "log10( alpha_rad )");
        return s;
    };

    // Reference point of an LSP mean or STD that depends on frequency, distance, height or elevation
    auto at_suffix = [&get](const std::string &name)
    {
        for (const auto &lsp : qd_conf_lsp)
        {
            const std::string p = lsp[0];
            const bool mu = name == p + "_mu";
            if (!mu && name != p + "_sigma")
                continue;
            std::string s;
            if (get(p + (mu ? "_gamma" : "_delta")) != 0.0)
                s += ", " + qd_num::format(1.0 - get(p + "_omega")) + " GHz";
            if (get(p + (mu ? "_epsilon" : "_kappa")) != 0.0)
                s += ", 1 m TX-RX dist.";
            if (get(p + (mu ? "_zeta" : "_tau")) != 0.0)
                s += ", 1 m TX height";
            if (get(p + (mu ? "_alpha" : "_beta")) != 0.0)
                s += ", 57.3 deg elevation";
            return s.empty() ? s : " @" + s.substr(1);
        }
        return std::string();
    };

    // Sections: a key is written if its value differs from the default (bit-wise, so that -0 is kept)
    double X[64];
    qd_scenpar_xcorr(val, X);

    for (unsigned char sec : qd_conf_section_order)
    {
        std::string body; // Section content after the header
        if (sec == QD_CONF_SEC_PL)
        {
            if (pl_model.empty() && pl_keys.empty())
                continue;
            for (const auto &f : qd_conf_pl_formulas)
                if (!pl_model.empty() && std::strstr(f[0], ("|" + pl_model + "|").c_str()) != nullptr)
                    body += std::string(f[1]) + "\n";
            if (!pl_model.empty())
                body += qd_conf_line("PL_model", pl_model, "");
            for (const auto &key : pl_keys)
            {
                std::string value, comment;
                for (double v : plpar.at(key))
                    value += (value.empty() ? "" : " ") + qd_num::format(v);
                for (const auto &c : qd_conf_pl_comments)
                    if (key == c[0] && (c[1][0] == 0 || pl_model == c[1]))
                    {
                        comment = c[2];
                        break;
                    }
                body += qd_conf_line("PL_" + key, value, comment);
            }
        }
        else
        {
            // Keys of the section, sorted by paragraph, matrix position (correlations) and table order
            struct entry
            {
                unsigned par, rc;
                arma::uword ind;
            };
            std::vector<entry> list;
            for (arma::uword i = 0; i < qd_scenpar_n_key; ++i)
            {
                const qd_scenpar_key &k = qd_scenpar_keys[i];
                if (k.sec == sec && (write_defaults || qd_num::format(val[i]) != qd_num::format(k.def))) // as written
                    list.push_back({k.par, k.row < 0 ? 0u : unsigned(k.row * 8 + k.col), i});
            }
            if (list.empty())
                continue;
            std::sort(list.begin(), list.end(), [](const entry &a, const entry &b)
                      { return a.par != b.par ? a.par < b.par : (a.rc != b.rc ? a.rc < b.rc : a.ind < b.ind); });

            if (sec == 0) // Overview of the LSP distributions
                for (const auto &lsp : qd_conf_lsp)
                {
                    const std::string p = lsp[0], label = lsp[1];
                    body += "% " + label + std::string(4 - label.size(), ' ') + "= ";
                    if (p != "SF")
                    {
                        std::string mean = term(get(p + "_mu"), get(p + "_gamma"), get(p + "_omega"),
                                                get(p + "_epsilon"), get(p + "_zeta"), get(p + "_alpha"));
                        if (p == "ES_D") // Distance and height terms and the lower limit of the ESD mean
                        {
                            add(mean, get("ES_D_mu_A"), "d2D / 1000"), add(mean, get("ES_D_mu_B"), "hUT");
                            add(mean, get("ES_D_mu_C"), "abs( hUT - hBS )");
                            add(mean, get("ES_D_mu_D"), "max( hUT - hBS, 0 )");
                            if (get("ES_D_mu_min") != -QD_INF)
                                mean = "max( " + qd_num::format(get("ES_D_mu_min")) + ", " + mean + " )";
                        }
                        if (p == "DS" && get("DS_VS") > 0.0) // InF: volume-to-surface term before the mean
                        {
                            const double m = get("DS_mu");
                            mean = "log10( " + qd_num::format(get("DS_VS_a")) + " * V/S + " +
                                   qd_num::format(get("DS_VS_b")) + " )" + (std::signbit(m) ? " - " : " + ") +
                                   qd_num::format(std::abs(m)) + mean.substr(qd_num::format(m).size());
                        }
                        body += mean + " + ";
                    }
                    body += std::string(lsp[2]) + " * ( " +
                            term(get(p + "_sigma"), get(p + "_delta"), get(p + "_omega"), get(p + "_kappa"),
                                 get(p + "_tau"), get(p + "_beta")) +
                            " )\n";
                }

            if (sec == QD_CONF_SEC_CORR) // Correlation matrix with 2 significant digits in columns of 7 characters
            {
                body += "%         DS     KF     SF     ASD    ASA    ESD    ESA    XPR\n";
                for (int r = 0; r < 8; ++r)
                {
                    body += r == 3 ? "% R = |  " : "%     |  ";
                    for (int c = 0; c < 8; ++c)
                    {
                        const std::string v = qd_num::format(qd_num::round_digits(X[c * 8 + r], 2));
                        const std::string t = v[0] == '-' ? v : " " + v;
                        body += t + std::string(t.size() < 7 ? 7 - t.size() : 0, ' ');
                    }
                    body += "| " + std::string(qd_conf_lsp[r][1]) + "\n";
                }
            }

            for (size_t n = 0; n < list.size(); ++n)
            {
                if (n == 0 ? !body.empty() : list[n].par != list[n - 1].par)
                    body += "\n";
                const arma::uword i = list[n].ind;
                body += qd_conf_line(qd_scenpar_keys[i].name, qd_num::format(val[i]),
                                     qd_scenpar_keys[i].comment + at_suffix(qd_scenpar_keys[i].name));
            }
        }

        const std::string rule = "% " + std::string(98, '=') + "\n";
        out += "\n" + rule + "% " + qd_conf_sections[sec] + "\n";
        if (!ref_sec.empty() && sec < ref_sec.size() && !ref_sec[sec].empty())
            out += "% See: " + (ref.empty() ? "" : ref + "; ") + ref_sec[sec] + "\n";
        out += rule + "\n" + body;
    }

    // All checks passed and the text is complete. It is written to a temporary file in the same directory, which
    // replaces the target only after it was closed without error; a failed call leaves an existing file unchanged.
    std::error_code ec;
    std::filesystem::path target = fn;
    if (std::filesystem::is_symlink(target, ec)) // Write through the link
    {
        target = std::filesystem::weakly_canonical(target, ec);
        if (ec)
            throw std::runtime_error("Cannot open file '" + fn + "' for writing.");
    }

    // An existing target must be a regular file that can be opened for writing; opening it to append changes nothing
    const std::filesystem::file_status status = std::filesystem::status(target, ec);
    const bool exists = std::filesystem::exists(status);
    if (exists && (!std::filesystem::is_regular_file(status) ||
                   !std::ofstream(target, std::ios::out | std::ios::app).is_open()))
        throw std::runtime_error("Cannot open file '" + fn + "' for writing.");

    // Temporary name: the target name, ".tmp" and a hex token of the time and the thread
    auto hex = [](unsigned long long x)
    {
        std::string h;
        do
            h.insert(h.begin(), "0123456789abcdef"[x & 15ULL]);
        while ((x >>= 4) != 0);
        return h;
    };
    const unsigned long long t_now = (unsigned long long)std::chrono::steady_clock::now().time_since_epoch().count();
    const unsigned long long t_id = (unsigned long long)std::hash<std::thread::id>()(std::this_thread::get_id());
    const std::filesystem::path tmp = target.string() + ".tmp" + hex(t_now) + hex(t_id);

    std::ofstream file(tmp, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!file.is_open())
        throw std::runtime_error("Cannot open file '" + fn + "' for writing.");
    file << out;
    file.close();
    if (file.fail())
    {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("Cannot write file '" + fn + "'.");
    }

    if (exists) // Keep the permissions of the replaced file
        std::filesystem::permissions(tmp, status.permissions(), ec);

    std::filesystem::rename(tmp, target, ec);
    if (ec)
    {
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("Cannot write file '" + fn + "'.");
    }
}
