// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef qdlib_ieee_channel_model_functions_H
#define qdlib_ieee_channel_model_functions_H

#include <armadillo>
#include <string>
#include <vector>
#include <cmath>
#include <complex>
#include <random>
#include <cstddef>
#include <cstring>
#include <limits>

#include "qd_helpers_shared.hpp"

// Parameters of the IEEE indoor channel models (TGn, TGac, TGah, TGax) for get_channels_ieee_indoor
// - qd_ieee_model_init: the tables of one model with the TGac tap interpolation, the TGah shadow fading and the overrides
// - qd_ieee_tgac_offsets: the pseudo-random per-user offsets of TGac
// - qd_ieee_path_loss_dB, qd_ieee_sf_std_dB: the large-scale values of one link
// - qd_ieee_link_paths: the sub-paths of one link

struct qd_ieee_model
{
    arma::mat power_clst_dB;      // Cluster power in dB, rows = clusters, cols = taps
    arma::mat AoD_deg, ASD_deg;   // Departure angles and angular spreads at the AP in degrees
    arma::mat AoA_deg, ASA_deg;   // Arrival angles and angular spreads at the STA in degrees
    arma::vec delay_ns;           // Tap delays in ns
    double dBP_m = 0.0;           // Breakpoint distance in m
    double SF_std_dB_LOS = 3.0;   // Shadow fading STD of LOS links in dB
    double SF_std_dB_NLOS = 3.0;  // Shadow fading STD of NLOS links in dB
    double KF_linear = 1.0;       // K-factor of the first tap of LOS links
    double XPR_NLOS_linear = 2.0; // Cross-polarization ratio of the NLOS paths
    double XPR_LOS_linear = 10.0; // Cross-polarization ratio of the LOS path
    arma::uword bw_factor = 1;    // 10 ns / tap spacing
};

// Model tables, validated inputs; NaN overrides keep the model defaults
static qd_ieee_model qd_ieee_model_init(const std::string &ChannelType, // Model "A" to "F"
                                        double CarrierFreq_Hz,          // Carrier frequency in Hz
                                        double tap_spacing_s,           // Tap spacing, 10 ns divided by a power of 2
                                        double KF_dB_overwrite,         // -Inf and Inf allowed
                                        double XPR_NLOS_dB_overwrite,   // -Inf and Inf allowed
                                        double XPR_LOS_dB_overwrite,    // -Inf and Inf allowed
                                        double SF_std_dB_LOS_overwrite,
                                        double SF_std_dB_NLOS_overwrite,
                                        double dBP_m_overwrite)
{
    if (!std::isfinite(CarrierFreq_Hz))
        throw std::invalid_argument("Input 'center_freq' must be finite.");
    if (CarrierFreq_Hz <= 0.1e9)
        throw std::invalid_argument("Input 'center_freq' must be above 100 MHz.");

    // Tap spacing 10 ns / 2^k (k >= 0), relative tolerance 1e-9
    double tap_spacing_ns = tap_spacing_s * 1e9;
    double bw_factor_d = (std::isfinite(tap_spacing_ns) && tap_spacing_ns > 0.0) ? std::round(10.0 / tap_spacing_ns) : 0.0;
    if (!(bw_factor_d >= 1.0 && bw_factor_d <= 9007199254740992.0)) // 1 to 2^53
        throw std::invalid_argument("Input 'tap_spacing' must be equal to 10 ns divided by a power of 2.");
    arma::uword bw_factor = (arma::uword)bw_factor_d; // bandwidth expansion factor
    if ((bw_factor & (bw_factor - 1)) != 0 || std::abs(tap_spacing_ns * bw_factor_d - 10.0) > 1.0e-8)
        throw std::invalid_argument("Input 'tap_spacing' must be equal to 10 ns divided by a power of 2.");

    // Model parameters as in IEEE 802.11-03/940r4, Appendix C
    arma::mat power_clst_dB;      // Cluster power, rows = clusters, cols = paths
    arma::mat AoD_deg;            // Departure angles at the TX
    arma::mat ASD_deg;            // Angular spread at the TX
    arma::mat AoA_deg;            // Arrival angles at the RX
    arma::mat ASA_deg;            // Angular spread at the RX
    arma::vec delay_ns;           // Path delay in ns
    double dBP_m = 0.0;           // Path loss break point in meters
    double SF_std_dB_LOS = 3.0;   // Shadow Fading STD for LOS channels in dB
    double SF_std_dB_NLOS = 3.0;  // Shadow Fading STD for NLOS channels in dB
    double KF_linear = 1.0;       // Boost of LOS power at small distances below break point
    double XPR_NLOS_linear = 2.0; // Cross-polarization ratio (linear scale) for NLOS paths

    if (ChannelType == "A")
    {
        power_clst_dB = {0.0};
        AoD_deg = {45.0};
        ASD_deg = {40.0};
        AoA_deg = {45.0};
        ASA_deg = {40.0};
        delay_ns = {0.0};
        dBP_m = 5.0;
        SF_std_dB_NLOS = 4.0;
        KF_linear = 1.0; // 0 dB
    }
    else if (ChannelType == "B")
    {
        power_clst_dB = {{0.0, -5.4, -10.8, -16.2, -21.7, -INFINITY, -INFINITY, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -3.2, -6.3, -9.4, -12.5, -15.6, -18.7, -21.8}};

        AoA_deg = {{4.3, 4.3, 4.3, 4.3, 4.3, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 118.4, 118.4, 118.4, 118.4, 118.4, 118.4, 118.4}};

        ASA_deg = {{14.4, 14.4, 14.4, 14.4, 14.4, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 25.2, 25.2, 25.2, 25.2, 25.2, 25.2, 25.2}};

        AoD_deg = {{225.1, 225.1, 225.1, 225.1, 225.1, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 106.5, 106.5, 106.5, 106.5, 106.5, 106.5, 106.5}};

        ASD_deg = {{14.4, 14.4, 14.4, 14.4, 14.4, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 25.4, 25.4, 25.4, 25.4, 25.4, 25.4, 25.4}};

        delay_ns = {0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0};

        dBP_m = 5.0;
        SF_std_dB_NLOS = 4.0;
        KF_linear = 1.0; // 0 dB
    }
    else if (ChannelType == "C")
    {
        power_clst_dB = {{0.0, -2.1, -4.3, -6.5, -8.6, -10.8, -13.0, -15.2, -17.3, -19.5, -INFINITY, -INFINITY, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -5.0, -7.2, -9.3, -11.5, -13.7, -15.8, -18.0, -20.2}};

        AoA_deg = {{290.3, 290.3, 290.3, 290.3, 290.3, 290.3, 290.3, 290.3, 290.3, 290.3, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 332.3, 332.3, 332.3, 332.3, 332.3, 332.3, 332.3, 332.3}};

        ASA_deg = {{24.6, 24.6, 24.6, 24.6, 24.6, 24.6, 24.6, 24.6, 24.6, 24.6, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 22.4, 22.4, 22.4, 22.4, 22.4, 22.4, 22.4, 22.4}};

        AoD_deg = {{13.5, 13.5, 13.5, 13.5, 13.5, 13.5, 13.5, 13.5, 13.5, 13.5, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 56.4, 56.4, 56.4, 56.4, 56.4, 56.4, 56.4, 56.4}};

        ASD_deg = {{24.7, 24.7, 24.7, 24.7, 24.7, 24.7, 24.7, 24.7, 24.7, 24.7, 0.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5, 22.5}};

        delay_ns = {0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 110.0, 140.0, 170.0, 200.0};

        dBP_m = 5.0;
        SF_std_dB_NLOS = 5.0;
        KF_linear = 1.0; // 0 dB
    }
    else if (ChannelType == "D")
    {
        power_clst_dB = {{0.0, -0.9, -1.7, -2.6, -3.5, -4.3, -5.2, -6.1, -6.9, -7.8, -9.0, -11.1, -13.7, -16.3, -19.3, -23.2, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -6.6, -9.5, -12.1, -14.7, -17.4, -21.9, -25.5, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -18.8, -23.2, -25.2, -26.7}};

        AoA_deg = {{158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 158.9, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 320.2, 320.2, 320.2, 320.2, 320.2, 320.2, 320.2, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 276.1, 276.1, 276.1, 276.1}};

        ASA_deg = {{27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 27.7, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 31.4, 31.4, 31.4, 31.4, 31.4, 31.4, 31.4, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 37.4, 37.4, 37.4, 37.4}};

        AoD_deg = {{332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 332.1, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 49.3, 49.3, 49.3, 49.3, 49.3, 49.3, 49.3, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 275.9, 275.9, 275.9, 275.9}};

        ASD_deg = {{27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 27.4, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 32.1, 32.1, 32.1, 32.1, 32.1, 32.1, 32.1, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 36.8, 36.8, 36.8, 36.8}};

        delay_ns = {0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 110.0, 140.0, 170.0, 200.0, 240.0, 290.0, 340.0, 390.0};

        dBP_m = 10.0;
        SF_std_dB_NLOS = 5.0;
        KF_linear = 2.0; // 3 dB
    }
    else if (ChannelType == "E")
    {
        power_clst_dB = {{-2.6, -3.0, -3.5, -3.9, -4.5, -5.6, -6.9, -8.2, -9.8, -11.7, -13.9, -16.1, -18.3, -20.5, -22.9, -INFINITY, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -1.8, -3.2, -4.5, -5.8, -7.1, -9.9, -10.3, -14.3, -14.7, -18.7, -19.9, -22.4, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -7.9, -9.6, -14.2, -13.8, -18.6, -18.1, -22.8, -INFINITY, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -20.6, -20.5, -20.7, -24.6}};

        AoA_deg = {{163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 163.7, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 251.8, 251.8, 251.8, 251.8, 251.8, 251.8, 251.8, 251.8, 251.8, 251.8, 251.8, 251.8, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 80.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 182.0, 182.0, 182.0, 182.0}};

        ASA_deg = {{35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 35.8, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 37.4, 37.4, 37.4, 37.4, 37.4, 37.4, 37.4, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 40.3, 40.3, 40.3, 40.3}};

        AoD_deg = {{105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 105.6, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 293.1, 293.1, 293.1, 293.1, 293.1, 293.1, 293.1, 293.1, 293.1, 293.1, 293.1, 293.1, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 61.9, 61.9, 61.9, 61.9, 61.9, 61.9, 61.9, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 275.7, 275.7, 275.7, 275.7}};

        ASD_deg = {{36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 36.1, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 42.5, 42.5, 42.5, 42.5, 42.5, 42.5, 42.5, 42.5, 42.5, 42.5, 42.5, 42.5, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 38.0, 38.0, 38.0, 38.0, 38.0, 38.0, 38.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 38.7, 38.7, 38.7, 38.7}};

        delay_ns = {0.0, 10.0, 20.0, 30.0, 50.0, 80.0, 110.0, 140.0, 180.0, 230.0, 280.0, 330.0, 380.0, 430.0, 490.0, 560.0, 640.0, 730.0};

        dBP_m = 20.0;
        SF_std_dB_NLOS = 6.0;
        KF_linear = 4.0; // 6 dB
    }
    else if (ChannelType == "F")
    {
        power_clst_dB = {{-3.3, -3.6, -3.9, -4.2, -4.6, -5.3, -6.2, -7.1, -8.2, -9.5, -11.0, -12.5, -14.3, -16.7, -19.9, -INFINITY, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -1.8, -2.8, -3.5, -4.4, -5.3, -7.4, -7.0, -10.3, -10.4, -13.8, -15.7, -19.9, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -5.7, -6.7, -10.4, -9.6, -14.1, -12.7, -18.5, -INFINITY, -INFINITY, -INFINITY},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -8.8, -13.3, -18.7, -INFINITY, -16.3, -21.2},
                         {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -12.9, -14.2, -INFINITY, -INFINITY}};

        AoA_deg = {{315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 315.1, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 180.4, 180.4, 180.4, 180.4, 180.4, 180.4, 180.4, 180.4, 180.4, 180.4, 180.4, 180.4, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 74.7, 74.7, 74.7, 74.7, 74.7, 74.7, 74.7, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 251.5, 251.5, 251.5, 0.0, 246.2, 246.2},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 68.5, 68.5, 0.0, 0.0}};

        ASA_deg = {{48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 42.0, 42.0, 42.0, 42.0, 42.0, 42.0, 42.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 28.6, 28.6, 28.6, 0.0, 38.2, 38.2},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.7, 30.7, 0.0, 0.0}};

        AoD_deg = {{56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 56.2, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 183.7, 183.7, 183.7, 183.7, 183.7, 183.7, 183.7, 183.7, 183.7, 183.7, 183.7, 183.7, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 153.0, 153.0, 153.0, 153.0, 153.0, 153.0, 153.0, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 112.5, 112.5, 112.5, 0.0, 62.3, 62.3},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 291.0, 291.0, 0.0, 0.0}};

        ASD_deg = {{41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 41.6, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 55.2, 55.2, 55.2, 55.2, 55.2, 55.2, 55.2, 55.2, 55.2, 55.2, 55.2, 55.2, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 47.4, 47.4, 47.4, 47.4, 47.4, 47.4, 47.4, 0.0, 0.0, 0.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 27.2, 27.2, 27.2, 0.0, 38.0, 38.0},
                   {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 33.0, 33.0, 0.0, 0.0}};

        delay_ns = {0.0, 10.0, 20.0, 30.0, 50.0, 80.0, 110.0, 140.0, 180.0, 230.0, 280.0, 330.0, 400.0, 490.0, 600.0, 730.0, 880.0, 1050.0};

        dBP_m = 30.0;
        SF_std_dB_NLOS = 6.0;
        KF_linear = 4.0; // 6 dB
    }
    else
        throw std::invalid_argument("Input 'channel_type' must be one of A, B, C, D, E, F.");

    // Lower SF by 1 dB for frequencies below 1 GHz
    // See: IEEE 802.11-968r4 TGah Channel Model, Table 2
    if (CarrierFreq_Hz < 1.0e9)
        SF_std_dB_LOS -= 1.0, SF_std_dB_NLOS -= 1.0;

    // Override rules: NAN selects the model default. KF and XPR are in dB and take any other value: -Inf and Inf, and
    // finite values whose linear value underflows to 0 or overflows to Inf, give the limits of the power split (KF -Inf:
    // no LOS power, Inf: no power in the first NLOS tap; XPR Inf: no cross-polar power, -Inf: only cross-polar power).
    // The SF spreads must be finite and >= 0 and the breakpoint distance finite and > 0: an infinite SF spread gives NaN
    // path powers and a zero breakpoint gives log10(0).
    auto apply_override = [](double value, double model_default, bool positive, const char *name)
    {
        if (std::isnan(value))
            return model_default;
        if (!std::isfinite(value) || value < 0.0 || (positive && value == 0.0))
            throw std::invalid_argument(std::string("Input 'modelpar' must hold NaN (model default) or a finite value ") +
                                        (positive ? "> 0" : ">= 0") + " for '" + name + "'.");
        return value;
    };
    double XPR_LOS_linear = 10.0; // 10 dB, TGn eq. (31)
    if (!std::isnan(KF_dB_overwrite))
        KF_linear = std::pow(10.0, 0.1 * KF_dB_overwrite);
    if (!std::isnan(XPR_NLOS_dB_overwrite))
        XPR_NLOS_linear = std::pow(10.0, 0.1 * XPR_NLOS_dB_overwrite);
    if (!std::isnan(XPR_LOS_dB_overwrite))
        XPR_LOS_linear = std::pow(10.0, 0.1 * XPR_LOS_dB_overwrite);
    SF_std_dB_LOS = apply_override(SF_std_dB_LOS_overwrite, SF_std_dB_LOS, false, "sf_los_dB");
    SF_std_dB_NLOS = apply_override(SF_std_dB_NLOS_overwrite, SF_std_dB_NLOS, false, "sf_nlos_dB");
    dBP_m = apply_override(dBP_m_overwrite, dBP_m, true, "d_bp");

    // Get the number of paths and clusters
    arma::uword n_cluster = power_clst_dB.n_rows;
    arma::uword n_path = power_clst_dB.n_cols;

    // PDP tap interpolation for TGac
    // See: IEEE 802.11-09/0308r12, Section 2
    if (bw_factor > 1)
    {
        // Reserve memory for interpolated data
        arma::mat power_clst_dB_int(n_cluster, bw_factor * n_path);
        arma::mat AoA_deg_int(n_cluster, bw_factor * n_path);
        arma::mat ASA_deg_int(n_cluster, bw_factor * n_path);
        arma::mat AoD_deg_int(n_cluster, bw_factor * n_path);
        arma::mat ASD_deg_int(n_cluster, bw_factor * n_path);
        arma::vec delay_ns_int(bw_factor * n_path);

        arma::uword i_path_int = 0;
        for (arma::uword i_path = 0; i_path < n_path; ++i_path)
        {
            // Copy TGn data for current path
            std::memcpy(power_clst_dB_int.colptr(i_path_int), power_clst_dB.colptr(i_path), n_cluster * sizeof(double));
            std::memcpy(AoA_deg_int.colptr(i_path_int), AoA_deg.colptr(i_path), n_cluster * sizeof(double));
            std::memcpy(ASA_deg_int.colptr(i_path_int), ASA_deg.colptr(i_path), n_cluster * sizeof(double));
            std::memcpy(AoD_deg_int.colptr(i_path_int), AoD_deg.colptr(i_path), n_cluster * sizeof(double));
            std::memcpy(ASD_deg_int.colptr(i_path_int), ASD_deg.colptr(i_path), n_cluster * sizeof(double));
            delay_ns_int[i_path_int] = delay_ns[i_path];

            // Check if we need to interpolate
            bool no_interpolation_needed = true;
            for (arma::uword i_clst = 0; i_clst < n_cluster; ++i_clst)
                if (i_path < n_path - 1 && power_clst_dB(i_clst, i_path) > -200.0 && power_clst_dB(i_clst, i_path + 1) > -200.0)
                {
                    no_interpolation_needed = false;
                    break;
                }

            if (no_interpolation_needed)
            {
                ++i_path_int;
                continue;
            }

            // Interpolate
            for (arma::uword i_int = 1; i_int < bw_factor; ++i_int)
            {
                // Delays
                double d0 = delay_ns(i_path);
                double d1 = (i_path < n_path - 1) ? delay_ns(i_path + 1) : INFINITY;
                double dI = d0 + double(i_int) * 10.0 / double(bw_factor);
                delay_ns_int[i_path_int + i_int] = dI;

                // Power, angles and spread
                for (arma::uword i_clst = 0; i_clst < n_cluster; ++i_clst)
                {
                    double p0 = power_clst_dB(i_clst, i_path);
                    double p1 = (i_path < n_path - 1) ? power_clst_dB(i_clst, i_path + 1) : -INFINITY;
                    if (p0 > -200.0 && p1 > -200.0)
                    {
                        // Linear interpolation
                        double pI = p0 + (p1 - p0) * (dI - d0) / (d1 - d0);
                        power_clst_dB_int(i_clst, i_path_int + i_int) = pI;

                        // Copy Angles and spreads
                        AoA_deg_int(i_clst, i_path_int + i_int) = AoA_deg(i_clst, i_path);
                        ASA_deg_int(i_clst, i_path_int + i_int) = ASA_deg(i_clst, i_path);
                        AoD_deg_int(i_clst, i_path_int + i_int) = AoD_deg(i_clst, i_path);
                        ASD_deg_int(i_clst, i_path_int + i_int) = ASD_deg(i_clst, i_path);
                    }
                    else // Ignore rest
                    {
                        power_clst_dB_int(i_clst, i_path_int + i_int) = -INFINITY;
                        AoA_deg_int(i_clst, i_path_int + i_int) = 0.0;
                        ASA_deg_int(i_clst, i_path_int + i_int) = 0.0;
                        AoD_deg_int(i_clst, i_path_int + i_int) = 0.0;
                        ASD_deg_int(i_clst, i_path_int + i_int) = 0.0;
                    }
                }
            }
            i_path_int += bw_factor;
        }

        // Update TGn values
        power_clst_dB = power_clst_dB_int.head_cols(i_path_int);
        AoA_deg = AoA_deg_int.head_cols(i_path_int);
        ASA_deg = ASA_deg_int.head_cols(i_path_int);
        AoD_deg = AoD_deg_int.head_cols(i_path_int);
        ASD_deg = ASD_deg_int.head_cols(i_path_int);
        delay_ns = delay_ns_int.head(i_path_int);

        n_path = delay_ns.n_elem;
    }

    qd_ieee_model m;
    m.power_clst_dB = power_clst_dB;
    m.AoD_deg = AoD_deg;
    m.ASD_deg = ASD_deg;
    m.AoA_deg = AoA_deg;
    m.ASA_deg = ASA_deg;
    m.delay_ns = delay_ns;
    m.dBP_m = dBP_m;
    m.SF_std_dB_LOS = SF_std_dB_LOS;
    m.SF_std_dB_NLOS = SF_std_dB_NLOS;
    m.KF_linear = KF_linear;
    m.XPR_NLOS_linear = XPR_NLOS_linear;
    m.XPR_LOS_linear = XPR_LOS_linear;
    m.bw_factor = bw_factor;
    return m;
}

// Pseudo-random per-user offsets in degrees, IEEE 802.11-09/0308r12, A.2 (MATLAB-independent implementation)
// - Rows: AoD LOS, AoD NLOS, AoA LOS, AoA NLOS; user i gets the i-th value of each sequence; [4, n_users]
static arma::mat qd_ieee_tgac_offsets(arma::uword n_users)
{
    arma::mat out(4, n_users);
    const arma::uword seeds[4] = {608341199, 1468335517, 266639588, 115415752};
    const arma::uword a = 16807, mod = 2147483647; // 7^5, 2^31 - 1
    for (arma::uword r = 0; r < 4; ++r)
    {
        arma::uword s = seeds[r];
        for (arma::uword i = 0; i < n_users; ++i)
        {
            out(r, i) = ((double)s / (double)mod - 0.5) * 360.0;
            s = (a * s) % mod;
        }
    }
    return out;
}

// Path loss in dB of one link: TGn eq. (1) at the distance d with the floor loss (TGah below 1 GHz, TGax above) and the
// wall loss (TGax)
static double qd_ieee_path_loss_dB(const qd_ieee_model &m, double CarrierFreq_Hz, double d, arma::uword n_floors,
                                   arma::uword n_walls, double wall_loss_dB)
{
    double PL = 20.0 * std::log10(4.0 * 3.141592653589793 * CarrierFreq_Hz / qd_speed_of_light);
    if (d < m.dBP_m)
        PL += 20.0 * std::log10(d);
    else
        PL += 20.0 * std::log10(m.dBP_m) + 35.0 * std::log10(d / m.dBP_m);

    if (CarrierFreq_Hz < 1e9) // TGah, IEEE 802.11-11/0968r4, Table 3
    {
        const double floor_loss[5] = {0.0, 12.9, 18.7, 24.4, 27.7};
        PL += floor_loss[n_floors];
    }
    else // TGax, IEEE 802.11-14/0882r4, Section 3.1.1
    {
        double nn = (double)n_floors;
        PL += 18.3 * std::pow(nn, (nn + 2.0) / (nn + 1.0) - 0.46);
    }
    PL += wall_loss_dB * (double)n_walls;
    return PL;
}

// Shadow fading STD in dB of one link: the value of its LOS state; below 1 GHz on another floor, TGah Table 3
static double qd_ieee_sf_std_dB(const qd_ieee_model &m, double CarrierFreq_Hz, arma::uword n_floors, bool los)
{
    if (CarrierFreq_Hz < 1e9 && n_floors != 0)
    {
        const double sf[5] = {0.0, 7.0, 2.8, 1.7, 1.5};
        return sf[n_floors];
    }
    return los ? m.SF_std_dB_LOS : m.SF_std_dB_NLOS;
}

// Sub-paths of one link; angles in rad in the global frame (the AP faces east), powers include the large-scale gain
// - Path 0 is the LOS path (one sub-path with power), then the NLOS taps; paths with practically no power are removed
// - Returns true when path 0 of the output is the LOS path
// - The LOS path departs at aod_los_deg and arrives from the opposite direction; the NLOS clusters keep their table
//   angles plus the NLOS offsets, the arrival angles relative to the STA heading
static bool qd_ieee_link_paths(const qd_ieee_model &mdl,       // Model tables
                               std::mt19937_64 &rng,           // Random numbers
                               arma::uword n_subpath,          // Sub-paths per tap
                               bool has_los,                   // LOS state of the link
                               double aod_los_deg,             // Direction from the AP to the STA
                               double heading_deg,             // STA heading
                               double aod_nlos_offset_deg,     // Added to the NLOS departure angles
                               double aoa_nlos_offset_deg,     // Added to the NLOS arrival angles
                               double large_scale_gain,        // Linear gain of path loss and shadow fading
                               arma::mat &aod,                 // Output: [n_subpath, n_path_out]
                               arma::mat &aoa,                 // Output: [n_subpath, n_path_out]
                               arma::mat &pow,                 // Output: [n_subpath, n_path_out]
                               arma::vec &delay,               // Output: [n_path_out], in s
                               arma::cube &M)                  // Output: [8, n_subpath, n_path_out]
{
    const double V_PI = 3.141592653589793;
    const double V_2PI = 6.283185307179586;
    const double V_PI_2 = 1.570796326794897;

    auto dB_2_linear = [](double x)
    { return std::pow(10.0, x * 0.1); };

    auto rad = [&](double deg)
    {
        double r = deg * 0.017453292519943;
        r = std::fmod(r - V_PI, V_2PI);
        if (r < 0)
            r += V_2PI;
        return r - V_PI;
    };

    // Generate N random AoD/AoA angles (independent Laplace with rms AS_tx/AS_rx)
    // and assign joint powers w ∝ f_tx * f_rx
    auto gen_joint_angles = [&](double AS_tx_deg, double AS_rx_deg, std::size_t N,
                                double *aod, double *aoa, double *w)
    {
        if (N == 0)
            return;

        AS_tx_deg = std::max(0.0, AS_tx_deg);
        AS_rx_deg = std::max(0.0, AS_rx_deg);

        constexpr double tol = 1e-12;
        const bool tx_zero = AS_tx_deg <= tol;
        const bool rx_zero = AS_rx_deg <= tol;

        // Fast path: both zero => all rays at 0 with equal power
        if (tx_zero && rx_zero)
        {
            const double invN = 1.0 / double(N);
            for (std::size_t i = 0; i < N; ++i)
            {
                aod[i] = 0.0;
                aoa[i] = 0.0;
                w[i] = invN;
            }
            return;
        }

        // Uniform in the open interval (0, 1) from the upper 52 bits of the generator output: avoids log(0)
        auto u01 = [&]
        { return ((double)(rng() >> 12) + 0.5) * (1.0 / 4503599627370496.0); };

        auto laplace_icdf = [](double u, double b)
        { return (u < 0.5) ? b * std::log(2.0 * u) : -b * std::log(2.0 * (1.0 - u)); };

        auto laplace_logpdf = [](double x, double b)
        { return -std::abs(x) / b - std::log(2.0 * b); };

        const double bt = tx_zero ? 0.0 : AS_tx_deg / std::sqrt(2.0);
        const double br = rx_zero ? 0.0 : AS_rx_deg / std::sqrt(2.0);
        const double bt0 = tx_zero ? 0.0 : 1.5 * bt; // proposal scale
        const double br0 = rx_zero ? 0.0 : 1.5 * br; // proposal scale

        // Sample proposals
        for (std::size_t i = 0; i < N; ++i)
        {
            aod[i] = tx_zero ? 0.0 : laplace_icdf(u01(), bt0);
            aoa[i] = rx_zero ? 0.0 : laplace_icdf(u01(), br0);
        }

        // Weight recomputation in log-space (target pdfs), normalize
        auto recompute_weights = [&]
        {
            double maxlogw = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < N; ++i)
            {
                double lwt = tx_zero ? 0.0 : laplace_logpdf(aod[i], bt);
                double lwr = rx_zero ? 0.0 : laplace_logpdf(aoa[i], br);
                w[i] = lwt + lwr; // store logw temporarily
                if (w[i] > maxlogw)
                    maxlogw = w[i];
            }
            double sumw = 0.0;
            for (std::size_t i = 0; i < N; ++i)
            {
                w[i] = std::exp(w[i] - maxlogw); // now w holds linear weights
                sumw += w[i];
            }
            if (!(sumw > 0.0) || !std::isfinite(sumw))
            {
                const double invN = 1.0 / static_cast<double>(N);
                for (std::size_t i = 0; i < N; ++i)
                    w[i] = invN;
                return;
            }
            const double inv = 1.0 / sumw;
            for (std::size_t i = 0; i < N; ++i)
                w[i] *= inv;
        };

        recompute_weights();

        // Weighted RMS correction to hit target AS on each side
        auto rms_correct = [&](double *arr, bool side_zero, double AS)
        {
            if (side_zero)
                return;
            double m2 = 0.0;
            for (std::size_t i = 0; i < N; ++i)
                m2 += w[i] * arr[i] * arr[i];
            const double s = std::sqrt(std::max(0.0, m2));
            if (s > 0.0)
            {
                const double scale = AS / s;
                for (std::size_t i = 0; i < N; ++i)
                    arr[i] *= scale;
            }
        };

        rms_correct(aod, tx_zero, AS_tx_deg);
        rms_correct(aoa, rx_zero, AS_rx_deg);
        recompute_weights(); // Make weights consistent with the final (scaled) angles
        rms_correct(aod, tx_zero, AS_tx_deg);
        rms_correct(aoa, rx_zero, AS_rx_deg);
    };

    // NLOS Jones matrix (linear basis) with common random path phase.
    // Input: XPR (linear H↔V cross-pol ratio, 0 to Inf). Uses maximal quadrature (±90°) to include linear→circular leakage.
    auto get_Jones_matrix = [&](double XPR_lin,  // Cross-polarization ratio, linear scale
                                double *M_local) // Output: interleaved Re,Im; col-major: (J11,J21 ; J12,J22), rows rx, columns tx, length 8
    {
        const double alpha = std::sqrt(1.0 / (1.0 + 1.0 / XPR_lin)); // co-pol magnitude, 0 at XPR = 0, 1 at Inf
        const double beta = std::sqrt(1.0 / (1.0 + XPR_lin));        // cross-pol magnitude

        const double phi0 = V_2PI * qd_rng_uniform(rng);  // common path phase
        const double theta = V_2PI * qd_rng_uniform(rng); // Shared absolute phase for both columns

        const double Delta = V_PI_2;            // ±90° for max lin→circ mixing
        const double theta_a = theta;           // J_11 (rx V, tx V)
        const double theta_c = theta_a - Delta; // J_21 (rx H, tx V)
        const double theta_d = theta;           // J_22 (rx H, tx H), same absolute phase as J_11
        const double theta_b = theta_d + Delta; // J_12 (rx V, tx H)

        const std::complex<double> g = std::polar(1.0, phi0);

        // J_11
        std::complex<double> J = g * std::polar(alpha, theta_a);
        M_local[0] = J.real();
        M_local[1] = J.imag();

        // J_21
        J = g * std::polar(beta, theta_c);
        M_local[2] = J.real();
        M_local[3] = J.imag();

        // J_12
        J = g * std::polar(beta, theta_b);
        M_local[4] = J.real();
        M_local[5] = J.imag();

        // J_22
        J = g * std::polar(alpha, theta_d);
        M_local[6] = J.real();
        M_local[7] = J.imag();
    };

    const arma::uword n_cluster = mdl.power_clst_dB.n_rows;
    const arma::uword n_path = mdl.power_clst_dB.n_cols;
    arma::uword n_path_out = 1 + n_cluster * n_path; // +1 is for LOS steering matrix

    aod.zeros(n_subpath, n_path_out);
    aoa.zeros(n_subpath, n_path_out);
    pow.zeros(n_subpath, n_path_out);
    delay.zeros(n_path_out);
    M.zeros(8, n_subpath, n_path_out);

    // The PDP for all paths and clusters, initialized to 1
    arma::vec pdp_linear(n_path_out, arma::fill::ones);

    // The K-factor splits the power of the first tap between the LOS path and the first NLOS cluster (TGn eq. (3));
    // KF = 0 leaves the LOS path without power, KF = Inf the first NLOS tap; both are removed below
    double K_los = has_los ? 1.0 / (1.0 + 1.0 / mdl.KF_linear) : 0.0;
    double K_nlos = has_los ? 1.0 / (1.0 + mdl.KF_linear) : 1.0;
    pdp_linear[0] = K_los * dB_2_linear(mdl.power_clst_dB[0]);

    // LOS path: one sub-path with power; co-polar entries 1 and -1 (mirror), cross-polar entries over the XPR of the
    // LOS matrix with random phases (TGn eq. (31), 10 dB); the common scale is set by the normalization of the channel
    pow.at(0, 0) = 1.0;
    aod.col(0).fill(aod_los_deg);
    aoa.col(0).fill(aod_los_deg + 180.0);
    {
        const double alpha = std::sqrt(1.0 / (1.0 + 1.0 / mdl.XPR_LOS_linear)); // co-pol magnitude, 0 at XPR = 0
        const double beta = std::sqrt(1.0 / (1.0 + mdl.XPR_LOS_linear));        // cross-pol magnitude, 0 at XPR = Inf
        const std::complex<double> j21 = std::polar(beta, V_2PI * qd_rng_uniform(rng));
        const std::complex<double> j12 = std::polar(beta, V_2PI * qd_rng_uniform(rng));
        M.at(0, 0, 0) = alpha;
        M.at(2, 0, 0) = j21.real();
        M.at(3, 0, 0) = j21.imag();
        M.at(4, 0, 0) = j12.real();
        M.at(5, 0, 0) = j12.imag();
        M.at(6, 0, 0) = -alpha;
    }

    // NLOS paths
    for (arma::uword i_path = 0; i_path < n_path; ++i_path)
        for (arma::uword i_clst = 0; i_clst < n_cluster; ++i_clst)
        {
            arma::uword path_index = i_path * n_cluster + i_clst + 1;

            // Sub-path angles and powers with a Laplacian PAS
            gen_joint_angles(mdl.ASD_deg(i_clst, i_path), mdl.ASA_deg(i_clst, i_path), n_subpath,
                             aod.colptr(path_index), aoa.colptr(path_index), pow.colptr(path_index));

            // Cluster angles with the NLOS offsets; the arrival angles turn with the STA heading
            aod.col(path_index) += mdl.AoD_deg.at(i_clst, i_path) + aod_nlos_offset_deg;
            aoa.col(path_index) += mdl.AoA_deg.at(i_clst, i_path) + aoa_nlos_offset_deg + heading_deg;

            // Cluster powers; the first NLOS cluster gives power to the LOS path
            pdp_linear[path_index] = dB_2_linear(mdl.power_clst_dB(i_clst, i_path));
            if (path_index == 1)
                pdp_linear[path_index] *= K_nlos;

            // Polarization transfer matrix of each sub-path, with a random phase
            for (arma::uword i_sub = 0; i_sub < n_subpath; ++i_sub)
                get_Jones_matrix(mdl.XPR_NLOS_linear, M.slice_colptr(path_index, i_sub));

            delay.at(path_index) = mdl.delay_ns[i_path] * 1.0e-9;
        }

    aod.transform(rad);
    aoa.transform(rad);

    // Normalize cluster powers to unit-sum-power; the large-scale gain is applied after the selection of the paths
    pdp_linear /= arma::accu(pdp_linear);

    const bool los_path = pdp_linear[0] > 1.0e-14;

    // Remove zero-power paths; the threshold applies to the normalized PDP, so the number of paths does not depend on
    // path loss, shadow fading, floors or walls
    arma::uword j_path = 0;
    for (arma::uword i_path = 0; i_path < n_path_out; ++i_path)
    {
        double p_path = pdp_linear[i_path];
        if (p_path > 1.0e-14)
        {
            p_path *= large_scale_gain;

            double *vi = pow.colptr(i_path);
            double *vo = pow.colptr(j_path);
            for (arma::uword i_sub = 0; i_sub < n_subpath; ++i_sub)
                vo[i_sub] = vi[i_sub] * p_path;

            if (i_path != j_path)
            {
                std::memcpy(aod.colptr(j_path), aod.colptr(i_path), n_subpath * sizeof(double));
                std::memcpy(aoa.colptr(j_path), aoa.colptr(i_path), n_subpath * sizeof(double));
                std::memcpy(M.slice_memptr(j_path), M.slice_memptr(i_path), 8 * n_subpath * sizeof(double));
                delay.at(j_path) = delay.at(i_path);
            }
            ++j_path;
        }
    }

    if (j_path != n_path_out)
    {
        pow.resize(n_subpath, j_path);
        aod.resize(n_subpath, j_path);
        aoa.resize(n_subpath, j_path);
        M.resize(8, n_subpath, j_path);
        delay.resize(j_path);
    }
    return los_path;
}

#endif
