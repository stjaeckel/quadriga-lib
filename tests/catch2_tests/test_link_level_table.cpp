// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Table of the link-level channel models (qd_link_level_get_table): CDL and TDL tables of TR 38.901 clause 7.7, delay
// scaling, K-factor, angle scaling (7.7.5.1), beams (rectangular mask of 7.7.4), delay window and power normalisation;
// the fixed TDL profiles of TS 38.101-4 and TS 36.101; the NTN models of TR 38.811 clause 6.9 with the satellite elevation
// and the NTN profiles of TS 38.101-5

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_lib.hpp"
#include "qd_helpers_channel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    // Transcription of TR 38.901 v19.5.0, Tables 7.7.1-1 to 7.7.1-5 (CDL) and 7.7.2-1 to 7.7.2-5 (TDL), by column; the
    // TDL entries carry the angles and cluster parameters of the CDL model of the same letter
    struct ref_model
    {
        std::string name;
        bool los; // First row is the LOS path
        std::vector<double> delay, pdB, aod, aoa, zod, zoa;
        std::vector<double> width; // c_ASD, c_ASA, c_ZSD, c_ZSA in [deg]
        double xpr_dB;
    };

    const std::vector<ref_model> ref_models = {
    {"CDL-A", false, {0, 0.3819, 0.4025, 0.5868, 0.461, 0.5375, 0.6708, 0.575, 0.7618, 1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582, 4.081, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586},
     {-13.4, 0, -2.2, -4, -6, -8.2, -9.9, -10.5, -7.5, -15.9, -6.6, -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2, -18.3, -18.9, -16.6, -19.9, -29.7},
     {-178.1, -4.2, -4.2, -4.2, 90.2, 90.2, 90.2, 121.5, -81.7, 158.4, -83, 134.8, -153, -172, -129.9, -136, 165.4, 148.4, 132.7, -118.6, -154.1, 126.5, -56.2},
     {51.3, -152.7, -152.7, -152.7, 76.6, 76.6, 76.6, -1.8, -41.9, 94.2, 51.9, -115.9, 26.6, 76.6, -7, -23, -47.2, 110.4, 144.5, 155.3, 102, -151.8, 55.2},
     {50.2, 93.2, 93.2, 93.2, 122, 122, 122, 150.2, 55.2, 26.4, 126.4, 171.6, 151.4, 157.2, 47.2, 40.4, 43.3, 161.8, 10.8, 16.7, 171.7, 22.7, 144.9},
     {125.4, 91.3, 91.3, 91.3, 94, 94, 94, 47.1, 56, 30.1, 58.8, 26, 49.2, 143.1, 117.4, 122.7, 123.2, 32.6, 27.2, 15.2, 146, 150.7, 156.1},
     {5, 11, 3, 3}, 10},
    {"TDL-A", false, {0, 0.3819, 0.4025, 0.5868, 0.461, 0.5375, 0.6708, 0.575, 0.7618, 1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582, 4.081, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586},
     {-13.4, 0, -2.2, -4, -6, -8.2, -9.9, -10.5, -7.5, -15.9, -6.6, -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2, -18.3, -18.9, -16.6, -19.9, -29.7},
     {-178.1, -4.2, -4.2, -4.2, 90.2, 90.2, 90.2, 121.5, -81.7, 158.4, -83, 134.8, -153, -172, -129.9, -136, 165.4, 148.4, 132.7, -118.6, -154.1, 126.5, -56.2},
     {51.3, -152.7, -152.7, -152.7, 76.6, 76.6, 76.6, -1.8, -41.9, 94.2, 51.9, -115.9, 26.6, 76.6, -7, -23, -47.2, 110.4, 144.5, 155.3, 102, -151.8, 55.2},
     {50.2, 93.2, 93.2, 93.2, 122, 122, 122, 150.2, 55.2, 26.4, 126.4, 171.6, 151.4, 157.2, 47.2, 40.4, 43.3, 161.8, 10.8, 16.7, 171.7, 22.7, 144.9},
     {125.4, 91.3, 91.3, 91.3, 94, 94, 94, 47.1, 56, 30.1, 58.8, 26, 49.2, 143.1, 117.4, 122.7, 123.2, 32.6, 27.2, 15.2, 146, 150.7, 156.1},
     {5, 11, 3, 3}, 10},
    {"CDL-B", false, {0, 0.1072, 0.2155, 0.2095, 0.287, 0.2986, 0.3752, 0.5055, 0.3681, 0.3697, 0.57, 0.5283, 1.1021, 1.2756, 1.5474, 1.7842, 2.0169, 2.8294, 3.0219, 3.6187, 4.1067, 4.279, 4.7834},
     {0, -2.2, -4, -3.2, -9.8, -1.2, -3.4, -5.2, -7.6, -3, -8.9, -9, -4.8, -5.7, -7.5, -1.9, -7.6, -12.2, -9.8, -11.4, -14.9, -9.2, -11.3},
     {9.3, 9.3, 9.3, -34.1, -65.4, -11.4, -11.4, -11.4, -67.2, 52.5, -72, 74.3, -52.2, -50.5, 61.4, 30.6, -72.5, -90.6, -77.6, -82.6, -103.6, 75.6, -77.6},
     {-173.3, -173.3, -173.3, 125.5, -88, 155.1, 155.1, 155.1, -89.8, 132.1, -83.6, 95.3, 103.7, -87.8, -92.5, -139.1, -90.6, 58.6, -79, 65.8, 52.7, 88.7, -60.4},
     {105.8, 105.8, 105.8, 115.3, 119.3, 103.2, 103.2, 103.2, 118.2, 102, 100.4, 98.3, 103.4, 102.5, 101.4, 103, 100, 115.2, 100.5, 119.6, 118.7, 117.8, 115.7},
     {78.9, 78.9, 78.9, 63.3, 59.9, 67.5, 67.5, 67.5, 82.6, 66.3, 61.6, 58, 78.2, 82, 62.4, 78, 60.9, 82.9, 60.8, 57.3, 59.9, 60.1, 62.3},
     {10, 22, 3, 7}, 8},
    {"TDL-B", false, {0, 0.1072, 0.2155, 0.2095, 0.287, 0.2986, 0.3752, 0.5055, 0.3681, 0.3697, 0.57, 0.5283, 1.1021, 1.2756, 1.5474, 1.7842, 2.0169, 2.8294, 3.0219, 3.6187, 4.1067, 4.279, 4.7834},
     {0, -2.2, -4, -3.2, -9.8, -1.2, -3.4, -5.2, -7.6, -3, -8.9, -9, -4.8, -5.7, -7.5, -1.9, -7.6, -12.2, -9.8, -11.4, -14.9, -9.2, -11.3},
     {9.3, 9.3, 9.3, -34.1, -65.4, -11.4, -11.4, -11.4, -67.2, 52.5, -72, 74.3, -52.2, -50.5, 61.4, 30.6, -72.5, -90.6, -77.6, -82.6, -103.6, 75.6, -77.6},
     {-173.3, -173.3, -173.3, 125.5, -88, 155.1, 155.1, 155.1, -89.8, 132.1, -83.6, 95.3, 103.7, -87.8, -92.5, -139.1, -90.6, 58.6, -79, 65.8, 52.7, 88.7, -60.4},
     {105.8, 105.8, 105.8, 115.3, 119.3, 103.2, 103.2, 103.2, 118.2, 102, 100.4, 98.3, 103.4, 102.5, 101.4, 103, 100, 115.2, 100.5, 119.6, 118.7, 117.8, 115.7},
     {78.9, 78.9, 78.9, 63.3, 59.9, 67.5, 67.5, 67.5, 82.6, 66.3, 61.6, 58, 78.2, 82, 62.4, 78, 60.9, 82.9, 60.8, 57.3, 59.9, 60.1, 62.3},
     {10, 22, 3, 7}, 8},
    {"CDL-C", false, {0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.656, 0.6584, 0.7935, 0.8213, 0.9336, 1.2285, 1.3083, 2.1704, 2.7105, 4.2589, 4.6003, 5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523},
     {-4.4, -1.2, -3.5, -5.2, -2.5, 0, -2.2, -3.9, -7.4, -7.1, -10.7, -11.1, -5.1, -6.8, -8.7, -13.2, -13.9, -13.9, -15.8, -17.1, -16, -15.7, -21.6, -22.8},
     {-46.6, -22.8, -22.8, -22.8, -40.7, 0.3, 0.3, 0.3, 73.1, -64.5, 80.2, -97.1, -55.3, -64.3, -78.5, 102.7, 99.2, 88.8, -101.9, 92.2, 93.3, 106.6, 119.5, -123.8},
     {-101, 120, 120, 120, -127.5, 170.4, 170.4, 170.4, 55.4, 66.5, -48.1, 46.9, 68.1, -68.7, 81.5, 30.7, -16.4, 3.8, -13.7, 9.7, 5.6, 0.7, -21.9, 33.6},
     {97.2, 98.6, 98.6, 98.6, 100.6, 99.2, 99.2, 99.2, 105.2, 95.3, 106.1, 93.5, 103.7, 104.2, 93, 104.2, 94.9, 93.1, 92.2, 106.7, 93, 92.9, 105.2, 107.8},
     {87.6, 72.1, 72.1, 72.1, 70.1, 75.3, 75.3, 75.3, 67.4, 63.8, 71.4, 60.5, 90.6, 60.1, 61, 100.7, 62.3, 66.7, 52.9, 61.8, 51.9, 61.7, 58, 57},
     {2, 15, 3, 7}, 7},
    {"TDL-C", false, {0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.656, 0.6584, 0.7935, 0.8213, 0.9336, 1.2285, 1.3083, 2.1704, 2.7105, 4.2589, 4.6003, 5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523},
     {-4.4, -1.2, -3.5, -5.2, -2.5, 0, -2.2, -3.9, -7.4, -7.1, -10.7, -11.1, -5.1, -6.8, -8.7, -13.2, -13.9, -13.9, -15.8, -17.1, -16, -15.7, -21.6, -22.8},
     {-46.6, -22.8, -22.8, -22.8, -40.7, 0.3, 0.3, 0.3, 73.1, -64.5, 80.2, -97.1, -55.3, -64.3, -78.5, 102.7, 99.2, 88.8, -101.9, 92.2, 93.3, 106.6, 119.5, -123.8},
     {-101, 120, 120, 120, -127.5, 170.4, 170.4, 170.4, 55.4, 66.5, -48.1, 46.9, 68.1, -68.7, 81.5, 30.7, -16.4, 3.8, -13.7, 9.7, 5.6, 0.7, -21.9, 33.6},
     {97.2, 98.6, 98.6, 98.6, 100.6, 99.2, 99.2, 99.2, 105.2, 95.3, 106.1, 93.5, 103.7, 104.2, 93, 104.2, 94.9, 93.1, 92.2, 106.7, 93, 92.9, 105.2, 107.8},
     {87.6, 72.1, 72.1, 72.1, 70.1, 75.3, 75.3, 75.3, 67.4, 63.8, 71.4, 60.5, 90.6, 60.1, 61, 100.7, 62.3, 66.7, 52.9, 61.8, 51.9, 61.7, 58, 57},
     {2, 15, 3, 7}, 7},
    {"CDL-D", true, {0, 0, 0.035, 0.612, 1.363, 1.405, 1.804, 2.596, 1.775, 4.042, 7.937, 9.424, 9.708, 12.525},
     {-0.2, -13.5, -18.8, -21, -22.8, -17.9, -20.1, -21.9, -22.9, -27.8, -23.6, -24.8, -30, -27.7},
     {0, 0, 89.2, 89.2, 89.2, 13, 13, 13, 34.6, -64.5, -32.9, 52.6, -132.1, 77.2},
     {-180, -180, 89.2, 89.2, 89.2, 163, 163, 163, -137, 74.5, 127.7, -119.6, -9.1, -83.8},
     {98.5, 98.5, 85.5, 85.5, 85.5, 97.5, 97.5, 97.5, 98.5, 88.4, 91.3, 103.8, 80.3, 86.5},
     {81.5, 81.5, 86.9, 86.9, 86.9, 79.4, 79.4, 79.4, 78.2, 73.6, 78.3, 87, 70.6, 72.9},
     {5, 8, 3, 3}, 11},
    {"TDL-D", true, {0, 0, 0.035, 0.612, 1.363, 1.405, 1.804, 2.596, 1.775, 4.042, 7.937, 9.424, 9.708, 12.525},
     {-0.2, -13.5, -18.8, -21, -22.8, -17.9, -20.1, -21.9, -22.9, -27.8, -23.6, -24.8, -30, -27.7},
     {0, 0, 89.2, 89.2, 89.2, 13, 13, 13, 34.6, -64.5, -32.9, 52.6, -132.1, 77.2},
     {-180, -180, 89.2, 89.2, 89.2, 163, 163, 163, -137, 74.5, 127.7, -119.6, -9.1, -83.8},
     {98.5, 98.5, 85.5, 85.5, 85.5, 97.5, 97.5, 97.5, 98.5, 88.4, 91.3, 103.8, 80.3, 86.5},
     {81.5, 81.5, 86.9, 86.9, 86.9, 79.4, 79.4, 79.4, 78.2, 73.6, 78.3, 87, 70.6, 72.9},
     {5, 8, 3, 3}, 11},
    {"CDL-E", true, {0, 0, 0.5133, 0.544, 0.563, 0.544, 0.7112, 1.9092, 1.9293, 1.9589, 2.6426, 3.7136, 5.4524, 12.0034, 20.6419},
     {-0.03, -22.03, -15.8, -18.1, -19.8, -22.9, -22.4, -18.6, -20.8, -22.6, -22.3, -25.6, -20.2, -29.8, -29.2},
     {0, 0, 57.5, 57.5, 57.5, -20.1, 16.2, 9.3, 9.3, 9.3, 19, 32.7, 0.5, 55.9, 57.6},
     {-180, -180, 18.2, 18.2, 18.2, 101.8, 112.9, -155.5, -155.5, -155.5, -143.3, -94.7, 147, -36.2, -26},
     {99.6, 99.6, 104.2, 104.2, 104.2, 99.4, 100.8, 98.8, 98.8, 98.8, 100.8, 96.4, 98.9, 95.6, 104.6},
     {80.4, 80.4, 80.4, 80.4, 80.4, 80.8, 86.3, 82.7, 82.7, 82.7, 82.9, 88, 81, 88.6, 78.3},
     {5, 11, 3, 7}, 8},
    {"TDL-E", true, {0, 0, 0.5133, 0.544, 0.563, 0.544, 0.7112, 1.9092, 1.9293, 1.9589, 2.6426, 3.7136, 5.4524, 12.0034, 20.6519},
     {-0.03, -22.03, -15.8, -18.1, -19.8, -22.9, -22.4, -18.6, -20.8, -22.6, -22.3, -25.6, -20.2, -29.8, -29.2},
     {0, 0, 57.5, 57.5, 57.5, -20.1, 16.2, 9.3, 9.3, 9.3, 19, 32.7, 0.5, 55.9, 57.6},
     {-180, -180, 18.2, 18.2, 18.2, 101.8, 112.9, -155.5, -155.5, -155.5, -143.3, -94.7, 147, -36.2, -26},
     {99.6, 99.6, 104.2, 104.2, 104.2, 99.4, 100.8, 98.8, 98.8, 98.8, 100.8, 96.4, 98.9, 95.6, 104.6},
     {80.4, 80.4, 80.4, 80.4, 80.4, 80.8, 86.3, 82.7, 82.7, 82.7, 82.9, 88, 81, 88.6, 78.3},
     {5, 11, 3, 7}, 8},
    // Transcription of TR 38.811 v15.4.0, Tables 6.9.1-1 to 6.9.1-4 (NTN-CDL, satellite elevation 50 deg) and 6.9.2-1 to
    // 6.9.2-4 (NTN-TDL, the same rows); all departures at AOD 0 and ZOD 140 deg
    {"NTN-CDL-A", false, {0, 1.0811, 2.8416}, {0, -4.675, -6.482}, {0, 0, 0}, {178.8, -115.7, 111.5}, {140, 140, 140},
     {35.6, 22.9, 127.4}, {0, 15, 0, 7}, 10},
    {"NTN-TDL-A", false, {0, 1.0811, 2.8416}, {0, -4.675, -6.482}, {0, 0, 0}, {178.8, -115.7, 111.5}, {140, 140, 140},
     {35.6, 22.9, 127.4}, {0, 15, 0, 7}, 10},
    {"NTN-CDL-B", false, {0, 0.7249, 0.741, 5.7392}, {0, -1.973, -4.332, -11.914}, {0, 0, 0, 0}, {-174.6, 144.9, -119.8, -88.8},
     {140, 140, 140, 140}, {42.2, 63.4, 89.7, 174.1}, {0, 15, 0, 7}, 10},
    {"NTN-TDL-B", false, {0, 0.7249, 0.741, 5.7392}, {0, -1.973, -4.332, -11.914}, {0, 0, 0, 0}, {-174.6, 144.9, -119.8, -88.8},
     {140, 140, 140, 140}, {42.2, 63.4, 89.7, 174.1}, {0, 15, 0, 7}, 10},
    {"NTN-CDL-C", true, {0, 0, 14.8124}, {-0.394, -10.618, -23.373}, {0, 0, 0}, {-180, -180, -75.9}, {140, 140, 140},
     {40, 40, 87.1}, {0, 11, 0, 7}, 16},
    {"NTN-TDL-C", true, {0, 0, 14.8124}, {-0.394, -10.618, -23.373}, {0, 0, 0}, {-180, -180, -75.9}, {140, 140, 140},
     {40, 40, 87.1}, {0, 11, 0, 7}, 16},
    {"NTN-CDL-D", true, {0, 0, 0.5596, 7.334}, {-0.284, -11.991, -9.887, -16.771}, {0, 0, 0, 0}, {-180, -180, -135.4, -121.5},
     {140, 140, 140, 140}, {40, 40, 146.2, 136}, {0, 11, 0, 7}, 16},
    {"NTN-TDL-D", true, {0, 0, 0.5596, 7.334}, {-0.284, -11.991, -9.887, -16.771}, {0, 0, 0, 0}, {-180, -180, -135.4, -121.5},
     {140, 140, 140, 140}, {40, 40, 146.2, 136}, {0, 11, 0, 7}, 16},
    };

    const ref_model &ref_of(const std::string &name)
    {
        for (const auto &m : ref_models)
            if (m.name == name)
                return m;
        throw std::invalid_argument("no reference for " + name);
    }

    arma::vec ref_power(const ref_model &m) // Linear table powers
    {
        arma::vec p(m.pdB.size());
        for (size_t i = 0; i < m.pdB.size(); ++i)
            p[i] = std::pow(10.0, 0.1 * m.pdB[i]);
        return p;
    }

    double rms_ds(const arma::vec &d, const arma::vec &p) // RMS delay spread, explicit sums
    {
        double s = 0.0, m = 0.0, v = 0.0;
        for (arma::uword i = 0; i < d.n_elem; ++i)
            s += p[i], m += p[i] * d[i];
        m /= s;
        for (arma::uword i = 0; i < d.n_elem; ++i)
            v += p[i] * (d[i] - m) * (d[i] - m);
        return std::sqrt(v / s);
    }

    double k_dB(const qd_link_level_table &t) // LOS power over all fading power in [dB]
    {
        double l = 0.0, f = 0.0;
        for (arma::uword i = 0; i < t.power.n_elem; ++i)
            (t.type[i] == 0 ? l : f) += t.power[i];
        return 10.0 * std::log10(l / f);
    }

    bool tdl_of(const std::string &name) { return name.find("CDL") == std::string::npos; } // TDL models and fixed profiles

    qd_link_level_table get(const std::string &name, arma::vec ds_kf = {}, bool normalize = true, arma::vec tx = {},
                            arma::vec rx = {}, arma::vec dir = {}, arma::vec window = {})
    {
        return qd_link_level_get_table(name, tdl_of(name), ds_kf, tx, rx, dir, {}, {}, window, normalize, false, false);
    }

    bool rel_eq(double a, double b, double tol) { return std::abs(a - b) <= tol * std::max(std::abs(a), std::abs(b)); }

    // 1-based table rows of the rows of 'sub', found in 'full' (both with normalize = false) by equal delay, power, type
    // and angles
    std::vector<arma::uword> rows_of(const qd_link_level_table &full, const qd_link_level_table &sub)
    {
        std::vector<arma::uword> r;
        for (arma::uword j = 0; j < sub.delay.n_elem; ++j)
            for (arma::uword i = 0; i < full.delay.n_elem; ++i)
                if (rel_eq(full.delay[i], sub.delay[j], 1e-12) && rel_eq(full.power[i], sub.power[j], 1e-12) &&
                    full.type[i] == sub.type[j] && arma::approx_equal(full.angles.row(i), sub.angles.row(j), "absdiff", 1e-12))
                    r.push_back(i + 1);
        return r;
    }

    // Independent mask: the beam direction is folded to |elevation| <= 90 deg, the row direction is projected on the
    // beam axis b, the horizontal axis u = (-sin az, cos az, 0) and the axis w = b x u; returns the local azimuth and
    // elevation in [deg]
    void local_angles(double az, double el, double az0, double el0, double &la, double &le)
    {
        const double d = arma::datum::pi / 180.0;
        if (el0 > 90.0)
            el0 = 180.0 - el0, az0 += 180.0;
        else if (el0 < -90.0)
            el0 = -180.0 - el0, az0 += 180.0;
        const double v[3] = {std::cos(el * d) * std::cos(az * d), std::cos(el * d) * std::sin(az * d), std::sin(el * d)};
        const double b[3] = {std::cos(el0 * d) * std::cos(az0 * d), std::cos(el0 * d) * std::sin(az0 * d), std::sin(el0 * d)};
        const double u[3] = {-std::sin(az0 * d), std::cos(az0 * d), 0.0};
        const double w[3] = {b[1] * u[2] - b[2] * u[1], b[2] * u[0] - b[0] * u[2], b[0] * u[1] - b[1] * u[0]};
        const double x = v[0] * b[0] + v[1] * b[1] + v[2] * b[2];
        const double y = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
        const double z = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
        la = std::atan2(y, x) / d, le = std::asin(std::max(-1.0, std::min(1.0, z))) / d;
    }

    // 1-based rows of model 'name' inside the beams (tx/rx: widths {az, el}, 0 = no beam; dir: {AOD, AOA, EOD, EOA}
    // with NaN = strongest row), from the transcription; 'kf' scales the fading powers for the strongest row
    std::vector<arma::uword> ref_rows(const std::string &name, double tx_az, double tx_el, double rx_az, double rx_el,
                                      std::vector<double> dir, double kf = arma::datum::nan)
    {
        const ref_model &m = ref_of(name);
        arma::vec p = ref_power(m);
        if (!std::isnan(kf))
        {
            const double km = 10.0 * std::log10(p[0] / (arma::accu(p) - p[0]));
            p.tail(p.n_elem - 1) *= std::pow(10.0, 0.1 * (km - kf));
        }
        const arma::uword s = p.index_max();
        const double def[4] = {m.aod[s], m.aoa[s], 90.0 - m.zod[s], 90.0 - m.zoa[s]};
        for (int k = 0; k < 4; ++k)
            dir[k] = std::isnan(dir[k]) ? def[k] : dir[k];
        std::vector<arma::uword> r;
        for (size_t i = 0; i < m.delay.size(); ++i)
        {
            double la, le;
            bool in = true;
            if (tx_az > 0.0)
            {
                local_angles(m.aod[i], 90.0 - m.zod[i], dir[0], dir[2], la, le);
                in = in && std::abs(la) <= 0.5 * tx_az + 1e-7 && std::abs(le) <= 0.5 * tx_el + 1e-7;
            }
            if (rx_az > 0.0)
            {
                local_angles(m.aoa[i], 90.0 - m.zoa[i], dir[1], dir[3], la, le);
                in = in && std::abs(la) <= 0.5 * rx_az + 1e-7 && std::abs(le) <= 0.5 * rx_el + 1e-7;
            }
            if (in)
                r.push_back(i + 1);
        }
        return r;
    }

    const double NaN = arma::datum::nan, Inf = arma::datum::inf;
    const std::vector<std::string> all_models = {"CDL-A", "CDL-B", "CDL-C", "CDL-D", "CDL-E",
                                                 "TDL-A", "TDL-B", "TDL-C", "TDL-D", "TDL-E",
                                                 "NTN-CDL-A", "NTN-CDL-B", "NTN-CDL-C", "NTN-CDL-D",
                                                 "NTN-TDL-A", "NTN-TDL-B", "NTN-TDL-C", "NTN-TDL-D"};
    const std::string msg_cdl = "Input 'model' must be one of 'CDL-A', 'CDL-B', 'CDL-C', 'CDL-D', 'CDL-E', 'NTN-CDL-A', 'NTN-CDL-B', 'NTN-CDL-C', 'NTN-CDL-D'.";
    const std::string msg_tdl = "Input 'model' must be one of 'TDL-A', 'TDL-B', 'TDL-C', 'TDL-D', 'TDL-E', 'NTN-TDL-A', 'NTN-TDL-B', 'NTN-TDL-C', 'NTN-TDL-D', 'TDLA30', 'TDLB100', 'TDLC300', 'TDLC60', 'TDLD30', 'TDLA10', 'TDLD10', 'EPA', 'EVA', 'ETU', 'NTN-TDLA100', 'NTN-TDLC5'.";
}

TEST_CASE("qd_link_level_get_table - Table values")
{
    // Row counts and the two E delays of the transcription itself
    CHECK(ref_of("CDL-A").delay.size() == 23);
    CHECK(ref_of("CDL-B").delay.size() == 23);
    CHECK(ref_of("CDL-C").delay.size() == 24);
    CHECK(ref_of("CDL-D").delay.size() == 14);
    CHECK(ref_of("CDL-E").delay.size() == 15);
    CHECK(ref_of("CDL-E").delay.back() == 20.6419);
    CHECK(ref_of("TDL-E").delay.back() == 20.6519);
    CHECK(ref_of("NTN-CDL-A").delay.size() == 3);
    CHECK(ref_of("NTN-CDL-B").delay.size() == 4);
    CHECK(ref_of("NTN-CDL-C").delay.size() == 3);
    CHECK(ref_of("NTN-CDL-D").delay.size() == 4);

    for (const auto &name : all_models)
    {
        const ref_model &m = ref_of(name);
        const arma::uword n = (arma::uword)m.delay.size();
        const qd_link_level_table t = get(name, {1e-6}, false); // ds = 1 us: delays in us = table delays / table delay spread
        const arma::vec p = ref_power(m);
        const arma::vec d(m.delay);
        const double ds_tab = rms_ds(d, p);

        REQUIRE(t.delay.n_elem == n);
        REQUIRE(t.power.n_elem == n);
        REQUIRE(t.type.n_elem == n);
        REQUIRE(t.angles.n_rows == n);
        REQUIRE(t.angles.n_cols == 4);
        for (arma::uword i = 0; i < n; ++i)
        {
            CHECK(t.type[i] == ((i == 0 && m.los) ? 0u : 2u));
            CHECK(std::abs(1e6 * t.delay[i] - m.delay[i] / ds_tab) <= 1e-12 * (1.0 + 1e6 * t.delay[i]));
            CHECK(rel_eq(t.power[i], p[i], 1e-13));
            CHECK(std::abs(t.angles(i, 0) - m.aod[i]) <= 1e-12);
            CHECK(std::abs(t.angles(i, 1) - m.aoa[i]) <= 1e-12);
            CHECK(std::abs(t.angles(i, 2) - (90.0 - m.zod[i])) <= 1e-12);
            CHECK(std::abs(t.angles(i, 3) - (90.0 - m.zoa[i])) <= 1e-12);
        }
        REQUIRE(t.width.n_elem == 4);
        for (arma::uword k = 0; k < 4; ++k)
            CHECK(t.width[k] == m.width[k]);
        CHECK(t.xpr_dB == m.xpr_dB);
    }
}

TEST_CASE("qd_link_level_get_table - Delay spread, K-factor and power")
{
    for (const auto &name : all_models)
    {
        const ref_model &m = ref_of(name);
        const arma::vec p = ref_power(m);

        // Default ds = 100 ns, given ds, and NaN as the default; sum 1, or the table sum
        for (double ds : {NaN, 100e-9, 300e-9, 2.5e-6})
            for (bool normalize : {true, false})
            {
                const qd_link_level_table t = get(name, {ds}, normalize);
                const double want = std::isnan(ds) ? 100e-9 : ds;
                CHECK(rel_eq(rms_ds(t.delay, t.power), want, 1e-12));
                CHECK(rel_eq(arma::accu(t.power), normalize ? 1.0 : arma::accu(p), 1e-13));
            }
        const qd_link_level_table t0 = get(name), t1 = get(name, {NaN, NaN});
        CHECK(rel_eq(rms_ds(t0.delay, t0.power), 100e-9, 1e-12));
        CHECK(arma::approx_equal(t0.delay, t1.delay, "reldiff", 1e-12));

        if (!m.los)
            continue;

        // K = kf_dB over all fading power; delay spread = ds; the LOS power does not change with normalize = false
        const double km = 10.0 * std::log10(p[0] / (arma::accu(p) - p[0]));
        CHECK(std::abs(k_dB(t0) - km) < 1e-9);
        for (double kf : {-10.0, 0.0, 6.0, 12.0, 20.0, 60.0, 120.0, 159.5, -159.5})
            for (bool normalize : {true, false})
            {
                const qd_link_level_table t = get(name, {300e-9, kf}, normalize);
                REQUIRE(t.delay.n_elem == p.n_elem);
                CHECK(std::abs(k_dB(t) - kf) < 1e-9);
                CHECK(rel_eq(rms_ds(t.delay, t.power), 300e-9, 1e-12));
                if (normalize)
                    CHECK(rel_eq(arma::accu(t.power), 1.0, 1e-13));
                else
                {
                    CHECK(rel_eq(t.power[0], p[0], 1e-14));
                    CHECK(rel_eq(t.power[1], p[1] * std::pow(10.0, 0.1 * (km - kf)), 1e-12));
                }
            }

        // The limit is exactly 10 lg 2^53 dB: at it, one side is removed; 1e-3 dB before it, both are kept
        const double limit = 530.0 * std::log10(2.0);
        CHECK(get(name, {NaN, limit}).delay.n_elem == 1);
        CHECK(get(name, {NaN, limit - 1e-3}).delay.n_elem == p.n_elem);
        CHECK(get(name, {NaN, -limit}).delay.n_elem == p.n_elem - 1);
        CHECK(get(name, {NaN, -limit + 1e-3}).delay.n_elem == p.n_elem);

        // Beyond +160 dB: only the LOS row at delay 0, whatever ds
        for (double kf : {159.6, 4000.0, Inf})
            for (bool normalize : {true, false})
            {
                const qd_link_level_table t = get(name, {1e-6, kf}, normalize);
                REQUIRE(t.delay.n_elem == 1);
                CHECK(t.type[0] == 0);
                CHECK(t.delay[0] == 0.0);
                CHECK(rel_eq(t.power[0], normalize ? 1.0 : p[0], 1e-14));
                CHECK(arma::approx_equal(t.angles.row(0), get(name).angles.row(0), "absdiff", 1e-12));
            }

        // Below -160 dB: no LOS row; with normalize = false, the fading power grows until it is infinite
        for (double kf : {-159.6, -4000.0, -Inf})
        {
            const qd_link_level_table t = get(name, {300e-9, kf});
            REQUIRE(t.delay.n_elem == p.n_elem - 1);
            CHECK(arma::all(t.type == 2u));
            CHECK(rel_eq(rms_ds(t.delay, t.power), 300e-9, 1e-12));
            CHECK(rel_eq(arma::accu(t.power), 1.0, 1e-13));
            for (arma::uword i = 0; i < t.power.n_elem; ++i)
                CHECK(rel_eq(t.power[i] / t.power[0], p[i + 1] / p[1], 1e-12));
        }
        const qd_link_level_table tn = get(name, {300e-9, -159.6}, false);
        REQUIRE(tn.delay.n_elem == p.n_elem - 1);
        CHECK(rel_eq(tn.power[0], p[1] * std::pow(10.0, 0.1 * (km + 159.6)), 1e-12));
        for (double kf : {-4000.0, -Inf})
            REQUIRE_THROWS_WITH(get(name, {300e-9, kf}, false),
                                "Input 'ds_kf' gives a 'kf_dB' that makes the fading power infinite unless the path powers are normalized.");
    }
}

TEST_CASE("qd_link_level_get_table - Beams")
{
    // Without a beam, or with a beam without limits, nothing changes
    for (const auto &name : {"TDL-A", "TDL-C", "TDL-D", "TDL-E"})
    {
        const qd_link_level_table t = get(name, {200e-9});
        for (const arma::vec &b : {arma::vec{360.0, 180.0}, arma::vec{400.0}, arma::vec{1000.0, 500.0}})
        {
            const qd_link_level_table tx = get(name, {200e-9}, true, b), rx = get(name, {200e-9}, true, {}, b),
                                      both = get(name, {200e-9}, true, b, b, {10.0, -20.0, 5.0, 3.0});
            for (const auto *u : {&tx, &rx, &both})
            {
                CHECK(arma::approx_equal(u->delay, t.delay, "absdiff", 1e-12));
                CHECK(arma::approx_equal(u->power, t.power, "reldiff", 1e-14));
                CHECK(arma::approx_equal(u->angles, t.angles, "absdiff", 1e-12));
            }
        }
    }

    // 60 deg at the Tx, CDL-C: exactly clusters 2 to 4 and 6 to 8 (closest rows 7.2 deg inside the edge)
    const qd_link_level_table c_full = get("TDL-C", {}, false);
    const qd_link_level_table c_tx = get("TDL-C", {}, false, {60.0});
    CHECK(rows_of(c_full, c_tx) == std::vector<arma::uword>{2, 3, 4, 6, 7, 8});

    // 60 deg at the Rx, CDL-B: rows 1 to 3 and 6 to 8; rows 6 to 8 are 0.2 deg inside the edge, a wrong tilt sign or
    // plain angle differences keep only rows 1 to 3
    const qd_link_level_table b_full = get("TDL-B", {}, false);
    CHECK(rows_of(b_full, get("TDL-B", {}, false, {}, {60.0})) == std::vector<arma::uword>{1, 2, 3, 6, 7, 8});

    // CDL-E with K = -10 dB: cluster 2 (row 3) is the strongest row and the default direction
    const qd_link_level_table e_full = get("TDL-E", {NaN, -10.0}, false);
    const qd_link_level_table e_tx = get("TDL-E", {NaN, -10.0}, false, {60.0});
    CHECK(e_full.power.index_max() == 2);
    CHECK(rows_of(e_full, e_tx) == ref_rows("TDL-E", 60.0, 60.0, 0.0, 0.0, {NaN, NaN, NaN, NaN}, -10.0));
    CHECK(rows_of(e_full, e_tx) == std::vector<arma::uword>{3, 4, 5, 12, 14, 15});

    // Different widths in azimuth and elevation, Tx, Rx and both, directions above and below the horizon and beyond
    // 90 deg, against the independent mask; each case keeps a part of the rows, and a sign error in heading or tilt,
    // swapped widths, swapped ends or plain angle differences change the rows of each case (checked during development)
    struct beam_case
    {
        const char *name;
        double tx_az, tx_el, rx_az, rx_el;
        std::vector<double> dir;
    };
    const std::vector<beam_case> cases = {
        {"TDL-C", 70.0, 90.0, 0.0, 0.0, {-110.0, NaN, 35.0, NaN}},     // Tx above the horizon
        {"TDL-A", 70.0, 140.0, 0.0, 0.0, {70.0, NaN, -40.0, NaN}},     // Tx below
        {"TDL-B", 50.0, 20.0, 0.0, 0.0, {-60.0, NaN, -20.0, NaN}},     // Tx below
        {"TDL-B", 0.0, 0.0, 140.0, 30.0, {NaN, -150.0, NaN, 51.0}},    // Rx above
        {"TDL-B", 0.0, 0.0, 90.0, 30.0, {NaN, 100.0, NaN, 30.0}},      // Rx above
        {"TDL-A", 0.0, 0.0, 50.0, 140.0, {NaN, 110.0, NaN, -38.0}},    // Rx below
        {"TDL-E", 40.0, 100.0, 90.0, 20.0, {-10.0, NaN, 16.0, NaN}},   // Both, Rx at the strongest row
        {"TDL-C", 70.0, 10.0, 100.0, 45.0, {NaN, NaN, NaN, NaN}},      // Both at the strongest row
        {"TDL-A", 140.0, 30.0, 0.0, 0.0, {-80.0, NaN, -107.0, NaN}},   // Tx beyond -90 deg
        {"TDL-A", 100.0, 60.0, 0.0, 0.0, {30.0, NaN, 120.0, NaN}},     // Tx beyond 90 deg
        {"TDL-A", 0.0, 0.0, 40.0, 80.0, {NaN, 60.0, NaN, 100.0}}};     // Rx beyond 90 deg
    for (const auto &c : cases)
    {
        const arma::vec tx = c.tx_az > 0.0 ? arma::vec{c.tx_az, c.tx_el} : arma::vec();
        const arma::vec rx = c.rx_az > 0.0 ? arma::vec{c.rx_az, c.rx_el} : arma::vec();
        const qd_link_level_table full = get(c.name, {}, false), t = get(c.name, {}, false, tx, rx, arma::vec(c.dir));
        const std::vector<arma::uword> want = ref_rows(c.name, c.tx_az, c.tx_el, c.rx_az, c.rx_el, c.dir);
        CHECK(want.size() > 0);
        CHECK(want.size() < full.delay.n_elem);
        CHECK(rows_of(full, t) == want);
    }

    // Edges are included: a row exactly on the elevation edge (same azimuth) and on the azimuth edge (width from the
    // independent mask) is kept, and removed 1e-6 deg inside
    {
        const ref_model &m = ref_of("TDL-A");
        const qd_link_level_table full = get("TDL-A", {}, false);
        const double az = m.aod[9], el = 90.0 - m.zod[9]; // Row 10
        const arma::vec dir = {az, NaN, el - 10.0, NaN};
        CHECK(rows_of(full, get("TDL-A", {}, false, {360.0, 20.0}, {}, dir)) == ref_rows("TDL-A", 360.0, 20.0, 0.0, 0.0, {az, NaN, el - 10.0, NaN}));
        auto has = [](const std::vector<arma::uword> &r, arma::uword k)
        { return std::find(r.begin(), r.end(), k) != r.end(); };
        CHECK(has(rows_of(full, get("TDL-A", {}, false, {360.0, 20.0}, {}, dir)), 10));
        CHECK(!has(rows_of(full, get("TDL-A", {}, false, {360.0, 20.0 - 1e-6}, {}, dir)), 10));

        double la, le;
        const arma::vec dir2 = {az + 17.0, NaN, el + 3.0, NaN};
        local_angles(az, el, az + 17.0, el + 3.0, la, le);
        const double w = 2.0 * std::abs(la);
        CHECK(has(rows_of(full, get("TDL-A", {}, false, {w, 179.0}, {}, dir2)), 10));
        CHECK(!has(rows_of(full, get("TDL-A", {}, false, {w - 1e-6, 179.0}, {}, dir2)), 10));

        // A tolerance of 1e-9 rad (5.7e-8 deg): a row 3e-8 deg outside the edge is kept, in azimuth and in elevation
        CHECK(has(rows_of(full, get("TDL-A", {}, false, {w - 6e-8, 179.0}, {}, dir2)), 10));
        CHECK(has(rows_of(full, get("TDL-A", {}, false, {360.0, 20.0 - 6e-8}, {}, dir)), 10));
    }

    // Wrapping at +-180 deg: a beam at AOD 175 deg keeps row 1 at AOD -178.1 deg
    {
        const qd_link_level_table full = get("TDL-A", {}, false);
        const std::vector<double> dir = {175.0, NaN, 90.0 - 50.2, NaN};
        const std::vector<arma::uword> r = rows_of(full, get("TDL-A", {}, false, {20.0, 180.0}, {}, arma::vec(dir)));
        CHECK(r == ref_rows("TDL-A", 20.0, 180.0, 0.0, 0.0, dir));
        CHECK(std::find(r.begin(), r.end(), 1) != r.end());
    }

    // Raw powers keep the loss; delays, K and the delay spread are not recalculated; LOS row removed by a beam
    {
        const qd_link_level_table full = get("TDL-D", {100e-9, 12.0}, false);
        const qd_link_level_table t = get("TDL-D", {100e-9, 12.0}, false, {}, {60.0, 30.0}, {NaN, 89.2, NaN, 3.1});
        const std::vector<arma::uword> r = rows_of(full, t);
        CHECK(r == ref_rows("TDL-D", 0.0, 0.0, 60.0, 30.0, {NaN, 89.2, NaN, 3.1}, 12.0));
        CHECK(r.size() >= 3);
        CHECK(r.size() < full.delay.n_elem - 1);
        CHECK(arma::all(t.type == 2u));
        CHECK(arma::accu(t.power) < arma::accu(full.power));
        const qd_link_level_table tn = get("TDL-D", {100e-9, 12.0}, true, {}, {60.0, 30.0}, {NaN, 89.2, NaN, 3.1});
        CHECK(rel_eq(arma::accu(tn.power), 1.0, 1e-13));
        CHECK(arma::approx_equal(tn.delay, t.delay, "reldiff", 1e-12));
        CHECK(std::abs(rms_ds(tn.delay, tn.power) - 100e-9) > 1e-9);
    }

    // NTN TDL models: the beams act on the NTN-CDL rows at the reference elevation of 50 deg. All departures are equal,
    // so a Tx beam keeps all rows or none
    for (const auto &name : {"NTN-TDL-A", "NTN-TDL-B", "NTN-TDL-C", "NTN-TDL-D"})
    {
        CAPTURE(name);
        const qd_link_level_table full = get(name, {}, false);
        CHECK(rows_of(full, get(name, {}, false, {1.0})).size() == full.delay.n_elem);
        CHECK(rows_of(full, get(name, {}, false, {1.0}, {}, {0.0, NaN, -50.0, NaN})).size() == full.delay.n_elem);
        REQUIRE_THROWS_WITH(get(name, {}, false, {10.0}, {}, {20.0, NaN, -50.0, NaN}),
                            "Inputs 'tx_beam_deg' and 'rx_beam_deg' leave no path with power > 0.");
    }
    for (const auto &c : std::vector<beam_case>{{"NTN-TDL-B", 0.0, 0.0, 90.0, 60.0, {NaN, 170.0, NaN, 40.0}},
                                                {"NTN-TDL-D", 0.0, 0.0, 120.0, 100.0, {NaN, NaN, NaN, NaN}},
                                                {"NTN-TDL-A", 10.0, 10.0, 80.0, 40.0, {NaN, -170.0, NaN, 50.0}}})
    {
        CAPTURE(c.name, c.rx_az, c.rx_el);
        const arma::vec tx = c.tx_az > 0.0 ? arma::vec{c.tx_az, c.tx_el} : arma::vec();
        const qd_link_level_table full = get(c.name, {}, false), t = get(c.name, {}, false, tx, {c.rx_az, c.rx_el}, arma::vec(c.dir));
        const std::vector<arma::uword> want = ref_rows(c.name, c.tx_az, c.tx_el, c.rx_az, c.rx_el, c.dir);
        CHECK(want.size() > 0);
        CHECK(want.size() < full.delay.n_elem);
        CHECK(rows_of(full, t) == want);
    }

    // No row left
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, {1.0}, {}, {0.0, NaN, -80.0, NaN}),
                        "Inputs 'tx_beam_deg' and 'rx_beam_deg' leave no path with power > 0.");

    // Error rules
    const std::string wmsg = "' must be empty or hold 1 or 2 finite widths > 0 in [deg].";
    for (const arma::vec &b : {arma::vec{0.0}, arma::vec{-1.0}, arma::vec{NaN}, arma::vec{Inf}, arma::vec{30.0, 0.0},
                               arma::vec{30.0, NaN}, arma::vec{10.0, 20.0, 30.0}})
    {
        REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b), "Input 'tx_beam_deg" + wmsg);
        REQUIRE_THROWS_WITH(get("TDL-A", {}, true, {}, b), "Input 'rx_beam_deg" + wmsg);
    }
    const arma::vec b30 = {30.0};
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b30, b30, {1.0, 2.0, 3.0, 4.0, 5.0}),
                        "Input 'beam_dir_deg' must have at most 4 entries: {AOD, AOA, EOD, EOA}.");
    for (double x : {Inf, -Inf})
        REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b30, b30, {0.0, x, 0.0, 0.0}),
                            "Input 'beam_dir_deg' must hold finite values or NaN.");
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b30, b30, {10.0}), "Input 'beam_dir_deg' must give AOD and EOD together.");
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b30, b30, {NaN, NaN, 10.0}), "Input 'beam_dir_deg' must give AOD and EOD together.");
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b30, b30, {NaN, 10.0}), "Input 'beam_dir_deg' must give AOA and EOA together.");
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b30, b30, {NaN, NaN, NaN, 10.0}), "Input 'beam_dir_deg' must give AOA and EOA together.");
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, {}, b30, {10.0, NaN, 10.0}),
                        "Input 'beam_dir_deg' gives a Tx direction, but 'tx_beam_deg' is empty.");
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, b30, {}, {NaN, 10.0, NaN, 10.0}),
                        "Input 'beam_dir_deg' gives an Rx direction, but 'rx_beam_deg' is empty.");
    REQUIRE_THROWS_WITH(get("TDL-A", {}, true, {}, {}, {10.0, NaN, 10.0}),
                        "Input 'beam_dir_deg' gives a Tx direction, but 'tx_beam_deg' is empty.");
    CHECK_NOTHROW(get("TDL-A", {}, true, b30, b30, {NaN, NaN, NaN, NaN}));
    CHECK_NOTHROW(get("TDL-A", {}, true, {}, {}, {NaN, NaN}));

    // Beams never meet the CDL models (angle scaling)
    CHECK_THROWS_AS(qd_link_level_get_table("CDL-A", false, {}, b30, {}, {}, {}, {}, {}, true, false, false), std::logic_error);
    CHECK_THROWS_AS(qd_link_level_get_table("CDL-A", false, {}, {}, b30, {}, {}, {}, {}, true, false, false), std::logic_error);
    CHECK_THROWS_AS(qd_link_level_get_table("CDL-A", false, {}, {}, {}, {NaN}, {}, {}, {}, true, false, false), std::logic_error);
}

TEST_CASE("qd_link_level_get_table - Window")
{
    for (const auto &name : {"CDL-C", "TDL-E", "CDL-D"})
    {
        const qd_link_level_table full = get(name, {300e-9}, true), raw = get(name, {300e-9}, false);
        const arma::uword n = full.delay.n_elem;
        const arma::vec sorted = arma::sort(full.delay);
        const double t0 = sorted[2], t1 = sorted[n - 4]; // Limits taken from returned delays

        const qd_link_level_table t = get(name, {300e-9}, true, {}, {}, {}, {t0, t1});
        const qd_link_level_table tr = get(name, {300e-9}, false, {}, {}, {}, {t0, t1});
        std::vector<arma::uword> want;
        for (arma::uword i = 0; i < n; ++i)
            if (full.delay[i] >= t0 && full.delay[i] <= t1)
                want.push_back(i + 1);
        CHECK(want.size() < n);
        CHECK(rows_of(raw, tr) == want); // Both limits included, delays unchanged
        REQUIRE(t.delay.n_elem == want.size());
        CHECK(rel_eq(arma::accu(t.power), 1.0, 1e-13));
        CHECK(arma::approx_equal(t.delay, tr.delay, "reldiff", 1e-12));
        for (arma::uword j = 0; j < t.power.n_elem; ++j)
            CHECK(rel_eq(t.power[j] / t.power[0], tr.power[j] / tr.power[0], 1e-13)); // Power ratios unchanged
        CHECK(arma::accu(tr.power) < arma::accu(raw.power));                         // The removed power stays lost

        // Window around a single delay; the full window; nothing left
        const qd_link_level_table one = get(name, {300e-9}, true, {}, {}, {}, {t0, t0});
        CHECK(arma::approx_equal(one.delay, arma::vec(one.delay.n_elem, arma::fill::value(t0)), "reldiff", 1e-12));
        CHECK(rel_eq(arma::accu(one.power), 1.0, 1e-13));
        CHECK(get(name, {300e-9}, true, {}, {}, {}, {0.0, sorted[n - 1]}).delay.n_elem == n);
        REQUIRE_THROWS_WITH(get(name, {300e-9}, true, {}, {}, {}, {sorted[n - 1] * 1.001, sorted[n - 1] * 2.0}),
                            "Input 'window' leaves no path with power > 0.");
    }

    // Window and beam together: the beam points at the strongest row (row 6 of CDL-C) before the window removes it, so
    // the window keeps rows 2 to 4 of the beam; with the window first, the beam would point at row 2 and keep 1 to 5
    {
        const qd_link_level_table full = get("TDL-C", {}, false);
        const qd_link_level_table t = get("TDL-C", {}, false, {60.0}, {}, {}, {0.0, full.delay[3]});
        CHECK(rows_of(full, t) == std::vector<arma::uword>{2, 3, 4});
    }

    // The LOS row is kept by a window from 0, with its type and angles
    {
        const qd_link_level_table full = get("CDL-D", {}, false);
        const qd_link_level_table t = get("CDL-D", {}, false, {}, {}, {}, {0.0, full.delay[4]});
        const std::vector<arma::uword> r = rows_of(full, t);
        CHECK(r.size() > 1);
        CHECK(r.front() == 1);
        CHECK(t.type[0] == 0);
    }

    // Window and beam together: the window acts on the rows the beam kept
    const qd_link_level_table tb = get("TDL-C", {}, false, {60.0}), tw = get("TDL-C", {}, false, {60.0}, {}, {}, {0.0, 30e-9});
    CHECK(tw.delay.n_elem < tb.delay.n_elem);
    CHECK(arma::all(tw.delay <= 30e-9));

    const std::string msg = "Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end.";
    for (const arma::vec &w : {arma::vec{1e-9}, arma::vec{0.0, 1e-9, 2e-9}, arma::vec{-1e-9, 1e-9}, arma::vec{2e-9, 1e-9},
                               arma::vec{NaN, 1e-9}, arma::vec{0.0, Inf}})
        REQUIRE_THROWS_WITH(get("TDL-A", {}, true, {}, {}, {}, w), msg);
}

TEST_CASE("qd_link_level_get_table - Model names and ds_kf")
{
    for (const auto &name : {"CDL-F", "cdl-a", "TDL-A", "CDL", "", "NTN-CDL-E", "ntn-cdl-a", "NTN-TDL-A", "CDL-NTN-A"})
        REQUIRE_THROWS_WITH(qd_link_level_get_table(name, false, {}, {}, {}, {}, {}, {}, {}, true, false, false), msg_cdl);
    for (const auto &name : {"TDL-F", "tdl-a", "CDL-A", "TDL-A ", "NTN-TDL-E", "NTN-CDL-A", "NTN-TDLA", "NTN-TDLC5-200"})
        REQUIRE_THROWS_WITH(qd_link_level_get_table(name, true, {}, {}, {}, {}, {}, {}, {}, true, false, false), msg_tdl);

    REQUIRE_THROWS_WITH(get("CDL-A", {1e-7, 1.0, 2.0}), "Input 'ds_kf' must have at most 2 entries: {ds, kf_dB}.");
    for (double ds : {0.0, -1e-7, Inf, -Inf})
        REQUIRE_THROWS_WITH(get("TDL-D", {ds}), "Input 'ds_kf' must hold a finite delay spread 'ds' > 0, or NaN.");
    for (double ds : {1.0001e-4, 300.0}) // A value in ns
    {
        REQUIRE_THROWS_WITH(get("CDL-A", {ds}), "Input 'ds_kf' must give 'ds' in s, at most 1e-4, e.g. 300e-9.");
        REQUIRE_THROWS_WITH(get("TDL-A", {ds}), "Input 'ds_kf' must give 'ds' in s, at most 1e-4, e.g. 300e-9.");
    }
    CHECK_NOTHROW(get("CDL-A", {1e-4}));
    for (const auto &name : {"CDL-A", "CDL-B", "CDL-C", "TDL-A", "TDL-B", "TDL-C", "NTN-CDL-A", "NTN-CDL-B", "NTN-TDL-A", "NTN-TDL-B"})
        for (double kf : {0.0, Inf, -Inf})
            REQUIRE_THROWS_WITH(get(name, {NaN, kf}), "Input 'ds_kf' must not set 'kf_dB' for '" + std::string(name) +
                                                          "', which has no LOS path.");
    CHECK_NOTHROW(get("CDL-A", {NaN, NaN}));
}

namespace
{
    // Angle scaling (TR 38.901 clause 7.7.5.1, Annex A.3 and A.4), computed here with explicit sums in [deg]
    const double deg = arma::datum::pi / 180.0;

    double a4_mean(const arma::vec &a, const arma::vec &p) // Annex A.4
    {
        double re = 0.0, im = 0.0;
        for (arma::uword i = 0; i < a.n_elem; ++i)
            re += p[i] * std::cos(a[i] * deg), im += p[i] * std::sin(a[i] * deg);
        return std::atan2(im, re) / deg;
    }

    double a3_spread(const arma::vec &a, const arma::vec &p) // Annex A.3
    {
        double re = 0.0, im = 0.0;
        for (arma::uword i = 0; i < a.n_elem; ++i)
            re += p[i] * std::cos(a[i] * deg), im += p[i] * std::sin(a[i] * deg);
        const double r = std::min(1.0, std::sqrt(re * re + im * im) / arma::accu(p));
        return std::sqrt(-2.0 * std::log(r)) / deg;
    }

    double wrap180(double x) { return x - 360.0 * std::ceil((x - 180.0) / 360.0); } // (-180, 180]

    // Largest difference between two angle columns; azimuth (k = 0, 1) modulo 360 deg
    double max_diff(const arma::vec &a, const arma::vec &b, arma::uword k)
    {
        double m = 0.0;
        for (arma::uword i = 0; i < a.n_elem; ++i)
            m = std::max(m, std::abs(k < 2 ? wrap180(a[i] - b[i]) : a[i] - b[i]));
        return m;
    }

    // Eq. 7.7-5 (mu_des = NaN: the model mean) or eq. 7.7-6 (keep_los, LOS in row 0) for one column of table angles a0
    // with the powers p (after K) and the factor s
    arma::vec scaled(const arma::vec &a0, const arma::vec &p, double s, double mu_des, bool keep_los)
    {
        const double mu = a4_mean(a0, p);
        arma::vec ai(a0.n_elem);
        for (arma::uword i = 0; i < a0.n_elem; ++i)
            ai[i] = s * wrap180(a0[i] - mu);
        if (keep_los)
            return ai - ai[0] + a0[0];
        return ai - a4_mean(ai, p) + (std::isnan(mu_des) ? mu : mu_des);
    }

    arma::vec at(arma::uword k, double v) // {NaN, NaN, NaN, NaN} with entry k = v
    {
        arma::vec x(4);
        x.fill(arma::datum::nan);
        x[k] = v;
        return x;
    }

    qd_link_level_table ang(const std::string &name, arma::vec spread, arma::vec mean = {}, arma::vec ds_kf = {},
                            bool keep_los = false, bool scale_rays = true, arma::vec window = {})
    {
        return qd_link_level_get_table(name, false, ds_kf, {}, {}, {}, spread, mean, window, true, keep_los, scale_rays);
    }
}

TEST_CASE("qd_link_level_get_table - Scale factors of Table 7.7.5.1-1")
{
    // TR 38.901 v19.5.0 Table 7.7.5.1-1: model, angle {0 AOD, 1 AOA, 2 ZOD, 3 ZOA}, desired spread, scale factor (NaN =
    // N/A). The stray 0.2397 in the CDL-E ASD-25 row is no ZOA value. CDL-D AOA 30 lies close to the largest spread of
    // that model (30.0005 deg), so its factor is tested by the spread only.
    struct sf
    {
        const char *model;
        arma::uword k;
        double spread, s;
    };
    const std::vector<sf> table = {
        {"CDL-A", 0, 5, 0.0680}, {"CDL-A", 0, 10, 0.1360}, {"CDL-A", 0, 15, 0.2041}, {"CDL-A", 0, 25, 0.3405},
        {"CDL-A", 1, 30, 0.3531}, {"CDL-A", 1, 45, 0.5268}, {"CDL-A", 1, 60, 0.6981},
        {"CDL-A", 3, 5, 0.2397}, {"CDL-A", 3, 10, 0.4802}, {"CDL-A", 3, 15, 0.7225},
        {"CDL-A", 2, 1, 0.0352}, {"CDL-A", 2, 3, 0.1056}, {"CDL-A", 2, 5, 0.1761},
        {"CDL-B", 0, 5, 0.1238}, {"CDL-B", 0, 10, 0.2475}, {"CDL-B", 0, 15, 0.3710}, {"CDL-B", 0, 25, 0.6168},
        {"CDL-B", 1, 30, 0.5417}, {"CDL-B", 1, 45, 0.8081}, {"CDL-B", 1, 60, 1.0709},
        {"CDL-B", 3, 5, 0.6519}, {"CDL-B", 3, 10, 1.3018}, {"CDL-B", 3, 15, 1.9480},
        {"CDL-B", 2, 1, 0.1940}, {"CDL-B", 2, 3, 0.5822}, {"CDL-B", 2, 5, 0.9705},
        {"CDL-C", 0, 5, 0.1281}, {"CDL-C", 0, 10, 0.2568}, {"CDL-C", 0, 15, 0.3864}, {"CDL-C", 0, 25, 0.6513},
        {"CDL-C", 1, 30, 0.4307}, {"CDL-C", 1, 45, 0.6447}, {"CDL-C", 1, 60, 0.8585},
        {"CDL-C", 3, 5, 0.6476}, {"CDL-C", 3, 10, 1.2971}, {"CDL-C", 3, 15, 1.9504},
        {"CDL-C", 2, 1, 0.3643}, {"CDL-C", 2, 3, 1.0929}, {"CDL-C", 2, 5, 1.8219},
        {"CDL-D", 0, 5, 0.3231}, {"CDL-D", 0, 10, 0.6652}, {"CDL-D", 0, 15, 1.0594}, {"CDL-D", 0, 25, 5.8637},
        {"CDL-D", 1, 30, 9.8888}, {"CDL-D", 1, 45, NaN}, {"CDL-D", 1, 60, NaN},
        {"CDL-D", 3, 5, 4.3268}, {"CDL-D", 3, 10, 8.8868}, {"CDL-D", 3, 15, 14.0344},
        {"CDL-D", 2, 1, 0.4477}, {"CDL-D", 2, 3, 1.3469}, {"CDL-D", 2, 5, 2.2579},
        {"CDL-E", 0, 5, 0.3950}, {"CDL-E", 0, 10, 0.8009}, {"CDL-E", 0, 15, 1.2330}, {"CDL-E", 0, 25, 2.3627},
        {"CDL-E", 1, 30, 2.9733}, {"CDL-E", 1, 45, NaN}, {"CDL-E", 1, 60, NaN},
        {"CDL-E", 3, 5, 6.9195}, {"CDL-E", 3, 10, 14.8378}, {"CDL-E", 3, 15, 27.2849},
        {"CDL-E", 2, 1, 0.9714}, {"CDL-E", 2, 3, 2.9180}, {"CDL-E", 2, 5, 4.8774}};
    REQUIRE(table.size() == 65);

    int n_factor = 0, n_spread = 0;
    for (const sf &e : table)
    {
        CAPTURE(e.model, e.k, e.spread);
        if (std::isnan(e.s))
        {
            CHECK_THROWS_AS(ang(e.model, at(e.k, e.spread)), std::invalid_argument);
            continue;
        }
        const qd_link_level_table t = ang(e.model, at(e.k, e.spread));
        const double s = t.width[e.k] / ref_of(e.model).width[e.k];
        if (!(std::string(e.model) == "CDL-D" && e.k == 1))
        {
            CHECK(std::abs(s - e.s) <= 2e-4); // largest difference measured: 1.6e-4 (CDL-E ZOA 15)
            ++n_factor;
        }
        CHECK(std::abs(a3_spread(t.angles.col(e.k), t.power) - e.spread) <= 1e-6);
        ++n_spread;
    }
    CHECK(n_factor == 60);
    CHECK(n_spread == 61);

    // A K-factor that needs more than the largest factor of the table (27.3): CDL-E, K = 20 dB, ASD 10 deg (s = 59.0)
    const qd_link_level_table t = ang("CDL-E", at(0, 10.0), {}, {NaN, 20.0});
    CHECK(t.width[0] / 5.0 > 27.3);
    CHECK(std::abs(a3_spread(t.angles.col(0), t.power) - 10.0) <= 1e-6);
}

TEST_CASE("qd_link_level_get_table - Angle mapping")
{
    // Each case: model, spread_deg, mean_deg, ds_kf, keep_los. Expected angles from eq. 7.7-5 or 7.7-6 with the A.4
    // means computed here, the powers after K and s = returned width / table width; angles without inputs unchanged
    struct mc
    {
        std::string model;
        arma::vec spread, mean, ds_kf;
        bool keep_los;
    };
    const std::vector<mc> cases = {
        {"CDL-B", {10, 45, 3, 10}, {30, -150, 5, 10}, {}, false},    // eq. 7.7-5 with requested means
        {"CDL-C", {25, NaN, 1}, {}, {}, false},                      // model means, AOA and EOA without inputs
        {"CDL-A", {}, {170, NaN, NaN, -20}, {}, false},              // means without spreads (s = 1), across +-180 deg
        {"CDL-B", {}, {NaN, NaN, NaN, 100}, {}, false},              // EOA mean beyond the pole, not wrapped
        {"CDL-C", {}, {540, NaN, 250}, {}, false},                   // azimuth mean wrapped, elevation beyond 180 deg kept
        {"CDL-E", {NaN, NaN, NaN, 15}, {}, {}, true},                // eq. 7.7-6, elevations up to 214 deg, not wrapped
        {"CDL-D", {5, 30, 1, 15}, {}, {}, true},                     // eq. 7.7-6
        {"CDL-E", {15, 30, 3, 5}, {-60, 20, -10, 30}, {NaN, 3.0}, false}, // powers after K
        {"CDL-E", {NaN, NaN, 5}, {}, {NaN, 0.0}, true},              // eq. 7.7-6 after K, one angle
        {"CDL-C", {0, 0, 0, 0}, {40, NaN, 12}, {}, false},           // spread 0: requested or model mean
        {"CDL-D", {0, 0, 0, 0}, {}, {}, true}};                      // spread 0: the LOS direction
    for (const mc &c : cases)
    {
        CAPTURE(c.model, c.spread.t(), c.mean.t(), c.ds_kf.t(), c.keep_los);
        const qd_link_level_table t0 = ang(c.model, {}, {}, c.ds_kf);
        const qd_link_level_table t = ang(c.model, c.spread, c.mean, c.ds_kf, c.keep_los);
        REQUIRE(t.angles.n_rows == t0.angles.n_rows);
        for (arma::uword k = 0; k < 4; ++k)
        {
            CAPTURE(k);
            const double sp = k < c.spread.n_elem ? c.spread[k] : NaN, mu = k < c.mean.n_elem ? c.mean[k] : NaN;
            if (std::isnan(sp) && std::isnan(mu))
            {
                CHECK(arma::approx_equal(t.angles.col(k), t0.angles.col(k), "absdiff", 0.0));
                continue;
            }
            const double s = std::isnan(sp) ? 1.0 : t.width[k] / t0.width[k];
            CHECK(max_diff(t.angles.col(k), scaled(t0.angles.col(k), t0.power, s, mu, c.keep_los), k) <= 1e-9);
            if (sp > 0.0) // At spread 0, A.3 gives sqrt(2 eps) = 1.2e-6 deg from rounding; the angles are checked above
                CHECK(std::abs(a3_spread(t.angles.col(k), t.power) - sp) <= 1e-6);
            if (!std::isnan(mu)) // A.4 is circular, also for elevation; the unwrapped angles are checked above
                CHECK(std::abs(wrap180(a4_mean(t.angles.col(k), t.power) - mu)) <= 1e-9);
            if (c.keep_los)
                CHECK(std::abs(t.angles(0, k) - t0.angles(0, k)) <= 1e-9);
            if (k >= 2 && c.model == "CDL-E" && c.keep_los && sp == 15.0)
                CHECK(arma::abs(t.angles.col(k)).max() > 180.0); // the case reaches beyond the range of a wrapped elevation
            if (k < 2)
                CHECK((t.angles.col(k).min() >= -180.0 && t.angles.col(k).max() < 180.0));
        }
    }

    // The LOS shift with eq. 7.7-5 and the model mean (+1.15 deg for CDL-D AOD 5, +1.61 deg in elevation for CDL-E
    // ZOA 15), but none with eq. 7.7-6
    CHECK(std::abs(ang("CDL-D", at(0, 5.0)).angles(0, 0) - ref_of("CDL-D").aod[0] - 1.15) < 0.01);
    CHECK(std::abs(ang("CDL-E", at(3, 15.0)).angles(0, 3) - (90.0 - ref_of("CDL-E").zoa[0]) - 1.61) < 0.01);
    CHECK(std::abs(ang("CDL-E", at(3, 15.0), {}, {}, true).angles(0, 3) - (90.0 - ref_of("CDL-E").zoa[0])) <= 1e-9);

    // The angles are scaled with the powers before the window (decision of the step order): the rows that the window
    // keeps have the angles and widths of the call without window
    const arma::vec sp = {10, 30, 3, 10}, mean = {20, NaN, 5};
    const qd_link_level_table tn = ang("CDL-B", sp, mean);
    const qd_link_level_table tw = ang("CDL-B", sp, mean, {}, false, true, {0.0, arma::median(tn.delay)});
    REQUIRE(tw.delay.n_elem < tn.delay.n_elem);
    CHECK(arma::approx_equal(tw.width, tn.width, "absdiff", 1e-12));
    for (arma::uword i = 0; i < tw.delay.n_elem; ++i)
    {
        const arma::uvec j = arma::find(arma::abs(tn.delay - tw.delay[i]) <= 1e-18 && tn.power > 0.0);
        REQUIRE(j.n_elem >= 1);
        CHECK(arma::approx_equal(tw.angles.row(i), tn.angles.row(j[0]), "absdiff", 1e-12));
    }
}

TEST_CASE("qd_link_level_get_table - Cluster widths and scale_rays")
{
    const arma::vec table_width(ref_of("CDL-B").width);
    const qd_link_level_table t0 = ang("CDL-B", {});
    const qd_link_level_table tf = ang("CDL-B", {10, NaN, 3}, {NaN, 20}, {}, false, false);
    const qd_link_level_table ts = ang("CDL-B", {10, NaN, 3}, {NaN, 20}, {}, false, true);
    CHECK(arma::approx_equal(t0.width, table_width, "absdiff", 0.0));
    CHECK(arma::approx_equal(tf.width, table_width, "absdiff", 0.0));
    CHECK(ts.width[1] == table_width[1]); // mean only: s = 1
    CHECK(ts.width[3] == table_width[3]); // no input
    CHECK(std::abs(ts.width[0] / table_width[0] - 0.2475) <= 2e-4);
    CHECK(std::abs(ts.width[2] / table_width[2] - 0.5822) <= 2e-4);

    // scale_rays changes only the widths
    CHECK(arma::all(tf.type == ts.type));
    CHECK(arma::approx_equal(tf.delay, ts.delay, "absdiff", 1e-18));
    CHECK(arma::approx_equal(tf.power, ts.power, "absdiff", 1e-12));
    CHECK(arma::approx_equal(tf.angles, ts.angles, "absdiff", 1e-12));
    CHECK(tf.xpr_dB == ts.xpr_dB);

    // Spread 0 gives s = 0: zero widths with scale_rays
    const qd_link_level_table t_zero = ang("CDL-B", {0, NaN, 0});
    CHECK(t_zero.width[0] == 0.0);
    CHECK(t_zero.width[2] == 0.0);
    CHECK(t_zero.width[1] == table_width[1]);
}

TEST_CASE("qd_link_level_get_table - Angle inputs: errors and infinite K")
{
    using Catch::Matchers::ContainsSubstring;
    const qd_link_level_table t0 = ang("CDL-D", {});

    // Not given: empty, NaN or missing trailing values
    for (const arma::vec &x : {arma::vec{}, arma::vec{NaN}, arma::vec{NaN, NaN, NaN, NaN}})
    {
        const qd_link_level_table t = ang("CDL-D", x, x, {}, true);
        CHECK(arma::approx_equal(t.angles, t0.angles, "absdiff", 0.0));
        CHECK(arma::approx_equal(t.width, t0.width, "absdiff", 0.0));
    }

    REQUIRE_THROWS_WITH(ang("CDL-A", {1, 2, 3, 4, 5}), "Input 'spread_deg' must have at most 4 entries: {ASD, ASA, ESD, ESA}.");
    for (double x : {Inf, -Inf, -1.0, -1e-300})
        REQUIRE_THROWS_WITH(ang("CDL-A", at(2, x)), "Input 'spread_deg' must hold finite values >= 0 in [deg], or NaN.");
    REQUIRE_THROWS_WITH(ang("CDL-A", {}, {1, 2, 3, 4, 5}), "Input 'mean_deg' must have at most 4 entries: {AOD, AOA, EOD, EOA}.");
    for (double x : {Inf, -Inf})
        REQUIRE_THROWS_WITH(ang("CDL-A", {}, at(1, x)), "Input 'mean_deg' must hold finite values in [deg], or NaN.");
    for (const auto &name : {"CDL-A", "CDL-B", "CDL-C"})
        REQUIRE_THROWS_WITH(ang(name, {}, {}, {}, true), "Flag 'keeplos' cannot be set for '" + std::string(name) +
                                                             "', which has no LOS path.");
    for (arma::uword k = 0; k < 4; ++k)
        REQUIRE_THROWS_WITH(ang("CDL-E", {}, at(k, 0.0), {}, true),
                            "Flag 'keeplos' and input 'mean_deg' cannot be combined: 'keeplos' keeps the LOS direction.");

    // Angle inputs belong to CDL models
    for (bool keep_los : {false, true})
        for (bool scale_rays : {false, true})
            if (keep_los || scale_rays)
                CHECK_THROWS_AS(qd_link_level_get_table("TDL-D", true, {}, {}, {}, {}, {}, {}, {}, true, keep_los, scale_rays),
                                std::logic_error);
    CHECK_THROWS_AS(qd_link_level_get_table("TDL-D", true, {}, {}, {}, {}, {NaN}, {}, {}, true, false, false), std::logic_error);
    CHECK_THROWS_AS(qd_link_level_get_table("TDL-D", true, {}, {}, {}, {}, {}, {NaN}, {}, true, false, false), std::logic_error);

    // Spreads that cannot be reached: the angle, the model, the request and the largest spread found
    REQUIRE_THROWS_WITH(ang("CDL-D", at(1, 45.0)), ContainsSubstring("Input 'spread_deg' asks for an ASA of 45 deg, but 'CDL-D' reaches at most 30.000"));
    REQUIRE_THROWS_WITH(ang("CDL-E", at(1, 60.0)), ContainsSubstring("ASA of 60 deg, but 'CDL-E' reaches at most 35.8 deg."));
    REQUIRE_THROWS_WITH(ang("CDL-A", at(2, 90.0)), ContainsSubstring("an ESD of 90 deg, but 'CDL-A' reaches at most"));

    // kf_dB = Inf: only the LOS row; a spread > 0 throws, spread 0 and a mean move the LOS direction
    for (arma::uword k = 0; k < 4; ++k)
        REQUIRE_THROWS_WITH(ang("CDL-D", at(k, 1.0), {}, {NaN, Inf}),
                            ContainsSubstring("reaches at most 0 deg; the LOS path alone has no spread."));
    const arma::rowvec los = t0.angles.row(0);
    for (bool keep_los : {false, true})
    {
        const qd_link_level_table t = ang("CDL-D", {0, 0, 0, 0}, {}, {NaN, Inf}, keep_los);
        REQUIRE(t.angles.n_rows == 1);
        CHECK(arma::approx_equal(t.angles.row(0), los, "absdiff", 1e-12));
    }
    const qd_link_level_table tm = ang("CDL-D", {}, {30, -100, 5, 20}, {NaN, Inf});
    for (arma::uword k = 0; k < 4; ++k)
        CHECK(max_diff(tm.angles.col(k), arma::vec{arma::rowvec{30, -100, 5, 20}[k]}, k) <= 1e-12);

    // kf_dB = -Inf: keep_los still uses the table LOS direction as reference, which has no power in the means
    const ref_model &e = ref_of("CDL-E");
    arma::vec p = ref_power(e);
    p[0] = 0.0;
    const arma::vec sp = {5, 30, 1, 5};
    const qd_link_level_table t = ang("CDL-E", sp, {}, {NaN, -Inf}, true);
    REQUIRE(t.angles.n_rows == e.delay.size() - 1);
    for (arma::uword k = 0; k < 4; ++k)
    {
        CAPTURE(k);
        const std::vector<double> &a = k == 0 ? e.aod : (k == 1 ? e.aoa : (k == 2 ? e.zod : e.zoa));
        arma::vec a0(a);
        if (k > 1)
            a0 = 90.0 - a0;
        const arma::vec x = scaled(a0, p, t.width[k] / e.width[k], NaN, true);
        CHECK(max_diff(t.angles.col(k), x.tail(x.n_elem - 1), k) <= 1e-9);
        CHECK(std::abs(a3_spread(t.angles.col(k), t.power) - sp[k]) <= 1e-6);
    }
}

TEST_CASE("qd_link_level_get_table - NTN models: satellite elevation")
{
    using Catch::Matchers::ContainsSubstring;

    // TR 38.811 clause 6.9.1: the tables hold a satellite elevation of 50 deg (all EOD -50 deg). The EOD entry of
    // mean_deg is minus the satellite elevation alpha: all EOD become -alpha (eq. 6.9-1), and all EOA move by alpha - 50
    // deg after the other steps (eq. 6.9-2), unless an EOA mean is given, which is then the final mean
    for (const auto &name : {"NTN-CDL-A", "NTN-CDL-B", "NTN-CDL-C", "NTN-CDL-D"})
    {
        CAPTURE(name);
        const ref_model &m = ref_of(name);
        const qd_link_level_table t0 = ang(name, {});
        const arma::uword n = t0.angles.n_rows;
        CHECK(arma::approx_equal(t0.angles.col(2), arma::vec(n, arma::fill::value(-50.0)), "absdiff", 1e-12));
        for (arma::uword i = 0; i < n; ++i)
            CHECK(std::abs(t0.angles(i, 3) - (90.0 - m.zoa[i])) <= 1e-12);

        // Elevation only: EOD -alpha, EOA + (alpha - 50 deg); azimuths and widths unchanged; the LOS arrives at alpha
        for (double alpha : {70.0, 30.0, 90.0})
        {
            CAPTURE(alpha);
            const qd_link_level_table t = ang(name, {}, at(2, -alpha));
            CHECK(max_diff(t.angles.col(2), arma::vec(n, arma::fill::value(-alpha)), 2) <= 1e-12);
            CHECK(max_diff(t.angles.col(3), t0.angles.col(3) + (alpha - 50.0), 3) <= 1e-12);
            CHECK(max_diff(t.angles.col(0), t0.angles.col(0), 0) <= 1e-12);
            CHECK(max_diff(t.angles.col(1), t0.angles.col(1), 1) <= 1e-12);
            CHECK(arma::approx_equal(t.width, t0.width, "absdiff", 0.0));
            if (m.los)
                CHECK(std::abs(t.angles(0, 3) - alpha) <= 1e-12);
        }

        // ASA and ZSA requests at 70 deg: eq. 7.7-5 with the model means, then the EOA shift of 20 deg; the requested
        // spreads are met and the EOA mean is the model mean + 20 deg
        const arma::vec sp = {NaN, 5.0, NaN, 2.0};
        const qd_link_level_table ts = ang(name, sp, at(2, -70.0));
        for (arma::uword k : {1, 3})
        {
            CAPTURE(k);
            const double s = ts.width[k] / t0.width[k];
            const arma::vec want = scaled(t0.angles.col(k), t0.power, s, NaN, false) + (k == 3 ? 20.0 : 0.0);
            CHECK(max_diff(ts.angles.col(k), want, k) <= 1e-9);
            CHECK(std::abs(a3_spread(ts.angles.col(k), ts.power) - sp[k]) <= 1e-6);
        }
        CHECK(std::abs(wrap180(a4_mean(ts.angles.col(3), ts.power) - a4_mean(t0.angles.col(3), t0.power) - 20.0)) <= 1e-9);

        // A given EOA mean is the final mean (eq. 7.7-5), without the shift; the result equals that without the EOD entry
        for (const arma::vec &spread : {arma::vec{}, sp})
        {
            const qd_link_level_table tm = ang(name, spread, {NaN, NaN, -70.0, 35.0});
            const qd_link_level_table tr = ang(name, spread, {NaN, NaN, NaN, 35.0});
            CHECK(std::abs(wrap180(a4_mean(tm.angles.col(3), tm.power) - 35.0)) <= 1e-9);
            CHECK(max_diff(tm.angles.col(3), tr.angles.col(3), 3) <= 1e-12);
            CHECK(max_diff(tm.angles.col(2), arma::vec(n, arma::fill::value(-70.0)), 2) <= 1e-12);
        }

        // A departure spread other than 0 cannot be reached (all departures are equal); 0 is accepted
        REQUIRE_THROWS_WITH(ang(name, at(0, 5.0)), "Input 'spread_deg' asks for an ASD of 5 deg, but '" + std::string(name) +
                                                       "' reaches at most 0 deg.");
        REQUIRE_THROWS_WITH(ang(name, at(2, 1.0), at(2, -70.0)), "Input 'spread_deg' asks for an ESD of 1 deg, but '" +
                                                                    std::string(name) + "' reaches at most 0 deg.");
        const qd_link_level_table tz = ang(name, {0.0, NaN, 0.0}, at(2, -70.0));
        CHECK(max_diff(tz.angles.col(2), arma::vec(n, arma::fill::value(-70.0)), 2) <= 1e-12);
        CHECK(max_diff(tz.angles.col(0), t0.angles.col(0), 0) <= 1e-12);

        // The satellite elevation must be in (0, 90] deg
        const std::string msg = "Input 'mean_deg' must hold an EOD in [-90, 0) deg for '" + std::string(name) +
                                "': minus the satellite elevation, which must be in (0, 90] deg.";
        for (double e : {0.0, -0.0, -91.0, 10.0, 400.0})
            REQUIRE_THROWS_WITH(ang(name, {}, at(2, e)), msg);
        CHECK_NOTHROW(ang(name, {}, at(2, -1e-9)));
    }

    // keep_los (NTN-CDL-C and NTN-CDL-D): allowed with the EOD entry, the LOS arrives at alpha also with a ZSA request;
    // not with any other mean
    for (const auto &name : {"NTN-CDL-C", "NTN-CDL-D"})
    {
        CAPTURE(name);
        const qd_link_level_table t0 = ang(name, {});
        const qd_link_level_table t = ang(name, {NaN, 5.0, NaN, 2.0}, at(2, -70.0), {}, true);
        CHECK(std::abs(t.angles(0, 3) - 70.0) <= 1e-9);
        CHECK(std::abs(a3_spread(t.angles.col(3), t.power) - 2.0) <= 1e-6);
        const arma::vec want = scaled(t0.angles.col(3), t0.power, t.width[3] / t0.width[3], NaN, true) + 20.0;
        CHECK(max_diff(t.angles.col(3), want, 3) <= 1e-9);
        CHECK(max_diff(t.angles.col(2), arma::vec(t.angles.n_rows, arma::fill::value(-70.0)), 2) <= 1e-12);
        const qd_link_level_table tn = ang(name, {NaN, NaN, NaN, 2.0}, at(2, -70.0)); // Without keep_los, the LOS moves
        CHECK(std::abs(tn.angles(0, 3) - 70.0) > 1e-3);
        for (arma::uword k : {0, 1, 3})
            REQUIRE_THROWS_WITH(ang(name, {}, k == 1 ? arma::vec{NaN, 10.0, -70.0} : at(k, 10.0), {}, true),
                                "Flag 'keeplos' and input 'mean_deg' cannot be combined: 'keeplos' keeps the LOS direction.");
        REQUIRE_THROWS_WITH(ang(name, {}, {NaN, NaN, -70.0, 60.0}, {}, true),
                            "Flag 'keeplos' and input 'mean_deg' cannot be combined: 'keeplos' keeps the LOS direction.");

        // kf_dB = Inf: the LOS alone, at EOD -70 and EOA 70 deg
        const qd_link_level_table tl = ang(name, {}, at(2, -70.0), {NaN, Inf});
        REQUIRE(tl.angles.n_rows == 1);
        CHECK(std::abs(tl.angles(0, 2) + 70.0) <= 1e-12);
        CHECK(std::abs(tl.angles(0, 3) - 70.0) <= 1e-12);
    }

    // The TR 38.901 models take the EOD entry as an ordinary mean (eq. 7.7-5), without a range check or an EOA shift
    const qd_link_level_table c0 = ang("CDL-D", {}), c1 = ang("CDL-D", {}, at(2, 10.0));
    CHECK(std::abs(a4_mean(c1.angles.col(2), c1.power) - 10.0) <= 1e-9);
    CHECK(arma::approx_equal(c1.angles.col(3), c0.angles.col(3), "absdiff", 0.0));
}

namespace
{
    // Transcription of the fixed TDL profiles, delays in [ns] and powers in [dB]: TS 38.101-4 v19.4.0 Annex B.2.1 (Tables
    // B.2.1.1-2 to B.2.1.1-5, B.2.1.2-3, B.2.1.2-5 and B.2.1.2-6; the FR2 Tables B.2.1.2-2 and B.2.1.2-4 repeat TDLA30
    // and TDLD30), TS 36.101 v19.6.0 Tables B.2.1-2 to B.2.1-4 and TS 38.101-5 v20.1.0 Tables B.2.1-2 and B.2.1-3. The
    // first row of TDLD30, TDLD10 and NTN-TDLC5 is the LOS path. The nominal delay spreads are those of TS 38.101-4
    // Tables B.2.1.1-1 and B.2.1.2-1, TS 36.101 Table B.2.1-1 and TS 38.101-5 Table B.2.1-1.
    struct ref_profile
    {
        std::string name;
        bool los;
        double ds_ns; // Nominal RMS delay spread in [ns]
        std::vector<double> delay_ns, pdB;
    };

    const std::vector<ref_profile> ref_profiles = {
    {"TDLA30", false, 30, {0, 10, 15, 20, 25, 50, 65, 75, 105, 135, 150, 290},
     {-15.5, 0, -5.1, -5.1, -9.6, -8.2, -13.1, -11.5, -11, -16.2, -16.6, -26.2}},
    {"TDLB100", false, 100, {0, 10, 20, 30, 35, 45, 55, 120, 170, 245, 330, 480},
     {0, -2.2, -0.6, -0.6, -0.3, -1.2, -5.9, -2.2, -0.8, -6.3, -7.5, -7.1}},
    {"TDLC300", false, 300, {0, 65, 70, 190, 195, 200, 240, 325, 520, 1045, 1510, 2595},
     {-6.9, 0, -7.7, -2.5, -2.4, -9.9, -8, -6.6, -7.1, -13, -14.2, -16}},
    {"TDLC60", false, 60, {0, 15, 40, 50, 55, 75, 80, 130, 210, 300, 360, 520},
     {-7.8, -0.3, 0, -8.9, -14.5, -8.5, -10.2, -12.1, -13.9, -15.2, -16.9, -19.4}},
    {"TDLD30", true, 30, {0, 0, 20, 40, 55, 80, 120, 240, 285, 290, 375},
     {-0.2, -12.4, -21, -16.7, -18.3, -21.9, -27.8, -23.6, -24.8, -30, -27.6}},
    {"TDLA10", false, 10, {0, 4, 6, 8, 16, 18, 22, 24, 26, 30, 40, 44, 46, 48, 50, 96},
     {-16.1, 0, -4, -10.2, -18.6, -9.3, -13.7, -17.9, -13.5, -14, -15.4, -18.9, -21, -21.6, -19.3, -25.9}},
    {"TDLD10", true, 10, {0, 0, 6, 14, 18, 26, 40, 80, 94, 98, 126},
     {-0.2, -12.4, -21.1, -16.7, -18.3, -22, -27.9, -23.7, -24.9, -30, -27.7}},
    {"EPA", false, 43, {0, 30, 70, 90, 110, 190, 410},
     {0, -1, -2, -3, -8, -17.2, -20.8}},
    {"EVA", false, 357, {0, 30, 150, 310, 370, 710, 1090, 1730, 2510},
     {0, -1.5, -1.4, -3.6, -0.6, -9.1, -7, -12, -16.9}},
    {"ETU", false, 991, {0, 50, 120, 200, 230, 500, 1600, 2300, 5000},
     {-1, -1, -1, 0, 0, 0, -3, -5, -7}},
    {"NTN-TDLA100", false, 100, {0, 110, 285}, {0, -4.7, -6.5}},
    {"NTN-TDLC5", true, 5, {0, 0, 60}, {-0.6, -8.9, -21.5}},
    };
}

TEST_CASE("qd_link_level_get_table - Fixed profiles")
{
    // Number of paths, LOS rows included, in the order of ref_profiles
    const arma::uword n_path[12] = {12, 12, 12, 12, 11, 16, 11, 7, 9, 9, 3, 3};
    REQUIRE(ref_profiles.size() == 12);
    for (size_t k = 0; k < ref_profiles.size(); ++k)
    {
        const ref_profile &m = ref_profiles[k];
        CAPTURE(m.name);
        const arma::uword n = n_path[k];
        REQUIRE(m.delay_ns.size() == n);
        REQUIRE(m.pdB.size() == n);

        // Delays and powers as printed, not scaled
        const qd_link_level_table t = get(m.name, {}, false);
        REQUIRE(t.delay.n_elem == n);
        REQUIRE(t.power.n_elem == n);
        REQUIRE(t.type.n_elem == n);
        REQUIRE(t.row.n_elem == n);
        CHECK(t.los_model == m.los);
        for (arma::uword i = 0; i < n; ++i)
        {
            CHECK(t.type[i] == ((i == 0 && m.los) ? 0u : 2u));
            CHECK(std::abs(t.delay[i] - m.delay_ns[i] / 1e9) <= 1e-15 * t.delay[i]);
            CHECK(rel_eq(t.power[i], std::pow(10.0, 0.1 * m.pdB[i]), 1e-13));
            CHECK(t.row[i] == i);
        }

        // RMS delay spread of the printed table, LOS included: the nominal value within 1 %
        const double ds = rms_ds(t.delay, t.power);
        CAPTURE(ds);
        CHECK(std::abs(ds - m.ds_ns * 1e-9) <= 0.01 * m.ds_ns * 1e-9);

        // normalize: the powers sum to 1, the delays stay; ds_kf with NaN only is not given
        const qd_link_level_table tn = get(m.name, {NaN, NaN});
        CHECK(std::abs(arma::accu(tn.power) - 1.0) < 1e-14);
        CHECK(arma::approx_equal(tn.delay, t.delay, "absdiff", 0.0));
        CHECK(arma::approx_equal(tn.power, t.power / arma::accu(t.power), "reldiff", 1e-14));
    }

    // The window removes rows, the delays stay: TDLC300 from 60 to 210 ns keeps the rows at 65, 70, 190, 195 and 200 ns
    const qd_link_level_table w = get("TDLC300", {}, false, {}, {}, {}, {60e-9, 210e-9});
    CHECK(arma::all(w.row == arma::uvec{1, 2, 3, 4, 5}));
    CHECK(arma::approx_equal(w.delay, arma::vec{65e-9, 70e-9, 190e-9, 195e-9, 200e-9}, "reldiff", 1e-15));
    CHECK(rel_eq(w.power[0], 1.0, 1e-15));
    const qd_link_level_table we = get("EPA", {}, true, {}, {}, {}, {0.0, 30e-9}); // A limit on a printed delay is included
    CHECK(arma::all(we.row == arma::uvec{0, 1}));
    const qd_link_level_table wl = get("TDLD10", {}, true, {}, {}, {}, {1e-9, 1e-6}); // LOS removed, still a LOS model
    CHECK(wl.power.n_elem == 9);
    CHECK(arma::all(wl.type == 2u));
    CHECK(wl.los_model);
    CHECK(std::abs(arma::accu(wl.power) - 1.0) < 1e-14);
}

TEST_CASE("qd_link_level_get_table - Fixed profiles: names and errors")
{
    for (const auto &name : {"TDLA30", "EPA", "NTN-TDLA100"})
        REQUIRE_THROWS_WITH(qd_link_level_get_table(name, false, {}, {}, {}, {}, {}, {}, {}, true, false, false), msg_cdl);
    for (const auto &name : {"tdla30", "TDLA", "TDLA30 ", "EPA5", "TDLA30-10", "NTN-TDLA100-200", "NTN-TDLC300"})
        REQUIRE_THROWS_WITH(qd_link_level_get_table(name, true, {}, {}, {}, {}, {}, {}, {}, true, false, false), msg_tdl);

    for (const auto &m : ref_profiles)
    {
        CAPTURE(m.name);
        for (double ds : {30e-9, 0.0, -1.0, Inf})
            REQUIRE_THROWS_WITH(get(m.name, {ds}), "Input 'ds_kf' must not set 'ds' for '" + m.name + "', which keeps its printed delays.");
        for (double kf : {0.0, 10.0, Inf, -Inf})
            REQUIRE_THROWS_WITH(get(m.name, {NaN, kf}), "Input 'ds_kf' must not set 'kf_dB' for '" + m.name + "', which keeps its printed powers.");
        REQUIRE_THROWS_WITH(get(m.name, {NaN, NaN, NaN}), "Input 'ds_kf' must have at most 2 entries: {ds, kf_dB}.");
        REQUIRE_THROWS_WITH(get(m.name, {}, true, {60.0}), "Input 'tx_beam_deg' must be empty for '" + m.name + "', which has no angles.");
        REQUIRE_THROWS_WITH(get(m.name, {}, true, {}, {360.0, 180.0}), "Input 'rx_beam_deg' must be empty for '" + m.name + "', which has no angles.");
        REQUIRE_THROWS_WITH(get(m.name, {}, true, {}, {}, {NaN, 10.0, NaN, 0.0}),
                            "Input 'beam_dir_deg' must be empty for '" + m.name + "', which has no angles.");
    }
    CHECK_NOTHROW(get("EPA", {}, true, {}, {}, {NaN, NaN, NaN, NaN})); // Not given
    REQUIRE_THROWS_WITH(get("EPA", {}, true, {NaN}), "Input 'tx_beam_deg' must be empty or hold 1 or 2 finite widths > 0 in [deg].");
    REQUIRE_THROWS_WITH(get("EVA", {}, true, {}, {}, {}, {1e-6}),
                        "Input 'window' must be empty or hold 2 finite values {start, end} in [s] with 0 <= start <= end.");
    REQUIRE_THROWS_WITH(get("ETU", {}, true, {}, {}, {}, {1e-9, 2e-9}), "Input 'window' leaves no path with power > 0.");
}
