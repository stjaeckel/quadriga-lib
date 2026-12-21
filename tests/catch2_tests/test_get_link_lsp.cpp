// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of get_link_lsp, the large-scale parameters of the propagation links of a layout as drawn for their rays.
// Oracles: the rays of generate_rays (method "quadriga": the LOS / NLOS power ratio is the K-factor and the power-weighted
// rms delay of the clusters in NLOS the delay spread, both by construction; the rays add their offsets within the
// clusters, at most the cluster delay spread c_DS); the medians of the shipped UMa NLOS conf file
// with the standard deviations set to 0 (DS_mu, DS_gamma, AS_A_mu, AS_A_gamma, LSP_fc_min written below); the rows of the
// call for all links; the serial run. Fixtures: qd_test_layout.hpp.

#include <catch2/catch_test_macros.hpp>

#include "quadriga_layout.hpp"
#include "qd_test_layout.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cmath>
#include <string>
#include <vector>

namespace
{
// Site BS1 at (0, 0, 25 m) with scenario UMa and five outdoor UTs at 1.5 m, 'freq' in Hz
quadriga_lib::layout one_site(const arma::vec &freq)
{
    quadriga_lib::layout L;
    L.tx = qd_layout_points({"BS1"}, {0}, arma::mat(arma::vec{0.0, 0.0, 25.0}));
    L.tx.scenario = {"UMa"};
    L.rx = qd_layout_points({"UT1", "UT2", "UT3", "UT4", "UT5"}, {0, 0, 0, 0, 0},
                            arma::mat{{60.0, 150.0, -90.0, 230.0, 40.0}, {20.0, -40.0, 110.0, 180.0, -300.0}, {1.5, 1.5, 1.5, 1.5, 1.5}});
    L.rx.indoor = {0, 0, 0, 0, 0};
    L.center_freq = freq;
    L.seed = 21;
    return L;
}

// Four UMa sites with two outdoor UTs, two frequencies, link states drawn for 'method'
quadriga_lib::layout four_sites(const std::string &method = "38.901")
{
    quadriga_lib::layout L;
    L.tx = qd_layout_points({"BS1", "BS2", "BS3", "BS4"}, {0, 0, 0, 0},
                            arma::mat{{0.0, 400.0, -300.0, 100.0}, {0.0, 30.0, 250.0, -420.0}, {25.0, 20.0, 25.0, 30.0}});
    L.tx.scenario = {"UMa", "UMa", "UMa", "UMa"};
    L.rx = qd_layout_points({"UT1", "UT2"}, {0, 0}, arma::mat{{120.0, -60.0}, {40.0, -150.0}, {1.5, 1.5}});
    L.rx.indoor = {0, 0};
    L.center_freq = {3.5e9, 28.0e9};
    L.seed = 4711;
    quadriga_lib::init_link_states(L, method);
    return L;
}
} // namespace

TEST_CASE("get_link_lsp - the K-factor and the delay spread are those of the rays")
{
    // Method "quadriga" scales the clusters to the drawn values: LOS forced, the power of the LOS ray over that of the
    // others is KF; NLOS forced, KF is 1e-10 (KF_mu = -100 dB) and the power-weighted rms delay of the clusters is DS.
    // The rays of a cluster have equal powers and delay offsets of zero mean within +-c_DS (ssf_rays), which adds their
    // spread to the square of DS: DS^2 <= rms^2 <= DS^2 + c_DS^2, with c_DS = 6.5622 - 3.4084 lg 6 ns of UMa NLOS
    // (PerClusterDS, PerClusterDS_gamma at PerClusterDS_fc_min = 6 GHz); about 1e-4 of DS
    const double c_ds = (6.5622 - 3.4084 * std::log10(6.0)) * 1e-9;
    quadriga_lib::layout L = one_site(arma::vec{3.5e9});
    quadriga_lib::init_link_states(L, "quadriga");
    for (const unsigned los : {1u, 0u})
    {
        L.links.los.fill(los);
        const arma::cube lsp = quadriga_lib::get_link_lsp(L);
        const auto rays = quadriga_lib::generate_rays(L);
        REQUIRE(lsp.n_rows == 5);
        REQUIRE(lsp.n_cols == 1);
        REQUIRE(lsp.n_slices == 8);
        for (arma::uword l = 0; l < 5; ++l)
        {
            const quadriga_lib::gbsm_rays &r = rays[l][0];
            const arma::vec p = r.power.col(0);
            if (los == 1)
            {
                double p_los = 0.0, p_nlos = 0.0;
                for (arma::uword i = 0; i < r.n_ray(); ++i)
                    (r.path_type[i] == 0 ? p_los : p_nlos) += p[i];
                CHECK(std::abs(p_los / p_nlos / lsp(l, 0, 1) - 1.0) < 1e-9);
            }
            else
            {
                const double P = arma::accu(p), m = arma::dot(p, r.delay) / P;
                const double ds = std::sqrt(arma::dot(p, arma::square(r.delay - m)) / P);
                const double DS = lsp(l, 0, 0);
                CHECK(ds > DS * (1.0 - 1e-9));
                CHECK(ds * ds < DS * DS + c_ds * c_ds);
                CHECK(std::abs(lsp(l, 0, 1) / 1e-10 - 1.0) < 1e-12);
            }
        }
    }
}

TEST_CASE("get_link_lsp - the medians of the conf file without spread")
{
    // UMa NLOS: lg DS = -6.47 - 0.134 lg f, lg ASA = 2.04 - 0.25 lg f, lg ESA = 1.445 - 0.2856 lg f (f in GHz, at least
    // LSP_fc_min = 6 GHz); lg ASD = 1.09; lg ESD = max(-0.5, 0.915 - 2.1 d / 1000 - 0.01 h_UT) (d: 2D distance in m);
    // SF 0 dB, XPR 7 dB
    quadriga_lib::layout L = one_site(arma::vec{3.5e9, 28.0e9});
    for (const char *key : {"DS_sigma", "AS_A_sigma", "AS_A_delta", "SF_sigma", "AS_D_sigma", "ES_D_sigma", "ES_A_sigma", "XPR_sigma"})
        L.tx.scenpar_override[key] = arma::vec{0.0};
    quadriga_lib::init_link_states(L, "38.901");
    L.links.los.fill(0);
    const arma::cube lsp = quadriga_lib::get_link_lsp(L);
    REQUIRE(lsp.n_rows == 5);
    REQUIRE(lsp.n_cols == 2);
    for (arma::uword k = 0; k < 2; ++k)
    {
        const double lgf = std::log10(k == 0 ? 6.0 : 28.0);
        const double ds = std::pow(10.0, -6.47 - 0.134 * lgf), asa = std::pow(10.0, 2.04 - 0.25 * lgf);
        const double esa = std::pow(10.0, 1.445 - 0.2856 * lgf), asd = std::pow(10.0, 1.09), xpr = std::pow(10.0, 0.7);
        for (arma::uword l = 0; l < 5; ++l)
        {
            const double d = std::hypot(L.rx.pos(0, l), L.rx.pos(1, l));
            const double esd = std::pow(10.0, std::max(-0.5, 0.915 - 2.1 * d / 1000.0 - 0.01 * 1.5));
            const arma::vec ref = {ds, 1e-10, 1.0, asd, asa, esd, esa, xpr};
            for (arma::uword m = 0; m < 8; ++m)
                CHECK(std::abs(lsp(l, k, m) / ref[m] - 1.0) < 1e-12);
        }
    }
}

TEST_CASE("get_link_lsp - selected links are rows of the call for all links; parallel and serial runs agree")
{
    // "quadriga" removes the bias over the positions of all links of a group, also when only some are requested
    for (const std::string method : {"38.901", "quadriga"})
    {
        const quadriga_lib::layout L = four_sites(method);
        REQUIRE(L.links.n_link() == 8);
        const arma::cube all = quadriga_lib::get_link_lsp(L);
        REQUIRE(all.n_rows == 8);
        REQUIRE(all.n_cols == 2);
        REQUIRE(all.n_slices == 8);
        CHECK(all.is_finite());
        CHECK(all.min() > 0.0);
        const arma::cube sel = quadriga_lib::get_link_lsp(L, {3, 1});
        REQUIRE(sel.n_rows == 2);
        REQUIRE(sel.n_cols == 2);
        REQUIRE(sel.n_slices == 8);
        for (arma::uword m = 0; m < 8; ++m)
            CHECK(arma::approx_equal(sel.slice(m), all.slice(m).rows(arma::uvec{3, 1}), "reldiff", 1e-13));
#ifdef _OPENMP
        const int n_thr = omp_get_max_threads();
        omp_set_num_threads(1);
        const arma::cube ser = quadriga_lib::get_link_lsp(L);
        omp_set_num_threads(n_thr);
        CHECK(arma::approx_equal(ser, all, "reldiff", 1e-13));
#endif
    }
}

TEST_CASE("get_link_lsp - input validation")
{
    const quadriga_lib::layout L = four_sites();
    REQUIRE_NOTHROW(quadriga_lib::get_link_lsp(L, {7, 0}));
    SECTION("no link states")
    {
        quadriga_lib::layout L2 = L;
        L2.links.reset();
        CHECK(qd_layout_throws([&] { quadriga_lib::get_link_lsp(L2); }) == "Call 'init_link_states' first.");
    }
    SECTION("changed layout")
    {
        quadriga_lib::layout L2 = L;
        L2.rx.pos(0, 0) += 1.0;
        CHECK(qd_layout_throws([&] { quadriga_lib::get_link_lsp(L2); }) ==
              "The layout has changed since 'init_link_states': call 'init_link_states' again.");
    }
    SECTION("index out of range")
    {
        CHECK(qd_layout_throws([&] { quadriga_lib::get_link_lsp(L, {8}); }) == "Input 'i_link' has an index outside the links.");
    }
    SECTION("repeated index")
    {
        CHECK(qd_layout_throws([&] { quadriga_lib::get_link_lsp(L, {1, 3, 1}); }) == "Input 'i_link' must not repeat a link.");
    }
}
