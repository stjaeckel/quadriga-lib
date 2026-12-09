// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Diagnostic output: off by default. QD_DIAG_GBSM=1 prints the tables of this file, QD_DIAG=1 those of all areas
// (see qd_test_diag.hpp); the assertions run either way. Example:
//   QD_DIAG_GBSM=1 ./build_linux/test_bin "gbsm_*"

// Verification suite for the "cluster" sets of quadriga_lib::gbsm_init and quadriga_lib::gbsm_draw (test
// cases "gbsm_init - cluster: ..." and "gbsm_draw - cluster: ...") and for the input validation of gbsm_draw
// ("gbsm_draw - input validation", all set types).
//
// gbsm_init ("cluster") pins down: the size of the shared cluster set (9·N generators) and of a per-frequency
// set (N generators) with N = NumClusters - 1, including the empty sets of NumClusters = 1; the seed rule (slice 0
// equals sos_init with the seed derived by SplitMix64 from the large-scale seed and the set); the mirror
// relation of slice 1 (blocks AOD <-> AOA and ZOD <-> ZOA of the signs and the offsets, delay and shadowing
// themselves); a column independent of the number of generators; the independence of the sets from each other and from
// the large-scale set; determinism and seed -1; the input validation.
// gbsm_draw ("cluster") pins down: the values of both set types in single mobility, the Uniform map of the delay block,
// the use of SC_lambda for every generator (0 used as 0.1 m), the two-device formulas of dual mobility, the swap
// reciprocity (departure and arrival blocks exchanged), the independence of a column from the phases of the other
// columns, floors as gbsm_draw ("lsf"), 2D and 3D mode, the statistics (marginals, signs, ACF at the decorrelation
// distance, zero correlation of two floors at equal positions), sizes, empty input, pre-sized outputs and the input
// validation.
// Oracles, independent of the functions:
//  - the seed rule, typed here: splitmix64(x) with the constants 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9,
//    0x94D049BB133111EB; seed_set = splitmix64(splitmix64(seed) ^ tag) >> 1 with tag 1 for the shared set and 2 + k
//    for the set of frequency k; checked first against fixed values
//  - the column layout c = b·N + n and the mirror table of the blocks: 0 -> 0, 1 <-> 2, 3 <-> 4, 5 <-> 6, 7 <-> 8
//  - the sum of sinusoids qd_ref_sos, the Uniform map and the floor offsets of qd_test_sos_oracle.hpp, with the
//    frequencies of sos_preset at the decorrelation distance SC_lambda
//  - dual mobility: qd_ref_dual, the two-device value of sos_val: self-mirrored columns reciprocal at (R, T); a pair
//    (c, m), owner o = min(c, m), the plain two-device sum of the owner at (R, T) for c = o and at (T, R) for the
//    partner, phases of the owner (all columns share SC_lambda, so the scale is 1)
//    interpolated linearly by sos_acfi, D the horizontal Tx-Rx distance
//  - statistics: Normal(0,1), Uniform(0,1), the ACF table of sos_preset; for Uniform columns the Pearson
//    correlation (6/pi)·asin(rho/2) of two Uniform values whose Normal values have the correlation rho
// Tolerances of gbsm_draw ("cluster") values: the sinusoids are evaluated with the AVX2 kernel where available
// (deviation below 4e-7·sqrt(2·n_coeff) = 9e-6 for 256 sinusoids): Normal columns 2e-5, Uniform columns 1e-5.
// Conventions: positions are columns {x, y, z} in meters; the scenarios set the decorrelation distances of the
// large-scale set to values different from SC_lambda, so that a use of the wrong distance changes the result; the
// phase cubes of the gbsm_draw ("cluster") cases are raw phases of sos_init with the typed mirror in slice 1.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include "quadriga_gbsm.hpp"
#include "quadriga_sos.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "qd_test_diag.hpp"
#include "qd_test_sos_oracle.hpp"
#include "qd_test_flags.hpp"
QD_TEST_DIAG_SWITCH("QD_DIAG_GBSM")

using Catch::Matchers::Message;

namespace
{
    const double pi = 3.141592653589793;

    // Mirror block of each block of the shared set
    const arma::uword mirror_b[9] = {0, 2, 1, 4, 3, 6, 5, 8, 7};

    // Scenario with NumClusters and SC_lambda; the large-scale distances differ from SC_lambda
    std::unordered_map<std::string, double> scen(double num_clusters, double sc_lambda)
    {
        return {{"NumClusters", num_clusters}, {"SC_lambda", sc_lambda}, {"DS_lambda", 11.0}, {"KF_lambda", 12.0},
                {"SF_lambda", 13.0}, {"AS_D_lambda", 14.0}, {"AS_A_lambda", 16.0}, {"ES_D_lambda", 17.0},
                {"ES_A_lambda", 18.0}, {"XPR_lambda", 19.0}, {"absTOA_lambda", 21.0}};
    }

    std::uint64_t splitmix64(std::uint64_t x)
    {
        std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Seed of a set: tag 1 for the shared set (set_id = -1), 2 + k for frequency k
    arma::sword seed_set(arma::sword seed, arma::sword set_id)
    {
        const std::uint64_t tag = (set_id < 0) ? 1ULL : 2ULL + (std::uint64_t)set_id;
        return (arma::sword)(splitmix64(splitmix64((std::uint64_t)seed) ^ tag) >> 1);
    }

    arma::uword n_gen_of(arma::uword N, bool shared) { return shared ? 9 * N : N; }

    // Mirror column of column c (layout c = b·N + n)
    arma::uword mirror_col(arma::uword c, arma::uword N, bool shared)
    {
        return shared ? mirror_b[c / N] * N + c % N : c;
    }

    // True if column c is in the Uniform block (block 0 of the shared set)
    bool is_uniform(arma::uword c, arma::uword N, bool shared) { return shared && c < N; }

    // Phase cube: raw phases in slice 0, typed mirror in slice 1
    arma::cube make_phase(arma::uword n_coeff, arma::uword N, bool shared, arma::sword seed)
    {
        const arma::uword n_gen = n_gen_of(N, shared);
        arma::mat P0;
        P0 = quadriga_lib::sos_init<double>(n_coeff, n_gen, seed);
        arma::cube phase(n_coeff, n_gen, 2);
        phase.slice(0) = P0;
        for (arma::uword c = 0; c < n_gen; ++c)
            phase.slice(1).col(c) = P0.col(mirror_col(c, N, shared));
        return phase;
    }

    // 5 links with distinct coordinates, off the axes, z != 0
    arma::mat rx5()
    {
        return arma::mat({{12.5, -40.0, 1.5}, {-120.0, 33.0, 4.5}, {250.0, 300.0, 22.0}, {-7.25, -299.0, 1.8}, {88.0, 0.5, 10.0}}).t();
    }
}

// ---- gbsm_init ("cluster") ----

TEST_CASE("gbsm_init - cluster: output size follows the set and the scenario")
{
    const double num_clusters[4] = {1.0, 2.0, 13.0, 26.0};
    const char *presets[2] = {"Comb256", "Exp512"};
    const arma::uword n_coeff[2] = {256, 512};
    for (int p = 0; p < 2; ++p)
        for (double nc : num_clusters)
        {
            const arma::uword N = (arma::uword)nc - 1;
            const auto sp = scen(nc, 10.0);
            arma::cube shared, perf;
            shared = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 5, presets[p]);
            perf = quadriga_lib::gbsm_init(sp, "clsf", {}, 3, 5, presets[p]);
            INFO("preset " << presets[p] << ", NumClusters " << nc);
            CHECK(shared.n_rows == n_coeff[p]);
            CHECK(shared.n_cols == 9 * N);
            CHECK(shared.n_slices == 2);
            CHECK(perf.n_rows == n_coeff[p]);
            CHECK(perf.n_cols == N);
            CHECK(perf.n_slices == 2);
        }

}

TEST_CASE("gbsm_init - cluster: slice 0 equals sos_init with the derived seed")
{
    // The typed seed rule against fixed values
    CHECK(seed_set(42, -1) == (arma::sword)8766244108781592946LL);
    CHECK(seed_set(42, 0) == (arma::sword)4119046106699552547LL);
    CHECK(seed_set(42, 1) == (arma::sword)9018399064009245349LL);
    CHECK(seed_set(0, -1) == (arma::sword)313702574736366215LL);
    CHECK(seed_set(0, 0) == (arma::sword)7774984521324166428LL);

    const auto sp = scen(13.0, 10.0);
    const arma::sword seeds[2] = {42, 0};
    const arma::sword sets[3] = {-1, 0, 1};
    for (arma::sword seed : seeds)
        for (arma::sword set : sets)
        {
            const arma::uword n_gen = n_gen_of(12, set < 0);
            arma::cube phase;
            phase = quadriga_lib::gbsm_init(sp, (set < 0 ? "cluster" : "clsf"), {}, set, seed);
            arma::mat P0;
            P0 = quadriga_lib::sos_init<double>(256, n_gen, seed_set(seed, set));
            INFO("seed " << seed << ", set " << set);
            REQUIRE(phase.n_cols == n_gen);
            CHECK(qd_equal(arma::mat(phase.slice(0)), P0));
        }
}

TEST_CASE("gbsm_init - cluster: slice 1 is the mirror of slice 0")
{
    const auto sp = scen(13.0, 10.0);
    const arma::uword N = 12;
    for (int s = 0; s < 2; ++s)
    {
        const bool shared = s == 0;
        arma::cube phase;
        phase = quadriga_lib::gbsm_init(sp, (shared ? "cluster" : "clsf"), {}, shared ? -1 : 2, 17);
        REQUIRE(phase.n_cols == n_gen_of(N, shared));
        INFO("shared " << shared);
        for (arma::uword c = 0; c < phase.n_cols; ++c)
        {
            INFO("column " << c);
            CHECK(arma::all(phase.slice(1).col(c) == phase.slice(0).col(mirror_col(c, N, shared))));
        }
        if (shared) // the pairs are not self-mirrored: slice 1 differs from slice 0 there
            CHECK(arma::any(phase.slice(1).col(N) != phase.slice(0).col(N)));
    }
}

TEST_CASE("gbsm_init - cluster: a column does not depend on the number of generators")
{
    const auto sp = scen(13.0, 10.0);
    const arma::sword sets[2] = {-1, 0};
    for (arma::sword set : sets)
    {
        arma::cube phase;
        phase = quadriga_lib::gbsm_init(sp, (set < 0 ? "cluster" : "clsf"), {}, set, 42);
        const arma::uword n_gen = phase.n_cols;
        arma::mat P;
        P = quadriga_lib::sos_init<double>(256, n_gen + 9, seed_set(42, set));
        INFO("set " << set);
        CHECK(qd_equal(arma::mat(phase.slice(0)), arma::mat(P.cols(0, n_gen - 1))));
    }
}

TEST_CASE("gbsm_init - cluster: the sets are distinct from each other and from the large-scale set")
{
    const auto sp = scen(13.0, 10.0);
    arma::cube lsf, shared, f0, f1;
    lsf = quadriga_lib::gbsm_init(sp, "lsf", {}, -1, 42);
    shared = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 42);
    f0 = quadriga_lib::gbsm_init(sp, "clsf", {}, 0, 42);
    f1 = quadriga_lib::gbsm_init(sp, "clsf", {}, 1, 42);

    auto any_equal_col = [](const arma::cube &a, const arma::cube &b)
    {
        for (arma::uword i = 0; i < a.n_cols; ++i)
            for (arma::uword j = 0; j < b.n_cols; ++j)
                if (arma::all(a.slice(0).col(i) == b.slice(0).col(j)))
                    return true;
        return false;
    };
    CHECK_FALSE(any_equal_col(shared, lsf));
    CHECK_FALSE(any_equal_col(shared, f0));
    CHECK_FALSE(any_equal_col(shared, f1));
    CHECK_FALSE(any_equal_col(f0, f1));
    CHECK_FALSE(any_equal_col(f0, lsf));

    // Sample correlation of the phase values of the two per-frequency sets: n = 256·12, bound 5/sqrt(n) = 0.090
    const arma::vec a = arma::vectorise(f0.slice(0)), b = arma::vectorise(f1.slice(0));
    const double c = qd_corr(a, b), bound = 5.0 / std::sqrt((double)a.n_elem);
    QD_DIAG("\n# diag: gbsm_init cluster correlation of the phases of frequency sets 0 and 1\nn,corr,bound\n%llu,%.4f,%.4f\n",
            (unsigned long long)a.n_elem, c, bound);
    CHECK(std::abs(c) < bound);
}

TEST_CASE("gbsm_init - cluster: the same seed gives the same phases, seed -1 new ones")
{
    const auto sp = scen(13.0, 10.0);
    arma::cube a, b, c, d;
    a = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 7);
    b = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 7);
    CHECK(qd_equal(a, b));
    c = quadriga_lib::gbsm_init(sp, "cluster");
    d = quadriga_lib::gbsm_init(sp, "cluster");
    REQUIRE(c.n_cols == 108);
    CHECK(arma::any(arma::vectorise(c != d)));
    CHECK(arma::any(arma::vectorise(c != a)));
}

TEST_CASE("gbsm_init - cluster: input validation")
{
    const auto sp = scen(13.0, 10.0);
    arma::cube phase;

    SECTION("valid baseline")
    {
        CHECK_NOTHROW(phase = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 1));
        CHECK_NOTHROW(phase = quadriga_lib::gbsm_init(sp, "clsf", {}, 4, -1, "Exp512"));
        CHECK_NOTHROW(phase = quadriga_lib::gbsm_init({}, "cluster", {}, -1, 1)); // empty scenpar: all defaults
    }
    SECTION("seed")
    {
        CHECK_THROWS_MATCHES(phase = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, -2), std::invalid_argument,
                             Message("Input 'seed' must be >= -1."));
    }
    SECTION("set_id")
    {
        CHECK_THROWS_MATCHES(phase = quadriga_lib::gbsm_init(sp, "clsf", {}, -2, 1), std::invalid_argument,
                             Message("Input 'i_freq' must be >= 0 for the set type 'clsf'."));
    }
    SECTION("preset")
    {
        CHECK_THROWS_MATCHES(phase = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 1, "Comb999"), std::invalid_argument,
                             Message("Input 'preset' is not a known preset."));
    }
    SECTION("NumClusters 0")
    {
        auto bad = sp;
        bad["NumClusters"] = 0.0;
        CHECK_THROWS_MATCHES(phase = quadriga_lib::gbsm_init(bad, "cluster", {}, -1, 1), std::invalid_argument,
                             Message("Value of 'NumClusters' must be an integer from 1 to 1000."));
    }
    SECTION("scenpar value")
    {
        auto bad = sp;
        bad["DS_lambda"] = -1.0; // a key not used here throws as well
        CHECK_THROWS_MATCHES(phase = quadriga_lib::gbsm_init(bad, "cluster", {}, -1, 1), std::invalid_argument,
                             Message("Value of 'DS_lambda' must be finite and >= 0."));
    }
    SECTION("the output is untouched on error")
    {
        arma::cube keep(2, 2, 2, arma::fill::ones);
        CHECK_THROWS_AS(keep = quadriga_lib::gbsm_init(sp, "clsf", {}, -2, 1), std::invalid_argument);
        CHECK(keep.n_rows == 2);
        CHECK(arma::all(arma::vectorise(keep) == 1.0));
    }
}

// ---- gbsm_draw ("cluster") ----

TEST_CASE("gbsm_draw - cluster: single mobility values equal the sum of sinusoids")
{
    const auto sp = scen(4.0, 15.0); // N = 3
    const arma::uword N = 3;
    const arma::mat rx = rx5(), tx = arma::vec{10.0, 20.0, 25.0};
    const arma::mat F = qd_preset("Comb256", 15.0).F;

    QD_DIAG("\n# diag: gbsm_draw cluster single mobility (2D) against ref_sos, max abs difference per column\n");
    QD_DIAG("set,column,max_diff\n");
    for (int s = 0; s < 2; ++s)
    {
        const bool shared = s == 0;
        const arma::sword set = shared ? -1 : 1;
        const arma::cube phase = make_phase(256, N, shared, 51 + s);
        arma::mat rnd, rnd2;
        rnd = quadriga_lib::gbsm_draw(sp, (set < 0 ? "cluster" : "clsf"), phase, tx, rx, {}, set, {}, "Comb256");
        REQUIRE(rnd.n_rows == 5);
        REQUIRE(rnd.n_cols == n_gen_of(N, shared));
        for (arma::uword c = 0; c < rnd.n_cols; ++c)
        {
            const bool u = is_uniform(c, N, shared);
            double max_d = 0.0;
            for (arma::uword l = 0; l < 5; ++l)
            {
                double v = qd_ref_sos(F, phase.slice(0).colptr(c), rx(0, l), rx(1, l), 0.0);
                if (u)
                    v = qd_unif(v);
                max_d = std::max(max_d, std::abs(rnd(l, c) - v));
            }
            QD_DIAG("%lld,%llu,%.3e\n", (long long)set, (unsigned long long)c, max_d);
            INFO("set " << set << ", column " << c);
            CHECK(max_d < (u ? 1e-5 : 2e-5)); // AVX2 kernel tolerance, see header
        }
        rnd2 = quadriga_lib::gbsm_draw(sp, (set < 0 ? "cluster" : "clsf"), phase, tx, rx, {}, set, {}, "Comb256");
        CHECK(qd_equal(rnd, rnd2)); // determinism
    }
}

TEST_CASE("gbsm_draw - cluster: all generators use SC_lambda, 0 is used as 0.1 m")
{
    const arma::mat rx = rx5(), tx = arma::vec{10.0, 20.0, 25.0};
    const arma::cube phase = make_phase(256, 3, true, 53);
    arma::mat a, b;
    a = quadriga_lib::gbsm_draw(scen(4.0, 0.0), "cluster", phase, tx, rx, {}, -1, {}, "Comb256");
    b = quadriga_lib::gbsm_draw(scen(4.0, 0.1), "cluster", phase, tx, rx, {}, -1, {}, "Comb256");
    CHECK(qd_equal(a, b));

    // The large-scale distances do not enter: changing them leaves the values unchanged
    auto sp = scen(4.0, 15.0);
    a = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, {}, -1, {}, "Comb256");
    sp["DS_lambda"] = 40.0, sp["AS_A_lambda"] = 3.0, sp["SF_lambda"] = 7.0;
    b = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, {}, -1, {}, "Comb256");
    CHECK(qd_equal(a, b));
}

TEST_CASE("gbsm_draw - cluster: dual mobility values follow the two-device formulas")
{
    const auto sp = scen(3.0, 15.0); // N = 2
    const arma::uword N = 2;
    const qd_preset_tab t = qd_preset("Comb256", 15.0);
    const std::vector<arma::uword> p = qd_perm(256);
    // 5 links, Tx per link; link 2 has Tx = Rx, link 4 a distance of more than 5 decorrelation distances
    const arma::mat rx = arma::mat({{10.0, -20.0, 1.5}, {-55.0, 30.0, 3.0}, {100.0, 100.0, 1.5}, {-5.0, -5.0, 12.0}, {0.3, 0.7, 1.5}}).t();
    const arma::mat tx = arma::mat({{12.0, -15.0, 25.0}, {-40.0, 10.0, 30.0}, {100.0, 100.0, 1.5}, {-25.0, 3.0, 12.0}, {150.0, -80.0, 10.0}}).t();
    const arma::u32_vec fl = {3, 0, 259, 3, 0};
    const arma::vec off3 = qd_floor_offset(256, 3), off259 = qd_floor_offset(256, 259);

    QD_DIAG("\n# diag: gbsm_draw cluster dual mobility against the two-device formulas, max abs difference\n");
    QD_DIAG("set,floors,max_diff\n");
    for (int s = 0; s < 2; ++s)
        for (int f = 0; f < 2; ++f)
        {
            const bool shared = s == 0;
            const arma::cube phase = make_phase(256, N, shared, 55 + s);
            arma::mat rnd;
            rnd = quadriga_lib::gbsm_draw(sp, (shared ? "cluster" : "clsf"), phase, tx, rx, "dual", shared ? -1 : 0, {}, "Comb256", f ? fl : arma::u32_vec());
            REQUIRE(rnd.n_rows == 5);
            REQUIRE(rnd.n_cols == n_gen_of(N, shared));
            double max_d = 0.0;
            for (arma::uword l = 0; l < 5; ++l)
                for (arma::uword c = 0; c < rnd.n_cols; ++c)
                {
                    const arma::vec *off = nullptr;
                    if (f && fl(l) == 3)
                        off = &off3;
                    if (f && fl(l) == 259)
                        off = &off259;
                    const arma::uword m = mirror_col(c, N, shared), o = std::min(c, m);
                    const double r[3] = {rx(0, l), rx(1, l), 0.0}, x[3] = {tx(0, l), tx(1, l), 0.0};
                    double v = (o == c) ? qd_ref_dual(t.F, phase.slice(0).colptr(o), r, x, p, 1.0, m == c, off)
                                        : qd_ref_dual(t.F, phase.slice(0).colptr(o), x, r, p, 1.0, false, off);
                    const bool u = is_uniform(c, N, shared);
                    if (u)
                        v = qd_unif(v);
                    max_d = std::max(max_d, std::abs(rnd(l, c) - v));
                    INFO("shared " << shared << ", floors " << f << ", link " << l << ", column " << c);
                    CHECK(std::abs(rnd(l, c) - v) < (u ? 1e-5 : 2e-5));
                }
            QD_DIAG("%d,%d,%.3e\n", shared ? -1 : 0, f, max_d);
        }
}

TEST_CASE("gbsm_draw - cluster: swapping Tx and Rx exchanges the departure and arrival blocks")
{
    const auto sp = scen(4.0, 12.0); // N = 3
    const arma::uword N = 3;
    const arma::mat A = rx5();
    arma::mat B = rx5() * 0.7 + 20.0;
    B.row(2).fill(25.0);
    const arma::u32_vec fl = {0, 2, 2, 300, 0};

    for (int s = 0; s < 2; ++s)
        for (int f = 0; f < 2; ++f)
        {
            const bool shared = s == 0;
            const arma::sword set = shared ? -1 : 2;
            arma::cube phase;
            phase = quadriga_lib::gbsm_init(sp, (set < 0 ? "cluster" : "clsf"), {}, set, 61);
            arma::mat ab, ba;
            ab = quadriga_lib::gbsm_draw(sp, (set < 0 ? "cluster" : "clsf"), phase, B, A, "dual", set, {}, "Comb256", f ? fl : arma::u32_vec()); // tx = B, rx = A
            ba = quadriga_lib::gbsm_draw(sp, (set < 0 ? "cluster" : "clsf"), phase, A, B, "dual", set, {}, "Comb256", f ? fl : arma::u32_vec()); // tx = A, rx = B
            REQUIRE(ab.n_cols == n_gen_of(N, shared));
            REQUIRE(ba.n_cols == n_gen_of(N, shared));
            for (arma::uword c = 0; c < ab.n_cols; ++c)
            {
                INFO("shared " << shared << ", floors " << f << ", column " << c);
                CHECK(arma::all(ab.col(c) == ba.col(mirror_col(c, N, shared))));
            }
        }
}

TEST_CASE("gbsm_draw - cluster: a column does not depend on the phases of the other columns")
{
    const auto sp = scen(4.0, 12.0); // N = 3, 27 columns
    const arma::uword N = 3, n_gen = 27;
    const arma::mat rx = rx5();
    arma::mat tx = rx5() + 7.0;
    tx.row(2).fill(25.0);
    const arma::cube phase = make_phase(256, N, true, 63);
    const arma::uword cols[3] = {1, 4, 20}; // delay block, sign AOA, offset ZOD

    arma::mat ref1, ref2;
    ref1 = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, {}, -1, {}, "Comb256");
    ref2 = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, "dual", -1, {}, "Comb256");
    for (arma::uword c : cols)
    {
        // New raw phases for all columns except c and its mirror (the owner of a pair enters the dual-mobility value of
        // both), slice 1 mirrored again
        const arma::uword m = mirror_col(c, N, true);
        arma::mat P0;
        P0 = quadriga_lib::sos_init<double>(256, n_gen, 1000 + (arma::sword)c);
        P0.col(c) = phase.slice(0).col(c), P0.col(m) = phase.slice(0).col(m);
        arma::cube other(256, n_gen, 2);
        other.slice(0) = P0;
        for (arma::uword g = 0; g < n_gen; ++g)
            other.slice(1).col(g) = P0.col(mirror_col(g, N, true));

        arma::mat v1, v2;
        v1 = quadriga_lib::gbsm_draw(sp, "cluster", other, tx, rx, {}, -1, {}, "Comb256");
        v2 = quadriga_lib::gbsm_draw(sp, "cluster", other, tx, rx, "dual", -1, {}, "Comb256");
        INFO("column " << c);
        CHECK(arma::all(v1.col(c) == ref1.col(c)));
        CHECK(arma::all(v2.col(c) == ref2.col(c)));
        CHECK(arma::all(v2.col(m) == ref2.col(m)));
        CHECK(arma::any(arma::vectorise(v1 != ref1))); // the other columns did change
    }
}

TEST_CASE("gbsm_draw - cluster: floors as in the lsf set")
{
    const arma::mat tx = arma::vec{0.0, 0.0, 25.0};
    {
        const auto sp = scen(4.0, 12.0);
        const arma::cube phase = make_phase(256, 3, true, 65);
        const arma::mat rx = rx5();
        const arma::u32_vec fl0(5, arma::fill::zeros);
        arma::mat a, b;
        a = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, {}, -1, {}, "Comb256");
        b = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, {}, -1, {}, "Comb256", fl0);
        CHECK(qd_equal(a, b));
    }

    // Floors 0 and 1 at equal positions: n = 10^4 links spaced 5 decorrelation distances, bound 5/sqrt(n) = 0.05
    const auto sp = scen(3.0, 10.0); // N = 2, 18 columns
    const arma::cube phase = make_phase(256, 2, true, 66);
    const arma::mat g0 = qd_grid(100, 100, 50.0, 1.5, 3.7, -2.1);
    const arma::uword n = g0.n_cols;
    const arma::mat rx = arma::join_rows(g0, g0);
    arma::u32_vec fl(2 * n, arma::fill::zeros);
    fl.subvec(n, 2 * n - 1).fill(1);
    arma::mat rnd;
    rnd = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, {}, -1, {}, "Comb256", fl);
    REQUIRE(rnd.n_rows == 2 * n);
    QD_DIAG("\n# diag: gbsm_draw cluster correlation between floors 0 and 1 at equal positions\ncolumn,corr\n");
    for (arma::uword c = 0; c < rnd.n_cols; ++c)
    {
        const double r = qd_corr(rnd.col(c).rows(0, n - 1), rnd.col(c).rows(n, 2 * n - 1));
        QD_DIAG("%llu,%.4f\n", (unsigned long long)c, r);
        INFO("column " << c);
        CHECK(std::abs(r) < 0.05);
    }
}

TEST_CASE("gbsm_draw - cluster: 2D mode does not depend on z, 3D mode does")
{
    const auto sp = scen(4.0, 12.0);
    const arma::cube phase = make_phase(256, 3, true, 67);
    const arma::mat rx = rx5();
    arma::mat tx = rx5() + 9.0, rx_up = rx, tx_up = tx;
    rx_up.row(2) += 3.0, tx_up.row(2) += 3.0;

    for (int dual = 0; dual < 2; ++dual)
    {
        arma::mat a, b;
        a = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, qdt_flags({{"dual", dual == 1}}), -1, {}, "Comb256");
        b = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx_up, rx_up, qdt_flags({{"dual", dual == 1}}), -1, {}, "Comb256");
        INFO("dual mobility " << dual);
        CHECK(qd_equal(a, b));
        a = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, qdt_flags({{"dual", dual == 1}, {"3d", true}}), -1, {}, "Comb256");
        b = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx_up, rx_up, qdt_flags({{"dual", dual == 1}, {"3d", true}}), -1, {}, "Comb256");
        REQUIRE(a.n_cols == 27);
        for (arma::uword c = 0; c < 27; ++c)
        {
            INFO("3D, column " << c);
            CHECK(arma::all(a.col(c) != b.col(c)));
        }
    }
}

TEST_CASE("gbsm_draw - cluster: marginal distributions")
{
    const auto sp = scen(13.0, 10.0); // N = 12, 108 columns
    const arma::uword N = 12;
    const arma::cube phase = make_phase(256, N, true, 68);
    const arma::mat rx = qd_grid(100, 100, 50.0, 1.5, 3.7, -2.1), tx = arma::vec{0.0, 0.0, 25.0};
    arma::mat rnd;
    rnd = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, rx, {}, -1, {}, "Comb256");
    REQUIRE(rnd.n_cols == 9 * N);

    // 5 standard errors with n = 10^4: Normal mean 0.05, std 0.05; Uniform mean 0.015 (0.0029), fraction below 0.1
    // 0.015 (0.003); sign fraction 0.025 (0.005)
    QD_DIAG("\n# diag: gbsm_draw cluster marginal statistics, 10^4 links\ncolumn,mean,std,frac_below_0.1,frac_nonneg\n");
    for (arma::uword c = 0; c < rnd.n_cols; ++c)
    {
        const arma::vec v = rnd.col(c);
        const double n = (double)v.n_elem, m = arma::mean(v), s = arma::stddev(v);
        const double below = (double)arma::accu(v < 0.1) / n, nonneg = (double)arma::accu(v >= 0.0) / n;
        QD_DIAG("%llu,%.4f,%.4f,%.4f,%.4f\n", (unsigned long long)c, m, s, below, nonneg);
        INFO("column " << c);
        if (c < N)
        {
            CHECK(v.min() >= 0.0);
            CHECK(v.max() <= 1.0);
            CHECK(std::abs(m - 0.5) < 0.015);
            CHECK(std::abs(below - 0.1) < 0.015);
        }
        else
        {
            CHECK(std::abs(m) < 0.05);
            CHECK(std::abs(s - 1.0) < 0.05);
            if (c < 5 * N) // sign blocks
                CHECK(std::abs(nonneg - 0.5) < 0.025);
        }
    }

    // Per-frequency set
    const arma::cube pf = make_phase(256, N, false, 69);
    rnd = quadriga_lib::gbsm_draw(sp, "clsf", pf, tx, rx, {}, 0, {}, "Comb256");
    REQUIRE(rnd.n_cols == N);
    for (arma::uword c = 0; c < N; ++c)
    {
        INFO("per-frequency column " << c);
        CHECK(std::abs(arma::mean(rnd.col(c))) < 0.05);
        CHECK(std::abs(arma::stddev(rnd.col(c)) - 1.0) < 0.05);
    }
}

TEST_CASE("gbsm_draw - cluster: the correlation at the decorrelation distance follows the preset ACF")
{
    // Tolerance 0.1 = 5 standard errors (0.05) + directional error of the SOS approximation (as the large-scale case)
    const double lambda = 10.0;
    const auto sp = scen(5.0, lambda); // N = 4, 36 columns
    const arma::uword N = 4;
    const arma::cube phase = make_phase(256, N, true, 70);
    const arma::mat base = qd_grid(100, 100, 50.0, 1.5, 3.7, -2.1), tx = arma::vec{0.0, 0.0, 25.0};
    const double rho = qd_acf_at(qd_preset("Comb256", lambda), lambda);
    const double rho_u = 6.0 / pi * std::asin(0.5 * rho); // Pearson correlation of the Uniform map
    const double az[4] = {0.0, 0.25 * pi, 0.5 * pi, 0.75 * pi};

    arma::mat a;
    a = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, base, {}, -1, {}, "Comb256");
    QD_DIAG("\n# diag: gbsm_draw cluster sample correlation at the offset lambda (column 0 Uniform, column N Normal)\n");
    QD_DIAG("azimuth_deg,corr_c0,ref_uniform,corr_cN,ref_normal\n");
    for (double phi : az)
    {
        arma::mat moved = base, b;
        moved.row(0) += lambda * std::cos(phi), moved.row(1) += lambda * std::sin(phi);
        b = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx, moved, {}, -1, {}, "Comb256");
        QD_DIAG("%.0f,%.4f,%.4f,%.4f,%.4f\n", phi * 180.0 / pi, qd_corr(a.col(0), b.col(0)), rho_u, qd_corr(a.col(N), b.col(N)), rho);
        for (arma::uword c = 0; c < a.n_cols; ++c)
        {
            INFO("azimuth " << phi << ", column " << c);
            CHECK(std::abs(qd_corr(a.col(c), b.col(c)) - (c < N ? rho_u : rho)) < 0.1);
        }
    }
}

TEST_CASE("gbsm_draw - cluster: sizes and empty input")
{
    const auto sp = scen(4.0, 12.0);
    const arma::cube phase = make_phase(256, 3, true, 71);
    const arma::mat rx0, tx1 = arma::vec{0.0, 0.0, 25.0};
    arma::mat rnd(4, 4, arma::fill::ones);

    CHECK_NOTHROW(rnd = quadriga_lib::gbsm_draw(sp, "cluster", phase, tx1, rx0, {}, -1, {}, "Comb256"));
    CHECK(rnd.n_rows == 0);
    CHECK(rnd.n_cols == 27);
    rnd.ones(4, 4);
    CHECK_NOTHROW(rnd = quadriga_lib::gbsm_draw(sp, "cluster", phase, rx0, rx0, "dual", -1, {}, "Comb256"));
    CHECK(rnd.n_rows == 0);
    CHECK(rnd.n_cols == 27);

    // NumClusters = 1: empty sets; the phase cube of gbsm_init ("cluster") and any other empty cube are accepted
    const auto sp1 = scen(1.0, 12.0);
    const arma::mat rx = rx5(), tx = rx5() + 5.0;
    arma::cube ph0, ph0f, empty;
    ph0 = quadriga_lib::gbsm_init(sp1, "cluster", {}, -1, 3);
    ph0f = quadriga_lib::gbsm_init(sp1, "clsf", {}, 0, 3);
    rnd.ones(4, 4);
    rnd = quadriga_lib::gbsm_draw(sp1, "cluster", ph0, tx, rx, {}, -1, {}, "Comb256");
    CHECK(rnd.n_rows == 5);
    CHECK(rnd.n_cols == 0);
    rnd.ones(4, 4);
    rnd = quadriga_lib::gbsm_draw(sp1, "clsf", ph0f, tx, rx, "dual", 0, {}, "Comb256");
    CHECK(rnd.n_rows == 5);
    CHECK(rnd.n_cols == 0);
    rnd.ones(4, 4);
    rnd = quadriga_lib::gbsm_draw(sp1, "cluster", empty, tx, rx, {}, -1, {}, "Comb256");
    CHECK(rnd.n_rows == 5);
    CHECK(rnd.n_cols == 0);

}

TEST_CASE("gbsm_draw - input validation")
{
    const auto sp = scen(4.0, 12.0); // N = 3
    const arma::cube shared = make_phase(256, 3, true, 72), perf = make_phase(256, 3, false, 73);
    const arma::mat rx = rx5().cols(0, 2), tx = arma::vec{0.0, 0.0, 25.0};
    const arma::u32_vec fl = {0, 1, 2};
    arma::mat rnd;

    SECTION("valid baseline")
    {
        CHECK_NOTHROW(rnd = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, rx, {}, -1, {}, "Comb256"));
        CHECK_NOTHROW(rnd = quadriga_lib::gbsm_draw(sp, "clsf", perf, tx, rx, "dual", 5, {}, "Comb256", fl));
    }
    SECTION("positions")
    {
        arma::mat bad(4, 2, arma::fill::zeros);
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, bad, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'rx_pos' must have 3 rows."));
        bad = tx;
        bad(1, 0) = INFINITY;
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", shared, bad, rx, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'tx_pos' must be finite."));
        bad.zeros(3, 2);
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", shared, bad, rx, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Number of columns in 'tx_pos' must be 1 or match the number of columns in 'rx_pos'."));
    }
    SECTION("set_id")
    {
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "clsf", shared, tx, rx, {}, -2, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'i_freq' must be >= 0 for the set type 'clsf'."));
    }
    SECTION("preset")
    {
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, rx, {}, -1, {}, "Comb999"), std::invalid_argument,
                             Message("Input 'preset' is not a known preset."));
    }
    SECTION("scenpar")
    {
        auto bad = sp;
        bad["SC_lambda"] = -1.0;
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(bad, "cluster", shared, tx, rx, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Value of 'SC_lambda' must be finite and >= 0."));
        bad = sp;
        bad["NumClusters"] = 0.0;
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(bad, "cluster", shared, tx, rx, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Value of 'NumClusters' must be an integer from 1 to 1000."));
    }
    SECTION("phase size")
    {
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "clsf", shared, tx, rx, {}, 0, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'sos_phase' must have size [256, 3, 2] for preset 'Comb256' and this set."));
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", perf, tx, rx, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'sos_phase' must have size [256, 27, 2] for preset 'Comb256' and this set."));
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, rx, {}, -1, {}, "Exp512"), std::invalid_argument,
                             Message("Input 'sos_phase' must have size [512, 27, 2] for preset 'Exp512' and this set."));
        arma::cube bad(256, 27, 1, arma::fill::zeros);
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", bad, tx, rx, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'sos_phase' must have size [256, 27, 2] for preset 'Comb256' and this set."));
        // NumClusters = 1: a non-empty cube is rejected
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(scen(1.0, 12.0), "clsf", perf, tx, rx, {}, 0, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'sos_phase' must have size [256, 0, 2] for preset 'Comb256' and this set."));
    }
    SECTION("non-finite phase")
    {
        arma::cube bad = shared;
        bad(5, 3, 1) = NAN;
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", bad, tx, rx, {}, -1, {}, "Comb256"), std::invalid_argument,
                             Message("Input 'sos_phase' must be finite."));
    }
    SECTION("floor_id")
    {
        const arma::u32_vec bad = {0, 1};
        CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, rx, {}, -1, {}, "Comb256", bad), std::invalid_argument,
                             Message("Number of elements in 'floor_id' does not match number of columns in 'rx_pos'."));
        arma::mat keep(2, 2, arma::fill::ones);
        CHECK_THROWS_MATCHES(keep = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, rx, "3d", -1, {}, "Comb256", fl), std::invalid_argument,
                             Message("Input 'floor_id' cannot be used with the flag '3d': in 3D mode the height separates the floors."));
        CHECK(keep.n_rows == 2);
        CHECK(arma::all(arma::vectorise(keep) == 1.0));
    }
    SECTION("set_type, checked first")
    {
        for (const char *t : {"LSF", "", "clusters", "rays"})
        {
            INFO("set_type " << t);
            CHECK_THROWS_MATCHES(rnd = quadriga_lib::gbsm_draw(sp, t, shared, tx, arma::mat(2, 3), {}, -2, {}, "Comb999"),
                                 std::invalid_argument, Message("Input 'set_type' must be 'lsf', 'cluster', 'sns', 'clsf' or 'ray'."));
        }
    }
    SECTION("center_freq is ignored for lsf and cluster")
    {
        arma::cube ph_lsf;
        ph_lsf = quadriga_lib::gbsm_init(sp, "lsf", {}, -1, 3);
        for (const arma::vec &fc : {arma::vec{}, arma::vec{-1.0, NAN}, arma::vec{3.5e9}})
        {
            arma::mat a, b, c, d;
            a = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, rx, {}, -1, {}, "Comb256");
            CHECK_NOTHROW(b = quadriga_lib::gbsm_draw(sp, "cluster", shared, tx, rx, {}, -1, {}, "Comb256", {}, fc));
            CHECK(arma::approx_equal(a, b, "absdiff", 0.0));
            c = quadriga_lib::gbsm_draw(sp, "lsf", ph_lsf, tx, rx, {}, -1, {}, "Comb256");
            CHECK_NOTHROW(d = quadriga_lib::gbsm_draw(sp, "lsf", ph_lsf, tx, rx, {}, -1, {}, "Comb256", {}, fc));
            CHECK(arma::approx_equal(c, d, "absdiff", 0.0));
        }
    }
    SECTION("i_freq is ignored for lsf")
    {
        arma::cube ph_lsf;
        ph_lsf = quadriga_lib::gbsm_init(sp, "lsf", {}, -1, 3);
        arma::mat a, b;
        a = quadriga_lib::gbsm_draw(sp, "lsf", ph_lsf, tx, rx, {}, -1, {}, "Comb256");
        CHECK_NOTHROW(b = quadriga_lib::gbsm_draw(sp, "lsf", ph_lsf, tx, rx, {}, -5, {}, "Comb256"));
        CHECK(arma::approx_equal(a, b, "absdiff", 0.0));
    }
}

TEST_CASE("gbsm_init, gbsm_draw - cluster: the rotation of the set's seed turns the frequencies")
{
    const auto sp = scen(4.0, 12.0);
    const arma::vec fc = {3.5e9, 28e9};
    const arma::mat rx = rx5(), tx = rx5() * 0.7 + 20.0;
    for (arma::sword set : {-1, 1})
    {
        INFO("set " << set);
        arma::mat rot, rot_sos;
        const arma::cube ph = quadriga_lib::gbsm_init(sp, (set < 0 ? "cluster" : "clsf"), {}, set, 42, "Comb256", {}, {}, &rot);
        CHECK(arma::approx_equal(ph, quadriga_lib::gbsm_init(sp, (set < 0 ? "cluster" : "clsf"), {}, set, 42), "absdiff", 0.0));
        quadriga_lib::sos_init<double>(256, 1, seed_set(42, set), &rot_sos);
        CHECK(arma::approx_equal(rot, rot_sos, "absdiff", 0.0));
        for (int dual = 0; dual < 2; ++dual)
        {
            INFO("dual mobility " << dual);
            const arma::mat a = quadriga_lib::gbsm_draw(sp, (set < 0 ? "cluster" : "clsf"), ph, tx, rx, qdt_flags({{"dual", dual == 1}, {"3d", true}}), set, rot, "Comb256");
            const arma::mat b = quadriga_lib::gbsm_draw(sp, (set < 0 ? "cluster" : "clsf"), ph, rot.t() * tx, rot.t() * rx, qdt_flags({{"dual", dual == 1}, {"3d", true}}), set, {}, "Comb256");
            CHECK(arma::approx_equal(a, b, "absdiff", 2e-5));
        }
    }
}

// The shared set with the visibility-region columns (flag 'sns', TR 38.901 clause 7.6.14.1.3): 13·N + 5
// generators; the first 9·N phases and values are those of the set without the flag (a column does not depend on the
// number of generators); the SNS columns are Uniform except the delta values (Normal), self-mirrored; gbsm_draw takes
// both sets by their own type
TEST_CASE("gbsm_init - sns: the set adds 4·N + 5 generators behind the 9·N of cluster")
{
    std::unordered_map<std::string, double> sp = {{"NumClusters", 20.0}, {"SC_lambda", 30.0}};
    const arma::uword N = 19;
    arma::mat rot0, rot1;
    const arma::cube p0 = quadriga_lib::gbsm_init(sp, "cluster", {}, -1, 13, "Comb256", {}, {}, &rot0);
    const arma::cube p1 = quadriga_lib::gbsm_init(sp, "sns", {}, -1, 13, "Comb256", {}, {}, &rot1);
    REQUIRE(p0.n_cols == 9 * N);
    REQUIRE(p1.n_cols == 13 * N + 5);
    CHECK(arma::approx_equal(p1.cols(0, 9 * N - 1), p0, "absdiff", 0.0));
    CHECK(arma::approx_equal(rot0, rot1, "absdiff", 0.0));
    CHECK(arma::approx_equal(p1.slice(1).cols(9 * N, 13 * N + 4), p1.slice(0).cols(9 * N, 13 * N + 4), "absdiff", 0.0));

    // Values at 4000 links on a 100 m grid (SC_lambda 30 m: nearly independent)
    const arma::uword n = 4000;
    arma::mat rx(3, n, arma::fill::zeros);
    for (arma::uword i = 0; i < n; ++i)
        rx(0, i) = 100.0 * (double)(i % 64), rx(1, i) = 100.0 * (double)(i / 64), rx(2, i) = 1.5;
    const arma::mat tx = {0.0, 0.0, 25.0};
    const arma::mat v0 = quadriga_lib::gbsm_draw(sp, "cluster", p0, tx.t(), rx, {}, -1, rot0, "Comb256");
    const arma::mat v1 = quadriga_lib::gbsm_draw(sp, "sns", p1, tx.t(), rx, {}, -1, rot1, "Comb256");
    REQUIRE(arma::size(v1) == arma::size(n, 13 * N + 5));
    CHECK(arma::approx_equal(v1.cols(0, 9 * N - 1), v0, "absdiff", 0.0));
    for (arma::uword c = 9 * N; c < 13 * N + 5; ++c)
    {
        INFO("column " << c);
        const bool normal = (c >= 10 * N && c < 11 * N) || c == 13 * N + 1;
        const arma::vec x = v1.col(c);
        if (normal) // mean 0, std 1: 6 / sqrt(n) and 0.1 (bounds for nearly independent values)
        {
            CHECK(std::abs(arma::mean(x)) < 6.0 / std::sqrt((double)n));
            CHECK(std::abs(arma::stddev(x) - 1.0) < 0.1);
        }
        else // Uniform: in [0, 1], mean 0.5 (std 0.29)
        {
            CHECK((x.min() >= 0.0 && x.max() <= 1.0));
            CHECK(std::abs(arma::mean(x) - 0.5) < 6.0 * 0.29 / std::sqrt((double)n));
        }
    }

    // N = 0: five columns; the flag on other sets throws
    std::unordered_map<std::string, double> sp1 = {{"NumClusters", 1.0}};
    CHECK(quadriga_lib::gbsm_init(sp1, "sns", {}, -1, 1).n_cols == 5);
    CHECK_THROWS_AS(quadriga_lib::gbsm_init(sp, "clsf", {}, -1, 1), std::invalid_argument); // "clsf" needs i_freq >= 0
    CHECK_THROWS_AS(quadriga_lib::gbsm_init(sp, "lsf", "sns", -1, 1), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::gbsm_draw(sp, "sns", p1.cols(0, 9 * N), tx.t(), rx, {}, -1, rot1, "Comb256"), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::gbsm_draw(sp, "cluster", p1, tx.t(), rx, {}, -1, rot1, "Comb256"), std::invalid_argument);
}
