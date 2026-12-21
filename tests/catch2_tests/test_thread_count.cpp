// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Verification suite for quadriga_lib::thread_count and qd_omp_threads, the team size of the library's OpenMP regions.
//
// Pins down: reading, setting a fixed number and the automatic mode; the rule (a count set by the user is kept; with
// the default count, min(n - 1, floor(0.95 n)) threads from 3 CPUs up); that qd_omp_threads follows the current
// OpenMP thread count; that functions with per-thread buffers give the same result with more threads than CPUs.
// Oracles: the table of the rule, written out by hand; the result of the same call on one thread.
// Not covered here: that every parallel region has the clause num_threads(qd_omp_threads()), which
// tests/check_omp_regions.sh checks in the sources.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include "quadriga_lib.hpp"
#include "qd_omp_threads.hpp"

#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
#endif

TEST_CASE("thread_count - team size rule")
{
    // Default count (n_max equal to the number of CPUs, OMP_NUM_THREADS not set)
    const int n_cpu[] = {1, 2, 3, 4, 5, 8, 16, 20, 24, 32, 64, 128};
    const int n_team[] = {1, 2, 2, 3, 4, 7, 15, 19, 22, 30, 60, 121};
    for (int i = 0; i < 12; ++i)
        CHECK(qd_omp_team_size(n_cpu[i], n_cpu[i], false) == n_team[i]);

    // A count set by the user is kept: OMP_NUM_THREADS, or a count other than the number of CPUs
    CHECK(qd_omp_team_size(32, 32, true) == 32);
    CHECK(qd_omp_team_size(16, 32, false) == 16);
    CHECK(qd_omp_team_size(48, 32, false) == 48);
    CHECK(qd_omp_team_size(1, 32, false) == 1);
}

TEST_CASE("thread_count - the automatic mode follows the OpenMP thread count")
{
    quadriga_lib::thread_count(0);
#ifdef _OPENMP
    const int n_max_saved = omp_get_max_threads();
    const int n_procs = omp_get_num_procs();
    const char *env = std::getenv("OMP_NUM_THREADS");
    const bool n_set = env != nullptr && *env != 0;

    omp_set_num_threads(n_procs);
    const int n_default = qd_omp_threads();
    CHECK(n_default == qd_omp_team_size(n_procs, n_procs, n_set));
    if (!n_set && n_procs >= 3)
        CHECK(n_default < n_procs);

    omp_set_num_threads(1);
    CHECK(qd_omp_threads() == 1);
    if (n_procs != 3)
    {
        omp_set_num_threads(3);
        CHECK(qd_omp_threads() == 3);
    }

    omp_set_num_threads(n_max_saved);
#else
    CHECK(qd_omp_threads() == 1);
#endif
}

TEST_CASE("thread_count - read, set and automatic mode")
{
    const int n_auto = quadriga_lib::thread_count(0);
    CHECK(n_auto >= 1);
    CHECK(quadriga_lib::thread_count() == n_auto);
    CHECK(n_auto == qd_omp_threads());

    // A fixed number is returned, kept by a read, and used by the regions
    CHECK(quadriga_lib::thread_count(3) == 3);
    CHECK(quadriga_lib::thread_count() == 3);
    CHECK(quadriga_lib::thread_count({}) == 3);
    CHECK(qd_omp_threads() == 3);
#ifdef _OPENMP
    const int n_max_saved = omp_get_max_threads();
    omp_set_num_threads(5); // A fixed number takes precedence over the OpenMP thread count
    CHECK(qd_omp_threads() == 3);
    omp_set_num_threads(n_max_saved);
#endif
    CHECK(quadriga_lib::thread_count(arma::uvec{2}) == 2);
    CHECK(quadriga_lib::thread_count(1024) == 1024);
    CHECK(quadriga_lib::thread_count(1) == 1);

    // Back to the automatic mode
    CHECK(quadriga_lib::thread_count(0) == n_auto);
    CHECK(qd_omp_threads() == n_auto);
}

TEST_CASE("thread_count - per-thread buffers hold more threads than CPUs")
{
    // sos_val and ray_point_intersect size per-thread buffers by the team size; inputs above their size limits
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
#ifdef _OPENMP
    const int n_many = omp_get_num_procs() + 3;
#else
    const int n_many = 4;
#endif
    arma::arma_rng::set_seed(17);
    const arma::mat spatial_freq = arma::randu(32, 3) - 0.5, phase = 6.0 * arma::randu(32, 4);
    const arma::mat pos = 20.0 * arma::randu(128, 3);

    arma::mat orig, trivec, tridir;
    quadriga_lib::icosphere<double>(12, 1.0, "xyz", &orig, nullptr, &trivec, &tridir); // 2880 rays
    const arma::mat points = 10.0 * arma::randu(64, 3) - 5.0;

    for (int kernel = 1; kernel <= (avx2 ? 2 : 1); ++kernel)
    {
        arma::mat val_1, val_n;
        arma::u32_vec count_1, count_n;
        quadriga_lib::thread_count(1);
        quadriga_lib::sos_val(spatial_freq, phase, pos, val_1, {}, {}, {}, 1.0, kernel);
        quadriga_lib::ray_point_intersect<double>(points, orig, trivec, tridir, nullptr, nullptr, &count_1, nullptr, {}, kernel);
        quadriga_lib::thread_count(n_many);
        quadriga_lib::sos_val(spatial_freq, phase, pos, val_n, {}, {}, {}, 1.0, kernel);
        quadriga_lib::ray_point_intersect<double>(points, orig, trivec, tridir, nullptr, nullptr, &count_n, nullptr, {}, kernel);
        quadriga_lib::thread_count(0);

        INFO("kernel " << kernel);
        CHECK(arma::approx_equal(val_n, val_1, "absdiff", 1e-12));
        CHECK(arma::all(count_n == count_1));
        CHECK(arma::accu(count_1) > 0);
    }
}

TEST_CASE("thread_count - input validation")
{
    using Catch::Matchers::Message;
    const int n_auto = quadriga_lib::thread_count(0);
    CHECK_THROWS_MATCHES(quadriga_lib::thread_count({1, 2}), std::invalid_argument, Message("'n_threads' must be a single value."));
    CHECK_THROWS_MATCHES(quadriga_lib::thread_count(1025), std::invalid_argument, Message("'n_threads' must be at most 1024."));
    CHECK_THROWS_AS(quadriga_lib::thread_count(-1), std::invalid_argument);
    CHECK(quadriga_lib::thread_count() == n_auto); // A rejected value leaves the setting as it was
}
