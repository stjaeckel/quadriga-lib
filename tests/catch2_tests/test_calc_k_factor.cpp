// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Tests of quadriga_lib::calc_k_factor: the split of the path powers into LOS (path length within
// window_size of the TX-RX distance) and NLOS, the K-factor and total power per snapshot, the optional
// outputs, float, and input validation. Oracles are hand sums of the path powers; TX and RX are placed so
// that the TX-RX distance is a round number.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "quadriga_channel.hpp"
#include <cmath>

TEST_CASE("calc_k_factor - Basic functionality")
{
    // Single snapshot: 3 paths, TX at origin, RX at (10, 0, 0) => dTR = 10.0
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5, 0.25};
    path_length[0] = {10.0, 11.0, 12.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf, pg;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01, &pg);

    REQUIRE(kf.n_elem == 1);
    REQUIRE(pg.n_elem == 1);

    // LOS power = 1.0 (path at 10.0 <= 10.01), NLOS power = 0.5 + 0.25 = 0.75
    CHECK(std::abs(kf(0) - 1.0 / 0.75) < 1e-10);
    CHECK(std::abs(pg(0) - 1.75) < 1e-10);
}

TEST_CASE("calc_k_factor - Multiple paths within LOS window")
{
    // Two paths within LOS window
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {2.0, 1.0, 0.5};
    path_length[0] = {10.0, 10.005, 15.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf, pg;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01, &pg);

    // LOS power = 2.0 + 1.0 = 3.0 (both paths <= 10.01), NLOS = 0.5
    CHECK(std::abs(kf(0) - 3.0 / 0.5) < 1e-10);
    CHECK(std::abs(pg(0) - 3.5) < 1e-10);
}

TEST_CASE("calc_k_factor - No NLOS paths (infinite K-Factor)")
{
    // All paths within LOS window
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5};
    path_length[0] = {10.0, 10.005};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01);

    CHECK(std::isinf(kf(0)));
    CHECK(kf(0) > 0.0); // Positive infinity
}

TEST_CASE("calc_k_factor - No LOS paths (zero K-Factor)")
{
    // All paths beyond LOS window
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5};
    path_length[0] = {11.0, 12.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf, pg;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01, &pg);

    CHECK(kf(0) == 0.0);
    CHECK(std::abs(pg(0) - 1.5) < 1e-10);
}

TEST_CASE("calc_k_factor - Multiple snapshots with mobile RX")
{
    // 2 snapshots, fixed TX, mobile RX
    std::vector<arma::vec> powers(2), path_length(2);
    powers[0] = {1.0, 0.5};
    path_length[0] = {10.0, 12.0};
    powers[1] = {2.0, 1.0};
    path_length[1] = {20.0, 25.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};

    arma::mat rx_pos(3, 2);
    rx_pos.col(0) = {10.0, 0.0, 0.0}; // dTR = 10.0
    rx_pos.col(1) = {20.0, 0.0, 0.0}; // dTR = 20.0

    arma::vec kf, pg;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01, &pg);

    REQUIRE(kf.n_elem == 2);
    REQUIRE(pg.n_elem == 2);

    CHECK(std::abs(kf(0) - 1.0 / 0.5) < 1e-10);
    CHECK(std::abs(kf(1) - 2.0 / 1.0) < 1e-10);
    CHECK(std::abs(pg(0) - 1.5) < 1e-10);
    CHECK(std::abs(pg(1) - 3.0) < 1e-10);
}

TEST_CASE("calc_k_factor - 3D positions")
{
    // TX and RX in 3D space
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {3.0, 4.0, 0.0}; // dTR = 5.0

    path_length[0] = {5.0, 8.0};

    arma::vec kf;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01);

    CHECK(std::abs(kf(0) - 1.0 / 0.5) < 1e-10);
}

TEST_CASE("calc_k_factor - Float precision")
{
    std::vector<arma::fvec> powers(1), path_length(1);
    powers[0] = {1.0f, 0.5f, 0.25f};
    path_length[0] = {10.0f, 11.0f, 12.0f};

    arma::fmat tx_pos(3, 1);
    tx_pos.col(0) = {0.0f, 0.0f, 0.0f};
    arma::fmat rx_pos(3, 1);
    rx_pos.col(0) = {10.0f, 0.0f, 0.0f};

    arma::fvec kf, pg;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01f, &pg);

    CHECK(std::abs(kf(0) - 1.0f / 0.75f) < 1e-5f);
    CHECK(std::abs(pg(0) - 1.75f) < 1e-5f);
}

TEST_CASE("calc_k_factor - Only KF requested")
{
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5};
    path_length[0] = {10.0, 12.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01);

    REQUIRE(kf.n_elem == 1);
    CHECK(std::abs(kf(0) - 1.0 / 0.5) < 1e-10);
}

TEST_CASE("calc_k_factor - Only PG requested")
{
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5};
    path_length[0] = {10.0, 12.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec pg;
    quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01, &pg);

    REQUIRE(pg.n_elem == 1);
    CHECK(std::abs(pg(0) - 1.5) < 1e-10);
}

TEST_CASE("calc_k_factor - Custom window size")
{
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5, 0.25};
    path_length[0] = {10.0, 10.5, 12.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf;

    // With window_size = 0.01: only first path is LOS
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01);
    CHECK(std::abs(kf(0) - 1.0 / 0.75) < 1e-10);

    // With window_size = 1.0: first two paths are LOS
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 1.0);
    CHECK(std::abs(kf(0) - 1.5 / 0.25) < 1e-10);
}

TEST_CASE("calc_k_factor - Empty and zero-power snapshot")
{
    // Snapshot with zero-length paths
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0].set_size(0);
    path_length[0].set_size(0);

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf, pg;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01, &pg);

    // No paths: both LOS and NLOS power = 0 => KF = 0, PG = 0
    CHECK(kf(0) == 0.0);
    CHECK(pg(0) == 0.0);
}

// ---- Error handling ----

TEST_CASE("calc_k_factor - Error: empty powers vector")
{
    std::vector<arma::vec> powers, path_length;
    arma::mat tx_pos(3, 1), rx_pos(3, 1);

    CHECK_THROWS_AS(
        quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01),
        std::invalid_argument);
}

TEST_CASE("calc_k_factor - Error: mismatched powers and path_length sizes")
{
    std::vector<arma::vec> powers(2), path_length(1);
    powers[0] = {1.0};
    powers[1] = {2.0};
    path_length[0] = {10.0};

    arma::mat tx_pos(3, 1), rx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf;
    CHECK_THROWS_AS(
        quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01),
        std::invalid_argument);
}

TEST_CASE("calc_k_factor - Error: wrong tx_pos shape")
{
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0};
    path_length[0] = {10.0};

    arma::mat tx_pos(2, 1); // Wrong: should be 3 rows
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf;
    CHECK_THROWS_AS(
        quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01),
        std::invalid_argument);
}

TEST_CASE("calc_k_factor - Error: wrong rx_pos columns")
{
    std::vector<arma::vec> powers(2), path_length(2);
    powers[0] = {1.0};
    powers[1] = {2.0};
    path_length[0] = {10.0};
    path_length[1] = {20.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 3); // Wrong: should be 1 or 2 columns

    arma::vec kf;
    CHECK_THROWS_AS(
        quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01),
        std::invalid_argument);
}

TEST_CASE("calc_k_factor - Error: mismatched element lengths")
{
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0, 0.5};
    path_length[0] = {10.0}; // Mismatch: 2 vs 1

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf;
    CHECK_THROWS_AS(
        quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, 0.01),
        std::invalid_argument);
}

TEST_CASE("calc_k_factor - Error: negative window_size")
{
    std::vector<arma::vec> powers(1), path_length(1);
    powers[0] = {1.0};
    path_length[0] = {10.0};

    arma::mat tx_pos(3, 1);
    tx_pos.col(0) = {0.0, 0.0, 0.0};
    arma::mat rx_pos(3, 1);
    rx_pos.col(0) = {10.0, 0.0, 0.0};

    arma::vec kf;
    for (double w : {-0.01, arma::datum::nan, arma::datum::inf})
        CHECK_THROWS_WITH(
            quadriga_lib::calc_k_factor(powers, path_length, tx_pos, rx_pos, {}, w),
            "Input 'window_size' must be finite and >= 0.");
}

TEST_CASE("calc_k_factor - outputs that alias inputs")
{
    std::vector<arma::vec> powers = {arma::vec({1.0, 0.5})}, path_length = {arma::vec({10.0, 20.0})};
    arma::mat tx(3, 1, arma::fill::zeros), rx(3, 1, arma::fill::zeros);
    rx(0) = 10.0;
    arma::vec kf, pg;
    CHECK_NOTHROW(kf = quadriga_lib::calc_k_factor(powers, path_length, tx, rx, {}, 0.01, &pg));

    arma::vec t3 = {0.0, 0.0, 0.0}, r3 = {10.0, 0.0, 0.0};
    CHECK_THROWS_AS(quadriga_lib::calc_k_factor(powers, path_length, t3, rx, {}, 0.01, &t3), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::calc_k_factor(powers, path_length, tx, r3, {}, 0.01, &r3), std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::calc_k_factor(powers, path_length, tx, rx, {}, 0.01, &path_length[0]), std::invalid_argument);
    CHECK(r3(0) == 10.0);

    arma::vec view(r3.memptr(), 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::calc_k_factor(powers, path_length, tx, r3, {}, 0.01, &view), std::invalid_argument);
}

TEST_CASE("calc_k_factor - Flags strongest and first")
{
    // GBSM-like snapshot: the LOS ray first, then 10 NLOS rays with the LOS length (first sub-cluster), then later paths
    arma::vec pw(13), pl(13);
    pw(0) = 0.5, pl(0) = 10.0;
    for (arma::uword i = 1; i < 11; ++i)
        pw(i) = 0.03, pl(i) = 10.0;
    pw(11) = 0.15, pl(11) = 20.0;
    pw(12) = 0.05, pl(12) = 30.0;
    std::vector<arma::vec> powers = {pw}, path_length = {pl};
    arma::mat tx = {0.0, 0.0, 0.0}, rx = {10.0, 0.0, 0.0};

    // Default: all 11 paths in the window are LOS: 0.8 / 0.2
    arma::vec kf = quadriga_lib::calc_k_factor(powers, path_length, tx, rx);
    CHECK(std::abs(kf(0) - 4.0) < 1e-12);

    // Only the LOS ray: 0.5 / 0.5
    arma::vec pg;
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx, rx, "strongest", 0.01, &pg);
    CHECK(std::abs(kf(0) - 1.0) < 1e-12);
    CHECK(std::abs(pg(0) - 1.0) < 1e-12);
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx, rx, "first");
    CHECK(std::abs(kf(0) - 1.0) < 1e-12);

    // The strongest path is not the first: "strongest" takes path 3, "first" path 1 (path 0 is outside the window)
    powers[0] = {0.4, 0.1, 0.2, 0.3};
    path_length[0] = {12.0, 10.0, 10.005, 10.0};
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx, rx, "strongest");
    CHECK(std::abs(kf(0) - 0.3 / 0.7) < 1e-12);
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx, rx, "first");
    CHECK(std::abs(kf(0) - 0.1 / 0.9) < 1e-12);

    // No path in the window: K = 0 with both flags
    path_length[0] = {12.0, 13.0, 14.0, 15.0};
    CHECK(quadriga_lib::calc_k_factor(powers, path_length, tx, rx, "strongest")(0) == 0.0);
    CHECK(quadriga_lib::calc_k_factor(powers, path_length, tx, rx, "first")(0) == 0.0);

    // Mobile Rx: the window follows the distance of each snapshot
    powers = {arma::vec{1.0, 1.0, 2.0}, arma::vec{1.0, 1.0, 2.0}};
    path_length = {arma::vec{10.0, 10.0, 20.0}, arma::vec{20.0, 20.0, 20.0}};
    arma::mat rx2 = {{10.0, 20.0}, {0.0, 0.0}, {0.0, 0.0}};
    kf = quadriga_lib::calc_k_factor(powers, path_length, tx, rx2, "first");
    CHECK(std::abs(kf(0) - 1.0 / 3.0) < 1e-12);
    CHECK(std::abs(kf(1) - 1.0 / 3.0) < 1e-12);

    CHECK_THROWS_WITH(quadriga_lib::calc_k_factor(powers, path_length, tx, rx2, {"strongest", "first"}),
                      "Flags 'strongest' and 'first' cannot be combined.");
    CHECK_THROWS_AS(quadriga_lib::calc_k_factor(powers, path_length, tx, rx2, "los"), std::invalid_argument);
}
