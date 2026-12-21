// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Values of freq_response_mf and its _vec form: the delay phase per output carrier, SLERP of the
// envelope between input frequencies with constant extrapolation, removal and re-application of the baked-in delay
// phase, planar and spherical delays, MIMO, outputs, float, kernels and validation. Oracles: closed-form phase
// rotations of hand-built envelopes; freq_response for one input frequency; get_channels_multifreq
// evaluated directly at the output frequencies.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "quadriga_channel.hpp"
#include "quadriga_lib.hpp" // get_channels_multifreq, quadriga_lib_has_AVX2
#include "qd_test_flags.hpp"

#include <cmath>
#include <complex>
#include <vector>

// Helper: build constant-envelope test data (no baked-in delay phase)
// coeff = amplitude * exp(j * env_phase) at all input frequencies
static std::vector<arma::cx_cube> build_flat_envelope(arma::uword n_rx, arma::uword n_tx, arma::uword n_path,
                                                      arma::uword n_freq, double amplitude, double env_phase)
{
    arma::cx_cube c(n_rx, n_tx, n_path);
    c.fill(std::polar(amplitude, env_phase));
    return std::vector<arma::cx_cube>(n_freq, c);
}

// Helper: build delay vector (planar wave)
static std::vector<arma::Cube<double>> build_planar_delays(arma::uword n_path, arma::uword n_freq,
                                                           const arma::Col<double> &tau)
{
    std::vector<arma::Cube<double>> dl(n_freq);
    for (arma::uword f = 0; f < n_freq; ++f)
    {
        dl[f].set_size(1, 1, n_path);
        for (arma::uword p = 0; p < n_path; ++p)
            dl[f](0, 0, p) = tau(p);
    }
    return dl;
}

// Helper: build delay vector (spherical wave)
static std::vector<arma::Cube<double>> build_spherical_delays(arma::uword n_rx, arma::uword n_tx, arma::uword n_path,
                                                              arma::uword n_freq, const arma::Cube<double> &tau)
{
    std::vector<arma::Cube<double>> dl(n_freq);
    for (arma::uword f = 0; f < n_freq; ++f)
        dl[f] = tau;
    return dl;
}

// Helper: bake delay phase into coefficients (simulates get_channels_multifreq output)
// coeff_baked[f] = coeff_env[f] * exp(-j * 2 * pi * freq[f] * delay)
static void bake_delay_phase(std::vector<arma::cx_cube> &coeff, const std::vector<arma::Cube<double>> &delay,
                             const arma::Col<double> &freq)
{
    const bool planar = (delay[0].n_rows == 1 && delay[0].n_cols == 1);
    const arma::uword n_ant = coeff[0].n_rows * coeff[0].n_cols;
    for (arma::uword f = 0; f < freq.n_elem; ++f)
        for (arma::uword i = 0; i < coeff[f].n_elem; ++i)
            coeff[f](i) *= std::polar(1.0, -6.283185307179586 * freq(f) * delay[0](planar ? i / n_ant : i));
}

TEST_CASE("freq_response_mf - Error handling")
{
    // Minimal valid data: 1 RX, 1 TX, 1 path, 1 freq
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9};
    std::vector<arma::cx_cube> cc(1, arma::cx_cube(1, 1, 1, arma::fill::ones));
    std::vector<arma::Cube<double>> dl(1, arma::cube(1, 1, 1, arma::fill::zeros));
    arma::cx_cube Hc;

    // --- Empty freq ---
    {
        arma::Col<double> fin_empty;
        std::vector<arma::cx_cube> cc_e;
        std::vector<arma::Cube<double>> dl_e;
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc_e, dl_e, fin_empty, freq_new, Hc), std::invalid_argument);
    }

    // --- Empty freq_new ---
    {
        arma::Col<double> fout_empty;
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl, freq, fout_empty, Hc), std::invalid_argument);
    }

    // --- coeff length mismatch ---
    {
        std::vector<arma::cx_cube> cc_bad(2, arma::cx_cube(1, 1, 1, arma::fill::ones));
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc_bad, dl, freq, freq_new, Hc), std::invalid_argument);
    }

    // --- delay size mismatch ---
    {
        std::vector<arma::Cube<double>> dl_bad(2, arma::cube(1, 1, 1, arma::fill::zeros));
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl_bad, freq, freq_new, Hc), std::invalid_argument);
    }

    // --- Empty coefficient cubes ---
    {
        std::vector<arma::cx_cube> cc_e(1, arma::cx_cube(0, 1, 1));
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc_e, dl, freq, freq_new, Hc), std::invalid_argument);
    }

    // --- Inconsistent coeff dimensions across frequencies ---
    {
        arma::Col<double> fin2 = {1.0e9, 2.0e9};
        std::vector<arma::cx_cube> cc2 = {arma::cx_cube(1, 1, 1, arma::fill::ones),
                                          arma::cx_cube(2, 1, 1, arma::fill::ones)}; // Different n_rx
        std::vector<arma::Cube<double>> dl2(2, arma::cube(1, 1, 1, arma::fill::zeros));
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc2, dl2, fin2, freq_new, Hc), std::invalid_argument);
    }

    // --- Invalid delay[0] shape ---
    {
        std::vector<arma::Cube<double>> dl_bad(1, arma::cube(2, 2, 1, arma::fill::zeros)); // n_rx=1,n_tx=1 but delay is 2x2
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl_bad, freq, freq_new, Hc), std::invalid_argument);
    }

    // --- Unknown flag ---
    CHECK_THROWS_WITH(quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, Hc, "nosuchflag"),
                      "Input 'flags' has the unknown flag 'nosuchflag'; allowed: 'dephased'.");
}

TEST_CASE("freq_response_mf - Zero paths")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9, 2.0e9, 3.0e9};
    std::vector<arma::cx_cube> cc(1, arma::cx_cube(2, 2, 0));
    std::vector<arma::Cube<double>> dl(1, arma::cube(1, 1, 0));

    arma::Cube<std::complex<double>> Hc;

    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, Hc, "dephased");

    REQUIRE(Hc.n_rows == 2);
    REQUIRE(Hc.n_cols == 2);
    REQUIRE(Hc.n_slices == 3);
    CHECK(arma::accu(arma::abs(Hc)) == 0.0);
}

// H(f_out) = coeff * exp(-j*2*pi*f_out*0) = coeff at all output carriers

TEST_CASE("freq_response_mf - Single freq, single path, zero delay, no phase removal")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {0.5e9, 1.0e9, 2.0e9};

    double amp = 0.7, phi = 0.3;
    arma::Col<double> tau = {0.0};
    auto dl = build_planar_delays(1, 1, tau);

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(build_flat_envelope(1, 1, 1, 1, amp, phi), dl, freq, freq_new, H, "dephased");

    REQUIRE(H.n_slices == 3);
    for (arma::uword k = 0; k < 3; ++k)
        CHECK(std::abs(H(0, 0, k) - std::polar(amp, phi)) < 1e-6);
}

// H(f_out) = amp * exp(j*env_phase) * exp(-j*2*pi*f_out*tau)

TEST_CASE("freq_response_mf - Single freq, nonzero delay, no phase removal")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9, 1.5e9, 2.0e9};

    double amp = 1.0, phi = 0.0;
    double tau_val = 10.0e-9; // 10 ns
    arma::Col<double> tau = {tau_val};
    auto dl = build_planar_delays(1, 1, tau);

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(build_flat_envelope(1, 1, 1, 1, amp, phi), dl, freq, freq_new, H, "dephased");

    for (arma::uword k = 0; k < 3; ++k)
    {
        double expected_phase = phi - 6.283185307179586 * freq_new(k) * tau_val;
        CHECK(std::abs(H(0, 0, k) - std::polar(amp, expected_phase)) < 1e-6);
    }
}

// H(f) = A1*exp(-j*2*pi*f*tau1) + A2*exp(-j*2*pi*f*tau2)

TEST_CASE("freq_response_mf - Two-path superposition, no phase removal")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9, 1.25e9, 1.5e9, 2.0e9};

    double A1 = 1.0, A2 = 0.5;
    double tau1 = 5.0e-9, tau2 = 20.0e-9;

    std::vector<arma::cx_cube> cc(1, arma::cx_cube(1, 1, 2));
    std::vector<arma::Cube<double>> dl(1, arma::cube(1, 1, 2));
    cc[0](0, 0, 0) = A1;
    cc[0](0, 0, 1) = A2;
    dl[0](0, 0, 0) = tau1;
    dl[0](0, 0, 1) = tau2;

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    for (arma::uword k = 0; k < freq_new.n_elem; ++k)
    {
        double f = freq_new(k);
        std::complex<double> expected = std::polar(A1, -6.283185307179586 * f * tau1) + std::polar(A2, -6.283185307179586 * f * tau2);
        CHECK(std::abs(H(0, 0, k) - expected) < 1e-6);
    }
}

// The magnitude varies linearly between 2 input frequencies

TEST_CASE("freq_response_mf - SLERP magnitude interpolation, no phase removal")
{
    arma::Col<double> freq = {1.0e9, 2.0e9};
    arma::Col<double> freq_new = {1.0e9, 1.25e9, 1.5e9, 1.75e9, 2.0e9};

    // Path with zero delay: magnitude 1.0 at 1 GHz, 3.0 at 2 GHz, phase zero
    std::vector<arma::cx_cube> cc(2, arma::cx_cube(1, 1, 1));
    std::vector<arma::Cube<double>> dl(2, arma::cube(1, 1, 1, arma::fill::zeros));
    cc[0](0, 0, 0) = 1.0; // mag=1.0 at 1 GHz
    cc[1](0, 0, 0) = 3.0; // mag=3.0 at 2 GHz

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    // With zero delay and zero phase, H(f) = interpolated_magnitude
    // Linear interpolation: mag(f) = 1.0 + (f - 1e9) / 1e9 * 2.0
    for (arma::uword k = 0; k < freq_new.n_elem; ++k)
    {
        double t = (freq_new(k) - 1.0e9) / 1.0e9;
        double expected_mag = 1.0 + t * 2.0;
        CHECK(std::abs(H(0, 0, k) - expected_mag) < 1e-6);
    }
}

TEST_CASE("freq_response_mf - Constant extrapolation outside input range")
{
    arma::Col<double> freq = {1.0e9, 2.0e9};
    // Output extends below and above the input range
    arma::Col<double> freq_new = {0.5e9, 1.0e9, 1.5e9, 2.0e9, 3.0e9};

    // Amplitudes: 1.0 at 1 GHz, 2.0 at 2 GHz, zero delay and phase
    std::vector<arma::cx_cube> cc(2, arma::cx_cube(1, 1, 1));
    std::vector<arma::Cube<double>> dl(2, arma::cube(1, 1, 1, arma::fill::zeros));
    cc[0](0, 0, 0) = 1.0;
    cc[1](0, 0, 0) = 2.0;

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    // Below range: clamped to 1.0
    CHECK(std::abs(H(0, 0, 0) - 1.0) < 1e-6);
    // At 1 GHz: exactly 1.0
    CHECK(std::abs(H(0, 0, 1) - 1.0) < 1e-6);
    // At 1.5 GHz: interpolated to 1.5
    CHECK(std::abs(H(0, 0, 2) - 1.5) < 1e-6);
    // At 2 GHz: exactly 2.0
    CHECK(std::abs(H(0, 0, 3) - 2.0) < 1e-6);
    // Above range: clamped to 2.0
    CHECK(std::abs(H(0, 0, 4) - 2.0) < 1e-6);
}

// Construct envelopes, bake in delay phase, then verify that the delay-phase removal (no flag)
// produces the same result as the pure-envelope case with the flag "dephased"

TEST_CASE("freq_response_mf - Delay-phase removal correctness")
{
    arma::Col<double> freq = {1.0e9, 2.0e9, 3.0e9};
    arma::Col<double> freq_new = arma::linspace<arma::Col<double>>(1.0e9, 3.0e9, 32);

    double amp = 0.8, env_phi = 0.5;
    double tau_val = 50.0e-9; // 50 ns - significant delay

    // --- Build pure envelope (no baked-in delay phase) ---
    auto cc_env = build_flat_envelope(1, 1, 1, 3, amp, env_phi);
    arma::Col<double> tau = {tau_val};
    auto dl = build_planar_delays(1, 3, tau);

    arma::cx_cube H_ref;
    quadriga_lib::freq_response_mf(cc_env, dl, freq, freq_new, H_ref, "dephased");

    // --- Build baked version (simulate get_channels_multifreq output) ---
    auto cc_baked = cc_env;
    bake_delay_phase(cc_baked, dl, freq);

    arma::cx_cube H_test;
    quadriga_lib::freq_response_mf(cc_baked, dl, freq, freq_new, H_test);

    // Both should produce the same results
    REQUIRE(H_ref.n_slices == 32);
    REQUIRE(H_test.n_slices == 32);
    CHECK(arma::abs(H_test - H_ref).max() < 1e-6);
}

TEST_CASE("freq_response_mf - Delay-phase removal multi-path")
{
    arma::Col<double> freq = {1.0e9, 1.5e9, 2.0e9};
    arma::Col<double> freq_new = arma::linspace<arma::Col<double>>(1.0e9, 2.0e9, 16);

    arma::uword n_path = 3;
    arma::uword n_freq = 3;

    // Different amplitudes per path, frequency-flat envelopes
    double amps[3] = {1.0, 0.5, 0.3};
    double phis[3] = {0.0, 0.7, -0.4};
    double taus[3] = {10.0e-9, 30.0e-9, 80.0e-9};

    // Build pure envelope
    arma::cx_cube env(1, 1, n_path);
    for (arma::uword p = 0; p < n_path; ++p)
        env(0, 0, p) = std::polar(amps[p], phis[p]);
    std::vector<arma::cx_cube> cc_env(n_freq, env);

    arma::Col<double> tau(n_path);
    tau(0) = taus[0]; tau(1) = taus[1]; tau(2) = taus[2];
    auto dl = build_planar_delays(n_path, n_freq, tau);

    // Reference: pure envelope, no phase removal
    arma::cx_cube H_ref;
    quadriga_lib::freq_response_mf(cc_env, dl, freq, freq_new, H_ref, "dephased");

    // Test: baked + phase removal
    auto cc_baked = cc_env;
    bake_delay_phase(cc_baked, dl, freq);

    arma::cx_cube H_test;
    quadriga_lib::freq_response_mf(cc_baked, dl, freq, freq_new, H_test);

    CHECK(arma::abs(H_test - H_ref).max() < 1e-6);
}

TEST_CASE("freq_response_mf - Phase unwrapping across pi boundary")
{
    arma::Col<double> freq = {1.0e9, 2.0e9};
    arma::Col<double> freq_new = {1.5e9};

    // Coefficient at 1 GHz: phase = +2.8 rad (near +pi)
    // Coefficient at 2 GHz: phase = -2.8 rad (near -pi)
    // The phase wraps across the pi boundary; correct midpoint is pi (or -pi), not 0
    double amp = 1.0;
    double phi_lo = 2.8, phi_hi = -2.8;

    std::vector<arma::cx_cube> cc(2, arma::cx_cube(1, 1, 1));
    std::vector<arma::Cube<double>> dl(2, arma::cube(1, 1, 1, arma::fill::zeros));
    cc[0](0, 0, 0) = std::polar(amp, phi_lo);
    cc[1](0, 0, 0) = std::polar(amp, phi_hi);

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    // Unwrapped phase at 2 GHz: 2.8 + wrap(-2.8 - 2.8) = 2.8 + (-5.6 + 2*pi) ≈ 2.8 + 0.683 = 3.483
    // Midpoint phase: (2.8 + 3.483) / 2 ≈ 3.1416 ≈ pi
    double d = phi_hi - phi_lo; // -5.6
    while (d > 3.141592653589793) d -= 6.283185307179586;
    while (d < -3.141592653589793) d += 6.283185307179586;
    double unwrapped_phi_hi = phi_lo + d; // 2.8 + 0.6832 = 3.4832
    double mid_phase = 0.5 * (phi_lo + unwrapped_phi_hi);

    CHECK(std::abs(H(0, 0, 0) - std::polar(amp, mid_phase)) < 1e-6);}

TEST_CASE("freq_response_mf - Spherical wave delays")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9, 2.0e9};

    // 2 RX, 1 TX, 1 path - different delay per antenna
    arma::uword n_rx = 2, n_tx = 1, n_path = 1;
    std::vector<arma::cx_cube> cc(1, arma::cx_cube(n_rx, n_tx, n_path, arma::fill::ones));

    double tau_rx0 = 5.0e-9, tau_rx1 = 15.0e-9;
    arma::Cube<double> tau_cube(n_rx, n_tx, n_path);
    tau_cube(0, 0, 0) = tau_rx0;
    tau_cube(1, 0, 0) = tau_rx1;
    auto dl = build_spherical_delays(n_rx, n_tx, n_path, 1, tau_cube);

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    REQUIRE(H.n_rows == 2);
    REQUIRE(H.n_cols == 1);
    REQUIRE(H.n_slices == 2);

    // Verify different phase rotations for each RX antenna at each output freq
    for (arma::uword k = 0; k < 2; ++k)
    {
        double f = freq_new(k);
        CHECK(std::abs(H(0, 0, k) - std::polar(1.0, -6.283185307179586 * f * tau_rx0)) < 1e-6);
        CHECK(std::abs(H(1, 0, k) - std::polar(1.0, -6.283185307179586 * f * tau_rx1)) < 1e-6);
    }
}

// Output dimensions and per-link processing

TEST_CASE("freq_response_mf - 2x2 MIMO")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9};

    arma::uword n_rx = 2, n_tx = 2, n_path = 1;

    std::vector<arma::cx_cube> cc(1, arma::cx_cube(n_rx, n_tx, n_path));
    std::vector<arma::Cube<double>> dl(1, arma::cube(1, 1, n_path, arma::fill::zeros));

    // Set different amplitudes for each TX-RX pair
    cc[0](0, 0, 0) = 1.0; // RX0-TX0
    cc[0](1, 0, 0) = 2.0; // RX1-TX0
    cc[0](0, 1, 0) = 3.0; // RX0-TX1
    cc[0](1, 1, 0) = 4.0; // RX1-TX1

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    REQUIRE(H.n_rows == 2);
    REQUIRE(H.n_cols == 2);
    REQUIRE(H.n_slices == 1);

    CHECK(std::abs(H(0, 0, 0) - 1.0) < 1e-6);
    CHECK(std::abs(H(1, 0, 0) - 2.0) < 1e-6);
    CHECK(std::abs(H(0, 1, 0) - 3.0) < 1e-6);
    CHECK(std::abs(H(1, 1, 0) - 4.0) < 1e-6);
}

TEST_CASE("freq_response_mf - Optional output")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9};
    std::vector<arma::cx_cube> cc(1, arma::cx_cube(1, 1, 1, arma::fill::ones));
    std::vector<arma::Cube<double>> dl(1, arma::cube(1, 1, 1, arma::fill::zeros));

    // Only hmat
    {
        arma::Cube<std::complex<double>> Hc;
        quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, Hc, "dephased");
        REQUIRE(Hc.n_slices == 1);
        CHECK(std::abs(Hc(0, 0, 0) - 1.0) < 1e-6);
    }
}

TEST_CASE("freq_response_mf - Float precision")
{
    arma::Col<float> freq = {1.0e9f, 2.0e9f};
    arma::Col<float> freq_new = {1.0e9f, 1.5e9f, 2.0e9f};

    std::vector<arma::cx_fcube> cc(2, arma::cx_fcube(1, 1, 1));
    std::vector<arma::Cube<float>> dl(2, arma::fcube(1, 1, 1, arma::fill::zeros));
    cc[0](0, 0, 0) = 1.0f;
    cc[1](0, 0, 0) = 2.0f;

    arma::cx_fcube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    REQUIRE(H.n_slices == 3);
    CHECK(std::abs(H(0, 0, 0) - 1.0f) < 1e-5f);
    CHECK(std::abs(H(0, 0, 1) - 1.5f) < 1e-5f);
    CHECK(std::abs(H(0, 0, 2) - 2.0f) < 1e-5f);
}

TEST_CASE("freq_response_mf - Three input frequencies, segment selection")
{
    arma::Col<double> freq = {1.0e9, 2.0e9, 4.0e9};
    // Test points: in first segment, at boundary, in second segment
    arma::Col<double> freq_new = {1.5e9, 2.0e9, 3.0e9};

    // Amplitudes: 1.0, 3.0, 7.0 at each input freq (zero delay, zero phase)
    std::vector<arma::cx_cube> cc(3, arma::cx_cube(1, 1, 1));
    std::vector<arma::Cube<double>> dl(3, arma::cube(1, 1, 1, arma::fill::zeros));
    cc[0](0, 0, 0) = 1.0;
    cc[1](0, 0, 0) = 3.0;
    cc[2](0, 0, 0) = 7.0;

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    // At 1.5 GHz: first segment, t=0.5, mag = 1.0 + 0.5*2.0 = 2.0
    CHECK(std::abs(H(0, 0, 0) - 2.0) < 1e-6);

    // At 2.0 GHz: boundary, t=1.0 in first segment, mag = 3.0
    CHECK(std::abs(H(0, 0, 1) - 3.0) < 1e-6);

    // At 3.0 GHz: second segment [2.0, 4.0], t=0.5, mag = 3.0 + 0.5*4.0 = 5.0
    CHECK(std::abs(H(0, 0, 2) - 5.0) < 1e-6);
}

// One input frequency without the flag "dephased" gives the complex result of freq_response with pilot_grid * bandwidth = freq_new - freq

TEST_CASE("freq_response_mf - Consistency with freq_response")
{
    double center_freq = 2.0e9;
    double bandwidth = 100.0e6; // 100 MHz
    arma::uword n_carrier = 16;

    // Build pilot grid for narrowband function: carrier offsets relative to bandwidth, also below the carrier
    arma::Col<double> pilot_grid(n_carrier);
    for (arma::uword k = 0; k < n_carrier; ++k)
        pilot_grid(k) = ((double)k - 4.0) / (double)n_carrier;

    // Build freq_new for multi function: absolute frequencies
    arma::Col<double> freq_new(n_carrier);
    for (arma::uword k = 0; k < n_carrier; ++k)
        freq_new(k) = center_freq + bandwidth * pilot_grid(k);

    // Single input frequency at center_freq (no interpolation needed)
    arma::Col<double> freq = {center_freq};

    // Channel: 2 RX, 1 TX, 2 paths
    arma::uword n_rx = 2, n_tx = 1, n_path = 2;
    double tau1 = 3.1e-9, tau2 = 37.3e-9; // relative delays; center_freq * tau is not an integer

    // Narrowband coefficients with delay phase baked in at center_freq
    arma::cx_cube coeff_nb(n_rx, n_tx, n_path);
    arma::Cube<double> delay_nb(1, 1, n_path);
    delay_nb(0, 0, 0) = tau1;
    delay_nb(0, 0, 1) = tau2;

    // Envelope: path 1 amp=1.0, path 2 amp=0.5
    double A1 = 1.0, A2 = 0.5;

    // Bake delay phase at center_freq into narrowband coefficients
    double phase1 = -6.283185307179586 * center_freq * tau1;
    double phase2 = -6.283185307179586 * center_freq * tau2;
    for (arma::uword r = 0; r < n_rx; ++r)
    {
        const double phase_rx = 0.7 * (double)r; // Envelope phase per receive antenna
        coeff_nb(r, 0, 0) = std::polar(A1, phase1 + phase_rx);
        coeff_nb(r, 0, 1) = std::polar(A2, phase2 - phase_rx);
    }

    // --- Run narrowband DFT ---
    arma::cx_cube H_nb;
    quadriga_lib::freq_response(coeff_nb, delay_nb, pilot_grid, bandwidth, H_nb);

    // --- Run multi with same baked coefficients, without "dephased" ---
    arma::cx_cube H_multi;
    quadriga_lib::freq_response_mf(std::vector<arma::cx_cube>{coeff_nb}, std::vector<arma::Cube<double>>{delay_nb}, freq,
                                   freq_new, H_multi);

    REQUIRE(H_nb.n_slices == n_carrier);
    REQUIRE(H_multi.n_slices == n_carrier);

    // Same complex values: the wrappers have no absolute-carrier form of freq_response and point to
    // freq_response_mf with one input frequency instead. Narrowband sums are single precision.
    const double tol = 1.0e-5 * (A1 + A2);
    CHECK(arma::abs(H_nb - H_multi).max() < tol);
}

TEST_CASE("freq_response_mf - Delay-phase removal with spherical delays")
{
    arma::Col<double> freq = {1.0e9, 2.0e9};
    arma::Col<double> freq_new = arma::linspace<arma::Col<double>>(1.0e9, 2.0e9, 8);

    arma::uword n_rx = 2, n_tx = 1, n_path = 1;

    // Different delay per RX antenna
    arma::Cube<double> tau_cube(n_rx, n_tx, n_path);
    tau_cube(0, 0, 0) = 10.0e-9;
    tau_cube(1, 0, 0) = 40.0e-9;

    // Build pure envelopes
    std::vector<arma::cx_cube> cc_env(2, arma::cx_cube(n_rx, n_tx, n_path, arma::fill::ones));
    auto dl = build_spherical_delays(n_rx, n_tx, n_path, 2, tau_cube);

    // Reference: envelope, no removal
    arma::cx_cube H_ref;
    quadriga_lib::freq_response_mf(cc_env, dl, freq, freq_new, H_ref, "dephased");

    // Bake and test
    auto cc_baked = cc_env;
    bake_delay_phase(cc_baked, dl, freq);

    arma::cx_cube H_test;
    quadriga_lib::freq_response_mf(cc_baked, dl, freq, freq_new, H_test);

    CHECK(arma::abs(H_test - H_ref).max() < 1e-6);
}

// Full pipeline: undo → SLERP → re-apply

TEST_CASE("freq_response_mf - Frequency-dependent envelope with baked phase")
{
    arma::Col<double> freq = {1.0e9, 2.0e9, 3.0e9};
    arma::Col<double> freq_new = arma::linspace<arma::Col<double>>(1.0e9, 3.0e9, 64);

    double tau_val = 100.0e-9; // Large delay to stress-test phase undo

    // Envelope amplitude ramps from 1.0 to 3.0 across frequency, phase = 0
    std::vector<arma::cx_cube> cc_env(3, arma::cx_cube(1, 1, 1));
    double env_amps[3] = {1.0, 2.0, 3.0};
    for (int f = 0; f < 3; ++f)
        cc_env[f](0, 0, 0) = env_amps[f];

    arma::Col<double> tau = {tau_val};
    auto dl = build_planar_delays(1, 3, tau);

    // Reference: envelope only
    arma::cx_cube H_ref;
    quadriga_lib::freq_response_mf(cc_env, dl, freq, freq_new, H_ref, "dephased");

    // Bake delay phase (100 ns * 1 GHz = 100 full rotations per input step — very fast)
    auto cc_baked = cc_env;
    bake_delay_phase(cc_baked, dl, freq);

    arma::cx_cube H_test;
    quadriga_lib::freq_response_mf(cc_baked, dl, freq, freq_new, H_test);

    // Verify magnitude and phase match
    for (arma::uword k = 0; k < freq_new.n_elem; ++k)
    {
        double power_ref = std::norm(H_ref(0, 0, k));
        CHECK(std::abs(power_ref - std::norm(H_test(0, 0, k))) / (power_ref + 1e-30) < 1e-6);
        CHECK(std::abs(H_test(0, 0, k) - H_ref(0, 0, k)) < 1e-6);
    }
}

TEST_CASE("freq_response_mf - Output auto-resize")
{
    arma::Col<double> freq = {1.0e9};
    arma::Col<double> freq_new = {1.0e9, 2.0e9, 3.0e9, 4.0e9};

    std::vector<arma::cx_cube> cc(1, arma::cx_cube(2, 3, 1, arma::fill::ones));
    std::vector<arma::Cube<double>> dl(1, arma::cube(1, 1, 1, arma::fill::zeros));

    // Pass uninitialized output cubes (default constructed, size 0x0x0)
    arma::Cube<std::complex<double>> Hc;

    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, Hc, "dephased");

    REQUIRE(Hc.n_rows == 2);
    REQUIRE(Hc.n_cols == 3);
    REQUIRE(Hc.n_slices == 4);
}

TEST_CASE("freq_response_mf - Acoustic scenario large delay")
{
    // Acoustic: speed of sound 343 m/s, 10 m distance → ~29.15 ms delay
    // At 1000 Hz carrier, phase = 2*pi*1000*0.02915 ≈ 183 rad
    double tau_val = 10.0 / 343.0; // ~29.15 ms

    arma::Col<double> freq = {500.0, 1000.0, 2000.0};
    arma::Col<double> freq_new = {500.0, 750.0, 1000.0, 1500.0, 2000.0};

    std::vector<arma::cx_cube> cc(3, arma::cx_cube(1, 1, 1, arma::fill::ones));
    arma::Col<double> tau = {tau_val};
    auto dl = build_planar_delays(1, 3, tau);

    arma::cx_cube H;
    quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H, "dephased");

    // Verify power is unity at all carriers (|H(f)|^2 = 1 for unit envelope)
    for (arma::uword k = 0; k < freq_new.n_elem; ++k)
        CHECK(std::abs(std::norm(H(0, 0, k)) - 1.0) < 1e-6);

    // Verify phase at exact input frequency matches expected value
    // At f=1000 Hz (index 2): phase = -2*pi*1000*tau
    double expected_phase = -6.283185307179586 * 1000.0 * tau_val;
    CHECK(std::abs(H(0, 0, 2) - std::polar(1.0, expected_phase)) < 1e-6);
}

TEST_CASE("freq_response_mf - get_channels_multifreq output with absolute delays")
{
    // Without the flag "dephased", the channels need the flag "absolute": the coefficients of
    // get_channels_* carry the phase of the absolute path length. Reproduction geometry: LOS + one single-bounce path,
    // TX (0,0,2), RX (30,0,1.5), freq 2-3 GHz in 100 MHz steps, freq_new in 1 MHz steps; the truth is
    // get_channels_multifreq evaluated directly at freq_new.
    auto omni = quadriga_lib::generate_antenna<double>("omni", 5.0);
    std::vector<quadriga_lib::arrayant<double>> va = {omni};
    arma::mat fbs(3, 2);
    fbs.col(0) = arma::vec({15.0, 0.0, 1.75}), fbs.col(1) = arma::vec({10.0, 12.0, 2.0});
    arma::vec len = {0.0, 0.0};
    arma::vec fin = arma::regspace<arma::vec>(2.0e9, 0.1e9, 3.0e9), fout = arma::regspace<arma::vec>(2.0e9, 1.0e6, 3.0e9);
    auto mk = [](arma::uword nf, arma::mat &pg, arma::cube &M)
    {
        pg.set_size(2, nf), pg.row(0).fill(1.0), pg.row(1).fill(0.5);
        M.zeros(8, 2, nf), M.tube(0, 0).fill(1.0), M.tube(6, 0).fill(-1.0);
    };
    arma::mat pg, pgo;
    arma::cube M, Mo;
    mk(fin.n_elem, pg, M), mk(fout.n_elem, pgo, Mo);

    std::vector<arma::cube> dl, td;
    std::vector<arma::cx_cube> cc, ct;
    quadriga_lib::get_channels_multifreq<double>(va, va, {0, 0, 2}, {0, 0, 0}, {30, 0, 1.5}, {0, 0, 0}, fbs, fbs, pg, len, M, fin, fin, cc, dl, "absolute");
    quadriga_lib::get_channels_multifreq<double>(va, va, {0, 0, 2}, {0, 0, 0}, {30, 0, 1.5}, {0, 0, 0}, fbs, fbs, pgo, len, Mo, fout, fout, ct, td, "absolute");
    arma::cx_cube h;
    quadriga_lib::freq_response_mf<double>(cc, dl, fin, fout, h);
    REQUIRE(h.n_slices == fout.n_elem);
    double err = 0.0;
    for (arma::uword k = 0; k < fout.n_elem; ++k)
        err = std::max(err, std::abs(h(0, 0, k) - (ct[k](0) + ct[k](1))));
    CHECK(err < 1e-5);
}

TEST_CASE("freq_response_mf - Outputs that alias inputs")
{
    arma::vec freq = {1.0e9, 1.1e9};
    arma::vec freq_new = {1.0e9, 1.05e9};
    std::vector<arma::cx_cube> cc(2);
    std::vector<arma::cube> dl(2);
    for (int f = 0; f < 2; ++f)
    {
        cc[f] = arma::cx_cube(2, 2, 2, arma::fill::randn);
        dl[f] = arma::cube(2, 2, 2, arma::fill::randu) * 1.0e-7;
    }
    arma::cx_cube Hc;
    CHECK_NOTHROW(quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, Hc));

    // An output is an element of an input
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, cc[1]), std::invalid_argument);
    arma::cx_cube dl_view((std::complex<double> *)dl[0].memptr(), 2, 2, 1, false, true);
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, dl_view), std::invalid_argument);

    // An output uses the memory of an input
    arma::cx_cube cc_view(cc[1].memptr(), 2, 2, 2, false, true);
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, cc_view), std::invalid_argument);
}

TEST_CASE("freq_response_mf - Non-finite frequencies throw")
{
    std::vector<arma::cx_cube> cc(2, arma::cx_cube(1, 1, 1, arma::fill::ones));
    std::vector<arma::Cube<double>> dl(2, arma::cube(1, 1, 1, arma::fill::value(1.0e-7)));
    arma::cx_cube Hc;
    for (double v : {arma::datum::nan, arma::datum::inf})
    {
        arma::vec fin = {1.0e9, 2.0e9}, fout = {1.0e9, 1.5e9, 2.0e9};
        fout(1) = v;
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl, fin, fout, Hc), std::invalid_argument);
        fout(1) = 1.5e9, fin(1) = v;
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl, fin, fout, Hc), std::invalid_argument);
        fin = {v, 2.0e9};
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf(cc, dl, fin, fout, Hc), std::invalid_argument);
    }
}

TEST_CASE("freq_response_mf - GENERIC and AVX2 agree, auto is AVX2 if available")
{
    // The kernel reaches fast_sincos and fast_slerp: GENERIC and AVX2 agree to single precision, auto is AVX2 when
    // available, else GENERIC; invalid values throw
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    const arma::vec freq = {3.0e9, 3.1e9, 3.3e9}, freq_new = arma::linspace<arma::vec>(2.95e9, 3.35e9, 21);
    std::vector<arma::cx_cube> cc(3);
    for (arma::uword f = 0; f < 3; ++f)
        cc[f] = arma::randn<arma::cx_cube>(2, 2, 5);
    const arma::cube tau = arma::randu<arma::cube>(2, 2, 5) * 1e-6;
    const auto dl = build_spherical_delays(2, 2, 5, 3, tau);

    arma::cx_cube h_auto, h_gen;
    quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, h_auto);
    quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, h_gen, {}, 1);
    if (avx2)
    {
        arma::cx_cube h_avx;
        quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, h_avx, {}, 2);
        CHECK(arma::abs(h_avx - h_gen).max() < 1e-5 * arma::abs(h_gen).max());
        CHECK(arma::approx_equal(h_avx, h_auto, "absdiff", 0.0));
    }
    else
    {
        CHECK(arma::approx_equal(h_gen, h_auto, "absdiff", 0.0));
        CHECK_THROWS_AS(quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, h_gen, {}, 2), std::invalid_argument);
    }
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, h_gen, {}, 3), std::invalid_argument);
}

TEST_CASE("freq_response_mf - Weak paths scale with their coefficients")
{
    // The frequency response is linear in the coefficients: coefficients of weak paths (path gain far below -100 dB)
    // give the response of the unscaled coefficients times the scale, with both kernels
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    const arma::vec freq = {1.0e9, 2.0e9}, freq_new = {1.2e9, 1.5e9, 1.9e9};
    std::vector<arma::cx_cube> cc(2, arma::cx_cube(1, 1, 2));
    cc[0](0, 0, 0) = {1.0, 0.0}, cc[0](0, 0, 1) = std::polar(0.5, 1.0);
    cc[1](0, 0, 0) = std::polar(0.9, 0.5), cc[1](0, 0, 1) = std::polar(0.4, 2.0);
    const std::vector<arma::cube> dl = build_planar_delays(2, 2, arma::vec{10e-9, 35e-9});
    for (int k : {1, 2})
    {
        if (k == 2 && !avx2)
            continue;
        arma::cx_cube H1;
        quadriga_lib::freq_response_mf(cc, dl, freq, freq_new, H1, {}, k);
        for (double s : {1e-8, 1e-12})
        {
            std::vector<arma::cx_cube> cs = cc;
            for (auto &c : cs)
                c *= s;
            arma::cx_cube Hs;
            quadriga_lib::freq_response_mf(cs, dl, freq, freq_new, Hs, {}, k);
            CHECK(arma::max(arma::abs(arma::vectorise(Hs) / s - arma::vectorise(H1)) / arma::abs(arma::vectorise(H1))) < 1e-5);
        }
    }
}

TEST_CASE("freq_response_mf (vector form) - Equals a loop of freq_response_mf")
{
    // Three snapshots at three input frequencies: different path counts (one without paths), planar and spherical
    // delays, delay entries other than 0 empty; with and without i_snap and the flag "dephased"
    const arma::vec freq = {3.0e9, 3.1e9, 3.3e9}, freq_new = arma::linspace<arma::vec>(2.9e9, 3.4e9, 9);
    std::vector<std::vector<arma::cx_cube>> cc(3); // Complex coefficients, [snapshot][frequency]
    std::vector<std::vector<arma::cube>> dl(3);
    const arma::uword n_paths[] = {4, 0, 2};
    for (size_t s = 0; s < 3; ++s)
    {
        const arma::uword n_path = n_paths[s], d_rows = s == 2 ? 1 : 2, d_cols = s == 2 ? 1 : 3;
        for (size_t f = 0; f < 3; ++f)
            cc[s].push_back(arma::cx_cube(2, 3, n_path, arma::fill::randn));
        dl[s].resize(3);
        dl[s][0] = arma::cube(d_rows, d_cols, n_path, arma::fill::randu) * 1.0e-6;
    }

    for (bool remove_phase : {true, false})
        for (const arma::uvec &i_snap : {arma::uvec{}, arma::uvec{2, 0, 2, 1}})
        {
            std::vector<arma::cx_cube> H(1, arma::cx_cube(1, 1, 1)); // Stale size, resized by the call
            quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, H, qdt_flags({{"dephased", !remove_phase}}), i_snap);
            const arma::uvec snap = i_snap.is_empty() ? arma::uvec{0, 1, 2} : i_snap;
            REQUIRE(H.size() == snap.n_elem);
            for (arma::uword i = 0; i < snap.n_elem; ++i)
            {
                arma::cx_cube h;
                quadriga_lib::freq_response_mf<double>(cc[snap[i]], dl[snap[i]], freq, freq_new, h, qdt_flags({{"dephased", !remove_phase}}));
                CHECK(arma::approx_equal(H[i], h, "absdiff", 0.0));
            }
        }

    // A snapshot error names the input snapshot (also with i_snap) and keeps its type; shared inputs have no prefix
    using Catch::Matchers::StartsWith;
    std::vector<arma::cx_cube> Hc;
    auto bad = cc;
    bad[1].pop_back();
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf<double>(bad, dl, freq, freq_new, Hc), std::invalid_argument);
    const arma::uvec i_21 = {2, 1};
    CHECK_THROWS_WITH(quadriga_lib::freq_response_mf<double>(bad, dl, freq, freq_new, Hc, {}, i_21),
                      StartsWith("Snapshot 1: "));
    bad = cc;
    bad[2][1] = arma::cx_cube(2, 2, 2);
    CHECK_THROWS_WITH(quadriga_lib::freq_response_mf<double>(bad, dl, freq, freq_new, Hc), StartsWith("Snapshot 2: "));
    const arma::uvec past_end = {3};
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, Hc, {}, past_end),
                    std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf<double>(cc, dl, arma::vec{3.1e9, 3.0e9, 3.3e9}, freq_new, Hc),
                    std::invalid_argument);
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, Hc, {}, {}, 3),
                    std::invalid_argument);

    CHECK_THROWS_WITH(quadriga_lib::freq_response_mf<double>(cc, dl, arma::vec{3.1e9, 3.0e9, 3.3e9}, freq_new, Hc),
                      StartsWith("Input 'freq'"));

    // Single precision gives the values of a loop as well
    std::vector<std::vector<arma::cx_fcube>> cc_f(1);
    std::vector<std::vector<arma::fcube>> dl_f(1);
    for (size_t f = 0; f < 3; ++f)
        cc_f[0].push_back(arma::conv_to<arma::cx_fcube>::from(cc[0][f]));
    dl_f[0] = {arma::conv_to<arma::fcube>::from(dl[0][0]), arma::fcube(), arma::fcube()};
    const arma::fvec freq_f = arma::conv_to<arma::fvec>::from(freq), freq_new_f = arma::conv_to<arma::fvec>::from(freq_new);
    std::vector<arma::cx_fcube> H_f;
    arma::cx_fcube h_f;
    quadriga_lib::freq_response_mf<float>(cc_f, dl_f, freq_f, freq_new_f, H_f);
    quadriga_lib::freq_response_mf<float>(cc_f[0], dl_f[0], freq_f, freq_new_f, h_f);
    REQUIRE(H_f.size() == 1);
    CHECK(arma::approx_equal(H_f[0], h_f, "absdiff", 0.0f));

    // An output is an input of a processed snapshot
    CHECK_THROWS_AS(quadriga_lib::freq_response_mf<double>(cc, dl, freq, freq_new, cc[1]), std::invalid_argument);
}
