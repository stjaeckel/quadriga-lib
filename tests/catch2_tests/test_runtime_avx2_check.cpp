// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// quadriga_lib_has_AVX2 and the internal runtime_AVX2_Check agree with the CPU features reported by the GCC/clang
// builtins and give the same answer from many threads. The AVX2 kernels themselves are tested in their own suites.
// The automatic kernel choice of the antenna interpolation takes AVX2 where it is available.

#include <catch2/catch_test_macros.hpp>
#include "quadriga_lib.hpp"
#include "qd_helpers_arrayant.hpp"

#include <climits>
#include <stdexcept>

#ifdef BUILD_WITH_AVX2
bool runtime_AVX2_Check(); // src/runtime_AVX2_Check_avx2.cpp
#endif

TEST_CASE("quadriga_lib_has_AVX2 - agrees with the CPU features")
{
    // The AVX2 kernels need AVX2, FMA and an OS that saves the YMM state; the check tests all of them, so it returns
    // false (instead of faulting in the FMA test kernel) on a CPU or VM without one of them
#ifdef BUILD_WITH_AVX2
#if defined(__GNUC__)
    __builtin_cpu_init();
    const bool cpu = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    const bool cpu = runtime_AVX2_Check();
#endif
    CHECK(runtime_AVX2_Check() == cpu);
    CHECK(runtime_AVX2_Check() == cpu); // cached result
    CHECK(quadriga_lib::quadriga_lib_has_AVX2() == cpu);
#else
    CHECK(!quadriga_lib::quadriga_lib_has_AVX2());
#endif

    // Concurrent calls from several threads return the same value as a call from one thread
    const bool expected = quadriga_lib::quadriga_lib_has_AVX2();
    int n_differ = 0;
#pragma omp parallel for reduction(+ : n_differ)
    for (int i = 0; i < 256; ++i)
        n_differ += (quadriga_lib::quadriga_lib_has_AVX2() != expected) ? 1 : 0;
    CHECK(n_differ == 0);
}

TEST_CASE("quadriga_lib_has_CUDA - same value from many threads")
{
    // Concurrent calls from several threads return the same value as a call from one thread
    const bool expected = quadriga_lib::quadriga_lib_has_CUDA();
    int n_differ = 0;
#pragma omp parallel for reduction(+ : n_differ)
    for (int i = 0; i < 64; ++i)
        n_differ += (quadriga_lib::quadriga_lib_has_CUDA() != expected) ? 1 : 0;
    CHECK(n_differ == 0);
}

TEST_CASE("qd_interpolate_pattern_kernel - auto takes AVX2 where available and GENERIC for oversized patterns")
{
    const bool avx2 = quadriga_lib::quadriga_lib_has_AVX2();
    const unsigned long long too_large = (unsigned long long)INT_MAX / 2ULL + 1ULL;
    CHECK(qd_interpolate_pattern_kernel(0, 1000ULL) == (avx2 ? 2 : 1));
    CHECK(qd_interpolate_pattern_kernel(0, (unsigned long long)INT_MAX / 2ULL) == (avx2 ? 2 : 1));
    CHECK(qd_interpolate_pattern_kernel(0, too_large) == 1); // int32 gather offsets of the AVX2 kernel
    CHECK(qd_interpolate_pattern_kernel(1, 1000ULL) == 1);
    if (avx2)
        CHECK_THROWS_AS(qd_interpolate_pattern_kernel(2, too_large), std::invalid_argument);
}
