// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Helpers used by the sources of several sections: errors in parallel regions, output aliasing checks, kernel
// selection, small vector math, portable random numbers, table interpolation, SLERP of complex values, physical
// constants and the ISO 9613-1 air absorption

#ifndef qd_helpers_shared_hpp
#define qd_helpers_shared_hpp

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "qd_omp_threads.hpp"

#if BUILD_WITH_AVX2
#include "quadriga_lib_avx2_functions.hpp"
#endif

// Runs __VA_ARGS__ inside an OpenMP parallel region, which no exception may leave: the first error sets error_flag
// (bool) and error_msg (std::string), both declared before the region; the caller rethrows after the region
#define OMP_SAFE_CALL(error_flag, error_msg, ...)                 \
    try                                                           \
    {                                                             \
        __VA_ARGS__;                                              \
    }                                                             \
    catch (const std::exception &e)                               \
    {                                                             \
        _Pragma("omp critical") if (!(error_flag))                \
        {                                                         \
            (error_msg) = e.what();                               \
            (error_flag) = true;                                  \
        }                                                         \
    }                                                             \
    catch (...)                                                   \
    {                                                             \
        _Pragma("omp critical") if (!(error_flag))                \
        {                                                         \
            (error_msg) = "Unknown exception in parallel region"; \
            (error_flag) = true;                                  \
        }                                                         \
    }

// Runs f(i) for the items i = 0 ... n - 1 of a batch, in parallel if 'parallel' is set (dynamic schedule). With a
// type S other than void, f(i, s) gets a scratch object S &s per thread, reused for its items. An error of an item is
// rethrown after the loop with the prefix "<prefix> <id>: " of the lowest failing item (id = i, or id[i] if given; no prefix
// if 'prefix' is nullptr),
// as std::invalid_argument if it was one, else as std::runtime_error; the serial loop stops at the first error.
// std::exception_ptr is not used: it needs a libstdc++ symbol version that the libstdc++ bundled with older MATLAB
// releases lacks, so the MEX files would not load there.
// Used by:
// - freq_response.cpp
// - get_channels_multifreq.cpp
// - get_channels_tdl.cpp
// - layout_pipeline.cpp
// - mesh_check.cpp
// - qd_helpers_channel.cpp
// - qd_helpers_channel.hpp
// - qd_layout.cpp
// - api_python/qpy_freq_response.cpp
template <typename S = void, typename F>
static inline void qd_batch_loop(size_t n, bool parallel, const char *prefix, F &&f, const arma::uvec *id = nullptr)
{
    using scratch_type = std::conditional_t<std::is_void_v<S>, char, S>;
    const long long n_i = (long long)n;
    long long i_err = n_i;
    bool invalid_arg = false;
    std::string msg;
    auto run = [&](long long i, scratch_type &scratch)
    {
        try
        {
            if constexpr (std::is_void_v<S>)
                (void)scratch, f((size_t)i);
            else
                f((size_t)i, scratch);
        }
        catch (const std::exception &e)
        {
#pragma omp critical
            if (i < i_err)
                i_err = i, invalid_arg = dynamic_cast<const std::invalid_argument *>(&e) != nullptr, msg = e.what();
        }
    };
    if (parallel)
    {
#pragma omp parallel num_threads(qd_omp_threads())
        {
            scratch_type scratch{};
#pragma omp for schedule(dynamic)
            for (long long i = 0; i < n_i; ++i)
                run(i, scratch);
        }
    }
    else // Without a parallel region: its fixed cost (about 1.5 us per call, measured) matters for small batches
    {
        scratch_type scratch{};
        for (long long i = 0; i < n_i && i_err == n_i; ++i)
            run(i, scratch);
    }
    if (i_err == n_i)
        return;
    if (prefix != nullptr)
        msg = std::string(prefix) + " " + std::to_string(id ? (*id)[(arma::uword)i_err] : (arma::uword)i_err) + ": " + msg;
    if (invalid_arg)
        throw std::invalid_argument(msg);
    throw std::runtime_error(msg);
}

// --- Outputs that are the same object as an input, or share memory with one ---
// Outputs are resized and written while inputs are still read, so an output must not alias an input or another
// output. These helpers detect this before anything is written.

template <typename T, typename = void>
struct qd_has_memptr : std::false_type
{
};

template <typename T>
struct qd_has_memptr<T, std::void_t<decltype(std::declval<const T &>().memptr()), decltype(std::declval<const T &>().n_elem)>>
    : std::true_type
{
};

template <typename T, typename = void>
struct qd_has_data : std::false_type
{
};

template <typename T>
struct qd_has_data<T, std::void_t<decltype(std::declval<const T &>().data()), decltype(std::declval<const T &>().size())>>
    : std::true_type
{
};

// Byte range [first, first + n_bytes) of the elements of an Armadillo object (Mat, Col, Row, Cube) or a
// std::vector; n_bytes = 0 for empty objects and for other types
// Used by:
// - qd_helpers_shared.hpp (qd_alias)
template <typename T>
static inline void qd_mem_range(const T &x, std::uintptr_t &first, std::size_t &n_bytes)
{
    first = 0, n_bytes = 0;
    if constexpr (qd_has_memptr<T>::value)
        first = (std::uintptr_t)x.memptr(), n_bytes = (std::size_t)x.n_elem * sizeof(*x.memptr());
    else if constexpr (qd_has_data<T>::value)
        first = (std::uintptr_t)x.data(), n_bytes = (std::size_t)x.size() * sizeof(*x.data());
}

// True if 'a' and 'b' are the same object (compared only when one type converts to the other, e.g. Col and Mat)
// or if their elements share memory; false if one of them is nullptr
// Used by:
// - qd_helpers_shared.hpp (qd_check_alias, qd_check_alias_outputs)
template <typename A, typename B>
static inline bool qd_alias(const A *a, const B *b)
{
    if (a == nullptr || b == nullptr)
        return false;
    if constexpr (std::is_convertible<const A *, const B *>::value)
    {
        if (static_cast<const B *>(a) == b)
            return true;
    }
    else if constexpr (std::is_convertible<const B *, const A *>::value)
    {
        if (static_cast<const A *>(b) == a)
            return true;
    }
    std::uintptr_t a0, b0;
    std::size_t na, nb;
    qd_mem_range(*a, a0, na);
    qd_mem_range(*b, b0, nb);
    return na != 0 && nb != 0 && a0 < b0 + nb && b0 < a0 + na;
}

// Throws std::invalid_argument if output 'out' aliases one of the inputs; nullptr arguments are skipped
// Used by: 48 files, e.g.:
// - acdf.cpp
// - calc_diffraction_gain.cpp
// - calc_rotation_matrix.cpp
// - calc_xpr.cpp
template <typename O, typename... I>
static inline void qd_check_alias(const O *out, const char *name, const I *...inputs)
{
    (void)out; // unused when there are no inputs
    if ((qd_alias(out, inputs) || ...))
        throw std::invalid_argument(std::string("Output '") + name + "' cannot be an input or share memory with one.");
}

// Throws std::invalid_argument if two outputs alias each other; nullptr arguments are skipped
// Used by: 27 files, e.g.:
// - acdf.cpp
// - calc_diffraction_gain.cpp
// - calc_xpr.cpp
// - coord2path.cpp
template <typename A, typename B>
static inline void qd_check_alias_outputs(const A *a, const char *name_a, const B *b, const char *name_b)
{
    if (qd_alias(a, b))
        throw std::invalid_argument(std::string("Outputs '") + name_a + "' and '" + name_b +
                                    "' cannot be the same object or share memory.");
}

// Throws std::invalid_argument if one of the outputs out[0 .. N-1] aliases one of the inputs or another output;
// nullptr arguments are skipped. Example: qd_check_alias_list<arma::mat>({x, y}, {"x", "y"}, in_a, in_b);
// Used by: 15 files, e.g.:
// - fastmath_armadillo.cpp
// - get_channels_irs.cpp
// - get_channels_planar.cpp
// - get_channels_spherical.cpp
template <typename T, std::size_t N, typename... I>
static inline void qd_check_alias_list(const T *const (&out)[N], const char *const (&name)[N], const I *...inputs)
{
    for (std::size_t i = 0; i < N; ++i)
    {
        qd_check_alias(out[i], name[i], inputs...);
        for (std::size_t j = i + 1; j < N; ++j)
            qd_check_alias_outputs(out[i], name[i], out[j], name[j]);
    }
}

// Single position or orientation: checks that it has 3 finite elements ([3, 1] or [1, 3]) and returns its data pointer
// Used by: 13 files, e.g.:
// - combine_irs_coord.cpp
// - coord2path.cpp
// - gbsm_paths2rays.cpp
// - generate_antenna.cpp
template <typename dtype>
static inline const dtype *qd_xyz(const arma::Mat<dtype> &xyz, const char *name)
{
    if (xyz.n_elem != 3ULL)
        throw std::invalid_argument(std::string("Input '") + name + "' must have 3 elements.");
    const dtype *p = xyz.memptr();
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
        throw std::invalid_argument(std::string("Input '") + name + "' must be finite.");
    return p;
}

// Throws std::invalid_argument "Input '<name>' must be finite and >= 0." if one of the n values is NaN, infinite or negative
// Used by: 16 files, e.g.:
// - calc_channel_gain.cpp
// - get_channels_spherical.cpp
// - path_loss.cpp
// - sos_rand.cpp
template <typename dtype>
static inline void qd_check_finite_nonneg(const dtype *x, arma::uword n, const char *name)
{
    for (arma::uword i = 0; i < n; ++i)
        if (!(x[i] >= dtype(0)) || !std::isfinite(x[i]))
            throw std::invalid_argument(std::string("Input '") + name + "' must be finite and >= 0.");
}

// Resolves the kernel selector 'use_kernel' of a function with a GENERIC and an AVX2 kernel whose auto (0) selects AVX2
// when it is available: returns 1 (GENERIC) or 2 (AVX2). Throws std::invalid_argument for values other than 0, 1, 2
// and for 2 when the AVX2 kernel is not available (BUILD_WITH_AVX2 and the CPU check)
// Used by:
// - fastmath_armadillo.cpp (fast_sincos, fast_asin and 5 more)
// - freq_response.cpp (freq_response, freq_response_mf)
// - qd_helpers_arrayant.hpp (qd_interpolate_pattern_kernel)
// - sos_map.cpp (sos_map)
// - sos_val.cpp (sos_val)
static inline int qd_kernel_auto_avx2(int use_kernel)
{
    if (use_kernel < 0 || use_kernel > 2)
        throw std::invalid_argument("Input 'use_kernel' must be 0, 1 or 2.");
#if BUILD_WITH_AVX2
    const bool avx2_available = runtime_AVX2_Check();
#else
    const bool avx2_available = false;
#endif
    if (use_kernel == 2 && !avx2_available)
        throw std::invalid_argument("Input 'use_kernel' cannot be 2 because the AVX2 kernel is not available (compile with BUILD_WITH_AVX2 and run on AVX2-capable CPU).");
    return (use_kernel == 1 || !avx2_available) ? 1 : 2;
}

// Snapshot selection of the batch functions: all n_snap snapshots (0-based) for an empty 'i_snap', else a copy of
// 'i_snap'; an entry >= n_snap throws std::invalid_argument (the message names no index, so that it reads right in
// the 0-based and the 1-based interfaces)
// Used by:
// - freq_response.cpp (freq_response, freq_response_mf)
// - api_mex/freq_response_mf.cpp
// - api_mex/freq_response.cpp
// - api_python/qpy_freq_response.cpp (qd_python_baseband_read)
static inline arma::uvec qd_snapshot_list(const arma::uvec &i_snap, size_t n_snap)
{
    if (i_snap.is_empty())
        return n_snap == 0 ? arma::uvec() : arma::regspace<arma::uvec>(0, (arma::uword)n_snap - 1);
    for (arma::uword i : i_snap)
        if (i >= n_snap)
            throw std::invalid_argument("Input 'i_snap' contains indices outside the range of the " + std::to_string(n_snap) + " snapshots.");
    return i_snap;
}

// Distance between the points O and D
// Used by: 14 files, e.g.:
// - calc_diffraction_gain.cpp
// - calc_xpr.cpp
// - get_channels_irs.cpp
// - get_channels_multifreq.cpp
template <typename dtype>
static inline dtype qd_calc_length(dtype Ox, dtype Oy, dtype Oz, dtype Dx, dtype Dy, dtype Dz)
{
    dtype a = Dx - Ox;
    dtype b = a * a;
    a = Dy - Oy, b += a * a;
    a = Dz - Oz, b += a * a;
    return std::sqrt(b);
}

// Rotation matrices from Euler angles [bank, tilt, heading] in rad
// Used by:
// - calc_rotation_matrix.cpp (calc_rotation_matrix)
// - generate_antenna.cpp (qd_irs_end)
// - generate_track.cpp (euler_to_rot)
// - qd_helpers_arrayant.cpp (qd_interpolate_pattern_dispatch)
// - qd_helpers_channel.cpp (qd_ll_beam_mask)
// - qd_helpers_shared.hpp (qd_rotate_inplace)
template <typename dtype>
static inline void qd_rotation_matrix(const dtype *euler_angles_3xN, // Euler angles in rad, [3, N]
                                      dtype *rotation_matrix_9xN,    // Output: rotation matrices, column-major, [9, N]
                                      size_t N = 1,                  // Number of orientations
                                      bool transposeR = false)       // Returns the transpose of R
{
    for (size_t i = 0; i < 3 * N; i += 3)
    {
        const dtype *O = &euler_angles_3xN[i];
        dtype *R = &rotation_matrix_9xN[3 * i];

        double cc = (double)O[0], sc = std::sin(cc);
        double cb = (double)O[1], sb = std::sin(cb);
        double ca = (double)O[2], sa = std::sin(ca);
        ca = std::cos(ca), cb = std::cos(cb), cc = std::cos(cc);

        if (transposeR)
        {
            R[0] = dtype(ca * cb);
            R[1] = dtype(ca * sb * sc - sa * cc);
            R[2] = dtype(ca * sb * cc + sa * sc);
            R[3] = dtype(sa * cb);
            R[4] = dtype(sa * sb * sc + ca * cc);
            R[5] = dtype(sa * sb * cc - ca * sc);
            R[6] = dtype(-sb);
            R[7] = dtype(cb * sc);
            R[8] = dtype(cb * cc);
        }
        else
        {
            R[0] = dtype(ca * cb);
            R[1] = dtype(sa * cb);
            R[2] = dtype(-sb);
            R[3] = dtype(ca * sb * sc - sa * cc);
            R[4] = dtype(sa * sb * sc + ca * cc);
            R[5] = dtype(cb * sc);
            R[6] = dtype(ca * sb * cc + sa * sc);
            R[7] = dtype(sa * sb * cc - ca * sc);
            R[8] = dtype(cb * cc);
        }
    }
}

// Rotates N points in place by the Euler angles (rad); data3xN is [3, N], or [N, 3] if 'transpose'
// Used by:
// - point_inside_mesh.cpp (point_inside_mesh)
// - qd_helpers_channel.hpp (qd_channels_spherical_geometry)
template <typename dtype>
static inline void qd_rotate_inplace(dtype bank, dtype tilt, dtype heading, dtype *data3xN, size_t N, bool transpose = false)
{

    double O[3] = {bank, tilt, heading};
    double R[9];
    qd_rotation_matrix(O, R);

    for (size_t i = 0; i < N; ++i)
    {
        size_t ix = transpose ? i : 3 * i;
        size_t iy = transpose ? N + i : 3 * i + 1;
        size_t iz = transpose ? 2 * N + i : 3 * i + 2;

        double xx = (double)data3xN[ix];
        double yy = (double)data3xN[iy];
        double zz = (double)data3xN[iz];

        double a = R[0] * xx + R[3] * yy + R[6] * zz;
        double b = R[1] * xx + R[4] * yy + R[7] * zz;
        double c = R[2] * xx + R[5] * yy + R[8] * zz;

        data3xN[ix] = (dtype)a;
        data3xN[iy] = (dtype)b;
        data3xN[iz] = (dtype)c;
    }
}

// ---- Portable random numbers ----
// The draws are computed from the raw output of std::mt19937_64, whose sequence the C++ standard fixes. No
// distribution class of the standard library is used, as their algorithms differ between platforms, so a seed gives
// the same values on all platforms (up to the rounding of log and cos).

// Random number generator: a seed >= 0 gives the same stream on all platforms, -1 seeds from the system random device
// Used by:
// - generate_layout.cpp
// - generate_track.cpp
// - get_channels_tdl.cpp
// - gbsm_phases.cpp
// - qd_helpers_channel.cpp
// - qd_helpers_sos.cpp
// - qd_layout.cpp
// - sos_acf_estimate.cpp
// - sos_generate.cpp
// - sos_init.cpp
static inline std::mt19937_64 qd_rng(arma::sword seed)
{
    std::mt19937_64 rng;
    if (seed >= 0)
        rng.seed((unsigned long long)seed);
    else
    {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd(), rd(), rd(), rd(), rd()};
        rng.seed(seq);
    }
    return rng;
}

// Uniform random number in [0, 1) from the upper 53 bits of the generator output
// Used by:
// - generate_layout.cpp
// - generate_track.cpp
// - get_channels_ieee_indoor.cpp
// - get_channels_tdl.cpp
// - ieee_channel_model_functions.hpp
// - gbsm_phases.cpp
// - qd_helpers_channel.cpp
// - qd_helpers_shared.hpp
// - qd_helpers_sos.cpp
// - sos_acf_estimate.cpp
// - sos_generate.cpp
// - sos_init.cpp
static inline double qd_rng_uniform(std::mt19937_64 &rng)
{
    return (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
}

// Seed of a derived random stream: SplitMix64( SplitMix64(seed) xor tag ), upper 63 bits; -1 (system random device)
// passes on
// Used by:
// - gbsm_phases.cpp (the "cluster" and "ray" sets)
// - get_channels_ieee_indoor.cpp (one stream per link)
// - sos_init.cpp (the rotation)
static inline arma::sword qd_derive_seed(arma::sword seed, unsigned long long tag)
{
    if (seed == -1)
        return -1;
    auto splitmix64 = [](unsigned long long x)
    {
        unsigned long long z = x + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    return (arma::sword)(splitmix64(splitmix64((unsigned long long)seed) ^ tag) >> 1);
}

// Standard normal random number from two uniform draws (Box-Muller, cosine branch)
// Used by:
// - generate_track.cpp (street_points)
// - get_channels_ieee_indoor.cpp (get_channels_ieee_indoor)
static inline double qd_rng_normal(std::mt19937_64 &rng)
{
    const double u1 = 1.0 - qd_rng_uniform(rng); // (0, 1], avoids log(0)
    const double u2 = qd_rng_uniform(rng);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// Shuffles x[0 .. n-1] in place (Fisher-Yates, from the last element down), one uniform draw per element after the
// first
// Used by:
// - get_channels_ieee_indoor.cpp (get_channels_ieee_indoor)
// - qd_helpers_channel.cpp (qd_link_level_cdl)
template <typename T>
static inline void qd_rng_shuffle(std::mt19937_64 &rng, T *x, size_t n)
{
    for (size_t i = n; i > 1; --i)
    {
        const size_t j = std::min((size_t)(qd_rng_uniform(rng) * (double)i), i - 1); // 0 ... i-1
        std::swap(x[i - 1], x[j]);
    }
}

// Linear interpolation of a table y(x) at x0 (e.g. an ACF table y = acf at the distances x = dist), the last value
// is used beyond the last sample point and the first value below the first sample point; 'x' must increase strictly
// Used by:
// - los_probability.cpp (los_probability)
// - path_loss.cpp (path_loss)
// - sos_acf_interp.cpp (sos_acf_interp)
// - ssf_clusters.cpp (qd_ssf_tr)
static inline double qd_interp_linear(const double *y, const double *x, size_t n, double x0)
{
    if (x0 >= x[n - 1])
        return y[n - 1];
    if (x0 <= x[0])
        return y[0];
    size_t lo = 0, hi = n - 1;
    while (hi - lo > 1)
    {
        size_t mid = (lo + hi) / 2;
        if (x[mid] <= x0)
            lo = mid;
        else
            hi = mid;
    }
    double w = (x0 - x[lo]) / (x[hi] - x[lo]);
    return y[lo] + w * (y[hi] - y[lo]);
}

// Spherical interpolation X between the complex values A (w = 0) and B (w = 1): the phase is interpolated on the
// unit circle and the amplitude linearly; near-opposite phases fall back to linear interpolation. An amplitude below
// epsilon times the larger one has no usable phase (linear interpolation); the limit is relative, so the result scales
// with the inputs. Only amplitudes whose squares underflow (below about 1e-19 in float) count as zero.
// Used by:
// - apply_port_weights.cpp (apply_port_weights)
// - get_channels_multifreq.cpp (qd_interpolate_complex_matrix, get_channels_multifreq)
// - interpolate_pattern.cpp (interpolate_pattern)
template <typename dtype>
static inline void qd_slerp_complex(dtype Ar, dtype Ai, dtype Br, dtype Bi, dtype w, dtype &Xr, dtype &Xi)
{
    constexpr dtype one = dtype(1.0), zero = dtype(0.0), neg_one = dtype(-1.0);
    const dtype R0 = std::numeric_limits<dtype>::epsilon() * std::numeric_limits<dtype>::epsilon() * std::numeric_limits<dtype>::epsilon();
    const dtype R1 = std::numeric_limits<dtype>::epsilon();
    const dtype R_min = std::sqrt(std::numeric_limits<dtype>::min()); // Smallest amplitude whose square is normal
    constexpr dtype tL = dtype(-0.999), tS = dtype(-0.99), dT = one / (tS - tL);

    dtype wB = w, wA = one - w;
    dtype ampA = std::sqrt(Ar * Ar + Ai * Ai);
    dtype ampB = std::sqrt(Br * Br + Bi * Bi);

    const dtype R_tiny = std::max(R1 * std::max(ampA, ampB), R_min);
    const bool tinyA = ampA < R_tiny;
    const bool tinyB = ampB < R_tiny;

    if (tinyA && tinyB)
    {
        Xr = zero;
        Xi = zero;
        return;
    }

    dtype gAr = tinyA ? zero : Ar / ampA;
    dtype gAi = tinyA ? zero : Ai / ampA;
    dtype gBr = tinyB ? zero : Br / ampB;
    dtype gBi = tinyB ? zero : Bi / ampB;
    dtype cPhase = (tinyA || tinyB) ? neg_one : gAr * gBr + gAi * gBi;
    bool linear_int = !(cPhase >= tS); // NaN takes the linear branch and passes through

    dtype fXr = zero, fXi = zero;
    if (linear_int)
        fXr = wA * Ar + wB * Br, fXi = wA * Ai + wB * Bi;

    if (cPhase > tL)
    {
        dtype Phase = (cPhase >= one) ? R0 : std::acos(cPhase) + R0;
        dtype sPhase = one / std::sin(Phase);
        dtype wp = std::sin(wB * Phase) * sPhase;
        dtype wn = std::sin(wA * Phase) * sPhase;
        dtype gXr = wn * gAr + wp * gBr;
        dtype gXi = wn * gAi + wp * gBi;
        dtype ampX = wA * ampA + wB * ampB;

        if (linear_int) // Transition zone: blend spherical and linear
        {
            dtype m = (tS - cPhase) * dT, n = one - m;
            fXr = n * gXr * ampX + m * fXr;
            fXi = n * gXi * ampX + m * fXi;
        }
        else
            fXr = gXr * ampX, fXi = gXi * ampX;
    }
    Xr = fXr;
    Xi = fXi;
}

template <typename dtype>
static inline std::complex<dtype> qd_slerp_complex(std::complex<dtype> A, std::complex<dtype> B, dtype w)
{
    dtype Xr, Xi;
    qd_slerp_complex(A.real(), A.imag(), B.real(), B.imag(), w, Xr, Xi);
    return {Xr, Xi};
}

// Complex product with plain real arithmetic: std::complex operator* adds a NaN check with a library fallback (__mulsc3)
// Used by:
// - calc_eigenvalues.cpp
// - freq_response.cpp
// - gbsm_channel.cpp
// - get_channels_irs.cpp
// - get_channels_multifreq.cpp
// - get_channels_tdl.cpp
// - qd_helpers_channel.hpp
// - qd_helpers_shared.hpp
template <typename dtype>
static inline std::complex<dtype> qd_cmul(std::complex<dtype> a, std::complex<dtype> b)
{
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

// ---- Hermitian eigenvalues and roots ----

// Cyclic Jacobi method for the eigenvalues of the Hermitian positive semidefinite matrix A [n, n] with the given
// (finite) trace (Golub and Van Loan, Matrix Computations). They replace the diagonal of A, in no particular order.
// If V is given, it is set to the eigenvectors [n, n]: A_in = V diag(A_out) V^H, column i belongs to A_out(i, i).
// - Elements up to eps * trace / n are not rotated. The largest eigenvalue is at least trace / n, so the elements left
//   change an eigenvalue by at most n * eps times the largest one. The threshold is at least the smallest normal double
//   (rotations of subnormal elements may not converge), which can add n times that double to the error
// - The limit of 50 sweeps ensures that the function returns; probes with n up to 512 needed at most 29
// Used by:
// - calc_eigenvalues.cpp (calc_eigenvalues)
// - qd_helpers_shared.hpp (qd_hermitian_root)
static inline void qd_jacobi_eigenvalues(arma::cx_mat &A, double trace, arma::cx_mat *V = nullptr)
{
    const arma::uword n = A.n_rows;
    const double tol = std::max(std::numeric_limits<double>::epsilon() * trace / (double)n, std::numeric_limits<double>::min());
    if (V != nullptr)
        V->eye(n, n);
    bool rotated = true;
    for (int sweep = 0; sweep < 50 && rotated; ++sweep)
    {
        rotated = false;
        for (arma::uword q = 1; q < n; ++q)
            for (arma::uword p = 0; p < q; ++p)
            {
                std::complex<double> *a_p = A.colptr(p), *a_q = A.colptr(q);
                const double g = std::abs(a_q[p]);
                if (g <= tol)
                    continue;
                rotated = true;

                // Rotation J that makes A(p, q) zero, A = J^H A J: its phase (w), then a real rotation (c, s);
                // column p of J is (c, -s w) and column q is (s, c w) in the rows p and q
                const std::complex<double> w = std::conj(a_q[p]) / g;
                const double app = a_p[p].real(), aqq = a_q[q].real(), theta = (aqq - app) / (2.0 * g);
                const double t = (theta < 0.0 ? -1.0 : 1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (arma::uword k = 0; k < n; ++k)
                    if (k != p && k != q)
                    {
                        const std::complex<double> x = a_p[k], y = qd_cmul(a_q[k], w);
                        a_p[k] = c * x - s * y;
                        a_q[k] = s * x + c * y;
                        A.at(p, k) = std::conj(a_p[k]);
                        A.at(q, k) = std::conj(a_q[k]);
                    }
                a_p[p] = app - t * g;
                a_q[q] = aqq + t * g;
                a_p[q] = a_q[p] = 0.0;
                if (V != nullptr) // V = V J
                {
                    std::complex<double> *v_p = V->colptr(p), *v_q = V->colptr(q);
                    for (arma::uword k = 0; k < n; ++k)
                    {
                        const std::complex<double> x = v_p[k], y = qd_cmul(v_q[k], w);
                        v_p[k] = c * x - s * y;
                        v_q[k] = s * x + c * y;
                    }
                }
            }
    }
}

// Hermitian root L of a Hermitian positive semidefinite matrix R [n, n] (column-major): L = L^H and L L^H = R, from the
// eigenvalue decomposition (R + R^H) / 2 = V D V^H as L = V sqrt(D) V^H. Unlike V sqrt(D), it depends continuously on R,
// also when eigenvalues are equal. Throws std::invalid_argument, with 'input' (e.g. "Input 'corr'") at the start of the
// message, unless R is finite and Hermitian within 1e-6 times its largest diagonal value d_max, d_max > 0 (also 0 with
// 'may_be_zero') and no eigenvalue is below -1e-3 d_max. Negative eigenvalues above that, e.g. of matrices rounded to 4
// digits, are set to 0. For valid R, L L^H matches (R + R^H) / 2 within about n eps d_max. The decomposition works on
// R / d_max, so that the threshold of the Jacobi method does not depend on the scale of R
// Used by:
// - get_channels_tdl.cpp (get_channels_tdl)
static inline arma::cx_mat qd_hermitian_root(const std::complex<double> *R, arma::uword n, const std::string &input,
                                             bool may_be_zero = false)
{
    double d_max = -std::numeric_limits<double>::infinity(), trace = 0.0;
    for (arma::uword i = 0; i < n * n; ++i)
        if (!std::isfinite(R[i].real()) || !std::isfinite(R[i].imag()))
            throw std::invalid_argument(input + " must hold finite values.");
    for (arma::uword i = 0; i < n; ++i)
        d_max = std::max(d_max, R[i * n + i].real()), trace += R[i * n + i].real();
    if (!(d_max > 0.0 || (may_be_zero && d_max == 0.0)))
        throw std::invalid_argument(input + " must have a positive diagonal value.");
    const std::string not_psd = input + " must be positive semidefinite: an eigenvalue is below -1e-3 times its largest diagonal value.";
    if (d_max == 0.0) // A positive semidefinite matrix with a zero diagonal is zero
    {
        for (arma::uword i = 0; i < n * n; ++i)
            if (R[i] != 0.0)
                throw std::invalid_argument(not_psd);
        return arma::cx_mat(n, n, arma::fill::zeros);
    }

    arma::cx_mat A(n, n, arma::fill::none), V;
    for (arma::uword b = 0; b < n; ++b)
        for (arma::uword a = 0; a < n; ++a)
        {
            const std::complex<double> x = R[b * n + a], y = std::conj(R[a * n + b]);
            if (std::abs(x - y) > 1e-6 * d_max)
                throw std::invalid_argument(input + " must be Hermitian within 1e-6 times its largest diagonal value.");
            A.at(a, b) = 0.5 * (x + y) / d_max;
        }
    qd_jacobi_eigenvalues(A, std::max(trace / d_max, 1.0), &V);

    arma::cx_mat W = V, L(n, n, arma::fill::zeros); // W = V sqrt(D)
    for (arma::uword k = 0; k < n; ++k)
    {
        const double d = A.at(k, k).real();
        if (d < -1e-3)
            throw std::invalid_argument(not_psd);
        W.col(k) *= std::sqrt(std::max(d, 0.0) * d_max);
    }
    for (arma::uword b = 0; b < n; ++b) // L = W V^H
        for (arma::uword k = 0; k < n; ++k)
        {
            const std::complex<double> v = std::conj(V.at(b, k));
            const std::complex<double> *w = W.colptr(k);
            std::complex<double> *l = L.colptr(b);
            for (arma::uword a = 0; a < n; ++a)
                l[a] += qd_cmul(w[a], v);
        }
    return L;
}

// ---- Physical constants and air absorption ----

// Speed of sound in air [m/s], the one value used for acoustics throughout the library
static constexpr double qd_speed_of_sound = 343.0;

// Speed of light in vacuum [m/s]
static constexpr double qd_speed_of_light = 299792458.0;

// Scalar (acoustic) mode maps an acoustic frequency onto an EM-equivalent frequency such that
// c_light / f_eq equals the acoustic wavelength. The public functions take the acoustic frequency
// and convert once at their entry; the material model works in EM-equivalent units.
//   f_eq = f_acoustic * qd_acoustic_freq_scale
static constexpr double qd_acoustic_freq_scale = qd_speed_of_light / qd_speed_of_sound;

// Atmospheric absorption coefficient alpha(f) in dB/m according to ISO 9613-1.
// Defaults: T = 20 degrees Celsius, RH = 50 %, p = 1 atm (indoor sea-level).
// Input frequency is given in Hertz.
// Used by:
// - calc_diffraction_gain.cpp (calc_diffraction_gain)
// - qd_channel_qrt.cpp (qd_qrt_file_read_impl)
static inline double qd_iso9613_alpha(double f_Hz,
                                      double T_celsius = 20.0,
                                      double RH_percent = 50.0,
                                      double p_kPa = 101.325)
{
    constexpr double T0 = 293.15;   // Reference temperature [K]
    constexpr double T01 = 273.16;  // Triple-point isotherm [K]
    constexpr double p_r = 101.325; // Reference pressure [kPa]

    const double T = T_celsius + 273.15; // Absolute temperature [K]

    // Saturation vapor pressure ratio and molar concentration of water vapor [%]
    const double C = -6.8346 * std::pow(T01 / T, 1.261) + 4.6151;
    const double psat = std::pow(10.0, C);
    const double h = RH_percent * psat / (p_kPa / p_r);

    // Relaxation frequencies for O2 and N2 [Hz]
    const double pa_pr = p_kPa / p_r;
    const double T_T0 = T / T0;
    const double f_rO = pa_pr * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    const double f_rN = pa_pr * std::pow(T_T0, -0.5) * (9.0 + 280.0 * h * std::exp(-4.170 * (std::pow(T_T0, -1.0 / 3.0) - 1.0)));

    // Absorption coefficient [dB/m]
    const double f2 = f_Hz * f_Hz;
    const double classical = 1.84e-11 / pa_pr * std::sqrt(T_T0);
    const double rot_O = 0.01275 * std::exp(-2239.1 / T) / (f_rO + f2 / f_rO);
    const double rot_N = 0.1068 * std::exp(-3352.0 / T) / (f_rN + f2 / f_rN);

    return 8.686 * f2 * (classical + std::pow(T_T0, -2.5) * (rot_O + rot_N));
}

// Gain at 1 m distance in dB, i.e. the path-loss reference excluding the 20*log10(d) spreading term.
// EM mode: FSPL reference, -32.45 - 20*log10(f_GHz). Scalar (acoustic) mode: pure 1/r spreading, 0 dB.
// Input frequency is given in Hertz.
// Used by:
// - calc_diffraction_gain.cpp (calc_diffraction_gain)
// - qd_channel_qrt.cpp (qd_qrt_file_read_impl, qrt_paths_from_scatterers)
static inline double qd_gain_at_1m(double f_Hz, bool scalar_mode)
{
    return scalar_mode ? 0.0 : (-32.45 - 20.0 * std::log10(f_Hz * 1.0e-9));
}

#endif
