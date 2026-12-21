// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <immintrin.h>
#include <cstring>
#include "fastmath_avx2.h"
#include "quadriga_lib_avx2_functions.hpp"

// Jones product for 8 TX-RX links: complex MIMO coefficient from the interpolated antenna patterns and the 2x2
// polarization transfer matrix
//
//   c = Vr * M_VV * Vt  +  Hr * M_HV * Vt  +  Vr * M_VH * Ht  +  Hr * M_HH * Ht
//
// Each term is a complex triple product Re/Im{Rx * M * Tx}, factored as:
//   U = Rx_re*M_re - Rx_im*M_im
//   V = Rx_re*M_im + Rx_im*M_re
//   re += U*Tx_re - V*Tx_im
//   im += V*Tx_re + U*Tx_im
//
// This factorization needs 10 mul + 22 FMA for all four terms.
static inline void jones_product_8(__m256 Vrr, __m256 Vri, __m256 Hrr, __m256 Hri,
                                   __m256 Vtr, __m256 Vti, __m256 Htr, __m256 Hti,
                                   __m256 M0, __m256 M1, __m256 M2, __m256 M3,
                                   __m256 M4, __m256 M5, __m256 M6, __m256 M7,
                                   __m256 *__restrict re_out, __m256 *__restrict im_out)
{
    __m256 Q, T, U, V;

    // ---- VV component: Vr * M_VV * Vt ----
    Q = _mm256_mul_ps(Vri, M1);      // Vri * Im_VV
    T = _mm256_mul_ps(Vri, M0);      // Vri * Re_VV
    U = _mm256_fmsub_ps(Vrr, M0, Q); // Vrr*Re_VV - Vri*Im_VV
    V = _mm256_fmadd_ps(Vrr, M1, T); // Vrr*Im_VV + Vri*Re_VV

    __m256 re = _mm256_mul_ps(U, Vtr); // U * Vtr
    re = _mm256_fnmadd_ps(V, Vti, re); // - V * Vti
    __m256 im = _mm256_mul_ps(V, Vtr); // V * Vtr
    im = _mm256_fmadd_ps(U, Vti, im);  // + U * Vti

    // ---- HV component: Hr * M_HV * Vt ----
    Q = _mm256_mul_ps(Hri, M3);
    T = _mm256_mul_ps(Hri, M2);
    U = _mm256_fmsub_ps(Hrr, M2, Q);
    V = _mm256_fmadd_ps(Hrr, M3, T);

    re = _mm256_fmadd_ps(U, Vtr, re);
    re = _mm256_fnmadd_ps(V, Vti, re);
    im = _mm256_fmadd_ps(V, Vtr, im);
    im = _mm256_fmadd_ps(U, Vti, im);

    // ---- VH component: Vr * M_VH * Ht ----
    Q = _mm256_mul_ps(Vri, M5);
    T = _mm256_mul_ps(Vri, M4);
    U = _mm256_fmsub_ps(Vrr, M4, Q);
    V = _mm256_fmadd_ps(Vrr, M5, T);

    re = _mm256_fmadd_ps(U, Htr, re);
    re = _mm256_fnmadd_ps(V, Hti, re);
    im = _mm256_fmadd_ps(V, Htr, im);
    im = _mm256_fmadd_ps(U, Hti, im);

    // ---- HH component: Hr * M_HH * Ht ----
    Q = _mm256_mul_ps(Hri, M7);
    T = _mm256_mul_ps(Hri, M6);
    U = _mm256_fmsub_ps(Hrr, M6, Q);
    V = _mm256_fmadd_ps(Hrr, M7, T);

    re = _mm256_fmadd_ps(U, Htr, re);
    re = _mm256_fnmadd_ps(V, Hti, re);
    im = _mm256_fmadd_ps(V, Htr, im);
    im = _mm256_fmadd_ps(U, Hti, im);

    *re_out = re;
    *im_out = im;
}

// Phase rotation of 8 links: coeff = (re*cp + im*sp, im*cp - re*sp) * amplitude
static inline void phase_rotate_8(__m256 re, __m256 im, __m256 sp, __m256 cp, __m256 amp,
                                  __m256 *__restrict out_re, __m256 *__restrict out_im)
{
    __m256 cr = _mm256_fmadd_ps(re, cp, _mm256_mul_ps(im, sp));
    __m256 ci = _mm256_fmsub_ps(im, cp, _mm256_mul_ps(re, sp));
    *out_re = _mm256_mul_ps(cr, amp);
    *out_im = _mm256_mul_ps(ci, amp);
}

// Load 8 interleaved complex values (16 floats or doubles) as real and imaginary part vectors in float
// a0 = [r0 i0 r1 i1 | r2 i2 r3 i3], a1 = [r4 .. | r6 ..]: the shuffles give r0 r1 r4 r5 | r2 r3 r6 r7, the permute r0 .. r7
static inline void split_cx8(__m256 a0, __m256 a1, __m256 *re, __m256 *im)
{
    const __m256 r = _mm256_shuffle_ps(a0, a1, _MM_SHUFFLE(2, 0, 2, 0)), i = _mm256_shuffle_ps(a0, a1, _MM_SHUFFLE(3, 1, 3, 1));
    *re = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(r), 0xD8));
    *im = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(i), 0xD8));
}
static inline void load_cx8(const float *p, __m256 *re, __m256 *im)
{
    split_cx8(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8), re, im);
}
static inline void load_cx8(const double *p, __m256 *re, __m256 *im)
{
    split_cx8(_mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(p + 4)), _mm256_cvtpd_ps(_mm256_loadu_pd(p))),
              _mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(p + 12)), _mm256_cvtpd_ps(_mm256_loadu_pd(p + 8))), re, im);
}

// Store the real and imaginary part vectors as 8 interleaved complex values (16 floats or doubles)
static inline void store_cx8(float *p, __m256 re, __m256 im)
{
    const __m256 lo = _mm256_unpacklo_ps(re, im), hi = _mm256_unpackhi_ps(re, im); // [r0 i0 r1 i1 | r4 i4 r5 i5], [r2 .. | r6 ..]
    _mm256_storeu_ps(p, _mm256_permute2f128_ps(lo, hi, 0x20));                     // r0 i0 r1 i1 r2 i2 r3 i3
    _mm256_storeu_ps(p + 8, _mm256_permute2f128_ps(lo, hi, 0x31));                 // r4 i4 r5 i5 r6 i6 r7 i7
}
static inline void store_cx8(double *p, __m256 re, __m256 im)
{
    const __m256 lo = _mm256_unpacklo_ps(re, im), hi = _mm256_unpackhi_ps(re, im); // [r0 i0 r1 i1 | r4 i4 r5 i5], [r2 .. | r6 ..]
    _mm256_storeu_pd(p, _mm256_cvtps_pd(_mm256_castps256_ps128(lo)));                // r0 i0 r1 i1
    _mm256_storeu_pd(p + 4, _mm256_cvtps_pd(_mm256_castps256_ps128(hi)));            // r2 i2 r3 i3
    _mm256_storeu_pd(p + 8, _mm256_cvtps_pd(_mm256_extractf128_ps(lo, 1)));          // r4 i4 r5 i5
    _mm256_storeu_pd(p + 12, _mm256_cvtps_pd(_mm256_extractf128_ps(hi, 1)));         // r6 i6 r7 i7
}

// The Jones product runs in 8-wide float for float and double. The path lengths of double stay in double for the
// fmod, and _fm256_sincos256_pd reduces the phase in double before evaluating the polynomial in float, so the phase
// keeps double-precision accuracy; float uses the float range reduction (fmod keeps the phase small).
template <typename dtype>
void qd_coeff_combine_avx2(const std::complex<dtype> *__restrict pVr, const std::complex<dtype> *__restrict pHr,
                           const std::complex<dtype> *__restrict pVt, const std::complex<dtype> *__restrict pHt,
                           const dtype *__restrict pM, const dtype *__restrict p_delays,
                           dtype wave_number, dtype wavelength, dtype path_amplitude,
                           std::complex<dtype> *__restrict p_coeff, size_t n_links)
{
    // Broadcast polarization transfer matrix
    const __m256 M0 = _mm256_set1_ps((float)pM[0]), M1 = _mm256_set1_ps((float)pM[1]);
    const __m256 M2 = _mm256_set1_ps((float)pM[2]), M3 = _mm256_set1_ps((float)pM[3]);
    const __m256 M4 = _mm256_set1_ps((float)pM[4]), M5 = _mm256_set1_ps((float)pM[5]);
    const __m256 M6 = _mm256_set1_ps((float)pM[6]), M7 = _mm256_set1_ps((float)pM[7]);
    const __m256 vAmp = _mm256_set1_ps((float)path_amplitude);

    // 8 links: patterns, path lengths, output
    auto block = [&](const std::complex<dtype> *vr, const std::complex<dtype> *hr, const std::complex<dtype> *vt,
                     const std::complex<dtype> *ht, const dtype *dl, std::complex<dtype> *out)
    {
        __m256 Vrr, Vri, Hrr, Hri, Vtr, Vti, Htr, Hti;
        load_cx8((const dtype *)vr, &Vrr, &Vri), load_cx8((const dtype *)hr, &Hrr, &Hri);
        load_cx8((const dtype *)vt, &Vtr, &Vti), load_cx8((const dtype *)ht, &Htr, &Hti);

        __m256 re, im;
        jones_product_8(Vrr, Vri, Hrr, Hri, Vtr, Vti, Htr, Hti, M0, M1, M2, M3, M4, M5, M6, M7, &re, &im);

        // Phase = wave_number * fmod(dl, wavelength)
        __m256 sp, cp;
        if constexpr (sizeof(dtype) == sizeof(float))
        {
            const __m256 d = _mm256_loadu_ps((const float *)dl);
            const __m256 t = _mm256_round_ps(_mm256_mul_ps(d, _mm256_set1_ps(1.0f / (float)wavelength)), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
            const __m256 phase = _mm256_mul_ps(_mm256_set1_ps((float)wave_number), _mm256_fnmadd_ps(t, _mm256_set1_ps((float)wavelength), d));
            _fm256_sincos256_ps(phase, &sp, &cp);
        }
        else
        {
            const __m256d inv = _mm256_set1_pd(1.0 / (double)wavelength), wl = _mm256_set1_pd((double)wavelength), wn = _mm256_set1_pd((double)wave_number);
            __m256d ph[2];
            for (int h = 0; h < 2; ++h)
            {
                const __m256d d = _mm256_loadu_pd((const double *)dl + 4 * h);
                const __m256d t = _mm256_round_pd(_mm256_mul_pd(d, inv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
                ph[h] = _mm256_mul_pd(wn, _mm256_fnmadd_pd(t, wl, d));
            }
            _fm256_sincos256_pd(ph[0], ph[1], &sp, &cp);
        }

        __m256 out_re, out_im;
        phase_rotate_8(re, im, sp, cp, vAmp, &out_re, &out_im);
        store_cx8((dtype *)out, out_re, out_im);
    };

    size_t R = 0;
    for (; R + 8 <= n_links; R += 8)
        block(pVr + R, pHr + R, pVt + R, pHt + R, p_delays + R, p_coeff + R);

    if (R < n_links) // The last 1-7 links go through zero-padded buffers
    {
        const size_t n = n_links - R;
        alignas(32) std::complex<dtype> bVr[8] = {}, bHr[8] = {}, bVt[8] = {}, bHt[8] = {}, out[8];
        alignas(32) dtype bDl[8] = {};
        for (size_t i = 0; i < n; ++i)
            bVr[i] = pVr[R + i], bHr[i] = pHr[R + i], bVt[i] = pVt[R + i], bHt[i] = pHt[R + i], bDl[i] = p_delays[R + i];
        block(bVr, bHr, bVt, bHt, bDl, out);
        for (size_t i = 0; i < n; ++i)
            p_coeff[R + i] = out[i];
    }
}

// The instantiations repeat __restrict: MSVC makes it part of the mangled name
template void qd_coeff_combine_avx2(const std::complex<float> *__restrict, const std::complex<float> *__restrict, const std::complex<float> *__restrict,
                                    const std::complex<float> *__restrict, const float *__restrict, const float *__restrict, float, float, float,
                                    std::complex<float> *__restrict, size_t);
template void qd_coeff_combine_avx2(const std::complex<double> *__restrict, const std::complex<double> *__restrict, const std::complex<double> *__restrict,
                                    const std::complex<double> *__restrict, const double *__restrict, const double *__restrict, double, double, double,
                                    std::complex<double> *__restrict, size_t);
