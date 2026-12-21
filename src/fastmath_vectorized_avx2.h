// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_lib_fastmath_vec_avx2_H
#define quadriga_lib_fastmath_vec_avx2_H

#include <stddef.h>

// AVX2 kernels of the fast math functions, defined in fastmath_vectorized_avx2.cpp for dtype float and double.
// Element-wise over n_val values, no alignment needed; results in float, those of GEO2CART / CART2GEO in dtype.
template <typename dtype>
void qd_SINCOS_AVX2(const dtype *x,
                    float *s,
                    float *c,
                    size_t n_val);

template <typename dtype>
void qd_SIN_AVX2(const dtype *x,
                 float *s,
                 size_t n_val);

template <typename dtype>
void qd_COS_AVX2(const dtype *x,
                 float *c,
                 size_t n_val);

template <typename dtype>
void qd_ASIN_AVX2(const dtype *x,
                  float *s,
                  size_t n_val);

template <typename dtype>
void qd_ACOS_AVX2(const dtype *x,
                  float *c,
                  size_t n_val);

template <typename dtype>
void qd_ATAN2_AVX2(const dtype *y,
                   const dtype *x,
                   float *a,
                   size_t n_val);

template <typename dtype>
void qd_SLERP_AVX2(const dtype *A, const dtype *B, // Sources, interleaved complex, [2, n_val]
                   const dtype *w,                 // Weights, [n_val]
                   float *X,                       // Result, interleaved complex, [2, n_val]
                   size_t n_val);

template <typename dtype>
void qd_GEO2CART_AVX2(const dtype *az, const dtype *el, const dtype *len,
                      dtype *x, dtype *y, dtype *z,
                      dtype *sAZ, dtype *cAZ, dtype *sEL, dtype *cEL,
                      size_t n_val);

template <typename dtype>
void qd_CART2GEO_AVX2(const dtype *x, const dtype *y, const dtype *z,
                      dtype *az, dtype *el, dtype *len,
                      size_t n_val);
#endif
