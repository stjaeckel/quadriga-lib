// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_math.hpp"
#include "qd_helpers_shared.hpp"
#include "fastmath_vectorized_generic.h"

#if BUILD_WITH_AVX2
#include "fastmath_vectorized_avx2.h"
#include "quadriga_lib_avx2_functions.hpp"
#endif

/*!SECTION
Math functions
SECTION!*/

/*!MD
# fast_sincos
Fast approximate sine and cosine of a vector

- Computes the sine and cosine of many angles at once, with an absolute error of about 1.3e-7. It is meant for large
  arrays: it computes in single precision, with AVX2 vector instructions where the CPU has them.
- The library uses it for the delay phases of frequency responses, where single precision is enough.

## Declaration:
```
void quadriga_lib::fast_sincos(const arma::fvec &x, arma::fvec *sin_x = nullptr,
                               arma::fvec *cos_x = nullptr, int use_kernel = 0);
void quadriga_lib::fast_sincos(const arma::vec &x,  arma::fvec *sin_x = nullptr,
                               arma::fvec *cos_x = nullptr, int use_kernel = 0);
```

## Inputs:
- **`x`** — Angles in [rad]; `[n_elem]`
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Outputs:
- **`sin_x`** *(optional)* — sin(x); `[n_elem]`
- **`cos_x`** *(optional)* — cos(x); `[n_elem]`

## Notes:
- **Accuracy**: max absolute error about 1.3e-7 ($2^{-22.9}$) for $\lvert x \rvert \le 10^{10}$, both kernels; the
  argument is reduced in double precision where single precision is not enough.
- **Large and special values**: finite inputs give results in [-1, 1]; inf and NaN give NaN. With double input, the
  GENERIC kernel gives NaN above about 1e54. The AVX2 kernel takes about 1.5 times as long for
  $\lvert x \rvert > 2^{22}$ (4.2e6).
MD!*/

template <typename dtype>
void quadriga_lib::fast_sincos(const arma::Col<dtype> &x, arma::fvec *sin_x, arma::fvec *cos_x, int use_kernel)
{
    [[maybe_unused]] const int kernel = qd_kernel_auto_avx2(use_kernel);
    const arma::uword n_val = x.n_elem;

    if (sin_x == nullptr && cos_x == nullptr)
        return;

    qd_check_alias_list({sin_x, cos_x}, {"sin_x", "cos_x"}, &x);

    if (sin_x != nullptr)
        sin_x->set_size(n_val);
    if (cos_x != nullptr)
        cos_x->set_size(n_val);

    if (n_val == 0)
        return;

    const dtype *Xa = x.memptr();
    float *Sa = (sin_x == nullptr) ? nullptr : sin_x->memptr();
    float *Ca = (cos_x == nullptr) ? nullptr : cos_x->memptr();

#if BUILD_WITH_AVX2
    if (kernel == 2)
    {
        if (Sa == nullptr)
            qd_COS_AVX2(Xa, Ca, n_val);
        else if (Ca == nullptr)
            qd_SIN_AVX2(Xa, Sa, n_val);
        else
            qd_SINCOS_AVX2(Xa, Sa, Ca, n_val);
        return;
    }
#endif
    if (Sa == nullptr)
        qd_COS_GENERIC(Xa, Ca, n_val);
    else if (Ca == nullptr)
        qd_SIN_GENERIC(Xa, Sa, n_val);
    else
        qd_SINCOS_GENERIC(Xa, Sa, Ca, n_val);
}

template void quadriga_lib::fast_sincos(const arma::Col<float> &x, arma::fvec *sin_x, arma::fvec *cos_x, int use_kernel);
template void quadriga_lib::fast_sincos(const arma::Col<double> &x, arma::fvec *sin_x, arma::fvec *cos_x, int use_kernel);

/*!MD
# fast_asin
Fast approximate arc-sine of a vector

- Computes the arc-sine of many values at once, with an error of about 2.4e-7 rad. It is meant for large arrays: it
  computes in single precision, with AVX2 vector instructions where the CPU has them.

## Declaration:
```
void quadriga_lib::fast_asin(const arma::fvec &x, arma::fvec &asin_x, int use_kernel = 0);
void quadriga_lib::fast_asin(const arma::vec &x,  arma::fvec &asin_x, int use_kernel = 0);
```

## Inputs:
- **`x`** — Input values in [-1, 1]; `[n_elem]`
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Output:
- **`asin_x`** — asin(x) in [rad]; `[n_elem]`

## Notes:
- **Accuracy**: max error about 2 ULP (2.4e-7) for x in [-1, 1], both kernels; values outside [-1, 1] give NaN.
- **Double input** is rounded to single precision first; near ±1 this adds up to $6 \cdot 10^{-8} / \sqrt{1 - x^2}$,
  at most 3.5e-4 rad.
MD!*/

template <typename dtype>
void quadriga_lib::fast_asin(const arma::Col<dtype> &x, arma::fvec &asin_x, int use_kernel)
{
    [[maybe_unused]] const int kernel = qd_kernel_auto_avx2(use_kernel);
    const arma::uword n_val = x.n_elem;
    qd_check_alias(&asin_x, "asin_x", &x);

    asin_x.set_size(n_val);

    if (n_val == 0)
        return;

    const dtype *Xa = x.memptr();
    float *Sa = asin_x.memptr();

#if BUILD_WITH_AVX2
    if (kernel == 2)
        return qd_ASIN_AVX2(Xa, Sa, n_val);
#endif
    qd_ASIN_GENERIC(Xa, Sa, n_val);
}

template void quadriga_lib::fast_asin(const arma::Col<float> &x, arma::fvec &asin_x, int use_kernel);
template void quadriga_lib::fast_asin(const arma::Col<double> &x, arma::fvec &asin_x, int use_kernel);

/*!MD
# fast_acos
Fast approximate arc-cosine of a vector

- Computes the arc-cosine of many values at once, with an error of about 2.4e-7 rad. It is meant for large arrays: it
  computes in single precision, with AVX2 vector instructions where the CPU has them.

## Declaration:
```
void quadriga_lib::fast_acos(const arma::fvec &x, arma::fvec &acos_x, int use_kernel = 0);
void quadriga_lib::fast_acos(const arma::vec &x,  arma::fvec &acos_x, int use_kernel = 0);
```

## Inputs:
- **`x`** — Input values in [-1, 1]; `[n_elem]`
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Output:
- **`acos_x`** — acos(x) in [rad]; `[n_elem]`

## Notes:
- **Accuracy**: max error about 2 ULP (2.4e-7) for x in [-1, 1], both kernels; values outside [-1, 1] give NaN.
- **Double input** is rounded to single precision first; near ±1 this adds up to $6 \cdot 10^{-8} / \sqrt{1 - x^2}$,
  at most 3.5e-4 rad.
MD!*/

template <typename dtype>
void quadriga_lib::fast_acos(const arma::Col<dtype> &x, arma::fvec &acos_x, int use_kernel)
{
    [[maybe_unused]] const int kernel = qd_kernel_auto_avx2(use_kernel);
    const arma::uword n_val = x.n_elem;
    qd_check_alias(&acos_x, "acos_x", &x);

    acos_x.set_size(n_val);

    if (n_val == 0)
        return;

    const dtype *Xa = x.memptr();
    float *Ca = acos_x.memptr();

#if BUILD_WITH_AVX2
    if (kernel == 2)
        return qd_ACOS_AVX2(Xa, Ca, n_val);
#endif
    qd_ACOS_GENERIC(Xa, Ca, n_val);
}

template void quadriga_lib::fast_acos(const arma::Col<float> &x, arma::fvec &acos_x, int use_kernel);
template void quadriga_lib::fast_acos(const arma::Col<double> &x, arma::fvec &acos_x, int use_kernel);

/*!MD
# fast_atan2
Fast approximate two-argument arc-tangent of two vectors

- Computes the angle of many points (x, y) at once, the two-argument arc-tangent in $[-\pi, \pi]$, with an error of
  about 3.6e-7 rad. It is meant for large arrays: it computes in single precision, with AVX2 vector instructions where
  the CPU has them.

## Declaration:
```
void quadriga_lib::fast_atan2(const arma::fvec &y, const arma::fvec &x, arma::fvec &atan2_yx,
                              int use_kernel = 0);
void quadriga_lib::fast_atan2(const arma::vec &y,  const arma::vec &x,  arma::fvec &atan2_yx,
                              int use_kernel = 0);
```

## Inputs:
- **`y`** — Y-coordinates (numerator); `[n_elem]`
- **`x`** — X-coordinates (denominator); `[n_elem]`
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Output:
- **`atan2_yx`** — atan2(y, x) in [rad]; `[n_elem]`

## Notes:
- **Accuracy**: max error about 3 ULP (3.6e-7), both kernels.
- **Double input** is rounded to single precision first: magnitudes above about 3e38 or below about 1e-38 give wrong
  or less accurate angles.
- **Special values** as `std::atan2`: atan2(±0, +0) = ±0, atan2(±0, -0) = ±π, atan2(±0, x < 0) = ±π,
  atan2(±inf, ±inf) = ±π/4 or ±3π/4; NaN in x or y gives NaN.
MD!*/

template <typename dtype>
void quadriga_lib::fast_atan2(const arma::Col<dtype> &y, const arma::Col<dtype> &x, arma::fvec &atan2_yx, int use_kernel)
{
    [[maybe_unused]] const int kernel = qd_kernel_auto_avx2(use_kernel);
    const arma::uword n_val = y.n_elem;

    if (x.n_elem != n_val)
        throw std::invalid_argument("Input vectors 'y' and 'x' must have the same length.");
    qd_check_alias(&atan2_yx, "atan2_yx", &y, &x);

    atan2_yx.set_size(n_val);

    if (n_val == 0)
        return;

    const dtype *Ya = y.memptr();
    const dtype *Xa = x.memptr();
    float *Aa = atan2_yx.memptr();

#if BUILD_WITH_AVX2
    if (kernel == 2)
        return qd_ATAN2_AVX2(Ya, Xa, Aa, n_val);
#endif
    qd_ATAN2_GENERIC(Ya, Xa, Aa, n_val);
}

template void quadriga_lib::fast_atan2(const arma::Col<float> &y, const arma::Col<float> &x, arma::fvec &atan2_yx, int use_kernel);
template void quadriga_lib::fast_atan2(const arma::Col<double> &y, const arma::Col<double> &x, arma::fvec &atan2_yx, int use_kernel);

/*!MD
# fast_slerp
Fast interpolation between two complex vectors along the phase arc (SLERP)

- Interpolates between two complex values for each element: the phase moves along the shorter arc between the two
  phases, the amplitude changes linearly (spherical linear interpolation, SLERP). Unlike linear interpolation of the
  real and imaginary parts, the amplitude does not dip between values of different phase.
- The library uses it to interpolate channel coefficients between frequencies. It is meant for large arrays: it computes
  in single precision, with AVX2 vector instructions where the CPU has them.

## Declaration:
```
void quadriga_lib::fast_slerp(const arma::cx_fvec &A, const arma::cx_fvec &B, const arma::fvec &w,
                              arma::cx_fvec &X, int use_kernel = 0);

void quadriga_lib::fast_slerp(const arma::cx_vec &A, const arma::cx_vec &B, const arma::vec &w,
                              arma::cx_fvec &X, int use_kernel = 0);
```

## Inputs:
- **`A`** — Values at `w` = 0; `[n_elem]`
- **`B`** — Values at `w` = 1; `[n_elem]`
- **`w`** — Interpolation weight per element, in [0, 1]; `[n_elem]`
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Output:
- **`X`** — Interpolated values; `[n_elem]`

## Notes:
- **Phase differences near π** have no defined shorter arc: above about 172° the result blends into the linear
  interpolation $(1 - w) A + w B$, which is used alone above about 177°.
- **Small amplitudes**: the linear interpolation is also used when one amplitude is below 1.19e-7 times the other.
  The result scales with the inputs down to amplitudes of about 1e-19; below that, both amplitudes give 0.
- **Accuracy**: max relative error against a double-precision reference about 5e-7 for phase differences up to 2 rad
  and 1.2e-5 up to 3 rad, both kernels; larger in the blending range.
- **Range**: inputs are rounded to single precision; amplitudes above about 1.8e19 give NaN or wrong values.
MD!*/

template <typename dtype>
void quadriga_lib::fast_slerp(const arma::Col<std::complex<dtype>> &A, const arma::Col<std::complex<dtype>> &B,
                              const arma::Col<dtype> &w, arma::cx_fvec &X, int use_kernel)
{
    [[maybe_unused]] const int kernel = qd_kernel_auto_avx2(use_kernel);
    const arma::uword n_val = A.n_elem;

    if (B.n_elem != n_val || w.n_elem != n_val)
        throw std::invalid_argument("Inputs 'B' and 'w' must have as many elements as 'A'.");
    qd_check_alias_list({&X}, {"X"}, &A, &B, &w);

    X.set_size(n_val);
    if (n_val == 0)
        return;

    const dtype *pA = (const dtype *)A.memptr(), *pB = (const dtype *)B.memptr();
    float *pX = (float *)X.memptr();
#if BUILD_WITH_AVX2
    if (kernel == 2)
        return qd_SLERP_AVX2(pA, pB, w.memptr(), pX, n_val);
#endif
    qd_SLERP_GENERIC(pA, pB, w.memptr(), pX, n_val);
}

template void quadriga_lib::fast_slerp(const arma::Col<std::complex<float>> &A, const arma::Col<std::complex<float>> &B,
                                       const arma::Col<float> &w, arma::cx_fvec &X, int use_kernel);
template void quadriga_lib::fast_slerp(const arma::Col<std::complex<double>> &A, const arma::Col<std::complex<double>> &B,
                                       const arma::Col<double> &w, arma::cx_fvec &X, int use_kernel);

/*!MD
# fast_geo2cart
Cartesian vectors from azimuth, elevation and length

- Converts azimuth, elevation and length into Cartesian vectors:
  $x = \text{len} \cos(\text{el}) \cos(\text{az})$, $y = \text{len} \cos(\text{el}) \sin(\text{az})$ and
  $z = \text{len} \sin(\text{el})$. It can also return the sines and cosines of the angles.
- It is meant for many vectors: the AVX2 kernel computes sine and cosine in single precision.

## Declaration:
```
void quadriga_lib::fast_geo2cart(
    const arma::Col<dtype> &az,
    const arma::Col<dtype> &el,
    arma::Col<dtype> &x,
    arma::Col<dtype> &y,
    arma::Col<dtype> &z,
    arma::Col<dtype> *sin_az = nullptr,
    arma::Col<dtype> *cos_az = nullptr,
    arma::Col<dtype> *sin_el = nullptr,
    arma::Col<dtype> *cos_el = nullptr,
    const arma::Col<dtype> &len = arma::Col<dtype>(),
    int use_kernel = 0);
```

## Inputs:
- **`az`** — Azimuth angles in [rad]; `[n_elem]`
- **`el`** — Elevation angles in [rad]; `[n_elem]`
- **`len`** *(optional)* — Vector lengths; `[n_elem]`; omitted: 1 (unit vectors)
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Outputs:
- **`x`** — X-coordinates; `[n_elem]`
- **`y`** — Y-coordinates; `[n_elem]`
- **`z`** — Z-coordinates; `[n_elem]`
- **`sin_az`** *(optional)* — sin(az); `[n_elem]`
- **`cos_az`** *(optional)* — cos(az); `[n_elem]`
- **`sin_el`** *(optional)* — sin(el); `[n_elem]`
- **`cos_el`** *(optional)* — cos(el); `[n_elem]`

## Notes:
- **Precision**: the AVX2 kernel computes sine and cosine in single precision (max. error about 1.3e-7 for angles up
  to 1e10; angles are reduced in double precision first) and rounds the length to single precision (relative error
  below 1e-6 for about 1e-38 to 3e38). The GENERIC kernel computes in the precision of the inputs.

## See also:
- [[fast_cart2geo]] (inverse conversion)
MD!*/

template <typename dtype>
void quadriga_lib::fast_geo2cart(const arma::Col<dtype> &az, const arma::Col<dtype> &el,
                                 arma::Col<dtype> &x, arma::Col<dtype> &y, arma::Col<dtype> &z,
                                 arma::Col<dtype> *sin_az, arma::Col<dtype> *cos_az,
                                 arma::Col<dtype> *sin_el, arma::Col<dtype> *cos_el,
                                 const arma::Col<dtype> &len, int use_kernel)
{
    const arma::uword n_val = az.n_elem;

    if (el.n_elem != n_val)
        throw std::invalid_argument("Input vectors 'az' and 'el' must have the same length.");
    if (!len.empty() && len.n_elem != n_val)
        throw std::invalid_argument("Input vectors 'az', 'el' and 'len' must have the same length.");

    [[maybe_unused]] const int kernel = qd_kernel_auto_avx2(use_kernel);

    qd_check_alias_list<arma::Col<dtype>>({&x, &y, &z, sin_az, cos_az, sin_el, cos_el}, {"x", "y", "z", "sin_az", "cos_az", "sin_el", "cos_el"},
                                          &az, &el, &len);

    // Outputs
    x.set_size(n_val);
    y.set_size(n_val);
    z.set_size(n_val);

    // Resize optional outputs
    if (sin_az)
        sin_az->set_size(n_val);
    if (cos_az)
        cos_az->set_size(n_val);
    if (sin_el)
        sin_el->set_size(n_val);
    if (cos_el)
        cos_el->set_size(n_val);

    if (n_val == 0)
        return;

    const dtype * pAZ = az.memptr();
    const dtype * pEL = el.memptr();
    const dtype * pLEN = len.empty() ? nullptr : len.memptr();
    dtype * pX = x.memptr();
    dtype * pY = y.memptr();
    dtype * pZ = z.memptr();
    dtype * pSAZ = sin_az ? sin_az->memptr() : nullptr;
    dtype * pCAZ = cos_az ? cos_az->memptr() : nullptr;
    dtype * pSEL = sin_el ? sin_el->memptr() : nullptr;
    dtype * pCEL = cos_el ? cos_el->memptr() : nullptr;

#if BUILD_WITH_AVX2
    if (kernel == 2)
        return qd_GEO2CART_AVX2(pAZ, pEL, pLEN, pX, pY, pZ, pSAZ, pCAZ, pSEL, pCEL, n_val);
#endif
    qd_GEO2CART_GENERIC(pAZ, pEL, pLEN, pX, pY, pZ, pSAZ, pCAZ, pSEL, pCEL, n_val);
}

template void quadriga_lib::fast_geo2cart(const arma::Col<float> &az, const arma::Col<float> &el,
                                          arma::Col<float> &x, arma::Col<float> &y, arma::Col<float> &z,
                                          arma::Col<float> *sin_az, arma::Col<float> *cos_az,
                                          arma::Col<float> *sin_el, arma::Col<float> *cos_el,
                                          const arma::Col<float> &len, int use_kernel);

template void quadriga_lib::fast_geo2cart(const arma::Col<double> &az, const arma::Col<double> &el,
                                          arma::Col<double> &x, arma::Col<double> &y, arma::Col<double> &z,
                                          arma::Col<double> *sin_az, arma::Col<double> *cos_az,
                                          arma::Col<double> *sin_el, arma::Col<double> *cos_el,
                                          const arma::Col<double> &len, int use_kernel);

/*!MD
# fast_cart2geo
Azimuth, elevation and length of Cartesian vectors

- Converts Cartesian vectors into azimuth, elevation and length: $\text{len} = \sqrt{x^2 + y^2 + z^2}$,
  $\text{az} = \operatorname{atan2}(y, x)$ and $\text{el} = \operatorname{asin}(z / \text{len})$. The vectors may have
  any length.
- It is meant for many vectors: the AVX2 kernel computes the angles in single precision.

## Declaration:
```
void quadriga_lib::fast_cart2geo(const arma::fvec &x, const arma::fvec &y, const arma::fvec &z,
                                 arma::fvec &az, arma::fvec &el, arma::fvec *len = nullptr, int use_kernel = 0);

void quadriga_lib::fast_cart2geo(const arma::vec &x, const arma::vec &y, const arma::vec &z,
                                 arma::vec &az, arma::vec &el, arma::vec *len = nullptr, int use_kernel = 0);
```

## Inputs:
- **`x`** — X-coordinates; `[n_elem]`
- **`y`** — Y-coordinates; `[n_elem]`
- **`z`** — Z-coordinates; `[n_elem]`
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Outputs:
- **`az`** — Azimuth angles in [rad]; `[n_elem]`
- **`el`** — Elevation angles in [rad]; `[n_elem]`
- **`len`** *(optional)* — Vector lengths; `[n_elem]`

## Notes:
- **Special values**: $z / \text{len}$ is clamped to [-1, 1] against rounding; a zero vector gives el = 0. Special
  values of az as in [[fast_atan2]]; NaN gives NaN in the outputs that depend on it.
- **Precision**: the AVX2 kernel computes the angles in single precision, the length and $z / \text{len}$ in double
  precision for double input, so very short or very long vectors keep their direction. The GENERIC kernel computes in
  the precision of the inputs.

## See also:
- [[fast_geo2cart]] (inverse conversion)
MD!*/

template <typename dtype>
void quadriga_lib::fast_cart2geo(const arma::Col<dtype> &x, const arma::Col<dtype> &y, const arma::Col<dtype> &z,
                                 arma::Col<dtype> &az, arma::Col<dtype> &el, arma::Col<dtype> *len, int use_kernel)
{
    const arma::uword n_val = x.n_elem;
    if (y.n_elem != n_val || z.n_elem != n_val)
        throw std::invalid_argument("Input vectors 'x', 'y', and 'z' must have the same length.");

    [[maybe_unused]] const int kernel = qd_kernel_auto_avx2(use_kernel);

    qd_check_alias_list<arma::Col<dtype>>({&az, &el, len}, {"az", "el", "len"}, &x, &y, &z);

    // Resize outputs
    az.set_size(n_val);
    el.set_size(n_val);
    if (len != nullptr)
        len->set_size(n_val);

    if (n_val == 0)
        return;

    const dtype * pX = x.memptr();
    const dtype * pY = y.memptr();
    const dtype * pZ = z.memptr();
    dtype * pAZ = az.memptr();
    dtype * pEL = el.memptr();
    dtype * pLEN = len ? len->memptr() : nullptr;

#if BUILD_WITH_AVX2
    if (kernel == 2)
        return qd_CART2GEO_AVX2(pX, pY, pZ, pAZ, pEL, pLEN, n_val);
#endif
    qd_CART2GEO_GENERIC(pX, pY, pZ, pAZ, pEL, pLEN, n_val);
}

template void quadriga_lib::fast_cart2geo(const arma::Col<float> &, const arma::Col<float> &, const arma::Col<float> &,
                                          arma::Col<float> &, arma::Col<float> &, arma::Col<float> *, int);
template void quadriga_lib::fast_cart2geo(const arma::Col<double> &, const arma::Col<double> &, const arma::Col<double> &,
                                          arma::Col<double> &, arma::Col<double> &, arma::Col<double> *, int);