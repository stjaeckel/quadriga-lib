// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python.hpp"
#include "quadriga_lib.hpp"

/*!SECTION
Math functions
SECTION!*/

/*!MD
# fast_cart2geo
Azimuth, elevation and length of Cartesian vectors

- Converts Cartesian vectors into azimuth, elevation and length: $\text{len} = \sqrt{x^2 + y^2 + z^2}$,
  $\text{az} = \operatorname{atan2}(y, x)$ and $\text{el} = \operatorname{asin}(z / \text{len})$. The vectors may have
  any length.
- It is meant for many vectors: the AVX2 kernel computes the angles in single precision.

## Usage:
```
az, el, length = quadriga_lib.tools.fast_cart2geo( x, y, z, *, use_kernel )
```

## Inputs:
- **`x`** — X-coordinates; up to 3 dimensions
- **`y`** — Y-coordinates; shape of `x`
- **`z`** — Z-coordinates; shape of `x`
- **`use_kernel`** — Compute kernel ([usage notes](python_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC,
  2 = AVX2; default: 0

## Outputs:
- **`az`** — Azimuth angles in [rad]; shape of `x`
- **`el`** — Elevation angles in [rad]; shape of `x`
- **`length`** — Vector lengths; shape of `x`

## Notes:
- **Special values**: $z / \text{len}$ is clamped to [-1, 1] against rounding; a zero vector gives el = 0. Special
  values of az as in `numpy.arctan2` (e.g. atan2(0, -0) = π); NaN gives NaN in the outputs that depend on it.
- **Precision**: the AVX2 kernel computes the angles in single precision, the length and $z / \text{len}$ in double
  precision for double input, so very short or very long vectors keep their direction. The GENERIC kernel computes in
  the precision of the inputs.

## See also:
- [[fast_geo2cart]] (inverse conversion)
MD!*/

py::tuple fast_cart2geo(const py::array_t<double> &x,
                        const py::array_t<double> &y,
                        const py::array_t<double> &z,
                        int use_kernel)
{
    const auto shape = x.attr("shape");
    if (!shape.equal(y.attr("shape")))
        throw std::invalid_argument("Input 'y' must have the same shape as 'x'.");
    if (!shape.equal(z.attr("shape")))
        throw std::invalid_argument("Input 'z' must have the same shape as 'x'.");

    // Flat views of the inputs in column-major order where the memory layout allows it, else copies
    const auto x_a = qd_python_numpy2arma_Col(x, true);
    const auto y_a = qd_python_numpy2arma_Col(y, true);
    const auto z_a = qd_python_numpy2arma_Col(z, true);

    arma::vec az, el, length;
    auto az_py = qd_python_init_output(x_a.n_elem, &az);
    auto el_py = qd_python_init_output(x_a.n_elem, &el);
    auto length_py = qd_python_init_output(x_a.n_elem, &length);

    quadriga_lib::fast_cart2geo<double>(x_a, y_a, z_a, az, el, &length, use_kernel);

    // Outputs in the shape of x; a column-major reshape of a 1D array is a view
    return py::make_tuple(az_py.attr("reshape")(shape, py::arg("order") = "F"),
                          el_py.attr("reshape")(shape, py::arg("order") = "F"),
                          length_py.attr("reshape")(shape, py::arg("order") = "F"));
}

/*!MD
# fast_geo2cart
Cartesian vectors from azimuth, elevation and length

- Converts azimuth, elevation and length into Cartesian vectors:
  $x = \text{len} \cos(\text{el}) \cos(\text{az})$, $y = \text{len} \cos(\text{el}) \sin(\text{az})$ and
  $z = \text{len} \sin(\text{el})$.
- It is meant for many vectors: the AVX2 kernel computes sine and cosine in single precision.

## Usage:
```
x, y, z = quadriga_lib.tools.fast_geo2cart( az, el, len, *, use_kernel )
```

## Inputs:
- **`az`** — Azimuth angles in [rad]; up to 3 dimensions
- **`el`** — Elevation angles in [rad]; shape of `az`
- **`len`** — Vector lengths; shape of `az`; default: `None` (unit vectors)
- **`use_kernel`** — Compute kernel ([usage notes](python_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC,
  2 = AVX2; default: 0

## Outputs:
- **`x`** — X-coordinates; shape of `az`
- **`y`** — Y-coordinates; shape of `az`
- **`z`** — Z-coordinates; shape of `az`

## Notes:
- **Precision**: the AVX2 kernel computes sine and cosine in single precision (max. error about 1.3e-7 for angles up
  to 1e10; angles are reduced in double precision first) and rounds the length to single precision (relative error
  below 1e-6 for about 1e-38 to 3e38). The GENERIC kernel computes in the precision of the inputs.

## See also:
- [[fast_cart2geo]] (inverse conversion)
MD!*/

py::tuple fast_geo2cart(const py::array_t<double> &az,
                        const py::array_t<double> &el,
                        py::handle len,
                        int use_kernel)
{
    const auto shape = az.attr("shape");
    if (!shape.equal(el.attr("shape")))
        throw std::invalid_argument("Input 'el' must have the same shape as 'az'.");
    const bool have_len = !len.is_none();
    const auto len_np = have_len ? py::array_t<double>::ensure(len) : py::array_t<double>();
    if (have_len && (!len_np || !shape.equal(len_np.attr("shape"))))
        throw std::invalid_argument("Input 'len' must have the same shape as 'az'.");

    // Flat views of the inputs in column-major order where the memory layout allows it, else copies
    const auto az_a = qd_python_numpy2arma_Col(az, true);
    const auto el_a = qd_python_numpy2arma_Col(el, true);
    const auto len_a = have_len ? qd_python_numpy2arma_Col(len_np, true) : arma::vec();

    arma::vec x, y, z;
    auto x_py = qd_python_init_output(az_a.n_elem, &x);
    auto y_py = qd_python_init_output(az_a.n_elem, &y);
    auto z_py = qd_python_init_output(az_a.n_elem, &z);

    quadriga_lib::fast_geo2cart<double>(az_a, el_a, x, y, z, nullptr, nullptr, nullptr, nullptr,
                                        len_a, use_kernel);

    // Outputs in the shape of az; a column-major reshape of a 1D array is a view
    return py::make_tuple(x_py.attr("reshape")(shape, py::arg("order") = "F"),
                          y_py.attr("reshape")(shape, py::arg("order") = "F"),
                          z_py.attr("reshape")(shape, py::arg("order") = "F"));
}

/*!MD
# fast_sincos
Fast approximate sine and cosine

- Computes the sine and cosine of many angles at once, with an absolute error of about 1.3e-7. It is meant for large
  arrays: it computes in single precision, with AVX2 vector instructions where the CPU has them.

## Usage:
```
sin_x, cos_x = quadriga_lib.tools.fast_sincos( x, *, use_kernel )
```

## Inputs:
- **`x`** — Angles in [rad]; up to 3 dimensions
- **`use_kernel`** — Compute kernel ([usage notes](python_api.html#sec-general-usage-notes)): 0 = auto, 1 = GENERIC,
  2 = AVX2; default: 0

## Outputs:
- **`sin_x`** — sin(x); float32; shape of `x`
- **`cos_x`** — cos(x); float32; shape of `x`

## Notes:
- **Accuracy**: max absolute error about 1.3e-7 ($2^{-22.9}$) for $\lvert x \rvert \le 10^{10}$, both kernels; the
  argument is reduced in double precision where single precision is not enough.
- **Large and special values**: finite inputs give results in [-1, 1]; inf and NaN give NaN. The GENERIC kernel gives
  NaN above about 1e54.
MD!*/

py::tuple fast_sincos(const py::array_t<double> &x,
                      int use_kernel)
{
    const auto x_a = qd_python_numpy2arma_Col(x, true); // Column-major order

    arma::fvec sin_x, cos_x;
    auto sin_x_py = qd_python_init_output(x_a.n_elem, &sin_x);
    auto cos_x_py = qd_python_init_output(x_a.n_elem, &cos_x);

    quadriga_lib::fast_sincos<double>(x_a, &sin_x, &cos_x, use_kernel);

    // Outputs in the shape of x; a column-major reshape of a 1D array is a view
    const auto shape = x.attr("shape");
    return py::make_tuple(sin_x_py.attr("reshape")(shape, py::arg("order") = "F"),
                          cos_x_py.attr("reshape")(shape, py::arg("order") = "F"));
}
