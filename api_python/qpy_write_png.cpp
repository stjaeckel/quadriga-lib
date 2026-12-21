// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# write_png
Write a matrix as a color-coded PNG image

- Each element becomes one pixel, with row 0 at the top. The values between `min_val` and `max_val` are mapped
  linearly to the 256 colors of a colormap; values outside are clipped.

## Usage:
```
quadriga_lib.tools.write_png( fn, data, *, flags, colormap, min_val, max_val )
```

## Inputs:
- **`fn`** — Path of the PNG file; str or path-like
- **`data`** — Values, one per pixel, a 2D array; `(height, width)`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"log"`: maps `10·log10(data)`; values ≤ 0 get the first color, and `min_val` and `max_val` are in dB
- **`colormap`** — Name of the map: `"jet"`, `"parula"`, `"winter"`, `"hot"`, `"turbo"`, `"copper"`, `"spring"`,
  `"cool"`, `"gray"`, `"autumn"` or `"summer"`; default: `"jet"`
- **`min_val`** — Value of the first color; NaN: the smallest finite value; default: NaN
- **`max_val`** — Value of the last color; NaN: the largest finite value; default: NaN

## Notes:
- **NaN and Inf**: NaN gets the first color, +Inf the last and -Inf the first.
- **Empty range**: when the largest value is not above the smallest, e.g. for constant data, all pixels get the first
  color.
MD!*/

void write_png(const py::handle &fn,            // Output file name
               const py::array_t<double> &data, // Data matrix
               py::handle flags,                // Options "log" (transform data to log-domain, 10*log10(data))
               const std::string &colormap,     // Colormap
               double min_val,                  // Lower clipping bound, NaN = data minimum
               double max_val)                  // Upper clipping bound, NaN = data maximum
{
    const std::string fn_s = qd_python_path(fn, "fn");

    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    if (data.ndim() != 2)
        throw std::invalid_argument("Input 'data' must be a 2D array, not " + std::to_string(data.ndim()) + "D.");
    auto data_arma = qd_python_numpy2arma_Mat(data, true);
    quadriga_lib::write_png(fn_s, data_arma, flags_l, colormap, min_val, max_val);
}