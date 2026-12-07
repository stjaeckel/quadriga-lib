// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Site-specific simulation tools
SECTION!*/

/*!MD
# write_png
Write a data matrix to a color-coded PNG file

- Values are clipped to `[min_val, max_val]` before colormap mapping; auto-detected from data if `NaN`
- The auto-detected range ignores `NaN` and `+-inf`; `inf` and `-inf` values get the last and first colour
- `NaN` values get the first colour of the map
- A degenerate range (`max <= min` after auto-detection, e.g. constant or single-value data, all-`NaN` data, or log
  input without a positive value) maps every value to the first colour
- Raises `ValueError` for `data` that is not 2D or is empty, an infinite `min_val` or `max_val`, and for `min_val > max_val` (both given)
- Uses [LodePNG](https://github.com/lvandeve/lodepng) for PNG encoding

## Usage:
```
quadriga_lib.tools.write_png( fn, data, *, colormap, min_val, max_val, flags )
```

## Inputs:
- **`fn`** — Output `.png` file path; str or path-like
- **`data`** — Data matrix, a 2D array; `(n_rows, n_cols)`
- **`colormap`** — Colormap name: 'jet', 'parula', 'winter', 'hot', 'turbo', 'copper', 'spring', 'cool', 'gray',
  'autumn' or 'summer'; default: `'jet'`
- **`min_val`** — Lower clipping bound; NaN: data minimum; default: `NaN`
- **`max_val`** — Upper clipping bound; NaN: data maximum; default: `NaN`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"log"`: apply `10*log10(data)` before mapping; non-positive values map to the minimum color
MD!*/

void write_png(const py::handle &fn,            // Output file name
               const py::array_t<double> &data, // Data matrix
               const std::string &colormap,     // Colormap
               double min_val,                  // Lower clipping bound, NaN = data minimum
               double max_val,                  // Upper clipping bound, NaN = data maximum
               py::handle flags)                // Options "log" (transform data to log-domain, 10*log10(data))
{
    const std::string fn_s = qd_python_path(fn, "fn");

    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    if (data.ndim() != 2)
        throw std::invalid_argument("Input 'data' must be a 2D array, not " + std::to_string(data.ndim()) + "D.");
    auto data_arma = qd_python_numpy2arma_Mat(data, true);
    quadriga_lib::write_png(fn_s, data_arma, colormap, min_val, max_val, flags_l);
}