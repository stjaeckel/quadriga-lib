# Miscellaneous / Tools

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/python_api.html#sec-miscellaneous-tools

| Function | Summary |
| --- | --- |
| [components](#components) | Version numbers of all quadriga-lib sub-components |
| [version](#version) | Version number of quadriga-lib |
| [write_png](#write_png) | Write a data matrix to a color-coded PNG file |

---
<a id="components"></a>
## components
Version numbers of all quadriga-lib sub-components

Not in: C++, MATLAB

### Usage:
```python
components = quadriga_lib.components()
```

---
<a id="version"></a>
## version
Version number of quadriga-lib

Also in: [C++](../cpp/miscellaneous-tools.md#quadriga_lib_version) · [MATLAB](../mex/miscellaneous-tools.md#version)

- If Quadriga-Lib was compiled with AVX2 support and the CPU supports intrinsic AVX2 instructions,
  a suffix `_AVX2` is added after the version number

### Usage:
```python
version = quadriga_lib.version()
```

---
<a id="write_png"></a>
## write_png
Write a data matrix to a color-coded PNG file

Also in: [C++](../cpp/site-specific-simulation-tools.md#write_png) · [MATLAB](../mex/miscellaneous-tools.md#write_png)

- Values are clipped to `[min_val, max_val]` before colormap mapping; auto-detected from data if `NaN`
- The auto-detected range ignores `NaN` and `+-inf`; `inf` and `-inf` values get the last and first colour
- `NaN` values get the first colour of the map
- A degenerate range (`max <= min` after auto-detection, e.g. constant or single-value data, all-`NaN` data, or log
  input without a positive value) maps every value to the first colour
- Raises `ValueError` for `data` that is not 2D or is empty, an infinite `min_val` or `max_val`, and for `min_val > max_val` (both given)
- Uses [LodePNG](https://github.com/lvandeve/lodepng) for PNG encoding

### Usage:
```python
quadriga_lib.tools.write_png( fn, data, *, colormap, min_val, max_val, log_transform )
```

### Inputs:
- **`fn`** — Output `.png` file path; str or path-like
- **`data`** — Data matrix, a 2D array; `(n_rows, n_cols)`
- **`colormap`** — Colormap name: 'jet', 'parula', 'winter', 'hot', 'turbo', 'copper', 'spring', 'cool', 'gray',
  'autumn' or 'summer'; default: `'jet'`
- **`min_val`** — Lower clipping bound; NaN: data minimum; default: `NaN`
- **`max_val`** — Upper clipping bound; NaN: data maximum; default: `NaN`
- **`log_transform`** — Apply `10*log10(data)` before mapping; non-positive values map to the first colour; default:
  `False`
