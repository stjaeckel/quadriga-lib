# Math functions

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/python_api.html#sec-math-functions

| Function | Summary |
| --- | --- |
| [acdf](#acdf) | Empirical cumulative distribution functions (CDF) of several data sets, their average and quantile statistics |
| [calc_rotation_matrix](#calc_rotation_matrix) | Calculate rotation matrices from Euler angles |
| [fast_cart2geo](#fast_cart2geo) | Convert elementwise Cartesian coordinates to azimuth/elevation angles and vector length |
| [fast_geo2cart](#fast_geo2cart) | Convert elementwise azimuth/elevation angles to Cartesian coordinates |
| [fast_sincos](#fast_sincos) | Compute elementwise approximate sine and cosine of a vector |
| [interp](#interp) | Perform linear interpolation (1D or 2D) on multiple data sets |

---
<a id="acdf"></a>
## acdf
Empirical cumulative distribution functions (CDF) of several data sets, their average and quantile statistics

Also in: [C++](../cpp/math-functions.md#acdf) · [MATLAB](../mex/math-functions.md#acdf)

- The CDF of each data set (column of `data`) at the bin centers: each finite value counts for the nearest bin (values
  outside the bins for the first or last one), and the CDF is the cumulative count divided by the number of finite
  values of the set
- Average `cdf_avg` in quantile space: for the probabilities $P = 0, 0.001, \dots, 1$, the bins at which the CDFs
  of the sets reach $P$ are averaged over the sets; `cdf_avg` at a bin is the largest $P$ whose averaged quantile
  lies below the midpoint to the next bin (last bin: 1). This averages the position of the distributions instead
  of their CDF values; for identical sets it equals their CDF to within 0.001
- `mu` and `sig`: mean and standard deviation (normalized by $N - 1$) of the quantiles at
  $P = 0.1, 0.2, \dots, 0.9$ over the sets, each taken over the 11 probabilities within $\pm 0.005$; for one set its
  quantiles and 0
- Non-finite values are left out; a set without finite values gets a NaN CDF and is left out of `cdf_avg`, `mu` and
  `sig`, which are NaN if no set has finite values (possible only with given bins)
- Generated bins: `n_bins` equally spaced bins from the smallest to the largest finite value of `data` (±10 % of the
  value, or ±1 for 0, if all are equal); `data` without finite values then throws

### Usage:
```python
cdf_per_set, bins_out, cdf_avg, mu, sig = quadriga_lib.tools.acdf( data, bins, *, n_bins )
```

### Inputs:
- **`data`** — Data sets, one per column, magnitudes below about 1e18; `(n_samples, n_sets)`
- **`bins`** — Bin centers, finite and strictly ascending; `(n_bins_in,)`; default: `None` (generated bins)
- **`n_bins`** — Number of generated bins, >= 2; not used with `bins`; default: 201

### Outputs:
- **`cdf_per_set`** — CDF of each set; `(n_bins_out, n_sets)`
- **`bins_out`** — Bin centers, `bins` or the generated ones; `(n_bins_out,)`
- **`cdf_avg`** — Average CDF; `(n_bins_out,)`
- **`mu`** — Mean of the quantiles at 0.1, ..., 0.9; `(9,)`
- **`sig`** — Standard deviation of these quantiles; `(9,)`

### See also:
- [calc_delay_spread](channel-data-and-processing.md#calc_delay_spread) (delay spreads of many CIRs, a typical input)

---
<a id="calc_rotation_matrix"></a>
## calc_rotation_matrix
Calculate rotation matrices from Euler angles

Also in: [C++](../cpp/math-functions.md#calc_rotation_matrix) · [MATLAB](../mex/math-functions.md#calc_rotation_matrix)

- Computes 3×3 rotation matrices from Euler angles (bank, tilt, head) in column-major order (9 elements per orientation)
- R = Rz(heading)·Ry(tilt)·Rx(bank), right-handed as in 3GPP TR 38.901; a positive tilt turns the x-axis down

### Usage:
```python
rotation = quadriga_lib.tools.calc_rotation_matrix( orientation, *, transposed )
```

### Inputs:
- **`orientation`** — Euler angles (bank, tilt, head) in rad; `(3,)`, `(3, n)` or `(3, n_row, n_col)`
- **`transposed`** — Returns the transpose of the rotation matrix; default: `False`

### Output:
- **`rotation`** — Rotation matrices in column-major order; same rank as `orientation`: `(9,)`, `(9, n)` or
  `(9, n_row, n_col)`

---
<a id="fast_cart2geo"></a>
## fast_cart2geo
Convert elementwise Cartesian coordinates to azimuth/elevation angles and vector length

Also in: [C++](../cpp/math-functions.md#fast_cart2geo) · [MATLAB](../mex/math-functions.md#fast_cart2geo)

- Computes: length = sqrt(x² + y² + z²), az = atan2(y, x), el = asin(clamp(z / length, -1, 1))
- Inputs are arbitrary 3D vectors (not required to be unit length); length returns the Euclidean norm
- z / length is clamped to [-1, 1] before asin to guard against length == 0 and rounding artifacts
- Azimuth is in [-pi, pi], elevation in [-pi/2, pi/2]; elevation pi/2 points to the zenith, 0 to the horizon
- Special values of atan2 as in numpy (e.g. atan2(0, -0) = pi); NaN input gives NaN in az, el and length
- `x`, `y` and `z` have the same shape (up to 3 dimensions); the outputs have that shape; empty input gives empty outputs
- The AVX2 kernel computes the angles in single precision (length and z / length in double precision); use
  `use_kernel = 1` for full double precision

### Usage:
```python
az, el, length = quadriga_lib.tools.fast_cart2geo( x, y, z, *, use_kernel )
```

### Inputs:
- **`x`** — X-coordinates; up to 3 dimensions
- **`y`** — Y-coordinates; shape of `x`
- **`z`** — Z-coordinates; shape of `x`
- **`use_kernel`** — Kernel: 0 = auto (AVX2 if available, else GENERIC), 1 = GENERIC, 2 = AVX2 (throws if unavailable); other values raise; default: 0

### Outputs:
- **`az`** — Azimuth angles; shape of `x`
- **`el`** — Elevation angles; shape of `x`
- **`length`** — Vector length; shape of `x`

---
<a id="fast_geo2cart"></a>
## fast_geo2cart
Convert elementwise azimuth/elevation angles to Cartesian coordinates

Also in: [C++](../cpp/math-functions.md#fast_geo2cart) · [MATLAB](../mex/math-functions.md#fast_geo2cart)

- Conversion: x = cos(el)·cos(az)·len, y = cos(el)·sin(az)·len, z = sin(el)·len
- `el` and `len` have the same shape as `az` (up to 3 dimensions); the outputs have that shape; omit `len` for unit
  length; empty input gives empty outputs
- Inverse of `fast_cart2geo`
- The AVX2 kernel computes sine and cosine in single precision (angles reduced in double precision first; max. error
  about 1.3e-7 for angles up to 1e10); `len` is also rounded to single precision (relative error below 1e-6
  for about 1e-38 to 3e38); use `use_kernel = 1` for full double precision

### Usage:
```python
x, y, z = quadriga_lib.tools.fast_geo2cart( az, el, len, *, use_kernel )
```

### Inputs:
- **`az`** — Azimuth angles; up to 3 dimensions
- **`el`** — Elevation angles; shape of `az`
- **`len`** — Vector length; shape of `az`; default: None (unit length)
- **`use_kernel`** — Kernel: 0 = auto (AVX2 if available, else GENERIC), 1 = GENERIC, 2 = AVX2 (throws
  if unavailable); other values raise; default: 0

### Outputs:
- **`x`** — X-coordinates; shape of `az`
- **`y`** — Y-coordinates; shape of `az`
- **`z`** — Z-coordinates; shape of `az`

---
<a id="fast_sincos"></a>
## fast_sincos
Compute elementwise approximate sine and cosine of a vector

Also in: [C++](../cpp/math-functions.md#fast_sincos) · [MATLAB](../mex/math-functions.md#fast_sincos)

- Max absolute error about 1.3e-7 (2^-22.9) against the exact sine / cosine of the input value for |x| <= 1e10
  (the argument is reduced in double precision where single precision is not enough)
- Results stay in [-1, 1] for finite x; the GENERIC kernel can give NaN above about 1e54; inf and NaN give NaN
- Outputs are single precision: the fast_* functions are meant for very large arrays; double-precision callers use
  `numpy.sin` / `numpy.cos`

### Usage:
```python
sin_x, cos_x = quadriga_lib.tools.fast_sincos( x, *, use_kernel )
```

### Inputs:
- **`x`** — Input angles in rad; up to 3 dimensions
- **`use_kernel`** — Kernel: `0` = auto (AVX2 if available, else GENERIC), `1` = GENERIC, `2` = AVX2; throws if
  unavailable; default: `0`

### Outputs:
- **`sin_x`** — sin(x); float32; shape of `x`
- **`cos_x`** — cos(x); float32; shape of `x`

---
<a id="interp"></a>
## interp
Perform linear interpolation (1D or 2D) on multiple data sets

Also in: [C++](../cpp/math-functions.md#interp_2D) · [MATLAB](../mex/math-functions.md#interp)

- Interpolates given input data at specified output points.
- Outside the range of the input sample points, the nearest end value is returned (constant extrapolation);
  output sample points that are NaN give NaN.
- The input sample points need not be sorted; repeated values are allowed; they must be finite.
- `y = None` (or empty) selects the 1D case.

### Usage:
```python
# 2D case
output = quadriga_lib.tools.interp( x, y, input, x_new, y_new )

# 1D case
output = quadriga_lib.tools.interp( x, None, input, x_new )
```

### Inputs:
- **`x`** — Input x-axis sample points; `(nx,)`
- **`y`** — Input y-axis sample points; `(ny,)`; `None` for 1D
- **`input`** — Input data; 2D: `(ny, nx)` or `(ny, nx, ne)`; 1D: `(nx,)` or `(nx, ne)`; `ne` = number of data sets
- **`x_new`** — Output x-axis sample points; `(nx_new,)`
- **`y_new`** — Output y-axis sample points, required in 2D, `None` or empty in 1D; `(ny_new,)`; default: `None`

### Output:
- **`output`** — Interpolated data, same rank as `input`; 2D: `(ny_new, nx_new)` or `(ny_new, nx_new, ne)`;
  1D: `(nx_new,)` or `(nx_new, ne)`
