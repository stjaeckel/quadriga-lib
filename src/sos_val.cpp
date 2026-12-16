// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_sos.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_sos.hpp"
#include "quadriga_lib_generic_functions.hpp"
#include "quadriga_lib_avx2_functions.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

// Positions as separate x, y, z arrays in double; missing dimensions are 0
// For dtype = double the columns of 'pos' are used in place and 'store' only holds the zeros of the missing
// columns; for dtype = float 'store' holds the converted coordinates.
template <typename dtype>
static void qd_sos_split_pos(const arma::Mat<dtype> &pos, std::vector<double> &store,
                             const double *&px, const double *&py, const double *&pz)
{
    const arma::uword n_pos = pos.n_rows, n_cols = pos.n_cols;
    const double *col[3] = {nullptr, nullptr, nullptr};
    if (std::is_same<dtype, double>::value)
    {
        if (n_cols < 3)
            store.assign(n_pos, 0.0);
        for (arma::uword c = 0; c < 3; ++c)
            col[c] = (c < n_cols) ? reinterpret_cast<const double *>(pos.colptr(c)) : store.data();
    }
    else
    {
        store.assign(3 * n_pos, 0.0);
        const long long n_pos_ll = (long long)n_pos;
        for (arma::uword c = 0; c < 3; ++c)
        {
            double *q = store.data() + c * n_pos;
            col[c] = q;
            if (c < n_cols)
            {
                const dtype *p = pos.colptr(c);
#pragma omp parallel for if (n_pos_ll > 65536) num_threads(qd_omp_threads())
                for (long long i = 0; i < n_pos_ll; ++i)
                    q[i] = (double)p[i];
            }
        }
    }
    px = col[0], py = col[1], pz = col[2];
}

// Weights a·cos(phase) and a·sin(phase) with a = sqrt(2/n_sin)
template <typename dtype>
static void qd_sos_weights(const arma::Mat<dtype> &phase, std::vector<double> &wc, std::vector<double> &ws)
{
    const long long n = (long long)phase.n_elem;
    const double a = std::sqrt(2.0 / (double)phase.n_rows);
    wc.resize(phase.n_elem), ws.resize(phase.n_elem);
    const dtype *p = phase.memptr();
    double *pc = wc.data(), *ps = ws.data();
#pragma omp parallel for if (n > 16384) num_threads(qd_omp_threads())
    for (long long i = 0; i < n; ++i)
        pc[i] = a * std::cos((double)p[i]), ps[i] = a * std::sin((double)p[i]);
}

// Second device of a kernel call: frequencies g and positions q, or none (g == nullptr)
struct qd_sos_second
{
    const std::vector<double> *gx = nullptr, *gy = nullptr, *gz = nullptr;
    const double *qx = nullptr, *qy = nullptr, *qz = nullptr;
};

static void qd_sos_run_kernel([[maybe_unused]] int kernel, const std::vector<double> &fx, const std::vector<double> &fy, const std::vector<double> &fz,
                              const std::vector<double> &wc, const std::vector<double> &ws, size_t n_gen,
                              const double *px, const double *py, const double *pz, size_t n_pos,
                              double *val, const qd_sos_second &b = qd_sos_second())
{
    const double *gx = b.gx ? b.gx->data() : nullptr, *gy = b.gy ? b.gy->data() : nullptr, *gz = b.gz ? b.gz->data() : nullptr;
    // Without BUILD_WITH_AVX2, qd_kernel_auto_avx2 never returns 2
#if BUILD_WITH_AVX2
    if (kernel == 2)
    {
        qd_SOS_AVX2(fx.data(), fy.data(), fz.data(), wc.data(), ws.data(), fx.size(), n_gen, px, py, pz, n_pos, val,
                    gx, gy, gz, b.qx, b.qy, b.qz);
        return;
    }
#endif
    qd_SOS_GENERIC(fx.data(), fy.data(), fz.data(), wc.data(), ws.data(), fx.size(), n_gen, px, py, pz, n_pos, val,
                   gx, gy, gz, b.qx, b.qy, b.qz);
}

// Calls fn(i0, i1) for consecutive index ranges that cover 0 ... n-1, in parallel for large n.
// The ranges have a fixed size, and fn must only touch the elements of its range.
template <typename Fn>
static void qd_sos_parallel_ranges(arma::uword n, Fn fn)
{
    const arma::uword block = 4096;
    const long long n_block = (long long)((n + block - 1) / block);
#pragma omp parallel for if (n_block > 4) num_threads(qd_omp_threads())
    for (long long i_block = 0; i_block < n_block; ++i_block)
    {
        const arma::uword i0 = (arma::uword)i_block * block, i1 = (n - i0 < block) ? n : i0 + block;
        fn(i0, i1);
    }
}

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!SECTION_DESC
These functions generate **spatially correlated random values**: values that are similar at nearby positions and
independent far apart. Typical uses are shadow-fading maps and the spatially consistent random values of the 3GPP TR
38.901 channel model ([[random_sets]]). The values are sums of sinusoids (SOS)
([Jaeckel et al. 2018](publications.html#jaeckel-2018-sos)). They need no map or grid: positions can be anywhere in 1,
2 or 3 dimensions, and the same generator gives the same value at the same position in every call.

**Terms**:

| Term | Meaning |
| --- | --- |
| Random field | A random value at every position. One draw of the whole field is a realization. |
| Spatial frequency | A vector in [1/m] that sets the direction and the number of periods per meter of one sinusoid. |
| SOS phase | The random start phase of one sinusoid in [rad]. |
| Generator | One set of spatial frequencies with one set of SOS phases. It gives one realization of a random field. Generators that share the spatial frequencies but have their own SOS phases give independent realizations. |
| ACF | Autocorrelation function: the correlation of the values at two positions as a function of the displacement between them. |
| Decorrelation distance | The distance at which the ACF has fallen to $e^{-1} \approx 0.37$. |
| Target ACF | The ACF that the spatial frequencies are fitted to, given as values at a list of distances that starts at 0. |
| Preset | Precomputed spatial frequencies for one target ACF and number of sinusoids, e.g. `Comb256` ([[sos_preset]]). |
| Device | The owner of a position. With two devices, a value belongs to the link between them, e.g. between a base station and a terminal. |
| Reciprocal value | A value of two devices that stays the same when the devices swap positions. |
| Directed value | A value of two devices that changes when the devices swap positions. Swapping the devices gives a second field with the same statistics, e.g. for a quantity at the arrival end of a link whose departure-end value is the first. |

**Model**:

A generator with $N$ sinusoids has the spatial frequencies $\mathbf{f}_n$ (the rows of `spatial_freq`, from
[[sos_preset]] or [[sos_generate]]) and the SOS phases $\varphi_n$ (one column of `sos_phase`, from [[sos_init]]). Its
value at the position $\mathbf{x}$ is

$$ s(\mathbf{x}) = \sqrt{\frac{2}{N}} \sum_{n=1}^{N} \cos\left( 2\pi\, \mathbf{f}_n \cdot \mathbf{x} + \varphi_n \right) $$

Over uniformly random SOS phases, $s$ has zero mean and unit variance, and with many sinusoids it is approximately
Normal distributed. The correlation of two values at the displacement $\Delta\mathbf{x}$ is the ACF of the sinusoids

$$ R(\Delta\mathbf{x}) = \frac{1}{N} \sum_{n=1}^{N} \cos\left( 2\pi\, \mathbf{f}_n \cdot \Delta\mathbf{x} \right) $$

which approximates the target ACF that the spatial frequencies were fitted to. To change the decorrelation distance,
divide the spatial frequencies and multiply the distances of the target ACF by the same factor.

**Two devices**: a value that belongs to a link between two moving devices at the positions $\mathbf{x}$ (`pos`) and
$\mathbf{y}$ (`pos_b`) comes from one generator over both positions. The directed value is

$$ s(\mathbf{x}, \mathbf{y}) = \sqrt{\frac{2}{N}} \sum_{n=1}^{N} \cos\left( 2\pi \left( \mathbf{f}_n \cdot \mathbf{x} + b\, \mathbf{f}_{p(n)} \cdot \mathbf{y} \right) + \varphi_n \right) $$

where $p$ is a fixed pseudo-random permutation of the sinusoids that depends only on $N$ and pairs no sinusoid with
itself, and $b$ is the decorrelation distance of the first device divided by that of the second (`decorr_ratio`). For
$b = 1$ the reciprocal value is

$$ s_r(\mathbf{x}, \mathbf{y}) = \frac{s(\mathbf{x}, \mathbf{y}) + s(\mathbf{y}, \mathbf{x})}{\sqrt{2 + 2c}} \quad \text{with} \quad c = \frac{1}{N} \sum_{n=1}^{N} \cos\left( 2\pi (\mathbf{f}_n - \mathbf{f}_{p(n)}) \cdot (\mathbf{x} - \mathbf{y}) \right) $$

A reciprocal value needs the same decorrelation distance at both devices. For $b \ne 1$, or with the flag `"directed"`
of [[sos_val]], the value is therefore the directed value. Both values change smoothly when either device moves. The
correlation of two links approximates the product of the ACFs of the two moves, so while one device stays, it is the
ACF of the other device; for the reciprocal value this holds only for devices more than about one decorrelation
distance apart ([[sos_val]]).

**Rotation**: beyond the largest distance of the target ACF (5 decorrelation distances for the presets), the ACF of
one realization does not fall to 0. It keeps a residual of rms $1/\sqrt{2N}$, which is 0.044 for 256 sinusoids. With
fixed spatial frequencies this residual is the same in every realization. [[sos_init]] therefore also draws a random
rotation `sos_rotation` per seed. [[sos_val]], [[sos_map]] and [[sos_remove_bias]] take it as an input and use the
rotated spatial frequencies `spatial_freq * sos_rotation.t()`, so the residual averages out over realizations.
[[sos_randn]], [[sos_rand]], [[sos_randi]] and the layout functions rotate, and [[gbsm_init]] returns the rotation on
request.

**Seeds**: a seed selects SOS phases and a rotation, not a field. Calls with the same seed but other spatial
frequencies (another decorrelation distance or preset) return related fields, which are equal at the coordinate origin
and correlated around it. Quantities that must be independent, such as shadow fading and delay spread, need different
seeds or different columns of one call.

**Mean over an area**: values at positions within a few decorrelation distances of each other are similar, so their
mean is not 0 in one realization. This is how a correlated field behaves. [[sos_remove_bias]] sets the mean to 0 at
the cost of variance.

**Workflow**:

1. Spatial frequencies: [[sos_preset]] returns them for a predefined target ACF and decorrelation distance.
   [[sos_generate]] fits them to another target ACF.
2. SOS phases and rotation: [[sos_init]] draws them from a seed, one column per generator.
3. Values: [[sos_val]] evaluates the generators, with their rotation, at given positions, for one or two devices.
   [[sos_map]] evaluates them on a regular grid. All generators of one call share the sines and cosines of the
   positions, so many generators in one call cost much less than one call each.
4. Optional: [[sos_remove_bias]] changes the SOS phases so that the mean over a set of positions is 0.

[[sos_randn]] (Normal), [[sos_rand]] (Uniform) and [[sos_randi]] (integers) do steps 1 to 3 in one call, from the
decorrelation distances, the positions and a seed. To check spatial frequencies, [[sos_calc_mse]] reports the mean
squared error of their ACF against the target ACF, [[sos_acf_approx]] and [[sos_acf_2d]] give both ACFs on a grid, and
[[sos_acf_estimate]] estimates the ACF of one realization. [[sos_acf_interp]] interpolates a target ACF at given
distances.

**Conventions**:

- Positions: one row per position with the columns {x, y, z} in [m]. With fewer columns, the missing coordinates are
  0.
- Values: Normal distributed with zero mean and unit variance. The flag `"uniform"` maps them to Uniform between 0 and
  1.
- Seeds: -1 seeds from the system random device and gives new values on each call. A seed >= 0 gives the same SOS
  phases on all platforms and the same rotation within rounding.
- Threads: the functions that take noticeable time run in parallel, except [[sos_generate]]. No result depends on the
  number of threads beyond the last digits of [[sos_calc_mse]].
- Target ACF tables: functions that need equally spaced distances accept deviations of up to 1e-4 of the step, and
  more for long single-precision tables.
SECTION_DESC!*/

/*!MD
# sos_val
Spatially correlated random values at given positions

- Evaluates generators at given positions. All generators share the spatial frequencies, and each column of
  `sos_phase` is one generator. The formulas are in the
  [section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields).
- With one device (`pos_b` omitted), the result is $s(\mathbf{x})$ at the positions `pos`.
- With two devices (`pos_b` given), the result is the reciprocal value $s_r$. With the flag `"directed"`, or with
  `decorr_ratio` other than 1, it is the directed value $s(\mathbf{x}, \mathbf{y})$.

## Declaration:
```
void quadriga_lib::sos_val(
    const arma::Mat<dtype> &spatial_freq,
    const arma::Mat<dtype> &sos_phase,
    const arma::Mat<dtype> &pos,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &sos_rotation = {},
    const flag_list &flags = {},
    const arma::Mat<dtype> &pos_b = {},
    double decorr_ratio = 1.0,
    int use_kernel = 0);
```

## Inputs:
- **`spatial_freq`** — Spatial frequencies in [1/m], one row per sinusoid (from [[sos_preset]] or [[sos_generate]]);
  `n_dim` = 1, 2 or 3; `[n_sin, n_dim]`
- **`sos_phase`** — SOS phases in [rad], one column per generator (from [[sos_init]]); `[n_sin, n_gen]`
- **`pos`** — Positions of the first device in [m]; at most `n_dim` columns; `[n_pos, 1]`, `[n_pos, 2]` or
  `[n_pos, 3]`
- **`sos_rotation`** *(optional)* — Random rotation of the spatial frequencies (from [[sos_init]]); applied as
  `spatial_freq * sos_rotation.t()`; omitted or empty means the spatial frequencies are used as given; requires 3
  columns of `spatial_freq`; `[3, 3]`
- **`flags`** *(optional)* — Options ([usage notes](cpp_api.html#sec-general-usage-notes)); default: none
  - `"directed"`: with two devices, the directed value instead of the reciprocal value; no effect for one device
  - `"uniform"`: values Uniform between 0 and 1 instead of Normal(0,1)
- **`pos_b`** *(optional)* — Positions of the second device in [m]; omitted or empty means one device; at most `n_dim`
  columns, and the number may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`decorr_ratio`** *(optional)* — Decorrelation distance of the first device divided by that of the second ($b$ in
  the [section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)); must be finite and > 0; a value other than 1
  requires `pos_b` and gives the directed value
- **`use_kernel`** *(optional)* — Compute kernel ([usage notes](cpp_api.html#sec-general-usage-notes)): 0 = auto, 1 =
  GENERIC, 2 = AVX2

## Output:
- **`val`** — Values; one row per position, one column per generator; `[n_pos, n_gen]`

## Notes:
- **Correlation of reciprocal values**: while one device stays, the correlation is the ACF of the other device only
  for devices more than about one decorrelation distance apart. For closer devices it contains a further term that the
  symmetry requires. For large moves of both devices the correlation keeps a residual of rms $1/\sqrt{2N}$.
- **Singular normalization**: for the reciprocal value, a position where the term $c$ of the reciprocal value
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)) is -1 gives NaN. This is possible only for tables
  with few sinusoids.
- **Uniform values**: the flag `"uniform"` maps a value $s$ to $\frac{1}{2} \operatorname{erfc}( -s / \sqrt{2} )$,
  which is uniform as far as $s$ is Normal distributed. Values far out in the tail are rounded to 0 or 1; for
  `dtype = float` every value above about 5.42 gives 1.
- **Kernels**: GENERIC computes in double precision. AVX2 reduces $\mathbf{f}_n \cdot \mathbf{x}$ to one period in
  double precision, evaluates sine and cosine and partial sums over 16 sinusoids in single precision, and adds these
  in double precision. It differs from GENERIC by less than $4 \cdot 10^{-7} \sqrt{2N}$, typically by less than 1e-6.
  For the reciprocal value the difference can be up to $2 / \sqrt{2 + 2c}$ times this bound, with $c$ as in the
  section intro, which is at most about 1.7 for the presets. With 2 sinusoids the difference was measured up to about
  20 times the bound.
- **Far from the origin**: use local coordinates. The argument $\mathbf{f}_n \cdot \mathbf{x}$ is known to about 1e-16
  of its size, so the kernel bound holds up to about 1e9 periods of the sinusoids (more than 1e9 m for a decorrelation
  distance of 10 m). Beyond that, both kernels lose accuracy at the same rate, and from 2^53 periods on every position
  returns the value at the origin. For `dtype = float` the positions themselves are rounded, to about 1 mm at 10 km.
- **Independence**: the value at a position does not depend on the other positions or generators of the call. A NaN or
  infinite coordinate gives NaN at that position only.
- **Precision and memory**: for `dtype = float` the inputs are converted to double precision and the result is
  rounded. For `dtype = double` the values are computed in `val`. Two devices with the reciprocal value need one more
  array of the size of `val`, and `dtype = float` needs one array of that size in double precision.

## See also:
- [[sos_map]] (evaluation on a grid)
- [[sos_randn]] (generators set up and evaluated in one call)
- [[sos_remove_bias]] (zero mean over a set of positions)
MD!*/

template <typename dtype>
void quadriga_lib::sos_val(const arma::Mat<dtype> &spatial_freq,
                           const arma::Mat<dtype> &phase,
                           const arma::Mat<dtype> &pos,
                           arma::Mat<dtype> &val,
                           const arma::Mat<dtype> &sos_rotation,
                           const flag_list &flags,
                           const arma::Mat<dtype> &pos_b,
                           double decorr_ratio_in,
                           int use_kernel)
{
    const dtype decorr_ratio = dtype(decorr_ratio_in);
    const bool two_devices = !pos_b.is_empty();
    flags.check({"directed", "uniform"});
    const bool uniform = flags.has("uniform");

    if (spatial_freq.n_elem == 0)
        throw std::invalid_argument("Input 'spatial_freq' cannot be empty.");
    if (spatial_freq.n_cols > 3)
        throw std::invalid_argument("Input 'spatial_freq' must have 1, 2 or 3 columns.");
    if (phase.n_elem == 0)
        throw std::invalid_argument("Input 'sos_phase' cannot be empty.");
    if (phase.n_rows != spatial_freq.n_rows)
        throw std::invalid_argument("Number of rows in 'sos_phase' does not match number of rows in 'spatial_freq'.");
    if (pos.n_elem == 0)
        throw std::invalid_argument("Input 'pos' cannot be empty.");
    if (pos.n_cols > spatial_freq.n_cols)
        throw std::invalid_argument("Input 'pos' cannot have more columns than 'spatial_freq'.");
    if (two_devices)
    {
        if (pos_b.n_rows != pos.n_rows)
            throw std::invalid_argument("Number of rows in 'pos_b' does not match number of rows in 'pos'.");
        if (pos_b.n_cols > spatial_freq.n_cols)
            throw std::invalid_argument("Input 'pos_b' cannot have more columns than 'spatial_freq'.");
    }
    if (!(decorr_ratio > (dtype)0.0) || !std::isfinite((double)decorr_ratio))
        throw std::invalid_argument("Input 'decorr_ratio' must be finite and > 0.");
    if (decorr_ratio != (dtype)1.0 && !two_devices)
        throw std::invalid_argument("Input 'decorr_ratio' other than 1 requires 'pos_b'.");
    // Two devices are reciprocal unless "directed" is set or the scale is not 1
    const bool reciprocal = !flags.has("directed") && decorr_ratio == (dtype)1.0;

    // Rotated frequencies in double, or the frequencies as given
    arma::mat freq_rot;
    const bool rotate = qd_sos_rotate_freq(spatial_freq, sos_rotation, &freq_rot);

    qd_check_alias(&val, "val", &spatial_freq, &phase, &pos, &pos_b, &sos_rotation);

    const int kernel = qd_kernel_auto_avx2(use_kernel); // 1 = GENERIC, 2 = AVX2

    const arma::uword n_pos = pos.n_rows, n_gen = phase.n_cols, n_elem = n_pos * n_gen, n_sin = spatial_freq.n_rows;
    const bool is_double = std::is_same<dtype, double>::value;

    // First device
    std::vector<double> fx, fy, fz, wc, ws, pos_store;
    const double *px = nullptr, *py = nullptr, *pz = nullptr;
    if (rotate)
        qd_sos_split_freq(freq_rot, 1.0, fx, fy, fz);
    else
        qd_sos_split_freq(spatial_freq, 1.0, fx, fy, fz);
    qd_sos_split_pos(pos, pos_store, px, py, pz);
    qd_sos_weights(phase, wc, ws);

    // The kernels compute in double. For dtype = double they write into the output, for float into a temporary.
    arma::mat tmp;
    double *sa = nullptr;
    if (is_double)
    {
        val.set_size(n_pos, n_gen);
        sa = reinterpret_cast<double *>(val.memptr());
    }
    else
    {
        tmp.set_size(n_pos, n_gen);
        sa = tmp.memptr();
    }

    if (!two_devices)
        qd_sos_run_kernel(kernel, fx, fy, fz, wc, ws, n_gen, px, py, pz, n_pos, sa);
    else
    {
        // Second device: frequencies b·f_p(n) at pos_b; s(pos, pos_b) in sa
        std::vector<double> pos_b_store, gx, gy, gz;
        const double *qx = nullptr, *qy = nullptr, *qz = nullptr;
        qd_sos_split_pos(pos_b, pos_b_store, qx, qy, qz);
        const std::vector<arma::uword> perm = qd_sos_permutation(n_sin);
        if (rotate)
            qd_sos_split_freq(freq_rot, (double)decorr_ratio, gx, gy, gz, &perm);
        else
            qd_sos_split_freq(spatial_freq, (double)decorr_ratio, gx, gy, gz, &perm);

        qd_sos_second sec;
        sec.gx = &gx, sec.gy = &gy, sec.gz = &gz, sec.qx = qx, sec.qy = qy, sec.qz = qz;
        qd_sos_run_kernel(kernel, fx, fy, fz, wc, ws, n_gen, px, py, pz, n_pos, sa, sec);

        if (reciprocal)
        {
            // s(pos_b, pos) = f_p(n) at pos and f_n at pos_b (b = 1); the kernel adds the two parts as in the first
            // call with the parts exchanged, so that swapping the devices exchanges the two calls bit for bit
            arma::mat sb_mat(n_pos, n_gen, arma::fill::none);
            const double *sb = sb_mat.memptr();
            qd_sos_second sec2;
            sec2.gx = &fx, sec2.gy = &fy, sec2.gz = &fz, sec2.qx = qx, sec2.qy = qy, sec2.qz = qz;
            qd_sos_run_kernel(kernel, gx, gy, gz, wc, ws, n_gen, px, py, pz, n_pos, sb_mat.memptr(), sec2);

            // Normalization per position, 1 / sqrt( 2 + 2·c ): c is one more generator of the same kernel with the
            // frequencies f_n - f_p(n), weights 1/N and the displacement d = pos - pos_b. c is even in d; the sign of d
            // is fixed (first non-zero coordinate positive), so that swapping the devices gives the same c bit for bit
            std::vector<double> dfx(n_sin), dfy(n_sin), dfz(n_sin), w1(n_sin, 1.0 / (double)n_sin), w0(n_sin, 0.0);
            for (arma::uword n = 0; n < n_sin; ++n)
                dfx[n] = fx[n] - gx[n], dfy[n] = fy[n] - gy[n], dfz[n] = fz[n] - gz[n];
            std::vector<double> dx(n_pos), dy(n_pos), dz(n_pos), w_vec(n_pos);
            {
                double *pdx = dx.data(), *pdy = dy.data(), *pdz = dz.data();
                qd_sos_parallel_ranges(n_pos, [=](arma::uword i0, arma::uword i1)
                                       {
                    for (arma::uword p = i0; p < i1; ++p)
                    {
                        double a = px[p] - qx[p], b = py[p] - qy[p], c = pz[p] - qz[p];
                        if (a < 0.0 || (a == 0.0 && (b < 0.0 || (b == 0.0 && c < 0.0))))
                            a = -a, b = -b, c = -c;
                        pdx[p] = a, pdy[p] = b, pdz[p] = c;
                    } });
            }
            double *w = w_vec.data();
            qd_sos_run_kernel(kernel, dfx, dfy, dfz, w1, w0, 1, dx.data(), dy.data(), dz.data(), n_pos, w);
            qd_sos_parallel_ranges(n_pos, [=](arma::uword i0, arma::uword i1)
                                   {
                for (arma::uword p = i0; p < i1; ++p)
                {
                    const double v = 2.0 + 2.0 * w[p]; // 0 where c = -1 (tables with few sinusoids): NaN there
                    w[p] = (v > 1.0e-6) ? 1.0 / std::sqrt(v) : std::numeric_limits<double>::quiet_NaN();
                } });
            qd_sos_parallel_ranges(n_elem, [=](arma::uword i0, arma::uword i1)
                                   {
                arma::uword p = i0 % n_pos;
                for (arma::uword i = i0; i < i1; ++i)
                {
                    sa[i] = (sa[i] + sb[i]) * w[p];
                    p = (p + 1 == n_pos) ? 0 : p + 1;
                } });
        }
    }

    // Output: for dtype = double the values are already in place
    if (!is_double)
        val.set_size(n_pos, n_gen);

    dtype *pv = val.memptr();
    if (uniform)
    {
        const double rsqrt2 = std::sqrt(0.5);
        qd_sos_parallel_ranges(n_elem, [=](arma::uword i0, arma::uword i1)
                               {
            for (arma::uword i = i0; i < i1; ++i)
                pv[i] = (dtype)(0.5 * std::erfc(-sa[i] * rsqrt2)); });
    }
    else if (!is_double)
        qd_sos_parallel_ranges(n_elem, [=](arma::uword i0, arma::uword i1)
                               {
            for (arma::uword i = i0; i < i1; ++i)
                pv[i] = (dtype)sa[i]; });
}

template void quadriga_lib::sos_val(const arma::Mat<float> &spatial_freq, const arma::Mat<float> &phase, const arma::Mat<float> &pos, arma::Mat<float> &val,
                                    const arma::Mat<float> &sos_rotation, const flag_list &flags, const arma::Mat<float> &pos_b, double decorr_ratio, int use_kernel);
template void quadriga_lib::sos_val(const arma::Mat<double> &spatial_freq, const arma::Mat<double> &phase, const arma::Mat<double> &pos, arma::Mat<double> &val,
                                    const arma::Mat<double> &sos_rotation, const flag_list &flags, const arma::Mat<double> &pos_b, double decorr_ratio, int use_kernel);
