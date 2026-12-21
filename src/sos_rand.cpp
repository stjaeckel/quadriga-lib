// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_sos.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_sos.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// The output as a double matrix if it is one, nullptr otherwise
static inline arma::mat *qd_sos_double_output(arma::Mat<double> &val) { return &val; }
static inline arma::mat *qd_sos_double_output(arma::Mat<float> &) { return nullptr; }

// Common implementation of sos_randn, sos_rand and sos_randi
template <typename dtype>
static void qd_sos_rand_impl(const quadriga_lib::double_list &dist_decorr_in, const arma::Mat<dtype> &pos, arma::Mat<dtype> &val,
                             const arma::Mat<dtype> &pos_b, const quadriga_lib::double_list &dist_decorr_b_in,
                             const std::string &preset, arma::sword seed, bool uniform, arma::uword imax)
{
    const arma::Col<dtype> dist_decorr = dist_decorr_in.as<dtype>();
    const arma::Col<dtype> dist_decorr_b = dist_decorr_b_in.as<dtype>();
    const bool two_devices = !pos_b.is_empty();
    const bool has_decorr_b = !dist_decorr_b.is_empty();

    if (dist_decorr.n_elem == 0)
        throw std::invalid_argument("Input 'dist_decorr' cannot be empty.");
    qd_check_finite_nonneg(dist_decorr.memptr(), dist_decorr.n_elem, "dist_decorr");
    if (pos.n_elem == 0)
        throw std::invalid_argument("Input 'pos' cannot be empty.");
    if (pos.n_cols > 3)
        throw std::invalid_argument("Input 'pos' must have 1, 2 or 3 columns.");
    if (two_devices)
    {
        if (pos_b.n_rows != pos.n_rows)
            throw std::invalid_argument("Number of rows in 'pos_b' does not match number of rows in 'pos'.");
        if (pos_b.n_cols > 3)
            throw std::invalid_argument("Input 'pos_b' must have 1, 2 or 3 columns.");
    }
    if (has_decorr_b)
    {
        if (!two_devices)
            throw std::invalid_argument("Input 'dist_decorr_b' requires 'pos_b'.");
        if (dist_decorr_b.n_elem != dist_decorr.n_elem)
            throw std::invalid_argument("Number of elements in 'dist_decorr_b' does not match number of elements in 'dist_decorr'.");
        qd_check_finite_nonneg(dist_decorr_b.memptr(), dist_decorr_b.n_elem, "dist_decorr_b");
    }
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= -1.");
    qd_check_alias(&val, "val", &pos, &pos_b); // The lists are copies, an output cannot overwrite them
    int preset_type = -1;
    arma::uword preset_n_sin = 0;
    if (!qd_sos_preset_lookup(preset, preset_type, preset_n_sin))
        throw std::invalid_argument("Input 'preset' is not a known preset.");

    const arma::uword n_gen = dist_decorr.n_elem, n_pos = pos.n_rows;

    // Preset for 10 m, rotated by the rotation of the seed, and the phases
    arma::mat rotation;
    const arma::mat phase = quadriga_lib::sos_init<double>(preset_n_sin, n_gen, seed, &rotation);
    const arma::mat freq10 = quadriga_lib::sos_preset<double>(preset, 10.0) * rotation.t();

    const arma::mat pos_d = arma::conv_to<arma::mat>::from(pos);
    arma::mat pos_b_d;
    if (two_devices)
        pos_b_d = arma::conv_to<arma::mat>::from(pos_b);

    // Decorrelation distances of both devices, 0 replaced by 0.1 m
    std::vector<double> da(n_gen), db(n_gen);
    for (arma::uword g = 0; g < n_gen; ++g)
    {
        da[g] = (double)dist_decorr.at(g);
        db[g] = has_decorr_b ? (double)dist_decorr_b.at(g) : da[g];
        da[g] = (da[g] == 0.0) ? 0.1 : da[g], db[g] = (db[g] == 0.0) ? 0.1 : db[g];
    }

    val.set_size(n_pos, n_gen);

    // Options of sos_val, reciprocal for equal decorrelation distances of the two devices
    const quadriga_lib::flag_list fl_recip = uniform ? quadriga_lib::flag_list{"uniform"} : quadriga_lib::flag_list{};
    const quadriga_lib::flag_list fl_other = uniform ? quadriga_lib::flag_list{"directed", "uniform"} : quadriga_lib::flag_list{"directed"};

    // Generators with the same pair of decorrelation distances share the frequencies and are evaluated together
    std::vector<bool> done(n_gen, false);
    for (arma::uword g0 = 0; g0 < n_gen; ++g0)
    {
        if (done[g0])
            continue;

        std::vector<arma::uword> group;
        for (arma::uword g = g0; g < n_gen; ++g)
            if (!done[g] && da[g] == da[g0] && db[g] == db[g0])
                group.push_back(g), done[g] = true;

        const arma::uword n_grp = group.size();
        arma::mat ph_a(freq10.n_rows, n_grp);
        for (arma::uword k = 0; k < n_grp; ++k)
            ph_a.col(k) = phase.col(group[k]);

        // A group that holds all generators is evaluated into the output if that is a double matrix
        arma::mat v_local, *v_out = (n_grp == n_gen) ? qd_sos_double_output(val) : nullptr;
        arma::mat &v = (v_out != nullptr) ? *v_out : v_local;

        const arma::mat spatial_freq = freq10 * (10.0 / da[g0]);
        if (!two_devices)
            quadriga_lib::sos_val<double>(spatial_freq, ph_a, pos_d, v, {}, fl_recip, {}, 1.0, 0);
        else if (da[g0] == db[g0])
            quadriga_lib::sos_val<double>(spatial_freq, ph_a, pos_d, v, {}, fl_recip, pos_b_d, 1.0, 0);
        else
            quadriga_lib::sos_val<double>(spatial_freq, ph_a, pos_d, v, {}, fl_other, pos_b_d, da[g0] / db[g0], 0);

        if (v_out != nullptr && imax == 0)
            continue;

        const long long n_pos_ll = (long long)n_pos;
        for (arma::uword k = 0; k < n_grp; ++k)
        {
            const double *src = v.colptr(k);
            dtype *dst = val.colptr(group[k]);
            if (imax == 0)
            {
#pragma omp parallel for if (n_pos_ll > 65536) num_threads(qd_omp_threads())
                for (long long p = 0; p < n_pos_ll; ++p)
                    dst[p] = (dtype)src[p];
            }
            else
            {
#pragma omp parallel for if (n_pos_ll > 65536) num_threads(qd_omp_threads())
                for (long long p = 0; p < n_pos_ll; ++p)
                {
                    double i = std::ceil(src[p] * (double)imax);
                    dst[p] = (dtype)(i < 1.0 ? 1.0 : (i > (double)imax ? (double)imax : i));
                }
            }
        }
    }
}

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos_randn
Spatially correlated Normal distributed random numbers

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos_init]]
  for `seed`, and evaluates it at the positions with [[sos_val]]
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.

## Declaration:
```
void quadriga_lib::sos_randn(
    const double_list &dist_decorr,
    const arma::Mat<dtype> &pos,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &pos_b = {},
    const double_list &dist_decorr_b = {},
    const std::string &preset = "Comb256",
    arma::sword seed = -1);
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `[n_gen]`
- **`pos`** — Positions of the first device in m, one row per position; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`pos_b`** *(optional)* — Positions of the second device in m, one row per position; omitted or empty means one
  device; the number of columns may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in m; requires `pos_b`; must be >=
  0; omitted or empty means the same as `dist_decorr`; `[n_gen]`
- **`preset`** *(optional)* — Name of the preset, see [[sos_preset]]
- **`seed`** *(optional)* — Seed of the SOS phases and the rotation, >= 0; -1: drawn from the system random device, a
  new realization on each call

## Output:
- **`val`** — Values, approximately Normal distributed with zero mean and unit variance; one row per position, one
  column per generator; `[n_pos, n_gen]`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos_val]].
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos_rand]], [[sos_randi]] (Uniform and integer values)
- [[sos_val]] (evaluation of a kept generator)
MD!*/

template <typename dtype>
void quadriga_lib::sos_randn(const double_list &dist_decorr,
                             const arma::Mat<dtype> &pos,
                             arma::Mat<dtype> &val,
                             const arma::Mat<dtype> &pos_b,
                             const double_list &dist_decorr_b,
                             const std::string &preset,
                             arma::sword seed)
{
    qd_sos_rand_impl(dist_decorr, pos, val, pos_b, dist_decorr_b, preset, seed, false, 0);
}

/*!MD
# sos_rand
Spatially correlated Uniform distributed random numbers

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos_init]]
  for `seed`, and evaluates it at the positions with [[sos_val]]
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.
- Each Normal distributed value $s$ is mapped to $\frac{1}{2} \operatorname{erfc}( -s / \sqrt{2} )$.

## Declaration:
```
void quadriga_lib::sos_rand(
    const double_list &dist_decorr,
    const arma::Mat<dtype> &pos,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &pos_b = {},
    const double_list &dist_decorr_b = {},
    const std::string &preset = "Comb256",
    arma::sword seed = -1);
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `[n_gen]`
- **`pos`** — Positions of the first device in m, one row per position; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`pos_b`** *(optional)* — Positions of the second device in m, one row per position; omitted or empty means one
  device; the number of columns may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in m; requires `pos_b`; must be >=
  0; omitted or empty means the same as `dist_decorr`; `[n_gen]`
- **`preset`** *(optional)* — Name of the preset, see [[sos_preset]]
- **`seed`** *(optional)* — Seed of the SOS phases and the rotation, >= 0; -1: drawn from the system random device, a
  new realization on each call

## Output:
- **`val`** — Values, approximately Uniform distributed between 0 and 1; one row per position, one column per
  generator; `[n_pos, n_gen]`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos_val]].
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos_randn]], [[sos_randi]] (Normal and integer values)
- [[sos_val]] (evaluation of a kept generator)
MD!*/

template <typename dtype>
void quadriga_lib::sos_rand(const double_list &dist_decorr,
                            const arma::Mat<dtype> &pos,
                            arma::Mat<dtype> &val,
                            const arma::Mat<dtype> &pos_b,
                            const double_list &dist_decorr_b,
                            const std::string &preset,
                            arma::sword seed)
{
    qd_sos_rand_impl(dist_decorr, pos, val, pos_b, dist_decorr_b, preset, seed, true, 0);
}

/*!MD
# sos_randi
Spatially correlated integer random numbers

- Sets up one generator per entry of `dist_decorr` from a preset, with the SOS phases and the rotation of [[sos_init]]
  for `seed`, and evaluates it at the positions with [[sos_val]]
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)).
- The generators of one call are independent and may have different decorrelation distances. Generator `g` uses column
  `g` of the SOS phases, so its values do not depend on the number of generators.
- With two devices (`pos_b` given), the result is the reciprocal value if both devices have the same decorrelation
  distance. Otherwise it is the directed value with `decorr_ratio = dist_decorr / dist_decorr_b`.
- Each Uniform value $u$ of [[sos_rand]] is mapped to `ceil( u · imax )` and limited to 1 ... `imax`.

## Declaration:
```
void quadriga_lib::sos_randi(
    const double_list &dist_decorr,
    const arma::Mat<dtype> &pos,
    arma::uword imax,
    arma::Mat<dtype> &val,
    const arma::Mat<dtype> &pos_b = {},
    const double_list &dist_decorr_b = {},
    const std::string &preset = "Comb256",
    arma::sword seed = -1);
```

## Inputs:
- **`dist_decorr`** — Decorrelation distances in m, one generator per entry; must be >= 0, and 0 is replaced by 0.1
  m; `[n_gen]`
- **`pos`** — Positions of the first device in m, one row per position; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`imax`** — Largest value; must be > 0
- **`pos_b`** *(optional)* — Positions of the second device in m, one row per position; omitted or empty means one
  device; the number of columns may differ from `pos`; `[n_pos, 1]`, `[n_pos, 2]` or `[n_pos, 3]`
- **`dist_decorr_b`** *(optional)* — Decorrelation distances of the second device in m; requires `pos_b`; must be >=
  0; omitted or empty means the same as `dist_decorr`; `[n_gen]`
- **`preset`** *(optional)* — Name of the preset, see [[sos_preset]]
- **`seed`** *(optional)* — Seed of the SOS phases and the rotation, >= 0; -1: drawn from the system random device, a
  new realization on each call

## Output:
- **`val`** — Integer values from 1 to `imax`, each with approximately the same probability; one row per position, one
  column per generator; `[n_pos, n_gen]`

## Notes:
- **Reproducibility**: with a seed >= 0, the same positions give the same values and nearby positions similar values,
  also in separate calls. The kernel is chosen automatically, so values from machines with and without AVX2 differ by
  the tolerance stated in [[sos_val]], and an integer can then differ by 1 where the Uniform value lies at a step.
- **Same seed, other decorrelation distance**: the fields are related, not independent
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)).

## See also:
- [[sos_randn]], [[sos_rand]] (Normal and Uniform values)
- [[sos_val]] (evaluation of a kept generator)
MD!*/

template <typename dtype>
void quadriga_lib::sos_randi(const double_list &dist_decorr,
                             const arma::Mat<dtype> &pos,
                             arma::uword imax,
                             arma::Mat<dtype> &val,
                             const arma::Mat<dtype> &pos_b,
                             const double_list &dist_decorr_b,
                             const std::string &preset,
                             arma::sword seed)
{
    if (imax == 0)
        throw std::invalid_argument("Input 'imax' cannot be 0.");
    qd_sos_rand_impl(dist_decorr, pos, val, pos_b, dist_decorr_b, preset, seed, true, imax);
}

template void quadriga_lib::sos_randn(const double_list &dist_decorr, const arma::Mat<float> &pos, arma::Mat<float> &val, const arma::Mat<float> &pos_b,
                                      const double_list &dist_decorr_b, const std::string &preset, arma::sword seed);

template void quadriga_lib::sos_randn(const double_list &dist_decorr, const arma::Mat<double> &pos, arma::Mat<double> &val, const arma::Mat<double> &pos_b,
                                      const double_list &dist_decorr_b, const std::string &preset, arma::sword seed);

template void quadriga_lib::sos_rand(const double_list &dist_decorr, const arma::Mat<float> &pos, arma::Mat<float> &val, const arma::Mat<float> &pos_b,
                                     const double_list &dist_decorr_b, const std::string &preset, arma::sword seed);

template void quadriga_lib::sos_rand(const double_list &dist_decorr, const arma::Mat<double> &pos, arma::Mat<double> &val, const arma::Mat<double> &pos_b,
                                     const double_list &dist_decorr_b, const std::string &preset, arma::sword seed);

template void quadriga_lib::sos_randi(const double_list &dist_decorr, const arma::Mat<float> &pos, arma::uword imax, arma::Mat<float> &val, const arma::Mat<float> &pos_b,
                                      const double_list &dist_decorr_b, const std::string &preset, arma::sword seed);

template void quadriga_lib::sos_randi(const double_list &dist_decorr, const arma::Mat<double> &pos, arma::uword imax, arma::Mat<double> &val, const arma::Mat<double> &pos_b,
                                      const double_list &dist_decorr_b, const std::string &preset, arma::sword seed);
