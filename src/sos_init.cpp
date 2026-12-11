// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_sos.hpp"
#include "qd_helpers_shared.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos_init
Draw random phases and a random rotation for a set of sum-of-sinusoids generators

- Draws the SOS phases of `n_gen` generators and, on request, the random rotation of their spatial frequencies
  ([section intro](cpp_api.html#sec-sum-of-sinusoids-random-fields)).
- The phases are uniform in $[-\pi, \pi)$. The matrix is filled column by column from one random stream, so for the
  same seed, column `g` does not depend on `n_gen`.
- The rotation is uniformly distributed over all rotations. It comes from a stream of its own, so the phases do not
  depend on whether it is requested. Pass it to [[sos_val]], [[sos_map]] and [[sos_remove_bias]], which apply it as
  `spatial_freq * sos_rotation.t()`.

## Declaration:
```
arma::Mat<dtype> quadriga_lib::sos_init(
    arma::uword n_sin,
    arma::uword n_gen,
    arma::sword seed = -1,
    arma::Mat<dtype> *sos_rotation = nullptr);
```

## Inputs:
- **`n_sin`** — Number of sinusoids per generator (the rows of the spatial frequencies); must be > 0
- **`n_gen`** — Number of generators; must be > 0
- **`seed`** *(optional)* — Seed of the SOS phases and the rotation; must be >= -1; -1 seeds from the system random
  device and gives new values on each call

## Output:
- **`sos_rotation`** *(optional)* — Rotation matrix of the spatial frequencies (used by [[sos_val]], [[sos_map]],
  [[sos_remove_bias]]); `[3, 3]`

## Returns:
- SOS phases `sos_phase` in [rad] (used by [[sos_val]], [[sos_map]], [[sos_remove_bias]]); `[n_sin, n_gen]`

## Notes:
- **Reproducibility**: a seed >= 0 gives the same phases on all platforms (no distribution class of the standard
  library is used) and the same rotation within rounding. For `dtype = float` the values are rounded from double, and
  a phase that rounds to $\pi$ is returned as $-\pi$.

## See also:
- [[sos_preset]] (spatial frequencies the phases belong to)
- [[sos_val]] (evaluation)
MD!*/

template <typename dtype>
arma::Mat<dtype> quadriga_lib::sos_init(arma::uword n_sin,
                                        arma::uword n_gen,
                                        arma::sword seed,
                                        arma::Mat<dtype> *rotation)
{
    if (n_sin == 0)
        throw std::invalid_argument("Input 'n_sin' cannot be 0.");
    if (n_gen == 0)
        throw std::invalid_argument("Input 'n_gen' cannot be 0.");
    if (seed < -1)
        throw std::invalid_argument("Input 'seed' must be >= -1.");

    arma::Mat<dtype> phase(n_sin, n_gen, arma::fill::none);

    const double two_pi = 6.283185307179586;
    const dtype pi = (dtype)3.141592653589793;

    std::mt19937_64 rng = qd_rng(seed);
    dtype *p = phase.memptr();
    for (arma::uword i = 0; i < n_sin * n_gen; ++i)
    {
        dtype v = (dtype)(two_pi * (qd_rng_uniform(rng) - 0.5));
        p[i] = (v >= pi) ? -pi : v; // A double just below pi can round up to pi in single precision
    }

    if (rotation != nullptr)
    {
        // Own stream, derived from the seed with the tag "ROTATION"; -1 passes on (system random device)
        std::mt19937_64 rr = qd_rng(qd_derive_seed(seed, 0x524F544154494F4EULL));
        const double u1 = qd_rng_uniform(rr), u2 = qd_rng_uniform(rr), u3 = qd_rng_uniform(rr);

        // Uniformly distributed unit quaternion (Shoemake, Graphics Gems III, 1992) and its rotation matrix
        const double a = std::sqrt(1.0 - u1), b = std::sqrt(u1);
        const double w = a * std::sin(two_pi * u2), x = a * std::cos(two_pi * u2),
                     y = b * std::sin(two_pi * u3), z = b * std::cos(two_pi * u3);
        const arma::mat R = {{1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)},
                             {2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)},
                             {2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)}};
        *rotation = arma::conv_to<arma::Mat<dtype>>::from(R);
    }
    return phase;
}

template arma::Mat<float> quadriga_lib::sos_init(arma::uword n_sin, arma::uword n_gen, arma::sword seed, arma::Mat<float> *rotation);
template arma::Mat<double> quadriga_lib::sos_init(arma::uword n_sin, arma::uword n_gen, arma::sword seed, arma::Mat<double> *rotation);
