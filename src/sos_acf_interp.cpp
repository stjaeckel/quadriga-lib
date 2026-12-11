// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_sos.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_sos.hpp"

#include <cmath>
#include <stdexcept>

/*!SECTION
Sum-of-sinusoids random fields
SECTION!*/

/*!MD
# sos_acf_interp
Target ACF at given distances

- Interpolates a target ACF linearly at the given distances. Beyond the last distance of the target ACF, the result is
  the last value of the table.

## Declaration:
```
arma::Col<dtype> quadriga_lib::sos_acf_interp(
    const arma::Col<dtype> &acf,
    const arma::Col<dtype> &dist,
    const double_list &dist_out);
```

## Inputs:
- **`acf`** — Target ACF at the distances `dist` (e.g. from [[sos_preset]]); at least 2 elements; `[n_acf]`
- **`dist`** — Distances of the target ACF in [m]; must start at 0, increase strictly and be finite; `[n_acf]`
- **`dist_out`** — Distances in [m] at which the ACF is wanted; must be >= 0; `[n_out]`

## Returns:
- ACF `acf_out` at the distances `dist_out`; `[n_out]`

## See also:
- [[sos_preset]] (target ACFs of the predefined models)
MD!*/

template <typename dtype>
arma::Col<dtype> quadriga_lib::sos_acf_interp(const arma::Col<dtype> &acf,
                                              const arma::Col<dtype> &dist,
                                              const double_list &dist_out_in)
{
    const arma::Col<dtype> d = dist_out_in.as<dtype>();
    qd_sos_check_acf(acf, dist);
    for (arma::uword i = 0; i < d.n_elem; ++i)
        if (!(d.at(i) >= (dtype)0.0))
            throw std::invalid_argument("Input 'dist_out' must be >= 0.");

    const arma::vec acf_d = arma::conv_to<arma::vec>::from(acf), dist_d = arma::conv_to<arma::vec>::from(dist);

    arma::Col<dtype> val(d.n_elem, arma::fill::none);
    for (arma::uword i = 0; i < d.n_elem; ++i)
        val.at(i) = (dtype)qd_interp_linear(acf_d.memptr(), dist_d.memptr(), acf_d.n_elem, (double)d.at(i));
    return val;
}

template arma::Col<float> quadriga_lib::sos_acf_interp(const arma::Col<float> &acf, const arma::Col<float> &dist, const double_list &dist_out);
template arma::Col<double> quadriga_lib::sos_acf_interp(const arma::Col<double> &acf, const arma::Col<double> &dist, const double_list &dist_out);
