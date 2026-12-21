// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_mex_types.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!MD
# CALC_APERTURE
Size of an antenna array in m in its horizontal and vertical dimension

- The span of the element positions between the outer element centers: `D_v` along the local z-axis, `D_h`
  along the horizontal direction in which the elements spread most (the local y-axis for an array that faces the local
  x-axis, as the generators build them; the local y-axis also when the elements spread equally, e.g. on a circle)
- A single element, row or column gives 0 in the dimension it does not extend in: the size counts the distances between
  elements, not the extent of an element
- The array size of TR 38.901 eq. (7.6-8), from which [[init_link_states]] sets the number of rays of the `_LB`
  methods

## Usage:
```
size_m = quadriga_lib.calc_aperture( arrayant );
```

## Input:
- **`arrayant`** — Antenna array ([[arrayant]]), or 1xN struct array for a multi-frequency antenna array with `n_freq`
  entries

## Output:
- **`size_m`** — `[D_h; D_v]` in m; `[2, n_freq]`

## Example:
```
bs = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [4, 4] );

% 4 x 4 elements at lambda / 2: 1.5 lambda in both dimensions
size_m = quadriga_lib.calc_aperture( bs );
```

## See also:
- [[generate_antenna]] (arrays with element positions)
- [[init_link_states]] (number of rays from the bandwidth and the BS array)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs != 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");
    if (!mxIsStruct(prhs[0]) || mxGetNumberOfElements(prhs[0]) == 0)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Input 'arrayant' must be an arrayant struct or struct array.");

    // A single struct is a one-entry vector; the output is [2, n_freq] either way
    const auto ant_multi = qd_mex_struct2arrayant_multi(prhs[0], false, false, "arrayant"); // Validated by the C++ function
    arma::mat size_m;
    CALL_QD(size_m = quadriga_lib::calc_aperture(ant_multi));
    plhs[0] = qd_mex_copy2matlab(&size_m);
}
