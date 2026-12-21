// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "mex.h"
#include "quadriga_lib.hpp"
#include "qd_helpers_mex_types.hpp"

/*!SECTION
Miscellaneous / Tools
SECTION!*/

/*!SECTION_DESC
These functions report the version of the library and read or set the number of threads.
SECTION_DESC!*/

/*!MD
# THREAD_COUNT
Read or set the number of threads of the library

- The library runs its larger loops in parallel on several CPU threads (OpenMP). The setting applies to these loops
  in all later calls in this MATLAB or Octave session.
- In the automatic mode (the default), a few CPUs stay free when the OpenMP thread count is its default of one
  thread per CPU: a team of threads that fills every CPU waits for milliseconds at each synchronization point as soon
  as another program takes one of its CPUs, which makes a loop of short calls many times slower.

## Usage:
```
n = quadriga_lib.thread_count( n_threads );
```

## Input:
- **`n_threads`** — One value: `0` selects the automatic mode, a value from 1 to 1024 a fixed number of threads;
  default: `[]` = the setting stays as it is

## Output:
- **`n`** — Number of threads the library uses after the call, double

## Notes:
- **Automatic mode**: the OpenMP thread count; when it is the default of one thread per CPU and `OMP_NUM_THREADS` is
  not set, $n \ge 3$ CPUs get $\min(n-1, \lfloor 0.95\,n \rfloor)$ threads, e.g. 30 of 32. MATLAB sets its own
  count, which is used as it is.
- **Several sessions at once**: give each a fixed number, so that together they use at most the number of CPUs.
- Small calls run on one thread whatever the setting.
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const arma::uvec n_threads = (nrhs < 1) ? arma::uvec() : qd_mex_get_Col<arma::uword>(prhs[0], true, "n_threads");

    int n = 0;
    CALL_QD(n = quadriga_lib::thread_count(n_threads));

    plhs[0] = mxCreateDoubleScalar((double)n);
}
