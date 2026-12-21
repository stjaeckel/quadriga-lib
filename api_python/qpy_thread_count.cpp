// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Miscellaneous / Tools
SECTION!*/

/*!SECTION_DESC
These functions report the version of the library and of its components, and read or set the number of threads.
SECTION_DESC!*/

/*!MD
# thread_count
Read or set the number of threads of the library

- The library runs its larger loops in parallel on several CPU threads (OpenMP). The setting applies to these loops
  in all later calls from any thread of the program; other OpenMP code in the program keeps its own thread count.
- In the automatic mode (the default), a few CPUs stay free when the OpenMP thread count is its default of one
  thread per CPU: a team of threads that fills every CPU waits for milliseconds at each synchronization point as soon
  as another program takes one of its CPUs, which makes a loop of short calls many times slower.

## Usage:
```
n = quadriga_lib.tools.thread_count( n_threads )
```

## Input:
- **`n_threads`** — One value: `0` selects the automatic mode, a value from 1 to 1024 a fixed number of threads;
  default: `None` = the setting stays as it is

## Output:
- **`n`** — Number of threads the library uses after the call, `int`

## Notes:
- **Automatic mode**: the OpenMP thread count; when it is the default of one thread per CPU and `OMP_NUM_THREADS` is
  not set, $n \ge 3$ CPUs get $\min(n-1, \lfloor 0.95\,n \rfloor)$ threads, e.g. 30 of 32.
- **Several processes at once** (e.g. `multiprocessing`): give each a fixed number, so that together they use at
  most the number of CPUs. `OMP_NUM_THREADS` set after the import has no effect; this function does.
- Small calls run on one thread whatever the setting.
MD!*/

int thread_count(const py::handle &n_threads)
{
    const auto n_threads_a = qd_python_numpy2arma_Col<arma::uword>(n_threads, true, false, "n_threads");
    return quadriga_lib::thread_count(n_threads_a);
}
