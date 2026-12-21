// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_common.hpp"
#include "qd_omp_threads.hpp"

#include <atomic>
#include <cstdlib>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

/*!SECTION
Miscellaneous / Tools
SECTION!*/

/*!MD
# thread_count
Read or set the number of threads of the library

- The library runs its larger loops in parallel on several CPU threads (OpenMP). The setting applies to these loops
  in all later calls from any thread of the program; other OpenMP code in the program keeps its own thread count.
- In the automatic mode (the default), a few CPUs stay free when the OpenMP thread count is its default of one
  thread per CPU: a team of threads that fills every CPU waits for milliseconds at each synchronization point as soon
  as another program takes one of its CPUs, which makes a loop of short calls many times slower.

## Declaration:
```
int quadriga_lib::thread_count(const uint_list &n_threads = {});
```

## Input:
- **`n_threads`** *(optional)* — One value: `0` selects the automatic mode, a value from 1 to 1024 a fixed number of
  threads. Omitted or empty, the setting stays as it is.

## Returns:
- Number of threads the library uses after the call

## Notes:
- **Automatic mode**: the OpenMP thread count (`OMP_NUM_THREADS`, `omp_set_num_threads`). When it is the default
  of one thread per CPU and `OMP_NUM_THREADS` is not set, $n \ge 3$ CPUs get $\min(n-1, \lfloor 0.95\,n \rfloor)$
  threads, e.g. 30 of 32.
- **Several programs at once**: give each a fixed number, so that together they use at most the number of CPUs.
- Small calls run on one thread whatever the setting.
MD!*/

static std::atomic<int> qd_thread_setting{0}; // 0 = automatic

#ifdef _OPENMP
// OMP_NUM_THREADS is read when the library is loaded, as the OpenMP runtime reads it; a value set later changes neither
static const bool qd_omp_env_set = []
{
    const char *s = std::getenv("OMP_NUM_THREADS");
    return s != nullptr && *s != 0;
}();
#endif

int quadriga_lib::thread_count(const uint_list &n_threads)
{
    const arma::uvec &n = n_threads.vec();
    if (n.n_elem > 1)
        throw std::invalid_argument("'n_threads' must be a single value.");
    if (n.n_elem == 1)
    {
        if (n[0] > 1024) // More threads than any CPU has; a typo would end the program when the threads are created
            throw std::invalid_argument("'n_threads' must be at most 1024.");
        qd_thread_setting.store((int)n[0]);
    }
    return qd_omp_threads();
}

int qd_omp_team_size(int n_max, int n_procs, bool n_set)
{
    if (n_set || n_max != n_procs || n_max <= 2)
        return n_max;
    const int n = (95 * n_max) / 100;
    return (n < n_max - 1) ? n : n_max - 1;
}

int qd_omp_threads()
{
#ifdef _OPENMP
    const int setting = qd_thread_setting.load(std::memory_order_relaxed);
    if (setting > 0)
        return setting;

    // The number of CPUs is read once; the thread count on every call, since the user may change it
    static const int n_procs = omp_get_num_procs();
    return qd_omp_team_size(omp_get_max_threads(), n_procs, qd_omp_env_set);
#else
    (void)qd_thread_setting;
    return 1;
#endif
}
