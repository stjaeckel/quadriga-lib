// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Team size of the library's OpenMP parallel regions: every region has the clause num_threads(qd_omp_threads()).
// A number set with quadriga_lib::thread_count is used first. A thread count set by the user (OMP_NUM_THREADS,
// omp_set_num_threads, a runtime that sets its own) is used as it is. With the default count (one thread per CPU),
// one or more CPUs stay free: a waiting team that fills every CPU stalls for milliseconds at each barrier as soon as
// another process takes one of its CPUs. Defined in thread_count.cpp and not inline, so that the *_avx2.cpp files
// can call it.

#ifndef qd_omp_threads_hpp
#define qd_omp_threads_hpp

// Team size for the current OpenMP thread count; 1 without OpenMP
int qd_omp_threads();

// The rule behind qd_omp_threads: n_max threads if n_set (OMP_NUM_THREADS given), if n_max differs from the number
// of CPUs n_procs, or if n_max <= 2; else min(n_max - 1, floor(0.95 n_max)), e.g. 4:3, 8:7, 16:15, 32:30, 64:60
int qd_omp_team_size(int n_max, int n_procs, bool n_set);

#endif
