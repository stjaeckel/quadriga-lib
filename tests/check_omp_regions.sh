#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
#
# Checks that every OpenMP parallel region in the library sources sets its team size with a num_threads clause.
#
# Without the clause a region uses every CPU by default, and such a team stalls for milliseconds at each barrier as
# soon as another process takes one of its CPUs. The team size comes from qd_omp_threads() (src/qd_omp_threads.hpp),
# directly or through a local variable that also sizes per-thread buffers. A test cannot see which regions have the
# clause, so this check reads the sources.
#
# Usage: bash tests/check_omp_regions.sh [<source folder>]   (default: src)
# Fails (exit 1) when a "#pragma omp parallel" line has no num_threads clause; exits with 2 when no region is found.

set -u
dir="${1:-src}"

n_all=$(grep -rhE '^[[:space:]]*#pragma omp parallel' "$dir" | wc -l)
if [ "$n_all" -eq 0 ]; then
    echo "check_omp_regions: no parallel region found in $dir" >&2
    exit 2
fi

missing=$(grep -rnE '^[[:space:]]*#pragma omp parallel' "$dir" | grep -v 'num_threads(')
if [ -n "$missing" ]; then
    echo "check_omp_regions: parallel regions without num_threads(qd_omp_threads()):" >&2
    echo "$missing" >&2
    exit 1
fi

echo "check_omp_regions: $n_all parallel regions checked, all set their team size"
