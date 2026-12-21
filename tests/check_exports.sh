#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.
#
# Checks that the Python module, the Octave MEX files and libquadriga.so of a build export only what their version
# scripts allow (exports_python.map, exports_octave.map, exports_shared.map in the repository root). On macOS, linker
# options in CMakeLists.txt replace the version scripts, and the MATLAB MEX files are checked as well.
#
# Exported internal symbols let other code in the same process replace or share them: a library loaded with
# RTLD_GLOBAL could take over a kernel of the Python module, and Octave MEX files could bind to each other's copies of
# the bundled libraries. The version scripts hide them; this check fails when a script is no longer applied or lets
# more through, e.g. after a change of CMakeLists.txt or a lost "local: *;".
#
# - Python module: exactly PyInit_quadriga_lib
# - Octave MEX files (*.mex): mexFunction and at most __octave_mex_soversion__ and __mx_has_interleaved_complex__
# - libquadriga.so, if built: the namespace quadriga_lib and names that match a global entry of exports_shared.map
# The MATLAB MEX files for Linux (*.mexa64) have their own version script and are not checked here.
#
# Usage: bash tests/check_exports.sh <cmake build folder>
# Fails (exit 1) when a file exports other symbols. Exits with 2 when the files cannot be read. Needs nm (GNU binutils
# or LLVM). On macOS libquadriga.dylib exports everything and is not checked. Skipped on Windows.

set -u

fail()
{
    echo "check_exports: $*" >&2
    exit 2
}

if [ $# -ne 1 ] || [ ! -d "$1" ]; then
    echo "Usage: $0 <cmake build folder>" >&2
    exit 2
fi
[ -f "$1/CMakeCache.txt" ] || fail "'$1' is not a CMake build folder (no CMakeCache.txt)"

case "$(uname -s)" in
    MINGW* | MSYS* | CYGWIN*)
        echo "check_exports: no version scripts on this platform, nothing to check"
        exit 0
        ;;
esac
command -v nm >/dev/null 2>&1 || fail "'nm' not found (GNU binutils or LLVM needed)"

exports() # Defined dynamic symbols of a file, one per line; fails when nm cannot read it
{
    local out
    if [ "$(uname -s)" = Darwin ]; then # C names have an extra "_" in front
        out=$(nm -gU "$1" 2>/dev/null) || return 1
        awk 'NF >= 3 { print substr($NF, 2) }' <<< "$out"
    else
        out=$(nm -D --defined-only "$1" 2>/dev/null) || return 1
        awk 'NF >= 3 { print $NF }' <<< "$out"
    fi
}

found=""
n_py=0
n_mex=0
n_so=0

for f in "$1"/quadriga_lib.*.so; do
    [ -e "$f" ] || continue
    n_py=$((n_py + 1))
    syms=$(exports "$f") || fail "nm cannot read '$f'"
    [ "$syms" = "PyInit_quadriga_lib" ] || found+="  $(basename "$f"): $(echo $syms | cut -c1-200)"$'\n'
done

for f in "$1"/+quadriga_lib/*.mex "$1"/+quadriga_lib/*.mexmaca64; do
    [ -e "$f" ] || continue
    n_mex=$((n_mex + 1))
    syms=$(exports "$f") || fail "nm cannot read '$f'"
    extra=$(grep -v -x -E 'mexFunction|__octave_mex_soversion__|__mx_has_interleaved_complex__' <<< "$syms")
    if [ -n "$extra" ] || ! grep -q -x mexFunction <<< "$syms"; then
        found+="  $(basename "$f"): $(echo $syms | cut -c1-200)"$'\n'
    fi
done

so="$1/libquadriga.so"
if [ -e "$so" ]; then
    map="$(cd "$(dirname "$0")/.." && pwd)/exports_shared.map"
    [ -f "$map" ] || fail "'$map' not found"
    # Global entries of the version script (the part before "local:"), without comments
    patterns=$(sed -e 's/#.*//' -e '/local:/,$d' "$map" | tr ';' '\n' | sed -e 's/global://' -e 's/[{}[:space:]]//g' | grep -v '^$')
    so_syms=$(exports "$so") || fail "nm cannot read '$so'"
    n_so=$(wc -l <<< "$so_syms")
    while read -r sym; do
        [ -z "$sym" ] && continue
        ok=0
        while read -r pat; do
            # shellcheck disable=SC2053 # the pattern is a glob on purpose
            if [[ $sym == $pat ]]; then ok=1; break; fi
        done <<< "$patterns"
        [ $ok -eq 1 ] || found+="  libquadriga.so: $sym"$'\n'
    done <<< "$so_syms"
fi

if [ $((n_py + n_mex)) -eq 0 ] && [ ! -e "$so" ]; then
    echo "check_exports: no Python module, MEX files or libquadriga.so in '$1', nothing to check"
    exit 0
fi

if [ -n "$found" ]; then
    echo "check_exports: files export symbols that their version script should hide:"
    printf '%s' "$found" | head -40
    echo "Check the version script options in CMakeLists.txt and the exports_*.map files."
    exit 1
fi

echo "check_exports: $n_py Python module(s), $n_mex MEX files and $([ -e "$so" ] && echo "libquadriga.so ($n_so symbols)" || echo "no libquadriga.so") export only what the version scripts allow"
exit 0
