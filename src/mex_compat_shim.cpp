// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Provide std::__throw_bad_array_new_length locally for MATLAB installs that
// ship libstdc++ < GLIBCXX_3.4.29 (i.e. MATLAB versions bundled before GCC 11).
// GCC 11+ emits this symbol for any `new T[n]` with runtime n, including ones
// inside libstdc++ templates such as std::unordered_map / std::unordered_set.
//
// Only needed for libstdc++; libc++ and MSVC STL don't have this symbol.

#include <new>   // must precede the __GLIBCXX__ check — it's what defines the macro

#if defined(__GLIBCXX__)
namespace std {
    [[noreturn]] void __throw_bad_array_new_length() {
        throw std::bad_array_new_length();
    }
}
#endif

// macOS: Apple Clang (LLVM 19 and newer) calls __kmpc_dispatch_deinit at the end of every loop with schedule(dynamic).
// The OpenMP runtime of MATLAB R2024a does not have this function, so the MEX files would not load. It is empty in the
// LLVM runtime, so the MATLAB MEX files bring their own. QD_MEX_OMP_SHIM is defined for these files only.
#if defined(QD_MEX_OMP_SHIM)
extern "C" void __kmpc_dispatch_deinit(void *, int) {}
#endif
