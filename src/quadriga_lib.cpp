// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_lib.hpp"

#if BUILD_WITH_AVX2
#include "quadriga_lib_avx2_functions.hpp"
#endif

#if BUILD_WITH_CUDA
#include "quadriga_lib_cuda_functions.hpp"
#endif

/*!SECTION
Miscellaneous / Tools
SECTION!*/

/*!SECTION_DESC
These functions report the version of the library and the kernels it can use (AVX2, CUDA), and read or set the number of
threads. [Input types](cpp_api.html#input_types) lists the types of the inputs that a caller types by hand.
SECTION_DESC!*/

/*!SECTION_DESC
# input_types
Input types

Inputs that a caller types by hand convert what they are given, so a call can pass a single value, a brace list or an
Armadillo object.

| Type | Used for | Takes |
| --- | --- | --- |
| `uint_list` | Selectors (`i_element`, `i_snap`), counts and codes (`panel`) | A `uvec`, a single value (`0` is index 0), a brace list, a `std::vector` or Armadillo vector of any number type; negative, fractional or non-finite values throw |
| `double_list` | Parameter tuples, frequency lists, values given once or per item | A `vec`, a single value (`3.5e9`), a brace list, a `std::vector` or Armadillo vector of any number type; NaN and Inf are kept |
| `double_mat` | Positions, orientations, small tables | An Armadillo matrix of any number type, a brace list (one row) or nested brace lists (rows of equal length); a `vec` is a column; an input of size `[3, n]` also takes one row `[1, 3]`, e.g. `{0, 0, 1.5}` |
| `double_cube` | Tables with slices (`steer` of [[generate_antenna]]) | As `double_mat`, or an Armadillo cube |
| `flag_list` | `flags` | One name (`"uplink"`), a brace list (`{"oxygen", "nolinkgain"}`) or a `std::vector<std::string>`; unknown and repeated names throw |
SECTION_DESC!*/

/*!MD
# quadriga_lib_version
Version number of quadriga-lib

## Declaration:
```
std::string quadriga_lib::quadriga_lib_version();
```

## Returns:
- Version number in the format `x.y.z`

## See also:
- [[quadriga_lib_has_AVX2]] (AVX2 support of library and CPU)
- [[quadriga_lib_has_CUDA]] (CUDA support of library and GPU)
MD!*/
std::string quadriga_lib::quadriga_lib_version()
{
    return QUADRIGA_LIB_VERSION_STR;
}

std::string quadriga_lib::quadriga_lib_armadillo_version()
{
    std::ostringstream versionStream;
    versionStream << ARMA_VERSION_MAJOR << "."
                  << ARMA_VERSION_MINOR << "."
                  << ARMA_VERSION_PATCH;
    return versionStream.str();
}

// Random number generator of Armadillo 10.4.0 to 12.6.1 (e.g. Armadillo 10.8.2 on Ubuntu 22.04)
// With a system Armadillo of these versions, its headers declare the generator as an external variable that is
// defined in the Armadillo wrapper library (libarmadillo). quadriga-lib uses Armadillo as headers only and does not
// link that library, so the variable is defined here. Without it, every program that calls arma::randu, arma::randn
// or arma::arma_rng::set_seed and links quadriga-lib but not libarmadillo fails to link (e.g. test_bin).
// Armadillo 12.6.2 and later keep the generator in the headers and never define ARMA_USE_EXTERN_RNG; 10.0 to 10.3
// use another variable. For both the block below is empty.
#if defined(ARMA_USE_EXTERN_RNG) && (ARMA_VERSION_MAJOR > 10 || (ARMA_VERSION_MAJOR == 10 && ARMA_VERSION_MINOR >= 4))
namespace arma
{
    thread_local std::mt19937_64 mt19937_64_instance;
}
#endif

/*!MD
# quadriga_lib_has_AVX2
Check whether AVX2 kernels can be used

- True if the library was built with AVX2 support and the CPU runs the AVX2 test kernel correctly
- The test kernel runs once; later calls return the stored result

## Declaration:
```
bool quadriga_lib::quadriga_lib_has_AVX2();
```

## Returns:
- `true` if AVX2 kernels can be used, else `false`
MD!*/
bool quadriga_lib::quadriga_lib_has_AVX2()
{
    static const bool has_avx2 = []
    {
        float Z[8] = {};

#if BUILD_WITH_AVX2
        if (runtime_AVX2_Check()) // CPU support for AVX2
        {
            alignas(32) float X[16];
            for (size_t i = 0; i < 16; ++i)
                X[i] = (float)i;
            qd_TEST_AVX2(X, Z);
        }
#endif

        return Z[0] == 2.0f && Z[7] == 107.0f;
    }();
    return has_avx2;
}

/*!MD
# quadriga_lib_has_CUDA
Check whether CUDA kernels can be used

- True if the library was built with CUDA support and a CUDA-capable GPU runs the test kernel correctly
- The test kernel runs once; later calls return the stored result

## Declaration:
```
bool quadriga_lib::quadriga_lib_has_CUDA();
```

## Returns:
- `true` if CUDA kernels can be used, else `false`
MD!*/
bool quadriga_lib::quadriga_lib_has_CUDA()
{
    static const bool has_cuda = []
    {
        float Z[8] = {};

#if BUILD_WITH_CUDA
        if (runtime_CUDA_Check()) // GPU support for CUDA
        {
            float X[16];
            for (size_t i = 0; i < 16; ++i)
                X[i] = (float)i;
            qd_TEST_CUDA(X, Z);
        }
#endif

        return Z[0] == 2.0f && Z[7] == 107.0f;
    }();
    return has_cuda;
}
