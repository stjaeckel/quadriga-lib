// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_channel.hpp"
#include "qd_helpers_channel.hpp"

/*!SECTION
Miscellaneous / Tools
SECTION!*/

/*!SECTION_DESC
These functions report the version of the library and the kernels it can use (AVX2, CUDA), and read or set the number of
threads. [Input types](cpp_api.html#input_types) lists the types of the inputs that a caller types by hand, and
[[any_type_id]] identifies the value in a `std::any`.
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
# any_type_id
Get the type ID and the shape of the value in a `std::any` object

- Tells which of the supported types a `std::any` holds, e.g. an unstructured dataset of [[hdf5_read_dset]] or an
  entry of `par_data` of a [[channel]], so that `std::any_cast` to that type gives the value
- The ID of a numeric value is $10 m + k$ with the container $m$ and the element type $k$:<br><br>
  | $m$ | Container | $k$ | Element type |
  | --- | --------- | --- | ------------ |
  | 1 | scalar | 0 | `float` |
  | 2 | `arma::Mat` | 1 | `double` |
  | 3 | `arma::Cube` | 2 | `unsigned long long` (`arma::uword`) |
  | 4 | `arma::Col` | 3 | `long long` (`arma::sword`) |
  | 5 | `arma::Row` | 4 | `unsigned` |
  | | | 5 | `int` |

  e.g. 21 is `arma::Mat<double>`; 9 is `std::string`, -1 a type not listed, -2 no value

## Declaration:
```
int quadriga_lib::any_type_id(
    const std::any *data,
    unsigned long long *dims = nullptr);
```

## Input:
- **`data`** — Object to inspect; `nullptr` gives -2

## Output:
- **`dims`** *(optional)* — Shape `[rows, cols, slices]`: `[1, 1, 1]` for a scalar or a type not listed,
  `[n_elem, 1, 1]` for `arma::Col` and `arma::Row`, `[length, 0, 0]` for a string; not changed for -2; 3 values

## Returns:
- Type ID

## See also:
- [[hdf5_read_dset]] (returns such objects)
- [[hdf5_write_dset]] (stores them)
MD!*/

int quadriga_lib::any_type_id(const std::any *par_data, unsigned long long *dims)
{
    return qd_any_type_id(par_data, dims);
}
