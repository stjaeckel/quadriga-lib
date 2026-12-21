// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <stdexcept>
#include <string>
#include <vector>

#include "quadriga_arrayant.hpp"
#include "quadriga_tools.hpp"
#include "quadriga_math.hpp"
#include "qd_helpers_shared.hpp"
#include "qd_helpers_arrayant.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!SECTION_DESC
The functions of this section create, inspect, transform and store antenna and acoustic arrays. They share one data
structure, [[arrayant]]: complex polarimetric patterns of the elements on an azimuth and elevation grid, the element
positions and the port weights. The channel functions take it as transmit and receive antenna. The
[tutorials](tutorials.html) introduce patterns, polarization and arrays (series "Modeling antennas for radio channel
simulations").<br><br>

**Terms**:

| Term | Meaning |
| --- | --- |
| Element | One radiator or sensor (antenna element, loudspeaker driver, microphone capsule) with a pattern, a position and one row of the port weights. |
| Grid | The azimuth angles $\phi$ in $[-\pi, \pi]$, measured from +x toward +y, and the elevation angles $\theta$ in $[-\pi/2, \pi/2]$, measured from the x-y plane, both in rad and strictly increasing. TR 38.901 uses the zenith angle $90° - \theta$. Boresight is +x. |
| Pattern | The direction-dependent far field of an element: $F_\theta$ (`e_theta`) along $\hat\theta = (\sin\theta\cos\phi, \sin\theta\sin\phi, -\cos\theta)$, the zenith-angle unit vector of TR 38.901, which points toward decreasing elevation, and $F_\phi$ (`e_phi`) along $\hat\phi = (-\sin\phi, \cos\phi, 0)$. For an antenna, $\lvert F_\theta \rvert^2 + \lvert F_\phi \rvert^2$ is the linear gain over an isotropic radiator, for a port if its weights have unit power. Ports add isolated element patterns without mutual coupling, so this value can exceed the directivity. |
| Port | One signal of the antenna array: one column of the port weights. |
| Port weights | The fixed complex feed network $w_{i,p}$ from element $i$ to port $p$, `[n_elements, n_ports]`. It is not the mutual coupling between elements. Empty means identity, one port per element. |
| Element position | The local Cartesian coordinates of the elements in m, `[3, n_elements]`. Empty means all elements at the origin. |
| Multi-frequency antenna array | A `std::vector` of arrayants, one entry per `center_freq`, with equal grids, element positions and port weight sizes ([[is_valid]]). [[interpolate_pattern]] and [[apply_port_weights]] interpolate over frequency between the entries. |

The field of port $p$ in a direction is the weighted sum of the element fields, each with the phase of its position,

$$F_p = \sum_i w_{i,p} \, F_i \, e^{-j 2\pi f d_i / c}$$

where $d_i = -\hat{r} \cdot x_i$ is the distance of element $i$ at position $x_i$ from the wavefront plane through the
origin, negative for elements closer to the source, $\hat{r}$ the unit vector toward the source, $f$ the frequency and
$c$ the propagation speed.<br><br>

**Functions by task**:

| Task | Functions |
| ---- | --------- |
| Create | [[generate_antenna]], [[generate_irs]], [[generate_speaker]], [[qdant_read]] |
| Evaluate | [[interpolate_pattern]], [[calc_directivity]], [[calc_beamwidth]], [[calc_aperture]] |
| Transform | [[apply_port_weights]], [[rotate_pattern]], [[trim_pattern]] |
| Edit and combine | [[join_arrays]], [[copy_element]], [[set_element_pos]] |
| Check, store, show | [[is_valid]], [[qdant_write]], [[export_pattern_obj]] |

**Conventions**:

- **File format**: Antenna arrays are stored in the [QDANT file format](formats.html#qdant).
SECTION_DESC!*/

/*!MD
# arrayant<++>
Class for storing and manipulating an array of antenna or acoustic elements

- An antenna or acoustic array: the patterns of its elements on an azimuth and elevation grid, the element positions
  and the port weights (section overview, "Terms")
- Created by [[generate_antenna]], [[generate_irs]], [[generate_speaker]] and [[qdant_read]]; the other functions of
  this section and the channel functions take it; a multi-frequency antenna array is a `std::vector` of arrayants

## Attributes:<br>
| Attribute                                     | Size                                   | Description                                                    |
| --------------------------------------------- | -------------------------------------- | -------------------------------------------------------------- |
| `arma::Cube<std::complex<dtype>> e_theta`     | `[n_elevation, n_azimuth, n_elements]` | e-theta (vertical) field                                       |
| `arma::Cube<std::complex<dtype>> e_phi`       | `[n_elevation, n_azimuth, n_elements]` | e-phi (horizontal) field                                       |
| `arma::Col<dtype> azimuth_grid`               | `[n_azimuth]`                          | Azimuth angles in rad, in $[-\pi, \pi]$, strictly increasing |
| `arma::Col<dtype> elevation_grid`             | `[n_elevation]`                        | Elevation angles in rad, in $[-\pi/2, \pi/2]$, strictly increasing |
| `arma::Mat<dtype> element_pos`                | `[3, n_elements]` or empty             | Element positions relative to the phase center, in m           |
| `arma::Mat<std::complex<dtype>> port_weights` | `[n_elements, n_ports]` or empty       | Port weights                                                   |
| `dtype center_freq`                           | scalar                                 | Center frequency in Hz, >= 0, or NaN; 0 or NaN: no phase between the elements; default 299792458 |
| `std::string name`                            | string                                 | Name of the antenna array object                               |

## Member functions:<br>
| Function                                                  | Description                                                                                                                                                         |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `.n_elevation()`                                          | Number of elevation angles                                                                                                                                          |
| `.n_azimuth()`                                            | Number of azimuth angles                                                                                                                                            |
| `.n_elements()`                                           | Number of antenna elements                                                                                                                                          |
| `.n_ports()`                                              | Number of ports (columns of port weights)                                                                                                                        |
| `.reset()`                                                | Empties all data; `center_freq` returns to its default, `name` is kept                                                                                              |
| `.set_size(n_elevation, n_azimuth, n_elements, n_ports)`  | Resizes all members (`arma::uword` sizes); no-op if they match; a resized `element_pos` is zero, a resized `port_weights` identity, resized field data undefined |
| `.is_valid()`                                             | `std::string`: empty if the object is valid, else an error message                                                                                                  |

## Notes:
- **Empty members**: all functions give the same results for an empty `element_pos` and empty port weights as for
  zeros and identity, except the IRS array of [[get_channels_irs]], whose port weights hold the IRS weights and must be
  given
- **Multi-frequency**: in a multi-frequency vector all entries use the same form, either empty or given (see
  [[is_valid]])
- **Value range**: field values and port weights must be finite with magnitudes below about 1e18; larger values overflow
  in the interpolation and in the channel functions and give NaN results
- **Validation**: `is_valid()` always checks the data: sizes of all members, ranges and order of the angle grids, sizes
  of element positions and port weights, and `center_freq`. A passing check marks the object as validated: the library
  functions then skip the full check, except for `center_freq`, which is always tested, as long as no data member was
  reallocated or resized; values changed in place after the check are not seen by them
- **Threads and copies**: the mark is updated atomically, so `is_valid()` may be called while other threads read the
  object; a copy is marked if its source passes the full check, a moved-to object takes over the mark of its source

## See also:
- [[is_valid]] (checks a multi-frequency vector)
- [[generate_antenna]], [[generate_speaker]] (create arrays)
- [[qdant_read]], [[qdant_write]] (load and store arrays)
MD!*/

template <typename dtype>
arma::uword quadriga_lib::arrayant<dtype>::n_elevation() const
{
    return e_theta.n_rows;
}
template <typename dtype>
arma::uword quadriga_lib::arrayant<dtype>::n_azimuth() const
{
    return e_theta.n_cols;
}
template <typename dtype>
arma::uword quadriga_lib::arrayant<dtype>::n_elements() const
{
    return e_theta.n_slices;
}
template <typename dtype>
arma::uword quadriga_lib::arrayant<dtype>::n_ports() const
{
    return port_weights.empty() ? e_theta.n_slices : port_weights.n_cols;
}

// Empties all members
template <typename dtype>
void quadriga_lib::arrayant<dtype>::reset()
{
    if (azimuth_grid.n_elem != 0)
        azimuth_grid.reset();

    if (elevation_grid.n_elem != 0)
        elevation_grid.reset();

    if (e_theta.n_elem != 0)
        e_theta.reset();

    if (e_phi.n_elem != 0)
        e_phi.reset();

    if (element_pos.n_elem != 0)
        element_pos.reset();

    if (port_weights.n_elem != 0)
        port_weights.reset();

    center_freq = dtype(qd_speed_of_light);
}

template <typename dtype>
void quadriga_lib::arrayant<dtype>::set_size(arma::uword n_elevation, arma::uword n_azimuth,
                                             arma::uword n_elements, arma::uword n_ports)
{
    azimuth_grid.set_size(n_azimuth);
    elevation_grid.set_size(n_elevation);
    e_theta.set_size(n_elevation, n_azimuth, n_elements);
    e_phi.set_size(n_elevation, n_azimuth, n_elements);

    // Zeroed / identity only when the size changes

    if (element_pos.n_rows != 3 || element_pos.n_cols != n_elements)
        element_pos.zeros(3, n_elements);

    if (port_weights.n_rows != n_elements || port_weights.n_cols != n_ports)
        port_weights.eye(n_elements, n_ports);
}

// A passing check marks the object as validated
template <typename dtype>
std::string quadriga_lib::arrayant<dtype>::is_valid() const
{
    std::string error_message = qd_arrayant_check(*this);
    if (error_message.empty())
        qd_arrayant_mark_valid(*this);
    return error_message;
}

// The source gets the full check (read only), so a mark that no longer fits the data is not passed on.
template <typename dtype>
quadriga_lib::arrayant<dtype>::arrayant(const arrayant &other)
{
    *this = other;
}

template <typename dtype>
quadriga_lib::arrayant<dtype> &quadriga_lib::arrayant<dtype>::operator=(const arrayant &other)
{
    if (this == &other)
        return *this;
    qd_arrayant_clear_mark(*this); // Cleared first: a member copy that throws leaves an unmarked object
    name = other.name;
    e_theta = other.e_theta, e_phi = other.e_phi;
    azimuth_grid = other.azimuth_grid, elevation_grid = other.elevation_grid;
    element_pos = other.element_pos, port_weights = other.port_weights;
    center_freq = other.center_freq;
    if (qd_arrayant_check(other).empty())
        qd_arrayant_mark_valid(*this);
    return *this;
}

// Move: Armadillo takes over heap memory but copies small members (up to 16 values are stored inside the object),
// so data pointers can change. The target of a marked source is marked with its own pointers (no check, the target
// takes over the data of the source); the source loses its mark.
template <typename dtype>
quadriga_lib::arrayant<dtype>::arrayant(arrayant &&other) noexcept
{
    *this = std::move(other);
}

template <typename dtype>
quadriga_lib::arrayant<dtype> &quadriga_lib::arrayant<dtype>::operator=(arrayant &&other) noexcept
{
    if (this == &other)
        return *this;
    const bool marked = qd_arrayant_cache_matches(other);
    qd_arrayant_clear_mark(*this), qd_arrayant_clear_mark(other);
    name = std::move(other.name);
    e_theta = std::move(other.e_theta), e_phi = std::move(other.e_phi);
    azimuth_grid = std::move(other.azimuth_grid), elevation_grid = std::move(other.elevation_grid);
    element_pos = std::move(other.element_pos), port_weights = std::move(other.port_weights);
    center_freq = other.center_freq;
    if (marked)
        qd_arrayant_mark_valid(*this);
    return *this;
}

// The validity cache must not need a lock (concurrent is_valid and quick checks; no libatomic)
static_assert(std::atomic<const void *>::is_always_lock_free,
              "Atomic pointers are not lock-free on this platform.");

template class quadriga_lib::arrayant<float>;
template class quadriga_lib::arrayant<double>;

// Checks of is_valid; per entry the public check (marks), the read-only full check or the read-only
// quick check
enum class qd_vec_check { mark, full, quick };
template <typename dtype>
static std::string qd_arrayant_vec_validate(const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec, qd_vec_check mode)
{
    auto check = [mode](const quadriga_lib::arrayant<dtype> &ant)
    {
        return mode == qd_vec_check::mark ? ant.is_valid()
                                            : (mode == qd_vec_check::full ? qd_arrayant_check(ant) : qd_arrayant_is_valid_quick(ant));
    };

    if (arrayant_vec.empty())
        return std::string("The vector is empty.");

    // Validate the reference entry
    std::string err = check(arrayant_vec[0]);
    if (!err.empty())
        return std::string("Entry 0: ") + err;

    // Reference dimensions and pointers from the first entry
    arma::uword n_el_ref = arrayant_vec[0].n_elevation();
    arma::uword n_az_ref = arrayant_vec[0].n_azimuth();
    arma::uword n_elements_ref = arrayant_vec[0].n_elements();
    arma::uword n_cpl_rows_ref = arrayant_vec[0].port_weights.n_rows;
    arma::uword n_cpl_cols_ref = arrayant_vec[0].port_weights.n_cols;
    bool has_element_pos_ref = !arrayant_vec[0].element_pos.empty();

    for (size_t i = 1; i < arrayant_vec.size(); ++i)
    {
        std::string idx = std::to_string(i);

        // Validate individual entry
        err = check(arrayant_vec[i]);
        if (!err.empty())
            return std::string("Entry ") + idx + ": " + err;

        // Check angular grid sizes
        if (arrayant_vec[i].n_elevation() != n_el_ref)
            return std::string("Entry ") + idx + ": Number of elevation angles (" +
                   std::to_string(arrayant_vec[i].n_elevation()) + ") does not match the first entry (" +
                   std::to_string(n_el_ref) + ").";

        if (arrayant_vec[i].n_azimuth() != n_az_ref)
            return std::string("Entry ") + idx + ": Number of azimuth angles (" +
                   std::to_string(arrayant_vec[i].n_azimuth()) + ") does not match the first entry (" +
                   std::to_string(n_az_ref) + ").";

        // Check angular grid values
        const dtype *az_ref = arrayant_vec[0].azimuth_grid.memptr();
        const dtype *az_cur = arrayant_vec[i].azimuth_grid.memptr();
        for (arma::uword k = 0; k < n_az_ref; ++k)
            if (az_ref[k] != az_cur[k])
                return std::string("Entry ") + idx + ": Azimuth grid values do not match the first entry.";

        const dtype *el_ref = arrayant_vec[0].elevation_grid.memptr();
        const dtype *el_cur = arrayant_vec[i].elevation_grid.memptr();
        for (arma::uword k = 0; k < n_el_ref; ++k)
            if (el_ref[k] != el_cur[k])
                return std::string("Entry ") + idx + ": Elevation grid values do not match the first entry.";

        // Check number of elements
        if (arrayant_vec[i].n_elements() != n_elements_ref)
            return std::string("Entry ") + idx + ": Number of elements (" +
                   std::to_string(arrayant_vec[i].n_elements()) + ") does not match the first entry (" +
                   std::to_string(n_elements_ref) + ").";

        // Check element positions
        bool has_element_pos_cur = !arrayant_vec[i].element_pos.empty();
        if (has_element_pos_ref != has_element_pos_cur)
            return std::string("Entry ") + idx + ": Presence of element_pos does not match the first entry.";

        if (has_element_pos_ref && has_element_pos_cur)
        {
            if (arrayant_vec[i].element_pos.n_rows != arrayant_vec[0].element_pos.n_rows ||
                arrayant_vec[i].element_pos.n_cols != arrayant_vec[0].element_pos.n_cols)
                return std::string("Entry ") + idx + ": Size of element_pos does not match the first entry.";

            const dtype *pos_ref = arrayant_vec[0].element_pos.memptr();
            const dtype *pos_cur = arrayant_vec[i].element_pos.memptr();
            arma::uword n_pos = arrayant_vec[0].element_pos.n_elem;
            for (arma::uword k = 0; k < n_pos; ++k)
                if (pos_ref[k] != pos_cur[k])
                    return std::string("Entry ") + idx + ": Element positions do not match the first entry.";
        }

        // Check port weights shape
        if (arrayant_vec[i].port_weights.n_rows != n_cpl_rows_ref ||
            arrayant_vec[i].port_weights.n_cols != n_cpl_cols_ref)
            return std::string("Entry ") + idx + ": Port weights size (" +
                   std::to_string(arrayant_vec[i].port_weights.n_rows) + "x" +
                   std::to_string(arrayant_vec[i].port_weights.n_cols) + ") does not match the first entry (" +
                   std::to_string(n_cpl_rows_ref) + "x" + std::to_string(n_cpl_cols_ref) + ").";
    }

    return std::string("");
}

/*!MD
# is_valid
Validate a vector of arrayant objects for multi-frequency consistency

- Checks that the entries can be used together as one multi-frequency antenna array and stops at the first error
- Each entry gets the full check of its `is_valid` member, which marks a passing entry as validated. It is then compared
  with the first entry: size and values of the angle grids, number of elements, element positions, size of the port
  weights
- All entries must use the same form for `element_pos` and `port_weights`: all empty or all given;
  a mix of empty members and explicit zeros or identity is rejected
- Pattern data, `center_freq` and port weight values are not compared, since they vary with frequency

## Declaration:
```
std::string quadriga_lib::is_valid(
        const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec);
```

## Input:
- **`arrayant_vec`** — Vector of arrayant objects to validate; an empty vector is reported as invalid

## Returns:
- Empty string if valid; otherwise a message that names the failing entry and property, such as
  `"Entry 3: Azimuth grid values do not match the first entry."`

## See also:
- [[arrayant]] (its `is_valid()` member checks a single object)
- [[set_element_pos]] (keeps the positions of all entries equal)
- [[generate_speaker]] (typical source of multi-frequency antenna arrayant vectors)
MD!*/

template <typename dtype>
std::string quadriga_lib::is_valid(const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec)
{
    return qd_arrayant_vec_validate(arrayant_vec, qd_vec_check::mark);
}

template <typename dtype>
std::string qd_arrayant_vec_is_valid_quick(const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec)
{
    return qd_arrayant_vec_validate(arrayant_vec, qd_vec_check::quick);
}

template <typename dtype>
std::string qd_arrayant_vec_check(const std::vector<quadriga_lib::arrayant<dtype>> &arrayant_vec)
{
    return qd_arrayant_vec_validate(arrayant_vec, qd_vec_check::full);
}

template std::string quadriga_lib::is_valid(const std::vector<quadriga_lib::arrayant<float>> &);
template std::string quadriga_lib::is_valid(const std::vector<quadriga_lib::arrayant<double>> &);
template std::string qd_arrayant_vec_is_valid_quick(const std::vector<quadriga_lib::arrayant<float>> &);
template std::string qd_arrayant_vec_is_valid_quick(const std::vector<quadriga_lib::arrayant<double>> &);
template std::string qd_arrayant_vec_check(const std::vector<quadriga_lib::arrayant<float>> &);
template std::string qd_arrayant_vec_check(const std::vector<quadriga_lib::arrayant<double>> &);
