// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef qd_helpers_python_hpp
#define qd_helpers_python_hpp

#include <any>
#include <armadillo>
#include <string>
#include <cstring>
#include <stdexcept>
#include <memory>
#include <type_traits>
#include <cstdint>
#include <cmath>
#include <limits>
#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstring>
#include <unordered_map>

namespace py = pybind11;

// -------------------------------- integer scalar arguments --------------------------------

// Native integer scalars of the wrappers (arma::uword, arma::sword, size_t, int, unsigned): pybind11 reads any object
// that converts with int() except a Python float, so Decimal("2.9"), np.float32(2.9) and True were read as 2, 2 and 1.
// These casters take Python integers and objects with __index__ (NumPy integers) in the range of the type; anything
// else, bool included, fails like a Python float, with pybind11's TypeError. They must be visible before any use of
// these types in a Python translation unit, so this header comes first after the pybind11 headers.
namespace pybind11::detail
{
    template <typename T>
    struct qd_python_int_caster
    {
        PYBIND11_TYPE_CASTER(T, const_name("int"));
        bool load(handle src, bool)
        {
            if (!src || PyBool_Check(src.ptr()) || PyFloat_Check(src.ptr()) || !PyIndex_Check(src.ptr()))
                return false;
            const char *type = Py_TYPE(src.ptr())->tp_name; // NumPy before 2.3 reads np.True_ as 1, with a warning only
            if (std::strcmp(type, "numpy.bool") == 0 || std::strcmp(type, "numpy.bool_") == 0)
                return false;
            const object i = reinterpret_steal<object>(PyNumber_Index(src.ptr()));
            bool ok = (bool)i;
            if constexpr (std::is_signed_v<T>)
            {
                const long long v = ok ? PyLong_AsLongLong(i.ptr()) : 0;
                ok = ok && !(v == -1 && PyErr_Occurred()) && v >= (long long)std::numeric_limits<T>::lowest() &&
                     v <= (long long)std::numeric_limits<T>::max();
                value = (T)v;
            }
            else
            {
                const unsigned long long v = ok ? PyLong_AsUnsignedLongLong(i.ptr()) : 0; // negative values raise
                ok = ok && !(v == (unsigned long long)-1 && PyErr_Occurred()) && v <= (unsigned long long)std::numeric_limits<T>::max();
                value = (T)v;
            }
            if (!ok)
                PyErr_Clear();
            return ok;
        }
        static handle cast(T v, return_value_policy, handle)
        {
            if constexpr (std::is_signed_v<T>)
                return PyLong_FromLongLong((long long)v);
            else
                return PyLong_FromUnsignedLongLong((unsigned long long)v);
        }
    };
    template <>
    class type_caster<unsigned long long> : public qd_python_int_caster<unsigned long long> {};
    template <>
    class type_caster<long long> : public qd_python_int_caster<long long> {};
    template <>
    class type_caster<unsigned long> : public qd_python_int_caster<unsigned long> {};
    template <>
    class type_caster<unsigned int> : public qd_python_int_caster<unsigned int> {};
    template <>
    class type_caster<int> : public qd_python_int_caster<int> {};
}

// -------------------------------- qd_python_copy2numpy --------------------------------

// copy2numpy, copy2list and stack2numpy copy Armadillo data into new numpy arrays, cast from dtype to dtype_numpy

// arma::Col -> numpy array, optional element selection
template <typename dtype, typename dtype_numpy = dtype>
static inline py::array_t<dtype_numpy> qd_python_copy2numpy(const arma::Col<dtype> *input,
                                                     const arma::uvec &i_elem = {},
                                                     bool transpose = false)
{
    if (input == nullptr)
        throw std::invalid_argument("Input must not be null.");

    const bool select = !i_elem.empty();
    const py::ssize_t n = (py::ssize_t)(select ? i_elem.n_elem : input->n_elem), n_bytes = sizeof(dtype_numpy);
    const std::vector<py::ssize_t> shape = transpose ? std::vector<py::ssize_t>{1, n} : std::vector<py::ssize_t>{n};
    const std::vector<py::ssize_t> strides = transpose ? std::vector<py::ssize_t>{n * n_bytes, n_bytes} : std::vector<py::ssize_t>{n_bytes};
    py::array_t<dtype_numpy> output(shape, strides);
    dtype_numpy *p_out = output.mutable_data();
    const dtype *p_in = input->memptr();

    for (py::ssize_t k = 0; k < n; ++k)
    {
        const size_t idx = select ? i_elem[k] : (size_t)k;
        if (select && idx >= input->n_elem)
            throw std::out_of_range("Index out of bound.");
        p_out[k] = (dtype_numpy)p_in[idx];
    }
    return output;
}

// arma::Mat -> numpy array, optional column selection
template <typename dtype, typename dtype_numpy = dtype>
static inline py::array_t<dtype_numpy> qd_python_copy2numpy(const arma::Mat<dtype> *input,
                                                     const arma::uvec &i_col = {})
{
    if (input == nullptr)
        throw std::invalid_argument("Input must not be null.");

    const bool select = !i_col.empty();
    const size_t n_cols = select ? i_col.n_elem : input->n_cols, n_rows = input->n_rows;
    const size_t n_bytes = sizeof(dtype_numpy);
    std::array<py::ssize_t, 2> shape = {(py::ssize_t)n_rows, (py::ssize_t)n_cols};
    std::array<py::ssize_t, 2> strides = {(py::ssize_t)n_bytes, py::ssize_t(n_rows * n_bytes)};
    py::array_t<dtype_numpy> output(shape, strides);
    dtype_numpy *p_out = output.mutable_data();

    for (size_t c = 0; c < n_cols; ++c)
    {
        const size_t src_col = select ? i_col[c] : c;
        if (select && src_col >= input->n_cols)
            throw std::out_of_range("Index out of bound.");
        const dtype *p_in = input->colptr(src_col);
        dtype_numpy *dc = p_out + c * n_rows;
        for (size_t i = 0; i < n_rows; ++i)
            dc[i] = (dtype_numpy)p_in[i];
    }
    return output;
}

// arma::Cube -> numpy array, optional slice selection
template <typename dtype, typename dtype_numpy = dtype>
static inline py::array_t<dtype_numpy> qd_python_copy2numpy(const arma::Cube<dtype> *input,
                                                     const arma::uvec &i_slice = {})
{
    if (input == nullptr)
        throw std::invalid_argument("Input must not be null.");

    const bool select = !i_slice.empty();
    const size_t n_rows = input->n_rows, n_cols = input->n_cols, n_slices = select ? i_slice.n_elem : input->n_slices;
    const size_t slice_size = n_rows * n_cols, n_bytes = sizeof(dtype_numpy);
    std::array<py::ssize_t, 3> shape = {(py::ssize_t)n_rows, (py::ssize_t)n_cols, (py::ssize_t)n_slices};
    std::array<py::ssize_t, 3> strides = {(py::ssize_t)n_bytes, py::ssize_t(n_rows * n_bytes), py::ssize_t(slice_size * n_bytes)};
    py::array_t<dtype_numpy> output(shape, strides);
    dtype_numpy *p_out = output.mutable_data();

    for (size_t s = 0; s < n_slices; ++s)
    {
        const size_t src_slice = select ? i_slice[s] : s;
        if (select && src_slice >= input->n_slices)
            throw std::out_of_range("Index out of bound.");
        const dtype *p_in = input->slice_memptr(src_slice);
        dtype_numpy *ds = p_out + s * slice_size;
        for (size_t e = 0; e < slice_size; ++e)
            ds[e] = (dtype_numpy)p_in[e];
    }
    return output;
}

// std::vector of arma::Col/Mat/Cube -> list of numpy arrays (qd_python_copy2numpy), optional selection via i_vec
template <typename dtype_arma, typename dtype_numpy = typename dtype_arma::elem_type>
static inline py::list qd_python_copy2list(const std::vector<dtype_arma> *input,
                                    const arma::uvec &i_vec = {})
{
    if (input == nullptr)
        throw std::invalid_argument("Input must not be null.");

    using dtype = typename dtype_arma::elem_type;
    py::list output;
    if (i_vec.empty())
        for (size_t ind = 0; ind < input->size(); ++ind)
            output.append(qd_python_copy2numpy<dtype, dtype_numpy>(&input->at(ind)));
    else
        for (auto ind : i_vec)
        {
            if (ind >= input->size())
                throw std::out_of_range("Index out of bound.");
            output.append(qd_python_copy2numpy<dtype, dtype_numpy>(&input->at(ind)));
        }
    return output;
}

static inline py::list qd_python_copy2list(const std::vector<std::string> &input, // Vector of strings
                                    const arma::uvec &i_vec = {})          // Optional elements to copy
{
    py::list output;
    if (i_vec.empty())
        for (const auto &element : input)
            output.append(element);
    else
        for (auto ind : i_vec)
        {
            if (ind >= input.size())
                throw std::out_of_range("Index out of bound.");
            output.append(input.at(ind));
        }
    return output;
}

// --- Stack std::vector types to additional dimension ---

// Stack a vector of Cols, Mats or Cubes into a numpy array with one more dimension (frames = vector index); entries
// smaller than the largest one are zero-padded; optional frame selection via i_vec; an empty vector gives an empty
// array
template <typename dtype_arma, typename dtype_numpy = typename dtype_arma::elem_type>
static inline py::array_t<dtype_numpy> qd_python_stack2numpy(const std::vector<dtype_arma> *input,
                                                      const arma::uvec &i_vec = {})
{
    using dtype = typename dtype_arma::elem_type;
    if (input == nullptr || input->empty())
        return py::array_t<dtype_numpy>();

    const bool select = !i_vec.empty();
    const size_t n_frames = select ? (size_t)i_vec.n_elem : input->size();
    auto src = [&](size_t f) -> const dtype_arma &
    { return (*input)[select ? (size_t)i_vec[f] : f]; };
    if (select)
        for (size_t f = 0; f < n_frames; ++f)
            if (i_vec[f] >= input->size())
                throw std::out_of_range("Index out of bound.");

    // Largest size over the selected frames (a Col counts its elements as rows)
    size_t n_rows = 0, n_cols = 0, n_slices = 0;
    bool ragged = false;
    for (size_t f = 0; f < n_frames; ++f)
    {
        const dtype_arma &x = src(f);
        size_t r = x.n_rows, c = 1, s = 1;
        if constexpr (!arma::is_Col<dtype_arma>::value)
            c = x.n_cols;
        if constexpr (arma::is_Cube<dtype_arma>::value)
            s = x.n_slices;
        if (f > 0 && (r != n_rows || c != n_cols || s != n_slices))
            ragged = true;
        n_rows = std::max(n_rows, r), n_cols = std::max(n_cols, c), n_slices = std::max(n_slices, s);
    }

    const py::ssize_t n_bytes = sizeof(dtype_numpy);
    const size_t out_slice = n_rows * n_cols, out_frame = out_slice * n_slices;
    std::vector<py::ssize_t> shape = {(py::ssize_t)n_rows}, strides = {n_bytes};
    if constexpr (!arma::is_Col<dtype_arma>::value)
        shape.push_back((py::ssize_t)n_cols), strides.push_back(py::ssize_t(n_rows * n_bytes));
    if constexpr (arma::is_Cube<dtype_arma>::value)
        shape.push_back((py::ssize_t)n_slices), strides.push_back(py::ssize_t(out_slice * n_bytes));
    shape.push_back((py::ssize_t)n_frames), strides.push_back(py::ssize_t(out_frame * n_bytes));
    py::array_t<dtype_numpy> output(shape, strides);
    dtype_numpy *p_out = output.mutable_data();
    if (ragged)
        std::fill_n(p_out, out_frame * n_frames, dtype_numpy{});

    for (size_t f = 0; f < n_frames; ++f)
    {
        const dtype_arma &x = src(f);
        size_t c = 1, s = 1;
        if constexpr (!arma::is_Col<dtype_arma>::value)
            c = x.n_cols;
        if constexpr (arma::is_Cube<dtype_arma>::value)
            s = x.n_slices;
        const dtype *p_in = x.memptr();
        for (size_t k = 0; k < s; ++k)
            for (size_t j = 0; j < c; ++j)
            {
                dtype_numpy *dc = p_out + f * out_frame + k * out_slice + j * n_rows;
                const dtype *sc = p_in + (k * c + j) * x.n_rows;
                for (size_t i = 0; i < x.n_rows; ++i)
                    dc[i] = (dtype_numpy)sc[i];
            }
    }
    return output;
}

// -------------------------------- qd_python_init_output --------------------------------

// Checks that the strides and the byte size of an output array fit py::ssize_t; zero extents are skipped, so that
// the strides of the other dimensions are checked as well
static inline void qd_python_check_output_size(std::initializer_list<arma::uword> dims, size_t elem_size)
{
    const unsigned long long limit = (unsigned long long)PY_SSIZE_T_MAX;
    unsigned long long n = (unsigned long long)elem_size;
    for (const arma::uword d : dims)
        if (d != 0)
        {
            if ((unsigned long long)d > limit / n)
                throw std::invalid_argument("Output array is too large.");
            n *= (unsigned long long)d;
        }
}

template <typename dtype>
static inline py::array_t<dtype> qd_python_init_output(arma::uword n_elem,
                                                arma::Col<dtype> *wrapper = nullptr)
{
    qd_python_check_output_size({n_elem}, sizeof(dtype));
    const py::ssize_t n_bytes = (py::ssize_t)sizeof(dtype);

    std::array<py::ssize_t, 1> shape = {(py::ssize_t)n_elem};
    std::array<py::ssize_t, 1> strides = {n_bytes};
    py::array_t<dtype> output(shape, strides);

    if (wrapper != nullptr)
    {
        std::destroy_at(wrapper);
        ::new (wrapper) arma::Col<dtype>((dtype *)output.data(), n_elem, false, true);
    }

    return output;
}

template <typename dtype>
static inline py::array_t<dtype> qd_python_init_output(arma::uword n_rows, arma::uword n_cols,
                                                arma::Mat<dtype> *wrapper = nullptr)
{
    qd_python_check_output_size({n_rows, n_cols}, sizeof(dtype));
    const py::ssize_t n_bytes = (py::ssize_t)sizeof(dtype);

    std::array<py::ssize_t, 2> shape = {(py::ssize_t)n_rows, (py::ssize_t)n_cols};
    std::array<py::ssize_t, 2> strides = {n_bytes, (py::ssize_t)n_rows * n_bytes};
    py::array_t<dtype> output(shape, strides);

    if (wrapper != nullptr)
    {
        std::destroy_at(wrapper);
        ::new (wrapper) arma::Mat<dtype>((dtype *)output.data(), n_rows, n_cols, false, true);
    }

    return output;
}

template <typename dtype>
static inline py::array_t<dtype> qd_python_init_output(arma::uword n_rows, arma::uword n_cols, arma::uword n_slices,
                                                arma::Cube<dtype> *wrapper = nullptr)
{
    qd_python_check_output_size({n_rows, n_cols, n_slices}, sizeof(dtype));
    const py::ssize_t n_bytes = (py::ssize_t)sizeof(dtype);

    std::array<py::ssize_t, 3> shape = {(py::ssize_t)n_rows, (py::ssize_t)n_cols, (py::ssize_t)n_slices};
    std::array<py::ssize_t, 3> strides = {n_bytes, (py::ssize_t)n_rows * n_bytes, py::ssize_t(n_rows * n_cols) * n_bytes};
    py::array_t<dtype> output(shape, strides);

    if (wrapper != nullptr)
    {
        std::destroy_at(wrapper);
        ::new (wrapper) arma::Cube<dtype>((dtype *)output.data(), n_rows, n_cols, n_slices, false, true);
    }

    return output;
}

template <typename dtype>
static inline py::array_t<dtype> qd_python_init_output(arma::uword n_rows, arma::uword n_cols, arma::uword n_slices, arma::uword n_frames,
                                                std::vector<arma::Cube<dtype>> *cubes = nullptr)
{
    qd_python_check_output_size({n_rows, n_cols, n_slices, n_frames}, sizeof(dtype));
    const py::ssize_t n_bytes = (py::ssize_t)sizeof(dtype);

    std::array<py::ssize_t, 4> shape = {(py::ssize_t)n_rows, (py::ssize_t)n_cols, (py::ssize_t)n_slices, (py::ssize_t)n_frames};
    std::array<py::ssize_t, 4> strides = {n_bytes, (py::ssize_t)n_rows * n_bytes, py::ssize_t(n_rows * n_cols) * n_bytes, py::ssize_t(n_rows * n_cols * n_slices) * n_bytes};
    py::array_t<dtype> output(shape, strides);

    if (cubes != nullptr)
    {
        cubes->resize(n_frames);
        dtype *base = (dtype *)output.mutable_data();
        size_t frame_stride = (size_t)n_rows * (size_t)n_cols * (size_t)n_slices;
        for (arma::uword i = 0; i < n_frames; ++i)
        {
            std::destroy_at(&(*cubes)[i]);
            ::new (&(*cubes)[i]) arma::Cube<dtype>(base + i * frame_stride, n_rows, n_cols, n_slices, false, true);
        }
    }

    return output;
}

// -------------------------------- qd_python_element_strided --------------------------------

// True if the array can be read with element strides: the data pointer is aligned for dtype, and every dimension
// with more than one entry has a non-negative stride that is a multiple of the item size. Not true for negative
// strides (x[::-1]), fields of packed structured arrays (byte strides like 12 for a float64 field) and unaligned
// buffers.
template <typename dtype>
static inline bool qd_python_has_element_strides(const py::array &input)
{
    if (reinterpret_cast<std::uintptr_t>(input.data()) % alignof(dtype) != 0)
        return false;
    for (py::ssize_t d = 0; d < input.ndim(); ++d)
        if (input.shape(d) > 1 && (input.strides(d) < 0 || input.strides(d) % (py::ssize_t)sizeof(dtype) != 0))
            return false;
    return true;
}

// Returns the input itself if it can be read with element strides, otherwise an aligned Fortran-contiguous copy made
// by numpy. Use before qd_python_get_shape on arrays that come from the user.
template <typename dtype>
static inline py::array_t<dtype> qd_python_element_strided(const py::array_t<dtype> &input)
{
    if (qd_python_has_element_strides<dtype>(input))
        return input;
    constexpr int flags = py::array::f_style | py::array::forcecast | py::detail::npy_api::NPY_ARRAY_ALIGNED_;
    auto output = py::array_t<dtype, flags>::ensure(input);
    if (!output)
        throw std::invalid_argument("Could not convert the input to a contiguous array.");
    return py::array_t<dtype>(output);
}

// -------------------------------- qd_python_get_shape --------------------------------

// 0-2: n_row, n_cols, n_slices
// 3-5: Strides in number of elements (not bytes!)
//   6: Fortran-contiguous (1) or not (0), as numpy's F_CONTIGUOUS flag (including the 4th dim if present)
//   7: Total number of elements
//   8: Total number of bytes
// Optional: n_frames (4th dim, 1 if input is 1D-3D), stride_frames (stride of 4th dim in elements)
// With shape_only = false, the array must have element strides (see qd_python_element_strided).
template <typename dtype>
static inline std::array<size_t, 9> qd_python_get_shape(const py::array_t<dtype> &input, bool shape_only = false,
                                                 size_t *n_frames = nullptr, size_t *stride_frames = nullptr)
{
    auto buf = input.request();
    int nd = (int)buf.ndim;
    const size_t n_bytes = sizeof(dtype);

    if (n_frames == nullptr && nd > 3)
        throw std::invalid_argument("Expected 1D, 2D or 3D array, got " + std::to_string(nd) + "D");

    if (nd > 4)
        throw std::invalid_argument("Expected 1D, 2D, 3D or 4D array, got " + std::to_string(nd) + "D");

    if (nd == 0)
    {
        if (n_frames != nullptr)
            *n_frames = 1;
        if (stride_frames != nullptr)
            *stride_frames = 1;
        return {1, 1, 1, 1, 1, 1, 1, 1, n_bytes};
    }

    std::array<size_t, 9> shape;
    shape[0] = (size_t)buf.shape[0];
    shape[1] = (nd >= 2) ? (size_t)buf.shape[1] : 1;
    shape[2] = (nd >= 3) ? (size_t)buf.shape[2] : 1;

    size_t nf = (nd == 4) ? (size_t)buf.shape[3] : 1;
    if (n_frames != nullptr)
        *n_frames = nf;

    nd = (shape[1] == 1 && shape[2] == 1) ? 1 : (shape[2] == 1 ? 2 : 3);

    if (shape_only)
    {
        if (stride_frames != nullptr)
            *stride_frames = shape[0] * shape[1] * shape[2];
        return shape;
    }

    if (buf.itemsize != (py::ssize_t)n_bytes)
        throw std::invalid_argument("Dtype size mismatch");

    if (!qd_python_has_element_strides<dtype>(input))
        throw std::invalid_argument("Internal error: array strides are not a non-negative multiple of the item size.");

    shape[3] = (size_t)buf.strides[0] / n_bytes;
    shape[4] = (nd >= 2) ? (size_t)buf.strides[1] / n_bytes : shape[0];
    shape[5] = (nd == 3) ? (size_t)buf.strides[2] / n_bytes : shape[0] * shape[1];

    size_t sf = (nf > 1) ? (size_t)buf.strides[3] / n_bytes : shape[0] * shape[1] * shape[2];
    if (stride_frames != nullptr)
        *stride_frames = sf;

    // Fortran-contiguous (including 4th dim if present); numpy's flag also covers the arbitrary strides of
    // dimensions with a single entry, e.g. a C-ordered (n, 1) array
    shape[6] = (input.flags() & py::array::f_style) ? 1 : 0;

    shape[7] = shape[0] * shape[1] * shape[2];           // Total number of elements (per frame)
    shape[8] = shape[0] * shape[1] * shape[2] * n_bytes; // Total number of bytes (per frame)

    return shape;
}

// 0-2: n_row, n_cols, n_slices
// 3-5: Strides in number of elements (not bytes!)
//   6: Fortran-contiguous (1) or C-contiguous (0)
//   7: Total number of elements
//   8: Total number of bytes
template <typename dtype>
static inline std::vector<std::array<size_t, 9>> qd_python_get_list_shape(const py::list &input,
                                                                   std::vector<dtype *> &buffer_pointers,
                                                                   std::vector<py::array_t<dtype>> &owned_arrays)
{
    size_t n_input = input.size();

    std::vector<std::array<size_t, 9>> output;
    buffer_pointers.clear();
    owned_arrays.clear();

    if (n_input == 0)
        return output;

    output.resize(n_input);
    buffer_pointers.resize(n_input);
    owned_arrays.reserve(n_input);

    for (size_t i = 0; i < n_input; ++i)
    {
        py::array array = py::cast<py::array>(input[i]);

        py::array_t<dtype> typed_array;
        if (!py::detail::npy_format_descriptor<dtype>::dtype().is(array.dtype()))
            typed_array = py::array_t<dtype>(array); // implicit cast creates new array
        else
            typed_array = array.cast<py::array_t<dtype>>();
        typed_array = qd_python_element_strided(typed_array);

        output[i] = qd_python_get_shape(typed_array);
        buffer_pointers[i] = const_cast<dtype *>(typed_array.data());
        owned_arrays.push_back(std::move(typed_array)); // store to keep alive
    }
    return output;
}

// -------------------------------- qd_python_copy2arma --------------------------------

// Copies numpy data (shape and element strides from qd_python_get_shape) into a cube

template <typename dtype>
static inline void qd_python_copy2arma(const dtype *src, const std::array<size_t, 9> &shape,
                                arma::Cube<dtype> &output)
{
    const size_t nr = shape[0];
    const size_t nc = shape[1];
    const size_t ns = shape[2];

    output.set_size(nr, nc, ns);

    dtype *dst = output.memptr();

    if (shape[6] == 1)
    {
        if (shape[8]) // No memcpy for empty arrays (null data pointer)
            std::memcpy(dst, src, shape[8]);
    }
    else
        for (size_t is = 0; is < ns; ++is)
            for (size_t ic = 0; ic < nc; ++ic)
            {
                size_t dst_offset = is * (nr * nc) + ic * nr;
                size_t src_offset = is * shape[5] + ic * shape[4];
                for (size_t ir = 0; ir < nr; ++ir)
                    dst[dst_offset + ir] = src[src_offset + ir * shape[3]];
            }
}

template <typename dtype>
static inline void qd_python_copy2arma(const py::array_t<dtype> &input, arma::Cube<dtype> &output)
{
    const auto array = qd_python_element_strided(input);
    auto shape = qd_python_get_shape(array);
    const dtype *src = array.data();
    qd_python_copy2arma(src, shape, output);
}

// -------------------------------- qd_python_numpy2arma --------------------------------

// Convert a numpy array to an Armadillo object.
// - view = false: the data is copied.
// - view = true: the Armadillo object aliases the numpy memory (copy_aux_mem = false, strict = true) when the array
//   is Fortran-contiguous and aligned; otherwise the data is copied. view = true, strict = true throws instead of
//   copying. Empty arrays give an empty object (nothing to alias).
// - What may be aliased, by overload:
//   - `const py::array_t<dtype> &` (an lvalue): the array the call site holds, e.g. a wrapper parameter. If pybind11
//     had to convert the caller's object (other dtype, list, scalar), this is the converted array, which pybind11
//     keeps in its argument caster until the wrapped function returns.
//   - `py::array_t<dtype> &&` (a temporary): never aliased, always copied, since the temporary is released before
//     the result is used.
//   - `const py::handle &`: aliased only when the object already is an ndarray of dtype (no conversion, the caller's
//     own array); everything else is converted into a temporary and copied.
// - Rules for code that uses view = true: an aliased object is read-only (never written, resized or assigned to),
//   it must not outlive the wrapper call or be stored in a returned object, and its source array must stay
//   referenced while the GIL is released (other threads may remove list entries or dict values). Read-only numpy
//   arrays (flags.writeable = False) are aliased for reading as well.

// True if an Armadillo object may alias the memory of 'input'
template <typename dtype>
static inline bool qd_python_can_alias(const py::array_t<dtype> &input)
{
    const int flags = input.flags();
    return (flags & py::array::f_style) && (flags & py::detail::npy_api::NPY_ARRAY_ALIGNED_);
}

static inline void qd_python_no_view_error()
{
    throw std::invalid_argument("Could not obtain memory view, possibly due to mismatching strides.");
}

template <typename dtype>
static inline arma::Col<dtype> qd_python_numpy2arma_Col(const py::array_t<dtype> &input,
                                                 bool view = false, bool strict = false,
                                                 std::string var_name = "", arma::uword n_elem = 0)
{
    const auto shape = qd_python_get_shape(input, true);
    const arma::uword n = (arma::uword)(shape[0] * shape[1] * shape[2]);
    if (n_elem != 0 && n != n_elem)
    {
        if (var_name.empty())
            throw std::invalid_argument("Incorrect number of elements.");
        else
            throw std::invalid_argument("Input '" + var_name + "' has incorrect number of elements.");
    }
    if (n == 0)
        return arma::Col<dtype>();
    if (view && qd_python_can_alias(input))
        return arma::Col<dtype>(const_cast<dtype *>(input.data()), n, false, true);
    if (view && strict)
        qd_python_no_view_error();

    arma::Col<dtype> output(n, arma::fill::none);
    arma::Cube<dtype> wrapper(output.memptr(), shape[0], shape[1], shape[2], false, true);
    qd_python_copy2arma(input, wrapper);
    return output;
}

template <typename dtype>
static inline arma::Col<dtype> qd_python_numpy2arma_Col(py::array_t<dtype> &&input,
                                                 bool view = false, bool strict = false,
                                                 std::string var_name = "", arma::uword n_elem = 0)
{
    const py::array_t<dtype> &array = input;
    if (view && strict && array.size() != 0)
        qd_python_no_view_error();
    return qd_python_numpy2arma_Col(array, false, false, var_name, n_elem);
}

template <typename dtype>
static inline arma::Mat<dtype> qd_python_numpy2arma_Mat(const py::array_t<dtype> &input, bool view = false, bool strict = false)
{
    const auto shape = qd_python_get_shape(input, true);
    const arma::uword n_rows = (arma::uword)shape[0], n_cols = (arma::uword)(shape[1] * shape[2]);
    if (n_rows * n_cols == 0)
        return arma::Mat<dtype>(n_rows, n_cols);
    if (view && qd_python_can_alias(input))
        return arma::Mat<dtype>(const_cast<dtype *>(input.data()), n_rows, n_cols, false, true);
    if (view && strict)
        qd_python_no_view_error();

    arma::Mat<dtype> output(n_rows, n_cols, arma::fill::none);
    arma::Cube<dtype> wrapper(output.memptr(), shape[0], shape[1], shape[2], false, true);
    qd_python_copy2arma(input, wrapper);
    return output;
}

template <typename dtype>
static inline arma::Mat<dtype> qd_python_numpy2arma_Mat(py::array_t<dtype> &&input, bool view = false, bool strict = false)
{
    const py::array_t<dtype> &array = input;
    if (view && strict && array.size() != 0)
        qd_python_no_view_error();
    return qd_python_numpy2arma_Mat(array, false, false);
}

template <typename dtype>
static inline arma::Cube<dtype> qd_python_numpy2arma_Cube(const py::array_t<dtype> &input, bool view = false, bool strict = false)
{
    const auto shape = qd_python_get_shape(input, true);
    if (shape[0] * shape[1] * shape[2] == 0)
        return arma::Cube<dtype>(shape[0], shape[1], shape[2]);
    if (view && qd_python_can_alias(input))
        return arma::Cube<dtype>(const_cast<dtype *>(input.data()), shape[0], shape[1], shape[2], false, true);
    if (view && strict)
        qd_python_no_view_error();

    arma::Cube<dtype> output(shape[0], shape[1], shape[2], arma::fill::none);
    qd_python_copy2arma(input, output);
    return output;
}

template <typename dtype>
static inline arma::Cube<dtype> qd_python_numpy2arma_Cube(py::array_t<dtype> &&input, bool view = false, bool strict = false)
{
    const py::array_t<dtype> &array = input;
    if (view && strict && array.size() != 0)
        qd_python_no_view_error();
    return qd_python_numpy2arma_Cube(array, false, false);
}

// Integer input given in another dtype (int64 or float array, list, scalar): checked, so that a negative, fractional or
// non-finite entry cannot wrap or truncate silently. Every entry must be an integer from the lowest to the largest value
// of dtype, else std::invalid_argument naming the input.
// - Integer sources (Python integers, int and uint arrays, also beyond 2^53) are compared and converted exactly; float
//   sources are exact integers in double. Python integers beyond the 64-bit range are out of range.
// - Lists, tuples and object arrays: every entry must be a whole real number (int, float, NumPy integer or float
//   scalar, Decimal, Fraction). Bool, complex, string, datetime64 and timedelta64 values are rejected, also as arrays.
// - 'alloc(n)' gives the memory for n values (Fortran order) of dtype; the shape of the input is returned
template <typename dtype>
static inline std::string qd_python_integer_range(const std::string &var_name)
{
    return std::string("Input '") + var_name + "' must contain integers from " +
           std::to_string((long long)std::numeric_limits<dtype>::lowest()) + " to " +
           (std::is_signed_v<dtype> ? std::to_string((long long)std::numeric_limits<dtype>::max())
                                    : std::to_string((unsigned long long)std::numeric_limits<dtype>::max())) + ".";
}

template <typename dtype, typename S, typename Alloc>
static inline std::array<size_t, 9> qd_python_integers_write(const py::array_t<S, py::array::f_style | py::array::forcecast> &src_f,
                                                             Alloc alloc, const std::string &var_name)
{
    const py::array_t<S> src(src_f);
    const auto shape = qd_python_get_shape(src, true);
    const S *in = src.data();
    dtype *out = alloc((arma::uword)src.size());
    const std::string range = qd_python_integer_range<dtype>(var_name);
    for (size_t i = 0; i < (size_t)src.size(); ++i)
    {
        const S v = in[i];
        bool ok;
        if constexpr (std::is_floating_point_v<S>) // NaN fails; the bounds are exact powers of two or exact integers
            ok = v >= (S)std::numeric_limits<dtype>::lowest() && v < (S)std::numeric_limits<dtype>::max() + (S)1 && std::floor(v) == v;
        else if constexpr (std::is_signed_v<S> && std::is_signed_v<dtype>)
            ok = v >= (S)std::numeric_limits<dtype>::lowest() && v <= (S)std::numeric_limits<dtype>::max();
        else if constexpr (std::is_signed_v<S>) // unsigned target
            ok = v >= 0 && (unsigned long long)v <= (unsigned long long)std::numeric_limits<dtype>::max();
        else if constexpr (std::is_signed_v<dtype>) // unsigned source, signed target
            ok = v <= (unsigned long long)std::numeric_limits<dtype>::max();
        else
            ok = v <= (unsigned long long)std::numeric_limits<dtype>::max();
        if (!ok)
            throw std::invalid_argument(range);
        out[i] = (dtype)v;
    }
    return shape;
}

template <typename dtype, typename Alloc>
static inline std::array<size_t, 9> qd_python_integers_convert(const py::handle &obj, Alloc alloc, const std::string &var_name)
{
    constexpr int F = py::array::f_style | py::array::forcecast;
    const auto range_error = [&]() { return std::invalid_argument(qd_python_integer_range<dtype>(var_name)); };

    // Lists and tuples become object arrays, so that NumPy cannot turn [1, True] into int64 before the entries are checked
    py::array arr;
    if (py::isinstance<py::list>(obj) || py::isinstance<py::tuple>(obj))
    {
        try
        {
            arr = py::module_::import("numpy").attr("asarray")(obj, py::arg("dtype") = "O");
        }
        catch (const py::error_already_set &)
        {
            throw range_error();
        }
    }
    else
        arr = py::array::ensure(obj); // Python integers: int64, uint64 above 2^63, else the object dtype
    const char kind = arr ? arr.dtype().kind() : 'V';

    // Object entries must be whole real numbers (numbers.Real or Decimal, not bool or timedelta64); the cast below
    // would cut off fractions. Python integers are read exactly, also beyond 2^53.
    bool negative = false; // NumPy 1 casts a negative Python integer to uint64 with a warning only
    if (kind == 'O')
    {
        const py::object real = py::module_::import("numbers").attr("Real");
        const py::object decimal = py::module_::import("decimal").attr("Decimal");
        const py::object timedelta = py::module_::import("numpy").attr("timedelta64");
        py::list ints; // the values as Python integers, so that the casts below are exact or fail (np.int64(-1) would wrap)
        const py::int_ zero(0);
        for (const py::handle v : arr.attr("ravel")())
        {
            py::object i = py::reinterpret_borrow<py::object>(v);
            if (!PyLong_Check(v.ptr()) || PyBool_Check(v.ptr()))
            {
                bool ok = !PyBool_Check(v.ptr()) && !py::isinstance(v, timedelta) &&
                          (py::isinstance(v, real) || py::isinstance(v, decimal));
                try
                {
                    ok = ok && v.equal(i = py::int_(i)); // NaN and inf raise
                }
                catch (const py::error_already_set &)
                {
                    ok = false;
                }
                if (!ok)
                    throw range_error();
            }
            negative = negative || i < zero;
            ints.append(i);
        }
        arr = py::module_::import("numpy").attr("array")(ints, py::arg("dtype") = "O").attr("reshape")(arr.attr("shape"));
    }

    if (kind == 'i' || kind == 'O')
        if (auto s = py::array_t<long long, F>::ensure(arr))
            return qd_python_integers_write<dtype, long long>(s, alloc, var_name);
    if (kind == 'u' || (kind == 'O' && !negative))
        if (auto u = py::array_t<unsigned long long, F>::ensure(arr))
            return qd_python_integers_write<dtype, unsigned long long>(u, alloc, var_name);
    if (kind == 'f')
        if (auto d = py::array_t<double, F>::ensure(arr))
            return qd_python_integers_write<dtype, double>(d, alloc, var_name);
    throw range_error(); // an integer beyond 64 bits; bool, complex, string, date or time values; a ragged list
}

// py::handle overloads: None gives an empty object; only an ndarray of dtype (the caller's own array) can be aliased
// - Integer dtypes: other inputs are checked by qd_python_integers_convert; var_name names the input in its error
template <typename dtype>
static inline arma::Col<dtype> qd_python_numpy2arma_Col(const py::handle &obj, bool view = false, bool strict = false,
                                                 const std::string &var_name = "")
{
    if (obj.is_none())
        return arma::Col<dtype>();
    if (py::isinstance<py::array_t<dtype>>(obj))
    {
        const auto array = py::reinterpret_borrow<py::array_t<dtype>>(obj);
        return qd_python_numpy2arma_Col(array, view, strict);
    }
    if (view && strict)
        throw std::invalid_argument("Expected a numpy.ndarray, but got something else.");
    if constexpr (std::is_integral_v<dtype>)
    {
        arma::Col<dtype> out;
        qd_python_integers_convert<dtype>(obj, [&](arma::uword n) { out.set_size(n); return out.memptr(); }, var_name);
        return out;
    }
    else
        return qd_python_numpy2arma_Col(py::cast<py::array_t<dtype>>(obj));
}

template <typename dtype>
static inline arma::Mat<dtype> qd_python_numpy2arma_Mat(const py::handle &obj, bool view = false, bool strict = false,
                                                 const std::string &var_name = "")
{
    if (obj.is_none())
        return arma::Mat<dtype>();
    if (py::isinstance<py::array_t<dtype>>(obj))
    {
        const auto array = py::reinterpret_borrow<py::array_t<dtype>>(obj);
        return qd_python_numpy2arma_Mat(array, view, strict);
    }
    if (view && strict)
        throw std::invalid_argument("Expected a numpy.ndarray, but got something else.");
    if constexpr (std::is_integral_v<dtype>)
    {
        arma::Mat<dtype> out;
        const auto shape = qd_python_integers_convert<dtype>(obj, [&](arma::uword n) { out.set_size(n, 1); return out.memptr(); }, var_name);
        out.reshape(shape[0], shape[1] * shape[2]);
        return out;
    }
    else
        return qd_python_numpy2arma_Mat(py::cast<py::array_t<dtype>>(obj));
}

template <typename dtype>
static inline arma::Cube<dtype> qd_python_numpy2arma_Cube(const py::handle &obj, bool view = false, bool strict = false,
                                                   const std::string &var_name = "")
{
    if (obj.is_none())
        return arma::Cube<dtype>();
    if (py::isinstance<py::array_t<dtype>>(obj))
    {
        const auto array = py::reinterpret_borrow<py::array_t<dtype>>(obj);
        return qd_python_numpy2arma_Cube(array, view, strict);
    }
    if (view && strict)
        throw std::invalid_argument("Expected a numpy.ndarray, but got something else.");
    if constexpr (std::is_integral_v<dtype>)
    {
        arma::Cube<dtype> out;
        const auto shape = qd_python_integers_convert<dtype>(obj, [&](arma::uword n) { out.set_size(n, 1, 1); return out.memptr(); }, var_name);
        out.reshape(shape[0], shape[1], shape[2]);
        return out;
    }
    else
        return qd_python_numpy2arma_Cube(py::cast<py::array_t<dtype>>(obj));
}

// Convert a 3D or 4D Numpy array to std::vector<arma::Cube<dtype>>
// 3D input → vector with 1 entry, 4D input → vector with n_frames entries
// Aliasing rules as for qd_python_numpy2arma_Cube; a Fortran-contiguous array gives one alias per frame.
template <typename dtype>
static inline std::vector<arma::Cube<dtype>> qd_python_numpy2arma_vecCube(const py::array_t<dtype> &input,
                                                                   bool view = false, bool strict = false)
{
    size_t n_frames, stride_frames;
    auto shape = qd_python_get_shape(input, true, &n_frames, &stride_frames);
    const bool empty = shape[0] * shape[1] * shape[2] == 0;

    if (view && !empty && qd_python_can_alias(input)) // Fully Fortran-contiguous: direct memory views
    {
        std::vector<arma::Cube<dtype>> output(n_frames);
        dtype *base = const_cast<dtype *>(input.data());
        for (size_t i = 0; i < n_frames; ++i)
            output[i] = arma::Cube<dtype>(base + i * stride_frames, shape[0], shape[1], shape[2], false, true);
        return output;
    }

    if (view && strict && !empty && n_frames != 0)
        qd_python_no_view_error();

    // Copy: one qd_python_copy2arma per frame
    const auto array = qd_python_element_strided(input);
    shape = qd_python_get_shape(array, false, &n_frames, &stride_frames);
    std::vector<arma::Cube<dtype>> output(n_frames);
    const dtype *src = array.data();
    for (size_t i = 0; i < n_frames; ++i)
    {
        output[i].set_size(shape[0], shape[1], shape[2]);
        qd_python_copy2arma(src + i * stride_frames, shape, output[i]);
    }
    return output;
}

template <typename dtype>
static inline std::vector<arma::Cube<dtype>> qd_python_numpy2arma_vecCube(py::array_t<dtype> &&input,
                                                                   bool view = false, bool strict = false)
{
    const py::array_t<dtype> &array = input;
    if (view && strict && array.size() != 0)
        qd_python_no_view_error();
    return qd_python_numpy2arma_vecCube(array, false, false);
}

// py::handle overload for qd_python_numpy2arma_vecCube
template <typename dtype>
static inline std::vector<arma::Cube<dtype>> qd_python_numpy2arma_vecCube(const py::handle &obj,
                                                                   bool view = false, bool strict = false)
{
    if (py::isinstance<py::array_t<dtype>>(obj))
    {
        const auto array = py::reinterpret_borrow<py::array_t<dtype>>(obj);
        return qd_python_numpy2arma_vecCube(array, view, strict);
    }
    if (view && strict)
        throw std::invalid_argument("Expected a numpy.ndarray, but got something else.");
    return qd_python_numpy2arma_vecCube(py::cast<py::array_t<dtype>>(obj));
}

// Convert a 1D or 2D Numpy array to std::vector<arma::Col<dtype>>
// 1D input → vector with 1 entry; 2D input → vector with n_cols entries (one Col per column).
// Always copies (column extraction cannot alias). None → empty vector.
template <typename dtype>
static inline std::vector<arma::Col<dtype>> qd_python_numpy2arma_vecCol(const py::handle &obj, const std::string &var_name = "")
{
    if (obj.is_none())
        return {};
    const auto mat = qd_python_numpy2arma_Mat<dtype>(obj, true, false, var_name);
    std::vector<arma::Col<dtype>> output(mat.n_cols);
    for (arma::uword c = 0; c < mat.n_cols; ++c)
        output[c] = mat.col(c);
    return output;
}

// Convert a 2D or 3D Numpy array to std::vector<arma::Mat<dtype>>
// 2D input → vector with 1 entry; 3D input → vector with n_slices entries (one Mat per slice).
// Always copies (slice extraction cannot alias). None → empty vector.
// Works for real dtypes and for std::complex<...>.
template <typename dtype>
static inline std::vector<arma::Mat<dtype>> qd_python_numpy2arma_vecMat(const py::handle &obj)
{
    if (obj.is_none())
        return {};
    const auto cube = qd_python_numpy2arma_Cube<dtype>(obj, true);
    std::vector<arma::Mat<dtype>> output(cube.n_slices);
    for (arma::uword s = 0; s < cube.n_slices; ++s)
        output[s] = cube.slice(s);
    return output;
}

// -------------------------------- qd_python_list2vector --------------------------------

template <typename dtype>
static inline std::vector<arma::Col<dtype>> qd_python_list2vector_Col(const py::list &input)
{
    size_t n_input = input.size();
    std::vector<arma::Col<dtype>> output(n_input);

    std::vector<dtype *> pointers;
    std::vector<py::array_t<dtype>> arrays;
    auto shape = qd_python_get_list_shape(input, pointers, arrays);

    for (size_t i = 0; i < n_input; ++i)
    {
        output[i].set_size(shape[i][7]);
        arma::Cube<dtype> wrapper(output[i].memptr(), shape[i][0], shape[i][1], shape[i][2], false, true);
        qd_python_copy2arma(pointers[i], shape[i], wrapper);
    }
    return output;
}

template <typename dtype>
static inline std::vector<arma::Mat<dtype>> qd_python_list2vector_Mat(const py::list &input)
{
    size_t n_input = input.size();
    std::vector<arma::Mat<dtype>> output(n_input);

    std::vector<dtype *> pointers;
    std::vector<py::array_t<dtype>> arrays;
    auto shape = qd_python_get_list_shape(input, pointers, arrays);

    for (size_t i = 0; i < n_input; ++i)
    {
        output[i].set_size(shape[i][0], shape[i][1] * shape[i][2]);
        arma::Cube<dtype> wrapper(output[i].memptr(), shape[i][0], shape[i][1], shape[i][2], false, true);
        qd_python_copy2arma(pointers[i], shape[i], wrapper);
    }
    return output;
}

template <typename dtype>
static inline std::vector<arma::Cube<dtype>> qd_python_list2vector_Cube(const py::list &input)
{
    size_t n_input = input.size();
    std::vector<arma::Cube<dtype>> output(n_input);

    std::vector<dtype *> pointers;
    std::vector<py::array_t<dtype>> arrays;
    auto shape = qd_python_get_list_shape(input, pointers, arrays);

    for (size_t i = 0; i < n_input; ++i)
        qd_python_copy2arma(pointers[i], shape[i], output[i]);

    return output;
}

// Input of several frames, as a list (or tuple) with one array per frame, or as one array of at most 'max_ndim'
// dimensions with the frames on the last axis (inverse of qd_python_stack2numpy, e.g. the stacked channel layout);
// an array with one dimension less is one frame. Returns the array, or None for a list or tuple.
static inline py::object qd_python_stacked_array(const py::handle &obj, int max_ndim, const std::string &var_name)
{
    if (py::isinstance<py::list>(obj) || py::isinstance<py::tuple>(obj))
        return py::none();
    py::array array = py::array::ensure(obj);
    if (!array)
        throw std::invalid_argument("Input '" + var_name + "' must be a list of arrays or an array.");
    if (array.ndim() > max_ndim)
        throw std::invalid_argument("Input '" + var_name + "' must have at most " + std::to_string(max_ndim) +
                                    " dimensions, got " + std::to_string(array.ndim()) + ".");
    return std::move(array);
}

template <typename dtype>
static inline std::vector<arma::Col<dtype>> qd_python_unstack2vector_Col(const py::handle &obj,
                                                                         const std::string &var_name)
{
    const py::object array = qd_python_stacked_array(obj, 2, var_name);
    if (array.is_none())
        return qd_python_list2vector_Col<dtype>(py::list(py::reinterpret_borrow<py::object>(obj)));
    return qd_python_numpy2arma_vecCol<dtype>(array, var_name);
}

template <typename dtype>
static inline std::vector<arma::Mat<dtype>> qd_python_unstack2vector_Mat(const py::handle &obj,
                                                                         const std::string &var_name)
{
    const py::object array = qd_python_stacked_array(obj, 3, var_name);
    if (array.is_none())
        return qd_python_list2vector_Mat<dtype>(py::list(py::reinterpret_borrow<py::object>(obj)));
    return qd_python_numpy2arma_vecMat<dtype>(array);
}

template <typename dtype>
static inline std::vector<arma::Cube<dtype>> qd_python_unstack2vector_Cube(const py::handle &obj,
                                                                           const std::string &var_name)
{
    const py::object array = qd_python_stacked_array(obj, 4, var_name);
    if (array.is_none())
        return qd_python_list2vector_Cube<dtype>(py::list(py::reinterpret_borrow<py::object>(obj)));
    return qd_python_numpy2arma_vecCube<dtype>(array);
}

static inline std::vector<std::string> qd_python_list2vector_Strings(const py::handle &input)
{
    std::vector<std::string> output;

    // None (or a null handle) -> empty vector
    if (!input || input.is_none())
        return output;

    // A bare string -> single-element vector
    if (py::isinstance<py::str>(input))
    {
        output.emplace_back(py::cast<std::string>(input));
        return output;
    }

    // Otherwise expect a list or tuple of strings; reject anything else
    if (!py::isinstance<py::list>(input) && !py::isinstance<py::tuple>(input))
        throw std::invalid_argument("Expected a string, a list of strings, or None.");

    auto seq = py::reinterpret_borrow<py::sequence>(input);
    output.reserve(py::len(seq));
    for (py::handle obj : seq)
    {
        if (!py::isinstance<py::str>(obj))
            throw std::invalid_argument("Expected a string, a list of strings, or None.");
        output.emplace_back(py::cast<std::string>(obj));
    }

    return output;
}

// -------------------------------- std::any --------------------------------

// Convert a numpy array (or 0-d array) of a supported element type to a std::any; any strides and byte order.
// The caller's own Fortran-contiguous array is aliased (rules of qd_python_numpy2arma: the std::any is read-only and
// must not outlive the wrapper call); converted arrays (other byte order) and other layouts are copied.
template <typename dtype>
static inline std::any qd_python_anycast_array(const py::array &obj, const std::string &what)
{
    const auto arr = py::array_t<dtype>::ensure(obj); // Native byte order; a copy only if the byte order differs
    if (!arr)
        throw std::invalid_argument(what + " could not be converted.");
    const bool view = arr.ptr() == obj.ptr(); // No conversion: 'arr' is the caller's array

    switch (arr.ndim())
    {
    case 0: // The element may be unaligned (e.g. a view into a byte buffer)
    {
        dtype value;
        std::memcpy(&value, arr.data(), sizeof(dtype));
        return value;
    }
    case 1: // arma::Row: stored as a vector, read back with shape (n,)
    {
        const arma::uword n = (arma::uword)arr.shape(0);
        if (view && n != 0 && qd_python_can_alias(arr))
            return arma::Row<dtype>(const_cast<dtype *>(arr.data()), n, false, true);
        arma::Row<dtype> output(n, arma::fill::none);
        arma::Cube<dtype> wrapper(output.memptr(), n, 1, 1, false, true);
        qd_python_copy2arma(arr, wrapper);
        return output;
    }
    case 2: // Also (n, 1) and (1, 1), so that the shape is kept
        return qd_python_numpy2arma_Mat<dtype>(arr, view);
    case 3:
        return qd_python_numpy2arma_Cube<dtype>(arr, view);
    default:
        throw std::invalid_argument(what + " has more than 3 dimensions.");
    }
}

// Convert a Python object to a std::any (unstructured data of the HDF5 writers)
// - str -> std::string, float -> double, int and bool -> long long (a bool is stored as the integer 0 or 1)
// - numpy scalars and 0-d arrays -> scalar of their element type
// - numpy arrays: 1D -> arma::Row, 2D -> arma::Mat, 3D -> arma::Cube; Fortran-contiguous arrays are aliased, all
//   others copied (any strides, byte order)
// - Element types: float32, float64, int32, uint32, int64, uint64; any other type throws
// - 'what' names the value in the error messages, e.g. "Input 'data' (dataset 'x')"
static inline std::any qd_python_anycast(py::handle obj, const std::string &what)
{
    if (py::isinstance<py::str>(obj))
        return py::cast<std::string>(obj);

    if (py::isinstance<py::float_>(obj))
        return py::cast<double>(obj);

    if (PyBool_Check(obj.ptr()))
        return (long long)(obj.ptr() == Py_True);

    if (py::isinstance<py::int_>(obj))
        return py::cast<long long>(obj);

    py::object array_obj; // Stays null for unsupported types (a default py::array would be an empty array)
    if (py::isinstance<py::array>(obj))
        array_obj = py::reinterpret_borrow<py::object>(obj);
    else if (py::isinstance(obj, py::module_::import("numpy").attr("generic"))) // numpy scalar -> 0-d array
        array_obj = py::array::ensure(obj);

    if (array_obj)
    {
        const auto arr = py::reinterpret_borrow<py::array>(array_obj);
        const char kind = arr.dtype().kind();
        const py::ssize_t size = arr.dtype().itemsize();

        if (kind == 'f' && size == 8)
            return qd_python_anycast_array<double>(arr, what);
        if (kind == 'f' && size == 4)
            return qd_python_anycast_array<float>(arr, what);
        if (kind == 'u' && size == 4)
            return qd_python_anycast_array<unsigned>(arr, what);
        if (kind == 'i' && size == 4)
            return qd_python_anycast_array<int>(arr, what);
        if (kind == 'u' && size == 8)
            return qd_python_anycast_array<unsigned long long>(arr, what);
        if (kind == 'i' && size == 8)
            return qd_python_anycast_array<long long>(arr, what);
    }

    throw std::invalid_argument(what + " has an unsupported type.");
}

// -------------------------------- qd_python_map2dict / dict2map --------------------------------

// Convert std::unordered_map<std::string, std::vector<dtype>> to a Python dict.
// Each key becomes a dict entry; each value vector becomes a 1D numpy array of length n_mtl.
// 'key_order' (optional) fixes the insertion order of the keys present in the map; keys not in
// the map are skipped, and any map key not listed is appended afterwards in iteration order.
template <typename dtype, typename dtype_numpy = dtype>
static inline py::dict qd_python_map2dict(const std::unordered_map<std::string, std::vector<dtype>> &map,
                                   const std::vector<std::string> &key_order = {})
{
    py::dict output;

    auto emit = [&](const std::string &key)
    {
        const std::vector<dtype> &vec = map.at(key);
        arma::Col<dtype> col(const_cast<dtype *>(vec.data()), vec.size(), false, true); // no-copy alias
        output[py::str(key)] = qd_python_copy2numpy<dtype, dtype_numpy>(&col);
    };

    std::unordered_map<std::string, bool> done;
    for (const auto &key : key_order)
        if (map.find(key) != map.end() && !done[key])
            emit(key), done[key] = true;

    for (const auto &kv : map)
        if (!done[kv.first])
            emit(kv.first), done[kv.first] = true;

    return output;
}

// Convert a Python dict (or None) to std::unordered_map<std::string, std::vector<dtype>>.
// Each dict entry's value is read as a 1D array and cast to dtype. All values must have the same
// length (n_mtl); a mismatch throws. None or an empty dict yields an empty map.
template <typename dtype>
static inline std::unordered_map<std::string, std::vector<dtype>> qd_python_dict2map(const py::handle &obj)
{
    std::unordered_map<std::string, std::vector<dtype>> map;
    if (obj.is_none())
        return map;
    if (!py::isinstance<py::dict>(obj))
        throw std::invalid_argument("Expected a dict mapping column names to 1D arrays.");

    py::dict d = py::reinterpret_borrow<py::dict>(obj);

    bool n_set = false;
    arma::uword n_mtl = 0;
    for (auto item : d)
    {
        const std::string key = py::str(item.first);
        arma::Col<dtype> col = qd_python_numpy2arma_Col<dtype>(item.second, false, false);

        if (!n_set)
            n_mtl = col.n_elem, n_set = true;
        else if (col.n_elem != n_mtl)
            throw std::invalid_argument("Material property column '" + key + "' has " +
                                        std::to_string(col.n_elem) + " elements, expected " +
                                        std::to_string(n_mtl) + " (all columns must have the same length).");

        map[key] = std::vector<dtype>(col.begin(), col.end());
    }
    return map;
}

#endif
