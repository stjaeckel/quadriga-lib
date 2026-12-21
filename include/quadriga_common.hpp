// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Input types of the public functions and the functions of the docs section "Miscellaneous / Tools". All other public
// headers include this one; it includes only Armadillo and the standard library.

#ifndef quadriga_common_H
#define quadriga_common_H

#include <armadillo>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace quadriga_lib
{
    // ---- Miscellaneous / Tools ----

    // List of non-negative integers for selectors, counts and codes
    // - Takes a uvec, a single value, a brace list, a std::vector or an Armadillo vector of any number type
    // - Negative, fractional or non-finite values throw
    // - For function arguments only: it may refer to the uvec it was given (no copy)
    class uint_list
    {
        template <typename T> // Integer and floating-point types, not bool
        using number_only = typename std::enable_if<std::is_arithmetic<T>::value && !std::is_same<T, bool>::value, int>::type;
        template <typename... T> // One or more numbers
        using numbers_only = typename std::enable_if<(sizeof...(T) > 0) && ((std::is_arithmetic<T>::value && !std::is_same<T, bool>::value) && ...), int>::type;

    public:
        uint_list() {}
        uint_list(const arma::uvec &v) : ref(&v) {}
        uint_list(arma::uvec &&v) : own(std::move(v)) {}
        uint_list(const arma::uvec &&v) : own(v) {} // A const temporary is copied, not referenced
        template <typename... T, numbers_only<T...> = 0> // A single value or a brace list of mixed types, e.g. {n, 2}
        uint_list(T... i) : own{cast(i)...} {}
        template <typename T, number_only<T> = 0>
        uint_list(const std::vector<T> &v) { fill(v.begin(), v.size()); }
        template <typename T, typename T1, number_only<T> = 0> // Armadillo vectors and expressions, e.g. find(x > 0)
        uint_list(const arma::Base<T, T1> &x)
        {
            const arma::Mat<T> m(x.get_ref());
            if (!m.is_vec() && !m.is_empty())
                throw std::invalid_argument("Index and count arguments must be vectors.");
            fill(m.begin(), m.n_elem);
        }

        const arma::uvec &vec() const { return ref ? *ref : own; } // The values as uvec

    private:
        arma::uvec own;
        const arma::uvec *ref = nullptr;
        template <typename T>
        static arma::uword cast(T v)
        {
            bool ok = true;
            if constexpr (std::is_floating_point<T>::value) // NaN fails the range test; at most 2^53
                ok = v >= T(0) && v <= T(9007199254740992.0) && std::floor(v) == v;
            else if constexpr (std::is_signed<T>::value)
                ok = v >= T(0);
            if (!ok)
                throw std::invalid_argument("Index and count arguments must be non-negative integers.");
            return (arma::uword)v;
        }
        template <typename It>
        void fill(It it, size_t n)
        {
            own.set_size((arma::uword)n);
            for (arma::uword k = 0; k < (arma::uword)n; ++k, ++it)
                own[k] = cast(*it);
        }
    };

    // List of real numbers for parameter tuples, frequency lists and values given once or per item
    // - Takes a vec, a single value, a brace list, a std::vector or an Armadillo vector of any number type
    // - NaN and Inf are kept
    // - For function arguments only: it may refer to the vec it was given (no copy)
    class double_list
    {
        template <typename T> // Integer and floating-point types, not bool
        using number_only = typename std::enable_if<std::is_arithmetic<T>::value && !std::is_same<T, bool>::value, int>::type;
        template <typename... T> // One or more numbers
        using numbers_only = typename std::enable_if<(sizeof...(T) > 0) && ((std::is_arithmetic<T>::value && !std::is_same<T, bool>::value) && ...), int>::type;

    public:
        double_list() {}
        double_list(const arma::vec &v) : ref(&v) {}
        double_list(arma::vec &&v) : own(std::move(v)) {}
        double_list(const arma::vec &&v) : own(v) {} // A const temporary is copied, not referenced
        template <typename... T, numbers_only<T...> = 0> // A single value or a brace list of mixed types, e.g. {n, 2.5}
        double_list(T... x) : own{double(x)...} {}
        template <typename T, number_only<T> = 0>
        double_list(const std::vector<T> &v) { fill(v.begin(), v.size()); }
        template <typename T, typename T1, number_only<T> = 0> // Armadillo vectors and expressions, e.g. linspace(...)
        double_list(const arma::Base<T, T1> &x)
        {
            const arma::Mat<T> m(x.get_ref());
            if (!m.is_vec() && !m.is_empty())
                throw std::invalid_argument("List arguments must be vectors.");
            fill(m.begin(), m.n_elem);
        }

        const arma::vec &vec() const { return ref ? *ref : own; } // The values as vec
        template <typename T>
        arma::Col<T> as() const { return arma::conv_to<arma::Col<T>>::from(vec()); } // A copy as Col<T>, e.g. as<dtype>()

    private:
        arma::vec own;
        const arma::vec *ref = nullptr;
        template <typename It>
        void fill(It it, size_t n)
        {
            own.set_size((arma::uword)n);
            for (arma::uword k = 0; k < (arma::uword)n; ++k, ++it)
                own[k] = double(*it);
        }
    };

    // Number in the nested brace lists of double_mat and double_cube; unlike double, also takes integer variables
    struct list_number
    {
        double value;
        template <typename T, typename std::enable_if<std::is_arithmetic<T>::value && !std::is_same<T, bool>::value, int>::type = 0>
        list_number(T x) : value(double(x)) {}
    };

    // Matrix of real numbers for positions, orientations and small tables
    // - Takes an Armadillo matrix of any number type, a single value, a brace list (one row) or nested brace lists (rows of equal
    //   length); a vec is a column
    // - NaN and Inf are kept
    // - For function arguments only: it may refer to the matrix it was given (no copy)
    class double_mat
    {
        template <typename... T> // One or more numbers
        using numbers_only = typename std::enable_if<(sizeof...(T) > 0) && ((std::is_arithmetic<T>::value && !std::is_same<T, bool>::value) && ...), int>::type;

    public:
        double_mat() {}
        double_mat(const arma::mat &m) : ref(&m) {}
        double_mat(const arma::fmat &m) : ref_f(&m) {}
        double_mat(arma::mat &&m) : own(std::move(m)) {}
        double_mat(const arma::mat &&m) : own(m) {} // A const temporary is copied, not referenced
        double_mat(arma::fmat &&m) : own_f(std::move(m)), is_f(true) {}
        double_mat(const arma::fmat &&m) : own_f(m), is_f(true) {}
        template <typename... T, numbers_only<T...> = 0> // One row, e.g. {0, 0, 1.5}
        double_mat(T... x) : own(1, sizeof...(T))
        {
            arma::uword j = 0;
            ((own[j++] = double(x)), ...);
        }
        double_mat(std::initializer_list<std::initializer_list<list_number>> rows) // Rows of equal length
            : own(rows.size(), rows.size() == 0 ? 0 : rows.begin()->size())
        {
            arma::uword i = 0;
            for (const auto &row : rows)
            {
                if (row.size() != own.n_cols)
                    throw std::invalid_argument("The rows of a nested list must have the same length.");
                arma::uword j = 0;
                for (const list_number &x : row)
                    own(i, j++) = x.value;
                ++i;
            }
        }
        template <typename T, typename T1, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
        double_mat(const arma::Base<T, T1> &x) : is_f(std::is_same<T, float>::value)
        {
            if constexpr (std::is_same<T, float>::value) // Float and double expressions keep their type
                own_f = arma::fmat(x.get_ref());
            else if constexpr (std::is_same<T, double>::value)
                own = arma::mat(x.get_ref());
            else
                own = arma::conv_to<arma::mat>::from(arma::Mat<T>(x.get_ref()));
        }

        // The values as Mat<T>, T = float or double: shares the memory of a given matrix of type T (no copy, so outputs
        // need an alias check), else a converted copy; xyz = true returns [1, 3] as [3, 1]
        template <typename T>
        arma::Mat<T> view(bool xyz = false) const
        {
            if (is_f || ref_f != nullptr)
                return get<T>(is_f ? own_f : *ref_f, xyz);
            return get<T>(ref != nullptr ? *ref : own, xyz);
        }

    private:
        arma::mat own;
        arma::fmat own_f;
        bool is_f = false; // The values are in own_f
        const arma::mat *ref = nullptr;
        const arma::fmat *ref_f = nullptr;
        template <typename T, typename S>
        static arma::Mat<T> get(const arma::Mat<S> &m, bool xyz)
        {
            xyz = xyz && m.n_rows == 1 && m.n_cols == 3;
            if constexpr (std::is_same<T, S>::value)
                return arma::Mat<T>(const_cast<T *>(m.memptr()), xyz ? 3 : m.n_rows, xyz ? 1 : m.n_cols, false, true);
            else
            {
                arma::Mat<T> out = arma::conv_to<arma::Mat<T>>::from(m);
                if (xyz)
                    out.reshape(3, 1);
                return out;
            }
        }
    };

    // Cube of real numbers for tables with slices
    // - Takes an Armadillo cube of any number type, or everything that double_mat takes (one slice)
    // - NaN and Inf are kept
    // - For function arguments only: it may refer to the cube it was given (no copy)
    class double_cube
    {
        template <typename... T> // One or more numbers
        using numbers_only = typename std::enable_if<(sizeof...(T) > 0) && ((std::is_arithmetic<T>::value && !std::is_same<T, bool>::value) && ...), int>::type;

    public:
        double_cube() {}
        double_cube(const arma::cube &c) : ref(&c) {}
        double_cube(const arma::fcube &c) : ref_f(&c) {}
        double_cube(arma::cube &&c) : own(std::move(c)) {}
        double_cube(const arma::cube &&c) : own(c) {} // A const temporary is copied, not referenced
        double_cube(arma::fcube &&c) : own_f(std::move(c)), is_f(true) {}
        double_cube(const arma::fcube &&c) : own_f(c), is_f(true) {}
        template <typename... T, numbers_only<T...> = 0> // One row, e.g. {12.0, 0}
        double_cube(T... x) : own(1, sizeof...(T), 1)
        {
            arma::uword j = 0;
            ((own[j++] = double(x)), ...);
        }
        double_cube(std::initializer_list<std::initializer_list<list_number>> rows) { fill(double_mat(rows).view<double>()); }
        template <typename T, typename T1, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
        double_cube(const arma::Base<T, T1> &x) { fill(arma::conv_to<arma::mat>::from(arma::Mat<T>(x.get_ref()))); }
        template <typename T, typename T1, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
        double_cube(const arma::BaseCube<T, T1> &x) : is_f(std::is_same<T, float>::value)
        {
            if constexpr (std::is_same<T, float>::value) // Float and double expressions keep their type
                own_f = arma::fcube(x.get_ref());
            else if constexpr (std::is_same<T, double>::value)
                own = arma::cube(x.get_ref());
            else
                own = arma::conv_to<arma::cube>::from(arma::Cube<T>(x.get_ref()));
        }

        // The values as Cube<T>, T = float or double: returns a given cube of type T itself (no copy, so outputs need an
        // alias check), else 'buf' with a converted copy; xyz = true returns [1, 3, 1] as [3, 1, 1]. Not a view as in
        // double_mat, since an arma::Cube allocates one pointer per slice also for external memory
        template <typename T>
        const arma::Cube<T> &get(arma::Cube<T> &buf, bool xyz = false) const
        {
            if (is_f || ref_f != nullptr)
                return get(is_f ? own_f : *ref_f, buf, xyz);
            return get(ref != nullptr ? *ref : own, buf, xyz);
        }

    private:
        arma::cube own;
        arma::fcube own_f;
        bool is_f = false; // The values are in own_f
        const arma::cube *ref = nullptr;
        const arma::fcube *ref_f = nullptr;
        void fill(const arma::mat &m)
        {
            own.set_size(m.n_rows, m.n_cols, 1);
            if (!m.is_empty())
                own.slice(0) = m;
        }
        template <typename T, typename S>
        static const arma::Cube<T> &get(const arma::Cube<S> &c, arma::Cube<T> &buf, bool xyz)
        {
            xyz = xyz && c.n_rows == 1 && c.n_cols == 3 && c.n_slices == 1;
            if constexpr (std::is_same<T, S>::value)
            {
                if (!xyz)
                    return c;
                buf = c;
            }
            else
                buf = arma::conv_to<arma::Cube<T>>::from(c);
            if (xyz)
                buf.reshape(3, 1, 1);
            return buf;
        }
    };

    // Names of the options of a function (flags)
    // - Takes one name, a brace list or a std::vector<std::string>
    // - A given list replaces the default list of the function; {} sets no flag
    // - For function arguments only
    class flag_list
    {
    public:
        flag_list() {}
        flag_list(std::nullptr_t) = delete;                               // A nullptr in the place of the flags is an error
        flag_list(const char *name) : v{std::string(name)} {}             // One flag, e.g. "uplink"
        flag_list(const std::string &name) : v{name} {}
        flag_list(std::initializer_list<std::string> names) : v(names) {} // Several flags, e.g. {"polvar", "sns"}
        flag_list(const std::vector<std::string> &names) : v(names) {}
        flag_list(std::vector<std::string> &&names) : v(std::move(names)) {}

        bool has(const std::string &name) const // True if the flag is set
        {
            for (const auto &x : v)
                if (x == name)
                    return true;
            return false;
        }
        bool empty() const { return v.empty(); }                    // True if no flag is set
        const std::vector<std::string> &names() const { return v; } // The names, in the order given

        // Throws std::invalid_argument for a name not in 'allowed' or a repeated name; the message names 'arg'
        void check(const std::vector<std::string> &allowed, const std::string &arg = "flags") const
        {
            for (size_t i = 0; i < v.size(); ++i)
            {
                bool known = false;
                for (const auto &a : allowed)
                    known = known || a == v[i];
                if (!known)
                {
                    std::string list;
                    for (const auto &a : allowed)
                        list += (list.empty() ? "'" : ", '") + a + "'";
                    throw std::invalid_argument("Input '" + arg + "' has the unknown flag '" + v[i] + "'; " +
                                                (allowed.empty() ? std::string("this function takes no flags.")
                                                                 : "allowed: " + list + "."));
                }
                for (size_t j = 0; j < i; ++j)
                    if (v[j] == v[i])
                        throw std::invalid_argument("Input '" + arg + "' has the flag '" + v[i] + "' more than once.");
            }
        }

    private:
        std::vector<std::string> v;
    };

    // Version number of the Armadillo library used by quadriga-lib, in the format x.y.z
    std::string quadriga_lib_armadillo_version();

    // Check whether AVX2 kernels can be used
    // - True if the library was built with AVX2 support and the CPU runs the AVX2 test kernel correctly
    bool quadriga_lib_has_AVX2();

    // Check whether CUDA kernels can be used
    // - True if the library was built with CUDA support and a CUDA-capable GPU runs the test kernel correctly
    bool quadriga_lib_has_CUDA();

    // Version number of quadriga-lib
    // - Returns the version number in the format x.y.z
    std::string quadriga_lib_version();

    // Read or set the number of threads of the library
    // - Applies to the parallel loops of the library in all later calls, not to other OpenMP code
    // - Returns the number of threads the library uses after the call
    int thread_count(
        const uint_list &n_threads = {}); // 0 = automatic mode, 1 to 1024 = fixed number of threads; empty: only read
}

#endif
