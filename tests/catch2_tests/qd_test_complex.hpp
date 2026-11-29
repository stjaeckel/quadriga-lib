// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Real and imaginary parts of complex test data: the tests keep their checks on the two parts and join or split
// the complex data of the API at the calls

#ifndef QD_TEST_COMPLEX_HPP
#define QD_TEST_COMPLEX_HPP

#include <armadillo>
#include <complex>
#include <vector>

// Complex data from real and imaginary part: matrix, cube, vector of cubes and vector of vectors of cubes
template <typename T>
static inline arma::Mat<std::complex<T>> qd_cx(const arma::Mat<T> &re, const arma::Mat<T> &im)
{
    return arma::Mat<std::complex<T>>(re, im);
}

template <typename T>
static inline arma::Cube<std::complex<T>> qd_cx(const arma::Cube<T> &re, const arma::Cube<T> &im)
{
    return arma::Cube<std::complex<T>>(re, im);
}

template <typename T>
static inline std::vector<arma::Cube<std::complex<T>>> qd_cx(const std::vector<arma::Cube<T>> &re, const std::vector<arma::Cube<T>> &im)
{
    std::vector<arma::Cube<std::complex<T>>> c(re.size());
    for (size_t i = 0; i < re.size(); ++i)
        c[i] = qd_cx(re[i], im.at(i));
    return c;
}

template <typename T>
static inline std::vector<std::vector<arma::Cube<std::complex<T>>>> qd_cx(const std::vector<std::vector<arma::Cube<T>>> &re,
                                                                          const std::vector<std::vector<arma::Cube<T>>> &im)
{
    std::vector<std::vector<arma::Cube<std::complex<T>>>> c(re.size());
    for (size_t i = 0; i < re.size(); ++i)
        c[i] = qd_cx(re[i], im.at(i));
    return c;
}

// Real part: matrix, cube, vector of cubes
template <typename T>
static inline arma::Mat<T> qd_re(const arma::Mat<std::complex<T>> &c)
{
    return arma::real(c);
}

template <typename T>
static inline arma::Cube<T> qd_re(const arma::Cube<std::complex<T>> &c)
{
    return arma::real(c);
}

template <typename T>
static inline std::vector<arma::Cube<T>> qd_re(const std::vector<arma::Cube<std::complex<T>>> &c)
{
    std::vector<arma::Cube<T>> r(c.size());
    for (size_t i = 0; i < c.size(); ++i)
        r[i] = arma::real(c[i]);
    return r;
}

// Imaginary part: matrix, cube, vector of cubes
template <typename T>
static inline arma::Mat<T> qd_im(const arma::Mat<std::complex<T>> &c)
{
    return arma::imag(c);
}

template <typename T>
static inline arma::Cube<T> qd_im(const arma::Cube<std::complex<T>> &c)
{
    return arma::imag(c);
}

template <typename T>
static inline std::vector<arma::Cube<T>> qd_im(const std::vector<arma::Cube<std::complex<T>>> &c)
{
    std::vector<arma::Cube<T>> r(c.size());
    for (size_t i = 0; i < c.size(); ++i)
        r[i] = arma::imag(c[i]);
    return r;
}

#endif
