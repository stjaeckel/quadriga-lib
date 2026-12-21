// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#ifndef quadriga_lib_H
#define quadriga_lib_H

#define QUADRIGA_LIB_VERSION_STR "0.12.6"

#include <armadillo>

// If arma::uword and size_t are not the same width (e.g. 64 bit), the compiler will throw an error here
// This allows the use of "arma::uword", "size_t" and "unsigned long long" interchangeably
// This requires a 64 bit platform, but will compile on Linux, Windows and macOS
static_assert(sizeof(arma::uword) == sizeof(size_t), "arma::uword and size_t have different sizes");
static_assert(sizeof(unsigned long long) == sizeof(size_t), "unsigned long and size_t have different sizes");

#include "quadriga_common.hpp"
#include "quadriga_math.hpp"
#include "quadriga_sos.hpp"
#include "quadriga_arrayant.hpp"
#include "quadriga_tools.hpp"
#include "quadriga_channel.hpp"
#include "quadriga_gbsm.hpp"
#include "quadriga_layout.hpp"
#include "quadriga_generators.hpp"

#endif
