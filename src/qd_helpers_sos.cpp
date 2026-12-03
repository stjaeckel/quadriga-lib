// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_shared.hpp"
#include "qd_helpers_sos.hpp"

#include <random>
#include <string>
#include <utility>
#include <vector>

// Fixed permutation of the sinusoids for two devices (declared in qd_helpers_sos.hpp)
// - Sattolo's algorithm with the uniform stream of qd_rng(2021): one cycle through all sinusoids, so that no sinusoid
//   is paired with itself (n_coeff >= 2); the same on all platforms, a function of n_coeff only
std::vector<arma::uword> qd_sos_permutation(arma::uword n_coeff)
{
    std::vector<arma::uword> p(n_coeff);
    for (arma::uword n = 0; n < n_coeff; ++n)
        p[n] = n;
    std::mt19937_64 rng = qd_rng(2021);
    for (arma::uword i = n_coeff; i > 1; --i)
    {
        const arma::uword j = (arma::uword)(qd_rng_uniform(rng) * (double)(i - 1)); // 0 ... i - 2
        std::swap(p[i - 1], p[j]);
    }
    return p;
}

// Type (0 = Exp, 1 = Gauss, 2 = Comb) and number of sinusoids of a preset name; false for an unknown name
// Declared in qd_helpers_sos.hpp
bool qd_sos_preset_lookup(const std::string &name, int &type, arma::uword &n_coeff)
{
    type = -1;
    std::string number;
    if (name.rfind("Exp", 0) == 0)
        type = 0, number = name.substr(3);
    else if (name.rfind("Gauss", 0) == 0)
        type = 1, number = name.substr(5);
    else if (name.rfind("Comb", 0) == 0)
        type = 2, number = name.substr(4);

    n_coeff = 0;
    if (number == "128")
        n_coeff = 128;
    else if (number == "256")
        n_coeff = 256;
    else if (number == "512")
        n_coeff = 512;
    else if (number == "1024")
        n_coeff = 1024;

    return type >= 0 && n_coeff != 0;
}
