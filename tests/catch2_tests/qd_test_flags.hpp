// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Flag list of the options that are set, for tests that loop over on/off options,
// e.g. qdt_flags({{"oxygen", oxygen}, {"use_absolute_delays", absolute}})

#ifndef qd_test_flags_hpp
#define qd_test_flags_hpp

#include "quadriga_common.hpp"

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

static inline quadriga_lib::flag_list qdt_flags(std::initializer_list<std::pair<const char *, bool>> options)
{
    std::vector<std::string> names;
    for (const auto &o : options)
        if (o.second)
            names.emplace_back(o.first);
    return quadriga_lib::flag_list(std::move(names));
}

#endif
