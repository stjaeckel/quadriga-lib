// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_gbsm.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

// Set by CMake for this file
#ifndef QUADRIGA_LIB_CONF_DIR
#define QUADRIGA_LIB_CONF_DIR ""
#endif

std::string qd_conf_shipped_dir(const std::string &file, const std::vector<std::string> &rel)
{
    std::vector<std::filesystem::path> dirs;
    if (!file.empty())
        for (const std::string &r : rel)
            dirs.push_back(std::filesystem::path(file).parent_path() / r);
    dirs.push_back(QUADRIGA_LIB_CONF_DIR);

    std::error_code ec; // A folder counts only if it holds a known shipped file
    for (const std::filesystem::path &dir : dirs)
        if (!dir.empty() && std::filesystem::is_regular_file(dir / "3GPP_38.901_v19_UMa_LOS.conf", ec))
        {
            const std::filesystem::path abs = std::filesystem::absolute(dir, ec);
            return ec ? std::string() : abs.lexically_normal().string();
        }
    return std::string();
}

std::string qd_conf_file_path(const std::string &fn, std::string (*shipped_dir)())
{
    if (fn.empty() || (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".conf") == 0) ||
        fn.find_first_of("/\\") != std::string::npos)
        return fn;

    const std::string dir = shipped_dir();
    std::vector<std::string> scen, names, dirs;
    if (!dir.empty())
        scen = quadriga_lib::conf_file_list({dir}, &names, &dirs, "shortnames");
    for (size_t i = 0; i < scen.size(); ++i)
        if (scen[i] == fn)
            return (std::filesystem::path(dirs[i]) / names[i]).string();

    throw std::invalid_argument("Input 'fn' ('" + fn + "') is not a shipped scenario" +
                                (scen.empty() ? " (no shipped conf files found)" : "") + "; use './" + fn +
                                "' for a file without the extension.");
}
