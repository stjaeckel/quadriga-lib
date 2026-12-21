// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "quadriga_gbsm.hpp"
#include "qd_helpers_gbsm.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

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
#ifdef _WIN32
    // The Windows package has no fixed install path: the folder 'config' next to the running program
    std::wstring exe(32768, L'\0');
    exe.resize(GetModuleFileNameW(nullptr, &exe[0], (DWORD)exe.size()));
    dirs.push_back(std::filesystem::path(exe).parent_path() / "config");
#endif

    std::error_code ec; // A folder counts only if it holds a known shipped file
    for (const std::filesystem::path &dir : dirs)
        if (!dir.empty() && std::filesystem::is_regular_file(dir / "3GPP_38.901_v19_UMa_LOS.conf", ec))
        {
            const std::filesystem::path abs = std::filesystem::absolute(dir, ec);
            return ec ? std::string() : abs.lexically_normal().string();
        }
    return std::string();
}

std::string qd_conf_file_path(const std::string &fn, const std::vector<std::string> &dirs, std::string (*shipped_dir)())
{
    if (fn.empty() || (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".conf") == 0) ||
        fn.find_first_of("/\\") != std::string::npos)
        return fn;

    const std::string dir = shipped_dir();
    const std::string path = qd_conf_lookup(fn, dirs, dir);
    if (!path.empty())
        return path;

    throw std::invalid_argument("Input 'fn' ('" + fn + "') is no scenario in 'dirs' or the shipped folder" +
                                (dir.empty() ? " (no shipped conf files found)" : "") +
                                "; a file without the extension needs a path with a folder.");
}
