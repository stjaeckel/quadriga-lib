// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

// Diagnostic output: off by default. QD_DIAG_CONF=1 prints the tables of this file, QD_DIAG=1 those of all areas
// (see qd_test_diag.hpp); the assertions run either way. Example:
//   QD_DIAG_CONF=1 ./build_linux/test_bin "conf_file_list*"

// Verification suite for quadriga_lib::conf_file_list.
//
// Pins down: which files of a directory are listed and in which order, the short names and their
// position, shadowing of a file name by an earlier directory, the ambiguity errors, directories that
// do not exist, and the three outputs; the folder of the shipped conf files, searched last, where a
// given file overrides a shipped file of the same name, the short names of the shipped files, and that a shipped
// short name that a given directory defines is skipped (qd_conf_file_list, which the wrappers call).
// Left to other suites: the content of the files (test_conf_file_read).
//
// Oracles: the expected lists are written by hand next to the directory content of each case. The
// reference behaviour is QuaDRiGa's supported_scenarios.m with two changes: 'ShortName' counts only on lines
// that are not comments, and a file whose name is shadowed by an earlier directory is skipped completely.
//
// Conventions: every case builds its own directories 'test_conf_file_list_*' in the working directory
// and removes them; no two cases use the same name. Names are sorted byte-wise, so digits come before
// upper case before lower case. The cases of the listing rules leave out the shipped folder (list_own).
// The shipped folder is the one compiled in by CMake; a test binary configured for a system prefix needs
// the installed files.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "quadriga_gbsm.hpp"
#include "qd_helpers_gbsm.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qd_test_diag.hpp"
#include "qd_test_flags.hpp"
QD_TEST_DIAG_SWITCH("QD_DIAG_CONF")

namespace
{
    typedef std::vector<std::string> strvec;

    // A directory that is created empty and removed with its content when it goes out of scope
    struct tmp_dir
    {
        std::string name;
        explicit tmp_dir(const std::string &n) : name(n)
        {
            std::filesystem::remove_all(name);
            std::filesystem::create_directory(name);
        }
        ~tmp_dir() { std::filesystem::remove_all(name); }
        void add(const std::string &file, const std::string &content = "") const
        {
            std::ofstream f(name + "/" + file, std::ios::binary);
            f << content;
        }
    };

    // The listing of the given directories only, without the folder of the shipped conf files
    strvec list_own(const strvec &dirs, strvec *files = nullptr, strvec *file_dirs = nullptr, bool parse = true)
    {
        return quadriga_lib::conf_file_list(dirs, files, file_dirs, qdt_flags({{"shortnames", parse}}));
    }

    void print_list(const char *title, const strvec &scen, const strvec &files, const strvec &dirs)
    {
        QD_DIAG("\n# diag: conf_file_list %s\n", title);
        QD_DIAG("index,scenario,file_name,file_dir\n");
        for (size_t i = 0; i < scen.size(); ++i)
            QD_DIAG("%d,%s,%s,%s\n", (int)i, scen[i].c_str(), i < files.size() ? files[i].c_str() : "?",
                    i < dirs.size() ? dirs[i].c_str() : "?");
    }
}

TEST_CASE("conf_file_list - files ending in .conf are listed in byte-wise sorted order")
{
    tmp_dir d("test_conf_file_list_sorted");
    d.add("b.conf");
    d.add("A.conf");
    d.add("aa.conf"); // byte-wise order puts it after "QuaDRiGa_x", a case-insensitive order before it
    d.add("10.conf");
    d.add("mmMAGIC_x.conf");
    d.add("QuaDRiGa_x.conf");
    d.add("3GPP_38.901_UMa.conf"); // dots in the name: only the last extension is removed
    d.add("notes.txt");
    d.add("old.conf.bak");
    d.add("UPPER.CONF"); // the extension is case-sensitive
    d.add("conf");
    std::filesystem::create_directory(d.name + "/folder.conf"); // not a file
    std::filesystem::create_directory(d.name + "/sub");
    { std::ofstream f(d.name + "/sub/nested.conf"); } // not recursive

    strvec scen = {"stale"}, files = {"stale"}, dirs = {"stale"};
    scen = list_own({d.name}, &files, &dirs);
    print_list("sorted order", scen, files, dirs);

    const strvec ref = {"10", "3GPP_38.901_UMa", "A", "QuaDRiGa_x", "aa", "b", "mmMAGIC_x"};
    CHECK(scen.size() == 7);
    CHECK(scen == ref);
    REQUIRE(files.size() == 7);
    REQUIRE(dirs.size() == 7);
    for (size_t i = 0; i < 7; ++i)
    {
        CHECK(files[i] == ref[i] + ".conf");
        CHECK(dirs[i] == d.name);
    }
}

TEST_CASE("conf_file_list - short names follow their file, comments do not define one")
{
    tmp_dir d("test_conf_file_list_short");
    d.add("UMa_LOS.conf", "% ShortName = InComment\nDS_mu = -7 % ShortName = AfterValue\nShortName = Ul % x\n");
    d.add("UMa_NLOS.conf", "ShortName=Un\r\nDS_mu = -6\r\n\tShortName\t=\tUn2\r\n");
    d.add("Plain.conf", "DS_mu = -6\n");
    d.add("Broken.conf", "DS_mu = abc\nthis is not a conf line\nNumClusters = -1\n"); // content is not checked here

    strvec scen, files, dirs;
    scen = list_own({d.name}, &files, &dirs);
    print_list("short names", scen, files, dirs);

    CHECK(scen.size() == 7);
    CHECK(scen == strvec{"Broken", "Plain", "UMa_LOS", "Ul", "UMa_NLOS", "Un", "Un2"});
    CHECK(files == strvec{"Broken.conf", "Plain.conf", "UMa_LOS.conf", "UMa_LOS.conf", "UMa_NLOS.conf",
                          "UMa_NLOS.conf", "UMa_NLOS.conf"});
    CHECK(dirs == strvec(7, d.name));

    // Without parsing, only the files are listed
    scen = list_own({d.name}, &files, &dirs, false);
    CHECK(scen.size() == 4);
    CHECK(scen == strvec{"Broken", "Plain", "UMa_LOS", "UMa_NLOS"});
    CHECK(files == strvec{"Broken.conf", "Plain.conf", "UMa_LOS.conf", "UMa_NLOS.conf"});
    CHECK(dirs == strvec(4, d.name));
}

TEST_CASE("conf_file_list - a file name defined by an earlier directory is skipped completely")
{
    tmp_dir a("test_conf_file_list_shadow_a"), b("test_conf_file_list_shadow_b");
    a.add("X.conf", "ShortName = Xs\n");
    a.add("Z.conf");
    b.add("X.conf", "ShortName = Other\n"); // shadowed: neither the file nor its short name is listed
    b.add("Y.conf", "ShortName = Ys\n");
    b.add("A.conf");

    strvec scen, files, dirs;
    scen = list_own({a.name, b.name}, &files, &dirs);
    print_list("two directories, X.conf shadowed", scen, files, dirs);

    CHECK(scen.size() == 6);
    CHECK(scen == strvec{"X", "Xs", "Z", "A", "Y", "Ys"}); // directory order first, then name order
    CHECK(files == strvec{"X.conf", "X.conf", "Z.conf", "A.conf", "Y.conf", "Y.conf"});
    CHECK(dirs == strvec{a.name, a.name, a.name, b.name, b.name, b.name});

    // The other order of the directories lets the other X.conf win
    scen = list_own({b.name, a.name}, &files, &dirs);
    CHECK(scen.size() == 6);
    CHECK(scen == strvec{"A", "X", "Other", "Y", "Ys", "Z"});
    CHECK(dirs == strvec{b.name, b.name, b.name, b.name, b.name, a.name});

    // A copy of a file with its short name in a second directory is not ambiguous
    b.add("Z.conf", "ShortName = Zs\n");
    a.add("Z.conf", "ShortName = Zs\n");
    CHECK_NOTHROW(scen = list_own({a.name, b.name}, &files, &dirs));
    CHECK(scen == strvec{"X", "Xs", "Z", "Zs", "A", "Y", "Ys"});

    // The same directory twice adds nothing
    strvec once, twice;
    once = list_own({a.name});
    twice = list_own({a.name, a.name});
    CHECK(once == twice);
}

TEST_CASE("conf_file_list - directories that do not exist are skipped")
{
    tmp_dir a("test_conf_file_list_skip_a");
    a.add("X.conf");
    a.add("plain_file");

    strvec scen = {"stale"}, files = {"stale"}, dirs = {"stale"};

    SECTION("no directory")
    {
        scen = list_own({}, &files, &dirs);
        CHECK(scen.empty());
        CHECK(files.empty());
        CHECK(dirs.empty());
    }

    SECTION("missing directory and a file given as directory")
    {
        CHECK_NOTHROW(scen = list_own(
                          {"test_conf_file_list_no_such_dir", a.name + "/plain_file", a.name, a.name + "/X.conf"}, &files, &dirs));
        CHECK(scen.size() == 1);
        CHECK(scen == strvec{"X"});
        CHECK(dirs == strvec{a.name});
    }

    SECTION("directory without conf files")
    {
        tmp_dir e("test_conf_file_list_skip_b");
        scen = list_own({e.name});
        CHECK(scen.empty());
    }

    SECTION("the directory is returned as given")
    {
        const std::string with_slash = a.name + "/";
        scen = list_own({with_slash}, &files, &dirs);
        CHECK(scen == strvec{"X"});
        CHECK(dirs == strvec{with_slash});
    }
}

TEST_CASE("conf_file_list - an empty string is the current directory")
{
    // The working directory may hold other conf files, so only the presence of this one is asserted
    const std::string fn = "test_conf_file_list_cwd_Qz7.conf";
    {
        std::ofstream f(fn, std::ios::binary);
        f << "ShortName = test_conf_file_list_cwd_short\n";
    }

    strvec scen, files, dirs;
    try
    {
        scen = list_own({""}, &files, &dirs);
    }
    catch (...)
    {
        std::filesystem::remove(fn);
        throw;
    }
    std::filesystem::remove(fn);

    REQUIRE(files.size() == scen.size());
    REQUIRE(dirs.size() == scen.size());
    int found = -1;
    for (size_t i = 0; i < scen.size(); ++i)
        if (scen[i] == "test_conf_file_list_cwd_Qz7")
            found = (int)i;
    REQUIRE(found >= 0);
    REQUIRE((size_t)found + 1 < scen.size());
    CHECK(files[found] == fn);
    CHECK(dirs[found] == "");
    CHECK(scen[found + 1] == "test_conf_file_list_cwd_short");
    CHECK(dirs[found + 1] == "");
}

TEST_CASE("conf_file_list - input validation")
{
    tmp_dir a("test_conf_file_list_valid_a"), b("test_conf_file_list_valid_b");
    a.add("M.conf", "ShortName = Ms\n");
    a.add("N.conf", "ShortName = Ns\n");

    strvec scen = {"marker"}, files = {"marker"}, dirs = {"marker"};
    const strvec marker = {"marker"};

    SECTION("valid baseline")
    {
        CHECK_NOTHROW(scen = list_own({a.name, b.name}, &files, &dirs));
        CHECK(scen == strvec{"M", "Ms", "N", "Ns"});
        CHECK_NOTHROW(scen = list_own({a.name, b.name})); // optional outputs omitted
        CHECK(scen == strvec{"M", "Ms", "N", "Ns"});
    }

    SECTION("unknown flag")
    {
        CHECK_THROWS_WITH(quadriga_lib::conf_file_list({a.name}, nullptr, nullptr, "bogus"),
                          "Input 'flags' has the unknown flag 'bogus'; allowed: 'shortnames', 'shipped'.");
    }

    SECTION("outputs that alias inputs")
    {
        strvec d = {a.name, b.name};
        CHECK_THROWS_AS(scen = list_own(d, &files, &d), std::invalid_argument);     // file_dirs is 'dirs'
        CHECK_THROWS_AS(scen = list_own(d, &files, &files), std::invalid_argument); // file_dirs is 'file_names'
        CHECK(d == strvec{a.name, b.name});
        CHECK(scen == marker);
    }

    SECTION("short name equals an earlier file name")
    {
        a.add("N.conf", "ShortName = M\n");
        CHECK_THROWS_AS(scen = list_own({a.name, b.name}, &files, &dirs), std::runtime_error);
        CHECK(scen == marker); // outputs untouched
        CHECK(files == marker);
        CHECK(dirs == marker);
        CHECK_NOTHROW(scen = list_own({a.name, b.name}, &files, &dirs, false)); // not parsed
        CHECK(scen == strvec{"M", "N"});
    }

    SECTION("short name equals its own file name")
    {
        a.add("N.conf", "ShortName = N\n"); // ignored, as in a copy of a shipped file saved under its short name
        CHECK_NOTHROW(scen = list_own({a.name}, &files, &dirs));
        CHECK(scen == strvec{"M", "Ms", "N"}); // N once
        CHECK(files == strvec{"M.conf", "M.conf", "N.conf"});
    }

    SECTION("short name equals an earlier short name, same file")
    {
        a.add("N.conf", "ShortName = Ns\nShortName = Ns\n");
        CHECK_THROWS_AS(scen = list_own({a.name}), std::runtime_error);
    }

    SECTION("short name equals an earlier short name, other directory")
    {
        b.add("P.conf", "ShortName = Ms\n");
        CHECK_THROWS_AS(scen = list_own({a.name, b.name}, &files, &dirs), std::runtime_error);
        CHECK(scen == marker);
    }

    SECTION("file name equals an earlier short name")
    {
        a.add("Ms.conf"); // sorted after M.conf, which defines the short name 'Ms'
        CHECK_THROWS_AS(scen = list_own({a.name}), std::runtime_error);
        b.add("Ns.conf");
        std::filesystem::remove(a.name + "/Ms.conf");
        CHECK_THROWS_AS(scen = list_own({a.name, b.name}), std::runtime_error);
        CHECK(scen == marker);
    }

    SECTION("malformed ShortName line")
    {
        a.add("N.conf", "ShortName =\n");
        CHECK_THROWS_AS(scen = list_own({a.name}), std::runtime_error);
        a.add("N.conf", "ShortName = two words\n");
        CHECK_THROWS_AS(scen = list_own({a.name}), std::runtime_error);
        CHECK(scen == marker);
    }
}

TEST_CASE("conf_file_list - a listed file that cannot be read is an error only when its short names are read")
{
    tmp_dir d("test_conf_file_list_unreadable");
    d.add("A.conf", "ShortName = As\n");
    d.add("B.conf", "ShortName = Bs\n");
    const std::string fn = d.name + "/B.conf";
    std::filesystem::permissions(fn, std::filesystem::perms::none);

    // Skipped where the permissions are not enforced (running as root, Windows)
    const bool readable = std::ifstream(fn).is_open();
    if (readable)
    {
        std::filesystem::permissions(fn, std::filesystem::perms::owner_all);
        SKIP("file permissions are not enforced");
    }

    strvec scen = {"marker"}, files = {"marker"}, dirs = {"marker"};
    CHECK_THROWS_AS(scen = list_own({d.name}, &files, &dirs), std::runtime_error);
    CHECK(scen == strvec{"marker"}); // outputs untouched
    CHECK(files == strvec{"marker"});
    CHECK(dirs == strvec{"marker"});

    // Without reading the short names the file is listed
    CHECK_NOTHROW(scen = list_own({d.name}, &files, &dirs, false));
    CHECK(scen == strvec{"A", "B"});
    CHECK(files == strvec{"A.conf", "B.conf"});

    std::filesystem::permissions(fn, std::filesystem::perms::owner_all);
}

TEST_CASE("conf_file_list - a symbolic link to a regular file is listed, other links are skipped")
{
    tmp_dir d("test_conf_file_list_links"), t("test_conf_file_list_links_target");
    t.add("Real.conf", "ShortName = Rs\n");
    std::filesystem::create_directory(t.name + "/Dir.conf");
    const std::filesystem::path target = std::filesystem::absolute(t.name);

    // Skipped where symbolic links cannot be created (Windows without the privilege)
    std::error_code ec1, ec2, ec3;
    std::filesystem::create_symlink(target / "Real.conf", d.name + "/Link.conf", ec1);
    std::filesystem::create_symlink(target / "Missing.conf", d.name + "/Dangling.conf", ec2);
    std::filesystem::create_directory_symlink(target / "Dir.conf", d.name + "/DirLink.conf", ec3);
    if (ec1 || ec2 || ec3)
        SKIP("symbolic links cannot be created");

    strvec scen, files, dirs;
    scen = list_own({d.name}, &files, &dirs);
    print_list("symbolic links", scen, files, dirs);
    CHECK(scen.size() == 2);
    CHECK(scen == strvec{"Link", "Rs"}); // the short name is read through the link
    CHECK(files == strvec{"Link.conf", "Link.conf"});
    CHECK(dirs == strvec(2, d.name));
}

TEST_CASE("conf_file_list - a UTF-8 byte order mark before the first short name is skipped")
{
    // As in conf_file_read: EF BB BF at the start of the file is removed
    tmp_dir d("test_conf_file_list_bom");
    d.add("Bom.conf", "\xEF\xBB\xBF"
                      "ShortName = Bs\nShortName = Bt\n");
    d.add("Plain.conf", "\xEF\xBB\xBF% comment\nShortName = Ps\n");

    strvec scen, files;
    scen = list_own({d.name}, &files);
    print_list("byte order mark", scen, files, strvec(scen.size(), d.name));
    CHECK(scen == strvec{"Bom", "Bs", "Bt", "Plain", "Ps"});
}

TEST_CASE("conf_file_list - the shipped conf files are listed after the given directories")
{
    tmp_dir a("test_conf_file_list_shipped_a");
    a.add("X.conf", "ShortName = Xs\n");

    // Oracle: the listing of the shipped folder given explicitly
    strvec shipped, files, dirs;
    shipped = quadriga_lib::conf_file_list({}, &files, &dirs);
    print_list("shipped", shipped, files, dirs);
    REQUIRE(!shipped.empty());
    CHECK(std::filesystem::path(dirs[0]).is_absolute());
    CHECK(dirs == strvec(dirs.size(), dirs[0]));
    CHECK(std::filesystem::is_regular_file(dirs[0] + "/3GPP_38.901_v19_UMa_LOS.conf"));
    strvec ref_files, ref_dirs;
    CHECK(list_own({dirs[0]}, &ref_files, &ref_dirs) == shipped);
    CHECK(ref_files == files);

    // Each shipped file is followed by its short name, the file name without the prefix
    const strvec bare = quadriga_lib::conf_file_list({}, nullptr, nullptr, "shipped");
    REQUIRE(shipped.size() == 2 * bare.size());
    for (size_t i = 0; i < bare.size(); ++i)
    {
        CHECK(shipped[2 * i] == bare[i]);
        CHECK(shipped[2 * i + 1] == bare[i].substr(16));
        CHECK(files[2 * i + 1] == files[2 * i]);
    }

    // Given directory first; the shipped folder given in 'dirs' adds nothing
    strvec ref = {"X", "Xs"};
    ref.insert(ref.end(), shipped.begin(), shipped.end());
    CHECK(quadriga_lib::conf_file_list({a.name}) == ref);
    CHECK(quadriga_lib::conf_file_list({dirs[0]}, nullptr, &ref_dirs) == shipped);
    CHECK(ref_dirs == dirs);

    // A file of a given directory with the name of a shipped file wins, the shipped file and its short name are
    // skipped; the first shipped name sorts before "X"
    a.add(shipped[0] + ".conf");
    ref = {shipped[0], "X", "Xs"};
    ref.insert(ref.end(), shipped.begin() + 2, shipped.end());
    strvec scen;
    scen = quadriga_lib::conf_file_list({a.name}, nullptr, &ref_dirs);
    REQUIRE(scen == ref);
    CHECK(ref_dirs[0] == a.name);
    CHECK(ref_dirs[3] == dirs[0]);
}

TEST_CASE("conf_file_list - a shipped short name that a given directory defines is skipped")
{
    // A user file UMa_NLOS.conf (a copy of the shipped file with its ShortName line) and a user short name UMi_LOS: no
    // error, the user's entries are listed, the shipped short names UMa_NLOS and UMi_LOS are skipped, all other shipped
    // entries stay
    tmp_dir a("test_conf_file_list_user_short");
    a.add("UMa_NLOS.conf", "% copy of a shipped file\nShortName = UMa_NLOS\n");
    a.add("Y.conf", "ShortName = UMi_LOS\n");

    strvec shipped, sh_files, sh_dirs;
    shipped = quadriga_lib::conf_file_list({}, &sh_files, &sh_dirs);
    REQUIRE(!sh_dirs.empty());
    strvec ref = {"UMa_NLOS", "Y", "UMi_LOS"};
    for (const auto &s : shipped)
        if (s != "UMa_NLOS" && s != "UMi_LOS")
            ref.push_back(s);

    strvec scen, files, dirs;
    REQUIRE_NOTHROW(scen = quadriga_lib::conf_file_list({a.name}, &files, &dirs));
    print_list("user short names", scen, files, dirs);
    CHECK(scen == ref);
    REQUIRE(scen.size() == ref.size());
    CHECK(std::count(scen.begin(), scen.end(), std::string("UMa_LOS")) == 1);
    CHECK(files[0] == "UMa_NLOS.conf");
    CHECK(dirs[0] == a.name);
    CHECK(files[2] == "Y.conf");
    CHECK(dirs[2] == a.name);
    CHECK(dirs.back() == sh_dirs[0]);
}

TEST_CASE("conf_file_list - only short names of the shipped folder that equal a given entry are skipped")
{
    // qd_conf_file_list with a stand-in for the shipped folder: its short names As (a short name in u) and Bs (a
    // file in u) are skipped, Bt and Ct are listed
    tmp_dir u("test_conf_file_list_rule_u"), s("test_conf_file_list_rule_s");
    u.add("A.conf", "ShortName = As\n");
    u.add("Bs.conf");
    s.add("B.conf", "ShortName = As\nShortName = Bs\nShortName = Bt\n");
    s.add("C.conf", "ShortName = Ct\n");

    strvec scen, files, dirs;
    REQUIRE_NOTHROW(scen = qd_conf_file_list({u.name}, &files, &dirs, true, s.name));
    print_list("shipped stand-in", scen, files, dirs);
    CHECK(scen == strvec{"A", "As", "Bs", "B", "Bt", "C", "Ct"});
    CHECK(files == strvec{"A.conf", "A.conf", "Bs.conf", "B.conf", "B.conf", "C.conf", "C.conf"});
    CHECK(dirs == strvec{u.name, u.name, u.name, s.name, s.name, s.name, s.name});
    CHECK(qd_conf_file_list({u.name}, nullptr, nullptr, false, s.name) == strvec{"A", "Bs", "B", "C"});

    // No shipped folder: only the given directories; the folder given in 'dirs' follows the rules of a given one
    CHECK(qd_conf_file_list({u.name}, nullptr, nullptr, true, "") == strvec{"A", "As", "Bs"});
    CHECK_THROWS_AS(list_own({u.name, s.name}), std::runtime_error);

    // The other duplicates still throw: a shipped short name that equals an earlier shipped short name or file name,
    // a shipped file name that equals a short name of a given directory
    s.add("D.conf", "ShortName = Ct\n");
    CHECK_THROWS_AS(qd_conf_file_list({u.name}, nullptr, nullptr, true, s.name), std::runtime_error);
    s.add("D.conf", "ShortName = B\n");
    CHECK_THROWS_AS(qd_conf_file_list({u.name}, nullptr, nullptr, true, s.name), std::runtime_error);
    std::filesystem::remove(s.name + "/D.conf");
    u.add("E.conf", "ShortName = C\n");
    CHECK_THROWS_AS(qd_conf_file_list({u.name}, nullptr, nullptr, true, s.name), std::runtime_error);
}
