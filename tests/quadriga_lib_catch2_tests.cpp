// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include <catch2/catch_session.hpp>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>

#include <armadillo>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

// Each run works in its own new folder below the system's temporary folder, with copies of the input folders data/ and
// tests/data/. Relative paths in the tests refer to this folder, so concurrent runs do not share files and nothing is
// written to the source tree. The folder is removed at the end of the run; a crash leaves it behind.
static std::filesystem::path qd_start_dir, qd_run_dir;

// A file name relative to the folder test_bin was started in, as an absolute name (absolute names stay as they are)
std::string qd_test_start_path(const char *name) { return (qd_start_dir / name).string(); }

static void qd_enter_run_dir()
{
  namespace fs = std::filesystem;
  if (!fs::is_directory("data") || !fs::is_directory("tests/data"))
    throw std::runtime_error("Start test_bin from the repository root: the folders 'data' and 'tests/data' are needed.");

  qd_start_dir = fs::current_path();
  const fs::path tmp = fs::temp_directory_path();
  std::random_device rd;
  fs::path dir;
  do // create_directory returns false if the name exists and throws on other errors
    dir = tmp / ("quadriga_test_" + std::to_string(rd()) + "_" + std::to_string(rd()));
  while (!fs::create_directory(dir));
  qd_run_dir = dir;

  // Folders are created and files copied one by one, since a copied folder would keep a read-only mode of the source
  for (const char *in : {"data", "tests/data"})
  {
    fs::create_directories(dir / in);
    for (const fs::directory_entry &e : fs::recursive_directory_iterator(in))
      if (e.is_directory())
        fs::create_directories(dir / e.path());
      else
      {
        fs::copy_file(e.path(), dir / e.path());
        fs::permissions(dir / e.path(), fs::perms::owner_write, fs::perm_options::add);
      }
  }
  fs::current_path(dir);
}

static void qd_remove_run_dir()
{
  if (qd_run_dir.empty())
    return;
  std::error_code ec;
  std::filesystem::current_path(qd_start_dir, ec); // Windows cannot remove the current folder
  std::filesystem::remove_all(qd_run_dir, ec);
  if (ec)
    std::cerr << "Warning: cannot remove the test folder " << qd_run_dir << ": " << ec.message() << std::endl;
}

// Enters the folder of the run once Catch2 has opened its report files, whose names refer to the start folder.
// Reseeds the Armadillo random number generator before every test case and every SECTION run. A test then draws the
// same values in the full suite and when it runs alone (test_bin "<name>"), so a failure can be reproduced. The seed is
// the default seed of std::mt19937_64, the state of a fresh program; QD_TEST_SEED=<n> sets another one, e.g. to check
// that no test depends on the realisation of its random inputs.
class qd_test_listener : public Catch::EventListenerBase
{
public:
  using Catch::EventListenerBase::EventListenerBase;
  void testRunStarting(Catch::TestRunInfo const &) override { qd_enter_run_dir(); }
  void testCasePartialStarting(Catch::TestCaseInfo const &, uint64_t) override
  {
    const char *s = std::getenv("QD_TEST_SEED");
    arma::arma_rng::set_seed(s ? std::strtoull(s, nullptr, 10) : std::mt19937_64::default_seed);
  }
};
CATCH_REGISTER_LISTENER(qd_test_listener)

// Main function to run CATCH2
int main(int argc, char *argv[])
{
  int result = Catch::Session().run(argc, argv);
  qd_remove_run_dir(); // Not in testRunEnded, which Catch2 also calls from its signal handler after a crash
  return result;
}
