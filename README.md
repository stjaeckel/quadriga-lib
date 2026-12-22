# Quadriga-Lib

[![PyPI](https://img.shields.io/pypi/v/quadriga-lib)](https://pypi.org/project/quadriga-lib/)
[![Python](https://img.shields.io/pypi/pyversions/quadriga-lib)](https://pypi.org/project/quadriga-lib/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-quadriga--lib.org-informational)](https://quadriga-lib.org)

Realistic radio channels for mobile and Wi-Fi network simulation.

Quadriga-Lib is an open-source library built on the 3GPP TR 38.901 and IEEE 802.11 channel models: a fast C++ core with MATLAB, Octave and Python interfaces. Its 3GPP models are [calibrated against 3GPP results](tools/calibration_study/report.md#11-where-does-the-calibration-land), with the scripts included. Documentation, tutorials and API reference: **[quadriga-lib.org](https://quadriga-lib.org)**.

## Relation to QuaDRiGa

Quadriga-Lib uses the concepts of the [QuaDRiGa](https://quadriga-channel-model.de) channel model, a geometry-based stochastic channel model written in MATLAB and published since 2014. It implements them in C++, with interfaces to MATLAB, Octave and Python. It is not a drop-in replacement for the MATLAB toolbox; functions, names and file formats follow their own API. The papers behind the models are listed on the [Publications](https://quadriga-lib.org/publications.html) page.

## Features

Use the parts together, or only the one you need:

- **Stochastic channel model**: TR 38.901 Release 19 scenarios with blockage and near field at the base station, CDL and TDL profiles, satellite link models of TR 38.811
- **IEEE 802.11 channels**: TGn A to F with TGac, TGax, TGah: several access points and stations, uplink and downlink
- **Array antennas**: 3GPP panels, handheld devices, steered beams, reflecting surfaces and your own patterns
- **Channel coefficients**: planar and spherical waves, frequency response, delay and angular spreads, capacity
- **Site-specific simulation**: OBJ scenes with materials, ray-mesh intersection, diffraction gain, export to Sionna RT
- **Channel data storage**: HDF5 channel files, readable with h5py or MATLAB, no HDF5 installation needed
- **Fast core**: C++17 and OpenMP on all cores, AVX2 where the CPU has it, no GPU needed
- **Acoustics** (experimental): scalar mode for sound waves, loudspeaker models, first material table

## Platforms

| Platform              | C++ | MATLAB | Octave | Python |
| :-------------------- | :-: | :----: | :----: | :----: |
| Linux (x86_64)        | yes | yes    | yes    | yes    |
| Windows (x64)         | yes | yes    | –      | yes    |
| macOS (Apple Silicon) | yes | yes    | yes    | yes    |

Python wheels exist for Python 3.11 to 3.15 on Linux (x86_64 and aarch64), Windows and macOS 15 or later. On macOS, only the Python module comes as a package; C++, MATLAB and Octave are built from source. Octave needs version 8.4 or later.

## Installation

Each release comes as binary packages on the [GitHub releases](https://github.com/stjaeckel/quadriga-lib/releases) page and as Python wheels on [PyPI](https://pypi.org/project/quadriga-lib/); the [Get started](https://quadriga-lib.org/download.html) page links the downloads of the latest release and has the steps for each platform. The `main` branch on GitHub may be ahead of the latest release.

| Package                 | How to install                                                                 |
| :---------------------- | :----------------------------------------------------------------------------- |
| Python (Linux, Windows, macOS) | `pip install quadriga-lib`                                            |
| Ubuntu 24.04 and 26.04 (`.deb`, MATLAB, Octave, C++) | download, then `sudo apt install ./quadriga-lib_<version>-1+<release>_amd64.deb`; MATLAB / Octave path: `/usr/share/quadriga-lib` |
| Windows (`.zip`, MATLAB, C++, Python wheels) | download and extract, e.g. to `C:\quadriga-lib`                       |
| Source                  | see [Building from source](#building-from-source)                              |

For MATLAB or Octave, add the folder that contains `+quadriga_lib` to the path, e.g. `addpath('/usr/share/quadriga-lib')`.

## Quick start

All three examples create a 4 × 4 3GPP antenna panel, generate the channels of an urban micro (UMi) network with 570 terminals, and compute the downlink capacity with dirty-paper coding and interference from all other cells. They print the mean capacity per terminal, 1.96 bit/s/Hz. More examples are in the [tutorials](https://quadriga-lib.org/tutorials.html) and the API references.

**Python**

```python
import quadriga_lib as qd

ant = qd.arrayant.generate_antenna('3gpp', panel=[4, 4], center_freq=3.7e9)
chan, _, _, ind = qd.channel.tr38901(ant, qd.arrayant.generate_antenna('iso'), 'UMi', 3.7e9,
    n_ut=10, seed=1, flags='all')
rate = qd.channel.calc_capacity(chan, [0], 20e6, flags='dpc', chan_ind=ind, tx_power_dBm=44)
print(rate.mean())
```

**MATLAB / Octave**

```matlab
ant = quadriga_lib.generate_antenna('3gpp', [], 3.7e9, [], [4, 4]);
[chan, ~, ~, ind] = quadriga_lib.get_channels_tr38901(ant, quadriga_lib.generate_antenna('iso'), ...
    'UMi', 3.7e9, 10, 1, 'all');
rate = quadriga_lib.calc_capacity(chan, 0, 20e6, 'dpc', ind, [], 44);
disp(mean(rate(:)))
```

**C++**

```cpp
#include <quadriga_lib.hpp>
#include <iostream>

int main()
{
    using namespace quadriga_lib;
    arma::umat ind;
    auto ant = generate_antenna<double>("3gpp", NAN, 3.7e9, {}, {4, 4});
    auto chan = get_channels_tr38901({ant}, {generate_antenna<double>("iso")}, "UMi", 3.7e9, 10, 1,
        "all", {}, {}, {}, {}, {}, {}, {}, {}, "", NAN, {}, {}, {}, {}, nullptr, nullptr, &ind);
    auto rate = calc_capacity(chan, 0.0, 20e6, "dpc", ind, {}, 44.0);
    std::cout << arma::mean(arma::vectorise(rate)) << "\n";
}
```

Compile on Linux in the source folder after `make`; `make` unpacks the Armadillo headers into `build_linux` only if the system has none, and with a system Armadillo the second `-I` is left out. On macOS, the build folder is `build_macos` and OpenMP is enabled with `-Xclang -fopenmp -lomp` and the folders of `brew --prefix libomp`.

```bash
g++ -std=c++17 -O2 -fopenmp -I include -I build_linux/armadillo-*/include example.cpp lib/libquadriga.a -o example
```

## Building from source

### Requirements

- C++17 compiler (GCC 11 or newer on Linux, MSVC 2022 on Windows, Apple Clang on macOS) and CMake 3.18 or newer
- Optional: MATLAB (with a supported compiler, see [MATLAB and GCC](#matlab-and-gcc)), Octave 8.4 or later (Linux and macOS), Python 3 with `numpy` and `pytest`
- Bundled in `external/` (no install needed): Armadillo, pybind11, Catch2, MOxUnit, pugixml, the MATLAB MEX headers
- Optional, tests only: HDF5 C library 1.12 or newer, for an interoperability test of the HDF5 channel files
- Optional, faster builds: Ninja, ccache and mold (see [Faster builds](#faster-builds))

### Linux

```bash
sudo apt install build-essential cmake git python3-dev python3-numpy python3-pytest octave-dev
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
make
make python_install
```

`make` (`GNUmakefile`) configures CMake in `build_linux/`, builds, and installs into the repository folder: the static library `libquadriga.a` and the Python module into `lib/`, the MATLAB / Octave MEX files and help files into `+quadriga_lib/`. The MATLAB interface is built when `matlab` is on the `PATH`, with GCC 12 (see [MATLAB and GCC](#matlab-and-gcc)). `make python_install` copies the Python module into the active (virtual or conda) environment; `PYTHONPATH=/path/to/quadriga-lib/lib` works as well. MATLAB / Octave: `addpath('/path/to/quadriga-lib')`. C++: headers in `include/`, link `lib/libquadriga.a` with `-fopenmp` (see [Quick start](#quick-start)).

### macOS

On a Mac with Apple Silicon, with the Xcode Command Line Tools and [Homebrew](https://brew.sh); `octave` is optional:

```bash
xcode-select --install
brew install cmake ninja libomp octave
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
make
make python_install
```

`make` works as on Linux, with Apple Clang and the build folder `build_macos/`. The Python module is built for the `python3` on the `PATH`, which needs `numpy` (e.g. in an activated virtual environment). The MATLAB interface (R2024a or later) needs `make matlab=ON` when `matlab` is not on the `PATH`; its MEX files use the OpenMP runtime that MATLAB brings. OpenMP comes from Homebrew's `libomp`; without it, the library runs on one thread. Intel Macs are not supported.

### Windows

1. Install the Build Tools for Visual Studio 2022 with the workload "Desktop development with C++" (it includes CMake and Ninja), Git, and Python 3.11 or newer with `numpy` and `pytest` for the Python module and its tests; optionally MATLAB.
2. Open the "x64 Native Tools Command Prompt" and run:

```bat
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
nmake
```

`nmake` (`Makefile`) builds in `build_windows\` the library (`quadriga.lib`) and the Python module into `lib\`, and the MATLAB interface into `+quadriga_lib\`. MATLAB: `addpath('C:\path\to\quadriga-lib')`. Python: `set PYTHONPATH=C:\path\to\quadriga-lib\lib`. Octave is not supported on Windows.

### Conda

The conda environment `quadriga` has everything for the tests, the tutorials and the website, and on Linux also the compiler, CMake and Octave. On Linux, in the repository folder:

```bash
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy matplotlib \
    jupyter octave octave_kernel cxx-compiler cmake make git \
    pytest h5py pandoc resvg markdown-it-py mdit-py-plugins
conda activate quadriga
make
make python_install
```

In an active environment, `make` uses its compiler and Octave. If MATLAB is on the `PATH`, `make` uses GCC 12 of the system instead (see [MATLAB and GCC](#matlab-and-gcc)); `make matlab=OFF` leaves the MATLAB interface out.

On Windows, the compiler and CMake are installed as described under [Windows](#windows). In the Miniforge Prompt:

```bat
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy matplotlib ^
    jupyter pytest h5py pandoc resvg markdown-it-py mdit-py-plugins
conda activate quadriga
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
nmake
conda env config vars set PYTHONPATH=%CD%\lib
```

The last line makes the Python module available in the environment; it is needed once, and takes effect after `conda deactivate` and `conda activate quadriga`. If the environment `quadriga` already exists, activate it and install the packages with `conda install` (without `-n quadriga`) instead.

### Build options

Options are variables at the top of `GNUmakefile` (Linux, macOS) and `Makefile` (Windows) and are set on the command line, e.g. `make matlab=OFF` or `nmake avx2=OFF`:

| Variable      | Default | Platforms             | Meaning                                                        |
| :------------ | :------ | :-------------------- | :------------------------------------------------------------- |
| `matlab`      | `ON`    | all                   | MATLAB MEX interface; `make` switches it off when `matlab` is not on the `PATH`, unless `matlab=ON` is given. MATLAB need not be installed to build it. |
| `octave`      | `ON`    | Linux, macOS          | Octave MEX interface                                           |
| `python`      | `ON`    | all                   | Python interface                                               |
| `avx2`        | `ON`    | Linux, Windows        | AVX2 acceleration, used only on CPUs that have it              |
| `tests`       | `OFF`   | all                   | Builds the C++ test binary; `make test` turns it on          |
| `USE_NINJA`   | `1` if installed (`make`), `1` (`nmake`) | all | Ninja instead of Make or the Visual Studio generator; switching needs a clean build |
| `gcc_version` | `12` if `matlab=ON`, else empty | Linux | Uses `gcc-<n>`/`g++-<n>`; empty: the compiler of an active conda environment, else the system compiler |
| `cuda`        | `OFF`   | Linux                 | CUDA GPU acceleration                                          |
| `shared_lib`  | `OFF`   | Linux, macOS          | Also builds a shared library, with the soname `libquadriga.so.<major>.<minor>`; the API may change between minor releases, so programs that link it are rebuilt for each minor release |
| `MATLAB_BIN`  | `matlab` | Linux, macOS         | MATLAB command used by `make test`                           |

The same switches exist as CMake options (`ENABLE_MATLAB`, `ENABLE_OCTAVE`, `ENABLE_PYTHON`, `ENABLE_AVX2`, `ENABLE_CUDA`, `ENABLE_SHARED_LIB`, `ENABLE_TESTS`) for calling CMake directly. `ENABLE_SANITIZERS` (default `OFF`) builds with AddressSanitizer and UndefinedBehaviorSanitizer and turns MATLAB, Octave and CUDA off. `ENABLE_FUZZING` (default `OFF`, Clang) builds the fuzz targets of [tests/fuzzing](tests/fuzzing/README.md) instead of the interfaces.

### Make targets

`make` on Linux and macOS, `nmake` on Windows; Windows has only a subset of the targets:

| Target                | Platforms     | Does                                                                |
| :-------------------- | :------------ | :------------------------------------------------------------------ |
| (none)                | all           | Builds and installs the library and all enabled interfaces          |
| `python`              | Linux, macOS  | Builds only the static library and the Python module                |
| `python_install`      | Linux, macOS  | Copies the Python module into the active environment                |
| `test`                | all           | Builds and runs the C++ tests, then the Octave, MATLAB and Python tests that are enabled; without MATLAB: `make test matlab=OFF` |
| `python_test`         | Linux, macOS  | Runs only the Python tests                                          |
| `test-asan`           | Linux         | Builds the C++ tests with AddressSanitizer and UndefinedBehaviorSanitizer in `build_linux_asan` and runs them |
| `test-clang`          | Linux         | Builds the C++ tests with Clang, libc++ and fused multiply-add in `build_linux_clang` and runs them; finds results that depend on the compiler (packages `clang`, `libc++-dev`, `libc++abi-dev`, `libomp-dev`) |
| `test-fuzz`           | Linux         | Builds the fuzz targets with Clang in `build_linux_fuzz` and fuzzes the library for `FUZZ_TIME` (default 10 minutes); see [tests/fuzzing/README.md](tests/fuzzing/README.md) |
| `docs`                | Linux, macOS  | Writes the documentation as Markdown files into `docs/` from the source comments (not tracked); on Windows `python docs_builder\build.py docs` |
| `website`             | all           | Builds the website into `website/`                                  |
| `tutorials`           | all           | Runs the tutorial notebooks into `tutorials/executed/`              |
| `release`             | Linux         | Builds the source package and the sdist, then three aarch64 wheels at a time, the x86_64 wheels and the Ubuntu packages, into `release/`, `dist/` and `wheelhouse/` |
| `pip-win`, `release-win` | Windows  | Build the Windows wheels, then the Windows package                  |
| `clean`               | all           | Removes build files; `make clean` keeps `website/` and the executed tutorials |
| `tidy`                | all           | Also removes the build folders and the installed interfaces; `make tidy` also `website/` and the executed tutorials |

The documentation targets are described in [docs_builder/README.md](docs_builder/README.md) and [website_builder/README.md](website_builder/README.md), the tutorials in [tutorials/README.md](tutorials/README.md).

### Tests

| Suite           | Location                          | Run directly                                                  |
| :-------------- | :-------------------------------- | :------------------------------------------------------------ |
| C++ (Catch2)    | `tests/catch2_tests/`             | `build_linux/test_bin` (one case: `build_linux/test_bin "<test name>"`) |
| MATLAB / Octave | `tests/mex_tests/`                | `octave --eval "cd tests; quadriga_lib_mex_tests;"`           |
| Python (pytest) | `tests/python_tests/`             | `PYTHONPATH=lib python3 -m pytest tests/python_tests -x`      |
| Fuzzing         | `tests/fuzzing/`                  | `make test-fuzz FUZZ_TIME=8h`; see [its README](tests/fuzzing/README.md) |

On macOS the test binary is `build_macos/test_bin`, on Windows `build_windows\test_bin.exe`.

### Faster builds

Three tools shorten the build when they are installed; CMake finds and uses them without further settings:

```bash
sudo apt install ninja-build ccache mold
```

- **Ninja** runs the build steps instead of Make; the `GNUmakefile` picks it when it is on the `PATH` (`USE_NINJA=0` turns it off; switching needs `make clean`).
- **ccache** keeps the compiled object files. A new build folder or a second checkout of the same sources then compiles almost nothing. Paths inside the source folder are hashed relative to it, so checkouts at different paths share one cache. The cache size is set with `ccache -M 20G`. `-D ENABLE_CCACHE=OFF` turns it off.
- **mold** links the MEX files, the Python module and the test binary in a fraction of the time of the default linker.

The MEX files share a precompiled header with Armadillo and the library headers, and the MEX, Python and test code is compiled with `-O2` (the library itself with `-O3`). Changing a library source therefore relinks the MEX files instead of compiling them again.

### MATLAB and GCC

MATLAB ships its own, older C++ runtime (`libstdc++`). MEX files built with a newer GCC than your MATLAB release supports fail to load with a `GLIBCXX_... not found` error. The `GNUmakefile` therefore uses GCC 12 whenever it builds the MATLAB interface. If your MATLAB release needs a different version, install it (e.g. `sudo apt install g++-11`) and build with `make gcc_version=11`. The compilers supported by each MATLAB release are listed by MathWorks.

## Repository layout

| Folder          | Content                                                                         |
| :-------------- | :------------------------------------------------------------------------------ |
| `src/`          | C++ sources with their documentation comments; related API functions may share a file|
| `include/`      | Public C++ headers                                                              |
| `api_mex/`      | MATLAB / Octave MEX interface sources                                           |
| `api_python/`   | Python interface sources (pybind11)                                             |
| `+quadriga_lib/`| Built MEX files and MATLAB help files                                           |
| `lib/`          | Built static library and Python module                                          |
| `tests/`        | C++, MATLAB / Octave and Python tests                                           |
| `data/`         | Scenario configuration files and material tables                                |
| `docs/`         | Documentation as Markdown files (the content of [quadriga-lib.org](https://quadriga-lib.org)), generated by `make docs`, not tracked |
| `docs_builder/` | Makes `docs/` and the MATLAB help files (Python standard library); see [its README](docs_builder/README.md) |
| `website_builder/` | Makes the website; not in the source package; see [its README](website_builder/README.md) |
| `tutorials/`    | Tutorial notebooks for the website; how to write and build them: see [its README](tutorials/README.md) |
| `md/`           | API specifications and development notes                                        |
| `tools/`        | Helper scripts, e.g. the HDF5 file converter                                    |
| `external/`     | Bundled third-party libraries                                                   |
| `debian/`       | Debian packaging                                                                |

The rules for adding or changing an API function are in `md/SPEC_CPP_API.md`, `md/SPEC_MATLAB_API.md` and `md/SPEC_PYTHON_API.md`.

## Contributing and bug reports

- **Bugs:** open a [bug report](https://github.com/stjaeckel/quadriga-lib/issues/new?template=bug_report.yml) with the library version and a small, self-contained example that shows the problem.
- **Feature requests:** use the [feature request form](https://github.com/stjaeckel/quadriga-lib/issues/new?template=feature_request.yml) and describe the task you want to solve.
- **Questions:** ask by email to [support@quadriga-lib.org](mailto:support@quadriga-lib.org).
- **Security problems:** report them privately, see [SECURITY.md](SECURITY.md).

Please search the [existing issues](https://github.com/stjaeckel/quadriga-lib/issues?q=is%3Aissue) first. How issues are handled, and how to contribute code, is described in [CONTRIBUTING.md](CONTRIBUTING.md).

## How to cite

If you use Quadriga-Lib in published work, please cite the software and the version you used:

```bibtex
@software{quadriga_lib,
  author  = {Jaeckel, Stephan},
  title   = {Quadriga-Lib: C++/MATLAB/Python library for radio channel modeling and simulation},
  url     = {https://github.com/stjaeckel/quadriga-lib},
  version = {<version>},
  year    = {<year>}
}
```

The installed version is returned by `quadriga_lib.version()`.

## Support

If Quadriga-Lib is useful to you, you can support its development via [GitHub Sponsors](https://github.com/sponsors/stjaeckel) or the options on [quadriga-lib.org](https://quadriga-lib.org).

## License

Apache License 2.0, see [LICENSE](LICENSE). Quadriga-Lib can be used in open-source and proprietary software.
