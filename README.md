# Quadriga-Lib

[![PyPI](https://img.shields.io/pypi/v/quadriga-lib)](https://pypi.org/project/quadriga-lib/)
[![Python](https://img.shields.io/pypi/pyversions/quadriga-lib)](https://pypi.org/project/quadriga-lib/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-quadriga--lib.org-informational)](http://quadriga-lib.org)

C++ library with MATLAB, Octave and Python interfaces for radio channel modeling and simulation.

Quadriga-Lib generates channel impulse responses for system-level studies of mobile radio networks. It also provides tools for antenna arrays, channel data storage and processing, and site-specific (ray-tracing) simulations. Documentation and API reference: **[quadriga-lib.org](http://quadriga-lib.org)**.

## Relation to QuaDRiGa

[QuaDRiGa](https://quadriga-channel-model.de) is a geometry-based stochastic channel model written in MATLAB. Quadriga-Lib builds on its concepts and implements them in C++, with interfaces to MATLAB, Octave and Python. It is not a drop-in replacement for the MATLAB toolbox; functions, names and file formats follow their own API. See the [API documentation](http://quadriga-lib.org) for what is available.

[QuaDRiGa-NG](https://github.com/stjaeckel/QuaDRiGa-NG) is a fork of the MATLAB QuaDRiGa toolbox that uses Quadriga-Lib in its backend.

## Features

- **Stochastic channel model (GBSM)**: large-scale and small-scale fading parameters, path loss, LOS probability, O2I loss, and scenario parameters for 3GPP TR 38.901 (configuration files in `data/config/`, installed to `share/quadriga-lib/config/`)
- **Link-level channel models**: the CDL and TDL models of 3GPP TR 38.901 and the NTN models of TR 38.811 (satellite links), and the TDL test profiles of TS 38.101-4, TS 36.101 and TS 38.101-5 (TDLA30, EPA, NTN-TDLA100, …), CDL with real antenna arrays and moving ends, TDL with fading per port pair, MIMO correlation (the matrices of TS 36.101 and TS 38.101-4), Doppler shift and beams; delay scaling, K-factor and delay window for both, angle scaling for CDL
- **IEEE 802.11 (Wi-Fi) indoor channel models**: TGn channel types A to F with the TGac, TGax and TGah extensions (MU-MIMO, floor penetration loss, time-evolving channels)
- **Spatially consistent random fields**: sum-of-sinusoids generators for correlated random variables
- **Antenna arrays**: predefined models (isotropic, dipole, ULA, 3GPP panels with several beams, reflecting surfaces), pattern interpolation, rotation, port weights, directivity and beamwidth, QDANT file format
- **Channel coefficients**: antenna patterns applied to path data (spherical and planar wave, multi-frequency, IRS), baseband frequency response, delay quantization, delay and angular spread, K-factor, XPR
- **Channel data storage**: HDF5 channel files for large datasets (read, write, reshape)
- **Site-specific simulation**: ray–triangle and ray–point intersection, mesh tools, OBJ and Mitsuba XML export, reading of QRT ray-tracing results
- **Acoustics (experimental)**: room-acoustic simulation with the ray tracer, loudspeaker models and acoustic material tables; under active development
- **Fast core**: C++17 with OpenMP, optional AVX2 and CUDA acceleration

## Platforms

| Platform              | C++ | MATLAB | Octave | Python |
| :-------------------- | :-: | :----: | :----: | :----: |
| Linux (x86_64)        | yes | yes    | yes    | yes    |
| Windows (x64)         | yes | yes    | –      | yes    |
| macOS (Apple Silicon) | yes | yes    | yes    | yes    |

Prebuilt Python wheels also exist for Linux aarch64. On macOS (15 or later), only the Python module comes as a package; C++, MATLAB and Octave are built from source.

## Installation

Binary packages are built for each release. The [download page](http://quadriga-lib.org/download.html) always offers the latest release; the `main` branch on GitHub may be ahead of it (see [Changes on main](#changes-on-main)).

| Package                     | How to install                                                                 |
| :-------------------------- | :----------------------------------------------------------------------------- |
| Python (Linux, Windows, macOS) | `pip install quadriga-lib`                                                  |
| Ubuntu (`.deb`)             | download from the [download page](http://quadriga-lib.org/download.html), then `sudo dpkg -i quadriga-lib_<version>+<distro>_amd64.deb`; MATLAB path: `/usr/share/quadriga-lib` |
| Windows (`.zip`)            | download and extract; contains the MEX files, static library, headers and Python wheels |
| Source                      | see [Building from source](#building-from-source)                              |

For MATLAB or Octave, add the folder that contains `+quadriga_lib` to the path, e.g. `addpath('/usr/share/quadriga-lib')`.

## Quick start

All three examples create a 2 × 2 3GPP antenna array at 3.7 GHz and print the directivity of the first element (about 9.8 dBi).

**Python**

```python
import quadriga_lib as qd

ant = qd.arrayant.generate_antenna('3gpp', panel=[2, 2], center_freq=3.7e9)
print(qd.version())
print(qd.arrayant.calc_directivity(ant, i_element=0))
```

**MATLAB / Octave**

```matlab
ant = quadriga_lib.generate_antenna('3GPP', 1, 3.7e9, [], [2, 2]);
disp(quadriga_lib.version())
disp(quadriga_lib.calc_directivity(ant, 1))
```

**C++**

```cpp
#include <quadriga_lib.hpp>
#include <iostream>

int main()
{
    auto ant = quadriga_lib::generate_antenna<double>("3GPP", 1.0, 3.7e9, {}, {2, 2});
    std::cout << quadriga_lib::quadriga_lib_version() << "\n";
    arma::vec directivity_dBi = quadriga_lib::calc_directivity(ant);
    std::cout << directivity_dBi(0) << " dBi\n";
}
```

```bash
g++ -std=c++17 -O2 -fopenmp -I include -I external/armadillo-15.6.2/include example.cpp lib/libquadriga.a -o example
```

More examples are in the usage sections of the [API documentation](http://quadriga-lib.org).

## Building from source

### Requirements

- C++17 compiler (GCC 11 or newer, MSVC 2022, or Apple Clang on macOS) and CMake 3.18 or newer
- Optional: MATLAB (with a supported compiler, see [MATLAB and GCC](#matlab-and-gcc)), Octave 8.4 or later with `octave-dev`, Python 3 with `numpy` and `pytest`
- Bundled in `external/` (no install needed): Armadillo, pybind11, Catch2, MOxUnit, pugixml
- Optional, tests only: HDF5 C library 1.12 or newer, for an interoperability test of the HDF5 channel files
- Optional, faster builds: Ninja, ccache and mold (see [Faster builds](#faster-builds))

On Ubuntu:

```bash
sudo apt install build-essential cmake git python3-dev python3-numpy python3-pytest octave-dev
```

### Linux

```bash
git clone https://github.com/stjaeckel/quadriga-lib
cd quadriga-lib
make
```

`make` configures CMake in `build_linux/`, builds, and installs into the repository folder:

| Output                              | Location           |
| :---------------------------------- | :----------------- |
| Static library `libquadriga.a`      | `lib/`             |
| Python module `quadriga_lib*.so`    | `lib/`             |
| MATLAB / Octave MEX files and help  | `+quadriga_lib/`   |

Then use it from:

- **MATLAB / Octave**: `addpath('/path/to/quadriga-lib')`
- **Python**: `export PYTHONPATH=/path/to/quadriga-lib/lib`, or `make python_install` to copy the module into the active environment's `site-packages`
- **C++**: headers in `include/`, link `lib/libquadriga.a` with `-fopenmp` (see the [C++ example](#quick-start))

### macOS

On a Mac with Apple Silicon, with the Xcode Command Line Tools and [Homebrew](https://brew.sh):

```bash
xcode-select --install                    # compiler
brew install cmake ninja libomp octave    # octave is optional
git clone https://github.com/stjaeckel/quadriga-lib
cd quadriga-lib
make
```

`make` works as on Linux, with Apple Clang and the build folder `build_macos/`. The Python module is built for the `python3` on the `PATH` (with `numpy`, e.g. in an activated virtual environment). The MATLAB interface (R2024a or later) needs `make matlab=ON` when `matlab` is not on the `PATH`; its MEX files use the OpenMP runtime that MATLAB brings. OpenMP comes from Homebrew's `libomp`; without it, the library runs on one thread. C++ programs link `lib/libquadriga.a` with `-Xclang -fopenmp -lomp` and the folders of `brew --prefix libomp`. Intel Macs are not supported.

### Build options

Options are variables at the top of `GNUmakefile` and can be overridden on the command line:

| Variable      | Default | Meaning                                                        |
| :------------ | :------ | :------------------------------------------------------------- |
| `matlab`      | `ON`    | MATLAB MEX interface; switched off when `matlab` is not on the `PATH`, unless `matlab=ON` is given |
| `gcc_version` | `12` if `matlab=ON`, else empty | Uses `gcc-12`/`g++-12`; empty: the compiler of an active conda environment, else the system compiler |
| `octave`      | `ON`    | Octave MEX interface                                           |
| `python`      | `ON`    | Python interface                                               |
| `avx2`        | `ON`    | AVX2 acceleration (turn off on CPUs without AVX2)              |
| `cuda`        | `OFF`   | CUDA GPU acceleration                                          |
| `shared_lib`  | `OFF`   | Also build a shared library                                    |
| `MATLAB_BIN`  | `matlab` | MATLAB command used by `make test`                            |

Example: the MATLAB interface on a machine without MATLAB (e.g. to build it for others), with GCC 12:

```bash
make matlab=ON
```

The same switches exist as CMake options (`ENABLE_MATLAB`, `ENABLE_OCTAVE`, `ENABLE_PYTHON`, `ENABLE_AVX2`, `ENABLE_CUDA`, `ENABLE_SHARED_LIB`, `ENABLE_TESTS`) if you prefer to call CMake directly. `ENABLE_SANITIZERS` (CMake only, default `OFF`) builds with AddressSanitizer and UndefinedBehaviorSanitizer for testing; it turns MATLAB, Octave and CUDA off. `ENABLE_FUZZING` (CMake only, default `OFF`, Clang) builds the fuzz targets of [tests/fuzzing](tests/fuzzing/README.md) instead of the interfaces.

### Faster builds

Three tools shorten the build when they are installed; CMake finds and uses them without further settings:

```bash
sudo apt install ninja-build ccache mold
```

- **Ninja** runs the build steps instead of Make; the `GNUmakefile` picks it when it is on the `PATH` (`USE_NINJA=0` turns it off; switching needs `make clean`).
- **ccache** keeps the compiled object files. A new build folder or a second checkout of the same sources then compiles almost nothing. Paths inside the source folder are hashed relative to it, so checkouts at different paths share one cache. The cache size is set with `ccache -M 20G`. `-D ENABLE_CCACHE=OFF` turns it off.
- **mold** links the MEX files, the Python module and the test binary in a fraction of the time of the default linker.

The MEX files share a precompiled header with Armadillo and the library headers, and the MEX, Python and test code is compiled with `-O2` (the library itself with `-O3`). Changing a library source therefore relinks the MEX files instead of compiling them again.

The shared library has the soname `libquadriga.so.<major>.<minor>`. The API may change between minor releases, so programs linked against the shared library are rebuilt for each minor release.

### Make targets

| Target                | Does                                                                |
| :-------------------- | :------------------------------------------------------------------ |
| `make`                | Builds and installs the library and all enabled interfaces          |
| `make python`         | Builds only the static library and the Python module                |
| `make python_install` | Copies the Python module into the active environment                |
| `make test`           | Builds and runs the C++ tests, then the Octave, MATLAB and Python tests that are enabled |
| `make python_test`    | Runs only the Python tests                                          |
| `make test-asan`      | Builds the C++ tests with AddressSanitizer and UndefinedBehaviorSanitizer in `build_linux_asan` and runs them |
| `make test-clang`     | Builds the C++ tests with Clang, libc++ and fused multiply-add in `build_linux_clang` and runs them; finds results that depend on the compiler (packages `clang`, `libc++-dev`, `libc++abi-dev`, `libomp-dev`) |
| `make test-fuzz`      | Builds the fuzz targets with Clang in `build_linux_fuzz` and fuzzes the library for `FUZZ_TIME` (default 10 minutes); see [tests/fuzzing/README.md](tests/fuzzing/README.md) |
| `make docs`           | Writes the documentation as Markdown files into `docs/` from the source comments (not tracked, about a second) |
| `make website`        | Builds the website into `website/`                                  |
| `make tutorials`      | Runs the tutorial notebooks into `tutorials/executed/`, four at a time |
| `make clean`          | Removes build files; keeps `website/` and the executed tutorials    |
| `make tidy`           | Also removes the build folders and `website/`, and clears the tutorials |

The documentation targets are described in [docs_builder/README.md](docs_builder/README.md) and [website_builder/README.md](website_builder/README.md), the tutorials in [tutorials/README.md](tutorials/README.md).

Without MATLAB, run the tests with `make test matlab=OFF`.

### Tests

| Suite           | Location                          | Run directly                                                  |
| :-------------- | :-------------------------------- | :------------------------------------------------------------ |
| C++ (Catch2)    | `tests/catch2_tests/`             | `build_linux/test_bin` (one case: `build_linux/test_bin "<test name>"`) |
| MATLAB / Octave | `tests/mex_tests/`                | `octave --eval "cd tests; quadriga_lib_mex_tests;"`           |
| Python (pytest) | `tests/python_tests/`             | `PYTHONPATH=lib python3 -m pytest tests/python_tests -x`      |
| Fuzzing         | `tests/fuzzing/`                  | `make test-fuzz FUZZ_TIME=8h`; see [its README](tests/fuzzing/README.md) |

### Windows

1. Install the Build Tools for Visual Studio 2022, CMake and Python 3.11 or newer (3.10 with `tomli`), which `nmake release-win` needs for its documentation check; optionally MATLAB, and `numpy` and `pytest` for the Python tests.
2. Open the "x64 Native Tools Command Prompt" and go to the repository folder.
3. Run `nmake` to build the library, the MEX files and the Python module; `nmake test` builds and runs the tests.

Octave is not supported on Windows.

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

If MATLAB is on the `PATH`, `make` uses GCC 12 of the system instead of the compiler of the environment (see [MATLAB and GCC](#matlab-and-gcc)); `make matlab=OFF` leaves the MATLAB interface out.

On Windows, the compiler and CMake are installed as described under [Windows](#windows); Octave is not supported. In the Miniforge Prompt:

```bat
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy matplotlib ^
    jupyter pytest h5py pandoc resvg markdown-it-py mdit-py-plugins
conda activate quadriga
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```

Then, in the repository folder, `nmake` builds the library, and `conda env config vars set PYTHONPATH=%CD%\lib` makes its Python module available in the environment. This is needed once; run `conda deactivate` and `conda activate quadriga` afterwards, so that it takes effect in the open prompt.

If the environment `quadriga` already exists, activate it and install the packages with `conda install` (without `-n quadriga`) instead.

### MATLAB and GCC

MATLAB ships its own, older C++ runtime (`libstdc++`). MEX files built with a newer GCC than your MATLAB release supports fail to load with a `GLIBCXX_... not found` error. The `GNUmakefile` therefore uses GCC 12 whenever it builds the MATLAB interface. If your MATLAB release needs a different version, install it (e.g. `sudo apt install g++-11`) and build with `make gcc_version=11`. The compilers supported by each MATLAB release are listed by MathWorks.

## Changes on main

The HDF5 channel files use file format version 4. Files of version 2 (written by quadriga-lib 0.12.4 and earlier) are rejected. Convert them once with:

```bash
python tools/hdf5_convert_v2.py old.hdf5 new.hdf5
```

This needs `numpy`, `h5py` and the `quadriga_lib` Python module, also for MATLAB and Octave users.

The MATLAB / Octave functions take and return complex data as one complex array instead of `_re` / `_im` pairs (`coeff` instead of `coeff_re` and `coeff_im`, also in channel structs). In C++, channel coefficients (`channel::coeff`), the ground permittivity `gr_eps` (`gbsm_rays`, `lsp_generate`, `ssf_clusters`, `ssf_rays`, `gbsm_paths2rays`) and the complex arguments of `get_channels_*`, `freq_response*`, `quantize_delays`, `interpolate_pattern` and `fast_slerp` are `std::complex` arrays; the optional complex outputs next to them are gone. The arrayant fields `e_theta`, `e_phi` and `port_weights` are complex arrays in C++, MATLAB / Octave and Python; the split fields `e_theta_re`, `e_theta_im`, `e_phi_re`, `e_phi_im`, `port_weights_re` and `port_weights_im` are rejected as unknown (with `strict` set to `False` / `false` they are ignored, and an arrayant without `port_weights` gets identity port weights). Changed signatures: `freq_response`, `freq_response_mf`, `gbsm_paths2rays`, `get_channels_irs`, `get_channels_multifreq`, `get_channels_planar`, `get_channels_spherical`, `interpolate_pattern`, `lsp_generate`, `quantize_delays`, `ssf_clusters` and `ssf_rays` have one complex argument or output where they had two; MATLAB / Octave and Python calls written for the old signatures can run without an error and give wrong results (e.g. `ssf_clusters` with separate `gr_eps_re` and `gr_eps_im`). The Octave interface needs Octave 8.4 or later; there is no Ubuntu 22.04 package.

The Python and MATLAB / Octave functions reject unknown keys or fields in the dicts and structs of arrayants and channels, as they did for rays and layouts, so misspelled and outdated names (e.g. `port_weights_re`) are no longer ignored. To keep own entries, set `strict` to `False` / `false` in the dict or struct, or pass `strict=False` to the Python function.

The Python index, count and label inputs reject bool values, fractional `Decimal` and `Fraction` values, fractions in object arrays, and complex, string, date and time values with a `ValueError`; before, `np.array([True, False])` was read as the indices 1, 0 and `np.array([1.9], dtype=object)` as the index 1.

`get_channels_ieee_indoor` (Python `channel.ieee_indoor`) has a new interface like `get_channels_tr38901`: `n_sta` in place of `n_users`, `time_grid` in place of `observation_time` and `update_interval`, grouped inputs (`doppler` with speeds in m/s, `modelpar`), positions (`sta_pos`, `ap_pos`, `sta_angles_deg`) in place of `dist` and `offset_angles_deg`, several APs, flags (also `uplink`) and the outputs `gain_dB` and `chan_ind`. `kf_dB` no longer forces LOS; the flags `los` and `nlos` do. The default STA sees the LOS path at the cluster-1 angles of TGac, and the path loss uses the 3D distance. The channels are named `AP<j>_STA<i>` (uplink `STA<i>_AP<j>`), counted from 1. C++ calls with positional arguments written for the old interface can compile and give other channels; check each call against the new argument order. The IEEE channels also follow TGn more closely: each tap fades around its table power also in a single snapshot, co-polarized links receive the path power on average (1.76 dB more than before on NLOS paths), the four polarization entries of each sub-path fade independently, the LOS path has no environment Doppler, and the vehicle reflection of model F holds 14 % of its tap at 40 km/h.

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
| `docs/`         | Documentation as Markdown files (the content of [quadriga-lib.org](http://quadriga-lib.org)), generated by `make docs`, not tracked |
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
  title   = {Quadriga-Lib: C++/MATLAB/Python library for radio channel modelling and simulation},
  url     = {https://github.com/stjaeckel/quadriga-lib},
  version = {<version>},
  year    = {<year>}
}
```

The installed version is returned by `quadriga_lib.version()`.

## Support

If Quadriga-Lib is useful to you, you can support its development via [GitHub Sponsors](https://github.com/sponsors/stjaeckel) or the options on [quadriga-lib.org](http://quadriga-lib.org).

## License

Apache License 2.0, see [LICENSE](LICENSE). Quadriga-Lib can be used in open-source and proprietary software.
