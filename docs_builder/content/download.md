+++
title = "Get started"
description = "Download and install Quadriga-Lib on Windows, Ubuntu and other Linux systems and macOS, from the packages or from the source code, with a first example in Python, MATLAB/Octave and C++."
lead = "Install Quadriga-Lib from the binary packages or build it from source on Windows, Linux or macOS, then run a first example in Python, MATLAB/Octave or C++. Each platform section is self-contained."
+++

## Download {#download}

- Source code: [quadriga_lib_{{ version }}.zip]({{ download_base_url }}/v{{ version }}/quadriga_lib_{{ version }}.zip)
- Windows package (MATLAB interface, library, headers, scenario files, Python wheels): [quadriga_lib_{{ version }}_win64.zip]({{ download_base_url }}/v{{ version }}/quadriga_lib_{{ version }}_win64.zip)
- Ubuntu packages (MATLAB and Octave interface, library, headers): [24.04 Noble]({{ download_base_url }}/v{{ version }}/quadriga-lib_{{ version }}-1+noble_amd64.deb) · [26.04 Resolute]({{ download_base_url }}/v{{ version }}/quadriga-lib_{{ version }}-1+resolute_amd64.deb)
- Python: `pip install quadriga-lib`

## Windows {#windows}

### Windows package

- Extract the ZIP file from the [download section](#download) to a folder of your choice, e.g. `C:\quadriga-lib`. It contains the MATLAB interface (`+quadriga_lib`), the static library, the headers, the scenario files and Python wheels.
- MATLAB: add the library to the path with `addpath('C:\quadriga-lib\quadriga_lib_{{ version }}_win64')` in the command window or in your `startup.m` file. Octave is not supported on Windows.

### Python

- Install from PyPI; wheels exist for Python 3.11 to 3.15:

```bat
pip install quadriga-lib
```

- Without internet access, install the wheel of the Windows package that matches your Python version (`python --version` shows it): `pip install wheels\quadriga_lib-{{ version }}-cp315-cp315-win_amd64.whl`.

### conda

- With [Miniforge](https://conda-forge.org/download/), in the "Miniforge Prompt":

```bat
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy
conda activate quadriga
pip install quadriga-lib
```

### From source

- Install the Build Tools for Visual Studio 2022 from the [Visual Studio older downloads](https://visualstudio.microsoft.com/vs/older-downloads/) page (MATLAB does not support Visual Studio 2026 yet) with the workload "Desktop development with C++"; it includes CMake and Ninja. Install [Git](https://git-scm.com/downloads/win), or take the source code from the [download section](#download) instead of `git clone`. Optionally MATLAB.
- With conda, set up the environment first, in the Miniforge Prompt. It also has the packages for the tests, the [tutorials](tutorials.html) and the website. If the environment `quadriga` already exists, activate it and install the packages with `conda install` (without `-n quadriga`) instead:

```bat
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy matplotlib ^
    jupyter pytest h5py pandoc resvg markdown-it-py mdit-py-plugins
conda activate quadriga
```

- In the "x64 Native Tools Command Prompt", or in the Miniforge Prompt after `call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"`:

```bat
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
nmake
```

- `nmake` builds the library, the MATLAB interface into `+quadriga_lib` and the Python module into `lib`. MATLAB: `addpath('C:\path\to\quadriga-lib')`. Python: `set PYTHONPATH=C:\path\to\quadriga-lib\lib`, or in a conda environment `conda env config vars set PYTHONPATH=%CD%\lib` once, in the folder `quadriga-lib`, and then `conda deactivate` and `conda activate quadriga`, so that it takes effect in the open prompt.

## Ubuntu {#ubuntu}

### Ubuntu package

- Download the package for your Ubuntu release from the [download section](#download) and install it (replace `<version>` and `<release>`):

```bash
sudo apt install ./quadriga-lib_<version>-1+<release>_amd64.deb
```

- MATLAB / Octave: add the library to the path with `addpath('/usr/share/quadriga-lib')` in the command window, or in `startup.m` (MATLAB) or `~/.octaverc` (Octave).

### Python in a virtual environment

- Ubuntu does not allow pip to install into the system Python, so use a virtual environment and activate it in each new terminal:

```bash
sudo apt install python3-venv
python3 -m venv ~/quadriga-venv
. ~/quadriga-venv/bin/activate
pip install quadriga-lib
```

### From source

```bash
sudo apt install build-essential cmake git python3-dev octave-dev
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
make
make python_install
```

- `make` builds the library, the Octave interface (Octave 8.4 or later, so not on Ubuntu 22.04), the Python module and, if MATLAB is on the `PATH`, the MATLAB interface (with GCC 12, `sudo apt install g++-12`). `make python_install` copies the module into the active virtual environment.
- MATLAB / Octave: `addpath('/path/to/quadriga-lib')`.

## Linux with conda {#linux-conda}

### conda

- With [Miniforge](https://conda-forge.org/download/), also on other Linux distributions; `octave` is optional:

```bash
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy octave
conda activate quadriga
pip install quadriga-lib
```

- The Python module comes from PyPI. The Octave interface comes with the Ubuntu package, or is built from source.

### From source

- The environment has the compiler, Octave and the packages for the tests, the [tutorials](tutorials.html) and the website:

```bash
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy matplotlib \
    jupyter octave octave_kernel cxx-compiler cmake make git \
    pytest h5py pandoc resvg markdown-it-py mdit-py-plugins
conda activate quadriga
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
make
make python_install
```

- In an active environment, `make` uses its compiler and Octave; `make python_install` copies the module into the environment. If MATLAB is on the `PATH`, `make` also builds the MATLAB interface and uses GCC 12 of the system instead (on Ubuntu `sudo apt install g++-12`); `make matlab=OFF` leaves it out. If the environment `quadriga` already exists, activate it and install the packages with `conda install` (without `-n quadriga`) instead. MATLAB / Octave: `addpath('/path/to/quadriga-lib')`.

## macOS {#macos}

### Python

- On a Mac with Apple Silicon and macOS 15 or later, install from PyPI; wheels exist for Python 3.11 to 3.15:

```bash
pip install quadriga-lib
```

### From source

- C++, MATLAB and Octave are built from source. Install the Xcode Command Line Tools, and with [Homebrew](https://brew.sh) CMake, Ninja, OpenMP and, optionally, Octave. For the Python module, the `python3` on the `PATH` needs `numpy`, e.g. in an activated virtual environment:

```bash
xcode-select --install
brew install cmake ninja libomp octave
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
make
make python_install
```

- `make` builds the library, the Octave interface and the Python module; `make matlab=ON` also builds the MATLAB interface (R2024a or later). `make python_install` copies the module into the active environment. MATLAB / Octave: `addpath('/path/to/quadriga-lib')`.

## C++ and more options {#cpp}

- The binary packages contain the public headers and the static library (`libquadriga.a` on Linux, `quadriga.lib` on Windows), together with the [Armadillo](https://arma.sourceforge.net) headers; a build from source puts them into `include` and `lib`. Link the static library and enable OpenMP (`-fopenmp` with GCC, `-Xclang -fopenmp -lomp` with Apple Clang).
- Windows package: compile with `cl /std:c++17 /MT /EHsc /O2 /I include example.cpp lib\quadriga.lib`, and keep a copy of the folder `config` (the scenario files) next to your program.
- Build options (AVX2, CUDA, shared library), make targets, the test suites and the MATLAB compiler versions are described in the [README on GitHub](https://github.com/stjaeckel/quadriga-lib#building-from-source).

## Quick Start {#quick-start}

All three examples create a 4 × 4 3GPP antenna panel, generate the channels of an urban micro (UMi) network with 570 terminals, and compute the downlink capacity with dirty-paper coding and interference from all other cells. They print the mean capacity per terminal, 1.96 bit/s/Hz. More examples are in the [tutorials](tutorials.html) and the API references.

### Python

```python
import quadriga_lib as qd

ant = qd.arrayant.generate_antenna('3gpp', panel=[4, 4], center_freq=3.7e9)
chan, _, _, ind = qd.channel.tr38901( ant, qd.arrayant.generate_antenna('iso'), 'UMi', 3.7e9,
    n_ut=10, seed=1, flags='all')
rate = qd.channel.calc_capacity( chan, [0], 20e6, flags='dpc', chan_ind=ind, tx_power_dBm=44)
print(rate.mean())
```

### MATLAB / Octave

```matlab
ant = quadriga_lib.generate_antenna('3gpp', [], 3.7e9, [], [4, 4]);
[chan, ~, ~, ind] = quadriga_lib.get_channels_tr38901(ant, quadriga_lib.generate_antenna('iso'), ...
    'UMi', 3.7e9, 10, 1, 'all');
rate = quadriga_lib.calc_capacity(chan, 0, 20e6, 'dpc', ind, [], 44);
disp(mean(rate(:)))
```

### C++

```cpp
#include <quadriga_lib.hpp>
#include <iostream>

int main()
{
    using namespace quadriga_lib;
    arma::umat ind;
    auto ant = generate_antenna<double>("3gpp", NAN, 3.7e9, {}, {4, 4});
    auto chan = get_channels_tr38901( {ant}, {generate_antenna<double>("iso")}, "UMi", 3.7e9, 10, 1,
        "all", {}, {}, {}, {}, {}, {}, {}, {}, "", NAN, {}, {}, {}, {}, nullptr, nullptr, &ind);
    auto rate = calc_capacity(chan, 0.0, 20e6, "dpc", ind, {}, 44.0);
    std::cout << arma::mean(arma::vectorise(rate)) << "\n";
}
```

Compile in the source folder after `make`:

```bash
g++ -std=c++17 -O2 -fopenmp -I include -I build_linux/armadillo-{{ armadillo_version }}/include example.cpp lib/libquadriga.a -o example
```

- `make` unpacks the Armadillo headers into `build_linux` (`build_macos` on macOS) only if the system has none; with a system Armadillo, leave out the second `-I`.
