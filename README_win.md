# Quadriga-Lib — Windows Binary Package

**Quadriga-Lib** is an open-source utility library for radio channel modeling and simulation. It generates realistic channel impulse responses for system-level studies of mobile radio networks and provides a rich toolset for antenna arrays, channel data handling, and site-specific ray-tracing simulations.

Full documentation is available at [quadriga-lib.org](https://quadriga-lib.org).

---

## Package Contents

| Folder / File    | Content                                              |
| :--------------- | :--------------------------------------------------- |
| `include/`       | Public C++ header files (quadriga-lib and Armadillo) |
| `lib/`           | Static library (`quadriga.lib`)                      |
| `+quadriga_lib/` | Compiled MEX files and `.m` documentation for MATLAB |
| `config/`        | Scenario files of the 3GPP TR 38.901 channel model (`.conf`) |
| `wheels/`        | Prebuilt Python wheels for Windows (cp311–cp315)     |
| `docs/`          | Documentation as Markdown files (the content of quadriga-lib.org) |
| `LICENSE`        | Apache License, Version 2.0                          |

---

## MATLAB Setup

1. Open MATLAB.
2. Add the package folder to your MATLAB path:
   ```matlab
   addpath('C:\path\to\quadriga_lib_VERSION_win64')
   savepath
   ```
   Replace `C:\path\to\quadriga_lib_VERSION_win64` with the actual path where you extracted this package.
3. Verify the installation:
   ```matlab
   quadriga_lib.version()
   ```

To make the path persistent across MATLAB sessions, add the `addpath` call to your `startup.m` file.

---

## Python Setup

Prebuilt wheels are included in the `wheels\` folder for Python 3.11–3.15. Install the wheel matching your Python version:

```
pip install wheels\quadriga_lib-VERSION-cp312-cp312-win_amd64.whl
```

Replace `cp312` with your Python version (`cp311`, `cp312`, `cp313`, `cp314`, or `cp315`). To check your Python version run `python --version`.

Verify the installation:
```python
import quadriga_lib as qd
print(qd.components())
```

Alternatively, install directly from PyPI (requires internet access):
```
pip install quadriga-lib
```

---

## Channel files of quadriga-lib 0.12.4 and earlier

The HDF5 channel files use file format version 4; files of version 2 (written by quadriga-lib 0.12.4 and
earlier) are rejected. Convert them once with the script [hdf5_convert_v2.py](https://github.com/stjaeckel/quadriga-lib/blob/main/tools/hdf5_convert_v2.py)
of the quadriga-lib sources (also for MATLAB users):

```
pip install quadriga-lib h5py
python hdf5_convert_v2.py old.hdf5 new.hdf5
```

h5py has no wheels for Python 3.15 yet; use Python 3.14 or older for the conversion.

---

## C++ Integration

The `include\` folder contains all public headers including the bundled Armadillo headers. The library is built with Visual Studio 2022; compile your program with the same or a newer version, as C++17 and with the static runtime (`/MT`). The Visual Studio default `/MD` gives linker errors. In the "x64 Native Tools Command Prompt":

```
cl /std:c++17 /MT /EHsc /O2 /I include example.cpp lib\quadriga.lib
```

MATLAB, Python and C++ programs find the scenario files of the TR 38.901 channel model on their own: for MATLAB, keep `config\` next to `+quadriga_lib\`; for C++, put a copy of it next to your program. If the folder is elsewhere, pass its path as `config_dirs` to `get_channels_tr38901`, `get_channels_layout` and `init_link_states`, or as `dirs` to `conf_file_read` and `conf_file_list`.

---

## Requirements

- Windows 10 or later (x86_64)
- MATLAB R2024a or later (for MEX files)
- Python 3.11–3.15 (for Python wheels)
- Visual Studio 2022 or later (for C++ integration)

---

## License

Apache License, Version 2.0. See the included `LICENSE` file or [github.com/stjaeckel/quadriga-lib](https://github.com/stjaeckel/quadriga-lib/blob/main/LICENSE).