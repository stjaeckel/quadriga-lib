+++
title = "Tutorials"
description = "Tutorials for Quadriga-Lib: Jupyter notebooks in Python and MATLAB that explain one topic each, step by step, with working code."
lead = "Each tutorial explains one topic step by step, with code and its results. Read it here, or download the notebook and run it yourself; the Setup section below shows what you need."
+++

## Setup

The tutorials need Quadriga-Lib, Python with numpy and matplotlib, and Jupyter; the MATLAB variants need Octave or MATLAB. On Linux, with [Miniforge](https://conda-forge.org/download/) (conda with the conda-forge channel only), one command sets up the environment `quadriga` with everything that the Python and Octave notebooks, the build and the tests of the library, and the website build need. The other commands build Quadriga-Lib from the source code, install its Python module and start Jupyter:

```bash
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy matplotlib \
    jupyter octave octave_kernel cxx-compiler cmake make git \
    pytest h5py pandoc resvg markdown-it-py mdit-py-plugins
conda activate quadriga
git clone https://github.com/stjaeckel/quadriga-lib.git
cd quadriga-lib
make
make python_install
jupyter lab
```

On Windows, Octave is not supported, and the library is built with `nmake` and the Build Tools for Visual Studio. Set up the environment in the Miniforge Prompt, then follow "From source" for [Windows](download.html#windows) on the Get started page in the same prompt, including the line that sets `PYTHONPATH`. So that it takes effect in the open prompt, run `conda deactivate` and `conda activate quadriga` afterwards. Then start `jupyter lab`:

```bat
conda create -n quadriga --override-channels -c conda-forge python=3.14 pip numpy matplotlib ^
    jupyter pytest h5py pandoc resvg markdown-it-py mdit-py-plugins
conda activate quadriga
```

If the environment `quadriga` already exists, activate it and install the packages of the command for your platform with `conda install` (without `-n quadriga`). In each new terminal, activate the environment first. `jupyter lab` opens JupyterLab in the browser; open a downloaded notebook there and run its cells. Each tutorial names the oldest Quadriga-Lib release it needs in its introduction.

The MATLAB variants need a Jupyter kernel in the same environment and the MATLAB/Octave interface of Quadriga-Lib on the path:

- Octave 8.4 or newer (Linux): included in the environment above.
- MATLAB R2024a or newer: `pip install jupyter-matlab-proxy` and `conda env config vars set MWI_USE_EXISTING_LICENSE=True`, so that the kernel uses the license of the installed MATLAB; then `conda deactivate` and `conda activate quadriga`, so that the setting takes effect.
- The interface: the Windows or Ubuntu package, or a build from source, and `addpath('/path/to/quadriga-lib')` in `startup.m` (MATLAB) or `~/.octaverc` (Octave, also read by its kernel), as described for [Windows](download.html#windows), [Ubuntu](download.html#ubuntu) and [Linux with conda](download.html#linux-conda) on the Get started page.

A MATLAB variant runs with the kernel Octave or MATLAB Kernel (in JupyterLab: Kernel, Change Kernel); the MATLAB kernel starts MATLAB in the background, which takes about half a minute at the first cell.
