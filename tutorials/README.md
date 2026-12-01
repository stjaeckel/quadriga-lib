# Tutorials

This folder holds the tutorials of Quadriga-Lib: Jupyter notebooks that teach a topic with working code and are published on the website, [quadriga-lib.org/tutorials.html](http://quadriga-lib.org/tutorials.html). This README describes how a tutorial is written, run, checked and submitted. It applies to all tutorials.

Contributions are welcome. For anything beyond a small fix, please open an issue first so that the topic and scope can be agreed; how to contribute is described in [CONTRIBUTING.md](../CONTRIBUTING.md). The build described here runs with GNU make on Linux and with nmake on Windows ([Running the notebooks](#running-the-notebooks)).

- [Adding a tutorial](#adding-a-tutorial)
- [Levels](#levels)
- [Planning a tutorial](#planning-a-tutorial)
- [Environment](#environment)
- [Starting a notebook](#starting-a-notebook)
- [Naming and metadata](#naming-and-metadata)
- [Editing notebooks](#editing-notebooks)
- [Notebook structure](#notebook-structure)
- [Writing](#writing)
- [Figures](#figures)
- [Results and sources](#results-and-sources)
- [MATLAB variants](#matlab-variants)
- [Running the notebooks](#running-the-notebooks)
- [Checking the page on the website](#checking-the-page-on-the-website)
- [Before submitting](#before-submitting)
- [Folder layout](#folder-layout)

## Adding a tutorial

1. Plan the tutorial and agree on its topic, level and scope in a GitHub issue ([Levels](#levels), [Planning a tutorial](#planning-a-tutorial)).
2. Set up an environment with Quadriga-Lib and Jupyter ([Environment](#environment)).
3. Create the notebook under its final name, with the Python kernel and the tutorial metadata ([Starting a notebook](#starting-a-notebook)).
4. Write it ([Editing notebooks](#editing-notebooks) to [Results and sources](#results-and-sources)).
5. Run it: `make -C tutorials executed/<stem>.ipynb`, or `make tutorials` for all notebooks ([Running the notebooks](#running-the-notebooks)).
6. Build the website and look at the page ([Checking the page on the website](#checking-the-page-on-the-website)).
7. Clear the notebook, go through [Before submitting](#before-submitting), commit it on a branch and open a pull request.

## Levels

The level tells readers what a tutorial expects of them and sets its depth:

| Level | Readers | Content | Typical sources |
|-------|---------|---------|-----------------|
| `beginner` | Undergraduate students and people from neighboring fields, e.g. software engineers with little knowledge of electromagnetics or radio propagation | Introduces terms and concepts and gets results with the supported functions, presets and defaults; stands on its own or continues a series | Textbooks, university courses |
| `advanced` | Readers with a more detailed understanding of the topic; having worked through other beginner or advanced tutorials is enough | Builds on other tutorials, often on several, or shows uses of the library beyond the defaults | Textbooks, papers, standards |
| `expert` | Readers who know the material and its literature in depth | At the level of a scientific publication: explains methods used within Quadriga-Lib or examines gaps in a standard or in the literature; cites the relevant results, builds on them, and states its assumptions and limits so that others can reproduce the results | Scientific publications, standards and contributions to them |

The tutorials of a series can have different levels.

## Planning a tutorial

A tutorial is easier to write, and more useful, when its place among existing material is known first. The plan answers:

- Sources: which publications and standards the topic rests on, how the topic is used in research, teaching and standardization (e.g. 3GPP or IEEE documents), and whether published work reports errors or limits that the tutorial has to address, including those of Quadriga-Lib.
- Existing tutorials: what other libraries and courses offer on the topic, for whom, and what this tutorial adds. Following a familiar sequence of steps helps readers who come from another library. Text, code and figures of others are used only where their license allows it, with attribution.
- The library: which steps a reader would have to program that a function should do, and whether a common package does them already. Writing a short version of the main example (with the [Environment](#environment) below) shows this early. Missing functions and errors are resolved before the tutorial is written, so that it shows the final interface.
- Scope: what is covered, what is left out, whether the topic needs several tutorials, the sections, figures and tables, and the main claims, each with the way it is shown (a source, a computation in the notebook, a derivation or a comparison).
- Links: which tutorials it builds on, and which should point to it.

## Environment

Tutorials are written and run in the conda environment `quadriga`, the same one that readers set up. The commands for Linux and Windows are in [Conda](../README.md#conda) in the repository README. The environment has what the notebooks, the build and tests of the library and the website need, except that on Windows the compiler and CMake are installed separately, and the MATLAB kernel is added with pip ([Running the notebooks](#running-the-notebooks)). The notebooks use its Jupyter kernel `python3`.

Quadriga-Lib is built from source, as described there. After a change of the library it is built again; on Linux, `make python_install` then copies the new Python module into the environment.

On Linux, a virtual environment works as well. It needs a C++ compiler and CMake ([Building from source](../README.md#building-from-source)); in the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install numpy matplotlib jupyter
make
make python_install
```

A tutorial that runs with the released package can be published between releases; one that needs newer functions is published with the next release. Tutorials in the repository may therefore use functions that are not on PyPI yet and can fail with a released package (e.g. `AttributeError: module 'quadriga_lib' has no attribute ...`). This is why the build from source is used for writing. A test with the released package (`pip install quadriga-lib`) is made in a separate environment, so that it does not mix with the build from source.

A MATLAB variant of a tutorial ([MATLAB variants](#matlab-variants)) is run with Octave and its Jupyter kernel `octave`. On Linux, both are part of the conda environment; with a virtual environment, install Octave (on Ubuntu `sudo apt install octave-dev`, before `make`) and `pip install octave_kernel`. The kernel needs the MEX files of Quadriga-Lib, the folder `+quadriga_lib`: the build from the source tree (`make` in the repository root) puts it into the repository root, where the tutorial build looks for it ([Running the notebooks](#running-the-notebooks)).

The conda environment can also build the website. Another environment needs pandoc and a few Python packages, listed in [Set up a build machine](../website_builder/README.md#set-up-a-build-machine) in the website README. `make website` uses the `python3` found first on the `PATH`, so the environment is activated first.

Readers set up the same environment from the "Setup" section of the tutorial index page of the website. When its packages change, the Setup section, the Get started page (`docs_builder/content/download.md`) and the repository README change together. The text of the Setup section is maintained in `website_builder/content/tutorials.md` and applies to all tutorials; packages that only one tutorial or series needs are named in that tutorial.

## Starting a notebook

A new tutorial is created under its final name, `tutorials/<stem>.ipynb` ([Naming and metadata](#naming-and-metadata)). Files with other names, such as JupyterLab's `Untitled.ipynb`, are picked up by the build as well and stop the website build, because the name does not follow the rules; rename them before running the build.

1. In JupyterLab, create a notebook with the Python 3 kernel and rename it to `<stem>.ipynb` in `tutorials/` (a MATLAB variant: the Octave kernel, `tutorials/matlab/<stem>.ipynb`). Saving it with a kernel writes `metadata.kernelspec`, which the website builder needs.
2. Add the tutorial metadata `quadriga_tutorial` to the notebook metadata ([Naming and metadata](#naming-and-metadata)).
3. Save.

A notebook can also start as a copy of an existing tutorial: copy the file, rename it, replace the metadata and the cells. A copy keeps the cell ids of the original, which is harmless for a new file.

## Naming and metadata

The file name `<stem>.ipynb` uses lower-case letters, digits, `_` and `-`, and starts with a letter or digit; the stem is also the name of the web page. Tutorials of a series share a prefix and a number, `<series>_<nn>_<topic>`, so that they sort together in the folder and keep their order when topics are renamed; on the website, the metadata decides the series and the order.

The notebook metadata `metadata.quadriga_tutorial` describes the tutorial:

| Key | Type | Use |
|-----|------|-----|
| `title` | string | Page title and title in the tutorial list |
| `summary` | string, inline Markdown | Text in the tutorial list; as plain text the page description |
| `author` | string | Names of the authors in citation order, separated by commas; not empty; shown on the page |
| `date` | string, `YYYY-MM-DD` | Date of the first publication of this variant, set by the maintainer when it is published; does not change afterwards; shown on the page |
| `updated` | string, `YYYY-MM-DD`, optional | Date of the last change to the explanations, results, claims or scope; corrected typos, formatting and renamed functions do not count; left out if there is none; shown on the page |
| `min_version` | string, e.g. `1.0` or `1.0.2` | Oldest Quadriga-Lib release that runs the notebook, or the planned release for a tutorial written before that release; tag in the tutorial list, and in the line with author and date on the page |
| `level` | `beginner`, `advanced` or `expert` | Tag in the tutorial list and on the page ([Levels](#levels)) |
| `duration_min` | integer | Reading time in minutes |
| `order` | integer | Position within the series (then by title), shown as "Part n"; e.g. 1, 2, 3 |
| `series` | string, optional | Id of the series: the stem of its file `website_builder/content/tutorials/<series>.md`; without it, or with an empty string, the tutorial is listed under "Other tutorials" |

Example, as it appears in the notebook metadata (summary shortened):

```json
"quadriga_tutorial": {
  "title": "Random fields and the sum-of-sinusoids method",
  "summary": "What random fields are, and how the sum-of-sinusoids generator of Quadriga-Lib makes them.",
  "author": "Stephan Jaeckel",
  "date": "2026-11-06",
  "min_version": "1.0",
  "level": "beginner",
  "duration_min": 25,
  "order": 1,
  "series": "sos"
}
```

Until a tutorial is published, `date` holds the date of the draft; after the actual date is set, the notebook is run again, because its executed copy has the same metadata. A downloaded notebook does not show the metadata, so its first cell names the release as well, and both must agree.

The language of the code comes from `metadata.kernelspec.language`, which Jupyter writes when the notebook is saved with a kernel. A notebook in `tutorials/` uses the Python kernel (`python`), a MATLAB variant in `tutorials/matlab/` the Octave kernel (`octave`; the builder also accepts `matlab`).

Each code cell that produces a figure carries an alt text in its cell metadata, `"quadriga_tutorial": {"alt": "..."}`. The alt text describes what the figure shows (axes, curves, the visible result) for readers who cannot see it. In JupyterLab, cell metadata is edited in the property inspector ([Editing notebooks](#editing-notebooks)).

## Editing notebooks

The committed notebook `<stem>.ipynb`, without outputs, is the source of a tutorial. JupyterLab is the expected editor; VS Code or any other editor that keeps the notebook format works as well.

- Metadata is edited in the property inspector of JupyterLab (the gear icon in the right sidebar, which shows the notebook and cell metadata as JSON) or in the raw JSON of the file.
- The final result is seen in the executed copy `executed/<stem>.ipynb` made by the build ([Running the notebooks](#running-the-notebooks)) or on the website build. A notebook that was run in place while writing stores its outputs and the Python version of the kernel; it has to be cleared before it is committed ([Running the notebooks](#running-the-notebooks)).
- Cell ids stay stable. Jupyter assigns an id once, when a cell is created, and keeps it; copying cells within Jupyter is fine. A tool that creates new ids on every save makes every cell show up as changed in git.
- In Markdown cells, each paragraph is one line, as in the other Markdown files of the repository, so that a change of wording changes one line of the diff.
- A notebook can also be generated with a script (e.g. with `nbformat`). The committed notebook stays the source; such a script is not committed, it keeps the cell ids from one run to the next, and it writes `metadata.kernelspec` and the tutorial metadata.

## Notebook structure

The page title comes from `title` in the metadata, so the notebook has no `#` heading; its sections start with `##`, subsections with `###`. A notebook typically has:

1. A first Markdown cell, without heading: what the tutorial teaches, which prior knowledge or tutorials it builds on, and what it needs: the oldest Quadriga-Lib release (as in `min_version`), the packages, and a link to the setup (`tutorials.html#setup`). Prerequisites are easy to find, and look alike in all tutorials, as a short list after "This tutorial builds on:", even with a single entry. An entry usually gives the linked title, its part if it belongs to a series, and what is used from it.
2. A first code cell with the imports and `print(qd.version())`, so that the published page shows the version that made the outputs.
3. A result early: a short cell that shows what the tutorial builds, before the explanation.
4. The sections, each idea with a short code cell.
5. A summary and, where the text cites literature, a references section.

Until the release that a tutorial needs is out, the executed copy is made with a build from the source tree, so the printed version (e.g. `0.12.5`) is older than the release named in the text. Before a tutorial is published, its executed copy is made again with a released version of the library that has the functions it needs.

Markdown cells follow the format of the content pages:

- Links are site paths from the site root: `faq.html#cite`, `tutorials.html#setup`, `publications/<file>.pdf`, `python_api.html#<anchor>`. The builder makes them relative to the page. A path relative to the notebook (`../tutorials.html`) does not resolve, except for drawings ([Figures](#figures)). Other pages link to a tutorial as `tutorials/<stem>.html`.
- Formulas are written in LaTeX between `$...$` and `$$...$$` and become MathML; pandoc converts them, and the commands known to work are listed in [Formulas](../website_builder/README.md#formulas) in the website README.
- Of each output, the page shows the first of SVG, PNG and plain text; printed text appears as text. An output with none of these is left out with a warning.

## Writing

- The library is called Quadriga-Lib in prose. `quadriga-lib` is the name of the package, `quadriga_lib` the name of the module, and the module is imported as `import quadriga_lib as qd`.
- The text uses American English (realization, modeled, color) and the terms of the API documentation.
- The text is written for the readers of its level ([Levels](#levels)). At the beginner and advanced levels, theory is short and serves the code: enough to understand what the code does, with references for further reading. An expert tutorial develops the theory as far as its claims need.
- Units are SI units and those common in the field, such as dB.
- Code cells are short, typically a handful of lines, and each is introduced by the text before it. They use numpy and matplotlib; other packages only where the topic needs them, named at the start. Variable names say what they hold; comments give units and array shapes.
- On a wide screen, a code box on the website shows about 105 characters per line; longer lines scroll horizontally. This is not a hard limit, but lines that fit read more easily, so a long comment can go on its own line above the code.
- Terms are introduced before they are used. A term that appears early, e.g. in the first result, is explained in the same sentence or announced for later.
- Outputs are published. They contain nothing private, such as local paths, user names or machine names.
- A tutorial runs in seconds, at most about a minute, so that readers can run it and the build stays practical. Larger computations use smaller sizes and say how a full study would differ. If a smaller run cannot support a claim of an expert tutorial, showing stored results of the full study can be agreed when the tutorial is planned; the script that made them is public, and the text names the seed, the version and the run time. Data files are not published by the website builder so far.

## Figures

A figure should be readable without the surrounding text.

- Axes have labels with units; maps have a colorbar. Panels that are compared share their scales and colorbar.
- Curves that overlap are drawn so that each stays visible (line styles, widths); a logarithmic axis can show differences in the tails of a distribution.
- Each figure has an alt text ([Naming and metadata](#naming-and-metadata)).
- Figures are PNG, matplotlib's default in Jupyter. SVG output changes at every run (it contains a date and random element ids), so executed copies would differ between runs.
- A drawing that is not made by code, such as a sketch of a geometry, is an SVG file in `drawings/<stem>/`, linked in a Markdown cell with a path relative to the notebook: `![alt text](drawings/<stem>/<name>.svg)`, in a MATLAB variant `![alt text](../drawings/<stem>/<name>.svg)`. Both variants can use the same file. The website shows the SVG file, and the notebook that readers download from there contains the drawing as a PNG image. Images attached in Jupyter are not supported; only the small, editable SVG files are committed. A white background keeps a drawing readable in the dark theme. The PNG image is made with resvg, which needs one of the named fonts to be installed (`sans-serif` alone is not enough); `DejaVu Sans, Verdana, sans-serif` covers Linux, Windows and macOS. If resvg reports a problem, such as a missing font, the website build stops. A width of about 1000 pixels fits the page. The alt text in the link describes the drawing, without formulas. The link is on one line, in the form above (a title is possible), the file name has only plain ASCII letters, digits, `-` and `_` and ends in `.svg`, and the SVG file uses no external files and no `foreignObject`. A link in an example stays as it is in fenced code and code spans, but not in indented code.
- The website builder warns when an HTML page exceeds 150 kB. Figures are separate files and do not count against this budget; still, they should not be larger than they need to be.

## Results and sources

- Every number in the text is either printed by the notebook or taken from a cited source; stored results agreed on as described in [Writing](#writing) count if the text names the script that made them. After a change of the code or of the library, the printed values are compared with the text again.
- Random results use fixed seeds, so that the page and a reader's run agree. The seeds are chosen so that the shown result is typical, not an extreme case; where a result scatters between realizations, the text says by how much, and quantities defined over the ensemble are estimated over several realizations.
- Statements from the literature cite the publication they come from, with the section, equation or page where the statement can be found. A reference names the version that was read (e.g. an arXiv preprint) and, where it differs, the published version.
- A statement is cited from a source that was read in full (for a book, the relevant chapter), not from its abstract or from another paper that cites it, because these often leave out assumptions and limits. Where a claim could not be checked in the original, the text says so or leaves the claim out. Conventions (definitions, parameters, normalizations) are attributed only to sources that use them. A source that was not read can be listed for further reading, but supports no statement.
- A source is cited for what its authors state and intend, with their assumptions and limits.
- A comparison with another tool names its version, the settings and the date, and describes differences neutrally.
- Bibliographic details and DOIs can be checked with the Crossref API, `https://api.crossref.org/works/<doi>`.

## MATLAB variants

A tutorial can have a MATLAB variant: the same tutorial written with the MATLAB API, as a second notebook `matlab/<stem>.ipynb` with the stem of the Python notebook. The website shows both as one tutorial: the index has one entry for them, and the line under the title of each page has the pills Python and MATLAB, which link the other variant; a variant that does not exist is shown dashed. A tutorial can also exist as a MATLAB notebook only.

- The MATLAB variant is run with the Octave kernel, so that its outputs can be made with free software. Its code also runs in MATLAB; the check below shows this.
- Its content and sections follow the Python notebook. Text that names Python functions, packages or API links (`python_api.html#...`) names the MATLAB ones instead (`mex_api.html#...`).
- The keys `title`, `series`, `order` and `level` of the tutorial metadata are the same as in the Python notebook; otherwise the website build stops with an error. The other keys may differ; the index shows `summary`, `duration_min` and `min_version` of the Python notebook, if there is one, and each page its own values. A translator is named in `author` if they are an author of the variant.
- If a tutorial gets both variants, the MATLAB variant is made from the finished Python notebook, so that changes during the review are made only once.
- The first Markdown cell says that the code runs in MATLAB R2024a or newer (the oldest MATLAB release the library supports) and in Octave 8.4 or newer (the version of Ubuntu 24.04), and that the outputs on the page were made with Octave; the first code cell prints `version()` and `quadriga_lib.version()`.
- The code runs in both programs: char arrays in single quotes (double quotes make a string object in MATLAB and a char array in Octave), comments with `%`, `~=` and `~` (not `!=` and `!`), `fprintf` and `disp` (not `printf`), `end` (not `endif` or `endfor`), no `++` or `+=`, and only functions and properties that both have in these versions (e.g. `caxis`, not `clim`; `set(cb, 'Position', ...)` after `cb = colorbar()`, not `colorbar('Position', ...)`; the colorbar property `YTick`, not `Ticks`).
- The Octave kernel shows the figures of a cell as PNG. Alt texts are given as for Python ([Naming and metadata](#naming-and-metadata)).

`make -C tutorials check-matlab` runs the code cells of each MATLAB variant as a script in MATLAB, with hidden figures, and keeps no output. It finds syntax and functions that MATLAB does not have, but not a difference in behaviour such as the double quotes above. It needs MATLAB on the `PATH` (or `MATLAB_BIN=/path/to/matlab`) and a license that allows this use. A check that runs longer than 3 minutes is stopped (exit 124); MATLAB in batch mode occasionally hangs, at start or after the first output, so repeat the command once before looking for the cause.

## Running the notebooks

```bash
make tutorials                                   # from the repository root: all notebooks
make -C tutorials python                         # only the Python notebooks
make -C tutorials matlab                         # only the MATLAB variants, with Octave
make -C tutorials executed/<stem>.ipynb          # one notebook (a MATLAB variant: executed/matlab/<stem>.ipynb)
make -C tutorials check-matlab                   # run the code of the MATLAB variants in MATLAB
make -C tutorials clean                          # delete the executed copies, clear all notebooks
```

On Windows, `nmake tutorials` in the repository root (in the "x64 Native Tools Command Prompt", with the environment activated) runs every notebook that is newer than its executed copy, one after another, and `nmake website` builds the website. The environment needs Jupyter, numpy, matplotlib and the MATLAB kernel `jupyter-matlab-proxy` (Setup section of the tutorial index, Get started page for Windows), and for `nmake website` the website tools; the library comes from the repository folder, so build it first with `nmake`. Windows has no Octave, so the MATLAB variants run with MATLAB instead; their executed copies are a test of the code in MATLAB, while the published outputs come from Octave.

`make tutorials` runs every notebook that is newer than its executed copy into `executed/<stem>.ipynb`, and the MATLAB variants into `executed/matlab/<stem>.ipynb`, four notebooks at a time; `JOBS=8` or `JOBS=1` changes that. It uses the `python3` of the active environment; `PYTHON=/path/to/env/bin/python` selects another one without activating it. Octave and MATLAB find the MEX files through `OCTAVE_PATH` and `MATLABPATH`, which the build sets to the repository root unless they are already set in the environment; set them to another folder that contains `+quadriga_lib` (e.g. `OCTAVE_PATH=/usr/share/quadriga-lib`) to use an installed library. An executed copy depends only on its notebook: after a change of Quadriga-Lib or of the environment, `make -C tutorials clean` forces a new run of all notebooks.

- The notebook itself is not changed. The run records no timestamps, so two runs in the same environment give byte-identical copies, and clearing an executed copy gives back the committed notebook.
- A cell that raises an error stops the run of its notebook with the traceback and leaves no executed copy. The other notebooks still run; `make` then exits with an error. The Octave kernel reports an error only as text (`error: ...`) and runs the following cells; the run then fails as well and names the cell. For the same reason, a line that the code itself prints starting with `error: ` fails the run. Warnings (`warning: ...`) do not stop the run and are shown under the cell on the page, as Python warnings are.
- `make -C tutorials clean` deletes `executed/` and clears every notebook in the folder in place: it removes outputs, execution counts and the metadata a run adds, and keeps cell ids and the tutorial metadata. A notebook that is already clear is not rewritten. To clear only one notebook, run `python3 -m qnb.clear <stem>.ipynb` in this folder.
- From the repository root, `make clean` keeps the executed copies; `make tidy` runs the tutorial clean.

Troubleshooting:

- The kernel prints a warning that it runs "over TCP without encryption". It refers to the connection between the build and the kernel on the local machine (127.0.0.1) and can be ignored.
- `ModuleNotFoundError: No module named 'quadriga_lib'` (or numpy, matplotlib) in a cell: the kernel `python3` belongs to another environment. `jupyter kernelspec list` shows which one; run `make` in the environment that has the packages, or select it with `PYTHON=`.
- `AttributeError: module 'quadriga_lib' has no attribute ...`: the installed Quadriga-Lib is older than the tutorial needs ([Environment](#environment)).
- `qnb.run: No module named 'nbclient'`: Jupyter is not installed in the environment that runs `make`.
- `warning: using the gnuplot graphics toolkit is discouraged` in the output of a MATLAB variant: Octave runs without a display (over SSH, in a container) and falls back to gnuplot; the warning would be published. Run the build with a virtual display, `xvfb-run -a make tutorials` (package `xvfb`).
- `No such kernel named octave`: `octave_kernel` is not installed in the environment that runs `make` ([Environment](#environment)).
- `error: '...' undefined` for a `quadriga_lib.` function in a MATLAB variant: Octave does not find the MEX files, or they are older than the tutorial needs. Build them (`make` in the repository root) or set `OCTAVE_PATH`.

## Checking the page on the website

The website builder publishes one tutorial for each notebook `tutorials/<stem>.ipynb` and reads its content from the executed copy `tutorials/executed/<stem>.ipynb`; it never runs or changes the notebooks. Each tutorial gives a page `tutorials/<stem>.html`, a Markdown version `tutorials/<stem>.md`, its figures, and the executed notebook as a download; a MATLAB variant gives the same files in `tutorials/matlab/`. The tutorial index `tutorials.html` lists the tutorials by series, below a common part.

```bash
make website                                     # in an environment with the website tools
python3 -m http.server --directory website       # then open http://localhost:8000/tutorials.html
```

- The build prints warnings and errors for the whole site, including many that have nothing to do with tutorials. Those of a tutorial name its notebook, `tutorials/<stem>.ipynb`, or its page, `website/tutorials/<stem>.html` (e.g. a broken link); a tutorial is ready when none of them name it.
- Without `tutorials/executed/` the index lists no tutorial, and a notebook without an executed copy is left out; both give the warning `not-executed`, and so does a link from another page to a tutorial left out this way. The release build, `python3 website_builder/build.py website --release`, treats them as errors, so a published site has every tutorial.
- `make website` also regenerates `docs/` from the sources of the documentation. Changes there do not come from the tutorial and are not part of its pull request.
- The common part of the index (title, lead, the setup that all tutorials need) is the content page `website_builder/content/tutorials.md`; its format is described in [The tutorial index page](../website_builder/README.md#the-tutorial-index-page) in the website README.
- Each series has a file `website_builder/content/tutorials/<series>.md` with its title, its position and an introduction of what the series covers; a new series needs this file before a notebook names it, because an unknown series id stops the website build. The format is described in [Tutorial series](../website_builder/README.md#tutorial-series) in the website README.

How the builder renders notebooks and the full list of its error messages are in [Tutorials](../website_builder/README.md#tutorials) in the website README.

## Before submitting

- `make tutorials` runs without errors, and `make website` gives no warning or error that names the tutorial.
- The page looks right in the local preview: figures, formulas, links, and the text around each output.
- The text matches the printed values.
- The text suits the readers of its level, and terms are introduced before they are used.
- Every reference exists, its link works, and the cited passage supports the statement.
- Style, references and figures match the other tutorials, unless there is a reason to differ; links to and from other tutorials are in place.
- The notebook contains nothing private, such as local paths, user names or machine names.
- `author`, `date` and `min_version` are set, and `updated` after a change of the content; the first cell names the same release as `min_version`.
- The notebook is cleared, and `git diff` shows only the intended changes (no outputs, no changes in `docs/`).
- The change is committed on a branch and submitted as a pull request, as described in [CONTRIBUTING.md](../CONTRIBUTING.md).

## Folder layout

| Path | Content |
|------|---------|
| `<stem>.ipynb` | The tutorials, committed without outputs |
| `matlab/<stem>.ipynb` | The MATLAB variants, committed without outputs |
| `drawings/<stem>/` | The drawings of the tutorials, as SVG files |
| `executed/` | The executed copies with their outputs, made by `make tutorials` (the MATLAB variants in `executed/matlab/`); not in git |
| `GNUmakefile` | Targets to run and clear the notebooks |
| `qnb/` | Python helpers of the build: `qnb/run.py` runs one notebook into its executed copy, `qnb/clear.py` clears notebooks, `qnb/to_m.py` writes the code cells of a notebook as a MATLAB script for the check, `qnb/runall.py` runs all notebooks newer than their executed copies for `nmake tutorials` (the last two standard library only) |
| `README.md` | This file |

The helpers are called as `python3 -m qnb.run`, `python3 -m qnb.clear`, `python3 -m qnb.to_m` and `python3 -m qnb.runall` from this folder, so that a makefile for another platform can use the same commands.
