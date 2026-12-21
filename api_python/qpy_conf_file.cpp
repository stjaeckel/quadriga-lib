// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"
#include "qd_helpers_gbsm.hpp"

/*!SECTION
Geometry-based stochastic model
SECTION!*/

/*!MD
# conf_file_list
List the scenarios defined by the conf files in a set of directories

- Lists the scenarios that [[conf_file_read]] can load: the [scenario configuration files](formats.html#conf) (conf
  files) in the given directories and those that come with the library, each followed by its short names
- A file found in an earlier directory hides one of the same name in a later directory or in the shipped folder, so a
  local folder can override shared or shipped files

## Usage:
```
scenarios, file_names, file_dirs = quadriga_lib.gbsm.conf_file_list( dirs, *, flags )
```

## Inputs:
- **`dirs`** — Directories, searched in this order; one path or a list or tuple of paths, each a str, bytes or path-like
  object (e.g. `pathlib.Path`); can be an empty list or `None`
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"files"`: list the files only, without their short names, which is faster
  - `"nobuiltin"`: search only `dirs`, not the folder of the shipped conf files

## Outputs:
- **`scenarios`** — Scenario names and short names (used by [[conf_file_read]]); list of str; length `n_scen`
- **`file_names`** — File name including `.conf` for each entry; list of str; length `n_scen`
- **`file_dirs`** — Directory of the file for each entry, exactly as given in `dirs` (a path-like object converted with
  `os.fspath`), or the absolute path of the shipped folder; list of str; length `n_scen`

## Notes:
- **Files**: the regular files and symbolic links to regular files named `<scenario>.conf` (case-sensitive, non-empty
  scenario name), not recursive: the directories in the given order, the files of one directory in byte-wise sorted
  order of their names
- **Shipped files** (without `"nobuiltin"`): their folder is searched last, by the same rules, so a file in `dirs`
  overrides the shipped file of the same name. A short name of a shipped file that equals a file name or short name
  found in `dirs` is skipped. [[conf_file_read]] reads a file of that name in `dirs` by it, but the shipped file where
  `dirs` only has a short name of that name. The shipped files are found at their install path of the build, so a
  library moved after the installation does not find them
- **Short names** (without `"files"`): every line `ShortName = name` that is not a comment adds an entry right after its
  file, unless the name is that of its own file (as in a copy of a shipped file saved under its short name); other lines
  are not examined
- **Errors**: raises `RuntimeError` if a short name that is not skipped equals an earlier entry, if a file name equals
  an earlier short name, if a `ShortName` value is not one name, or if a listed file cannot be opened
- **Directories**: one that does not exist, is not a directory or cannot be listed is skipped; an empty string `""` is
  the current directory

## See also:
- [[conf_file_read]] (read one of the files)
- [[conf_file_write]] (write a conf file)
MD!*/

// Folders of conf_file_list and conf_file_read: one path (str, bytes, os.PathLike) is one directory, also when it is
// empty (= current directory); a list or tuple of paths; None = none
static std::vector<std::string> qd_python_conf_dirs(py::handle dirs)
{
    std::vector<std::string> dirs_v;
    std::string path;
    if (qd_python_try_path(dirs, path))
        dirs_v.push_back(path);
    else if (py::isinstance<py::list>(dirs) || py::isinstance<py::tuple>(dirs))
        for (py::handle entry : py::reinterpret_borrow<py::sequence>(dirs))
        {
            if (!qd_python_try_path(entry, path))
                throw std::invalid_argument("Input 'dirs' must be a path, a list or tuple of paths, or None.");
            dirs_v.push_back(path);
        }
    else if (!dirs.is_none())
        throw std::invalid_argument("Input 'dirs' must be a path, a list or tuple of paths, or None.");
    return dirs_v;
}

py::tuple conf_file_list(py::handle dirs,
                         py::handle flags)
{
    const std::vector<std::string> dirs_v = qd_python_conf_dirs(dirs);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    flags_l.check({"files", "nobuiltin"}); // qd_conf_file_list takes the options as values

    std::vector<std::string> file_names, file_dirs;

    const std::string shipped_dir = flags_l.has("nobuiltin") ? std::string() : qd_python_conf_dir();
    const auto scenarios = qd_conf_file_list(dirs_v, &file_names, &file_dirs, !flags_l.has("files"), shipped_dir);

    auto scenarios_py = qd_python_copy2list(scenarios);
    auto file_names_py = qd_python_copy2list(file_names);
    auto file_dirs_py = qd_python_copy2list(file_dirs);

    return py::make_tuple(scenarios_py, file_names_py, file_dirs_py);
}





/*!MD
# conf_file_read
Read and validate a scenario configuration file

- A scenario, e.g. urban macro-cell without line of sight, is described by a
  [scenario configuration file](formats.html#conf) (conf file): its statistics as numeric keys, the path-loss model with
  its parameters, and short names. Reading it is the first step of a GBSM simulation
- The TR 38.901 scenarios ship with the library and are found by name, e.g. `"UMa_NLOS"` ([[conf_file_list]] lists
  them); own files are found by name in `dirs` or read by their path
- Returns the numeric keys (`scenpar`), which the other functions of this section take, and the path-loss model and
  parameters (`plpar`) for [[path_loss]]

## Usage:
```
scenpar, plpar, lsp_xcorr, lsp_xcorr_chk, short_names, ignored_keys = \
    quadriga_lib.gbsm.conf_file_read( fn, *, flags, dirs )
```

## Inputs:
- **`fn`** — Path to a conf file, or the name or short name of a scenario, e.g. `"UMa_NLOS"` (from [[conf_file_list]]); a
  value without `.conf` and without a folder is a name (Notes)
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"nocheck"`: only the line grammar is checked; without it, also the values, as in [[scenpar_validate]]
- **`dirs`** — Folders searched for a name before the folder of the shipped files, in this order; a path or a list or
  tuple of paths; default: `None` = only the shipped files

## Outputs:
- **`scenpar`** — Scenario parameters (used by [[scenpar_validate]], [[conf_file_write]], [[gbsm.init]], [[gbsm.draw]],
  [[path_loss]], [[lsp_generate]], [[ssf_clusters]], [[ssf_rays]]); dict with all scenario keys as floats in the
  canonical order of [[scenpar_validate]]
- **`plpar`** — Path-loss parameters (used by [[path_loss]], [[conf_file_write]]); dict with the entry `model` (str,
  only if the file states `PL_model`) first, then one entry per `PL_` key in file order, named without the prefix `PL_`;
  each is a 1D array with one or more values; `{}` if the file has no `PL_` key
- **`lsp_xcorr`** — LSP cross-correlation matrix; symmetric with unit diagonal; order of rows and columns: DS, KF, SF,
  ASD, ASA, ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` is no error here, but [[lsp_generate]]
  raises `ValueError` for the scenario; bool
- **`short_names`** — Values of all `ShortName` lines in file order (used by [[conf_file_write]]); list of str
- **`ignored_keys`** — Unknown keys, each once, in the order of their first occurrence; list of str

## Notes:
- **Names**: a name finds the file `<name>.conf` in the folders of `dirs`, then in the folder of the shipped files (the
  first folder wins); else a short name of a shipped file, which stands for the name of that file, found the same way;
  else the first file in `dirs` with that short name, the files of a folder in byte-wise sorted order. So a file
  `UMa_NLOS.conf` in `dirs` replaces the shipped file of that short name, as does a copy under the full name of the
  shipped file; a renamed copy does not
- **Errors**: raises `RuntimeError` if the file, or a conf file searched for a short name, cannot be opened or is a
  directory, and with file name and line number for a line that does not follow the
  [conf file syntax](formats.html#conf-syntax) or, without the flag `"nocheck"`, for a value that fails
  [[scenpar_validate]]; `ValueError` for a name that no file has
- **Outputs differ from C++**: the path-loss model `pl_model` is the key `model` of `plpar`, the C++ outputs `key_order`
  and `pl_order` set the order of the keys, and `lsp_xcorr_pd` is called `lsp_xcorr_chk`

## See also:
- [[conf_file_list]] (the scenarios and their files)
- [[conf_file_write]] (write a conf file)
- [[scenpar_validate]] (value checks and defaults)
- [[path_loss]] (takes `plpar`)
MD!*/

py::tuple conf_file_read(const py::handle &fn,
                         py::handle flags,
                         py::handle dirs)
{
    const std::string fn_s = qd_python_path(fn, "fn");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");
    const std::vector<std::string> dirs_v = qd_python_conf_dirs(dirs);

    std::unordered_map<std::string, std::vector<double>> plpar;
    std::string pl_model;
    std::vector<std::string> key_order, pl_order, short_names, ignored_keys;
    arma::mat lsp_xcorr;

    auto lsp_xcorr_py = qd_python_init_output((arma::uword)8, (arma::uword)8, &lsp_xcorr);

    bool lsp_xcorr_chk = false;
    const auto scenpar = quadriga_lib::conf_file_read(qd_conf_file_path(fn_s, dirs_v, qd_python_conf_dir), flags_l, {},
                                                      &pl_model, &plpar, &lsp_xcorr, &lsp_xcorr_chk, &key_order,
                                                      &pl_order, &short_names, &ignored_keys);

    // Scenario parameters: numeric keys in canonical order
    auto scenpar_py = qd_python_scenpar2dict(scenpar, key_order);

    // Path-loss parameters: model first, then the numeric keys in file order as 1D arrays
    auto plpar_py = qd_python_plpar2dict(pl_model, plpar, pl_order);

    auto short_names_py = qd_python_copy2list(short_names);
    auto ignored_keys_py = qd_python_copy2list(ignored_keys);

    return py::make_tuple(scenpar_py, plpar_py, lsp_xcorr_py, lsp_xcorr_chk, short_names_py, ignored_keys_py);
}

/*!MD
# conf_file_write
Write a scenario configuration file

- Writes scenario parameters, path-loss parameters and short names to a [scenario configuration file](formats.html#conf)
  (conf file), e.g. to save a scenario changed in code; [[conf_file_read]] reads it back with the same values in single
  precision
- Without the flag `"defaults"` only keys whose value differs from the default are written; the layout of the file is
  described on the [Formats page](formats.html#conf)

## Usage:
```
quadriga_lib.gbsm.conf_file_write( fn, scenpar, plpar, *, flags, short_names, ref, ref_sec, valid_range )
```

## Inputs:
- **`fn`** — Path of the conf file to write
- **`scenpar`** — Scenario parameters (from [[conf_file_read]]); dict with any subset of its keys; real scalars
  (int, float, bool or a numpy value with one element); missing keys have their default; `None` or `{}` writes the
  default set
- **`plpar`** — Path-loss parameters (from [[conf_file_read]]) of one of the
  [path-loss models](formats.html#conf-path-loss); dict with the entry `model` (str) and one real scalar, list or 1D
  array per further entry, named without the prefix `PL_`; written in dict order; `None` or `{}`: no path-loss section;
  default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"defaults"`: write all keys; without it, only keys that differ from their default
- **`short_names`** — Short names of the scenario (from [[conf_file_read]]); list of str or one str; each one name of
  the characters `A-Z`, `a-z`, `0-9`, `_`; distinct; default: None
- **`ref`** — Reference of the parameters, e.g. `"3GPP TR 38.901 V19.5.0"`; written in the header as `% See: <ref>`;
  str; default: None (no reference)
- **`ref_sec`** — References per section, e.g. table numbers; a non-empty entry `k` is written at the start of section
  `k` as `% See: <ref>; <ref_sec[k]>`, e.g. `% See: 3GPP TR 38.901 V19.5.0; Table 7.5-6`; list of up to 10 str; default:
  None; sections:
  - 0: large-scale distributions
  - 1: large-scale decorrelation distances
  - 2: inter-parameter correlations
  - 3: model parameters
  - 4: small-scale decorrelation distance
  - 5: ground reflection
  - 6: absolute TOA
  - 7: path-loss model
  - 8: EoD offset
  - 9: optional modeling components
- **`valid_range`** — Validity range, written as header comments, e.g. `% Valid frequency range: 0.5 to 100 GHz`; one
  row per quantity, columns lower and upper end; equal ends are written once, a row with `NaN` is left out; `(4, 2)`;
  default: None (no range lines); rows:
  - row 0: frequency in GHz
  - row 1: distance in m
  - row 2: BS height in m
  - row 3: UT height in m

## Notes:
- **Sections**: a section without a written key is left out
- **Read back**: every written file passes [[conf_file_read]] with its value checks, without ignored keys
- **Numbers** are written independent of the locale; `Inf` and `-Inf` are kept, `-0` is written as `0`; a key counts as
  default if it equals the default in single precision
- **Validation** before the file is opened: the checks of [[scenpar_validate]]; `model`, the other keys of `plpar` and
  the short names are names, the short names distinct; every `plpar` key has at least one value and no `NaN`; `fn`,
  `ref` and `ref_sec` have no line break
- **Safe write**: the text is written to a temporary file in the same directory, which must be writable, and renamed to
  `fn`: a failed call creates no file and leaves an existing file unchanged; an existing file keeps its permissions, a
  symbolic link `fn` is written through
- **Errors**: raises `ValueError` for invalid input; `RuntimeError` if the file cannot be written, or if `fn` exists and
  is not a regular file that can be opened for writing

## See also:
- [[conf_file_read]] (read the file back)
- [[scenpar_validate]] (value checks and defaults)
MD!*/

void conf_file_write(const py::handle &fn,
                     py::handle scenpar,
                     py::handle plpar,
                     py::handle flags,
                     py::handle short_names,
                     py::handle ref,
                     py::handle ref_sec,
                     py::handle valid_range)
{
    const std::string fn_s = qd_python_path(fn, "fn");

    // Scenario parameters: dict of real scalars
    const auto scenpar_m = qd_python_dict2scenpar(scenpar, "scenpar");

    // Path-loss parameters: 'model' and the numeric entries; the dict order is the write order
    std::string pl_model;
    std::vector<std::string> pl_order;
    const auto plpar_m = qd_python_dict2plpar(plpar, pl_model, pl_order, "plpar");

    const auto short_names_v = qd_python_list2vector_Strings(short_names);

    if (!ref.is_none() && !py::isinstance<py::str>(ref))
        throw std::invalid_argument("Input 'ref' must be a str or None.");
    const std::string ref_s = ref.is_none() ? std::string() : py::cast<std::string>(ref);

    // A single str would silently become the reference of section 0
    if (py::isinstance<py::str>(ref_sec))
        throw std::invalid_argument("Input 'ref_sec' must be a list of str or None.");
    const auto ref_sec_v = qd_python_list2vector_Strings(ref_sec);

    const auto valid_range_a = qd_python_numpy2arma_Mat<double>(valid_range, true);
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    quadriga_lib::conf_file_write(fn_s, scenpar_m, flags_l, pl_model, plpar_m, pl_order, short_names_v,
                                  ref_s, ref_sec_v, valid_range_a);
}

/*!MD
# scenpar_validate
Validate scenario parameters and complete them with default values

- Checks scenario parameters, e.g. ones built or changed in code, and adds every missing key with its default value, so
  that `scenpar_out` has all 171 [scenario keys](formats.html#conf-keys). `None` or an empty dict gives the complete
  default set
- The functions that take `scenpar` check a completed copy themselves; call this function to see the completed set, to
  check parameters early, or to get the LSP cross-correlation matrix

## Usage:
```
scenpar_out, lsp_xcorr, lsp_xcorr_chk = quadriga_lib.gbsm.scenpar_validate( scenpar_in, *, flags )
```

## Inputs:
- **`scenpar_in`** — Scenario parameters (from [[conf_file_read]]); dict with any subset of its keys; real scalars
  (int, float, bool or a numpy value with one element); `None` or `{}` returns the default set; default: None
- **`flags`** — Options, a `str` or a list of `str` ([usage notes](python_api.html#sec-general-usage-notes)); default:
  `None` = none
  - `"nocheck"`: only complete with defaults (`NaN` is accepted); without it, also check the values

## Outputs:
- **`scenpar_out`** — Complete scenario parameters; given values are kept, missing keys have their default; dict with
  all keys as floats in the canonical order, the order in which [[conf_file_write]] writes them
- **`lsp_xcorr`** — LSP cross-correlation matrix from the 28 correlation keys, symmetric with unit diagonal; order of
  rows and columns: DS, KF, SF, ASD, ASA, ESD, ESA, XPR; `(8, 8)`
- **`lsp_xcorr_chk`** — `True` if `lsp_xcorr` is positive definite; `False` also if it contains `NaN`; `False` is no
  error here, but [[lsp_generate]] raises `ValueError` for such parameters; bool

## Notes:
- **Value checks** (without `"nocheck"`): the valid values of each key are listed with the
  [scenario keys](formats.html#conf-keys); `NaN` is an error for every key
- **Unknown keys**: a name that is not one of the keys is an error, also with `"nocheck"`
- **Errors**: raises `ValueError`

## See also:
- [[conf_file_read]] (read the parameters from a conf file)
- [[conf_file_write]] (applies the same checks before writing)
- [[lsp_generate]] (needs a positive definite `lsp_xcorr`)
MD!*/

py::tuple scenpar_validate(py::handle scenpar_in,
                           py::handle flags)
{
    // Read inputs: dict of real scalars
    auto scenpar = qd_python_dict2scenpar(scenpar_in, "scenpar_in");
    const quadriga_lib::flag_list flags_l = qd_python_flags(flags, {}, "flags");

    std::vector<std::string> key_order;
    arma::mat lsp_xcorr;

    auto lsp_xcorr_py = qd_python_init_output((arma::uword)8, (arma::uword)8, &lsp_xcorr);

    // Completes 'scenpar' in place (a copy; the input dict is not changed)
    const bool lsp_xcorr_chk = quadriga_lib::scenpar_validate(scenpar, flags_l, &lsp_xcorr, &key_order);

    // Scenario parameters: numeric keys in canonical order
    auto scenpar_out_py = qd_python_scenpar2dict(scenpar, key_order);

    return py::make_tuple(scenpar_out_py, lsp_xcorr_py, lsp_xcorr_chk);
}
