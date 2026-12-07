+++
title = "MATLAB / Octave API"
description = "%%GAP: MATLAB / Octave API reference for Quadriga-Lib: antenna arrays, channel generation, statistics, the 3GPP stochastic model and site-specific simulation tools.%%"
lead = "%%GAP: Reference for the MATLAB / Octave interface, version {{ version }}. All functions live in the `+quadriga_lib` package.%%"
+++

- Each function has a 1-line short description, optional detailed notes, a Usage block, and Inputs/Outputs sections.
- Array sizes follow in backticks, e.g. `[n_rx, n_tx, n_path]`.
- The conventions and shared quantities of the C++ [Glossary](cpp_api.html#glossary) apply; the points below are specific to MATLAB / Octave.
- All functions live in the `+quadriga_lib` package and are called as `quadriga_lib.function_name(...)`.
- Numeric inputs accept any numeric type and are cast internally; default is `double` unless stated otherwise (e.g. `uint64` for some index arguments).
- Arguments have the names, order and defaults of the C++ function unless the function states otherwise.
- Inputs with a stated default, or marked *(optional)*, can be omitted or passed as `[]`; all others are required.
- Outputs:
  - Output arguments are optional via `nargout`; a call without assignment returns the first output as `ans`, and outputs after the first are returned only when requested
  - Empty outputs keep the dimensions of the C++ result, e.g. `[0, n_freq]` for `loss_dB` of [[o2i_loss]] without UTs, not `0x0`
- Invalid inputs (shape/domain) and problems with a file's access or content raise a MATLAB error with the identifier `quadriga_lib:CPPerror`.
- Index conventions: 1-based unless the field is explicitly called 0-based.
- Text inputs are char arrays (MATLAB: also string scalars, and string arrays where a cell array of strings is expected).
- A `flags` argument (named on/off options, C++ Glossary "Flags") takes a char array (one flag) or a cell array of char arrays; omitted, `[]` or `''` selects the default list of the function, `{}` sets no flag; unknown or repeated names raise an error.
- Complex data (coefficients, frequency responses, fields, `gr_eps`) is one complex array, also in structs (`coeff` of a channel); a real input is read as imaginary part 0. Octave returns a complex result whose imaginary parts are all zero as a real array. This includes the arrayant fields `e_theta`, `e_phi` and `port_weights`.
- Octave 8.4 or later is required; older versions lack a working interleaved complex MEX interface, and the build then leaves the Octave interface out.
- The canonical arrayant struct is defined in [[generate_antenna]]. Mandatory fields: `e_theta`, `e_phi`, `azimuth_grid`, `elevation_grid`. Optional field defaults: `element_pos = zeros(3, n_elements)`, identity port weights, `center_freq = 299792458`, empty `name`. A struct array represents a frequency-dependent (multi-frequency) model with one entry per frequency. Each call builds a new arrayant from the struct, so its data is checked in full on every call.
- Unknown fields in the structs of arrayants, channels, rays and layouts (with their nodes and links) are an error, so that a misspelled field is not ignored. To keep own entries in a struct, set its field `strict` to `false`: unknown fields of this struct are then ignored; each nested struct has its own `strict`. For a struct array, the value of its first element applies; missing or `[]` means `true`. Returned structs contain neither `strict` nor own entries. Other structs (e.g. `par`, `scenpar`, `options`) follow the rules of their function and have no `strict`.
