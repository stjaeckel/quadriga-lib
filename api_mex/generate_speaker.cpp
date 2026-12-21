// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_mex_types.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!MD
# GENERATE_SPEAKER
Generate a parametric frequency-dependent loudspeaker directivity model

- Creates one arrayant per frequency with a single element at the origin. Its real-valued pattern in `e_theta` is the
  product of the driver directivity, the enclosure radiation and the bandpass frequency response; a negative value is a
  180° phase inversion (piston side lobes, dipole rear)
- Multi-driver systems (e.g. two-way) are built by calling this function per driver and combining the results with
  [[join_arrays]] and the field `element_pos`; the crossover follows from the overlapping bandpass responses
- Entries of `driver`, `response` and `baffle` left off or set to NaN take their default; an entry that the driver or
  radiation type does not use is an error

## Usage:
```
arrayant = quadriga_lib.generate_speaker( driver_type, radiation_type, res, center_freq, driver, ...
    response, baffle );
```

## Inputs:
- **`driver_type`** — Driver directivity model: `piston` (circular piston in a baffle, narrows with increasing
  frequency), `horn` (set coverage, toward omni at low frequencies) or `omni` (independent of frequency); default:
  `piston`
- **`radiation_type`** — Enclosure radiation model: `monopole` (no change), `hemisphere` (sealed box with baffle-step
  transition), `dipole` (figure-8, rear hemisphere inverted) or `cardioid`; default: `hemisphere`
- **`res`** — Grid resolution in degrees, 0.1 to 90, with `floor(360 / res)` azimuth and `floor(180 / res)` elevation
  steps; NaN or <= 0: 5; default: NaN
- **`center_freq`** — Center frequencies in Hz of the patterns, positive; `[n_freq]`; default: `[]` (third-octave
  bands `1000 · 2^(n/3)` Hz, those enclosing the cutoffs plus one more on each side, limited to 20 to 20000 Hz)
- **`driver`** — Driver parameters `[radius, hor_coverage_deg, ver_coverage_deg, control_freq]`; default: `[]`
  - `radius`: effective radiating radius in m, > 0; cone or dome radius for `piston`, mouth radius for `horn`;
    default 0.05
  - `hor_coverage_deg`, `ver_coverage_deg`: `horn`: coverage in degrees between the -6 dB points at full
    pattern control, in (0, 180); default 90 and 60
  - `control_freq`: `horn`: frequency in Hz above which the horn controls its pattern, > 0; default
    $c / (2\pi a)$ with the speed of sound $c$ and $a$ = `radius`
- **`response`** — Frequency response
  `[lower_cutoff, upper_cutoff, lower_slope_dB, upper_slope_dB, sensitivity_dB]`; default: `[]`
  - `lower_cutoff`, `upper_cutoff`: -3 dB frequencies of the bandpass in Hz, 0 < lower < upper; default 80 and
    12000
  - `lower_slope_dB`, `upper_slope_dB`: rolloff below and above the passband in dB per octave, > 0; 12 is a
    second-order Butterworth filter; default 12 and 12
  - `sensitivity_dB`: on-axis sensitivity in dB SPL at 1 W and 1 m; 85 dB gives unity amplitude; default 85
- **`baffle`** — Baffle size `[width, height]` in m, > 0, used by `hemisphere`; default: `[]`
  (`[0.15, 0.25]`)

## Output:
- **`arrayant`** — Antenna array ([[arrayant]]), a struct array with one entry per frequency, with `center_freq` set to
  that frequency; see [[arrayant]]; `[1, n_freq]`

## Notes:
- **Frequency response**: a Butterworth-style bandpass, -3 dB at the cutoffs, scaled by the sensitivity $S$ =
  `sensitivity_dB` relative to 85 dB SPL:

  $$H(f) = \frac{10^{(S - 85) / 20}}{\sqrt{1 + (f_l / f)^{2 n_l}} \, \sqrt{1 + (f / f_u)^{2 n_u}}}$$

  with $f_l$ = `lower_cutoff`, $f_u$ = `upper_cutoff` and $n_l$, $n_u$ = `lower_slope_dB`, `upper_slope_dB` divided by 6
- **Driver directivity** $D$, with the angle $\alpha$ from the forward axis +x ($\cos\alpha = \cos\theta \cos\phi$), the
  wavenumber $k = 2\pi f / c$, the speed of sound $c$ = 343 m/s and $a$ = `radius`:
  - `piston`: $D = 2 J_1(x) / x$ with $x = k a \sin\alpha$, rotationally symmetric about +x
  - `horn`: $D = 1 - b + b \cos^{m_h}\phi \, \cos^{m_v}\theta$ in the front half ($\lvert\phi\rvert < 90°$) and
    $D = 1 - b$ behind it, with $b = f^2 / (f^2 + f_\mathrm{h}^2)$ and $f_\mathrm{h}$ = `control_freq`. The exponents
    follow from the coverage angle $\Theta$ by $\cos^m(\Theta / 2) = 1/2$
  - `omni`: $D = 1$
- **Enclosure radiation** $R$:
  - `monopole`: $R = 1$
  - `hemisphere`: $R = 1 - b + b (1 + \cos\alpha) / 2$ with $b = f^2 / (f^2 + f_b^2)$ and the baffle-step frequency
    $f_b = c / (\pi \sqrt{W H})$, $W$, $H$ the `baffle` width and height; omnidirectional at low and cardioid-like
    at high frequencies
  - `dipole`: $R = \cos\alpha$, negative in the rear hemisphere
  - `cardioid`: $R = (1 + \cos\alpha) / 2$

## See also:
- [[join_arrays]] (builds multi-driver systems)
- [[interpolate_pattern]] (evaluates the model at any direction and frequency)
- [[calc_beamwidth]] (measures the coverage angle, with `threshold_dB = 6`)
- [[qdant_write]] (stores the model in a file)
MD!*/

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    if (nrhs > 7)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of input arguments.");
    if (nlhs > 1)
        mexErrMsgIdAndTxt("quadriga_lib:CPPerror", "Wrong number of output arguments.");

    const std::string driver_type = (nrhs < 1) ? "piston" : qd_mex_get_string(prhs[0], "piston", "driver_type");
    const std::string radiation_type = (nrhs < 2) ? "hemisphere" : qd_mex_get_string(prhs[1], "hemisphere", "radiation_type");
    const double res = (nrhs < 3) ? NAN : qd_mex_get_scalar<double>(prhs[2], "res", NAN);
    const arma::vec center_freq = (nrhs < 4) ? arma::vec() : qd_mex_get_Col<double>(prhs[3], false, "center_freq");
    const arma::vec driver = (nrhs < 5) ? arma::vec() : qd_mex_get_Col<double>(prhs[4], false, "driver");
    const arma::vec response = (nrhs < 6) ? arma::vec() : qd_mex_get_Col<double>(prhs[5], false, "response");
    const arma::vec baffle = (nrhs < 7) ? arma::vec() : qd_mex_get_Col<double>(prhs[6], false, "baffle");

    std::vector<quadriga_lib::arrayant<double>> ant;
    CALL_QD(ant = quadriga_lib::generate_speaker<double>(driver_type, radiation_type, res, center_freq, driver, response,
                                                         baffle));

    plhs[0] = qd_mex_arrayant2struct_multi(ant);
}
