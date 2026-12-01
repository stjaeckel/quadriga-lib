// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
// Part of quadriga-lib — see LICENSE for terms.

#include "qd_helpers_python_types.hpp"

/*!SECTION
Antennas, transducers and patterns
SECTION!*/

/*!MD
# generate_antenna
Generate an antenna array of a given type

- Creates every built-in antenna: single elements, uniform linear arrays, 3GPP TR 38.901 panel arrays, multibeam arrays,
  and the handheld UT and CPE devices. `type` selects the antenna; the other inputs set its parameters
- The result holds one pattern per element, the element positions and the port weights. Ports stay separate from the
  elements unless `apply_weights` is set; [[apply_port_weights]] combines them later
- Panel inputs use the TR notation: `P` polarizations, `M` rows, `N` columns, `Mg` and `Ng` panels, and `M_P`, `N_P`
  ports per panel and polarization
- Tuple inputs may be partial: entries left off at the end or set to NaN (0 in `panel`, `pol`, `ports`) take their
  default, e.g. `panel=[4, 8]` is one panel of 4 rows and 8 columns; in `steer`, NaN disables a beam
- An input that the selected type does not take raises an error (except `strict`)

## Usage:
```
# iso, xpol, dipole, half-wave-dipole
ant = quadriga_lib.arrayant.generate_antenna( type, res, *, center_freq )

# Custom-shape element
ant = quadriga_lib.arrayant.generate_antenna( 'custom', res, *, center_freq, element )

# Uniform linear array (isotropic element) and TR 38.901 panel array
ant = quadriga_lib.arrayant.generate_antenna( 'ula', res, *, center_freq, panel, spacing, pol, ports, steer, \
    pattern, apply_weights, strict )
ant = quadriga_lib.arrayant.generate_antenna( '3GPP', res, *, center_freq, element, panel, spacing, pol, ports, \
    steer, pattern, apply_weights, strict )

# Handheld UT and CPE
ant = quadriga_lib.arrayant.generate_antenna( '3GPP-UT', res, *, center_freq, element, pol, device_size, \
    locations, pattern, strict )

# Multi-beam panel array
ant = quadriga_lib.arrayant.generate_antenna( 'multibeam', res, *, center_freq, element, panel, spacing, pol, \
    beams, separate_beams, apply_weights )
```

## Inputs:
- **`type`** — Antenna type; str:<br><br>
   | `type`                       | Antenna                                                                    | Inputs besides `res`, `center_freq`                                                |
   | ---------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
   | `iso` (or `omni`)            | Isotropic element, vertical polarization                                   | none                                                                               |
   | `xpol`                       | Two isotropic elements, vertical and horizontal polarization               | none                                                                               |
   | `dipole` (or `short-dipole`) | Short dipole, vertical polarization                                        | none                                                                               |
   | `half-wave-dipole`           | Half-wave dipole, vertical polarization                                    | none                                                                               |
   | `custom`                     | One element with given beamwidths, peak gain equal to its directivity      | `element`                                                                          |
   | `ula`                        | Uniform linear array of isotropic elements                                 | `panel`, `spacing`, `pol`, `ports`, `steer`, `pattern`, `apply_weights`            |
   | `3GPP` (or `3gpp`)           | Panel array of 3GPP TR 38.901 clause 7.3                                   | `element`, `panel`, `spacing`, `pol`, `ports`, `steer`, `pattern`, `apply_weights` |
   | `multibeam`                  | Panel array with beams toward given directions                             | `element`, `panel`, `spacing`, `pol`, `beams`, `separate_beams`, `apply_weights`   |
   | `3GPP-UT` (or `3gpp-ut`)     | Handheld UT of 3GPP TR 38.901 clause 7.3                                   | `element`, `pol`, `pattern`, `device_size`, `locations`                            |
   | `3GPP-CPE` (or `3gpp-cpe`)   | CPE of 3GPP TR 38.901 clause 7.3                                           | `element`, `pol`, `pattern`, `device_size`, `locations`                            |
- **`res`** — Antenna pattern sampling grid resolution in degrees; 0.1 to 90; the grid has `floor(360 / res)` azimuth
  and `floor(180 / res)` elevation steps; NaN or <= 0: the default; ignored if `pattern` is given; default: 10 for
  `iso` and `xpol`, 1 otherwise
- **`center_freq`** — Center frequency in Hz; positive and finite; NaN: the default; default: 299792458 (wavelength 1 m)
- **`element`** — Element parameters per type; default: `None` (the defaults below):
  - `custom` `[az_3dB, el_3dB, floor_dB]`: half-power beamwidths in degrees (> 0, Inf: no taper); floor of the power
    pattern as a positive attenuation in dB below the peak (10: 10 dB below the peak; Inf: no floor); default
    `[90, 90, Inf]`
  - `multibeam`: the same, default `[120, 120, Inf]`
  - `3GPP` `[phi_3dB, theta_3dB, SLA_V, A_max, G_max]` of TR 38.901 Table 7.3-1: beamwidths in degrees (> 0, Inf: no
    taper); SLA_V and A_max as positive attenuations in dB below the peak, as in the TR (>= 0, Inf: no limit); G_max in
    dBi (finite or NaN); default `[65, 65, 30, 30, 8]`; not together with `pattern`
  - `3GPP-UT`: the same tuple, default `[125, 125, 22.5, 22.5, 5.3]` (Table 7.3-2); `3GPP-CPE`: default
    `[90, 90, 25, 25, 5]`; `[Inf, Inf, NaN, NaN, 0]` is isotropic
- **`panel`** — `[M, N, Mg, Ng]`: elements per column, columns per panel, panels per column, panels per row; int or
  `(n,)` of int; at most 1e7 elements per polarization (`ula`: `panel=8` is a vertical column, `[1, 8]` a horizontal
  row); default: `None` (1)
- **`spacing`** — `[d_V, d_H, d_gV, d_gH]` in wavelengths: vertical and horizontal element spacing, vertical and
  horizontal panel spacing (center to center); finite and >= 0 (0 places elements or panels at the same position);
  default: `None` (`[0.5, d_V, M·d_V, N·d_H]`)
- **`pol`** — `[polarization, model]`. Polarization: 1 = one element (ζ = 0°, vertical), 2 = two elements (ζ = 0° and
  90°), 3 = two elements (ζ = +45° and -45°). Model of TR 38.901 clause 7.3.2: 1 = the element pattern is turned by ζ
  about its boresight (Model-1, eq. 7.3-3), 2 = the power pattern is kept and the field is split by ζ (Model-2, eq.
  7.3-4, 7.3-5); int or `(n,)` of int; default: `None` (`[1, 1]`; for `3GPP-UT` with polarization 2 or 3 the default
  model is 2, which gives the reference fields of the handheld model, eq. 7.3-6)
- **`ports`** — `[M_P, N_P]`: ports (transceiver units, TXRUs) per column and per row of a panel and polarization; int
  or `(n,)` of int; must divide `M` and `N`; default: `None` (`[M, N]`, one port per element)
- **`steer`** — Beams of the sub-arrays, one `[tilt, pan, gain]` per row: azimuth `pan` and elevation `-tilt` in
  degrees, -90 to 90; gain in dB, -300 to 300, scales the port weights (0: unit power). `(n_beams, 1..3)` (a 1D input is
  one row): all panels get all beams; `(n_beams, 1..3, Mg·Ng)`: one slice per panel (order `mg`, `ng`). Omitted columns:
  0; NaN in a row disables the beam. A non-zero tilt needs `M_P < M`, a non-zero pan `N_P < N`; default: `None` (one
  beam `[0, 0, 0]`)
- **`beams`** — `(2, n_beams)` or `(3, n_beams)`: azimuth in degrees; elevation in degrees; weight (linear; 2 rows: 1);
  finite; a 1D input is one beam; default: `None` (`[[0], [0], [1]]`)
- **`device_size`** — `[X, Y, Z]` in m (depth, width, height); `(n,)`; NaN or left off: the default; `3GPP-UT`
  `[0.15, 0.07, 0]` with X, Y > 0 and Z = 0, `3GPP-CPE` `[0, 0.2, 0.2]` with X = 0 and Y, Z >= 0; default: `None`
- **`locations`** — TR location labels (`3GPP-UT` 1 to 8, `3GPP-CPE` 1 to 9), not array indices; any order, repeats
  allowed; `(n,)` of int; default: `None` (all)
- **`pattern`** — Element dict (keys as the output) to use instead of the default element: its field patterns
  (`e_theta`, `e_phi` with their grids) are copied to every element position; its
  `element_pos`, port weights and `center_freq` are not used, the generator sets them; a one-element pattern gets the
  polarizations of `pol`, one with several elements is a polarization set used as given and needs `pol` `[1, 1]`; for
  `3GPP-UT`, a pattern on an irregular grid is first resampled to a regular one; default: `None` or an empty dict (the
  element of the type)
- **`separate_beams`** — If `True`, one port per beam (weights ignored); default: `False`
- **`apply_weights`** — If `True`, combine each port into one pattern at its sub-array center, without the ports of
  disabled beams; needs no memory for the element patterns; default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown keys of `pattern`; `None`: the key `strict` of each dict
  decides (missing: reject); default: `None`

## Output:
- **`ant`** — Arrayant dict; panel arrays have `P·M·N·Mg·Ng` elements and `P·M_P·N_P·n_beams·Mg·Ng` ports
  (`ula`, `3GPP`); with `apply_weights`, one element per active port. Keys:<br><br>
   | Key              | Description                                               | Shape                                  |
   | ---------------- | --------------------------------------------------------- | -------------------------------------- |
   | `e_theta`        | e-theta field component, complex                          | `(n_elevation, n_azimuth, n_elements)` |
   | `e_phi`          | e-phi field component, complex                            | `(n_elevation, n_azimuth, n_elements)` |
   | `azimuth_grid`   | Azimuth angles in rad, -π to π, strictly increasing       | `(n_azimuth,)`                         |
   | `elevation_grid` | Elevation angles in rad, -π/2 to π/2, strictly increasing | `(n_elevation,)`                       |
   | `element_pos`    | Element (x,y,z) positions in meters                       | `(3, n_elements)`                      |
   | `port_weights`   | Port weights, complex                                     | `(n_elements, n_ports)`                |
   | `center_freq`    | Center frequency in Hz; inputs accept `(1,)`              | scalar                                 |
   | `name`           | Name of the antenna array object                          | str                                    |

## Example:
```
import numpy as np
import quadriga_lib as qd
# Two 28 GHz panels with 3 and 2 beams [tilt, pan, gain], one port per panel, beam and polarization
panel0 = np.array([[0, -30, 0], [0, 0, 0], [0, 30, 0]])
panel1 = np.array([[10, -20, 0], [10, 20, -3], [np.nan, 0, 0]])
ant = qd.arrayant.generate_antenna( '3GPP', center_freq=28e9, panel=[8, 8, 1, 2], pol=[3, 2], ports=[1, 1],
    steer=np.stack([panel0, panel1], axis=2) )    # (beam, column, panel)
w = ant['port_weights'][:, 2*(1 + 3*1):][:, :2]   # both polarizations of beam 1 of panel 1
```

## Notes:
- **Element tuple** (`3GPP`, `3GPP-UT`, `3GPP-CPE`): entries left off at the end or set to NaN take their default, where
  `theta_3dB` defaults to `phi_3dB` and `A_max` to `SLA_V` (e.g. `3GPP` with `[90]` gives `[90, 90, 30, 30, 8]`);
  `G_max` left off takes the default of the type, NaN sets the peak gain to the directivity
- **Element and port order** (panel arrays): polarization fastest, then row `m` (upward along z), column `n` (along
  +y), panel row `mg`, panel column `ng`, centered on the origin; ports: polarization, then `m_p`, `n_p`, beam, `mg`,
  `ng`
- **Beams** (`ula`, `3GPP`): every sub-array has one port per beam and polarization, all on the same elements, as a
  feed network with switched beams. A panel with fewer beams has NaN rows in its slice. A disabled beam keeps its
  ports with zero weights; `apply_weights` leaves them out, and the other ports keep their order. Which ports are
  active and how they share the power is up to the caller
- **Sub-array weights** (`ula`, `3GPP`; TR 38.901 eq. 7.3-1, extended along y): a port feeds $K = M / M_P$ by
  $L = N / N_P$ elements. With tilt $\theta_t$, pan $\varphi_p$ and gain $g$, element $(k, l)$ gets

  $$w_{k,l} = \frac{10^{g/20}}{\sqrt{K L}} \exp\left( j 2\pi \left[ \left(k - \tfrac{K-1}{2}\right) d_V \sin\theta_t - \left(l - \tfrac{L-1}{2}\right) d_H \cos\theta_t \sin\varphi_p \right] \right)$$

  This steers the array factor to azimuth $\varphi_p$ and elevation $-\theta_t$: a positive tilt points the beam down, a
  positive pan toward +y. The element pattern can shift the peak of the port pattern slightly
- **Polarization** (TR 38.901 clause 7.3.2): `pol` 2 has the slants $\zeta = 0°$ and $90°$, `pol` 3 $\zeta = +45°$ and
  $-45°$, element 0 first. Model-1 turns the element by $\zeta$ about its boresight (eq. 7.3-3). Model-2 keeps the power
  pattern $A' = \lvert F_\theta \rvert^2 + \lvert F_\phi \rvert^2$ and sets $F_\theta = \sqrt{A'} \cos\zeta$,
  $F_\phi = \sqrt{A'} \sin\zeta$ (eq. 7.3-4, 7.3-5)
- **`multibeam`**: maximum-ratio-transmission weights for the directions in `beams`, exact for one beam and approximate
  for several; only the ratios of the beam weights matter. One port per polarization, with `separate_beams` one per
  polarization and beam
- **`3GPP-UT`** (TR 38.901 clause 7.3): `P` elements at each entry of `locations` (Fig. 7.3-2), polarization fastest.
  Each element is rolled about its boresight by 90° (45° for two field patterns: `pol` 2 or a two-element `pattern`)
  and turned to the bearing $\operatorname{atan2}(y, x)$ of its location (Tables A.6-1, A.6-2). `pol` 1 and 2 with
  their default model are the TR model (eq. 7.3-6 to 7.3-8), other values are extensions. For an element symmetric
  under a 180° roll (every `element` tuple), the other z'' direction of Fig. 7.3-7 is the same antenna with a negated
  port weight
- **`3GPP-CPE`**: `P` elements at each entry of `locations` (Fig. 7.3-6 seen from the front, in the y-z plane), facing
  +x. TR 38.901 defines no CPE element; the default is the UE element of TR 38.803 Table 5.2.3.3-1

## See also:
- [[apply_port_weights]] (combines the ports into patterns)
- [[rotate_pattern]] (turns an antenna)
- [[calc_directivity]], [[calc_beamwidth]] (check the generated patterns)
- [[qdant_write]] (stores the antenna in a file)
MD!*/

py::dict generate_antenna(const std::string &type,
                          double res,
                          double center_freq,
                          const py::handle &element,
                          const py::handle &panel,
                          const py::handle &spacing,
                          const py::handle &pol,
                          const py::handle &ports,
                          const py::handle &steer,
                          const py::handle &beams,
                          const py::handle &device_size,
                          const py::handle &locations,
                          const py::handle &pattern,
                          const py::handle &separate_beams,
                          const py::handle &apply_weights,
                          const py::handle &strict)
{
    // None is an empty container (not given); the C++ function fills the defaults per type
    const auto panel_a = qd_python_numpy2arma_Col<arma::uword>(panel, true, false, "panel");
    const auto spacing_a = qd_python_numpy2arma_Col<double>(spacing, true);
    const auto ports_a = qd_python_numpy2arma_Col<arma::uword>(ports, true, false, "ports");
    const auto pol_a = qd_python_numpy2arma_Col<arma::uword>(pol, true, false, "pol");
    const auto element_a = qd_python_numpy2arma_Col<double>(element, true);
    const auto beams_a = qd_python_numpy2arma_Mat<double>(beams, true);
    const auto device_size_a = qd_python_numpy2arma_Col<double>(device_size, true);
    const auto locations_a = qd_python_numpy2arma_Col<arma::uword>(locations, true, false, "locations");

    arma::cube steer_a = qd_python_numpy2arma_Cube<double>(steer, false); // Copy: a 1D input is turned into one row
    if (!steer.is_none())
    {
        const py::array steer_arr = py::array::ensure(steer);
        if (steer_arr && steer_arr.ndim() < 2)
            steer_a.reshape(1, steer_a.n_elem, 1);
    }

    quadriga_lib::arrayant<double> pattern_a;
    if (!pattern.is_none())
    {
        if (!py::isinstance<py::dict>(pattern))
            throw py::type_error("Input 'pattern' must be a dict or None.");
        const auto pattern_d = py::reinterpret_borrow<py::dict>(pattern);
        if (!pattern_d.empty()) // An empty dict is no pattern, as [] in MATLAB
            pattern_a = qd_python_dict2arrayant(pattern_d, "pattern", strict, true); // Validated by the C++ function
    }

    const bool separate_beams_b = qd_python_flag(separate_beams, false, "separate_beams");
    const bool apply_weights_b = qd_python_flag(apply_weights, false, "apply_weights");

    const auto ant = quadriga_lib::generate_antenna<double>(type, res, center_freq, element_a, panel_a, spacing_a, pol_a, ports_a,
                                                             steer_a, beams_a, device_size_a, locations_a, pattern_a,
                                                             separate_beams_b, apply_weights_b);
    return qd_python_arrayant2dict(ant);
}

/*!MD
# generate_speaker
Generate a parametric frequency-dependent loudspeaker directivity model

- Creates a multi-frequency arrayant with a single element at the origin, one frequency entry per value of
  `center_freq`. Its real-valued pattern in `e_theta` is the product of the driver directivity, the enclosure
  radiation and the bandpass frequency response; a negative value is a 180° phase inversion (piston side lobes, dipole
  rear)
- Multi-driver systems (e.g. two-way) are built by calling this function per driver and combining the results with
  [[join_arrays]] and the key `element_pos`; the crossover follows from the overlapping bandpass responses

## Usage:
```
speaker = quadriga_lib.arrayant.generate_speaker( driver_type, *, radius, lower_cutoff, upper_cutoff, \
    lower_rolloff_slope_dB, upper_rolloff_slope_dB, sensitivity_dB, radiation_type, hor_coverage_deg, \
    ver_coverage_deg, horn_control_freq, baffle_width, baffle_height, center_freq, angular_resolution_deg )
```

## Inputs:
- **`driver_type`** — Driver directivity model: `piston` (circular piston in a baffle, narrows with increasing
  frequency), `horn` (set coverage, toward omni at low frequencies) or `omni` (independent of frequency); default:
  `piston`
- **`radius`** — Effective radiating radius in m, > 0; cone or dome radius for `piston`, mouth radius for `horn`;
  default: 0.05
- **`lower_cutoff`** — Lower -3 dB frequency of the bandpass in Hz, > 0; default: 80
- **`upper_cutoff`** — Upper -3 dB frequency of the bandpass in Hz, larger than `lower_cutoff`; default: 12000
- **`lower_rolloff_slope_dB`** — Low-frequency rolloff in dB per octave, > 0; 12 is a second-order Butterworth filter;
  default: 12
- **`upper_rolloff_slope_dB`** — High-frequency rolloff in dB per octave, > 0; default: 12
- **`sensitivity_dB`** — On-axis sensitivity in dB SPL at 1 W and 1 m, finite; 85 dB gives unity amplitude; default: 85
- **`radiation_type`** — Enclosure radiation model: `monopole` (no change), `hemisphere` (sealed box with baffle-step
  transition), `dipole` (figure-8, rear hemisphere inverted) or `cardioid`; default: `hemisphere`
- **`hor_coverage_deg`** — `horn`: horizontal coverage in degrees, below 180, between the -6 dB points at full pattern
  control; NaN or <= 0: 90°; default: NaN
- **`ver_coverage_deg`** — `horn`: vertical coverage in degrees, below 180, as above; NaN or <= 0: 60°; default: NaN
- **`horn_control_freq`** — `horn`: frequency in Hz above which the horn controls its pattern; NaN or <= 0:
  $c / (2\pi a)$ with the speed of sound $c$ and $a$ = `radius`; default: NaN
- **`baffle_width`** — Baffle width in m, > 0; used by `hemisphere`; default: 0.15
- **`baffle_height`** — Baffle height in m, > 0; used by `hemisphere`; default: 0.25
- **`center_freq`** — Frequency samples in Hz, positive and finite; `(n_freq,)`; default: `None` (third-octave bands
  `1000 · 2^(n/3)` Hz, those enclosing the cutoffs plus one more on each side, limited to 20 to 20000 Hz)
- **`angular_resolution_deg`** — Resolution of the azimuth and elevation grid in degrees; 0.1 to 90; a value r gives
  `floor(360 / r)` azimuth and `floor(180 / r)` elevation steps; default: 5

## Output:
- **`speaker`** — Arrayant dict ([[generate_antenna]]) with pattern arrays `(n_elevation, n_azimuth, 1, n_freq)` and
  `center_freq` `(n_freq,)`; for `n_freq = 1` the pattern arrays are 3D and `center_freq` is a float

## Notes:
- **Frequency response**: a Butterworth-style bandpass, -3 dB at the cutoffs, scaled by the sensitivity $S$ =
  `sensitivity_dB` relative to 85 dB SPL:

  $$H(f) = \frac{10^{(S - 85) / 20}}{\sqrt{1 + (f_l / f)^{2 n_l}} \, \sqrt{1 + (f / f_u)^{2 n_u}}}$$

  with $f_l$ = `lower_cutoff`, $f_u$ = `upper_cutoff` and $n_l$, $n_u$ the rolloff slopes in dB per octave divided by 6
- **Driver directivity** $D$, with the angle $\alpha$ from the forward axis +x ($\cos\alpha = \cos\theta \cos\phi$), the
  wavenumber $k = 2\pi f / c$, the speed of sound $c$ = 343 m/s and $a$ = `radius`:
  - `piston`: $D = 2 J_1(x) / x$ with $x = k a \sin\alpha$, rotationally symmetric about +x
  - `horn`: $D = 1 - b + b \cos^{m_h}\phi \, \cos^{m_v}\theta$ in the front half ($\lvert\phi\rvert < 90°$) and
    $D = 1 - b$ behind it, with $b = f^2 / (f^2 + f_c^2)$ and $f_c$ = `horn_control_freq`. The exponents follow from the
    coverage angle $\Theta$ by $\cos^m(\Theta / 2) = 1/2$
  - `omni`: $D = 1$
- **Enclosure radiation** $R$:
  - `monopole`: $R = 1$
  - `hemisphere`: $R = 1 - b + b (1 + \cos\alpha) / 2$ with $b = f^2 / (f^2 + f_b^2)$ and the baffle-step frequency
    $f_b = c / (\pi \sqrt{W H})$, $W$ = `baffle_width`, $H$ = `baffle_height`; omnidirectional at low and cardioid-like
    at high frequencies
  - `dipole`: $R = \cos\alpha$, negative in the rear hemisphere
  - `cardioid`: $R = (1 + \cos\alpha) / 2$

## See also:
- [[join_arrays]] (builds multi-driver systems)
- [[interpolate_pattern]] (evaluates the model at any direction and frequency)
- [[calc_beamwidth]] (measures the coverage angle, with `threshold_dB = 6`)
- [[qdant_write]] (stores the model in a file)
MD!*/

py::dict generate_speaker(const std::string &driver_type,
                          double radius,
                          double lower_cutoff,
                          double upper_cutoff,
                          double lower_rolloff_slope_dB,
                          double upper_rolloff_slope_dB,
                          double sensitivity_dB,
                          const std::string &radiation_type,
                          double hor_coverage_deg,
                          double ver_coverage_deg,
                          double horn_control_freq,
                          double baffle_width,
                          double baffle_height,
                          py::handle center_freq,
                          double angular_resolution_deg)
{
    // Empty arma::vec when center_freq is None or empty
    const auto freq_vec = qd_python_numpy2arma_Col<double>(center_freq, true);

    auto speaker = quadriga_lib::generate_speaker<double>(
        driver_type, radius, lower_cutoff, upper_cutoff,
        lower_rolloff_slope_dB, upper_rolloff_slope_dB, sensitivity_dB,
        radiation_type, hor_coverage_deg, ver_coverage_deg, horn_control_freq,
        baffle_width, baffle_height, freq_vec, angular_resolution_deg);

    return qd_python_arrayant2dict_multi(speaker);
}
