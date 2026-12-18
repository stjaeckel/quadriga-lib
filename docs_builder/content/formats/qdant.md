+++
title = "QDANT antenna files"
summary = "XML file format for antenna array patterns: elements, positions, port weights and the layout of several antennas"
order = 3
+++

The QuaDRiGa Array Antenna Exchange Format (QDANT) is an XML format for antenna array pattern data. A file contains a single `<qdant>` root element with an optional `<layout>` and one or more `<arrayant>` elements. The root needs a namespace (with or without a prefix). Tag names are case-sensitive.

Related functions:

- C++ [qdant_read](cpp_api.html#qdant_read), [qdant_write](cpp_api.html#qdant_write)
- MATLAB / Octave [qdant_read](mex_api.html#qdant_read), [qdant_write](mex_api.html#qdant_write)
- Python [qdant_read](python_api.html#qdant_read), [qdant_write](python_api.html#qdant_write)

## Example {#qdant-example}

A cross-polarized array with two elements and a coarse grid:

```
<?xml version="1.0" encoding="UTF-8"?>
<qdant xmlns="http://www.quadriga-channel-model.de">
  <layout>1</layout>
  <arrayant id="1">
    <name>Simple XPOL</name>
    <center_freq>2600000000</center_freq>
    <n_elements>2</n_elements>
    <element_pos>0,0,0 0,0,0</element_pos>

    <elevation_grid>-90 0 90</elevation_grid>
    <azimuth_grid>-180 -90 0 90 180</azimuth_grid>

    <port_weights_abs>1,0 0,1</port_weights_abs>
    <port_weights_phase>0,0 0,0</port_weights_phase>

    <e_theta_mag el="1">
      0 0 0 0 0
      0 0 0 0 0
      0 0 0 0 0
    </e_theta_mag>
    <e_theta_phase el="1">
      0 0 0 0 0
      0 0 0 0 0
      0 0 0 0 0
    </e_theta_phase>

    <e_phi_mag el="2">
      0 0 0 0 0
      0 0 0 0 0
      0 0 0 0 0
    </e_phi_mag>
    <e_phi_phase el="2">
      0 0 0 0 0
      0 0 0 0 0
      0 0 0 0 0
    </e_phi_phase>
  </arrayant>
</qdant>
```

## Coordinates {#qdant-coordinates}

- Elevation theta: −90° (down) … 0° (horizon) … +90° (up).
- Azimuth phi: −180° (west) … −90° (south) … 0° (east) … +90° (north) … +180° (west), counted anti-clockwise.
- The pattern holds the far-field components along the unit vectors ê_theta and ê_phi.
- Element positions: x east, y north, z up, in meters relative to the phase center.

## Array layout {#qdant-layout}

The optional `<layout>` element arranges several `<arrayant>` elements into an array of objects. It holds column vectors of IDs, separated by spaces, with the entries of a vector separated by commas: `1 2 3` is a list of three arrays, `1,2 1,2 2,1` a 2×3 matrix. Every ID must match the `id` attribute of an `<arrayant>`.

## Antenna arrays {#qdant-arrayant}

Each `<arrayant>` element describes one antenna array. N is the number of elements, M the number of ports.

| Element              | Required | Unit    | Content                                                                 |
| -------------------- | :------: | ------- | ----------------------------------------------------------------------- |
| `arrayant@id`        | if several arrays | –  | Integer, unique per file                                    |
| `name`               | no       | –       | Free text                                                               |
| `center_freq`        | no       | Hz      | Default 300 MHz, where one wavelength is 1 m                            |
| `n_elements`         | if N > 1 | –       | N                                                                       |
| `element_pos`        | no       | m       | N vectors `x,y,z`, e.g. `0,0,0 0.05,0,0`                                |
| `elevation_grid`     | yes      | degrees | Elevation samples, −90 … +90, e.g. `-90 -45 0 45 90`                      |
| `azimuth_grid`       | yes      | degrees | Azimuth samples, −180 … +180, e.g. `-180 -90 0 90 180`                    |
| `port_weights_abs`   | no       | –       | N×M magnitudes, M columns of N entries, e.g. `1,0 0,1` for N = M = 2      |
| `port_weights_phase` | no       | degrees | N×M phases; needs `port_weights_abs`                                    |
| `e_theta_mag`        | no       | dB      | Pattern of the theta component                                          |
| `e_theta_phase`      | no       | degrees | Phase of the theta component; needs `e_theta_mag`                       |
| `e_phi_mag`          | no       | dB      | Pattern of the phi component                                            |
| `e_phi_phase`        | no       | degrees | Phase of the phi component; needs `e_phi_mag`                           |

## Rules {#qdant-rules}

- A pattern element has one line per entry of `elevation_grid`, in its order (the first line in the example is −90°, down), and one value per entry of `azimuth_grid` on each line.
- With N > 1, each pattern element has the attribute `el="n"`, the element index 1 … N.
- A component that is zero everywhere has no `*_mag` element; a phase element with all phases zero may be left out.
- `n_elements` must match the data: `element_pos` has N vectors, the port weights N rows, and the pattern elements `el` values up to N. At least one of these must be present.
- Numbers use `.` as the decimal point and may be written like `1e3`, `Inf` or `NaN` (any case); a numeric element whose text is not a number is an error.
- A magnitude of `-Inf` dB is an exact zero; other values have no lower limit.

## Precision and limits {#qdant-precision}

- qdant_write writes magnitudes and phases with the fewest decimals (0 to 6) that keep the error of each complex sample at or below 6e-8 times the peak amplitude of its element, over both components: 6 decimals within 20 dB of the peak and one fewer per 20 dB below it. Samples far below the peak are therefore less accurate relative to their own value (about 6e-4 at −80 dB, 6e-2 at −120 dB).
- Positions and port weights are written as the shortest text that reads back as the same single-precision number (at most 9 significant digits), grids rounded to 0.001°. A phase element whose phases all round to 0 is left out.
- qdant_write writes every non-zero sample, and an element that is zero in both components as an `e_theta_mag` of `-Inf` values.
- qdant_read limits, over all arrays read (a repeated ID counts once): elements without pattern data read as zeros, at most the larger of 2^24 values and 1 value per file byte; without `port_weights_abs`, the identity port weights (at most 4096 elements) are limited to the larger of 2^24 values and 128 values per file byte.

## Tag names of earlier versions {#qdant-earlier-names}

Files written by earlier versions of quadriga-lib stay valid: the reader accepts the earlier tag names below, and the writer uses only the current names. Updating a file leaves its other entries unchanged, so one file can hold both. Versions that know only the earlier names cannot read files with the current names. An entry that contains both names of one tag is an error. The file stores grids and phases in degrees and magnitudes in dB, also where a tag has the same name as an `arrayant` member in radians or linear scale.

| Earlier name      | Current name         |
| ----------------- | -------------------- |
| `CenterFrequency` | `center_freq`        |
| `NoElements`      | `n_elements`         |
| `ElementPosition` | `element_pos`        |
| `ElevationGrid`   | `elevation_grid`     |
| `AzimuthGrid`     | `azimuth_grid`       |
| `CouplingAbs`     | `port_weights_abs`   |
| `CouplingPhase`   | `port_weights_phase` |
| `EthetaMag`       | `e_theta_mag`        |
| `EthetaPhase`     | `e_theta_phase`      |
| `EphiMag`         | `e_phi_mag`          |
| `EphiPhase`       | `e_phi_phase`        |
