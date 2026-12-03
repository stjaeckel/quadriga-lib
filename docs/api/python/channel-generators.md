# Channel generators

Quadriga-Lib 0.12.5 · Web page: http://quadriga-lib.org/python_api.html#sec-channel-generators

| Function | Summary |
| --- | --- |
| [channel.cdl](#channel.cdl) | Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays |
| [channel.ieee_indoor](#channel.ieee_indoor) | Generate indoor MIMO channels of the IEEE TGn, TGac, TGah and TGax models |
| [channel.irs](#channel.irs) | Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface |
| [channel.multifreq](#channel.multifreq) | Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies |
| [channel.planar](#channel.planar) | Calculate MIMO channel coefficients and delays for planar wave propagation |
| [channel.spatial_correlation](#channel.spatial_correlation) | MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models |
| [channel.spherical](#channel.spherical) | Calculate MIMO channel coefficients and delays for spherical wave propagation |
| [channel.tdl](#channel.tdl) | Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile |
| [channel.tr38901](#channel.tr38901) | Generate the channels of a TR 38.901 scenario in one call |

The functions of this section compute the channel coefficients of a link from its propagation paths and the antenna
arrays at both ends. They apply the antenna patterns, the polarization and the motion of the antennas, and return the
coefficients and delays that the functions of section "Channel data and processing" work with. The coefficients are
given per port pair: `n_tx` and `n_rx` count the ports of the arrays, after their port weights.

**Generators:**

- [channel.spherical](#channel.spherical): paths given by their first- and last-bounce scatterers; each antenna element sees the path
  from its own position (spherical wavefronts), so it covers large arrays and short distances
- [channel.planar](#channel.planar): paths given by their departure and arrival angles; all elements of an array see the same
  direction (planar wavefronts)
- [channel.multifreq](#channel.multifreq): as [channel.spherical](#channel.spherical), at several frequencies with frequency-dependent antennas, path gains
  and polarization, for radio and acoustic waves
- [channel.irs](#channel.irs): paths over an intelligent reflecting surface (IRS), from two path sets that meet at the IRS array
- [channel.ieee_indoor](#channel.ieee_indoor): complete channels of the IEEE TGn, TGac, TGah and TGax indoor models
- [channel.tr38901](#channel.tr38901): complete channels of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF) in one call
- [channel.cdl](#channel.cdl): channels of the CDL models of 3GPP TR 38.901 and the NTN models of TR 38.811 for link-level
  simulations, with real antenna arrays
- [channel.tdl](#channel.tdl): channels of the TDL models of 3GPP TR 38.901 and the NTN models of TR 38.811, and the test profiles
  of TS 38.101-4, TS 36.101 and TS 38.101-5 for link-level simulations, with fading per port pair, optionally correlated
  with a matrix from [channel.spatial_correlation](#channel.spatial_correlation)

The paths come from a ray tracer (e.g. [qrt_file_read](channel-data-and-processing.md#qrt_file_read)), from the geometry-based stochastic model, or from the user.
For complete channels of a network layout, see [get_channels_layout](network-layouts-and-mobility.md#get_channels_layout).

All functions of this section are in the submodule `quadriga_lib.channel`, without the prefix `get_channels_` of their
C++ and MATLAB names: `get_channels_spherical` is called as `quadriga_lib.channel.spherical`. The arrays are arrayant
dicts ([generate_antenna](antennas-transducers-and-patterns.md#generate_antenna)); the coefficients are returned as complex arrays.

**Terms** (full list in the [Glossary](../cpp/general-usage-notes.md#glossary)):

- **Path gain**: the linear power gain of a path without antennas, `(n_path,)`
- **Path length**: the length of a path from the Tx to the Rx phase center in m, which sets its delay
- **Polarization transfer matrix** `polmat`: the Jones matrix of each path, `(8, n_path)` with interleaved real and
  imaginary parts (Glossary, "Polarization")
- **Absolute delays**: `use_absolute_delays = True` keeps the LOS delay in all paths; otherwise the delays are
  relative to the LOS path
- **Vector form**: [channel.planar](#channel.planar) and [channel.spherical](#channel.spherical) take the path inputs of several snapshots as lists of
  arrays, one per snapshot, and return lists

---
<a id="channel.cdl"></a>
## channel.cdl
Generate the channels of a CDL model of TR 38.901 or TR 38.811 with real antenna arrays

Also in: [C++](../cpp/channel-generators.md#get_channels_cdl) · [MATLAB](../mex/channel-generators.md#get_channels_cdl)

- The clustered delay line (CDL) models of 3GPP TR 38.901 clause 7.7.1 for link-level simulations: fixed clusters with
  delays, powers and angles, seen by the given Tx and Rx arrays. Each row of the model table is one path; the LOS path
  is the first one of CDL-D and CDL-E
- Also the NTN-CDL models of TR 38.811 clause 6.9.1 for satellite links, at the satellite elevation of the tables
  (50 degrees) or another one set by `mean_deg` (Notes); the LOS path is the first one of NTN-CDL-C and NTN-CDL-D
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), angle
  translation and scaling (7.7.5.1), delay window, power normalisation; rows without power are removed. Then each
  cluster gets 20 rays with a random coupling of their angles and random polarisation phases, drawn anew for each of
  the `n_drop` realisations; the ends can move

### Usage:
```python
chan = quadriga_lib.channel.cdl( tx_array, rx_array, model, center_freq, *, n_drop, seed, ds_kf, time_grid, \
    tx_velocity, rx_velocity, tx_orientation, rx_orientation, spread_deg, mean_deg, window, uplink, normalize, \
    keep_los, scale_rays, return_corr, stack, strict )

# With the spatial correlation
chan, corr = quadriga_lib.channel.cdl( ..., return_corr=True )
```

### Inputs:
- **`tx_array`** — Tx antenna array, the BS (the departure side of the tables), arrayant dict, keys in
  [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna), `n_tx` ports
- **`rx_array`** — Rx antenna array, the UT (the arrival side), arrayant dict, `n_rx` ports
- **`model`** — `"CDL-A"` to `"CDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-CDL-A"` to `"NTN-CDL-D"` of
  TR 38.811 (C and D have a LOS path)
- **`center_freq`** — Carrier frequency in Hz, > 0; the TR models are meant for 0.5 to 100 GHz (not checked) with a
  bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0, default 100 ns; K-factor in dB, the LOS power over
  the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model value (CDL-D 8.98, CDL-E
  9.27, NTN-CDL-C 10.0, NTN-CDL-D 7.0 dB); -inf removes the LOS path (not with `normalize=False`), inf leaves only the
  LOS path; nan or missing: default; default: None
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `None` = one snapshot;
  default: None
- **`tx_velocity`**, **`rx_velocity`** — Velocity of each end in m/s, 3 values; the Doppler shift of a ray is positive
  when the end moves along its departure (Tx) or arrival (Rx) direction; default: None (0)
- **`tx_orientation`**, **`rx_orientation`** — Euler angles (bank, tilt, heading) of the arrays in rad, 3 values;
  default: None (0)
- **`spread_deg`** — Cluster angular spreads `[ASD, ASA, ESD, ESA]` in degrees, >= 0 (Annex A.5): the angles are
  scaled around their mean to reach them; a spread the model cannot reach raises; nan or missing: not scaled;
  default: None
- **`mean_deg`** — Cluster mean angles `[AOD, AOA, EOD, EOA]` in degrees (eq. 7.7-5); a mean without a spread shifts the
  angles; nan or missing: the model mean; NTN models: the EOD entry is minus the satellite elevation (Notes); default:
  None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their power,
  both limits included (our reading of the brick-wall window of 7.7.1); default: None (none)
- **`uplink`** — Return the uplink (Notes); all inputs still describe the downlink; default: `False`
- **`normalize`** — `True`: the path powers sum to 1, LOS included; `False`: the table powers after the K-factor, also
  after the window; default: `True`
- **`keep_los`** — Keep the LOS direction while scaling the angles (eq. 7.7-6); models with a LOS path, not with
  `mean_deg` (NTN models: except its EOD entry); default: `False`
- **`scale_rays`** — Scale the cluster widths (c_ASD, c_ASA, c_ZSD, c_ZSA) by the same factors as the angles;
  `False`: the widths of the table, as in eq. 7.7-5; default: `False`
- **`return_corr`** — Also compute and return `corr` (Notes); default: `False`
- **`stack`** — Snapshot layout of the channels as in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`chan`** — One channel dict per realisation, a list of `n_drop`, keys in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel), named `"CDL-A_0"`,
  `"CDL-A_1"`, …:
  - `coeff` and `delay` lists of `n_snap` arrays `(n_rx, n_tx, n_path)` (one array with `stack`; uplink
    `(n_tx, n_rx, n_path)`, with `n_tx` and `n_rx` still the ports of `tx_array` and `rx_array`); the TR has one
    delay per cluster, here the delay of a path is the mean over its rays for each port pair and includes the travel
    time across the arrays, so it can be slightly negative
  - `path_gain` `(n_path,)` per snapshot: the path powers of the scaled table; `path_angles` `(n_path, 4)` per
    snapshot: its cluster angles in rad, in the channel order `[AOD, EOD, AOA, EOA]`; elevations are not folded and
    can exceed ±90 degrees
  - `tx_pos`, `rx_pos` `(3, n_snap)`: virtual positions that start at the origin and move with the velocities; the
    orientations `(3, n_snap)` and `center_freq`
- **`corr`** — With `return_corr`: the spatial correlation of each path between the arrays (Notes), complex
  `(n_pair, n_pair, n_path)`, `n_pair = n_rx · n_tx`: R(a, b) = E[h_a · conj(h_b)] over the path power, for the port
  pairs a = `i_rx + n_rx · i_tx` (0-based, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`) of the
  downlink, also with `uplink`; the input `corr` of [channel.tdl](#channel.tdl)

### Example:
```python
import numpy as np
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", 10.0, center_freq=3.5e9, panel=[4, 4], pol=[3, 1] )
ut = qd.arrayant.generate_antenna( "xpol" )
# CDL-C, 300 ns, 100 realisations over 10 ms, UT at 10 m/s
chan = qd.channel.cdl( bs, ut, "CDL-C", 3.5e9, n_drop=100, seed=1, ds_kf=300e-9, time_grid=[10e-3, 1e-3],
                       rx_velocity=[10, 0, 0] )
# CDL-D with K = 12 dB and an ASD of 5 degrees, LOS direction kept
chan = qd.channel.cdl( bs, ut, "CDL-D", 3.5e9, ds_kf=[100e-9, 12], spread_deg=[5], keep_los=True )
angles = chan[0]["path_angles"][0]                     # (n_path, 4), [AOD, EOD, AOA, EOA] in rad
# NTN-CDL-C seen at a satellite elevation of 70 degrees instead of the 50 degrees of the table
chan = qd.channel.cdl( bs, ut, "NTN-CDL-C", 3.5e9, ds_kf=50e-9, mean_deg=[np.nan, np.nan, -70] )
# TDL-C with the spatial correlation of CDL-C between these arrays (32 x 2 ports)
_, R = qd.channel.cdl( bs, ut, "CDL-C", 3.5e9, ds_kf=300e-9, return_corr=True )
chan = qd.channel.tdl( "TDL-C", 32, 2, ds_kf=300e-9, time_grid=[1, 1e-3], max_doppler=10, corr=R )
```

### Notes:
- **Rays** (7.7.1 steps 1 to 4): a fading row has 20 rays of equal power at the offsets of Table 7.5-3 times the
  cluster widths, without sub-clusters. The LOS path is one ray without a random phase, so it is the same in all
  realisations. Rays continue over the poles: an elevation beyond 90 degrees is the same direction on the other side
- **K-factor**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last CDL-D delay is 416 µs.
  [calc_rician_k_factor](channel-data-and-processing.md#calc_rician_k_factor) counts all power at the LOS delay as LOS, also the fading row at delay 0 of CDL-D and CDL-E,
  and needs the distance of the ends, which the virtual positions do not have
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift), with the ends
  swapped in all members. Keep the BS as `tx_array` and set `uplink`; swapping the arrays instead also swaps the angles
  of the model, which is not the reciprocal channel
- **NTN** (TR 38.811 clause 6.9.1): the NTN-CDL tables hold a satellite elevation α of 50 degrees: all departures at
  AOD 0 and EOD -50 degrees, without a departure spread, so an ASD or ESD in `spread_deg` other than 0 throws. The EOD
  entry of `mean_deg` is -α, with 0 < α <= 90 degrees: all departure elevations become -α (eq. 6.9-1), and all arrival
  elevations, the LOS included, move by α - 50 degrees after the other steps (eq. 6.9-2). For example, at 70 degrees all
  EOD are -70 degrees and the arrivals 20 degrees higher; without a ZSA request, or with `keep_los`, the LOS arrives at
  70 degrees. A given EOA mean is the final mean, without the shift (eq. 6.9-2 read literally would subtract
  α - 50 degrees from it too). TR 38.811 mirrors a ZOA beyond 180 degrees (360 degrees - ZOA); here the rays continue
  over the pole as for TR 38.901; e.g. above about 73 degrees satellite elevation, the cluster-2 arrivals of NTN-CDL-A
  pass the zenith (ZOA < 0), which the TR 38.811 rule does not cover. DS, ASA, ZSA and K for a band, scenario and
  elevation come from TR 38.811 clause 6.7.2; a moving satellite gives its Doppler shift through `tx_velocity`, e.g.
  [v_sat · R / (R + h), 0, 0] for the value of TR 38.811 clause 6.9.2 (Notes of [channel.tdl](#channel.tdl))
- **Spatial correlation** `corr`: the exact mean of h · h^H / P over the random coupling and phases of the rays: for
  each pair of polarisations, the Kronecker product of the Tx and the Rx port covariances over the ray directions of
  the cluster, the cross-polar pairs weighted by 1 / XPR. The diagonal holds the array gains, so it is not 1 in
  general. The LOS slice is vec(l) · vec(l)^H, with l the LOS coefficients of the first snapshot over the square root
  of the LOS power. `corr` does not depend on `n_drop`, `seed`, `time_grid` or the velocities and needs
  n_pair² · n_path · 16 bytes, e.g. 25 MB for 64 x 4 ports and CDL-C
- **CDL to TDL**: [channel.tdl](#channel.tdl) with the TDL of the same letter and the same `ds_kf` and `window` takes
  `corr` as it is (Example). Its paths then have the spatial covariance of the CDL model with these arrays, but the classical
  Doppler spectrum instead of that of the cluster directions, and one delay per path. For a model with a LOS path,
  also pass l of a downlink call as `los_matrix`, `l = chan[0]["coeff"][0][:, :, 0] / np.sqrt(chan[0]["path_gain"][0][0])`;
  without it, the LOS path lacks the array gains and the K-factor of the port pairs is wrong. For a fixed profile,
  pass the mean of the fading slices weighted by their path powers, e.g. for TDLA30 from CDL-A:
  `p = chan[0]["path_gain"][0]; R1 = (corr * p).sum(axis=2) / p.sum()` (from a model with a LOS path: without its
  first slice)

### See also:
- [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel) (the keys of the channels)
- [freq_response](channel-data-and-processing.md#freq_response) (frequency response of the channels at given subcarriers)
- [channel.tdl](#channel.tdl) (the TDL models without antenna arrays)
- [channel.tr38901](#channel.tr38901) (channels of the TR 38.901 scenarios with a network layout)
- [channel.reverse](channel-data-and-processing.md#channel.reverse) (the uplink)

---
<a id="channel.ieee_indoor"></a>
## channel.ieee_indoor
Generate indoor MIMO channels of the IEEE TGn, TGac, TGah and TGax models

Also in: [C++](../cpp/channel-generators.md#get_channels_ieee_indoor) · [MATLAB](../mex/channel-generators.md#get_channels_ieee_indoor)

- Channels of the IEEE 802.11 indoor models A to F (TGn), with the TGac extensions (several users with offset angles,
  tap interpolation for shorter tap spacings), the floor loss of TGah below 1 GHz and the floor and wall loss of TGax
  above; one channel per user
- 2D model: azimuth angles only and motion in the horizontal plane; [channel.planar](#channel.planar) computes the coefficients with
  the AP and station arrays
- Static channels (`observation_time = 0`, one snapshot) or time-evolving channels with the Doppler shifts of the
  station and the environment

### Usage:
```python
chan = quadriga_lib.channel.ieee_indoor( ap_array, sta_array, channel_type, center_freq, *, \
    tap_spacing, n_users, observation_time, update_interval, speed_station_kmh, speed_env_kmh, \
    dist, n_floors, uplink, offset_angles_deg, n_subpath, doppler_effect, seed, \
    kf_dB, xpr_nlos_dB, sf_std_los_dB, sf_std_nlos_dB, dist_breakpoint, n_walls, wall_loss_dB, stack, strict )
```

### Inputs:
- **`ap_array`**, **`sta_array`** — AP and station array, arrayant dict, keys in [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna); `n_ap` and
  `n_sta` ports
- **`channel_type`** — Model: `"A"`, `"B"`, `"C"`, `"D"`, `"E"` or `"F"`
- **`center_freq`** — Carrier frequency in Hz, finite, above 100 MHz; default: 5.25e9
- **`tap_spacing`** — Tap spacing in s, 10 ns divided by a power of 2; default: 10e-9
- **`n_users`** — Number of users, >= 1; default: 1
- **`observation_time`** — Observation time in s, finite, >= 0; 0: one snapshot; default: 0.0
- **`update_interval`** — Time between snapshots in s, finite, > 0; default: 1e-3
- **`speed_station_kmh`** — Station speed in km/h, finite; default: 0.0
- **`speed_env_kmh`** — Speed of the environment in km/h, finite; TGn 1.2, TGac 0.089; default: 1.2
- **`dist`** — Horizontal AP-station distance in m per user, finite, > 0; one value for all users or `(n_users,)`;
  default: `None` (4.99 m)
- **`n_floors`** — Floors between AP and station per user, integers 0 to 4; one value or `(n_users,)`; default: `None`
  (0)
- **`uplink`** — Return the uplink, with the station as Tx; default: `False`
- **`offset_angles_deg`** — Offset angles in degrees per user, finite; rows: AoD LOS, AoD NLOS, AoA LOS, AoA NLOS;
  `(4, n_users)`; default: `None` (0 for one user, the pseudo-random offsets of TGac for several)
- **`n_subpath`** — Sub-paths per tap, >= 1; default: 20
- **`doppler_effect`** — Special Doppler (Notes): the mains frequency in Hz for models D and E, the vehicle speed in
  km/h for model F; finite, >= 0; 0 disables it; default: 50.0
- **`seed`** — Seed of the random numbers; -1: the system random device; other values give the same channels on all
  platforms; default: -1
- **`kf_dB`** — Ricean K-factor of the first tap in dB; -inf and inf allowed; default: `nan` (model default, Notes)
- **`xpr_nlos_dB`** — Cross-polarization ratio of the NLOS paths in dB; inf: no cross-polar power, -inf: only
  cross-polar power; default: `nan` (model default)
- **`sf_std_los_dB`**, **`sf_std_nlos_dB`** — Standard deviation of the shadow fading in dB below and above the
  breakpoint distance, finite, >= 0; default: `nan` (model default)
- **`dist_breakpoint`** — Breakpoint distance in m, finite, > 0; default: `nan` (model default)
- **`n_walls`** — Walls between AP and station per user (TGax), integers; one value or `(n_users,)`; default: `None`
  (0)
- **`wall_loss_dB`** — Loss of one wall in dB, finite; TGax: 5 or 7; default: 5.0
- **`stack`** — Snapshot layout of the channels as in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Output:
- **`chan`** — Channels, list of `n_users` dicts, keys in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel): `name` (`"user_<i>"`), `center_freq`,
  `initial_position`, the positions and orientations (station positions `(3, n_snap)`), `coeff` and `delay`
  `(n_rx, n_tx, n_path)` per snapshot (downlink `(n_sta, n_ap, n_path)`) and `path_gain` `(n_path,)` per snapshot: the
  path powers without antennas, with path loss and shadow fading, whose mean over the snapshots is the power of the
  model

### Notes:
- **Model defaults** (`NaN` in the override inputs), with the LOS shadow fading 3 dB and the NLOS XPR 3.01 dB (linear 2)
  for all models; below 1 GHz (TGah) both shadow fading values are 1 dB lower:

  | Model | A | B | C | D | E | F |
  | --- | --- | --- | --- | --- | --- | --- |
  | KF in dB (linear) | 0 (1) | 0 (1) | 0 (1) | 3.01 (2) | 6.02 (4) | 6.02 (4) |
  | Breakpoint distance in m | 5 | 5 | 5 | 10 | 20 | 30 |
  | NLOS shadow fading in dB | 4 | 4 | 5 | 5 | 6 | 6 |

- **LOS**: a user has a LOS path below the breakpoint distance on the floor of the AP, and when `kf_dB` is given;
  the KF splits the power of the first tap between the LOS path and the first NLOS cluster; a path left with
  practically no power (`kf_dB` beyond about ±130 to ±140 dB, depending on the model, e.g. -inf: the LOS path) is not
  returned
- **Paths**: one per tap of the model tables with non-zero power, plus the LOS path; each tap sums `n_subpath` sub-paths
  with Laplacian angular spreads. Below 10 ns `tap_spacing`, the taps are interpolated (TGac)
- **Path loss** in dB at the distance $d$ = `dist`: $20 \lg(4\pi f_c / c) + 20 \lg d$ below the breakpoint distance
  $d_\mathrm{BP}$, $20 \lg(4\pi f_c / c) + 20 \lg d_\mathrm{BP} + 35 \lg(d / d_\mathrm{BP})$ beyond, plus the floor
  loss (TGah below 1 GHz, TGax above) and `n_walls` times `wall_loss_dB`. The shadow fading uses the LOS value below
  the breakpoint, else the NLOS value; below 1 GHz on another floor, the TGah floor values replace it
- **Geometry**: the AP at the origin, the station at the distance `dist` in the direction of the AoD LOS offset and
  3 m higher per floor; floors add loss but no delay. The delays are relative to the LOS delay
- **Time evolution**: `1 + floor(observation_time / update_interval)` snapshots, `update_interval` apart; each sub-path
  turns by $e^{j 2\pi f_D t}$ with the Doppler shift $f_D$ of the station speed plus a random environment Doppler
  (bell-shaped spectrum, TGn). The station moves along its heading, toward the AP for an AoA LOS offset of 0; moving
  toward the AP or a scatterer gives a positive $f_D$, as [channel.spherical](#channel.spherical) along the returned station
  positions
- **Special Doppler** (`doppler_effect` > 0): models D and E modulate three taps with fluorescent light at the
  harmonics of the mains frequency, model F adds the reflection of a moving vehicle to one tap (TGn)
- **Uplink**: the coefficients and delays are the transposed downlink ones (reciprocal channel, no conjugation, the same
  Doppler shift); the positions and orientations are swapped, the station is the Tx

### See also:
- [channel.planar](#channel.planar) (computes the coefficients)
- [hdf5_write_channel](channel-data-and-processing.md#hdf5_write_channel) (store the channels)
- [channel.cdl](#channel.cdl) (the CDL link-level models of 3GPP TR 38.901 and TR 38.811)
- [channel.tdl](#channel.tdl) (the TDL link-level models of 3GPP TR 38.901 and TR 38.811 and the TS test profiles)
- [IEEE 802.11-03/940r4 - TGn Channel Models](https://mentor.ieee.org/802.11/dcn/03/11-03-0940-04-000n-tgn-channel-models.doc)
- [IEEE 802.11-09/0308r12 - TGac Channel Model Addendum](https://mentor.ieee.org/802.11/dcn/09/11-09-0308-12-00ac-tgac-channel-model-addendum-document.doc)
- [IEEE 802.11-11/0968r4 - TGah Channel Model](https://mentor.ieee.org/802.11/dcn/11/11-11-0968-04-00ah-channel-model-text.docx)
- [IEEE 802.11-14/0882r4 - IEEE 802.11ax Channel Model](https://mentor.ieee.org/802.11/dcn/14/11-14-0882-04-00ax-tgax-channel-model-document.docx)
- [S. Jaeckel; "A modern C++ framework for the IEEE indoor channel models"; IEEE 802.11-25/2318r0; Tech. Rep., 2025](http://quadriga-lib.org/publications/11-25-2318-00-0ucm-a-modern-cpp-framework-for-the-ieee-indoor-channel-models.pdf)

---
<a id="channel.irs"></a>
## channel.irs
Calculate MIMO channel coefficients and delays for paths over an intelligent reflecting surface

Also in: [C++](../cpp/channel-generators.md#get_channels_irs) · [MATLAB](../mex/channel-generators.md#get_channels_irs)

- Paths of one link over an intelligent reflecting surface (IRS) with `n_irs` elements: segment 1 from the Tx to the
  IRS and segment 2 from the IRS to the Rx, each computed by [channel.spherical](#channel.spherical) with the IRS elements as Rx and Tx
  elements; each output path combines one path of each segment
- Each IRS element $k$ reflects once with its weight $w_k$, column `i_irs` of the IRS port weights (a codebook entry):
  per path pair, $\mathbf{H} = \mathbf{B} \, \mathrm{diag}(\mathbf{w}) \, \mathbf{A}$ with the element channels
  $\mathbf{A}$ of segment 1 `(n_irs, n_tx)` and $\mathbf{B}$ of segment 2 `(n_rx, n_irs)`
- The delay of a pair is the sum of its segment delays, each the $|w_k|^2$-weighted mean over the IRS elements; the
  departure angles come from segment 1, the arrival angles from segment 2, as $|w_k|^2$-weighted mean directions
- Kept are the path pairs whose strongest coefficient has a power above `threshold_dB`, or those set in `active_path`;
  the pair of segment-1 path $i_1$ and segment-2 path $i_2$ has the index $i_1 n_{\mathrm{path},2} + i_2$ in
  `active_path` and `active_path_out`, and the output keeps this order
- The outputs come in another order than in C++: `active_path_out` comes before the angles, which only `angles=True`
  returns

### Usage:
```python
coeff, delay, active_path_out = quadriga_lib.channel.irs( tx_array, rx_array, irs_array, \
    tx_pos, tx_orientation, rx_pos, rx_orientation, irs_pos, irs_orientation, \
    fbs_pos_1, lbs_pos_1, path_gain_1, path_length_1, polmat_1, \
    fbs_pos_2, lbs_pos_2, path_gain_2, path_length_2, polmat_2, center_freq, \
    *, i_irs, threshold_dB, use_absolute_delays, angles, irs_array_2, active_path, use_kernel, strict )

# Departure and arrival angles as well
coeff, delay, active_path_out, aod, eod, aoa, eoa = quadriga_lib.channel.irs( ..., angles=True )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, arrayant dict, keys in [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna); `n_tx` and `n_rx` ports
- **`irs_array`** — IRS array with `n_irs` elements, arrayant dict, valid, with port weights `(n_irs, n_codebook)` that
  hold the reflection weights; its patterns serve both segments unless `irs_array_2` is given
- **`tx_pos`**, **`rx_pos`**, **`irs_pos`** — Tx, Rx and IRS position in m, finite; `(3,)`
- **`tx_orientation`**, **`rx_orientation`**, **`irs_orientation`** — Orientations, Euler angles (bank, tilt, heading)
  in rad, finite; `(3,)`
- **`fbs_pos_1`**, **`lbs_pos_1`** — First- and last-bounce scatterer positions of the segment-1 paths in m;
  `(3, n_path_1)`
- **`path_gain_1`** — Path gains of segment 1, linear power; `(n_path_1,)`
- **`path_length_1`** — Path lengths of segment 1 in m between the Tx and IRS phase centres, as in
  [channel.spherical](#channel.spherical); `(n_path_1,)`
- **`polmat_1`** — Jones matrices of segment 1, the IRS receiving (section description); `(8, n_path_1)`
- **`fbs_pos_2`**, **`lbs_pos_2`**, **`path_gain_2`**, **`path_length_2`**, **`polmat_2`** — The same for segment 2
  from the IRS to the Rx, the IRS transmitting; `n_path_2` paths
- **`center_freq`** — Center frequency in Hz, finite and >= 0; 0 gives the coefficients at f = 0, as in
  [channel.spherical](#channel.spherical); default: 0.0
- **`i_irs`** — Codebook entry, 0-based column of the IRS port weights, below `n_codebook`; default: 0
- **`threshold_dB`** — Minimum power in dB of the strongest coefficient of a kept path pair; not used with
  `active_path`; default: -140.0
- **`use_absolute_delays`** — Keep the delay of the direct Tx-Rx distance in all delays; `False`: delays relative to it
  (Notes); default: `False`
- **`angles`** — Also return the angles; default: `False`
- **`irs_array_2`** — Patterns of the IRS for segment 2 (asymmetric IRS), arrayant dict, valid, `n_irs` elements; its
  port weights and element positions are not used; default: `None` (`irs_array`)
- **`active_path`** — Path pairs to keep, replacing `threshold_dB`; bool or numeric (nonzero = keep);
  `(n_path_1 * n_path_2,)`; default: `None` (`threshold_dB`)
- **`use_kernel`** — Kernel of both segments, as in [channel.spherical](#channel.spherical); `int`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_path_irs)` with the number of kept path pairs `n_path_irs`
- **`delay`** — Delays in s; `(n_rx, n_tx, n_path_irs)`
- **`active_path_out`** — Kept path pairs, for `active_path` of a later call; bool; `(n_path_1 * n_path_2,)`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Azimuth and elevation of departure and arrival in rad, GCS;
  `(n_rx, n_tx, n_path_irs)`; only with `angles=True`

### Notes:
- **IRS port weights**: an `irs_array` without `port_weights` raises here, unlike in the other
  functions, where they mean identity; the IRS elements are not combined into ports
- **Segments**: path lengths, LOS paths and the per-element geometry as in [channel.spherical](#channel.spherical); a segment without
  paths (all its path inputs empty) gives the outputs `(n_rx, n_tx, 0)`
- **Relative delays**: the delay of the direct Tx-Rx distance (not via the IRS) is subtracted; delays can be slightly
  negative when the IRS is close to the Tx-Rx line

### See also:
- [generate_irs](antennas-transducers-and-patterns.md#generate_irs) (IRS array with a codebook)
- [channel.spherical](#channel.spherical) (the channel of each segment)

---
<a id="channel.multifreq"></a>
## channel.multifreq
Calculate MIMO channel coefficients and delays for spherical wave propagation at several frequencies

Also in: [C++](../cpp/channel-generators.md#get_channels_multifreq) · [MATLAB](../mex/channel-generators.md#get_channels_multifreq)

- As [channel.spherical](#channel.spherical), at the output frequencies `freq_new`, with multi-frequency arrays (frequency-dependent
  patterns and port weights), path gains and Jones matrices; for radio waves and, with `propagation_speed` = 343 m/s
  and scalar `polmat`, for sound
- The geometry (element-pair path lengths, angles, LOS path) is computed once; at each output frequency, the patterns
  and port weights of the arrays and `path_gain` and `polmat` are interpolated between their two neighbouring entries
- The coefficients follow the formula of [channel.spherical](#channel.spherical) with $f_c$ = `freq_new[k]` and $c$ =
  `propagation_speed`; the frequency is the last axis of the outputs, a multi-frequency channel

### Usage:
```python
coeff, delay = quadriga_lib.channel.multifreq( tx_array, rx_array, tx_pos, tx_orientation, rx_pos, \
    rx_orientation, fbs_pos, lbs_pos, path_gain, path_length, polmat, freq, freq_new, *, \
    use_absolute_delays, add_fake_los_path, propagation_speed, use_kernel, strict )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx multi-frequency array, arrayant dict, keys in [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna): 4D
  patterns with the frequency on the last axis and `center_freq` `(n,)`, or 3D patterns for one frequency; port
  weights 2D (all frequencies) or 3D `(n_elements, n_ports, n)`; frequencies in any order; `n_tx` and `n_rx` ports
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `(3,)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; `(3,)`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`
- **`path_gain`** — Path gains at the frequencies `freq`, linear power; `(n_path, n_freq)`
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres, as in [channel.spherical](#channel.spherical); `(n_path,)`
- **`polmat`** — Jones matrices at the frequencies `freq` (section description): `(8, n_path, n_freq)`, or
  `(2, n_path, n_freq)` for a scalar coefficient (real and imaginary part, sound)
- **`freq`** — Sample frequencies of `path_gain` and `polmat` in Hz, in any order; `(n_freq,)`, at least one
- **`freq_new`** — Output frequencies in Hz; `(n_freq_new,)`, at least one
- **`use_absolute_delays`** — Keep the delay of the Tx-Rx distance in all delays; `False`: delays relative to it;
  default: `False`
- **`add_fake_los_path`** — Put the LOS path into an added slot 0, with zero power if there is none; default: `False`
- **`propagation_speed`** — Wave speed in m/s, > 0; default: 299792458.0
- **`use_kernel`** — Kernel of the antenna interpolation: 0 = auto (GENERIC in this version), 1 = GENERIC, 2 = AVX2
  (single-precision arithmetic; raises if unavailable); `int`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out, n_freq_new)`, `n_out = n_path`, or `n_path + 1` with
  `add_fake_los_path`
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out, n_freq_new)`

### Notes:
- **Interpolation**: `path_gain` linear; patterns, port weights and `polmat` per complex value, the amplitude linear and
  the phase along the shorter arc (linear for nearly opposite phases); constant outside the range of each grid
- **Scalar `polmat`**: only the $F_\theta$ patterns are used,
  $a_l = \sqrt{g_l} \, F_{\theta,r} \, m_l \, F_{\theta,t} \, e^{-j 2\pi f d / c}$ with the complex scalar $m_l$
- **Paths**: NLOS path length, LOS path, `add_fake_los_path` and 0 paths as in [channel.spherical](#channel.spherical)
- **Relative delays**: negative delays as in [channel.spherical](#channel.spherical), with $c$ = `propagation_speed`; for sound, this
  affects practically every array, so use absolute delays for [quantize_delays](channel-data-and-processing.md#quantize_delays)
- **Delay phase**: the coefficients carry the phase of the absolute path length also with relative delays;
  [freq_response_mf](channel-data-and-processing.md#freq_response_mf) with `remove_delay_phase = True` therefore needs `use_absolute_delays = True`

### See also:
- [channel.spherical](#channel.spherical) (one frequency)
- [freq_response_mf](channel-data-and-processing.md#freq_response_mf) (frequency response of a multi-frequency channel)
- [join_arrays](antennas-transducers-and-patterns.md#join_arrays) (multi-frequency arrays)
- [generate_speaker](antennas-transducers-and-patterns.md#generate_speaker) (loudspeaker arrays)

---
<a id="channel.planar"></a>
## channel.planar
Calculate MIMO channel coefficients and delays for planar wave propagation

Also in: [C++](../cpp/channel-generators.md#get_channels_planar) · [MATLAB](../mex/channel-generators.md#get_channels_planar)

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; a path is given by its
  departure and arrival angles, which all elements of an array share (planar wavefronts)
- Path $l$ of the element pair $(t, r)$ has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \quad \tau_l = d / c, \quad d = \ell_l + d_t + d_r$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  at the path angles, the path length $\ell_l$ between the phase centres (used as given), the distances $d_t$, $d_r$ of
  the elements from the wavefront planes through the phase centres (negative for elements closer to the other end of the
  path), the center frequency $f_c$ and the speed of light $c$; the port weights then combine the elements into ports
- The positions enter only through the Tx-Rx distance (relative delays, LOS path)
- Vector form: with lists of arrays as path inputs, one per snapshot, the outputs are lists; the snapshots are computed
  in parallel
- Path data of several frequencies: `path_gain`, `polmat` and `center_freq` may hold `n_freq` frequencies, of which
  `i_freq` selects one (Python only, since the C++ function takes the data of one frequency)

### Usage:
```python
coeff, delay, rx_Doppler = quadriga_lib.channel.planar( tx_array, rx_array, tx_pos, tx_orientation, rx_pos, \
    rx_orientation, aod, eod, aoa, eoa, path_gain, path_length, polmat, center_freq, *, \
    use_absolute_delays, add_fake_los_path, use_kernel, i_freq, strict )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, arrayant dict with 3D patterns, keys in [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna);
  `n_tx` and `n_rx` ports; a 4D (multi-frequency) dict raises `ValueError` (use [channel.multifreq](#channel.multifreq))
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `(3,)`; vector form: `(3,)` or `(3, 1)` (all
  snapshots) or `(3, n_snap)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; shapes as `tx_pos`
- **`aod`**, **`eod`** — Azimuth and elevation of departure in rad, GCS; `(n_path,)`; vector form: lists with `n_snap`
  entries
- **`aoa`**, **`eoa`** — Azimuth and elevation of arrival in rad, GCS (the direction from the Rx toward the incoming
  path); `(n_path,)`; vector form: lists
- **`path_gain`** — Path gains, linear power; `(n_path,)` or `(n_path, n_freq)`; vector form: list
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres; `(n_path,)`; vector form: list
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section description); `(8, n_path)` or
  `(8, n_path, n_freq)`; vector form: list
- **`center_freq`** — Center frequency in Hz, finite and >= 0, `(n_freq,)`; 0 or `None` gives the coefficients at f = 0
  (Notes); default: `None`
- **`use_absolute_delays`** — Keep the delay of the Tx-Rx distance in all delays; `False`: delays relative to it
  (Notes); default: `False`
- **`add_fake_los_path`** — Put the LOS path into an added slot 0, with zero power if there is none (Notes); default:
  `False`
- **`use_kernel`** — Kernel of the antenna interpolation: 0 = auto (GENERIC in this version), 1 = GENERIC, 2 = AVX2
  (single-precision arithmetic; raises if unavailable); `int`; default: 0
- **`i_freq`** — 0-based frequency index into `path_gain`, `polmat` and `center_freq`, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out)` with `n_out = n_path`, or `n_path + 1` with
  `add_fake_los_path`; vector form: lists of `n_snap` such arrays, as all outputs
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out)`
- **`rx_Doppler`** — Doppler weight of each path for an Rx moving along its local x-axis: the cosine of the angle
  between this axis and the arrival direction; the Doppler shift at the speed $v$ is $v f_c / c$ times this weight,
  positive when the Rx moves toward the incoming path; `(n_out,)`

### Notes:
- **LOS path** (only with `add_fake_los_path`): the strongest path whose `path_length` is within 0.1 mm of the Tx-Rx
  distance; the angles are not checked
- **`add_fake_los_path`**: slot 0 holds the LOS path, with zero power (and `rx_Doppler` 0) if there is none; a LOS path
  among the inputs moves to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths
  keep their order
- **0 paths** (all path inputs empty): outputs `(n_rx, n_tx, 0)`, or only the zero-power LOS path with
  `add_fake_los_path`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays; element pairs can then get
  negative delays, as in [channel.spherical](#channel.spherical)
- **`center_freq = 0`**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays of a port pair are means over its element pairs, weighted by the port-weight powers
- **Errors and threads**: as in [channel.spherical](#channel.spherical)

### See also:
- [channel.spherical](#channel.spherical) (paths given by scatterers, spherical wavefronts)
- [channel.ieee_indoor](#channel.ieee_indoor) (IEEE indoor channels, computed with this function)
- [freq_response](channel-data-and-processing.md#freq_response) (frequency response of the coefficients)
- [quantize_delays](channel-data-and-processing.md#quantize_delays) (delays on a tap grid)

---
<a id="channel.spatial_correlation"></a>
## channel.spatial_correlation
MIMO correlation matrix of TS 36.101 and TS 38.101-4 for the TDL models

Also in: [C++](../cpp/channel-generators.md#spatial_correlation) · [MATLAB](../mex/channel-generators.md#spatial_correlation)

- The spatial correlation matrix R_spat of the 3GPP test specifications (TS 36.101 and TS 38.101-4, Annex B) for
  uniform linear and cross-polarised panel arrays at the BS and the UT, as input `corr` of [channel.tdl](#channel.tdl)
  (TR 38.901 clause 7.7.5.2); the matrices of real arrays come from the output `corr` of [channel.cdl](#channel.cdl)
- Ports of each end in the order of the [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna) panels: the polarisation varies fastest, then the row
  (`M_P`), then the column (`N_P`). A port pair has the 0-based index `i_ut + n_ut · i_bs`, the order of a downlink
  `coeff` slice (`i_rx + n_rx · i_tx`, column-major: `coeff[0][:, :, n].reshape(-1, order="F")`). The TS number
  the antennas with the polarisation slowest and, in 2D arrays, the column fastest, so their printed matrices list the
  pairs in another order
- For the pairs of the BS port (p, m, n) and the UT port (q, k, l), and of (p', m', n') and (q', k', l'), with M, N, K
  and L rows and columns at the BS and the UT:
  $R = \alpha_V^{((m-m')/(M-1))^2} \alpha_H^{((n-n')/(N-1))^2} \beta_V^{((k-k')/(K-1))^2} \beta_H^{((l-l')/(L-1))^2} g$,
  with a factor 1 for a dimension of size 1; g = 0 for q ≠ q', g = 1 for q = q' and p = p', otherwise g = −γ for the
  first and +γ for the second UT polarisation
- The matrix describes the downlink (the BS is the Tx). The `uplink` of [channel.tdl](#channel.tdl) reverses the finished
  channel, whose pairs then have the index `i_bs + n_bs · i_ut`; this gives the uplink matrices of TS 36.104 and
  TS 38.104 with the pairs reordered

### Usage:
```python
R = quadriga_lib.channel.spatial_correlation( bs_ports, ut_ports, *, alpha, beta, gamma )
```

### Inputs:
- **`bs_ports`** — BS ports `[M_P, N_P, P]`: per column (vertical), per row (horizontal), and the number of
  polarisations, 1 or 2 (not the `pol` code of [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna)); missing or zero entries are 1; (N1, N2, P) in
  the TS; at most 4096 port pairs together with `ut_ports`
- **`ut_ports`** — UT ports `[M_P, N_P, P]`, as `bs_ports`
- **`alpha`** — BS correlation `[vertical, horizontal]` (α1 and α2 in the TS), in [0, 1]; one value
  for both; default: None (0)
- **`beta`** — UT correlation `[vertical, horizontal]`, in [0, 1]; one value for both; default: None (0)
- **`gamma`** — Cross-polar correlation γ between the two BS polarisations, in [−1, 1]; no effect with one
  BS polarisation; default: 0

### Output:
- **`R`** — Correlation matrix `(n_pair, n_pair)`, `n_pair = n_bs · n_ut`, complex with imaginary part 0

### Example:
```python
import quadriga_lib as qd

# TDLA30-10 with the cross-polarised high correlation, 8 BS and 2 UT ports
R = qd.channel.spatial_correlation( [4, 1, 2], [1, 1, 2], alpha=0.9, beta=0.9, gamma=0.3 )
chan = qd.channel.tdl( "TDLA30", 8, 2, time_grid=[1, 1e-3], max_doppler=10, corr=R )

# Uplink with the medium correlation of TS 38.104, 4 BS ports and 2 UT ports: the inputs describe the downlink
R_ul = qd.channel.spatial_correlation( [4], [2], alpha=0.9, beta=0.3 )
ul = qd.channel.tdl( "TDL-A", 4, 2, corr=R_ul, uplink=True )
```

### Notes:
- **Levels of the TS** (α at the BS, β at the UT):

  | Level | α | β | γ | Arrays, direction | Source |
  | --- | --- | --- | --- | --- | --- |
  | Low | 0 | 0 | | linear, both | TS 36.101, 36.104, 38.101-4, 38.104 |
  | Medium | 0.3 | 0.9 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium | 0.9 | 0.3 | | linear, uplink | TS 36.104, 38.104 |
  | Medium A | 0.3 | 0.3874 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium B | 0.3 | 0.005154 | | linear, downlink | TS 36.101, 38.101-4 |
  | Medium C | 0 | 0.07179 | | linear, downlink | TS 38.101-4 |
  | High | 0.9 | 0.9 | | linear, both | TS 36.101, 36.104, 38.101-4, 38.104 |
  | Medium (TS 36.101: Medium A) | 0.3 | 0.6 | 0.2 | cross-polarised, downlink | TS 36.101, 38.101-4 |
  | High | 0.9 | 0.9 | 0.3 | cross-polarised, downlink | TS 36.101, 38.101-4 |
  | Low | 0 | 0 | 0 | cross-polarised, uplink (the only level) | TS 36.104, 38.104 |
- **Rounding**: the TS print the matrices with 4 digits and regularise some of them as (R + a I) / (1 + a), so that
  they stay positive semidefinite; the values returned here are not rounded and need no regularisation

### See also:
- [channel.tdl](#channel.tdl) (the TDL channels with this correlation)
- [channel.cdl](#channel.cdl) (the correlation of a CDL model between real arrays)
- [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna) (the port order of the panel arrays)

---
<a id="channel.spherical"></a>
## channel.spherical
Calculate MIMO channel coefficients and delays for spherical wave propagation

Also in: [C++](../cpp/channel-generators.md#get_channels_spherical) · [MATLAB](../mex/channel-generators.md#get_channels_spherical)

- Coefficients and delays of one link for each pair of a Tx and an Rx port and each path; every element sees a path
  from its own position (spherical wavefronts), so delays and phases follow the geometry of each element pair
- A path runs from the Tx over its first-bounce scatterer (FBS) and last-bounce scatterer (LBS) to the Rx; the patterns
  of both arrays are interpolated at the departure and arrival angles of each element pair ([interpolate_pattern](antennas-transducers-and-patterns.md#interpolate_pattern))
- Path $l$ of an element pair at the distance $d$ along the path has the coefficient and delay

  $$a_l = \sqrt{g_l} \; \mathbf{F}_r^T \mathbf{M}_l \, \mathbf{F}_t \; e^{-j 2\pi f_c d / c}, \qquad \tau_l = d / c$$

  with the path gain $g_l$, the Jones matrix $\mathbf{M}_l$ (`polmat`), the patterns $\mathbf{F} = (F_\theta, F_\phi)^T$
  of the Rx and Tx element, the center frequency $f_c$ and the speed of light $c$; the port weights then combine the
  elements into ports
- Vector form: with lists of arrays as path inputs, one per snapshot, the outputs are lists; the snapshots are computed
  in parallel
- Path data of several frequencies: `path_gain`, `polmat` and `center_freq` may hold `n_freq` frequencies, of which
  `i_freq` selects one (Python only, since the C++ function takes the data of one frequency)

### Usage:
```python
coeff, delay = quadriga_lib.channel.spherical( tx_array, rx_array, tx_pos, tx_orientation, rx_pos, \
    rx_orientation, fbs_pos, lbs_pos, path_gain, path_length, polmat, center_freq, *, \
    use_absolute_delays, add_fake_los_path, angles, use_kernel, i_freq, strict )

# Departure and arrival angles as well
coeff, delay, aod, eod, aoa, eoa = quadriga_lib.channel.spherical( ..., angles=True )
```

### Inputs:
- **`tx_array`**, **`rx_array`** — Tx and Rx array, arrayant dict with 3D patterns, keys in [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna);
  `n_tx` and `n_rx` ports; a 4D (multi-frequency) dict raises `ValueError` (use [channel.multifreq](#channel.multifreq))
- **`tx_pos`**, **`rx_pos`** — Tx and Rx position in m, finite; `(3,)`; vector form: `(3,)` or `(3, 1)` (all
  snapshots) or `(3, n_snap)`
- **`tx_orientation`**, **`rx_orientation`** — Tx and Rx orientation, Euler angles (bank, tilt, heading) in rad,
  finite; shapes as `tx_pos`
- **`fbs_pos`**, **`lbs_pos`** — First- and last-bounce scatterer positions in m; `(3, n_path)`; vector form: lists with
  `n_snap` entries, as [qrt_file_read](channel-data-and-processing.md#qrt_file_read) returns them
- **`path_gain`** — Path gains, linear power; `(n_path,)` or `(n_path, n_freq)`; vector form: list
- **`path_length`** — Path lengths in m between the Tx and Rx phase centres; a value below the Tx-FBS-LBS-Rx polyline
  (e.g. 0) gives the polyline length (Notes); `(n_path,)`; vector form: list
- **`polmat`** — Jones matrices, real and imaginary parts interleaved (section description); `(8, n_path)` or
  `(8, n_path, n_freq)`; vector form: list
- **`center_freq`** — Center frequency in Hz, finite and >= 0, `(n_freq,)`; 0 or `None` gives the coefficients at f = 0
  (Notes); default: `None`
- **`use_absolute_delays`** — Keep the delay of the Tx-Rx distance in all delays; `False`: delays relative to it
  (Notes); default: `False`
- **`add_fake_los_path`** — Put the LOS path into an added slot 0, with zero power if there is none (Notes); default:
  `False`
- **`angles`** — Also return the angles; `False` saves their memory and, with port weights, the time to compute them for
  the ports; default: `False`
- **`use_kernel`** — Kernel of the antenna interpolation and of the coefficient computation: 0 = auto (GENERIC in this
  version), 1 = GENERIC, 2 = AVX2 (single-precision arithmetic; raises if unavailable); `int`; default: 0
- **`i_freq`** — 0-based frequency index into `path_gain`, `polmat` and `center_freq`, below `n_freq`; default: 0
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`coeff`** — Coefficients, complex; `(n_rx, n_tx, n_out)` with `n_out = n_path`, or `n_path + 1` with
  `add_fake_los_path`; vector form: lists of `n_snap` such arrays, as all outputs
- **`delay`** — Delays in s; `(n_rx, n_tx, n_out)`
- **`aod`**, **`eod`**, **`aoa`**, **`eoa`** — Azimuth and elevation of departure and arrival in rad, GCS;
  `(n_rx, n_tx, n_out)`; only with `angles=True`

### Notes:
- **NLOS path length**: the length between the phase centres is $\max(\ell, d_\mathrm{poly})$ with `path_length`
  $\ell$ and the length $d_\mathrm{poly}$ of the Tx-FBS-LBS-Rx polyline; the excess, e.g. from more than two
  interactions as in [qrt_file_read](channel-data-and-processing.md#qrt_file_read), is added to the FBS-LBS segment
- **LOS path**: the path whose length is closest to the Tx-Rx distance, within 0.1 mm; its element pairs use the
  direct line between the elements instead of the FBS and LBS
- **`add_fake_los_path`**: slot 0 holds the LOS path, with zero power if there is none; a LOS path among the inputs moves
  to slot 0 and leaves a zero-power path in its own slot (input index + 1); the other paths keep their order
- **0 paths** (all path inputs empty): outputs `(n_rx, n_tx, 0)`, or only the zero-power LOS path with
  `add_fake_los_path`
- **Relative delays**: the delay of the Tx-Rx distance is subtracted from all delays. Element pairs closer to each other
  than the phase centres then get negative delays, down to about $-(D_t + D_r) / (2c)$ with the array sizes $D$;
  [quantize_delays](channel-data-and-processing.md#quantize_delays) rejects delays at or below `-tap_spacing / 2`, so large arrays need absolute delays
- **`center_freq = 0`**: the delay phase is 1, the antenna and polarization phases remain; the delays are unchanged
- **Port weights**: the delays and angles of a port pair are means over its element pairs, weighted by the
  port-weight powers (the angles via the mean direction)
- **Errors**: an error in the path data names its snapshot (`Snapshot <i>: `, 0-based, the lowest failing one), also
  without the vector form (`Snapshot 0: `); invalid arrays and `use_kernel` raise without this prefix
- **Threads**: the GIL is released during the computation; the function keeps references to its input arrays, but
  other threads must not write into them meanwhile. List entries that are Fortran-contiguous float64 arrays are read
  without a copy

### See also:
- [channel.planar](#channel.planar) (paths given by angles, planar wavefronts)
- [channel.multifreq](#channel.multifreq) (several frequencies)
- [channel.irs](#channel.irs) (paths over an IRS)
- [qrt_file_read](channel-data-and-processing.md#qrt_file_read) (path data of many snapshots)
- [freq_response](channel-data-and-processing.md#freq_response) (frequency response of the coefficients)
- [quantize_delays](channel-data-and-processing.md#quantize_delays) (delays on a tap grid)

---
<a id="channel.tdl"></a>
## channel.tdl
Generate the channels of a TDL model of TR 38.901 or TR 38.811, or a 3GPP test profile

Also in: [C++](../cpp/channel-generators.md#get_channels_tdl) · [MATLAB](../mex/channel-generators.md#get_channels_tdl)

- The tapped delay line (TDL) models of 3GPP TR 38.901 clause 7.7.2 for link-level simulations: fixed taps with
  delays and powers, without antenna arrays. Each tap is one path with its own fading for every pair of Tx and Rx
  ports; the LOS path of TDL-D and TDL-E is the first one, if it is not removed
- The table is scaled first: K-factor (eq. 7.7.6-1), delays to the RMS delay spread (7.7.3, LOS included), beams
  (spatial filter of 7.7.4), delay window, power normalisation; rows without power are removed. Then the fading of
  each path, port pair and realisation is a sum of waves with the classical Doppler spectrum, optionally correlated
  between the port pairs (7.7.5.2)
- Also the NTN-TDL models of TR 38.811 clause 6.9.2 for satellite links, and the fixed test profiles of TS 38.101-4,
  TS 36.101 and TS 38.101-5 (e.g. TDLA30, EPA, NTN-TDLA100) with their delays and powers as printed

### Usage:
```python
chan = quadriga_lib.channel.tdl( model, n_tx, n_rx, *, center_freq, n_drop, seed, ds_kf, time_grid, max_doppler, \
    doppler_shift, corr, los_matrix, tx_beam_deg, rx_beam_deg, beam_dir_deg, window, n_sin, uplink, normalize, stack )
```

### Inputs:
- **`model`** — `"TDL-A"` to `"TDL-E"` of TR 38.901 (D and E have a LOS path), `"NTN-TDL-A"` to `"NTN-TDL-D"` of
  TR 38.811 (C and D have a LOS path), or a fixed profile (Notes): `"TDLA30"`, `"TDLB100"`, `"TDLC300"`, `"TDLC60"`,
  `"TDLD30"`, `"TDLA10"`, `"TDLD10"` of TS 38.101-4 (TDLD30 and TDLD10 have a LOS path), `"EPA"`, `"EVA"`, `"ETU"` of
  TS 36.101, `"NTN-TDLA100"`, `"NTN-TDLC5"` of TS 38.101-5 (NTN-TDLC5 has a LOS path)
- **`n_tx`**, **`n_rx`** — Number of Tx (BS) and Rx (UT) ports, >= 1; default: 1
- **`center_freq`** — Carrier frequency in Hz, > 0, only stored in the channels; the TR models are meant for 0.5 to
  100 GHz (not checked) with a bandwidth of up to 2 GHz; default: 3.5e9
- **`n_drop`** — Number of independent realisations, >= 1; default: 1
- **`seed`** — Seed of the random numbers, >= 0; realisation i does not depend on `n_drop`; -1 = system random device;
  default: -1
- **`ds_kf`** — `[ds, kf_dB]` or `ds`: RMS delay spread in s, > 0, default 100 ns; K-factor in dB, the LOS power over
  the sum of all fading powers (eq. 7.7.6-2), models with a LOS path only, default the model value (TDL-D 8.98, TDL-E
  9.27, NTN-TDL-C 10.0, NTN-TDL-D 7.0 dB; the K-factors in the notes of the TR tables, e.g. 13.3 dB for TDL-D, describe
  the first tap only); -inf removes the LOS path (not with `normalize=False`), inf leaves only the LOS path; nan or
  missing: default; not for the fixed profiles; default: None
- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T; `dt` defaults to 1 ms; `None` = one snapshot;
  default: None
- **`max_doppler`** — Maximum Doppler shift f_D = v f_c / c in Hz of a UT moving at v, >= 0: the fading paths have
  the classical spectrum within ±f_D, the LOS path the shift 0.7 f_D; 0 = static fading; default: 0
- **`doppler_shift`** — Doppler shift f_s in Hz of all paths, the LOS included, e.g. of a satellite (Notes) or a
  frequency offset; a negative value lowers the frequency; default: 0
- **`corr`** — Spatial correlation of the fading part (Notes), `(n_pair, n_pair)` for all paths or
  `(n_pair, n_pair, n_path)` per path of the returned channel, `n_pair = n_rx · n_tx`, real or complex:
  R(a, b) = E[h_a · conj(h_b)] of the port pairs a = `i_rx + n_rx · i_tx` (0-based, column-major:
  `coeff[0][:, :, n].reshape(-1, order="F")`); finite, Hermitian and positive semidefinite, e.g. from
  [channel.spatial_correlation](#channel.spatial_correlation) or the output `corr` of [channel.cdl](#channel.cdl); the slice of the LOS path is not used and
  may be zero; default: None (independent)
- **`los_matrix`** — LOS coefficients of the port pairs, `(n_rx, n_tx)`, real or complex, finite, models with a LOS
  path only; a magnitude other than 1 changes the K-factor of that pair; default: None (all ones, rank 1)
- **`tx_beam_deg`** — Tx beam (spatial filter of eq. 7.7-3): full widths `[azimuth, elevation]` in degrees, > 0, one
  value for both; at least 360 and 180 degrees set no limit. Rows of the CDL model of the same letter whose cluster
  direction is outside lose their power, edges included; TR models only; default: None (isotropic)
- **`rx_beam_deg`** — Rx beam, as `tx_beam_deg`; default: None
- **`beam_dir_deg`** — Beam directions `[AOD, AOA, EOD, EOA]` in degrees; per end both angles (AOD and EOD, AOA and
  EOA) or neither, only for an end with a beam; nan or missing: the direction of the strongest row; TR models only;
  default: None
- **`window`** — Delay window `[start, end]` in s, 0 <= start <= end: rows with a scaled delay outside lose their
  power, both limits included; default: None (none)
- **`n_sin`** — Number of waves per fading process, >= 1; default: 32
- **`uplink`** — Return the uplink (Notes); all inputs, also `n_tx`, `n_rx`, `corr` and `los_matrix`, still describe
  the downlink; default: `False`
- **`normalize`** — `True`: the path powers sum to 1, LOS included; `False`: the table powers after the K-factor,
  also after the beams and the window; default: `True`
- **`stack`** — Snapshot layout of the channels as in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel); default: `False`

### Output:
- **`chan`** — One channel dict per realisation, a list of `n_drop`, keys in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel), named `"TDL-A_0"`,
  `"TDL-A_1"`, … (`"TDLA30_0"`, … for TDLA30):
  - `coeff` lists of `n_snap` arrays `(n_rx, n_tx, n_path)` (one array with `stack`; uplink `(n_tx, n_rx, n_path)`)
    and `delay` arrays `(1, 1, n_path)`
  - `path_gain` `(n_path,)` per snapshot: the path powers of the scaled table
  - `tx_pos`, `rx_pos` `(3, 1)` (zeros) and `center_freq`; no angles, polarisation or orientations

### Example:
```python
import numpy as np
import quadriga_lib as qd
# TDL-B, 300 ns, 2 x 2 ports, 10 realisations, f_D = 100 Hz over 100 ms
chan = qd.channel.tdl( "TDL-B", 2, 2, n_drop=10, seed=1, ds_kf=300e-9, time_grid=[0.1, 1e-3], max_doppler=100 )
# TDL-D with K = 12 dB and a 60 x 30 degree Tx beam pointing at the strongest row
chan = qd.channel.tdl( "TDL-D", 1, 2, ds_kf=[100e-9, 12], tx_beam_deg=[60, 30] )
# TDLD30 of TS 38.101-4 with its 2 x 2 LOS matrix, f_D = 75 Hz over 100 ms
chan = qd.channel.tdl( "TDLD30", 2, 2, center_freq=28e9, time_grid=[0.1, 1e-3], max_doppler=75,
                       los_matrix=np.array([[1, 1j], [1, -1j]]) )
# NTN-TDL-A at 2 GHz: a LEO satellite at 600 km seen at 50 degrees (Notes) and a UT at 3 km/h (f_D = 5.56 Hz)
chan = qd.channel.tdl( "NTN-TDL-A", 1, 2, center_freq=2e9, ds_kf=50e-9, time_grid=[1e-3, 1e-5], max_doppler=5.56,
                       doppler_shift=29.6e3 )
```

### Notes:
- **Fading** (7.7.2): with N = `n_sin` and the path power P, a fading path of a port pair is
  `sqrt(P / N) · sum_k exp(j (2π f_D t cos(2π (k + u) / N) + φ_k))`, with u in [0, 1) and the phases φ_k
  drawn anew for each path, port pair and realisation, so they are uncorrelated without `corr`; averaged over
  realisations, the autocorrelation is J0(2π f_D τ). The LOS path is `sqrt(P) · los_matrix · exp(j (2π 0.7 f_D t + φ))`, with one random phase φ per
  realisation for all port pairs. Every coefficient is then multiplied by `exp(j 2π f_s t)`
- **Spatial correlation**: with `corr`, the vector of the port pairs of each fading path is multiplied by the
  Hermitian root L of R (L · L^H = R); the LOS path is not changed. A diagonal other than 1 also sets the power
  of the port pairs, e.g. the array gains of a `corr` from [channel.cdl](#channel.cdl). R must be Hermitian within 1e-6 times its
  largest diagonal value; eigenvalues down to -1e-3 times
  that value, e.g. of the TS matrices printed with 4 digits, are set to 0
- **K-factor and beams**: a large K stretches the delays, e.g. at 60 dB and 100 ns the last TDL-D delay is 416 µs.
  Beams act after the K-factor and keep the delays, so K and the delay spread can change. With a low K, the strongest
  row and so the default beam direction can be a fading one (TDL-D below about -4.4 dB, TDL-E below about -6.5 dB).
  Beams together with a `corr` from [channel.cdl](#channel.cdl) count the arrays twice
- **NTN** (TR 38.811 clause 6.9.2): the NTN-TDL tables hold a satellite elevation of 50 degrees; `ds_kf` for a band,
  scenario and elevation comes from TR 38.811 clause 6.7.2. The beams act on the NTN-CDL rows at this elevation; all
  their departures are equal, so a Tx beam keeps all rows or none. The motion of the satellite shifts all paths by
  `doppler_shift` = (v_sat / c) · (R / (R + h)) · cos α · f_c, with the satellite speed v_sat, the speed of light c, the
  earth radius R, the altitude h, the satellite elevation α and the carrier frequency f_c; the formula gives the
  magnitude, positive for an approaching and negative for a receding satellite, e.g. 29.6 kHz for a LEO satellite at
  h = 600 km (v_sat = 7.5622 km/s, R = 6371 km) at 50 degrees and 2 GHz (Example)
- **Fixed profiles**: the tables of TS 38.101-4 Annex B.2.1, TS 36.101 Tables B.2.1-2 to B.2.1-4 and TS 38.101-5 Annex
  B.2.1, with the delays and powers as printed (`normalize` scales the powers to sum 1); `ds_kf` and the beams are
  errors, all other inputs work. A test case such as TDLA30-10, EVA70 or NTN-TDLA100-200 adds the maximum Doppler shift
  in Hz: `max_doppler=10`, `70` or `200`. TS 38.101-4 derived its profiles from TDL-A to TDL-D with delays rounded to
  5 ns (2 ns for TDLA10 and TDLD10), merged taps and powers rounded to 0.1 dB, so TDLA30 has 12 taps, where `"TDL-A"`
  with `ds_kf=30e-9` has 23 at other delays. TS 38.101-5 derived NTN-TDLA100 and NTN-TDLC5 from NTN-TDL-A and NTN-TDL-C
  in the same way, with delays rounded to 5 ns; NTN-TDLC5 corresponds to NTN-TDL-C with K = 8.07 dB (TS 38.101-5
  derived it at 8.05 dB), not its default 10 dB.
  The first tap of TDLD30, TDLD10 and NTN-TDLC5 (Ricean in the TS) is a LOS path and a fading path at delay 0;
  the TS give no LOS Doppler shift, so the 0.7 f_D of TR 38.901 is used. TS 38.101-4 and TS 38.101-5 take the LOS matrix
  from their static channel, in TS 38.101-4 [1 j; 1 −j] for 2 x 2 ports (Example); for more ports, reorder the TS matrix
  to the port order of `corr` (polarisation fastest, see [channel.spatial_correlation](#channel.spatial_correlation))
- **Uplink**: the transposed downlink (the same realisation with the same seed, the same Doppler shift)

### See also:
- [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel) (the keys of the channels)
- [freq_response](channel-data-and-processing.md#freq_response) (frequency response of the channels at given subcarriers)
- [channel.cdl](#channel.cdl) (the CDL models with antenna arrays)
- [channel.spatial_correlation](#channel.spatial_correlation) (the correlation matrices of TS 36.101 and TS 38.101-4 for `corr`)
- [channel.reverse](channel-data-and-processing.md#channel.reverse) (the uplink)

---
<a id="channel.tr38901"></a>
## channel.tr38901
Generate the channels of a TR 38.901 scenario in one call

Also in: [C++](../cpp/channel-generators.md#get_channels_tr38901) · [MATLAB](../mex/channel-generators.md#get_channels_tr38901)

- Channels between the UTs of a drop and the BSs of a 3GPP TR 38.901 scenario (UMa, UMi, RMa, SMa, InH, InF), with the
  given BS and UT antenna arrays; by default one channel per UT and frequency, to its serving BS sector
- The scenario sets the BS layout and the drop of the UTs as in TR 38.901 (table in Notes); optional inputs change
  single values, the time evolution and which links are returned
- Built on the layout functions ([generate_layout](network-layouts-and-mobility.md#generate_layout), [init_link_states](network-layouts-and-mobility.md#init_link_states), [attach_terminals](network-layouts-and-mobility.md#attach_terminals), [generate_rays](network-layouts-and-mobility.md#generate_rays),
  [get_channels_from_rays](network-layouts-and-mobility.md#get_channels_from_rays)); `layout` returns the simulated layout, to continue there

### Usage:
```python
chan, gain_dB, layout, index = quadriga_lib.channel.tr38901( bs_array, ut_array, scenario, center_freq, *, n_ut, \
    seed, spacing, grid, area, bs, ut, indoor, time_grid, los, output, attach, links, link_gain, uplink, \
    oxygen, o2i_low, config_dirs, stack, strict )
```

### Inputs:
- **`bs_array`** — BS antenna array, arrayant dict, keys in [generate_antenna](antennas-transducers-and-patterns.md#generate_antenna), or a list of them with one per frequency;
  every sector uses it, turned to the sector heading
- **`ut_array`** — UT antenna array, arrayant dict, or a list of them with one per frequency
- **`scenario`** — `"UMa"`, `"UMi"`, `"RMa"`, `"SMa"`, `"InH_Open"`, `"InH_Mixed"`, `"InF_SL"`, `"InF_DL"`,
  `"InF_SH"`, `"InF_DH"` or `"InF_HH"`; also with the prefix `"38.901_"`
- **`center_freq`** — Carrier frequencies in Hz, ascending; one set of channels per frequency; default: 3.5e9;
  `(n_freq,)`
- **`n_ut`** — UTs per cell (per BS sector), >= 1; default: 1
- **`seed`** — Seed of the random numbers: the same seed gives the same drop and channels; -1 = a random seed,
  which `layout["seed"]` returns; default: -1

Optional changes to the scenario layout (defaults in Notes). Give only the values to change; nan keeps a default.
[generate_layout](network-layouts-and-mobility.md#generate_layout) describes all values:

- **`spacing`** — Inter-site distance in m, e.g. `[200]`; indoor: BS spacing in x and y; default: None
- **`grid`** — Rings of sites around the centre site, e.g. `[0]` = one site, `[2]` = 19 sites; the
  number of sectors as third value, e.g. `[0, nan, 1]`; indoor: BSs in x and y; default: None
- **`area`** — Hall size in m, length, width, height (InH, InF); default: None
- **`bs`** — BS height in m, e.g. `[30]`; then the mechanical downtilt and an offset of the sector
  headings in degrees; default: None
- **`ut`** — UT height and minimum distance to the BS in m, speed in m/s, e.g. `[nan, nan, 30 / 3.6]` =
  all UTs at 30 km/h; then the orientation (bank, tilt, heading) in degrees; default: None
- **`indoor`** — Share of the UTs in buildings, e.g. `[0.5]` (UMa, UMi, RMa, SMa); then the range of floors
  and the floor height; default: None

Simulation settings:

- **`time_grid`** — `[T, dt]` in s: snapshots at 0, dt, 2 dt, … up to T, while the UTs move; `dt`
  defaults to 1 ms, e.g. `[0.1]` = 101 snapshots over 100 ms; `None` = one snapshot (static channel); default: None
- **`los`** — `"auto"`: LOS or NLOS as drawn from the LOS probability of the scenario; `"los"` or `"nlos"`: that state for
  all links, also of the UTs in buildings and to the other sectors, so it can change the serving sector (`"InF_HH"` is
  always LOS); default: `"auto"`
- **`output`** — `"taps"`: the rays of a cluster combined into taps; `"rays"`: every ray as a path, with angles
  and path gains; default: `"taps"`
- **`attach`** — How the serving sector is chosen: `"large_scale"` (coupling gain) or `"rsrp"` (Notes); default: `"large_scale"`
- **`links`** — Which links are returned: `"serving"`, the serving sector of each UT; `"site"`, all sectors of its
  serving site; `"all"`, all BS sectors, e.g. for interference studies (Outputs); default: `"serving"`
- **`link_gain`** — `False`: without path loss, building loss and shadow fading, so that the power is that of the
  antennas and the small-scale fading; `gain_dB` and the serving sector still include them; default: `True`
- **`uplink`** — `True`: the uplink, with the UT as Tx (Notes); default: `False`
- **`oxygen`** — `True`: the oxygen absorption of TR 38.901 clause 7.6.1 (52 to 68 GHz) in `gain_dB` and the serving
  sector (first frequency) and in the channels (each frequency); it is not part of the link gain, so it stays with
  `link_gain=False`; default: `False`
- **`o2i_low`** — Share of buildings with the low-loss model of the building penetration loss, in [0, 1];
  nan = the TR 38.901 value (50 % in UMa and UMi); not for InH, InF; default: nan
- **`config_dirs`** — Folders with own scenario files (`.conf`), searched before the shipped ones; default: None
- **`stack`** — Snapshot layout of the channels as in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel); default: `False`
- **`strict`** — `True` / `False`: reject / ignore unknown dict keys; `None`: the key `strict` of each dict decides
  (missing: reject); default: `None`

### Outputs:
- **`chan`** — Channels as channel dicts, keys in [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel); what taps and rays hold: [gbsm.single_link_channel](geometry-based-stochastic-model.md#gbsm.single_link_channel)
  - `"serving"`: one channel per UT and frequency, all UTs at the first frequency, then at the next: `chan[i_ut + i_freq * n_ut_total]`, 0-based
  - `"site"`, `"all"`: one channel per BS sector, UT and frequency; the sectors of the first UT one after the other,
    then those of the next UT, then the next frequency; `index` names the BS sector, UT and frequency of each channel
  - UTs in drop order: the first `n_ut` were dropped in cell 0 (site BS1, sector 0), the next `n_ut` in cell 1, …;
    the serving sector is the one with the highest gain, often not the cell of the drop. The name says it too, e.g.
    `"BS5:0_UT11"` = site BS5, sector 0, UT 11
  - Coefficients and delays lists of `n_snap` arrays `(n_ut_port, n_bs_port, n_tap)` (one array with `stack`) (downlink; `uplink` swaps the first two)
- **`gain_dB`** — Coupling gain or RSRP in dB of each UT to each BS sector, e.g. for the SIR and SINR (see
  [attach_terminals](network-layouts-and-mobility.md#attach_terminals)); `(n_ut_total, n_bs_node)`
- **`layout`** — The simulated layout: BS and UT positions, link states, pairing; keys in [layout.csv_read](network-layouts-and-mobility.md#layout.csv_read)
- **`index`** — BS sector (node), UT and frequency of each channel, 0-based; int64; `(3, n_channel)`

### Example:
```python
import numpy as np
import quadriga_lib as qd
bs = qd.arrayant.generate_antenna( "3gpp", center_freq=3.5e9, panel=[4, 4, 1, 1] )
ut = qd.arrayant.generate_antenna( "xpol" )
chan, gain_dB, layout, index = qd.channel.tr38901( bs, ut, "UMa", 3.5e9, n_ut=10, seed=1 )    # 19 sites
chan, gain_dB, layout, index = qd.channel.tr38901( bs, ut, "UMi", 3.5e9, n_ut=10, seed=1, grid=[0], time_grid=[0.1] )
H = qd.channel.freq_response( chan[0]["coeff"], chan[0]["delay"], np.linspace(0, 1, 64), 20e6 )   # 64 subcarriers
```

### Notes:
- **Scenario defaults** (TR 38.901 Tables 7.2-1 to 7.2-5 and 7.8-7); the UTs are at 1.5 m (InH 1 m, InF_HH 3 m),
  in buildings on their floor:

  | Scenario | BS layout | BS height | UTs indoors | UT speed |
  | --- | --- | --- | --- | --- |
  | UMa | 19 sites × 3 sectors, ISD 500 m, wrap-around | 25 m | 80 % | 3 km/h |
  | UMi | 19 sites × 3 sectors, ISD 200 m, wrap-around | 10 m | 80 % | 3 km/h |
  | RMa | 19 sites × 3 sectors, ISD 1732 m, wrap-around | 35 m | 50 %, the others in cars | 3 km/h, cars 40 km/h |
  | SMa | 19 sites × 3 sectors, ISD 1299 m, wrap-around | 35 m | 80 %, the others in cars | 3 km/h, cars 40 km/h |
  | InH_Open, InH_Mixed | Hall 120 × 50 m, 12 BSs 20 m apart | 3 m | all | 3 km/h |
  | InF_SL, InF_DH | Hall 120 × 60 × 10 m, 18 BSs 20 m apart | 1.5 m (SL), 8 m (DH) | all | 3 km/h |
  | InF_DL, InF_SH, InF_HH | Hall 300 × 150 × 10 m, 18 BSs 50 m apart | 1.5 m (DL), 8 m (SH, HH) | all | 3 km/h |

  `n_ut` UTs are dropped in each cell (`n_ut_total` = `n_ut` × the number of BS sectors); with the wrap-around, the
  outer cells see the interference of a large network, also with one site
- **Serving sector**: the BS sector with the highest coupling gain (`"large_scale"`, TR 38.901 Table 7.8-1) or RSRP
  (`"rsrp"`, Table 7.8-2) at the first frequency, with its arrays and the first BS port with non-zero weights (no beam selection),
  see [attach_terminals](network-layouts-and-mobility.md#attach_terminals). `links` = `"all"` generates the rays of all links once; the others generate only those to
  the serving sites, and with `"rsrp"` the attachment first generates the rays of all links in batches and discards
  them: about 1/n_site more ray generation than `"all"` (5 % with 19 sites), while only the rays to the serving
  sites are held
- **Time evolution**: the UTs move from their drop position along their direction at their speed; delays and angles of
  the clusters stay, the phases follow the motion (mobility `"phase"` of [get_channels_from_rays](network-layouts-and-mobility.md#get_channels_from_rays))
- **Several frequencies**: the clusters come from the same random values at all frequencies, scaled by the spreads of
  each frequency (method `"38.901_MF"`, TR 38.901 clause 7.6.5)
- **Arrays per frequency**: one array is used unchanged at all frequencies (element positions in metres; a grip array
  holds the loss of its own band); one array per frequency sets each band, as [set_antenna](network-layouts-and-mobility.md#set_antenna) with `center_freq`
- **Uplink**: the transposed downlink (reciprocal channel, the same Doppler shift), with the two ends swapped in all
  members and the name; `index` and `gain_dB` keep the downlink meaning. This is the uplink of a TDD system; for FDD,
  add the uplink frequency to `center_freq`
- **Memory**: about 90 kB per snapshot for the 57 UTs of the default UMa drop with 2 × 2 ports (16 to 25 taps);
  `links` = `"all"` multiplies it by the number of BS sectors; `"site"` by the sectors per site (3)

### See also:
- [hdf5_read_channel](channel-data-and-processing.md#hdf5_read_channel) (the keys of the channels)
- [freq_response](channel-data-and-processing.md#freq_response) (frequency response of the channels at given subcarriers)
- [generate_layout](network-layouts-and-mobility.md#generate_layout) (the scenario layouts and their inputs in full)
- [get_channels_layout](network-layouts-and-mobility.md#get_channels_layout) (channels of any layout)
- [channel.ieee_indoor](#channel.ieee_indoor) (the IEEE indoor models)
- [channel.cdl](#channel.cdl) (the CDL link-level models)
