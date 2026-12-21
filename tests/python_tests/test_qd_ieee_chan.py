# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

# Python interface test for quadriga_lib.channel.ieee_indoor.
# Scope: argument passing, outputs, flags, None defaults and errors of the wrapper; the physics is in the Catch2 suite.

import sys
import os
import unittest
import numpy as np
import numpy.testing as npt

current_dir = os.path.dirname(os.path.abspath(__file__))
package_path = os.path.join(current_dir, '../../lib')
if package_path not in sys.path:
    sys.path.append(package_path)

import quadriga_lib as qd

OMNI = qd.arrayant.generate_antenna('omni')
XPOL = qd.arrayant.generate_antenna('xpol')
PATCH = qd.arrayant.generate_antenna('3gpp')  # Directional: the coefficients depend on the angles
AP = np.array([[-5.0, 5.0], [0.0, 0.0], [3.0, 3.0]])
STA = np.array([[-8.0, 0.0, 8.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]])


def coeff(ch):
    return np.stack(ch['coeff'], axis=-1)  # (n_rx, n_tx, n_path, n_snap)


class test_case(unittest.TestCase):

    def test_outputs(self):
        """Tuple of channel list, gain_dB (float64) and chan_ind (int64) with the documented shapes."""
        out = qd.channel.ieee_indoor(XPOL, OMNI, 'B', seed=1)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 3)
        chan, gain_dB, chan_ind = out
        self.assertIsInstance(chan, list)
        self.assertEqual(len(chan), 1)
        c = chan[0]
        self.assertEqual(set(c.keys()), {'name', 'tx_pos', 'rx_pos', 'tx_orientation', 'rx_orientation',
                                         'coeff', 'delay', 'path_gain', 'center_freq', 'initial_position'})
        self.assertEqual(c['name'], 'AP1_STA1')
        npt.assert_allclose(c['center_freq'], [5.25e9], rtol=0, atol=0)
        self.assertEqual(len(c['coeff']), 1)
        self.assertEqual(c['coeff'][0].dtype, np.complex128)
        self.assertEqual(c['coeff'][0].shape[:2], (1, 2))                    # (n_sta_port, n_ap_port, n_path)
        self.assertEqual(c['path_gain'][0].shape, (c['coeff'][0].shape[2],))
        self.assertEqual(gain_dB.dtype, np.float64)
        self.assertEqual(gain_dB.shape, (1, 1))
        self.assertTrue(np.isfinite(gain_dB).all())
        self.assertEqual(chan_ind.dtype, np.int64)
        npt.assert_array_equal(chan_ind, np.zeros((5, 1), dtype=np.int64))

    def test_positional_keyword_and_none(self):
        """center_freq by position or keyword; every optional input as None gives the default; inputs not changed."""
        ref, g_ref, i_ref = qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=3)
        c = qd.channel.ieee_indoor(OMNI, OMNI, 'B', 5.25e9, seed=3)[0]
        npt.assert_array_equal(c[0]['coeff'][0], ref[0]['coeff'][0])
        c = qd.channel.ieee_indoor(ap_array=OMNI, sta_array=OMNI, channel_type='B', center_freq=5.25e9, seed=3)[0]
        npt.assert_array_equal(c[0]['coeff'][0], ref[0]['coeff'][0])
        nones = {k: None for k in ('flags', 'n_floors', 'n_walls', 'time_grid', 'doppler', 'sta_pos', 'ap_pos',
                                   'sta_angles_deg', 'modelpar', 'stack', 'strict')}
        c, g, i = qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=3, **nones)
        npt.assert_array_equal(c[0]['coeff'][0], ref[0]['coeff'][0])
        npt.assert_array_equal(g, g_ref)
        npt.assert_array_equal(i, i_ref)
        c = qd.channel.ieee_indoor(OMNI, OMNI, 'B', 2.4e9, seed=3)[0]
        npt.assert_allclose(c[0]['center_freq'], [2.4e9], rtol=0, atol=0)

        sta, ap = STA.copy(), AP.copy()
        qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_sta=0, seed=1, sta_pos=sta, ap_pos=ap)
        npt.assert_array_equal(sta, STA)
        npt.assert_array_equal(ap, AP)

        with self.assertRaises(TypeError):
            qd.channel.ieee_indoor(OMNI, OMNI)
        with self.assertRaises(TypeError):
            qd.channel.ieee_indoor(OMNI, OMNI, 'B', 5.25e9, 2)                # n_sta is keyword-only
        for name, v in (('n_sta', -1), ('n_sta', 1.5), ('seed', 1.5), ('n_subpath', -1), ('stack', 2.5)):
            with self.assertRaises(TypeError):
                qd.channel.ieee_indoor(OMNI, OMNI, 'B', **{name: v})
        for name in ('n_users', 'uplink', 'dist', 'kf_dB', 'observation_time', 'offset_angles_deg'):  # old names
            with self.assertRaises(TypeError):
                qd.channel.ieee_indoor(OMNI, OMNI, 'B', **{name: 1.0})

    def test_placement(self):
        """n_sta, sta_pos (2 or 3 rows, list, Fortran order), ap_pos, sta_angles_deg reach C++."""
        # Two APs, three given STAs, two placed STAs per AP
        chan, g, ci = qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_sta=2, seed=1, sta_pos=STA, ap_pos=AP)
        self.assertEqual(g.shape, (7, 2))
        self.assertEqual(len(chan), 7)
        self.assertEqual(ci.shape, (5, 7))
        npt.assert_array_equal(ci[1], np.arange(7))
        npt.assert_array_equal(ci[0], ci[4])
        npt.assert_array_equal(ci[0], np.argmax(g, axis=1))
        for i in range(7):
            self.assertEqual(chan[i]['name'], f'AP{ci[0, i] + 1}_STA{i + 1}')
            npt.assert_allclose(chan[i]['tx_pos'][:, 0], AP[:, ci[0, i]], rtol=0, atol=1e-12)
        for i in range(3):
            npt.assert_allclose(chan[i]['rx_pos'][:, 0], STA[:, i], rtol=0, atol=1e-12)
        for i in range(3, 7):                                                # 4.99 m from their AP, same height
            a = (i - 3) // 2
            self.assertEqual(ci[0, i], a)
            npt.assert_allclose(np.linalg.norm(chan[i]['rx_pos'][:, 0] - AP[:, a]), 4.99, rtol=1e-12)

        # 2 rows as list, Fortran order: z = AP z; given heading
        c2 = qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_sta=0, seed=1, sta_pos=[[3.0, 0.0], [1.0, 4.0]],
                                    ap_pos=np.asfortranarray(AP[:, :1]), sta_angles_deg=[[30.0, np.nan]])[0]
        npt.assert_allclose(c2[0]['rx_pos'][:, 0], [3.0, 1.0, 3.0], rtol=0, atol=1e-12)
        npt.assert_allclose(c2[1]['rx_pos'][:, 0], [0.0, 4.0, 3.0], rtol=0, atol=1e-12)
        npt.assert_allclose(c2[0]['rx_orientation'][2, 0], np.deg2rad(30.0), rtol=0, atol=1e-12)
        self.assertGreater(abs(c2[1]['rx_orientation'][2, 0] - np.deg2rad(30.0)), 0.1)  # NaN: default heading

        # aod_nlos_offset turns the NLOS paths only
        kw = dict(n_sta=0, seed=1, sta_pos=[[3.0], [1.0]])
        H0 = coeff(qd.channel.ieee_indoor(PATCH, PATCH, 'B', **kw)[0][0])
        H1 = coeff(qd.channel.ieee_indoor(PATCH, PATCH, 'B', sta_angles_deg=[[np.nan], [40.0]], **kw)[0][0])
        npt.assert_array_equal(H1[:, :, 0], H0[:, :, 0])
        self.assertGreater(np.abs(H1[:, :, 1:] - H0[:, :, 1:]).max(), 1e-3 * np.abs(H0).max())
        H2 = coeff(qd.channel.ieee_indoor(PATCH, PATCH, 'B', sta_angles_deg=[[np.nan], [np.nan], [40.0]], **kw)[0][0])
        self.assertGreater(np.abs(H2[:, :, 1:] - H0[:, :, 1:]).max(), 1e-3 * np.abs(H0).max())

    def test_flags(self):
        """flags as str, list or tuple: all, uplink, los, nlos, nolinkgain."""
        kw = dict(n_sta=0, seed=1, sta_pos=STA, ap_pos=AP)
        chan, g, ci = qd.channel.ieee_indoor(XPOL, OMNI, 'D', flags='all', **kw)
        self.assertEqual(len(chan), 6)
        npt.assert_array_equal(ci, [[0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 2, 2], [0] * 6, np.arange(6),
                                    np.repeat(np.argmax(g, axis=1), 2)])
        self.assertEqual([c['name'] for c in chan], ['AP1_STA1', 'AP2_STA1', 'AP1_STA2', 'AP2_STA2', 'AP1_STA3', 'AP2_STA3'])
        g_ref = qd.channel.ieee_indoor(XPOL, OMNI, 'D', **kw)[1]
        npt.assert_array_equal(g, g_ref)

        # uplink: the transposed downlink, ends swapped
        dl = qd.channel.ieee_indoor(XPOL, OMNI, 'D', seed=1, time_grid=[2e-3], doppler=[1.0])[0][0]
        for f in ('uplink', ['uplink'], ('uplink',)):
            ul = qd.channel.ieee_indoor(XPOL, OMNI, 'D', seed=1, time_grid=[2e-3], doppler=[1.0], flags=f)[0][0]
            self.assertEqual(ul['name'], 'STA1_AP1')
            npt.assert_array_equal(ul['tx_pos'], dl['rx_pos'])
            for s in range(3):
                npt.assert_allclose(ul['coeff'][s], dl['coeff'][s].transpose(1, 0, 2), rtol=0, atol=1e-14)

        # los / nlos: model B, 8 m is beyond the breakpoint (NLOS), 4.99 m below (LOS); the LOS path adds one path
        n_path = lambda f, x: qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_sta=0, seed=1, flags=f,
                                                     sta_pos=[[x], [0.0]])[0][0]['coeff'][0].shape[2]
        self.assertEqual(n_path(None, 8.0) + 1, n_path('los', 8.0))
        self.assertEqual(n_path(None, 4.0), n_path('los', 4.0))
        self.assertEqual(n_path(None, 4.0) - 1, n_path('nlos', 4.0))

        # nolinkgain: the path gains lose path loss and shadow fading (omni: gain_dB has nothing else)
        c, g, _ = qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=2)
        c0, g0, _ = qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=2, flags='nolinkgain')
        npt.assert_array_equal(g0, g)
        npt.assert_allclose(c[0]['path_gain'][0] / c0[0]['path_gain'][0], 10.0 ** (0.1 * g[0, 0]), rtol=1e-6)

        with self.assertRaisesRegex(ValueError, "both 'los' and 'nlos'"):
            qd.channel.ieee_indoor(OMNI, OMNI, 'B', flags=['los', 'nlos'])
        with self.assertRaisesRegex(ValueError, 'unknown flag'):
            qd.channel.ieee_indoor(OMNI, OMNI, 'B', flags='site')
        with self.assertRaises((TypeError, ValueError)):
            qd.channel.ieee_indoor(OMNI, OMNI, 'B', flags=1)

    def test_floors_walls_modelpar(self):
        """n_floors and n_walls (scalar, per STA, per link) and modelpar reach C++."""
        # Per STA: the placed STA on floor 1 is 3 m higher
        c = qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_sta=2, seed=1, n_floors=[0, 1])[0]
        npt.assert_allclose([c[0]['rx_pos'][2, 0], c[1]['rx_pos'][2, 0]], [0.0, 3.0], rtol=0, atol=1e-12)

        # Walls: wall_loss_dB times n_walls in gain_dB, per link (n_sta_total, n_ap)
        kw = dict(n_sta=0, seed=1, sta_pos=STA, ap_pos=AP)
        g0 = qd.channel.ieee_indoor(OMNI, OMNI, 'B', **kw)[1]
        g2 = qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_walls=2, **kw)[1]
        npt.assert_allclose(g0 - g2, 10.0, rtol=0, atol=1e-9)                     # default 5 dB per wall
        walls = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.uint64)
        g = qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_walls=walls, modelpar=[np.nan] * 6 + [7.0], **kw)[1]
        npt.assert_allclose(g0 - g, 7.0 * walls, rtol=0, atol=1e-9)
        g = qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_walls=np.array([1.0, 0.0, 2.0]), **kw)[1]
        npt.assert_allclose(g0 - g, 5.0 * np.array([[1, 1], [0, 0], [2, 2]]), rtol=0, atol=1e-9)

        # kf_dB splits the first tap 10^(K/10) : 1 (LOS path first)
        kw = dict(seed=4)
        pg = qd.channel.ieee_indoor(OMNI, OMNI, 'B', modelpar=[6.0], **kw)[0][0]['path_gain'][0]
        npt.assert_allclose(pg[0] / pg[1], 10.0 ** 0.6, rtol=1e-12)
        # sf_los_dB = 0: gain_dB of two seeds equal; d_bp = 2 m: the default STA at 4.99 m becomes NLOS
        g = [qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=s, modelpar=[np.nan] * 3 + [0.0])[1] for s in (1, 2)]
        npt.assert_allclose(g[0], g[1], rtol=0, atol=1e-12)
        n0 = qd.channel.ieee_indoor(OMNI, OMNI, 'B', **kw)[0][0]['coeff'][0].shape[2]
        n1 = qd.channel.ieee_indoor(OMNI, OMNI, 'B', modelpar=[np.nan] * 5 + [2.0], **kw)[0][0]['coeff'][0].shape[2]
        self.assertEqual(n1, n0 - 1)

    def test_taps_subpaths_counts(self):
        """tap_spacing and n_subpath reach C++; bools in n_floors and n_walls raise ValueError."""
        H0 = coeff(qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=1)[0][0])
        H1 = coeff(qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=1, tap_spacing=5e-9)[0][0])
        self.assertGreater(H1.shape[2], H0.shape[2])                              # interpolated taps
        H2 = coeff(qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=1, n_subpath=1)[0][0])
        self.assertEqual(H2.shape, H0.shape)
        self.assertGreater(np.abs(H2 - H0).max(), 1e-3 * np.abs(H0).max())
        for kw in (dict(n_floors=True), dict(n_walls=np.array([True, False])), dict(n_floors=[False, True])):
            with self.assertRaisesRegex(ValueError, "'n_floors'|'n_walls'"):
                qd.channel.ieee_indoor(OMNI, OMNI, 'B', n_sta=2, **kw)

    def test_time_grid_doppler(self):
        """time_grid sets the snapshots; each doppler entry changes the time evolution."""
        c = qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=1, time_grid=[0.01])[0][0]
        self.assertEqual(len(c['coeff']), 11)                                     # default 1 ms
        c = qd.channel.ieee_indoor(OMNI, OMNI, 'B', seed=1, time_grid=np.array([0.01, 2e-3]), doppler=[2.0, 0.0])[0][0]
        self.assertEqual(len(c['coeff']), 6)
        self.assertEqual(c['rx_pos'].shape, (3, 6))
        npt.assert_allclose(np.linalg.norm(c['rx_pos'][:, -1] - c['rx_pos'][:, 0]), 0.02, rtol=1e-12)

        def varies(model, doppler):
            H = coeff(qd.channel.ieee_indoor(OMNI, OMNI, model, seed=1, time_grid=[0.01], doppler=doppler)[0][0])
            return np.abs(H - H[..., :1]).max() > 1e-3 * np.abs(H).max()
        self.assertFalse(varies('D', [0.0, 0.0, 0.0, 0.0]))                     # all off: static
        self.assertTrue(varies('B', [0.0, 0.3]))                                  # speed_env
        self.assertTrue(varies('D', [0.0, 0.0, 0.0, 50.0]))                       # mains_freq
        self.assertFalse(varies('F', [0.0, 0.0, 0.0]))
        self.assertTrue(varies('F', [0.0, 0.0, 11.0]))                            # speed_vehicle
        self.assertTrue(varies('B', [1.0, 0.0]))                                  # speed_sta

    def test_stack(self):
        """stack=True gives the snapshots on the last axis of one array, with the data of the list."""
        kw = dict(n_sta=2, seed=5, time_grid=[4e-3], doppler=[1.0])
        cl = qd.channel.ieee_indoor(XPOL, OMNI, 'C', **kw)[0]
        cs = qd.channel.ieee_indoor(XPOL, OMNI, 'C', stack=True, **kw)[0]
        self.assertEqual(len(cs), 2)
        for a, b in zip(cl, cs):
            self.assertIsInstance(b['coeff'], np.ndarray)
            self.assertEqual(b['coeff'].shape[3], 5)
            npt.assert_array_equal(b['coeff'], np.stack(a['coeff'], axis=-1))
            npt.assert_array_equal(b['delay'], np.stack(a['delay'], axis=-1))
            npt.assert_array_equal(b['path_gain'], np.stack(a['path_gain'], axis=-1))

    def test_errors(self):
        """C++ errors surface as ValueError with their message; the wrapper checks the dicts."""
        cases = ((dict(channel_type='G'), 'channel_type|model'),
                 (dict(doppler=[1, 2, 3, 4, 5]), "'doppler'"),
                 (dict(modelpar=[0.0] * 8), "'modelpar'"),
                 (dict(n_sta=0), 'no STA'),
                 (dict(sta_pos=np.zeros((4, 1))), "'sta_pos'"),
                 (dict(ap_pos=np.zeros((1, 2))), "'ap_pos'"),
                 (dict(n_floors=5), "'n_floors'"),
                 (dict(n_sta=0, sta_pos=[[1.0, 2.0], [0.0, 0.0]], sta_angles_deg=[[0.0]]), "'sta_angles_deg'"),
                 (dict(time_grid=[np.inf]), 'time_grid|observation'))
        for kw, msg in cases:
            args = dict(channel_type='B')
            args.update(kw)
            with self.assertRaisesRegex(ValueError, msg):
                qd.channel.ieee_indoor(OMNI, OMNI, **args)
        bad = dict(OMNI, unknown_key=1)
        with self.assertRaisesRegex(ValueError, 'unknown_key'):
            qd.channel.ieee_indoor(bad, OMNI, 'B')
        qd.channel.ieee_indoor(bad, OMNI, 'B', strict=False)
        with self.assertRaises(TypeError):
            qd.channel.ieee_indoor(None, OMNI, 'B')


if __name__ == '__main__':
    unittest.main()
