#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

"""Landing-page figure "fading": small-scale fading of a moving terminal over time and frequency.

Usage:  python tools/landing_page/fading_surface.py [--draft]

channel.cdl and channel.freq_response compute the power, Blender draws it as a surface. See README.md.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # Blender does not add it
import common as c

NAME = "fading_surface"
MODEL, FREQ, DELAY_SPREAD = "CDL-C", 3.5e9, 300e-9                  # TR 38.901 profile, Hz, s
SPEED = 1.5                                                         # terminal speed in m/s
DURATION, BANDWIDTH = 0.6, 30e6                                     # s, Hz
N_TIME, N_FREQ = 601, 600
DB_MIN, DB_MAX = -20.0, 8.0                                         # shown range, relative to the mean power
LX, LY, LZ, BASE = 4.0, 4.0, 1.25, -0.06                            # drawn size: time, frequency, power; bottom


def compute():
    import quadriga_lib as qd
    bs = qd.arrayant.generate_antenna("3gpp", center_freq=FREQ)
    ut = qd.arrayant.generate_antenna("iso")
    chan = qd.channel.cdl(bs, ut, MODEL, FREQ, seed=7, ds_kf=DELAY_SPREAD, rx_velocity=[SPEED, 0, 0],
                          time_grid=[DURATION, DURATION / (N_TIME - 1)], stack=True)[0]
    H = qd.channel.freq_response(chan["coeff"], chan["delay"], np.linspace(-0.5, 0.5, N_FREQ), BANDWIDTH)
    power = np.abs(H[0, 0]) ** 2                                    # (frequency, time)
    np.save(c.work_file(NAME + ".npy"), 10 * np.log10(power / power.mean()))


def draw():
    """Runs inside Blender"""
    import bpy
    dark = c.blender_theme() == "dark"
    sc = c.new_scene((1, 1, 1), 0.10 if dark else 0.55)

    # surface with one vertex per sample
    dB = np.load(c.work_file(NAME + ".npy"))
    level = np.clip((dB - DB_MIN) / (DB_MAX - DB_MIN), 0, 1)
    x, y, z = np.linspace(-LX / 2, LX / 2, N_TIME), np.linspace(-LY / 2, LY / 2, N_FREQ), level * LZ
    X, Y = np.meshgrid(x, y)
    i = np.arange(dB.size).reshape(dB.shape)
    faces = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], axis=-1).reshape(-1, 4)
    c.mesh_object(np.stack([X, Y, z], axis=-1).reshape(-1, 3), faces, c.data_material(0.38, 0.55 if dark else 0.30),
                  level.ravel())

    # side walls and bottom
    wall = c.material(c.linear(c.rgb("#16301f" if dark else "#2c4a39")), 0.7, emission=0.5)
    for px, py, pz in ((x, y[:1], z[0]), (x, y[-1:], z[-1]), (x[:1], y, z[:, 0]), (x[-1:], y, z[:, -1])):
        n = len(pz)
        px, py = np.broadcast_to(px, n), np.broadcast_to(py, n)
        k = np.arange(n - 1)
        c.mesh_object(np.r_[np.c_[px, py, pz], np.c_[px, py, np.full(n, BASE)]],
                      np.c_[k, k + n, k + n + 1, k + 1], wall)
    c.mesh_object([(x[0], y[0], BASE), (x[-1], y[0], BASE), (x[-1], y[-1], BASE), (x[0], y[-1], BASE)],
                  [(0, 1, 2, 3)], wall)
    if dark:
        bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, BASE - 0.002))
        bpy.context.object.is_shadow_catcher = True

    c.area_light((-5.0, 2.5, 2.2), (0, 0, 0.4), 900 if dark else 700, 3.0, (1.0, 0.97, 0.9))        # low: relief
    c.area_light((3.0, -5.0, 5.0), (0, 0, 0.4), 260 if dark else 300, 6.0, (0.85, 0.95, 1.0))
    c.camera((5.45, -6.3, 6.95), (0.05, 0.1, 0.2), 50)

    # label points: the maximum, and the deepest fade of the front edge, where the cut shows its bottom
    def point(index):
        f, t = np.unravel_index(index, dB.shape)
        return x[t], y[f], z[f, t]

    fade = point(40 + dB[0, 40:-40].argmin())                       # not at the corners
    c.save_pixels(NAME, dict(strong=point(dB.argmax()), fade=fade, left=(x[0], y[0], BASE), front=(x[-1], y[0], BASE),
                             right=(x[-1], y[-1], BASE)))
    c.render(NAME)


def axis(img, text, p0, p1, color):
    """Arrow below the edge from p0 to p1, with its text along the arrow"""
    from PIL import Image, ImageDraw
    p0, p1 = np.array(p0), np.array(p1)
    length = np.hypot(*(p1 - p0))
    u = (p1 - p0) / length
    down = np.array([-u[1], u[0]])
    start, end = p0 + u * length * 0.04 + down * 20, p1 - u * length * 0.04 + down * 20
    d = ImageDraw.Draw(img)
    for a, b in ((start, end), (end, end - u * 18 + down * 8), (end, end - u * 18 - down * 8)):
        d.line((*a, *b), fill=color, width=3)
    f = c.font(38)
    _, _, width, height = f.getbbox(text)
    label = Image.new("RGBA", (width + 8, height + 12))
    ImageDraw.Draw(label).text((4, 2), text, font=f, fill=color)
    center = (p0 + p1) / 2 + down * (46 + label.height / 2)
    label = label.rotate(math.degrees(math.atan2(-u[1], u[0])), expand=True, resample=Image.BICUBIC)
    img.alpha_composite(label, (int(center[0] - label.width / 2), int(center[1] - label.height / 2)))


def callout(img, text, p, th):
    """Text on a plate 150 px above the point p, with a line to the point"""
    from PIL import ImageDraw
    d, f = ImageDraw.Draw(img), c.font(38)
    x, y, half = p[0], p[1] - 150, f.getlength(text) / 2
    d.line((*p, x, y), fill=th["text"], width=3)
    d.ellipse((p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7), fill=th["text"])
    d.rounded_rectangle((x - half - 18, y - 30, x + half + 18, y + 30), radius=12, width=2,
                        fill=th["bg"], outline=th["line"])
    d.text((x - half, y - 26), text, font=f, fill=th["text"])


def label(theme):
    from PIL import ImageDraw
    th, img, px = c.THEMES[theme], c.load_render(NAME, theme), c.load_pixels(NAME)
    axis(img, f"time  {DURATION:.1f} s", px["left"], px["front"], th["text"])
    axis(img, f"frequency  {BANDWIDTH / 1e6:.0f} MHz", px["front"], px["right"], th["text"])
    callout(img, "strong signal", px["strong"], th)
    callout(img, "fade", px["fade"], th)
    d, f = ImageDraw.Draw(img), c.font(36, 400)
    d.text((70, 56), "Small-scale fading of a moving terminal", font=c.font(50, 600), fill=th["text"])
    d.text((70, 128), f"3GPP {MODEL} · {FREQ / 1e9:.1f} GHz · {SPEED:g} m/s", font=f, fill=th["muted"])

    x, y, width, height = 1100, 152, 360, 22
    img.paste(c.color_bar(width, height), (x, y))
    d.rectangle((x - 1, y - 1, x + width, y + height), outline=th["line"])
    d.text((x, y - 96), "Power relative to the mean", font=f, fill=th["muted"])
    d.text((x, y - 50), f"−{-DB_MIN:.0f}", font=f, fill=th["muted"])
    high = f"+{DB_MAX:.0f}"
    d.text((x + width - f.getlength(high), y - 50), high + " dB", font=f, fill=th["muted"])
    c.save_webp(img, "fading", theme)


if __name__ == "__main__":
    if c.IN_BLENDER:
        draw()
    else:
        compute()
        for theme in c.THEMES:
            c.run_blender(__file__, theme)
            label(theme)
