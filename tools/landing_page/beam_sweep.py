#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

"""Landing-page figure "antenna": 15 selectable beams of a 16 x 16 panel at 28 GHz.

Usage:  python tools/landing_page/beam_sweep.py [--draft]

generate_antenna computes the beam patterns and element positions, Blender draws them. See README.md.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # Blender does not add it
import common as c

NAME = "beam_sweep"
G_MIN, G_MAX = 12.0, 32.0                                           # gain range in dBi, shown by length and color
TILT = (3.0, 30.0)                                                  # downtilt of the two rows of beams in degrees
BEAMS = ([[TILT[0], pan, 0] for pan in np.arange(-52.5, 53, 15)] +  # tilt, pan, gain
         [[TILT[1], pan, 0] for pan in np.arange(-45, 46, 15)])
UT_PAN = (-45.0, -15.0, 0.0, 30.0)                                  # handsets: where these lower beams meet the ground

# drawing only, in units of the length of a beam with G_MAX
PANEL = 0.44                                                        # edge length of the panel
MAST = 0.50                                                         # height of the panel center above the ground
CAMERA = (3.1, -2.2, 1.35)


def beam_mesh(gain, az, el):
    """Vertices, faces and values from 0 to 1 of one beam; the distance from the origin is linear in dB"""
    t = np.clip((gain[:, :-1] - G_MIN) / (G_MAX - G_MIN), 0, 1)     # without the repeated azimuth of 180 degrees
    n_el, n_az = t.shape
    az, el = np.meshgrid(az[:-1], el)
    verts = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1) * t[..., None]
    verts = verts.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n_el - 1), np.arange(n_az), indexing="ij")
    k = (j + 1) % n_az
    faces = np.stack([i * n_az + j, i * n_az + k, (i + 1) * n_az + k, (i + 1) * n_az + j], axis=-1).reshape(-1, 4)
    t = t.ravel()
    faces = faces[(t[faces] > 0).any(axis=1)]                       # nothing below G_MIN
    used, faces = np.unique(faces, return_inverse=True)
    return verts[used], faces.reshape(-1, 4), t[used]


def compute():
    import quadriga_lib as qd
    # ports=[1, 1]: one port feeds the whole panel; "combine": one pattern per beam instead of one per element
    ant = qd.arrayant.generate_antenna("3gpp", 0.5, panel=[16, 16], center_freq=28e9, ports=[1, 1],
                                       steer=np.array(BEAMS, dtype=float), flags="combine")
    gain = 10 * np.log10(np.abs(ant["e_theta"]) ** 2 + np.abs(ant["e_phi"]) ** 2 + 1e-30)       # (el, az, beam)
    print("peak gain in dBi:", gain.max(axis=(0, 1)).round(1))
    beams = [beam_mesh(g, ant["azimuth_grid"], ant["elevation_grid"]) for g in np.moveaxis(gain, 2, 0)]
    first = np.cumsum([0] + [len(b[0]) for b in beams])
    elements = qd.arrayant.generate_antenna("3gpp", 10, panel=[16, 16], center_freq=28e9)["element_pos"]
    np.savez(c.work_file(NAME + ".npz"), verts=np.vstack([b[0] for b in beams]),
             faces=np.vstack([b[1] + n for b, n in zip(beams, first)]), values=np.hstack([b[2] for b in beams]),
             elements=elements)


def draw():
    """Runs inside Blender"""
    light = c.blender_theme() == "light"
    data = np.load(c.work_file(NAME + ".npz"))
    c.new_scene((1, 1, 1), 0.30)

    mat = c.data_material(0.7, 0.55)
    if light:                                                       # darker rim: the pale tips stand out on white
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        rim, mix = nodes.new("ShaderNodeLayerWeight"), nodes.new("ShaderNodeMix")
        rim.inputs["Blend"].default_value = 0.30
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["B"].default_value = (0.10, 0.22, 0.16, 1)
        links.new(rim.outputs["Facing"], mix.inputs["Factor"])
        links.new(nodes["Color Attribute"].outputs["Color"], mix.inputs["A"])
        for name in ("Base Color", "Emission Color"):
            links.new(mix.outputs["Result"], nodes["Principled BSDF"].inputs[name])
    c.mesh_object(data["verts"], data["faces"], mat, data["values"])

    # panel with the element positions of the library, enlarged
    _, y, z = data["elements"]
    pitch = PANEL / 16
    scale = pitch / np.diff(np.unique(z.round(6)))[0]
    pole, patch = c.material((0.30, 0.33, 0.32), 0.5, 0.6), c.material((0.80, 0.56, 0.28), 0.28, 1.0)
    c.box((-0.045, 0, 0), (0.03, PANEL + 0.04, PANEL + 0.04), c.material((0.035, 0.05, 0.042), 0.45))
    for yi, zi in zip(y * scale, z * scale):
        c.box((-0.028, yi, zi), (0.004, 0.55 * pitch, 0.55 * pitch), patch)
    top = 0.375 * PANEL
    c.cylinder((-0.10, 0, (top - MAST) / 2), 0.024, top + MAST, pole)
    c.box((-0.08, 0, 0), (0.04, 0.1, 0.16), pole)

    # ground: a sector of 112 degrees
    az = np.radians(np.linspace(-56, 56, 113))
    arc = np.c_[0.95 * np.cos(az), 0.95 * np.sin(az), np.full(len(az), -MAST)]
    ground = c.material((0.62, 0.66, 0.63) if light else (0.022, 0.034, 0.026), 1.0)
    ground.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0
    c.mesh_object(np.vstack([[-0.10, 0, -MAST], arc]), [[0, i, i + 1] for i in range(1, len(az))], ground)

    # handsets, with the screens toward the camera
    body, screen = c.material((0.02, 0.03, 0.025), 0.35), c.material((0.18, 0.49, 0.27), 0.3, emission=0.7)
    dist = MAST / np.tan(np.radians(TILT[1]))
    for pan in np.radians(UT_PAN):
        x, y = dist * np.cos(pan), dist * np.sin(pan)
        face = np.arctan2(CAMERA[1] - y, CAMERA[0] - x)
        for size, front, mat in (((0.010, 0.042, 0.08), 0.0, body), ((0.004, 0.035, 0.068), 0.006, screen)):
            obj = c.box((x + front * np.cos(face), y + front * np.sin(face), 0.047 - MAST), size, mat)
            obj.rotation_euler = (0, np.radians(12), face)

    c.area_light((1.2, -2.8, 3.0), (0.4, 0, 0), 95, 4.0)
    c.area_light((3.2, 0.5, -0.2), (0.4, 0, 0), 45, 3.0, (0.85, 0.95, 1.0), shadow=False)
    c.area_light((-1.5, 2.0, 2.0), (0.3, 0, 0), 90, 1.5, shadow=False)
    c.camera(CAMERA, (0.42, 0, -0.105), 68)
    c.render(NAME)


def label(theme):
    from PIL import Image, ImageDraw
    th, img = c.THEMES[theme], c.load_render(NAME, theme)
    d = ImageDraw.Draw(img)
    d.text((70, 62), "Beam steering with a 16 × 16 panel", font=c.font(56, 600), fill=th["text"])
    d.text((70, 142), "3GPP TR 38.901 · 15 beam directions · 28 GHz", font=c.font(42, 400), fill=th["muted"])

    x, y, width, height = 1140, 108, 390, 26
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, height - 1), radius=height // 2, fill=255)
    img.paste(c.color_bar(width, height), (x, y), mask)
    d.text((x, y - 14), "Gain", font=c.font(40), fill=th["text"], anchor="ls")
    d.text((x, y + height + 12), f"{G_MIN:.0f}", font=c.font(40), fill=th["muted"], anchor="la")
    d.text((x + width, y + height + 12), f"{G_MAX:.0f} dBi", font=c.font(40), fill=th["muted"], anchor="ra")
    c.save_webp(img, "antenna", theme)


if __name__ == "__main__":
    if c.IN_BLENDER:
        draw()
    else:
        compute()
        for theme in c.THEMES:
            c.run_blender(__file__, theme)
            label(theme)
