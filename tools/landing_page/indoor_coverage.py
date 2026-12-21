#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

"""Landing-page figure "coverage": Wi-Fi received power on an invented office floor.

Usage:  python tools/landing_page/indoor_coverage.py [--draft]

calc_diffraction_gain computes the power, Blender draws it on the floor of the same scene. See README.md.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # Blender does not add it
import common as c

NAME = "indoor_coverage"
FREQ = 5.25e9                                                       # Hz
TX_DBM = 20.0                                                       # power per access point, isotropic antennas
RX_Z = 1.0                                                          # height of the receivers in m
STEP = 0.05                                                         # distance of the receivers in m
H = 2.8                                                             # room height in m
CUT = 1.25                                                          # drawn height of the walls (simulated: H)
LX, LY = 30.0, 18.0                                                 # floor size in m
AP = [(7.6, 2.4, 2.6), (19.0, 12.2, 2.6), (26.0, 4.1, 2.6)]         # access points
P_MIN, P_MAX = -70.0, -32.0                                         # color range in dBm


def scene():
    """All objects as boxes (x0, x1, y0, y1, z0, z1, material, kind): simulated and drawn"""
    boxes = []

    def add(x0, x1, y0, y1, z0, z1, mat, kind):
        boxes.append((x0, x1, y0, y1, z0, z1, mat, kind))

    def wall_x(y0, y1, x0, x1, gaps):
        x = x0
        for g0, g1 in sorted(gaps):
            if g0 > x:
                add(x, g0, y0, y1, 0, H, "itu_plasterboard", "wall")
            x = g1
        if x1 > x:
            add(x, x1, y0, y1, 0, H, "itu_plasterboard", "wall")

    def desk(x0, y0, lx, ly):                                       # top and two side panels
        add(x0, x0 + lx, y0, y0 + ly, 0.72, 0.75, "itu_chipboard", "wood")
        if lx >= ly:
            add(x0 + 0.05, x0 + 0.08, y0 + 0.05, y0 + ly - 0.05, 0, 0.72, "itu_chipboard", "wood")
            add(x0 + lx - 0.08, x0 + lx - 0.05, y0 + 0.05, y0 + ly - 0.05, 0, 0.72, "itu_chipboard", "wood")
        else:
            add(x0 + 0.05, x0 + lx - 0.05, y0 + 0.05, y0 + 0.08, 0, 0.72, "itu_chipboard", "wood")
            add(x0 + 0.05, x0 + lx - 0.05, y0 + ly - 0.08, y0 + ly - 0.05, 0, 0.72, "itu_chipboard", "wood")

    def chair(x, y):
        add(x - 0.22, x + 0.22, y - 0.22, y + 0.22, 0.25, 0.47, "textiles", "fabric")

    # outer walls, concrete 24 cm
    add(-0.24, LX + 0.24, -0.24, 0, 0, H, "itu_concrete", "outer")
    add(-0.24, LX + 0.24, LY, LY + 0.24, 0, H, "itu_concrete", "outer")
    add(-0.24, 0, 0, LY, 0, H, "itu_concrete", "outer")
    add(LX, LX + 0.24, 0, LY, 0, H, "itu_concrete", "outer")

    # north row: three offices, a meeting room with a glass front, a lab
    wall_x(10.0, 10.12, 0, 15.5, [(3.6, 4.5), (8.6, 9.5), (13.6, 14.5)])
    add(15.5, 21.5, 10.054, 10.066, 0, H, "itu_glass", "glass")                 # 12 mm glass front
    wall_x(10.0, 10.12, 21.5, LX, [(21.6, 22.5), (24.0, 24.9)])
    for x in (5, 10, 15, 23):
        add(x - 0.06, x + 0.06, 10.12, LY, 0, H, "itu_plasterboard", "wall")
    add(3.6, 3.64, 10.12, 11.02, 0, 2.05, "itu_wood", "wood")                   # open door, office 1
    add(8.6, 9.5, 10.04, 10.08, 0, 2.05, "itu_wood", "wood")                    # closed door, office 2
    add(14.46, 14.5, 10.12, 11.02, 0, 2.05, "itu_wood", "wood")                 # open door, office 3
    add(24.0, 24.9, 10.04, 10.08, 0, 2.05, "itu_metal", "metal")                # closed steel door, lab
    for x0 in (0, 5, 10):                                                       # offices
        desk(x0 + 1.4, 16.2, 1.8, 0.8)
        chair(x0 + 2.3, 15.7)
        desk(x0 + 1.4, 12.0, 1.8, 0.8)
        chair(x0 + 2.3, 13.3)
        add(x0 + 4.4, x0 + 4.9, 14.5, 16.5, 0, 1.9, "itu_metal", "metal")       # steel cabinet
    desk(16.6, 15.0, 4.8, 1.4)                                                  # meeting table
    for x in (17.6, 19.0, 20.4):
        chair(x, 14.6)
        chair(x, 16.8)
    for x in (24.6, 26.0, 27.4, 28.8):                                          # server racks, steel
        add(x, x + 0.6, 14.6, 15.7, 0, 2.0, "itu_metal", "metal")
    desk(23.5, 17.1, 5.5, 0.8)                                                  # work bench

    # south row: open-plan office (open to the corridor), concrete core, lounge
    for x in (4, 8, 12):
        add(x - 0.2, x + 0.2, 7.6, 8.0, 0, H, "itu_concrete", "outer")          # columns
    add(16.0, 16.12, 0, 6.6, 0, H, "itu_plasterboard", "wall")
    for x0, y0 in ((1.8, 1.0), (1.8, 4.6), (6.2, 4.6), (10.4, 1.0)):            # desk clusters with fabric screens
        desk(x0, y0, 1.6, 0.8)
        desk(x0 + 1.6, y0, 1.6, 0.8)
        desk(x0, y0 + 0.84, 1.6, 0.8)
        desk(x0 + 1.6, y0 + 0.84, 1.6, 0.8)
        add(x0, x0 + 3.2, y0 + 0.8, y0 + 0.84, 0.6, 1.2, "textiles", "fabric")
        chair(x0 + 0.8, y0 - 0.45)
        chair(x0 + 2.4, y0 + 2.09)
    for y in (0.6, 1.7, 2.8):                                                   # steel cabinets, west wall
        add(0.05, 0.5, y, y + 1.0, 0, 1.9, "itu_metal", "metal")
    # glass phone booth in the open-plan office
    for b in ((12.6, 15.0, 4.0, 4.012), (12.6, 12.612, 4.012, 6.4), (14.988, 15.0, 4.012, 6.4),
              (13.6, 14.988, 6.388, 6.4)):
        add(*b, 0, 2.4, "itu_glass", "glass")
    desk(13.1, 4.4, 1.4, 0.7)
    chair(13.8, 5.5)
    # core: concrete walls 20 cm, steel elevator car
    add(17.6, 17.8, 1.0, 7.0, 0, H, "itu_concrete", "outer")
    add(21.2, 21.4, 1.0, 7.0, 0, H, "itu_concrete", "outer")
    add(17.8, 21.2, 1.0, 1.2, 0, H, "itu_concrete", "outer")
    add(17.8, 21.2, 6.8, 7.0, 0, H, "itu_concrete", "outer")
    add(17.8, 21.2, 3.9, 4.1, 0, H, "itu_concrete", "outer")
    add(18.4, 20.4, 4.5, 6.4, 0, 2.3, "itu_metal", "metal")
    # lounge
    add(22.6, 22.72, 0, 7.88, 0, H, "itu_plasterboard", "wall")
    wall_x(7.88, 8.0, 22.6, LX, [(23.4, 24.6)])
    add(29.2, 29.9, 0.1, 0.8, 0, 1.9, "itu_metal", "metal")                     # fridge
    desk(24.5, 0.1, 4.5, 0.65)                                                  # counter
    for x0, y0 in ((24.2, 2.6), (26.6, 4.9), (24.2, 5.4)):
        desk(x0, y0, 0.9, 0.9)
        chair(x0 - 0.4, y0 + 0.45)
    add(28.9, 29.8, 2.4, 6.0, 0.15, 0.45, "textiles", "fabric")                 # sofa
    add(29.6, 29.8, 2.4, 6.0, 0.45, 0.85, "textiles", "fabric")
    return boxes


def compute():
    """Received power of the strongest access point, written as a picture of the floor"""
    import matplotlib.image
    import quadriga_lib as qd

    boxes = scene()
    names, prop = qd.RTtools.obj_read("")[9:11]                     # built-in ITU-R P.2040 materials
    mesh, mtl, obj = [], [], []
    for i, (x0, x1, y0, y1, z0, z1, mat, _) in enumerate(boxes):
        mesh.append(qd.RTtools.cube([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2], None,
                                    [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]))
        mtl += [names.index(mat) + 1] * len(mesh[-1])               # 1-based
        obj += [i] * len(mesh[-1])
    mesh = np.vstack(mesh)
    assert not qd.RTtools.mesh_check(mesh, np.array(obj)), "overlapping objects in the scene"
    mesh, sub_mesh, _, mtl = qd.RTtools.triangle_mesh_segmentation(mesh, target_size=64, vec_size=32,
                                                                   mtl_ind=np.array(mtl))

    x, y = np.meshgrid(np.arange(STEP / 2, LX, STEP), np.arange(STEP / 2, LY, STEP))
    rx = np.c_[x.ravel(), y.ravel(), np.full(x.size, RX_Z)]
    power = np.full(len(rx), -np.inf)
    for ap in AP:
        gain = qd.RTtools.calc_diffraction_gain(np.tile(ap, (len(rx), 1)), rx, mesh, mtl, prop, FREQ, lod=4,
                                                flags="fspl", sub_mesh_ind=sub_mesh)[0]
        with np.errstate(divide="ignore"):
            power = np.maximum(power, TX_DBM + 10 * np.log10(np.ravel(gain)))
    for x0, x1, y0, y1, z0, z1, *_ in boxes:                        # no value inside objects
        if z0 < RX_Z < z1:
            power[(rx[:, 0] > x0) & (rx[:, 0] < x1) & (rx[:, 1] > y0) & (rx[:, 1] < y1)] = -np.inf
    level = np.clip((power.reshape(x.shape) - P_MIN) / (P_MAX - P_MIN), 0, 1)
    matplotlib.image.imsave(c.work_file("power_map.png"), c.color_map(level[::-1]))


def draw():
    """Runs inside Blender"""
    import bpy
    dark = c.blender_theme() == "dark"
    sc = c.new_scene((0.55, 0.65, 0.6) if dark else (1, 1, 1), 0.10 if dark else 0.9)

    def emitter(color, strength=1.0, image=None):
        m = bpy.data.materials.new("emitter")
        m.use_nodes = True
        nodes, links = m.node_tree.nodes, m.node_tree.links
        nodes.clear()
        emission, output = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
        emission.inputs["Color"].default_value = (*color, 1)
        emission.inputs["Strength"].default_value = strength
        links.new(emission.outputs[0], output.inputs[0])
        if image:
            texture = nodes.new("ShaderNodeTexImage")
            texture.image = bpy.data.images.load(image)
            texture.interpolation, texture.extension = "Cubic", "EXTEND"
            links.new(texture.outputs["Color"], emission.inputs["Color"])
        return m

    def glass():
        m = bpy.data.materials.new("glass")
        m.use_nodes = True
        nodes, links = m.node_tree.nodes, m.node_tree.links
        nodes.clear()
        clear, glossy = nodes.new("ShaderNodeBsdfTransparent"), nodes.new("ShaderNodeBsdfGlossy")
        mix, output = nodes.new("ShaderNodeMixShader"), nodes.new("ShaderNodeOutputMaterial")
        clear.inputs["Color"].default_value = (0.86, 0.97, 0.93, 1)
        glossy.inputs["Roughness"].default_value = 0.05
        mix.inputs[0].default_value = 0.10
        links.new(clear.outputs[0], mix.inputs[1])
        links.new(glossy.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], output.inputs[0])
        return m

    if dark:
        mats = dict(wall=c.material((0.30, 0.33, 0.32), 0.8), outer=c.material((0.16, 0.18, 0.17), 0.8),
                    wood=c.material((0.62, 0.60, 0.56)), metal=c.material((0.75, 0.78, 0.82), 0.3, 1.0))
        cut, base = c.material((0.90, 0.93, 0.91), 0.7, emission=0.35), c.material((0.05, 0.07, 0.06), 0.7)
        disc, stem = emitter((1, 1, 1), 4.0), emitter((1, 1, 1))
    else:
        mats = dict(wall=c.material((0.86, 0.87, 0.86), 0.8), outer=c.material((0.62, 0.65, 0.63), 0.8),
                    wood=c.material((0.66, 0.56, 0.44)), metal=c.material((0.60, 0.63, 0.67), 0.3, 1.0))
        cut, base = c.material((0.10, 0.14, 0.12), 0.7), c.material((0.80, 0.83, 0.81), 0.7)
        disc, stem = c.material((1, 1, 1), 0.3, emission=0.6), emitter((0.07, 0.14, 0.10))
    mats.update(fabric=c.material((0.80, 0.42, 0.22), 0.9), glass=glass())
    glass_cut, ring = emitter((0.45, 0.95, 0.75), 1.5 if dark else 0.8), emitter((0.03, 0.07, 0.05))

    for x0, x1, y0, y1, z0, z1, _, kind in scene():
        if z0 >= CUT:
            continue
        x, y, top = (x0 + x1) / 2, (y0 + y1) / 2, min(z1, CUT)
        obj = c.box((x, y, (z0 + top) / 2), (x1 - x0, y1 - y0, top - z0), mats[kind])
        obj.visible_shadow = kind != "glass"
        if z1 > CUT and kind in ("wall", "outer", "glass"):         # cut face
            c.box((x, y, CUT + 0.006), (x1 - x0, y1 - y0, 0.012), glass_cut if kind == "glass" else cut)

    # the floor emits the colors of the power map, so that they match the color bar
    c.box((LX / 2, LY / 2, -0.175), (LX + 0.48, LY + 0.48, 0.35), base)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(LX / 2, LY / 2, 0.004))
    bpy.context.object.scale = (LX, LY, 1)
    bpy.context.object.data.materials.append(emitter((0, 0, 0), image=c.work_file("power_map.png")))

    for x, y, z in AP:                                              # disc at the true position, line to the floor
        c.cylinder((x, y, z), 0.42, 0.08, disc)
        c.cylinder((x, y, z / 2), 0.02, z, stem).visible_shadow = False
        bpy.ops.mesh.primitive_torus_add(major_radius=0.52, minor_radius=0.05 if dark else 0.07, location=(x, y, z))
        bpy.context.object.data.materials.append(ring)

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sc.collection.objects.link(sun)
    sun.data.energy, sun.data.angle = 1.0 if dark else 2.6, math.radians(8)
    sun.rotation_euler = (math.radians(38), 0, math.radians(-40))

    target, az, el, dist = (LX / 2 + 0.3, LY / 2 + 0.6, 0), math.radians(-115), math.radians(48), 86.0
    c.camera((target[0] + dist * math.cos(el) * math.cos(az), target[1] + dist * math.cos(el) * math.sin(az),
              dist * math.sin(el)), target, 85)
    c.save_pixels(NAME, dict(enumerate(AP)))
    c.render(NAME)


def label(theme):
    from PIL import ImageDraw
    th, img = c.THEMES[theme], c.load_render(NAME, theme)
    d = ImageDraw.Draw(img)
    for x, y in c.load_pixels(NAME).values():
        d.text((x, y - 36), "AP", font=c.font(44, 700), fill=th["text"], anchor="mb", stroke_width=4,
               stroke_fill=th["bg"])
    d.text((70, 60), "Wi-Fi coverage of an office floor", font=c.font(58, 700), fill=th["text"], anchor="lt")
    d.text((70, 134), "5 GHz · 3 access points", font=c.font(44), fill=th["muted"], anchor="lt")

    x0, x1, y0, y1 = 800, 1520, 1074, 1104
    img.paste(c.color_bar(x1 - x0, y1 - y0), (x0, y0))
    d.rectangle((x0 - 1, y0 - 1, x1, y1), outline=th["line"])
    d.text((x0, y0 - 14), "Received power in dBm", font=c.font(42), fill=th["text"], anchor="lb")
    for p in (-70, -60, -50, -40):
        x = x0 + (p - P_MIN) / (P_MAX - P_MIN) * (x1 - x0)
        d.line((x, y1, x, y1 + 8), fill=th["muted"], width=2)
        text = f"−{-p}" if p > P_MIN else f"< −{-p}"
        d.text((x, y1 + 12), text, font=c.font(42), fill=th["muted"], anchor="mt")
    c.save_webp(img, "coverage", theme)


if __name__ == "__main__":
    if c.IN_BLENDER:
        draw()
    else:
        compute()
        for theme in c.THEMES:
            c.run_blender(__file__, theme)
            label(theme)
