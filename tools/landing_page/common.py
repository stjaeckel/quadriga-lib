# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

"""Parts shared by the figure scripts of the landing page: colors, fonts, Blender helpers and WebP output.

Each figure script runs twice: in Python it computes the data, starts Blender with itself as the script, and adds the
labels; inside Blender (IN_BLENDER) it builds the scene and renders it.
"""

import json
import os
import subprocess
import sys

import numpy as np

try:
    import bpy
    from mathutils import Vector
    IN_BLENDER = True
except ImportError:
    from PIL import Image, ImageFont
    IN_BLENDER = False

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = os.path.join(REPO, "build", "landing_page")             # work files
STATIC = os.path.join(REPO, "website_builder", "static")
SIZE = (1600, 1200)
DRAFT = "--draft" in sys.argv                                   # fast render, output stays in BUILD

THEMES = {"light": dict(bg="#ffffff", text="#13241a", muted="#4b5f52", line="#dfe7e1"),
          "dark": dict(bg="#0b120e", text="#e3ece5", muted="#b0c2b5", line="#2a3a30")}
COLOR_MAP = ["#0c1b2b", "#10424f", "#1a7460", "#3fab56", "#b2dc4c", "#fdf6ad"]      # low to high, both themes


def work_file(name):
    os.makedirs(BUILD, exist_ok=True)
    return os.path.join(BUILD, name)


# ---------------------------------------------------------------------------------------------------- colors

def rgb(color):
    """"#rrggbb" to sRGB values from 0 to 1"""
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def color_map(t):
    """Values from 0 to 1 to sRGB colors, shape (..., 3)"""
    stops = np.array([rgb(c) for c in COLOR_MAP])
    return np.stack([np.interp(t, np.linspace(0, 1, len(stops)), stops[:, i]) for i in range(3)], axis=-1)


def linear(color):
    """sRGB to the linear colors of Blender"""
    return np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------------------------------- pictures (Pillow)

def font(size, weight=500):
    """IBM Plex Sans of the website, converted from woff2 once; DejaVu Sans if that fails"""
    ttf = work_file(f"ibm-plex-sans-{weight}.ttf")
    woff2 = os.path.join(STATIC, "fonts", f"ibm-plex-sans-latin-{weight}-normal.woff2")
    code = ("import sys; from fontTools.ttLib import TTFont; "
            "f = TTFont(sys.argv[1]); f.flavor = None; f.save(sys.argv[2])")
    for python in (sys.executable, "/usr/bin/python3"):         # needs fontTools with brotli
        if not os.path.exists(ttf) and os.path.exists(python):
            subprocess.run([python, "-c", code, woff2, ttf], capture_output=True)
    if os.path.exists(ttf):
        return ImageFont.truetype(ttf, size)
    print("IBM Plex Sans not available (install fontTools and brotli), using DejaVu Sans")
    import matplotlib
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)


def color_bar(width, height):
    return Image.fromarray((color_map(np.linspace(0, 1, width)) * 255).astype(np.uint8)[None].repeat(height, axis=0))


def load_render(name, theme):
    """Render on the background color of the theme"""
    render = Image.open(work_file(f"{name}-{theme}.png")).convert("RGBA").resize(SIZE, Image.LANCZOS)
    img = Image.new("RGBA", SIZE, THEMES[theme]["bg"])
    img.alpha_composite(render)
    return img


def save_webp(img, name, theme, folder=os.path.join(STATIC, "img", "landing")):
    folder = BUILD if DRAFT else folder
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}-{theme}.webp")
    img.convert("RGB").save(path, quality=90, method=6)
    print(f"{os.path.relpath(path, REPO)}: {os.path.getsize(path) / 1e3:.0f} kB")


def run_blender(script, theme):
    """Run a figure script inside Blender"""
    cmd = ["blender", "-b", "--factory-startup", "--python-exit-code", "1", "-P", os.path.abspath(script), "--", theme]
    res = subprocess.run(cmd + ["--draft"] * DRAFT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode:
        sys.exit(res.stdout + "\nBlender failed")


# ---------------------------------------------------------------------------------------------------- Blender

def blender_theme():
    return sys.argv[sys.argv.index("--") + 1]


def new_scene(world_color, world_strength):
    """Empty scene with the render settings; uses OptiX if there is one, else CUDA, else the CPU"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
        except TypeError:                                       # not in this Blender build
            continue
        prefs.refresh_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            if kind == "OPTIX":
                sc.cycles.denoiser = "OPTIX"
            break
    sc.cycles.use_denoising = True
    sc.cycles.samples = 48 if DRAFT else 384
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 8, 16
    sc.view_settings.view_transform = "Standard"                # keeps the colors of the color map
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y = SIZE
    sc.render.resolution_percentage = 50 if DRAFT else 100
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
    sc.world = bpy.data.worlds.new("world")
    sc.world.use_nodes = True
    background = sc.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (*world_color, 1)
    background.inputs["Strength"].default_value = world_strength
    return sc


def render(name):
    bpy.context.scene.render.filepath = work_file(f"{name}-{blender_theme()}.png")
    bpy.ops.render.render(write_still=True)


def material(color, rough=0.5, metal=0.0, emission=0.0, emission_color=None):
    m = bpy.data.materials.new("material")
    m.use_nodes = True
    inputs = m.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = (*color, 1)
    inputs["Roughness"].default_value, inputs["Metallic"].default_value = rough, metal
    inputs["Emission Color"].default_value = (*(emission_color or color), 1)
    inputs["Emission Strength"].default_value = emission
    return m


def data_material(rough, emission):
    """Surface in the colors of the mesh (mesh_object), part of it as emission, so that shading changes them less"""
    m = material((1, 1, 1), rough, emission=emission)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = "color"
    for name in ("Base Color", "Emission Color"):
        links.new(color.outputs["Color"], nodes["Principled BSDF"].inputs[name])
    return m


def mesh_object(verts, faces, mat, values=None):
    """Mesh from arrays; values from 0 to 1 per vertex color it with the color map and make it smooth"""
    mesh = bpy.data.meshes.new("mesh")
    mesh.from_pydata(np.asarray(verts).tolist(), [], np.asarray(faces).tolist())
    mesh.update()
    if values is not None:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
        colors = np.c_[linear(color_map(values)), np.ones(len(values))]
        mesh.color_attributes.new("color", "FLOAT_COLOR", "POINT").data.foreach_set("color", colors.ravel())
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("mesh", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def box(center, size, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.scale = size
    obj.data.materials.append(mat)
    return obj


def cylinder(center, radius, height, mat):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=height, location=center, vertices=48)
    bpy.context.object.data.materials.append(mat)
    return bpy.context.object


def look_at(obj, location, target):
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()


def area_light(location, target, energy, size, color=(1, 1, 1), shadow=True):
    light = bpy.data.lights.new("light", "AREA")
    light.energy, light.size, light.color, light.use_shadow = energy, size, color, shadow
    obj = bpy.data.objects.new("light", light)
    bpy.context.scene.collection.objects.link(obj)
    look_at(obj, location, target)


def camera(location, target, lens):
    sc = bpy.context.scene
    sc.camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    sc.collection.objects.link(sc.camera)
    look_at(sc.camera, location, target)
    sc.camera.data.lens, sc.camera.data.clip_end = lens, 500
    bpy.context.view_layer.update()
    return sc.camera


def save_pixels(name, points):
    """Write where the camera sees the points {key: (x, y, z)}, in pixels from the top left, for the labels"""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene
    view = {key: world_to_camera_view(sc, sc.camera, Vector(p)) for key, p in points.items()}
    with open(work_file(f"{name}-pixels.json"), "w") as f:
        json.dump({key: (v.x * SIZE[0], (1 - v.y) * SIZE[1]) for key, v in view.items()}, f)


def load_pixels(name):
    with open(work_file(f"{name}-pixels.json")) as f:
        return json.load(f)
