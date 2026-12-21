#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
# Part of quadriga-lib — see LICENSE for terms.

"""Link-preview image of the website (website_builder/static/img/og-card.png, 1200 x 630).

Usage:  python tools/landing_page/og_card.py        (after indoor_coverage.py, whose dark render it uses)
"""

import os

from PIL import Image, ImageDraw

import common as c

TAGLINE = ("Realistic radio", "channels for mobile", "and Wi-Fi network", "simulation")


def main():
    th = c.THEMES["dark"]
    img = Image.new("RGBA", (1200, 630), th["bg"])

    # office floor without labels, right of the text and cut off by the right edge
    floor = Image.open(c.work_file("indoor_coverage-dark.png")).convert("RGBA").resize((1000, 750), Image.LANCZOS)
    img.alpha_composite(floor, (505, -60))

    logo = Image.open(os.path.join(c.REPO, "website_builder", "logo", "quadriga-lib-logo1024.png")).convert("RGBA")
    logo.thumbnail((104, 104), Image.LANCZOS)
    img.paste("#7fd197", (56, 52), logo.getchannel("A"))            # link color of the dark theme

    d = ImageDraw.Draw(img)
    d.text((182, 102), "Quadriga-Lib", font=c.font(76, 700), fill=th["text"], anchor="lm")
    for i, line in enumerate(TAGLINE):
        d.text((56, 322 + 66 * i), line, font=c.font(54), fill=th["text"], anchor="ls")

    path = os.path.join(c.STATIC, "img", "og-card.png")
    img.convert("RGB").save(path, optimize=True)
    print(f"{os.path.relpath(path, c.REPO)}: {os.path.getsize(path) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
