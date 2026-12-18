# Figures of the landing page

These scripts make the three figures of the landing page and the link-preview image. All numbers, patterns and positions that look like results come from Quadriga-Lib; Blender draws them, and Pillow adds the labels. The captions and alt texts are in [website_builder/templates/landing.html](../../website_builder/templates/landing.html), the format and style rules in the [design system](../../website_builder/design_system/README.md#6-showcase-figures).

| Script | Makes | Library functions |
|---|---|---|
| `indoor_coverage.py` | `coverage-light.webp`, `coverage-dark.webp`: Wi-Fi received power on an office floor | `RTtools.calc_diffraction_gain`, `cube`, `obj_read`, `mesh_check`, `triangle_mesh_segmentation` |
| `beam_sweep.py` | `antenna-light.webp`, `antenna-dark.webp`: 15 beams of a 16 × 16 panel | `arrayant.generate_antenna` |
| `fading_surface.py` | `fading-light.webp`, `fading-dark.webp`: a channel over time and frequency | `channel.cdl`, `channel.freq_response`, `arrayant.generate_antenna` |
| `og_card.py` | `og-card.png`: the image that messengers show for a shared link | none, uses the dark render of `indoor_coverage.py` |

`common.py` holds what the scripts share: color map, theme colors, fonts, Blender helpers and WebP output.

## Run

The scripts need Python with `quadriga_lib`, `numpy`, `matplotlib` and `Pillow` (for example a conda environment) and Blender 5 as `blender` on the path. Run them from any folder:

```bash
python tools/landing_page/indoor_coverage.py
python tools/landing_page/beam_sweep.py
python tools/landing_page/fading_surface.py
python tools/landing_page/og_card.py        # after a full run of indoor_coverage.py
```

- Each figure takes up to two minutes with a GPU. Blender uses OptiX if there is one, else CUDA, else the CPU, which takes longer.
- `--draft` makes a fast version of a figure with coarse rendering, for work on the scene. Its WebP files go to `build/landing_page/`, and the website files stay as they are.
- The page figures go to `website_builder/static/img/landing/`, the preview image to `website_builder/static/img/`. Work files go to `build/landing_page/`, which git ignores.
- The labels use IBM Plex Sans from `website_builder/static/fonts/`. Converting it needs `fontTools` and `brotli`, in the running Python or in `/usr/bin/python3`. Without them the labels are in DejaVu Sans, and the script prints a message.

## What the figures simplify

**Office floor**

- The floor is invented. Its materials come from the built-in ITU-R P.2040 table; partitions are solid plasterboard, which has a lower loss than a real stud wall, and cabinets and racks are solid metal boxes. There is no floor slab and no ceiling.
- The power contains the direct path with its losses in objects and the diffraction around them, but no reflections and no scattering. A measured floor would show more power in the shadows, and ripple.
- Each point shows the strongest of three access points with 20 dBm and isotropic antennas at 5.25 GHz, without interference. The receivers are 1 m above the floor; the map is drawn on the floor.
- Walls are drawn cut at 1.25 m, but simulated with the full height of 2.8 m. Power below −70 dBm has the color of −70 dBm.

**Beams**

- The 15 beams are alternatives: the panel radiates one at a time. They are drawn together only for the picture, and their grid is not a codebook of a standard.
- Length and color show the gain, linear in dB from 12 to 32 dBi. Weaker side lobes are left out. The length is not a range.
- The gain follows the convention of TR 38.901: 8 dBi element gain plus 24 dB array gain. The outer beams are weaker because of the element pattern.
- The element positions come from the library, enlarged. Panel body, ground and handsets are decoration and not to scale; the handsets stand where four of the lower beams meet the ground.

**Fading surface**

- Height and color show the power of one antenna pair relative to its mean. Values below −20 dB are cut off, about 1 % of the samples.
- CDL-C is a link-level model with fixed clusters: there is no path loss and no shadow fading, and no new clusters appear along the way, which is 0.9 m long.
- Seed, speed, bandwidth and delay spread are fixed; the last three were chosen so that several fades fit along each axis.
- The surface is lit, so its colors differ slightly from the color bar.
