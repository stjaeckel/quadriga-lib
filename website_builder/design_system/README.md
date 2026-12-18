# Quadriga-Lib design system

This folder describes how Quadriga-Lib looks: the website, the showcase figures on it, and the visuals made for talks and other media. It is written for anyone who makes a new visual, a person or an AI session, so that the result fits what exists. It says what things look like and what a visual may claim; how to produce a figure (scripts, rendering) is in [tools/landing_page/README.md](../../tools/landing_page/README.md).

- **Sources of truth.** The values below are copied from [site.css](../static/css/site.css) and [site-dark.css](../static/css/site-dark.css) (website) and from [tools/landing_page/common.py](../../tools/landing_page/common.py) (figures). If this page and those files disagree, the files win; correct this page.
- **Specimen.** [specimen.html](specimen.html) shows the colors, type, components, logo and figures with the real stylesheet, in both themes. Open it in a browser (it needs no build), or look at a screenshot of it, before you start.
- **Decided and proposed.** Sections marked *proposed* are defaults derived from the decided rules for media that have none yet. Follow them unless the task says otherwise, and say in the result where you did.

## 1. Character

Calm, technical, precise. The site looks like the documentation of a scientific library that engineers already know (Material for MkDocs, the Polars guide): a green bar, white or near-black pages, one typeface family, few boxes. The showcase figures are the one place where the site is spectacular, and they earn it with real data: every value in them comes from the library.

- Green shows the lineage from the QuaDRiGa channel model and is the only brand color. A warm tone appears only on objects inside figures (furniture, antenna elements), never in the interface.
- One idea per visual, said in a short title. The caption under it carries the honest details.
- Light and dark are equal: every visual exists in both, or works on both.
- Phones first: the typical visitor heard a talk and opens the page on a phone, at 360 to 390 px.

## 2. Logo

The mark is a stylized antenna with wavefronts, drawn in one color. Files: [templates/_logo.svg](../templates/_logo.svg) (for inline use, `fill="currentColor"`), [static/img/favicon.svg](../static/img/favicon.svg) (switches color with the device theme), [logo/quadriga-lib-logo.svg](../logo/quadriga-lib-logo.svg) (Inkscape source), [logo/quadriga-lib-logo1024.png](../logo/quadriga-lib-logo1024.png) (transparent, for raster work).

| Background | Logo color |
|---|---|
| Green bar (`--bar`) | `#ffffff` |
| Light (`#ffffff`) | `#2e7d46` |
| Dark (`#0b120e`) | `#7fd197` |

- The name is written "Quadriga-Lib" in running text and next to the mark, in IBM Plex Sans 600 (header) or 700 (og-card). In code and package names it is `quadriga-lib` and `quadriga_lib`.
- Next to the name, the mark is about as tall as the cap height plus descender of the name (header: 30 px mark at 19 px text; og-card: 104 px mark at 76 px text), with a gap of about a third of the mark.
- The shape and the single color stay as they are: no gradients, outlines, shadows or second colors, and no rotation.

## 3. Color

### 3.1 Interface colors

Each color is a CSS custom property; the dark theme replaces the values. Contrast ratios are measured with the WCAG 2.2 formula against `--bg` unless noted; all text pairs pass AA (4.5:1).

| Token | Light | Dark | Use | Contrast light / dark |
|---|---|---|---|---|
| `--bg` | `#ffffff` | `#0b120e` | Page background, figure background | |
| `--fg` | `#13241a` | `#e3ece5` | Body text, figure titles | 16.2 / 15.7 |
| `--muted` | `#4b5f52` | `#b0c2b5` | Secondary text, captions, labels, figure subtitles | 6.9 / 10.1 |
| `--line` | `#dfe7e1` | `#2a3a30` | Borders, rules, dividers, figure frames | |
| `--bar` | `#2e7d46` | `#24603a` | Header bar, filled buttons (light) | white text 5.1 / 7.5 |
| `--bar-hover` | `#24603a` | `#2e7d46` | Hover of filled buttons | |
| `--pitch` | `#eaf4ec` | `#1d3a28` | Landing pitch area, note boxes, current index item, available-language pills | |
| `--link` | `#2a7341` | `#7fd197` | Links, current tab, outlined buttons; the accent green in figures | 5.8 / 10.4; on `--pitch` 5.1 / 6.8 |
| `--link-hover` | `#1c5230` | `#a6e3b7` | Link hover | |
| `--surface` | `#f3f6f4` | `#16221a` | Code blocks, table headers, footer | `--muted` on it 6.3 / 8.8 |
| `--card` | `#ffffff` | `#111b15` | Cards, tab bars | |
| `--btn-fg` | `#ffffff` | `#0b120e` | Text on filled buttons (dark: the button is `--link`) | dark 10.4 |
| `--focus` | `#b8860b` | `#f2c14e` | Focus ring, 3 px; deliberately not green | 3.3 / 11.3 |
| `--warn-bg` / `--warn-fg` | `#fff1dc` / `#7a3d00` | `#3a2a12` / `#f5c98a` | "Experimental" badge, warning notes | 7.6 / 9.0 |
| `--ph-bg` / `--ph-fg` | `#fff4c2` / `#5c4400` | `#4a3d0c` / `#ffe9a3` | Gap marker for unfinished text; never on the live site | |

Code colors, measured on `--surface`:

| Token | Light | Dark | Tokens | Contrast light / dark |
|---|---|---|---|---|
| `--c-kw` | `#8a1f9a` | `#e3a6f0` | Keywords | 7.0 / 8.6 |
| `--c-ty`, `--c-fn` | `#1659b5` | `#8cc8ff` | Types, function names | 6.2 / 9.3 |
| `--c-st` | `#2a7341` | `#a5e8b8` | Strings | 5.3 / 11.6 |
| `--c-nu` | `#a3510a` | `#f3b37a` | Numbers | 5.2 / 9.0 |
| `--c-cm` | `#5d6b62` | `#93a598` | Comments, in italics | 5.2 / 6.3 |

In the dark theme the header bar stays green, the pitch area becomes a lifted dark green, and filled buttons and the current pill turn light green (`--link`) with dark text. Components use the tokens, never literal colors; the exceptions are white text on the green bar and buttons, and the print styles.

### 3.2 Data color map

All showcase figures use one sequential map, the same in both themes, from low to high values:

`#0c1b2b` → `#10424f` → `#1a7460` → `#3fab56` → `#b2dc4c` → `#fdf6ad`

It runs from a blue-black through the brand greens to a pale yellow, rises steadily in lightness, and does not depend on telling red from green. Interpolate linearly in sRGB between the six stops (`color_map` in `common.py`). In Blender, convert to linear color and render with the view transform "Standard", so the colors on screen match the color bar.

- Fix the limits of the scale for the whole figure, and for every frame of an animation; clip values outside and say so on the color bar ("< −70").
- Every map that carries a value has a color bar with the quantity and its unit.
- On the dark background the lowest values merge with the background. That is intended for power (no signal looks like nothing); where the low end matters, draw a thin `--line` outline around the field.

### 3.3 Accents in figures

- Brand green `#2e7d46` (light) and `#7fd197` (dark) may mark the antenna, transmitter or the object of interest.
- Objects in 3D scenes are neutral greens and greys, with one warm tone for things people recognize: fabric in Blender base color (0.80, 0.42, 0.22), copper antenna elements (0.80, 0.56, 0.28), light wood (0.66, 0.56, 0.44). These tones stay small in area.
- Labels on top of a picture (such as "AP") are in `--fg` with a 4 px outline in `--bg`, so they stay readable on any color of the map.

### 3.4 Categorical colors (proposed)

No showcase figure has needed categories yet. When one does (users, sites, beams to tell apart), use at most four, in this order; each passes 4.5:1 on its background.

| Order | Light | Dark | Source |
|---|---|---|---|
| 1 | `#2a7341` | `#7fd197` | `--link` |
| 2 | `#1659b5` | `#8cc8ff` | `--c-ty` |
| 3 | `#a3510a` | `#f3b37a` | `--c-nu` |
| 4 | `#8a1f9a` | `#e3a6f0` | `--c-kw` |

With more than four groups, use labels or small multiples rather than more colors. Do not combine categorical colors with the data color map in one picture.

### 3.5 Tutorial plots and drawings

Tutorials deliberately do not use the brand colors. Their plots are matplotlib with its defaults (the tab10 colors `#1f77b4`, `#ff7f0e`, `#2ca02c`, `#d62728`, `#9467bd`, ..., DejaVu Sans), because readers run the code and get exactly those plots. Hand-made drawings in `tutorials/drawings/` match them: white background, text `#222222`, secondary text `#555555`, lines `#999999`, tab10 for the colored elements, DejaVu Sans, about 1000 px wide. In the dark theme the site shows both on a slightly dimmed white sheet. The rules are in [tutorials/README.md](../../tutorials/README.md) ("Figures").

## 4. Type

| Role | Typeface | Weights |
|---|---|---|
| Text, headings, figure labels | IBM Plex Sans | 400, 400 italic, 500, 600, 700 |
| Code, function names, versions, years | IBM Plex Mono | 400, 500 |
| Fallback | `system-ui, -apple-system, "Segoe UI", sans-serif` and `ui-monospace, "SFMono-Regular", Consolas, monospace` | |

The fonts are self-hosted in [static/fonts](../static/fonts) (woff2, SIL Open Font License 1.1, Latin subset). `common.py` converts them to TTF for Pillow (needs `fontTools` and `brotli`). The Latin subset has `−` (U+2212, use it for minus signs), `×`, `·`, `°`, `±`, `µ`, `²`, but no Greek letters (λ, τ, φ), no arrows and no `≤ ≥ √ ∞`. In a figure, write such symbols in another font that has them (for example DejaVu Sans), or avoid them; on the web page they fall back to the system font.

Website type scale (root 16 px):

| Size | Use |
|---|---|
| 13 px | Labels, captions, uppercase group labels (weight 600, letter spacing 0.06 em, `--muted`) |
| 14 px | Sidebar, tables, footer, tabs |
| 16 px | Body text, line height 1.6 |
| 18 px | Lead text, function brief, h3 |
| 22 px | Function names (Mono 500) |
| 24 px / 28 px | h2 / API section titles |
| 32 px | h1 |
| 28 to 44 px | Landing headline, `clamp(1.75rem, 1.2rem + 2.4vw, 2.75rem)`, weight 700, line height 1.15 |

Headings are weight 600 with line height 1.25. Sentence case everywhere: "Why Quadriga-Lib", "Learn channel modeling step by step"; uppercase only for the small group labels and the "experimental" badge.

## 5. Website layout and components

- **Spacing:** 4 px base: 4, 8, 12, 16, 24, 32, 48, 64 px. Side gutter 16 px, 24 px from 600 px, 32 px from 960 px.
- **Breakpoints:** written mobile first; phone below 600 px, tablet 600 to 959 px, desktop from 960 px; smallest supported width 360 px. The header shows its tabs in one row from 64 em (1024 px), and a menu below that.
- **Widths:** page frame at most 1300 px; main column at most 900 px (about 105 characters of code); sidebar 280 px with a 48 px gap, from 960 px.
- **Radii:** 4 px for buttons, inline code and small parts; 6 px for code blocks, tables, inputs; 10 px for cards, figure frames and tutorial rows; pills fully rounded.
- **Depth:** no shadows. Cards and boxes have a 1 px `--line` border, which turns `--link` on hover (0.15 s, the only transition on the site).
- **Header:** sticky green bar, 56 px: logo and name, the section tabs (current tab white, weight 600, 2 px white underline; the others at 88 % opacity), GitHub icon, light/dark switch.
- **Buttons:** at least 44 px high, weight 600. Filled: `--bar` with white text. Outlined: `--link` border and text.
- **Cards:** `--card`, 1 px border, 24 px padding. A link card shows its label on top in `--link` with " →".
- **Pills** (languages of a function or tutorial): 28 px high. Dark green filled for the variant shown, light green (`--pitch`) for the others that exist, dashed grey for a missing one.
- **Note boxes:** 4 px left border in `--link` on `--pitch`, or `--warn-fg` on `--warn-bg` for warnings, bold first line as title.
- **Code blocks:** `--surface`, 1 px border, radius 6 px, Plex Mono 13.5 px, line height 1.55, scroll sideways inside the box; a "Copy" button in the corner.
- **Language tabs:** Python, MATLAB / Octave, C++, built from radio buttons; the selected tab is `--link` with a 2 px underline.
- **Figure slots:** 1 px frame, radius 10 px, aspect ratio 4 : 3, caption below in 13 px `--muted`.
- **Proof lines** (landing): short lines, each after an 8 px green dot.
- **Accessibility:** WCAG 2.2 AA contrast in both themes; a 3 px `--focus` ring with 2 px offset on keyboard focus; touch targets at least 44 px; every page works without JavaScript.

The landing page shows the composition: a full-width pitch area on `--pitch` (headline, lead, buttons, proof lines, hero figure right from 960 px), then sections with an h2 and a muted one-line intro, cards in grids of three, and two figures next to the quick start, the tutorials and the API reference.

## 6. Showcase figures

The landing page has three: the office floor (`coverage`), the beam fan (`antenna`) and the fading surface (`fading`), in [static/img/landing](../static/img/landing), made by the scripts in [tools/landing_page](../../tools/landing_page/README.md). New showcase figures follow them.

### 6.1 Format

- 1600 × 1200 px (4 : 3), filling the frame; nothing is cropped by the page.
- Two variants, `<name>-light.webp` on `#ffffff` and `<name>-dark.webp` on `#0b120e` (render with a transparent background and composite onto the theme color). Same data, same color map, same layout; only background, text, lines and object materials change.
- WebP at quality 90, at most 150 kB each.
- Shown about 360 px wide on a phone: text at least 28 px high at 1600 px (in practice 36 to 44 px), few words, no lines thinner than about 3 px. Check a copy scaled to 360 px before calling a figure done.

### 6.2 Composition

- **Title block, top left**, starting at about (70, 60) px: a title of four to seven words in Plex Sans 600 or 700 at 54 to 58 px in the theme's text color, saying what the picture shows ("Wi-Fi coverage of an office floor", "One panel, 15 beams to choose from"). Below it, at about 36 to 44 px in the muted color, the key parameters separated by " · " ("5 GHz · 3 access points", "3GPP TR 38.901 · 16 × 16 elements · 28 GHz").
- **Color bar** in a free corner, top right or bottom right: a label with quantity and unit above it (40 to 42 px, text color), the bar 26 to 30 px high and 390 to 720 px wide, tick values below it in the muted color.
- **The scene** fills the rest, seen from slightly above at an angle so its depth reads at once; the camera leaves the title block and the color bar free.
- **Lighting:** soft area lights, no hard shadows on the data, no glow. Data surfaces are partly emissive, so that the shading changes the map colors only a little.
- **3D only for real dimensions:** use 3D when the data has them (a floor plan with walls, a beam pattern in space, power over time and frequency). Otherwise a clean 2D plot in the same colors and fonts.

### 6.3 Caption and alt text

Each figure on a page has a caption of at most about 25 words under it: what is shown, the key parameters, what the simulation leaves out where that matters ("direct and diffracted paths, no reflections"), and the library function that made it in code style (`RTtools.calc_diffraction_gain`). The alt text describes what the picture shows, in plain words, without formulas.

### 6.4 Link-preview image

`static/img/og-card.png`, 1200 × 630, dark theme: logo in `#7fd197` and "Quadriga-Lib" in Plex Sans 700 top left, the tagline in Plex Sans 400 at 54 px below it, a showcase render cut off by the right edge. Made by `tools/landing_page/og_card.py`.

## 7. What a visual may claim

These rules apply to every figure, caption and animation, and they outrank looks.

- **Real data.** Every number, field, pattern or position that looks like a simulation result comes from a Quadriga-Lib function with fixed seeds, and the script that made it is kept. Buildings, furniture, lighting, labels and decoration are free, and are not to scale unless said so.
- **Name the method honestly.** `calc_diffraction_gain` gives direct and diffracted power without reflections: it is not "ray tracing" and not a full "coverage map". A model with fixed clusters has no path loss; say what is left out.
- **No speed numbers** and no comparisons with other tools on the site. No claims about users.
- **Scope of results.** The calibration result is "calibrated against 3GPP results, scripts included", linked to the report; claims beyond the tested configurations are not made.
- **Wording.** American English (color, modeled). QuaDRiGa is named only as the model the library builds on. Python examples use `import quadriga_lib as qd`.
- Do not use scenes, data or models from client projects, or the OBJ files of the QuaDRiGa tutorials (their license is non-commercial).

## 8. Other media (proposed)

Decided so far: the website and the link-preview image. For other media these defaults apply until a first job settles them.

| Medium | Size | Theme | Text | Notes |
|---|---|---|---|---|
| Slides | 1920 × 1080 (16 : 9) | Dark by default for talks, light for printed handouts; ask | at least 36 px at 1080 px height | Title block as in 6.2, scaled by 1080 / 1200; may carry a little more labeling, since there is no caption; PNG, or SVG/PDF for 2D plots |
| Talk opener | 1920 × 1080 | Dark | One title at most | One strong showcase picture, legible in a second; logo and name small in a corner |
| Social card | 1200 × 630 | Dark | Tagline at least 48 px | Same layout as the og-card |
| Square post | 1080 × 1080 | Either | at least 40 px | Title block top left, scene below |
| Video | 1920 × 1080, or 1600 × 1200 for a web slot | Both, as for figures | as for the still | See section 9 |

The color map, fonts, title block and the rules of section 7 are the same in every medium. Slides that show a library result name the function on the slide or in the speaker notes.

## 9. Motion (proposed)

The website itself has no motion apart from the border transition on cards, and keeps it that way. Animated content (a video or an animated figure) is new; these rules follow from the decided ones or are proposed for the first animation job.

Follow from the decided rules:

- Every frame obeys section 7; the time axis is real (simulated time, a real parameter sweep) or labeled as illustrative.
- The color map keeps fixed limits over the whole animation.
- Light and dark variants, like the figures.
- On the website, an animation respects `prefers-reduced-motion` (it then shows the still), does not autoplay with sound, and a loop longer than a few seconds has a pause control.
- The first frame, or a chosen poster frame, works as a still figure with the same title block.

Proposed:

- Motion explains one quantity: a beam sweeping, a user walking through a fading field, power building up as sites are added. No decorative motion, no camera moves without a reason, no spinning logos.
- Calm pacing: camera moves slow and eased (ease-in-out), at least 2 s per move; text stays on screen long enough to read twice.
- Short: 5 to 20 s for a web loop, up to about 60 s for a talk.
- Formats: MP4 (H.264) and WebM, 30 fps, plus the poster frame as WebP; for the web at most about 2 MB per variant unless the page allows more.

## 10. Avoid

- Rainbow or jet color maps, red against green, more than one sequential map in a picture.
- 3D without a third data dimension; perspective that hides values; glow, lens flares, drop shadows, gradients behind text.
- Decorative text, long labels inside figures, text below 28 px at 1600 px width.
- Colors outside the tokens in the interface; a second brand color.
- Stock photos, clip art, generic "network" icons, AI-generated imagery presented as results.
- The old "Q" letter icon: it was retired and removed.

## 11. Files

| Path | What |
|---|---|
| [static/css/site.css](../static/css/site.css), [site-dark.css](../static/css/site-dark.css) | All interface tokens and components (source of truth) |
| [tools/landing_page/common.py](../../tools/landing_page/common.py) | Figure themes, color map, fonts, Blender helpers, WebP output (source of truth for figures) |
| [tools/landing_page/](../../tools/landing_page/README.md) | The scripts of the three landing figures and the og-card: examples for new figures |
| [static/img/landing/](../static/img/landing) | The landing figures, light and dark |
| [static/fonts/](../static/fonts) | IBM Plex Sans and Mono, woff2, with the license |
| [logo/](../logo), [templates/_logo.svg](../templates/_logo.svg), [static/img/favicon.svg](../static/img/favicon.svg) | The logo |
| [templates/landing.html](../templates/landing.html) | The landing page: composition, captions, alt texts |
| [specimen.html](specimen.html) | Everything above on one page, rendered with the real stylesheet |
