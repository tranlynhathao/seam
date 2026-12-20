---
name: Seam
description: Panoramas stitched on your GPU by six versions of one pipeline, each checked byte for byte against the first.
colors:
  ground: "#f2f1ec"
  paper: "#fcfbf8"
  sunk: "#e6e4dd"
  ink: "#17140f"
  ink-2: "#45403a"
  muted: "#5f5950"
  easel: "#f2c318"
  select-fill: "#fbefb6"
  mark: "#b8121f"
  mark-bg: "#fbe3e1"
  ground-dark: "#100e0c"
  paper-dark: "#1a1714"
  sunk-dark: "#26221d"
  ink-dark: "#f1ebe1"
  ink-2-dark: "#cfc6b8"
  muted-dark: "#a89e90"
  easel-dark: "#e8a33a"
  mark-dark: "#ff7b6e"
  inlier: "#f5c518"
  outlier: "#ff6b5e"
typography:
  display:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "clamp(3.25rem, 2rem + 5vw, 6rem)"
    fontWeight: 800
    lineHeight: 0.8
    letterSpacing: "-0.01em"
    fontVariation: "'wdth' 62"
  headline:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "clamp(1.5rem, 1.15rem + 1.2vw, 2.125rem)"
    fontWeight: 750
    lineHeight: 1.15
    fontVariation: "'wdth' 72"
  title:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 800
    lineHeight: 1.05
    fontVariation: "'wdth' 72"
  body:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.55
  data:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.4
    fontFeature: "'tnum', 'zero'"
  label:
    fontFamily: "Archivo, system-ui, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 650
    letterSpacing: "0.06em"
rounded:
  none: "0"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    typography: "{typography.title}"
    rounded: "{rounded.none}"
    padding: "0 1.25rem"
    height: "3.25rem"
  button-primary-dark:
    backgroundColor: "{colors.ink-dark}"
    textColor: "{colors.ground-dark}"
    rounded: "{rounded.none}"
  button-secondary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "0 1rem"
    height: "2.75rem"
  segment-selected:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    rounded: "{rounded.none}"
    height: "2.75rem"
  scene-selected:
    backgroundColor: "{colors.select-fill}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
  easel:
    backgroundColor: "{colors.easel}"
    rounded: "{rounded.none}"
    padding: "clamp(0.625rem, 2.2cqi, 1.5rem)"
---

# Design System: Seam

The standalone demo page (`web/index.html`) and the component it mounts (`web/src/app.js`, `web/src/app.css`). The colours and type here are the standalone page's own identity, the `--seam-*` tokens. Inside the portfolio the same component takes the portfolio's `--global-*` tokens instead: `app.css` reads every value as `var(--seam-X, var(--global-Y, fallback))`.

Written from the build of 2026-12-19.

## Overview

**Creative North Star: "The darkroom test strip"**

The panorama is printed like a test strip: six bands side by side, one from each version's own output, each labelled with its time. Every version matches V0 byte for byte, so the bands join into one print, and when every check has passed the hairlines between them fade out. The page around the print is the darkroom: in daylight a fibre print on a yellow easel, in dark mode the same room under the safelight.

The rest is an instrument panel set in type and rules: a ladder of versions, a verification matrix and a stage table, with right-aligned tabular figures and no boxes around sections. Density is that of a data sheet. Colour is scarce: the easel yellow frames the print and the header, red only marks a failure.

**Key Characteristics:**
- One print, six bands, seams that vanish when everything matches.
- Easel yellow (amber at night) only around the print and in the header.
- Square corners everywhere; rules, not boxes.
- Archivo throughout: condensed heavy for display, normal width for the interface.
- Numbers right-aligned in tabular figures; every total the sum of its rows.

## Colors

A warm print white and a silver black, an easel yellow, and a grease-pencil red kept for marks.

### Primary
- **Easel Yellow** (#f2c318): the header band and the frame around the print. Never on text, controls or charts. Dark mode: **Safelight Amber** (#e8a33a).

### Neutral
- **Darkroom Wall** (#f2f1ec): the page ground. Dark: #100e0c.
- **Fibre Print** (#fcfbf8): the print's paper, scene tiles and the secondary button. Dark: #1a1714.
- **Developer Tray** (#e6e4dd): image placeholders, hover fills. Dark: #26221d.
- **Silver Black** (#17140f): text, the primary button, selected segments, bars. Dark: print white #f1ebe1.
- **Ink 2** (#45403a), **Muted** (#5f5950): secondary and tertiary text (9.1:1 and 6.1:1 on the ground). Dark: #cfc6b8 and #a89e90.
- **Selected Fill** (#fbefb6): a pale easel tint behind the chosen scene. Dark: print white at 7%.
- Rules: Silver Black at 14% (row dividers) and 32% (strong rules, segment borders); dark: print white at 13% and 32%.

### Marks
- **Grease Pencil** (#b8121f on #fbe3e1): a version that differs from V0, a failed run, an error message. Dark: #ff7b6e.
- **Inlier** (#f5c518) and **Outlier** (#ff6b5e): match lines drawn over photographs, the same in both themes.

### Named Rules
**The Easel Rule.** Yellow (amber) frames the print and fills the header band, nothing else. Controls are silver black by day and print white by night.

**The Red Pencil Rule.** Red appears only when something differs or fails. A page where everything matches V0 has no red on it.

## Typography

**Display Font:** Archivo, variable (wght 400–800, wdth 62–100), self-hosted from `web/fonts/archivo.woff2` (fallback system-ui).
**Body Font:** Archivo at normal width.

**Character:** One family at two widths: condensed and heavy for names and headings, plain for everything read or operated.

### Hierarchy
- **Display** (800, width 62%, clamp(3.25rem, 2rem + 5vw, 6rem), line-height 0.8, uppercase): the name in the header band only.
- **Headline** (750, width 72%, clamp(1.5rem, 1.15rem + 1.2vw, 2.125rem), 1.15): section headings.
- **Title** (800, width 72%, 1.5rem, 1.05): version names in the ladder; the Stitch button at 1.125rem, 750.
- **Body** (400, 1rem, 1.55): lede and help text, measure at most 70–75ch.
- **Data** (400 to 650, 0.875rem, 1.4, tabular figures): table cells; measured values also take the slashed zero.
- **Label** (650, 0.8125rem, 0.06em, uppercase): form legends; table headers at 600, 0.04em.

### Named Rules
**The Slashed Zero Rule.** Measured values take the slashed zero, names never do: "V0" stays "V0".

## Layout

The component is its own container (`container: pano / inline-size`), so it lays out by the space it is given, standalone or inside a portfolio column.

- From a 58rem container: two columns, a control rail of minmax(17rem, 20.5rem) beside the easel; below, the sections run full width.
- Ladder: a table above 54rem with a bar column from 64rem; at 54rem and below, each version becomes a block (name, then bar, time and speed-up, then counts, then its mark).
- At 36rem and below the matrix drops its "V0 has" column and the stage table its bars, so that all five versions' marks fit on a phone.
- The standalone page centres a column of min(100% − 2.5rem, 84rem). Its header band tightens below 30rem and on landscape phones (32rem tall or less), where the line sits beside the name.
- Hover styles apply only where the pointer can hover. On a coarse pointer every control is at least 2.75rem tall.
- In one column, a finished run scrolls the print into view; in two columns the print is already beside the button.
- Rhythm: 0.375–0.75rem inside groups, 1.375–1.75rem between groups, clamp(2.5rem, 6vw, 4rem) between sections.

## Elevation & Depth

Flat. The only shadow is the print lying on the easel: `0 1px 1px rgb(0 0 0 / 0.08), 0 8px 20px -10px rgb(0 0 0 / 0.35)`, and a 1–2 px soft shadow under photo thumbnails. Everything else is separated by rules.

## Shapes

Square corners throughout (radius 0), like easel blades. Rules one CSS pixel, half a pixel on 2x screens for table rows. Dashed rules mean pending or optional (a pending ladder row, the own-photos drop zone); solid means done; struck-through text means failed.

## Components

### Buttons
- **Shape:** square (0).
- **Primary (Stitch):** silver black on print white by day, print white on warm black by night; 3.25rem tall, Archivo 750 at width 72%. Hover: an opaque fill of 90% action colour in the ground; active: down 1 px; busy (with `aria-busy`) and disabled: the same fill at 60%. Never see-through, never faded with opacity. It sticks to the bottom of the screen, above the safe area and inside a 0.75rem band of ground colour, while the form above it scrolls, so a phone can stitch from the first screen.
- **Secondary (Download, Swap left and right):** a 1 px outline on fibre print, 2.75rem tall, Lucide icon at 1.125em. Download's outline is silver black; Swap's is the quieter strong rule, turning to the selection colour on hover.

### Segmented controls (size, versions, file format)
- **Style:** one 1 px frame split by 1 px rules, 2.75rem tall, two-line labels (value bold, note plain). The file format row under the print has one-line labels and sits beside the download button, after a native checkbox, "Trim the empty edges", tinted with the action colour.
- **State:** the selected segment is filled silver black (print white at night); hover fills the tray tone; disabled at 55% opacity.

### Scene tiles
- Radio inputs drawn as rows: two overlapping 3.5 × 2.5rem thumbnails, name, one-line note. Selected: a 2 px silver-black frame on the pale easel tint.

### Tabs
- Text tabs on a shared rule; the selected tab has a 2 px underline in ink. Arrow keys move between them.

### The print (signature component)
- The panorama on a fibre-print sheet inside the easel's yellow frame, cut into one band per version that ran. Each band starts as paper white and develops when its version finishes (the veil fades over `--motion-reveal`, 800 ms, exponential ease-out). Band labels sit below the print: version name in condensed heavy, time in data figures; when a band is narrower than 3.75rem, every band puts the unit under its number. When every result matches V0, the seams fade over 1.2 s. A band that differs gets a 2 px red inset frame and a red label. With trimming on, the kept rectangle has a 2 px frame in the selection colour and the rest of the print is veiled with 72% paper.

### The ladder
- One row per version with fixed furniture: name, what it changes, where it comes from; then time, speed-up, a bar on one scale, launches, waits, buffers created, and its mark (Identical with a check, Differs with a cross, Reference for V0). States are printed marks, never colour alone.

## Do's and Don'ts

### Do:
- **Do** take every colour through `--pano-*`, defined as `var(--seam-X, var(--global-Y, light fallback))`.
- **Do** keep icons to Lucide paths at stroke 2, labelled by text.
- **Do** right-align numbers in tabular figures and make totals the sum of their rows.
- **Do** turn every animation off under `prefers-reduced-motion`.

### Don't:
- **Don't** put the easel yellow on controls, text or data.
- **Don't** use red except for a difference or a failure.
- **Don't** add rounded corners, cards or boxes around sections.
- **Don't** put a small label above a heading; the heading stands alone.
