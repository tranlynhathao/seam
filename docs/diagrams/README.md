# Diagrams

| File | Shows | Used by |
| --- | --- | --- |
| `web-pipeline.drawio` | where each stage of the web version runs: GPU, page or worker | source |
| `web-pipeline.light.svg`, `web-pipeline.dark.svg` | its exports for light and dark pages | `README.md`, `docs/web.md` |
| `many-pipeline.drawio` | V5 with more than two photos: what runs on the GPU and on the CPU | source |
| `many-pipeline.light.svg`, `many-pipeline.dark.svg` | its exports | `docs/cuda-v5.md`, `docs/web.md` |

Edit the `.drawio` file in draw.io. Its colours are written as `light-dark(light, dark)`, so one file gives both exports. To rebuild them, with the draw.io desktop app's command line:

```sh
cd docs/diagrams
drawio -x -f svg --theme light -o web-pipeline.light.svg web-pipeline.drawio
drawio -x -f svg --theme dark -o web-pipeline.dark.svg web-pipeline.drawio
drawio -x -f svg --theme light -o many-pipeline.light.svg many-pipeline.drawio
drawio -x -f svg --theme dark -o many-pipeline.dark.svg many-pipeline.drawio
```

An icon inside a box takes a fixed colour (`#768390`, or `#2f81f7` in the highlighted box), not `light-dark()`: an icon is an embedded image, where `light-dark()` doesn't apply.

Keep labels as single-line text (no word wrap): draw.io exports wrapped labels as embedded images instead of SVG text.

Icons: [Lucide](https://lucide.dev) 1.94.0 (`gpu`, `app-window`, `cpu`, `images`, `badge-check`), ISC licence.
