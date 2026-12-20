#!/bin/sh -e

# Panorama stitcher, web version.
# Writes web/thumbs/img1.jpg to img6.jpg, the 320 px previews of the sample
# photos that the demo shows on its scene buttons.
#
# Authors: Tran Ly Nhat Hao

# Uses sips (macOS). Run again only when test-images/small changes.

cd "$(dirname "$0")/.."
mkdir -p web/thumbs
for n in 1 2 3 4 5 6; do
  sips -s format jpeg -s formatOptions 78 --resampleWidth 320 \
    "test-images/small/img$n.jpg" --out "web/thumbs/img$n.jpg" >/dev/null
done
