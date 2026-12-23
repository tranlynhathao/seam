#!/bin/sh -e

# Panorama stitcher, web version.
# Writes web/thumbs/imgN.jpg, the 320 px previews of the sample
# photos that the demo shows on its scene buttons.
#
# Authors: Tran Ly Nhat Hao

# Uses sips (macOS). Run again only when test-images/small changes.

cd "$(dirname "$0")/.."
mkdir -p web/thumbs
for f in test-images/small/img*.jpg; do
  sips -s format jpeg -s formatOptions 78 --resampleWidth 320 \
    "$f" --out "web/thumbs/$(basename "$f")" >/dev/null
done
