# Test image sources

Three overlapping image pairs for the panorama stitcher. Consecutive numbers form a pair:
odd = left (image A, reference), even = right (image B, warped onto A).
The same filenames exist in `small/` (1280x720), `medium/` (1920x1080) and `large/` (3840x2160).

All six images are **real two-shot pairs**: separate photos taken from the same spot with the camera
rotated. None of them was cropped out of a single panorama. All come from the Wikimedia Commons
category "Source images for stitched panoramic photographs".

Processing: EXIF orientation applied, then each image center-cropped to 16:9 (full width kept,
top/bottom trimmed), resized with Lanczos, saved as RGB JPEG quality 95 with EXIF removed.
**No image was upscaled.** Every source is at least 3840 px wide after the 16:9 crop.

| File | Pair | Side | Source | Author | License | Original resolution | 16:9 crop (before resize) |
|------|------|------|--------|--------|---------|---------------------|---------------------------|
| img1.jpg | 1 (landscape) | left / A | https://commons.wikimedia.org/wiki/File:St._Naum_Beach_1.JPG | Rašo (User:Raso mk) | CC BY-SA 3.0 | 3872x2592 | 3872x2178 |
| img2.jpg | 1 (landscape) | right / B | https://commons.wikimedia.org/wiki/File:St._Naum_Beach_2.JPG | Rašo (User:Raso mk) | CC BY-SA 3.0 | 3872x2592 | 3872x2178 |
| img3.jpg | 2 (urban) | left / A | https://commons.wikimedia.org/wiki/File:Autumn_in_Quebec_City_(view_from_Levis,_panorama_set-DSC_0452).png | Wilfredor | CC0 1.0 | 8288x5520 (16-bit PNG) | 8288x4662 |
| img4.jpg | 2 (urban) | right / B | https://commons.wikimedia.org/wiki/File:Autumn_in_Quebec_City_(view_from_Levis,_panorama_set-DSC_0453).png | Wilfredor | CC BY-SA 3.0 | 8288x5520 (16-bit PNG) | 8288x4662 |
| img5.jpg | 3 (indoor) | left / A | https://commons.wikimedia.org/wiki/File:Manchester_Liverpool_Road_railway_station_02.JPG | Vera de Kok (User:1Veertje) | CC BY-SA 3.0 | 5168x3432 | 5168x2907 |
| img6.jpg | 3 (indoor) | right / B | https://commons.wikimedia.org/wiki/File:Manchester_Liverpool_Road_railway_station_03.JPG | Vera de Kok (User:1Veertje) | CC BY-SA 3.0 | 5154x3412 | 5154x2899 |

## Pair notes

- **Pair 1, St. Naum Beach (Lake Ohrid, North Macedonia), outdoor landscape.** Beach, rocks, trees
  and water. About 30-35% overlap around the large willow tree. Handheld Nikon D60, shots 4 s apart.
  People on the beach moved a little between the shots.
- **Pair 2, Quebec City seen from Lévis, urban/architecture.** Château Frontenac, towers and the old
  town across the St. Lawrence. About 45-50% overlap. Telephoto frames from a multi-frame panorama
  set, so the motion is close to pure translation. The lower third is river water with little texture.
- **Pair 3, Manchester Liverpool Road railway station (Science and Industry Museum), indoor.**
  An empty room with a wooden floor, columns, a fireplace with a mirror, and cabinets. About 50%
  overlap. Wide-angle shot, so there is visible perspective change (a real homography case).
  The two originals differ slightly in size (5168 vs 5154 px wide). Each one was center-cropped to
  16:9 on its own, so the scale differs by about 0.3%.

Licenses: CC BY-SA 3.0 requires attribution (author + license link) and share-alike for adaptations.
CC0 has no requirements.
