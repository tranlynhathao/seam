# Fonts

`archivo.woff2` is Archivo by the Archivo Project Authors (Omnibus-Type), under the SIL Open Font License 1.1 (`OFL.txt`). Only the standalone page uses it; inside the portfolio the demo takes the portfolio's fonts.

Made from `Archivo[wdth,wght].ttf` of [google/fonts](https://github.com/google/fonts/tree/main/ofl/archivo), downloaded on 2026-12-19 (SHA-256 `0e094a7d3c7c4c25cf1310c4b30014f1dae9332220b1c2c88f4fa996f0b05053`), cut to Latin, Latin Extended-A, Vietnamese and the punctuation the page uses, and to weights 400 to 800 and widths 62 to 100:

```sh
pyftsubset 'Archivo[wdth,wght].ttf' --output-file=archivo-subset.ttf \
  --unicodes='U+0020-007E,U+00A0-00FF,U+0100-017F,U+0300-0303,U+0309,U+0323,U+1EA0-1EF9,U+2010-2027,U+2030,U+2032-2033,U+2039-203A,U+2044,U+20AB,U+2190-2193,U+2212,U+2215,U+2248,U+2264-2265' \
  --layout-features='kern,liga,calt,ccmp,locl,mark,mkmk,tnum,lnum,pnum,zero,case,frac' --no-hinting --desubroutinize
python3 -m fontTools.varLib.instancer archivo-subset.ttf wght=400:800 wdth=62:100 -o archivo-limited.ttf
woff2_compress archivo-limited.ttf   # writes archivo-limited.woff2, renamed archivo.woff2
```
