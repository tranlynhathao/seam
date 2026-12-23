"""Panorama stitcher, web version.
Scores the cases web/test/inpaint.mjs wrote: MI-GAN's painting against OpenCV's
two classical fills of the same pixels, Telea's and its Navier-Stokes based one,
with PSNR over the painted pixels and LPIPS (AlexNet) over the whole image and
over the painted pixels. Lower LPIPS is closer.

Authors: Tran Ly Nhat Hao
Sources and references:
  - R. Zhang, P. Isola, A. A. Efros, E. Shechtman, O. Wang, "The Unreasonable
    Effectiveness of Deep Features as a Perceptual Metric", CVPR 2018; the
    lpips package, github.com/richzhang/PerceptualSimilarity (BSD-2-Clause).
  - A. Telea, "An image inpainting technique based on the fast marching method",
    Journal of Graphics Tools 9, pp. 23-34, 2004 (OpenCV's INPAINT_TELEA).
  - OpenCV cv2.inpaint, INPAINT_TELEA and INPAINT_NS, radius 3.

  uv run --no-project --python 3.12 --with opencv-python-headless==4.11.0.86 \
    --with lpips==0.1.4 --with torch==2.5.1 --with torchvision==0.20.1 \
    --with 'numpy<2' python web/test/inpaint_score.py <out_dir>

lpips 0.1.4 loads its weights in a format torch 2.6 and later refuse by default,
hence torch 2.5.1.
"""

import glob
import os
import sys

import cv2
import lpips
import numpy as np
import torch

METHODS = ["telea", "ns", "migan"]


def tensor(img):
    """BGR uint8 to 1x3xHxW RGB in [-1, 1]."""
    return torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 127.5 - 1


def main(folder):
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False)
    rows = []
    for gt_path in sorted(glob.glob(f"{folder}/*-gt.ppm")):
        name = os.path.basename(gt_path)[: -len("-gt.ppm")]
        gt = cv2.imread(gt_path)
        hidden = cv2.imread(f"{folder}/{name}-in.ppm")
        mask = cv2.imread(f"{folder}/{name}-mask.pgm", cv2.IMREAD_GRAYSCALE)
        hole = mask > 0
        outs = {
            "telea": cv2.inpaint(hidden, mask, 3, cv2.INPAINT_TELEA),
            "ns": cv2.inpaint(hidden, mask, 3, cv2.INPAINT_NS),
            "migan": cv2.imread(f"{folder}/{name}-migan.ppm"),
        }
        row = [hole.mean()]
        for m in METHODS:
            out = outs[m]
            out[~hole] = gt[~hole]
            mse = ((out[hole].astype(np.float64) - gt[hole]) ** 2).mean()
            with torch.no_grad():
                dist = net(tensor(out), tensor(gt))[0, 0].numpy()
            row += [10 * np.log10(255**2 / mse), dist.mean(), dist[hole].mean()]
        rows.append(row)
        cells = "  ".join(f"{m} {row[1 + 3 * i]:5.2f} dB {row[2 + 3 * i]:.4f} {row[3 + 3 * i]:.4f}" for i, m in enumerate(METHODS))
        print(f"{name:24s} {100 * row[0]:4.1f}%  {cells}", flush=True)
    a = np.array(rows)
    print(f"\nMean over {len(rows)} cases: PSNR over the painted pixels, LPIPS over the whole image, LPIPS over the painted pixels")
    for i, m in enumerate(METHODS):
        print(f"  {m:6s} {a[:, 1 + 3 * i].mean():6.2f} dB  {a[:, 2 + 3 * i].mean():.4f}  {a[:, 3 + 3 * i].mean():.4f}")
    best = np.argmin(a[:, [3 + 3 * i for i in range(len(METHODS))]], axis=1)
    print("Lowest LPIPS over the painted pixels:", ", ".join(f"{m} in {(best == i).sum()} cases" for i, m in enumerate(METHODS)))


if __name__ == "__main__":
    main(sys.argv[1])
