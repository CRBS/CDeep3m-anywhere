#!/usr/bin/env python3
"""Prepare EM slices for a CDeep3M model: convert to 8-bit, shrink, enhance.

    prepare_for_model.py [--shrink 5] [--no-enhance | --window LO HI] [--jobs 4] <input file or folder> <output folder>

For every image (in a folder: every .tif/.tiff/.png, sorted by name), writing <output folder>/<name>.tif:
  1. 8-bit: images that are not 8-bit are scaled linearly from their own min..max to 0..255.
     --window LO HI instead maps the input values LO..HI to 0..255 (values outside are clipped), the same for
     every image, after the shrink. Use it when the brightness has to be identical across images or crops: the
     min..max and percentile stretches depend on what is in the image (a crop with more empty resin comes out
     darker), and the models react strongly to brightness. --window skips step 3, which would stretch each
     image again. Example (testdata2, 2026-12-08): --window -16207 -13532.
  2. Shrink by --shrink (area averaging). A model works at the pixel size it was trained on; the SBEM membrane
     model 10.7295/W9CDEEP3M50692 ("resize5") gave usable membranes on 3.6 nm data only after a 5x shrink.
  3. Enhancement as CDeep3M2's enhance_stack.py does for its "enhanced" training data: stretch the 1..99
     percentile to the full range, total-variation denoising with weight = estimated noise sigma / 2, stretch the
     2..98 percentile to 0..255. (enhance_stack.py uses prox_tv; this uses skimage's denoise_tv_chambolle, the
     alternative named in that script.) --no-enhance skips this step.
Every slice is processed on its own (no information is shared between slices).
"""
import argparse, os, sys, time
import numpy as np
import cv2
import skimage
import skimage.exposure
import skimage.restoration
from joblib import Parallel, delayed


def stretch(x, lo, hi):
    return skimage.exposure.rescale_intensity(x, in_range=(np.percentile(x, lo), np.percentile(x, hi)),
                                              out_range=(0, 1))


def to_8bit(a):
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros(a.shape, np.uint8)
    return np.clip(np.round((a - lo) * 255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def enhance(img):
    s1 = stretch(skimage.util.img_as_float(img), 1, 99)
    sigma = skimage.restoration.estimate_sigma(s1)
    den = skimage.restoration.denoise_tv_chambolle(s1, weight=sigma / 2)
    return (255 * stretch(den, 2, 98)).astype(np.uint8), sigma


def window_8bit(a, lo, hi):
    """Map lo..hi to 0..255, clipping values outside."""
    return np.clip(np.round((a - lo) * 255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def resize(a, shrink):
    return cv2.resize(a, (round(a.shape[1] / shrink), round(a.shape[0] / shrink)), interpolation=cv2.INTER_AREA)


def process(src, dst, shrink, do_enhance, window=None):
    t = time.time()
    a = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise SystemExit("cannot read %s" % src)
    if a.ndim == 3:
        a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
    shape_in = a.shape
    if window:
        # shrink in float first, so the averaging keeps the full precision of the input values
        a = a.astype(np.float32)
        if shrink != 1:
            a = resize(a, shrink)
        b = window_8bit(a, *window)
        del a
        cv2.imwrite(dst, b)
        return "%s: %s -> %s, window %g..%g (%.1f s)" % (os.path.basename(src), shape_in, b.shape, window[0],
                                                          window[1], time.time() - t)
    b = to_8bit(a)
    del a
    if shrink != 1:
        b = resize(b, shrink)
    note = ""
    if do_enhance:
        b, sigma = enhance(b)
        note = ", noise sigma %.4f" % sigma
    cv2.imwrite(dst, b)
    return "%s: %s -> %s%s (%.1f s)" % (os.path.basename(src), shape_in, b.shape, note, time.time() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("output", help="output folder (created)")
    ap.add_argument("--shrink", type=float, default=5, help="shrink factor (default 5; 1 = keep the size)")
    ap.add_argument("--no-enhance", action="store_true", help="only 8-bit and shrink")
    ap.add_argument("--window", type=float, nargs=2, metavar=("LO", "HI"),
                    help="fixed brightness: map input values LO..HI to 0..255 for every image (no enhancement)")
    ap.add_argument("--jobs", type=int, default=4,
                    help="slices processed in parallel (default 4; a 16k x 16k 16-bit slice needs about 2 GB)")
    a = ap.parse_args()
    if a.window and a.window[1] <= a.window[0]:
        sys.exit("--window: HI must be larger than LO")
    if a.window and a.no_enhance:
        sys.exit("--window already skips the enhancement; leave out --no-enhance")
    exts = (".tif", ".tiff", ".png")
    if os.path.isdir(a.input):
        files = sorted(os.path.join(a.input, f) for f in os.listdir(a.input) if f.lower().endswith(exts))
    else:
        files = [a.input]
    if not files:
        sys.exit("no .tif/.png images in %s" % a.input)
    os.makedirs(a.output, exist_ok=True)
    jobs = [(f, os.path.join(a.output, os.path.splitext(os.path.basename(f))[0] + ".tif")) for f in files]
    t = time.time()
    for line in Parallel(n_jobs=min(a.jobs, len(jobs)))(
            delayed(process)(s, d, a.shrink, not a.no_enhance, a.window) for s, d in jobs):
        print(line, flush=True)
    print("%d images in %.1f s -> %s" % (len(jobs), time.time() - t, a.output))


if __name__ == "__main__":
    main()
