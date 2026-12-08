#!/usr/bin/env python3
"""Prepare one raw MRC slice (16-bit signed, mode 1) for a CDeep3M model, with brightness matched to a reference.

    mrc_slice_prepare.py --nx NX --ny NY --out <file.tif> [--shrink 5] [--ref-tissue T0 --ref-resin R0]
                         [--window LO HI] [--overview <file.png>]  < raw slice bytes

Reads NX*NY int16 values (little-endian) from stdin, for example straight from an HTTP range request (see
tools/stream_prepare_mrc.sh), so a 1 TB volume never has to be stored. Steps:
  1. Flip up-down, so the slice has the same orientation as a TIFF written by IMOD's mrc2tif.
  2. Brightness anchors of this slice, on a 16x reduced copy: the gray-value border frame is left out, an Otsu
     threshold separates the darker tissue from the bright resin, tissue = largest dark region. The anchors
     are the median of the tissue (T) and of the rest (R).
  3. Map the slice so its anchors land on the reference anchors T0, R0 (v' = T0 + (v - T) * (R0 - T0) / (R - T)),
     then map the window LO..HI to 0..255 as prepare_for_model.py --window does. Without --ref-tissue/--ref-resin
     the window is applied unchanged (fixed brightness).
  4. Shrink by --shrink (area averaging, in float; trimmed to a multiple of an integer factor) and write 8-bit.

The default reference is slice 0 of the SBEM antenna volume (CIL 57579), where the window -16207..-13532 was
chosen on testdata2: T0 = -15187, R0 = -13316. In serial block-face data the brightness drifts with depth (on that
volume the resin goes from -13316 at slice 0 to -15431 at slice 1400), so one fixed window makes deep slices black.
Prints one line per slice with the anchors, for checking outliers afterwards.
"""
import argparse, sys, time
import numpy as np
import cv2


def anchors(a):
    """Tissue and resin medians of slice a (2D), on a 16x reduced copy."""
    small = cv2.resize(a.astype(np.float32), (a.shape[1] // 16, a.shape[0] // 16), interpolation=cv2.INTER_AREA)
    v = a[-1, 0]
    rows = np.where(~(a == v).all(axis=1))[0]
    cols = np.where(~(a == v).all(axis=0))[0]
    inner = small[rows.min() // 16 + 2: rows.max() // 16 - 2, cols.min() // 16 + 2: cols.max() // 16 - 2]
    u8 = cv2.normalize(inner, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    thr, _ = cv2.threshold(cv2.GaussianBlur(u8, (0, 0), 4), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (cv2.GaussianBlur(u8, (0, 0), 8) < thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    k = 1 + np.argmax(st[1:, 4])
    return float(np.median(inner[lab == k])), float(np.median(inner[dark == 0])), float(st[k, 4]) / inner.size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nx", type=int, required=True)
    ap.add_argument("--ny", type=int, required=True)
    ap.add_argument("--out", required=True, help="output .tif (8-bit)")
    ap.add_argument("--shrink", type=float, default=5)
    ap.add_argument("--window", type=float, nargs=2, default=(-16207, -13532), metavar=("LO", "HI"))
    ap.add_argument("--ref-tissue", type=float, default=-15187)
    ap.add_argument("--ref-resin", type=float, default=-13316)
    ap.add_argument("--fixed", action="store_true", help="no brightness matching: apply the window unchanged")
    ap.add_argument("--overview", help="also write a 16x reduced 8-bit .png, for a quick look")
    ap.add_argument("--input", help="read the raw slice from this file instead of stdin")
    a = ap.parse_args()
    t = time.time()
    n = a.nx * a.ny * 2
    buf = open(a.input, "rb").read(n) if a.input else sys.stdin.buffer.read(n)
    if len(buf) != n:
        sys.exit("%s: got %d bytes, expected %d" % (a.out, len(buf), n))
    img = np.frombuffer(buf, "<i2").reshape(a.ny, a.nx)[::-1]
    lo, hi = a.window
    if a.fixed:
        tz, rz, frac = float("nan"), float("nan"), float("nan")
        f = img.astype(np.float32)
    else:
        tz, rz, frac = anchors(img)
        if rz - tz < 200:
            sys.exit("%s: tissue and resin anchors too close (T %.0f, R %.0f); check this slice" % (a.out, tz, rz))
        f = (img.astype(np.float32) - tz) * ((a.ref_resin - a.ref_tissue) / (rz - tz)) + a.ref_tissue
    del img
    if a.shrink != 1:
        if a.shrink == int(a.shrink):
            # trim to a multiple of the factor, so every output pixel averages exactly shrink x shrink input pixels
            # (17903 rows / 5 would otherwise give a factor of 4.9994 and a drift of up to 2 pixels)
            s = int(a.shrink)
            f = f[: f.shape[0] // s * s, : f.shape[1] // s * s]
        f = cv2.resize(f, (round(f.shape[1] / a.shrink), round(f.shape[0] / a.shrink)), interpolation=cv2.INTER_AREA)
    b = np.clip(np.round((f - lo) * 255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    if not cv2.imwrite(a.out, b):
        sys.exit("cannot write %s" % a.out)
    if a.overview:
        cv2.imwrite(a.overview, cv2.resize(b, (b.shape[1] * 5 // 16, b.shape[0] * 5 // 16), interpolation=cv2.INTER_AREA))
    print("%s: tissue %.0f resin %.0f (tissue %.0f%% of slice) -> %s, mean %.1f (%.1f s)"
          % (a.out, tz, rz, 100 * frac, b.shape, b.mean(), time.time() - t), flush=True)


if __name__ == "__main__":
    main()
