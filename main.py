#!/usr/bin/env python3
"""
Segment yellow lines in a road image using HSV color thresholds (Pillow + NumPy).
Saves:
 - output_mask.png   (binary mask)
 - output_overlay.png (original with red overlay)
Usage:
    python main.py --input road.jpg
"""

import argparse
from PIL import Image, ImageOps
import numpy as np
import sys
from pathlib import Path

def rgb_to_hsv_vectorized(rgb):
    """
    rgb: float array in shape (H, W, 3) with values in [0,1]
    returns hsv with H in [0,1], S in [0,1], V in [0,1]
    Vectorized conversion (no loops).
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc

    # Hue calculation
    h = np.zeros_like(maxc)

    mask = delta != 0
    # Avoid divide by zero
    # where max == r
    idx = (mask) & (maxc == r)
    h[idx] = ((g[idx] - b[idx]) / delta[idx]) % 6

    # where max == g
    idx = (mask) & (maxc == g)
    h[idx] = ((b[idx] - r[idx]) / delta[idx]) + 2

    # where max == b
    idx = (mask) & (maxc == b)
    h[idx] = ((r[idx] - g[idx]) / delta[idx]) + 4

    h = h / 6.0  # normalize to [0,1]
    h = h % 1.0  # ensure wrap-around

    # Saturation
    s = np.zeros_like(maxc)
    nonzero_mask = maxc != 0
    s[nonzero_mask] = delta[nonzero_mask] / maxc[nonzero_mask]

    v = maxc

    hsv = np.stack([h, s, v], axis=-1)
    return hsv

def build_yellow_mask(hsv, 
                      lower_h=0.10, upper_h=0.18, # hue range for yellow (approx 36°-65°)
                      min_s=0.35, min_v=0.35):
    """
    hsv: array with H,S,V in [0,1]
    returns boolean mask (True where yellow)
    Adjust thresholds if necessary for your images.
    """
    h = hsv[..., 0]
    s = hsv[..., 1]
    v = hsv[..., 2]

    # Hue wrap is not needed here (yellow is a single interval)
    mask = (h >= lower_h) & (h <= upper_h) & (s >= min_s) & (v >= min_v)
    return mask

def save_mask_and_overlay(orig_img, mask_bool, out_mask_path, out_overlay_path):
    """
    orig_img: PIL Image RGB
    mask_bool: boolean ndarray (H,W)
    """
    mask_img = Image.fromarray((mask_bool.astype('uint8') * 255))
    mask_img = mask_img.convert("L")  # single channel
    mask_img.save(out_mask_path)

    # Create overlay: tint masked areas red semi-transparent
    orig = orig_img.convert("RGBA")
    overlay = Image.new("RGBA", orig.size, (255, 0, 0, 120))  # semi-transparent red
    mask_rgba = Image.fromarray((mask_bool.astype('uint8') * 255)).convert("L")
    composite = Image.composite(overlay, Image.new("RGBA", orig.size, (0,0,0,0)), mask_rgba)
    result = Image.alpha_composite(orig, composite)
    result.save(out_overlay_path)

def main():
    parser = argparse.ArgumentParser(description="Segment yellow lines in road image.")
    parser.add_argument("--input", "-i", required=True, help="Input image filename (in project root).")
    parser.add_argument("--mask", default="output_mask.png", help="Output mask filename.")
    parser.add_argument("--overlay", default="output_overlay.png", help="Output overlay filename.")
    parser.add_argument("--lower_h", type=float, default=0.10, help="Lower hue (0-1) for yellow.")
    parser.add_argument("--upper_h", type=float, default=0.18, help="Upper hue (0-1) for yellow.")
    parser.add_argument("--min_s", type=float, default=0.35, help="Min saturation (0-1).")
    parser.add_argument("--min_v", type=float, default=0.35, help="Min value/brightness (0-1).")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input image not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    img = Image.open(input_path).convert("RGB")
    # Optionally resize for speed (uncomment if needed):
    # img = ImageOps.exif_transpose(img)
    arr = np.asarray(img).astype("float32") / 255.0  # normalized RGB

    hsv = rgb_to_hsv_vectorized(arr)
    mask = build_yellow_mask(hsv, args.lower_h, args.upper_h, args.min_s, args.min_v)

    save_mask_and_overlay(img, mask, args.mask, args.overlay)
    print(f"Saved mask -> {args.mask}")
    print(f"Saved overlay -> {args.overlay}")
    print("If results are noisy, try adjusting thresholds -- see README and notes.")

if __name__ == "__main__":
    main()
