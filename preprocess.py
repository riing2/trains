"""Split a PIL RGB image along its central white band."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def split_regions(image: Image.Image, threshold: float = 250.0):
    """Return two RGB crops, excluding the central run of bright rows."""
    if image.mode != "RGB":
        raise ValueError("Expected an RGB image")
    width, height = image.size
    row_means = np.asarray(image).mean(axis=(1, 2))
    bright = row_means >= threshold
    edges = np.diff(np.pad(bright.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    bands = [
        (int(start), int(stop))
        for start, stop in zip(starts, stops)
        if 0 < start < stop < height
        and abs((start + stop) / 2 - height / 2) <= height * 0.15
    ]
    if not bands:
        raise ValueError("No white separator near the image center")
    top, bottom = min(bands, key=lambda b: abs(b[0] + b[1] - height))
    region_1_img = image.crop((0, 0, width, top))
    region_2_img = image.crop((0, bottom, width, height))
    return region_1_img, region_2_img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--output", type=Path, default=Path("crops"))
    args = parser.parse_args()
    with Image.open(args.image_path) as source:
        regions = split_regions(source.convert("RGB"))
    args.output.mkdir(parents=True, exist_ok=True)
    for i, region in enumerate(regions, 1):
        path = args.output / f"{args.image_path.stem}_region_{i}.png"
        region.save(path)
        print(path)


if __name__ == "__main__":
    main()
