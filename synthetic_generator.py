"""Generate two-region RGB samples and one JSONL manifest per split."""

import argparse
import json
import os
import string
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = 256
GAP = 8
HEIGHT = (SIZE - GAP) // 2
COLORS = ((8, 8, 8), (235, 18, 25), (255, 225, 0),
          (12, 45, 225), (0, 165, 42), (105, 0, 155))


@lru_cache(maxsize=16)
def font(size):
    candidates = [
        os.environ.get("OCR_BOLD_FONT"),
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    for name in candidates:
        if name:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    raise OSError("Set OCR_BOLD_FONT to a bold TrueType font file.")


def background(rng):
    img = Image.new("RGB", (SIZE, HEIGHT), (120,) * 3)
    draw = ImageDraw.Draw(img)
    for _ in range(36):
        x, y = int(rng.integers(SIZE)), int(rng.integers(HEIGHT))
        shade = int(rng.choice([104, 109, 133, 138]))
        draw.text((x, y), rng.choice(list(string.ascii_letters)),
                  font=font(int(rng.choice([16, 21, 26]))),
                  fill=(shade,) * 3, anchor="mm")
    return img


def overlay_lines(img, rng, upper):
    draw = ImageDraw.Draw(img)
    count = int(rng.integers(6, 9) if upper else rng.integers(4, 6))
    palette = rng.permutation(len(COLORS))
    for i, center in enumerate(np.linspace(44, 80, count)):
        mid = int(center) + int(rng.integers(-4, 5))
        slope = int(rng.integers(-12, 13) if upper else
                    rng.choice([-1, 1]) * rng.integers(26, 44))
        draw.line((0, mid - slope, SIZE - 1, mid + slope),
                  fill=COLORS[palette[i % len(COLORS)]],
                  width=int(rng.integers(1, 3)))


def draw_letter(img, char, center, color, angle):
    mask = Image.new("L", (80, 80))
    ImageDraw.Draw(mask).text((40, 40), char, font=font(52),
                              anchor="mm", fill=255)
    mask = mask.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    mask = mask.crop(mask.getbbox())
    mask.thumbnail((39, 54), Image.Resampling.LANCZOS)
    x, y = center
    img.paste(color, (x - mask.width // 2, y - mask.height // 2), mask)


def generate_sample(rng):
    upper, lower = background(rng), background(rng)
    text = "".join(rng.choice(list(string.ascii_letters), size=6))
    for i, index in enumerate(rng.permutation(len(COLORS))):
        center = (23 + 42 * i, HEIGHT // 2 + int(rng.integers(-6, 7)))
        draw_letter(upper, text[i], center, COLORS[index], rng.uniform(-15, 15))
    overlay_lines(upper, rng, True)

    letters = rng.choice(list(string.ascii_lowercase), size=5, replace=False)
    entries = [f"{letter}->{rng.integers(10)}" for letter in letters]
    positions = [(64, 22), (64, 62), (64, 102), (192, 22), (192, 62)]
    draw = ImageDraw.Draw(lower)
    for pos, entry in zip(positions, entries):
        draw.text(pos, entry, font=font(29), fill=(13, 12, 22), anchor="mm")
    overlay_lines(lower, rng, False)

    image = Image.new("RGB", (SIZE, SIZE), "white")
    image.paste(upper, (0, 0))
    image.paste(lower, (0, HEIGHT + GAP))
    return image, text, " ".join(entries)


def write_split(folder, count, rng):
    (folder / "images").mkdir(parents=True, exist_ok=True)
    with (folder / "annotations.jsonl").open("w", encoding="utf-8") as out:
        for i in range(count):
            image, text, entries = generate_sample(rng)
            relative = f"images/{i:05d}.png"
            image.save(folder / relative)
            record = {"image_path": relative, "region_1_text": text,
                      "region_2_text": entries}
            out.write(json.dumps(record) + "\n")
    print(f"{folder}: {count} images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("synthetic_data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    seeds = np.random.SeedSequence(args.seed).spawn(2)
    for (split, count), seed in zip([("train", 2000), ("val", 200)], seeds):
        write_split(args.output / split, count, np.random.default_rng(seed))


if __name__ == "__main__":
    main()
