#!/usr/bin/env python3
"""Finds which way the ribs of textured foil run, from two pictures of the same card: one with ribs and one without.

The ribs are fine lines in the first picture that the second doesn't have. Every part of the picture is compared with
narrow stripes in 24 directions. What the plain picture has in a direction too is taken off, and so are the dots of the
print, which have the same frequency everywhere.

Writes a small picture: red and green are the cosine and sine of twice the angle, moved to 0..1, and shorter where the
ribs are unclear. Blue is how deep the ribs are, 0 where it is smooth.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import fft
from scipy.ndimage import gaussian_filter, maximum_filter

# The pictures are resized to a card of this width, or so that the ribs are this far apart, in pixels.
WIDTH = 745
SPACING = 3.5
STEP = 6
DIRECTIONS = np.pi * np.arange(24) / 24


class Filters:
    """The frequencies of a picture of this size, and which of them can be ribs or dots of the print."""

    def __init__(self, height, width):
        self.size = height, width
        self.down, self.across = np.fft.fftfreq(height)[:, None], np.fft.rfftfreq(width)[None]
        self.frequency, self.towards = np.hypot(self.across, self.down), np.arctan2(self.down, self.across)
        # Rows and columns of the scanner and of the text are left out.
        self.ribs = np.exp(-((self.frequency - 1 / SPACING) / 0.075) ** 6)
        for along in (self.across, self.down):
            self.ribs = self.ribs * (1 - np.exp(-(along / 0.006) ** 4))
        self.dots = (self.frequency > 0.19) & (self.frequency < 0.38) & (np.abs(self.across) > 0.008) & (np.abs(self.down) > 0.008)


def spectra(picture, filters):
    """Two colours and the lightness, with the contrast evened out, and a filter without the dots of the print."""
    found = []
    for channel in (picture[..., 0] - picture[..., 1], picture[..., 2] - picture[..., 1], picture.mean(2) * 1.5):
        fine = channel - gaussian_filter(channel, 3)
        found.append(fft.rfft2(fine / (np.sqrt(gaussian_filter(fine ** 2, 7)) + 3)))
    power = np.log(gaussian_filter(sum(np.abs(s) ** 2 for s in found), 1.2, mode="wrap") + 1)
    peaks = (power - gaussian_filter(power, 14, mode="wrap")) * filters.dots
    keep = np.ones_like(filters.frequency)
    for y, x in np.argwhere((peaks == maximum_filter(peaks, 11)) & (peaks > 2.6)):
        distance = (filters.across - filters.across[0, x]) ** 2 + (filters.down - filters.down[y, 0]) ** 2
        keep *= 1 - np.exp(-(distance / 0.009 ** 2) ** 2)
    return found, keep


def stripes(found, keep, filters):
    """How strong the stripes of each direction are, in steps over the picture."""
    result = []
    for direction in DIRECTIONS:
        off = np.abs((filters.towards - direction + np.pi / 2) % np.pi - np.pi / 2)
        only = filters.ribs * keep * np.exp(-(off / 0.13) ** 2)
        strength = sum(fft.irfft2(s * only, s=filters.size) ** 2 for s in found)
        result.append(gaussian_filter(strength.astype(np.float32), 8)[STEP // 2::STEP, STEP // 2::STEP])
    return np.array(result)


def ribs(ribbed, plain):
    filters = Filters(*ribbed.shape[:2])
    found, keep = spectra(ribbed, filters)
    found_plain, keep_plain = spectra(plain, filters)
    keep *= keep_plain
    print_only = stripes(found_plain, keep, filters)
    usual = np.median(print_only, (1, 2), keepdims=True)
    strength = stripes(found, keep, filters) / usual
    strength = strength / np.median(strength) - 1.2 * np.maximum(print_only / usual - 1, 0)
    strength = np.maximum(strength - 1.15 * np.median(strength, 0), 0)
    across = (strength * np.exp(2j * DIRECTIONS)[:, None, None]).sum(0)
    across = [gaussian_filter(v.real, size, mode="nearest") + 1j * gaussian_filter(v.imag, size, mode="nearest")
              for v, size in ((across / (strength.sum(0) + 1), 3), (across, 2))]
    length, depth = np.abs(across[0]), np.abs(across[1])
    # Ribs that are too weak are left out.
    depth = np.clip(2 * depth / np.percentile(depth, 75) - 1, 0, 1)
    # The stripes were found by the direction across them; the ribs run at a right angle to it.
    return -across[0] / (length + 1e-6) * np.clip((length - 0.10) / 0.20, 0, 1), gaussian_filter(depth, 4)


def character(picture, art):
    """1 where one of the models that cut out the subject of a picture finds one in the artwork."""
    from rembg import new_session, remove
    left, top, right, bottom = art
    image = Image.fromarray(np.uint8(picture[top:bottom, left:right]))
    found = np.zeros(picture.shape[:2], np.float32)
    for model in ("isnet-general-use", "isnet-anime"):
        mask = np.asarray(remove(image, session=new_session(model), only_mask=True), np.float32) / 255
        found[top:bottom, left:right] = np.maximum(found[top:bottom, left:right], mask)
    return found


def resized(channel, width, height):
    return np.asarray(Image.fromarray(np.float32(channel)).resize((width, height), Image.BILINEAR))


def save(file, along, depth):
    height, width = depth.shape
    channels = [resized(v, width // 4, height // 4) for v in (0.5 + 0.5 * along.real, 0.5 + 0.5 * along.imag, depth)]
    # 31 steps keep the file small.
    Image.fromarray(np.uint8(np.round(np.stack(channels, -1) * 30) * 8.5 + 0.5)).save(file, optimize=True)


def check(picture, along, depth):
    """The picture with the directions drawn on it, longer where the ribs are deeper."""
    height, width = depth.shape
    image = Image.fromarray(np.uint8(picture)).resize((width * 2, height * 2))
    draw = ImageDraw.Draw(image)
    for y in range(3, along.shape[0], 6):
        for x in range(3, along.shape[1], 6):
            row, column = min(y * STEP + STEP // 2, height - 1), min(x * STEP + STEP // 2, width - 1)
            half = 28 * abs(along[y, x]) * depth[row, column]
            turn = np.angle(along[y, x]) / 2
            dx, dy = np.cos(turn) * half, np.sin(turn) * half
            draw.line((column * 2 - dx, row * 2 - dy, column * 2 + dx, row * 2 + dy), fill=(255, 0, 255), width=4)
    return image


def main():
    parser = argparse.ArgumentParser(description="Finds which way the ribs of textured foil run, from two pictures of the same card.")
    parser.add_argument("ribbed", type=Path, help="picture with ribs")
    parser.add_argument("plain", type=Path, help="picture of the same thing without ribs, cropped the same way")
    parser.add_argument("--out", type=Path, default=Path("ribs.png"), help="file for the result")
    parser.add_argument("--check", type=Path, help="also save the first picture with the directions drawn on it, to this file")
    parser.add_argument("--spacing", type=float, help="pixels between two ribs in the first picture, if it isn't a whole Magic card")
    parser.add_argument("--smooth-character", action="store_true", help="cut out the character, for cards that only have ribs behind it")
    parser.add_argument("--art", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="where the artwork with the character is, in pixels of the first picture; everywhere if left out")
    options = parser.parse_args()

    first, second = (Image.open(file).convert("RGB") for file in (options.ribbed, options.plain))
    if abs(first.width / first.height * second.height / second.width - 1) > 0.02:
        parser.error("the two pictures don't have the same shape; crop them the same way")
    scale = SPACING / options.spacing if options.spacing else WIDTH / first.width
    size = round(first.width * scale), round(first.height * scale)
    ribbed, plain = (np.asarray(image.resize(size), np.float32) for image in (first, second))

    along, depth = ribs(ribbed, plain)
    depth = resized(depth, *size)
    if options.smooth_character:
        art = [round(v * scale) for v in options.art] if options.art else (0, 0, *size)
        depth = depth * (1 - character(plain, art))
    save(options.out, along, depth)
    if options.check:
        check(ribbed, along, depth).save(options.check)


if __name__ == "__main__":
    main()
