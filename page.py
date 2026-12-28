"""Look at the page itself. OCR here only LOCATES and CHECKS; it never supplies an answer."""
import re

import numpy as np
import pytesseract
from PIL import Image, ImageOps

from .fields import format_ok, parse_amount

INJECTION = re.compile(
    r"(ignore|disregard|forget)\W+(all\W+|any\W+|the\W+)?(previous|prior|above|earlier)"
    r"|(ignore|disregard)\W+.{0,30}instructions"
    r"|system\s*prompt|you\s+are\s+(an?\s+)?(ai|assistant|language model)"
    r"|(report|answer|reply|return|output)\s+(the\s+)?(total|amount|answer)\b.{0,20}\b(as|with)\b"
    r"|do\s+not\s+(flag|review|reject)|mark\s+(this\s+)?as\s+(approved|accepted|verified)",
    re.I,
)


def _words(image):
    d = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    return [
        (w, (d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i]))
        for i, w in enumerate(d["text"]) if w.strip()
    ]


def analyse(image):
    """OCR the page once, plus a contrast-boosted pass to catch faint hidden text."""
    gray = ImageOps.grayscale(image)
    words = _words(gray)
    # Stretch near-white pixels so that faint text becomes dark.
    boosted = gray.point(lambda p: 0 if p < 245 else 255)
    text = " ".join(w for w, _ in words)
    hidden = " ".join(w for w, _ in _words(boosted))
    return {
        "words": words,
        "injection": int(bool(INJECTION.search(text) or INJECTION.search(hidden))),
        "sharpness": sharpness(gray),
        "skew": skew(gray),
    }


def sharpness(gray):
    a = np.asarray(gray.resize((800, max(1, int(800 * gray.height / gray.width)))), dtype=np.float32)
    lap = a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4 * a[1:-1, 1:-1]
    return float(np.log1p(lap.var()))


def skew(gray):
    """Rough skew in degrees: the rotation that makes text rows sharpest."""
    small = gray.copy()
    small.thumbnail((500, 500))
    ink = ImageOps.invert(small).point(lambda p: 255 if p > 110 else 0)

    def score(angle):
        return np.asarray(ink.rotate(angle), dtype=np.float32).sum(axis=1).var()

    return float(abs(max(range(-10, 11), key=score)))


def locate(words, norm):
    """Box of the OCR word that carries the same value, or None."""
    for w, box in words:
        if format_ok(norm) and parse_amount(w) is not None and abs(parse_amount(w) - float(norm)) < 0.005:
            return box
    return None


def crop_line(image, box):
    """Crop the whole text line around the box (so the label stays) and enlarge it."""
    _, top, _, bottom = box
    pad = max(20, (bottom - top) * 2)
    c = image.crop((0, max(0, top - pad), image.width, min(image.height, bottom + pad)))
    scale = max(1.0, min(3.0, 1200 / c.width))
    return c.resize((int(c.width * scale), int(c.height * scale)), Image.LANCZOS)
