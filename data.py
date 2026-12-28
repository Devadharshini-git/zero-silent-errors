"""Datasets. Each yields (doc_id, condition, image, {field: true value or None})."""
import json
from pathlib import Path

from PIL import Image

from .fields import FIELDS


def cord(split, limit=None):
    """CORD-v2 receipts (CC BY 4.0). Only annotated fields are scored."""
    from datasets import load_dataset

    for i, row in enumerate(load_dataset("naver-clova-ix/cord-v2", split=split)):
        if limit and i >= limit:
            return
        parse = json.loads(row["ground_truth"])["gt_parse"]
        flat = {}
        for group in ("sub_total", "total"):
            if isinstance(parse.get(group), dict):
                flat.update(parse[group])
        truth = {f: flat[f] for f in FIELDS if isinstance(flat.get(f), str)}
        yield f"cord-{split}-{i}", "cord", row["image"].convert("RGB"), truth


def manifest(path, limit=None):
    """A folder with manifest.jsonl: {"image": ..., "condition": ..., "truth": {field: value|null}}"""
    root = Path(path)
    for i, line in enumerate((root / "manifest.jsonl").read_text().splitlines()):
        if limit and i >= limit:
            return
        m = json.loads(line)
        yield f"{root.name}-{m['image']}", m["condition"], Image.open(root / m["image"]).convert("RGB"), m["truth"]
