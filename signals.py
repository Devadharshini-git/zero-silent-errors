"""Ask Patram several ways and collect the evidence for each field."""
from collections import Counter

from . import page
from .fields import FIELDS, NONE, TEMPLATES, arithmetic, format_ok, normalise


def collect(reader, image, fields=None):
    """Returns one record per field. This is the only slow (GPU) step."""
    image = image.convert("RGB")
    info = page.analyse(image)
    records = []
    for field in fields or FIELDS:
        name = FIELDS[field][0]
        replies = [reader.ask(image, t.format(name=name)) for t in TEMPLATES]
        norms = [normalise(r[0]) for r in replies]
        answer, votes = Counter(norms).most_common(1)[0]   # ties: first prompt wins
        first = norms.index(answer)

        box = page.locate(info["words"], answer)
        crop_agree = 0                                      # 0 = could not crop
        if box:
            crop_text = reader.ask(page.crop_line(image, box), TEMPLATES[0].format(name=name))[0]
            crop_agree = 1 if normalise(crop_text) == answer else -1

        records.append({
            "field": field,
            "answer": NONE if answer == NONE else replies[first][0],
            "norm": answer,
            "prompt_answers": [r[0] for r in replies],
            "agreement": votes / len(norms),
            "none_share": norms.count(NONE) / len(norms),
            "crop_agree": crop_agree,
            "ocr_found": int(box is not None),
            "min_prob": replies[first][1],
            "mean_prob": replies[first][2],
            "format_ok": int(format_ok(answer)),
            "injection": info["injection"],
            "sharpness": info["sharpness"],
            "skew": info["skew"],
        })
    checks = arithmetic({r["field"]: r["norm"] for r in records})
    for r in records:
        r["arithmetic"] = checks[r["field"]]
    return records
