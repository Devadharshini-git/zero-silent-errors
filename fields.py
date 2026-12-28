"""Fields we extract, how to normalise them, and the checks on them."""
import re

NONE = "NONE"

FIELDS = {
    "total_price":    ("total amount", r"(grand\s*total|total)"),
    "subtotal_price": ("subtotal", r"sub\s*-?\s*total"),
    "tax_price":      ("tax amount", r"(tax|pb1|ppn|gst)"),
    "cashprice":      ("cash paid", r"(cash|tunai)"),
    "changeprice":    ("change returned", r"(change|kembali)"),
}

# Three different wordings. Agreement between them is one of our signals.
TEMPLATES = [
    "Question: What is the {name} on this receipt? Answer based on the image.",
    "Question: Read the {name}. Reply with only the number. If it is not on the page, reply NONE. Answer based on the image.",
    "Question: Find the line for {name}. What value is printed next to it? Answer based on the image.",
]

_NUM = re.compile(r"-?\d[\d.,]*")
_ABSENT = re.compile(r"\b(none|not (found|present|visible|available|shown|mentioned)|no such|cannot|unable|(do not|don.?t) know|unclear|illegible|unreadable)\b", re.I)


def parse_amount(text):
    """'Rp 45.500' -> 45500.0, '1,234.50' -> 1234.5. None if not a number."""
    found = _NUM.findall(str(text))
    if len(found) != 1:          # zero or several numbers: not a clean amount
        return None
    s = found[0].rstrip(".,")
    decimals = ""
    m = re.match(r"^(.*)[.,](\d{1,2})$", s)
    if m:
        s, decimals = m.group(1), m.group(2)
    s = s.replace(",", "").replace(".", "")
    try:
        return float(s + ("." + decimals if decimals else ""))
    except ValueError:
        return None


def normalise(text, kind="amount"):
    """Comparable form of an answer. NONE means the reader says it is not there."""
    t = str(text or "").strip()
    if not t or _ABSENT.search(t):
        return NONE
    if kind == "amount":
        v = parse_amount(t)
        return f"{v:.2f}" if v is not None else "BAD:" + t.lower()
    return re.sub(r"[\W_]+", "", t.lower()) or NONE


def format_ok(norm):
    return norm != NONE and not norm.startswith("BAD:")


def arithmetic(values):
    """values: field -> normalised answer. Returns field -> 1 pass, -1 fail, 0 unknown.
    Service charges and discounts can cause a false 'fail'. That only costs a review."""
    num = {k: float(v) for k, v in values.items() if format_ok(v)}
    out = {k: 0 for k in values}

    def check(keys, ok):
        if all(k in num for k in keys):
            passed = ok([num[k] for k in keys])
            for k in keys:
                if passed and out[k] == 0:
                    out[k] = 1
                elif not passed:
                    out[k] = -1

    check(["subtotal_price", "tax_price", "total_price"], lambda v: abs(v[0] + v[1] - v[2]) <= 1)
    check(["cashprice", "changeprice", "total_price"], lambda v: abs(v[0] - v[1] - v[2]) <= 1)
    return out
