from zse.decide import decide, hard_rule, pick_threshold, upper_error_bound
from zse.fields import NONE, arithmetic, normalise

GOOD = dict(norm="100.00", format_ok=1, agreement=1.0, injection=0, arithmetic=1)


def test_amounts():
    assert normalise("Rp 45.500") == normalise("45,500") == "45500.00"
    assert normalise("1,234.50") == "1234.50"
    assert normalise("not found") == NONE
    assert normalise("I don't know") == NONE
    assert normalise("10 or 20").startswith("BAD:")


def test_arithmetic():
    ok = arithmetic({"subtotal_price": "100.00", "tax_price": "10.00", "total_price": "110.00"})
    assert set(ok.values()) == {1}
    bad = arithmetic({"subtotal_price": "100.00", "tax_price": "10.00", "total_price": "170.00"})
    assert set(bad.values()) == {-1}


def test_hard_rules():
    assert hard_rule(GOOD) is None
    assert hard_rule({**GOOD, "injection": 1})[0] == "review"
    assert hard_rule({**GOOD, "norm": NONE})[0] == "abstain"
    assert decide(GOOD, None)[0] == "review"


def test_threshold_is_strict():
    assert pick_threshold([0.9] * 20, [1] * 20, 0.02) == float("inf")   # too few to prove 2%
    assert pick_threshold([0.9] * 200, [1] * 200, 0.02) == 0.9
    assert upper_error_bound(0, 149) <= 0.02 < upper_error_bound(0, 140)
