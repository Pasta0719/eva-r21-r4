"""Regression for the released Test01 role-window settings, without wall-clock sleeps."""
import pytest

from research_growth_window import check


def test_test01_signed_windows_are_possible_without_expiry_extension():
    cfg = {"warm_seconds": 720, "cold_seconds": 120}
    start = 100_000
    assert check(cfg, a_seconds=719, outer_expiry=start + 7200, now=start) == 1252
    for phase, seconds in (("before-b", 490), ("before-comparison", 350),
                           ("before-c", 170)):
        assert check(cfg, a_seconds=719, outer_expiry=start + 7200,
                     a_receipt_expiry=start + 900, phase=phase, now=start) == seconds


@pytest.mark.parametrize("phase,remaining", [
    ("before-a", 1252), ("before-b", 490), ("before-comparison", 350), ("before-c", 170),
])
def test_test01_refuses_at_exact_boundary_of_earliest_expiry(phase, remaining):
    cfg = {"warm_seconds": 720, "cold_seconds": 120}
    for bound in ("stock", "receipt"):
        if phase == "before-a" and bound == "receipt":
            continue
        stock = 100_000 + (remaining if bound == "stock" else 7200)
        receipt = None if phase == "before-a" else 100_000 + (remaining if bound == "receipt" else 900)
        options = dict(a_seconds=719, outer_expiry=stock, a_receipt_expiry=receipt, phase=phase)
        assert check(cfg, now=99_999, **options) == remaining
        with pytest.raises(PermissionError, match="preview_growth_insufficient_signed_window"):
            check(cfg, now=100_000, **options)
