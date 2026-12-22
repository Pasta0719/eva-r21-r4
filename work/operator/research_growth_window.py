"""Check opt-in protected-cycle timing separately from a keyless diagnostic."""
from time import time

from continuation_limits import supervisor_deadline


def check(cfg, *, a_seconds, outer_expiry, a_receipt_expiry=None, phase="before-a", now=None):
    """Reserve bounded role windows under the original, nonrenewable receipts."""
    from matched_later_dispatch import _ROLE_SECONDS, _WALL
    from receipt_signing import _PREVIEW_RECEIPT_SECONDS

    warm,cold=cfg["warm_seconds"],cfg["cold_seconds"]
    if (type(warm) is not int or type(cold) is not int or not 10<=cold<=720
            or type(a_seconds) is not int or not 1<=a_seconds<warm<=720
            or warm<=_WALL or type(outer_expiry) is not int):
        raise PermissionError("preview_growth_incompatible_phase_windows")
    app=supervisor_deadline(cold)
    compare=min(_ROLE_SECONDS,warm)
    observer=min(30,warm)
    if phase=="before-a":
        if a_receipt_expiry is not None:
            raise PermissionError("preview_growth_unexpected_preexisting_receipt")
        total=2*app+compare+observer
        if total>=_PREVIEW_RECEIPT_SECONDS:
            raise PermissionError("preview_growth_receipt_window_incompatible")
        # Keyless cold probe and separate retained-proof publication.
        required=12+warm+min(30,warm)+total
        expiry=outer_expiry
    else:
        budgets={"before-b":2*app+compare+observer,
                 "before-comparison":app+compare+observer, "before-c":app+observer}
        if phase not in budgets or type(a_receipt_expiry) is not int:
            raise PermissionError("preview_growth_cold_window_unproved")
        required,expiry=budgets[phase],min(outer_expiry,a_receipt_expiry)
    if (time() if now is None else now)+required>=expiry:
        raise PermissionError("preview_growth_insufficient_signed_window")
    return required
