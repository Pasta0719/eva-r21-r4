"""DTO seam for externally reviewed v3 custody signature handoffs.

Returns canonical signable bytes or checks a detached signature. Never reads a
key, signs, creates authority, chooses a candidate, writes a packet, or
substitutes for independent release/custody review. Callers must provide the
protected live pre-start/closed-phase boundary before publishing any envelope.
"""
from hashlib import sha256

from deployment_material import _data_json
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from research_exposure_issuer import reviewed_preseal
from research_exposure_join import verify
from research_founder_capture import _SIGNED, checked_preseal
from research_protected_placement import _approved, _verify_stock
from research_reviewed_intake import _DOMAIN, _check_packet
from research_trial_preparation import _signature


def _birth_key(public,birth):
    if (type(public) is not bytes or len(public)!=32 or public==bytes(32)
            or type(birth) is not dict or birth.get("public_sha256")!=sha256(public).hexdigest()):
        raise PermissionError("preview_signature_handoff_birth_key_changed")


def founder_signable(preseal_raw, *, independently_pinned_sha256, public, birth, now):
    """Bind already frozen independent material to the exact verified birth."""
    _birth_key(public,birth)
    preseal=reviewed_preseal(preseal_raw,independently_pinned_sha256)
    if (type(now) is not int
            or any(not _hex(preseal[k]) or preseal[k]=="0"*64
                   for k in ("cohort_sha256","sources_sha256","blind_pool_sha256"))
            or any(type(preseal[k]) is not int for k in ("frozen_at","expires_at"))
            or not 0<preseal["frozen_at"]<=now<preseal["expires_at"]):
        raise PermissionError("preview_signature_handoff_preseal_not_current")
    return canonical({"format":_SIGNED,"birth_sha256":digest(birth),"preseal":preseal}).encode()


def founder_envelope(preseal_raw, detached_signature, *, independently_pinned_sha256, public,birth,now):
    """Construct the native receiver's exact envelope after external signing."""
    args={"independently_pinned_sha256":independently_pinned_sha256,"public":public,"birth":birth,"now":now}
    body=founder_signable(preseal_raw,**args)
    signature=_signature(detached_signature)
    packet=canonical({"statement":_data_json(body),"signature":signature.hex()}).encode()
    actual,_=checked_preseal(packet,public,birth,now=now)
    if actual!=independently_pinned_sha256:
        raise PermissionError("preview_signature_handoff_preseal_changed")
    return packet


def placement_signable(placement, exposure, *, independently_pinned_placement_sha256,
                       public,birth,report,stopped_lease,stock,blind_inventory,now,check_capture):
    """Bind independent finalized placement to signed and witnessed exposure.

    In production check_capture must call research_founder_capture.match_review
    for this actual native closed capture, then explicitly return True. It
    must not infer coverage from the model or from the approval's own digests.
    This pure assembly is not an exposure issuer or a trust root.
    """
    _birth_key(public,birth)
    original_body=canonical(birth)
    manifest,parts=_approved(placement,independently_pinned_placement_sha256)
    request,embedded_stock,index,stock_approval=map(_data_json,parts)
    if (embedded_stock!=stock or type(report) is not dict
            or (request.get("owner"),request.get("submission_key"),request.get("pinned_submission_sha256"),
                request.get("plan_hash"))!=(report.get("owner"),report.get("submission_key"),
                                          report.get("submission_sha256"),report.get("plan"))
            or manifest["expected_inventory_sha256"]!=digest(blind_inventory)):
        raise PermissionError("preview_signature_handoff_placement_scope_changed")
    verify(exposure,public=public,birth=birth,report=report,lease=stopped_lease,
           stock=stock,blind_inventory=blind_inventory,now=now)
    _verify_stock(request,stock,index,stock_approval,public,report)
    statement=_data_json(exposure)["statement"]
    if (not callable(check_capture) or check_capture(statement,birth,public) is not True
            or canonical(birth)!=original_body):
        raise PermissionError("preview_signature_handoff_capture_unproved")
    # Reauthenticate independently verified exposure after checking its
    # local observation. A callback cannot loosen the existing verifier.
    verify(exposure,public=public,birth=birth,report=report,lease=stopped_lease,
           stock=stock,blind_inventory=blind_inventory,now=now)
    return canonical({"format":_DOMAIN,"birth_sha256":digest(birth),
                      "placement_sha256":independently_pinned_placement_sha256,
                      "exposure_sha256":sha256(exposure).hexdigest()}).encode()


def placement_envelope(placement,exposure,detached_signature,**checked):
    """Reassemble, then use the existing receiver to verify the signature."""
    body=placement_signable(placement,exposure,**checked)
    sig=_signature(detached_signature)
    packet=canonical({"statement":_data_json(body),"signature":sig.hex()}).encode()
    pin=_check_packet(packet,placement,exposure,public=checked["public"],birth=checked["birth"])
    if pin!=checked["independently_pinned_placement_sha256"]:
        raise PermissionError("preview_signature_handoff_placement_changed")
    return packet

