"""First-stage protected v3 source custody approval, never evaluator authority."""
import os
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from deployment_material import _file_bytes
from enrollment_entry import _RESEARCH_V3, _check_research_draft
from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import DECLARATION, DOMAIN
from eva.learning.method_lifecycle import _hex
from local_custody_bootstrap import _publish

FORMAT = "eva-preview-v3-custody-approval/1"


def _bound_statement(request, draft, stop, precommit):
    _check_research_draft("custody",request)
    envelope=draft.get("draft", {}) if type(draft) is dict else {}
    statement=envelope.get("statement") if type(envelope) is dict else None
    fields={"type","assertion","owner","incumbent_genome","incumbent_epoch","trust_revision",
            "custody_recovery_era","study_protocol_id","sources_sha256","applicability_sha256"}
    if (request["format"] != _RESEARCH_V3 or type(statement) is not dict or set(statement) != fields
            or draft != {"format":"eva-preview-unsigned-enrollment/1","kind":"custody",
                         "signable_utf8":canonical(statement),
                         "draft":{"statement":statement,"status":"unsigned_research_draft"}}
            or type(statement["incumbent_epoch"]) is not int or statement["incumbent_epoch"] < 0
            or statement["type"] != DOMAIN or statement["assertion"] != DECLARATION
            or request["owner"] != stop["owner"] or request["submission_key"] != stop["submission_key"]
            or request["pinned_submission_sha256"] != stop["submission_sha256"]
            or request["plan_hash"] != stop["plan"]
            or statement["applicability_sha256"] != request["applicability_sha256"]
            or statement["applicability_sha256"] != precommit
            or (statement["owner"],statement["incumbent_genome"],statement["incumbent_epoch"],
                statement["trust_revision"],statement["custody_recovery_era"]) !=
               (stop["owner"],stop["parent"],stop["epoch"],stop["trust_revision"],stop["recovery_era"])
            or not all(_hex(statement[name]) for name in ("sources_sha256","study_protocol_id"))):
        raise PermissionError("preview_research_wrong_custody_draft")
    return statement


def _stock_lease(request, statement, stop, stock, authenticated_stock_sha256):
    fields={"format","cohort_sha256","sources_sha256","applicability_sha256","expires_at"}
    values=("cohort_sha256","sources_sha256","applicability_sha256")
    if (type(stock) is not dict or set(stock) != fields
            or stock["format"] != "eva-preview-independent-research-stock/1"
            or not all(_hex(stock[key]) for key in values)
            or not _hex(authenticated_stock_sha256)
            or digest(stock) != authenticated_stock_sha256
            or stock["cohort_sha256"] != request["cohort_sha256"]
            or stock["sources_sha256"] != statement["sources_sha256"]
            or stock["applicability_sha256"] != statement["applicability_sha256"]
            or type(stock["expires_at"]) is not int
            or not time.time() < stock["expires_at"]):
        raise PermissionError("preview_research_stale_or_unbound_stock")
    return {"stop_sha256":digest(stop),"stock_sha256":authenticated_stock_sha256,
            "expires_at":stock["expires_at"]}


def publish_first_approval(*, request, draft, stop, independently_pinned_sha256,
                           stock, authenticated_stock_sha256, read_live_binding,
                           root_key_path, root_public_path, approval_dir):
    """Root-only; keep the stopped evidence, stock, and expiry live across publication.

    The host obtains authenticated_stock_sha256 independently of proposed input
    and already authenticates the corpus/descriptor inventory. Its live reader
    must freshly resolve that approved inventory, exact stopped profile/report
    and publication lease while holding the protected supervisor lock.
    """
    if os.getuid()!=0 or os.geteuid()!=0:
        raise PermissionError("preview_research_custody_root_required")
    output=os.fstat(approval_dir)
    if output.st_uid != 0 or (output.st_mode & 0o777) != 0o700:
        raise PermissionError("preview_research_unprotected_custody_output")
    statement=_bound_statement(request,draft,stop,independently_pinned_sha256)
    lease=_stock_lease(request,statement,stop,stock,authenticated_stock_sha256)

    def check():
        if read_live_binding() != lease or time.time() >= lease["expires_at"]:
            raise PermissionError("preview_research_custody_lease_changed")

    check()
    public=_file_bytes(root_public_path,uid=0,limit=32,private=False)
    check()
    key=Ed25519PrivateKey.from_private_bytes(_file_bytes(root_key_path,uid=0,limit=32,private=True))
    if key.public_key().public_bytes_raw()!=public:
        raise PermissionError("preview_research_custody_key_changed")
    check()
    approval={"format":FORMAT,"request":request,
              "attestation":{"statement":statement,"signature":key.sign(canonical(statement).encode()).hex()}}
    if public != _file_bytes(root_public_path,uid=0,limit=32,private=False):
        raise PermissionError("preview_research_custody_key_changed")
    check()
    _publish(approval_dir,"research-custody.json",canonical(approval).encode(),0o600)
    # If the lease was lost during durable I/O, never report approval current.
    # Preserve the receipt (further use independently rechecks the same lease).
    check()
