"""Fixed-path formal custody publication from independently authenticated reviews.

Internal protected CLI adapter only; callers must obtain the expected review
pins from independent custody, never from the same bytes, the model, or generic
CLI parameters. No key is returned, no draft is signed as an approval, and a
complete exact preseal may be reused without signing it again.
"""
from hashlib import sha256
import os
from pathlib import Path
from time import time
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import Authority
from first_alternate_sequence import _require_existing_lock
from local_custody_bootstrap import _DIR, _link_complete_inode, _publish
from research_blind_preflight import checked_exact_inventory
from research_birth_report import read_birth, read_transferred_birth
from research_founder_capture import BASELINE, CLOSED, PRESEAL, START, UNTRACED, WIRE_REVIEW, birth_snapshot, checked_preseal, match_review
from research_origin_intake_host import read_stopped_inventory
from research_protected_placement import _approved, _exact_origin, _reviewed_pack, _verify_stock
from research_reviewed_intake import INBOX
from research_signature_handoff import founder_envelope, founder_signable, placement_envelope, placement_signable

_CLOSED_INTAKE="v3-registration/preseal/closed-independent-review"


def _read(path,limit,*,private):
    from wsl_preview import _trusted_path
    _trusted_path(path)
    return _file_bytes(path,uid=0,limit=limit,private=private)


def _root(cfg,lock_fd):
    from wsl_preview import _idle,_role_uids
    _require_existing_lock(cfg,lock_fd)
    if os.getuid()!=0 or os.geteuid()!=0 or not _idle(*_role_uids(cfg)):
        raise PermissionError("preview_formal_signing_requires_stopped_root")


def _proof_bytes(reader,pin,limit):
    from eva.learning.method_lifecycle import _hex
    if not callable(reader) or not _hex(pin):
        raise PermissionError("preview_formal_signing_independent_pin_required")
    raw=reader()
    if type(raw) is not bytes or not 1<=len(raw)<=limit or sha256(raw).hexdigest()!=pin:
        raise PermissionError("preview_formal_signing_review_changed")
    return raw


def _sign_checked(cfg,body,public,live):
    """Private seam used only after one of the two exact checks below."""
    if live() is not True:
        raise PermissionError("preview_formal_signing_lease_changed")
    key=Ed25519PrivateKey.from_private_bytes(_read(
        cfg["state"]/"machine-custody"/"custodian.ed25519",32,private=True))
    if key.public_key().public_bytes_raw()!=public or live() is not True:
        raise PermissionError("preview_formal_signing_custodian_changed")
    signature=key.sign(body)
    if live() is not True:
        raise PermissionError("preview_formal_signing_lease_changed")
    return signature.hex()


def _commit_marker(fd,name,data,check,*,after=lambda:None,limit=8192):
    """Do not leave a usable signature if the live phase changes during fsync."""
    if check() is not True:
        raise PermissionError("preview_formal_signing_publication_changed")
    raw=os.open(".",os.O_WRONLY|os.O_TMPFILE|os.O_CLOEXEC,0o600,dir_fd=fd)
    with os.fdopen(raw,"wb") as stream:
        ours=os.fstat(stream.fileno())
        try:
            os.fchmod(stream.fileno(),0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            if check() is not True:
                raise PermissionError("preview_formal_signing_publication_changed")
            _link_complete_inode(stream.fileno(),fd,name)
            os.fsync(fd)
            after()
            if (_file_bytes(Path(f"/proc/self/fd/{fd}/{name}"),uid=0,limit=limit,private=True)!=data
                    or check() is not True):
                raise PermissionError("preview_formal_signing_publication_changed")
        except BaseException:
            try:
                current=os.stat(name,dir_fd=fd,follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if os.path.samestat(current,ours):
                    os.unlink(name,dir_fd=fd)
                    os.fsync(fd)
            raise


def publish_reviewed_founder(cfg, *, lock_fd, verify_only=False):
    """Issue the pre-start seal from a fixed custody handoff, not a CLI digest.

    Custody must independently approve and provision the expected pin into
    protected state before the issuer runs. This command cannot create that approval.
    """
    from research_founder_capture import PRESEAL_REVIEW, PRESEAL_REVIEW_PIN

    _root(cfg,lock_fd)
    pin_path=cfg["state"]/PRESEAL_REVIEW_PIN
    review_path=cfg["state"]/PRESEAL_REVIEW
    pin=_read(pin_path,64,private=True)

    def read_review():
        if _read(pin_path,64,private=True)!=pin:
            raise PermissionError("preview_formal_preseal_review_pin_changed")
        return _read(review_path,4096,private=True)

    try:
        expected=pin.decode("ascii")
    except UnicodeDecodeError:
        raise PermissionError("preview_formal_preseal_review_pin_invalid") from None
    publish_founder(cfg,lock_fd=lock_fd,read_preseal=read_review,
                    independently_pinned_preseal_sha256=expected,
                    **({"verify_only":True} if verify_only else {}))


def publish_founder(cfg,*,lock_fd,read_preseal,independently_pinned_preseal_sha256,verify_only=False):
    """Fixed pre-start handoff. Never signs after an ordinary model launch."""
    from research_formal_material import pinned_files
    from research_founder_projection import load_reviewer
    from wsl_preview import _check_warm_pin,_trusted_path
    _root(cfg,lock_fd)
    state=cfg["state"]
    _trusted_path(state,directory=True)
    pin=_check_warm_pin(cfg,founder=True)
    birth=read_birth(cfg,founder_pin=pin)
    public=_read(cfg["trust"]/"custodian.pub",32,private=False)
    baseline=_read(state/BASELINE,2048,private=True)
    forbidden=(START,CLOSED,WIRE_REVIEW,UNTRACED,"profile.json","research-birth-transfer.json")
    raw=_proof_bytes(read_preseal,independently_pinned_preseal_sha256,4096)
    proposal=_data_json(raw)
    expiry=proposal.get("expires_at")
    load_reviewer(cfg,proposal,birth)
    files=pinned_files(cfg,proposal)
    def live():
        try:
            _root(cfg,lock_fd)
            return (type(expiry) is int and time() < expiry
                    and not any(os.path.lexists(state/x) for x in forbidden)
                    and _check_warm_pin(cfg,founder=True)==pin and read_birth(cfg,founder_pin=pin)==birth
                    and _read(cfg["trust"]/"custodian.pub",32,private=False)==public
                    and _read(state/BASELINE,2048,private=True)==baseline
                    and canonical(birth_snapshot(cfg,birth,pin)).encode()==baseline
                    and _proof_bytes(read_preseal,independently_pinned_preseal_sha256,4096)==raw
                    and callable(load_reviewer(cfg,proposal,birth))
                    and pinned_files(cfg,proposal)==files)
        except (OSError,ValueError):
            return False

    target=state/PRESEAL
    if live() is not True:
        raise PermissionError("preview_formal_signing_founder_not_fresh")
    if os.path.lexists(target):
        existing=_read(target,8192,private=True)
        if (checked_preseal(existing,public,birth,now=time())!=(independently_pinned_preseal_sha256,expiry)
                or _read(target,8192,private=True)!=existing or live() is not True):
            raise PermissionError("preview_formal_signing_existing_preseal_conflict")
        return
    if verify_only:
        raise PermissionError("preview_formal_signing_existing_preseal_required")
    def validate(now):
        return {"independently_pinned_sha256":independently_pinned_preseal_sha256,
                "public":public,"birth":birth,"now":now}
    body=founder_signable(raw,**validate(int(time())))
    signature=_sign_checked(cfg,body,public,live)
    packet=founder_envelope(raw,signature,**validate(int(time())))
    fd=os.open(state,_DIR)
    try:
        if not os.path.samestat(os.fstat(fd),state.lstat()) or live() is not True:
            raise PermissionError("preview_formal_signing_state_changed")
        _commit_marker(fd,PRESEAL,packet,
                       lambda:os.path.samestat(os.fstat(fd),state.lstat()) and live() is True)
    finally:
        os.close(fd)


def publish_reviewed_placement(cfg,warm,*,lock_fd):
    """Sign only a detached closed review and placement pinned by custody.

    Unlike the preseal, these approvals require the just-stopped captured
    trial. This issuer never builds the packets or accepts caller-selected
    paths/digests, and never derives a pin from the packet under review.
    """
    from eva.learning.method_lifecycle import _hex
    from wsl_preview import _trusted_path

    _root(cfg,lock_fd)
    root=cfg["state"]/_CLOSED_INTAKE
    _trusted_path(root,directory=True,private=True)
    fd=os.open(root,_DIR)
    try:
        expected={"placement.json","placement.sha256","closed-review.json","closed-review.sha256"}
        def stable():
            _root(cfg,lock_fd)
            if not os.path.samestat(os.fstat(fd),root.lstat()) or set(os.listdir(fd))!=expected:
                raise PermissionError("preview_formal_closed_review_inventory_changed")
        def pin_for(name):
            stable()
            raw=_read(root/(name+".sha256"),64,private=True)
            try:
                pin=raw.decode("ascii")
            except UnicodeError:
                pin=""
            if not _hex(pin):
                raise PermissionError("preview_formal_closed_review_bad_pin")
            return pin
        p_pin=pin_for("placement")
        e_pin=pin_for("closed-review")
        def read(name,limit):
            def check():
                if (pin_for("placement"),pin_for("closed-review"))!=(p_pin,e_pin):
                    raise PermissionError("preview_formal_closed_review_pin_changed")
            check()
            raw=_read(root/(name+".json"),limit,private=True)
            check()
            return raw
        publish_placement(cfg,warm,lock_fd=lock_fd,read_placement=lambda:read("placement",170*1024),
                          independently_pinned_placement_sha256=p_pin,
                          read_closed_review=lambda:read("closed-review",4096),
                          independently_pinned_closed_review_sha256=e_pin)
    finally:
        os.close(fd)


def publish_placement(cfg,warm,*,lock_fd,read_placement,independently_pinned_placement_sha256,
                      read_closed_review,independently_pinned_closed_review_sha256):
    """Issue exposure and publish placement from independent, pinned reviews.

    The capture receipt corroborates the observed part of the closed review;
    it does not approve labels, shared ingress or original-pool membership.
    Those proofs still need independently authenticated ingress.
    """
    from research_exposure_issuer import issue
    from wsl_preview import _check_warm_pin,_research_stopped_lease,_trusted_path
    _root(cfg,lock_fd)
    state=cfg["state"]
    found,profile=_check_warm_pin(cfg,founder=True),_check_warm_pin(cfg)
    stopped=_research_stopped_lease(cfg,profile)
    lease=stopped()
    if type(lease) is not dict or not lease:
        raise PermissionError("preview_formal_signing_requires_stopped_root")
    lease=dict(lease)
    birth=read_transferred_birth(cfg,founder_pin=found,warm_pin=profile,include_transfer=True)
    public=_read(cfg["trust"]/"custodian.pub",32,private=False)
    placement=_proof_bytes(read_placement,independently_pinned_placement_sha256,170*1024)
    closed_review=_proof_bytes(read_closed_review,independently_pinned_closed_review_sha256,4096)
    review=_data_json(closed_review)
    preseal=_read(state/PRESEAL,8192,private=True)
    initial_birth={k:v for k,v in birth.items() if k!="transfer_sha256"}
    seal_pin,_=checked_preseal(preseal,public,initial_birth,now=time())
    preseal_raw=canonical(_data_json(preseal)["statement"]["preseal"]).encode()
    manifest,parts=_approved(placement,independently_pinned_placement_sha256)
    request,stock,index,approval=map(_data_json,parts)
    before=read_stopped_inventory(cfg,warm,lock_fd=lock_fd)
    report=_exact_origin(before,request,birth)
    vault=state/"v3-registration"/"preseal"/"research-blind"
    scope=SimpleNamespace(owner=report["owner"],plan_sha256=report["plan"],
                          applicability_sha256=request["applicability_sha256"])
    inventory=checked_exact_inventory(vault,parts[2],scope)
    pack=_reviewed_pack(cfg,manifest,request)
    if digest(inventory)!=manifest["expected_inventory_sha256"]:
        raise PermissionError("preview_formal_signing_inventory_changed")
    _verify_stock(request,stock,index,approval,public,report)

    def capture(statement,born,pub,*,closed_dossier=False):
        match_review(cfg,statement,born,pub,closed_dossier=closed_dossier)
        return True

    time_bound=stock.get("expires_at")
    inbox=state/INBOX
    parent=inbox.parent
    _trusted_path(parent,directory=True,private=True)
    def live():
        try:
            _root(cfg,lock_fd)
            return (type(time_bound) is int and time()<time_bound and stopped()==lease
                    and _check_warm_pin(cfg,founder=True)==found and _check_warm_pin(cfg)==profile
                    and read_transferred_birth(cfg,founder_pin=found,warm_pin=profile,include_transfer=True)==birth
                    and _read(cfg["trust"]/"custodian.pub",32,private=False)==public
                    and _proof_bytes(read_placement,independently_pinned_placement_sha256,170*1024)==placement
                    and _proof_bytes(read_closed_review,independently_pinned_closed_review_sha256,4096)==closed_review
                    and _read(state/PRESEAL,8192,private=True)==preseal
                    and _reviewed_pack(cfg,manifest,request)==pack
                    and checked_exact_inventory(vault,parts[2],scope)==inventory
                    and capture(review,birth,public,closed_dossier=True) and stopped()==lease)
        except (OSError,ValueError,KeyError,TypeError):
            return False

    if os.path.lexists(inbox) or live() is not True:
        raise PermissionError("preview_formal_signing_placement_not_fresh")
    exposure=issue(
        preseal_raw=preseal_raw,preseal_pin=seal_pin,
        exposure_raw=closed_review,exposure_pin=independently_pinned_closed_review_sha256,
        birth=birth,report=report,stopped_lookup=lambda: lease if live() else None,
        stock=stock,blind_inventory=inventory,authority=Authority(public,report["trust_revision"]),
        sign_custody=lambda body: bytes.fromhex(_sign_checked(cfg,body,public,live)))
    def validated(now):
        return {"independently_pinned_placement_sha256":independently_pinned_placement_sha256,
                "public":public,"birth":birth,"report":report,"stopped_lease":lease,"stock":stock,
                "blind_inventory":inventory,"now":now,"check_capture":capture}
    body=placement_signable(placement,exposure,**validated(time()))
    sig=_sign_checked(cfg,body,public,live)
    review_pin=placement_envelope(placement,exposure,sig,**validated(time()))
    root_fd=os.open(parent,_DIR)
    try:
        if not os.path.samestat(os.fstat(root_fd),parent.lstat()) or live() is not True:
            raise PermissionError("preview_formal_signing_inbox_parent_changed")
        os.mkdir(inbox.name,0o700,dir_fd=root_fd)
        inode=os.open(inbox.name,_DIR,dir_fd=root_fd)
        try:
            if (not os.path.samestat(os.fstat(inode),inbox.lstat())
                    or os.listdir(inode) or live() is not True):
                raise PermissionError("preview_formal_signing_inbox_changed")
            _publish(inode,"placement.json",placement,0o600)
            _publish(inode,"exposure.json",exposure,0o600)
            if not os.path.samestat(os.fstat(inode),inbox.lstat()) or live() is not True:
                raise PermissionError("preview_formal_signing_inbox_changed")
            def final():
                return (os.path.samestat(os.fstat(root_fd),parent.lstat())
                        and os.path.samestat(os.fstat(inode),inbox.lstat()) and live() is True
                        and (_read(inbox/"placement.json",170*1024,private=True),
                             _read(inbox/"exposure.json",4096,private=True))==(placement,exposure))
            _commit_marker(inode,"review-pin.json",review_pin,final,after=lambda:os.fsync(root_fd))
        finally:
            os.close(inode)
    finally:
        os.close(root_fd)
