"""Independent custody review for an exact, already authorised material policy.

Separate CLI phase and no model or signer access. Derive the approval from
actual protected bytes, not from supplied proposal digests. Policy provenance
must already be pinned by custody independently of this batch.
"""
from hashlib import sha256
import os
import ctypes
from secrets import token_hex
from pathlib import Path
from time import time

from cohort_pack import _formal_expected_groups, _read_inputs
from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from eva.perception.example_manifest import parse_selected_table
from local_custody_bootstrap import _DIR
from public_founder_material import public_founder_material
from research_exposure_issuer import PROJECTION_PIN, reviewed_preseal
from research_formal_a_author import _COUNTS, _POLICY, _SPLITS, _approved, conforms_to_policy
from research_formal_b_author import review_public_b
from research_formal_material import inspect_a, pinned_files
from research_formal_prepare import PROPOSAL, _fresh
from research_formal_signature_publish import _read
from research_founder_capture import A_POLICY_PIN, INPUT_PROJECTION, PRESEAL_REVIEW, PRESEAL_REVIEW_PIN
from research_founder_projection import _BINDINGS, _FORMAT, _LIMIT, load_reviewer
from research_founder_sources import checked_sources
from research_numeric_exposure import case_identity


def _verify_projection(raw, seal, a, b):
    ordered=[row for name,blob in sorted(b.items()) if not name.endswith(".sources.json")
             for row in _data_json(blob)["inputs"]]
    expected=canonical({"format":_FORMAT,**{key:seal[key] for key in _BINDINGS},
                        "a":a,"b":ordered}).encode()
    if raw!=expected or seal.get(PROJECTION_PIN)!=sha256(expected).hexdigest():
        raise PermissionError("preview_formal_review_input_projection_mismatch")
    return len(ordered)


def _review_a(root, uid, native, guard):
    source_raw=_file_bytes(root/"sources.json",uid=uid,limit=65536,private=True)
    material=_read_inputs(root,owner=uid)
    for files,_ in material:
        for (split,name,_,raw),(expected,size) in zip(files,zip(_SPLITS,_COUNTS),strict=True):
            _,_,rows=parse_selected_table(raw.decode("utf-8"),Path(name).suffix)
            if split!=expected or not conforms_to_policy([row[0] for row in rows],size):
                raise PermissionError("preview_formal_review_a_partition_mismatch")
    rows,counts=inspect_a(root,approved_source_sha256=sha256(source_raw).hexdigest(),
                         allowed_families=frozenset(("absolute_total","absolute_median")),
                         still_independent=guard,owner=uid)
    if (_read_inputs(root,owner=uid)!=material
            or _formal_expected_groups(material)!=native["groups"]):
        raise PermissionError("preview_formal_review_a_scope_mismatch")
    return rows,counts



def _matching(path, body):
    if not os.path.lexists(path):
        return False
    if _read(path,len(body),private=True)!=body:
        raise PermissionError("preview_formal_review_existing_record_conflict")
    return True


def _commit_review_record(fd,root,name,body,live):
    """Publish atomically without replacing evidence; interrupted temps are inert."""
    if live() is not True:
        raise PermissionError("preview_formal_review_binding_changed")
    if _matching(root/name,body):
        return
    tmp=".formal-review-pending-"+token_hex(16)
    obj=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=fd)
    try:
        with os.fdopen(obj,"wb") as stream:
            os.fchmod(stream.fileno(),0o600)
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        if live() is not True:
            raise PermissionError("preview_formal_review_binding_changed")
        move=ctypes.CDLL(None,use_errno=True).renameat2
        move.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
        move.restype=ctypes.c_int
        if move(fd,os.fsencode(tmp),fd,os.fsencode(name),1):
            raise OSError(ctypes.get_errno(),"preview_formal_review_atomic_noreplace")
        os.fsync(fd)
        if not _matching(root/name,body) or live() is not True:
            raise PermissionError("preview_formal_review_binding_changed")
    finally:
        try:
            os.unlink(tmp,dir_fd=fd)
        except FileNotFoundError:
            pass


def _publish_review_pair(state,raw,pin,live):
    review_path,pin_path=(state/n for n in (PRESEAL_REVIEW,PRESEAL_REVIEW_PIN))
    if _matching(pin_path,pin) and not _matching(review_path,raw):
        raise PermissionError("preview_formal_review_pin_without_review")
    fd=os.open(state,_DIR)
    try:
        def bound():
            return os.path.samestat(os.fstat(fd),state.lstat()) and live() is True
        _commit_review_record(fd,state,PRESEAL_REVIEW,raw,bound)
        def live_pin():
            return bound() and _matching(review_path,raw)
        _commit_review_record(fd,state,PRESEAL_REVIEW_PIN,pin,live_pin)
    finally:
        os.close(fd)


def approve(cfg, warm, *, lock_fd):
    from eva.learning.preview_operator_host import _private_path
    from prospective_blind_corpus import MAX_BYTES
    from prospective_comparison_host import _SOURCE_MAX
    from research_cohort_stage import _checked_manifest
    from supervise_phase import _supervise_phase

    birth=_fresh(cfg,lock_fd,reviewing=True,publishing=True)
    state=cfg["state"]
    policy=_read(state/A_POLICY_PIN,64,private=True)
    _approved(_POLICY,policy.decode("ascii"))
    raw=_read(state/PROPOSAL,4096,private=True)
    proposed_hash=sha256(raw).hexdigest()
    seal=reviewed_preseal(raw,proposed_hash)  # Syntax only; not approval.
    at,expiry=(seal[n] for n in ("frozen_at","expires_at"))
    if type(at) is not int or type(expiry) is not int or not 0<at<=int(time())<expiry or expiry-at!=7200:
        raise PermissionError("preview_formal_review_not_current")
    physical=pinned_files(cfg,seal)
    uid=cfg["evaluator_uid"]
    sources=cfg["private"]/"trial-inputs"
    drafts=cfg["private"]/"drafts"
    dirs=tuple(_private_path(path,evaluator=uid,owner=uid) for path in (sources,drafts))
    original_public=checked_sources(cfg["founder_input"],owner=birth["owner"],uid=cfg["founder_uid"])
    projection=_read(state/INPUT_PROJECTION,_LIMIT,private=True)
    wp,pp=(drafts/name for name in ("formal-founder-a.witness.json","trial.pack.json"))
    original_witness=_file_bytes(wp,uid=uid,limit=2048,private=True)
    witness=_data_json(original_witness)
    original_pack=_file_bytes(pp,uid=uid,limit=65536,private=True)
    native=_checked_manifest(original_pack,witness["pack_sha256"],seal["cohort_sha256"])
    if any(witness[n]!=seal[n] for n in ("cohort_sha256","sources_sha256")):
        raise PermissionError("preview_formal_review_a_witness_mismatch")

    def guard():
        if (_fresh(cfg,lock_fd,reviewing=True,publishing=True)!=birth or int(time())>=expiry
                or _read(state/A_POLICY_PIN,64,private=True)!=policy
                or _read(state/PROPOSAL,4096,private=True)!=raw
                or _read(state/INPUT_PROJECTION,_LIMIT,private=True)!=projection
                or tuple(_private_path(path,evaluator=uid,owner=uid) for path in (sources,drafts))!=dirs
                or checked_sources(cfg["founder_input"],owner=birth["owner"],uid=cfg["founder_uid"])!=original_public
                or _file_bytes(wp,uid=uid,limit=2048,private=True)!=original_witness
                or _file_bytes(pp,uid=uid,limit=65536,private=True)!=original_pack):
            raise PermissionError("preview_formal_review_binding_changed")
        return True

    rows,counts=_review_a(sources,uid,native,guard)
    selections=public_founder_material(birth["owner"])
    known=[]
    for name,body in selections.items():
        if name.endswith(".json") and name!="sources.json":
            _,_,visible=parse_selected_table(body.decode("utf-8"),".json")
            known.extend(case_identity(row[0]) for row in visible)
    if set(known) & {case_identity(list(row)) for row in rows}:
        raise PermissionError("preview_formal_review_public_case_overlap")

    vault=state/"v3-registration"/"preseal"/"research-blind"
    def read_b():
        guard()
        if pinned_files(cfg,seal)!=physical:
            raise PermissionError("preview_formal_review_pool_changed")
        return {name:_read(vault/name,(_SOURCE_MAX if name.endswith(".sources.json") else MAX_BYTES),
                           private=True) for name in sorted(os.listdir(vault))}
    b=review_public_b(birth["owner"],reviewed_a=rows,read_existing=read_b,still_independent=guard)
    bcount=_verify_projection(projection,seal,rows,b)
    if not callable(load_reviewer(cfg,seal,birth)):
        raise PermissionError("preview_formal_review_comparator_unavailable")

    role=warm.role(mode="review-formal-founder-a")
    _supervise_phase(argv=role.command,role_executable=role.executable,home=role.home,
                     uid=role.uid,gid=role.gid,isolated=True,deadline=min(role.deadline,60))
    if _review_a(sources,uid,native,guard)!=(rows,counts) or read_b()!=b:
        raise PermissionError("preview_formal_review_readback_changed")

    def live():
        return guard() and pinned_files(cfg,seal)==physical

    # Even on retry, independently recompute everything above. Existing
    # records are kept only when their exact bytes match this live review.
    _publish_review_pair(state,raw,proposed_hash.encode("ascii"),live)
    return counts,bcount
