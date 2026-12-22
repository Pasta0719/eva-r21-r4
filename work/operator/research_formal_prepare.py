"""Protected preparation stages. Never starts EVA or obtains model output."""
import os
from hashlib import sha256
from pathlib import Path

from deployment_material import _file_bytes
from eva.perception.example_manifest import parse_selected_table
from local_custody_bootstrap import _DIR
from research_formal_a_author import _POLICY, assemble
from research_formal_material import inspect_a
from research_founder_capture import (A_POLICY_PIN, BASELINE, CLOSED, INPUT_PROJECTION, PRESEAL,
                                      PRESEAL_REVIEW, START, UNTRACED, WIRE_REVIEW,
                                      birth_snapshot)
from research_numeric_exposure import case_identity


PROPOSAL="research-founder-preseal-proposal.json"


def _fresh(cfg, lock_fd, *, reviewing=False, publishing=False):
    from research_birth_report import read_birth
    from research_formal_signature_publish import _read, _root
    from eva.kernel import canonical
    from wsl_preview import _check_warm_pin

    _root(cfg,lock_fd)
    state=cfg["state"]
    if any(os.path.lexists(state/name) for name in (
           START,CLOSED,UNTRACED,PRESEAL,WIRE_REVIEW,
           *((PRESEAL_REVIEW,) if not publishing else ()),
           *((INPUT_PROJECTION,) if not reviewing else ()),
           "profile.json","research-birth-transfer.json")):
        raise PermissionError("preview_formal_author_requires_fresh_birth")
    pin=_check_warm_pin(cfg,founder=True)
    birth=read_birth(cfg,founder_pin=pin)
    if _read(state/BASELINE,2048,private=True)!=canonical(birth_snapshot(cfg,birth,pin)).encode():
        raise PermissionError("preview_formal_author_birth_changed")
    return birth


def validate_policy_approval(approval):
    """Check detached pin bytes without creating birth, opening keys or writing."""
    from research_formal_a_author import _approved
    if type(approval) is not bytes or len(approval)!=65 or not approval.endswith(b"\n"):
        raise PermissionError("preview_formal_policy_approval_expected")
    try:
        pin=approval[:-1].decode("ascii")
    except UnicodeError:
        raise PermissionError("preview_formal_policy_approval_expected") from None
    _approved(_POLICY,pin)
    return approval[:-1]


def install_approved_policy(cfg, approval, *, lock_fd):
    """Provision the independently supplied exact policy pin on a fresh birth."""
    from research_formal_signature_publish import _commit_marker
    from research_formal_a_recovery import CHECKPOINT
    policy=validate_policy_approval(approval)
    state=cfg["state"]
    if os.path.lexists(state/A_POLICY_PIN):
        from research_formal_signature_publish import _read
        birth=_fresh(cfg,lock_fd,reviewing=True,publishing=True)
        if (_read(state/A_POLICY_PIN,64,private=True)!=policy
                or _fresh(cfg,lock_fd,reviewing=True,publishing=True)!=birth):
            raise PermissionError("preview_formal_policy_pin_changed")
        return
    birth=_fresh(cfg,lock_fd)
    if (os.path.lexists(state/PROPOSAL)
            or os.path.lexists(state/CHECKPOINT)
            or os.path.lexists(state/"v3-registration"/"preseal")
            or any((cfg["private"]/"trial-inputs").iterdir())
            or any((cfg["private"]/"trial").iterdir())
            or os.path.lexists(cfg["private"]/"drafts"/"formal-founder-a.witness.json")):
        raise PermissionError("preview_formal_policy_stage_not_empty")
    fd=os.open(state,_DIR)
    try:
        def live():
            return os.path.samestat(os.fstat(fd),state.lstat()) and _fresh(cfg,lock_fd)==birth
        _commit_marker(fd,A_POLICY_PIN,policy,live)
    finally:
        os.close(fd)


def prepare_a(cfg, warm, *, lock_fd):
    """Generate and independently check protected A, then run existing pack-trial."""
    from eva.learning.preview_operator_host import _private_path
    from public_founder_material import public_founder_material
    from research_formal_signature_publish import _read
    from research_founder_sources import checked_sources
    from supervise_phase import _supervise_phase
    from wsl_preview import _idle, _role_uids

    birth=_fresh(cfg,lock_fd)
    policy=cfg["state"]/A_POLICY_PIN
    original=_read(policy,64,private=True)
    approved=original.decode("ascii")
    public=lambda:checked_sources(cfg["founder_input"],owner=birth["owner"],uid=cfg["founder_uid"])
    sources=public()
    visible=[]
    for name,data in public_founder_material(birth["owner"]).items():
        if name.endswith(".json") and name!="sources.json":
            _,_,rows=parse_selected_table(data.decode(),Path(name).suffix)
            visible.extend(row[0] for row in rows)
    source_root=cfg["private"]/"trial-inputs"
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    origin=_private_path(source_root,evaluator=uid,owner=uid)
    fd=os.open(source_root,_DIR)
    try:
        def guard():
            here=os.fstat(fd)
            if ((here.st_dev,here.st_ino)!=origin
                    or _private_path(source_root,evaluator=uid,owner=uid)!=origin
                    or _fresh(cfg,lock_fd)!=birth or public()!=sources
                    or _read(policy,64,private=True)!=original):
                raise PermissionError("preview_formal_author_state_changed")
            return True
        from research_formal_a_author import _approved
        from research_formal_a_recovery import CHECKPOINT,LIMIT,checkpoint,restored,finish_sources
        from research_formal_signature_publish import _commit_marker
        _approved(_POLICY,approved)
        state=cfg["state"]
        checkpoint_path=state/CHECKPOINT
        if os.path.lexists(checkpoint_path):
            checkpoint_raw=_read(checkpoint_path,LIMIT,private=True)
            files=restored(checkpoint_raw,birth,original,sources["sources_sha256"])
        else:
            if os.listdir(fd) or any(any((cfg["private"]/n).iterdir()) for n in ("trial","drafts")):
                raise PermissionError("preview_formal_author_stage_not_empty")
            files=assemble(policy=_POLICY,approved_policy_sha256=approved,
                           excluded_inputs=tuple(visible),still_independent=guard)
            checkpoint_raw=checkpoint(birth,original,sources["sources_sha256"],files)
            statefd=os.open(state,_DIR)
            try:
                _commit_marker(statefd,CHECKPOINT,checkpoint_raw,
                    lambda:os.path.samestat(os.fstat(statefd),state.lstat()) and guard(),limit=LIMIT)
            finally:
                os.close(statefd)
        def bound():
            return guard() and _read(checkpoint_path,LIMIT,private=True)==checkpoint_raw
        finish_sources(fd,files,uid,gid,bound)
        trusted=Path(f"/proc/self/fd/{fd}")
        def verify():
            if not bound():
                raise PermissionError("preview_formal_author_checkpoint_changed")
            if set(os.listdir(fd))!=files.keys() or any(
                    _file_bytes(trusted/name,uid=uid,limit=65536,private=True)!=data
                    for name,data in files.items()):
                raise PermissionError("preview_formal_author_stage_bytes_changed")
            return inspect_a(trusted,approved_source_sha256=sha256(files["sources.json"]).hexdigest(),
                             allowed_families=frozenset(("absolute_total","absolute_median")),
                             still_independent=guard,owner=uid)
        rows,counts=verify()
        if {case_identity(list(row)) for row in rows} & set(map(case_identity,visible)):
            raise PermissionError("preview_formal_a_public_case_overlap")
        output,drafts=cfg["private"]/"trial",cfg["private"]/"drafts"
        complete=(set(os.listdir(output))=={"cohort.sqlite"} and
                  all(os.path.lexists(drafts/n) for n in ("trial.pack.json","formal-founder-a.witness.json")))
        launch=warm.role(mode="review-formal-founder-a" if complete else "pack-formal-founder-a")
        _supervise_phase(argv=launch.command,role_executable=launch.executable,home=launch.home,
                         uid=launch.uid,gid=launch.gid,isolated=True,deadline=min(launch.deadline,60))
        if not _idle(*_role_uids(cfg)) or verify()!=(rows,counts):
            raise PermissionError("preview_formal_a_pack_changed")
        return rows,counts
    finally:
        os.close(fd)

def prepare_ab(cfg, warm, *, lock_fd):
    """Prepare the exact corpus before model launch; no approval or seal issued."""
    from time import time
    from deployment_material import _data_json
    from eva.kernel import canonical
    from eva.learning.method_lifecycle import _hex
    from eva.learning.preview_operator_host import _private_path
    from research_cohort_stage import _checked_manifest
    from research_exposure_issuer import _PRESEAL, PROJECTION_PIN
    from research_formal_b_author import assemble_public_b
    from research_formal_preseal_review import _commit_review_record, _matching
    from research_formal_prepare_recovery import (CHECKPOINT, INTENT, INTENT_LIMIT, LIMIT, PENDING, _files,
                                                   finish_vault, intent_bytes, materialize_pending,
                                                   read_intent, snapshot, validated)
    from research_formal_signature_publish import _read
    from research_formal_material import pinned_files
    from research_founder_projection import _BINDINGS, _FORMAT, load_reviewer
    from wsl_preview import _trusted_path

    state=cfg["state"]
    proposal=PROPOSAL
    vault=state/"v3-registration"/"preseal"/"research-blind"
    checkpoint=state/CHECKPOINT
    intent=state/INTENT
    resume=os.path.lexists(intent) or os.path.lexists(checkpoint)
    birth=_fresh(cfg,lock_fd,reviewing=resume)
    policy_raw=_read(state/A_POLICY_PIN,64,private=True)
    if not resume:
        if any(os.path.lexists(path) for path in (vault,vault.parent/PENDING,state/proposal)):
            raise PermissionError("preview_formal_author_existing_proposal")
        rows,counts=prepare_a(cfg,warm,lock_fd=lock_fd)
    uid=cfg["evaluator_uid"]
    draft=cfg["private"]/"drafts"
    _private_path(draft,evaluator=uid,owner=uid)
    witness_name=draft/"formal-founder-a.witness.json"
    witness_raw=_file_bytes(witness_name,uid=uid,limit=2048,private=True)
    witness=_data_json(witness_raw)
    if (set(witness)!={"format","cohort_sha256","pack_sha256","sources_sha256"}
            or witness["format"]!="eva-preview-formal-founder-a-witness/1"
            or not all(_hex(witness[n]) for n in ("cohort_sha256","pack_sha256","sources_sha256"))
            or canonical(witness).encode()!=witness_raw):
        raise PermissionError("preview_formal_a_witness_bad_shape")
    pack_name=draft/"trial.pack.json"
    pack_raw=_file_bytes(pack_name,uid=uid,limit=65536,private=True)
    _checked_manifest(pack_raw,witness["pack_sha256"],witness["cohort_sha256"])
    def guard():
        if (_fresh(cfg,lock_fd,reviewing=True)!=birth
                or _read(state/A_POLICY_PIN,64,private=True)!=policy_raw
                or _file_bytes(witness_name,uid=uid,limit=2048,private=True)!=witness_raw
                or _file_bytes(pack_name,uid=uid,limit=65536,private=True)!=pack_raw):
            raise PermissionError("preview_formal_a_witness_changed")
        return True

    if not resume:
        blobs=assemble_public_b(birth["owner"],reviewed_a=rows,still_independent=guard)
        keys=sorted(name[:-5] for name in blobs if not name.endswith(".sources.json"))
        b_rows=[row for key in keys for row in _data_json(blobs[key+".json"])["inputs"]]
        b_commit=sha256(canonical([[key,sha256(blobs[key+".sources.json"]).hexdigest(),
                                         sha256(blobs[key+".json"]).hexdigest()] for key in keys]).encode()).hexdigest()
        now=int(time())
        seal={"format":_PRESEAL,"cohort_sha256":witness["cohort_sha256"],
              "sources_sha256":witness["sources_sha256"],"blind_pool_sha256":b_commit,
              "frozen_at":now,"expires_at":now+7200}
        projection=canonical({"format":_FORMAT,**{k:seal[k] for k in _BINDINGS},
                              "a":rows,"b":b_rows}).encode()
        seal[PROJECTION_PIN]=sha256(projection).hexdigest()
        base=snapshot(birth,witness_raw,policy_raw,seal=seal,projection=projection,blobs=blobs,
                      counts=counts,b_count=len(b_rows),vault_pin=(0,0))
        intent_raw=intent_bytes(base,blobs)
        read_intent(intent_raw,birth,witness_raw,policy_raw)
        # Arm the existing protected/native Founder route even if power is
        # lost immediately after the intent (before there is any B vault).
        # These are empty root-only containers, not publication of B bytes.
        for path in (vault.parent.parent,vault.parent):
            guard()
            if not os.path.lexists(path):
                path.mkdir(mode=0o700)
            _trusted_path(path,directory=True,private=True)
            if path==vault.parent and os.listdir(vault.parent):
                raise PermissionError("preview_formal_prepare_unbound_b_stage")
        for path in (vault.parent,vault.parent.parent,state):
            ancestor=os.open(path,_DIR)
            try:
                if not os.path.samestat(os.fstat(ancestor),path.lstat()):
                    raise PermissionError("preview_formal_prepare_parent_changed")
                os.fsync(ancestor)
            finally:
                os.close(ancestor)
        fd=os.open(state,_DIR)
        try:
            _commit_review_record(fd,state,INTENT,intent_raw,
                lambda:os.path.samestat(os.fstat(fd),state.lstat()) and guard()
                    and time()<seal["expires_at"])
        finally:
            os.close(fd)
    else:
        intent_raw=_read(intent,INTENT_LIMIT,private=True)
    base,blobs=read_intent(intent_raw,birth,witness_raw,policy_raw)
    seal=base["seal"]

    def intent_live():
        return guard() and time()<seal["expires_at"] and _read(intent,INTENT_LIMIT,private=True)==intent_raw

    if os.path.lexists(checkpoint):
        checkpoint_raw=_read(checkpoint,LIMIT,private=True)
    else:
        pending=vault.parent/PENDING
        if any(os.path.lexists(path) for path in (vault,state/proposal,state/INPUT_PROJECTION)):
            raise PermissionError("preview_formal_author_checkpoint_missing")
        for path in (vault.parent.parent,vault.parent):
            if not intent_live():
                raise PermissionError("preview_formal_prepare_intent_expired")
            if not os.path.lexists(path):
                path.mkdir(mode=0o700)
            _trusted_path(path,directory=True,private=True)
        vault_pin=materialize_pending(vault.parent,blobs,live=intent_live)
        # Make the pending name and any newly created ancestors durable before
        # publishing a checkpoint that promises their exact original bytes.
        for parent in (vault.parent,vault.parent.parent,state):
            guard()
            ancestor=os.open(parent,_DIR)
            try:
                if not os.path.samestat(os.fstat(ancestor),parent.lstat()):
                    raise PermissionError("preview_formal_prepare_parent_changed")
                os.fsync(ancestor)
            finally:
                os.close(ancestor)
        if _files(pending,base["files"])!=vault_pin:
            raise PermissionError("preview_formal_prepare_intent_vault_changed")
        record={**base,"vault_pin":list(vault_pin)}
        checkpoint_raw=canonical(record).encode()
        validated(checkpoint_raw,birth,witness_raw,policy_raw)
        fd=os.open(state,_DIR)
        try:
            _commit_review_record(fd,state,CHECKPOINT,checkpoint_raw,
                lambda:os.path.samestat(os.fstat(fd),state.lstat()) and intent_live()
                    and _files(pending,record["files"])==vault_pin)
        finally:
            os.close(fd)
    record=validated(checkpoint_raw,birth,witness_raw,policy_raw)
    if {**record,"vault_pin":[0,0]}!=base:
        raise PermissionError("preview_formal_prepare_intent_checkpoint_mismatch")
    def live():
        return intent_live() and _read(checkpoint,LIMIT,private=True)==checkpoint_raw

    projection=record["projection"].encode("ascii")
    seal_raw=canonical(seal).encode()
    if _matching(state/proposal,seal_raw) and not _matching(state/INPUT_PROJECTION,projection):
        raise PermissionError("preview_formal_prepare_proposal_without_projection")
    _matching(state/INPUT_PROJECTION,projection)
    finish_vault(vault.parent,record["files"],record["vault_pin"],live=live)
    physical=pinned_files(cfg,seal)
    fd=os.open(state,_DIR)
    try:
        def bound():
            return (os.path.samestat(os.fstat(fd),state.lstat()) and live()
                    and pinned_files(cfg,seal)==physical)
        _commit_review_record(fd,state,INPUT_PROJECTION,projection,bound)
        def projected():
            return bound() and callable(load_reviewer(cfg,seal,birth))
        _commit_review_record(fd,state,proposal,seal_raw,projected)
        if not projected():
            raise PermissionError("preview_formal_material_readback_changed")
    finally:
        os.close(fd)
    return record["counts"],record["blind"]
