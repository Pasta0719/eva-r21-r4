"""Keyless independent evaluator for one exact already stopped C observation."""
from dataclasses import asdict
from pathlib import Path
import os
import stat

from cold_operator import _DIR, _READ
from deployment_material import _data_json, _expected_scope, _file_bytes
from matched_research_projection import stopped_matched_learning_summary
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_retained_snapshot import _load_supervised_retained_file
from eva.learning.retained_install_proof import installed_verifier
from eva.learning.typed_method_inheritance import evaluator_seam
from matched_later_dispatch import _put, _snapshot_pin
from post_cold_evidence import open_stopped_snapshot
from stopped_c_witness import verify_stopped_c
from wsl_cold_entry import _checked_c_capsule

FORMAT = "eva-preview-observe-stopped-c/1"
RESULT = "stopped-c.json"


def evaluate_stopped_c(authority):
    """Called only by isolated evaluator READY/GO mode; cannot start cognition."""
    uid = os.geteuid()
    gid = os.getegid()
    if uid <= 0 or os.getuid() != uid or os.getgid() != gid:
        raise PermissionError("preview_observe_c_evaluator_required")
    lease = authority.stopped()
    if lease is None:
        raise PermissionError("preview_observe_c_missing_stop")
    input_root = Path("/observe-c-input")
    row = _data_json(_file_bytes(input_root/"request.json",uid=uid,limit=16384,private=True))
    if (set(row) != {"format","lease","capsule_sha256","b","c"}
            or row["format"] != FORMAT or row["lease"] != lease
            or not _hex(row["capsule_sha256"])):
        raise PermissionError("preview_observe_c_packet_unbound")
    raw = _file_bytes(input_root/"capsule.json",uid=uid,limit=4096,private=True)
    anchor, projection = _checked_c_capsule(raw,row["capsule_sha256"])
    fd=os.open(input_root/"retained.json",_READ)
    try:
        retained=_load_supervised_retained_file(fd,anchor.original_install_sha256,operator_uid=uid)
    finally:
        os.close(fd)
    scope=_expected_scope(retained.expected)
    current_role=authority.authority(scope)
    if (current_role is None or anchor.owner!=retained.expected.owner
            or anchor.method!=retained.link.method_id):
        raise PermissionError("preview_observe_c_retained_scope_changed")

    def current():
        return authority.stopped()==lease and authority.authority(scope)==current_role

    verifier=installed_verifier(protected_lookup=lambda ref:retained if ref==retained.link.seal.proof_ref else None,
                 current_evaluator=lambda expected: current_role if (expected==retained.expected and current()) else None)
    lineage=evaluator_seam(verify_pending=lambda *_:None,verify_installed=verifier)
    b=_snapshot_pin(row["b"],Path("/observe-c-b"))
    c=_snapshot_pin(row["c"],Path("/observe-c-after"))
    if (b.database_sha256!=anchor.after_database_sha256 or b.root_id==c.root_id
            or b.database_id==c.database_id or not current()):
        raise PermissionError("preview_observe_c_snapshot_unbound")

    # Derive the seed from the exact *B* input snapshot, never C's own row.
    with open_stopped_snapshot(b,stop_lease=current) as before:
        if (before.identity()["id"]!=anchor.owner or before.genome()["genome_id"]!=anchor.after_genome
                or before.genome_pointer_epoch(anchor.owner,anchor.after_genome)!=anchor.after_epoch
                or lineage.bind_descendant(before).method_id!=anchor.method
                or not (summary:=stopped_matched_learning_summary(before,anchor,
                    database_sha256=b.database_sha256,plan_sha256=retained.expected.plan_hash,live=current))):
            raise PermissionError("preview_observe_c_prior_b_unproved")
        seed=digest({**summary,"matched_comparison":projection})

    with open_stopped_snapshot(c,stop_lease=current) as after:
        if lineage.bind_descendant(after).method_id!=anchor.method:
            raise PermissionError("preview_observe_c_wrong_retained_a")
        complete=verify_stopped_c(after,anchor=anchor,expected_projection=projection,
                                  expected_seed=seed,live=current)
    if not current():
        raise PermissionError("preview_observe_c_authority_changed")
    output=Path("/observe-c-output")
    info=output.lstat()
    if (info.st_uid!=uid or info.st_gid!=gid or not stat.S_ISDIR(info.st_mode)
            or stat.S_IMODE(info.st_mode)!=0o700 or any(output.iterdir())):
        raise PermissionError("preview_observe_c_nonfresh_output")
    record={"format":FORMAT,"capsule_sha256":row["capsule_sha256"],
            "c_database_sha256":c.database_sha256,"witness":asdict(complete)}
    fd=os.open(output,_DIR)
    try:
        opened=os.fstat(fd)
        if ((opened.st_dev,opened.st_ino)!=(info.st_dev,info.st_ino)
                or opened.st_uid!=uid or opened.st_gid!=gid
                or stat.S_IMODE(opened.st_mode)!=0o700 or os.listdir(fd) or not current()):
            raise PermissionError("preview_observe_c_output_changed")
        _put(fd,RESULT,canonical(record).encode(),uid=uid,gid=gid)
    finally:
        os.close(fd)
    if not current():
        raise PermissionError("preview_observe_c_authority_changed")
