"""Immutable per-trial paths, under the existing root supervisor lock."""
from dataclasses import dataclass
import os
from pathlib import Path
import stat

from continuation_predecessor import Predecessor, slot_binding
from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from first_alternate_sequence import _require_existing_lock
from local_custody_bootstrap import _DIR, _publish
from wsl_preview import _same_scope, _trusted_path


@dataclass(frozen=True)
class Continuation:
    initial: Path
    custody: Path
    pending: dict
    predecessor: Predecessor


def _open(parent, name, mode, uid=0, gid=None):
    fd=os.open(name,_DIR,dir_fd=parent)
    st=os.fstat(fd)
    if (stat.S_IMODE(st.st_mode)!=mode or st.st_uid!=uid
            or gid is not None and st.st_gid!=gid):
        os.close(fd)
        raise PermissionError("preview_followup_slot_permissions")
    return fd


def _make(parent, name, mode, uid=0, gid=0):
    os.mkdir(name,0o700,dir_fd=parent)
    fd=_open(parent,name,0o700)
    try:
        os.fchown(fd,uid,gid)
        os.fchmod(fd,mode)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.fsync(parent)


def _slot_root(cfg):
    root=cfg["state"]/"followup-slots"
    if any(_same_scope(root,cfg[k]) for k in ("private","trust","warm","cold","founder","founder_input")):
        raise PermissionError("preview_followup_layout_overlap")
    _trusted_path(cfg["state"],directory=True)
    return root


def _read_slot(slots, name, *, uid, gid, head, ordinal):
    slot=_open(slots,name,0o711)
    try:
        if set(os.listdir(slot))!={"private","trust","custody","slot.json"}:
            raise PermissionError("preview_followup_partial_slot")
        info=_data_json(_file_bytes(Path(f"/proc/self/fd/{slot}/slot.json"),uid=0,limit=4096,private=True))
        if (type(info) is not dict or set(info)!={"format","round","previous","packet"}
                or info["format"]!="eva-preview-followup-layout/1"
                or type(info["round"]) is not int or info["round"]!=ordinal
                or info["previous"]!=head or not _hex(info["packet"])):
            raise PermissionError("preview_followup_slot_history_changed")
        private=_open(slot,"private",0o700,uid,gid)
        try:
            for leaf in ("trial","drafts"):
                os.close(_open(private,leaf,0o700,uid,gid))
        finally:
            os.close(private)
        os.close(_open(slot,"trust",0o755))
        os.close(_open(slot,"custody",0o700))
        return info
    finally:
        os.close(slot)


def slots(cfg, lock_fd, *, reserve=None, public=None):
    """Read ordered immutable slots or append exactly one ledger-reserved successor.

    Only the locked launcher calls this. The protected evaluator must already
    have reserved the same packet when appending. Incomplete slots fail closed.
    """
    _require_existing_lock(cfg,lock_fd)
    root=_slot_root(cfg)
    if (reserve is not None or os.path.lexists(root)) and cfg["state"].stat().st_mode & 0o111 != 0o111:
        raise PermissionError("preview_followup_state_not_traversable")
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    base=os.open(cfg["state"],_DIR)
    try:
        if not os.path.lexists(root):
            if reserve is None:
                return []
            if reserve[0].round_number!=2:
                raise PermissionError("preview_followup_missing_first_slot")
            _make(base,"followup-slots",0o711)
        home=_open(base,"followup-slots",0o711)
        try:
            names=sorted(os.listdir(home))
            if len(names)>63:
                raise PermissionError("preview_followup_layout_out_of_scope")
            head=None
            chain=[]
            seen=set()
            for ordinal,name in enumerate(names,2):
                if name!=f"round-{ordinal:03d}":
                    raise PermissionError("preview_followup_layout_gap")
                row=_read_slot(home,name,uid=uid,gid=gid,head=head,ordinal=ordinal)
                if row["packet"] in seen:
                    raise PermissionError("preview_followup_duplicate_slot")
                seen.add(row["packet"])
                head=digest(row)
                chain.append((root/name,row))
            if reserve is None:
                return chain
            previous,pending=reserve
            ordinal=previous.round_number
            packet=slot_binding(pending,previous)
            if (ordinal!=len(chain)+2 or packet in seen
                    or type(public) is not bytes or len(public)!=32):
                raise PermissionError("preview_followup_slot_not_immediate_successor")
            name=f"round-{ordinal:03d}"
            _make(home,name,0o711)
            fd=_open(home,name,0o711)
            try:
                _make(fd,"private",0o700,uid,gid)
                private=_open(fd,"private",0o700,uid,gid)
                try:
                    for leaf in ("trial","drafts"):
                        _make(private,leaf,0o700,uid,gid)
                finally:
                    os.close(private)
                _make(fd,"custody",0o700)
                _make(fd,"trust",0o755)
                trust=_open(fd,"trust",0o755)
                try:
                    _publish(trust,"custodian.pub",public,0o644)
                finally:
                    os.close(trust)
                row=dict(format="eva-preview-followup-layout/1",round=ordinal,previous=head,packet=packet)
                _publish(fd,"slot.json",canonical(row).encode(),0o600)
            finally:
                os.close(fd)
            if _read_slot(home,name,uid=uid,gid=gid,head=head,ordinal=ordinal)!=row:
                raise PermissionError("preview_followup_slot_commit_changed")
            return chain+[(root/name,row)]
        finally:
            os.close(home)
    finally:
        os.close(base)


def scoped(cfg, row):
    root,_=row
    return {**cfg,"private":root/"private","trust":root/"trust"}


def predecessor_from(pending):
    return Predecessor(pending["round"],pending["predecessor_sourcepack"],
                       pending["predecessor_decision"],pending["predecessor_terminal_sha256"])
