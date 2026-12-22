"""Root-only resolution of an already independently enrolled v3 matched scope.

The index must be committed in A's live retained proof. Observed B training
and task scope must match the selected factual capture and prospectively
registered descriptors; no path or authority comes from EVA.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import stat

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from prospective_blind_corpus import MAX_BYTES, leaf_binding
from prospective_scope_index import ScopeLeaf, resolve
from research_matched_task import reconstruct

_DIR = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_DIRECTORY
_SOURCE_MAX = 524288


def _stamp(info):
    return (info.st_dev,info.st_ino,info.st_mode,info.st_uid,info.st_gid,info.st_nlink,
            info.st_size,info.st_ctime_ns,info.st_mtime_ns)


@dataclass(frozen=True)
class _Subject:
    root: Path
    root_id: tuple
    index: dict
    index_sha256: str
    leaf: ScopeLeaf
    leaf_sha256: str
    source_stamp: tuple
    corpus_stamp: tuple
    task: object
    replay: list

    def paths(self):
        return (self.root/(self.leaf.reservation+".sources.json"),self.root/(self.leaf.reservation+".json"))

    def current(self):
        try:
            identity=_root_id(self.root.lstat())
            return identity==self.root_id and tuple(_stamp(p.lstat()) for p in self.paths())==(
                self.source_stamp,self.corpus_stamp)
        except (OSError,PermissionError):
            return False

    def reserve(self, ticket, *, live):
        """Persist single use before any protected measurement, even if it never opens blind data."""
        from later_blind_channel import _ticket
        if (not _ticket(ticket) or (ticket.scope_sha256,ticket.commitment)!=(self.leaf.task_scope,self.leaf.blind)
                or not self.current() or live() is not True):
            raise PermissionError("preview_prospective_comparison_unbound_reservation")
        fd=os.open(self.root,_DIR)
        try:
            if _root_id(os.fstat(fd))!=self.root_id or live() is not True or not self.current():
                raise PermissionError("preview_prospective_comparison_vault_changed")
            _require_unused(self.root,self.leaf.reservation)
            name=self.leaf.reservation+".comparison-spent"
            try:
                out=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=fd)
            except FileExistsError as exc:
                raise PermissionError("preview_prospective_comparison_already_spent") from exc
            with os.fdopen(out,"wb") as marker:
                marker.write(canonical({"format":"eva-preview-research-comparison-spend/1",
                    "leaf_sha256":self.leaf_sha256,"request_sha256":ticket.request_sha256}).encode())
                marker.flush()
                os.fsync(marker.fileno())
            os.fsync(fd)
            if live() is not True or not self.current():
                raise PermissionError("preview_prospective_comparison_vault_changed")
        finally:
            os.close(fd)


def _root_id(info):
    if not stat.S_ISDIR(info.st_mode) or info.st_uid!=0 or stat.S_IMODE(info.st_mode)!=0o700:
        raise PermissionError("preview_prospective_comparison_vault_required")
    return info.st_dev,info.st_ino


def _file_stamp(path, limit):
    info=path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid!=0 or stat.S_IMODE(info.st_mode)!=0o600
            or info.st_nlink!=1 or not 1<=info.st_size<=limit):
        raise PermissionError("preview_prospective_comparison_material_unsealed")
    return _stamp(info)


def _require_unused(root, reservation):
    if any(os.path.lexists(root/(reservation+s)) for s in (".spent",".comparison-spent")):
        raise PermissionError("preview_prospective_comparison_already_spent")


def configure(root, raw_index, *, scope, header):
    """Read one enrollment descriptor and pin unopened corpus. Requires native root."""
    from eva.learning.protected_outcome_inspection import EvaluatorScope
    from wsl_preview import _trusted_path
    if (os.getuid()!=0 or os.geteuid()!=0 or not isinstance(root,Path) or root.name!="research-blind"
            or type(raw_index) is not bytes or not 1<=len(raw_index)<=16384
            or type(scope) is not EvaluatorScope or type(header) is not dict
            or header.get("owner")!=scope.owner or header.get("plan")!=scope.plan_sha256):
        raise PermissionError("preview_prospective_comparison_requires_verified_scope")
    index=_data_json(raw_index)
    try:
        [hint] = [row for row in index["entries"] if row["task_scope"]==header["scope"]]
    except (TypeError,KeyError,ValueError) as exc:
        raise PermissionError("preview_prospective_comparison_unknown_task") from exc
    # resolve verifies all rows and the exact commitment; reconstruct below
    # corroborates this hint, not the other way around.
    leaf=resolve(index,expected_sha256=scope.applicability_sha256,owner=scope.owner,
                plan=scope.plan_sha256,task_scope=hint["task_scope"],training=hint["training"],ordered_components=())
    if leaf is None:
        raise PermissionError("preview_prospective_comparison_unknown_task")
    _trusted_path(root,private=True,directory=True)
    root_id=_root_id(root.lstat())
    _require_unused(root,leaf.reservation)
    source=root/(leaf.reservation+".sources.json")
    capsule=root/(leaf.reservation+".json")
    source_stamp=_file_stamp(source,_SOURCE_MAX)
    corpus_stamp=_file_stamp(capsule,MAX_BYTES)
    descriptor=_data_json(_file_bytes(source,uid=0,limit=_SOURCE_MAX,private=True))
    task,replay=reconstruct(descriptor,header=header,leaf=leaf)
    item=_Subject(root,root_id,index,scope.applicability_sha256,leaf,leaf_binding(scope.applicability_sha256,leaf),
                  source_stamp,corpus_stamp,task,replay)
    if not item.current():
        raise PermissionError("preview_prospective_comparison_vault_changed")
    return item
