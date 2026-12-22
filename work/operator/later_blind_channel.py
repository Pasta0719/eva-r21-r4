"""One-scope root disclosure, only for the protected matched evaluator socket.

This does not expose a path selector, secret/key request, model interface or
other role's files. The existing READY kernel-credential gate is mandatory.
"""
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import stat
from threading import Lock
import time

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from eva.learning.method_lifecycle import _hex
from later_blind_partition import open_later_blind

BLIND_MODE = "compare-later"
MAX_BLIND_BYTES = 4096
BLIND_ENTRY = "/eva/operator/wsl_evaluator_entry.py"
_BLIND_DOC = "prospective-blind.json"
_SPENT = "prospective-blind.spent"
_DIR = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_DIRECTORY


@dataclass(frozen=True)
class BlindTicket:
    nonce: str
    request_sha256: str
    scope_sha256: str
    commitment: str


def _ticket(value):
    return (type(value) is BlindTicket and all(_hex(x) and x!="0"*64 for x in asdict(value).values()))


def request(ticket):
    if not _ticket(ticket):
        raise PermissionError("preview_invalid_later_blind_ticket")
    return {"op":"later-blind",**asdict(ticket)}


class BlindBroker:
    """Trusted supervisor attachment; no general use or remote dispatch.

    current binds the *already registered* evaluator-only phase, current
    authority, pin+stopped scope, and same comparison ledger request. Loader
    is invoked only after identity/session check and exclusive disclosure
    reservation, so an invalid, duplicate or stale request opens nothing.
    """
    def __init__(self, expected, *, deadline, current, reserve, load, round_number=None,
                 prospective=None):
        if (not _ticket(expected) or type(deadline) is not int or deadline <= time.time()
                or not all(map(callable,(current,reserve,load)))
                or prospective is not None and (round_number is not None or not callable(prospective))
                or (round_number is not None and (type(round_number) is not int or not 2<=round_number<=64))):
            raise PermissionError("preview_invalid_later_blind_authority")
        self._expected = expected
        self._deadline = deadline
        self._current = current
        self._reserve = reserve
        self._load = load
        self._round_number = round_number
        self._prospective = prospective
        self._checked = False
        self._lock = Lock()

    def require_live(self):
        if time.time() >= self._deadline or self._current(self._expected) is not True:
            raise PermissionError("preview_later_blind_scope_expired")

    def take(self, row):
        with self._lock:
            if self._checked or type(row) is not dict or row != request(self._expected):
                raise PermissionError("preview_later_blind_scope_or_repeat")
            self._checked = True
            self.require_live()
            if self._reserve(self._expected) is not True:
                raise PermissionError("preview_later_blind_already_exposed")
            self.require_live()
            document = self._load()
            # Independent-material verifier recomputes exactly from the
            # sealed entropy and contains no candidate/model callback.
            if self._prospective is None:
                open_later_blind(document,scope_sha256=self._expected.scope_sha256,
                                 commitment=self._expected.commitment,followup=self._round_number is not None,
                                 round_number=self._round_number)
            else:
                self._prospective(document)
            self.require_live()
            return document


def protected_broker(machine_custody, expected, *, deadline, current, round_number=None):
    """Existing root must supply the already verified machine-vault path.

    The capsule itself is not opened at construction. Preserve an exclusive
    per-disposable-root disclosure marker even if the monitor is interrupted.
    The marker has no case, key, raw labels, or blind material.
    """
    from wsl_preview import _trusted_path
    if (os.getuid() != 0 or os.geteuid() != 0 or not isinstance(machine_custody,Path)
            or (machine_custody.name != "machine-custody" if round_number is None else
                machine_custody.name != "custody")):
        raise PermissionError("preview_later_blind_root_custody_required")
    _trusted_path(machine_custody,private=True,directory=True)
    anchor = machine_custody.lstat()

    def open_vault():
        fd = os.open(machine_custody,_DIR)
        s = os.fstat(fd)
        if ((s.st_dev,s.st_ino) != (anchor.st_dev,anchor.st_ino)
                or s.st_uid != 0 or stat.S_IMODE(s.st_mode) != 0o700):
            os.close(fd)
            raise PermissionError("preview_later_blind_vault_changed")
        return fd

    def reserve(ticket):
        fd = open_vault()
        try:
            try:
                marker = os.open(_SPENT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_CLOEXEC|os.O_NOFOLLOW,
                                 0o600,dir_fd=fd)
            except FileExistsError:
                return False
            with os.fdopen(marker,"wb") as target:
                target.write(canonical({"format":"eva-preview-later-blind-spend/1",
                                        "request_sha256":ticket.request_sha256}).encode())
                target.flush()
                os.fsync(target.fileno())
            os.fsync(fd)
            return True
        finally:
            os.close(fd)

    def load():
        fd = open_vault()
        try:
            return _data_json(_file_bytes(Path(f"/proc/self/fd/{fd}/{_BLIND_DOC}"),uid=0,
                                          limit=MAX_BLIND_BYTES,private=True))
        finally:
            os.close(fd)
    return BlindBroker(expected,deadline=deadline,current=current,reserve=reserve,load=load,round_number=round_number)



def protected_prospective_broker(vault, ticket, *, index_sha256, leaf, expected_leaf_sha256,
                                 input_type, output_type, deadline, current):
    """Disclosure only for the already enrolled v3 leaf of a stopped B.

    No child-controlled filenames. One reservation across all runs using the
    supervisor-configured vault, including crashes and later renewals.
    """
    from prospective_blind_corpus import open_frozen_corpus, leaf_binding
    from wsl_preview import _trusted_path
    if (os.getuid() != 0 or os.geteuid() != 0 or not isinstance(vault, Path)
            or vault.name != "research-blind" or not _ticket(ticket)
            or leaf_binding(index_sha256,leaf) != expected_leaf_sha256
            or (ticket.scope_sha256,ticket.commitment) != (leaf.task_scope,leaf.blind)):
        raise PermissionError("preview_cold_blind_prospective_scope_required")
    _trusted_path(vault,private=True,directory=True)
    pinned = vault.lstat()
    corpus = leaf.reservation + ".json"
    spent = leaf.reservation + ".spent"

    def open_pinned():
        now = vault.lstat()
        if (now.st_dev,now.st_ino) != (pinned.st_dev,pinned.st_ino):
            raise PermissionError("preview_cold_blind_vault_changed")
        fd = os.open(vault,_DIR)
        info = os.fstat(fd)
        if ((info.st_dev,info.st_ino) != (pinned.st_dev,pinned.st_ino)
                or info.st_uid != 0 or stat.S_IMODE(info.st_mode) != 0o700):
            os.close(fd)
            raise PermissionError("preview_cold_blind_vault_changed")
        return fd

    def reserve(instance):
        fd = open_pinned()
        try:
            try:
                out = os.open(spent,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_CLOEXEC|os.O_NOFOLLOW,
                              0o600,dir_fd=fd)
            except FileExistsError:
                return False
            with os.fdopen(out,"wb") as marker:
                marker.write(canonical({"format":"eva-preview-research-blind-spend/1",
                                       "request_sha256":instance.request_sha256,
                                       "reserved_leaf_sha256":expected_leaf_sha256}).encode())
                marker.flush()
                os.fsync(marker.fileno())
            os.fsync(fd)
            return True
        finally:
            os.close(fd)

    def load():
        fd = open_pinned()
        try:
            return _data_json(_file_bytes(Path(f"/proc/self/fd/{fd}/{corpus}"),
                                          uid=0,limit=MAX_BLIND_BYTES,private=True))
        finally:
            os.close(fd)

    def check(record):
        return open_frozen_corpus(canonical(record).encode(),index_sha256=index_sha256,
            leaf=leaf,expected_leaf_sha256=expected_leaf_sha256,input_type=input_type,output_type=output_type)

    return BlindBroker(ticket,deadline=deadline,current=current,reserve=reserve,load=load,prospective=check)
