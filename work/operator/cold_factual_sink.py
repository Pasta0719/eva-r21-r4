"""One bounded, fixed-name factual capture in the supervised disposable cold role."""
import os
import stat
from hashlib import sha256

from cold_operator import _DIR, _private_dir
from eva.kernel import canonical, digest
from eva.learning.preview_commit_corroboration import _DB, _MAX_DB
from matched_cold_control import DOMAIN

CAPTURE_DIR = "matched-factual"
WALL_S = 60
_WRITE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
_DOC_BYTES = 4096


def _identity(s):
    return (s.st_dev, s.st_ino)


def _stamp(s):
    return (*_identity(s), s.st_size, s.st_ctime_ns, s.st_mtime_ns)


class FactualSink:
    def __init__(self, root, root_id, database_id, *, require_live):
        self.root = root
        self.root_id = root_id
        self.database_id = database_id
        self.require_live = require_live
        self.uid, self.gid = os.geteuid(), os.getegid()
        self.root_fd = self.capture_fd = None
        self.phase = "fresh"
        self.files = {}

    def __enter__(self):
        if self.uid <= 0 or (self.uid, self.gid) != (os.getuid(),os.getgid()):
            raise PermissionError("preview_capture_needs_cold_identity")
        self.root_fd = os.open(self.root,_DIR)
        try:
            self.current()
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        for name in ("capture_fd","root_fd"):
            fd = getattr(self,name)
            if fd is not None:
                os.close(fd)
                setattr(self,name,None)

    def __exit__(self,*_):
        self.close()

    def current(self):
        self.require_live()
        if self.root_fd is None or _private_dir(self.root_fd,self.uid)!=self.root_id:
            raise PermissionError("preview_capture_root_pin_changed")
        path = self.root.lstat()
        if not stat.S_ISDIR(path.st_mode) or _identity(path)!=self.root_id:
            raise PermissionError("preview_capture_root_pin_changed")
        db = os.stat(_DB,dir_fd=self.root_fd,follow_symlinks=False)
        if (_identity(db)!=self.database_id or not stat.S_ISREG(db.st_mode)
                or db.st_nlink!=1 or db.st_uid!=self.uid or db.st_gid!=self.gid or db.st_mode & 0o077):
            raise PermissionError("preview_capture_database_pin_changed")
        if self.capture_fd is not None:
            cap_pin = _private_dir(self.capture_fd,self.uid)
            entry = os.stat(CAPTURE_DIR,dir_fd=self.root_fd,follow_symlinks=False)
            if not stat.S_ISDIR(entry.st_mode) or _identity(entry)!=cap_pin or entry.st_gid!=self.gid:
                raise PermissionError("preview_capture_directory_changed")
            if set(os.listdir(self.capture_fd))!=set(self.files):
                raise PermissionError("preview_capture_unexpected_files")
            for name,original in self.files.items():
                file = os.stat(name,dir_fd=self.capture_fd,follow_symlinks=False)
                if (not stat.S_ISREG(file.st_mode) or stat.S_IMODE(file.st_mode)!=0o600
                        or file.st_uid!=self.uid or file.st_gid!=self.gid or file.st_nlink!=1
                        or _stamp(file)!=original):
                    raise PermissionError("preview_capture_file_changed")

    def _exclusive(self,name,raw):
        with os.fdopen(os.open(name,_WRITE,0o600,dir_fd=self.capture_fd),"wb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
            self.files[name]=_stamp(os.fstat(file.fileno()))
        os.fsync(self.capture_fd)

    @staticmethod
    def _encode(item):
        raw=canonical(item).encode()
        if len(raw)>_DOC_BYTES:
            raise PermissionError("preview_capture_record_unbounded")
        return raw

    def publish_before(self,header,raw):
        if (self.phase!="fresh" or type(header) is not dict
                or header.get("format")!=DOMAIN+"-capture" or header.get("wall_s")!=WALL_S
                or type(raw) is not bytes or not 1<=len(raw)<=_MAX_DB
                or header.get("snapshot_sha256")!=sha256(raw).hexdigest()):
            raise PermissionError("preview_capture_invalid_first_commit")
        encoded = self._encode(header)
        self.current()
        self.phase = "spent"
        # Never reopen an existing artifact: a rerun must get a new profile.
        os.mkdir(CAPTURE_DIR,0o700,dir_fd=self.root_fd)
        self.capture_fd = os.open(CAPTURE_DIR,_DIR,dir_fd=self.root_fd)
        self.current()
        self._exclusive(_DB,raw)
        self.current()
        self._exclusive("capture.json",encoded)
        os.fsync(self.root_fd)
        self.current()
        self.header_digest = digest(header)
        self.phase = "before"
        return True

    def publish_after(self,record):
        if (self.phase!="before" or type(record) is not dict
                or record.get("format")!=DOMAIN+"-completion"
                or record.get("header_sha256")!=self.header_digest
                or type(record.get("wall_ns")) is not int or not 0<=record["wall_ns"]<WALL_S*10**9):
            raise PermissionError("preview_capture_invalid_final_commit")
        self.phase = "spent"
        self.current()
        self._exclusive("completion.json",self._encode(record))
        self.current()
        self.completion = dict(record)
        self.phase = "completed"
        return True
