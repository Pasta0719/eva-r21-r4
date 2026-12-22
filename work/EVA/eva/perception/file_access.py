"""Guarded local reads. No model tool, globbing, credentials, or elevation."""
from __future__ import annotations

import ctypes
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import os
import re
import stat
import sys

from ..memory import LOCAL_FILE_PERMISSION as POLICY_KEY
LOCAL_FS = frozenset(("ext2", "ext3", "ext4", "tmpfs", "ramfs", "xfs", "btrfs", "f2fs",
                      "zfs", "vfat", "exfat", "ntfs3"))
WINDOWS_UNCERTAIN = 0x400 | 0x1000 | 0x40000 | 0x100000 | 0x400000
DIR_CAP = 512
INDEX_ORIGIN = "local_read_origin"
ORIGIN_DEPTH_CAP = 256
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class ReadDenied(PermissionError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__("安全なローカル読み取りを確認できません: " + reason)


def _path(value, *, relative=False):
    try:
        p = Path(value)
        if not p.is_absolute() and relative and not p.drive:
            p = Path.cwd() / p
        if not p.is_absolute() or ".." in p.parts or "\x00" in str(p):
            raise ValueError
        if os.name == "nt":
            if not re.fullmatch(r"[a-zA-Z]:", p.drive) or any(
                    ":" in part or part.endswith((".", " ")) or WINDOWS_RESERVED.fullmatch(part)
                    for part in p.parts[1:]):
                raise ValueError
        elif p.anchor != "/":
            raise ValueError
        return p
    except (ValueError, TypeError, OSError) as exc:
        raise ReadDenied("path_not_unambiguous") from None


WINDOWS_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", re.I)


def _system_forbidden():
    home = Path.home()
    common = (home / ".ssh", home / ".gnupg", home / ".aws", home / ".netrc",
              home / ".config" / "gcloud", home / ".config" / "gh")
    if os.name == "nt":
        return (*common, *(Path(x) for x in (os.environ.get("SystemRoot"), os.environ.get("ProgramData")) if x),
                home / "AppData" / "Roaming" / "Microsoft" / "Protect",
                home / "AppData" / "Roaming" / "Microsoft" / "Credentials",
                home / "AppData" / "Local" / "Microsoft" / "Credentials")
    return (*common, Path("/proc"), Path("/sys"), Path("/dev"), Path("/etc"), Path("/root"))


@dataclass(frozen=True)
class Policy:
    revision: int
    denied: tuple[Path, ...]
    on_demand: tuple[Path, ...]
    recovery_disarmed: bool = False

    def local(self, value, *, scope, watched=None):
        if self.recovery_disarmed:
            raise ReadDenied("file_policy_reconfirmation_required")
        path = _path(value, relative=scope == "manual")
        if any(path.is_relative_to(root) for root in (*self.denied, *_system_forbidden())):
            raise ReadDenied("forbidden_ancestry")
        if scope == "on_demand" and not any(path.is_relative_to(root) and path != root for root in self.on_demand):
            raise ReadDenied("outside_on_demand_scope")
        if scope == "watch" and (watched is None or path.parent != watched):
            raise ReadDenied("outside_watch_root")
        return path


def policy(store):
    try:
        row = store.get("permissions", POLICY_KEY, {})
        revision = row.get("revision", 0)
        disarmed = row.get("recovery_disarmed", False)
        denied, allowed = (row.get(field, []) for field in ("forbidden", "on_demand"))
        if (type(revision) is not int or revision < 0 or type(disarmed) is not bool
                or type(denied) is not list or type(allowed) is not list
                or max(len(denied), len(allowed)) > 32):
            raise ValueError
        return Policy(revision, tuple(_path(x) for x in denied), tuple(_path(x) for x in allowed), disarmed)
    except (AttributeError, TypeError, ValueError, PermissionError):
        raise ReadDenied("invalid_saved_policy") from None


def configure(store, *, forbidden, on_demand):
    # Called by a trusted local UI/controller only. No model dispatch entry.
    if (not isinstance(forbidden, (list, tuple)) or not isinstance(on_demand, (list, tuple))
            or max(len(forbidden), len(on_demand)) > 32):
        raise ValueError("閲覧範囲は最大32フォルダーです")
    denied, allowed = tuple(_path(x) for x in forbidden), tuple(_path(x) for x in on_demand)
    if any(path == Path(path.anchor) for path in allowed):
        raise ReadDenied("whole_drive_scope_denied")
    with store.transaction():
        try:
            current_revision = policy(store).revision
        except ReadDenied:
            # Only repair a malformed *restored* record, and only through
            # this explicit owner API replacing the complete reviewed scope.
            row = store.get("permissions", POLICY_KEY, {})
            if type(row) is not dict or row.get("recovery_disarmed") is not True:
                raise
            revision = row.get("revision", 0)
            current_revision = revision if type(revision) is int and revision >= 0 else 0
        new = Policy(current_revision + 1, denied, allowed)
        for path in allowed:
            directory(new.local(path, scope="manual"))
        store.put("permissions", POLICY_KEY, {"revision": new.revision,
                  "forbidden": [str(x) for x in denied], "on_demand": [str(x) for x in allowed]})
    return new


def _directory_mark(path):
    # Use the same platform path equivalence as the deny ancestry check.
    normalized = os.path.normcase(str(path))
    return hashlib.sha256(b"eva-local-directory-v1\0" + os.fsencode(normalized)).hexdigest()


def index_origin(witness):
    # Stored locally with the raw index, not the event or synchronized memory.
    # Keep enough ancestry to intersect future denies without recording a path.
    parents = (witness.path, *witness.path.parents)
    if len(parents) > ORIGIN_DEPTH_CAP:
        raise ReadDenied("unproved_file_depth")
    return {"version": 1, "mode": witness.mode,
            "ancestors": [_directory_mark(path) for path in parents]}


def _historical_package_path(record, package):
    # Legacy stored only a hash of the absolute source name. Recover a path
    # solely when the same installed package path can prove that exact origin.
    relative = record.get("installed_relative")
    if not isinstance(relative, str) or len(relative) > 32768:
        return None
    try:
        origin = _path(package.parent / relative)
        if not origin.is_relative_to(package) or origin == package:
            return None
    except ReadDenied:
        return None
    exact = hashlib.sha256(str(origin).encode("utf-8", errors="surrogatepass")).hexdigest()
    return origin if exact == record.get("origin") else None


def indexed_authority(store, record, *, package, sensor_revision_key):
    """Read current authority for one stored local snapshot without opening its source."""
    control = policy(store)
    if control.recovery_disarmed:
        raise ReadDenied("file_policy_reconfirmation_required")
    if INDEX_ORIGIN not in record:
        origin = _historical_package_path(record, package)
        if origin is not None:
            control.local(origin, scope="manual")
        elif control.denied:
            # A filename or unknown hash cannot prove disjointness from a
            # newly forbidden root. Preserve the bytes; re-observation is opt-in.
            raise ReadDenied("unproved_historical_file_origin")
        return control, None
    marker = record[INDEX_ORIGIN]
    if not isinstance(marker, dict) or type(marker.get("version")) is not int or marker["version"] != 1:
        raise ReadDenied("invalid_indexed_file_origin")
    mode, ancestors = marker.get("mode"), marker.get("ancestors")
    if (mode not in ("manual", "watch") or not isinstance(ancestors, list)
            or not 2 <= len(ancestors) <= ORIGIN_DEPTH_CAP
            or any(not isinstance(value, str) or not HEX_DIGEST.fullmatch(value) for value in ancestors)
            or len(set(ancestors)) != len(ancestors)):
        raise ReadDenied("invalid_indexed_file_origin")
    if any(_directory_mark(path) in ancestors for path in (*control.denied, *_system_forbidden())):
        raise ReadDenied("forbidden_ancestry")
    if mode == "watch":
        monitor = store.get("permissions", "files", {})
        if not isinstance(monitor, dict) or monitor.get("enabled") is not True or not monitor.get("folder"):
            raise ReadDenied("watch_scope_revoked")
        folder = control.local(monitor["folder"], scope="manual")
        if _directory_mark(folder) != ancestors[1]:
            raise ReadDenied("watch_scope_revoked")
        return control, store.get("operational", sensor_revision_key, {})
    return control, None


def _unescape(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _linux_mounts(path):
    """Use local kernel mount metadata before touching the target path."""
    try:
        with open("/proc/self/mountinfo", "rt", encoding="utf-8", errors="surrogateescape") as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError
        records = []
        for line in raw.splitlines():
            before, after = line.split(" - ", 1)
            mount_id, _, device, source, at, *_ = before.split()
            records.append((mount_id, device, Path(_unescape(source)),
                            Path(_unescape(at)), after.split()[0]))
        allowed_ids = set()
        for mount_id, device, source, ancestor, filesystem in records:
            if path.is_relative_to(ancestor):
                same_name_bind = (source != Path("/") and any(
                    kind == filesystem and disk == device and whole == Path("/")
                    and base / source.relative_to("/") == ancestor
                    for _, disk, whole, base, kind in records))
                if filesystem not in LOCAL_FS or (ancestor != Path("/") and source != Path("/") and not same_name_bind):
                    raise ReadDenied("unproved_local_volume")
                allowed_ids.add(mount_id)
        if not allowed_ids:
            raise ValueError
        return allowed_ids
    except (OSError, ValueError, IndexError) as exc:
        if isinstance(exc, ReadDenied):
            raise
        raise ReadDenied("unproved_local_volume") from None


def _mount_fd(fd, allowed):
    try:
        with open(f"/proc/self/fdinfo/{fd}", "rt", encoding="ascii") as stream:
            raw = stream.read(4097)
        mount_ids = [line.split()[1] for line in raw.splitlines() if line.startswith("mnt_id:\t")]
        if len(raw) > 4096 or len(mount_ids) != 1 or mount_ids[0] not in allowed:
            raise ValueError
    except (OSError, ValueError, IndexError, UnicodeError):
        raise ReadDenied("unproved_local_handle") from None


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink


@contextmanager
def _linux_open(path, *, want_dir):
    if os.geteuid() == 0 or os.geteuid() != os.getuid():
        raise ReadDenied("ordinary_OS_user_required")
    allowed = _linux_mounts(path)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    held = []
    try:
        for part in path.parts:
            final = len(held) == len(path.parts) - 1
            flags_here = ((os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC) if final and not want_dir
                          else flags | os.O_DIRECTORY)
            fd = os.open(part, flags_here, dir_fd=held[-1]) if held else os.open(part, flags_here)
            held.append(fd)
            _mount_fd(fd, allowed)
        identity = tuple((os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in held)
        if not want_dir:
            pinned = os.fstat(held[-1])
            if not stat.S_ISREG(pinned.st_mode) or pinned.st_nlink != 1:
                raise ReadDenied("nonregular_or_hardlinked")
            # Reopen the kernel-owned pinned inode, never a user-supplied
            # proc path; a FIFO/device/reparse target cannot get this far.
            handle = os.open(f"/proc/self/fd/{held[-1]}", os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            held.append(handle)
            _mount_fd(handle, allowed)
            if _stamp(os.fstat(handle)) != _stamp(pinned):
                raise ReadDenied("changed_during_open")
        yield held[-1], identity
    except OSError as exc:
        if isinstance(exc, ReadDenied):
            raise
        raise ReadDenied("OS_denied_or_nonlocal_path") from None
    finally:
        for fd in reversed(held):
            os.close(fd)


def _windows_token(kernel, advapi, wintypes):
    handle = wintypes.HANDLE()
    advapi.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE))
    advapi.GetTokenInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD))
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), 0x0008, ctypes.byref(handle)):
        raise ReadDenied("ordinary_OS_user_unverified")
    try:
        elevated, length = wintypes.DWORD(), wintypes.DWORD()
        if (not advapi.GetTokenInformation(handle, 20, ctypes.byref(elevated), ctypes.sizeof(elevated),
                                            ctypes.byref(length)) or elevated.value):
            raise ReadDenied("ordinary_OS_user_required")
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def _windows_open(path, *, want_dir):
    """Only fixed local volumes and exact verified non-reparse handle paths."""
    import msvcrt
    from ctypes import wintypes

    held = []
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        _windows_token(kernel, advapi, wintypes)
        kernel.GetDriveTypeW.argtypes = (wintypes.LPCWSTR,)
        if kernel.GetDriveTypeW(path.anchor) != 3:  # DRIVE_FIXED
            raise ReadDenied("unproved_local_volume")
        kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.GetFinalPathNameByHandleW.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
        kernel.GetFinalPathNameByHandleW.restype = wintypes.DWORD
        class Info(ctypes.Structure):
            _fields_ = [(name, kind) for name, kind in (
                ("attributes", wintypes.DWORD), ("creation", wintypes.FILETIME), ("access", wintypes.FILETIME),
                ("write", wintypes.FILETIME), ("volume", wintypes.DWORD), ("size_hi", wintypes.DWORD),
                ("size_lo", wintypes.DWORD), ("links", wintypes.DWORD), ("id_hi", wintypes.DWORD),
                ("id_lo", wintypes.DWORD))]
        kernel.GetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.POINTER(Info))
        fingerprint = []
        for current in (*reversed(path.parents), path):
            isdir = current != path or want_dir
            # Obtain only metadata for parent directories. Open each as
            # reparse point, never ask a cloud placeholder to hydrate.
            attrs = os.lstat(current).st_file_attributes
            if attrs & WINDOWS_UNCERTAIN:
                raise ReadDenied("unproved_local_object")
            handle = kernel.CreateFileW(str(current), 0x80 if isdir else 0x80000000, 0x1, None, 3,
                                        0x00200000 | (0x02000000 if isdir else 0), None)
            if handle in (None, ctypes.c_void_p(-1).value):
                raise ReadDenied("OS_denied_or_nonlocal_path")
            held.append(handle)
            found = Info()
            name = ctypes.create_unicode_buffer(32768)
            n = kernel.GetFinalPathNameByHandleW(handle, name, len(name), 0)
            if (not n or n >= len(name) or not name.value.startswith("\\\\?\\")
                    or Path(name.value[4:]) != current or not kernel.GetFileInformationByHandle(handle, ctypes.byref(found))
                    or found.attributes & WINDOWS_UNCERTAIN or bool(found.attributes & 0x10) != isdir
                    or (not isdir and found.links != 1) or not (found.id_hi or found.id_lo)):
                raise ReadDenied("unproved_local_handle")
            fingerprint.append((found.volume, (found.id_hi << 32) | found.id_lo))
        if want_dir:
            yield None, tuple(fingerprint)
        else:
            fd = msvcrt.open_osfhandle(held[-1], os.O_RDONLY | os.O_BINARY)
            held.pop()  # descriptor owns the handle
            try:
                yield fd, tuple(fingerprint)
            finally:
                os.close(fd)
    except (AttributeError, OSError, ctypes.ArgumentError) as exc:
        if isinstance(exc, ReadDenied):
            raise
        raise ReadDenied("OS_denied_or_nonlocal_path") from None
    finally:
        for handle in reversed(held):
            kernel.CloseHandle(handle)


@contextmanager
def _open(path, *, want_dir):
    runner = _windows_open if os.name == "nt" else _linux_open if sys.platform.startswith("linux") else None
    if runner is None:
        raise ReadDenied("platform_unverified")
    with runner(path, want_dir=want_dir) as opened:
        yield opened


@dataclass(frozen=True)
class Witness:
    path: Path
    identity: tuple
    stamp: tuple
    policy: Policy
    mode: str
    root: Path | None


def directory(path):
    with _open(path, want_dir=True) as (_, identity):
        return identity


def _file_stamp(fd, limit):
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ReadDenied("nonregular_or_hardlinked")
    if st.st_size > limit:
        raise ValueError("ファイルの読み取り上限を超えています")
    return _stamp(st)


def read(path, control, *, mode, root=None, limit):
    path = control.local(path, scope=mode, watched=root)
    with _open(path, want_dir=False) as (fd, identity):
        first = _file_stamp(fd, limit)
        # Read only the validated handle; parsers never reopen the selection.
        with os.fdopen(os.dup(fd), "rb") as stream:
            raw = stream.read(limit + 1)
        if first != _file_stamp(fd, limit) or len(raw) != first[2]:
            raise ReadDenied("changed_during_read")
    return raw, Witness(path, identity, first, control, mode, root)


def recheck(witness, control):
    if witness.policy != control:
        raise ReadDenied("changed_read_policy")
    path = control.local(witness.path, scope=witness.mode, watched=witness.root)
    with _open(path, want_dir=False) as (fd, identity):
        if identity != witness.identity or _file_stamp(fd, witness.stamp[2]) != witness.stamp:
            raise ReadDenied("changed_before_commit")


def watched_files(root, control, allowed):
    root = control.local(root, scope="manual")
    with _open(root, want_dir=True) as (fd, identity):
        # A bound, single directory only. No recursive walk or arbitrary glob.
        with os.scandir(fd if fd is not None else root) as stream:
            result = []
            for index, entry in enumerate(stream):
                if index >= DIR_CAP:
                    break
                path = root / entry.name
                if path.suffix.casefold() not in allowed:
                    continue
                try:
                    control.local(path, scope="watch", watched=root)
                    if entry.is_symlink():
                        continue
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if (stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                        and not getattr(info, "st_file_attributes", 0) & WINDOWS_UNCERTAIN):
                    result.append((path, info.st_mtime_ns, info.st_size))
        if directory(root) != identity:
            raise ReadDenied("changed_watch_root")
    return sorted(result, key=lambda row: row[1], reverse=True)[:24]
