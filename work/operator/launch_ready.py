"""Private WSL supervisor readiness; no account creation or authority minting."""
import os
from pathlib import Path
import select
import socket
import struct
import time

_READY = b"EVA-PRIVATE-ROLE-READY/1"
_GO = b"EVA-PRIVATE-ROLE-GO/1"
_CREDS = struct.Struct("=3i")


def _channels():
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        parent.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        parent.settimeout(5)
        child.settimeout(5)
        return parent, child
    except BaseException:
        parent.close()
        child.close()
        raise


def _read_ready(parent):
    """Call from the trusted supervisor after exec, before disclosing any data."""
    data, control, flags, _ = parent.recvmsg(
        len(_READY) + 1, socket.CMSG_SPACE(_CREDS.size))
    if (data != _READY or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
            or len(control) != 1
            or control[0][:2] != (socket.SOL_SOCKET, socket.SCM_CREDENTIALS)
            or len(control[0][2]) != _CREDS.size):
        raise PermissionError("preview_ready_role_unproved")
    return _CREDS.unpack(control[0][2])


def _observe(parent, role):
    if _read_ready(parent) != role:
        raise PermissionError("preview_ready_role_unproved")


def _pin_role_process(pid, executable):
    """Pin the exact launch-owned process, not a path supplied by the role."""
    fd = os.pidfd_open(pid)
    try:
        proc = Path("/proc") / str(pid)
        expected = os.stat(executable)
        running = (proc / "exe").stat()
        if (running.st_dev, running.st_ino) != (expected.st_dev, expected.st_ino):
            raise PermissionError("preview_role_executable_mismatch")
        ns = {}
        for kind in ("net", "mnt", "pid"):
            info = (proc / "ns" / kind).stat()
            ns[kind] = (info.st_dev, info.st_ino)
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if poll.poll(0):
            raise PermissionError("preview_role_already_stopped")
        return fd, ns
    except BaseException:
        os.close(fd)
        raise


def _belongs_to_wrapper(proc_pid, wrapper_pid):
    for _ in range(12):
        if proc_pid == wrapper_pid:
            return True
        if proc_pid <= 1:
            return False
        status = (Path("/proc") / str(proc_pid) / "stat").read_text()
        proc_pid = int(status.rsplit(")", 1)[1].split()[1])
    return False


def _authorize_started_phase(channel, *, wrapper_pid, uid, gid, executable, isolated, retain_pidfd=False, until=None, local_founder=False):
    """Gate one sequentially supervised evaluator or cold-runtime launch.

    No prospective and cold launch have to be live together. The trusted
    caller owns the launched process tree and pins its immutable entry code;
    the sender may be a bwrap child, not the wrapper PID.
    """
    if until is not None:
        left = until - time.monotonic()
        if left <= 0:
            raise TimeoutError("preview_role_phase_expired")
        channel.settimeout(min(5., left))
    pid, actual_uid, actual_gid = _read_ready(channel)
    if (any(type(n) is not int or n <= 0 for n in (wrapper_pid, uid, gid, pid))
            or (actual_uid, actual_gid) != (uid, gid)
            or type(isolated) is not bool or type(local_founder) is not bool
            or (local_founder and isolated)):
        raise PermissionError("preview_ready_role_unproved")
    fd, ns = _pin_role_process(pid, executable)
    try:
        if not _belongs_to_wrapper(pid, wrapper_pid):
            raise PermissionError("preview_ready_wrong_process_tree")
        if local_founder:
            for name, actual in ns.items():
                own = os.stat(f"/proc/self/ns/{name}")
                same = actual == (own.st_dev, own.st_ino)
                if same != (name == "net"):
                    raise PermissionError("preview_founder_wrong_namespace")
        if isolated:
            for name, actual in ns.items():
                own = os.stat(f"/proc/self/ns/{name}")
                if actual == (own.st_dev, own.st_ino):
                    raise PermissionError("preview_evaluator_not_isolated")
            interfaces = (Path("/proc") / str(pid) / "net/dev").read_text().splitlines()
            names = tuple(line.partition(":")[0].strip() for line in interfaces[2:] if ":" in line)
            if names != ("lo",):
                raise PermissionError("preview_evaluator_unexpected_interface")
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if poll.poll(0):
            raise PermissionError("preview_role_already_stopped")
        if until is not None:
            left = until - time.monotonic()
            if left <= 0:
                raise TimeoutError("preview_role_phase_expired")
            channel.settimeout(min(5., left))
        lease = os.dup(fd) if retain_pidfd else None
        try:
            channel.sendall(_GO)
        except BaseException:
            if lease is not None:
                os.close(lease)
            raise
        return (pid, lease) if retain_pidfd else pid
    finally:
        os.close(fd)


def _certify_partition(runtime_role, evaluator_role, *, runtime_exe, evaluator_exe):
    """Call only after readiness; do not open protected data on refusal."""
    first, a = _pin_role_process(runtime_role[0], runtime_exe)
    try:
        second, b = _pin_role_process(evaluator_role[0], evaluator_exe)
        try:
            supervisor_net = os.stat("/proc/self/ns/net")
            if (b["net"] in {a["net"], (supervisor_net.st_dev, supervisor_net.st_ino)}
                    or b["mnt"] == a["mnt"] or b["pid"] == a["pid"]):
                raise PermissionError("preview_evaluator_not_isolated")
            interfaces = (Path("/proc") / str(evaluator_role[0]) / "net/dev").read_text().splitlines()
            names = tuple(line.partition(":")[0].strip() for line in interfaces[2:] if ":" in line)
            if names != ("lo",):
                raise PermissionError("preview_evaluator_unexpected_interface")
            poll = select.poll()
            for role_fd in (first, second):
                poll.register(role_fd, select.POLLIN)
            if poll.poll(0):
                raise PermissionError("preview_role_already_stopped")
        finally:
            os.close(second)
    finally:
        os.close(first)


def _authorize_both(runtime, evaluator, *, runtime_role, evaluator_role,
                    runtime_exe, evaluator_exe):
    """Role tuples (pid, uid, gid) originate from protected account launch."""
    if (any(type(x) is not int or x <= 0 for x in (*runtime_role, *evaluator_role))
            or len(runtime_role) != 3 or len(evaluator_role) != 3
            or runtime_role[0] == evaluator_role[0]
            or runtime_role[1] == evaluator_role[1]
            or runtime_role[2] == evaluator_role[2]):
        raise PermissionError("preview_distinct_roles_required")
    _observe(runtime, runtime_role)
    _observe(evaluator, evaluator_role)
    _certify_partition(runtime_role, evaluator_role,
                       runtime_exe=runtime_exe, evaluator_exe=evaluator_exe)
    runtime.sendall(_GO)
    evaluator.sendall(_GO)


def _ready_then_wait(endpoint):
    """Run in the benign role's verified entry before any protected file open."""
    endpoint.settimeout(12)
    endpoint.sendall(_READY)
    if endpoint.recv(len(_GO) + 1) != _GO:
        raise PermissionError("preview_supervisor_not_ready")
