"""Private Linux child entry. No IO apart from its bounded inherited pipes."""
import ctypes
import errno
import os
from pathlib import Path
import resource
import socket
import sys


def confine():
    # Linux-only worker. Fail closed rather than evaluating on the host.
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    libc = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    libc.seccomp_init.argtypes = [ctypes.c_uint32]
    libc.seccomp_init.restype = ctypes.c_void_p
    libc.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    libc.seccomp_syscall_resolve_name.restype = ctypes.c_int
    libc.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    libc.seccomp_load.argtypes = [ctypes.c_void_p]
    libc.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = libc.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("composition_confinement_unavailable")
    essential = {"openat", "socket", "clone", "execve"}
    syscalls = essential | set("""
        open openat2 creat name_to_handle_at open_by_handle_at readlink readlinkat
        socketcall socketpair bind connect accept accept4 listen sendto recvfrom sendmsg recvmsg sendmmsg recvmmsg
        clone3 fork vfork execveat ptrace process_vm_readv process_vm_writev pidfd_getfd
        io_uring_setup io_uring_enter io_uring_register userfaultfd bpf mount umount2 chroot unshare setns
        unlink unlinkat rename renameat renameat2 mkdir mkdirat rmdir link linkat symlink symlinkat
        truncate ftruncate chmod fchmod fchmodat fchmodat2 chown fchown fchownat lchown mknod mknodat
        utime utimes utimensat futimesat setxattr fsetxattr lsetxattr removexattr fremovexattr lremovexattr
        kill tkill tgkill pidfd_send_signal
    """.split())
    try:
        for name in sorted(syscalls):
            number = libc.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0 and name not in essential:
                continue
            if number < 0 or libc.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, number, 0):  # SCMP_ACT_ERRNO
                raise RuntimeError("composition_confinement_unavailable")
        if libc.seccomp_load(ctx):
            raise RuntimeError("composition_confinement_unavailable")
    finally:
        libc.seccomp_release(ctx)
    # Verify key guards actually work in this process, before parsing any data.
    for check in (lambda: os.close(os.open("/dev/null", os.O_RDONLY)), lambda: socket.socket().close()):
        try:
            check()
        except PermissionError:
            continue
        raise RuntimeError("composition_confinement_unavailable")


def main():
    import json

    if len(sys.argv) != 2 or sys.platform != "linux":
        raise RuntimeError("composition_confinement_unavailable")
    # Only the parent supplies the existing trusted import location, separate
    # from the stdin protocol. No paths or code can be named by a training job.
    home = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(home), sys.argv[1]]
    from eva.dsl import node
    from eva.kernel import canonical, digest
    from eva.learning.composition_probe import search
    from eva.learning.composition_worker import MAX_DATA, decode
    from eva.learning.proposal_worker_protocol import run_plan_job
    from eva.learning.incumbent_worker_protocol import run_job as incumbent_job
    from eva.learning import affine
    # v4 feature enumeration lazily imports this trusted companion in the
    # host. Preload it before disabling file-open calls in the child; the
    # protected training packet is still read only after confine().
    from eva.learning import feature_identity as _feature_identity
    # Prime lazy, trusted numeric imports before disabling all file-open calls.
    affine(node("input", "num"), [1., 2., 3., 4.], [-3., 2., 7., 12.])
    confine()
    raw = sys.stdin.buffer.read(MAX_DATA + 1)
    if len(raw) > MAX_DATA:
        raise ValueError("composition_payload_limit")
    payload = json.loads(raw)
    if type(payload) is dict and type(payload.get("version")) is int and payload["version"] == 4:
        challenge=payload.get("challenge")
        if (set(payload)!={"version","challenge"} or type(challenge) is not str or len(challenge)!=32
                or not all(c in "0123456789abcdef" for c in challenge)):
            raise ValueError("composition_probe_schema")
        result={"version":4,"input_digest":digest(payload),"worker_pid":os.getpid(),
                "confinement":"linux_seccomp_no_open_socket_spawn"}
    elif type(payload) is dict and type(payload.get("version")) is int and payload["version"] == 2:
        result = {"version": 2, "input_digest": digest(payload), "worker_pid": os.getpid(),
                  "confinement": "linux_seccomp_no_open_socket_spawn", "training": run_plan_job(payload)}
    elif type(payload) is dict and type(payload.get("version")) is int and payload["version"] == 3:
        result = {"version": 3, "input_digest": digest(payload), "worker_pid": os.getpid(),
                  "confinement": "linux_seccomp_no_open_socket_spawn", "training": incumbent_job(payload)}
    else:
        data = decode(payload)
        result = {"version": 1, "input_digest": digest(payload), "worker_pid": os.getpid(),
                  "confinement": "linux_seccomp_no_open_socket_spawn", "arms": search(*data)}
    encoded = canonical(result).encode("utf-8")
    if len(encoded) > MAX_DATA:
        raise ValueError("composition_output_limit")
    sys.stdout.buffer.write(encoded)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # No response body without a completed bounded result; do not print
        # training examples, source paths, dependency tracebacks or oracle data.
        sys.stderr.write("composition_worker:" + type(exc).__name__ + "\n")
        sys.exit(2)
