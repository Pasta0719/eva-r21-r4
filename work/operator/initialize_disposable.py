"""Create the pilot's fresh EVA identity. Cannot open an existing profile."""
import os
from pathlib import Path
import socket
import stat
import sys


def _publish_public_sources(directory, owner):
    from public_founder_material import public_founder_material

    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_DIRECTORY
    out = os.open(directory, flags)
    try:
        info = os.fstat(out)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700 or os.listdir(out):
            raise PermissionError("preview_init_requires_empty_founder_sources")
        payload = public_founder_material(owner)
        # Publish the manifest last. An interrupted run is neither loadable
        # nor silently overwritten on retry.
        for name in (*sorted(payload.keys() - {"sources.json"}), "sources.json"):
            fd = os.open(name, os.O_EXCL | os.O_CREAT | os.O_NOFOLLOW | os.O_WRONLY |
                         os.O_CLOEXEC, 0o600, dir_fd=out)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload[name])
                stream.flush()
                os.fsync(stream.fileno())
        os.fsync(out)
    finally:
        os.close(out)


def _main(args):
    if len(args) != 5 or os.getuid() <= 0 or os.geteuid() != os.getuid():
        raise PermissionError("preview_bad_initialization_role")
    source = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(source/"operator"))
    from launch_ready import _ready_then_wait
    with socket.socket(fileno=int(args[-1])) as gate:
        _ready_then_wait(gate)
        _initialize_profile(args, source, gate)


def _initialize_profile(args, source, gate):
    profile, dependencies, sources = map(Path, args[:3])
    public=bytes.fromhex(args[3])
    if len(public)!=32 or public==bytes(32):
        raise PermissionError("preview_independent_custodian_public_key_required")
    if (not all(p.is_absolute() and p.resolve(strict=True) == p for p in (profile,dependencies,sources))
            or not profile.is_dir() or profile.stat().st_uid != os.getuid()
            or stat.S_IMODE(profile.stat().st_mode) != 0o700 or any(profile.iterdir())):
        raise PermissionError("preview_initialization_requires_empty_private_profile")
    if (profile == sources or profile.is_relative_to(sources) or sources.is_relative_to(profile)
            or not sources.is_dir() or sources.stat().st_uid != os.getuid()
            or stat.S_IMODE(sources.stat().st_mode) != 0o700 or any(sources.iterdir())):
        raise PermissionError("preview_init_requires_empty_founder_sources")
    sys.path[:0] = [str(source/"EVA"), str(dependencies)]
    from eva.memory import Store
    from eva.learning.local_custodian_trust import configure_trusted_local_custodian
    from eva.learning.typed_method_inheritance import configure_local
    fd = os.open(profile/"eva.sqlite", os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    os.close(fd)
    store = Store(profile/"eva.sqlite")
    try:
        revision = configure_trusted_local_custodian(store,public)
        configure_local(store,True)
        (profile/"lab").mkdir(mode=0o700)
        owner = store.identity()["id"]
        _publish_public_sources(sources, owner)
    finally:
        store.close()
    from research_birth_report import coordinates, send_birth
    send_birth(gate, owner=owner, revision=revision, public=public,
               profile=coordinates(profile, uid=os.getuid()))


if __name__ == "__main__":
    _main(sys.argv[1:])
