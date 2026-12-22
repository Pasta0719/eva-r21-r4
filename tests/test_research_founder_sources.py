import os

import pytest

from eva.kernel import uid
from public_founder_material import public_founder_material
from research_founder_sources import checked_sources


@pytest.fixture
def public(tmp_path, monkeypatch):
    import wsl_preview
    import eva.perception.file_access as files

    root = tmp_path / "founder-source"
    root.mkdir(mode=0o700)
    owner = uid()
    for name, body in public_founder_material(owner).items():
        path = root / name
        path.write_bytes(body)
        path.chmod(0o600)
    # Only the native root parent and local mount check are simulated.
    monkeypatch.setattr(wsl_preview, "_trusted_path", lambda *a, **k: None)
    monkeypatch.setattr(files, "_linux_mounts", lambda p: {"mount"})
    monkeypatch.setattr(files, "_mount_fd", lambda fd, allowed: None)
    return root, owner


def test_exact_fresh_source_bytes_are_pinned(public):
    root, owner = public
    start = checked_sources(root, owner=owner, uid=os.getuid())
    stop = checked_sources(root, owner=owner, uid=os.getuid())
    assert start == stop and start["file_count"] == len(public_founder_material(owner))


@pytest.mark.parametrize("case", ["extra", "mutated", "alias"])
def test_ambiguous_source_bytes_are_refused(public, case):
    root, owner = public
    target = root / "signed_list_lessons.txt"
    if case == "extra":
        (root / "unexpected.txt").touch()
    elif case == "mutated":
        target.write_bytes(b"mutated")
    else:
        body = target.read_bytes()
        target.unlink()
        alias = root.parent / target.name
        alias.write_bytes(body)
        target.symlink_to(alias)
    with pytest.raises(PermissionError, match="preview_founder_public_source"):
        checked_sources(root, owner=owner, uid=os.getuid())
