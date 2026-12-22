"""Real directory move and inventory; native UID/lease boundaries are fixtures."""
import os
import time

import pytest

from eva.kernel import canonical, digest
from research_blind_preflight import checked_inventory
import research_blind_stage as stage
from test_prospective_comparison_host import installed


def prepare(tmp_path, monkeypatch, m):
    import wsl_preview
    import eva.perception.file_access as files
    import research_blind_preflight as preflight
    import prospective_comparison_host as host
    monkeypatch.setattr(preflight, "_root_id", host._root_id)
    monkeypatch.setattr(preflight, "_file_stamp", host._file_stamp)
    from types import SimpleNamespace

    fake = SimpleNamespace(**vars(os))
    fake.getuid = fake.geteuid = lambda: 0
    monkeypatch.setattr(stage, "os", fake)
    monkeypatch.setattr(stage, "_require_existing_lock", lambda *args: None)
    monkeypatch.setattr(wsl_preview, "_check_warm_pin", lambda cfg: {})
    lease = {"domain": "fixture"}
    monkeypatch.setattr(wsl_preview, "_research_stopped_lease", lambda *args: lambda: lease)
    monkeypatch.setattr(wsl_preview, "_idle", lambda *args: True)
    monkeypatch.setattr(wsl_preview, "_role_uids", lambda cfg: (1, 2, 3))
    monkeypatch.setattr(files, "_linux_mounts", lambda p: {"fixture-mount"})
    cfg = {"state": tmp_path / "state"}
    preseal = cfg["state"] / "v3-registration" / "preseal"
    preseal.mkdir(parents=True, mode=0o700)
    cfg["state"].chmod(0o711)
    import stat
    def trusted(path, *, private=False, directory=False):
        info=path.lstat()
        assert directory and stat.S_ISDIR(info.st_mode)
        assert stat.S_IMODE(info.st_mode)==(0o700 if private else 0o711)
    monkeypatch.setattr(wsl_preview,"_trusted_path",trusted)
    src = m.vault.rename(preseal / m.vault.name)
    dst = cfg["state"] / src.name
    index = canonical(m.index).encode()
    inventory = checked_inventory(src, index, m.scope)
    return src, dst, cfg, inventory, {
        "lock_fd": 42, "stopped_lookup": lambda: lease, "index_raw": index,
        "scope": m.scope, "expected_inventory_sha256": digest(inventory),
        "expires_at": int(time.time()) + 60,
    }


def test_exact_sealed_directory_is_relocated_without_touching_leaves(tmp_path, monkeypatch, installed):
    src, dst, cfg, inventory, kwargs = prepare(tmp_path, monkeypatch, installed)
    assert stage.stage_reviewed_blind(cfg, **kwargs) == inventory
    assert not src.exists()
    assert checked_inventory(dst, kwargs["index_raw"], installed.scope) == inventory


@pytest.mark.parametrize("failure", ["unapproved", "occupied", "extra", "spent", "new-inode", "revoked"])
def test_blind_stage_refuses_changed_or_already_used_inputs(tmp_path, monkeypatch, installed, failure):
    src, dst, cfg, _, kwargs = prepare(tmp_path, monkeypatch, installed)
    if failure == "unapproved":
        kwargs["expected_inventory_sha256"] = digest("different pool")
    elif failure == "occupied":
        dst.mkdir()
    elif failure == "extra":
        (src / "foreign.json").touch()
    elif failure == "spent":
        (src / (installed.leaf.reservation + ".spent")).touch()
    elif failure == "new-inode":
        target = src / installed.capsule.name
        replacement = target.with_suffix(".replaced")
        replacement.write_bytes(target.read_bytes())
        replacement.chmod(0o600)
        replacement.replace(target)
    else:
        kwargs["stopped_lookup"] = lambda: None
    with pytest.raises(PermissionError):
        stage.stage_reviewed_blind(cfg, **kwargs)
    assert src.is_dir()
    assert dst.exists() == (failure == "occupied")
