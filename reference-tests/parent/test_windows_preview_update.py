import asyncio
import shutil
from pathlib import Path

import pytest

from eva.app import EVA
from update_install import check_existing_individual, update

SOURCE = Path(__file__).resolve().parents[1]


def test_windows_preview_update_refuses_empty_data_folder(tmp_path):
    installed=tmp_path/"installed"
    installed.mkdir()
    for name in ("Start.bat","pyproject.toml"):
        shutil.copy2(SOURCE/name,installed/name)
    data=installed/"data"
    data.mkdir()
    with pytest.raises(ValueError,match="既存の eva.db が見つかりません"):
        update(SOURCE,installed,data,require_existing_db=True)
    assert not (installed/"_update_backups").exists()
    assert not (installed/"eva").exists()


def test_read_only_individual_comparison_before_updated_app_starts(tmp_path):
    installed=tmp_path/"installed"
    installed.mkdir()
    for name in ("Start.bat","pyproject.toml"):
        shutil.copy2(SOURCE/name,installed/name)
    data=installed/"data"
    database=data/"eva.db"
    async def seed():
        app=EVA(database,tmp_path/"scratch")
        try:
            app.workspace.observe("引き継ぎ検証のための記憶")
        finally:
            await app.close()
    asyncio.run(seed())
    before=check_existing_individual(database)
    raw=database.read_bytes()
    location=update(SOURCE,installed,data,require_existing_db=True)
    assert check_existing_individual(database)==before==check_existing_individual(location/"eva.db")
    assert database.read_bytes()==raw
    assert (installed/"audit/windows_identity.py").is_file()
