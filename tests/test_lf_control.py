"""Replay unchanged Linux reference assertions with explicit file newlines on Windows."""
import pytest
import test_context_learning as parent
from test_context_learning import (test_context_and_cross_document_comparison_in_normal_scheduler,
    test_exact_range_across_chunk_boundary_and_scoped_visibility,
    test_prepared_learning_resumes_for_admitted_csv_holdout_then_uses_real_dsl)

@pytest.fixture(autouse=True)
def lf_files(monkeypatch):
    async def write_exact(app,tmp_path,name,contents):
        path=tmp_path/name
        path.write_text(contents,encoding="utf-8",newline="")
        await app.perception.import_file(path)
        await app.tick(wait=True)
    monkeypatch.setattr(parent,"import_file",write_exact)
