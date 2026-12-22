import asyncio

from eva.app import EVA
from eva.perception.documents import chunks


def test_identical_bytes_reuse_chunks_preserve_version_history(tmp_path):
    src = tmp_path / "document.py"
    alias = tmp_path / "renamed.py"
    content = b"def name(): return 'alpha'\n"
    src.write_bytes(content)
    alias.write_bytes(content)
    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch")
        try:
            one = await eva.perception.import_file(src)
            await eva._process_events()
            two = await eva.perception.import_file(alias)
            await eva._process_events()
            record = eva.store.get("observed_documents", two)
            assert record["duplicate_of"] == one and record["content_owner"] == one
            assert record["filename"] == alias.name
            assert len(eva.store.rows("document_chunks", 20)) == 1
            src.write_bytes(b"def name(): return 'beta'\n")
            three = await eva.perception.import_file(src)
            await eva._process_events()
            newer = eva.store.get("observed_documents", three)
            assert newer["origin"] == eva.store.get("observed_documents", one)["origin"]
            assert newer["sha256"] != record["sha256"]
            assert "alpha" in next(chunks(eva.store, record))["text"]
            assert "beta" in await eva.chat("document.py の name 関数は？")
        finally:
            await eva.close()
    asyncio.run(run())
