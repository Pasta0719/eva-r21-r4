import asyncio

from eva.app import EVA
from eva.cognition.conversation_focus import resolve

async def stored(app, path):
    key = await app.perception.import_file(path)
    await app._process_events()
    return key

def test_retains_named_focus_and_uses_previous_distinct_version(tmp_path):
    async def run():
        db=tmp_path/"state.db"
        source=tmp_path/"operator_note.py"
        source.write_text("def previous_timing(): return 21\n")
        app=EVA(db,tmp_path/"scratch")
        try:
            old=await stored(app,source)
            await stored(app,source)  # same bytes; not a different version
            source.write_text("def current_timing(): return 37\n")
            latest=await stored(app,source)
            current=await app.chat("operator_note.py の構造を教えて")
            assert "current_timing" in current
            earlier=await app.chat("このファイルの前の版の定義を教えて")
            assert "previous_timing" in earlier and "current_timing" not in earlier
            answers=app.store.rows("episodes",1,kind="assistant")
            evidence_id=answers[0][1]["provenance"]["document_id"]
            assert evidence_id != latest
            assert app.store.get("observed_documents",evidence_id)["sha256"] == app.store.get("observed_documents",old)["sha256"]
            assert app.store.get("operational","document_conversation")["active"] == [evidence_id]
        finally:
            await app.close()
        app=EVA(db,tmp_path/"scratch")
        try:
            result=await app.chat("前のやつに戻って、その定義の具体的な名前を教えて")
            assert "previous_timing" in result and "current_timing" not in result
            assert "operator_note.py:" in result
            assert "operator_note.py" not in str(app.hub._changes(0))
        finally:
            await app.close()
    asyncio.run(run())


def test_source_scope_asks_for_missing_referent_instead_of_routing_arbitrarily(tmp_path):
    async def run():
        app=EVA(tmp_path/"state.db",tmp_path/"scratch")
        a,b=tmp_path/"front_idx.py",tmp_path/"target_idx.py"
        a.write_text("from target_idx import digest_line\n")
        b.write_text("def digest_line(v): return v\n")
        try:
            aid=await stored(app,a)
            bid=await stored(app,b)
            await app.chat("front_idx.py と target_idx.py の関係を教えて")
            assert set(app.store.get("operational","document_conversation")["active"]) == {aid,bid}
            result=await app.chat("その関数の具体的な定義は？")
            assert "どちら" in result and "front_idx.py" in result and "target_idx.py" in result
            await app.chat("target_idx.py だけの構造は？")
            await app.chat("現在の世代を教えて")
            focus=app.store.get("operational","document_conversation")
            assert not focus["active"]
            assert resolve(app.store,"その結果について教えて",focus).document is None
            assert resolve(app.store,"先ほどの資料の話に戻って説明して",focus).document["id"] == bid
            no_old=await app.chat("target_idx.py の改版前を説明して")
            assert "別の観測版は確認できません" in no_old
        finally:
            await app.close()
    asyncio.run(run())
