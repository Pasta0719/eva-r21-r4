"""Dialogue PC operation + autonomous exploration candidates.

Launcher/clipboard are mocks; real apps are never started.  The
model planner is a stub returning a typed pc_request, exactly as
EVA's model would after reading the utterance.
"""
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import importlib.util
import sys
import types


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, value)
        return value


for _name in ("sklearn", "sklearn.linear_model", "networkx", "httpx",
              "trafilatura", "fitz", "faster_whisper", "mss", "cv2",
              "sounddevice", "psutil", "cryptography", "fastapi",
              "uvicorn", "websockets", "PySide6"):
    _parent = _name.split(".")[0]
    if _parent not in sys.modules and \
            importlib.util.find_spec(_parent) is None:
        sys.modules[_name] = _Stub(_name)
    elif _parent in sys.modules and isinstance(sys.modules[_parent], _Stub):
        sys.modules.setdefault(_name, _Stub(_name))

from eva import pc_operation
from eva.cognition import dialogue_pc, session, session_prompt
from eva.memory import Store


class _Trace:
    def __init__(self):
        self.stages = []

    def stage(self, *args, **kwargs):
        self.stages.append((args, kwargs))


class _Router:
    def __init__(self, plan):
        self.plan = plan
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        return self.plan, "stub-model"


class PcDialogueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root
        self.store = Store(root / "eva.db")
        self.launched = []
        self.clipboard = {"text": ""}
        broker = pc_operation.Broker(
            dedicated_profile_dir=str(root / "profile"),
            output_dir=str(root / "out"),
            allowed_roots=(str(root),),
            launcher=lambda argv: self.launched.append(tuple(argv)),
            clipboard_writer=lambda text: self.clipboard.update(text=text),
            clipboard_reader=lambda: self.clipboard["text"])
        self.broker = broker
        self.app = SimpleNamespace(
            store=self.store, pc_operation=broker,
            settings={"pc_operation_enabled": True},
            assistant_notice=lambda text: None, daily=object(),
            router=_Router({"action": "none"}))

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def bundle(self, query, scopes=()):
        return SimpleNamespace(query=query, scopes=set(scopes), issues=[],
                               public_research_status=None, rows=[],
                               provenance={})

    def run_respond(self, query, plan, scopes=()):
        self.app.router = _Router(plan)
        return asyncio.run(dialogue_pc.respond(
            self.app, self.bundle(query, scopes), "turn1", _Trace()))

    def test_gate_is_broad_but_ordinary_chat_skips_planner(self):
        self.assertTrue(dialogue_pc.looks_like_pc_request(
            "電卓を開いてほしい"))
        self.assertTrue(dialogue_pc.looks_like_pc_request(
            "ダウンロードフォルダの中身を見せて"))
        self.assertTrue(dialogue_pc.looks_like_pc_request(
            "これメモに書いておいて"))
        self.assertFalse(dialogue_pc.looks_like_pc_request(
            "今日はいい天気だね"))
        self.assertFalse(dialogue_pc.looks_like_pc_request(
            "くら寿司の営業時間を教えて"))
        result = self.run_respond("今日はいい天気だね",
                                  {"action": "pc_operate", "pc_request": {
                                      "capability": "pc.launch_app",
                                      "app": "calculator"}})
        self.assertIsNone(result)
        self.assertEqual(self.app.router.requests, [])
        self.assertEqual(self.launched, [])

    def test_dialogue_launches_app_and_reads_back(self):
        result = self.run_respond(
            "電卓を開いてほしい",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.launch_app", "app": "calculator"}})
        self.assertIsNotNone(result)
        text, route = result
        self.assertEqual(route, "dialogue_pc_operation")
        self.assertEqual(self.launched, [("calc.exe",)])
        self.assertIn("起動", text)
        self.assertIn("calc.exe", text)

    def test_dialogue_writes_memo_and_verifies_file(self):
        result = self.run_respond(
            "これメモに書いておいて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.create_file", "name": "memo.txt",
                "content": "恵比寿で焼肉"}})
        text, _route = result
        written = self.root / "out" / "memo.txt"
        self.assertEqual(written.read_text(encoding="utf-8"), "恵比寿で焼肉")
        self.assertIn("確認しました", text)

    def test_dialogue_clipboard_write_read_back_and_list_dir(self):
        result = self.run_respond(
            "これクリップボードに入れて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.clipboard_write", "text": "桜台から恵比寿"}})
        self.assertEqual(self.clipboard["text"], "桜台から恵比寿")
        self.assertIn("読み戻して確認", result[0])
        (self.root / "out").mkdir(exist_ok=True)
        (self.root / "out" / "a.txt").write_text("x", encoding="utf-8")
        result = self.run_respond(
            "出力フォルダの中身を見せて",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.list_dir",
                "path": str(self.root / "out")}})
        self.assertIn("a.txt", result[0])

    def test_planner_none_and_credential_refusal(self):
        result = self.run_respond("ファイルの話なんだけど",
                                  {"action": "none"})
        self.assertIsNone(result)
        (self.root / ".ssh").mkdir()
        (self.root / ".ssh" / "id_rsa").write_text("x", encoding="utf-8")
        result = self.run_respond(
            "このファイルを開いてほしい",
            {"action": "pc_operate", "pc_request": {
                "capability": "pc.read_file",
                "path": str(self.root / ".ssh" / "id_rsa")}})
        self.assertIn("止めました", result[0])

    def test_exploration_candidates_are_concrete_and_choosable(self):
        out = self.root / "out"
        out.mkdir(exist_ok=True)
        (out / "note.txt").write_text("hello", encoding="utf-8")
        candidates = self.broker.exploration_candidates()
        self.assertTrue(candidates)
        kinds = {c["kind"] for c in candidates}
        self.assertIn("app", kinds)
        self.assertIn("place", kinds)
        self.assertIn("file", kinds)
        for candidate in candidates:
            self.assertIn(candidate["pc_request"]["capability"],
                          self.broker.available_capabilities())
        file_candidate = next(c for c in candidates
                              if c["kind"] == "file")
        receipt = self.broker.execute(
            file_candidate["pc_request"]["capability"],
            session._pc_typed_request(
                file_candidate["pc_request"]["capability"],
                file_candidate["pc_request"]))
        self.assertEqual(receipt.status, "done")
        self.assertIn("hello", receipt.content)

    def test_candidates_visible_at_select_and_pc_complete(self):
        packet = {"pc_operation": {"capabilities": []},
                  "pc_exploration_candidates": [{"kind": "app"}]}
        staged = session_prompt.stage_packet(packet, "complete",
                                             "pc_operate")
        self.assertIn("pc_exploration_candidates", staged)
        staged = session_prompt.stage_packet(packet, "complete", "wait")
        self.assertNotIn("pc_exploration_candidates", staged)
        self.assertIn("pc_exploration_candidates",
                      session_prompt.PC_OPERATION_GUIDE)
        self.assertIn("選ばなくてもよい",
                      session_prompt.PC_OPERATION_GUIDE)
        self.assertIn("pc_exploration_candidates",
                      session._DROPPABLE_PACKET_FIELDS)


if __name__ == "__main__":
    unittest.main()
