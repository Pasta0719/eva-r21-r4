"""Session-menu wiring for PC operation.  Launcher is a mock; Edge and
real apps are never started."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

# The session import chain pulls optional runtime deps (sklearn etc.)
# that a bare checkout may not have; stub only what is actually missing
# so this wiring test still runs.  Installed deps are used as-is.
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
from eva.cognition import session, session_prompt
from eva.memory import Store


class PcSessionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = Store(root / "eva.db")
        self.launched, self.notices = [], []
        broker = pc_operation.make_default_broker(
            profile_dir=str(root / "profile"),
            output_dir=str(root / "out"),
            allowed_roots=(str(root),),
            launcher=lambda argv: self.launched.append(tuple(argv)))
        self.app = SimpleNamespace(
            store=self.store, pc_operation=broker,
            settings={"pc_operation_enabled": True},
            assistant_notice=self.notices.append, daily=None,
            _autonomous_research=False)
        self.row = session.save(self.store, {
            "id": "cognition-session:test", "kind": session.KIND,
            "state": "ready", "seed": {"table": "thought", "record": "x",
                                       "content": "y", "label": "z"},
            "refs": [], "experience_ids": [], "journal": [],
            "reason_calls": 1, "action_calls": 0, "stage": "reason",
            "failures": 0, "failed_intents": [], "completed_intents": []})

    def tearDown(self):
        self.tmp.cleanup()

    def plan(self, **request):
        return {"action": "pc_operate", "pc_request": request}

    def test_menu_capabilities_and_prompt_disclose_choices_and_limits(self):
        caps = session.pc_capabilities(self.app, self.row)
        self.assertIn("pc.present_search", caps)
        self.assertIn("pc.create_file", caps)
        info = session.pc_packet_info(self.app, caps)
        # The whole installed catalogue is reachable by paging, not
        # dumped into every packet.
        self.assertGreaterEqual(info["apps_total"], 2)
        self.assertIn("pc.list_apps", info["apps_how"])
        self.assertIn("calculator",
                      self.app.pc_operation.launchable_apps())
        guide = session_prompt.PC_OPERATION_GUIDE
        for capability in caps:
            self.assertIn(capability, guide)
        for limit in ("ログイン", "削除", "購入", "任意のURL", "承認不要",
                      "人を助け、ともに歩む"):
            self.assertIn(limit, guide)
        completion = session_prompt.completion_instructions(
            "pc_operate", {}, False, None)
        self.assertIn("pc.present_search", completion)
        staged = session_prompt.stage_packet(
            {"pc_operation": info}, "complete", "wait")
        self.assertNotIn("pc_operation", staged)
        # Owner stop / setting removes the choice from the menu entirely.
        self.app.pc_operation.stop()
        self.assertEqual(session.pc_capabilities(self.app, self.row), ())
        self.app.pc_operation.resume()
        self.app.settings = {"pc_operation_enabled": False}
        self.assertEqual(session.pc_capabilities(self.app, self.row), ())

    def test_choice_executes_through_broker_with_mock_launcher(self):
        row = session.execute_pc_action(
            self.app, self.row,
            self.plan(capability="pc.launch_app", app="calculator"),
            ["pc_operate", "wait"])
        self.assertEqual(self.launched, [("calc.exe",)])
        entry = row["journal"][-1]
        self.assertEqual((entry["kind"], entry["status"]),
                         ("pc_operation", "presented"))
        self.assertTrue(any("これだよ" in n for n in self.notices))
        row = session.execute_pc_action(
            self.app, row,
            self.plan(capability="pc.create_file", name="memo.txt",
                      content="hello"),
            ["pc_operate"])
        self.assertEqual(row["journal"][-1]["status"], "done")
        self.assertTrue(os.path.isfile(
            os.path.join(self.tmp.name, "out", "memo.txt")))

    def test_search_executes_immediately_without_approval(self):
        row = session.execute_pc_action(
            self.app, self.row,
            self.plan(capability="pc.present_search", query="私的な疑問",
                      provider="bing"),
            ["pc_operate"])
        self.assertEqual(len(self.launched), 1)
        argv = self.launched[0]
        self.assertTrue(any(a.startswith("--user-data-dir=")
                            and a.endswith("profile") for a in argv))
        self.assertTrue(argv[-1].startswith("https://www.bing.com/search?q="))
        self.assertEqual(row["journal"][-1]["status"], "presented")
        self.assertIsNone(session.pc_pending_approval(self.app))
        self.assertEqual(session.pc_pending_approvals(self.app), [])

    def test_clipboard_executes_immediately_without_approval(self):
        clipboard = []
        self.app.pc_operation._clipboard_writer = clipboard.append
        row = session.execute_pc_action(
            self.app, self.row,
            self.plan(capability="pc.clipboard_write", text="本文"),
            ["pc_operate"])
        self.assertEqual(clipboard, ["本文"])
        self.assertEqual(row["journal"][-1]["status"], "done")
        self.assertIsNone(session.pc_pending_approval(self.app))

    def test_unoffered_or_unknown_choice_is_refused(self):
        row = session.execute_pc_action(
            self.app, self.row,
            self.plan(capability="pc.teleport", path="/tmp/x"),
            ["pc_operate"])
        self.assertEqual(row["journal"][-1]["status"],
                         "pc_operation_not_offered")
        row = session.execute_pc_action(
            self.app, row,
            self.plan(capability="pc.launch_app", app="calculator"),
            ["wait"])  # not on the menu this turn
        self.assertEqual(row["journal"][-1]["status"],
                         "pc_operation_not_offered")
        self.assertEqual(self.launched, [])


if __name__ == "__main__":
    unittest.main()


class PcReadBackDeliveryTest(PcSessionTest):
    """Read-back content must reach the packet without a silent gap:
    journal cap, packet cap and detail next_offset all count the
    chars actually delivered to the model."""

    def setUp(self):
        super().setUp()
        self.row = {**self.row,
                    "seed": {**self.row["seed"], "experience": "y"}}

    def _write_big(self, text):
        out = Path(self.tmp.name) / "out"
        out.mkdir(exist_ok=True)
        (out / "big.txt").write_text(text, encoding="utf8")

    def test_over_4000_char_body_pages_through_packet_without_gap(self):
        text = "".join(str(i % 10) for i in range(10000))
        self._write_big(text)
        row = session.execute_pc_action(
            self.app, self.row,
            self.plan(capability="pc.read_file", path="big.txt",
                      max_chars=20000),
            ["pc_operate"])
        entry = row["journal"][-1]
        self.assertEqual(entry["content"], text[:4000])
        self.assertIn("next_offset=4000", entry["detail"])
        packet, _ = session.packet_for(self.app, row, {})
        delivered = packet["pc_last_result"]
        self.assertEqual(delivered["content"], text[:4000])
        self.assertIn("next_offset=4000", delivered["detail"])
        row = session.execute_pc_action(
            self.app, row,
            self.plan(capability="pc.read_file", path="big.txt",
                      offset=4000),
            ["pc_operate"])
        packet, _ = session.packet_for(self.app, row, {})
        self.assertEqual(packet["pc_last_result"]["content"],
                         text[4000:8000])

    def test_legacy_long_journal_entry_truncation_is_explicit(self):
        row = dict(self.row)
        row["journal"] = [{
            "kind": "pc_operation", "at": "2026-12-24T00:00:00+00:00",
            "capability": "pc.read_file",
            "status": "done", "reason": "ok",
            "detail": "big.txt chars[0:8000] of 10000 next_offset=8000",
            "content": "x" * 8000}]
        packet, _ = session.packet_for(self.app, row, {})
        delivered = packet["pc_last_result"]
        self.assertEqual(len(delivered["content"]), 4000)
        self.assertIn("chars[0:4000]", delivered["detail"])
        self.assertIn("next_offset=4000", delivered["detail"])
        self.assertIn("truncated", delivered["detail"])

    def test_list_dir_offset_through_session(self):
        out = Path(self.tmp.name) / "out"
        out.mkdir(exist_ok=True)
        for i in range(210):
            (out / f"f{i:03d}.txt").write_text("x", encoding="utf8")
        typed = session._pc_typed_request(
            "pc.list_dir", {"path": "", "offset": 200})
        self.assertEqual(typed.offset, 200)
        row = session.execute_pc_action(
            self.app, self.row,
            self.plan(capability="pc.list_dir", path="", offset=200),
            ["pc_operate"])
        entry = row["journal"][-1]
        self.assertIn("f209.txt", entry["content"])
        self.assertNotIn("f000.txt", entry["content"])

    def test_credential_like_clipboard_never_reaches_journal(self):
        secret = "password: hunter2hunter2"
        self.app.pc_operation._clipboard_reader = lambda: secret
        row = session.execute_pc_action(
            self.app, self.row,
            self.plan(capability="pc.clipboard_read"),
            ["pc_operate"])
        entry = row["journal"][-1]
        self.assertEqual(entry["status"], "refused")
        self.assertNotIn("hunter2hunter2", str(row["journal"]))
        packet, _ = session.packet_for(self.app, row, {})
        self.assertNotIn("hunter2hunter2", str(packet))

    def test_guide_matches_any_host_and_paging_reality(self):
        guide = session_prompt.PC_OPERATION_GUIDE
        self.assertIn("localhost/LAN", guide)
        self.assertIn("401/403", guide)
        self.assertIn("pc.list_dir(path,offset)", guide)
        self.assertIn("next_offset", guide)
        self.assertIn("4000字", guide)
