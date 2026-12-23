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
        self.assertIn("calculator", info["apps"])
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
