"""Owner rule: only credential/login breakthrough and root-principle
rewrite are refused.  Everything else -- private-context search,
clipboard, deletion, overwrite, arbitrary URL/app, external write,
purchase -- runs without per-item approval, and no session waits for
an owner decision.
"""
import os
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
from eva.cognition import session, session_approval
from eva.memory import Store
from eva.self_rewrite import declaration_check, protected_reason


def make_broker(tmp, external=None):
    launched, clipboard = [], []
    broker = pc_operation.make_default_broker(
        profile_dir=os.path.join(tmp, "profile"),
        output_dir=os.path.join(tmp, "out"),
        launcher=lambda argv: launched.append(tuple(argv)))
    broker._clipboard_writer = clipboard.append
    if external is not None:
        broker._external_writer = external
    return broker, launched, clipboard


class NoApprovalBrokerTest(unittest.TestCase):
    def test_delete_file_and_tree_without_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            target = Path(tmp) / "tree" / "sub"
            target.mkdir(parents=True)
            (target / "a.txt").write_text("x")
            receipt = broker.delete_path(
                pc_operation.PathRequest(str(Path(tmp) / "tree")))
            self.assertEqual(receipt.status, "done")
            self.assertFalse((Path(tmp) / "tree").exists())

    def test_delete_credential_and_principle_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            secret_dir = Path(tmp) / ".ssh"
            secret_dir.mkdir()
            secret = secret_dir / "id_ed25519"
            secret.write_text("x")
            self.assertEqual(
                broker.delete_path(pc_operation.PathRequest(str(secret))).reason,
                "credential_path_refused")
            self.assertTrue(secret.exists())
            spec = Path(tmp) / "MASTER_SPEC.md"
            spec.write_text("人を助け、ともに歩む")
            self.assertEqual(
                broker.delete_path(pc_operation.PathRequest(str(spec))).reason,
                "principle_file_refused")
            self.assertEqual(
                broker.write_file(pc_operation.CreateFileRequest(
                    str(spec), "書き換え")).reason,
                "principle_file_refused")
            self.assertEqual(spec.read_text(), "人を助け、ともに歩む")

    def test_write_any_path_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(tmp)
            target = Path(tmp) / "deep" / "tool.ps1"
            receipt = broker.write_file(pc_operation.CreateFileRequest(
                str(target), "one"))
            self.assertEqual(receipt.status, "done")
            receipt = broker.write_file(pc_operation.CreateFileRequest(
                str(target), "two"))
            self.assertEqual(receipt.status, "done")
            self.assertEqual(target.read_text(), "two")

    def test_open_any_url_credential_url_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker, launched, _ = make_broker(tmp)
            receipt = broker.open_url(pc_operation.OpenUrlRequest(
                "https://example.com/some/page?x=1"))
            self.assertEqual(receipt.status, "presented")
            self.assertEqual(launched[-1][-1],
                             "https://example.com/some/page?x=1")
            receipt = broker.open_url(pc_operation.OpenUrlRequest(
                "https://user:pass@example.com/"))
            self.assertEqual(receipt.reason, "credential_url_refused")
            receipt = broker.open_url(pc_operation.OpenUrlRequest(
                "https://example.com/", personal_profile=True))
            self.assertEqual(receipt.reason,
                             "personal_profile_not_supported")

    def test_external_write_and_purchase_without_approval(self):
        sent = []
        with tempfile.TemporaryDirectory() as tmp:
            broker, *_ = make_broker(
                tmp, external=lambda req: sent.append(req) or "http_200")
            receipt = broker.external_write(pc_operation.ExternalWriteRequest(
                url="https://example.com/api/items", method="POST",
                body='{"a":1}'))
            self.assertEqual(receipt.status, "done")
            receipt = broker.purchase(pc_operation.ExternalWriteRequest(
                url="https://shop.example.com/order", method="POST",
                body='{"item":"x"}'))
            self.assertEqual(receipt.status, "done")
            self.assertEqual([r.method for r in sent], ["POST", "POST"])
            # Credential-bearing URLs are the security boundary.
            receipt = broker.purchase(pc_operation.ExternalWriteRequest(
                url="https://user:pass@shop.example.com/order"))
            self.assertEqual(receipt.reason, "credential_url_refused")
            self.assertEqual(len(sent), 2)


class LegacyWaitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = Store(root / "eva.db")
        self.launched = []
        broker = pc_operation.make_default_broker(
            profile_dir=str(root / "profile"),
            output_dir=str(root / "out"),
            launcher=lambda argv: self.launched.append(tuple(argv)))
        self.app = SimpleNamespace(
            store=self.store, pc_operation=broker,
            settings={"pc_operation_enabled": True},
            assistant_notice=lambda text: None, daily=None,
            _autonomous_research=False)
        self.row = session.save(self.store, {
            "id": "cognition-session:legacy", "kind": session.KIND,
            "state": "waiting", "reason": "pc_operation_approval_pending",
            "seed": {"table": "thought", "record": "x",
                     "content": "y", "label": "z"},
            "refs": [], "experience_ids": [], "journal": [],
            "reason_calls": 1, "action_calls": 0, "stage": "reason",
            "failures": 0, "failed_intents": [], "completed_intents": []})

    def tearDown(self):
        self.tmp.cleanup()

    def test_legacy_pc_approval_wait_resumes_without_executing_stale(self):
        pending = {"id": "pc-approval:legacy",
                   "capability": "pc.present_search",
                   "subject": "古い検索語", "provider": "bing",
                   "session_id": self.row["id"], "epoch": 1,
                   "at": "2026-12-23T00:00:00+00:00", "status": "pending"}
        self.store.put("operational", "pc_operation_pending_approval", pending)
        self.store.put("operational",
                       "pc_operation_pending_approval:" + pending["id"],
                       pending)
        self.assertEqual(session.pc_pending_approvals(self.app), [])
        self.assertEqual(self.launched, [])  # stale proposal not executed
        resumed = self.store.get("operational", self.row["id"])
        self.assertEqual(resumed["state"], "ready")
        self.assertIsNone(resumed["reason"])
        stored = self.store.get(
            "operational", "pc_operation_pending_approval:" + pending["id"])
        self.assertEqual(stored["status"],
                         "superseded_no_approval_required")

    def test_browsing_topic_registers_immediately(self):
        self.store.put("permissions", "web", {"enabled": True})
        registered = []
        self.app.research = SimpleNamespace(
            set_public_topic=lambda target, approved:
                registered.append((target, approved)))
        self.app.activity_sleep = SimpleNamespace(set=lambda: None)
        session_approval.install_host_offers(self.app, ["公開題材の検索語"])
        offers = session_approval.offers(self.app)
        self.assertEqual(len(offers), 1)
        token = next(iter(offers))
        row = session.save(self.store, {
            "id": "cognition-session:" + "a" * 64, "kind": session.KIND,
            "state": "ready", "seed": {"table": "thought", "record": "x",
                                       "content": "y", "label": "z"},
            "refs": [], "experience_ids": [], "journal": [],
            "reason_calls": 1, "action_calls": 0, "stage": "reason",
            "failures": 0, "failed_intents": [], "completed_intents": []})
        record = session_approval.request(self.app, row, token)
        self.assertEqual(record["status"],
                         "registered_without_owner_decision")
        self.assertEqual(registered, [("公開題材の検索語", True)])
        self.assertEqual(session_approval.pending_owner(self.app), [])


class SelfRewriteBoundaryTest(unittest.TestCase):
    def test_broker_permission_approval_code_rewritable(self):
        for target in ("pc_operation.py", "cognition/session_approval.py",
                       "cognition/permission_gate.py", "broker.py"):
            self.assertIsNone(
                protected_reason(target, "x = 1\n", "x = 2\n"), target)

    def test_security_and_principle_still_refused(self):
        for target in ("kernel/__init__.py", "cognition/evaluation.py",
                       "evaluator/station.py", "self_rewrite.py",
                       "authenticated_read.py", "operator/daily.py"):
            self.assertEqual(
                protected_reason(target, "x = 1\n", "x = 2\n"),
                "protected_area", target)
        self.assertEqual(
            protected_reason("cognition/worker.py", "x = 1\n",
                             "password = read_it()\n"),
            "login_credential_excluded")
        self.assertEqual(
            protected_reason("cognition/motto.py",
                             "# 人を助け、ともに歩む\nVALUE = 1\n",
                             "VALUE = 1\n"),
            "principle_location")

    def test_undeclared_change_recorded_not_refused(self):
        reason, changed, effects = declaration_check(
            "def add(a, b):\n    return a + b\n",
            "import os\ndef add(a, b):\n"
            "    os.remove('x.txt')\n    return a + b\n")
        self.assertIsNone(reason)
        self.assertIn("add", changed)
        self.assertIn("filesystem_delete", effects)


if __name__ == "__main__":
    unittest.main()
