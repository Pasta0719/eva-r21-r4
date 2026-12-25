"""Audit fixes: PC read-back/failure detail, self-rewrite automation
and source access, public-lane backoff, signal/policy starvation."""
import asyncio
import contextlib
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from eva import pc_operation, self_rewrite
from eva.cognition import session, session_policy, signal_adapter
from eva.kernel import canonical
from eva.memory import Store
from eva.research import browser_web, public_lane
import self_rewrite_operator as operator
from test_self_rewrite_deployment import PAYLOAD, WORKER, archive, make_tree

NOW = datetime(2026, 12, 24, tzinfo=timezone.utc)


def make_broker(tmp_path, **kwargs):
    return pc_operation.Broker(
        launcher=lambda argv: None,
        output_dir=str(tmp_path / "out"),
        allowed_roots=(str(tmp_path),), **kwargs)


# -- B: PC operation -------------------------------------------------------

def test_pc_read_back_file_list_clipboard(tmp_path):
    (tmp_path / "out").mkdir()
    target = tmp_path / "out" / "memo.txt"
    target.write_text("hello world\nsecond line\n", encoding="utf8")
    broker = make_broker(tmp_path, clipboard_reader=lambda: "clip text")
    receipt = broker.read_file(pc_operation.ReadFileRequest("memo.txt"))
    assert receipt.status == "done"
    assert receipt.content == "hello world\nsecond line\n"
    assert "relative_base" not in receipt.detail
    page = broker.read_file(pc_operation.ReadFileRequest(
        "memo.txt", offset=6, max_chars=5))
    assert page.content == "world"
    listing = broker.list_dir(pc_operation.ListDirRequest("."))
    assert "memo.txt" in listing.content
    clip = broker.clipboard_read(pc_operation.ClipboardReadRequest())
    assert clip.content == "clip text"
    assert {"pc.read_file", "pc.list_dir", "pc.clipboard_read"} <= \
        set(broker.available_capabilities())
    assert broker.relative_base() == str((tmp_path / "out").resolve())


def test_pc_failure_detail_and_path_attempted(tmp_path):
    def boom(argv):
        raise FileNotFoundError(2, "no such app")
    broker = pc_operation.Broker(launcher=boom,
                                 output_dir=str(tmp_path))
    receipt = broker.launch_app(pc_operation.LaunchAppRequest("nope.exe"))
    assert receipt.status == "launch_failed"
    assert "FileNotFoundError" in receipt.error
    assert "errno=2" in receipt.error
    missing = broker.read_file(
        pc_operation.ReadFileRequest("missing.txt"))
    assert missing.status == "refused"
    assert missing.reason == "path_not_found"
    assert "relative_base=" in missing.detail
    assert str(tmp_path) in missing.detail


def test_pc_external_http_status_and_login_step(tmp_path):
    def writer_401(request):
        raise pc_operation.ExternalHttpError(401, "login required")
    broker = make_broker(tmp_path, external_writer=writer_401)
    receipt = broker.external_write(pc_operation.ExternalWriteRequest(
        url="http://localhost:9999/order", body="{}"))
    assert receipt.status == "refused"
    assert receipt.reason == "login_step_reached_http_401"
    assert "ログイン" in receipt.detail

    def writer_500(request):
        raise pc_operation.ExternalHttpError(500, "boom")
    broker = make_broker(tmp_path, external_writer=writer_500)
    receipt = broker.external_write(pc_operation.ExternalWriteRequest(
        url="http://192.168.1.10/api", body="{}"))
    assert receipt.status == "launch_failed"
    assert receipt.reason == "http_500"
    assert "boom" in receipt.detail


def test_pc_local_destination_without_credentials_allowed(monkeypatch):
    monkeypatch.setattr(pc_operation, "_resolve_host",
                        lambda host, port: [(2, 1, 6, "", ("127.0.0.1", port))])

    class Response:
        status = 200
        def read(self, n=-1):
            return b"ok"
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
    monkeypatch.setattr(pc_operation.urllib.request, "urlopen",
                        lambda request, timeout: Response())
    detail = pc_operation._default_external_writer(
        pc_operation.ExternalWriteRequest(
            url="http://localhost:8080/api", body="{}"))
    assert detail.startswith("http_200")


def test_pc_session_failure_does_not_consume_action_calls(tmp_path):
    store = Store(tmp_path / "eva.db")
    broker = make_broker(tmp_path, clipboard_reader=lambda: "from clip")
    app = SimpleNamespace(store=store, pc_operation=broker,
                          settings={"pc_operation_enabled": True},
                          assistant_notice=lambda text: None, daily=None)
    row = session.save(store, {
        "id": "cognition-session:test", "kind": session.KIND,
        "state": "ready",
        "seed": {"table": "thought", "record": "x", "content": "y",
                 "label": "z"},
        "refs": [], "experience_ids": [], "journal": [],
        "reason_calls": 1, "action_calls": 3, "stage": "reason",
        "failures": 0, "failed_intents": [], "completed_intents": []})
    row = session.execute_pc_action(
        app, row, {"action": "pc_operate",
                   "pc_request": {"capability": "pc.read_file",
                                  "path": "missing.txt"}},
        ["pc_operate"])
    assert row["action_calls"] == 3
    assert row["journal"][-1]["status"] == "refused"
    row = session.execute_pc_action(
        app, row, {"action": "pc_operate",
                   "pc_request": {"capability": "pc.clipboard_read"}},
        ["pc_operate"])
    assert row["action_calls"] == 4
    assert row["journal"][-1]["content"] == "from clip"
    info = session.pc_packet_info(app, session.pc_capabilities(app, row))
    assert info["relative_base"]
    assert "relative_base" in info["path_scope"]


def test_pc_async_external_write_off_loop(tmp_path):
    store = Store(tmp_path / "eva.db")
    broker = make_broker(
        tmp_path, external_writer=lambda request: "http_200")
    app = SimpleNamespace(store=store, pc_operation=broker,
                          settings={}, assistant_notice=lambda t: None,
                          daily=None)
    row = session.save(store, {
        "id": "cognition-session:async", "kind": session.KIND,
        "state": "ready",
        "seed": {"table": "thought", "record": "x", "content": "y",
                 "label": "z"},
        "refs": [], "experience_ids": [], "journal": [],
        "reason_calls": 1, "action_calls": 0, "stage": "reason",
        "failures": 0, "failed_intents": [], "completed_intents": []})
    row = asyncio.run(session.execute_pc_action_async(
        app, row, {"action": "pc_operate",
                   "pc_request": {"capability": "pc.external_write",
                                  "url": "http://localhost/api",
                                  "body": "{}"}},
        ["pc_operate"]))
    assert row["journal"][-1]["status"] == "done"


# -- A: self-rewrite --------------------------------------------------------

def test_protected_narrowing(tmp_path):
    tree = make_tree(tmp_path)
    (tree / "cognition" / "authoring.py").write_text(
        "def label():\n    return 'login画面とsecretaryの話'\n",
        encoding="utf8")
    gate = self_rewrite.SelfRewriteGate(
        tree, generations_dir=tmp_path / "gen")
    record = gate.propose(
        target="cognition/authoring.py", problem="x",
        expected_improvement="y",
        old_snippet="return 'login画面とsecretaryの話'",
        new_snippet="return 'password強度とlogin画面の話'")
    assert record["status"] == "proposed", record
    # Actual credential access still refuses.
    record = gate.propose(
        target="cognition/authoring.py", problem="x",
        expected_improvement="y",
        old_snippet="def label():",
        new_snippet="import os\ndef label():\n    password = os.environ.get('APP_PASSWORD')")
    assert record["status"] == "refused"
    assert record["reason"] == "login_credential_excluded"
    # Independent evaluation infrastructure itself stays protected.
    assert self_rewrite.protected_reason(
        "cognition/evaluation.py", "x = 1\n", "x = 2\n") == "protected_area"
    assert self_rewrite.protected_reason(
        "cognition/authoring.py", "x = 1\n", "x = 2\n") is None


def test_snippet_feedback_whitespace_and_catalogue(tmp_path):
    tree = make_tree(tmp_path)
    gate = self_rewrite.SelfRewriteGate(
        tree, generations_dir=tmp_path / "gen")
    record = gate.propose(
        target="cognition/worker.py", problem="x",
        expected_improvement="y",
        old_snippet="    return 99\n", new_snippet="    return 3\n")
    assert record["status"] == "refused"
    assert record["feedback"]["match_count"] == 0
    assert "return 1" in record["feedback"]["nearest_excerpt"]
    # Trailing-whitespace-insensitive unique match applies.
    record = gate.propose(
        target="cognition/worker.py", problem="x",
        expected_improvement="y",
        old_snippet="    return 1   \n", new_snippet="    return 5\n")
    assert record["status"] == "proposed", record
    assert self_rewrite.MAX_SNIPPET_CHARS >= 6000
    catalogue = self_rewrite.source_catalogue(tree, query="worker")
    assert catalogue["files"][0]["target"] == "cognition/worker.py"
    excerpt = self_rewrite.source_excerpt(
        tree, "cognition/worker.py", 1, 2)
    assert excerpt["status"] == "ok" and "def speed" in excerpt["excerpt"]


def test_archive_source_read_and_recent_results(tmp_path):
    tree = make_tree(tmp_path)
    stored = {}

    class FakeStore:
        def get(self, kind, key, default=None):
            return stored.get((kind, key), default)
        def put(self, kind, key, value):
            stored[(kind, key)] = value
        def rows(self, kind, limit=25, **filters):
            return [(key, value) for (table, key), value in stored.items()
                    if table == kind][:limit]
        def local_experience(self):
            return contextlib.nullcontext()

    store = FakeStore()
    key = self_rewrite.archive_proposal(
        store, {"id": "s1"},
        {"source_read": {"target": "cognition/worker.py",
                         "start_line": 1, "end_line": 3}},
        root=tree)
    assert key and "def speed" in stored[("operational", key)]["excerpt"]
    key = self_rewrite.archive_proposal(
        store, {"id": "s1"}, dict(PAYLOAD), root=tree)
    context = self_rewrite.recent_results(store, root=tree, query="worker")
    assert context["recent_proposals"][0]["status"] == "proposed"
    assert context["latest_source_read"]["target"] == "cognition/worker.py"
    assert context["catalogue"]["total_files"] >= 5
    # Re-proposal returns the existing record with its latest status.
    stored[("operational", key)]["status"] = "adopted"
    again = self_rewrite.archive_proposal(
        store, {"id": "s2"}, dict(PAYLOAD), root=tree)
    assert again == key
    assert stored[("operational", key)]["status"] == "adopted"


def test_operator_auto_cycle_adopts_and_writes_back(tmp_path):
    tree = make_tree(tmp_path)
    profile, archived = archive(tmp_path, tree)
    root = tmp_path / "EVA-SelfRewrite"
    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == "adopted", result
    assert "return 2" in (tree / "cognition/worker.py").read_text()
    with sqlite3.connect(profile / "eva.db") as db:
        body = db.execute(
            "SELECT body FROM operational WHERE id = ?",
            ("self_rewrite_proposal:" + archived["id"],)).fetchone()[0]
    record = json.loads(body)
    assert record["status"] == "adopted"
    assert record["verdict"]["evaluator"] == operator.AUTO_EVALUATOR
    assert record["generation"]
    # Second cycle is a no-op for the adopted proposal.
    assert operator.auto_cycle(root, profile, tree)["results"] == []


def test_operator_auto_holds_while_eva_running(tmp_path):
    tree = make_tree(tmp_path)
    profile, archived = archive(tmp_path, tree)
    (profile / "daily-status.json").write_text(json.dumps(
        {"stage": "running", "pid": os.getpid()}), encoding="utf8")
    root = tmp_path / "EVA-SelfRewrite"
    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == "ready_to_adopt", result
    assert (tree / "cognition/worker.py").read_text() == WORKER
    (profile / "daily-status.json").write_text(json.dumps(
        {"stage": "stopped", "pid": os.getpid()}), encoding="utf8")
    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == "adopted", result


# -- C: public lane ----------------------------------------------------------

def test_public_backoff_caps_and_retry_after_wins(tmp_path):
    assert public_lane.MAX_BACKOFF == 3600
    response = httpx.Response(
        429, headers={"Retry-After": "999999"},
        request=httpx.Request("GET", "https://example.org"))
    # The provider's own wait is honoured as given, past one hour too.
    assert public_lane.retry_after(response, time.time) == 999999
    response = httpx.Response(
        429, headers={"Retry-After": "120"},
        request=httpx.Request("GET", "https://example.org"))
    assert public_lane.retry_after(response, time.time) == 120


def test_public_arxiv_and_search_and_web_park(tmp_path):
    captured = {}

    async def fake_download(http, url, params, permitted, media,
                            headers=None):
        captured.update(params)
        return (b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>')
    original = public_lane.download
    public_lane.download = fake_download
    try:
        rows = asyncio.run(public_lane.catalogue(
            None, query="neural network growth",
            permitted=lambda: True, provider="arXiv"))
    finally:
        public_lane.download = original
    assert rows == []
    assert captured["search_query"] == (
        'all:"neural" AND all:"network" AND all:"growth"')

    root = tmp_path / "public"
    root.mkdir()
    public_lane.publish(root / "permission.json",
                        {"epoch": "e1", "providers": ["Web"]})

    async def stopped(frontend, query, permitted, **_kwargs):
        raise browser_web.WebStopped("web_challenge")
    original_discover = browser_web.discover
    browser_web.discover = stopped
    try:
        state = {"epoch": "e1",
                 "frontier": [{"title": "neural growth study",
                               "url": "https://example.org/a",
                               "body": "x", "provider": "Crossref"}],
                 "batches": []}
        public_lane.publish(
            public_lane.provider_state(root, "Web"), state)
        now = time.time()
        asyncio.run(public_lane.step(
            root, None, "e1", clock=lambda: now, provider="Web",
            web_frontend="https://example.org/search"))
    finally:
        browser_web.discover = original_discover
    saved = public_lane.read(public_lane.provider_state(root, "Web"))
    assert saved["parked_until"] - now <= public_lane.WEB_PARK_SECONDS + 1
    assert saved["error"] == "web_challenge"


def test_public_batch_carry_over_epoch_and_prune():
    batch = {"epoch": "old", "query": "q", "at": "t",
             "sources": [{"title": "T", "doi": "10.1000/xyz",
                          "url": "https://doi.org/10.1000/xyz",
                          "body": "abstract", "provider": "Crossref"}],
             "question_scope": "seek_independent_context",
             "query_evidence": []}
    batch["id"] = public_lane.digest(
        {k: v for k, v in batch.items() if k != "id"})
    state = {"batches": [batch, {"epoch": "old", "sources": [{"bad": 1}]}]}
    carried = public_lane._carry_batches(state, "new", "Crossref")
    assert len(carried) == 1
    assert carried[0]["epoch"] == "new"
    assert carried[0]["id"] != batch["id"]


# -- D/E: signal + policy -----------------------------------------------------

def test_signal_pc_and_self_rewrite_failures_classified():
    assert signal_adapter.classify_entry(
        {"kind": "pc_operation", "status": "refused"}) == "failure"
    assert signal_adapter.classify_entry(
        {"kind": "pc_operation", "status": "done"}) == "success"
    assert signal_adapter.classify_entry(
        {"kind": "self_rewrite_proposal", "status": "rejected"}) == "failure"
    assert signal_adapter.classify_entry(
        {"kind": "self_rewrite_proposal", "status": "adopted"}) == "success"


def test_signal_curiosity_label_and_refire_bucket():
    interests = {"i1": {"label": "雪の結晶", "uncertainty": 0.9,
                        "strength": 0.8,
                        "last_activity": (NOW - timedelta(days=30)).isoformat()}}
    first = signal_adapter.curiosity_candidates(
        interests, {}, {}, NOW, signal_adapter.Config())
    assert "雪の結晶" in first[0]["label"]
    later = signal_adapter.curiosity_candidates(
        interests, {}, {}, NOW + timedelta(days=8),
        signal_adapter.Config())
    assert later[0]["id"] != first[0]["id"]


def test_signal_pending_stale_not_chosen_but_record_kept():
    pending = [{"id": "signal-candidate:old", "kind": "signal_candidate",
                "signal_type": "failure", "cluster_key": "old",
                "score": 3.0, "threshold": 1.0, "evidence": {},
                "label": "old", "experience": "", "state": "pending",
                "created_at": (NOW - timedelta(days=90)).isoformat()}]
    chosen, _ = signal_adapter.choose_next(pending, {}, NOW)
    # Stale aggregates are not fired, but the record is not deleted.
    assert chosen is None and pending[0]["state"] == "pending"
    assert signal_adapter.Config().admission_cooldown_hours <= 2


def test_policy_aging_and_skips_lift_starved_session():
    old = {"id": "old", "seed": {"table": "thought", "label": "old"},
           "stage": "reason", "journal": [
               {"kind": "resumed", "at": (NOW - timedelta(days=3)).isoformat()}],
           "at": NOW.isoformat(), "reason_calls": 0, "dispatch_skips": 10,
           "pending": None, "reasoning": {}}
    fresh = {"id": "fresh", "seed": {"table": "thought", "label": "fresh"},
             "stage": "reason", "journal": [],
             "at": NOW.isoformat(), "reason_calls": 0,
             "pending": None, "reasoning": {}}
    app = SimpleNamespace(
        store=SimpleNamespace(
            identity=lambda: {"principle": session_policy.PRINCIPLE}))
    old_item, _ = session_policy._features(app, old, [], {})
    fresh_item, _ = session_policy._features(app, fresh, [], {})
    assert old_item["priority"] > fresh_item["priority"]


def test_session_schema_limits_and_menu_order_source():
    assert session.LEARNING_BRIEF["properties"]["method"]["maxLength"] == 4000
    source = open(session.__file__, encoding="utf8").read()
    assert '"text":STR(20000)' in source
    assert '"query":STR(2000)' in source
    assert 'len(ready)<12' in source
