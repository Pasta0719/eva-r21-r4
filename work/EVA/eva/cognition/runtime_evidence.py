"""Private runtime receipts for the built-in read-only source review operation.

The observer's files are never compiled here. At startup, compare the installed
operation's loaded code object with a compile-only copy of its trusted packaged
source. A disk hash without a matching loaded code object is not a binding.
"""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path
from types import CodeType

from ..kernel import now, uid

OPERATION = "static_inquiry_review"
MODULE = "eva.cognition.source_inquiry"
QUALNAME = "SourceInquiry.run"
MODULE_PATH = "eva/cognition/source_inquiry.py"
BOUND_STATUS = {
    "no_record": "この処理が完了した記録はありません",
    "stale_source": "観測資料と稼働コードの版が一致しません。観測資料から実行を推定しません",
    "unverified_binding": "観測資料と読み込まれた処理の対応を確認できません",
    "partial": "実行の開始は確認しましたが、比較に必要な完了の証跡がありません",
    "match": "処理完了と、その照合結果が保存されたことを確認しました",
    "mismatch": "処理完了の記録はありますが、同じ実行IDの照合結果の保存を確認できません",
    "not_bound": "この観測資料を、記録対象の稼働処理として確認できません",
}


def _inner(code, qualname):
    for child in code.co_consts:
        if isinstance(child, CodeType):
            if child.co_qualname == qualname:
                return child
            result = _inner(child, qualname)
            if result is not None:
                return result
    return None


def _loaded_code(fn):
    return getattr(fn, "__func__", fn).__code__


def package_binding(fn):
    code = _loaded_code(fn)
    real = Path(code.co_filename).resolve()
    pkg = Path(__file__).resolve().parents[2]
    expected = pkg / MODULE_PATH
    if (real != expected or fn.__module__ != MODULE or code.co_qualname != QUALNAME
            or expected.resolve() != expected):
        return None
    try:
        raw = expected.read_bytes()
        # This fixed file is already installed/imported by EVA. Do not compile an observed file or user string.
        compiled = compile(raw, code.co_filename, "exec", dont_inherit=True, optimize=sys.flags.optimize)
        if _inner(compiled, QUALNAME) != code:
            return None
        tree = ast.parse(raw)
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SourceInquiry")
        body = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "run")
        expected_writes = {}
        for node in ast.walk(body):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "put"
                    and node.args and isinstance(node.args[0], ast.Constant)):
                name = node.args[0].value
                if name in {"events", "source_inquiries"}:
                    expected_writes[name] = max(node.lineno, expected_writes.get(name, 0))
        if set(expected_writes) != {"events", "source_inquiries"}:
            return None
        return {"sha256": hashlib.sha256(raw).hexdigest(), "path": MODULE_PATH, "qualname": QUALNAME,
                "planned_writes": expected_writes}
    except (OSError, StopIteration, SyntaxError, TypeError, ValueError):
        return None


class RuntimeEvidence:
    def __init__(self, store, function):
        self.store = store
        self.session = uid()
        self.binding = package_binding(function)
        self.code = _loaded_code(function)

    def invoke_review(self, function, event):
        call_id = event["id"]
        key, version = event["content"]["inquiry"], event["content"]["version"]
        if self.store.get("runtime_receipts", call_id) or self.store.get("events", call_id, {}).get("status") == "processed":
            return None  # No duplicate execution or mutation of the original completion record.
        task = self.store.get("source_inquiries", key, {})
        if (task.get("state") != "queued" or task.get("version") != version
                or not self.binding or self.code is not _loaded_code(function)):
            # Never assert execution for the queue's superseded or unverified input.
            return function(event)
        started = now()
        try:
            result = function(event)
        except Exception:
            self._record(call_id, key, version, started, completed=False)
            raise
        if self.store.get("events",call_id,{}).get("reason")!="indexed_source_not_permitted":
            self._record(call_id, key, version, started, completed=True)
        return result

    def _record(self, event_id, key, version, started, *, completed):
        row = self.store.get("source_inquiries", key, {})
        event = self.store.get("events", event_id, {})
        trace = row.get("trace", [])
        saved_result = bool(row.get("state") == "reviewed" and row.get("version") == version and trace
                            and trace[-1].get("execution_event") == event_id)
        event_closed = event.get("status") == "processed" and event.get("reason") != "superseded_input"
        receipt = {"id": event_id, "operation": OPERATION, "binding": self.binding, "session": self.session,
                   "inquiry": key, "revision": version, "started_at": started, "recorded_at": now(),
                   "called": True, "returned": completed, "event_closed": event_closed,
                   "result_saved": saved_result, "scope": "observed_static_review_only",
                   "status": ("match" if saved_result else "mismatch") if completed and event_closed else "partial"}
        self.store.put("runtime_receipts", event_id, receipt)

    def correlate(self, document):
        base = {"scope": "local_runtime_receipt", "source": document["id"], "record": None}
        path_hint = document.get("installed_relative") == MODULE_PATH or document.get("filename") == "source_inquiry.py"
        observed_hash = document.get("sha256")
        if not self.binding:
            return {**base, "status": "unverified_binding" if path_hint else "not_bound"}
        if observed_hash != self.binding["sha256"]:
            return {**base, "status": "stale_source" if path_hint else "not_bound"}
        # Do not let the mere existence of a different operation match this file.
        # Store.rows filters scalars. Read the exact build SHA directly, never use an unrelated receipt.
        return self._correlate_bound(base)

    def _correlate_bound(self, base):
        result = self.store.db.execute("""
            SELECT id FROM runtime_receipts
            WHERE json_extract(body, '$.operation') = ?
              AND json_extract(body, '$.binding.sha256') = ?
            ORDER BY updated DESC, id DESC LIMIT 1
        """, (OPERATION, self.binding["sha256"])).fetchone()
        receipt = self.store.get("runtime_receipts", result["id"]) if result else None
        if not receipt:
            return {**base, "status": "no_record"}
        return {**base, "status": receipt["status"], "record": receipt,
                "historical": receipt["session"] != self.session}


def render_correlation(document, result):
    receipt = result["record"]
    if not receipt:
        return BOUND_STATUS[result["status"]] + "。"
    scope = "以前の起動で" if result.get("historical") else "今回の起動で"
    lines = [f"{scope}{BOUND_STATUS[result['status']]}（記録 {receipt['id'][:12]}、"
             f"照合版 {receipt['revision']}）。"]
    writes = receipt["binding"]["planned_writes"]
    name = document["filename"]
    lines.append(f"ソースの保存処理 [{name}:{writes['source_inquiries']}]、"
                 f"完了記録 [{name}:{writes['events']}] と、同じ版の実行記録を照合しました。")
    if result["status"] == "mismatch":
        lines.append("関数から戻り、イベントは完了しています。どの段階で保存が失われたかは、この記録からは断定しません。")
    return "\n".join(lines)
