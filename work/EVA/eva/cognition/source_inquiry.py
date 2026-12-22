"""Bounded private inquiries about links between observed Python snapshots.

No file beyond already permitted observations is opened here. This module does
not import observed modules, claim runtime resolution, or create actions that
can reach a model, network, peer, or evolutionary adoption.
"""
from __future__ import annotations

import json
import re
from pathlib import PurePath

from ..kernel import CognitiveEvent, digest, now
from ..perception.documents import reference, require_indexed_scope
from ..perception.file_access import INDEX_ORIGIN, ReadDenied

METHOD = "observed_definition_check"
MAX_DOCS = 256
MAX_TASKS = 160

# A saved AST is no longer an allowed read merely because it is indexed.
# Legacy records did not store this marker; preserve that distinction.
METADATA = """
    id, json_extract(body,'$.origin') AS origin,
    json_extract(body,'$.filename') AS filename,
    json_extract(body,'$.sha256') AS sha256,
    json_extract(body,'$.installed_relative') AS installed_relative,
    json_extract(body,'$.local_read_origin') AS marker,
    json_type(body,'$.local_read_origin') AS marker_type
"""
SIMPLE = re.compile(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*\Z")
LABELS = {
    "awaiting_observation": "対応する資料が未観測",
    "ambiguous_snapshot": "対応する資料候補が複数",
    "structure_unavailable": "資料の構文情報なし",
    "no_direct_definition": "観測した候補に直接定義なし",
    "observed_definition": "観測した候補に直接定義あり",
    "source_changed": "元の参照が新しい版で変化",
}


def ref(document, line=None):
    result = {"record_type": "source_snapshot", "id": document["id"], "sha256": document["sha256"],
              "filename": document["filename"]}
    if line is not None:
        result["line"] = line
    return result


def contracts(document):
    """Named 'from' imports, not dynamic imports or execution-derived requests."""
    for entry in document.get("analysis", {}).get("imports", []):
        module = entry.get("module", "")
        if not SIMPLE.fullmatch(module.lstrip(".")):
            continue
        names = tuple(sorted(set(entry.get("names", []))))
        if names and all(SIMPLE.fullmatch(name) and "." not in name for name in names):
            yield module, names, entry["line"]


class SourceInquiry:
    def __init__(self, store):
        self.store = store

    def _permitted(self, raw):
        row=dict(raw)
        marker_type=row.pop("marker_type")
        marker=row.pop("marker")
        try:
            if marker_type is not None:
                row[INDEX_ORIGIN]=json.loads(marker) if marker_type=="object" else None
            require_indexed_scope(self.store,row)
        except (ReadDenied, TypeError, ValueError):
            return None
        return row

    def _permitted_by_id(self, key, *, expected=None):
        if not isinstance(key,str):
            return None
        row=self.store.db.execute(f"""
            SELECT {METADATA}
            FROM observed_documents WHERE id=? AND json_extract(body,'$.status')='complete'
        """,(key,)).fetchone()
        if row is None or not isinstance(row["sha256"],str) or (expected is not None and row["sha256"]!=expected):
            return None
        return self._permitted(row)

    def _current_scope(self, ref):
        if not isinstance(ref,dict) or not isinstance(ref.get("sha256"),str):
            return None
        return self._permitted_by_id(ref.get("id"),expected=ref["sha256"])

    def _latest(self):
        # Project only metadata: do not unpack an unauthorized AST or all
        # allowed candidates just to check name ambiguity.
        cursor=self.store.db.execute(f"""
            SELECT {METADATA}
            FROM observed_documents
            WHERE json_extract(body, '$.status') = 'complete'
              AND json_extract(body, '$.analysis.language') = 'python'
              AND json_extract(body, '$.origin') IS NOT NULL
            ORDER BY json_extract(body, '$.stages.waiting') DESC, id DESC LIMIT ?
        """,(MAX_DOCS,))
        latest={}
        for raw in cursor:
            if row:=self._permitted(raw):
                latest.setdefault(row["origin"],row)
        return latest

    @staticmethod
    def _candidates(latest, module, source):
        basename = module.rsplit(".", 1)[-1].casefold()
        docs = [x for x in latest.values() if x["origin"] != source["origin"]
                and PurePath(x["filename"]).stem.casefold() == basename]
        # Same bytes via two aliases do not constitute two independent definitions.
        seen = {}
        for doc in docs:
            seen.setdefault(doc["sha256"], doc)
        return list(seen.values())

    def on_observation(self, document, initiating_event):
        if document.get("analysis", {}).get("language") != "python":
            return
        latest = self._latest()
        if latest.get(document.get("origin"), {}).get("id") != document["id"]:
            return  # An older version finishing late must not replace a newer observation.
        tasks = dict(self.store.rows("source_inquiries", MAX_TASKS))
        stem = PurePath(document["filename"]).stem.casefold()
        affected = {key for key, item in tasks.items() if item["source_origin"] == document["origin"]
                    or item["module"].rsplit(".", 1)[-1].casefold() == stem}
        for module, names, line in list(contracts(document))[:24]:
            key = digest([METHOD, document["origin"], module, names])
            if key not in tasks and len(tasks) < MAX_TASKS:
                tasks[key] = {"id": key, "method": METHOD, "source_origin": document["origin"], "module": module,
                              "names": list(names), "state": "new", "trace": [], "version": 0,
                              "trigger": initiating_event, "line": line}
            affected.add(key)
        for key in sorted(affected):
            if key in tasks:
                self._reconsider(tasks[key], latest, initiating_event)

    def _reconsider(self, task, latest, cause):
        current = latest.get(task["source_origin"])
        if current is None:
            return
        full = self.store.get("observed_documents", current["id"], {})
        line = next((line for module, names, line in contracts(full)
                     if module == task["module"] and list(names) == task["names"]), None)
        eligible = self._candidates(latest, task["module"], current) if line is not None else []
        # Source changes that move a line or edit commentary keep query identity but carry new provenance.
        signature = digest([current["sha256"], line, sorted(doc["sha256"] for doc in eligible)])
        if task.get("input_fingerprint")==signature and task.get("state")!="paused_source_access":
            # Identical bytes do not confer the previous origin's authority.
            # Keep ordinary semantic dedup while the chosen participants are
            # permitted. Otherwise this real review may bind the newly
            # permitted locator, without counting equivalent bytes twice.
            if self._current_scope(task.get("source")) and all(
                    self._current_scope(previous) for previous in task.get("candidates",())):
                return
        generation = int(task["version"]) + 1
        task = {**task, "state": "queued", "source": ref(current, line), "active_ref": line is not None,
                "candidates": [ref(x) for x in eligible], "cause": cause, "version": generation,
                "input_fingerprint": signature, "queued_at": now()}
        self.store.put("source_inquiries", task["id"], task)
        event = CognitiveEvent("source_cognition", "source_inquiry", {"text": "観測資料間の定義照合",
            "inquiry": task["id"], "version": generation}, provenance={"private": True, "local_document": True})
        event.id = digest([task["id"], generation, signature])
        self.store.emit(event)

    def run(self, event):
        key = event["content"]["inquiry"]
        task = self.store.get("source_inquiries", key)
        with self.store.transaction():
            if (not task or task["state"] != "queued" or task["version"] != event["content"]["version"]):
                self.store.put("events", event["id"], {**event, "status": "processed", "reason": "superseded_input"})
                return
            definitions, missing = [], []
            candidates = task["candidates"]
            if (not self._current_scope(task.get("source"))
                    or not all(self._current_scope(previous) for previous in candidates)):
                # Retain any old verdict and trace. No static finding and no
                # successful measurement can result from a denied snapshot.
                self.store.put("source_inquiries",key,{**task,"state":"paused_source_access"})
                self.store.put("events",event["id"],{**event,"status":"processed","reason":"indexed_source_not_permitted"})
                return
            if not task["active_ref"]:
                verdict = "source_changed"
            elif not candidates:
                verdict = "awaiting_observation"
            elif len(candidates) > 1:
                verdict = "ambiguous_snapshot"
            else:
                candidate = self.store.get("observed_documents", candidates[0]["id"], {})
                parsed = candidate.get("analysis", {})
                if candidate.get("sha256") != candidates[0]["sha256"] or parsed.get("status") != "parsed":
                    verdict = "structure_unavailable"
                else:
                    symbols = {x["name"]: x["first"] for x in parsed.get("symbols", []) if "." not in x["name"]}
                    definitions = [{"name": name, **ref(candidate, symbols[name])}
                                   for name in task["names"] if name in symbols]
                    missing = [name for name in task["names"] if name not in symbols]
                    verdict = "no_direct_definition" if missing else "observed_definition"
            # These are different record types, not shared paraphrases of one model thought.
            trace = {"association": {"relation": "static_from_import", "source": task["source"],
                                      "module": task["module"], "names": task["names"]},
                     "question": {"check": METHOD, "source": task["source"], "requested_symbols": task["names"]},
                     "planning": {"method": METHOD, "allowed_reads": candidates},
                     "criticism": {"verdict": verdict, "definitions": definitions, "missing": missing,
                                   "scope": "direct_static_definitions_only"},
                     "reflection": {"prior_verdict": task.get("verdict"), "new_verdict": verdict,
                                    "trigger_event": task["cause"]},
                     "at": now(), "execution_event": event["id"], "version": task["version"]}
            self.store.put("source_inquiries", key, {**task, "state": "reviewed", "verdict": verdict,
                           "trace": [*task["trace"][-15:], trace]})
            self.store.put("events", event["id"], {**event, "status": "processed", "verdict": verdict})

    def relevant(self, document_ids):
        # Bind all participants, not only the requested anchor. A permitted
        # importer is not permission to show a revoked peer's old definition.
        ids=set(document_ids)
        with self.store.transaction():
            docs=[row for key in ids if (row:=self._permitted_by_id(key)) is not None]
            source_keys={(d.get("origin"),d.get("sha256")) for d in docs}
            target_keys={(d.get("filename"),d.get("sha256")) for d in docs}
            return [r for _,r in self.store.rows("source_inquiries",MAX_TASKS)
                    if ((r["source_origin"],r["source"]["sha256"]) in source_keys
                        or any((c["filename"],c["sha256"]) in target_keys for c in r["candidates"]))
                    and self._current_scope(r["source"])
                    and all(self._current_scope(c) for c in r["candidates"])][:3]

    def explanation(self, document_ids):
        rows = self.relevant(document_ids)
        lines = []
        for row in rows:
            if row["state"] != "reviewed" or not row.get("trace"):
                continue
            source, verdict = row["source"], row["verdict"]
            if verdict == "source_changed":
                continue
            trace = row["trace"][-1]["criticism"]
            entry = f"{reference(source, source['line'])} の {row['module']}：{LABELS[verdict]}。"
            if trace["definitions"]:
                entry += " " + "、".join(f"{x['name']} {reference(x, x['line'])}" for x in trace["definitions"])
            if trace["missing"]:
                entry += " 直接定義を確認できなかった名前：" + "、".join(trace["missing"]) + "。"
            lines.append(entry)
        if lines:
            lines.append("静的な観測の照合です。実行時の読み込み、動的定義・再エクスポートは未確認です。")
        return "\n".join(lines)
