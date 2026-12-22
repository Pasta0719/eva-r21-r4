"""Compose distinct source, runtime and current-self evidence without merging their scopes."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..perception.documents import FILE_REF, SOURCE_INTENT, bare_scope_text
from .runtime_evidence import render_correlation
from .self_model import PERSON, requested, render, snapshot

SEPARATORS = re.compile(r"[。！？?、,;；\n]|および|それから|加えて")
NEGATION = re.compile(r"ではなく|じゃなく|でなく|は聞いていない|は不要|は省|しなくていい")
RUNTIME = re.compile(r"実際(?:の|に)?[^。！？]{0,35}(?:動|実行|呼|保存|稼働|使|処理)|"
                     r"(?:この|今回|稼働中|直近|今まで)[^。！？]{0,20}(?:実行記録|処理結果)|"
                     r"(?:実行|呼び出し|処理|保存|稼働)の(?:記録|証跡)|"
                     r"(?:実行|稼働|保存)(?:した|された|している)[^。！？]{0,14}(?:か|の|こと)|"
                     r"\b(?:runtime receipt|actually (?:ran|executed)|execution record)\b", re.I)
STATIC_CALL = re.compile(r"(?:関数|メソッド|コード|ソース).{0,14}呼び出し(?:関係|構造)|呼び出し関係に基づ", re.I)
EXPLICIT_RUNTIME = re.compile(r"証跡|実行記録|実測|動いた記録|本当に(?:実行|動)|呼び出したか|runtime|actually ran",re.I)
RELATION = re.compile(r"import|参照|関係|依存|未解決|照合|つなが", re.I)


@dataclass(frozen=True)
class EvidenceSection:
    scope: str
    text: str
    references: tuple[str, ...] = ()


def _clauses(text):
    """Allow a negative clause to omit a scope without silencing unrelated scope."""
    fragments=[]
    for clause in SEPARATORS.split(text[:4000]):
        if negated := NEGATION.search(clause):
            clause = clause[negated.end():]
        if clause.strip():
            fragments.append(clause.strip())
    return fragments


def collect(app, query, document_ids, prior_self):
    clauses = _clauses(bare_scope_text(query))
    selected = list(dict.fromkeys(document_ids))[:8]
    documents = [row for key in selected if (row := app.store.get("observed_documents", key))]
    sections, next_self = [], {}
    runtime_clauses, self_clauses = [], []
    for clause in clauses:
        own, _ = requested(clause)
        static = FILE_REF.search(clause) or SOURCE_INTENT.search(clause)
        if (RUNTIME.search(clause) and not ("lineage" in own and not static)
                and (not STATIC_CALL.search(clause) or EXPLICIT_RUNTIME.search(clause))):
            runtime_clauses.append(clause)
        if (not static and own and (PERSON.search(clause) or "lineage" in own)
                and (not RUNTIME.search(clause) or "lineage" in own)):
            self_clauses.append(clause)
    if runtime_clauses:
        for doc in documents:
            observed = app.runtime_evidence.correlate(doc)
            receipt = observed.get("record")
            name = doc["filename"]
            message = f"{name}：{render_correlation(doc, observed)}"
            sections.append(EvidenceSection("ローカルの実行証跡", message, (receipt["id"],) if receipt else ()))
    if self_clauses:
        text = "。".join(self_clauses)
        parts, _ = requested(text)
        if parts:
            state = snapshot(app, text, with_usage=bool(set(parts) & {"usage", "effects"}))
            display, focus = render(parts, state, text, prior_self.get("skill_ids", ()))
            next_self = {"facets": list(parts), "skill_ids": focus, "generation": state.get("generation")}
            sections.append(EvidenceSection("現在の稼働状態", display))
    if any(RELATION.search(clause) for clause in clauses):
        result = app.source_inquiry.explanation(selected)
        if result:
            sections.append(EvidenceSection("観測資料の照合", result))
    return sections, next_self
