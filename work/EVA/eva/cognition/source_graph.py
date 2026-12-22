"""Cross-observation evidence provider. Static import edges are never runtime claims."""
from __future__ import annotations

from pathlib import PurePath

from ..perception.documents import find_document, reference


def observation_bundle(store, files):
    """Resolve explicit file versions and link static imports across the bounded focus."""
    documents, missing = {}, []
    for filename in sorted(set(files), key=str.casefold):
        record, issue = find_document(store, filename)
        if record is not None and record.get("analysis", {}).get("status") == "parsed":
            documents[filename] = record
        else:
            missing.append({"filename": filename, "status": record["status"] if record else "unavailable",
                            "reason": issue or "静的解析の根拠なし"})
    names = {}
    for doc in documents.values():
        if doc["ext"] in {".py", ".pyi"}:
            names.setdefault(PurePath(doc["filename"]).stem.casefold(), []).append(doc)
    edges = []
    for doc in documents.values():
        for imported in doc["analysis"]["imports"]:
            path = imported["module"].lstrip(".")
            # Unqualified import matching is a candidate linkage, not proof of deployment.
            for name in path.split(", "):
                choices = names.get(name.rsplit(".", 1)[-1].casefold(), [])
                if len(choices) == 1 and choices[0]["id"] != doc["id"]:
                    target = choices[0]
                    edges.append({"source": doc["id"], "target": target["id"],
                                  "module": imported["module"], "line": imported["line"],
                                  "status": "static_import_candidate"})
    return {"documents": documents, "missing": missing, "relationships": edges}


def explain_bundle(bundle):
    by_id = {doc["id"]:doc for doc in bundle["documents"].values()}
    lines = ["選択した観測同士を、保存した静的な参照関係で照合しました。"]
    for edge in bundle["relationships"][:8]:
        source, target = by_id[edge["source"]], by_id[edge["target"]]
        lines.append(f"`{source['filename']}` は `{edge['module']}` を参照 "
                     f"{reference(source, edge['line'])}。観測した `{target['filename']}` が対応候補です。")
    if not bundle["relationships"]:
        lines.append("観測断片から相互のインポートは確認できませんでした。")
    if bundle["missing"]:
        lines.append("根拠不足：" + "、".join(f"{r['filename']}（{r['reason']}）" for r in bundle["missing"]))
    lines.append("実行時にどのモジュールが読み込まれたかは未確認です。")
    return "\n".join(lines)
