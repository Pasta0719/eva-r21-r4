"""Local evidence from explicitly selected or permission-guarded text files.

Stored bytes are never imported, executed, synchronized, or used as tool instructions.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import stat
import tokenize
import tomllib
from collections import Counter
from pathlib import Path

from ..kernel import canonical, now
from ..memory import MONITOR_PERMISSION_EPOCH
from .file_access import INDEX_ORIGIN, ReadDenied, indexed_authority
from .example_manifest import LABELLED_LIMIT, PRIVATE_SPLITS, evaluation_split

TEXT_EXT = frozenset((".txt", ".md", ".log", ".csv", ".tsv", ".py", ".pyi", ".json", ".jsonl",
                      ".toml", ".yaml", ".yml", ".ini", ".cfg", ".xml", ".sql", ".js", ".ts",
                      ".html", ".css", ".sh", ".ps1", ".java", ".rs", ".go", ".c", ".h", ".cpp"))
TEXT_LIMIT = 8 * 1024 * 1024
CHUNK = 2400
PACKAGE = Path(__file__).resolve().parents[1]
STATE_LABELS = {"waiting": "観測待ち", "reading": "読み取り中", "read": "読み取り完了",
                "processing": "認知処理中", "complete": "処理完了", "failed": "失敗"}
TERMINAL = {"complete", "failed"}
FILE_REF = re.compile(r"(?<![\w.])([A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:"
                      + "|".join(sorted(s[1:] for s in TEXT_EXT)) + r"))(?![A-Za-z0-9_.-])", re.I | re.ASCII)
SOURCE_INTENT = re.compile(r"ソース(?:コード)?|プログラム|コード|ファイル|スクリプト|実装|関数|クラス|モジュール|構造|中身|\bsource\b|\bfunction\b|\bmodule\b", re.I)
OBS_REF = re.compile(r"観測|読み込|読んだ|取り込|選んだ|アップロード|確認した|見せた|\bobserved\b|\bloaded\b", re.I)
FOLLOW = re.compile(r"^(?:それ|その|そっち|そちら|ここ|この|こっち|こちら|さっき|先ほど|残り|続き|じゃあ|では)|それぞれ|\b(it|that|those)\b", re.I)
TARGET = re.compile(r"`([A-Za-z_]\w*)`|\b([A-Za-z_][A-Za-z0-9_]{1,})\b", re.ASCII)
LINE = re.compile(r"(?:\bL(\d+)|(?<!\d)(\d+)\s*行目|\bline\s+(\d+))", re.I)
STOP = {"the", "what", "how", "does", "and", "this", "that", "you", "your", "return",
        "source", "function", "class", "eva", "why", "when", "which", "where", "did"}


def display_name(value):
    return "".join(c for c in value if c.isprintable())[:180] or "ファイル"


def read_text(path):
    with path.open("rb") as stream:
        fd = stream.fileno()
        import os
        first = os.fstat(fd)
        if not stat.S_ISREG(first.st_mode) or first.st_size > TEXT_LIMIT:
            raise ValueError("テキストは通常ファイルのみ対応（最大8 MiB、切り捨てなし）")
        raw = stream.read(TEXT_LIMIT + 1)
        after = os.fstat(fd)
    if (len(raw) > TEXT_LIMIT or first.st_size != len(raw)
            or (first.st_size, first.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
        raise ValueError("読み取り中にファイルが変更されました。保存して観測し直してください")
    return decode_text(path, raw)


def decode_text(path, raw):
    """Decode checked bytes without re-opening their path."""
    if len(raw) > TEXT_LIMIT:
        raise ValueError("テキストは最大8 MiBです")
    encodings = ["utf-8-sig", "cp932"]
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        encodings = ["utf-32"]
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]
    elif path.suffix.casefold() in {".py", ".pyi"}:
        try:
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            encodings = [encoding]
        except (SyntaxError, LookupError) as exc:
            raise ValueError("Pythonの文字コードを判定できませんでした") from exc
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
            break
        except (UnicodeError, LookupError):
            pass
    else:
        raise ValueError("文字コードに対応していません（UTF-8等で保存してください）")
    if not text.strip() or "\x00" in text or any(0xD800 <= ord(c) <= 0xDFFF for c in text):
        raise ValueError("空ファイルまたはテキストとして読み取れない内容です")
    installed = path.relative_to(PACKAGE.parent).as_posix() if path.is_relative_to(PACKAGE) else None
    # A reversible presentation of uniform Windows text. Mixed delimiters
    # and other file types retain their original offsets and content.
    newline={}
    if path.suffix.casefold()==".txt" and "\r\n" in text:
        rest=text.replace("\r\n","")
        if "\r" not in rest and "\n" not in rest:
            newline={"source_line_ending":"CRLF","source_characters":len(text)}
            text=text.replace("\r\n","\n")
    return text, {**newline,"byte_count": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                  "characters": len(text), "encoding": encoding, "ext": path.suffix.casefold(),
                  "installed_relative": installed,
                  "origin": hashlib.sha256(str(path).encode("utf-8", errors="surrogatepass")).hexdigest()}


def split_chunks(text):
    start, line, n = 0, 1, 0
    while start < len(text):
        stop = min(start + CHUNK, len(text))
        if stop < len(text):
            cut = text.rfind("\n", start, stop)
            if cut >= start + CHUNK // 2:
                stop = cut + 1
            elif text[stop - 1:stop + 1] == "\r\n":
                stop -= 1
        chunk = text[start:stop]
        last = line + len(re.findall(r"\r\n|\r|\n", chunk))
        end_line = last - int(chunk.endswith(("\r", "\n")))
        yield n, {"start": start, "end": stop, "first_line": line, "last_line": end_line, "text": chunk}
        start, line, n = stop, last, n + 1


def update_status(store, key, status, **extra):
    prior = store.get("observed_documents", key, {})
    record = {**prior, **extra, "status": status,
              "stages": {**prior.get("stages", {}), status: now()}}
    store.put("observed_documents", key, record)
    return record


def save_chunks(store, key, text):
    count = 0
    def rows():
        nonlocal count
        for i, chunk in split_chunks(text):
            count += 1
            yield f"{key}:{i:08d}", chunk
    # Through Store.put_many so every chunk passes the work ledger;
    # a direct INSERT would show up as a ledger hash mismatch.
    store.put_many("document_chunks", rows())
    return count


def chunks(store, record):
    prefix = record.get("content_owner") or record["id"]
    rows = store.db.execute("SELECT id, body FROM document_chunks WHERE id BETWEEN ? AND ? ORDER BY id",
                            (prefix + ":00000000", prefix + ":99999999"))
    for i in range(record["chunk_count"]):
        row = rows.fetchone()
        yield json.loads(row["body"]) if row and row["id"] == f"{prefix}:{i:08d}" else None


SOURCE_DENIED = "現在のローカル閲覧設定では、この保存資料を参照できません。"


def require_indexed_scope(store, record):
    """Check the named snapshot's local scope; a duplicate owner is not a grant."""
    return indexed_authority(store,record,package=PACKAGE,sensor_revision_key=MONITOR_PERMISSION_EPOCH)


# No AST, summary, source line, or chunk body in this catalogue. SQLite
# extracts a bounded set of fields; the caller authorizes before body loading.
_CATALOGUE = """
    id, json_extract(body,'$.id') AS saved_id,
    json_extract(body,'$.origin') AS origin, json_extract(body,'$.sha256') AS sha256,
    json_extract(body,'$.installed_relative') AS installed_relative,
    json_extract(body,'$.content_owner') AS content_owner,
    json_extract(body,'$.filename') AS filename, json_extract(body,'$.ext') AS ext,
    json_extract(body,'$.status') AS status, json_extract(body,'$.characters') AS characters,
    json_extract(body,'$.chunk_count') AS chunk_count,
    json_extract(body,'$.analysis.status') AS analysis_status,
    json_extract(body,'$.error') AS error,
    json_extract(body,'$.stages.waiting') AS waiting,
    json_extract(body,'$.stages.reading') AS reading,
    json_extract(body,'$.stages.read') AS read,
    json_extract(body,'$.stages.processing') AS processing,
    json_extract(body,'$.stages.complete') AS complete,
    json_extract(body,'$.stages.failed') AS failed,
    json_type(body,'$.local_read_origin') AS origin_type,
    json_extract(body,'$.local_read_origin') AS origin_json,
    json_type(body,'$.evaluation_manifest') AS manifest_type,
    json_extract(body,'$.evaluation_manifest') AS manifest_json
"""


def indexed_catalogue(store, *, key=None, limit=256):
    if not isinstance(limit,int) or not 1<=limit<=256:
        raise ValueError("invalid_indexed_catalogue_limit")
    where,args=("",(limit,)) if key is None else ("WHERE id=?",(key,1))
    rows=store.db.execute(f"""
        SELECT {_CATALOGUE} FROM observed_documents {where}
        ORDER BY updated DESC,id LIMIT ?
    """,args)
    for raw in rows:
        row=dict(raw)
        if row.pop("saved_id") not in (row["id"],None):
            continue
        for field, prefix in ((INDEX_ORIGIN,"origin"),("evaluation_manifest","manifest")):
            kind,val=row.pop(prefix+"_type"),row.pop(prefix+"_json")
            if kind is not None:
                row[field]=json.loads(val) if kind=="object" else None
        row["stages"]={name:val for name in ("waiting","reading","read","processing","complete","failed")
                       if isinstance((val:=row.pop(name)),str)}
        yield row


def indexed_metadata(store, key):
    return next(indexed_catalogue(store,key=key,limit=1),None) if isinstance(key,str) and key else None


def indexed_stamp(store, record):
    # Do not include analysis, raw text, or a live path in the witness.
    authority=require_indexed_scope(store,record)
    return (authority,canonical({key:record.get(key) for key in
            ("id","origin","sha256","installed_relative","content_owner",INDEX_ORIGIN,
             "ext","encoding","characters","chunk_count","manual_selection","cognition_reply_request",
             "evaluation_manifest")}))


def _evaluation_access(store, record):
    """Read-only denial for an independently assessed manifest snapshot.

    New ingestion stamps a validated content role (never an authority to read).
    Old snapshots and aliases are classified from full bounded saved text. Raw
    chunks remain available to mechanical indexing and the explicitly selected
    typed evaluator; forwarding them to model evidence is a separate route.
    """
    if not isinstance(record, dict) or not record.get("id"):
        return None
    try:
        require_indexed_scope(store,record)
    except ReadDenied:
        return "indexed_source_not_permitted"
    role=record.get("evaluation_manifest")
    if (type(role) is dict and type(role.get("version")) is int and role["version"]==1
            and isinstance(role.get("sha256"),str) and len(role["sha256"])==64
            and role["sha256"]==record.get("sha256")
            and type(role.get("split")) is str and role["split"] in PRIVATE_SPLITS):
        return "evaluation_partition"
    chars,count=record.get("characters"),record.get("chunk_count")
    if type(chars) is not int or not 0<chars<=LABELLED_LIMIT or type(count) is not int or not 0<count<=32:
        return None
    # Within the bounded size, a snapshot with missing fragments cannot yield
    # any raw evidence. This includes copies of an old unlabelled manifest.
    cursor=0
    content=[]
    try:
        for part in chunks(store,record):
            text=part.get("text") if type(part) is dict else None
            if (type(text) is not str or part.get("start")!=cursor or
                    part.get("end")!=cursor+len(text)):
                return "unavailable_original"
            cursor+=len(text)
            if cursor>LABELLED_LIMIT:
                return "unavailable_original"
            content.append(text)
        if cursor!=chars:
            return "unavailable_original"
        return "evaluation_partition" if evaluation_split("".join(content)) in PRIVATE_SPLITS else None
    except (KeyError, ValueError, TypeError, OverflowError):
        return "unavailable_original"


def evaluation_only(store, record):
    """True if document bytes cannot be projected into general cognition."""
    return _evaluation_access(store,record) is not None


def _document_refs_fence(store, refs, *, explicit_partition=False):
    """Deny historical projections bound to a restricted stored document."""
    if isinstance(refs,dict):
        if "ref" in refs:
            refs=refs.get("ref")
        if isinstance(refs,dict):
            refs=(refs,)
    if not isinstance(refs,(tuple,list)):
        return None
    seen=set()
    for ref in refs[:40]:
        key=ref.get("document_id") if isinstance(ref,dict) else ref
        if isinstance(key,str) and key and key not in seen:
            seen.add(key)
            metadata=indexed_metadata(store,key)
            if metadata is None and store.db.execute("SELECT 1 FROM observed_documents WHERE id=?",(key,)).fetchone():
                return "indexed_source_not_permitted"
            cause=_evaluation_access(store,metadata)
            if cause and (not explicit_partition or cause!="unavailable_original"):
                return cause
    return None


def evaluation_refs(store, refs, *, explicit_partition=False):
    return bool(_document_refs_fence(store,refs,explicit_partition=explicit_partition))


def evaluation_provenance(store, provenance):
    """Check explicitly stored observed-document locators, not arbitrary text."""
    if not isinstance(provenance,dict):
        return False
    if evaluation_refs(store, provenance):
        return True
    docs=provenance.get("document_ids")
    if isinstance(docs,list) and evaluation_refs(store,docs):
        return True
    snaps=provenance.get("source_refs")
    return (isinstance(snaps,list) and evaluation_refs(store,[
        ref.get("document_id") or ref.get("id") for ref in snaps[:40] if isinstance(ref,dict)
    ]))


def session_document_fence(store, row):
    """Compatibility fence for previously reasoned sources, not a rewrite.

    New independent evaluation proofs and dataset selection metadata are not
    generic refs. Do not infer lineage for source-free historical prose.
    """
    seed=row.get("seed",{})
    if not isinstance(seed,dict):
        return None

    def protected(refs):
        cause=_document_refs_fence(store,refs,explicit_partition=True)
        return "evaluation_only_manifest" if cause=="evaluation_partition" else cause

    if seed.get("table")=="observed_documents" and isinstance(seed.get("record"),str):
        if cause:=protected([seed["record"]]):
            return cause
    if cause:=protected(row.get("refs")) or protected(seed.get("origin_refs")):
        return cause
    journal=row.get("journal")
    if not isinstance(journal,list):
        return None
    for entry in journal:
        if not isinstance(entry,dict) or entry.get("kind") not in (
                "interpretation","retrieval_assessment","attachment_review","human_notice","human_reply"):
            continue
        for field in ("provenance","attachment","attached_refs"):
            if cause:=protected(entry.get(field)):
                return cause
        extra=entry.get("comparison_sources")
        if isinstance(extra,list):
            for source in extra[:6]:
                if isinstance(source,dict) and (cause:=protected(source.get("provenance"))):
                    return cause
    return None


def evaluation_session(store, row):
    return bool(session_document_fence(store,row))


def recover_jobs(store):
    for state in ("waiting", "reading", "processing"):
        for key, record in store.rows("observed_documents", 1000, status=state):
            if state == "processing" and store.get("events", key, {}).get("status") == "pending":
                update_status(store, key, "read")
            elif state != "processing":
                update_status(store, key, "failed", error="観測中に終了しました。再度ファイルを選択してください。")


def identifier(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        dot = []
        while isinstance(node, ast.Attribute) and len(dot) < 10:
            dot.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            dot.append(node.id)
        return ".".join(reversed(dot))
    return ""


def _members(node):
    stack = list(reversed(node.body))
    while stack:
        item = stack.pop()
        yield item
        if not isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            stack.extend(reversed(list(ast.iter_child_nodes(item))))


def analyze(text, ext):
    result = {"status": "text_indexed", "language": ext.lstrip("."), "symbols": [], "imports": [], "fields": []}
    if ext in {".py", ".pyi", ".txt"}:
        if ext == ".txt" and not re.search(r"^\s*(?:from\s+\S+\s+import|import\s+\S|(?:async\s+)?def\s+\w+\s*\(|class\s+\w+)", text, re.M):
            return result
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            if ext != ".txt":
                result.update(language="python", status="parse_failed")
            return result
        result.update(status="parsed", language="python")
        queue = [(item, "") for item in reversed(tree.body)]
        while queue:
            node, owner = queue.pop()
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                source = (("." * node.level + (node.module or "")) if isinstance(node, ast.ImportFrom) else "")
                result["imports"].append({"module": source or ", ".join(it.name for it in node.names),
                                          "line": node.lineno,
                                          "names": [alias.name for alias in node.names]
                                          if isinstance(node, ast.ImportFrom) and node.module else []})
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualified = f"{owner}.{node.name}" if owner else node.name
                record = {"name": qualified, "kind": ("class" if isinstance(node, ast.ClassDef) else
                          "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"),
                          "first": node.lineno, "last": node.end_lineno or node.lineno}
                if isinstance(node, ast.ClassDef):
                    record["bases"] = [name for n in node.bases if (name := identifier(n))]
                else:
                    record["args"] = [a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]]
                    record["calls"] = list(dict.fromkeys(
                        (name, n.lineno) for n in _members(node)
                        if isinstance(n, ast.Call) and (name := identifier(n.func))))[:256]
                    record["awaits"] = list(dict.fromkeys(
                        (name, n.lineno) for n in _members(node) if isinstance(n, ast.Await)
                        and isinstance(n.value, ast.Call) and (name := identifier(n.value.func))))[:32]
                    record["returns"] = [n.lineno for n in _members(node) if isinstance(n, ast.Return)][:16]
                result["symbols"].append(record)
                owner = qualified
            if isinstance(node, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                queue.extend((item, owner) for item in reversed(list(ast.iter_child_nodes(node)))
                             if isinstance(item, (ast.stmt, ast.ExceptHandler, ast.match_case)))
    elif ext in {".json", ".jsonl", ".toml"}:
        try:
            if ext == ".jsonl":
                count = 0
                for line in io.StringIO(text, newline=None):
                    if line.strip():
                        json.loads(line)
                        count += 1
                result.update(records=count, root="jsonl")
            else:
                value = tomllib.loads(text) if ext == ".toml" else json.loads(text)
                result.update(root=type(value).__name__)
                if isinstance(value, dict):
                    result["fields"] = [{"name": k[:120], "type": type(v).__name__}
                                        for k, v in value.items()][:128]
                    result["field_count"] = len(value)
                if isinstance(value, list):
                    result["records"] = len(value)
            result["status"] = "parsed"
        except (ValueError, TypeError, RecursionError, OverflowError):
            result["status"] = "parse_failed"
    return result


def targets(query):
    without = FILE_REF.sub("", query)
    return {a or b for a, b in TARGET.findall(without) if (a or b).casefold() not in STOP}


def symbols_for(query, info):
    target = {name.casefold() for name in targets(query)}
    return [x for x in info.get("symbols", [])
            if x["name"].casefold() in target or x["name"].rsplit(".", 1)[-1].casefold() in target]


QUOTED_SCOPE = re.compile(r'「([^」]*)」|『([^』]*)』|｢([^｣]*)｣|"([^"\n]*)"')
REJECT_SUFFIX = r"[\s`」』）)]*(?:ではなく|じゃなく|は聞いていない|は不要|は省)"


def bare_scope_text(query):
    """Quoted prose is not a live request; quoted identifiers may still be referents."""
    def mask(match):
        inside = next(value for value in match.groups() if value is not None).strip()
        if FILE_REF.fullmatch(inside) or re.fullmatch(r"[^\s。！？]{1,120}\.[A-Za-z0-9]{1,8}", inside):
            return inside
        return " " * len(match.group(0))
    return QUOTED_SCOPE.sub(mask, query)


def _explicit_refs(query, known_names=()):
    clean = bare_scope_text(query)
    raw = FILE_REF.findall(clean)
    known = {name for name in known_names if not name.isascii() and name.casefold() in clean.casefold()}
    raw = [name for name in raw if not any(full.casefold().endswith(name.casefold()) for full in known)]
    raw += sorted(known, key=str.casefold)
    excluded = {name.casefold() for name in raw if re.search(re.escape(name) + REJECT_SUFFIX, clean, re.I)}
    return raw, excluded


def positive_file_refs(query, store):
    rows = store.db.execute("""
        SELECT json_extract(body, '$.filename') FROM observed_documents
        ORDER BY updated DESC LIMIT 256
    """)
    raw, excluded = _explicit_refs(query, (row[0] for row in rows if isinstance(row[0], str)))
    return [name for name in raw if name.casefold() not in excluded]


def find_document(store, query, focus=None, *, metadata_first=False):
    query = bare_scope_text(query)
    catalogue=(indexed_catalogue(store) if metadata_first else
               (r for _,r in store.rows("observed_documents",256)))
    records = sorted((r for r in catalogue if isinstance(r.get("filename"),str) and r.get("ext") in TEXT_EXT),
                     key=lambda r: r["stages"].get("waiting", ""), reverse=True)

    def body(row):
        if not metadata_first or row is None:
            return row
        # Called only after evaluation/access check on the metadata snapshot.
        # Batch consumers hold a store transaction across check and use.
        require_indexed_scope(store,row)
        result=store.get("observed_documents",row["id"])
        if isinstance(result,dict) and result.get("id")==row["id"] and result.get("sha256")==row["sha256"]:
            return result
        return None
    raw, rejected = _explicit_refs(query, (r["filename"] for r in records))
    files = {name.casefold() for name in raw} - rejected
    if files:
        choices = [r for r in records if r["filename"].casefold() in files]
        missing = set(files) - {r["filename"].casefold() for r in choices}
        access={_evaluation_access(store,r) for r in choices}
        if "indexed_source_not_permitted" in access:
            return None, SOURCE_DENIED
        if "evaluation_partition" in access:
            return None, "指定された資料は独立評価・再生専用です。一般の対話には本文を渡しません。"
        if "unavailable_original" in access:
            return None, "指定された資料は保存断片の照合に失敗しました。必要なら再観測してください。"
        if missing:
            return None, "未観測のファイル：" + "、".join(sorted(missing))
        if len({(r["filename"].casefold(), r.get("origin", r["id"])) for r in choices
                if r.get("origin")}) > 1 and len(files) == 1:
            # If all copies of the same name are byte-identical the evidence is unambiguous.
            if len({r.get("sha256") for r in choices if r.get("sha256")}) > 1:
                return None, "同名で内容の異なる観測があります。ファイル名を区別して観測してください。"
        if len(files) > 1:
            return None, "どのファイルを軸に説明するか、まず1つ指定してください。"
        return body(choices[0]), None
    if not rejected and focus and FOLLOW.search(query) and not re.search(r"世代|DNA|ゲノム|系譜|報酬推定|現在の目的", query, re.I):
        if row := (indexed_metadata(store,focus) if metadata_first else store.get("observed_documents",focus)):
            if (access:=_evaluation_access(store,row)) is not None:
                reason=(SOURCE_DENIED if access=="indexed_source_not_permitted" else
                        "前の資料は独立評価・再生専用です。" if access=="evaluation_partition"
                        else "前の資料は保存断片の照合に失敗しました。")
                return None,reason
            return body(row),None
    if SOURCE_INTENT.search(query) or any("_" in k for k in targets(query)):
        matches = [found for r in records if r["filename"].casefold() not in rejected
                   and not evaluation_only(store,r) and (found:=body(r)) and symbols_for(query,found.get("analysis", {}))]
        if matches:
            if len({(r["filename"],r.get("origin")) for r in matches}) == 1:
                return matches[0], None
            return None, "同じ識別子を含むファイルが複数あります。ファイル名を指定してください。"
    wants_document = OBS_REF.search(query) and (SOURCE_INTENT.search(query) or FOLLOW.search(query))
    if wants_document and not rejected:
        visible=next((r for r in records if not evaluation_only(store,r)),None)
        return (body(visible),None) if visible else (None,"一般の対話に参照できるテキストの観測はありません。")
    return None, None


def _japanese_terms(text):
    return {part[i:i+2] for part in re.findall(r"[ぁ-んァ-ヶ一-龯]{2,}",text)
            for i in range(len(part)-1)} - {"です","ます","した","って","して","こと","てい","いる","どの","つい","いて","にあ","から"}


def evidence(store, record, query, limit=4):
    if evaluation_only(store,record):
        return [],[]
    meaning = _japanese_terms(query[:3000])
    wanted = {s.casefold() for s in targets(query)}
    symbol_rows = symbols_for(query, record.get("analysis", {}))
    desired_lines = {int(next(a for a in m if a)) for m in LINE.findall(query) if len(next(a for a in m if a)) < 10}
    symbol_lines = {x["first"] for x in symbol_rows}
    early, last = [], None
    for i, row in enumerate(chunks(store, record)):
        if row is None:
            raise ValueError("観測断片が不足しています。ファイルを再観測してください。")
        text = row["text"]
        words = Counter(w.casefold() for w in re.findall(r"[A-Za-z_]\w*", text, re.ASCII))
        lo, hi = row["first_line"], row["last_line"]
        score = (1000 * sum(lo <= n <= hi for n in desired_lines)
                 + 100 * sum(lo <= n <= hi for n in symbol_lines)
                 + 7 * sum(lo <= n <= hi for s in symbol_rows for n in s.get("returns", []))
                 + sum(min(words[w], 4) for w in wanted)
                 + min(28,len(meaning&_japanese_terms(text))))
        item = (score, -i, {**row, "id": f"C{i + 1}"})
        early.append(item)
        early.sort(key=lambda row: (row[0], row[1]), reverse=True)
        if len(early) > limit:
            early.pop()
        last = item
    if early and not any(item[0] for item in early) and len(early) == limit and last not in early:
        early[-1] = last
    return [row for _, _, row in early], symbol_rows


def reference(record, a, b=None):
    return f"[{record['filename']}:{a}" + (f"–{b}" if b and b != a else "") + "]"


def excerpt(row, query, limit=950):
    """Center the copied evidence around requested lines or code identifiers."""
    text = row["text"]
    matches = [next(a for a in values if a) for values in LINE.findall(query)]
    local_lines = list(re.finditer(r"\r\n|\r|\n", text))
    offset = None
    for line in matches:
        if len(line) > 9:
            continue
        idx = int(line) - row["first_line"]
        if 0 <= idx <= len(local_lines):
            offset = local_lines[idx - 1].end() if idx else 0
            break
    if offset is None:
        patterns = sorted(targets(query), key=lambda value: (-len(value), value))
        for key in patterns:
            found = re.search(r"(?<![A-Za-z0-9_])" + re.escape(key) + r"(?![A-Za-z0-9_])", text, re.I)
            if found:
                offset = found.start()
                break
    if offset is None:
        terms=_japanese_terms(query[:3000])
        start_candidates=[0,*[line.end() for line in local_lines]]
        def hit(start):
            return len(terms & _japanese_terms(text[start:start+limit//2]))
        if terms:
            offset=max(start_candidates,key=hit)
    start = max(0, min((offset or 0) - limit // 4, max(0, len(text) - limit)))
    stop = min(len(text), start + limit)
    # Keep offsets and evidence labels valid even in a chunk that starts mid-line.
    first = row["first_line"] + sum(m.end() <= start for m in local_lines)
    last = first + sum(start < m.end() < stop for m in local_lines)
    return {**row, "text": text[start:stop], "first_line": first, "last_line": last,
            "start": row["start"] + start, "end": row["start"] + stop}


def static_report(record, hits, symbols):
    analysis = record.get("analysis", {})
    filename = record["filename"]
    built_in = record.get("installed_relative")
    source = f"インストール内の `{built_in}` を観測した時点の写し" if built_in else "選択されたファイルの写し（実行中のEVAと同一とは限りません）"
    lines = [f"{filename}：{source}。実行せず、保存した観測に基づいて説明します。"]
    if symbols or analysis.get("symbols"):
        selected=list((symbols or analysis["symbols"])[:10])
        # A thin forwarding method may hide the operation the user asked about.
        # Follow one unambiguous self-call within this same observed class only.
        if symbols:
            extra=[]
            for unit in selected:
                owner,sep,_=unit["name"].rpartition(".")
                if not sep or len(unit.get("calls",[]))>5:continue
                for call,_ in unit.get("awaits",[]):
                    if not call.startswith("self.") or call.count(".")!=1:continue
                    hits_in_class=[member for member in analysis.get("symbols",[])
                                   if member["name"]==owner+call[4:]]
                    if len(hits_in_class)==1 and hits_in_class[0] not in selected+extra:
                        extra.append(hits_in_class[0])
            selected.extend(extra[:max(0,min(2,10-len(selected)))])
        for s in selected:
            args = "(" + ", ".join(s["args"]) + ")" if "args" in s else ""
            seen = set()
            ranked = sorted(s.get("calls", []), key=lambda item: (-len(item[0].split(".")), item[1]))
            names = []
            # Give both call sites and awaited operations representation,
            # rather than hiding every top-level function behind attribute chains.
            import builtins
            direct = [item for item in s.get("calls",[]) if "." not in item[0] and not hasattr(builtins,item[0])]
            ranked.sort(key=lambda item:(item[0].split(".")[0] in {"str","re","json","len","isinstance"},
                                         -len(item[0].split(".")),item[1]))
            for name, n in [*s.get("awaits", []), *direct[:12], *ranked]:
                if name not in seen:
                    seen.add(name)
                    names.append(f"{name} {reference(record, n)}")
            hint = "。呼び出し：" + "、".join(names[:18]) if names else ""
            lines.append(f"{s['kind']} `{s['name']}{args}` {reference(record,s['first'],s['last'])}{hint}")
        if not symbols and analysis.get("imports"):
            lines.append("参照モジュール：" + "、".join(f"{x['module']} {reference(record,x['line'])}"
                                                    for x in analysis["imports"][:8]))
    elif analysis.get("root"):
        fields = "、".join(f"{x['name']}（{x['type']}）" for x in analysis.get("fields", [])[:8])
        lines.append(f"構造：{analysis['root']}" + (f"。項目：{fields}" if fields else "")
                     + (f"。要素数：{analysis['records']}" if "records" in analysis else ""))
    elif analysis.get("status") == "parse_failed":
        lines.append("構文として解析できなかったため、読み取った本文を資料として示します。")
    if hits:
        requested_excerpt = hits[0]
        preview = requested_excerpt["text"].replace("`", "ˋ")
        lines.append(f"関連箇所 {reference(record,requested_excerpt['first_line'],requested_excerpt['last_line'])}：\n"
                     f"```text\n{preview}\n```")
    return "\n".join(lines)
