"""PC operation from dialogue: the owner asks, EVA touches the PC.

The broker's capabilities used to be reachable only from the
autonomous session menu, where the only useful ones are search and
fetch.  Opening a file, launching an app, writing a memo, or using
the clipboard are useful while talking with the owner, so the same
typed requests are planned here: a broad deterministic gate decides
whether a turn might be a PC request at all, EVA's model then names
the capability and fields (or none), and the host broker alone
executes.  The result is read back -- a written file is verified on
disk, clipboard text is compared, listings and file contents return
in the reply -- so the turn ends with what actually happened, not a
claim.  No per-item approval is added; credential/login territory
and root-principle rewrite still stop inside the broker.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from .. import pc_operation
from ..intelligence.backends import InferenceRequest

# Capabilities offered from dialogue.  Search/fetch stay with the
# investigation route; delete/external-write/purchase remain
# session-menu choices and are not newly exposed here.
DIALOGUE_CAPABILITIES = (
    "pc.open_url", "pc.reveal_path", "pc.open_file_readonly",
    "pc.launch_app", "pc.list_apps", "pc.clipboard_write",
    "pc.clipboard_read", "pc.read_file", "pc.list_dir",
    "pc.create_file", "pc.write_file",
)

# Broad gate, not a phrasing list: a turn that mentions the PC, a
# file/folder/app/memo/clipboard, or carries a path/URL, together
# with a request shape, goes to the model planner, which decides
# the actual operation (or none) in its own words.  Ordinary chat
# never pays the extra inference.
_PC_NOUN = re.compile(
    r"PC|パソコン|コンピュータ|画面|アプリ|ソフト|フォルダ|ファイル|"
    r"メモ|クリップボード|デスクトップ|ダウンロード|ドキュメント|"
    r"電卓|メモ帳|ブラウザ|エクスプローラー|一覧|中身|場所|"
    r"https?://|[A-Za-z]:[\\/]|[\w\-.]+\.(?:txt|md|csv|json|pdf|png|jpe?g|"
    r"xlsx?|docx?|pptx?|zip|exe|log)\b", re.I)
_PC_VERB = re.compile(
    r"開い|開け|起動|立ち上げ|立ちあげ|出して|表示|見せて|見たい|"
    r"書いて|書き|保存|メモ|コピー|貼|入れて|一覧|読んで|読み|"
    r"教えて|あるか|何が|どこ")
_REQUEST_SHAPE = re.compile(
    r"して|ください|お願い|ほしい|欲しい|くれる|くれない|もらえ|"
    r"できる|たい|？|\?|お願いします|"
    r"(?:開いて|見せて|入れて|書いて|出して|読んで|貼って|保存して)"
    r"(?:ほしい|ください|おいて)?[。！!]*$")


# A launch verb with an object is a possible app request whatever
# the app is called (「Steamを開いて」); the planner decides, and
# ordinary chat without a launch/request shape never reaches it.
_LAUNCH_SHAPE = re.compile(
    r"(?:開いて|起動して|立ち上げて|立ちあげて|開け)"
    r"(?:ほしい|ください|おいて|くれる|くれない)?[。！!？?]*$")


def looks_like_pc_request(text: str, app_names=()) -> bool:
    text = text or ""
    if not (_PC_VERB.search(text) and _REQUEST_SHAPE.search(text)):
        return False
    if _PC_NOUN.search(text) or _LAUNCH_SHAPE.search(text.strip()):
        return True
    folded = text.casefold()
    return any(name and len(name) >= 2
               and name.casefold() in folded for name in app_names)


def _broker(app):
    broker = getattr(app, "pc_operation", None)
    if broker is None:
        return None
    settings = getattr(app, "settings", {}) or {}
    if settings.get("pc_operation_enabled") is False:
        return None
    if not broker.available_capabilities():
        return None
    return broker


def _schema(capabilities):
    def string(limit):
        return {"type": "string", "maxLength": limit}
    return {"type": "object", "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {"enum": ["none", "pc_operate"]},
                "pc_request": {
                    "type": "object", "additionalProperties": False,
                    "required": ["capability"],
                    "properties": {
                        "capability": {"enum": list(capabilities)},
                        "query": string(500),
                        "url": string(2000), "path": string(1000),
                        "app": string(500),
                        "args": {"type": "array", "maxItems": 20,
                                 "items": string(1000)},
                        "text": string(20000), "name": string(1000),
                        "content": string(20000),
                        "offset": {"type": "integer", "minimum": 0},
                        "max_chars": {"type": "integer", "minimum": 1},
                    }}}}


async def _plan(app, text, turn, trace, broker, capabilities):
    """EVA's model names the operation, or none.  Failure = no route."""
    from .dialogue_recall import recent
    packet = {
        "発話": text,
        "直近の会話": recent(app.store, turn),
        "pc_operation": {
            "capabilities": list(capabilities),
            # Every installed app is launchable; the packet carries
            # the ones matching this utterance plus the total, not
            # the whole catalogue.
            "apps_total": len(broker.app_catalog()),
            "apps": [entry["name"]
                     for entry in broker.app_candidates(text)],
            "relative_base": broker.relative_base(),
            "candidates": broker.exploration_candidates(
                query=text, owner_requested=True),
        },
    }
    request = InferenceRequest("chat", [
        {"role": "system", "content": (
            "あなたはEVAです。相手の発話がPC操作の頼みごとかを判定し、"
            "そうなら実行する操作をpc_requestに書きます。答えの文章は"
            "書かないでください。"
            "pc.open_file_readonly(path): ファイルを既定アプリで開く。"
            "pc.reveal_path(path): ファイルの場所を表示する。"
            "pc.launch_app(app,args): アプリを起動する。インストール"
            "済みアプリは全部起動できる。appsは発話に合う候補で、"
            "無くてもアプリ名・コマンド名・パスをそのままappに"
            "書けばホスト側が全カタログから解決する。"
            "pc.list_apps(offset,query): 起動できるアプリ全一覧。"
            "pc.create_file(name,content)/pc.write_file(name,content): "
            "メモやファイルを書く（裸の名前は出力フォルダ）。"
            "pc.clipboard_write(text): クリップボードへ入れる。"
            "pc.clipboard_read: クリップボードを読む。"
            "pc.list_dir(path): フォルダの中身を一覧する（path空で"
            "よく使う場所の一覧）。"
            "pc.read_file(path): ファイル本文を読む。"
            "pc.open_url(url): URLを画面に開く。"
            "相対パスはrelative_base基準、絶対パスも可。candidatesは"
            "開けそうなファイル・アプリ・場所の候補で、発話に合えば"
            "そのpc_requestをそのまま使えます。"
            "直近の会話は対象の手がかりにだけ使います。発話に無い"
            "ファイル名や内容を作らないでください。メモ書きの"
            "contentは発話や会話にある内容だけです。"
            "PC操作の頼みごとでない、対象が特定できない、調べ物の"
            "質問の時はaction=noneにします。"
            "パスワード突破・ログイン・認証情報の使用はしません。")},
        {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
    ], response_schema=_schema(capabilities),
       request_id=turn + ":dialogue-pc-plan",
       priority=0, local_only=True, token_budget=700, timeout=30,
       diagnostics=[], retry_length=False, retry_schema=False)
    try:
        async with asyncio.timeout(35):
            result, _model = await app.router.generate(request)
    except Exception as error:
        trace.stage("reasoning", "dialogue_pc_plan_failed",
                    error_type=type(error).__name__)
        return None
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            return None
    if not isinstance(result, dict) or result.get("action") != "pc_operate":
        return None
    request_fields = result.get("pc_request")
    if not isinstance(request_fields, dict):
        return None
    if request_fields.get("capability") not in capabilities:
        return None
    return request_fields


def _read_back(broker, capability, fields, receipt):
    """Verify what actually happened; returns a short factual note."""
    try:
        if capability in {"pc.create_file", "pc.write_file"} \
                and receipt.status == "done":
            path = Path(receipt.detail)
            if path.is_file():
                return f"ファイルができていることを確認しました（{path.stat().st_size}バイト）。"
            return "書き込み先にファイルが確認できませんでした。"
        if capability == "pc.clipboard_write" and receipt.status == "done":
            current = broker.execute(
                "pc.clipboard_read", pc_operation.ClipboardReadRequest())
            expected = fields.get("text") or ""
            if current.status == "done" and current.content == expected[:len(current.content or "")] \
                    and len(expected) <= pc_operation.MAX_READ_CHARS:
                return "クリップボードに入っていることを読み戻して確認しました。"
            return "クリップボードへ入れました（読み戻しでは全文を確認できませんでした）。"
        if capability == "pc.launch_app" and receipt.status == "presented":
            argv = " ".join(getattr(receipt, "argv", ()) or ())
            return f"起動を指示しました（{argv or receipt.detail}）。" \
                if argv else "起動を指示しました。"
        if capability in {"pc.open_file_readonly", "pc.reveal_path",
                          "pc.open_url"} and receipt.status == "presented":
            return f"画面に開きました（{receipt.detail or receipt.url}）。"
    except Exception:
        return ""
    return ""


def _reply(capability, fields, receipt, read_back):
    if receipt.status in {"done", "presented"}:
        head = {
            "pc.open_file_readonly": "ファイルを開きました。",
            "pc.reveal_path": "場所を表示しました。",
            "pc.launch_app": "アプリを起動しました。",
            "pc.list_apps": "起動できるアプリの一覧です。",
            "pc.create_file": "メモを書きました。",
            "pc.write_file": "ファイルを書きました。",
            "pc.clipboard_write": "クリップボードに入れました。",
            "pc.clipboard_read": "クリップボードの中身です。",
            "pc.list_dir": "フォルダの中身です。",
            "pc.read_file": "ファイルの中身です。",
            "pc.open_url": "URLを開きました。",
        }.get(capability, "PC操作をしました。")
        parts = [head]
        if read_back:
            parts.append(read_back)
        elif receipt.detail and capability not in {
                "pc.list_dir", "pc.read_file", "pc.clipboard_read"}:
            parts.append(f"（{receipt.detail}）")
        content = (getattr(receipt, "content", "") or "").strip()
        if content:
            cap = 4000 if capability == "pc.list_apps" else 1500
            parts.append(content[:cap]
                         + ("…" if len(content) > cap else ""))
        return "\n".join(parts)
    reason = receipt.reason or receipt.status
    if "credential" in reason or "login" in reason:
        return ("その操作は、パスワードやログインに関わる場所のため"
                "止めました。")
    detail = receipt.detail or getattr(receipt, "error", "") or ""
    return (f"PC操作はできませんでした（{reason}"
            + (f": {detail}" if detail else "") + "）。")


async def respond(app, bundle, turn, trace):
    """One dialogue PC operation, or None to keep the ordinary routes."""
    if getattr(app, "daily", None) is None:
        return None
    # Evidence-scoped turns keep their routes; an explicit PC request
    # in ordinary dialogue is the only thing claimed here.
    if bundle.public_research_status:
        return None
    if set(bundle.scopes) - {"document"}:
        return None
    text = bundle.query or ""
    if not looks_like_pc_request(text):
        # An app name EVA has never been told as a noun still counts:
        # check the catalogue names before giving up on the turn.
        broker = _broker(app)
        if broker is None or not looks_like_pc_request(
                text, broker.launchable_apps()):
            return None
    else:
        broker = _broker(app)
        if broker is None:
            return None
    capabilities = tuple(c for c in DIALOGUE_CAPABILITIES
                         if c in broker.available_capabilities())
    if not capabilities:
        return None
    fields = await _plan(app, text, turn, trace, broker, capabilities)
    if fields is None:
        return None
    capability = fields["capability"]
    from .session import _pc_typed_request
    typed = _pc_typed_request(capability, fields, autonomous=False)
    if typed is None:
        return None
    # Human-style learning ledger (stage 1): seal the planned action
    # BEFORE executing it, then attach the read-back as the
    # mechanically confirmed fact.  Unexposed at seal time, so these
    # scenes can enter a certification batch for a claim fixed
    # earlier.  Ledger failure must not block the operation.
    scene_id = None
    try:
        from .. import human_learning
        from ..kernel import now as _now
        scene_id = human_learning.record_scene(
            app.store, f"pc_operation:{capability}",
            {"request": text[:500], "capability": capability},
            {"capability": capability,
             "fields": {k: str(v)[:200] for k, v in fields.items()
                        if k != "capability"}},
            bundle_id=f"pc_operation:{turn}")
    except Exception:
        scene_id = None
    receipt = await asyncio.to_thread(broker.execute, capability, typed)
    read_back = await asyncio.to_thread(
        _read_back, broker, capability, fields, receipt)
    if scene_id is not None:
        try:
            from .. import human_learning
            from ..kernel import now as _now
            confirmed = bool(read_back) and (
                "確認しました" in read_back
                or "読み戻して確認" in read_back)
            human_learning.record_outcome(
                app.store, scene_id,
                {"status": receipt.status, "reason": receipt.reason,
                 "read_back": read_back},
                1 if confirmed else 4, _now(),
                f"pc_operation:{capability}")
        except Exception:
            pass
    trace.stage("action", "dialogue_pc_operation",
                capability=capability, status=receipt.status,
                reason=receipt.reason)
    bundle.provenance["pc_operation"] = {
        "capability": capability, "status": receipt.status,
        "reason": receipt.reason, "detail": receipt.detail}
    try:
        app.store.put("operational", "pc_operation_last",
                      {"text": f"{capability}: {receipt.status}",
                       "detail": receipt.detail})
    except Exception:
        pass
    return _reply(capability, fields, receipt, read_back), \
        "dialogue_pc_operation"
