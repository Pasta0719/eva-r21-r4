from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import secrets
import ssl
import sqlite3
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from ..interest_record import normalize_interest
from ..intelligence.backends import InferenceRequest
from ..kernel import canonical, digest, elapsed, now, uid
from ..laboratory import evaluate_worker
from ..learning.skill_identity import verified_registration
from ..memory import SHARED
from ..memory.genome_scope import legacy_pairing_hold, local_only, public_identity

ROLES = {"observe", "infer", "experiment"}


def _hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Hub:
    def __init__(self, store, workspace):
        self.store, self.workspace = store, workspace
        self.app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
        self.app.websocket("/eva/sync")(self.connect)
        self.server = None
        self.server_task = None

    def register(self, name, roles=()):
        roles = set(roles)
        if not name.strip() or roles - ROLES:
            raise ValueError("端末名や担当機能が無効です")
        with self.store.transaction():
            if legacy_pairing_hold(self.store):
                raise PermissionError("旧ローカル実験の公開範囲を証明できないため端末登録を保留しています")
            if local_only(self.store.genome()):
                # Do not pair devices to a private head or silently revert it.
                raise PermissionError("ローカル認知グラフを含むDNAでは端末を登録できません")
            key, token = uid(), secrets.token_urlsafe(36)
            self.store.put("devices", key, {"id": key, "name": name.strip()[:100], "digest": _hash(token),
                "roles": sorted(roles), "enabled": True, "connected": False, "registered_at": now()})
        return key, token

    def revoke(self, key):
        device = self.store.get("devices", key)
        if device:
            self.store.put("devices", key, {**device, "enabled": False, "connected": False})

    def auth(self, key, secret):
        device = self.store.get("devices", key)
        if len(secret) > 200 or not device or not device["enabled"] or not hmac.compare_digest(device["digest"], _hash(secret)):
            return None
        return device

    def _changes(self, since):
        changes = []
        bytes_used = 0
        # Filter legacy leaked history in SQL *before* limiting a page.
        # Omitted private records carry no cursor/id in any payload.
        for row in self.store.db.execute("""
            SELECT s.* FROM sync_events AS s WHERE s.sequence > ? AND NOT (
              s.table_name IN ('genomes','generation_history','learning_results') AND EXISTS (
                SELECT 1 FROM genomes AS g WHERE
                  g.id IN (s.row_id,CASE WHEN json_valid(s.body)
                            THEN CASE s.table_name WHEN 'generation_history' THEN json_extract(s.body,'$.previous')
                                 WHEN 'learning_results' THEN json_extract(s.body,'$.strategy_policy.genome')
                            END ELSE NULL END,
                            CASE WHEN s.table_name='learning_results' AND json_valid(s.body)
                                 THEN json_extract(s.body,'$.recipe_policy.genome') ELSE NULL END)
                  AND CASE WHEN json_valid(g.body) THEN
                      json_type(g.body,'$._local_experience')='true'
                      OR json_type(g.body,'$.public_cache_prediction_graph') IS NOT NULL
                    ELSE 1 END
              )
              OR s.table_name IN ('experiments','skills') AND EXISTS (
                SELECT 1 FROM evolution_candidates c JOIN genomes g
                  ON g.id=CASE WHEN json_valid(c.body)
                    THEN json_extract(c.body,'$.parent_genome_id') ELSE NULL END
                WHERE CASE WHEN json_valid(g.body) THEN
                    json_type(g.body,'$._local_experience')='true'
                    OR json_type(g.body,'$.public_cache_prediction_graph') IS NOT NULL
                    ELSE 1 END
                  AND EXISTS(SELECT 1 FROM json_each(CASE WHEN json_valid(c.body)
                    THEN json_extract(c.body,'$.experiment_ids') ELSE '[]' END) e
                    WHERE e.value=CASE s.table_name WHEN 'experiments' THEN s.row_id
                         WHEN 'skills' THEN CASE WHEN json_valid(s.body)
                             THEN json_extract(s.body,'$.evaluation_results[0]') ELSE NULL END END)
              )
            ) ORDER BY s.sequence LIMIT 80
        """,(since,)):
            item = dict(row)
            bytes_used += len((item["body"] or "").encode("utf-8"))
            if changes and bytes_used > 500000:
                break
            changes.append(item)
        return changes

    def _sync(self, item):
        since = int(item.get("since", 0))
        anchored = "anchor" in item
        anchor = item.get("anchor")
        revision = item.get("revision", 0)
        if (not 0 <= since <= 2 ** 63 - 1 or type(revision) is not int or not 0 <= revision <= 2 ** 63 - 1
                or (anchor is not None and (type(anchor) is not str or not 1 <= len(anchor) <= 80))
                or (since == 0 and anchor is not None)):
            raise ValueError("同期カーソルが無効です")
        # A backup restore can reuse sequence numbers. Read the anchor,
        # identity and page at the same SQLite view; never hold a write lock.
        db = self.store.db
        local_read = not db.in_transaction
        if local_read:
            db.execute("BEGIN")
        try:
            identity = self.store.identity()
            if legacy_pairing_hold(self.store):
                raise PermissionError("旧ローカル実験の公開範囲を証明できないため同期を保留しています")
            if item.get("eva_id") not in (None, identity["id"]):
                raise ValueError("同期先のEVA識別子が一致しません")
            reset = False
            if anchored and since:
                row = db.execute("SELECT event_id FROM sync_events WHERE sequence=?", (since,)).fetchone()
                reset = not row or row["event_id"] != anchor
            projected = public_identity(self.store, identity)
            packet = {"identity": projected, "changes": self._changes(0 if reset else since)}
            if projected["current_genome"] != identity["current_genome"]:
                packet["genome_projection"] = "last_verified_shared_ancestor"
            # Older peers do not send an anchor; leave their wire shape unchanged.
            if anchored:
                packet["position"] = {"cursor": since, "anchor": anchor, "revision": revision, "reset": reset}
            return packet
        finally:
            if local_read:
                db.rollback()  # SELECT only; end the snapshot on success or error.

    def offer(self, role, payload):
        if role not in {"infer", "experiment"} or len(canonical(payload).encode()) > 300000:
            raise ValueError("分散処理要求が無効です")
        key = uid()
        self.store.put("operational", key, {"kind": "device_job", "role": role, "payload": payload,
                                          "status": "pending", "created_at": now()})
        return key

    def expire(self, key):
        job = self.store.get("operational", key)
        if job and job["status"] in {"pending", "leased"}:
            self.store.put("operational", key, {**job, "status": "expired", "payload": {}})

    async def start(self, host, port, cert, key):
        if self.server_task and not self.server_task.done():
            raise RuntimeError("同期サーバーはすでに稼働中です")
        if not 1 <= port <= 65535:
            raise ValueError("同期ポートが無効です")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        config = uvicorn.Config(self.app, host=host, port=port, ssl_certfile=str(cert), ssl_keyfile=str(key),
                                ws_max_size=2_000_000, log_level="warning", access_log=False)
        self.server = uvicorn.Server(config)
        self.server.install_signal_handlers = lambda: None

        async def serve():
            try:
                await self.server.serve()
            except SystemExit as exc:
                raise RuntimeError(f"同期サーバーを起動できませんでした ({exc.code})") from exc

        self.server_task = asyncio.create_task(serve(), name="eva-sync")
        for _ in range(60):
            if self.server_task.done():
                await self.server_task
                raise RuntimeError("同期サーバーを起動できませんでした")
            if self.server.started:
                return
            await asyncio.sleep(.05)
        await self.close()
        raise TimeoutError("同期サーバーの起動待ちがタイムアウトしました")

    async def connect(self, ws: WebSocket):
        key = ws.headers.get("x-eva-device", "")
        authorization = ws.headers.get("authorization", "")
        secret = authorization[7:] if authorization.startswith("Bearer ") else ""
        if ws.url.scheme not in {"wss", "https"} or not self.auth(key, secret):
            await ws.close(code=1008)
            return
        await ws.accept()
        connection = uid()
        try:
            while True:
                item = await asyncio.wait_for(ws.receive_json(), timeout=70)
                device = self.auth(key, secret)
                if not device:
                    await ws.close(code=1008)
                    break
                self.store.put("devices", key, {**device, "connected": True, "session": connection, "last_seen": now()})
                try:
                    response = self.command(key, device, item)
                except (ValueError, PermissionError, TypeError, KeyError) as exc:
                    response = {"error": str(exc)}
                await ws.send_json(response)
        except (WebSocketDisconnect, TimeoutError, ValueError, RuntimeError):
            pass
        finally:
            device = self.store.get("devices", key)
            if device and device.get("session") == connection:
                self.store.put("devices", key, {**device, "connected": False})

    def command(self, key, device, item):
        match item["op"]:
            case "sync":
                return self._sync(item)
            case "observation":
                if "observe" not in device["roles"]:
                    raise PermissionError("端末に観測の権限がありません")
                event_id = item["event_id"]
                text = item["text"]
                if len(event_id) > 80 or not 1 <= len(text) <= 16000:
                    raise ValueError("観測イベントの長さが無効です")
                prior = self.store.get("operational", "device_rate:" + key, {})
                stable_key = _hash(f"observation:{key}:{event_id}")
                if self.store.get("events", stable_key):
                    return {"ack": stable_key}
                if prior and elapsed(prior["at"]) < 1:
                    raise ValueError("観測間隔の上限")
                self.workspace.observe(text, f"device:{key}", metadata={"device_id": key}, key=stable_key)
                self.store.put("operational", "device_rate:" + key, {"at": now()})
                return {"ack": stable_key}
            case "job":
                for job_id, job in self.store.rows("operational", 80, kind="device_job"):
                    if job["role"] not in device["roles"]:
                        continue
                    stale = job["status"] == "leased" and elapsed(job.get("leased_at")) > 150
                    if job["status"] == "pending" or stale:
                        self.store.put("operational", job_id, {**job, "status": "leased", "device": key, "leased_at": now()})
                        return {"job": job_id, "role": job["role"], "payload": job["payload"]}
                return {"job": None}
            case "job_result":
                job = self.store.get("operational", item["id"])
                if not job or job.get("device") != key or job.get("role") not in device["roles"]:
                    raise PermissionError("この端末の計算要求が見つかりません")
                if job["status"] in {"complete", "expired"}:
                    return {"ack": item["id"], "expired": job["status"] == "expired"}
                if job["status"] != "leased" or len(canonical(item["result"]).encode()) > 500000:
                    raise ValueError("計算結果が無効です")
                self.store.put("operational", item["id"], {**job, "status": "complete",
                    "result": item["result"], "completed_at": now()})
                return {"ack": item["id"]}
            case _:
                raise ValueError("同期操作が無効です")

    async def close(self):
        if self.server and self.server_task and not self.server_task.done():
            self.server.should_exit = True
            try:
                await asyncio.wait_for(asyncio.shield(self.server_task), 4)
            except TimeoutError:
                self.server.force_exit = True
                self.server_task.cancel()
                await asyncio.gather(self.server_task, return_exceptions=True)


class Replica:
    """Read-only cognitive mirror. It has no authority to form a new identity or commit a generation."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS seen (id TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS records (kind TEXT, id TEXT, body TEXT, PRIMARY KEY (kind,id));
        """)

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def position(self):
        values = dict(self.db.execute("SELECT key,value FROM state WHERE key IN ('cursor','anchor','sync_revision')"))
        return {"since": json.loads(values.get("cursor", "0")),
                "anchor": json.loads(values.get("anchor", "null")),
                "revision": json.loads(values.get("sync_revision", "0"))}

    def records(self, kind, limit=20):
        records = [(key, json.loads(body)) for key, body in self.db.execute(
            "SELECT id,body FROM records WHERE kind=? ORDER BY rowid DESC LIMIT ?", (kind, limit))]
        if kind == "interests":
            return [(key, normalize_interest(key, body)) for key, body in records]
        return records

    def _mirrored_object(self, kind, key):
        row = self.db.execute("SELECT body FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        if row:
            try:
                body = json.loads(row[0])
            except (TypeError, ValueError):
                return {}
            if isinstance(body, dict):
                return body
        return {}

    def _verified_shared_head(self, identity):
        head = identity.get("current_genome")
        if not isinstance(head, str) or not head:
            return {}
        genome = self._mirrored_object("genomes", head)
        generation = genome.get("generation")
        if (genome.get("genome_id") != head or genome.get("eva_id") != identity.get("id")
                or local_only(genome) or type(generation) is not int or generation < 1
                or digest({k: v for k, v in genome.items() if k != "genome_id"}) != head):
            return {}
        # The writer enqueues installed skills, DNA and generation history
        # under one commit. Transport may split them across multiple pages;
        # none of their presence alone makes a complete published generation.
        history = self._mirrored_object("generation_history", head)
        parents = genome.get("parent_genome_ids")
        if (type(history.get("generation")) is not int or history["generation"] != generation
                or history.get("_local_experience") is True or not isinstance(parents, list)
                or (history.get("status") != "born" or parents) and generation == 1
                or (history.get("status") != "adopted" or history.get("previous") not in parents)
                    and generation > 1):
            return {}
        inherited = genome.get("inherited_skill_ids")
        if not isinstance(inherited, list):
            return {}
        for key in inherited:
            if not isinstance(key, str):
                return {}
            skill = self._mirrored_object("skills", key)
            if (skill.get("_local_experience") is True or not isinstance(skill.get("task"), str)
                    or not verified_registration(skill, skill["task"], key)):
                return {}
        return genome

    def snapshot(self):
        # The GUI and CLI read the same mirror view; another SQLite connection
        # may be applying a page or rebuilding a restore at this moment.
        read_scope = not self.db.in_transaction
        if read_scope:
            self.db.execute("BEGIN")
        try:
            identity = self.get("identity", {})
            genome = self._verified_shared_head(identity)
            syncing = self.get("genome_sync")
            if not genome and identity:
                # Covers both old mirrors already saved with a missing target
                # and corrupted/partial provenance. Never display that pointer.
                identity = {**identity, "current_genome": None}
                syncing = syncing or "shared_generation_unavailable"
            output = {"identity": identity, "genome": genome, "cursor": self.get("cursor", 0),
                      "episodes": self.records("episodes", 15), "interests": self.records("interests"),
                      "goals": self.records("goals"), "emotion": dict(self.records("emotion_states")).get("current", {})}
            if genome and self.get("genome_projection") == "last_verified_shared_ancestor":
                output["genome_projection"] = "last_verified_shared_ancestor"
            if syncing:
                output["genome_sync"] = syncing
            return output
        finally:
            if read_scope:
                self.db.rollback()

    def apply(self, payload):
        identity = payload["identity"]
        applied = 0
        with self.db:
            # Bind resets to the exact requested position, even if another
            # peer has already written to this same replica file.
            self.db.execute("BEGIN IMMEDIATE")
            previous = self.get("identity")
            if previous and previous["id"] != identity["id"]:
                raise PermissionError("異なるEVAの認知状態を同期できません")
            current = self.position()
            cursor, anchor, revision = current["since"], current["anchor"], current["revision"]
            rebuilt = False
            if "position" in payload:
                incoming = payload["position"]
                if (type(incoming) is not dict or type(incoming.get("reset")) is not bool
                        or type(incoming.get("cursor")) is not int or "anchor" not in incoming
                        or type(incoming.get("revision")) is not int):
                    raise ValueError("同期応答の位置情報が無効です")
                if (incoming["cursor"] != cursor or incoming["anchor"] != anchor
                        or incoming["revision"] != revision):
                    return 0  # After rebuilding, even a common cursor/anchor can recur.
                if incoming["reset"]:
                    rebuilt = True
                    # Replace only mirror data, not the authenticated identity
                    # or connection settings. Reset, first page and revision
                    # must commit together to invalidate old authenticated pages.
                    if revision >= 2 ** 63 - 1:
                        raise ValueError("同期リビジョンが上限に達しました")
                    revision += 1
                    self.db.execute("DELETE FROM seen")
                    self.db.execute("DELETE FROM records")
                    cursor, anchor = 0, None
            for change in sorted(payload["changes"], key=lambda row: row["sequence"]):
                kind, key, body = change["table_name"], change["row_id"], change["body"]
                if kind not in SHARED or change["sequence"] <= cursor:
                    continue
                if self.db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (change["event_id"],)).rowcount:
                    if body is None:
                        self.db.execute("DELETE FROM records WHERE kind=? AND id=?", (kind, key))
                    else:
                        self.db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?)", (kind, key, body))
                    applied += 1
                cursor, anchor = change["sequence"], change["event_id"]
            projection = payload.get("genome_projection")
            if projection not in (None,"last_verified_shared_ancestor"):
                raise ValueError("同期DNAの表示範囲が無効です")
            syncing = None
            visible = identity
            if not self._verified_shared_head(identity):
                more = bool(payload["changes"])
                syncing = "receiving_shared_generation" if more else "shared_generation_unavailable"
                # Updates resume by cursor, not by the displayed generation.
                # Keep the last verified shared generation while progressing on
                # this history, but never preserve the pre-restore generation
                # after rewind, nor suggest it is current if the advertised
                # generation is still missing at the end of the stream.
                if more and not rebuilt and previous and self._verified_shared_head(previous):
                    visible = previous
                    projection = self.get("genome_projection")
                else:
                    visible = {**identity, "current_genome": None}
                    projection = None
            self.db.executemany("INSERT OR REPLACE INTO state VALUES (?,?)",
                                (("identity", canonical(visible)), ("cursor", canonical(cursor)),
                                 ("genome_sync", canonical(syncing)),
                                 ("genome_projection", canonical(projection)),
                                 ("anchor", canonical(anchor)), ("sync_revision", canonical(revision))))
        return applied

    def close(self):
        self.db.close()


class Peer:
    def __init__(self, replica, url, device, token, ca=None):
        endpoint = urlsplit(url)
        if endpoint.scheme != "wss" or not endpoint.hostname or endpoint.username or endpoint.password or endpoint.fragment:
            raise ValueError("同期先には wss URL が必要です")
        self.replica, self.url = replica, url
        self.headers = {"X-EVA-Device": device, "Authorization": f"Bearer {token}"}
        self.tls = ssl.create_default_context(cafile=ca)

    async def _request(self, ws, item):
        await ws.send(canonical(item))
        response = json.loads(await asyncio.wait_for(ws.recv(), timeout=16))
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def connection(self):
        return websockets.connect(self.url, ssl=self.tls, additional_headers=self.headers, max_size=2_000_000,
                                  open_timeout=10, proxy=None)

    async def observe(self, text, event_id):
        async with self.connection() as ws:
            return await self._request(ws, {"op": "observation", "text": text, "event_id": event_id})

    async def run(self, *, jobs=None, stop=None, once=False, status=None):
        delay = 1
        while not stop or not stop.is_set():
            try:
                async with self.connection() as ws:
                    delay = 1
                    if status:
                        status("接続中")
                    while not stop or not stop.is_set():
                        identity = self.replica.get("identity", {})
                        data = await self._request(ws, {"op": "sync", **self.replica.position(),
                                                        "eva_id": identity.get("id")})
                        count = self.replica.apply(data)
                        if data["changes"]:
                            continue
                        if once:
                            return self.replica.snapshot()
                        if jobs:
                            job = await self._request(ws, {"op": "job"})
                            if job.get("job"):
                                try:
                                    result = await jobs(job["role"], job["payload"])
                                except Exception as exc:
                                    result = {"error": f"{type(exc).__name__}: {exc}"}
                                await self._request(ws, {"op": "job_result", "id": job["job"], "result": result})
                        await asyncio.sleep(2.0 if not count else .1)
            except (OSError, TimeoutError, websockets.WebSocketException) as exc:
                if once:
                    raise
                if status:
                    status(f"再接続待ち: {type(exc).__name__}")
                await asyncio.sleep(delay)
                delay = min(30, delay * 2)


async def serve_job(role, payload, router, scratch):
    if role == "infer":
        request = InferenceRequest(payload["task_type"], payload["messages"], token_budget=768,
                                   timeout=65, local_only=True)
        value, key = await router.generate(request)
        return {"output": value, "model": key}
    if role == "experiment":
        return await evaluate_worker(payload["programs"], payload["inputs"], payload.get("skills", {}), scratch)
    raise PermissionError("認識できない分散処理です")
