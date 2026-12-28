from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import networkx as nx
import numpy as np

from ..interest_record import normalize_interest
from ..kernel import PRINCIPLE, CognitiveEvent, canonical, digest, elapsed, now, uid, unit
from ..work_ledger import append_ledger, ensure_ledger

TABLES = frozenset("""
    events episodes concepts relations knowledge_claims embeddings thoughts interests goals skills
    learning_results learning_policies improvement_methods experiments research_sources emotion_states
    personality_states genomes generation_history resource_settings intelligence_backends model_registry
    model_benchmarks devices permissions evolution_candidates archive operational history
    observed_documents document_chunks source_inquiries runtime_receipts dialogue_traces observation_reviews inquiry_threads experience_learning experience_access
""".split())
SHARED = frozenset("""
    events episodes concepts relations knowledge_claims thoughts interests goals skills learning_results
    experiments research_sources emotion_states personality_states genomes generation_history
""".split())


WEB_PERMISSION_EPOCH = "web-permission-epoch"
ARXIV_PERMISSION_EPOCH = "arxiv-permission-epoch"
MONITOR_PERMISSION_NAMES = ("screen", "camera", "microphone", "files")
MONITOR_PERMISSION_EPOCH = "perception-permission-revision"
LOCAL_FILE_PERMISSION = "local-file-read-policy-v1"

# A recovered SQLite snapshot restores experiment evidence, not authority to
# collect, evaluate, or install an old candidate. No cognition imports needed.
TYPED_METHOD_LOCAL_CONTROL = "typed-candidate-method:local-control/1"
METHOD_CUSTODY_RECOVERY_ERA = "typed-method-custody:recovery-era/1"
METHOD_CUSTODIAN_TRUST = "typed-method-custody:local-trust/1"
GRAPH_RESTORE_CONTROLS = (
    "cognitive-graph:control:1",
    "cognitive-graph:forward-control:1",
    "cognitive-graph:local-prediction-control:1",
    TYPED_METHOD_LOCAL_CONTROL,
)


class Store:
    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local_experience = ContextVar('local_experience', default=False)
        # The main connection belongs to this thread.  Backup and
        # checkpoint may run on a worker thread (so a long copy does
        # not freeze the event loop); they open their own connection
        # there instead of touching this one.
        self._owner_thread = threading.get_ident()
        self.recovery_notice = None
        recovered = self._open()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS identity (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), id TEXT NOT NULL,
                born_at TEXT NOT NULL, principle TEXT NOT NULL, current_genome TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS identity_guard BEFORE UPDATE ON identity
                WHEN OLD.id != NEW.id OR OLD.born_at != NEW.born_at OR OLD.principle != NEW.principle
                BEGIN SELECT RAISE(ABORT, 'identity is protected'); END;
            CREATE TRIGGER IF NOT EXISTS identity_no_delete BEFORE DELETE ON identity
                BEGIN SELECT RAISE(ABORT, 'identity is protected'); END;
            CREATE TABLE IF NOT EXISTS sync_events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL,
                table_name TEXT NOT NULL, row_id TEXT NOT NULL, body TEXT, created TEXT NOT NULL
            );
        """)
        for table in sorted(TABLES):
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, body TEXT NOT NULL, updated TEXT NOT NULL)")
            self.db.execute(f"CREATE INDEX IF NOT EXISTS {table}_updated ON {table}(updated)")
        # Common work ledger: every put/delete appends one entry in the
        # same transaction (see eva/work_ledger.py). Existing rows are
        # backfilled once here so no work predates the ledger.
        with self.transaction():
            ensure_ledger(self.db, now())
        self._initialize_genome_pointer_epoch()
        self._initialize()
        if recovered:
            notice = self.recovery_notice or {}
            self.episode("recovery", "整合性検査に失敗したデータベースを検証済みの控えから復旧しました",
                         {"damaged_copy": recovered, "restored": notice.get("restored_from"),
                          "reason": notice.get("reason"), "disabled": notice.get("disabled", [])})
            # Surface WHY things were disabled after recovery (web/sensors/
            # backends/devices need re-permission) instead of leaving the
            # owner to guess from silently-off switches.
            try:
                self.put("operational", "recovery-notice", {**notice, "at": now()})
            except Exception:
                pass

    @property
    def backup_path(self):
        return self.path.with_name(self.path.name + ".backup")

    @staticmethod
    def _verify(connection):
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("EVA データベースの整合性検査に失敗しました")

    def _connect(self):
        connection = sqlite3.connect(self.path, isolation_level=None)
        try:
            self._verify(connection)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA busy_timeout=5000")
            return connection
        except BaseException:
            connection.close()
            raise

    @property
    def _backup_candidates(self):
        return [self.backup_path,
                self.backup_path.with_name(self.backup_path.name + ".1")]

    @staticmethod
    def _logical_damage(connection):
        """Damage quick_check cannot see: missing identity/genome, a
        rewritten principle, or data tables with no identity at all.
        A truly empty fresh database is not damage."""
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "identity" not in tables:
            for table in TABLES & tables:
                if connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    return "identity_table_missing_with_data"
            return None
        row = connection.execute(
            "SELECT id,principle,current_genome FROM identity WHERE singleton=1").fetchone()
        if row is None:
            for table in TABLES & tables:
                if connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    return "identity_missing_with_data"
            return None
        identity_id, principle, genome_id = row[0], row[1], row[2]
        if not identity_id or not genome_id:
            return "identity_incomplete"
        if principle != PRINCIPLE:
            return "principle_mismatch"
        if "genomes" not in tables:
            return "genome_table_missing"
        genome_row = connection.execute(
            "SELECT body FROM genomes WHERE id=?", (genome_id,)).fetchone()
        if genome_row is None:
            return "genome_missing"
        try:
            genome = json.loads(genome_row[0])
            if (not isinstance(genome, dict) or genome.get("genome_id") != genome_id
                    or digest({k: v for k, v in genome.items() if k != "genome_id"}) != genome_id):
                return "genome_integrity"
        except (TypeError, ValueError):
            return "genome_unreadable"
        return None

    def _prune_damaged_copies(self, keep=3):
        """Damaged copies are evidence, not an unbounded archive."""
        try:
            copies = sorted(
                (item for item in self.path.parent.glob(self.path.name + ".damaged-*")
                 if not item.name.endswith(("-wal", "-shm"))),
                key=lambda item: item.stat().st_mtime, reverse=True)
        except OSError:
            return
        for stale in copies[keep:]:
            for suffix in ("", "-wal", "-shm"):
                try:
                    Path(str(stale) + suffix).unlink(missing_ok=True)
                except OSError:
                    pass

    def _open(self):
        marker = self.path.with_name(self.path.name + ".recovery-required")
        candidates = [c for c in self._backup_candidates if c.is_file()]
        # eva.db alone deleted while a backup survives must restore the
        # same individual, never silently birth a new one that then
        # overwrites the old backup.
        primary_missing_with_backup = not self.path.exists() and bool(candidates)
        damage = None
        if not marker.exists() and not primary_missing_with_backup:
            try:
                connection = self._connect()
                damage = self._logical_damage(connection)
                if damage is None:
                    self.db = connection
                    return None
                connection.close()
                if not candidates:
                    raise sqlite3.DatabaseError(
                        f"EVA データベースの論理整合性検査に失敗しました（{damage}）。"
                        "検証済みバックアップがないため復旧できません")
            except sqlite3.DatabaseError as exc:
                if isinstance(exc, sqlite3.OperationalError) and "locked" in str(exc).lower():
                    raise
                if not candidates:
                    raise
                damage = damage or type(exc).__name__
        if not candidates:
            raise sqlite3.DatabaseError("検証済みバックアップがなく、復旧を続行できません")
        if primary_missing_with_backup:
            damage = "primary_missing"
        # Try the newest backup first, then the previous generation: one
        # corrupt latest backup must not make the profile unstartable
        # while .1 is intact.
        errors = []
        for candidate in candidates:
            prefix = self.path.with_name(f"{self.path.name}.damaged-{uid()}")
            with NamedTemporaryFile(dir=self.path.parent, prefix=".eva-verified-recovery-",
                                    suffix=".sqlite", delete=False) as fp:
                staged = Path(fp.name)
            try:
                disabled = self._prepare_recovery(staged, candidate)
                if not marker.exists():
                    with marker.open("xb") as f:
                        f.write(b"EVA SQLite recovery in progress\n")
                        f.flush()
                        os.fsync(f.fileno())
                    self._sync_recovery_directory()
                if self.path.exists():
                    shutil.copyfile(self.path, prefix)
                for suffix in ("-wal", "-shm"):
                    part = Path(str(self.path) + suffix)
                    if part.exists():
                        part.replace(Path(str(prefix) + suffix))
                with staged.open("r+b") as f:
                    os.fsync(f.fileno())
                staged.replace(self.path)
                self._sync_recovery_directory()
                checked = self._connect()
                try:
                    if self._logical_damage(checked) is not None:
                        raise sqlite3.DatabaseError("復旧後の論理整合性検査に失敗しました")
                    marker.unlink()
                except BaseException:
                    checked.close()
                    raise
                self.db = checked
                self.recovery_notice = {
                    "reason": damage or "recovery_marker",
                    "restored_from": str(candidate),
                    "damaged_copy": str(prefix) if prefix.exists() else None,
                    "disabled": disabled,
                    "message": ("バックアップから復旧しました。Web調査・センサー・外部推論接続・"
                                "登録端末は安全のため無効化されています。再度許可してください。"),
                }
                self._prune_damaged_copies()
                return str(prefix)
            except (sqlite3.DatabaseError, OSError, ValueError) as exc:
                errors.append(f"{candidate.name}: {type(exc).__name__}: {exc}")
                continue
            finally:
                staged.unlink(missing_ok=True)
        raise sqlite3.DatabaseError(
            "検証済みバックアップから復旧できませんでした（" + "; ".join(errors) + "）")

    def _sync_recovery_directory(self):
        # Windows atomic rename semantics are available but a directory
        # file descriptor is not portable. Physical power-loss guarantees
        # there require separate validation, not inferred from Linux.
        if os.name == "nt":
            return
        fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _prepare_recovery(self, staged, source_path=None):
        source_path = source_path or self.backup_path
        source = sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True)
        try:
            self._verify(source)
            damage = self._logical_damage(source)
            if damage is not None:
                raise sqlite3.DatabaseError(f"バックアップの論理整合性検査に失敗しました（{damage}）")
            if not source.execute("SELECT id FROM identity WHERE singleton=1").fetchone():
                raise sqlite3.DatabaseError("バックアップの自己識別子がありません")
            restored = sqlite3.connect(staged)
            try:
                source.backup(restored)
                restored.execute("PRAGMA journal_mode=DELETE")
                disabled = self._disarm_restored_live_authority(restored)
                self._verify(restored)
                return disabled
            finally:
                restored.close()
        finally:
            source.close()

    @staticmethod
    def _disarm_restored_live_authority(restored):
        # A backup can retain owner choices about devices/folders, but cannot
        # attest that the owner still permits new monitoring or live Web work.
        # Historic observations and unrelated settings remain as archived.
        disabled = ["web", "sensors", "external_backends", "devices",
                    "local_file_policy", "method_custody"]
        # Recovery rewrites rows directly; the old ledger would no longer
        # match them. Drop it so Store re-backfills a fresh ledger from
        # the restored state instead of reporting false mismatches.
        restored.execute("DROP TABLE IF EXISTS work_ledger")
        tables = {row[0] for row in restored.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
            "('permissions','operational','intelligence_backends','devices')")}
        with restored:
            if "intelligence_backends" in tables:
                # Backend discovery can start before any conversation. A
                # restored setup describes where to connect, not permission
                # to re-establish an external connection or expose a key.
                from ..intelligence.backends import parse_endpoint

                saved=restored.execute("SELECT id,body FROM intelligence_backends").fetchall()
                for key,body in saved:
                    try:
                        config=json.loads(body)
                    except (TypeError,ValueError):
                        config={}
                    config=config if isinstance(config,dict) else {}
                    try:
                        local=(config.get("local") is True and isinstance(config.get("url"),str)
                               and parse_endpoint(config["url"]))
                    except (TypeError,ValueError):
                        local=False
                    if local:
                        continue
                    config={**config,"enabled":False,"allow_remote":False,"status":"disabled",
                            "error":"復旧後は外部推論接続を再度許可してください"}
                    restored.execute("UPDATE intelligence_backends SET body=?,updated=? WHERE id=?",
                                     (canonical(config),now(),key))
            if "devices" in tables:
                # Historical pairing is not proof of live consent after
                # official restore. Require a new, explicit pairing and
                # never leave the backed-up credential reusable.
                for key, body in restored.execute("SELECT id,body FROM devices").fetchall():
                    try:
                        device = json.loads(body)
                    except (TypeError, ValueError):
                        device = None
                    if not isinstance(device, dict):
                        device = {"id": key, "name": "復旧した旧端末", "roles": []}
                    device = {**device, "enabled": False, "connected": False, "digest": "",
                              "recovery_authority": "new_pairing_required"}
                    device.pop("session", None)
                    restored.execute("UPDATE devices SET body=?,updated=? WHERE id=?",
                                     (canonical(device), now(), key))
            if "permissions" in tables:
                for key in ("web", *MONITOR_PERMISSION_NAMES):
                    record = restored.execute("SELECT body FROM permissions WHERE id=?", (key,)).fetchone()
                    if record is None:
                        continue
                    try:
                        permission = json.loads(record[0])
                    except (TypeError, ValueError):
                        permission = {}
                    permission = permission if isinstance(permission, dict) else {}
                    permission = {**permission, "enabled": False}
                    if key == "web":
                        permission["arxiv"] = False
                    restored.execute("UPDATE permissions SET body=?,updated=? WHERE id=?",
                                     (canonical(permission), now(), key))
                restored.execute("DELETE FROM permissions WHERE id GLOB 'owner-public-topic:*'")
            # The backed-up allow/deny list is not necessarily current. The
            # original backup remains untouched; no older/default policy may
            # enable live ingress until the operator supplies a fresh one.
            if "permissions" not in tables:
                restored.execute("CREATE TABLE permissions (id TEXT PRIMARY KEY, body TEXT NOT NULL, updated TEXT NOT NULL)")
            file_policy = restored.execute("SELECT body FROM permissions WHERE id=?",
                                           (LOCAL_FILE_PERMISSION,)).fetchone()
            try:
                policy = json.loads(file_policy[0]) if file_policy is not None else {}
            except (TypeError, ValueError, RecursionError):
                policy = None
            # A malformed policy must not obstruct recovery of identity and
            # memory or automatically allow any file read.
            if not isinstance(policy, dict):
                policy = {}
            restored.execute("INSERT OR REPLACE INTO permissions VALUES (?,?,?)",
                             (LOCAL_FILE_PERMISSION,
                              json.dumps({**policy, "recovery_disarmed": True}, ensure_ascii=True,
                                         sort_keys=True,separators=(",", ":")), now()))
            # An older official backup cannot prove which protected cases were
            # already opened. Rotate even if this snapshot predates custody.
            # This marker grants nothing: the trusted evaluator must attest
            # custody in the new era before using a restored database.
            if "operational" not in tables:
                restored.execute("CREATE TABLE operational (id TEXT PRIMARY KEY, body TEXT NOT NULL, updated TEXT NOT NULL)")
            restored.execute("INSERT OR REPLACE INTO operational VALUES (?,?,?)",
                             (METHOD_CUSTODY_RECOVERY_ERA,
                              canonical({"era": uid(), "_local_experience": True}), now()))
            if "operational" in tables:
                for key in GRAPH_RESTORE_CONTROLS:
                    disarmed = {"enabled":False,"epoch":uid()}
                    if key == TYPED_METHOD_LOCAL_CONTROL:
                        disarmed["_local_experience"] = True
                    restored.execute("UPDATE operational SET body=?,updated=? WHERE id=?",
                                     (canonical(disarmed), now(), key))
                # Recovery does not confer renewed trust in an old custodian.
                restored.execute("UPDATE operational SET body=?,updated=? WHERE id=?",
                                 (canonical({"version": 1, "public_key": None, "revision": uid(),
                                             "_local_experience": True}), now(), METHOD_CUSTODIAN_TRUST))
                # Re-enabling a backend or a peer is separate from
                # permission to send data. Preserve all saved route choices.
                saved=restored.execute("SELECT body FROM operational WHERE id='settings'").fetchone()
                if saved is not None:
                    try:
                        settings=json.loads(saved[0])
                    except (TypeError,ValueError):
                        settings=None
                    disabled = ("allow_remote_chat", "delegate_inference", "delegate_experiments")
                    if isinstance(settings,dict) and any(settings.get(key,False) is not False for key in disabled):
                        restored.execute("UPDATE operational SET body=?,updated=? WHERE id='settings'",
                                         (canonical({**settings, **dict.fromkeys(disabled, False)}), now()))
                # Unfinished requests from a backup must not become eligible
                # for a later freshly paired peer. Keep terminal records and
                # historical job/result metadata; only erase queued input.
                pending = restored.execute("""
                    SELECT id,body FROM operational WHERE CASE WHEN json_valid(body) THEN
                        json_extract(body,'$.kind')='device_job'
                        AND json_extract(body,'$.status') IN ('pending','leased') ELSE 0 END
                """).fetchall()
                for key, body in pending:
                    job = {**json.loads(body), "status": "expired", "payload": {},
                           "recovery_disposition": "fresh_request_required"}
                    restored.execute("UPDATE operational SET body=?,updated=? WHERE id=?",
                                     (canonical(job), now(), key))
                for key in (WEB_PERMISSION_EPOCH, ARXIV_PERMISSION_EPOCH, MONITOR_PERMISSION_EPOCH):
                    record = restored.execute("SELECT body FROM operational WHERE id=?", (key,)).fetchone()
                    try:
                        epoch = json.loads(record[0]) if record is not None else {"revision": 0}
                    except (TypeError, ValueError):
                        continue
                    revision = epoch.get("revision") if isinstance(epoch, dict) else None
                    if type(revision) is int and revision >= 0:
                        restored.execute("INSERT OR REPLACE INTO operational VALUES (?,?,?)",
                                         (key, canonical({"revision": revision + 1}), now()))
        return disabled

    def checkpoint(self):
        if threading.get_ident() == self._owner_thread:
            self.db.execute("PRAGMA wal_checkpoint(PASSIVE)")
            return
        connection = sqlite3.connect(self.path, timeout=5.)
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
        finally:
            connection.close()

    def backup(self):
        # Unique draft + verify + fsync, then rotate by copy-then-replace
        # so there is never a window with no intact backup: the current
        # backup stays in place until the new one is ready to replace it,
        # and the previous generation is preserved as .1 first.
        with NamedTemporaryFile(dir=self.path.parent, prefix=".eva-backup-",
                                suffix=".tmp", delete=False) as fp:
            draft = Path(fp.name)
        try:
            destination = sqlite3.connect(draft)
            # On a worker thread the source is a fresh connection to
            # the same WAL database; the online backup API takes a
            # consistent copy while the owner thread keeps writing.
            source = (self.db if threading.get_ident() == self._owner_thread
                      else sqlite3.connect(self.path, timeout=30.))
            try:
                if source is not self.db:
                    source.execute("PRAGMA busy_timeout=30000")
                source.backup(destination)
                self._verify(destination)
                damage = self._logical_damage(destination)
                if damage is not None:
                    raise sqlite3.DatabaseError(
                        f"バックアップ対象の論理整合性検査に失敗しました（{damage}）")
            finally:
                destination.close()
                if source is not self.db:
                    source.close()
            with draft.open("r+b") as f:
                os.fsync(f.fileno())
            previous = self.backup_path.with_name(self.backup_path.name + ".1")
            if self.backup_path.is_file():
                with NamedTemporaryFile(dir=self.path.parent, prefix=".eva-backup-prev-",
                                        suffix=".tmp", delete=False) as fp:
                    previous_draft = Path(fp.name)
                try:
                    shutil.copyfile(self.backup_path, previous_draft)
                    with previous_draft.open("r+b") as f:
                        os.fsync(f.fileno())
                    previous_draft.replace(previous)
                finally:
                    previous_draft.unlink(missing_ok=True)
            draft.replace(self.backup_path)
            self._sync_recovery_directory()
        finally:
            draft.unlink(missing_ok=True)

    @contextmanager
    def transaction(self):
        if self.db.in_transaction:
            yield
            return
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def _initialize_genome_pointer_epoch(self):
        """Local migration; genesis and later pointer moves advance atomically."""
        required = {"genome_pointer_epoch", "genome_pointer_epoch_birth_v2", "genome_pointer_epoch_move",
                    "genome_pointer_epoch_no_rebirth_without_epoch"}

        def schema():
            return {row[0] for row in self.db.execute("""
                SELECT name FROM sqlite_master WHERE (type='table' AND name='genome_pointer_epoch')
                 OR (type='trigger' AND name IN (
                    'genome_pointer_epoch_birth','genome_pointer_epoch_birth_v2',
                    'genome_pointer_epoch_move','genome_pointer_epoch_no_rebirth_without_epoch'))
            """)}

        legacy_birth = "genome_pointer_epoch_birth"
        installed = schema()
        if required <= installed and legacy_birth not in installed:
            return  # No write transaction or trigger DDL on steady-state opens.
        with self.transaction():
            installed = schema()  # Another connection may have migrated first.
            if required <= installed and legacy_birth not in installed:
                return
            if "genome_pointer_epoch" not in installed:
                self.db.execute("""
                    CREATE TABLE genome_pointer_epoch (
                        singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                        eva_id TEXT NOT NULL,
                        revision INTEGER NOT NULL CHECK(typeof(revision)='integer' AND revision>=0)
                    )
                """)
                # Pre-migration history is not reconstructed. Start a local
                # epoch at the extant identity, or let genesis create its row.
                self.db.execute("""
                    INSERT INTO genome_pointer_epoch
                        SELECT singleton,id,0 FROM identity WHERE singleton=1
                """)
            # Older epoch databases had a trigger subject to the outer
            # statement's OR REPLACE conflict handling. Upgrade it without
            # touching the existing epoch's row.
            if legacy_birth in installed:
                self.db.execute("DROP TRIGGER genome_pointer_epoch_birth")
            self.db.execute("""
                CREATE TRIGGER IF NOT EXISTS genome_pointer_epoch_birth_v2
                AFTER INSERT ON identity
                BEGIN
                    SELECT CASE WHEN EXISTS (
                        SELECT 1 FROM genome_pointer_epoch WHERE singleton=NEW.singleton
                    ) THEN RAISE(ABORT,'identity is protected') END;
                    INSERT INTO genome_pointer_epoch VALUES (NEW.singleton,NEW.id,0);
                END
            """)
            self.db.execute("""
                CREATE TRIGGER IF NOT EXISTS genome_pointer_epoch_no_rebirth_without_epoch
                BEFORE INSERT ON identity
                WHEN EXISTS (SELECT 1 FROM identity WHERE singleton=NEW.singleton)
                 AND NOT EXISTS (
                    SELECT 1 FROM genome_pointer_epoch AS e JOIN identity AS i
                    ON e.singleton=i.singleton AND e.eva_id=i.id
                    WHERE i.singleton=NEW.singleton
                 )
                BEGIN SELECT RAISE(ABORT,'identity is protected'); END
            """)
            self.db.execute("""
                CREATE TRIGGER IF NOT EXISTS genome_pointer_epoch_move
                AFTER UPDATE OF current_genome ON identity
                WHEN OLD.current_genome != NEW.current_genome
                BEGIN
                    UPDATE genome_pointer_epoch SET revision=revision+1
                        WHERE singleton=OLD.singleton AND eva_id=OLD.id;
                    SELECT CASE WHEN changes()!=1 THEN
                        RAISE(ABORT,'genome pointer epoch is unavailable') END;
                END
            """)

    def _initialize(self):
        from ..cognition import ROUTES
        from ..emotion import BASELINE

        with self.transaction():
            if self.db.execute("SELECT count(*) FROM identity").fetchone()[0]:
                if self.identity()["principle"] != PRINCIPLE:
                    raise ValueError("根幹理念の整合性検査に失敗しました")
                return
            born = now()
            eva_id = uid()
            genome = {
                "eva_id": eva_id, "generation": 1, "parent_genome_ids": [],
                "cognitive_graph": ROUTES, "inherited_skill_ids": [], "learning_policy": {},
                "improvement_method_ids": [], "memory_processing_policy": {"max_recall": 6},
                "interest_policy": {"decay_hours": 36},
                "personality_state_reference": "current", "validation_results": [], "created_at": born,
            }
            genome_id = digest(genome)
            self.db.execute("INSERT INTO identity VALUES (1,?,?,?,?)", (eva_id, born, PRINCIPLE, genome_id))
            self.put("genomes", genome_id, {"genome_id": genome_id, **genome})
            self.put("generation_history", genome_id, {"generation": 1, "created_at": born, "status": "born"})
            self.put("personality_states", "current", {
                "calmness": .83, "reasoning": .86, "honesty": .94,
                "human_interest": .72, "curiosity": .8, "self_inquiry": .74,
            })
            self.put("emotion_states", "current", {**BASELINE, "timestamp": born})
            self.put("operational", "workspace", {"attention": [], "last_activity": born})

    def identity(self) -> dict:
        return dict(self.db.execute("SELECT id,born_at,principle,current_genome FROM identity WHERE singleton=1").fetchone())

    def self_state(self, *, history_limit=0) -> dict:
        """Canonical binding of identity pointer to the verified current DNA."""
        try:
            raw = self.db.execute("""SELECT i.id,i.born_at,i.principle,i.current_genome,g.body AS genome_body
                FROM identity i LEFT JOIN genomes g ON g.id=i.current_genome WHERE i.singleton=1""").fetchone()
            if raw is None:
                return {"status": "missing", "section": "identity"}
            identity = dict(raw)
            body = identity.pop("genome_body")
            if not identity["current_genome"]:
                return {"status": "missing", "section": "pointer"}
            if body is None:
                return {"status": "missing", "section": "genome"}
            genome = json.loads(body)
            if (genome["genome_id"] != identity["current_genome"] or
                digest({k: v for k, v in genome.items() if k != "genome_id"}) != genome["genome_id"]
                or type(genome.get("generation")) is not int or genome["generation"] < 1):
                return {"status": "read_error", "section": "genome", "reason": "integrity"}
            result = {"status": "ok", "identity": identity, "genome": genome}
            if history_limit:
                try:
                    result["history"] = self.rows("generation_history", min(history_limit, 100))
                    result["history_status"] = "ok" if result["history"] else "missing"
                except (sqlite3.Error, ValueError, TypeError, KeyError):
                    result.update(history=[], history_status="read_error")
            return result
        except (sqlite3.Error, ValueError, TypeError, KeyError):
            return {"status": "read_error", "section": "self_state", "reason": "storage"}

    def genome(self) -> dict:
        state = self.self_state()
        if state["status"] != "ok":
            raise ValueError("DNAハッシュの検証に失敗しました: " + state["status"])
        return state["genome"]

    def genome_pointer_epoch(self, eva_id: str, genome_id: str) -> int | None:
        """Epoch of this locally bound identity and exact current pointer; no fallback."""
        try:
            row = self.db.execute("""
                SELECT e.revision FROM identity AS i
                JOIN genome_pointer_epoch AS e ON e.singleton=i.singleton AND e.eva_id=i.id
                WHERE i.singleton=1 AND i.id=? AND i.current_genome=?
            """, (eva_id, genome_id)).fetchone()
            return row[0] if row and type(row[0]) is int and row[0]>=0 else None
        except sqlite3.Error:
            return None

    def move_genome(self, expected: str, target: str) -> bool:
        return self.db.execute(
            "UPDATE identity SET current_genome=? WHERE singleton=1 AND current_genome=?",
            (target, expected),
        ).rowcount == 1

    @staticmethod
    def _table(table: str):
        if table not in TABLES:
            raise ValueError(table)

    def get(self, table: str, key: str, default=None):
        self._table(table)
        row = self.db.execute(f"SELECT body FROM {table} WHERE id=?", (key,)).fetchone()
        if row is None:
            return default
        item = json.loads(row["body"])
        return normalize_interest(key, item) if table == "interests" else item

    @contextmanager
    def local_experience(self, private=True):
        token=self._local_experience.set(private or self._local_experience.get())
        try:
            yield
        finally:
            self._local_experience.reset(token)

    def _permission_epoch(self, key):
        try:
            state = self.get("operational", key, {"revision": 0})
        except (TypeError, ValueError):
            return None
        revision = state.get("revision") if isinstance(state, dict) else None
        return revision if type(revision) is int and revision >= 0 else None

    def web_permission_epoch(self) -> int | None:
        """Local Web switch epoch, shared by Store connections to this database."""
        return self._permission_epoch(WEB_PERMISSION_EPOCH)

    def arxiv_permission_epoch(self) -> int | None:
        return self._permission_epoch(ARXIV_PERMISSION_EPOCH)

    def _record_web_switches(self, before, after):
        # The master switch and exact provider opt-in are independent. Do not
        # reset a damaged epoch or obstruct switching a permission off.
        def enabled(row, flag):
            return isinstance(row, dict) and row.get(flag) is True
        for flag, key in (("enabled", WEB_PERMISSION_EPOCH), ("arxiv", ARXIV_PERMISSION_EPOCH)):
            if enabled(before, flag) != enabled(after, flag):
                revision = self._permission_epoch(key)
                if revision is not None:
                    self.put("operational", key, {"revision": revision+1})

    def put(self, table: str, key: str, item: dict):
        self._table(table)
        if table == "interests":
            item = normalize_interest(key, item)
        with self.transaction():
            last = self.db.execute(f"SELECT body FROM {table} WHERE id=?", (key,)).fetchone()
            prev=json.loads(last["body"]) if last and table in SHARED else {}
            if table in SHARED and (prev.get("_local_experience") or (
                    self._local_experience.get() and table in {"events","episodes","thoughts","goals","interests",
                                                               "concepts","relations","knowledge_claims","learning_results"})):
                item={**item,"_local_experience":True}
                if table in {"events","episodes","knowledge_claims"}:
                    item["provenance"]={**item.get("provenance",{}),"private":True}
            body = canonical(item)
            if last and last["body"] == body:
                return
            stamp = now()
            self.db.execute(f"INSERT OR REPLACE INTO {table} VALUES (?,?,?)", (key, body, stamp))
            append_ledger(self.db, table, key, "put", body, stamp)
            if table == "permissions" and key == "web":
                before = json.loads(last["body"]) if last else None
                self._record_web_switches(before, item)
            if table in SHARED and not item.get("_local_experience") and not (table in {"events", "episodes"} and
                    item.get("provenance", {}).get("local_document")):
                sync_body = body
                if (table == "skills" and (item.get("local_examples") or str(item.get("task", "")).startswith("experience:"))) or (
                        table == "experiments" and item.get("local_examples")):
                    protected = {"training_examples", "regression_inputs", "regression_outputs",
                                 "inputs", "expected", "outputs", "error"}
                    sync_body = canonical({k: v for k, v in item.items() if k not in protected})
                self.db.execute("INSERT INTO sync_events(event_id,table_name,row_id,body,created) VALUES (?,?,?,?,?)",
                                (uid(), table, key, sync_body, stamp))

    def put_many(self, table: str, items):
        """Bulk put that still passes every row through the work ledger."""
        self._table(table)
        with self.transaction():
            for key, item in items:
                self.put(table, key, item)

    def delete(self, table: str, key: str):
        self._table(table)
        with self.transaction():
            is_web = table == "permissions" and key == "web"
            old=self.get(table,key,{}) if table in SHARED or is_web else {}
            deleted = self.db.execute(f"DELETE FROM {table} WHERE id=?", (key,)).rowcount
            if deleted:
                append_ledger(self.db, table, key, "delete", None, now())
            if deleted and is_web:
                self._record_web_switches(old, None)
            if (deleted and table in SHARED and not old.get("_local_experience")
                    and not old.get("provenance",{}).get("local_document")):
                self.db.execute("INSERT INTO sync_events(event_id,table_name,row_id,body,created) VALUES (?,?,?,?,?)",
                                (uid(), table, key, None, now()))

    def rows(self, table: str, limit: int = 100, *, oldest: bool = False,
             **filters) -> list[tuple[str, dict]]:
        # Default newest-first for display/history reads.  Work-queue
        # entrances must pass oldest=True: a newest-first page lets
        # old pending work fall out of the scan forever.
        self._table(table)
        where = " AND ".join("json_extract(body, ?) = ?" for _ in filters)
        params = [elem for name, value in filters.items() for elem in (f"$.{name}", value)]
        query = f"SELECT id, body FROM {table}"
        if where:
            query += f" WHERE {where}"
        order = "updated ASC, id" if oldest else "updated DESC, id"
        rows = self.db.execute(query + f" ORDER BY {order} LIMIT ?", (*params, limit))
        if table == "interests":
            return [(row["id"], normalize_interest(row["id"], json.loads(row["body"]))) for row in rows]
        return [(row["id"], json.loads(row["body"])) for row in rows]

    def size(self) -> int:
        sizes = sum(part.stat().st_size for suffix in ("", "-wal", "-shm")
                    if (part := Path(str(self.path) + suffix)).is_file())
        return sizes

    def emit(self, event: CognitiveEvent) -> str:
        self.put("events", event.id, event.record())
        return event.id

    def episode(self, kind: str, text: str, provenance=None, key=None, *, index_text: str | None = None, **fields) -> str:
        key = key or uid()
        with self.transaction():
            if kind == "dialogue":
                position = self.get("episodes", key, {}).get("dialogue_sequence")
                if position is None:
                    position = self.get("operational", "dialogue-turn-sequence", {}).get("sequence", 0) + 1
                    self.put("operational", "dialogue-turn-sequence", {"sequence": position})
                fields["dialogue_sequence"] = position
            if (kind == "assistant" and not fields.get("reply_failed")
                    and getattr(self, "daily_memory_budget", None) is not None):
                previous = self.get("episodes", key, {}).get("speech_sequence")
                if previous is None:
                    previous = self.get("operational", "daily-speech-sequence", {}).get("sequence", 0) + 1
                    self.put("operational", "daily-speech-sequence", {"sequence": previous})
                fields["speech_sequence"] = previous
            self.put("episodes", key, {
                "kind": kind, "text": text[:24000], "provenance": provenance or {},
                "timestamp": now(), "importance": .5, **fields,
            })
            if not (provenance or {}).get("local_document"):
                index(self, key, "local:ngram-v1", vector(text if index_text is None else index_text))
        return key

    def close(self):
        self.db.close()


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[a-z0-9][a-z0-9_\-]{1,}|[一-龯々]{1,8}[ぁ-ん]{0,2}|[ァ-ヺー]{2,16}", normalized)


def vector(text: str) -> np.ndarray:
    vec = np.zeros(384)
    normalized = " ".join(unicodedata.normalize("NFKC", text[:10000]).casefold().split())
    for token in words(normalized) + [normalized[i:i + 3] for i in range(len(normalized) - 2)]:
        key = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "big")
        vec[key % len(vec)] += 1 if key & 512 else -1
    return vec


def similarity(a, b) -> float:
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if left.ndim != 1 or left.shape != right.shape:
        return 0.0
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return unit(float(np.dot(left, right) / denom)) if denom else 0.0


def index(store: Store, key: str, space: str, values):
    vec = np.asarray(values, dtype=float)
    if vec.ndim != 1 or not 0 < len(vec) <= 16384 or not np.all(np.isfinite(vec)):
        raise ValueError("無効な埋め込みベクトル")
    ident = digest([key, space])
    value = {"ref": key, "space": space, "vector": vec.tolist()}
    limit = getattr(store, "daily_memory_budget", None)
    if limit is not None:
        size = len(canonical(value).encode("utf-8"))
        if store.daily_index_bytes is None:
            store.daily_index_bytes = store.db.execute(
                "SELECT coalesce(sum(length(CAST(body AS BLOB))),0) FROM embeddings").fetchone()[0]
        old = store.db.execute("SELECT length(CAST(body AS BLOB)) FROM embeddings WHERE id=?", (ident,)).fetchone()
        delta = size - (old[0] if old else 0)
        if delta > 0 and store.daily_index_bytes + delta > limit:
            return
        store.daily_index_bytes += delta
    store.put("embeddings", ident, value)


def operational_notice(record):
    """Old inference notices were stored as cognitive events/memories."""
    provenance = record.get("provenance") or {}
    return (bool(provenance.get("operational_notice") or provenance.get("fallback_from"))
            or record.get("source") == "inference_registry"
            or provenance.get("source") == "inference_registry"
            or (record.get("source") == "inference"
                and record.get("event_type") in {"knowledge", "ability_gap"}))


def search(store: Store, query: str, limit=6, *, space="local:ngram-v1", embedded=None):
    from ..learning import policy_value
    from ..perception.documents import evaluation_provenance

    query_vec = vector(query) if embedded is None else embedded
    ranked = sorted(
        ((similarity(query_vec, row["vector"]), row["ref"])
         for _, row in store.rows("embeddings", 2500, space=space)), reverse=True,
    )
    results = []
    for score, key in ranked:
        record = store.get("episodes", key)
        if (score > .12 and record is not None and not record.get("provenance", {}).get("local_document")
                and not operational_notice(record) and not evaluation_provenance(store,record.get("provenance"))):
            adjusted = policy_value(store, "policy:memory_rank", [
                score, record.get("importance", .5), 1 / (1 + elapsed(record.get("timestamp")) / 86400),
            ], score)
            results.append({"id": key, "score": adjusted, **record})
            if len(results) >= limit * 3:
                break
    if getattr(store, "daily_memory_budget", None) is not None:
        # Exact local retrieval still reaches older items outside the vector
        # window or saved after the derived index reached its independent cap.
        terms = sorted(set(words(query)), key=lambda term: (-len(term), term))[:3]
        seen = {row["id"] for row in results}
        for term in terms:
            if len(term) < 3:
                continue
            for key, body in store.db.execute("""SELECT id,body FROM episodes
                WHERE instr(lower(json_extract(body,'$.text')),?)>0
                AND coalesce(json_extract(body,'$.provenance.local_document'),0)=0 LIMIT 16""", (term,)):
                record = json.loads(body)
                if key in seen or operational_notice(record) or evaluation_provenance(store, record.get("provenance")):
                    continue
                score = sum(t in record["text"].casefold() for t in terms) / max(len(terms), 1)
                results.append({"id": key, "score": min(.7, score * .6), **record})
                seen.add(key)
    return sorted(results, key=lambda row: -row["score"])[:limit]


_CORRECTION_QUESTION = re.compile(
    r"(?:？|\?|ですか|ますか|でしょうか|って何|とは何)\s*$")
_CORRECTION_DECLARED = re.compile(
    r"^\s*(?:訂正|修正|覚えて|メモ|記録して|確定)"
    r"\s*(?:して|お願い)?\s*[:：、,]?\s*(.+)$", re.S)
_CORRECTION_ACT = re.compile(
    r"(?:正しくは|違います|間違って|間違いで|"
    r"ではなく|じゃなくて|じゃなく|ではなくて|"
    r"に(?:変えて|変更して|直して|訂正して)|"
    r"(?:訂正|修正)(?:します|する|だ|です|ね|よ|。)|"
    r"覚えて(?:おいて|いて|ください)|忘れないで)")

# Adverbial openers that look like a subject before は but name no
# topic a later correction could supersede.
_TOPIC_STOP = frozenset(("正しく", "本当", "実", "違", "それ", "これ",
                         "あれ", "ここ", "そこ"))


def correction_topic(text):
    """Topic a correction is about, from its subject structure.

    ``好きなのは赤7`` and ``好きなのは青7`` are two values for one
    topic (``好きなの``); the later owner statement supersedes the
    earlier one.  This reads the subject/predicate structure, not a
    list of correction phrasings: any wording of the form
    ``<topic>は<value>`` / ``<topic>が<value>`` carries its topic.
    A correction with no such structure has topic None and can only
    be superseded by an explicit ``replaces`` declaration.
    """
    body = " ".join(str(text or "").split()).strip("。．.!！")
    match = re.match(r"^([^、。！？!?]{1,40}?)(?:は|が)(.+)$", body)
    if not match:
        return None
    topic, value = match.group(1).strip(), match.group(2).strip()
    if (not topic or not value or topic in _TOPIC_STOP
            or topic.endswith(("く", "に", "で", "を", "のではなく"))
            or "ではなく" in topic or "じゃなく" in topic):
        return None
    return topic


def correction_from_dialogue(text):
    """Owner correction stated in dialogue, or None.

    Fast entrances only: an explicit declaration form (``訂正：…`` /
    ``覚えて：…``), which always records, and a strong natural
    correction speech act (``AではなくB`` / ``正しくは…`` /
    ``〜に変えて``).  These are not the only entrance and must not
    be: a correction phrased in a way this list does not contain
    still confirms through EVA's own judgement declaring it with a
    verbatim quote of the owner's turn (confirm_correction_quote),
    which reads meaning rather than wording.  Weak openers that
    state no correction by themselves (``実は…`` / ``本当は…``)
    do not confirm here; the model-declared route judges them in
    context.  Questions about corrections are not corrections.
    The returned text is the owner's own wording, never a
    paraphrase.
    """
    body = str(text or "").strip()
    if not body or _CORRECTION_QUESTION.search(body):
        return None
    declared = _CORRECTION_DECLARED.match(body)
    if declared and declared.group(1).strip():
        return declared.group(1).strip()
    if _CORRECTION_ACT.search(body):
        return body
    return None


def confirm_correction_quote(store, quote, topic=None, replaces=None):
    """Confirm a correction EVA judged from the owner's own words.

    EVA declares ``owner_correction`` with a verbatim quote of an
    owner dialogue turn; the system confirms it only when that
    quote actually occurs in a recorded owner turn, so EVA cannot
    invent a correction the owner never stated, and no list of
    correction phrasings decides what may enter -- EVA's reading
    of the meaning does, grounded in the owner's exact words.
    ``topic``/``replaces`` name what the new statement supersedes
    when the structure alone does not say.  Returns the correction
    key, or None when the quote is not the owner's recorded words.
    """
    body = " ".join(str(quote or "").split())
    if len(body) < 2:
        return None
    try:
        rows = store.rows("episodes", 1000, kind="dialogue")
    except Exception:
        return None
    for episode_id, row in rows:
        if not isinstance(row, dict):
            continue
        provenance = row.get("provenance") or {}
        if provenance.get("local_document") or \
                provenance.get("evaluation"):
            continue
        text = " ".join(str(row.get("text") or "").split())
        # A quote cut short before the owner's negation is not the
        # owner's statement: 「好きなのは赤7じゃない」 must not
        # confirm 「好きなのは赤7」.  An occurrence immediately
        # followed by a negation suffix is skipped; another
        # occurrence (or the full negated wording) can still
        # confirm.  This guards the grounding, not the phrasing:
        # EVA's reading of meaning still decides what is declared.
        start = 0
        found = False
        while True:
            index = text.find(body, start)
            if index < 0:
                break
            tail = text[index + len(body):]
            if not tail.startswith((
                    "じゃない", "ではない", "じゃありません",
                    "ではありません", "とは限らない", "なんて言って",
                    "とは言って", "じゃなかった", "ではなかった")):
                found = True
                break
            start = index + 1
        if found:
            return Knowledge(store).record_owner_correction(
                body, provenance={
                    "source": "model_declared_correction",
                    "episode_id": episode_id},
                topic=topic, replaces=replaces)
    return None


def recent_owner_corrections(store, limit=5):
    """Latest confirmed owner corrections, newest first.

    Superseded corrections are not returned: when the owner
    restates a topic, the newest statement is the confirmed one
    and the older wording stays in the record as history only, so
    two contradictory values never both present as current.
    """
    return [row["text"] for row in
            owner_correction_records(store, limit)]


def owner_correction_records(store, limit=5):
    """Active owner corrections with topic, newest first."""
    out = []
    try:
        rows = store.rows("operational", 400, kind="owner_correction")
    except Exception:
        return out
    for key, row in rows:
        if isinstance(row, dict) and row.get("status") in (
                "active", "confirmed") and row.get("text"):
            out.append({
                "id": key.split(":", 1)[-1],
                "text": str(row["text"])[:300],
                "topic": row.get("topic"),
                "at": row.get("confirmed_at") or row.get("at")})
        if len(out) >= limit:
            break
    return out


class Knowledge:
    def __init__(self, store: Store):
        self.store = store

    def concept(self, name: str) -> str:
        name = " ".join(name.strip().split())[:120]
        key = digest(name.casefold())
        if not self.store.get("concepts", key):
            self.store.put("concepts", key, {"id": key, "name": name, "description": "", "confidence": .5,
                "activation": 0., "familiarity": 0., "uncertainty": .5, "last_accessed": now()})
        return key

    def semantic_concept(self, name, meaning="", *, alias=None, model=None):
        name = " ".join(unicodedata.normalize("NFKC", name).split())[:120]
        key = digest(name.casefold())
        if not self.store.get("concepts", key):
            alternate = next((known for known, row in self.store.rows("concepts", 300)
                              if name.casefold() in {item.casefold() for item in row.get("aliases", [])}), None)
            key = alternate or self.concept(name)
        concept = self.store.get("concepts", key)
        aliases = concept.get("aliases", [])
        if alias and alias.casefold() != concept["name"].casefold():
            aliases = list(dict.fromkeys([*aliases, alias]))[-12:]
        concept.update(description=concept.get("description") or meaning[:200], aliases=aliases,
                       semantic_model=model or concept.get("semantic_model"))
        self.store.put("concepts", key, concept)
        return key

    def connect(self, source: str, target: str, kind="association", strength=.35, confidence=.55, provenance=None):
        if source == target:
            return
        key = digest([source, target, kind])
        prior = self.store.get("relations", key, {})
        sources = prior.get("provenance", [])
        if provenance and provenance not in sources:
            sources = (sources + [provenance])[-25:]
        self.store.put("relations", key, {"source_id": source, "target_id": target, "relation_type": kind,
            "strength": unit(max(strength, prior.get("strength", 0))), "confidence": unit(max(confidence, prior.get("confidence", 0))),
            "provenance": sources})

    def activate(self, seeds: list[str], *, local_nodes_only=False) -> list[str]:
        graph = nx.Graph()
        for _, row in self.store.rows("relations", 4000):
            weight = row["strength"] * row["confidence"]
            a, b = row["source_id"], row["target_id"]
            graph.add_edge(a, b, weight=max(weight, graph.get_edge_data(a, b, {}).get("weight", 0)))
        strengths = dict.fromkeys(seeds, 1.0)
        for seed in seeds:
            if seed not in graph:
                continue
            for node, path in nx.single_source_shortest_path(graph, seed, cutoff=2).items():
                if node == seed:
                    continue
                weight = 1.0
                for a, b in zip(path, path[1:]):
                    weight *= .65 * graph[a][b]["weight"]
                strengths[node] = max(strengths.get(node, 0), weight)
        for key, value in self.store.rows("concepts", 4000):
            if local_nodes_only and not value.get("_local_experience"):
                continue
            incoming = strengths.get(key, 0)
            decayed = value["activation"] * (.5 ** (elapsed(value["last_accessed"]) / 180))
            activation = unit(decayed * (.75 if incoming else 1) + incoming)
            if incoming or value["activation"] >= .005:
                value["activation"] = activation
                value["familiarity"] = unit(value["familiarity"] + .035 * incoming)
                value["last_accessed"] = now()
                self.store.put("concepts", key, value)
        return sorted(strengths, key=strengths.get, reverse=True)[:12]

    def claim(self, subject, predicate, value, *, kind, confidence, provenance, evidence, scope="", compare=True):
        if kind not in {"fact", "inference", "hypothesis"}:
            raise ValueError("無効な主張種別")
        subject_id = self.semantic_concept(subject) if not compare else self.concept(subject)
        identity = provenance if compare else {key: provenance.get(key) for key in ("source_id", "url")}
        key = digest([subject_id, predicate, value, kind, identity, scope]) if not compare else digest(
            [subject_id, predicate, value, kind, identity])
        if not compare and self.store.get("knowledge_claims", key):
            return key
        contradictions = []
        with self.store.transaction():
            prior = self.store.rows("knowledge_claims", 200, subject_id=subject_id, predicate=predicate) if compare else []
            for other_id, other in prior:
                if other["value"].strip().casefold() != value.strip().casefold():
                    contradictions.append(other_id)
                    other["contradictions"] = sorted(set(other["contradictions"] + [key]))
                    self.store.put("knowledge_claims", other_id, other)
            self.store.put("knowledge_claims", key, {"subject_id": subject_id, "subject": subject,
                "predicate": predicate, "value": value, "kind": kind, "confidence": unit(confidence),
                "provenance": provenance, "evidence": evidence, "contradictions": contradictions, "scope": scope,
                "status": "active", "confirmed": kind == "fact" and confidence >= 0.9})
            for other_key in contradictions:
                self.connect(self.concept(value), self.concept(self.store.get("knowledge_claims", other_key)["value"]),
                             "contradicts", .75, confidence, provenance)
            if contradictions:
                self.store.emit(CognitiveEvent("knowledge", "contradiction",
                    {"text": f"{subject} / {predicate} / {value}", "claim_ids": [key, *contradictions]},
                    uncertainty=.85, related_concept_ids=[subject_id], provenance=provenance))
        return key

    def record_owner_correction(self, text, provenance=None,
                                topic=None, replaces=None):
        """Receiver for owner corrections/memos from dialogue.

        The correction is stored as a first-class confirmed record
        that returns to EVA's input (growth_state and the dialogue
        context), instead of living only in the recent conversation
        window.  Recording is idempotent per dialogue turn (and per
        identical active text), so a retried turn cannot duplicate
        it.

        Contradictory corrections resolve by recency on one topic:
        the owner is the authority on what they just restated, so a
        new correction on a topic an active correction already
        covers supersedes that older record (status ``superseded``,
        kept as history, no longer returned as current), and the
        newest value is the only confirmed one for that topic.
        ``replaces`` (a correction id or its exact text) supersedes
        that record even when the topic structure does not match.
        Corrections on different topics, or with no topic and no
        ``replaces``, coexist newest-first; nothing is deleted and
        no value is chosen by wording similarity.
        """
        body = " ".join(str(text or "").split())[:4000]
        if not body:
            return None
        provenance = dict(provenance or {})
        turn = provenance.get("turn_id")
        topic = " ".join(str(topic or "").split())[:120] \
            or correction_topic(body)
        key = digest(["owner_correction", turn or body])
        existing = self.store.get("operational", "owner_correction:" + key)
        if existing and (turn or existing.get("status") in (
                "active", "confirmed")):
            return key
        if existing:
            # The same wording was superseded and the owner states
            # it again: that is a new, newest statement, not the
            # old record reviving under its old timestamp.
            key = digest(["owner_correction", body, uid()])
        rows = self.store.rows(
            "operational", 400, kind="owner_correction")
        for _key, row in rows:
            if isinstance(row, dict) and row.get("text") == body \
                    and row.get("status") in ("active", "confirmed"):
                return _key.split(":", 1)[-1]
        stamp = now()
        with self.store.transaction():
            self.store.put("operational", "owner_correction:" + key, {
                "kind": "owner_correction", "text": body,
                "topic": topic,
                "status": "confirmed", "confirmed": True,
                "provenance": provenance, "at": stamp,
                "confirmed_at": stamp})
            for old_key, row in rows:
                if not isinstance(row, dict) or row.get("status") not in (
                        "active", "confirmed"):
                    continue
                same_topic = bool(topic) and (
                    row.get("topic") == topic
                    or correction_topic(row.get("text")) == topic)
                named = bool(replaces) and replaces in (
                    old_key, old_key.split(":", 1)[-1],
                    row.get("text"))
                if same_topic or named:
                    self.store.put("operational", old_key, {
                        **row, "status": "superseded",
                        "confirmed": False,
                        "superseded_by": key,
                        "superseded_at": stamp})
        return key


    def supersede_claim(self, subject, predicate, value, provenance=None):
        key = self.claim(subject, predicate, value, kind="fact",
                         confidence=1.0, provenance=provenance or {},
                         evidence=["owner_correction"], compare=True)
        for other_id, other in self.store.rows(
                "knowledge_claims", 200, predicate=predicate):
            if other_id != key and other.get("subject") == subject:
                other["status"] = "superseded"
                other["superseded_by"] = key
                self.store.put("knowledge_claims", other_id, other)
        return key

    def conflict(self, left, right, reason, provenance):
        a, b = (self.store.get("knowledge_claims", key) for key in (left, right))
        if left == right or not a or not b or right in a["contradictions"]:
            return False
        with self.store.transaction():
            for record, other, key in ((a, right, left), (b, left, right)):
                record["contradictions"] = sorted(set([*record["contradictions"], other]))
                record["conflict_reasons"] = {**record.get("conflict_reasons", {}), other: reason[:360]}
                self.store.put("knowledge_claims", key, record)
            self.connect(a["subject_id"], b["subject_id"], "contradicts", .55, .62, provenance)
        return True
