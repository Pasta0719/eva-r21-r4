from __future__ import annotations

import asyncio
import html
import json
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QColor, QDesktopServices, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QInputDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QStyle,
    QSystemTrayIcon, QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget, QMenu,
)

from ..app import EVA
from ..conversation import ordered
from ..daily import evaluation_status_messages, reranker_status_messages
from ..distributed import Peer, Replica, serve_job
from ..intelligence.benchmark import benchmark
from ..kernel import digest, uid
from ..lifecycle import LifecycleLog, record_start
from ..learning import Task
from ..perception import SENSORS, speak
from ..perception.documents import STATE_LABELS, TEXT_EXT
from ..perception.gui_authority import GUIProjection, gui_memory_revision
from ..intelligence.backends import InferenceUnavailable
from ..cognition import calculation_forecast, prediction_origin
from ..cognition.source_inquiry import LABELS as SOURCE_INQUIRY_LABELS
from ..resources import Budget, MODES
from .observation import ObservationWindow, runtime_state, _runtime_label
from .playback_authority import revision_token
from ..wait_status import (activity_label, running_indicator,
                           snapshot_wait_message)

log = logging.getLogger("eva.gui")
UNKNOWN = "未測定"
EMPTY = "—"




def submit_cognition_attachment(window, question, path):
    return window._send("attach:"+question,lambda app: app.attach_cognition_reply(question,path))


ASSISTANT_NOTICE = "EVAからのメッセージが届きました"
_MEMORY_GUI_TABLES = ("episodes", "claims", "cognition_memories", "thoughts", "goals", "source_inquiries")
_MEMORY_GUI_ROWS = (*_MEMORY_GUI_TABLES, "conversation", "events", "pending_human_questions",
                    "inquiry_threads", "observation_reviews", "file_observations")


def _without_gui_memory(data):
    # Preserve unrelated GUI controls, but never restore old-authority rows
    # through dialog buttons or a partially rendered memory view.
    return {**data, **{key: [] for key in _MEMORY_GUI_ROWS},
            "workspace": {}, "latest_notice": None}


async def _recall_gui_memory(app, query):
    with app.store.transaction():
        revision = gui_memory_revision(app.store)
        if revision is None:
            return {"revision": None, "rows": []}
        use_semantic = (app.settings.get("semantic_memory") is True
                        and bool(app.store.get("operational", "embedding_resume", {}).get("space")))

    def authorized():
        with app.store.transaction():
            if gui_memory_revision(app.store) != revision or app.settings.get("semantic_memory") is not True:
                raise PermissionError("検索中に閲覧範囲または検索設定が変わりました")

    embedding = None
    if use_semantic:
        try:
            space, (vector,) = await app.router.embed([query], local_only=True, scope_check=authorized)
            embedding = space, vector
        except PermissionError:
            return {"revision": None, "rows": []}
        except InferenceUnavailable:
            pass
    with app.store.transaction():
        if gui_memory_revision(app.store) != revision:
            return {"revision": None, "rows": []}
        return {"revision": revision, "rows": GUIProjection(app.store).recall(query, embedding)}


async def _speak_gui_memory(app, episode, text_hash, revision):
    # Never send a cached reply string to the speech worker. Resolve a live
    # authorized episode at dispatch, without an await before authorization.
    with app.store.transaction():
        if revision is None or gui_memory_revision(app.store) != revision:
            return False
        reply = GUIProjection(app.store).get("episodes", episode)
        if (not reply or reply.get("kind") != "assistant" or reply.get("reply_failed")
                or type(reply.get("text")) is not str or digest(reply["text"]) != text_hash):
            return False
        text = reply["text"]
    if getattr(app, "daily", None) is not None:
        await app.perception.say(text)
    else:
        await speak(text)
    return True


def _speech_events(app, after, revision, generation):
    with app.store.transaction():
        if revision is None or gui_memory_revision(app.store) != revision:
            return {"revision": None, "cursor": after, "events": [], "generation": generation}
        cursor = after
        projection = GUIProjection(app.store)
        events = []
        for key, seq in app.store.db.execute("""
            SELECT id,json_extract(body,'$.speech_sequence') FROM episodes
            WHERE json_extract(body,'$.speech_sequence')>? ORDER BY 2 LIMIT 24
            """, (after,)):
            cursor = seq
            row = projection.get("episodes", key)
            if row and row["kind"] == "assistant" and not row.get("reply_failed"):
                events.append((seq, key, digest(row["text"])))
        return {"revision": revision, "cursor": cursor, "events": events, "generation": generation}


def rounded(value, places=3):
    try:
        return round(value, places) if type(value) in (int, float) and math.isfinite(value) else UNKNOWN
    except OverflowError:
        return UNKNOWN


def label_of(mapping, value):
    return mapping.get(value, value) if isinstance(value,str) and value else None


def ternary(value, yes, no):
    return yes if value is True else no if value is False else UNKNOWN


def as_mapping(value):
    return value if isinstance(value,dict) else {}


def record_pairs(value):
    if not isinstance(value, (list,tuple)):
        return []
    return [(p[0],p[1]) for p in value if isinstance(p,(list,tuple)) and len(p)==2
            and isinstance(p[0],str) and isinstance(p[1],dict)]


def metric(value, places=1):
    value=rounded(value,places)
    return UNKNOWN if value==UNKNOWN else f"{value:.{places}f}"


PAGES = [
    ("対話", "対話"), ("認知活動", "認知活動"), ("知識・記憶", "知識・記憶"),
    ("研究・実験", "研究・実験"), ("進化・DNA", "進化・DNA"), ("内部状態", "内部状態"),
    ("感覚", "感覚"), ("知能資源", "知能資源"), ("計算資源", "計算資源"),
    ("分散端末", "分散端末"), ("設定", "設定"),
]
SENSOR_NAMES = {"screen": "PC画面", "camera": "カメラ", "microphone": "マイク", "files": "指定フォルダー"}
EMOTIONS = {"valence": "快・不快", "arousal": "覚醒度", "perceived_control": "制御感",
    "curiosity": "好奇心", "satisfaction": "満足", "frustration": "欲求不満", "social_interest": "対人関心"}
ACTIVITIES = {"thought": "思考", "consolidate": "記憶の再構成", "research": "Web調査",
    "hypothesis": "仮説形成", "learn": "学習", "experiment": "実験", "self_evaluate": "自己評価",
    "improve": "改善案の形成", "dialogue": "対話", "wait": "待機", "revisit": "再評価"}
STATUSES = {
    "candidate": "候補", "active": "活動中", "hold": "保留", "achieved": "達成", "review": "再検討",
    "abandoned": "放棄", "pending": "待機", "running": "実行中", "done": "完了", "deferred": "保留",
    "adopted": "継承", "rejected": "不採用", "evaluated": "評価済み", "rolled_back": "復旧済み",
    "online": "接続", "offline": "未接続", "disabled": "無効", "unknown": "未確認",
}
RESOURCE_LABELS = {
    "cpu_target": "CPU負荷目標 (%)", "gpu_target": "GPU負荷目標 (%)", "ram_limit_gib": "EVA RAM調整目標 (GiB)",
    "vram_target": "VRAM調整目標 (%)", "inference_workers": "同時推論数上限",
    "experiment_workers": "同時実験数上限", "observe_interval": "観測間隔 (秒)",
    "web_interval": "自律Web調査間隔 (秒)", "storage_limit_mib": "稼働データベース容量目標 (MiB)",
    "think_interval": "思考間隔 (秒)", "token_budget": "推論トークン上限",
}

STYLE = """
QWidget { font-family: "Yu Gothic UI", "Segoe UI"; font-size: 13px; color: #e5e9ec; background: #14191e; }
QMainWindow, QScrollArea, QStackedWidget { background: #14191e; border: none; }
QFrame#sidebar { background: #101419; border-right: 1px solid #2a333b; }
QFrame#sidebar QLabel, QFrame#sidebar QListWidget { background: #101419; }
QLabel#logo { color: #e8fbf4; font-family: "Segoe UI"; font-size: 31px; font-weight: 800; }
QLabel#pageTitle { font-size: 27px; font-weight: 750; color: #f3f7f7; }
QLabel#section { color: #9dd6c5; font-size: 14px; font-weight: 700; }
QLabel#muted { color: #a4b2bc; }
QLabel#status { color: #acd9ca; font-size: 12px; }
QListWidget { border: 0; outline: 0; padding: 0; }
QListWidget::item { padding: 9px 10px; margin: 1px 0; border-radius: 6px; color: #b8c4cc; }
QListWidget::item:selected { background: #233733; color: #c3f5e3; }
QListWidget::item:hover:!selected { background: #242b31; }
QLineEdit, QComboBox, QSpinBox, QTextBrowser, QPlainTextEdit, QTableWidget {
    background: #1a2127; border: 1px solid #323e48; border-radius: 6px; padding: 6px; }
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus { border: 1px solid #7ec5af; }
QPlainTextEdit, QTextBrowser { selection-background-color: #325d52; }
QTableWidget { alternate-background-color: #202930; gridline-color: #2b353e; padding: 0; }
QTableWidget::item { padding: 3px 6px; }
QTableWidget::item:selected { background: #2b4f48; color: #f3fffb; }
QHeaderView::section { background: #252f37; color: #c3cdd4; border: 0; border-right: 1px solid #384652; padding: 7px; }
QPushButton { color: #e4f0ed; background: #26343a; border: 1px solid #42565c;
    border-radius: 6px; padding: 6px 12px; min-height: 19px; }
QPushButton:hover { background: #334b4c; border-color: #719990; }
QPushButton:disabled { background: #24292d; color: #879395; border-color: #333c41; }
QPushButton#primary { background: #96d8c3; color: #142821; border-color: #96d8c3; font-weight: 700; }
QPushButton#primary:hover { background: #b6efdc; }
QProgressBar { border: 1px solid #324049; border-radius: 5px; background: #232c33; text-align: center; }
QProgressBar::chunk { background: #488573; border-radius: 4px; }
QSplitter::handle { background: #14191e; }
QStatusBar { background: #101419; color: #b7c6cb; }
"""


def pretty(value):
    return json.dumps(value, indent=2, ensure_ascii=False)


def section(text):
    label = QLabel(text)
    label.setObjectName("section")
    return label


def muted(text):
    label = QLabel(text)
    label.setObjectName("muted")
    label.setWordWrap(True)
    return label


def button(text, clicked, name=None):
    item = QPushButton(text)
    if name:
        item.setObjectName(name)
    item.clicked.connect(clicked)
    return item


class Bridge(QObject):
    ready = Signal(dict)
    result = Signal(str, object)
    failure = Signal(str, str)
    notice = Signal(str)
    stopped = Signal()
    peer_status = Signal(str)

    def __init__(self, db, scratch, *, daily=None, lifecycle=None):
        super().__init__()
        self.db, self.scratch = db, scratch
        self.daily = daily
        self.lifecycle = lifecycle or (
            daily.lifecycle if daily is not None else None)
        self.loop = None
        self.app = None
        self.stop_signal = None
        self.stop_requested = threading.Event()
        self.peer_task = None
        self.peer = None
        self.replica = None
        self.calls = set()
        self.chat_calls = {}
        # Written on the asyncio thread, read from the GUI thread.
        # loop_tick_at proves the event loop itself is still turning;
        # loop_activity names what it is doing.  Together they let a
        # slow status refresh distinguish "EVA is busy" from "EVA is
        # stuck" instead of guessing from the wait alone.
        self.loop_tick_at = None
        self.loop_activity = "起動中"
        self.close_phase = "終了処理"
        self.close_errors = []
        self.thread = threading.Thread(target=self._host, name="EVA asyncio", daemon=False)

    def _host(self):
        try:
            asyncio.run(self._run())
        except Exception as exc:
            if self.lifecycle is not None:
                self.lifecycle.record(
                    "startup_failed", route="bridge_startup",
                    reason=f"{type(exc).__name__}: {exc}")
            self.failure.emit("startup", f"{type(exc).__name__}: {exc}")
        finally:
            self.stopped.emit()

    async def _run(self):
        self.loop = asyncio.get_running_loop()
        self.app = (EVA(self.db, self.scratch, daily=self.daily) if self.daily is not None
                    else EVA(self.db, self.scratch))
        # Only a content-free signal crosses into the GUI event queue.
        self.app.assistant_notice = lambda _text: self.notice.emit(ASSISTANT_NOTICE)
        self.stop_signal = asyncio.Event()
        if self.stop_requested.is_set():
            self.stop_signal.set()
        heartbeat = asyncio.create_task(self._heartbeat())
        try:
            await self.app.start()
            self.ready.emit(self._snapshot(self.app))
            await self.stop_signal.wait()
        finally:
            # Bounded, failure-isolated shutdown: a stuck peer/call must
            # not keep the window (or the single-instance lock) alive
            # forever, and app.close() (the save) always gets its turn.
            # The heartbeat keeps running so the window can name the
            # phase it is waiting on instead of a bare "saving".
            self.close_phase = "画面からの操作の終了待ち"
            tasks = [task for task in [self.peer_task, *self.calls]
                     if task is not None and not task.done()]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout=4.)
            if self.replica:
                try:
                    self.replica.close()
                except Exception:
                    pass
            try:
                # app.close() bounds its own steps, but its final
                # synchronous save (checkpoint/backup) has no bound;
                # a wedged save must not keep the window and the
                # single-instance lock alive forever.  The owner can
                # still force-close sooner by closing again.
                await asyncio.wait_for(self.app.close(), timeout=45.)
            except Exception as exc:
                log.warning("EVA close failed: %s", exc)
                self.close_errors = [
                    f"close:{type(exc).__name__}:{exc}"[:300]]
            else:
                # Final-backup and other close-step failures must
                # reach the window and the exit code, not only logs.
                self.close_errors = list(
                    getattr(self.app, "close_errors", []) or [])
            finally:
                heartbeat.cancel()
                if self.lifecycle is not None and self.app is not None:
                    # The save sequence finished (or timed out /
                    # errored, said plainly in complete/errors).
                    # Absence of this line after a stop request is
                    # what marks a hang or kill during shutdown.
                    self.lifecycle.record(
                        "shutdown_completed", route="bridge_close",
                        detail={"complete": not self.close_errors,
                                "errors": list(self.close_errors)})

    async def _heartbeat(self):
        """Publish loop liveness and current activity for the GUI.

        If a synchronous section holds the loop, this task cannot run
        and loop_tick_at goes stale: that staleness, not the status
        wait alone, is the evidence that EVA itself is stuck.
        """
        while True:
            self.loop_tick_at = time.monotonic()
            app = self.app
            if app is not None:
                phase = getattr(app, "close_phase", None)
                if phase:
                    self.close_phase = phase
                try:
                    running = runtime_state(app).get("running") or []
                    sensors = getattr(getattr(app, "perception", None),
                                      "active", {}) or {}
                    voice = (sensors.get("microphone")
                             if sensors.get("microphone") in
                             ("対話を録音中", "認識中")
                             else sensors.get("speech"))
                    self.loop_activity = activity_label(
                        getattr(app, "sync_activity", None),
                        getattr(app, "chat_pending", None), bool(running),
                        voice=voice)
                except Exception:
                    # A failed label must not stop the tick itself:
                    # a stale tick is read as "EVA is stuck".
                    pass
            await asyncio.sleep(0.5)

    @staticmethod
    def _snapshot(app):
        return {**app.snapshot(), "gui_inference_runtime": runtime_state(app)}

    def call(self, name, method, *args, **kwargs):
        if not self.loop or not self.app or not self.stop_signal or self.stop_signal.is_set():
            return False

        is_chat = name.startswith("chat:")

        async def process():
            try:
                # The synchronous head of a call holds the loop; name
                # it so a waiting status refresh can say what EVA is
                # doing.  Snapshot labels itself more precisely inside.
                section = getattr(self.app, "sync_section", None)
                if section is not None and name != "snapshot":
                    with section("画面からの操作"):
                        value = method(self.app, *args, **kwargs)
                else:
                    value = method(self.app, *args, **kwargs)
                if asyncio.iscoroutine(value):
                    value = await value
                self.result.emit(name, value)
            except Exception as exc:
                self.failure.emit(name, f"{type(exc).__name__}: {exc}")

        def finished(task):
            self.calls.discard(task)
            if is_chat:
                self.chat_calls.pop(name, None)
                if task.cancelled() and not self.stop_requested.is_set():
                    self.failure.emit(name, "対話を中断しました")

        def schedule():
            if self.stop_signal.is_set():
                # call() already told the GUI the work was accepted;
                # dropping it silently left chat turns, the snapshot
                # refresh and the microphone capture waiting forever
                # on a result that would never arrive.
                self.failure.emit(name, "EVAの終了処理中のため実行できませんでした")
                return
            task = self.loop.create_task(process())
            self.calls.add(task)
            if is_chat:
                self.chat_calls[name] = task
            task.add_done_callback(finished)

        try:
            self.loop.call_soon_threadsafe(schedule)
        except RuntimeError:
            # The loop is already closed (bridge thread died).
            return False
        return True

    def cancel_chat(self, turns):
        def cancel():
            for turn in turns:
                task = self.chat_calls.get("chat:" + turn)
                if task:
                    task.cancel()
        if self.loop:
            self.loop.call_soon_threadsafe(cancel)

    def stop(self):
        self.stop_requested.set()
        if self.loop and self.stop_signal:
            self.loop.call_soon_threadsafe(self.stop_signal.set)

    async def attach_peer(self, app, url, device, token, cert, work):
        if self.peer_task:
            self.peer_task.cancel()
            await asyncio.gather(self.peer_task, return_exceptions=True)
        if self.replica:
            self.replica.close()
        self.replica = Replica(self.db.parent / "replicas" / (digest([url, device])[:18] + ".db"))
        self.peer = Peer(self.replica, url, device, token, ca=cert or None)

        async def run():
            try:
                await self.peer.run(jobs=(lambda role, payload: serve_job(role, payload, app.router, app.scratch))
                                    if work else None, status=self.peer_status.emit)
            except Exception as exc:
                self.peer_status.emit(str(exc))
        self.peer_task = asyncio.create_task(run())
        return "接続を開始しました"

    async def peer_snapshot(self, app):
        return self.replica.snapshot() if self.replica else None

    async def peer_observe(self, app, text):
        if not self.peer:
            raise RuntimeError("接続先の端末を設定してください")
        return await self.peer.observe(text, uid())


class DetailTable(QTableWidget):
    def __init__(self, headers, fields, details=None):
        super().__init__(0, len(headers))
        self.fields, self.details = fields, details
        self.cache = None
        self.setHorizontalHeaderLabels(headers)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(30)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setAlternatingRowColors(True)
        self.setMinimumHeight(115)
        self.setWordWrap(False)
        if details:
            self.itemSelectionChanged.connect(self.show_details)

    @staticmethod
    def _cell(record, field):
        try:
            value = field(record) if callable(field) else record.get(field)
            if value is None or type(value) is float and not math.isfinite(value):
                value = EMPTY
            elif isinstance(value, (dict, list, tuple)):
                value = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            return str(value).replace("\n", " ")
        except (KeyError, AttributeError, TypeError, ValueError, IndexError, OverflowError):
            # A malformed legacy field affects this cell only.
            return EMPTY

    def fill(self, rows):
        entries = record_pairs(rows)
        try:
            fingerprint = digest(entries)
        except (ValueError, TypeError):
            fingerprint = None  # Do not cache rows whose source cannot be fingerprinted.
        if fingerprint is not None and fingerprint == self.cache:
            return
        selected = self.record()
        selection = -1
        prior_updates = self.updatesEnabled()
        prior_signals = self.blockSignals(True)
        self.setUpdatesEnabled(False)
        try:
            self.setRowCount(len(entries))
            for number, (key, record) in enumerate(entries):
                for index, field in enumerate(self.fields):
                    entry = QTableWidgetItem(self._cell(record, field))
                    if index == 0:
                        entry.setData(Qt.ItemDataRole.UserRole, (key, record))
                    self.setItem(number, index, entry)
                if selected and selected[0] == key:
                    selection = number
            if selection >= 0:
                self.selectRow(selection)
            self.cache = fingerprint
        except Exception:
            self.cache = None
            raise
        finally:
            self.blockSignals(prior_signals)
            self.setUpdatesEnabled(prior_updates)
        if not prior_signals and self.details:
            self.show_details()

    def record(self):
        row = self.currentRow()
        entry = self.item(row, 0) if row >= 0 else None
        return entry.data(Qt.ItemDataRole.UserRole) if entry else None

    def show_details(self):
        pair = self.record()
        if pair and self.details:
            self.details.setPlainText(pretty({"id": pair[0], **as_mapping(pair[1])}))


def ask_fields(parent, title, fields):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(530)
    layout = QVBoxLayout(dialog)
    form = QFormLayout()
    layout.addLayout(form)
    widgets = {}
    for key, label, value, kind in fields:
        if kind == "check":
            control = QCheckBox()
            control.setChecked(value)
            getter = control.isChecked
        elif kind == "combo":
            control = QComboBox()
            options, default = value
            control.addItems(options)
            control.setCurrentText(default)
            getter = control.currentText
        elif kind == "multiline":
            control = QPlainTextEdit(value)
            control.setMinimumHeight(130)
            getter = control.toPlainText
        else:
            control = QLineEdit()
            control.setText(str(value or ""))
            if kind == "secret":
                control.setEchoMode(QLineEdit.EchoMode.Password)
            getter = control.text
        widgets[key] = getter
        form.addRow(label, control)
    controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    controls.accepted.connect(dialog.accept)
    controls.rejected.connect(dialog.reject)
    layout.addWidget(controls)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return {key: getter() for key, getter in widgets.items()}
    return None


class Window(QMainWindow):
    def __init__(self, db, scratch, *, daily=None, lifecycle=None):
        super().__init__()
        self.setWindowTitle("EVA")
        self.resize(1190, 835)
        self.setMinimumSize(890, 635)
        self.setWindowIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon))
        self.data = {}
        self.tables = {}
        self.chat_cache = None
        self.chat_inflight = set()
        self.last_reply = ""
        self._last_reply_episode = None
        self._memory_revision = None
        self._last_known_memory_revision = None
        self._pending_search = None
        self._memory_dialogs = {}
        self.really_closing = False
        self.startup_failed = False
        self.exit_code = 0
        self.bridge_dead = False
        self._bridge_ready = False
        self._startup_started_at = time.monotonic()
        self._problems_signature = None
        self._speech_retry_after = 0.
        self.snapshot_failures = 0
        self.snapshot_backoff_until = 0.
        self.snapshot_started_at = None
        self.snapshot_hung = False
        self.settings_dirty = False
        self._settings_loaded = False
        self._settings_programmatic = False
        self._voice_last_signature = None
        self._last_hidden_refresh = 0.
        self.refreshing = False
        self.synced = False
        self._paint_error_signature = None
        self.observer = None
        self.archive_inspector = None
        self.daily = daily
        self.lifecycle = lifecycle or (
            daily.lifecycle if daily is not None
            else LifecycleLog(Path(db).parent, uid()))
        self._stop_recorded = False
        self._speech_cursor = None
        self._desktop_voice_turn = None
        self._speech_queue = []
        self._speech_reading = False
        self._speech_playing = False
        self._speech_ignore_before = 0
        self._speech_generation = 0
        self.bridge = Bridge(db, scratch, daily=daily,
                             lifecycle=self.lifecycle)
        self.bridge.ready.connect(self._ready)
        self.bridge.result.connect(self._result)
        self.bridge.failure.connect(self._failure)
        self.bridge.notice.connect(self._notice)
        self.bridge.stopped.connect(self._stopped)
        self.bridge.peer_status.connect(lambda text: self.peer_line.setText(text))
        self.desktop_mascot = None
        self._build()
        self._tray()
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._refresh)
        self.refresh_timer.start(1700)
        if self.daily is not None:
            self.exit_timer = QTimer(self)
            self.exit_timer.timeout.connect(self._external_stop)
            self.exit_timer.start(700)
        self.bridge.thread.start()

    def _build(self):
        root = QWidget()
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.setCentralWidget(root)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(194)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 17, 15, 13)
        logo = QLabel("EVA")
        logo.setObjectName("logo")
        self.identity = muted("認知中枢を起動中")
        self.identity.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side.addWidget(logo)
        side.addWidget(self.identity)
        self.navigation = QListWidget()
        for _, text in PAGES:
            self.navigation.addItem(QListWidgetItem(text))
        self.navigation.currentRowChanged.connect(self._select_page)
        side.addWidget(self.navigation, 1)
        self.pause_button = button("一時停止", self._pause)
        side.addWidget(self.pause_button)
        side.addWidget(button("認知観測を開く", self._observe, name="openCognitiveObserver"))
        self.dashboard = sidebar
        if self.daily is not None:
            self.dashboard.hide()
        outer.addWidget(sidebar)
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(22, 14, 23, 13)
        column.setSpacing(10)
        top = QHBoxLayout()
        self.heading = QLabel("対話")
        self.heading.setObjectName("pageTitle")
        top.addWidget(self.heading)
        top.addStretch(1)
        self.indicator = QLabel("● 起動中")
        self.indicator.setObjectName("status")
        top.addWidget(self.indicator)
        if self.daily is not None:
            self.dashboard_button = button("管理画面", self._toggle_dashboard, name="characterDashboard")
            top.addWidget(self.dashboard_button)
        column.addLayout(top)
        self.stack = QStackedWidget()
        column.addWidget(self.stack, 1)
        outer.addWidget(content, 1)
        builders = (self._character_chat_page if self.daily is not None else self._chat_page, self._cognition_page, self._memory_page, self._research_page,
                    self._evolution_page, self._state_page, self._senses_page, self._models_page,
                    self._resources_page, self._devices_page, self._settings_page)
        for builder in builders:
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 2, 6, 2)
            layout.setSpacing(10)
            builder(layout)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.stack.addWidget(scroll)
        self.navigation.setCurrentRow(0)
        self.statusBar().showMessage("起動中")

    def show_startup(self):
        if self.daily is None:
            self.show()
            return
        if self.desktop_mascot is None:
            try:
                from .desktop_mascot import DesktopMascot
                self.desktop_mascot = DesktopMascot(self)
            except Exception as exc:
                # Missing mascot assets must not take the whole GUI down:
                # fall back to the management window with the reason.
                self.desktop_mascot = None
                self.showNormal()
                self.statusBar().showMessage(
                    f"マスコットを表示できませんでした（{type(exc).__name__}: {exc}）。"
                    "管理画面で続けます。", 12000)
                return
            self.desktop_mascot.set_ready(
                self.entry.isEnabled() and not self.startup_failed)
        self.desktop_mascot.show_desktop()

    def _show_management(self):
        if self.daily is not None and self.dashboard.isHidden():
            self._toggle_dashboard()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _show_dialogue_sources(self):
        self._show_management()
        self.navigation.setCurrentRow(0)

    def _open_dialogue_source(self, url):
        from ..research.edge_search import candidate_url
        value = url.toString()
        if value == candidate_url(value) and value in getattr(self, "_dialogue_links", ()):
            QDesktopServices.openUrl(url)

    def _toggle_dashboard(self):
        show = self.dashboard.isHidden()
        self.dashboard.setVisible(show)
        self.dashboard_button.setText("対話に戻る" if show else "管理画面")
        if not show:
            self.navigation.setCurrentRow(0)
            self.entry.setFocus()

    def _observe(self):
        if self.observer is None:
            self.observer = ObservationWindow(self.bridge, self.bridge.db, self)
            self.observer.update_memory_scope(self._memory_revision)
        self.observer.showNormal()
        self.observer.raise_()
        self.observer.activateWindow()

    def _tray(self):
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        menu = QMenu(self)
        show = QAction("EVAを表示", self)
        show.triggered.connect(self._restore)
        pause = QAction("一時停止／再開", self)
        pause.triggered.connect(self._pause)
        quit_action = QAction("EVAを終了", self)
        quit_action.triggered.connect(
            lambda _checked=False: self._quit(source="tray_menu"))
        menu.addAction(show)
        if self.daily is not None:
            management = QAction("管理画面を開く", self)
            management.triggered.connect(self._show_management)
            menu.addAction(management)
        for action in (pause, quit_action):
            menu.addAction(action)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda cause: self._restore()
            if cause in (QSystemTrayIcon.ActivationReason.DoubleClick, QSystemTrayIcon.ActivationReason.Trigger) else None)
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()

    def _select_page(self, number):
        if number >= 0:
            self.heading.setText(PAGES[number][1])
            self.stack.setCurrentIndex(number)

    def _table(self, layout, key, headers, fields, *, detail=None, name=None, min_height=None):
        if name:
            layout.addWidget(section(name))
        table = DetailTable(headers, fields, detail)
        if min_height:
            table.setMinimumHeight(min_height)
        self.tables[key] = table
        layout.addWidget(table, 1)
        return table

    def _details(self, height=105):
        item = QPlainTextEdit()
        item.setReadOnly(True)
        item.setMinimumHeight(height)
        return item

    def _bar(self, layout, actions):
        row = QHBoxLayout()
        for text, handler in actions:
            row.addWidget(button(text, handler))
        row.addStretch(1)
        layout.addLayout(row)

    def _send(self, name, fn, *args, **kwargs):
        if not self.bridge.call(name, fn, *args, **kwargs):
            if self.startup_failed or getattr(self, "bridge_dead", False):
                reason = "EVAが停止しているため送信できません。終了して再起動してください"
            elif self.really_closing:
                reason = "EVAの終了処理中のため送信できません"
            else:
                waited = int(time.monotonic()
                             - getattr(self, "_startup_started_at",
                                       time.monotonic()))
                reason = f"認知中枢を起動しています（{waited}秒経過）"
            self.statusBar().showMessage(reason, 3500)
            return False
        if name != "snapshot":
            self.statusBar().showMessage("処理中…")
        return True

    def _chat_page(self, layout):
        self.chat_models = muted("推論基盤を確認中")
        layout.addWidget(self.chat_models)
        self.chat_observation_state = muted("ファイル観測なし")
        self.chat_observation_state.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.chat_observation_state)
        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(False)
        self.transcript.setOpenLinks(False)
        self.transcript.anchorClicked.connect(self._open_dialogue_source)
        self.transcript.setMinimumHeight(325)
        layout.addWidget(self.transcript, 1)
        self.entry = QPlainTextEdit()
        self.entry.setPlaceholderText("EVAにメッセージを送る")
        self.entry.setMaximumHeight(110)
        self.entry.setMinimumHeight(72)
        layout.addWidget(self.entry)
        row = QHBoxLayout()
        row.addWidget(button("ファイルを観測", self._import_file))
        row.addWidget(button("音声で話す" if self.daily is not None else "音声入力",
                             self._voice_chat if self.daily is not None else lambda: self._capture("microphone")))
        row.addWidget(button("応答を読み上げ", self._speak))
        if self.daily is not None:
            row.addWidget(button("読み上げ停止", self._stop_speech))
        row.addWidget(button("EVAの質問に返答", self._reply_cognition, name="replyCognition"))
        row.addStretch(1)
        self.chat_button = button("送信", self._chat, "primary")
        row.addWidget(self.chat_button)
        row.addWidget(button("対話を中断", self._cancel_chat))
        layout.addLayout(row)

    def _character_chat_page(self, layout):
        from .daily_mascot import Mascot

        self.chat_models = muted("推論基盤を確認中")
        layout.addWidget(self.chat_models)
        row = QHBoxLayout()
        character = QFrame()
        character.setObjectName("characterConversation")
        character.setMaximumWidth(320)
        portrait = QVBoxLayout(character)
        portrait.addStretch(1)
        self.mascot = Mascot(character)
        self.mascot_status = muted("接続中…")
        self.mascot_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        portrait.addWidget(self.mascot, alignment=Qt.AlignmentFlag.AlignHCenter)
        portrait.addWidget(self.mascot_status)
        self.voice_button = button("EVAに話しかける", self._voice_chat, name="characterMicrophone")
        self.voice_button.setEnabled(False)
        portrait.addWidget(self.voice_button)
        portrait.addWidget(button("読み上げ停止", self._stop_speech))
        portrait.addStretch(1)
        row.addWidget(character, 1)

        pane = QWidget()
        conversation = QVBoxLayout(pane)
        conversation.setContentsMargins(0, 0, 0, 0)
        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(False)
        self.transcript.setOpenLinks(False)
        self.transcript.anchorClicked.connect(self._open_dialogue_source)
        self.transcript.setMinimumHeight(240)
        conversation.addWidget(self.transcript, 1)
        self.entry = QPlainTextEdit()
        self.entry.setPlaceholderText("EVAにメッセージを送る")
        self.entry.setMaximumHeight(110)
        self.entry.setMinimumHeight(72)
        self.entry.setEnabled(False)
        conversation.addWidget(self.entry)
        self.chat_observation_state = muted("ファイル観測なし")
        self.chat_observation_state.setTextFormat(Qt.TextFormat.PlainText)
        conversation.addWidget(self.chat_observation_state)
        actions = QHBoxLayout()
        actions.addWidget(button("ファイルを観測", self._import_file))
        actions.addWidget(button("応答を読み上げ", self._speak, name="readCharacterReply"))
        actions.addStretch(1)
        self.chat_button = button("送信", self._chat, "primary")
        self.chat_button.setEnabled(False)
        actions.addWidget(self.chat_button)
        actions.addWidget(button("対話を中断", self._cancel_chat))
        conversation.addLayout(actions)
        row.addWidget(pane, 3)
        layout.addLayout(row, 1)
        shortcut = QShortcut(QKeySequence("Ctrl+Return"), self.entry)
        shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        shortcut.activated.connect(self._chat)

    def _cognition_page(self, layout):
        self.current = muted("起動中")
        layout.addWidget(self.current)
        self.cognition_detail = self._details()
        detail = self.cognition_detail
        self._table(layout, "thoughts", ["機構", "活動", "仮説", "状態"],
            ["origin_module", lambda r: label_of(ACTIVITIES, r.get("proposed_activity")), "hypothesis",
             lambda r: label_of(STATUSES, r.get("status"))], detail=detail, name="思考候補", min_height=175)
        self._table(layout, "goals", ["目的", "進捗", "状態"], ["description", lambda r: rounded(r.get("progress"), 2),
            lambda r: label_of(STATUSES, r.get("status"))], detail=detail, name="目的")
        self._table(layout, "source_inquiries", ["観測資料", "照合対象", "判定"],
            [lambda r: as_mapping(r.get("source")).get("filename"), "module",
             lambda r: "照合待ち" if r.get("state") == "queued" else label_of(SOURCE_INQUIRY_LABELS,r.get("verdict"))],
            detail=detail, name="観測資料の自律照合", min_height=105)
        self._bar(layout, [("目的を編集", self._goal_edit), ("未解決の疑問", self._questions), ("共有認知", self._contributions),
                           ("認知イベントを見る", self._events), ("実行証跡", self._runtime_receipts)])
        layout.addWidget(detail)

    def _memory_page(self, layout):
        bar = QHBoxLayout()
        self.memory_query = QLineEdit()
        self.memory_query.setPlaceholderText("記憶を検索")
        self.memory_query.returnPressed.connect(self._search)
        bar.addWidget(self.memory_query, 1)
        bar.addWidget(button("検索", self._search, "primary"))
        bar.addWidget(button("最近の記憶", self._recent))
        bar.addWidget(button("概念の関係", self._relations))
        layout.addLayout(bar)
        self.memory_detail = self._details(135)
        self._table(layout, "episodes", ["種別", "記録", "日時"], ["kind", "text", "timestamp"],
                    detail=self.memory_detail, name="エピソード", min_height=158)
        self._table(layout, "claims", ["概念", "主張", "種別", "信頼度"],
                    ["subject", "value", "kind", lambda r: rounded(r.get("confidence"), 2)],
                    detail=self.memory_detail, name="知識と出典")
        self._table(layout, "cognition_memories", ["種別", "内容", "判定", "日時"],
                    ["label", "text", "judgement", "at"], detail=self.memory_detail, name="認知の経験と根拠")
        layout.addWidget(self.memory_detail)
        self.search_active = False

    def _research_page(self, layout):
        self.research_state = muted("Web調査の許可を確認中")
        layout.addWidget(self.research_state)
        self._bar(layout, [("公開資料を検索", self._research), ("公開URLを調査", self._research_url),
                           ("公開検索語を自律調査に登録", self._public_topic),
                           ("公開検索語の登録を取り消す", self._revoke_public_topic),
                           ("学習用データを登録", self._dataset)])
        detail = self._details(125)
        self._table(layout, "sources", ["題名", "提供元", "資料種別", "出典", "取得時刻"], ["title", "provider",
                    lambda r: {"bibliographic": "書誌", "abstract": "概要",
                               "full_text": "本文（抜粋）" if r.get("truncated") else "本文"}.get(
                        r.get("document_kind"), "旧版の記録"), "url", "retrieved_at"],
                    detail=detail, name="研究資料", min_height=145)
        self._table(layout, "experiments", ["汎化スコア", "現行スコア", "再現性", "評価"],
            [lambda r: rounded(r.get("score"), 4), lambda r: rounded(r.get("baseline_score"), 4),
             lambda r: ternary(r.get("repeatable"),"一致","失敗"), lambda r: ternary(r.get("passed"),"合格","不合格")],
            detail=detail, name="実験と評価", min_height=150)
        layout.addWidget(detail)

    def _evolution_page(self, layout):
        self.dna_line = muted("DNAを読み込み中")
        layout.addWidget(self.dna_line)
        self._bar(layout, [("継承能力を実行", self._skill), ("全DNAを表示", self._genome),
                           ("保存された評価の履歴", self._inspect_archive)])
        self.evolution_detail = self._details(130)
        self._table(layout, "evolution", ["対象能力", "候補の課題", "状態"], ["target_capability", "identified_problem",
             lambda r: label_of(STATUSES, r.get("status"))], detail=self.evolution_detail, name="進化候補")
        self._table(layout, "generations", ["世代", "状態", "日時"], ["generation",
             lambda r: label_of(STATUSES, r.get("status")), "created_at"], detail=self.evolution_detail, name="継承履歴")
        self._table(layout, "skills", ["能力", "入力", "出力", "獲得世代"], ["task", "input_type", "output_type",
                    "generation_acquired"], detail=self.evolution_detail, name="実行可能な能力")
        layout.addWidget(self.evolution_detail)

    def _inspect_archive(self):
        # No archive reader in the ordinary snapshots or Window.paint path.
        if self.archive_inspector is None:
            from .archive_inspection import ArchiveInspection
            self.archive_inspector = ArchiveInspection(self.bridge, self)
        opening = not self.archive_inspector.isVisible()
        self.archive_inspector.show()
        if opening:
            self.archive_inspector.load_first()

    def _state_page(self, layout):
        self.personality = muted("人格状態を読み込み中")
        layout.addWidget(self.personality)
        layout.addWidget(section("疑似感情"))
        grid = QGridLayout()
        self.emotion_bars = {}
        for i, (name, label) in enumerate(EMOTIONS.items()):
            indicator = QProgressBar()
            indicator.setRange(0, 100)
            self.emotion_bars[name] = indicator
            column = (i % 2) * 2
            grid.addWidget(QLabel(label), i // 2, column)
            grid.addWidget(indicator, i // 2, column + 1)
        layout.addLayout(grid)
        detail = self._details(100)
        self._table(layout, "interests", ["概念", "関心強度", "不確実性", "学習進捗"],
                    ["name", lambda r: rounded(r.get("strength"), 3), lambda r: rounded(r.get("uncertainty"), 3),
                     lambda r: rounded(r.get("learning_progress"), 3) if r.get("learning_status") == "measured" else "未測定"], detail=detail, name="関心")
        self._table(layout, "learning", ["課題", "方法", "試行数", "未知入力スコア"],
                    ["task", "method", "attempts", lambda r: rounded(r.get("holdout_score"), 4)], detail=detail, name="学習成果")
        layout.addWidget(detail)

    def _senses_page(self, layout):
        layout.addWidget(muted("許可を有効にした機器は、EVAが稼働中に定期観測します。画像の解釈と音声認識はローカルで処理します。"))
        grid = QGridLayout()
        self.sensor_status = {}
        self.sensor_checks = {}
        for i, sensor in enumerate(SENSORS):
            check = QCheckBox(SENSOR_NAMES[sensor])
            check.toggled.connect(lambda enabled, sensor=sensor: self._sensor_toggle(sensor, enabled))
            self.sensor_checks[sensor] = check
            state = muted("停止")
            self.sensor_status[sensor] = state
            grid.addWidget(check, i, 0)
            grid.addWidget(state, i, 1)
            grid.addWidget(button("今すぐ観測", lambda checked=False, sensor=sensor: self._capture(sensor)), i, 2)
        layout.addLayout(grid)
        self._bar(layout, [("機器とフォルダーを指定", self._sensor_config), ("音声認識モデルを指定", self._whisper),
                           ("ファイルを観測", self._import_file)])
        self.file_observation_state = muted("ファイル観測なし")
        self.file_observation_state.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.file_observation_state)
        self.audio_path = muted("")
        layout.addWidget(self.audio_path)
        layout.addStretch(1)

    def _models_page(self, layout):
        self._bar(layout, [("再検出", self._discover), ("接続先の追加", self._add_backend), ("ローカル互換APIの生成設定", self._edit_local_generation), ("GGUFを登録", self._gguf),
            ("選択した接続先を削除", self._remove_backend)])
        detail = self._details(130)
        self._table(layout, "backends", ["基盤", "接続先", "状態"], ["kind", "url",
            lambda r: label_of(STATUSES, r.get("status"))], detail=detail, name="推論基盤")
        self._bar(layout, [("活動別ルーティング", self._routes), ("モデルを計測", self._bench),
                           ("モデルの能力・有効化", self._model_opts), ("Ollamaをロード／解放", self._load_model)])
        self._table(layout, "models", ["モデル", "基盤", "利用可", "ロード", "能力"],
            ["display_name", "backend_kind", lambda r: ternary(r.get("availability"),"可","停止"),
             lambda r: ternary(r.get("loaded"),"済","未"),
             lambda r: ", ".join([*(k for k,v in as_mapping(r.get("capabilities")).items() if v is True),
                 *(["JSON: prompt（EVAで検証）"] if r.get("structured_mode")=="prompt"
                     and as_mapping(r.get("capabilities")).get("chat") else [])]) or EMPTY],
            detail=detail, name="モデル", min_height=190)
        layout.addWidget(detail)
        self.model_detail = detail

    def _resources_page(self, layout):
        bar = QHBoxLayout()
        self.resource_mode = QComboBox()
        self.resource_mode.addItems(MODES)
        self.resource_mode.activated.connect(lambda *_: self._resource_apply())
        bar.addWidget(QLabel("資源モード"))
        bar.addWidget(self.resource_mode)
        bar.addWidget(button("CUSTOMを編集", self._custom))
        bar.addStretch(1)
        layout.addLayout(bar)
        self.resources_view = self._details(245)
        layout.addWidget(self.resources_view, 1)
        layout.addWidget(muted("CPU・GPU・RAM・VRAMは調整目標です。同時実行数と入力サイズはEVA側で制御します。"))

    def _devices_page(self, layout):
        self.hub_line = muted("同期サーバー停止")
        layout.addWidget(self.hub_line)
        self._bar(layout, [("TLS同期サーバーを起動", self._start_hub), ("停止", self._stop_hub),
                           ("信頼する端末を登録", self._register_peer), ("登録を解除", self._revoke)])
        detail = self._details(125)
        self._table(layout, "devices", ["端末", "許可", "接続", "最終確認"], [
            "name", "roles", lambda r: ternary(r.get("connected"),"接続","切断"), "last_seen"],
            detail=detail, name="登録済み端末", min_height=150)
        self.peer_line = muted("同期先への接続なし")
        layout.addWidget(self.peer_line)
        self._bar(layout, [("同期先に接続", self._connect_peer), ("受信した共有記憶", self._replica),
                           ("観測を同期先に送る", self._peer_send)])
        layout.addWidget(detail)
        self.peer_detail = detail

    def _settings_page(self, layout):
        layout.addWidget(section("運用"))
        form = QFormLayout()
        self.settings_checks = {}
        labels = {"tray": "閉じたときにシステムトレイで継続", "initiative": "自発的対話を有効にする",
            "background_enabled": "バックグラウンド認知を実行", "allow_remote_chat": "対話データを登録済み外部推論へ送信可",
            "delegate_inference": "ローカル推論不可時に対話要求を登録端末へ委任",
            "delegate_experiments": "登録端末でDSL実験を再現（候補とテスト入力を共有）",
            "semantic_memory": "利用可能なローカルEmbeddingで検索",
            "background_reasoning": "バックグラウンドでモデル推論を併用", "web": "公開Web調査を許可"}
        if self.daily is not None:
            labels["voice_auto"] = "応答と自発的な発言を読み上げる"
        for key, label in labels.items():
            entry = QCheckBox(label)
            self.settings_checks[key] = entry
            form.addRow(entry)
        self.forecast_record = QCheckBox("隔離計算の予測と実測をローカルに記録する（任意）")
        self.forecast_record.setObjectName("recordCalculationForecasts")
        self.forecast_review = QCheckBox("再現した予測の不一致を1回だけローカルモデルで振り返る（任意）")
        self.forecast_review.setObjectName("reflectOnCalculationForecastMismatch")
        self.settings_checks[calculation_forecast.SETTING] = self.forecast_record
        self.settings_checks[prediction_origin.SETTING] = self.forecast_review
        self.forecast_record.toggled.connect(self._forecast_controls)
        self._forecast_controls(False)
        form.addRow(self.forecast_record)
        form.addRow(self.forecast_review)
        notes = muted("設定の保存後、新しい隔離計算だけが対象です。振り返りは通常の認知活動を優先し、"
                      "外部送信・能力の採用・学習を行いません。記録を無効にすると振り返りも無効になります。過去の記録は削除されません。")
        notes.setWordWrap(True)
        form.addRow(notes)
        self.notice_style = QComboBox()
        self.notice_style.addItem("対話画面", "chat")
        self.notice_style.addItem("システムトレイ通知", "tray")
        self.notice_style.addItem("通知なし", "silent")
        self.notice_interval = QSpinBox()
        self.notice_interval.setRange(10, 86400)
        form.addRow("自発対話の通知方法", self.notice_style)
        form.addRow("自発対話の最小間隔（秒）", self.notice_interval)
        self.web_arxiv = QCheckBox("arXivの公開プレプリント要旨も検索する")
        form.addRow(self.web_arxiv)
        self.web_contact = QLineEdit()
        self.web_contact.setPlaceholderText("Wikipedia検索に使うUser-Agent連絡先（任意）")
        form.addRow("Wikimedia用連絡先", self.web_contact)
        # Controls that only take effect under another switch are disabled
        # with the reason, instead of looking effective while doing nothing.
        self.web_arxiv.setToolTip("公開Web調査が有効なときだけ効きます")
        self.web_contact.setToolTip("公開Web調査が有効なときだけ効きます")
        self.notice_style.setToolTip("自発的対話が有効なときだけ効きます")
        self.notice_interval.setToolTip("自発的対話が有効なときだけ効きます")
        def couple():
            web_on = self.settings_checks["web"].isChecked()
            self.web_arxiv.setEnabled(web_on)
            self.web_contact.setEnabled(web_on)
            initiative_on = self.settings_checks["initiative"].isChecked()
            self.notice_style.setEnabled(initiative_on)
            self.notice_interval.setEnabled(initiative_on)
        self._couple_settings = couple
        for check in self.settings_checks.values():
            check.toggled.connect(lambda *_: self._mark_settings_dirty())
            check.toggled.connect(lambda *_: couple())
        self.web_arxiv.toggled.connect(lambda *_: self._mark_settings_dirty())
        self.web_contact.textChanged.connect(lambda *_: self._mark_settings_dirty())
        self.notice_style.currentIndexChanged.connect(lambda *_: self._mark_settings_dirty())
        self.notice_interval.valueChanged.connect(lambda *_: self._mark_settings_dirty())
        couple()
        layout.addLayout(form)
        self._bar(layout, [("設定を保存", self._save_settings), ("保存先を開く", self._open_data),
                           ("EVAを正常終了",
                            lambda _checked=False: self._quit(
                                source="settings_button"))])
        self.save_line = muted(str(self.bridge.db))
        layout.addWidget(self.save_line)
        layout.addStretch(1)

    def _ready(self, data):
        self._bridge_ready = True
        if self._apply_snapshot(data, initial=True):
            self.statusBar().showMessage("EVAを起動しました", 4000)

    def _invalidate_memory_caches(self):
        self.last_reply = ""
        self._last_reply_episode = None
        self._pending_search = None
        self.search_active = False
        self.chat_cache = None
        self.transcript.clear()
        for name in _MEMORY_GUI_TABLES:
            table = self.tables[name]
            # Do not route invalidation through the cell renderer or allow
            # selection callbacks to repopulate the shared detail panels.
            prior = table.blockSignals(True)
            try:
                table.clearSelection()
                table.setCurrentCell(-1, -1)
                table.setRowCount(0)
                table.cache = None
            finally:
                table.blockSignals(prior)
        self.memory_detail.clear()
        self.cognition_detail.clear()
        self.current.setText("認知状態を更新しています")
        self._clear_file_observations()

    def _clear_file_observations(self):
        for label in (self.chat_observation_state,self.file_observation_state):
            label.setText("ファイル観測なし")
            label.setToolTip("")

    def _apply_snapshot(self, data, *, initial=False):
        if self.really_closing:
            self.refreshing = False
            return False
        previous, synced = self.data, self.synced
        revision = revision_token(data.get("gui_memory_revision"))
        current = self._memory_revision
        floor = self._last_known_memory_revision
        if revision is not None and floor is not None:
            if any(a < b for a, b in zip(revision[:2], floor[:2])):
                self.refreshing = False
                return False  # Even an intervening unknown view cannot revive older authority.
            if revision[:2] == floor[:2] and (revision != floor or current is None):
                # A valid-looking cached snapshot cannot alone recover lost
                # authority. An explicit change can supply a new generation.
                revision = None
        if revision is not None:
            self._last_known_memory_revision = revision
        changed = revision != current
        # Set the active authority and discard prior projections before
        # rendering; exception recovery must not roll back authorization.
        if changed or revision is None:
            self._memory_revision = revision
            previous = _without_gui_memory(previous)
            self.data = previous
        if revision is None:
            data = _without_gui_memory(data)
        try:
            if changed or revision is None:
                # Nested Qt dialogs still receive the snapshot signal. Never leave
                # their old buffers visible, even if the main paint now fails.
                for detail in tuple(self._memory_dialogs):
                    detail.clear()
                if self.observer is not None:
                    self.observer.update_memory_scope(revision)
                self._invalidate_memory_caches()
            self._paint(data)
            for detail, project in tuple(self._memory_dialogs.items()):
                value = pretty(project(data))
                if detail.toPlainText() != value:
                    detail.setPlainText(value)
            if initial or not synced:
                self._load_settings()
        except Exception as error:
            self.data, self.synced = previous, synced
            if changed or revision is None:
                self._invalidate_memory_caches()
            self.chat_cache = None
            for table in self.tables.values():
                table.cache = None
                table.setUpdatesEnabled(True)
            signature = (type(error).__name__, str(error))
            if self._paint_error_signature != signature:
                log.exception("GUI snapshot could not be rendered; a later snapshot will retry")
            self._paint_error_signature = signature
            self.snapshot_failures += 1
            self.snapshot_backoff_until = time.monotonic() + min(
                30., 1.7 * 2 ** min(self.snapshot_failures, 4))
            self.statusBar().showMessage(
                f"画面の一部を更新できませんでした（{type(error).__name__}: {error}）。"
                "間隔を空けて再試行します。", 8000)
            self.indicator.setText(running_indicator(
                True, snapshot_failures=self.snapshot_failures))
            return False
        finally:
            self.refreshing = False
        if self._paint_error_signature:
            self.statusBar().showMessage("画面更新を再開しました", 3500)
        self._paint_error_signature = None
        self.snapshot_failures = 0
        self.snapshot_hung = False
        if getattr(self, "daily", None) is not None:
            if not self.entry.isEnabled() and data["identity"] and data["genome"]:
                self.entry.setEnabled(True)
                self.chat_button.setEnabled(True)
                self.voice_button.setEnabled(True)
                if self.isVisible():
                    self.entry.setFocus()
            if self.desktop_mascot is not None and self.entry.isEnabled() \
                    and not self.startup_failed:
                # A snapshot that arrived late (after the hang guard
                # disabled the mascot) must re-enable it even when the
                # text entry was already enabled; tying this to the
                # entry's disabled->enabled edge left it dead forever.
                self.desktop_mascot.set_ready(True)
            latest = data.get("speech_sequence", 0)
            if revision is None or changed and not initial:
                self._stop_speech()
            if self._speech_cursor is None or not data["settings"].get("voice_auto"):
                self._speech_cursor = latest
            if revision is not None and not self.chat_inflight:
                self._next_speech()
        return True

    def _snapshot_wait_message(self, waited, now):
        """(message, stuck) for a status refresh that is taking long."""
        tick = getattr(self.bridge, "loop_tick_at", None)
        # A synchronous section holds the event loop, so the heartbeat
        # cannot publish its name while it runs; read the plain
        # attribute the section itself writes, or the display says
        # "待機中" and advises a restart during named work.
        section = getattr(getattr(self.bridge, "app", None),
                          "sync_activity", None)
        activity = (section[0] if section else
                    getattr(self.bridge, "loop_activity", None))
        return snapshot_wait_message(
            waited, None if tick is None else now - tick, activity)

    def _refresh(self, *, immediate=False):
        if self.really_closing or self.startup_failed:
            return
        now = time.monotonic()
        if not getattr(self, "_bridge_ready", True) and not self.synced:
            # Startup used to be a bare "起動中" with no elapsed time,
            # and the refresh timer queued snapshots against an app
            # that had not finished starting.  Name the wait instead.
            waited = int(now - getattr(self, "_startup_started_at", now))
            if waited >= 5:
                message = f"EVAを起動しています（{waited}秒経過）"
                if waited >= 90:
                    message += "。長引いています。再起動を検討してください"
                self.indicator.setText("● 起動中")
                self.statusBar().showMessage(message, 4000)
                if self.desktop_mascot is not None:
                    self.desktop_mascot.show_error(message)
            return
        if self.refreshing:
            # A slow snapshot must not pile up queued snapshots behind
            # it, and the wait must say what is happening.  The bridge
            # heartbeat separates the two cases the old message merged:
            # EVA busy with a long piece of work (loop still turning)
            # and EVA itself stuck (heartbeat stale).  Restart is
            # advised only for the second, and only once it has lasted.
            if self.snapshot_started_at is not None:
                waited = now - self.snapshot_started_at
                if waited > 5:
                    message, stuck = self._snapshot_wait_message(waited, now)
                    self.snapshot_hung = stuck
                    self.indicator.setText(
                        "● EVA内部の処理が止まっています" if stuck
                        else "● EVAは処理中です")
                    self.statusBar().showMessage(message, 4000)
                    if self.desktop_mascot is not None:
                        # The mascot stays usable while EVA is merely
                        # busy; disabling it was part of the old harm.
                        self.desktop_mascot.show_error(message)
            return
        if now < self.snapshot_backoff_until and not immediate:
            return
        visible = (self.isVisible() and not self.isMinimized()
                   or (self.desktop_mascot is not None and self.desktop_mascot.isVisible())
                   or (self.observer is not None and self.observer.isVisible()))
        if not visible:
            # Tray-hidden: a full snapshot every 1.7s is wasted work.
            # Keep a slow heartbeat for speech/notice state.  An
            # immediate refresh (a spontaneous notice/speech arrived)
            # bypasses the heartbeat gate so it is reflected at once
            # instead of up to 30s late.
            if not immediate and now - self._last_hidden_refresh < 30:
                return
            self._last_hidden_refresh = now
        if self.bridge.call("snapshot", self.bridge._snapshot):
            self.refreshing = True
            self.snapshot_started_at = now

    def _result(self, name, value):
        if name == "desktop_listen" or name.startswith("desktop_listen:"):
            if self.desktop_mascot is not None:
                self.desktop_mascot.listened(
                    value, token=name.split(":", 1)[1] if ":" in name else None)
            self._next_speech()
            return
        if name.startswith("archive_inspection:"):
            return  # The optional inspector receives and handles its own result.
        if name == "observation_frame":
            if self.observer is not None:
                self.observer.accept(value)
            return
        if name == "snapshot":
            self.snapshot_started_at = None
            self._apply_snapshot(value)
            return
        if name == "settings":
            self.settings_dirty = False
            self.statusBar().showMessage("設定を保存しました", 4200)
            self._refresh()
            return
        if name == "speech_events":
            self._speech_reading = False
            if (value["revision"] == self._memory_revision and self._memory_revision is not None
                    and value["generation"] == self._speech_generation):
                self._speech_cursor = max(self._speech_cursor or 0, value["cursor"])
                self._speech_queue.extend((episode, text_hash) for seq, episode, text_hash in value["events"]
                                          if seq > self._speech_ignore_before)
                self._next_speech()
            return
        if name == "daily_speak":
            self._speech_playing = False
            self._next_speech()
            return
        if name.startswith("chat:"):
            self.chat_inflight.discard(name.split(":", 1)[1])
            self.chat_button.setEnabled(len(self.chat_inflight) < 8)
            # Display and speech are derived from a current snapshot, not
            # this queued string which has no current read witness.
        elif name.startswith("attach:"):
            self.statusBar().showMessage("添付資料を元の認知活動に紐付けました", 5000)
            self._refresh()
            return
        elif name.startswith("import:"):
            self.statusBar().showMessage("読み取り完了。認知処理の状態は観測欄に表示します", 4500)
            self._refresh()
            return
        elif name.startswith("search:"):
            if name != self._pending_search:
                return
            self._pending_search = None
            if self._memory_revision is None or value["revision"] != self._memory_revision:
                self._refresh()
                return
            self.search_active = True
            self.tables["episodes"].fill([(row["id"], row) for row in value["rows"]])
            self.memory_detail.setPlainText(f"検索結果 {len(value['rows'])} 件")
        elif name == "speak" and value is False:
            self.statusBar().showMessage("閲覧範囲を確認できなかったため読み上げませんでした", 4200)
            self._refresh()
            return
        elif name == "device_register":
            key, token = value
            text, _ = QInputDialog.getMultiLineText(self, "端末の登録情報", "接続先の端末にだけ渡してください",
                                                   f"端末ID: {key}\nトークン: {token}")
        elif name == "replica":
            self.peer_detail.setPlainText(pretty(value) if value else "同期先への接続が必要です")
        elif name == "benchmark":
            self.model_detail.setPlainText(pretty(value))
        elif name == "skill":
            self.evolution_detail.setPlainText(pretty(value))
        elif name in {"research", "url"}:
            issues = " · 応答なし " + ", ".join(value["provider_errors"]) if value.get("provider_errors") else ""
            self.statusBar().showMessage(f"資料 {len(value['sources'])} 件、主張 {len(value['claims'])} 件{issues}", 8500)
            self._refresh()
            return
        self.statusBar().showMessage("処理が完了しました", 4200)
        self._refresh()

    def _failure(self, name, error):
        if name == "desktop_listen" or name.startswith("desktop_listen:"):
            if self.desktop_mascot is not None:
                self.desktop_mascot.listened(
                    None, error,
                    token=name.split(":", 1)[1] if ":" in name else None)
            self._next_speech()
            return
        if name.startswith("archive_inspection:"):
            return  # The optional inspector receives and handles its own result.
        if name == "observation_frame":
            if self.observer is not None:
                self.observer.failed(error)
            return
        if name == "snapshot":
            self.refreshing = False
            self.snapshot_started_at = None
            self.snapshot_failures += 1
            # Exponential backoff instead of hammering every 1.7s.
            self.snapshot_backoff_until = time.monotonic() + min(
                30., 1.7 * 2 ** min(self.snapshot_failures, 4))
            self.statusBar().showMessage(
                f"状態取得に失敗しました（{error}）。間隔を空けて再試行します。", 8000)
            # Fast repeated failures left the last "稼働中／発話中"
            # on screen as if current.  Mark the display stale.
            self.indicator.setText(running_indicator(
                True, snapshot_failures=self.snapshot_failures))
            if getattr(self, "mascot_status", None) is not None:
                self.mascot_status.setText("状態不明（取得失敗）")
            if getattr(self, "desktop_mascot", None) is not None:
                self.desktop_mascot.show_error(
                    f"状態取得に失敗しました（{error}）。"
                    "画面は前回の状態を表示しています。")
            return
        if name == "daily_speak":
            self._speech_playing = False
            self._next_speech()
        if name == "speech_events":
            self._speech_reading = False
        if name == self._pending_search:
            self._pending_search = None
        if name.startswith("chat:"):
            failed_turn = name.split(":", 1)[1]
            self.chat_inflight.discard(failed_turn)
            if self._desktop_voice_turn == failed_turn:
                self._desktop_voice_turn = None
            self.chat_button.setEnabled(len(self.chat_inflight) < 8)
        self.statusBar().showMessage(error, 12000)
        if getattr(self, "desktop_mascot", None) is not None and (name.startswith("chat:") or name == "daily_speak"):
            self.desktop_mascot.show_error(error)
        if name == "startup":
            # Do not leave a dead window with disabled input: mark the
            # failure everywhere, then close so the owner can restart.
            self.startup_failed = True
            # Record the stop cause before the modal dialog: this
            # exit is a startup failure, not an external quit, and
            # the record must survive even if the dialog never
            # returns.  Once-only, like every stop request.
            self._request_stop(
                "startup_failed",
                reason=f"起動失敗のため終了した: {error}",
                reason_status="observed", source="bridge_startup")
            self.refresh_timer.stop()
            self.indicator.setText("● 起動に失敗")
            self.identity.setText("起動に失敗しました")
            for widget in (getattr(self, "entry", None),
                           getattr(self, "chat_button", None),
                           getattr(self, "voice_button", None)):
                if widget is not None:
                    widget.setEnabled(False)
            if self.desktop_mascot is not None:
                self.desktop_mascot.set_ready(False)
                self.desktop_mascot.show_error(f"起動に失敗: {error}")
            QMessageBox.critical(
                self, "EVA 起動エラー",
                f"{error}\n\nEVAを終了します。原因を直してから再起動してください。")
            self.really_closing = True
            self.tray.hide()
            if self.desktop_mascot is not None:
                self.desktop_mascot.close()
            QApplication.instance().quit()
            return
        self._refresh()

    def _paint(self, data):
        self.data = data
        self.synced = True
        identity, genome = data["identity"], data["genome"]
        if not identity or not genome:
            reason = "必要な記録がありません" if data.get("self_state_status") == "missing" else "自己状態の検証・読み取りに失敗"
            self.indicator.setText("● " + reason)
            return
        self.identity.setText(f"第 {genome['generation']} 世代\n{identity['id'][:8]} · {data['mode']}")
        running = data["settings"]["background_enabled"]
        self.pause_button.setText("一時停止" if running else "再開")
        self.indicator.setText(running_indicator(
            running,
            as_mapping(as_mapping(data.get("daily_status")).get(
                "loop_errors"))))
        active = data["workspace"].get("current")
        thought = dict(record_pairs(data.get("thoughts"))).get(active)
        overview = _runtime_label(data.get("gui_inference_runtime", {}))
        cognition = (f"活動中 · {thought.get('hypothesis') or EMPTY}" if thought else
                     "自律活動は待機中" if running else "自律活動は一時停止中")
        self.current.setText(f"{overview}  ／  {cognition}")
        if getattr(self, "daily", None) is not None:
            sensors = data.get("sensors", {})
            # Synthesis can take tens of seconds; showing "休止" or
            # "思考中" through it made a working voice look dead, and
            # recognition after capture was invisible too.
            phase = ("listening" if sensors.get("microphone") == "対話を録音中" else
                     "recognising" if sensors.get("microphone") == "認識中" else
                     "speaking" if sensors.get("speech") == "speaking" else
                     "preparing" if sensors.get("speech") == "preparing" else
                     "thinking" if thought or self.chat_inflight or data.get("daily_status", {}).get("activity") == "cognition_session"
                     else "rest")
            self.mascot.set_phase(phase)
            phase_label = {"rest": "休止", "listening": "聴取中",
                           "recognising": "認識中", "thinking": "思考中",
                           "preparing": "発話準備中", "speaking": "発話中"}[phase]
            self.mascot_status.setText(phase_label)
            desk = getattr(self, "desktop_mascot", None)
            if desk is not None:
                desk.set_phase(phase)
        self.dna_line.setText(f"第 {genome['generation']} 世代    DNA {genome['genome_id']}")
        self.dna_line.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        web = data.get("public_research", {})
        state = {"ready": "利用可", "storage_limit": "保存容量上限", "provider_busy": "調査中",
                 "cooldown": "次回調査まで待機", "permission_disabled": "未許可"}.get(web.get("state"), "未確認")
        providers = "・".join(web.get("providers_configured", []))
        self.research_state.setText(f"Web調査: {state} ／ 設定済み: {providers}。"
            "閲覧・PC操作に承認は不要です。できないのはパスワード突破・ログインと根幹理念の書き換えだけです。"
            if web.get("enabled") else "Web調査は停止中。設定から許可できます。")
        if daily := data.get("daily_status"):
            public = daily["public"]
            detail = {"disabled": "停止中", "requesting": "公開資料を取得中", "read": "公開資料を取得済み",
                      "no_new_evidence": "新規資料なし・休止", "waiting_provider": "公開資料の取得待ち",
                      "waiting_public_query": "検索語の材料待ち", "waiting": "待機中",
                      "error": "取得エラー", "disabled": "停止中"}
            labels = [f"{name} {detail.get(row.get('status'), '開始待ち')}"
                      + (" " + row["error"] if row.get("error") else "")
                      for name, row in public.get("providers", {}).items()]
            self.research_state.setText(" ／ ".join(labels) if labels else "公開調査は停止中")
        if daily := data.get("daily_status"):
            problems = []
            if daily.get("backup_failures"):
                problems.append(
                    f"バックアップ失敗が{daily['backup_failures']}回続いています"
                    f"（{daily.get('backup_error') or daily.get('backup')}）")
            elif daily.get("backup") == "budget_wait":
                problems.append("バックアップが容量待ちです")
            problems.extend(evaluation_status_messages(
                as_mapping(daily.get("evaluation"))))
            problems.extend(reranker_status_messages(
                as_mapping(daily.get("public"))))
            for loop, reason in as_mapping(daily.get("loop_errors")).items():
                problems.append(f"{loop}でエラー: {reason}")
            selfcheck = as_mapping(daily.get("selfcheck"))
            if selfcheck.get("overall") == "fail":
                for check in selfcheck.get("checks") or []:
                    if isinstance(check, dict) and not check.get("ok"):
                        problems.append(
                            f"自己点検で{check.get('label')}が失敗: "
                            f"{check.get('reason') or check.get('route')}")
            elif selfcheck.get("overall") == "running":
                problems.append("自己点検を実行中です")
            if daily.get("self_rewrite_pending"):
                problems.append(f"自己書き換え提案が{daily['self_rewrite_pending']}件審査待ちです")
            if daily.get("pc_approvals_pending"):
                problems.append(f"PC操作の承認待ちが{daily['pc_approvals_pending']}件あります")
            recovery = as_mapping(daily.get("recovery_notice"))
            if recovery.get("message"):
                problems.append(str(recovery["message"]))
            speech_notice = as_mapping(daily.get("speech_notice"))
            if speech_notice.get("message"):
                problems.append(str(speech_notice["message"]))
            if problems:
                self.chat_models.setToolTip("\n".join(problems))
                # Announce once per change: re-showing the same
                # problems on every 1.7s snapshot buried every other
                # status message (processing, errors, completions).
                signature = tuple(problems)
                if signature != getattr(self, "_problems_signature", None):
                    self._problems_signature = signature
                    self.statusBar().showMessage(
                        " / ".join(problems)[:300], 10000)
            else:
                self._problems_signature = None
            voice_last = as_mapping(daily.get("voice_last"))
            if voice_last:
                signature = (voice_last.get("at"), voice_last.get("text"),
                             voice_last.get("event"),
                             tuple(voice_last.get("events") or ()),
                             voice_last.get("truncated"),
                             voice_last.get("message"))
                if signature != self._voice_last_signature:
                    self._voice_last_signature = signature
                    heard = voice_last.get("text")
                    # A device switch / cut-off note is shown next to
                    # the heard text, not instead of it or not at all.
                    message = voice_last.get("message") or ""
                    note = (f"聞き取り: {heard}" + (f"（{message}）" if message else "")
                            if heard else
                            message or "音声を認識できませんでした")
                    self.mascot_status.setToolTip(note)
                    desk = getattr(self, "desktop_mascot", None)
                    if desk is not None:
                        desk.show_voice_result(note)
        model_count = sum(as_mapping(row).get("availability") is True and
                          as_mapping(as_mapping(row).get("capabilities")).get("chat") is True
                          for _, row in record_pairs(data.get("models")))
        self.chat_models.setText(f"対話モデル {model_count} 件利用可" if model_count else
            "推論モデルが見つかりません。Ollamaを起動するか、知能資源で llama.cpp または互換APIを接続してください。")
        if data.get("daily_status") and not model_count:
            waiting = [row for row in data.get("model_connection") or []
                       if isinstance(row, dict)
                       and row.get("status") != "online"]
            detail = " / ".join(
                str(row.get("url") or row.get("kind") or "")
                + (f"（{row['error']}）" if row.get("error") else "")
                + (f" 次の再接続まで約{row['retry_in_seconds']:.0f}秒"
                   if isinstance(row.get("retry_in_seconds"), (int, float))
                   else "")
                for row in waiting[:2])
            self.chat_models.setText(
                "モデル未接続（自動で再接続を試行中）"
                + (f": {detail}" if detail else "")
                + "。モデルサーバーを起動すると自動で繋がり再開します。")
            self.chat_models.setToolTip(detail)
            self.indicator.setText("● モデル未接続（再接続試行中）")
            if getattr(self, "mascot_status", None) is not None:
                self.mascot_status.setText("モデル接続待ち")
        for key, table in self.tables.items():
            if key == "episodes" and self.search_active:
                continue
            table.fill(data.get(key, []))
        for sensor, label in self.sensor_status.items():
            sensor_permission = as_mapping(as_mapping(data.get("permissions")).get(sensor))
            permission = sensor_permission.get("enabled")
            check = self.sensor_checks[sensor]
            signal_state = check.blockSignals(True)
            try:
                check.setChecked(permission is True)
            finally:
                check.blockSignals(signal_state)
            status = as_mapping(data.get("sensors")).get(sensor, "待機")
            route = sensor_permission.get("folder")
            error = as_mapping(as_mapping(data.get("sensor_errors")).get(sensor)).get("error")
            label.setText((status if permission is True else "停止" if permission is False else "状態不明") + (f" · {route}" if route else "") +
                          (f" · {error}" if error and permission else ""))
        observations = sorted(record_pairs(data.get("file_observations")),
                              key=lambda item: str(as_mapping(item[1].get("stages")).get("waiting") or ""), reverse=True)
        if observations:
            history = []
            for _, row in observations[:8]:
                summary = f"{row.get('filename') or EMPTY}：{label_of(STATE_LABELS,row.get('status')) or '状態不明'}"
                if "chunk_count" in row:
                    summary += f" · {row['chunk_count']}断片"
                if row.get("analysis_status") == "parse_failed":
                    summary += " · 構文解析不可（本文は参照可）"
                if row.get("error"):
                    summary += f" · {row['error']}"
                history.append(summary)
            stage_tip = "\n".join(f"{STATE_LABELS.get(k,k)}: {v}" for k, v in sorted(
                as_mapping(observations[0][1].get("stages")).items(), key=lambda pair: str(pair[1])))
            self.chat_observation_state.setText(history[0])
            self.file_observation_state.setText("\n".join(history))
            self.chat_observation_state.setToolTip(html.escape(stage_tip).replace("\n", "<br>"))
            self.file_observation_state.setToolTip(self.chat_observation_state.toolTip())
        else:
            self._clear_file_observations()
        self.audio_path.setText("音声認識モデル  " + (data["audio"].get("whisper_path") or "未設定"))
        for key, bar in self.emotion_bars.items():
            value = rounded(as_mapping(data.get("emotion")).get(key), 4)
            bar.setEnabled(value != UNKNOWN)
            bar.setFormat(UNKNOWN if value == UNKNOWN else "%p%")
            # The disabled bar does not assert a value for unmeasured data.
            bar.setValue(0 if value == UNKNOWN else round(value * 100))
        personality_labels = {"calmness": "穏やかさ", "reasoning": "理知性", "honesty": "誠実さ",
                              "human_interest": "人間への関心", "curiosity": "探究心", "self_inquiry": "自己探究"}
        self.personality.setText("人格状態 · " + "  /  ".join(
            f"{label} {rounded(as_mapping(data.get('personality')).get(name), 2)}" for name, label in personality_labels.items()))
        self.resource_mode.setCurrentText(data["mode"])
        resources = as_mapping(data.get("resources"))
        control = as_mapping(data.get("resource_control"))
        configured = as_mapping(control.get("configured"))
        reason_labels = {"host_ram_headroom_low":"OSの空きRAM不足","eva_ram_limit_reached":"EVAのRAM上限",
                         "gpu_memory_headroom_low":"実測VRAM空き容量不足","host_cpu_saturated":"ホストCPU飽和",
                         "host_cpu_above_target":"ホストCPUの負荷目標を超過"}
        reasons="、".join(reason_labels.get(x,x) for x in control.get("reasons",[])) or "なし"
        gpu_rows = resources.get("gpus", [])
        devices = [g for g in gpu_rows if isinstance(g,dict)] if isinstance(gpu_rows,list) else []
        device_usage = "\n".join(f"{g.get('name') or EMPTY}    GPU {metric(g.get('load'),0)}%"
                   f"    VRAM {metric(g.get('used_gib'))} / {metric(g.get('total_gib'))} GiB"
                   f"（空き {metric(g.get('free_gib'))} GiB）"
                   for g in devices) or "GPU情報を取得できません"
        summary = (f"CPU {metric(resources.get('cpu'),0)}%   {resources.get('physical_cores') or EMPTY}物理 / "
                   f"{resources.get('logical_cores') or EMPTY}論理コア\n{device_usage}\n"
                   f"RAM {metric(resources.get('ram_used_gib'))} / {metric(resources.get('ram_total_gib'))} GiB   "
                   f"EVA {metric(resources.get('eva_rss_gib'),2)} GiB\n"
                   f"ディスク空き {metric(resources.get('disk_free_gib'))} GiB   "
                   f"稼働データベース {metric(resources.get('database_mib'))} MiB\n\n"
                   f"資源保護の理由: {reasons} ｜ 自律活動: {'資源待ち' if control.get('background_blocked') else '資源制限による停止なし'}\n"
                   f"最終切替: {as_mapping(control.get('last_transition')).get('at',EMPTY)}\n"
                   "GPU/VRAMの目標は調整の目安で、ハードウェア上限ではありません。GPU使用率だけでは予算を下げません。\n"
                   "VRAM保護: 空き0.25 GiB以下が2回、復帰は0.50 GiB以上が2回。RAM保護: 空き0.50 GiB以下、復帰は1.00 GiB以上。\n"
                   "設定 → 実効（推論ごとの実送信値は認知観測の推論記録）\n"
                   + "\n".join(f"{RESOURCE_LABELS.get(key,key)}  {rounded(configured.get(key,value),3)} → {rounded(value,3)}"
                               for key, value in as_mapping(data.get("budget")).items()))
        if self.resources_view.toPlainText() != summary:
            self.resources_view.setPlainText(summary)
        hub = data["distributed"]["running"]
        self.hub_line.setText("TLS同期サーバー稼働中" if hub else "同期サーバー停止")
        turns = [(k,r) for k,r in record_pairs(data.get("conversation"))
                 if r.get("kind") in {"dialogue","assistant"} and isinstance(r.get("text"),str)]
        pending_ids = data.get("chat_pending", [])
        pending_ids = [x for x in pending_ids if isinstance(x,str)] if isinstance(pending_ids,list) else []
        voice_turn = getattr(self, "_desktop_voice_turn", None)
        if voice_turn and not self.chat_inflight and voice_turn not in pending_ids:
            answer = next(((key, row) for key, row in turns
                           if row["kind"] == "assistant" and not row.get("spontaneous")
                           and row.get("provenance", {}).get("conversation_event") == voice_turn), None)
            self._desktop_voice_turn = None
            if answer is not None and not answer[1].get("reply_failed") and not data["settings"].get("voice_auto"):
                self._speech_queue.append((answer[0], digest(answer[1]["text"])))
        fingerprint = digest([turns, pending_ids])
        if fingerprint != self.chat_cache:
            self.last_reply = ""
            self._last_reply_episode = None
            self._dialogue_links = set()
            self._last_reply_has_sources = False
            actual_episode_ids = {id(row):key for key,row in turns}
            paragraphs = []
            pending = set(pending_ids)
            for turn, message in ordered(list(reversed(turns))):
                person = "あなた" if message["kind"] == "dialogue" else ("EVA · 自発対話" if message.get("spontaneous") else "EVA")
                if message["kind"] == "assistant" and message.get("reply_failed"):
                    person += " · 応答生成に失敗（再送できます）"
                if message["kind"] == "assistant" and not message.get("reply_failed"):
                    self.last_reply = message["text"]
                    self._last_reply_episode = actual_episode_ids[id(message)]
                    self._last_reply_has_sources = bool(message.get("provenance", {}).get("dialogue_web_sources"))
                elif message["kind"] == "dialogue" and turn in pending:
                    person += " · 回答待ち"
                value = html.escape(message["text"]).replace("\n", "<br>")
                color = "#a7cbc0" if message["kind"] == "assistant" else "#aebfcb"
                paragraphs.append(f"""<p style="color:{color};margin-top:12px"><b>{person}</b></p>
                    <p style="color:#e9eff0;margin-bottom:14px">{value}</p>""")
                if message["kind"] == "assistant":
                    for source in message.get("provenance", {}).get("dialogue_web_sources", []):
                        from ..research.edge_search import source_paragraph_html
                        paragraph, link = source_paragraph_html(source)
                        if paragraph:
                            paragraphs.append(paragraph)
                        if link:
                            self._dialogue_links.add(link)
            self.transcript.setHtml("".join(paragraphs))
            scrollbar = self.transcript.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
            self.chat_cache = fingerprint
            desk = getattr(self, "desktop_mascot", None)
            if desk is not None:
                if desk.reply is None:
                    desk.reply = self.last_reply
                else:
                    desk.update_reply(self.last_reply)

    def _forecast_controls(self, recording):
        self.forecast_review.setEnabled(recording)
        if not recording:
            self.forecast_review.setChecked(False)

    def _mark_settings_dirty(self):
        # Only the owner's own edits count as unsaved changes.
        # Programmatic updates (loading a snapshot, the pause button
        # mirroring its state into the checkbox) must not dirty the
        # settings page, or the first load would be blocked by the
        # guard below and real settings would never appear.
        if not getattr(self, "_settings_programmatic", False):
            self.settings_dirty = True

    def _load_settings(self):
        if self.settings_dirty and getattr(self, "_settings_loaded", False):
            # Never overwrite unsaved edits with a snapshot reload.
            # The FIRST load is exempt: before it, the controls show
            # defaults, not the owner's settings, so a dirty flag
            # raised before the first snapshot must not suppress it.
            self.statusBar().showMessage(
                "未保存の設定変更があるため、画面の設定は上書きしませんでした。"
                "「設定を保存」で確定してください。", 6000)
            return
        settings = self.data["settings"]
        self._settings_programmatic = True
        try:
            for key, control in self.settings_checks.items():
                if key in (calculation_forecast.SETTING, prediction_origin.SETTING):
                    control.setChecked(settings.get(key) is True)
                else:
                    flag = self.data["permissions"]["web"].get("enabled", False) if key == "web" else settings.get(key, False)
                    control.setChecked(flag)
            self._forecast_controls(self.forecast_record.isChecked())
            self.notice_interval.setValue(settings["notification_interval"])
            self.notice_style.setCurrentIndex(self.notice_style.findData(settings["notification_style"]))
            self.web_arxiv.setChecked(self.data["permissions"]["web"].get("arxiv") is True)
            self.web_contact.setText(self.data["permissions"]["web"].get("wikimedia_contact", ""))
            if hasattr(self, "_couple_settings"):
                self._couple_settings()
        finally:
            self._settings_programmatic = False
        self.settings_dirty = False
        self._settings_loaded = True

    def _pause(self):
        if not self.synced:
            self.statusBar().showMessage(
                "まだ状態を取得できていないため、一時停止／再開できません。", 4500)
            return
        flag = not self.data["settings"]["background_enabled"]
        # Mirroring the pause state into the settings checkbox is not
        # an unsaved edit: the change is sent (saved) immediately.
        self._settings_programmatic = True
        try:
            self.settings_checks["background_enabled"].setChecked(flag)
        finally:
            self._settings_programmatic = False
        self._send("pause", lambda app: app.configure(background_enabled=flag))

    def _save_settings(self):
        flags = {key: check.isChecked() for key, check in self.settings_checks.items()}
        if not flags[calculation_forecast.SETTING]:
            self._forecast_controls(False)
            flags[prediction_origin.SETTING] = False
        web = flags.pop("web")
        contact = self.web_contact.text().strip()
        arxiv = self.web_arxiv.isChecked()
        settings = {**flags, "notification_interval": self.notice_interval.value(),
                    "notification_style": self.notice_style.currentData()}

        def save(app):
            with app.store.transaction():
                app.configure(**settings)
                app.store.put("permissions", "web", {**app.store.get("permissions","web",{}),
                    "enabled": web, "wikimedia_contact": contact, "arxiv": arxiv})
            if getattr(app, "daily", None) is not None:
                app.daily.permit(web and settings["background_enabled"])
        self._send("settings", save)

    def _open_data(self):
        if os.name == "nt":
            os.startfile(str(self.bridge.db.parent))
        else:
            self.statusBar().showMessage(str(self.bridge.db.parent), 4500)

    def _reply_cognition(self):
        questions=self.data.get("pending_human_questions",[])
        if not questions:
            self.statusBar().showMessage("現在、EVAからの返答待ちの質問はありません",4500)
            return
        q=questions[0]
        choice,ok=QInputDialog.getItem(self,"EVAの質問に返答",q["question"],
                                     ["本文で返答","テキスト資料を添付","回答せず進める"],0,False)
        if not ok:
            return
        if choice=="テキスト資料を添付":
            patterns=" ".join("*"+ext for ext in sorted(TEXT_EXT))
            path,_=QFileDialog.getOpenFileName(self,"この質問に紐付ける資料","",f"対応テキスト ({patterns})")
            if path:
                submit_cognition_attachment(self,q["id"],path)
            return
        if choice=="回答せず進める":
            self.entry.setPlainText("/保留 "+q["id"])
            self._chat()
            return
        text,ok=QInputDialog.getMultiLineText(self,"EVAの質問に返答",q["question"])
        if ok and text.strip():
            self.entry.setPlainText("/返答 "+q["id"]+" "+text.strip())
            self._chat()

    def _chat(self):
        if self._submit_chat(self.entry.toPlainText().strip()):
            self.entry.clear()

    def _submit_chat(self, text, *, desktop_readback=False, from_microphone=False):
        if not text:
            self.statusBar().showMessage("メッセージが空のため送信しませんでした。", 3500)
            return False
        if len(self.chat_inflight) >= 8:
            self.statusBar().showMessage(
                "送信中の対話が上限（8件）に達しています。応答を待つか中断してください。", 6000)
            if self.desktop_mascot is not None:
                self.desktop_mascot.show_error("送信中の対話が上限に達しています")
            return False
        if self.daily is not None:
            self._stop_speech()
        turn = uid()
        if not self._send("chat:"+turn, lambda app: app.chat(text, turn_id=turn, from_microphone=from_microphone)):
            return False
        self.chat_inflight.add(turn)
        if desktop_readback:
            self._desktop_voice_turn = turn
        self.chat_button.setEnabled(len(self.chat_inflight) < 8)
        self._refresh()
        return True

    def _voice_chat(self, *, desktop=False):
        if self.chat_inflight:
            self.statusBar().showMessage(
                "対話の応答待ちのため、音声入力は開始しませんでした。", 4500)
            return False
        self._stop_speech()
        turn = uid()
        if not self._send("chat:" + turn, lambda app: app.voice_chat(turn_id=turn)):
            return False
        self.chat_inflight.add(turn)
        if desktop:
            self._desktop_voice_turn = turn
        self.statusBar().showMessage("マイクに向かって話してください", 4500)
        return True

    def _cancel_chat(self):
        if self.chat_inflight:
            self.bridge.cancel_chat(tuple(self.chat_inflight))
            self.statusBar().showMessage("対話の中断を要求しました。", 4500)
        else:
            self.statusBar().showMessage("中断できる対話はありません。", 3500)

    def _capture(self, sensor):
        self._send("capture", lambda app: app.perception.capture(sensor))

    def _speak(self):
        if not (self.last_reply and self._last_reply_episode
                and self._memory_revision is not None):
            self.statusBar().showMessage(
                "読み上げられる応答がまだありません。", 4500)
            return
        if True:
            episode, text_hash, revision = self._last_reply_episode, digest(self.last_reply), self._memory_revision
            if getattr(self, "daily", None) is None:
                self._send("speak", lambda app: _speak_gui_memory(app, episode, text_hash, revision))
            else:
                self._speech_queue.append((episode, text_hash))
                self._next_speech()

    def _stop_speech(self):
        self._desktop_voice_turn = None
        self._speech_generation += 1
        self._speech_ignore_before = max(self._speech_ignore_before, self.data.get("speech_sequence", 0))
        self._speech_cursor = max(self._speech_cursor or 0, self._speech_ignore_before)
        self._speech_queue.clear()
        self.bridge.call("speech_stop", lambda app: app.perception.stop_speech())

    def _next_speech(self):
        revision = self._memory_revision
        if not revision or self._speech_playing or self.chat_inflight or self.really_closing:
            return
        if time.monotonic() < getattr(self, "_speech_retry_after", 0.):
            return
        if self._speech_queue:
            desk = getattr(self, "desktop_mascot", None)
            if desk is not None and desk.capture is not None:
                desk.capture.set()
                return
            episode, text_hash = self._speech_queue.pop(0)
            self._speech_playing = self.bridge.call("daily_speak",
                lambda app: _speak_gui_memory(app, episode, text_hash, revision))
            if not self._speech_playing:
                # A refused call used to drop the readback silently.
                self._speech_queue.insert(0, (episode, text_hash))
                self._speech_retry_after = time.monotonic() + 5.
                self.statusBar().showMessage(
                    "読み上げを開始できませんでした。少し待って再試行します。", 4500)
        elif (self.data.get("settings", {}).get("voice_auto") and not self._speech_reading
                and (self._speech_cursor or 0) < self.data.get("speech_sequence", 0)):
            self._speech_reading = self.bridge.call("speech_events", _speech_events, self._speech_cursor or 0,
                                                   revision, self._speech_generation)
            if not self._speech_reading:
                self._speech_retry_after = time.monotonic() + 5.

    def _import_file(self):
        patterns = " ".join("*" + ext for ext in sorted(TEXT_EXT))
        path, _ = QFileDialog.getOpenFileName(self, "観測するファイルを選ぶ", "",
            f"対応ファイル ({patterns} *.pdf *.jpg *.jpeg *.png *.webp *.wav *.mp3 *.flac *.mp4 *.mov *.mkv);;すべて (*)")
        if path:
            key = uid()
            if self._send("import:" + key, lambda app: app.observe_file(path, job_id=key)):
                self.chat_observation_state.setText(f"{Path(path).name}：観測待ち")
                self.file_observation_state.setText(self.chat_observation_state.text())
                self._refresh()

    def _search(self):
        query = self.memory_query.text().strip()
        if query:
            name="search:"+uid()
            if self._send(name, lambda app: _recall_gui_memory(app, query)):
                self._pending_search = name

    def _recent(self):
        self._pending_search = None
        self.search_active = False
        self.tables["episodes"].fill(self.data.get("episodes", []))

    def _events(self):
        self._show_json("最近の認知イベント", project=lambda data: dict(record_pairs(data.get("events"))))

    def _runtime_receipts(self):
        self._show_json("ローカル実行証跡", dict(self.data.get("runtime_receipts", [])))

    def _questions(self):
        self._show_json("未解決の疑問", project=lambda data: [
            row for row in data.get("workspace", {}).get("unresolved_questions", [])
            if isinstance(row, dict) and not row.get("resolved_at")])

    def _contributions(self):
        self._show_json("共有認知に残った各機構の思考", project=lambda data:
                        data.get("workspace", {}).get("contributions", []))

    def _relations(self):
        self.memory_detail.setPlainText(pretty(dict(self.data.get("relations", []))))

    def _goal_edit(self):
        selected = self.tables["goals"].record()
        if not selected:
            return
        key, record = selected
        actions = ["active", "hold", "review", "achieved", "abandoned", "split", "merge"]
        other_goals = {r["description"] + f" · {k[:6]}": k for k, r in self.data.get("goals", []) if k != key}
        args = ask_fields(self, "目的を編集", [
            ("action", "操作", ([STATUSES.get(a, {"split": "分割", "merge": "統合"}.get(a, a)) for a in actions],
                                STATUSES.get(record["status"], "活動中")), "combo"),
            ("description", "目的・分割先の文", record["description"], "text"),
            ("other", "統合する目的", ([""] + list(other_goals), ""), "combo"),
        ])
        if args:
            choices = {STATUSES.get(a, {"split": "分割", "merge": "統合"}.get(a, a)): a for a in actions}
            self._send("goal", lambda app: app.workspace.change_goal(
                key, choices[args["action"]], args["description"], other_goals.get(args["other"])))

    def _research(self):
        topic, ok = QInputDialog.getText(self, "公開資料を検索", "検索語")
        if ok and topic.strip():
            self._send("research", lambda app: app.research.investigate(topic, manual=True))

    def _public_topic(self):
        self._change_public_topic(approved=True)

    def _revoke_public_topic(self):
        self._change_public_topic(approved=False)

    def _change_public_topic(self, *, approved):
        title = "公開検索語を自律調査に登録" if approved else "公開検索語の登録を取り消す"
        prompt = ("外部の公開文献サービスへ送信してよい検索語のみ入力（105文字以内・非公開情報不可）"
                  if approved else "登録時と同じ検索語を入力")
        topic, ok = QInputDialog.getText(self, title, prompt)
        if ok and topic.strip():
            def change(app):
                app.research.set_public_topic(topic, approved=approved)
                app.activity_sleep.set()
                return {"status": "registered" if approved else "revoked"}
            self._send("public_topic", change)

    def _research_url(self):
        values = ask_fields(self, "公開URLを調査", [("url", "HTTPS URL", "", "text"), ("topic", "調査の対象", "", "text")])
        if values and values["url"].strip():
            self._send("url", lambda app: app.research.investigate(
                values["topic"] or values["url"], url=values["url"], manual=True))

    def _dataset(self):
        filename, _ = QFileDialog.getOpenFileName(self, "学習例と評価例のJSONを選ぶ", "", "JSON (*.json)")
        if filename:
            def load(app):
                path = Path(filename)
                if path.stat().st_size > 256_000:
                    raise ValueError("データセットの上限は256 KBです")
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(data, dict) or not data.get("key") or data["key"].startswith("lab:"):
                    raise ValueError("データセットに有効なキーを指定してください")
                task = Task(**data)
                app.evolution.register_task(task)
                app.activity_sleep.set()
            self._send("dataset", load)

    def _skill(self):
        selected = self.tables["skills"].record()
        if not selected:
            self.statusBar().showMessage("実行する能力を表から選択してください", 4900)
            return
        key, record = selected
        text, ok = QInputDialog.getMultiLineText(self, "継承能力を実行", f"JSON形式の入力 · {record['input_type']}")
        if ok:
            self._send("skill", lambda app: {"入力": json.loads(text), "結果": app.use_skill_for_user(key, json.loads(text))})

    def _genome(self):
        self._show_json("現在のDNA", self.data.get("genome", {}))

    def _show_json(self, title, record=None, *, project=None):
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(780, 520)
        layout = QVBoxLayout(dialog)
        detail = self._details()
        detail.setPlainText(pretty(project(self.data) if project is not None else record))
        layout.addWidget(detail, 1)
        controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        controls.rejected.connect(dialog.reject)
        layout.addWidget(controls)
        if project is not None:
            self._memory_dialogs[detail] = project
        try:
            dialog.exec()
        finally:
            self._memory_dialogs.pop(detail, None)
            detail.clear()
            dialog.deleteLater()

    def _sensor_toggle(self, sensor, enabled):
        self._send("sensor", lambda app: app.perception.configure(sensor, enabled))

    def _sensor_config(self):
        permissions = self.data.get("permissions", {})
        fields = [(name, f"{SENSOR_NAMES[name]}の機器番号", permissions.get(name, {}).get("device"), "text")
                  for name in ("screen", "camera", "microphone")]
        values = ask_fields(self, "機器番号と監視フォルダー", [
            *fields, ("files", "許可するフォルダーの絶対パス", permissions.get("files", {}).get("folder", ""), "text")])
        if values:
            def change(app):
                with app.store.transaction():
                    for sensor in ("screen", "camera", "microphone"):
                        device = int(values[sensor]) if values[sensor].strip() else None
                        app.perception.configure(sensor, app.perception.allowed(sensor), device=device)
                    app.perception.configure("files", app.perception.allowed("files"), folder=values["files"].strip())
            self._send("sensor", change)

    def _whisper(self):
        path = QFileDialog.getExistingDirectory(self, "faster-whisperの既存モデルフォルダーを選択")
        if path:
            self._send("audio", lambda app: app.store.put("operational", "audio", {"whisper_path": path, "language": None}))

    def _discover(self):
        self._send("discover", lambda app: app.registry.refresh())

    def _add_backend(self):
        val = ask_fields(self, "推論基盤を接続", [
            ("kind", "基盤", (["llama.cpp", "ollama", "compatible"], "llama.cpp"), "combo"),
            ("url", "接続先URL", "http://127.0.0.1:8080", "text"),
            ("key_env", "APIキーの環境変数名", "", "text"),
            ("allow_remote", "外部接続を許可", False, "check"),
            ("schema_format", "構造化出力（LAMQは prompt）",
             (["json_schema", "json_object", "prompt"], "json_schema"), "combo"),
            ("reasoning_effort", "推論強度（ローカル互換API）", (["", "low", "medium", "high"], ""), "combo"),
            ("generation_timeout", "生成待ち秒（空欄=既定）", "", "text"),
            ("generation_tokens", "生成トークン枠（空欄=既定）", "", "text"),
        ])
        if val:
            async def add(app):
                app.registry.configure(**val)
                return await app.registry.refresh()
            self._send("backend", add)

    def _edit_local_generation(self):
        selected=self.tables["backends"].record()
        if not selected or selected[1].get("kind")!="compatible" or not selected[1].get("local"):
            self.statusBar().showMessage("一覧からローカル互換APIの接続先を選んでください",5000)
            return
        key,record=selected
        val=ask_fields(self,"ローカル互換APIの生成設定",[
            ("reasoning_effort","推論強度",(["","low","medium","high"], record.get("reasoning_effort","")),"combo"),
            ("generation_timeout","生成待ち秒（空欄=既定）",str(record.get("generation_timeout") or ""),"text"),
            ("generation_tokens","生成トークン枠（空欄=既定）",str(record.get("generation_tokens") or ""),"text"),
        ])
        if val:
            async def save(app):
                app.registry.configure("compatible",record["url"],key=key,allow_remote=record.get("allow_remote",False),
                    key_env=record.get("key_env",""),enabled=record.get("enabled",True),
                    schema_format=record.get("schema_format"),**val)
                return await app.registry.refresh()
            self._send("backend",save)

    def _remove_backend(self):
        row = self.tables["backends"].record()
        if row:
            self._send("backend_delete", lambda app: app.registry.remove(row[0]))

    def _gguf(self):
        path, _ = QFileDialog.getOpenFileName(self, "既存のGGUFモデルを選択", "", "GGUF (*.gguf);;すべて (*)")
        if not path:
            return
        val = ask_fields(self, "llama.cpp起動設定", [
            ("executable", "llama-server.exeの絶対パス（PATH設定済みなら空欄）", "", "text"),
            ("projector", "視覚プロジェクターGGUF（任意）", "", "text"),
            ("embedding", "Embeddingサーバーとして起動", False, "check"),
            ("gpu_layers", "GPUに割り当てる層数", "0", "text"),
            ("context", "コンテキスト長", "4096", "text"),
        ])
        if val:
            async def start(app):
                await app.registry.start_gguf(path, val["executable"] or None,
                    projector=val["projector"] or None, embedding=val["embedding"],
                    gpu_layers=int(val["gpu_layers"]), context=int(val["context"]))
                return await app.registry.refresh()
            self._send("gguf", start)

    def _routes(self):
        assigned = self.data.get("backend_settings", {})
        models = {f"{row['display_name']} · {row['backend_kind']} · {key[:5]}": key for key, row in self.data.get("models", [])}
        names = {key: name for name, key in models.items()}
        tasks = {"chat": "対話", "think": "内部思考", "extract": "情報抽出", "research": "研究",
                 "vision": "画像・映像", "embed": "埋め込み"}
        labels = list(models)
        lead = assigned.get("backend_priority", "llama.cpp")
        fields = [("backend_priority", "優先推論基盤", (["llama.cpp", "ollama", "compatible"], lead), "combo"),
                  ("auto", "モデルを自動選択", assigned.get("auto", True), "check"),
                  ("fallback", "代替モデル", ([""] + labels, names.get(assigned.get("fallback"), "")), "combo")]
        for task, name in tasks.items():
            fields.append((task, name, ([""] + labels, names.get(assigned.get("routes", {}).get(task), "")), "combo"))
        val = ask_fields(self, "活動別ルーティング", fields)
        if val:
            output = {"auto": val["auto"], "backend_priority": val["backend_priority"], "fallback": models.get(val["fallback"]),
                      "routes": {task: models[val[task]] for task in tasks if val[task] in models}}
            self._send("routes", lambda app: app.store.put("operational", "inference", output))

    def _bench(self):
        record = self.tables["models"].record()
        if record:
            self._send("benchmark", lambda app: benchmark(app.router, record[0]))

    def _model_opts(self):
        selected = self.tables["models"].record()
        if not selected:
            return
        key, record = selected
        fields = [("enabled", "ルーティング候補に含める", not record.get("disabled"), "check"),
                  ("overrides", "能力の上書き（JSON）", record.get("overrides") and pretty(record["overrides"]) or "{}",
                   "multiline")]
        val = ask_fields(self, record["display_name"], fields)
        if val:
            async def options(app):
                app.registry.model_options(key, disabled=not val["enabled"], overrides=json.loads(val["overrides"]))
                return await app.registry.refresh()
            self._send("capabilities", options)

    def _load_model(self):
        selected = self.tables["models"].record()
        if not selected:
            return
        _, record = selected
        async def change(app):
            backend = app.registry.backends[record["backend_id"]]
            await backend.set_loaded(record["model_id"], not record.get("loaded"))
            await app.registry.refresh()
        self._send("model_load", change)

    def _resource_apply(self):
        mode = self.resource_mode.currentText()
        self._send("resource", lambda app: app.resources.configure(mode))

    def _custom(self):
        active = self.data.get("resource_settings", {})
        defaults = active.get("custom", vars(Budget()))
        fields = [(key, RESOURCE_LABELS[key], value, "text") for key, value in defaults.items()]
        val = ask_fields(self, "CUSTOM 計算資源", fields)
        if val:
            def apply(app):
                values = {key: type(defaults[key])(val[key]) for key in defaults}
                return app.resources.configure("CUSTOM", values)
            self._send("resource", apply)

    def _start_hub(self):
        args = ask_fields(self, "TLS同期サーバー", [
            ("host", "待受アドレス", "127.0.0.1", "text"), ("port", "ポート", 8769, "text"),
            ("cert", "証明書 PEM", "", "text"), ("key", "秘密鍵 PEM", "", "text"),
        ])
        if args:
            self._send("hub", lambda app: app.hub.start(args["host"], int(args["port"]), args["cert"], args["key"]))

    def _stop_hub(self):
        self._send("hub", lambda app: app.hub.close())

    def _register_peer(self):
        config = ask_fields(self, "信頼する端末の登録", [("name", "端末名", "", "text"), ("observe", "観測の送信を許可", False, "check"),
            ("infer", "対話推論の分担", False, "check"), ("experiment", "内部実験の分担", False, "check")])
        if config:
            roles = [key for key in ("observe", "infer", "experiment") if config[key]]
            self._send("device_register", lambda app: app.hub.register(config["name"], roles))

    def _revoke(self):
        record = self.tables["devices"].record()
        if record:
            self._send("revoke", lambda app: app.hub.revoke(record[0]))

    def _connect_peer(self):
        config = ask_fields(self, "EVAの同期先に接続", [
            ("url", "同期先", "wss://127.0.0.1:8769/eva/sync", "text"), ("device", "端末ID", "", "text"),
            ("token", "登録時のトークン", "", "secret"), ("cert", "信頼するCA証明書 PEM（任意）", "", "text"),
            ("work", "内部実験・推論の要求を処理", False, "check"),
        ])
        if config:
            self._send("peer", self.bridge.attach_peer, **config)

    def _replica(self):
        self._send("replica", self.bridge.peer_snapshot)

    def _peer_send(self):
        value, ok = QInputDialog.getMultiLineText(self, "同期先へ観測を送信", "送信する観測内容")
        if ok and value.strip():
            self._send("peer_observation", self.bridge.peer_observe, value)

    def _notice(self, _value):
        if self.chat_inflight:
            return
        style = self.data.get("settings", {}).get("notification_style", "chat")
        if style == "tray" and QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.showMessage("EVA", ASSISTANT_NOTICE, QSystemTrayIcon.MessageIcon.Information, 5000)
        elif style == "chat":
            self.statusBar().showMessage(ASSISTANT_NOTICE, 6500)
        self._refresh(immediate=True)

    def _restore(self):
        if self.desktop_mascot is not None:
            self.show_startup()
            return
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _request_stop(self, route, *, reason=None, source=None,
                      reason_status=None, detail=None):
        """Append the stop request once, with its route, before any
        shutdown work starts -- if shutdown then hangs or the
        process is killed, the request and its origin survive.
        Routes with no caller-supplied reason get the observed
        fact for that route from the lifecycle log, never blank."""
        if self._stop_recorded:
            return
        self._stop_recorded = True
        self.lifecycle.record("stop_requested", route=route,
                              reason=reason, source=source,
                              reason_status=reason_status,
                              detail=detail)

    def _quit(self, route="gui_quit", *, source=None):
        # QAction.triggered / QPushButton.clicked pass a bool
        # positionally; it must not become the recorded route.
        self._request_stop(route if isinstance(route, str) else "gui_quit",
                           source=source)
        self.really_closing = True
        self.close()

    def _external_stop(self):
        if self.really_closing:
            return
        request = self.daily.stop_request()
        if request is not None:
            caller = request.get("caller")
            self._request_stop(
                "stop_file", reason=request.get("reason"),
                reason_status=request.get("reason_status"),
                source=request.get("requested_by") or "daily-stop.json",
                detail={"caller": caller}
                if isinstance(caller, dict) else None)
            self._quit(route="stop_file")

    def _stopped(self):
        if self.desktop_mascot is not None:
            self.desktop_mascot.set_ready(False)
            self.desktop_mascot.set_phase("rest")
        if getattr(self, "mascot_status", None) is not None:
            self.mascot_status.setText("停止")
        close_errors = list(getattr(self.bridge, "close_errors", [])
                            or [])
        if close_errors:
            self.exit_code = 1
        if self.really_closing or self.startup_failed:
            if close_errors and not self.startup_failed:
                QMessageBox.critical(
                    self, "EVA 終了時の保存エラー",
                    "終了処理で失敗がありました。状態の保存や"
                    "バックアップが完了していない可能性があります。\n\n"
                    + "\n".join(close_errors))
            self.tray.hide()
            QApplication.instance().quit()
            return
        # The bridge thread died on its own: the window used to keep
        # showing the last snapshot as if EVA were still running.
        self.bridge_dead = True
        self.lifecycle.record("bridge_died", route="bridge_thread")
        self.refresh_timer.stop()
        self.indicator.setText("● EVAが停止しました")
        self.identity.setText("停止しました")
        for widget in (getattr(self, "entry", None),
                       getattr(self, "chat_button", None),
                       getattr(self, "voice_button", None)):
            if widget is not None:
                widget.setEnabled(False)
        message = "EVA内部の処理が停止しました。終了して再起動してください。"
        self.statusBar().showMessage(message, 15000)
        if self.desktop_mascot is not None:
            self.desktop_mascot.show_error(message)

    def _close_wait_message(self):
        now = time.monotonic()
        waited = int(now - getattr(self, "_close_started_at", now))
        phase = getattr(self.bridge, "close_phase", "終了処理")
        tick = getattr(self.bridge, "loop_tick_at", None)
        if tick is not None and now - tick > 5:
            # The phase name itself is stale when the loop no longer
            # turns; say so instead of presenting it as current.
            phase += f"（内部の応答が{int(now - tick)}秒ありません）"
        message = (f"EVAを終了しています: {phase}（{waited}秒経過。"
                   "もう一度閉じると待たずに終了）")
        if waited >= 30:
            message += "。保存が長引いています"
        self.statusBar().showMessage(message)
        if self.desktop_mascot is not None:
            self.desktop_mascot.show_error(message)

    def closeEvent(self, event: QCloseEvent):
        if not self.really_closing and self.desktop_mascot is not None:
            self.hide()
            self.show_startup()
            event.ignore()
            return
        if not self.really_closing and self.data.get("settings", {}).get("tray") and self.tray.isVisible():
            self.hide()
            event.ignore()
            return
        if getattr(self, "_close_waiting", False) and \
                self.bridge.thread.is_alive():
            # The owner closed again while saving: honour it instead of
            # trapping them in a window that may be stuck shutting down.
            # The store is WAL/checkpointed per write, so this risks at
            # most the final backup, not the saved state itself.
            # Recorded as its own escalation, bypassing the once-only
            # guard: this is the force-close route, distinct from
            # the original stop request.
            # No reason passed: the lifecycle log fills in this
            # route's observed fact, marked reason_status=observed.
            self.lifecycle.record("stop_requested",
                                  route="gui_force_close",
                                  source="window_close")
            self.statusBar().showMessage("保存を待たずに終了します")
            self.tray.hide()
            event.accept()
            QApplication.instance().quit()
            return
        # Window X / OS session close that did not come through
        # _quit: still a stop request, route gui_close.  No-op if
        # _quit or the stop file already recorded one.
        self._request_stop("gui_close", source="window_close")
        self.really_closing = True
        if self.desktop_mascot is not None:
            self.desktop_mascot.close()
        if self.observer is not None:
            self.observer.close()
        if self.archive_inspector is not None:
            self.archive_inspector.close()
        if self.bridge.thread.is_alive():
            self._close_waiting = True
            self._close_started_at = time.monotonic()
            self._close_wait_message()
            if getattr(self, "_close_timer", None) is None:
                self._close_timer = QTimer(self)
                self._close_timer.timeout.connect(self._close_wait_message)
            self._close_timer.start(500)
            self.bridge.stop()
            event.ignore()
            return
        self.tray.hide()
        event.accept()
        QApplication.instance().quit()


def run_gui(database, scratch, *, daily=None):
    qt = QApplication.instance() or QApplication(sys.argv[:1])
    qt.setApplicationName("EVA")
    qt.setQuitOnLastWindowClosed(False)
    qt.setStyleSheet(STYLE)
    lifecycle = (daily.lifecycle if daily is not None
                 else LifecycleLog(Path(database).parent, uid()))
    status_at = None
    if daily is not None:
        # Read before this run overwrites it: the previous run's
        # last daily-status timestamp bounds when it was last alive.
        try:
            status = json.loads((daily.directory / "daily-status.json")
                                .read_text(encoding="utf-8"))
            if isinstance(status, dict):
                status_at = status.get("at")
        except (OSError, ValueError):
            status_at = None
    record_start(lifecycle,
                 route="daily_gui" if daily is not None else "gui",
                 status_at=status_at)

    window = None

    def about_to_quit():
        # Quit that never passed through _quit/closeEvent/stop
        # file.  A startup failure is named as itself, never as
        # an external quit; anything else is recorded as the
        # observed Qt signal, with the external cause unconfirmed
        # rather than asserted.
        if lifecycle.stop_recorded:
            return
        if lifecycle.startup_failed or \
                getattr(window, "startup_failed", False):
            lifecycle.record("stop_requested",
                             route="startup_failed",
                             reason_status="observed",
                             source="bridge_startup")
        else:
            lifecycle.record("stop_requested",
                             route="qt_about_to_quit", source="qt")

    qt.aboutToQuit.connect(about_to_quit)
    window = Window(database, scratch, daily=daily, lifecycle=lifecycle)
    window.show_startup()
    if daily is not None and os.environ.get("EVA_DESKTOP_SPEECH") == "aivis":
        from ..perception.aivis import warm
        warm()
    code = qt.exec()
    exit_code = code or getattr(window, "exit_code", 0)
    lifecycle.record("exit_completed", route="gui_exit",
                     detail={"exit_code": exit_code,
                             "close_errors": list(
                                 getattr(window.bridge,
                                         "close_errors", []) or [])})
    return exit_code
