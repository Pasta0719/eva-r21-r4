"""Lazy Qt dialog for local archived evidence metadata only."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout, QPlainTextEdit

from ..evolution import archive_inspection
from ..kernel import uid
from . import DetailTable, button, muted

PREFIX = "archive_inspection:"
PAGE_HISTORY = 64
LABELS = {
    "historical_only": "履歴のみ：元の独立評価は確認できません",
    "verification_not_requested": "証跡の内容は未確認",
    "binding_unavailable": "履歴のみ：評価の紐付けを確認できません",
    "historical_measurement_verified": "元の独立評価を照合済み（当時の記録）",
    "inspection_limit": "確認範囲の上限超過：未確認",
    "selection_changed": "記録が更新・削除されました。再読み込みしてください",
    "invalid_record": "保存形式を確認できません",
}


class ArchiveInspection(QDialog):
    def __init__(self, bridge, parent):
        super().__init__(parent)
        self.setObjectName("archiveInspection")
        self.setWindowTitle("保存された進化・実験の履歴")
        self.resize(760, 535)
        self.bridge = bridge
        self._pending = None
        self._view_revision = self._selection_revision = 0
        self._selected_token = None
        self._reopen_pending = False
        self._before, self._after, self._past = None, None, ()
        layout = QVBoxLayout(self)
        explanation = muted("保存済みの古い評価を確認する画面です。実験は再実行せず、新しい評価・採用判定も行いません。")
        explanation.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(explanation)
        self.status = muted("")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.rows = DetailTable(["学習課題", "保存日時", "証跡の状態"], ["task","updated",
                            lambda row: LABELS.get(row.get("status"),"未確認")])
        self.rows.setObjectName("archiveHistoryRows")
        self.rows.itemSelectionChanged.connect(self._selection_changed)
        layout.addWidget(self.rows,1)
        self.details = QPlainTextEdit()
        self.details.setObjectName("archiveHistoryDetail")
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(126)
        layout.addWidget(self.details)
        controls = QHBoxLayout()
        self.first = button("最新から読み直す", self.load_first, "archiveHistoryRefresh")
        self.previous = button("前のページ", self._previous, "archiveHistoryPrevious")
        self.next = button("次のページ", self._next, "archiveHistoryNext")
        self.check = button("選択した行の根拠を確認", self._check, "archiveHistoryCheck")
        for widget in (self.first,self.previous,self.next,self.check):
            controls.addWidget(widget)
        controls.addStretch(1)
        controls.addWidget(button("閉じる", self.close, "archiveHistoryClose"))
        layout.addLayout(controls)
        self.bridge.result.connect(self._received)
        self.bridge.failure.connect(self._failed)
        # A bridge call that never returns must not wedge the dialog
        # with every control disabled forever.
        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.timeout.connect(self._timed_out)
        self.finished.connect(self._closed)
        self._controls()

    def _selected(self):
        indices = self.rows.selectionModel().selectedRows()
        if len(indices) != 1:
            return None, None
        cell = self.rows.item(indices[0].row(),0)
        pair = cell.data(Qt.ItemDataRole.UserRole) if cell else None
        if not pair:
            return None, None
        row = pair[1]
        return (tuple(row["selection"]), row.get("task")) if row.get("selection") else (None, None)

    def _selection_changed(self):
        token, _ = self._selected()
        if token != self._selected_token:
            self._selected_token = token
            self._selection_revision += 1
            self.details.clear()
            if self._pending is not None and self._pending[2][0] == "detail":
                self.status.setText("選択が変わりました。以前の照合結果は表示しません")
            else:
                self.status.setText("対象を選択中" if token is not None else "行を選択して根拠を確認できます")
        self._controls()

    def _clear_target(self):
        self.rows.clearSelection()
        self.rows.setCurrentCell(-1,-1)
        self._selected_token = None
        self._selection_revision += 1
        self.details.clear()

    def _controls(self):
        regular = self._pending is None
        token, _ = self._selected()
        self.first.setEnabled(regular)
        self.previous.setEnabled(regular and bool(self._past))
        self.next.setEnabled(regular and self._after is not None)
        self.check.setEnabled(regular and token is not None)

    def _send(self, state, action):
        if self._pending is not None:
            return
        name = PREFIX+uid()
        self._pending = (name, self._view_revision, state)
        self.details.clear()
        self.status.setText("保存記録を読み取り中…")
        self._controls()
        self._timeout.start(30_000)
        if not self.bridge.call(name, action):
            self._failed(name, "EVAに接続できていないため読み取れませんでした")

    def _load(self, before, past):
        if self._pending is not None:
            return
        self._clear_target()
        self._send(("page",before,past), lambda app: archive_inspection.page(app.store,before=before))

    def _timed_out(self):
        if self._pending is not None:
            name = self._pending[0]
            self._failed(name, "保存記録の読み取りが30秒以内に返りませんでした。"
                               "EVAの状態を確認して再読み込みしてください。")

    def load_first(self):
        if self._pending is not None and self._pending[1] == self._view_revision:
            self.status.setText("保存記録を読み取り中です。完了までお待ちください。")
            return
        if self._pending is not None and self._pending[1] != self._view_revision:
            # A close/reopen retires the old view immediately but does not
            # put another Bridge query in flight until the first has drained.
            self._reopen_pending = True
            self.status.setText("保存記録の読み取りを待機中")
            return
        self._load(None,())

    def _previous(self):
        if self._past:
            self._load(self._past[-1],self._past[:-1])

    def _next(self):
        if self._after is not None:
            self._load(self._after,(*self._past,self._before)[-PAGE_HISTORY:])

    def _check(self):
        selection, task = self._selected()
        if selection is not None:
            self._send(("detail",self._selection_revision,selection,task),
                       lambda app: {"selection": selection,
                                    "record": archive_inspection.detail(app.store,selection)})

    def _take(self, name):
        if self._pending is None or name != self._pending[0]:
            return None
        self._timeout.stop()
        _, view, state = self._pending
        self._pending = None
        if view != self._view_revision or not self.isVisible():
            self._controls()
            if self._reopen_pending and self.isVisible():
                self._reopen_pending = False
                self.load_first()
            return None
        if state[0] == "detail" and (
                state[1] != self._selection_revision or state[2:] != self._selected()):
            self._controls()
            return None
        return state

    def _received(self, name, data):
        state = self._take(name)
        if state is None:
            return
        if not isinstance(data, dict):
            self.status.setText("保存記録の形式を確認できませんでした。再読み込みしてください。")
            self._controls()
            return
        try:
            self._apply_received(state, data)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            self.status.setText(
                f"保存記録を表示できませんでした（{type(exc).__name__}）。再読み込みしてください。")
            self._controls()

    def _apply_received(self, state, data):
        if state[0] == "page":
            self._clear_target()
            self.rows.fill(data["rows"])
            self._before, self._after, self._past = state[1], data["next_before"], state[2]
            self.status.setText(f"表示 {len(data['rows'])} 件 · 保存順" if data["rows"] else "保存された履歴はありません")
        else:
            data, echoed = data["record"], data["selection"]
            if tuple(echoed) != state[2] or ("task" in data and data["task"] != state[3]):
                self.status.setText("選択した記録と一致しないため結果を表示しません")
                self._controls()
                return
            status = data["status"]
            explanation = f"対象：{state[3] or '課題名不明'}（保存日時：{state[2][2]}）\n{LABELS[status]}"
            if status == "historical_measurement_verified":
                explanation += f"\n評価範囲：当時の {data['case_count']} 件（{data['input_type']} → {data['output_type']}）"
                explanation += "\n今回の測定ではなく、今後の性能や採用を示すものではありません。"
            elif data.get("reason") == "task_binding_not_recorded":
                explanation += "\nこの版の記録には、元の評価と学習課題を結び付ける証跡がありません。"
            self.details.setPlainText(explanation)
            self.status.setText("選択した記録の照合結果")
        self._controls()

    def _failed(self, name, error):
        if self._take(name) is None:
            return
        self.status.setText(
            f"保存記録を読み取れませんでした{': ' + str(error) if error else ''}")
        self._controls()

    def _closed(self):
        self._view_revision += 1
        self._reopen_pending = False
        self._before, self._after, self._past = None, None, ()
        self._clear_target()
        self.rows.fill([])
        self.status.clear()
        self._controls()
