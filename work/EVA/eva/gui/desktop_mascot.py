"""EVA Mascot v3.2 desktop presentation, connected to the Daily Bridge."""
from math import sin
import os
from threading import Event
from time import monotonic

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QWidget

from ..caption import CaptionState
from .classic_assets.motion import motion
from .classic_assets.rig import Rig


class DesktopMascot(QWidget):
    def __init__(self, owner):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowTitle("EVA")
        self.setWindowIcon(owner.windowIcon())
        self.owner = owner
        self.positioned = False
        self.start = monotonic()
        self.press = None
        self.dragging = False
        self.ready = False
        self.mic = False
        self.voice_diagnostics = os.environ.get("EVA_VOICE_DIAGNOSTICS") == "1"
        self.capture = None
        self.capture_token = None
        self.capture_started_at = 0.
        self.listen_backoff_until = 0.
        self._idle_notes = 0
        self.phase = "rest"
        self.reply = None
        self.captions = CaptionState()
        self.caption = ""
        self.expression = 0.
        self.rig = Rig()
        self.resize(340, 450)
        self.setMouseTracking(True)
        self.pending_text = ""
        self.frames = QTimer(self)
        self.frames.timeout.connect(self.update)
        self._frame_interval()
        self.listen = QTimer(self)
        self.listen.timeout.connect(self.maybe_listen)
        self.listen.start(125)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        t = monotonic() - self.start
        _, y, tilt, blink, gaze = motion(t)
        width, body_height = self.width(), self.height() - 105
        scale = min(width, body_height - 12) / 840
        painter.save()
        painter.translate(width / 2, body_height / 2 + y)
        painter.rotate(tilt)
        painter.scale(scale, scale)
        painter.translate(-420, -420)
        self.expression += ((-.6 if self.phase == "thinking" else 0.) - self.expression) * .09
        level = (.56 + .24 * sin(t * 19)) if self.phase == "speaking" else 0.
        pixels = self.rig.render(t, blink, gaze, level, self.expression)
        painter.drawImage(0, 0, QImage(pixels.data, 840, 840, pixels.strides[0], QImage.Format.Format_ARGB32))
        painter.restore()
        painter.setPen(Qt.PenStyle.NoPen)
        # MIC ON must mean audio is actually being captured.  While a
        # reply is being made or speech is playing the microphone is
        # only armed, and the old label claimed otherwise.
        # capture stays set through waiting and recognition, when the
        # microphone is already closed; only the listening phase is
        # actual capture.
        capturing = self.phase == "listening"
        painter.setBrush(QColor("#52d9a4" if capturing else
                                "#d9b452" if self.mic else "#777777"))
        painter.drawEllipse(width - 22, 12, 10, 10)
        painter.setPen(QColor("#eeeeee"))
        painter.setFont(QFont("Yu Gothic UI", 9))
        label = ("MIC ON" if capturing else
                 "MIC 待機" if self.mic else "MIC OFF") + " / EVA"
        if self.voice_diagnostics:
            label += " / 録音診断"
        painter.drawText(8, 22, label)
        self.caption = self.captions.current(
            monotonic(), speaking=self.phase == "speaking")
        if self.caption:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 32, 32, 230))
            painter.drawRoundedRect(5, body_height + 5, width - 10, 95, 12, 12)
            painter.setPen(QColor("white"))
            painter.setFont(QFont("Yu Gothic UI", 11))
            painter.drawText(QRect(14, body_height + 12, width - 28, 80),
                             int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter), self.caption)

    def _frame_interval(self):
        # Keep ~30fps whenever visible: idle motion (bobbing, blinking,
        # gaze) still animates at rest, and a slower rate looks choppy.
        # Hidden needs no frames at all.
        if not self.isVisible():
            self.frames.stop()
            return
        interval = 33
        if not self.frames.isActive() or self.frames.interval() != interval:
            self.frames.start(interval)

    def set_phase(self, phase):
        if self.phase == "speaking" and phase != "speaking":
            self.captions.reply_until = max(
                self.captions.reply_until, monotonic() + 3)
        self.phase = phase
        self._frame_interval()
        self.update()

    def set_caption(self, text):
        # Notices (errors, wait messages, heard text) overlay the
        # reply caption while current; the reply returns after.
        self.captions.set_notice(text, monotonic())
        self.caption = self.captions.current(
            monotonic(), speaking=self.phase == "speaking")
        self.update()

    def update_reply(self, text):
        if self.reply != text:
            self.reply = text
            if text:
                self.captions.set_reply(text, monotonic())
                self.caption = self.captions.current(
                    monotonic(), speaking=self.phase == "speaking")
                self.update()

    def show_error(self, message):
        self.set_caption(str(message))

    def show_voice_result(self, note):
        # Heard text / discard reason (voice-last) stays visible instead
        # of vanishing into the next turn.
        self.set_caption(str(note))

    def set_ready(self, enabled):
        self.ready = enabled
        if not enabled:
            self.stop_listening()
        self.update()

    def _clamp_to_screen(self):
        screen = (QApplication.screenAt(self.frameGeometry().center())
                  or QApplication.primaryScreen())
        if screen is None:
            return
        rect = screen.availableGeometry()
        x = min(max(self.x(), rect.left()), max(rect.left(), rect.right() - self.width() + 1))
        y = min(max(self.y(), rect.top()), max(rect.top(), rect.bottom() - self.height() + 1))
        if (x, y) != (self.x(), self.y()):
            self.move(x, y)

    def show_desktop(self):
        if not self.positioned:
            screen = QApplication.primaryScreen()
            if screen:
                rect = screen.availableGeometry()
                self.move(max(rect.left(), rect.right() - self.width() - 22),
                          max(rect.top(), rect.bottom() - self.height() - 30))
            self.positioned = True
        self.show()
        # A removed monitor / resolution change must not leave the
        # mascot stranded off-screen.
        self._clamp_to_screen()
        self._frame_interval()
        self.raise_()

    def showEvent(self, event):
        super().showEvent(event)
        # Any plain show() (dialog return, tray restore, ...) must
        # restart the frame timer that hideEvent stopped; relying on
        # show_desktop() alone left a frozen mascot on those paths.
        self._frame_interval()

    def hideEvent(self, event):
        self.frames.stop()
        super().hideEvent(event)

    def relocate(self):
        screen = QApplication.screenAt(self.cursor().pos()) or QApplication.primaryScreen()
        if screen:
            self.move(screen.availableGeometry().center() - QPoint(self.width() // 2, self.height() // 2))

    def foreground_dialog(self, callback):
        position = self.pos()
        self.hide()
        # Don't collect microphone input during the modal text dialog.
        active = self.mic
        self.stop_listening()
        try:
            return callback()
        finally:
            if not self.owner.really_closing:
                self.mic = active
                self.move(position)
                self.show()
                self.raise_()

    def chat(self):
        if not self.ready:
            self.show_error("EVAに接続できていません。管理画面で状態を確認してください。")
            return
        text, ok = self.foreground_dialog(
            lambda: QInputDialog.getText(None, "EVA", "メッセージ", text=self.pending_text))
        if ok and text.strip():
            if self.owner._submit_chat(text.strip(), desktop_readback=True):
                self.pending_text = ""
                self.set_caption("考え中…（右クリックで中断できます）")
            else:
                # Never lose the typed text on a refused submit.
                self.pending_text = text.strip()
                self.show_error("送信できませんでした。文は保持しています。再度開くと続きから送れます。")

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.addAction("チャット", self.chat).setEnabled(self.ready)
        menu.addAction("対話を中断", self.owner._cancel_chat).setEnabled(
            bool(getattr(self.owner, "chat_inflight", None)))
        menu.addAction("発話停止", self.owner._stop_speech)
        menu.addAction("マイク停止" if self.mic else "マイク開始",
                       self.toggle_mic).setEnabled(self.ready)
        if getattr(self.owner, "_last_reply_has_sources", False):
            menu.addAction("出典", self.owner._show_dialogue_sources)
        menu.addAction("拡大", lambda: (self.resize(min(900, self.width()+40), min(1010, self.height()+40)),
                                        self._clamp_to_screen()))
        menu.addAction("縮小", lambda: (self.resize(max(200, self.width()-40), max(310, self.height()-40)),
                                        self._clamp_to_screen()))
        menu.addAction("画面中央へ移動", self.relocate)
        menu.addAction("管理画面", self.owner._show_management)
        menu.addAction("終了", lambda: self.owner._quit(
            source="desktop_mascot_menu"))
        menu.exec(event.globalPos())

    def stop_listening(self):
        self.mic = False
        self.listen_backoff_until = 0.
        self._idle_notes = 0
        if self.capture:
            self.capture.set()
        self.update()

    def toggle_mic(self):
        if not self.ready:
            self.show_error("EVAに接続中です。")
        elif self.mic:
            self.stop_listening()
        else:
            self.mic = True
            self.maybe_listen()
            self.update()

    def maybe_listen(self):
        owner = self.owner
        if self.capture is not None and \
                monotonic() - self.capture_started_at > 260:
            # Waiting (15s) + capture (45s) + recognition (90s) + a
            # context-hallucination re-recognition (90s) can legitimately
            # take about 240s; past 260s the turn is wedged.  Without this the
            # mascot showed MIC ON forever and never listened again.
            self.capture.set()
            self.capture = None
            self.capture_token = None
            self.listen_backoff_until = monotonic() + 5.
            self.show_error("音声の聞き取りが終わらなかったため中断しました。"
                            "少し待って再開します。")
        if (not self.mic or not self.ready or not self.isVisible() or self.capture is not None or
                monotonic() < self.listen_backoff_until or
                owner.really_closing or owner.chat_inflight or owner._desktop_voice_turn or
                owner._speech_playing or owner._speech_queue):
            return
        cancel = Event()
        token = str(id(cancel))
        if owner.bridge.call("desktop_listen:" + token, lambda app: app.perception.voice_input(cancel=cancel, conversation=True)):
            self.capture = cancel
            self.capture_token = token
            self.capture_started_at = monotonic()

    def listened(self, text, error=None, token=None):
        if token is not None and token != self.capture_token:
            # A late result from a capture the watchdog already gave
            # up on must not clear the capture that replaced it.
            return
        cancel, self.capture = self.capture, None
        self.capture_token = None
        if cancel is None or cancel.is_set() or not self.mic:
            return
        if error:
            # One transient device/recognition error used to switch
            # the microphone off for good.  Stay armed, back off so a
            # persistent error does not spin, and say when it retries.
            self.listen_backoff_until = monotonic() + 5.
            self._idle_notes = 0
            self.show_error(f"{error}（マイクは入れたまま、少し待って再開します）")
            self.update()
        elif text:
            self._idle_notes = 0
            self.show_voice_result(f"聞き取り: {text}")
            if not self.owner._submit_chat(text, desktop_readback=True, from_microphone=True):
                self.pending_text = text
                self.show_error(f"聞き取り「{text}」を送信できませんでした。チャットに保持しています。")
        else:
            # Idle timeouts repeat every capture window; announcing
            # every one buried the reply caption while nobody spoke.
            self._idle_notes += 1
            if self._idle_notes == 1:
                self.show_voice_result("声が聞こえませんでした")

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press = event.globalPosition().toPoint()
            self.origin = self.pos()
            self.dragging = False
            self.grabMouse()
            event.accept()
        else:
            super().mousePressEvent(event)

    def drag_to(self, point):
        difference = point - self.press
        if difference.manhattanLength() >= QApplication.startDragDistance():
            self.dragging = True
        if self.dragging:
            self.move(self.origin + difference)

    def mouseMoveEvent(self, event):
        if self.press is not None:
            self.drag_to(event.globalPosition().toPoint())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.press is not None:
            self.drag_to(event.globalPosition().toPoint())
            self.press = None
            self.releaseMouse()
            event.accept()
            self._clamp_to_screen()
            if not self.dragging:
                self.toggle_mic()
        else:
            super().mouseReleaseEvent(event)

    def closeEvent(self, event):
        self.stop_listening()
        if self.owner.really_closing:
            event.accept()
        else:
            self.owner._quit(source="desktop_mascot_close")
            event.ignore()
