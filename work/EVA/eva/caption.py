"""Mascot caption priority, without Qt.

One caption box serves the reply, errors and wait messages.  A wait
message used to overwrite the reply caption and the reply never came
back.  Notices may overlay the reply while they are current, but the
reply is kept underneath and returns when the notice expires; while
EVA is speaking, the reply caption wins outright.
"""
from __future__ import annotations


def _clip(text):
    text = str(text)
    # The caption box holds roughly four wrapped lines; a longer
    # reply was silently clipped mid-sentence with no sign that
    # more existed (the full text is in the management window).
    return text[:149] + "…" if len(text) > 150 else text


class CaptionState:
    def __init__(self):
        self.reply = ""
        self.reply_until = 0.
        self.notice = ""
        self.notice_until = 0.

    def set_reply(self, text, now, *, seconds=8.):
        self.reply = _clip(text)
        self.reply_until = now + seconds

    def set_notice(self, text, now, *, seconds=8.):
        self.notice = _clip(text)
        self.notice_until = now + seconds

    def current(self, now, *, speaking=False):
        if speaking and self.reply:
            return self.reply
        if self.notice and now < self.notice_until:
            if self.reply:
                # The reply waits underneath the notice instead of
                # expiring behind it.
                self.reply_until = max(self.reply_until, now + 3.)
            return self.notice
        if self.reply and now < self.reply_until:
            return self.reply
        return ""
