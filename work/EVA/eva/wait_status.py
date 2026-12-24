"""Plain-language status for a slow GUI refresh, without Qt.

The bridge heartbeat publishes two facts: when the event loop last
turned, and what it is doing.  From those, a waiting status refresh
can tell "EVA is busy with a long piece of work" apart from "EVA
itself is stuck", instead of advising a restart for both.
"""
from __future__ import annotations

# A model inference may legitimately run long: the daily backend's
# generation timeout is 240 seconds, plus bounded queue time in the
# router's turn deadline.  Inside that bound, inference is work in
# progress, not a stall -- the real machine showed "113秒止まって
# います。再起動を検討してください" while daily-status.json was
# still updating and the backend was online (2026-12-24 14:23).
# Restart advice for inference waits until this limit passes; the
# inference itself times out and returns before then.
INFERENCE_WAIT_LIMIT_SECONDS = 300
_INFERENCE_ACTIVITIES = {"モデル推論", "対話への応答"}


def activity_label(section, chat_pending, inference_running):
    """What EVA is doing now, in owner-facing words."""
    if section:
        return section[0]
    if chat_pending:
        return "対話への応答"
    return "モデル推論" if inference_running else "待機中"


def snapshot_wait_message(waited, tick_age, activity):
    """(message, stuck) for a status refresh taking `waited` seconds.

    `tick_age` is seconds since the event loop last turned, or None
    when no heartbeat has been seen yet.
    """
    activity = activity or "処理"
    if tick_age is not None and tick_age <= 2:
        return (f"状態の集計に時間がかかっています（{int(waited)}秒）。"
                f"EVA自体は動いています（{activity}）。"
                "画面は前回の状態を表示しています。", False)
    stale = int(tick_age) if tick_age is not None else int(waited)
    if activity in _INFERENCE_ACTIVITIES \
            and stale < INFERENCE_WAIT_LIMIT_SECONDS:
        return (f"{activity}中です（{stale}秒経過）。"
                "推論には上限時間があり、超えれば時間切れで戻ります。"
                "画面は前回の状態を表示しています。", False)
    message = f"EVA内部の処理が{stale}秒止まっています（{activity}の最中）。"
    if stale >= 90:
        message += "長引いています。再起動を検討してください。"
    else:
        message += "終われば自動で画面が更新されます。"
    return message, True
