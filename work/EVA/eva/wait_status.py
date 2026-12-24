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
# A status refresh that has not returned for this long is not merely
# "busy" even when the heartbeat still turns: the snapshot coroutine
# itself is waiting on something that is not finishing (a lock, a
# wedged call), so the display must stop reassuring and say so.
SNAPSHOT_WAIT_LIMIT_SECONDS = 90
_INFERENCE_ACTIVITIES = {"モデル推論", "対話への応答"}
_VOICE_ACTIVITIES = {
    "対話を録音中": "音声の聞き取り",
    "認識中": "音声の認識",
    "preparing": "発話の準備",
    "speaking": "発話",
}
# Voice work is also normal waiting, not a stall: capture is bounded
# at 45s (+ cleanup), recognition and one synthesis chunk at 90s
# each, and reading a long answer aloud legitimately takes minutes.
# The real machine showed "処理が14秒止まっています（発話の最中）"
# while EVA was audibly speaking (2026-12-24 16:39): the inference
# exemption existed, the voice one did not.  Past these bounds the
# stuck display (and its restart advice) returns.
_VOICE_WAIT_LIMITS = {
    "音声の聞き取り": 60,
    "音声の認識": 105,
    "発話の準備": 105,
    "発話": 300,
}


def running_indicator(background_enabled, loop_errors=None,
                      snapshot_failures=0):
    """Owner-facing run state that reflects health, not just a setting.

    "● 稼働中" used to be the background_enabled setting itself, so a
    wedged loop or a failing status refresh still read as healthy.
    """
    if snapshot_failures:
        return "● 状態取得に失敗（前回の状態を表示中）"
    if loop_errors:
        return ("● 稼働中（エラーあり）" if background_enabled
                else "● 一時停止中（エラーあり）")
    return "● 稼働中" if background_enabled else "● 一時停止中"


def activity_label(section, chat_pending, inference_running, voice=None):
    """What EVA is doing now, in owner-facing words.

    Voice work is named as voice work: a long speech synthesis or a
    microphone capture used to be reported as inference (or as
    nothing), so the wait message described the wrong activity.
    """
    if section:
        return section[0]
    if voice in _VOICE_ACTIVITIES:
        return _VOICE_ACTIVITIES[voice]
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
        if waited >= SNAPSHOT_WAIT_LIMIT_SECONDS:
            return (f"状態の集計が{int(waited)}秒返っていません"
                    f"（{activity}）。EVA自体は動いていますが、"
                    "集計の待ちが終わっていません。長引く場合は"
                    "再起動を検討してください。"
                    "画面は前回の状態を表示しています。", True)
        return (f"状態の集計に時間がかかっています（{int(waited)}秒）。"
                f"EVA自体は動いています（{activity}）。"
                "画面は前回の状態を表示しています。", False)
    # The refresh wait and the heartbeat age measure the same stall
    # from different starts; showing the smaller one rewound the
    # display (100s refresh wait, 2.1s tick age -> "2秒") and
    # dropped the restart advice.  Show the larger elapsed time.
    stale = int(max(waited, tick_age)) if tick_age is not None else int(waited)
    if activity in _INFERENCE_ACTIVITIES \
            and stale < INFERENCE_WAIT_LIMIT_SECONDS:
        return (f"{activity}中です（{stale}秒経過）。"
                f"推論には上限時間（約{INFERENCE_WAIT_LIMIT_SECONDS}秒）があり、"
                "超えれば時間切れで戻ります。"
                "画面は前回の状態を表示しています。", False)
    if activity in _VOICE_WAIT_LIMITS \
            and stale < _VOICE_WAIT_LIMITS[activity]:
        return (f"{activity}中です（{stale}秒経過）。"
                "終われば自動で画面が更新されます。"
                "画面は前回の状態を表示しています。", False)
    message = f"EVA内部の処理が{stale}秒止まっています（{activity}の最中）。"
    if stale >= 90:
        message += "長引いています。再起動を検討してください。"
    else:
        message += "終われば自動で画面が更新されます。"
    return message, True
