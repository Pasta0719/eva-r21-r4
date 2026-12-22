"""Local, optional dialogue with no access to a research plan or its evidence."""
from .continuity import japanese_prose
from .semantic import object_schema
from ..intelligence.backends import InferenceUnavailable
from ..kernel import CognitiveEvent, now
import re


TOPICS = {
    "feeling": "気分や休息についての一般的な感想",
    "opinion": "会話の楽しさやペースについての一般的な感想",
    "personal_experience": "日常の小さな発見を大切にすることについての感想",
}
SHAPE = object_schema(line={"type": "string", "minLength": 3, "maxLength": 130})


async def exchange(app, row, topic):
    from . import session

    store = app.store
    if topic not in TOPICS or not session.notice_available(app) or any(
            entry["kind"] == "social_exchange" for entry in row["journal"]):
        return session.record(store, row, "method_failure", status="social_topic_not_available")
    # Only a catalogue topic is passed across this boundary. Research excerpts,
    # missing materials, draft questions, history and approval requests are absent.
    from ..daily import VOICE, spoken_language
    try:
        result, model = await app.deliberation.infer(
            "日常の交流", VOICE + "一般的な感想を一文。初めて人に頼む内容、質問、研究や作業の報告は含めません。",
            {"topic": TOPICS[topic]}, SHAPE, tokens=150, timeout=32, report_failure=True, lean_contract=True)
    except (InferenceUnavailable, TimeoutError, ValueError):
        return session.record(store, row, "social_exchange", status="not_generated")
    text = result["line"].strip()
    # A social utterance is an optional statement, never a reply target or
    # request. A rejected generation is recorded without substitution.
    if (not japanese_prose(text) or not spoken_language(text)
            or re.search(r"[？?]|(?:ください|教えて|教え(?:て|てくれ)|もらえ|ませんか|できますか|ましょうか|でしょうか|のですか)", text)):
        return session.record(store, row, "social_exchange", status="not_a_social_statement")
    with store.local_experience(), store.transaction():
        if not session.notice_available(app):
            return session.record(store, row, "social_exchange", status="conversation_busy")
        event = store.emit(CognitiveEvent("workspace", "dialogue", {"text": text, "spontaneous": True},
                                         provenance={"private": True, "communication": "social"}))
        record = store.get("events", event)
        store.put("events", event, {**record, "status": "processed", "reason": "own_notice"})
        episode = store.episode("assistant", text, {"communication": "social", "private": True,
                                "conversation_event": event, "model": model}, spontaneous=True)
        store.put("operational", "last_notice", {"at": now(), "kind": "social", "episode": episode})
        row = session.record(store, row, "social_exchange", status="nonblocking", topic=topic, episode_id=episode)
        row = session.save(store, row, action_calls=row["action_calls"]+1)
    if app.assistant_notice:
        app.assistant_notice(episode)
    return row
