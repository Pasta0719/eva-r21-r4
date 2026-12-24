import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from time import monotonic, sleep

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from eva.app import EVA
from eva.cognition import daily_social, session
from eva.daily import Daily, profile
from eva.kernel import canonical, digest
from eva.learning import Task, constant, meta_source, meta_trial, program


def _seed(label):
    return {"table":"research_followup", "record":digest(label), "content":digest(["seed",label]),
            "label":label, "refs":[], "depth":0}


def test_normal_window_has_research_policy_and_never_delivers_legacy_share(tmp_path, monkeypatch):
    pytest.importorskip("PySide6.QtWidgets", reason="Qt GUI tests need PySide6")
    from PySide6.QtWidgets import QApplication
    from eva.gui import Window
    from eva.intelligence.registry import Registry

    async def no_backend(self):
        return []

    monkeypatch.setattr(Registry, "refresh", no_backend)
    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    base = tmp_path / "daily"
    base.mkdir()
    profile(base)
    window = Window(base/"eva.db", base/"experiments", daily=Daily(base))
    window.show()
    result = []

    def until(ready):
        deadline = monotonic() + 15
        while monotonic() < deadline:
            qt.processEvents()
            if ready():
                return
            sleep(.015)
        raise AssertionError(window.statusBar().currentMessage())

    def exercise(app):
        legacy = session.new(app, _seed("研究中の全文入手"))
        legacy = session.save(app.store, legacy, reasoning={"goal":"手順を照合", "hypothesis":"条件が違う",
            "missing":"未入手の本文"})
        previous = len(app.store.rows("episodes", 100, kind="assistant"))
        resolved = session._human_notice(app, legacy, "share", "全文のファイル名を教えてください。",
                                        "fixture", None, "legacy-intent")
        other = session.new(app, _seed("別の観測"))
        result.append((app._autonomous_research, resolved, previous,
                       len(app.store.rows("episodes", 100, kind="assistant")), other["state"]))

    try:
        until(lambda: window.synced)
        assert window.synced and window.stack.currentIndex() == 0 and window.dashboard.isHidden()
        assert window.bridge.call("boundary-probe", exercise)
        until(lambda: result)
        active, resolved, count, after, other = result[0]
        assert active and resolved["reason"] == "research_unresolved"
        assert resolved["journal"][-1]["missing"] == "未入手の本文"
        assert count == after and other == "ready"
    finally:
        window._quit()
        until(lambda: not window.bridge.thread.is_alive())
        window.deleteLater()
        qt.processEvents()


def test_social_uses_only_neutral_topics_and_writes_the_real_episode(tmp_path, monkeypatch):
    async def run():
        tmp_path.mkdir(exist_ok=True)
        daily = Daily(tmp_path)
        app = EVA(tmp_path/"eva.db",tmp_path/"experiments",daily=daily)
        daily.configure(app)
        app.configure(notification_interval=10)
        wire = []

        async def generate(task, system, data, *args, **kw):
            wire.append((task, system,data))
            return {"line":"急がずに言葉を選ぶ時間も、わたしは好きです。"}, "fixture-local"

        monkeypatch.setattr(app.deliberation, "infer", generate)
        try:
            row = session.new(app, _seed("private research name: do not use"))
            row = session.save(app.store,row,reasoning={"missing":"全文PDFの場所を教えて"})
            await daily_social.exchange(app, row, "opinion")
            [[ident, reply]] = app.store.rows("episodes", 2, kind="assistant")
            assert reply["speech_sequence"] > 0 and ident
            assert reply["provenance"]["communication"] == "social"
            assert row["id"] not in json.dumps(wire) and "全文PDF" not in json.dumps(wire)
            assert app.store.get("operational",row["id"])["state"] == "ready"
            assert await app._initiative("", {"hypothesis":"研究の全文を教えてください。"}) is None
        finally:
            await app.close()
    asyncio.run(run())


def test_same_timestamp_queued_daily_reply_recalls_the_first_completed_turn(tmp_path, monkeypatch):
    from eva import memory
    from eva.conversation import ordered

    async def run():
        app = EVA(tmp_path/"eva.db",tmp_path/"experiments",daily=Daily(tmp_path))
        app.daily.configure(app)
        started, resume = asyncio.Event(), asyncio.Event()
        calls = []

        async def response(request):
            calls.append(request.context.get("conversation_history", []))
            if len(calls)==1:
                started.set()
                await resume.wait()
                return "窓側です。", "fixture"
            return "窓側です。", "fixture"

        monkeypatch.setattr(app, "_response", response)
        stamp = datetime.now(timezone.utc).isoformat()
        monkeypatch.setattr(memory, "now", lambda: stamp)
        try:
            first = asyncio.create_task(app.chat("席は窓側にします。", turn_id="z-first"))
            await asyncio.wait_for(started.wait(), 3)
            next_turn = asyncio.create_task(app.chat("もう一回、短く言ってください。", turn_id="a-second"))
            await asyncio.sleep(0)
            resume.set()
            await asyncio.wait_for(asyncio.gather(first, next_turn), 4)
            assert [r["text"] for r in calls[1]] == ["席は窓側にします。", "窓側です。"]
            assert [key for key,_ in ordered(list(reversed(app.snapshot()["conversation"])))] == [
                "z-first","z-first","a-second","a-second"]
        finally:
            await app.close()
    asyncio.run(run())


def test_meta_source_is_canonical_requires_independent_improvement_and_reloads(tmp_path):
    changes = {"with_inherited":"reuse_first","without_inherited":"native"}
    source = meta_source.render(changes)
    choice = meta_source.revision_function(changes, source)
    assert choice("compose",True) == "reuse" and choice("novelty",False) == "novelty"
    with pytest.raises(ValueError,match="source_mismatch"):
        meta_source.revision_function(changes, source+b"# tampered")
    baseline = {"exact":4,"total":4,"previous_exact":2,"previous_total":2,"attempts":8,"steps":24}
    review = {"format":meta_source.REVIEW_FORMAT,"boundary":"independently_owned_unseen_tasks",
        "runtime_anchor": meta_source.runtime_anchor(),"changes":changes,"repeatable":True,
        "source_sha256":hashlib.sha256(source).hexdigest(),
        "expires":(datetime.now(timezone.utc)+timedelta(days=2)).isoformat(),
        "baseline":baseline,"candidate":{**baseline,"attempts":4,"steps":18},
        "next_method":{"baseline_attempts":6,"candidate_attempts":4,"baseline_steps":21,"candidate_steps":17,
                       "same_method":True,"actual_use":True,"with_exact":True,"without_exact":True}}
    assert meta_source.acceptable(review)
    assert not meta_source.acceptable({**review,"candidate":baseline})
    assert not meta_source.acceptable({**review,"next_method":{**review["next_method"],"actual_use":False}})
    key = Ed25519PrivateKey.generate()
    envelope = {"review":review,"signature":key.sign(canonical(review).encode()).hex()}
    approval = tmp_path/"test-approval.json"
    approval.write_text(canonical(envelope),encoding="utf-8")
    for _ in range(2):
        identity, apply = meta_source.load_approved(approval,key.public_key().public_bytes_raw().hex())
        assert identity==review["source_sha256"] and apply("compose",True)=="reuse"
    with pytest.raises(ValueError, match="signature_invalid"):
        meta_source.load_approved(approval,Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex())


def test_approved_fixture_source_reaches_the_real_learner_on_cold_boot(tmp_path):
    async def run():
        base = tmp_path / "daily"
        base.mkdir()
        profile(base)
        app = EVA(base/"eva.db",base/"experiments",daily=Daily(base))
        app.daily.configure(app)
        identity = app.store.identity()["id"]
        first = Task("experience:first", "fixture baseline", "text", "text",
                     [[f" {v} ",v.lower()] for v in ("ALFA","BETA","GAMMA","DELTA")],
                     [[f" {v} ",v.lower()] for v in ("ONE","TWO","THREE","FOUR")])
        try:
            outcome = await app.evolution.improve(first)
            assert outcome["status"]=="adopted"
        finally:
            await app.close()
        # Runtime mechanism fixture, independent adoption is tested separately.
        # Baseline method choice may already be compose; reuse_first
        # keeps "the approved revision changed the strategy" observable.
        change = {"without_inherited":"native","with_inherited":"reuse_first"}
        source = meta_source.render(change)
        h = hashlib.sha256(source).hexdigest()
        daily = Daily(base, approved_learning_revision=(h,meta_source.revision_function(change,source)))
        app = EVA(base/"eva.db",base/"experiments",daily=daily)
        daily.configure(app)
        try:
            assert app.store.identity()["id"]==identity
            second = Task("experience:second", "another fixture scope", "text", "text",
                          [[v,v.upper()] for v in ("amber","blue","tan","rose")],
                          [[v,v.upper()] for v in ("teal","pink","red","gold")])
            await app.evolution.improve(second,cognition_origin="cognition-session:fixture")
            applied=app.store.get("operational","daily-learning-source:"+second.key)
            assert applied["revision"]==h and applied["strategy"]=="reuse" and applied["changed"]
        finally:
            await app.close()
    asyncio.run(run())


def test_unseen_meta_labels_never_select_a_second_finalist(tmp_path, monkeypatch):
    def example(key, start):
        return {"native":"compose","task":{
            "key":key,"description":key,"input_type":"num","output_type":"num",
            "training":[[start+i,0] for i in range(4)],
            "holdout":[[start+i,1] for i in range(4,8)],
        }}

    old = program(Task("prior","prior","num","num",[],[]),constant(0))
    corpus = {"format":"eva-daily-meta-corpus/1","inherited":{"prior":old},
              "preservation":{"prior":[[100,0]]},"evaluation":[example("first",1)],
              "next_method":[example("later",20)]}
    syntheses = []

    def finalists(task, skills, method):
        assert task.holdout == []
        syntheses.append((task.key,method))
        return [
            {"train_score":1.0,"program":program(task,constant(0))},
            {"train_score":.9,"program":program(task,constant(1))},
        ], 2

    monkeypatch.setattr(meta_trial,"synthesize",finalists)
    changes = {"without_inherited":"native","with_inherited":"reuse_first"}
    report = asyncio.run(meta_trial.compare(changes,corpus,tmp_path))
    assert report["baseline"]["exact"] == report["candidate"]["exact"] == 0
    assert report["candidate"]["previous_exact"] == 1
    assert not report["next_method"]["with_exact"] and not meta_source.acceptable(report)
    assert syntheses == [("first","compose"),("later","compose"),
                         ("first","reuse"),("later","reuse")] * 2
