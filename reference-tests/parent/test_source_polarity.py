import pytest

from eva.cognition.context import Bundle
from eva.cognition.proposal_checks import reverses_explicit_prohibition
from eva.cognition.respond import evaluate_candidate


@pytest.mark.parametrize("source,answer",[
    ("温度計は保護板をはがず保管ケースに入れる。","保護板をはがず保管ケースに入れる。"),
    ("型板は刻印を削らず見本棚に戻す。","刻印を削らず見本棚に戻す。"),
    ("書類は原本を読まず受付に渡す。","原本を読まず受付に渡す。"),
])
def test_exact_negation_and_no_cross_condition_rejection(source,answer):
    assert not reverses_explicit_prohibition(answer,[source])
    assert not reverses_explicit_prohibition("保護板をはがした場合は別の箱に入れます。",[source])
    assert not reverses_explicit_prohibition("刻印を削り見本棚に戻すという説明は誤りです。",[source])


@pytest.mark.parametrize("source,answer",[
    ("封印を破らず青の棚に戻す。","封印を破り青の棚に戻す。"),
    ("ラベルを剥がず白い台に置く。","ラベルを剥がず白い台に置く。"),
    ("書類は原本を読まず受付に渡す。","原本を読んで受付に渡す。"),
])
def test_detects_exact_reversal_without_changing_other_validations(source,answer):
    if source==answer:  # preservation control
        assert not reverses_explicit_prohibition(answer,[source])
        return
    doc={"id":"C1","provider":"document","label":"記録","tag":None,"text":source}
    _, errors=evaluate_candidate(Bundle("どこに戻しますか？",code_required=True),[doc],
                                 {"summary":answer,"citations":["C1"]})
    assert "reverses_explicit_source_prohibition" in errors
    assert not reverses_explicit_prohibition(answer,[source,answer])


def test_shared_verifier_blocks_verbatim_reversed_action_before_autonomous_scheduling(tmp_path):
    import asyncio, json
    from eva.app import EVA
    from eva.kernel import CognitiveEvent

    async def replay():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            doc=tmp_path/"保管手順メモ.txt"
            doc.write_text("印のある台紙は、端を折らず保管用の袋に入れる。",encoding="utf-8")
            await app.perception.import_file(doc)
            await app._process_events()
            question="『保管手順メモ』の指示を踏まえ、見本の整理方法を考える。"
            ev=CognitiveEvent("fixture","observation",{"text":question},provenance={"private":True})
            i=app.store.emit(ev)
            app.router.ranked=lambda req: [("test", {})]
            async def propose(req):
                packet=json.loads(req.messages[-1]["content"])
                citation=next(row["id"] for row in packet["evidence"]
                              if row["id"]!="E" and "端を折らず" in row["text"])
                known=packet["role_tasks"]
                return {"frame":{"concepts":[],"relations":[]},"roles":{
                    role:{"idea":"印のある台紙では、端を折り保管用の袋に入れる。",
                          "action":"consolidate","question":"","evidence_ids":[citation]}
                    for role in known}},"fixture"
            app.router.generate=propose
            app.configure(background_reasoning=True)
            await app._process_events()
            record=app.store.get("events",i,{})
            roles=record.get("cognitive_contributions",[])
            assert roles and all(r.get("suppressed")=="reverses_explicit_source_prohibition" for r in roles),record
        finally:
            await app.close()
    asyncio.run(replay())
