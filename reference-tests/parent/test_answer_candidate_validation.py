import pytest

from eva.cognition.context import Bundle
from eva.cognition.respond import evaluate_candidate

def behavior(id,tag,words):
    return {"id":id,"provider":"behavior","tag":tag,"text":words}

def test_valid_line_addressed_behavior_is_a_substantive_source():
    rows=[behavior("B1","order","通常の返答は質問IDで対応する質問の直後に並べます。到着順とは別です。")]
    bundle=Bundle("先と後ではどう見える？",code_required=True)
    text="返事は質問IDに結び付け、対応する質問の直後に表示します。生成された到着順とは別です。"
    picked,errors=evaluate_candidate(bundle,rows,{"summary":text,"citations":["B1"]})
    assert not errors and picked==rows

@pytest.mark.parametrize("text,code",[
    ("質問IDで結び付け、後から送った方が先に表示されることはある。","contradicts_observed_display_order"),
    ("質問の直後に表示しますが、到着順を基準とします。","contradicts_observed_display_order"),
    ("返事は質問IDで整理されます。これは結果通知から始まります。","unobserved_order_mechanism"),
    ("問題について説明します。","required_control_detail_absent"),
    ("问答展示的順序です。","language"),
])
def test_ignore_valid_json_if_meaning_is_wrong(text,code):
    c=Bundle("返事はどう並ぶ？",code_required=True)
    _,errors=evaluate_candidate(c,[behavior("A","order","質問に対して並べる")],
                                {"summary":text,"citations":["A"]})
    assert code in errors

def test_pending_spontaneous_and_preemption_require_both():
    rows=[behavior("B1","initiative","自発対話は候補から外す"),
          behavior("B2","preemption","低優先度推論のキャンセル")]
    bundle=Bundle("他の仕事はどうなりますか？",code_required=True)
    text="待機中は自発対話を候補から外します。一方、低優先度の推論は条件によりキャンセルされます。活動全体の停止ではありません。"
    assert evaluate_candidate(bundle,rows,{"summary":text,"citations":["B1","B2"]})[1]==[]
    assert "required_control_citation_missing" in evaluate_candidate(
        bundle,rows,{"summary":text,"citations":["B1"]})[1]


def test_callee_mention_alone_does_not_explain_a_call_edge():
    rows=[{"id":"A","provider":"code","tag":None,
           "text":"`dispatch` の `filter_rows` [driver.py:12] → `filter_rows` [helper.py:9]"}]
    bundle=Bundle("どの関数を経由して処理しますか？",code_required=True)
    def check(summary):
        return evaluate_candidate(bundle, rows, {"summary":summary,"citations":["A"]})[1]
    assert not check("dispatch は filter_rows を呼び出します。")
    assert "call_edge_endpoints_missing" in check("filter_rows を使うようです。")
    assert "reverses_call_or_import_direction" in check("dispatch は filter_rows にimportされます。")


def test_undefined_overtaking_statement_is_not_silently_accepted():
    rows=[behavior("A","order","質問IDで対応づけ、質問の直後に表示")]
    bundle=Bundle("後から尋ねた方の答えは先に見える？",code_required=True)
    text="後から尋ねた方が先に表示されることは、通常の返答は質問IDに結び付け、質問の直後に並べます。"
    assert "unresolved_precedence_clause" in evaluate_candidate(
        bundle,rows,{"summary":text,"citations":["A"]})[1]


def test_explicit_small_source_does_not_need_known_symbols(tmp_path):
    import asyncio
    from eva.app import EVA
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            a=tmp_path/"オルゴール.py"
            b=tmp_path/"notes_map.py"
            a.write_text("from notes_map import pick_note as select_tone\ndef wind_box(notes):\n    return select_tone(notes)\n")
            b.write_text("def pick_note(notes):\n    return notes[0]\n")
            for p in [a,b]:
                await app.perception.import_file(p)
            await app._process_events()
            answer=await app.chat("観測した『オルゴール』では外部のどの関数を呼び出しますか？")
            assert "pick_note" in answer and "[notes_map.py:1]" in answer
        finally:
            await app.close()
    asyncio.run(run())


def test_correct_parts_do_not_excuse_false_denial_of_another_category():
    row={"id":"D","provider":"document","tag":None,
         "text":"今回使うのは透明トレイ。黒い留め具は予備です。"}
    bundle=Bundle("今回使うものは？",code_required=True)
    assert evaluate_candidate(bundle,[row],{"summary":"透明トレイを使います。","citations":["D"]})[1]==[]
    bad="透明トレイです。これ以外に予備部品はありません。"
    assert "denies_documented_category" in evaluate_candidate(bundle,[row],{"summary":bad,"citations":["D"]})[1]


def test_unique_exact_source_address_normalizes_without_relaxing_facts():
    row={"id":"C1","provider":"document","tag":None,"label":"[記録.txt:1–2]",
         "text":"今回使うのは緑のフィルター。白いフィルターは予備です。"}
    bundle=Bundle("今回使う部品は何ですか？",code_required=True)
    answer={"summary":"今回使う部品は緑のフィルターです。","citations":["記録.txt:1–2"]}
    good,issues=evaluate_candidate(bundle,[row],answer)
    assert not issues and [r["id"] for r in good]==["C1"]
    assert evaluate_candidate(bundle,[row],{**answer,"citations":["記録.txt:2"]})[1]==["unknown_citation"]
    assert evaluate_candidate(bundle,[row,{**row,"id":"C2"}],answer)[1]==["ambiguous_citation"]
    bad={**answer,"summary":answer["summary"]+"予備部品はありません。"}
    assert "denies_documented_category" in evaluate_candidate(bundle,[row],bad)[1]
