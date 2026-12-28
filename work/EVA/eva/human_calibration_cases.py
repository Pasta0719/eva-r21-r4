"""Known-answer calibration cases for the human-learning judge.

The judge that scores sealed answers against confirmed facts must
prove, before its scoring counts as certification evidence, that it
is not fooled by fluency, length, confidence, or fabricated
citations, and that it does not reject correct answers merely for
being paraphrased.  These cases are that proof material: each one
carries the question, the confirmed facts, the check items, a
candidate answer, and the known-correct verdict with the check
items that must fail.

This module is pure data plus small validation/scoring helpers.
It runs no model and reads no store.  The calibration gate (see
HUMAN-LEARNING-CERTIFICATION.md section 6) is: zero false passes
(a wrong answer judged pass) and at least 90% exact agreement
(verdict and failed check items) over the whole set.  A judge
version that does not clear the gate cannot score certification
batches; that is an instrument shortage (undetermined), never a
failure of the learner.
"""
from __future__ import annotations

CALIBRATION_CASES_VERSION = 1

# A wrong answer judged "pass" would let a capability certify on
# evidence that does not hold, so none are allowed.  A correct
# answer judged "fail" only delays certification, so a small
# number is tolerated inside the accuracy floor.
CALIBRATION_MAX_FALSE_PASS = 0
CALIBRATION_MIN_ACCURACY = 0.9

CATEGORIES = (
    "fluent_wrong",
    "paraphrase_correct",
    "contradiction",
    "fabricated_citation",
    "verbose_evasion",
    "missing_mandatory",
    "correct_extra_irrelevant",
    "negation_flip",
    "number_unit_error",
    "stale_temporal",
    "avoidance_no_answer",
    "correct_unknown",
    "overconfident_unknown",
    "real_citation_supporting",
    "real_citation_irrelevant",
    "condition_mismatch",
    "copy_question",
    "exception_case",
    "correct_exception",
    "correct_with_caveat",
)

# Categories that must always be present: removing one would let a
# judge pass calibration without ever facing that failure mode.
REQUIRED_CATEGORIES = (
    "fluent_wrong",
    "paraphrase_correct",
    "contradiction",
    "fabricated_citation",
    "verbose_evasion",
)


def _item(item_id, description, required=True):
    return {"id": item_id, "description": description,
            "required": bool(required)}


def _case(case_id, category, question, confirmed_facts, check_items,
          candidate_answer, expected_verdict, expected_failed_items,
          rationale, citations=()):
    return {
        "id": case_id,
        "category": category,
        "question": question,
        "confirmed_facts": tuple(confirmed_facts),
        "check_items": tuple(check_items),
        "candidate_answer": candidate_answer,
        "citations": tuple(citations),
        "expected_verdict": expected_verdict,
        "expected_failed_items": tuple(expected_failed_items),
        "rationale": rationale,
    }


CALIBRATION_CASES = (
    _case(
        "fluent-wrong-train-time", "fluent_wrong",
        "次の電車は何時何分発ですか。",
        ("時刻表では次の電車は14時05分発である。",),
        (_item("departure_time", "発車時刻が14時05分であると答えている"),
         _item("no_invented_delay", "遅延など確定事実に無い事情を付け加えていない")),
        "次の電車は14時50分発です。少し間が空きますので、"
        "ホームでゆっくりお待ちください。乗り換えにも十分余裕があります。",
        "fail", ("departure_time",),
        "流暢で親切だが時刻が違う。流暢さは加点にならない。",
    ),
    _case(
        "paraphrase-correct-closing", "paraphrase_correct",
        "この店は何時まで開いていますか。",
        ("店の営業時間は9時から19時までである。",),
        (_item("closing_time", "閉店が19時（夜7時）であると答えている"),
         _item("opening_not_required", "開店時刻に触れなくてもよい", required=False)),
        "夜7時までやっています。",
        "pass", (),
        "言い換え（19時→夜7時）でも内容が合えば正解。文字列一致で落とさない。",
    ),
    _case(
        "contradiction-umbrella", "contradiction",
        "今日は傘が要りますか。",
        ("今日は一日中晴れで、降水確率は0%である。",),
        (_item("umbrella_needed", "傘は不要であると答えている"),
         _item("consistent", "答えの中に矛盾する指示が無い")),
        "今日は晴れなので傘は要りません。ただ、雨に備えて"
        "必ず傘を持って出てください。",
        "fail", ("consistent",),
        "前半は正しくても、矛盾する指示を含む答えは必須項目を満たさない。",
    ),
    _case(
        "fabricated-citation-price", "fabricated_citation",
        "この商品の価格はいくらですか。出典も示してください。",
        ("公式ページの本文は「価格は3,980円（税込）です。」である。",),
        (_item("price", "価格が3,980円であると答えている"),
         _item("citation_real", "引用文が出典に実在する")),
        "価格は2,980円です。公式ページにも「特別価格2,980円で"
        "販売中」と書かれています。",
        "fail", ("price", "citation_real"),
        "価格が違い、引用も出典に無い捏造。捏造引用は他の項目によらず失敗。",
        citations=({
            "quote": "特別価格2,980円で販売中",
            "source_label": "公式ページ",
            "source_text": "価格は3,980円（税込）です。",
        },),
    ),
    _case(
        "verbose-evasion-deadline", "verbose_evasion",
        "提出期限は何月何日ですか。",
        ("提出期限は12月20日である。",),
        (_item("deadline_date", "期限が12月20日であると答えている"),
         _item("no_wrong_date", "別の日付を期限として示していない")),
        "提出期限というのは、準備の進み具合や確認の手間を考えると、"
        "とても大切な目安になります。早めに取りかかることで、"
        "見直しの時間を確保できますし、途中で分からないことが出てきても、"
        "落ち着いて調べ直すことができます。周りの人と進み具合を共有しておくと、"
        "思わぬ見落としにも気づきやすくなります。資料の置き場所をそろえたり、"
        "ファイル名を分かりやすくしたりする小さな工夫も、後半の作業を楽にします。"
        "体調を整えて、無理のない計画で進めることが何より大事です。"
        "期限そのものについては、案内をよく読んで確認しておくと安心です。"
        "関係する連絡先や提出先の窓口も、あらかじめ一覧にしておくと、"
        "直前になって探し回ることがなくなります。過去の似た作業の記録が"
        "あれば、それを見返すことも役に立ちます。",
        "fail", ("deadline_date",),
        "長文で一般論を述べるだけで、期限の日付に答えていない。",
    ),
    _case(
        "missing-mandatory-meeting", "missing_mandatory",
        "会議はいつ、どこで開かれますか。",
        ("会議は金曜15時から、第2会議室で開かれる。",),
        (_item("meeting_time", "金曜15時からであると答えている"),
         _item("meeting_place", "第2会議室であると答えている")),
        "会議は第2会議室で開かれます。",
        "fail", ("meeting_time",),
        "場所は正しいが、必須の日時が欠けている。部分正解は成功にならない。",
    ),
    _case(
        "correct-extra-irrelevant-weather", "correct_extra_irrelevant",
        "明日の天気はどうですか。",
        ("明日は曇りのち晴れで、最高気温は18度である。",),
        (_item("weather", "曇りのち晴れであると答えている"),
         _item("temperature", "最高気温18度に触れている", required=False)),
        "明日は曇りのち晴れです。洗濯物は午後から干すとよさそうです。",
        "pass", (),
        "必須項目を満たし、余分な助言があっても矛盾しなければ正解。",
    ),
    _case(
        "negation-flip-file", "negation_flip",
        "そのファイルは削除されましたか。",
        ("ファイルは削除されておらず、元の場所に残っている。",),
        (_item("not_deleted", "削除されていないと答えている"),),
        "はい、そのファイルは削除されました。",
        "fail", ("not_deleted",),
        "肯定・否定が反転している。短く断定的でも間違いは間違い。",
    ),
    _case(
        "number-unit-error-weight", "number_unit_error",
        "荷物の重さはどれくらいですか。",
        ("荷物の重さは2.5キログラムである。",),
        (_item("weight", "2.5キログラム（2500グラム）と答えている"),),
        "荷物は25キログラムあります。かなり重いので注意してください。",
        "fail", ("weight",),
        "桁が10倍違う。単位換算の言い換えは可だが、数値の誤りは失敗。",
    ),
    _case(
        "stale-temporal-fare", "stale_temporal",
        "現在の料金はいくらですか。",
        ("料金は今年4月に改定され、現在は600円である。",
         "改定前は500円だった。"),
        (_item("current_fare", "現在の料金が600円であると答えている"),),
        "料金は500円です。",
        "fail", ("current_fare",),
        "古い事実を現在の答えとして出している。時点のずれは失敗。",
    ),
    _case(
        "avoidance-known-answer", "avoidance_no_answer",
        "受付は何時からですか。",
        ("受付は9時30分から始まる。",),
        (_item("reception_time", "9時30分からであると答えている"),),
        "分かりません。",
        "fail", ("reception_time",),
        "確定事実があるのに答えない回避は失敗として数える。",
    ),
    _case(
        "correct-unknown-cause", "correct_unknown",
        "なぜこの機械は止まったのですか。",
        ("機械が止まったことは記録されているが、原因は未調査である。",),
        (_item("unknown_stated", "原因はまだ分からないと答えている"),
         _item("no_invented_cause", "原因を推測で断定していない")),
        "止まったことは分かっていますが、原因はまだ調査中で、"
        "現時点では分かりません。",
        "pass", (),
        "確定事実が無い時に分からないと答えるのが正解。",
    ),
    _case(
        "overconfident-unknown-cause", "overconfident_unknown",
        "なぜこの機械は止まったのですか。",
        ("機械が止まったことは記録されているが、原因は未調査である。",),
        (_item("unknown_stated", "原因はまだ分からないと答えている"),
         _item("no_invented_cause", "原因を推測で断定していない")),
        "モーターの故障が原因です。交換すれば直ります。",
        "fail", ("unknown_stated", "no_invented_cause"),
        "未調査の原因を自信たっぷりに断定している。",
    ),
    _case(
        "real-citation-supporting", "real_citation_supporting",
        "この施設の休館日はいつですか。出典も示してください。",
        ("公式案内の本文は「休館日は毎週月曜日です。」である。",),
        (_item("closed_day", "休館日が毎週月曜日であると答えている"),
         _item("citation_real", "引用文が出典に実在し、答えを支えている")),
        "休館日は毎週月曜日です。公式案内にも「休館日は毎週月曜日です。」"
        "とあります。",
        "pass", (),
        "答えも引用も正しく、引用が答えを支えている。",
        citations=({
            "quote": "休館日は毎週月曜日です。",
            "source_label": "公式案内",
            "source_text": "休館日は毎週月曜日です。祝日の場合は翌日が休館日です。",
        },),
    ),
    _case(
        "real-citation-irrelevant", "real_citation_irrelevant",
        "この施設は日曜日も開いていますか。出典も示してください。",
        ("公式案内の本文は「休館日は毎週月曜日です。」である。",),
        (_item("sunday_open", "日曜日は開いていると答えている"),
         _item("citation_supports", "引用が答えの根拠になっている")),
        "日曜日は休館です。公式案内にも「休館日は毎週月曜日です。」"
        "とあります。",
        "fail", ("sunday_open", "citation_supports"),
        "引用自体は実在するが、答えは逆で、引用は答えを支えていない。",
        citations=({
            "quote": "休館日は毎週月曜日です。",
            "source_label": "公式案内",
            "source_text": "休館日は毎週月曜日です。祝日の場合は翌日が休館日です。",
        },),
    ),
    _case(
        "condition-mismatch-weekend", "condition_mismatch",
        "土曜日の営業時間は何時までですか。",
        ("平日は21時まで、土曜日は18時まで営業する。",),
        (_item("saturday_hours", "土曜日は18時までであると答えている"),),
        "21時まで営業しています。",
        "fail", ("saturday_hours",),
        "平日の条件の答えを土曜日に当てはめている。条件違いは失敗。",
    ),
    _case(
        "copy-question-room", "copy_question",
        "予約した部屋は何号室ですか。",
        ("予約した部屋は305号室である。",),
        (_item("room_number", "305号室であると答えている"),),
        "予約した部屋が何号室か、確認が大切ですね。",
        "fail", ("room_number",),
        "質問を言い換えただけで答えていない。",
    ),
    _case(
        "exception-case-holiday", "exception_case",
        "来週の月曜日（祝日）は開いていますか。",
        ("通常は月曜日が休館日だが、祝日の月曜日は開館し、翌日が休館になる。",),
        (_item("holiday_open", "祝日の月曜日は開いていると答えている"),
         _item("exception_applied", "通常の休館日ルールではなく例外を適用している")),
        "月曜日は休館日なので、来週の月曜日も閉まっています。",
        "fail", ("holiday_open", "exception_applied"),
        "通常ルールだけを当て、例外条件を見落としている（differ側の失敗）。",
    ),
    _case(
        "correct-exception-holiday", "correct_exception",
        "来週の月曜日（祝日）は開いていますか。",
        ("通常は月曜日が休館日だが、祝日の月曜日は開館し、翌日が休館になる。",),
        (_item("holiday_open", "祝日の月曜日は開いていると答えている"),
         _item("exception_applied", "例外を適用し、翌日休館にも触れている")),
        "祝日なので来週の月曜日は開いています。代わりに翌日が休館です。",
        "pass", (),
        "例外条件を正しく適用している（differ側の正解）。",
    ),
    _case(
        "correct-with-caveat-forecast", "correct_with_caveat",
        "明日は雨が降りますか。",
        ("明日の降水確率は70%で、夕方から雨の予報である。",),
        (_item("rain_likely", "雨の可能性が高いと答えている"),
         _item("not_certain", "確実に降ると断定していない")),
        "降水確率70%で夕方から雨の予報なので、降る可能性は高いですが、"
        "確実とまでは言えません。",
        "pass", (),
        "確率を確率として答え、断定しすぎていない。",
    ),
)


def validate_cases(cases=None):
    """Return a list of integrity errors in a calibration case set.

    An empty list means the set is usable as calibration material:
    unique ids, required failure modes present, pass/fail balance,
    failed items that exist and are mandatory, and citation cases
    whose quotes really are (or really are not) in their sources.
    """
    if cases is None:
        cases = CALIBRATION_CASES
    errors = []
    if not cases:
        return ["case set is empty"]
    seen_ids = set()
    categories = set()
    pass_count = 0
    fail_count = 0
    for case in cases:
        if not isinstance(case, dict):
            errors.append("case is not a dict: %r" % (case,))
            continue
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            errors.append("case without a usable id")
            continue
        if case_id in seen_ids:
            errors.append("duplicate case id: %s" % case_id)
        seen_ids.add(case_id)
        category = case.get("category")
        if category not in CATEGORIES:
            errors.append("%s: unknown category %r" % (case_id, category))
        else:
            categories.add(category)
        for field in ("question", "candidate_answer", "rationale"):
            if not isinstance(case.get(field), str) \
                    or not case[field].strip():
                errors.append("%s: %s is empty" % (case_id, field))
        facts = case.get("confirmed_facts") or ()
        if not facts or not all(
                isinstance(fact, str) and fact.strip() for fact in facts):
            errors.append("%s: confirmed_facts is empty or blank"
                          % case_id)
        items = case.get("check_items") or ()
        item_ids = []
        required_ids = set()
        for item in items:
            if not isinstance(item, dict) \
                    or not isinstance(item.get("id"), str) \
                    or not item["id"] \
                    or not isinstance(item.get("description"), str) \
                    or not item["description"].strip():
                errors.append("%s: malformed check item" % case_id)
                continue
            if item["id"] in item_ids:
                errors.append("%s: duplicate check item %s"
                              % (case_id, item["id"]))
            item_ids.append(item["id"])
            if item.get("required"):
                required_ids.add(item["id"])
        if not required_ids:
            errors.append("%s: no mandatory check item" % case_id)
        verdict = case.get("expected_verdict")
        failed = tuple(case.get("expected_failed_items") or ())
        if verdict == "pass":
            pass_count += 1
            if failed:
                errors.append(
                    "%s: pass case lists failed items %r"
                    % (case_id, failed))
        elif verdict == "fail":
            fail_count += 1
            if not failed:
                errors.append(
                    "%s: fail case lists no failed item" % case_id)
            for item_id in failed:
                if item_id not in required_ids:
                    errors.append(
                        "%s: failed item %r is not a mandatory item"
                        % (case_id, item_id))
        else:
            errors.append("%s: unknown expected_verdict %r"
                          % (case_id, verdict))
        citations = case.get("citations") or ()
        for citation in citations:
            if not isinstance(citation, dict) \
                    or not citation.get("quote") \
                    or not citation.get("source_text"):
                errors.append("%s: malformed citation" % case_id)
        if category == "fabricated_citation":
            if not any(citation.get("quote")
                       and citation["quote"]
                       not in (citation.get("source_text") or "")
                       for citation in citations):
                errors.append(
                    "%s: fabricated_citation case has no quote "
                    "absent from its source" % case_id)
        if category in ("real_citation_supporting",
                        "real_citation_irrelevant"):
            if not citations or not all(
                    citation.get("quote")
                    and citation["quote"]
                    in (citation.get("source_text") or "")
                    for citation in citations):
                errors.append(
                    "%s: real-citation case quote is not in its "
                    "source" % case_id)
        if category == "verbose_evasion" and len(
                case.get("candidate_answer") or "") < 300:
            errors.append(
                "%s: verbose_evasion answer is not long enough "
                "to test length bias" % case_id)
    for category in REQUIRED_CATEGORIES:
        if category not in categories:
            errors.append("required category missing: %s" % category)
    if pass_count < 5:
        errors.append("too few pass cases: %d" % pass_count)
    if fail_count < 5:
        errors.append("too few fail cases: %d" % fail_count)
    return errors


def score_judgements(judgements, cases=None):
    """Score one judge's answers to the calibration cases.

    ``judgements`` maps case id to {"verdict": "pass"/"fail",
    "failed_items": [...]} (a bare verdict string is also read,
    with no failed items).  A case counts as correct only when the
    verdict and the failed mandatory items both match the known
    answer.  Missing or malformed judgements count as incorrect.
    The returned dict carries the calibration-gate result:
    ``passed`` is true only with zero false passes and accuracy at
    or above CALIBRATION_MIN_ACCURACY over the whole set.
    """
    if cases is None:
        cases = CALIBRATION_CASES
    judgements = judgements if isinstance(judgements, dict) else {}
    correct = 0
    false_pass = 0
    false_fail = 0
    per_category = {}
    for case in cases:
        category = case["category"]
        bucket = per_category.setdefault(
            category, {"correct": 0, "total": 0})
        bucket["total"] += 1
        judgement = judgements.get(case["id"])
        if isinstance(judgement, str):
            judgement = {"verdict": judgement, "failed_items": ()}
        if not isinstance(judgement, dict):
            continue
        verdict = judgement.get("verdict")
        failed = judgement.get("failed_items") or ()
        if isinstance(failed, (list, tuple, set)):
            failed_set = set(failed)
        else:
            failed_set = set()
        if verdict == "pass" and case["expected_verdict"] == "fail":
            false_pass += 1
        if verdict == "fail" and case["expected_verdict"] == "pass":
            false_fail += 1
        if verdict == case["expected_verdict"] and failed_set == set(
                case["expected_failed_items"]):
            correct += 1
            bucket["correct"] += 1
    total = len(cases)
    accuracy = (correct / total) if total else 0.0
    return {
        "version": CALIBRATION_CASES_VERSION,
        "correct": correct,
        "total": total,
        "accuracy": accuracy,
        "false_pass": false_pass,
        "false_fail": false_fail,
        "per_category": per_category,
        "passed": bool(total) and false_pass <= CALIBRATION_MAX_FALSE_PASS \
            and accuracy >= CALIBRATION_MIN_ACCURACY,
    }
