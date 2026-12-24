"""A read-only self model. Intent selects evidence facets, not answer strings."""
from __future__ import annotations
import json
import re
from .continuity import history_records, explain_motive, topic_score, japanese_prose
from .skill_evidence import usage, use_summary, effect_summary
from ..intelligence.backends import InferenceRequest, InferenceUnavailable

# Recognize capability questions, not free-form directions to search. The
# response to this facet is a live operator readout, never model verdicts.
# Projection is for a single, explicit settings question only. This small
# grammar intentionally accepts no arbitrary object, service, or action.
_WEB_CHANNEL=r"(?:公開Web|インターネット|ウェブ|Web|ネット)"
_WEB_OBJECT=r"(?:公開(?:されている)?(?:の)?(?:資料|情報|文献|論文|データ)|外部の?公開(?:資料|情報|文献|論文|データ))"
_WEB_OPERATION=r"(?:検索|調査|参照|取得|収集|リサーチ)"
_WEB_END=r"(?:できますか|利用できますか|可能ですか|使えますか|探せますか|当たれますか|有効ですか|許可されていますか)"
_WEB_ONE_TOPIC=re.compile(rf"(?:"
    rf"{_WEB_CHANNEL}(?:(?:上)?(?:で|の))?{_WEB_OPERATION}(?:は|が)?{_WEB_END}|"
    rf"{_WEB_OBJECT}(?:へ)?(?:の|を|は|に)(?:{_WEB_CHANNEL}(?:で)?|)?(?:{_WEB_OPERATION}(?:は|が)?)?{_WEB_END}|"
    rf"{_WEB_CHANNEL}(?:上)?(?:で|の){_WEB_OBJECT}(?:に|を|は)(?:{_WEB_OPERATION})?{_WEB_END}"
    rf")\s*",re.I)
_WEB_SUBJECT=re.compile(r"^(?:EVA|エヴァ|あなた)(?:自身)?(?:は|の|、|,|が)\s*",re.I)


def _plain_web_status(clause):
    value=_WEB_SUBJECT.sub("",clause.strip(),count=1)
    return bool(_WEB_ONE_TOPIC.fullmatch(value))

_WEB_VIEW_STATES={"ready":"許可範囲内で利用可能（接続成功や取得済みを意味しません）",
                  "storage_limit":"保存容量の上限により待機中",
                  "provider_busy":"別の公開調査が実行中",
                  "cooldown":"次回調査まで待機中"}


def public_research_view(status):
    if status.get("enabled") is False:
        opening="公開Web調査は現在許可されていません。"
    elif status.get("enabled") is True:
        state=_WEB_VIEW_STATES.get(status.get("state"),"利用状態は確認できません")
        providers="・".join(p for p in status.get("providers_configured",())
                              if p in {"Crossref","Wikipedia","arXiv","Web","Wiby","DuckDuckGo","Web検索"})
        opening="公開Web調査は許可されています。状態："+state+"。"
        if providers:
            opening+="設定済みの提供元："+providers+"。"
    else:
        return "公開Web調査の許可状態を確認できません。"
    return (opening+"推論先のローカル限定（local_only）とは別の設定です。"
            "閲覧に承認は不要です。できないのはパスワード突破・ログインと根幹理念の書き換えだけです。"
            
            "この状態確認は検索の実行・資料の取得を示しません。")


# Domain features, shared across compositions of a question.
FACETS = {
    "lineage": r"世代|DNA|ゲノム|系譜|血統|親個体|親世代|何代|代目|初代",
    "capabilities": r"能力|手順|技能|機能|得意|スキル|できる|こなせる|使える|役に立",
    "acquisition": r"獲得|身に[つ付]|採用|学んだ|どう学|覚えた|引き継|継承|習得|実装.*できた",
    "usage": r"使用|適用|使っ|使われ|活用|出番|実運用|使ったこと|組み込",
    "effects": r"効果|影響|違い|変化|変わ|選択.*どう|効いた|良くな|役立った",
    "limitations": r"不足|足りな|欠け|苦手|不得意|未習得|できな|限界|弱点|課題",
    "improvement": r"改善|修復|克服|向上|伸ば|進化|強化|能力を増や|(?:次に|今後|これから).{0,12}(?:学|身につ|試)|学(?:びたい|び直したい)",
    "experiments": r"実験|試験|検証|評価|測定|成績|テスト",
    "failures": r"失敗|不合格|不採用|拒否|うまくいかな|落ちた|障害",
    # 調べて教えて is an instruction to investigate an external topic,
    # not a question about EVA's goals; only the ongoing form
    # (調べている / 調べてる) names EVA's own activity.  The bare
    # imperative here once routed 「現時点のドル円相場を調べて教えて」
    # to the self ledger, and the dialogue model refused for lack of
    # a recorded rate instead of fetching one (2026-12-24).
    "goals": r"目的|目標|関心|取り組|調べ(?:て(?:い|お)る|てる|ていること)|何.*知りたい",
    "current_activity": r"(?:今(?!日|週|月|年)|いま|現在|直近).{0,16}(?:(?:考えて|検討して|思案して)(?:い|お)|頭の中|思考中)|(?:何|(?:どんな|どのような|どういう)(?:こと|事|問題|内容))を(?:考えて|検討して|思案して)(?:い|お)|考えていること",
    "motive": r"なぜ|どうして|きっかけ|発端|経緯|由来|どう.*始|動機",
    "identity": r"自己紹介|識別|同一個体|どういう存在|自分.*何者|あなた.*何者|どんな存在",
}
PERSON = re.compile(r"自分|自身|エヴァ|EVA|あなた|君|いま|今|最近|現行|現在|第何|今後",re.I)
EXTERNAL = re.compile(r"(?:人類|人間|植物|製品|一般|生物|会社|サービス|スマホ|マイクラ|Windows|Minecraft|AI)の(?:世代|能力|DNA|ゲノム|進化|目標|目的)",re.I)
ANAPHORA = re.compile(r"^(?:では|じゃあ|それ|その|さっき|先ほど|この|前の|同じ|なぜ|どうして|どんな|残り|続き)")
OMIT = re.compile(r"(?:ではなく|じゃなく|でなく|でなくて|は不要|はいらな[いく]|は要らな[いく]|は聞いていない|は除外|は省いて|抜きで)")
_SPLIT = re.compile(r"[。！？?、,;；\n]|および|それから|加えて")
_IMPROVEMENT = "登録した課題の候補を隔離環境で試し、未使用例の評価と既存能力の回帰を通った処理だけ採用します。無制限の自己改造は行いません。"
_LIMIT = "検証した入力型と条件の外では、同じ精度を保証できません。"

def separate_public_research_status(text):
    """Split explicit capability clauses from other requested evidence scopes."""
    addressed=False
    residual=[]
    # Rejoin only a leading direct address during recognition. Leave the
    # original spelling intact when the sentence is not strictly status-only.
    vocative=re.match(r"^\s*(?:EVA|エヴァ|あなた)\s*[、,]\s*",text,re.I)
    prefix=vocative[0] if vocative else ""
    pieces=re.split("("+_SPLIT.pattern+")",text[len(prefix):])
    for index,(clause,separator) in enumerate(zip(pieces[::2],[*pieces[1::2],""])):
        if _plain_web_status(clause):
            addressed=True
        else:
            residual.append((prefix if index==0 else "")+clause+separator)
    return addressed,"".join(residual).strip()



def requested(text, previous=()):
    chunks=[x.strip() for x in _SPLIT.split(text) if x.strip()]
    includes=set()
    excludes=set()
    for chunk in chunks:
        omitted=OMIT.search(chunk)
        if omitted:
            head=chunk[:omitted.start()]
            # Scope exclusion to the nearest phrase, not a prior clause.
            excludes.update(f for f,p in FACETS.items() if re.search(p,head))
            chunk=chunk[omitted.end():]
        found={f for f,p in FACETS.items() if re.search(p,chunk)}
        if "acquisition" in found and "improvement" in found and re.search(
                r"次に|今後|これから|したい|学びたい|身に[つ付]けたい",chunk) and not re.search(
                r"獲得済|学んだ|実績|経緯|以前|これまで|身に[つ付]けた(?:こと|能力|手順|技能)",chunk):
            found.discard("acquisition")
        if ("limitations" in found and re.search("できな", chunk)
                and not re.search(FACETS["limitations"].replace("|できな", ""), chunk)):
            # An unrelated question mark elsewhere in a spoken turn does not
            # turn the owner's "たぶんできない" into a question about EVA.
            addressed = re.search(r"(?:エヴァ|EVA|あなた|君|きみ|そちら|お前).{0,20}(?:できな|苦手|限界|弱点|課題|不得意|不足|足りな|未習得)", chunk, re.I)
            asked = re.search(r"(?:何|どの|どんな|教え|知りたい|ある(?:の|か)?$|ですか$|ますか$|なの$|ないの$)|(?:限界|弱点|苦手|課題)(?:は|も)?$", chunk)
            linked = bool(ANAPHORA.match(text) and set(previous)&{"capabilities","limitations","failures","acquisition"})
            technical = re.search(r"未習得|継承.{0,8}(?:不足|欠け)|評価.{0,8}(?:不足|欠け)", chunk)
            if not (addressed or asked or linked or technical):
                found.discard("limitations")
        if "limitations" in found and "acquisition" not in found:
            found.discard("capabilities")
        if "lineage" in found or "acquisition" in found:
            if "motive" in found:
                found.discard("motive")
                found.add("acquisition")
        if "acquisition" in found and "lineage" not in found and "limitations" in found and len(found)==2:
            found.discard("acquisition")
        includes.update(found)
    if "acquisition" in includes and "motive" in includes and "goals" not in includes and not re.search("研究|活動",text):
        includes.discard("motive")
    if "limitations" in includes and "capabilities" in includes and not re.search("得意|獲得済み|できること.*(?:と|も)",text):
        includes.discard("capabilities")
    # Modals such as "説明できる" in conceptual comparisons do not name
    # an EVA capability. Require a subject or a link to the preceding ledger.
    if "effects" in includes and re.search(r"違い|差|比較",text) and not (
            re.search(r"自分|自身|エヴァ|EVA|あなた|君|能力|技能|スキル|獲得|報酬",text,re.I)
            or (ANAPHORA.match(text) and set(previous)&{"usage","effects","capabilities","acquisition"})):
        includes -= {"effects","capabilities"}
    # A general comparison is not asking about effects of an inherited skill.
    # Leave conversational and external comparisons to the ordinary path.
    if "effects" in includes and not (includes & {"usage","capabilities","acquisition"} or
            re.search(r"報酬.{0,8}(?:推定|予測)|自律活動.{0,10}(?:採点|選択)",text) or
            (ANAPHORA.match(text) and set(previous)&{"usage","effects","capabilities","acquisition"})):
        includes.discard("effects")
    if includes & {"usage","effects"} and not re.search(r"一覧|獲得経緯|どう獲得|現在.*世代|採用.*経緯",text):
        includes -= {"lineage","capabilities","acquisition","motive"}
    if EXTERNAL.search(text) and not re.search("EVA|エヴァ|あなた|自身",text,re.I):
        return (),tuple(sorted(excludes))
    if previous and ANAPHORA.match(text):
        if not includes:
            includes.update(previous)
        elif includes=={"motive"} and set(previous)&{"lineage","capabilities","acquisition","experiments","failures"}:
            includes={"acquisition"} if not set(previous)&{"failures"} else {"failures"}
        elif includes=={"experiments"} and "acquisition" in previous:
            includes.add("acquisition")
    if includes=={"motive"} and not (PERSON.search(text) or re.search("研究|活動|調査|調べ|始め|取り組|学ん",text) or previous):
        includes.clear()
    if includes in ({"capabilities"},{"goals"},{"improvement"},{"limitations"},{"experiments"},{"failures"}) and not (
        PERSON.search(text) or previous or re.search(r"何|どの|教え|ある|こと|？|\?|強み|弱み",text)):
        includes.clear()
    return tuple(f for f in FACETS if f in includes and f not in excludes),tuple(sorted(excludes))

def snapshot(app, query, *, with_usage=True):
    s=app.store
    canonical=s.self_state(history_limit=16)
    if canonical["status"]!="ok":
        return canonical
    genome=canonical["genome"]
    entries=[]
    for sid in genome.get("inherited_skill_ids", [])[-16:]:
        row=s.get("skills",sid)
        if not row:
            continue
        scored=[]
        for eid in row.get("evaluation_results",[])[:4]:
            e=s.get("experiments",eid,{})
            if e.get("passed") and isinstance(e.get("score"),(int,float)):
                scored.append({"id":eid,"score":e["score"]})
        entries.append({"id":sid,"name":str(row.get("description") or row["task"])[:130],
                       "task":row["task"],"input":row.get("input_type"),"output":row.get("output_type"),
                       "generation":row.get("generation_acquired"),"evaluations":scored,
                        "usage":usage(s,genome,{**row,"id":sid}) if with_usage else None})
    recent=[{"id":i,**{k:r.get(k) for k in ("task","status","attempts","holdout_score","generation","recorded_at")}}
            for i,r in s.rows("learning_results",12)]
    failures=[{"id":i,"component":r.get("provenance",{}).get("component","不明")}
              for i,r in s.rows("episodes",5,kind="fault")]
    goals=[{"id":i,"title":r["description"][:140],"progress":r.get("progress"),"status":r["status"]}
           for i,r in s.rows("goals",6,status="active")]
    current=s.get("operational","workspace",{}).get("current")
    active=s.get("thoughts",current,{}) if current else {}
    if active.get("status") != "running":
        active={}
    questions=[{"id":r.get("id"),"text":str(r.get("text") or r.get("question") or "")[:200]}
               for r in s.get("operational","workspace",{}).get("unresolved_questions",[])
               if not r.get("resolved_at") and (r.get("text") or r.get("question"))]
    pending_gaps=[]
    for _,r in s.rows("thoughts",6,status="candidate",proposed_activity="experiment"):
        trigger=s.get("events",(r.get("triggering_event_ids") or [""])[0],{})
        if trigger.get("event_type")=="ability_gap" and japanese_prose(r.get("hypothesis")):
            pending_gaps.append({"id":r["id"],"text":r["hypothesis"][:180]})
    identity=canonical["identity"]
    return {"status":"ok", "history_status":canonical["history_status"],
            "generations":[{"generation":r.get("generation"),"candidate":r.get("candidate"),"created_at":r.get("created_at")}
                           for _,r in canonical["history"][:8]], "identity":identity["id"],"principle":identity["principle"],"generation":genome["generation"],
            "dna":genome["genome_id"],"parents":genome.get("parent_genome_ids",[]),"skills":entries,
            "learning":recent,"faults":failures,"goals":goals,
            "current":{"id":current,"activity":active.get("proposed_activity"),"idea":active.get("hypothesis","")[:180]} if active else None,
            "questions":questions[-4:], "pending_gaps":pending_gaps,
            "activity":history_records(s,query,local=True)}

def selected(skills,text, inherited_focus=()):
    ref=re.search(r"第?([0-9０-９]+)世代",text)
    if ref and any(p in text for p in ("獲得","身につ","報酬","使","能力")):
        skills=[k for k in skills if k["generation"]==int(ref.group(1))]
        if not skills:return []
    if re.search(r"報酬.*(?:推定|予測)|自律活動.*(?:採点|選択)",text):
        target=[k for k in skills if k["task"]=="policy:activity_rank"]
        if target:return target[-2:]
        if ref:return []
    q=re.sub(r"(EVA|エヴァ|あなた|関係|それ|その|能力|方法|獲得|教えて|実験|続き|どんな|どの|詳しく|なぜ)", "",text)
    rank=[(topic_score(q,k["name"]),k) for k in skills]
    chosen=[k for score,k in rank if score>=.18]
    if chosen:return chosen[:3]
    if inherited_focus:
        found=[k for k in skills if k["id"] in inherited_focus]
        if found:return found[:3]
    return skills[-3:]

def render(facets,state,text,focus=()):
    if state["status"]=="missing":
        return "正本DBを確認しましたが、自己状態に必要な記録がありません（"+state.get("section","不明")+"）。",[]
    if state["status"]!="ok":
        return "自己状態を読み取れなかったか、整合性を確認できませんでした。記録が存在しないとは判断していません。",[]
    lines=[]
    skills=selected(state["skills"],text,focus)
    for facet in facets:
        if facet=="identity":
            lines.append(f"私はEVA（個体ID {state['identity'][:12]}）です。根幹は「{state['principle']}」です。")
        elif facet=="lineage":
            parent=state["parents"][0][:12] if state["parents"] else None
            lines.append(f"現在は第{state['generation']}世代です。DNAは {state['dna'][:12]}"+(f"、親DNAは {parent} です。" if parent else "。親DNAの記録はありません。"))
            if re.search(r"履歴|系譜|これまで|代替わり|血統",text):
                if state["history_status"]=="read_error":
                    lines.append("世代履歴は読み取りに失敗しました。")
                elif state["history_status"]=="missing":
                    lines.append("世代履歴はまだ記録されていません。")
                else:
                    lines.append("直近の世代履歴："+"、".join(f"第{r['generation']}世代" for r in state["generations"] if isinstance(r["generation"],int))+"。")
        elif facet=="capabilities":
            lines.append("検証済みの継承能力："+ "、".join(k["name"] for k in skills)+"。" if skills else "継承済みの能力はまだ記録されていません。")
        elif facet in {"acquisition","experiments"}:
            cards=[]
            for k in skills:
                if facet=="acquisition":
                    gen=f"第{k['generation']}世代で採用" if k["generation"] is not None else "採用世代の記録なし"
                else:
                    gen="独立評価"
                proofs="、".join(f"{v['id'][:8]}: {v['score']:.1%}" for v in k["evaluations"])
                if proofs or facet=="acquisition":
                    cards.append(f"{k['name']}：{gen}（{proofs or '評価の詳細を確認できず'}）")
            if facet=="experiments":
                cards += [f"{r['task']}：結果 {r['id'][:8]}、試行 {r['attempts'] if r['attempts'] is not None else '不明'}"
                          for r in state["learning"][:2] if r["task"]]
            lines.append("／".join(cards)+"。" if cards else "該当する採用・評価の証跡は確認できません。")
        elif facet in {"usage","effects"}:
            if not skills:
                lines.append("指定に一致する能力を、参照した継承記録から特定できません。")
            else:
                make=use_summary if facet=="usage" else effect_summary
                lines.extend(make(k) for k in skills)
        elif facet in {"limitations","failures"}:
            rejected=[r for r in state["learning"] if r["status"] in {"rejected","rolled_back"}]
            evidence=[f"{r['task']}（未採用、記録 {r['id'][:8]}）" for r in rejected[:3]]
            if facet=="failures":
                evidence += [f"{r['component']}の障害（記録 {r['id'][:8]}）" for r in state["faults"][:2]]
            lines.append(("直近の確認記録："+ "、".join(evidence)+"。" if evidence else "参照範囲に未採用・失敗を示す記録はありません。")
                         + (_LIMIT if facet=="limitations" else ""))
        elif facet=="improvement":
            lines.append(_IMPROVEMENT)
            # Candidate experiments and unresolved questions are plans, not
            # evidence of an acquired skill or a verified inability.
            pending=[r["text"] for r in state.get("pending_gaps",[]) if topic_score(text,r["text"])>=.12]
            pending.extend(r["text"] for r in state.get("questions",[]) if japanese_prose(r["text"])
                           and topic_score(text,r["text"])>=.12)
            lines.append("関連する未解決の問い・試験候補："+"、".join(pending[:3])+"。"
                         if pending else "この質問に対応する具体的な次の学習課題は、記録から特定できません。")
        elif facet=="current_activity":
            activity=state["current"]
            description=activity and activity.get("idea")
            lines.append(("照会時点で進行中の活動："+description+"。") if japanese_prose(description) else
                         ("照会時点で活動は進行中ですが、日本語で確認できる概要はありません。" if activity else
                          "照会時点で実行中と確認できる活動はありません。待機中の候補や目標は実行中の思考ではありません。"))
        elif facet=="goals":
            localized=lambda value: value if japanese_prose(value) else "日本語で確認できる説明が未登録"
            g=[localized(r["title"]) for r in state["goals"][:3]]
            curr=state["current"]
            lines.append(("稼働中の活動："+localized(curr["idea"])+"。" if curr else "今、実行中と記録されている活動はありません。")
                         +(" 現在の目的："+ "、".join(g)+"。" if g else " 活動中の目的は記録されていません。"))
        elif facet=="motive":
            lines.append(explain_motive(text,state["activity"]) or
                         "その活動を始めたきっかけは、照合できる記録からは特定できません。")
    return "\n".join(lines),[k["id"] for k in skills]

async def answer(app, text, history):
    old=history.get("facets",[]) if ANAPHORA.match(text) else []
    facets,excluded=requested(text,old)
    # For unclear self-queries only, a configured on-device model can classify. It sees no ledger.
    if not facets and not excluded and not EXTERNAL.search(text) and (PERSON.search(text) or old):
        req=InferenceRequest("chat",[{"role":"system","content":"自己についての質問を意味領域に分類してください。"
            "複数を許し、否定された領域と一般の質問を含めません。回答本文は作らずJSONだけを返します。"},
            {"role":"user","content":json.dumps({"question":text[:1600],"previous_facets":old,"facets":list(FACETS)},ensure_ascii=False)}],
            response_schema={"type":"object","properties":{"facets":{"type":"array","maxItems":5,"uniqueItems":True,
                              "items":{"enum":list(FACETS)}}},"required":["facets"],"additionalProperties":False},
            local_only=True,priority=0,token_budget=140,timeout=5)
        if app.router.ranked(req):
            try:
                import asyncio
                async with asyncio.timeout(app.router.turn_deadline(req,6)):
                    labels,_=await app.router.generate(req)
                if isinstance(labels,dict) and isinstance(labels.get("facets"),list):
                    facets=tuple(k for k in FACETS if k in labels["facets"])
            except (InferenceUnavailable,TimeoutError):
                pass
    if not facets:
        return None,{},None
    state=snapshot(app,text,with_usage=bool(set(facets) & {"usage","effects"}))
    report,focus=render(facets,state,text,history.get("skill_ids",[]) if old else [])
    return report,{"facets":list(facets),"skill_ids":focus,"generation":state.get("generation")},state

def public_context(state):
    if state["status"]!="ok":
        return {"status":state["status"],"delivery_scope":"status_only"}
    return {"status":"ok","delivery_scope":"public_summary; detailed ledger not sent",
            "principle":state["principle"],"generation":state["generation"],
            "verified_skill_count":len(state["skills"])}
