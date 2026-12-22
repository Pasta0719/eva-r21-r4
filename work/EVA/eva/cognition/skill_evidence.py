"""Join adoption and evaluation with application receipts, without inferring a causal gain."""
from ..learning import POLICY_SLOTS

def usage(store, genome, skill):
    sid=skill["id"]
    task=skill["task"]
    slot=POLICY_SLOTS.get(task)
    bound=bool(slot and genome.get(slot[0],{}).get(slot[1])==sid)
    selections=store.rows("episodes",20,kind="policy_selection",**{"provenance.skill_id":sid})
    applications=store.rows("episodes",20,kind="skill_application",**{"provenance.skill_id":sid})
    rows=[]
    for eid,row in selections:
        p=row["provenance"]
        evidence=p.get("evidence",{})
        actual=store.rows("history",1,selection_id=eid)
        finished=actual[0][1] if actual else None
        rows.append({"id":eid,"at":row["timestamp"],"activity":p.get("activity"),
            "counterfactual_activity":evidence.get("candidate_without_kind"),
            "chosen":p.get("thought"),"without":evidence.get("candidate_without_policy"),
            "used":evidence.get("evaluated_count",0)>0,"changed":evidence.get("changed_choice"),
            "delta":evidence.get("score_delta"),"candidate_count":evidence.get("candidate_count",0),
            "reward":finished.get("reward") if finished and not finished.get("error") else None,
            "status":"error" if finished and finished.get("error") else "finished" if finished else "no_result_record"})
    return {"bound":bound,"slot":task if slot else None,
            "selections":rows,"applications":[{"id":i,"at":r["timestamp"],"scope":r.get("provenance",{}).get("usage_scope","activity"),
                                              "thought":r.get("provenance",{}).get("thought")} for i,r in applications],
            "window":20,"outcome_comparison":"not_measured"}

def use_summary(skill):
    u=skill["usage"]; actual=[r for r in u["selections"] if r["used"]]
    applied=u["applications"]
    label=skill["name"]
    bound=" 現行DNAでは自律活動の採点に接続されています。" if u["bound"] and u["slot"]=="policy:activity_rank" else ""
    if actual:
        r=actual[0]
        return (f"「{label}」は自律活動の候補採点で使った記録があります（{r['id'][:8]}、候補{r['candidate_count']}件）。"
                +bound)
    if applied:
        r=applied[0]
        source="手動実行" if r["scope"]=="manual" else "実活動中の能力適用"
        return f"「{label}」には{source}の記録があります（{r['id'][:8]}）。"+bound
    if u["selections"]:
        return f"「{label}」は採点時に既定値へ戻った記録のみで、能力を使えたとは確認できません。"+bound
    return f"「{label}」の実運用での使用を示す記録は確認できません。未使用とは断定しません。"+bound

def effect_summary(skill):
    u=skill["usage"]
    measured=[r for r in u["selections"] if r["used"] and r["candidate_count"]>=2 and r["changed"] is not None]
    if not measured:
        return f"「{skill['name']}」が選択を変えたか比較した記録はありません。実運用の改善効果も未測定です。"
    changes=[r for r in measured if r["changed"]]
    result=(f"「{skill['name']}」を外した採点と同じ候補・乱数で比較し、直近の測定{len(measured)}件中{len(changes)}件で選択が変わりました。")
    if changes:
        row=changes[0]
        result+=f" 例（{row['id'][:8]}）：通常は {row['activity']}／{row['chosen'][:8]}、能力なしなら {row['counterfactual_activity']}／{row['without'][:8]}。"
        if row["reward"] is not None:
            result+=f" 実際に選んだ活動の報酬は {row['reward']:.3f} でした。"
    return result+" 選ばなかった活動の結果は実測していないため、選択が良くなったかは未測定です。"
