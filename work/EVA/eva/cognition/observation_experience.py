"""Local categorical feedback, never an authority or source of training labels."""
import re

from ..kernel import digest, now
from ..learning.method_lifecycle import _hex

KIND = "protected_observation_experience"
PREFIX = "protected-observation-experience:"
OUTCOMES = {
    "matched": "選択候補は今回の未見評価と再実行で一致した。",
    "setback": "選択候補について、再現された不一致があった。",
    "inconclusive": "選択候補の完全な照合結果は得られなかった。性能の失敗とは区別する。",
}
_FAMILY = re.compile(r"[a-z][a-z0-9_]{0,63}")
LABEL = "隔離した初回計測から次の活動を検討"

def view(row):
    if (type(row) is not dict or row.keys()!={"kind","_local_experience","outcome","public_task_family","at"}
            or row["kind"]!=KIND or row["_local_experience"] is not True or
            type(row["outcome"]) is not str or row["outcome"] not in OUTCOMES or type(row["at"]) is not str
            or type(row["public_task_family"]) is not str or not _FAMILY.fullmatch(row["public_task_family"])):
        return None
    return {"outcome":row["outcome"],"result":OUTCOMES[row["outcome"]],
            "public_task_family":row["public_task_family"],
            "scope":"今回の隔離された計測のみ。汎化・実運用効果の証明ではない。",
            "adoption":"この計測自体は採用・継承を認定しない。教師データとして利用しない。"}

def retain(store, binding, outcome, family):
    """Called only within the authenticated, isolated initial observer role."""
    if not store.db.in_transaction or not _hex(binding) or outcome not in OUTCOMES or not _FAMILY.fullmatch(family):
        raise PermissionError("preview_experience_without_verified_observation")
    key=PREFIX+binding
    prior=store.get("operational",key)
    if prior is None:
        with store.local_experience():
            store.put("operational",key,{"kind":KIND,"_local_experience":True,"outcome":outcome,"public_task_family":family,"at":now()})
    elif view(prior) is None or prior["outcome"]!=outcome or prior["public_task_family"]!=family:
        raise PermissionError("preview_experience_conflicting_observation")
    return key

def read(store,key):
    if type(key) is str and key.startswith(PREFIX) and _hex(key[len(PREFIX):]):
        return view(store.get("operational",key))

def admitted_seed(app):
    store=app.store
    for key,row in store.rows("operational",8,kind=KIND):
        if not (summary:=read(store,key)) or store.get("operational","center-seen:"+KIND+":"+key):
            continue
        return {"table":KIND,"record":key,"content":digest(summary),"label":LABEL,
                "experience":summary["result"],"refs":[],"depth":0}
