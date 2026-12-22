"""Data-only typed menu codec; no evaluator, store, or learning import."""
import json
import re

from .kernel import canonical, digest

MAX_PLANS = 12
MAX_STAGES = 5
STAGE_ROLES = frozenset({"whole_unary", "element_scope", "element_unary", "element_lift"})
_FAMILIES = {"absolute_sum": "符号付きリストの絶対値の合計",
             "absolute_median": "符号付きリストの絶対値の中央値"}
_PUBLIC = "eva-first-alternate-menu/1"
_FOLLOWUP = "eva-measured-alternate-menu/1"
_FOLLOWUP_SIGNAL = "independent_comparison_completed_not_adopted"
_RESPONSE = "eva-first-alternate-model-choice/1"
_SIGNAL = "some_results_inexact"
_EXPECT_LABEL = re.compile(r"P(?:[1-9]|1[0-2])\Z")
_ALLOWED_TYPES = {"num","nums"}
_MAX_WIRE = 8192

_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")

def _uuid(value):
    return type(value) is str and _UUID.fullmatch(value) is not None

def _parse(raw):
    if type(raw) is not str or not 1<=len(raw.encode("utf-8"))<=_MAX_WIRE:
        raise ValueError("first_alternate_wire_bounds")
    item=json.loads(raw)
    if type(item) is not dict or canonical(item)!=raw:
        raise ValueError("first_alternate_wire_not_canonical")
    return item


def _packet(family,request,plans,previous=None):
    result={"format":_PUBLIC,"request":request,"task_family":_FAMILIES[family],
            "aggregate":_SIGNAL,"shape":"nums>num",
            "choices":[{"id":f"P{i}","stages":p["stages"]} for i,p in enumerate(plans,1)]}
    if previous is not None:
        result.update(format=_FOLLOWUP,aggregate=_FOLLOWUP_SIGNAL,previous_stages=previous)
    return result


def _stages(value):
    return (type(value) is list and 2<=len(value)<=MAX_STAGES
            and all(type(stage) is dict and set(stage)=={"op","kind"}
                    and type(stage["op"]) is str and stage["op"] in STAGE_ROLES
                    and type(stage["kind"]) is str and stage["kind"] in _ALLOWED_TYPES
                    for stage in value))


def parse_public(packet):
    """Model role: validate immutable public bytes without opening a DB."""
    row=_parse(packet)
    fields={"format","request","task_family","aggregate","shape","choices"}
    followup=row.get("format")==_FOLLOWUP
    if (set(row)!=(fields | {"previous_stages"} if followup else fields)
            or row["format"]!=(_FOLLOWUP if followup else _PUBLIC) or not _uuid(row["request"])
            or row["task_family"] not in _FAMILIES.values()
            or row["aggregate"]!=(_FOLLOWUP_SIGNAL if followup else _SIGNAL)
            or row["shape"]!="nums>num" or type(row["choices"]) is not list
            or not 1<=len(row["choices"])<=MAX_PLANS
            or followup and not _stages(row["previous_stages"])):
        raise ValueError("first_alternate_public_shape")
    for i,item in enumerate(row["choices"],1):
        if (type(item) is not dict or set(item)!={"id","stages"} or item["id"]!=f"P{i}"
                or not _stages(item["stages"])
                or followup and item["stages"]==row["previous_stages"]):
            raise ValueError("first_alternate_public_menu_shape")
    return row


def response_from_model(packet,model_output):
    """Model role: redact the model output to one strict enum and add correlation."""
    row=parse_public(packet)
    if (type(model_output) is not dict or set(model_output)!={"choice"}
            or type(model_output["choice"]) is not str
            or model_output["choice"] not in {"none",*(menu["id"] for menu in row["choices"])}):
        raise ValueError("first_alternate_invalid_model_choice")
    return canonical({"format":_RESPONSE,"request":row["request"],
                      "packet_sha256":digest(packet),"choice":model_output["choice"]})

