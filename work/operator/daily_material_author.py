"""Prepare unsigned Daily material from separately pinned evaluator records."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from eva.cognition.daily_wire_exposure import CHECK, FORMAT, MAX_TOKENS, literal
from eva.kernel import canonical, digest
from eva.learning import Task, input_signature
from eva.perception.example_manifest import parse_table
from eva.research.public_lane import publish
from daily_evaluation_supply import bounded_json

FIELDS = ("dataset", "criterion", "input_type", "output_type")
SPLITS = ("training", "holdout", "replay")
HEX = re.compile(r"[0-9a-f]{64}")
RECORD = re.compile(r" *[A-Za-z0-9-]{1,60} *")
IDENTIFIER = re.compile(r"[A-Za-z0-9-]{1,60}")
# Only unary semantics with an independently computable answer on a covered field.
# No AST, constant or output from the candidate is accepted as an oracle.
TYPED = {
    "dsl-strip/1": ("前後の空白を除去", "text", "text", ("strip",)),
    "dsl-lower/1": ("空白を保持して小文字化", "text", "text", ("lower",)),
    "dsl-strip-length/1": ("前後の空白を除いた文字数", "text", "num", ("strip","text_len")),
    "dsl-raw-length/1": ("空白を含む文字数", "text", "num", ("text_len",)),
    "dsl-split/1": ("空白区切りの文字列リスト", "text", "texts", ("split",)),
    "dsl-lower-split/1": ("小文字化後の空白区切りリスト", "text", "texts", ("lower","split")),
}
REFERENCES = {
    **{k:v[:3] for k,v in TYPED.items()},
    "ascii-trim-lower/1": ("空白除去と小文字化", "text", "text"),
    "ascii-identifier-length/1": ("識別子の文字数", "text", "num"),
}


# The independent side authorizes semantics, not a dataset name or candidate.
# Tuple fields: canonical criterion, source type, result type, DSL operation.
METHODS={
    "absolute/1":("絶対値","num","num","abs"),
    "negative/1":("負数の判定","num","bool","lt"),
    "positive-part/1":("負数をゼロに置換","num","num","if"),
    "sum/1":("数列の合計","nums","num","sum"),
    "mean/1":("算術平均","nums","num","mean"),
    "median/1":("中央値","nums","num","median"),
    "minimum/1":("最小値","nums","num","min"),
    "maximum/1":("最大値","nums","num","max"),
    "ascending/1":("数列の昇順整列","nums","nums","sort"),
    "reverse/1":("数列の逆順","nums","nums","reverse"),
    "squares/1":("ベクトルの自己内積","nums","num","dot"),
    "absolute-list/1":("各要素の絶対値","nums","nums","map"),
    "lengths/1":("各文字列の文字数","texts","nums","map"),
    "count/1":("文字列リストの要素数","texts","num","list_len"),
    "neighbors/1":("rootの隣接ノードを格納順に列挙","graph","texts","neighbors"),
}
REFERENCES.update({k:v[:3] for k,v in METHODS.items()})

def method_answer(name,value):
    from eva.dsl import execute,node,typecheck
    from eva.cognition.daily_wire_exposure import typed_atoms
    _,source,target,op=METHODS[name]
    if not typecheck(value,source):raise ValueError("method_input_type")
    typed_atoms(value)
    x=node("input",source)
    zero=node("const","num",value=0)
    args=[x]
    if op=="lt":args.append(zero)
    if op=="if":args=[node("lt","bool",x,zero),zero,x]
    if op=="map":args.append(node("abs" if source=="nums" else "text_len","num",node("item",source[:-1])))
    if op=="dot":args.append(x)
    if op=="neighbors":args.append(node("const","text",value="root"))
    answer,_=execute(dict(input_type=source,output_type=target,ast=node(op,target,*args)),value)
    # Second implementation independent of the DSL interpreter and learner.
    v=value
    if source=="nums":
        ordered=[]
        total=squared=0
        for a in v:
            ordered.insert(sum(b<=a for b in ordered),a)
            total+=a
            squared+=a*a
        half=len(v)//2
        expected={"sum":total,"mean":total/len(v),"median":(ordered[half]+ordered[(len(v)-1)//2])/2,
            "min":ordered[0],"max":ordered[-1],"sort":ordered,"reverse":v[::-1],"dot":squared,
            "map":[a if a>=0 else -a for a in v]}[op]
    elif source=="num":expected={"abs":max(v,-v),"lt":v<0,"if":max(v,0)}[op]
    elif source=="texts":expected=[len(a.encode("ascii")) for a in v] if op=="map" else sum(1 for a in v)
    else:expected=list(v["root"])
    if not typecheck(answer,target) or answer!=expected:raise ValueError("inconsistent_reference_calculation")
    return expected

def exact(root, spec):
    name = spec["file"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+[.]json", name):
        raise ValueError("invalid_evaluator_record_name")
    path = root / name
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("evaluator_record_outside_root")
    data, actual = bounded_json(path, 650_000 if spec.get("kind") == FORMAT else 32_000)
    if actual != spec["sha256"]:
        raise ValueError("evaluator_record_digest_mismatch")
    return data, actual


def reference(value, reference_id="ascii-trim-lower/1"):
    if reference_id in METHODS:
        return method_answer(reference_id,value)
    if reference_id in TYPED:
        from eva.dsl import SIGNATURES, execute, typecheck
        if type(value) is not str or len(value)>96 or not RECORD.fullmatch(value):
            raise ValueError("out_of_reference_scope")
        _,source,target,steps=TYPED[reference_id]
        node={"op":"input","type":source}
        for name in steps:
            args,output=SIGNATURES[name]
            if args!=(node["type"],):
                raise ValueError("reference_type_changed")
            node={"op":name,"type":output,"args":[node]}
        result,_=execute({"input_type":source,"output_type":target,"ast":node},value)
        raw=value.encode("ascii")
        trimmed=raw.replace(b" ",b"")
        expected={"dsl-strip/1":trimmed.decode(),"dsl-lower/1":raw.lower().decode(),
            "dsl-strip-length/1":len(trimmed),"dsl-raw-length/1":len(raw),
            "dsl-split/1":[trimmed.decode()],"dsl-lower-split/1":[trimmed.lower().decode()]}[reference_id]
        if not typecheck(result,target) or canonical(expected)!=canonical(result):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    if reference_id == "ascii-identifier-length/1":
        # The journal covers a whole standalone ASCII field, not substrings,
        # arbitrary Unicode, or a concatenation of several fields.
        if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
            raise ValueError("out_of_reference_scope")
        expected = len(value)
        if expected != sum(1 for _ in value.encode("ascii")):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    if reference_id != "ascii-trim-lower/1":
        raise ValueError("unsupported_reference")
    if not isinstance(value, str) or len(value) > 96 or not RECORD.fullmatch(value):
        raise ValueError("out_of_reference_scope")
    # A second implementation spells out the finite ASCII reference.
    expected = value.strip(" ").lower()
    chars = [chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in value if c != " "]
    if expected != "".join(chars):
        raise ValueError("inconsistent_reference_calculation")
    return expected


def exposed(raw,wire,exposure):
    if type(raw)==str:return literal(raw) in wire
    from eva.cognition.daily_wire_exposure import typed_atoms
    return exposure.get("typed_capture")!="bounded-atoms/1" or bool(typed_atoms(raw)&wire)

def prepare(root, policy_path, pin, request):
    policy, policy_digest = bounded_json(policy_path, 32_000)
    if not HEX.fullmatch(pin) or policy_digest != pin:
        raise ValueError("evaluator_policy_digest_mismatch")
    reference_id = policy.get("reference")
    if (policy.get("format") != "eva-daily-material-author-policy/1" or
            type(reference_id) is not str or reference_id not in REFERENCES or
            tuple(policy.get(field) for field in FIELDS[1:]) != REFERENCES[reference_id]):
        raise ValueError("unsupported_reference")
    if (request.get("state") != "requires_independent_review" or
            not HEX.fullmatch(request["request"]) or
            any(policy[key] != request["task"][key] for key in FIELDS) or
            sorted(set(policy["research_sources"])) != request["research_sources"] or
            not request["research_sources"] or
            not all(HEX.fullmatch(item) for item in request["research_sources"])):
        raise ValueError("request_outside_approved_scope")

    exposure, exposure_sha = exact(root, policy["exposure_inventory"])
    if (exposure.get("format") != FORMAT or
            exposure.get("identity") != request["identity"] or
            request["request"] not in exposure["requests"] or
            type(exposure["calls"]) is not int or exposure["calls"] < 1 or
            not HEX.fullmatch(exposure["head"]) or
            not isinstance(exposure["seen"], list) or
            not all(HEX.fullmatch(item) for item in exposure["seen"]) or
            not isinstance(exposure["literal_fields"], list) or
            not 1 <= len(exposure["literal_fields"]) <= MAX_TOKENS or
            not all(HEX.fullmatch(item) for item in exposure["literal_fields"])):
        raise ValueError("unbound_exposure_inventory")
    seen, wire = set(exposure["seen"]), set(exposure["literal_fields"])
    material, origins, records, occupied = {}, {}, {}, set()
    spec = {key: policy[key] for key in (*FIELDS, "context")}
    for split in SPLITS:
        data, file_sha = exact(root, policy["records"][split])
        origin = data["origin"]
        if (data.get("format") != "eva-daily-evaluator-records/1" or data.get("split") != split or
                not isinstance(origin, str) or not 8 <= len(origin.strip()) <= 230 or
                origin.strip().casefold() in {x.strip().casefold() for x in origins.values()} or
                not isinstance(data["inputs"], list) or not 1 <= len(data["inputs"]) <= 24):
            raise ValueError("invalid_evaluator_source")
        rows = []
        for raw in data["inputs"]:
            expected = reference(raw, reference_id)
            fingerprint = digest(input_signature(raw))
            if fingerprint in occupied or (split != "training" and (fingerprint in seen or exposed(raw,wire,exposure))):
                raise ValueError("input_overlap_or_exposure")
            occupied.add(fingerprint)
            rows.append([raw] if split == "replay" else [raw, expected])
        table = {"format": "eva-observed-examples/1", "schema": spec, "split": split, "rows": rows}
        if not parse_table(canonical(table)):
            raise ValueError("material_schema_invalid")
        origins[split], records[split], material[split] = origin, file_sha, table
    Task(policy_digest, spec["criterion"], spec["input_type"], spec["output_type"],
         material["training"]["rows"], material["holdout"]["rows"]).validate()
    item = {"research_anchors": request["research_sources"], "provenance": origins,
            "non_exposure_attested": False, "exposure_check": CHECK, "material": material}
    receipt = {"request": request["request"], "policy_sha256": policy_digest,
               "exposure_inventory_sha256": exposure_sha, "source_sha256": records, "state": "unsigned",
               "rows": {key: len(table["rows"]) for key, table in material.items()},
               "candidate_sha256": hashlib.sha256(canonical(item).encode()).hexdigest()}
    return item, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("policy", "queue", "records", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    try:
        records = args.records.resolve(strict=True)
        # An evaluator-only new output folder is required; never overwrite a pool.
        out = args.output.resolve()
        if out.exists() or out.is_relative_to(args.queue.resolve().parent):
            raise ValueError("output_must_be_new_and_separate_from_queue")
        queue, _ = bounded_json(args.queue, 650_000)
        if queue.get("format") != "eva-independent-daily-review-queue/1":
            raise ValueError("review_queue_format")
        matching = [row for row in queue["requests"] if row.get("request") == args.request]
        if len(matching) != 1:
            raise ValueError("review_request_not_unique")
        item, receipt = prepare(records, args.policy, args.policy_sha256, matching[0])
        out.mkdir(exist_ok=False)
        # Write exact canonical bytes for the existing catalogue hash check.
        (out / "candidate.dataset.json").write_bytes(canonical(item).encode())
        publish(out / "author-receipt.json", receipt)
        print(json.dumps(receipt, ensure_ascii=True), flush=True)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("DAILY_MATERIAL_AUTHOR_REFUSED " + (str(exc) if type(exc) is ValueError else type(exc).__name__),
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
