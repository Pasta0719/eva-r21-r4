"""Bounded replay of a typed expression over source-bound training inputs."""
from ..kernel import digest

MAX_CASES = 12


def catalogue(refs, groups):
    sources = {r["document_id"]:(label,r) for label,r in refs.items()}
    out = {}
    for group in groups.values():
        for doc, sha, rows in group["training"]:
            target = sources.get(doc)
            if doc not in group.get("_source_bindings", {}) or not target or target[1]["sha256"] != sha:
                continue
            label, ref = target
            ident = "B" + str(len(out)+1)
            out[ident] = (label, ref, group["spec"]["input_type"], [r[0] for r in rows])
            if len(out) == 2:
                return out
    return out


def projection(batches):
    return [{"id":k,"source":label,"operand":label+"._batch_input","type":kind,"rows":len(rows),"max_rows_per_run":MAX_CASES}
            for k,(label,_,kind,rows) in batches.items()]


def compile_cases(compiler, value, values, aliases, inherited, batches, sent, refs):
    batch = value.get("batch")
    if batch is None:
        runs = [(None, *compiler(value, values, aliases, inherited))]
    else:
        ident = batch["id"]
        if ident not in sent.get("batch_inputs",set()) or ident not in batches:
            raise ValueError("batch_not_offered")
        label, ref, kind, rows = batches[ident]
        start, end = batch["first"], batch["last"]
        if not 1 <= start <= end <= len(rows) or end-start+1 > MAX_CASES:
            raise ValueError("invalid_batch_range")
        # A synthetic *locator*, not synthetic data. It never becomes a
        # citation id. The model must actually bind this argument.
        key = label+"._batch_input"
        runs = []
        for i in range(start,end+1):
            program, bindings, skills = compiler(value,{**values,key:(kind,rows[i-1])},aliases,inherited)
            if key not in bindings:
                raise ValueError("batch_input_not_used")
            runs.append((i,program,bindings,skills))
    def locations(case):
        i,_,bindings,_=case
        return sorted((refs[k.split(".",1)[0]]["sha256"],refs[k.split(".",1)[0]]["line"],k.partition(".")[2])
                      if i is None or not k.endswith("._batch_input") else
                      (refs[k.split(".",1)[0]]["sha256"],i,"training_input") for k in bindings)
    keys = [digest(["isolated_program_v2",program,locations(case)]) for case in runs
            for _,program,_,_ in (case,)]
    return runs, keys
