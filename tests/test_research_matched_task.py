from base64 import b64encode
from copy import deepcopy
from hashlib import sha256

import pytest

from eva.cognition.experience_learning import task_key
from eva.kernel import canonical,digest,uid
from prospective_scope_index import ScopeLeaf
from research_matched_task import FORMAT,reconstruct


def case():
    spec={"dataset":"legacy-source-identity","context":"source","criterion":"criterion",
          "input_type":"num","output_type":"num"}
    entries={"training":[[n,n*2] for n in range(1,5)],"holdout":[[n,n*2] for n in range(5,9)],
             "replay":[[9],[10]]}
    files=[]
    sources={}
    for split,rows in entries.items():
        ident=uid()
        body=canonical({"format":"eva-observed-examples/1","split":split,"schema":spec,"rows":rows})
        # Indexed text loses the BOM, but exact observed-byte authority must retain it.
        raw=body.encode("utf-8-sig")
        files.append({"name":split+".json","document_id":ident,"bytes_b64":b64encode(raw).decode()})
        sources[split]=[{"document_id":ident,"sha256":sha256(raw).hexdigest()}]
    name=task_key({"spec":spec},entries)
    leaf=ScopeLeaf(digest(["typed-observed-task/1",name,sources]),digest(entries["training"]),
                   digest("frozen blind commitment"),digest("independent reservation"))
    return {"format":FORMAT,"reservation":leaf.reservation,"files":files}, {"task":name,"scope":leaf.task_scope},leaf


def test_reconstruct_already_chosen_exact_ordinary_source_bytes():
    desc,head,leaf=case()
    task,replay=reconstruct(desc,header=head,leaf=leaf)
    assert task.key==head["task"] and replay==[9,10]
    assert task.training==[[n,n*2] for n in range(1,5)]


@pytest.mark.parametrize("changed",["reserved","wrong_document","changed_bytes","wrong_task","invalid_data"])
def test_reconstruction_refuses_foreign_or_changed_evidence(changed):
    desc,head,leaf=case()
    bad=deepcopy(desc)
    if changed=="reserved":
        bad["reservation"]=digest("elsewhere")
    if changed=="wrong_document":
        bad["files"][0]["document_id"]=uid()
    if changed=="wrong_task":
        head["task"]="different"
    if changed=="changed_bytes":
        from base64 import b64decode
        old=bad["files"][2]["bytes_b64"]
        bad["files"][2]["bytes_b64"]=b64encode(b64decode(old).removeprefix(b"\xef\xbb\xbf")).decode()
    if changed=="invalid_data":
        bad["files"][1]["bytes_b64"]="!!!!"
    with pytest.raises(PermissionError):
        reconstruct(bad,header=head,leaf=leaf)
