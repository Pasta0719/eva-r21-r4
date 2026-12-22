"""Wire/subject verification only, no independent assessment or native launch."""
import pytest

from eva.dsl import node
from eva.kernel import canonical, digest
from post_cold_attribution import blind_commitment
from prospective_scope_index import DOMAIN, ScopeLeaf, resolve
from prospective_blind_corpus import FORMAT, MAX_BYTES, leaf_binding, open_frozen_corpus


def frozen(inputs, reference, *, name="first"):
    nonce = digest([name, "fixture-only"])
    return {"format":FORMAT,"task_scope":digest([name,"scope"]),"training":digest([name,"train"]),
            "reservation":digest([name,"reserve"]),"inputs":inputs,"reference":reference,"nonce":nonce}


def leaf_for(record):
    return ScopeLeaf(record["task_scope"],record["training"],
                     blind_commitment(record["inputs"],record["reference"],nonce=record["nonce"]),
                     record["reservation"])


def pinned(rows, selected):
    owner="9610c230-a516-495e-afac-1e88f92f0b33"
    plan=digest("planned typed recipe")
    index={"format":DOMAIN,"owner":owner,"plan":plan,"components":[],
           "entries":[vars(leaf_for(row)) for row in rows]}
    index_stamp=digest(index)
    leaf=resolve(index,expected_sha256=index_stamp,owner=owner,plan=plan,task_scope=selected["task_scope"],
                 training=selected["training"],ordered_components=())
    stamp=leaf_binding(index_stamp,leaf)
    return dict(index_sha256=index_stamp,leaf=leaf,expected_leaf_sha256=stamp,
                input_type=selected["reference"]["input_type"], output_type=selected["reference"]["output_type"])


def wire(record):
    return canonical(record).encode()


@pytest.fixture
def rows():
    return (frozen([[1,2,3],[10,2]],{"input_type":"nums","output_type":"num",
                                     "ast":node("min","num",node("input","nums"))}),
            frozen([" Red  "," Blue"],{"input_type":"text","output_type":"text",
                                       "ast":node("strip","text",node("input","text"))},name="second"))


def test_accepts_two_different_independently_precommitted_operands(rows):
    for selected in rows:
        assert open_frozen_corpus(wire(selected),**pinned(rows,selected))==(selected["inputs"],selected["reference"],selected["nonce"])


def test_refuses_substituted_scope_reference_nonce_inputs_and_binding(rows):
    selected, other=rows
    options=pinned(rows,selected)
    for altered in (other,{**selected,"training":digest("other training")},
                    {**selected,"reservation":digest("unspent elsewhere")},
                    {**selected,"nonce":digest("different entropy")},
                    {**selected,"nonce":"0"*64},
                    {**selected,"inputs":[[6,7,8],[11,9]]},
                    {**selected,"reference":{**selected["reference"],"ast":node("sum","num",node("input","nums"))}}):
        with pytest.raises(PermissionError, match="corpus_unbound"):
            open_frozen_corpus(wire(altered),**options)
    for bad in (dict(options,leaf=leaf_for(other)),dict(options,index_sha256=digest("not this index")),
                dict(options,expected_leaf_sha256=digest("not this binding"))):
        with pytest.raises(PermissionError, match="scope_required"):
            open_frozen_corpus(wire(selected),**bad)


def test_precommit_cannot_authorize_invalid_shape_reference_or_noncanonical_data(rows):
    selected,other=rows
    for altered in ({**selected,"inputs":[[1,2],[1.,2.]]},
                    {**selected,"inputs":[[1,2],[True,1]]},
                    {**selected,"reference":{**selected["reference"],"ast":node("call","num",node("input","nums"),skill=digest("private skill"))}},
                    {**selected,"reference":{**selected["reference"],"non_dsl_payload":"not allowed"}},
                    {**selected,"unexpected":"not part of the envelope"}):
        with pytest.raises(PermissionError, match="corpus_unbound"):
            open_frozen_corpus(wire(altered),**pinned([altered,other],altered))
    options=pinned(rows,selected)
    for malformed in (wire(selected)+b"\n", b'{"format":"extra",'+wire(selected)[1:], b'\xff'):
        with pytest.raises(PermissionError, match="corpus_unbound"):
            open_frozen_corpus(malformed,**options)
    with pytest.raises(PermissionError, match="scope_required"):
        open_frozen_corpus(b" "*(MAX_BYTES+1),**options)


def test_ordinary_prospective_broker_spends_only_the_exact_leaf_before_open():
    from later_blind_channel import BlindBroker,BlindTicket,request
    from time import time

    # Scope mismatch has no side effects and no material is read.
    ticket=BlindTicket(digest("nonce"),digest("request"),digest("scope"),digest("blind"))
    events=[]
    def reserve(pin):
        assert pin==ticket
        events.append("reserved")
        return True
    def load():
        assert events[-1]=="reserved"
        events.append("opened")
        return {"private":"scoped training-independent packet"}
    def verify(doc):
        assert events[-1]=="opened"
        assert doc=={"private":"scoped training-independent packet"}
        events.append("verified")
    broker=BlindBroker(ticket,deadline=int(time())+50,current=lambda x:x==ticket,
                       reserve=reserve,load=load,prospective=verify)
    with pytest.raises(PermissionError):
        broker.take({**request(ticket),"scope_sha256":digest("foreign")})
    assert not events
    assert broker.take(request(ticket))=={"private":"scoped training-independent packet"}
    with pytest.raises(PermissionError):
        broker.take(request(ticket))
    assert events==["reserved","opened","verified"]
