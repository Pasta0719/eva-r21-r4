"""Model-free carry-over controls, not authority or independently signed fit."""
from copy import deepcopy
import pytest
from eva.kernel import digest
from eva.learning.proposal_methods import propose
from eva.learning.typed_method_inheritance import METHOD, SCOPE, InheritanceDenied
from eva.learning.typed_method_inventory import bind,carry_validation
from test_inventory_shape import LocalState


def install(s,parent,n,plan):
    plan_hash=digest(plan)
    scope=digest(["scope",n])
    seal={"protocol_ref":digest(["protocol",n]),"proof_ref":digest(["proof",n]),
          "evidence_sha256":digest(["native",n]),"applicability_sha256":scope,
          "intent_hash":digest(["intent",n]),"plan_hash":plan_hash}
    method_id=digest([SCOPE,plan_hash,scope])
    row={"id":method_id,"kind":"typed_proposal_method","version":1,
         "features":"nums>num","strategy":SCOPE,"plan":plan,"promotion":seal,"_local_experience":True}
    s.put("operational",METHOD+method_id,row)
    return s.later(parent,{"method_id":method_id,"method_sha256":digest(row),"scope":SCOPE},seal),row


def skill(s,parent,proof):
    gen=parent["generation"]+1
    child=s.row({**parent,"generation":gen,"created_at":str(gen),
                 "parent_genome_ids":[parent["genome_id"]],
                 "validation_results":carry_validation(s,parent,[proof]),
                 "inherited_skill_ids":[*parent["inherited_skill_ids"],digest(["skill",gen])]})
    s.put("generation_history",child["genome_id"],{"generation":gen,"created_at":str(gen),
          "status":"adopted","previous":parent["genome_id"],"_local_experience":True,
          "skills":[child["inherited_skill_ids"][-1]]})
    return child


def test_three_methods_six_skill_transitions_carry_only_typed_refs():
    s=LocalState()
    root=s.row({"eva_id":"owner","generation":1,"parent_genome_ids":[],"created_at":"1",
                "improvement_method_ids":[],"validation_results":[],"inherited_skill_ids":[],
                "_local_experience":True})
    proofs=[]
    methods=[]
    arbitrary=digest("historical observation must not become inherited authority")
    for n,plan in enumerate(propose("nums","num")[:3]):
        root,row=install(s,root,n,plan)
        methods.append((row["id"],plan))
        proofs.append(row["promotion"]["proof_ref"])
        root=skill(s,root,arbitrary)
        last=digest(["another independently validated experiment",n])
        root=skill(s,root,last)
        assert root["validation_results"]==[*proofs,last]
        assert arbitrary not in root["validation_results"]
        assert bind(s,trusted_installed_verifier=s.verify)()==methods
    assert root["generation"]==10 and len(root["inherited_skill_ids"])==6
    forged=deepcopy(root)
    forged["validation_results"]=[proofs[0],proofs[1],arbitrary]
    with pytest.raises(InheritanceDenied):
        carry_validation(s,forged,[last])
    corrupt=s.get("operational",METHOD+methods[0][0])
    corrupt["promotion"]["proof_ref"]=arbitrary
    s.put("operational",METHOD+methods[0][0],corrupt)
    with pytest.raises(InheritanceDenied):
        carry_validation(s,root,[last])
    with pytest.raises(InheritanceDenied):
        bind(s,trusted_installed_verifier=s.verify)


def test_carry_does_not_bypass_bounded_authenticated_walk():
    from eva.learning.typed_method_inventory import MAX_ANCESTORS
    s=LocalState()
    root=s.row({"eva_id":"owner","generation":1,"parent_genome_ids":[],"created_at":"1",
                "improvement_method_ids":[],"validation_results":[],"inherited_skill_ids":[],
                "_local_experience":True})
    plan=propose("nums","num")[0]
    root,row=install(s,root,0,plan)
    for n in range(MAX_ANCESTORS):
        root=skill(s,root,digest(["ordinary transition",n]))
    assert root["validation_results"]==[row["promotion"]["proof_ref"],
                                        digest(["ordinary transition",MAX_ANCESTORS-1])]
    with pytest.raises(InheritanceDenied):
        bind(s,trusted_installed_verifier=s.verify)
