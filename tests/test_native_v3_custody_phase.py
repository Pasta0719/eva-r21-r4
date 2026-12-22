import os
from time import time
from uuid import uuid4

import pytest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from enrollment_entry import _RESEARCH_V3
from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import DOMAIN, DECLARATION
from eva.learning.research_submission import PREFIX
import research_custody_approval as signer
import research_v3_custody_phase as unit
import research_native_approval as bridge


class RootView:
    def __getattr__(self, name):
        return getattr(os, name)

    def getuid(self):
        return 0

    geteuid = getuid


@pytest.mark.parametrize("case",["ok","wrong_stop","different_index","late_stock","wrong_draft","exposure_missing","exposure_changed","exposure_ok"])
def test_native_custody_converts_only_live_draft_to_existing_signature(monkeypatch,tmp_path,case):
    from types import SimpleNamespace
    state,trust=tmp_path/"state",tmp_path/"trust"
    staged=state/"v3-registration/draft"
    output=state/"v3-registration/approval"
    for part in (staged,output,trust,state/"machine-custody"):
        part.mkdir(parents=True,mode=0o700)
    stop={"owner":str(uuid4()),"plan":digest("plan"),"submission_key":PREFIX+digest("pending"),
          "submission_sha256":digest("proposal"),"parent":digest("parent"),"epoch":3,
          "trust_revision":str(uuid4()),"recovery_era":None}
    index={"stable":True}
    row={"format":_RESEARCH_V3,"owner":stop["owner"],"plan_hash":stop["plan"],
         "submission_key":stop["submission_key"],"pinned_submission_sha256":stop["submission_sha256"],
         "applicability_sha256":digest(index),"cohort_sha256":digest("cohort"),"group_description":{}}
    envelope={"format":"eva-preview-bound-research-precommit/1","index":index,
              "pin":row["applicability_sha256"],"retained_components":[]}
    for path,obj in ((staged/"custody.request.json",row),(staged/"research-precommit.json",envelope),
                     (trust/"scope-index.json",{"stable":False} if case=="different_index" else index)):
        path.write_bytes(canonical(obj).encode())
    key=Ed25519PrivateKey.generate()
    (trust/"custodian.pub").write_bytes(key.public_key().public_bytes_raw())
    (state/"machine-custody/custodian.ed25519").write_bytes(key.private_bytes_raw())

    stock={"format":"eva-preview-independent-research-stock/1","cohort_sha256":row["cohort_sha256"],
           "sources_sha256":digest("sources"),"applicability_sha256":row["applicability_sha256"],
           "expires_at":int(time())+300}
    binding={"stop_sha256":digest(stop),"stock_sha256":digest(stock),"expires_at":stock["expires_at"]}
    statement={"type":DOMAIN,"assertion":DECLARATION,"owner":stop["owner"],
               "incumbent_genome":stop["parent"],"incumbent_epoch":stop["epoch"],
               "trust_revision":stop["trust_revision"],"custody_recovery_era":stop["recovery_era"],
               "study_protocol_id":digest("protocol"),"sources_sha256":stock["sources_sha256"],
               "applicability_sha256":row["applicability_sha256"]}
    if case=="wrong_draft":
        statement["owner"]=str(uuid4())
    draft={"format":"eva-preview-unsigned-enrollment/1","kind":"custody",
           "signable_utf8":canonical(statement),"draft":{"status":"unsigned_research_draft","statement":statement}}
    root=RootView()
    class SignerRootView(RootView):
        def fstat(self,fd):
            return SimpleNamespace(st_uid=0, st_mode=os.fstat(fd).st_mode)
    monkeypatch.setattr(unit,"os",root)
    monkeypatch.setattr(signer,"os",SignerRootView())
    monkeypatch.setattr(unit,"_trusted_path",lambda *a,**kw:None)
    monkeypatch.setattr(unit,"_file_bytes",lambda p,**kw:p.read_bytes())
    monkeypatch.setattr(signer,"_file_bytes",lambda p,**kw:p.read_bytes())
    monkeypatch.setattr("first_alternate_sequence._require_existing_lock",lambda *a:None)
    valid={"value":True,"proof":True}
    def approved(*a,**kw):
        return stock,binding,{"trusted":valid["value"]}
    monkeypatch.setattr(unit,"approved_material_from_custody",approved)
    def isolate(*a,authorized_pins,**kw):
        assert authorized_pins({"stop":1}) is not None
        if case=="late_stock":
            valid["value"]=False
        if case=="exposure_changed":
            valid["proof"]=False
        return canonical(draft).encode()
    monkeypatch.setattr(unit,"run_custody_draft",isolate)
    reads = []
    monkeypatch.setattr(bridge,"os",root)
    monkeypatch.setattr(bridge,"_trusted_path",lambda *a,**kw:None)
    monkeypatch.setattr(bridge,"_file_bytes",lambda p,**kw:p.read_bytes())
    monkeypatch.setattr("wsl_preview._check_warm_pin",lambda cfg:None)
    monkeypatch.setattr("wsl_preview._research_stopped_lease",lambda *a:lambda:{"stop":1})
    monkeypatch.setattr("wsl_preview._idle",lambda *a:True)
    monkeypatch.setattr("wsl_preview._role_uids",lambda *a:())
    def read(*a,stopped_lookup,owner,submission_key,trust_revision,**kw):
        reads.append(submission_key)
        assert stopped_lookup()=={"stop":1}
        assert (owner,submission_key,trust_revision)==(stop["owner"],stop["submission_key"],stop["trust_revision"])
        return {**stop,"plan":digest("wrong")} if case=="wrong_stop" else stop
    monkeypatch.setattr(bridge,"read_stopped_report",read)
    key_reads = []
    def signer_io(p,**kw):
        if p.name=="custodian.ed25519":
            key_reads.append(p)
        return p.read_bytes()
    monkeypatch.setattr(signer,"_file_bytes",signer_io)
    def exposure(*a,**kw):
        if case=="exposure_missing":
            raise PermissionError("missing evidence")
        return digest("bound" if valid["proof"] else "substituted")
    monkeypatch.setattr("research_exposure_join.checked",exposure)
    def run():
        return bridge.approve_stopped_candidate({"state":state,"trust":trust},
                    SimpleNamespace(evaluator_uid=9,preflight=lambda:None),lock_fd=1,
                    pinned_trust_revision=stop["trust_revision"],
                    transferred_birth=(lambda:{"owner":stop["owner"]}) if case.startswith("exposure_") else None)
    if case in {"ok","exposure_ok"}:
        approved=run()
        assert approved.approval==(output/"research-custody.json").read_bytes()
        report=approved.read_stopped_report()
        assert report==stop
        report["plan"]="must not mutate saved stopped coordinates"
        assert approved.read_stopped_report()==stop
        assert approved.stopped_lookup()=={"stop":1}
        assert approved.pinned_custodian.revision==stop["trust_revision"]
        if case=="exposure_ok":
            assert approved.exposure_pin==digest("bound") and key_reads
        request_file=state/"v3-registration"/"draft"/"custody.request.json"
        request_file.write_bytes(b"{}")
        assert approved.read_stopped_report() is None
        assert approved.stopped_lookup() is None
    else:
        with pytest.raises(PermissionError):
            run()
        assert not list(output.iterdir())
    if case in {"exposure_missing","exposure_changed"}:
        assert not key_reads
    assert reads == [stop["submission_key"]]
