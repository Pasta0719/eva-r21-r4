"""Bounded readback for an already authenticated protected comparison.

No claim, storage, evaluator authority or adoption here. The trusted caller
must retain an authenticated pin and resolve the B anchor in the same
verified cold lineage; EVA rows and model output are not that authority.
"""
from dataclasses import asdict, dataclass
from uuid import UUID

from eva.kernel import digest
from eva.learning.method_lifecycle import _hex
from matched_cold_control import DOMAIN, Match

WIRE = "eva-protected-matched-result/2"
METRIC = "same_choice_native_acquisition_then_blind_reference"
STATUSES = frozenset(("inconclusive", "existing_skill_sufficient", "validated_acquisition_advantage",
                      "matched_blind_accuracy_gain", "matched_blind_partial_accuracy_gain",
                      "matched_blind_accuracy_loss", "matched_blind_tie"))


def _uuid(value):
    return type(value) is str and len(value) == 36 and str(UUID(value)) == value


@dataclass(frozen=True)
class Anchor:
    request_sha256: str
    original_install_sha256: str
    owner: str
    before_genome: str
    before_epoch: int
    after_genome: str
    after_epoch: int
    after_database_sha256: str
    method: str
    task_scope: str
    session: str
    event: str
    experience: str
    candidate: str

    def check(self):
        try:
            valid = (type(self) is Anchor
                and all(_hex(x) for x in (self.request_sha256,self.original_install_sha256,
                    self.before_genome,self.after_genome,self.after_database_sha256,
                    self.method,self.task_scope,self.experience))
                and type(self.session) is str and self.session.startswith("cognition-session:")
                and _hex(self.session.removeprefix("cognition-session:"))
                and all(_uuid(x) for x in (self.owner,self.event,self.candidate))
                and all(type(x) is int and 0 <= x <= 2**63-1 for x in (self.before_epoch,self.after_epoch))
                and self.before_genome != self.after_genome and self.after_epoch == self.before_epoch + 1)
        except ValueError:
            valid = False
        if not valid:
            raise PermissionError("preview_matched_invalid_research_anchor")


def valid_result(result):
    return (type(result) is dict and set(result)=={"scope","metric","adoption_allowed","task_choice_compared",
                                                 "cpu_rss_matched","status"}
            and result["scope"]==DOMAIN and result["metric"]==METRIC
            and all(result[key] is False for key in ("adoption_allowed","task_choice_compared","cpu_rss_matched"))
            and type(result["status"]) is str and result["status"] in STATUSES)


def protected_record(anchor, result):
    """Create protection-side metadata; never call from a model-serving path."""
    if type(anchor) is not Anchor or not valid_result(result):
        raise PermissionError("preview_matched_invalid_comparison_record")
    anchor.check()
    return {"format": WIRE, "anchor": asdict(anchor), "result": dict(result)}


def corroborate_research_anchor(before, after, task, match, *,
                                original_install_sha256, after_database_sha256,
                                event, experience, stop_lease):
    """Rebuild the B binding without consulting a comparison output file.

    The caller supplies descriptor-pinned stopped views, the already verified
    protected match and file hashes, not values taken from the recorded result.
    """
    from eva.cognition.learning_origin import COMMIT
    from post_cold_evidence import locate_unique_use

    if type(match) is not Match:
        raise PermissionError("preview_matched_invalid_comparison_record")
    if locate_unique_use(before,after,task,match.base,stop_lease=stop_lease) != (event,experience):
        raise PermissionError("preview_matched_event_scope_changed")
    with after.transaction():
        p=match.base
        child=after.genome()["genome_id"]
        commit=after.get("operational",COMMIT+event,{})
        if (commit.get("genome") != child or
                after.get("generation_history",child,{}).get("previous") != p.origin_genome):
            raise PermissionError("preview_matched_later_head_changed")
        anchor=Anchor(digest([DOMAIN, asdict(match)]), original_install_sha256,p.owner,
                      p.origin_genome,p.origin_pointer_epoch,child,
                      after.genome_pointer_epoch(p.owner,child),after_database_sha256,
                      p.method_id,p.task_scope,commit["parent_session"],event,experience,commit["candidate"])
        anchor.check()
        if stop_lease() is not True:
            raise PermissionError("preview_matched_scope_lease_lost")
        return anchor


def bind_protected_comparison(before, after, task, match, result, *,
                              original_install_sha256, after_database_sha256,
                              event, experience, stop_lease):
    if not valid_result(result):
        raise PermissionError("preview_matched_invalid_comparison_record")
    anchor=corroborate_research_anchor(before,after,task,match,
            original_install_sha256=original_install_sha256,
            after_database_sha256=after_database_sha256,
            event=event,experience=experience,stop_lease=stop_lease)
    return protected_record(anchor,result)


def project_for_research(record, *, expected, authenticated_sha256, live):
    """Expose no holdout details, evaluator metadata or permission tokens.

    The digest is for already-authenticated protected bytes, not proof by
    itself. Both expected and live must come from the verified receiving
    lineage, not be reconstructed from the untrusted record being checked.
    """
    if (type(expected) is not Anchor or not _hex(authenticated_sha256) or not callable(live)
            or live(expected) is not True or type(record) is not dict
            or set(record) != {"format","anchor","result"} or record["format"] != WIRE
            or record["anchor"] != asdict(expected) or not valid_result(record["result"])):
        raise PermissionError("preview_matched_unbound_research_projection")
    expected.check()
    # Emit only the detached value that was hashed, never a mutable caller
    # record read again after the liveness callback.
    result = dict(record["result"])
    if not valid_result(result):
        raise PermissionError("preview_matched_unbound_research_projection")
    snapshot = protected_record(expected,result)
    if digest(snapshot) != authenticated_sha256 or live(expected) is not True:
        raise PermissionError("preview_matched_unbound_research_projection")
    return {"kind":"matched_research_comparison", **result}


@dataclass(frozen=True)
class ColdResearchReceipt:
    """Trusted host input; never load this from writable cognition state.

    The host must reconstruct expected independently and authenticate the
    original evaluator result before providing the bound read callback.
    """
    expected: Anchor
    read: object


def stopped_matched_learning_summary(store, anchor, *, database_sha256, plan_sha256, live):
    result=_matched_learning_evidence(store,anchor,database_sha256=database_sha256,
                                     plan_sha256=plan_sha256,live=live)
    return result[0] if result is not None else None


def _matched_learning_evidence(store, anchor, *, database_sha256, plan_sha256, live):
    """Allow a no-inflight ready B only for an exact, independently bound B copy.

    database_sha256 is authenticated by the stopped scanner before startup;
    neither it nor live authority can be sourced from writable cognition DB.
    This only describes the already accepted ordinary skill, never promotes.
    """
    from eva.cognition import learning_origin, parent_result
    from eva.perception.documents import evaluation_session, session_document_fence

    if (type(anchor) is not Anchor or database_sha256!=anchor.after_database_sha256
            or not _hex(plan_sha256) or not callable(live) or live() is not True):
        return None
    try:
        anchor.check()
        with store.transaction():
            if (store.identity()["id"]!=anchor.owner or store.genome()["genome_id"]!=anchor.after_genome
                    or store.genome_pointer_epoch(anchor.owner,anchor.after_genome)!=anchor.after_epoch):
                return None
            commit=store.get("operational",learning_origin.COMMIT+anchor.event,{})
            origin=store.get("operational",anchor.session,{})
            exp=store.get("experience_learning",anchor.experience,{})
            history=store.get("generation_history",anchor.after_genome,{})
            typed_ref="typed-method-acquisition:"+anchor.candidate
            typed=store.get("operational",typed_ref,{})
            report=store.get("learning_results",commit.get("report",""),{})
            candidate=store.get("evolution_candidates",anchor.candidate,{})
            trial=exp.get("evaluation_attempt")
            result=exp.get("result")
            task=report.get("task")
            if ((commit.get("candidate"),commit.get("genome"),commit.get("parent_session"))
                     !=(anchor.candidate,anchor.after_genome,anchor.session)
                    or history.get("previous")!=anchor.before_genome
                    or origin.get("id")!=anchor.session or origin.get("stage")!="reason"
                    or origin.get("pending") or origin.get("inference_inflight")
                    or evaluation_session(store,origin) or session_document_fence(store,origin)
                    or not isinstance(task,str) or not task
                    or exp.get("state")!="applied" or exp.get("evaluation_origin")!="own_attempt"
                    or exp.get("origin_table")!="operational" or exp.get("origin_id")!=anchor.session
                    or exp.get("task")!=task
                    or digest(["typed-observed-task/1",task,exp.get("sources")])!=anchor.task_scope
                    or type(trial) is not dict or trial.get("owner")!=anchor.experience
                    or trial.get("parent")!=anchor.session or not _hex(trial.get("intent"))
                    or trial["intent"] not in origin.get("completed_intents",())
                    or type(result) is not dict or result!=origin.get("skill_application")
                    or result.get("skill_id")!=exp.get("skill_id")
                    or report.get("typed_method_use")!=typed_ref
                    or typed.get("_local_experience") is not True or typed.get("status")!="adopted"
                    or typed.get("experiment")!=commit.get("experiment")
                    or typed.get("method_id")!=anchor.method or candidate.get("typed_method_id")!=anchor.method
                    or typed.get("plan_sha256")!=plan_sha256 or candidate.get("typed_plan_sha256")!=plan_sha256):
                return None
            matching=[entry for entry in origin.get("journal",[]) if
                      entry.get("kind")=="skill_result" and entry.get("status")=="applied"
                      and entry.get("action")=="learn" and not entry.get("cached")
                      and entry.get("learning_id")==anchor.experience
                      and (entry.get("parent_result_binding") or {}).get("event")==anchor.event
                      and exp.get("skill_id") in entry.get("skill_ids",[])]
            if len(matching)!=1:
                return None
            measurement=parent_result._measurement(store,anchor.session,exp,
                                                    matching[0]["parent_result_binding"])
            if (not measurement or measurement.get("locator")!=commit.get("experiment")
                    or measurement.get("adoption")!="current"
                    or measurement.get("proof")!="independent_holdout"
                    or measurement.get("passed") is not True):
                return None
            event=store.get("events",anchor.event,{})
            outcome=learning_origin._verify(store,anchor.event,event,True,
                    _protected_quiescent=lambda parent: parent==origin)[0]
            if outcome is None:
                return None
            # Bind the evidence from the stopped bytes, not volatile parent
            # lifecycle fields or unrelated append-only deliberation. Fences,
            # allowed lifecycle state and exact owning records were rechecked
            # above; changing any proof data invalidates the live context.
            relevant=digest(["matched-b-acquisition-evidence/1",asdict(anchor),plan_sha256,
                learning_origin._hash_event(event),commit,history,exp,candidate,typed,report,
                store.get("experiments",commit["experiment"],{}),
                store.get("operational","isolated-learning-check:"+commit["experiment"],{}),
                store.get("skills",outcome["skill_id"],{}),matching[0],outcome])
            return (outcome,relevant) if live() is True else None
    except (AttributeError,KeyError,TypeError,ValueError,OverflowError,PermissionError):
        return None


def attach_cold_research_context(app, receipt, *, database_sha256,
                                 retained_sha256, inherited):
    """Install a bounded read capability tied to the exact stopped B profile."""
    from eva.cognition.learning_origin import COMMIT
    from eva.learning.typed_method_inheritance import InheritanceDenied

    if type(receipt) is not ColdResearchReceipt or type(receipt.expected) is not Anchor:
        raise PermissionError("preview_matched_trusted_research_receipt_required")
    a=receipt.expected
    a.check()
    store=app.store
    if (a.after_database_sha256!=database_sha256 or a.original_install_sha256!=retained_sha256
            or not callable(receipt.read) or not callable(inherited)
            or store.identity()["id"]!=a.owner or store.genome()["genome_id"]!=a.after_genome
            or store.genome_pointer_epoch(a.owner,a.after_genome)!=a.after_epoch):
        raise PermissionError("preview_matched_receiving_profile_changed")

    def live():
        try:
            return (inherited().method_id==a.method and store.identity()["id"]==a.owner
                    and store.genome()["genome_id"]==a.after_genome
                    and store.genome_pointer_epoch(a.owner,a.after_genome)==a.after_epoch
                    and (commit:=store.get("operational",COMMIT+a.event,{})).get("candidate")==a.candidate
                    and commit.get("genome")==a.after_genome and commit.get("parent_session")==a.session)
        except (PermissionError,InheritanceDenied):
            return False

    def read():
        if not live():
            return None
        try:
            view=receipt.read(a)
        except PermissionError:
            return None
        if (not live() or type(view) is not dict or view.get("kind")!="matched_research_comparison"
                or not valid_result({k:v for k,v in view.items() if k!="kind"})):
            return None
        return a.request_sha256,a.event,dict(view)

    if read() is None:
        raise PermissionError("preview_matched_receiving_authority_changed")

    def checked_learning():
        if not live():
            return None
        try:
            plan=inherited().plan_hash
        except (AttributeError,PermissionError,InheritanceDenied):
            return None
        return _matched_learning_evidence(store,a,database_sha256=database_sha256,
                                          plan_sha256=plan,live=live)

    frozen=checked_learning()

    def matched_learning(expected_event):
        if expected_event!=a.event or frozen is None:
            return None
        observed=checked_learning()
        return dict(frozen[0]) if observed==frozen else None

    app._protected_matched_research_context=read
    app._protected_matched_learning_summary=matched_learning
    return read
