"""Fixed protected evaluator entry; sensitive imports and opens only after GO."""
import asyncio
from dataclasses import asdict
import os
from pathlib import Path
import re
import socket
import sys

_PRIVATE = Path("/operator-private")
_PROFILE = Path("/trial")


def _main(args):
    marked = (len(args) == 3 and args[0] in {"draft-custody", "register-local-evaluator",
                                           "prepare", "evaluate"} and args[1] == "followup-v1")
    if (not args or not marked and len(args) != ({"pending-research":3,"pending":3,"pending-first":3,"pending-first-alt":4,"pending-followup":5,"reserve-followup":5,"pack-automatic-followup-trial":3,"publish-research":3,"observe-first":4,"founder":4,"founder-relay":4,"continue-cognition":4,"observation-experience-project":3,"first-alternate-prepare":3,"first-alternate-commit":3}.get(args[0],2)) or args[0] not in {"probe", "founder-probe", "pending-research", "pending", "pending-first", "pending-first-alt", "pending-followup", "reserve-followup", "first-alternate-prepare", "first-alternate-commit", "founder", "founder-relay", "continue-cognition", "observation-experience-project", "observe", "observe-first", "prepare", "evaluate", "publish", "publish-research", "compare-later", "observe-research-c", "research-register-begin", "research-register-rebuild", "research-register-finalize", "draft-initial", "draft-initial-first", "draft-custody", "draft-trial", "register-local-evaluator", "pack-initial", "pack-trial", "pack-formal-founder-a", "review-formal-founder-a", "pack-automatic-initial", "pack-automatic-trial", "pack-automatic-followup-trial"}
            or not re.fullmatch(r"[0-9]{1,10}", args[-1]) or int(args[-1]) <= 2
            or os.getuid() <= 0 or os.geteuid() != os.getuid() or os.getegid() != os.getgid()):
        raise PermissionError("preview_invalid_evaluator_entry")
    if marked:
        args = [args[0], args[-1]]
    sys.path.insert(0, "/eva/operator")
    from launch_ready import _ready_then_wait
    with socket.socket(fileno=int(args[-1])) as sock:
        _ready_then_wait(sock)
        sys.path[:0] = ["/eva/EVA", "/deps"]
        if args[0] == "founder-probe":
            return
        if args[0] == "probe":
            # Actual evaluator's nested worker, empty-data confinement challenge.
            from eva.learning.composition_worker import attest_native_worker
            asyncio.run(attest_native_worker(source_check=lambda: None))
            return
        if args[0]=="continue-cognition":
            from continuation_lamq import Transport
            from continuation_runtime import run
            from deployment_material import _data_json
            from continuation_limits import valid
            if not re.fullmatch(r"[0-9]{2,4}",args[2]) or not valid(int(args[2])):
                raise PermissionError("preview_bad_continuation_deadline")
            asyncio.run(run(_PROFILE,_data_json(args[1].encode()),int(args[2]),Transport(sock)))
            return
        if args[0] == "founder-relay":
            from deployment_material import _data_json
            from continuation_lamq import Transport
            from founder_runtime import run_founder
            if not re.fullmatch(r"[0-9]{2,3}", args[2]):
                raise PermissionError("preview_bad_founder_deadline")
            async def drive():
                transport=Transport(sock,founder_relay=True)
                ready=await run_founder(_PROFILE,Path("/founder"),
                    _data_json(args[1].encode()),int(args[2]),transport=transport)
                await transport.finish("founder_evidence_ready" if ready else "founder_evidence_not_observed")
            asyncio.run(drive())
            return
        if args[0] == "founder":
            from deployment_material import _data_json
            from founder_runtime import run_founder
            if not re.fullmatch(r"[0-9]{2,3}", args[2]):
                raise PermissionError("preview_bad_founder_deadline")
            from founder_progress import _reporter
            if not asyncio.run(run_founder(_PROFILE,Path("/founder"),
                                _data_json(args[1].encode()),int(args[2]), progress=_reporter(sock))):
                raise RuntimeError("preview_founder_ordinary_intent_unobserved")
            return
        if args[0] == "pending-research":
            from research_origin_report import run
            run(sock, args[1].encode())
            return
        if args[0] in {"pending-followup", "reserve-followup"}:
            from deployment_material import _data_json, _read_scope
            from eva.kernel import canonical,digest
            from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE, _authority_shape
            from method_handoff import read_pending
            anchor=_data_json(args[3].encode())
            if (set(anchor)!={"custodian","public_key","revision","scope_sha256"} or
                    any(type(anchor[k]) is not str or not re.fullmatch("[0-9a-f]{64}",anchor[k])
                        for k in ("custodian","public_key","scope_sha256")) or not re.fullmatch("[0-9a-f]{64}",args[2])):
                raise PermissionError("preview_followup_historical_pins_invalid")
            evaluator=EvaluatorAuthority(bytes.fromhex(anchor["public_key"]),anchor["revision"],ROLE)
            if not _authority_shape(evaluator):
                raise PermissionError("preview_followup_historical_pins_invalid")
            reserve=args[0]=="reserve-followup"
            spec,request,_,ledger=_read_scope(_PRIVATE,sealed_read_only=not reserve)
            if digest(asdict(request.scope))!=anchor["scope_sha256"]:
                raise PermissionError("preview_followup_historical_evaluator_scope_changed")
            previous,coordinates,disposition,report=read_pending(_PROFILE,_data_json(args[1].encode()),
                first_origin=True,first_sourcepack=args[2],
                previous_trial=(spec,ledger,evaluator,bytes.fromhex(anchor["custodian"])))
            raw=canonical({**report,"predecessor_sourcepack":previous.sourcepack,
                "predecessor_decision":previous.decision,"predecessor_terminal_sha256":previous.terminal}).encode()
            from continuation_predecessor import slot_binding
            check_slot = ledger.reserve_continuation if reserve else ledger.has_continuation
            if not check_slot(coordinates,qualification=disposition[0],
                    observation=disposition[1],decision=disposition[2],
                    slot=slot_binding(report,previous)):
                raise PermissionError("preview_followup_old_ledger_reservation_refused")
            if len(raw)>4096 or sock.send(raw)!=len(raw) or sock.recv(3)!=b"OK":
                raise PermissionError("preview_followup_report_not_acknowledged")
            return
        if args[0] in {"pending", "pending-first", "pending-first-alt"}:
            from eva.kernel import canonical
            from deployment_material import _data_json
            from method_handoff import read_pending
            first = args[0] != "pending"
            pack = args[2] if args[0]=="pending-first-alt" else None
            if pack is not None and not re.fullmatch("[0-9a-f]{64}",pack):
                raise PermissionError("preview_invalid_first_alternate_pack")
            raw = canonical(read_pending(_PROFILE, _data_json(args[1].encode()),
                                         first_origin=first, first_sourcepack=pack)).encode("utf-8")
            if len(raw)>(4096 if first else 131072) or sock.send(raw)!=len(raw) or sock.recv(3)!=b"OK":
                raise PermissionError("preview_pending_coordinates_not_acknowledged")
            return
        if args[0] in {"first-alternate-prepare","first-alternate-commit","observation-experience-project"}:
            from deployment_material import _data_json
            from protected_first_alternate_role import run
            run(sock,args[0],_PROFILE,_PRIVATE,_data_json(args[1].encode()))
            return
        if args[0] == "observe-first":
            from deployment_material import _data_json
            from initial_probe_stage import _run_first
            if not re.fullmatch(r"[0-9]{2,3}",args[2]) or not 10<=int(args[2])<=720:
                raise PermissionError("preview_first_invalid_observe_deadline")
            if asyncio.run(_run_first(_PROFILE,_PRIVATE,_data_json(args[1].encode()),int(args[2])))!="recorded":
                raise RuntimeError("preview_first_observation_unrecorded")
            return
        if args[0] == "observe":
            from initial_probe_stage import _load_initial, _run_initial
            with _load_initial(_PRIVATE,_PROFILE,phase_seconds=720) as prepared:
                if not asyncio.run(_run_initial(*prepared)):
                    raise RuntimeError("preview_initial_reconsideration_unobserved")
            return
        if args[0]=="review-formal-founder-a":
            from cohort_pack import _review_formal_pack
            _review_formal_pack()
            return
        if args[0] in {"pack-initial","pack-trial","pack-formal-founder-a","pack-automatic-initial","pack-automatic-trial","pack-automatic-followup-trial"}:
            from cohort_pack import _pack_cohort
            if args[0] == "pack-automatic-followup-trial":
                if not re.fullmatch("[1-9][0-9]?",args[1]) or not 2<=int(args[1])<=64:
                    raise PermissionError("preview_invalid_followup_pack_round")
                asyncio.run(_pack_cohort(args[0],round_number=int(args[1]),sealed_slot=True))
            else:
                asyncio.run(_pack_cohort(args[0]))
            return
        from authority_channel import _AuthorityClient
        # Exclusive descriptor inherited from the root launch, with no
        # authority or stop files mounted into the UID-remapped namespace.
        authority = _AuthorityClient(sock)
        use_prior = {"predecessor": authority.predecessor()} if marked else {}
        if args[0] in {"research-register-begin", "research-register-rebuild", "research-register-finalize"}:
            from research_registration_entry import run_registration
            run_registration(args[0], authority)
            return
        if args[0] == "register-local-evaluator":
            from local_evaluator_enrollment import _run
            _run(authority.stopped, **use_prior)
            return
        if args[0] in {"draft-initial","draft-initial-first","draft-custody","draft-trial"}:
            from enrollment_entry import _run_enrollment_draft
            _run_enrollment_draft(args[0],authority, **use_prior)
            return
        if args[0] == "observe-research-c":
            from stopped_c_observer import evaluate_stopped_c
            evaluate_stopped_c(authority)
            return
        if args[0] == "compare-later":
            from matched_later_dispatch import evaluate_matched_later
            asyncio.run(evaluate_matched_later(authority))
            return
        if args[0] == "prepare":
            from prepare_operator_trial import _prepare
            _prepare(authority=authority.authority,stopped_lookup=authority.stopped, **use_prior)
            return
        if args[0] == "evaluate":
            from deployment_material import _prepared_warm
            from warm_operator import _run_prepared_warm
            with _prepared_warm(_PRIVATE, _PROFILE, authority_lookup=authority.authority,
                                stopped_lookup=authority.stopped, **use_prior) as prepared:
                status=asyncio.run(_run_prepared_warm(**prepared))
            if status=="measured_no_adoption":
                # Only the trusted isolated entry emits this after both stores match.
                raise SystemExit(3)
            return
        if args[0] == "publish-research":
            if not re.fullmatch("[0-9a-f]{64}",args[1]):
                raise PermissionError("preview_research_invalid_custodian_pin")
            _publish(authority,research_custodian_public=bytes.fromhex(args[1]))
            return
        _publish(authority)


def _publish(authority, *, research_custodian_public=None):
    from eva.kernel import canonical
    from cold_operator import _DIR, _publish_stopped
    from deployment_material import _expected_scope, _read_scope, _trial_format

    # Only root issues this live lease after original wrapper/inner exit.
    lease = authority.stopped()
    if lease is None:
        raise PermissionError("preview_missing_stop_lease")

    def stopped():
        return authority.stopped() == lease

    spec, request, coords, ledger = _read_scope(
        _PRIVATE, sealed_read_only=True) if research_custodian_public is not None else _read_scope(_PRIVATE)
    version = _trial_format(spec)
    if (version == 3) != (research_custodian_public is not None):
        # The two lifecycle paths must never accept each other's evidence.
        raise PermissionError("preview_research_requires_separate_validated_cold_handoff")
    if version == 3:
        from eva.learning.independent_source_custody import Authority
        from research_trial_preparation import authenticate_research_parent, publish_stopped_research
        from hashlib import sha256
        custody = Authority(research_custodian_public,request.scope.custodian_revision)
        authenticate_research_parent(spec,request,custody)
        role = authority.authority(request.scope)
        if (role is None or role.revision != request.evaluator_revision
                or sha256(role.public_key).hexdigest() != coords[3]
                or ledger.read_native_current(coords) is None or not stopped()):
            raise PermissionError("preview_research_publication_not_issued")
    else:
        review = spec["grant"]["review_hash"] if version == 1 else spec["first_scope"]["statement"]["decision"]
    parent = os.open(_PROFILE, _DIR)
    private = os.open(_PRIVATE, _DIR)
    try:
        data = os.fstat(parent)
        if (data.st_dev, data.st_ino) != (lease["profile_dev"], lease["profile_ino"]):
            raise PermissionError("preview_stop_lease_profile_mismatch")
        os.mkdir("retained", 0o700, dir_fd=private)
        retained = os.open("retained", _DIR, dir_fd=private)
        try:
            options = dict(ledger=ledger, coordinates=coords, warm_fd=parent, retained_fd=retained,
                           pinned_file=(lease["database_dev"], lease["database_ino"]),
                           stopped_lease=stopped,
                           current_evaluator=lambda row: authority.authority(_expected_scope(row)))
            if version == 3:
                files = publish_stopped_research(spec=spec, request=request, pinned_custodian=custody,
                                                 **options)
            else:
                files = _publish_stopped(claim=spec["claim"], review=review, **options)
            out = os.open("closed.json", os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC |
                          os.O_CREAT | os.O_EXCL, 0o600, dir_fd=retained)
            with os.fdopen(out, "wb") as stream:
                stream.write(canonical(asdict(files)).encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(retained)
        finally:
            os.close(retained)
    finally:
        os.close(private)
        os.close(parent)


if __name__ == "__main__":
    _main(sys.argv[1:])
