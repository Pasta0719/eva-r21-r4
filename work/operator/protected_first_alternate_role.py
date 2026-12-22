"""Evaluator role and typed relay for first-origin reconsideration.

Only the protected host sees the private offer key and fingerprints. The
networked model role receives the separately validated public menu alone.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
import os

from eva.kernel import canonical
from eva.learning.first_method_alternate import _inspect_scope, verified_alternate
from eva.learning.first_method_alternate_split import SealedOffer, _inventory, commit, parse_public, prepare
from eva.learning.local_custodian_trust import current_local_custodian
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_model import MODEL
from first_alternate_model_channel import ModelReply, _receive
from wsl_first_alternate_model_entry import _strict_json

ENTRY="/eva/operator/wsl_evaluator_entry.py"
PREPARE="first-alternate-prepare"
COMMIT="first-alternate-commit"
PROJECT="observation-experience-project"
PREPARE_DISPOSITIONS=frozenset((
    "initial_unmeasured","initial_evidence_invalid","initial_measurement_incomplete",
    "initial_no_reproduced_setback","inventory_exhausted","sealed_offer_already_issued",
    "decision_already_recorded","declined","selected","experience_ready",
))


@dataclass(frozen=True)
class Phase:
    choice: ModelReply | None = None
    offer: SealedOffer | None = None
    followup: bool = False
    project: bool = False

    def payload(self, mode):
        if self.project:
            if mode!=PROJECT or self.followup or self.choice is not None or self.offer is not None:
                raise PermissionError("preview_invalid_experience_phase")
            return {"op":"project"}
        if mode == PREPARE and self.choice is None and self.offer is None:
            return {"op":"prepare-followup" if self.followup else "prepare"}
        if (mode != COMMIT or type(self.offer) is not SealedOffer or not _hex(self.offer.sha256)
                or type(self.choice) is not ModelReply or self.choice.observed_model != MODEL
                or type(self.choice.response) is not str or not 1<=len(self.choice.response.encode())<=1024):
            raise PermissionError("preview_first_alternate_invalid_protected_phase")
        return {"op":"commit-followup" if self.followup else "commit",
                "offer":asdict(self.offer),"response":self.choice.response}


def relay(channel, phase, *, mode, role, until):
    frame = canonical(phase.payload(mode)).encode()
    channel.sendall(frame)
    row = _receive(channel,role=role,until=until,maximum=16384)
    if mode == COMMIT:
        if set(row)!={"status"} or row["status"] not in {"selected","declined"}:
            raise PermissionError("preview_first_alternate_unproved_commit")
        return row["status"]
    if mode==PROJECT:
        if (set(row)!={"status"} or type(row["status"]) is not str or row["status"] not in {
                "experience_ready","initial_unmeasured","initial_evidence_invalid","initial_measurement_incomplete"}):
            raise PermissionError("preview_observation_projection_unproved")
        return row["status"]
    if set(row)=={"status"} and type(row["status"]) is str and row["status"] in PREPARE_DISPOSITIONS-{"experience_ready"}:
        return row["status"]
    from eva.learning.first_method_alternate import PREFIX
    if (set(row)!={"offer","packet","sourcepack"} or not _hex(row["sourcepack"])
            or type(row["offer"]) is not dict or row["offer"].keys()!={"key","sha256"}
            or not _hex(row["offer"]["sha256"]) or type(row["offer"]["key"]) is not str
            or not row["offer"]["key"].startswith(PREFIX)
            or not _hex(row["offer"]["key"][len(PREFIX):])):
        raise PermissionError("preview_first_alternate_unproved_offer")
    packet=parse_public(row["packet"])
    if ("previous_stages" in packet) is not phase.followup:
        raise PermissionError("preview_first_alternate_wrong_offer_phase")
    return row["sourcepack"], SealedOffer(**row["offer"]), row["packet"]


def run(sock, mode, profile, private, pin):
    from deployment_material import _data_json, _file_bytes, _profile_pin
    from eva.learning.preview_start import _checked_path
    from eva.memory import Store
    from first_prospective_coordinates import verified_first_initial
    from method_handoff import read_pending
    from public_founder_material import public_founder_catalog

    raw = sock.recv(4097)
    request = _strict_json(raw)
    if len(raw)>4096 or canonical(request).encode()!=raw:
        raise PermissionError("preview_first_alternate_invalid_protected_request")
    if mode==PROJECT and request=={"op":"project"}:
        # The warm profile is externally pinned and idle. After an ordinary
        # learning action advances the genome, do not reopen the old authority.
        from continuation_runtime import pinned_profile
        from eva.cognition.observation_experience import KIND, read
        db,_=pinned_profile(profile,pin)
        with closing(Store(db)) as store:
            rows=store.rows("operational",2,kind=KIND)
            if rows:
                if len(rows)!=1 or not read(store,rows[0][0]):
                    raise PermissionError("preview_experience_stored_projection_invalid")
                sock.sendall(canonical({"status":"experience_ready"}).encode())
                return

    pending = read_pending(profile,pin,first_origin=True)
    if pending is None:
        raise PermissionError("preview_first_alternate_missing_original_choice")
    wrapped = _data_json(_file_bytes(private/"initial-first.json",uid=os.geteuid(),
                                    limit=131072,private=True))
    path_pin = _profile_pin(profile,pending["owner"])
    if {"root":list(path_pin.root_id),"db":list(path_pin.db_id)} != pin:
        raise PermissionError("preview_first_alternate_profile_pin_changed")
    path,_ = _checked_path(path_pin)

    def current():
        # Store is open here, so the closed-file guard is run by the supervisor
        # on both sides of this phase, not falsely asserted inside it.
        return (os.getuid()==os.geteuid()>0 and path.stat().st_uid==os.geteuid()
                and (path.stat().st_dev,path.stat().st_ino)==path_pin.db_id)

    with closing(Store(path)) as store, store.transaction():
        authority = current_local_custodian(store)
        if authority is None or authority.revision != pending["trust_revision"] or not current():
            raise PermissionError("preview_first_alternate_lost_live_origin")
        initial = verified_first_initial(wrapped,authority.key)
        if any(initial[a]!=pending[b] for a,b in (
                ("owner","owner"),("parent","parent"),("epoch","epoch"),("trust","trust_revision"),
                ("recovery","recovery"),("catalog","catalog_sha256"),("seal","seal"),("family","family"),
                ("choice","choice_sha256"),("intent","intent_sha256"),("plan","plan_sha256"))):
            raise PermissionError("preview_first_alternate_initial_changed")
        origin = (store,pending["seal"],public_founder_catalog(pending["owner"]),
                  pending["family"],initial["sourcepack_sha256"])
        if mode==PROJECT and request=={"op":"project"}:
            status,_=_inspect_scope(*origin,retain_experience=True)
            from eva.cognition.observation_experience import KIND
            found=store.rows("operational",2,kind=KIND)
            result={"status":"experience_ready" if len(found)==1 else status}
        elif mode == PREPARE and request in ({"op":"prepare"},{"op":"prepare-followup"}):
            followup=request["op"]=="prepare-followup"
            status,ctx=_inspect_scope(*origin)
            found=None
            if status=="ready":
                key,plans,*_=_inventory(*origin,followup)
                previous=store.get("operational",key)
                if previous is not None:
                    status="decision_already_recorded"
                    if (not followup and type(previous) is dict and previous.get("status")=="selected"
                            and verified_alternate(*origin) is not None):
                        status="selected"
                    elif not followup and type(previous) is dict and previous.get("status")=="declined":
                        status="declined"
                elif store.get("operational",key+":sealed-offer") is not None:
                    status="sealed_offer_already_issued"
                elif not plans:
                    status="inventory_exhausted"
                else:
                    found=prepare(*origin,admitted=current,deadline_seconds=90,followup=followup)
                    if found is None:
                        raise PermissionError("preview_first_alternate_offer_state_changed")
            result=({"status":status} if found is None else
                    {"sourcepack":origin[-1],"offer":asdict(found[0]),"packet":found[1]})
        elif (mode == COMMIT and set(request)=={"op","offer","response"} and request["op"] in {"commit","commit-followup"}
                and type(request["offer"]) is dict and request["offer"].keys()=={"key","sha256"}):
            outcome = commit(*origin,SealedOffer(**request["offer"]),request["response"],admitted=current,
                             authenticated_model=MODEL,approved_model=MODEL,followup=request["op"]=="commit-followup")
            if outcome is not None and request["op"]=="commit-followup":
                from eva.learning.first_method_alternate_split import verified_measured_followup
                checked=verified_measured_followup(*origin)
                if checked is None or checked.alternate!=outcome:
                    raise PermissionError("preview_followup_committed_choice_unproved")
            result = {"status":"selected" if outcome is not None else "declined"}
        else:
            raise PermissionError("preview_first_alternate_unexpected_protected_request")
    sock.sendall(canonical(result).encode())
