"""Private root→evaluator capability channel on the authenticated READY socket."""
from dataclasses import asdict
import json
import select
import socket
import struct
from threading import Lock
import time

from eva.kernel import canonical
from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, _authority_shape
from eva.learning.protected_outcome_inspection import EvaluatorScope

_MAX = 8192
_CRED = struct.Struct("=3i")
_FOLLOWUP_PHASES = frozenset({"draft-custody", "register-local-evaluator", "prepare", "evaluate"})
_FOLLOWUP_MARKER = "followup-v1"
_STOP_KEYS = {"format", "profile_dev", "profile_ino", "database_dev", "database_ino"}


def _packet(message):
    raw = canonical(message).encode("utf-8")
    if not 1 <= len(raw) <= _MAX:
        raise PermissionError("preview_channel_message_size")
    return raw


def _decode(raw):
    row = json.loads(raw)
    if type(row) is not dict or _packet(row) != raw:
        raise PermissionError("preview_channel_noncanonical")
    return row


def _stop(value):
    return (type(value) is dict and set(value) == _STOP_KEYS
            and value["format"] == "eva-preview-warm-stopped/1"
            and all(type(value[k]) is int and 0 <= value[k] < 2**64
                    for k in _STOP_KEYS - {"format"}))


def _predecessor(value):
    from continuation_predecessor import Predecessor
    from eva.learning.method_lifecycle import _hex

    if (type(value) is not dict or set(value) != set(Predecessor.__dataclass_fields__)
            or type(value["round_number"]) is not int or not 2 <= value["round_number"] <= 64
            or not all(_hex(value[k]) for k in ("sourcepack", "decision", "terminal"))):
        raise PermissionError("preview_invalid_followup_predecessor")
    return Predecessor(**value)


def _serve_authority(channel, *, role, pidfd, until, lookup, stopped=None, later_blind=None, predecessor_lookup=None):
    """Every message is kernel-attributed to the exact READY sender."""
    if later_blind is not None:
        from later_blind_channel import BlindBroker
        if type(later_blind) is not BlindBroker:
            raise PermissionError("preview_invalid_later_blind_broker")
    poll = select.poll()
    poll.register(pidfd, select.POLLIN)
    poll.register(channel, select.POLLIN)
    while True:
        left = until - time.monotonic()
        if left <= 0:
            raise TimeoutError("preview_authority_phase_expired")
        events = dict(poll.poll(min(200, max(1, int(left * 1000)))))
        if pidfd in events:
            return
        if channel.fileno() not in events:
            continue
        channel.settimeout(max(.001, min(2., until-time.monotonic())))
        raw, controls, flags, _ = channel.recvmsg(
            _MAX + 1, socket.CMSG_SPACE(_CRED.size), socket.MSG_CMSG_CLOEXEC)
        for level, kind, data in controls:
            if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                import os
                for (fd,) in struct.iter_unpack("=i",data[:len(data)//4*4]):
                    os.close(fd)
        if not raw and not controls:
            return
        if (not 1 <= len(raw) <= _MAX or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
                or len(controls) != 1 or controls[0][:2] != (socket.SOL_SOCKET, socket.SCM_CREDENTIALS)
                or len(controls[0][2]) != _CRED.size or _CRED.unpack(controls[0][2]) != role):
            raise PermissionError("preview_authority_sender_unproved")
        row = _decode(raw)
        value = None
        if set(row) == {"op","scope"} and row["op"] == "authority":
            scope = row["scope"]
            if type(scope) is not dict or set(scope) != set(EvaluatorScope.__dataclass_fields__):
                raise PermissionError("preview_authority_scope_shape")
            found = lookup(EvaluatorScope(**scope))
            if _authority_shape(found):
                value = {**asdict(found), "public_key": found.public_key.hex()}
        elif row == {"op":"stopped"} and stopped is not None:
            trial = stopped()
            if _stop(trial):
                value = trial
        elif row == {"op":"predecessor"} and predecessor_lookup is not None:
            value = asdict(predecessor_lookup())
            _predecessor(value)
        elif row.get("op")=="later-blind" and later_blind is not None:
            value = later_blind.take(row)
            later_blind.require_live()
        else:
            raise PermissionError("preview_authority_unknown_query")
        left = until - time.monotonic()
        if left <= 0:
            raise TimeoutError("preview_authority_phase_expired")
        channel.settimeout(max(.001, min(2., left)))
        response = _packet({"value":value})
        if channel.send(response) != len(response):
            raise PermissionError("preview_authority_short_send")


class _AuthorityClient:
    """Only the already gated evaluator's inherited private socket is accepted."""
    def __init__(self, channel):
        self.channel = channel
        self._serial = Lock()

    def _query(self, request):
        with self._serial:
            return self._query_once(request)

    def _query_once(self, request):
        self.channel.settimeout(5)
        raw = _packet(request)
        if self.channel.send(raw) != len(raw):
            raise PermissionError("preview_authority_short_send")
        response = self.channel.recv(_MAX + 1)
        if not 1 <= len(response) <= _MAX:
            raise PermissionError("preview_authority_bad_reply")
        result = _decode(response)
        if set(result) != {"value"}:
            raise PermissionError("preview_authority_bad_reply")
        return result["value"]

    def authority(self, scope):
        if type(scope) is not EvaluatorScope:
            return None
        value = self._query({"op":"authority","scope":asdict(scope)})
        if value is None:
            return None
        if type(value) is not dict or set(value) != set(EvaluatorAuthority.__dataclass_fields__):
            raise PermissionError("preview_invalid_authority_reply")
        found = EvaluatorAuthority(**{**value,"public_key":bytes.fromhex(value["public_key"])})
        return found if _authority_shape(found) else None

    def stopped(self):
        value = self._query({"op":"stopped"})
        return value if _stop(value) else None

    def predecessor(self):
        return _predecessor(self._query({"op":"predecessor"}))

    def read_later_blind(self, ticket, *, round_number=None):
        from later_blind_channel import request
        from later_blind_partition import open_later_blind
        return open_later_blind(self._query(request(ticket)),scope_sha256=ticket.scope_sha256,
                               commitment=ticket.commitment,followup=round_number is not None,
                               round_number=round_number)


    def read_prospective_research_blind(self,ticket,*,index_sha256,leaf,
                                        expected_leaf_sha256,input_type,output_type):
        from later_blind_channel import request
        from prospective_blind_corpus import open_frozen_corpus
        from eva.kernel import canonical

        if (ticket.scope_sha256,ticket.commitment) != (leaf.task_scope,leaf.blind):
            raise PermissionError("preview_cold_blind_prospective_scope_required")
        record = self._query(request(ticket))
        return open_frozen_corpus(canonical(record).encode(),index_sha256=index_sha256,
            leaf=leaf,expected_leaf_sha256=expected_leaf_sha256,input_type=input_type,output_type=output_type)


def _receive_pending(channel, *, role, until, first_origin=False, first_sourcepack=None,followup=False,research=None,birth_public=None):
    """Read one authenticated, unsigned report; it is never a verdict/grant."""
    import os
    from eva.learning.method_lifecycle import _hex
    from eva.learning.method_review_feedback import INTENT_PREFIX
    from eva.learning.prospective_method_review import REVIEW_PREFIX

    channel.settimeout(max(.001, min(13., until-time.monotonic())))
    maximum = 2048 if research is not None or birth_public is not None else 131072
    raw, controls, flags, _ = channel.recvmsg(
        maximum + 1, socket.CMSG_SPACE(_CRED.size), socket.MSG_CMSG_CLOEXEC)
    for level, kind, data in controls:
        if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
            for (fd,) in struct.iter_unpack("=i", data[:len(data)//4*4]):
                os.close(fd)
    if (not 1 <= len(raw) <= maximum or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
            or len(controls) != 1 or controls[0][:2] != (socket.SOL_SOCKET, socket.SCM_CREDENTIALS)
            or len(controls[0][2]) != _CRED.size or _CRED.unpack(controls[0][2]) != role):
        raise PermissionError("preview_pending_sender_unproved")
    if birth_public is not None:
        from research_birth_report import checked_birth
        if (type(birth_public) is not bytes or len(birth_public) != 32
                or first_origin is not False or followup is not False
                or first_sourcepack is not None or research is not None):
            raise PermissionError("preview_bad_pending_report")
        row = checked_birth(raw, birth_public)
        if channel.send(b"OK") != 2:
            raise PermissionError("preview_invalid_pending_report")
        return row
    if research is not None:
        from research_origin_report import checked_report
        if first_origin is not False or followup is not False or first_sourcepack is not None:
            raise PermissionError("preview_bad_pending_report")
        checked_report(raw, research)
        if channel.send(b"OK") != 2:
            raise PermissionError("preview_invalid_pending_report")
        return raw.decode("utf-8")
    row = json.loads(raw)
    def token(value):
        return type(value) is str and len(value) in {32,36,64} and all(c in "0123456789abcdef-" for c in value)
    def key(value, prefix):
        return type(value) is str and value.startswith(prefix) and _hex(value[len(prefix):])
    if (type(first_origin) is not bool or type(followup) is not bool
            or followup and first_sourcepack is None
            or first_sourcepack is not None and (not first_origin or not _hex(first_sourcepack))):
        raise PermissionError("preview_bad_pending_report")
    if first_origin:
        from eva.learning.first_method_alternate import PREFIX
        from eva.learning.ordinary_setback import COMPLETED
        from eva.learning.qualified_method_admission import _official_recovery_era
        fields = {"format","owner","parent","epoch","trust_revision",
                  "adopted_recipe_method_ids","seal","plan_sha256","intent_sha256","catalog_sha256",
                  "family","choice_sha256","recovery"}
        wire = "eva-preview-pending-first-choice/1"
        if first_sourcepack is not None:
            fields |= {"initial_sourcepack_sha256","failed_plan_sha256","review_key","review_sha256","visible_training_sha256"}
            wire = "eva-preview-pending-first-alternate/1"
        if followup:
            fields |= {"round","predecessor_sourcepack","predecessor_decision","predecessor_terminal_sha256"}
            wire = "eva-preview-pending-followup/1"
        valid = row is None and not followup or (
            type(row) is dict and row.keys() == fields and row["format"] == wire
            and all(token(row[k]) for k in ("owner","parent","trust_revision"))
            and type(row["epoch"]) is int and 0 <= row["epoch"] < 2**63
            and key(row["seal"], COMPLETED)
            and all(_hex(row[k]) for k in ("plan_sha256","intent_sha256","catalog_sha256","choice_sha256"))
            and row["family"] in ("absolute_sum","absolute_median")
            and (row["recovery"] is None or _official_recovery_era(row["recovery"]))
            and type(row["adopted_recipe_method_ids"]) is list
            and 1 <= len(row["adopted_recipe_method_ids"]) <= 8
            and all(_hex(m) for m in row["adopted_recipe_method_ids"])
            and len(set(row["adopted_recipe_method_ids"])) == len(row["adopted_recipe_method_ids"])
            and (first_sourcepack is None or (
                row["initial_sourcepack_sha256"]==first_sourcepack and _hex(row["visible_training_sha256"])
                and _hex(row["failed_plan_sha256"]) and row["failed_plan_sha256"]!=row["plan_sha256"]
                and key(row["review_key"],PREFIX) and _hex(row["review_sha256"])))
            and (not followup or (type(row["round"]) is int and 2<=row["round"]<=64
                and all(_hex(row[k]) for k in ("predecessor_sourcepack","predecessor_decision",
                                                "predecessor_terminal_sha256"))
                and row["predecessor_sourcepack"]!=first_sourcepack
                and row["predecessor_decision"]!=row["review_sha256"])))
        if len(raw) > 4096 or not valid or canonical(row).encode("utf-8") != raw or channel.send(b"OK") != 2:
            raise PermissionError("preview_invalid_pending_report")
        return raw.decode("utf-8")
    valid = (type(row) is dict and set(row)=={"format","owner","parent","epoch","trust_revision","items",
                  "adopted_recipe_method_ids","inherited_skill_count","proved_skill_origin_count"}
             and row["format"]=="eva-preview-pending-work/1"
             and all(token(row[k]) for k in ("owner","parent","trust_revision"))
             and type(row["epoch"]) is int and 0<=row["epoch"]<2**63
             and type(row["items"]) is list and len(row["items"])<=192
             and type(row["adopted_recipe_method_ids"]) is list
             and len(row["adopted_recipe_method_ids"]) <= 128
             and all(_hex(x) for x in row["adopted_recipe_method_ids"])
             and len(set(row["adopted_recipe_method_ids"])) == len(row["adopted_recipe_method_ids"])
             and type(row["proved_skill_origin_count"]) is int
             and type(row["inherited_skill_count"]) is int
             and 0 <= row["proved_skill_origin_count"] <= row["inherited_skill_count"] <= 24)
    if valid:
        base = {"intent_key","intent_sha256","plan_sha256","eligible_reviews"}
        valid = all(type(i) is dict and set(i) in (base, base | {"visible_training_sha256"})
            and ("visible_training_sha256" not in i or _hex(i["visible_training_sha256"]))
            and key(i["intent_key"],INTENT_PREFIX) and _hex(i["intent_sha256"]) and _hex(i["plan_sha256"])
            and type(i["eligible_reviews"]) is list and len(i["eligible_reviews"])<=16
            and all(type(r) is dict and set(r)=={"review_key","review_sha256"}
                    and key(r["review_key"],REVIEW_PREFIX) and _hex(r["review_sha256"])
                    for r in i["eligible_reviews"]) for i in row["items"])
    if not valid or canonical(row).encode("utf-8")!=raw or channel.send(b"OK")!=2:
        raise PermissionError("preview_invalid_pending_report")
    return raw.decode("utf-8")
