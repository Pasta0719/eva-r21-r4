"""Private WSL execution harness for one already-provisioned operator phase."""
from contextlib import ExitStack
import os
from pathlib import Path
import select
import signal
import subprocess
import time

from launch_ready import _authorize_started_phase, _channels
from continuation_limits import MAX_SECONDS, SHUTDOWN_SECONDS, PROTECTED_PHASE_MAX


def _supervise_phase(*, argv, role_executable, home, uid, gid, isolated, deadline,
                     receipt_fd=None, authority_lookup=None, stopped_lookup=None,
                     pending_coordinates=False, local_founder=False, later_blind=None,
                     model_packet=None, model_prior_stopped=None, protected_alternate=None,
                     predecessor_lookup=None, continuation_model=False, cold_live=None, birth_public=None,
                     wire_trace=None, daily_assessment=None):
    """Launch only a frozen operator command, never a model/user command string.

    The deployment caller provisions distinct roles, their immutable entry
    points and bwrap mounts. The optional proof is one prechecked read-only
    file on cold start. A return here is not permission to adopt anything.
    """
    if (type(argv) is not tuple or not argv
            or not all(type(arg) is str and "\0" not in arg for arg in argv)
            or not all(Path(s).is_absolute() for s in (argv[0], role_executable, home))
            or any(type(n) is not int or n <= 0 for n in (uid, gid))
            or type(isolated) is not bool or type(deadline) is not int or not 1 <= deadline <= (MAX_SECONDS+SHUTDOWN_SECONDS
                if continuation_model is True else PROTECTED_PHASE_MAX)):
        raise ValueError("preview_invalid_phase")
    if ((authority_lookup is not None and (not isolated or not callable(authority_lookup)))
            or (stopped_lookup is not None and (authority_lookup is None or not callable(stopped_lookup)))):
        raise PermissionError("preview_bad_authority_service")
    if birth_public is not None and (
            type(birth_public) is not bytes or len(birth_public) != 32 or birth_public == bytes(32)
            or isolated or len(argv) != 9 or not argv[4].endswith("/operator/initialize_disposable.py")
            or argv[:4] != (role_executable, "-I", "-S", "-B") or argv[-1] != birth_public.hex()
            or any((receipt_fd is not None, authority_lookup is not None, pending_coordinates,
                    local_founder, later_blind is not None, model_packet is not None,
                    protected_alternate is not None, continuation_model, cold_live is not None))):
        raise PermissionError("preview_bad_birth_report_role")
    from authority_channel import _FOLLOWUP_PHASES, _FOLLOWUP_MARKER
    followup = (len(argv) >= 3 and argv[-3] == "/eva/operator/wsl_evaluator_entry.py"
                and argv[-2] in _FOLLOWUP_PHASES and argv[-1] == _FOLLOWUP_MARKER)
    if (followup != (predecessor_lookup is not None) or followup
            and (not isolated or authority_lookup is None or not callable(predecessor_lookup)
                 or receipt_fd is not None or pending_coordinates or local_founder
                 or later_blind is not None or model_packet is not None or protected_alternate is not None)):
        raise PermissionError("preview_bad_followup_authority_service")
    if (type(pending_coordinates) is not bool or pending_coordinates and
            (not isolated or receipt_fd is not None or authority_lookup is not None
             or (argv[-3:-1] not in {("/eva/operator/wsl_evaluator_entry.py","pending"),
                                     ("/eva/operator/wsl_evaluator_entry.py","pending-first"),
                                     ("/eva/operator/wsl_evaluator_entry.py","pending-research")}
                 and argv[-4:-2] != ("/eva/operator/wsl_evaluator_entry.py","pending-first-alt")
                 and (len(argv)<5 or argv[-5] != "/eva/operator/wsl_evaluator_entry.py"
                      or argv[-4] not in {"pending-followup","reserve-followup"})))):
        raise PermissionError("preview_bad_pending_report")
    if (type(local_founder) is not bool or local_founder and
            (isolated or receipt_fd is not None or authority_lookup is not None
             or pending_coordinates
             or (argv[-4:-2] != ("/eva/operator/wsl_evaluator_entry.py","founder")
                 and argv[-2:] != ("/eva/operator/wsl_evaluator_entry.py","founder-probe")))):
        raise PermissionError("preview_bad_founder_phase")
    if later_blind is not None:
        from later_blind_channel import BLIND_ENTRY, BLIND_MODE, BlindBroker
        if (type(later_blind) is not BlindBroker or not isolated or authority_lookup is None
                or receipt_fd is not None or pending_coordinates or local_founder
                or argv[-2:] != (BLIND_ENTRY,BLIND_MODE)):
            raise PermissionError("preview_later_blind_isolated_evaluator_mode_required")
    local_model = model_packet is not None
    if local_model:
        from first_alternate_model_channel import ENTRY, MODE, ModelPacket
        if (type(model_packet) is not ModelPacket or not callable(model_prior_stopped)
                or isolated or local_founder or pending_coordinates or receipt_fd is not None
                or authority_lookup is not None or later_blind is not None
                or argv[-2:]!=(ENTRY,MODE) or model_prior_stopped() is not True):
            raise PermissionError("preview_bad_first_alternate_model_role")
        model_packet.frame()
    elif model_prior_stopped is not None:
        raise PermissionError("preview_unbound_first_alternate_model_gate")
    if protected_alternate is not None:
        from protected_first_alternate_role import COMMIT, ENTRY, PREPARE, PROJECT, Phase
        if (type(protected_alternate) is not Phase or not isolated or local_model or local_founder
                or pending_coordinates or receipt_fd is not None or authority_lookup is not None
                or later_blind is not None or len(argv)<3 or argv[-3] != ENTRY or argv[-2] not in {PREPARE, COMMIT, PROJECT}):
            raise PermissionError("preview_bad_first_alternate_protected_role")
        protected_alternate.payload(argv[-2])
    # The cold growth role uses the same credentialed, loopback-only relay
    # but may inherit one read-only retained proof, never an evaluator mount.
    cold_research = (continuation_model is True and (
        (len(argv) >= 5 and argv[-5:-3] == ("/eva/operator/wsl_cold_entry.py", "research"))
        or (len(argv) >= 6 and argv[-6:-4] == ("/eva/operator/wsl_cold_entry.py", "research-c"))))
    if cold_research != (cold_live is not None) or cold_research and (
            not callable(cold_live) or cold_live() is not True):
        raise PermissionError("preview_cold_research_authority_required")
    founder_relay=(continuation_model is True and len(argv)>=4 and
                   argv[-4:-2]==("/eva/operator/wsl_evaluator_entry.py","founder-relay"))
    if founder_relay and wire_trace is None:
        raise PermissionError("preview_founder_relay_trace_required")
    if type(continuation_model) is not bool or continuation_model and (
            not isolated or len(argv)<4 or
            (not cold_research and not founder_relay and argv[-4:-2]!=("/eva/operator/wsl_evaluator_entry.py","continue-cognition"))
            or local_founder or local_model or pending_coordinates or authority_lookup is not None
            or (receipt_fd is not None) != cold_research
            or protected_alternate is not None or later_blind is not None):
        raise PermissionError("preview_continuation_requires_isolated_cognition_role")
    if wire_trace is not None:
        from research_wire_trace import RelayTrace
        if not continuation_model or type(wire_trace) is not RelayTrace:
            raise PermissionError("preview_trace_requires_isolated_relay")
    from_daily_assessment = daily_assessment is not None
    if from_daily_assessment:
        from daily_assessment_channel import ENTRY, MODE, Phase
        if (type(daily_assessment) is not Phase or not isolated or argv[-2:] != (ENTRY, MODE)
                or any((receipt_fd is not None, authority_lookup is not None, pending_coordinates,
                        local_founder, local_model, protected_alternate is not None, continuation_model,
                        birth_public is not None)) or not daily_assessment.live()):
            raise PermissionError("daily_assessment_invalid_supervision")
    if receipt_fd is not None:
        import fcntl
        import stat
        if ((isolated and not cold_research) or type(receipt_fd) is not int or receipt_fd <= 2
                or not stat.S_ISREG(os.fstat(receipt_fd).st_mode)
                or fcntl.fcntl(receipt_fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY):
            raise PermissionError("preview_bad_phase_file")
    parent, ready = _channels()
    with parent, ready, ExitStack() as cleanup:
        authority_parent = authority_child = None
        authority_verified = None
        if cold_research:
            authority_parent, authority_child = _channels()
            cleanup.enter_context(authority_parent)
            cleanup.enter_context(authority_child)
        command = (*argv, str(ready.fileno()))
        allowed = (ready.fileno(),)
        if receipt_fd is not None:
            command = (*command, str(receipt_fd))
            allowed = (*allowed, receipt_fd)
        if cold_research:
            command = (*command, str(authority_child.fileno()))
            allowed = (*allowed, authority_child.fileno())
        privileges = {}
        if (uid, gid) != (os.geteuid(), os.getegid()):
            if os.geteuid() != 0:
                raise PermissionError("preview_distinct_account_launch_needs_provisioning")
            privileges = dict(user=uid, group=gid, extra_groups=())
        until = time.monotonic() + deadline
        proc = subprocess.Popen(
            command, cwd=home, env={"HOME":home,"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"},
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            pass_fds=allowed, start_new_session=True, umask=0o077, **privileges)
        ready.close()
        if authority_child is not None:
            authority_child.close()
        role_pidfd = None
        progress_output = None
        try:
            if local_model and model_prior_stopped() is not True:
                raise PermissionError("preview_first_alternate_prior_role_not_stopped")
            role_pid, role_pidfd = _authorize_started_phase(
                parent, wrapper_pid=proc.pid, uid=uid, gid=gid,
                executable=role_executable, isolated=isolated, retain_pidfd=True, until=until,
                **({"local_founder":True} if local_founder or local_model else {}))
            if authority_lookup is not None:
                from authority_channel import _serve_authority

                _serve_authority(parent, role=(role_pid,uid,gid), pidfd=role_pidfd,
                                 until=until, lookup=authority_lookup, stopped=stopped_lookup,
                                 **({"later_blind":later_blind} if later_blind is not None else {}),
                                 **({"predecessor_lookup":predecessor_lookup} if followup else {}))
            result = None
            if from_daily_assessment:
                from daily_assessment_channel import relay
                result = relay(parent, daily_assessment, role=(role_pid, uid, gid),
                               pidfd=role_pidfd, until=until)
            if protected_alternate is not None:
                from protected_first_alternate_role import relay
                result = relay(parent,protected_alternate,mode=argv[-2],role=(role_pid,uid,gid),until=until)
            if local_model:
                from first_alternate_model_channel import _relay
                result = _relay(parent,role=(role_pid,uid,gid),pidfd=role_pidfd,until=until,
                                message=model_packet,prior_stopped=model_prior_stopped)
            if cold_research:
                from continuation_lamq import serve_cold_authority
                authority_context = serve_cold_authority(authority_parent,role=(role_pid,uid,gid),
                        pidfd=role_pidfd,until=until,lookup=cold_live)
                authority_verified = cleanup.enter_context(authority_context)
            if continuation_model:
                from continuation_lamq import serve
                result=serve(parent,role=(role_pid,uid,gid),pidfd=role_pidfd,until=until, phase_deadline=deadline,
                             **({"cold_live":cold_live} if cold_research else {}),
                             **({"wire_trace":wire_trace} if wire_trace is not None else {}),
                             **({"founder_relay":True} if founder_relay else {}))
            if birth_public is not None:
                from authority_channel import _receive_pending
                result = _receive_pending(parent, role=(role_pid,uid,gid), until=until,
                                          birth_public=birth_public)
            if pending_coordinates:
                from authority_channel import _receive_pending
                if (len(argv)>=5 and argv[-5] == "/eva/operator/wsl_evaluator_entry.py"
                        and argv[-4] in {"pending-followup","reserve-followup"}):
                    pending_options={"first_origin":True,"first_sourcepack":argv[-2],"followup":True}
                elif argv[-4:-2] == ("/eva/operator/wsl_evaluator_entry.py","pending-first-alt"):
                    pending_options={"first_origin":True,"first_sourcepack":argv[-1]}
                elif argv[-3:-1] == ("/eva/operator/wsl_evaluator_entry.py","pending-research"):
                    from research_origin_report import request
                    pending_options = {"research":request(argv[-1].encode())}
                else:
                    pending_options={"first_origin":True} if argv[-2]=="pending-first" else {}
                result = _receive_pending(parent, role=(role_pid,uid,gid), until=until, **pending_options)
            if local_founder and argv[-4:-2] == ("/eva/operator/wsl_evaluator_entry.py","founder"):
                from founder_progress import _ProgressOutput, _receive_progress
                progress_output = _ProgressOutput(until - deadline)
                progress_output.emit("started")
                _receive_progress(parent, role=(role_pid,uid,gid), until=until,
                                  emit=progress_output.emit)
            status_code=proc.wait(timeout=max(0., until-time.monotonic()))
            measured_negative=(status_code==3 and isolated and authority_lookup is not None
                               and (argv[-2:]==("/eva/operator/wsl_evaluator_entry.py","evaluate")
                                    or followup and argv[-2]=="evaluate"))
            if status_code!=0 and not measured_negative:
                raise RuntimeError("preview_phase_exit_failed")
            if measured_negative:
                result="measured_no_adoption"
            status = select.poll()
            status.register(role_pidfd, select.POLLIN)
            if not status.poll(0):
                raise PermissionError("preview_inner_role_not_stopped")
            if local_model and model_prior_stopped() is not True:
                raise PermissionError("preview_first_alternate_prior_role_not_stopped")
            if from_daily_assessment and (not daily_assessment.live() or time.monotonic() >= until):
                raise PermissionError("daily_assessment_stop_lost_after_exit")
            if cold_research and (not authority_verified() or cold_live() is not True):
                raise PermissionError("preview_cold_research_authority_changed")
            return result
        finally:
            try:
                if role_pidfd is not None:
                    try:
                        signal.pidfd_send_signal(role_pidfd, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=4)
            finally:
                if cold_research:
                    cleanup.close()
                if role_pidfd is not None:
                    os.close(role_pidfd)
                if progress_output is not None:
                    progress_output.close(until)
