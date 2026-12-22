"""Ordinary cognition on the pinned transferred profile, without evaluator mounts."""
import asyncio
from contextlib import closing
import os
import sqlite3
import time

from continuation_limits import valid
from eva.app import EVA
from eva.cognition import observation_experience, session
from eva.learning.preview_start import _PreviewProfilePin, _checked_path
from eva.kernel import now
from eva.preview_model_transport import BACKEND, _FixedLAMQ


def pinned_profile(root,pin):
    database=root/"eva.sqlite"
    if any(os.path.lexists(str(database)+suffix) for suffix in ("-wal","-shm","-journal",".recovery-required")):
        raise PermissionError("preview_continuation_profile_dirty")
    # Verify mount/inode and type before reading any database bytes.
    rs,ds=root.lstat(),database.lstat()
    import stat
    if (not stat.S_ISDIR(rs.st_mode) or not stat.S_ISREG(ds.st_mode) or ds.st_nlink!=1
            or any(x.st_uid!=os.geteuid() or x.st_mode&0o077 for x in (rs,ds))
            or pin!={"root":[rs.st_dev,rs.st_ino],"db":[ds.st_dev,ds.st_ino]}):
        raise PermissionError("preview_continuation_profile_pin_changed")
    with closing(sqlite3.connect(database.as_uri()+"?mode=ro&immutable=1",uri=True)) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        owner,=conn.execute("SELECT id FROM identity WHERE singleton=1").fetchone()
    return _checked_path(_PreviewProfilePin(root,tuple(pin["root"]),tuple(pin["db"]),owner))


async def await_ordinary_stop(app, seconds, *, verify=None):
    """Shared bounded lifecycle; an optional cold proof guard never selects a task."""
    if not valid(seconds) or (verify is not None and not callable(verify)):
        raise ValueError("preview_continuation_deadline")
    status="time_limit"
    deadline=time.monotonic()+seconds
    active=False
    dispatch=None
    while time.monotonic()<deadline:
        if verify is not None:
            verify()
        busy=bool(app.workers)
        stop_ready = getattr(app, "_protected_cold_stop_ready", None)
        if not busy and stop_ready is not None and stop_ready():
            status = "matched_acquisition_stopped"
            break
        active=active or busy
        dispatch=app.store.get("operational","activity_dispatch",{}).get("decision")
        if not app.settings["background_enabled"] or not app.settings["background_reasoning"]:
            status="background_disabled"
            break
        if ((active or (app.tick_count>1 and app._local_think_ready()))
                and not busy and dispatch==app._session_idle_after_dispatch
                and dispatch in {"waiting_for_session_evidence","waiting_for_human",
                                                "waiting_for_internal_recovery"}
                and not app.store.rows("operational",1,kind=session.KIND,state="ready")
                and not observation_experience.admitted_seed(app)):
            status={"waiting_for_session_evidence":"evidence_wait","waiting_for_human":"human_wait",
                    "waiting_for_internal_recovery":"technical_recovery"}[dispatch]
            break
        await asyncio.sleep(.25)
    if status=="time_limit" and not active:
        if not app._local_think_ready():
            status="model_unavailable"
        elif dispatch=="resource_wait":
            status="resource_wait"
        elif (dispatch==app._session_idle_after_dispatch
              and not app.store.rows("operational",1,kind=session.KIND,state="ready")
              and not observation_experience.admitted_seed(app)):
            status={"waiting_for_session_evidence":"evidence_wait","waiting_for_human":"human_wait",
                    "waiting_for_internal_recovery":"technical_recovery"}.get(dispatch,status)
    if verify is not None:
        verify()
    return status


async def run(root, pin, seconds, transport):
    if not valid(seconds):
        raise ValueError("preview_continuation_deadline")
    database, lab=pinned_profile(root,pin)
    app=EVA(database,lab,autonomous_research=True)
    status="time_limit"
    lifecycle=None
    try:
        stored=app.store.rows("operational",2,kind=observation_experience.KIND)
        backend_rows=app.store.rows("intelligence_backends",31)
        if (len(stored)!=1 or observation_experience.read(app.store,stored[0][0]) is None
                or not session._preview_budget_route(app.store)
                or len(backend_rows)>=31 or any(row.get("enabled") and key!=BACKEND for key,row in backend_rows)):
            raise PermissionError("preview_continuation_experience_or_model_boundary")
        app.registry.transports={BACKEND:_FixedLAMQ(transport,token_utilities=True)}
        from pathlib import Path
        from continuation_sources import admit
        lifecycle={"started":now(),"state":"running"}
        with app.store.local_experience():
            app.store.put("operational","preview_continuation_lifecycle",lifecycle)
        await admit(app,Path("/continuation-source"))
        await app.start()
        status=await await_ordinary_stop(app,seconds)
    except BaseException as exc:
        if lifecycle:
            with app.store.local_experience():
                app.store.put("operational","preview_continuation_lifecycle",
                    {**lifecycle,"state":"exception","exception":type(exc).__name__,"at":now()})
        raise
    else:
        if status=="evidence_wait":
            # This role cannot access protected enrollment. Signal a valid
            # locally valid proposal without suggesting pending review, eligibility or
            # adoption, and preserve higher-priority technical/time stops.
            from eva.learning.research_submission import has_valid_local_submission
            if has_valid_local_submission(app.store):
                status="valid_local_research_submission"
        with app.store.local_experience():
            app.store.put("operational","preview_continuation_lifecycle",
                {**lifecycle,"state":"closing","requested_stop":status,"at":now(),"worker_active":bool(app.workers)})
    finally:
        await app.close()
    await transport.finish(status)
