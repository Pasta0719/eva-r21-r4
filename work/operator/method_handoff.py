"""Read-only bridge from locally measured evidence to independent preparation."""
from eva.kernel import digest
from eva.learning.method_selection_binding import BindingError, bind
from eva.learning.prospective_method_admission import RESULT_KIND, RESULT_PREFIX
from eva.learning.prospective_method_review import REVIEW_PREFIX, _measured_setback


def eligible_review(store, key, *, intent_key, plan_hash):
    """Return exact live evidence coordinates, never a grant or a verdict."""
    with store.transaction():
        result_rows = store.rows("operational", 65, kind=RESULT_KIND)
        if len(result_rows) > 64:
            raise PermissionError("preview_review_history_out_of_scope")
        row = store.get("operational",key)
        selection = bind(store,intent_key,plan_hash)
        owner, parent = store.identity()["id"], store.genome()["genome_id"]
        for ref, observation in result_rows:
            if REVIEW_PREFIX+digest(ref)!=key:
                continue
            strip = {k:v for k,v in observation.items() if k!="at"}
            try:
                if (ref!=RESULT_PREFIX+digest(strip) or type(observation.get("version")) is not int
                        or observation["version"]!=1 or observation.get("owner")!=owner
                        or observation.get("evaluated_genome")!=parent
                        or observation.get("_local_experience") is not True
                        or observation.get("adoption_allowed") is not False
                        or observation.get("teacher_evidence") is not False
                        or observation.get("intent_key")!=intent_key
                        or observation.get("intent_hash")!=selection.intent_hash
                        or _measured_setback(observation) is None):
                    break
                failed = bind(store,intent_key,observation["plan_hash"])
                if (type(row) is not dict or row.get("status")!="awaiting_fresh_independent_scope"
                        or row.get("kind")!="private_prospective_method_reconsideration"
                        or row.get("_local_experience") is not True
                        or row.get("grants_training_authority") is not False
                        or row.get("teacher_evidence") is not False
                        or row.get("adoption_allowed") is not False
                        or row.get("observation_ref")!=digest(ref)
                        or row.get("intent_hash")!=selection.intent_hash
                        or row.get("failed_plan_hash")!=failed.plan_hash
                        or row.get("signal")!=_measured_setback(observation)
                        or type(row.get("alternative_plan_hashes")) is not list
                        or plan_hash==failed.plan_hash or plan_hash not in row["alternative_plan_hashes"]):
                    break
                return {"review_sha256":digest(row),"intent_sha256":selection.intent_hash,
                        "selected_plan_sha256":plan_hash,"owner":owner,"parent":parent}
            except (BindingError, KeyError, TypeError, ValueError, AttributeError):
                break
        raise PermissionError("preview_genuine_measured_reconsideration_required")


def preparation_coordinates(store):
    """Describe pending work; emit no private datasets, plans, or signatures."""
    from eva.learning.method_review_feedback import INTENT_KIND
    from eva.learning.local_custodian_trust import current_local_custodian
    from eva.learning.proposal_methods import MAX_PLANS
    from eva.learning.method_lifecycle import _hex
    from eva.learning.recipe_origin import current_skill_origin

    with store.transaction():
        intents = store.rows("operational", 17, kind=INTENT_KIND)
        reviews = store.rows("operational", 17, kind="private_prospective_method_reconsideration")
        if len(intents)>16 or len(reviews)>16:
            raise PermissionError("preview_pending_work_out_of_scope")
        identity, genome = store.identity(), store.genome()
        owner, parent = identity["id"], genome["genome_id"]
        authority = current_local_custodian(store)
        if authority is None:
            raise PermissionError("preview_no_current_custodian")
        method_ids = genome.get("improvement_method_ids", ())
        skill_ids = genome.get("inherited_skill_ids", ())
        if (type(method_ids) is not list or len(method_ids)>128
                or type(skill_ids) is not list or len(skill_ids)>24
                or not all(_hex(key) for key in (*method_ids,*skill_ids))):
            raise PermissionError("preview_pending_inventory_out_of_scope")
        eligible_methods = []
        for key in method_ids:
            row = store.get("improvement_methods",key,{})
            if (type(row) is dict and row.get("recipes")
                    and key == digest([row.get("features"),row.get("strategy")])):
                eligible_methods.append(key)
        out = {"format":"eva-preview-pending-work/1", "owner":owner, "parent":parent,
               "epoch":store.genome_pointer_epoch(owner,parent),
               "trust_revision":authority.revision, "items":[],
               "adopted_recipe_method_ids":eligible_methods,
               "inherited_skill_count":len(skill_ids),
               "proved_skill_origin_count":sum(bool(current_skill_origin(store,key)[0]) for key in skill_ids)}
        for intent_key, intent in intents:
            for plan in intent.get("plans", [])[:MAX_PLANS]:
                plan_hash = digest(plan)
                try:
                    selection = bind(store,intent_key,plan_hash)
                except BindingError:
                    continue
                details = {"intent_key":intent_key,"intent_sha256":selection.intent_hash,
                           "plan_sha256":plan_hash,"eligible_reviews":[]}
                if selection.visible_training_sha256 is not None:
                    details["visible_training_sha256"] = selection.visible_training_sha256
                for review_key, review in reviews:
                    if review.get("intent_hash") != selection.intent_hash:
                        continue
                    try:
                        checked = eligible_review(store,review_key,intent_key=intent_key,
                                                  plan_hash=plan_hash)
                    except PermissionError:
                        continue
                    details["eligible_reviews"].append(
                        {"review_key":review_key,"review_sha256":checked["review_sha256"]})
                out["items"].append(details)
        return out


def protected_first_coordinates(store):
    """Opt-in, read-only projection of a single exact ordinary model choice.

    Caller must own the existing stopped/pinned profile lease. These coordinates
    are not a grant and cannot be sent to the legacy recipe-policy signer.
    """
    from eva.learning.first_method_observation_scope import choice_coordinates
    from eva.learning.qualified_method_admission import _official_recovery_era
    from eva.memory import METHOD_CUSTODY_RECOVERY_ERA
    from eva.learning.ordinary_setback_inventory import verified_inventory
    from public_founder_material import admitted_public_family, public_founder_catalog

    with store.transaction():
        live = preparation_coordinates(store)
        owner = live["owner"]
        if (live["items"] or not 1 <= live["inherited_skill_count"] < 24
                or live["inherited_skill_count"] != live["proved_skill_origin_count"]
                or not 1 <= len(live["adopted_recipe_method_ids"]) <= 8):
            return None
        catalog = public_founder_catalog(owner)
        rows = store.rows("operational", 9, kind="private_completed_measured_candidate_set")
        if len(rows) > 8:
            raise PermissionError("preview_first_choices_out_of_scope")
        choices = []
        for seal, _ in rows:
            origin = verified_inventory(store, seal, approved_documents=catalog)
            if origin is None:
                continue
            family = admitted_public_family(owner, origin["visible_training_sha256"])
            checked = choice_coordinates(store, seal, catalog, family)
            if checked is not None:
                selected, stamp = checked
                choices.append({"seal": seal, "plan_sha256": selected.plan_hash,
                                "family": family, "choice_sha256": stamp,
                                "intent_sha256": selected.intent_hash,
                                "catalog_sha256": digest(catalog)})
        if len(choices) > 1:
            raise PermissionError("preview_first_choice_ambiguous")
        if not choices:
            return None
        record = store.get("operational", METHOD_CUSTODY_RECOVERY_ERA)
        recovery = record.get("era") if type(record) is dict else None
        if record is not None and not _official_recovery_era(recovery):
            raise PermissionError("preview_first_recovery_invalid")
        return {"format": "eva-preview-pending-first-choice/1",
                "owner": owner, "parent": live["parent"], "epoch": live["epoch"],
                "trust_revision": live["trust_revision"], "recovery": recovery,
                "adopted_recipe_method_ids": live["adopted_recipe_method_ids"], **choices[0]}

def protected_first_alternate_coordinates(store, initial_sourcepack):
    """Only the committed split decision may advance the protected trial."""
    from eva.learning.first_method_alternate import verified_alternate
    from eva.learning.method_lifecycle import _hex
    from public_founder_material import public_founder_catalog

    if not _hex(initial_sourcepack):
        raise PermissionError("preview_first_alternate_sourcepack_invalid")
    with store.transaction():
        prior = protected_first_coordinates(store)
        if prior is None:
            return None
        catalog = public_founder_catalog(prior["owner"])
        alternate = verified_alternate(store, prior["seal"], catalog, prior["family"], initial_sourcepack)
        if alternate is None:
            return None
        row = store.get("operational", alternate.key, {})
        if (not _hex(row.get("sealed_offer_sha256"))
                or alternate.selection.intent_hash != prior["intent_sha256"]
                or alternate.selection.plan_hash == prior["plan_sha256"]):
            return None
        return {**prior, "format":"eva-preview-pending-first-alternate/1",
                "initial_sourcepack_sha256":initial_sourcepack,
                "failed_plan_sha256":prior["plan_sha256"], "plan_sha256":alternate.selection.plan_hash,
                "visible_training_sha256":alternate.selection.visible_training_sha256,
                "review_key":alternate.key, "review_sha256":alternate.decision_sha256}


def protected_followup_coordinates(store, *, initial_sourcepack, prior_spec, ledger,
                                   evaluator, custodian_key):
    """Fixed continuation for stopped-profile role; read no source material."""
    from continuation_predecessor import authenticate_disposition, corroborate
    from eva.learning.first_method_alternate_split import verified_measured_followup
    from eva.learning.method_lifecycle import _hex
    from public_founder_material import public_founder_catalog
    if not _hex(initial_sourcepack):
        raise PermissionError("preview_followup_invalid_initial_pack")
    old, coordinates, outer, disposition = authenticate_disposition(prior_spec,ledger,
        evaluator=evaluator,custodian_key=custodian_key)
    with store.transaction():
        prior=protected_first_coordinates(store)
        if (prior is None or outer["initial_sourcepack"]!=initial_sourcepack
                or (prior["owner"],prior["parent"],prior["epoch"],prior["trust_revision"],prior["seal"],
                    prior["family"],prior["intent_sha256"],prior["recovery"]) != (
                    outer["owner"],outer["parent"],outer["epoch"],outer["trust"],
                    outer["seal"],outer["family"],outer["intent"],outer["recovery"])):
            raise PermissionError("preview_followup_original_scope_changed")
        catalog=public_founder_catalog(prior["owner"])
        choice=verified_measured_followup(store,prior["seal"],catalog,prior["family"],initial_sourcepack)
        previous=corroborate(store,choice,scope=old.scope,outer=outer,claim=prior_spec["claim"],
                             disposition=disposition)
        alternate=choice.alternate
        return (previous,coordinates,disposition,{
            **prior,"format":"eva-preview-pending-followup/1","round":previous.round_number,
            "initial_sourcepack_sha256":initial_sourcepack,
            "failed_plan_sha256":outer["plan"],"plan_sha256":alternate.selection.plan_hash,
            "visible_training_sha256":alternate.selection.visible_training_sha256,
            "review_key":alternate.key,"review_sha256":alternate.decision_sha256})

def read_pending(profile, pin, *, supervisor_uid=None, first_origin=False, first_sourcepack=None,
                 previous_trial=None):
    """Read a closed pinned profile under the supervisor's read-only bind."""
    from contextlib import closing
    import os
    import sqlite3
    import stat
    from eva.learning.preview_commit_corroboration import _ClosedReadStore, _MAX_DB, _SIDECARS

    if (type(first_origin) is not bool or first_sourcepack is not None and not first_origin
            or previous_trial is not None and (first_sourcepack is None or type(previous_trial) is not tuple
                                              or len(previous_trial)!=4)):
        raise PermissionError("preview_pending_origin_mode")
    if supervisor_uid is not None and (os.geteuid()!=0 or type(supervisor_uid) is not int or supervisor_uid<=0):
        raise PermissionError("preview_pending_supervisor_owner")
    owner = os.geteuid() if supervisor_uid is None else supervisor_uid
    root = os.open(profile, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        def identity(st):
            return [st.st_dev,st.st_ino]
        def stable(st):
            return (identity(st),st.st_uid,st.st_mode,st.st_nlink,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        def closed():
            for suffix in _SIDECARS:
                try:
                    os.stat("eva.sqlite"+suffix, dir_fd=root, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise PermissionError("preview_pending_database_not_closed")
        if (type(pin) is not dict or set(pin)!={"root","db"}
                or any(type(pair) is not list or len(pair)!=2 or
                       any(type(n) is not int or n<0 for n in pair) for pair in pin.values())
                or identity(os.fstat(root))!=pin["root"] or os.fstat(root).st_uid!=owner):
            raise PermissionError("preview_pending_root_pin_changed")
        closed()
        fd = os.open("eva.sqlite", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
        try:
            info = os.fstat(fd)
            if (identity(info)!=pin["db"] or not stat.S_ISREG(info.st_mode) or info.st_uid!=owner
                    or info.st_nlink!=1 or info.st_mode & 0o077 or not 1<=info.st_size<=_MAX_DB):
                raise PermissionError("preview_pending_database_not_private")
            budget = iter(range(4096))
            with closing(sqlite3.connect(f"file:/proc/self/fd/{fd}?mode=ro&immutable=1",
                                         uri=True, timeout=0)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA trusted_schema=OFF")
                db.set_progress_handler(lambda: next(budget, None) is None, 1000)
                reader = protected_first_coordinates if first_origin else preparation_coordinates
                origin = _ClosedReadStore(db)
                if previous_trial is None:
                    report = (protected_first_alternate_coordinates(origin, first_sourcepack)
                              if first_sourcepack is not None else reader(origin))
                else:
                    spec,ledger,evaluator,custodian=previous_trial
                    report=protected_followup_coordinates(origin,initial_sourcepack=first_sourcepack,
                        prior_spec=spec,ledger=ledger,evaluator=evaluator,custodian_key=custodian)
            closed()
            if (stable(os.fstat(fd))!=stable(info) or
                    stable(os.stat("eva.sqlite",dir_fd=root,follow_symlinks=False))!=stable(info)):
                raise PermissionError("preview_pending_database_changed")
            return report
        finally:
            os.close(fd)
    finally:
        os.close(root)
