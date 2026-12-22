"""Primitive proof only: a test verifier stands in for protected promotion."""
import asyncio
import sys

import pytest

from eva.kernel import digest
from eva.learning import method_review_feedback, typed_method_inheritance as inheritance
from eva.learning.method_selection_binding import bind
from test_method_outcomes import independent_fixtures, task
from test_recipe_grounding import local_app, task_policy


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="native teaching fixture starts isolated workers")


async def real_pending(app):
    prior, _ = independent_fixtures()
    assert (await app.evolution.improve(prior[-1]))["status"] == "adopted"
    app.evolution.register_task(task_policy(True))
    app.configure(background_reasoning=True)
    await app.tick(wait=True)
    widths = task("typed-method-inheritance-widths", "nums", "num",
                  [[i, i+(i%5+2), i-(i%4+2)] for i in range(50,74)],
                  [[i, i-(i%6+5), i+(i%7+5)] for i in range(80,88)],
                  lambda xs: max(xs)-min(xs))
    await app.evolution.improve(widths)
    await app.tick(wait=True)
    [(key, proposed)] = app.store.rows("operational", kind=method_review_feedback.INTENT_KIND)
    plan = proposed["plans"][0]
    return bind(app.store, key, digest(plan)), plan


def test_only_evaluator_token_installs_exact_method_and_revocable_lineage(tmp_path, monkeypatch):
    async def go():
        def verify_pending(source, opaque, selected):
            assert source.db.in_transaction
            return seal if rationale["allowed"] and opaque is decision and selected == selection else None

        def verify_installed(source, actual, owner, old_genome):
            assert source.db.in_transaction
            return (rationale["allowed"] and actual == seal and owner == owner_id
                    and old_genome == parent["genome_id"])

        app = local_app(tmp_path)
        rationale = {"allowed": True}
        try:
            selection, plan = await real_pending(app)
            store = app.store
            parent = store.genome()
            owner_id = store.identity()["id"]
            inherited = app.evolution.inherited()
            permissions = store.rows("permissions")
            identity = store.identity()
            seal = inheritance.PromotionSeal(*[digest(["test-verifier-proof", i]) for i in range(4)],
                                             selection.intent_hash, selection.plan_hash)
            decision = object()
            api = inheritance.evaluator_seam(verify_pending=verify_pending, verify_installed=verify_installed)
            other = inheritance.evaluator_seam(verify_pending=verify_pending, verify_installed=verify_installed)
            with pytest.raises(inheritance.InheritanceDenied, match="local_control"):
                api.authorize(store, selection, decision)
            inheritance.configure_local(store, True)
            with pytest.raises(inheritance.InheritanceDenied, match="unverified_promotion"):
                api.authorize(store, selection, {"passed": True, "plan": plan})

            old_ticket = api.authorize(store, selection, decision)
            inheritance.configure_local(store, False)
            inheritance.configure_local(store, True)
            with pytest.raises(inheritance.InheritanceDenied, match="binding_changed"):
                api.adopt(store, old_ticket)
            ticket = api.authorize(store, selection, decision)
            with pytest.raises(inheritance.InheritanceDenied, match="opaque_ticket"):
                other.adopt(store, ticket)
            rationale["allowed"] = False
            with pytest.raises(inheritance.InheritanceDenied, match="unverified_promotion"):
                api.adopt(store, ticket)
            rationale["allowed"] = True
            with pytest.raises(inheritance.InheritanceDenied, match="opaque_ticket"):
                api.adopt(store, ticket)

            before_failed = tuple(store.db.iterdump())
            ticket = api.authorize(store, selection, decision)
            original_move = store.move_genome
            monkeypatch.setattr(store, "move_genome", lambda *args: False)
            with store.transaction():
                # The caller catches the failure inside its own still-live transaction.
                with pytest.raises(inheritance.InheritanceDenied, match="pointer_changed"):
                    api.adopt(store, ticket)
            assert tuple(store.db.iterdump()) == before_failed
            monkeypatch.setattr(store, "move_genome", original_move)

            sync_before = store.db.execute("SELECT COUNT(*) FROM sync_events").fetchone()[0]
            legacy_methods = store.rows("improvement_methods")
            legacy_same_shape = store.rows("improvement_methods", 30, features="nums>num")
            result = api.adopt(store, api.authorize(store, selection, decision))
            assert store.db.execute("SELECT COUNT(*) FROM sync_events").fetchone()[0] == sync_before
            head = store.genome()
            assert head["generation"] == parent["generation"]+1
            assert head["parent_genome_ids"] == [parent["genome_id"]]
            assert head["_local_experience"] is True
            assert store.get("operational", inheritance.METHOD + result["method_id"])["plan"] == plan
            assert store.get("improvement_methods", result["method_id"]) is None
            assert store.rows("improvement_methods") == legacy_methods
            assert store.rows("improvement_methods", 30, features="nums>num") == legacy_same_shape
            assert result["method_id"] in head["improvement_method_ids"]
            assert app.evolution.inherited() == inherited and store.rows("permissions") == permissions
            assert {k: v for k,v in store.identity().items() if k != "current_genome"} == {
                k: v for k,v in identity.items() if k != "current_genome"}
            bound = api.bind_descendant(store)
            assert bound.materialize() == plan
            rationale["allowed"] = False
            with pytest.raises(inheritance.InheritanceDenied, match="proof_changed"):
                bound.materialize()
            rationale["allowed"] = True

            a_scalar = independent_fixtures()[0][0]
            assert (await app.evolution.improve(a_scalar))["status"] == "adopted"
            child = store.genome()
            assert child[inheritance.SLOT] == head[inheritance.SLOT]
            with pytest.raises(inheritance.InheritanceDenied, match="lease_changed"):
                bound.materialize()
            assert api.bind_descendant(store).materialize() == plan

            # Persistent installed data survives normal reopen; leases are
            # reconstructed only through the verifier, never from saved flags.
            await app.close()
            app = local_app(tmp_path)
            store = app.store
            assert store.genome() == child and api.bind_descendant(store).materialize() == plan
            refreshed = api.bind_descendant(store)
            inheritance.configure_local(store, False)
            with pytest.raises(inheritance.InheritanceDenied, match="local_control"):
                refreshed.materialize()
            inheritance.configure_local(store, True)
            with pytest.raises(inheritance.InheritanceDenied, match="lease_changed"):
                refreshed.materialize()
            assert api.bind_descendant(store).materialize() == plan
            newest = api.bind_descendant(store)
            with store.transaction():
                assert store.move_genome(child["genome_id"], parent["genome_id"])
            with pytest.raises(inheritance.InheritanceDenied, match="not_installed"):
                newest.materialize()
            with store.transaction():
                assert store.move_genome(parent["genome_id"], child["genome_id"])
            with pytest.raises(inheritance.InheritanceDenied, match="lease_changed"):
                newest.materialize()
            assert api.bind_descendant(store).materialize() == plan

            store.put("devices", "authorized-peer", {"enabled": True})
            with pytest.raises(inheritance.InheritanceDenied, match="local_control_or_pairing"):
                api.bind_descendant(store)

            # Actual official restoration of the older enabled backup must
            # preserve method and history but may not revive old authority.
            store.delete("devices", "authorized-peer")
            store.put("improvement_methods", result["method_id"], {"features":"nums>num","strategy":"reuse"})
            with pytest.raises(inheritance.InheritanceDenied, match="install_evidence_changed"):
                api.bind_descendant(store)
            store.delete("improvement_methods", result["method_id"])
            old_control = store.get("operational", inheritance.CONTROL)
            assert old_control["enabled"] is True
            local_records = {key: store.get("operational", key) for key in (
                inheritance.INSTALL + result["method_id"], inheritance.METHOD + result["method_id"])}
            store.backup()
            former_backup = store.backup_path.read_bytes()
            inheritance.configure_local(store, False)
            await app.close()
            primary = tmp_path/"ordinary.sqlite"
            primary.with_name("ordinary.sqlite.backup").write_bytes(former_backup)
            primary.write_bytes(b"intentionally damaged synthetic typed-method restore fixture")
            app = local_app(tmp_path)
            store = app.store
            assert list(tmp_path.glob("ordinary.sqlite.damaged-*"))
            assert store.genome() == child
            assert {key: store.get("operational", key) for key in local_records} == local_records
            current_control = store.get("operational", inheritance.CONTROL)
            assert current_control["enabled"] is False and current_control["epoch"] != old_control["epoch"]
            assert current_control["_local_experience"] is True
            with pytest.raises(inheritance.InheritanceDenied, match="local_control"):
                api.bind_descendant(store)
            inheritance.configure_local(store, True)
            rationale["allowed"] = False
            with pytest.raises(inheritance.InheritanceDenied, match="proof_changed"):
                api.bind_descendant(store)
            rationale["allowed"] = True
            assert api.bind_descendant(store).materialize() == plan
        finally:
            await app.close()
    asyncio.run(asyncio.wait_for(go(), 90))
