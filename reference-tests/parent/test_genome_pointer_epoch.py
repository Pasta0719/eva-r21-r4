"""Local transactional authority counter; no new identity/DNA/shared metadata."""
import sqlite3

import pytest

from eva.kernel import digest
from eva.memory import Store


def put_genome(store, previous):
    body = {k: v for k, v in previous.items() if k != "genome_id"}
    body["generation"] += 1
    body["parent_genome_ids"] = [previous["genome_id"]]
    gid = digest(body)
    genome = {**body, "genome_id": gid}
    store.put("genomes", gid, genome)
    return genome


def actual_epoch(store):
    identity = store.identity()
    return store.genome_pointer_epoch(identity["id"], identity["current_genome"])


def test_gene_pointer_epoch_fresh_compare_and_set_and_reopen(tmp_path):
    path = tmp_path/"identity.db"
    store = Store(path)
    try:
        self_at_birth = store.self_state()
        first = store.genome()
        second = put_genome(store, first)
        old, live = first["genome_id"], second["genome_id"]
        assert actual_epoch(store) == 0
        assert store.genome_pointer_epoch("other", old) is None
        assert store.genome_pointer_epoch(store.identity()["id"], live) is None
        assert store.move_genome(old,old)
        assert actual_epoch(store) == 0
        assert not store.move_genome(live,old)
        assert actual_epoch(store) == 0
        assert store.move_genome(old,live)
        assert actual_epoch(store) == 1
        assert store.move_genome(live,old)
        assert actual_epoch(store) == 2
        assert store.move_genome(old,live)
        assert actual_epoch(store) == 3
        assert store.move_genome(live,live)
        assert actual_epoch(store) == 3
        assert store.genome() == second
        assert {k:v for k,v in self_at_birth["identity"].items() if k!="current_genome"} == {
            k:v for k,v in store.identity().items() if k!="current_genome"}
        assert "genome_pointer_epoch" not in store.self_state()
        assert not store.db.execute("SELECT 1 FROM sync_events WHERE table_name='genome_pointer_epoch'").fetchone()
    finally:
        store.close()
    reopened = Store(path)
    try:
        assert actual_epoch(reopened) == 3
        assert reopened.genome() == second
        assert reopened.move_genome(live,old)
        assert actual_epoch(reopened) == 4
    finally:
        reopened.close()


def test_genome_pointer_epoch_transaction_rollback_no_revision_even_from_other_connection(tmp_path):
    path = tmp_path/"rollback.db"
    app = Store(path)
    other = Store(path)
    try:
        a = app.genome()["genome_id"]
        b = put_genome(app,app.genome())["genome_id"]
        with pytest.raises(RuntimeError, match="discard"):
            with app.transaction():
                assert app.move_genome(a,b)
                assert actual_epoch(app) == 1
                assert actual_epoch(other) == 0 and other.identity()["current_genome"] == a
                raise RuntimeError("discard changes")
        assert actual_epoch(app) == actual_epoch(other) == 0
        assert app.identity() == other.identity()
        assert app.move_genome(a,b)
        assert actual_epoch(other) == 1
        # All SQLite pointer changes within the store, not only one caller.
        other.db.execute("UPDATE identity SET current_genome=? WHERE singleton=1", (a,))
        assert actual_epoch(app) == 2
        assert other.move_genome(a,b)
        assert actual_epoch(app) == 3
    finally:
        other.close()
        app.close()


def test_pre_migration_database_starts_current_epoch_without_rewriting_existing_state(tmp_path):
    path = tmp_path/"pre-epoch.db"
    app = Store(path)
    try:
        starting = app.genome()["genome_id"]
        advanced = put_genome(app,app.genome())["genome_id"]
        assert app.move_genome(starting,advanced)
        app.episode("stored", "must preserve existing memory")
        records = app.self_state(history_limit=10)
        memories = app.rows("episodes", 20)
        sync = list(map(tuple,app.db.execute("SELECT * FROM sync_events")))
        # Remove only the newly added schema to construct a previous-format
        # checkpoint containing an existing non-genesis identity and state.
        app.db.executescript("""
            DROP TRIGGER genome_pointer_epoch_birth_v2;
            DROP TRIGGER genome_pointer_epoch_no_rebirth_without_epoch;
            DROP TRIGGER genome_pointer_epoch_move;
            DROP TABLE genome_pointer_epoch;
        """)
    finally:
        app.close()
    migrated = Store(path)
    try:
        assert actual_epoch(migrated) == 0
        assert migrated.self_state(history_limit=10) == records
        assert migrated.rows("episodes", 20) == memories
        assert list(map(tuple,migrated.db.execute("SELECT * FROM sync_events"))) == sync
        assert migrated.move_genome(advanced,starting)
        assert migrated.move_genome(starting,advanced)
        assert actual_epoch(migrated) == 2
    finally:
        migrated.close()
    after = Store(path)
    try:
        assert actual_epoch(after) == 2
        assert after.self_state(history_limit=10) == records
    finally:
        after.close()


def test_missing_epoch_is_not_rebaselined_on_reopen_and_blocks_real_transition(tmp_path):
    path = tmp_path/"corrupt-authority.db"
    app = Store(path)
    try:
        first = app.genome()
        alt = put_genome(app,first)
        app.db.execute("DELETE FROM genome_pointer_epoch")
        assert actual_epoch(app) is None
    finally:
        app.close()
    reopened = Store(path)
    try:
        assert actual_epoch(reopened) is None
        with pytest.raises(sqlite3.IntegrityError,match="genome pointer epoch is unavailable"):
            reopened.move_genome(first["genome_id"],alt["genome_id"])
        assert reopened.genome() == first
        original = reopened.identity()
        with pytest.raises(sqlite3.IntegrityError,match="identity is protected"):
            reopened.db.execute("INSERT OR REPLACE INTO identity VALUES (1,?,?,?,?)", tuple(original.values()))
        assert reopened.identity() == original
        assert actual_epoch(reopened) is None
    finally:
        reopened.close()



@pytest.mark.parametrize("upgrade_v1", [False, True])
def test_identity_replacement_cannot_reset_epoch_and_normal_updates_remain_guarded(tmp_path, upgrade_v1):
    path = tmp_path/"identity-replacement.db"
    app = Store(path)
    writer = None
    try:
        old = app.genome()["genome_id"]
        live = put_genome(app,app.genome())["genome_id"]
        assert app.move_genome(old,live)
        assert actual_epoch(app) == 1
        if upgrade_v1:
            # Keep the actual epoch row while migrating a previous trigger.
            app.db.executescript("""
                DROP TRIGGER genome_pointer_epoch_birth_v2;
                DROP TRIGGER genome_pointer_epoch_no_rebirth_without_epoch;
                CREATE TRIGGER genome_pointer_epoch_birth AFTER INSERT ON identity
                BEGIN INSERT INTO genome_pointer_epoch VALUES (NEW.singleton,NEW.id,0); END;
            """)
        writer = Store(path)
        snapshot = app.identity()
        base = (snapshot["id"], snapshot["born_at"], snapshot["principle"])
        for candidate in ((*base,old), ("other",*base[1:],old)):
            with pytest.raises(sqlite3.IntegrityError,match="identity is protected"):
                writer.db.execute("INSERT OR REPLACE INTO identity VALUES (1,?,?,?,?)",candidate)
            assert app.identity()==writer.identity()==snapshot
            assert actual_epoch(app)==actual_epoch(writer)==1
        with pytest.raises(sqlite3.IntegrityError,match="identity is protected"):
            writer.db.execute("UPDATE identity SET principle='changed' WHERE singleton=1")
        assert app.identity()==snapshot and actual_epoch(app)==1
        upsert = """
            INSERT INTO identity VALUES (1,?,?,?,?)
            ON CONFLICT(singleton) DO UPDATE SET current_genome=excluded.current_genome
        """
        writer.db.execute(upsert,(*base,old))
        assert app.identity()["current_genome"] == old and actual_epoch(app)==2
        writer.db.execute(upsert,(*base,old))
        assert actual_epoch(app)==2
        with pytest.raises(sqlite3.IntegrityError,match="identity is protected"):
            writer.db.execute("""
                INSERT INTO identity VALUES (1,?,?,?,?)
                ON CONFLICT(singleton) DO UPDATE SET id=excluded.id
            """,("other",*base[1:],old))
        assert app.identity()["id"]==base[0] and actual_epoch(app)==2
        assert app.move_genome(old,live)
        assert actual_epoch(writer)==3
    finally:
        if writer:
            writer.close()
        app.close()



def test_steady_epoch_schema_needs_no_ddl_or_write_transaction(tmp_path):
    app=Store(tmp_path/"steady.db")
    try:
        statements=[]
        app.db.set_trace_callback(statements.append)
        app._initialize_genome_pointer_epoch()
        app.db.set_trace_callback(None)
        assert len(statements)==1 and "SELECT name FROM sqlite_master" in statements[0]
        assert actual_epoch(app)==0
    finally:
        app.close()
