"""Registered loopback WSS and two real SQLite databases; no external service."""
import asyncio
import shutil
import socket

import pytest

from eva.app import EVA
from eva.distributed import Peer, Replica
from test_operations import make_tls


def listen_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        return listener.getsockname()[1]


def pair_after_restore(app, previous_device, previous_token):
    # SQLite rollback restores memory, but cannot reinstate old consent.
    assert app.hub.auth(previous_device, previous_token) is None
    historical = app.store.get("devices", previous_device)
    assert historical["recovery_authority"] == "new_pairing_required"
    assert not historical["enabled"] and historical["digest"] == ""
    device, token = app.hub.register("read-only feedback mirror")
    assert app.hub.auth(device, token)["roles"] == []
    return device, token


@pytest.mark.parametrize("legacy", [False,True])
def test_authority_restore_with_reused_cursor_rebuilds_replica(tmp_path,legacy):
    async def run():
        path=tmp_path/"authority.db"
        mirror=tmp_path/"mirror.db"
        cert,key=make_tls(tmp_path)
        port=listen_port()
        url=f"wss://127.0.0.1:{port}/eva/sync"
        app=EVA(path,tmp_path/"lab")
        device,token=app.hub.register("read-only feedback mirror")
        assert app.hub.auth(device,token)["roles"]==[]
        baseline="common surviving note"
        rolled="discarded later note"
        repaired="later note after verified recovery"
        hidden="private context sentinel"
        app.store.episode("observation",baseline)
        app.store.backup()
        verified_checkpoint=tmp_path/"older-verified-checkpoint.db"
        shutil.copyfile(app.store.backup_path,verified_checkpoint)
        app.store.episode("observation",rolled)
        app.store.episode("activity","discarded later work")
        replica=Replica(mirror)
        try:
            await app.hub.start("127.0.0.1",port,cert,key)
            old=await Peer(replica,url,device,token,str(cert)).run(once=True)
            identity=app.store.identity()
            old_cursor=old["cursor"]
            old_event=app.store.db.execute("SELECT event_id FROM sync_events WHERE sequence=?",(old_cursor,)).fetchone()[0]
            assert {x["text"] for _,x in old["episodes"]}=={baseline,rolled,"discarded later work"}
            assert replica.position()["anchor"]==old_event
            if legacy:
                with replica.db:
                    replica.db.execute("DELETE FROM state WHERE key IN ('anchor','sync_revision')")
        finally:
            replica.close()
            await app.close()
        # Induce genuine SQLite quick_check failure in this disposable file.
        shutil.copyfile(verified_checkpoint,app.store.backup_path)
        path.write_bytes(b"test damage")
        app=EVA(path,tmp_path/"lab")
        replica=Replica(mirror)
        try:
            assert app.store.identity()==identity
            device,token=pair_after_restore(app,device,token)
            assert list(tmp_path.glob("authority.db.damaged-*"))
            assert repaired not in [x["text"] for _,x in app.store.rows("episodes")]
            app.store.episode("observation",repaired)
            with app.store.local_experience():
                app.store.episode("observation",hidden)
            assert app.store.db.execute("SELECT event_id FROM sync_events WHERE sequence=?",(old_cursor,)).fetchone()[0]!=old_event
            await app.hub.start("127.0.0.1",port,cert,key)
            now=await Peer(replica,url,device,token,str(cert)).run(once=True)
            mirror_episodes=now["episodes"]
            authority_public=[(k,x) for k,x in app.store.rows("episodes") if not x.get("_local_experience")]
            assert len(mirror_episodes)==len(authority_public)
            assert dict(mirror_episodes)==dict(authority_public)
            seen={x["text"] for _,x in mirror_episodes}
            assert baseline in seen and repaired in seen and rolled not in seen and hidden not in seen
            assert now["identity"]==identity and now["genome"]==app.store.genome()
        finally:
            replica.close()
            await app.close()
    asyncio.run(run())


def test_reset_page_is_atomic_and_paged_rebuild_reopens_without_duplicates(tmp_path):
    async def run():
        path=tmp_path/"authority.db"
        mirror=tmp_path/"mirror.db"
        cert,key=make_tls(tmp_path)
        port=listen_port()
        url=f"wss://127.0.0.1:{port}/eva/sync"
        app=EVA(path,tmp_path/"lab")
        device,token=app.hub.register("read-only feedback mirror")
        for i in range(111):
            app.store.episode("activity",f"checkpoint step {i}")
        app.store.backup()
        checkpoint=tmp_path/"verified-checkpoint.db"
        shutil.copyfile(app.store.backup_path,checkpoint)
        for i in range(14):
            app.store.episode("activity",f"rolled back step {i}")
        replica=Replica(mirror)
        try:
            await app.hub.start("127.0.0.1",port,cert,key)
            initial=await Peer(replica,url,device,token,str(cert)).run(once=True)
            assert len(replica.records("episodes",200))==125
            old_position=replica.position()
            old_head=initial["identity"]
        finally:
            replica.close()
            await app.close()
        shutil.copyfile(checkpoint,app.store.backup_path)
        path.write_bytes(b"test damage")
        app=EVA(path,tmp_path/"lab")
        replica=Replica(mirror)
        try:
            device,token=pair_after_restore(app,device,token)
            repaired=app.store.episode("activity","verified restart")
            assert app.store.db.execute("SELECT MAX(sequence) FROM sync_events").fetchone()[0]<old_position["since"]
            app.store.episode("activity","local-only input",provenance={"local_document":True})
            await app.hub.start("127.0.0.1",port,cert,key)
            peer=Peer(replica,url,device,token,str(cert))
            async with peer.connection() as ws:
                first=await peer._request(ws,{"op":"sync",**old_position,"eva_id":old_head["id"]})
            assert first["position"]=={"cursor":old_position["since"],"anchor":old_position["anchor"],
                                       "revision":old_position["revision"],"reset":True}
            assert len(first["changes"])==80  # Page cap and authentication unchanged.
            old_rows=dict(replica.records("episodes",200))
            bad=[*first["changes"]]
            bad[-1]={k:v for k,v in bad[-1].items() if k!="body"}
            with pytest.raises(KeyError):
                replica.apply({**first,"changes":bad})
            assert replica.position()==old_position and dict(replica.records("episodes",200))==old_rows
            with pytest.raises(PermissionError):
                replica.apply({**first,"identity":{**first["identity"],"id":"somebody else"}})
            assert replica.position()==old_position and dict(replica.records("episodes",200))==old_rows
            assert replica.apply(first)==80
            saved=replica.position()
            assert saved["since"]==first["changes"][-1]["sequence"]
            assert not any(x["text"].startswith("rolled back") for _,x in replica.records("episodes",200))
            # Lose the connection immediately after first page commit. Reopen
            # the mirror and exercise normal negotiated reconnect for page 2.
            replica.close()
            replica=Replica(mirror)
            new_peer=Peer(replica,url,device,token,str(cert))
            assert replica.position()==saved
            assert replica.apply(first)==0  # stale rewind response is ignored
            assert replica.position()==saved
            end=await new_peer.run(once=True)
            public={k:x for k,x in app.store.rows("episodes",200) if not x["provenance"].get("local_document")}
            assert dict(replica.records("episodes",200))==public and repaired in public
            assert replica.db.execute("SELECT count(*) FROM seen").fetchone()[0]==app.store.db.execute(
                "SELECT count(*) FROM sync_events").fetchone()[0]
            assert end["cursor"]>saved["since"] and end["identity"]==old_head
            async with new_peer.connection() as ws:
                last=await new_peer._request(ws,{"op":"sync",**replica.position(),"eva_id":old_head["id"]})
            assert not last["position"]["reset"] and not last["changes"]
            assert replica.apply(last)==0 and dict(replica.records("episodes",200))==public
        finally:
            replica.close()
            await app.close()
    asyncio.run(run())


def test_delayed_old_page_cannot_reenter_rebuilt_common_prefix(tmp_path):
    async def run():
        path=tmp_path/"authority.db"
        mirror=tmp_path/"mirror.db"
        cert,key=make_tls(tmp_path)
        port=listen_port()
        url=f"wss://127.0.0.1:{port}/eva/sync"
        app=EVA(path,tmp_path/"lab")
        device,token=app.hub.register("read-only feedback mirror")
        for i in range(87):
            app.store.episode("activity",f"checkpoint record {i}")
        with app.store.local_experience():
            private=app.store.episode("activity","private authority memory")
        app.store.backup()
        checkpoint=tmp_path/"verified-checkpoint.db"
        shutil.copyfile(app.store.backup_path,checkpoint)
        for i in range(11):
            app.store.episode("activity",f"old divergent episode {i}")
        replica=Replica(mirror)
        try:
            await app.hub.start("127.0.0.1",port,cert,key)
            peer=Peer(replica,url,device,token,str(cert))
            identity=app.store.identity()
            async with peer.connection() as ws:
                async def page(p):
                    return await peer._request(ws,{"op":"sync",**p,"eva_id":identity["id"]})
                assert replica.apply(await page(replica.position()))==80
                common=replica.position()
                delayed=await page(common)  # Authentic response from original authority.
                assert len(delayed["changes"])==22
                assert replica.apply(delayed)==22  # One earlier delivery was committed.
                old=replica.position()
            with replica.db:
                replica.db.execute("INSERT INTO state VALUES (?,?)",("local_note",'"not mirror state"'))
        finally:
            replica.close()
            await app.close()
        shutil.copyfile(checkpoint,app.store.backup_path)
        path.write_bytes(b"test damage")
        app=EVA(path,tmp_path/"lab")
        replica=Replica(mirror)
        try:
            assert app.store.get("episodes",private)["text"]=="private authority memory"
            device,token=pair_after_restore(app,device,token)
            app.store.episode("activity","new authoritative continuation")
            await app.hub.start("127.0.0.1",port,cert,key)
            peer=Peer(replica,url,device,token,str(cert))
            async with peer.connection() as ws:
                reset=await peer._request(ws,{"op":"sync",**replica.position(),"eva_id":identity["id"]})
            assert reset["position"]["reset"] and reset["position"]["cursor"]==old["since"]
            assert replica.apply(reset)==80
            rebuilt=replica.position()
            assert (rebuilt["since"],rebuilt["anchor"])==(common["since"],common["anchor"])
            assert replica.get("local_note")=="not mirror state"
            replica.close()
            replica=Replica(mirror)
            peer=Peer(replica,url,device,token,str(cert))
            assert replica.position()==rebuilt
            before=replica.db.total_changes
            assert replica.apply(delayed)==0
            assert "revision" in rebuilt and rebuilt["revision"]==common["revision"]+1
            assert replica.db.total_changes==before and replica.position()==rebuilt
            assert all(not x["text"].startswith("old divergent") for _,x in replica.records("episodes",200))
            current=await peer.run(once=True)
            assert current["identity"]==identity
            expected={k:x for k,x in app.store.rows("episodes",200) if k!=private}
            assert dict(replica.records("episodes",200))==expected
            assert app.store.get("episodes",private)["text"]=="private authority memory"
            assert replica.get("local_note")=="not mirror state"
        finally:
            replica.close()
            await app.close()
    asyncio.run(run())
