import asyncio
from dataclasses import FrozenInstanceError

import pytest

from eva.app import EVA
from eva.cognition import self_structure as structure
from eva.evolution import initial_tasks
from eva.kernel import canonical


def test_structure_uses_canonical_head_after_restart_without_writing(tmp_path):
    path=tmp_path/"eva.sqlite"
    lab=tmp_path/"lab"
    active=("research","evaluation")

    async def trial():
        app=EVA(path,lab)
        try:
            store=app.store
            identity=store.identity()
            first=structure.read(store,roles=active,local=True)
            assert first["owner"]==identity["id"] and first["generation_at_observation"]==1
            result=await app.evolution.improve(next(initial_tasks()))
            assert result["status"]=="adopted"
            store.put("operational","private_fixture_marker",{"value":"secret:"*1000})
            new_head=store.genome()
        finally:
            await app.close()
        app=EVA(path,lab)
        try:
            store=app.store
            before=store.db.serialize()
            view=structure.read(store,roles=active,local=True)
            assert view["generation_at_observation"]==2
            assert view["genome_at_observation"]==new_head["genome_id"]
            assert view["owner"]==first["owner"]
            assert view["epoch_at_observation"]==first["epoch_at_observation"]+1
            assert view["history_index"]=="head_generation_matches"
            assert view["catalogue_sha256"]==first["catalogue_sha256"]
            assert "secret:" not in canonical(view)
            assert structure.read(store,roles=active,local=False) is None
            assert structure.read(store,roles=("shell","evaluation"),local=True) is None
            assert structure.read(store,roles=("evaluation","evaluation"),local=True) is None
            assert structure.read(store,roles=["evaluation"],local=True) is None
            out=structure.for_reasoner(store,roles=active)
            assert set(out)=={"catalogue","history_index","scope","roles"}
            out["roles"][0]["requires"].clear()
            assert structure.for_reasoner(store,roles=active)["roles"][0]["requires"]==["memory","execution"]
            assert store.db.serialize()==before and not store.db.in_transaction
            with pytest.raises(FrozenInstanceError):
                structure.CATALOGUE["research"].boundary="execute"
            with pytest.raises(TypeError):
                structure.CATALOGUE["research"]=None
            store.put("generation_history",new_head["genome_id"],{"generation":99})
            assert structure.read(store,roles=active,local=True)["history_index"]=="head_generation_conflict"
            store.put("genomes",new_head["genome_id"],{**new_head,"generation":99})
            assert structure.read(store,roles=active,local=True) is None
        finally:
            await app.close()

    asyncio.run(trial())
