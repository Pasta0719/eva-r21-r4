"""Run with unchanged EVA v3 source only; no mock outcomes or forged old row."""
import asyncio
import json
import sys
from pathlib import Path
from eva.app import EVA
from eva.kernel import digest
from eva.learning import Task
from eva.learning.meta import TRIAL_PREFIX, TRIAL_VERSION, harvest
from test_method_inheritance import paired_fixture

async def no_provider(*a, **kw):
    raise AssertionError('no provider permitted')

async def main(db):
    assert TRIAL_VERSION==3
    app=EVA(db,db.parent/'prior-lab')
    app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
    app.resources.pressure=lambda *_:.10
    app.router.generate=app.router.embed=app.deliberation.infer=no_provider
    try:
        prior,_=paired_fixture(1,3,prior=True)
        assert (await app.evolution.improve(prior))['status']=='adopted'
        # Protected operator demonstration, solely preservation of an existing
        # adopted policy, not an autonomously harvested gate claim.
        examples=lambda counts:[([1.,0.,n/60,1.,1.,0.],n>=12) for n in counts]
        gate=Task('policy:recipe_use','operator fixture','nums','bool',
                   examples((4,6,8,10,13,18,21,22)),examples((5,7,9,11,12,17,19,24)))
        app.evolution.register_task(gate)
        app.configure(background_reasoning=True)
        await app.tick(wait=True)
        assert app.store.get('operational','activity_dispatch')['decision']=='local_method_review'
        method=app.store.genome()['learning_policy']['recipe_skill_id']
        app.configure(background_reasoning=False)
        task,_=paired_fixture(1,0)
        row=await app.evolution.improve(task)
        assert row['status']=='adopted' and harvest(app.store)
        historical=row['acquisition_method_trial']['local_receipt_id']
        held=app.store.get('operational',TRIAL_PREFIX+historical)
        assert held['version']==3
        report=next(key for key,obj in app.store.rows('learning_results',20) if obj==row)
        print(json.dumps({'historical':historical,'task':task.key,'report':report,
                          'report_hash':digest(row),'identity':app.store.identity()['id'],
                          'genome':app.store.genome()['genome_id'],'gate':method,
                          'gate_hash':digest(app.store.get('skills',method))}))
    finally:
        await app.close()

asyncio.run(main(Path(sys.argv[1])))
