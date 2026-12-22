"""Open real independently measured v3 evidence in the v4 rollout candidate."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from test_method_inheritance import paired_fixture
from eva.app import EVA
from eva.dsl import node
from eva.kernel import digest
from eva.learning import Task,reusable_recipes
from eva.learning.meta import TRIAL_PREFIX,TRIAL_VERSION,_measure,harvest,pair_protocol,proposal

ROOT=Path(__file__).absolute().parent
V3=Path(os.environ.get('EVA_V3_BASELINE',str(ROOT.parent/'eva-methods'/'EVA'))).absolute()

async def no_provider(*a, **kw):
    raise AssertionError('no provider permitted')


def test_v3_is_verified_history_never_current_training_even_after_wrapper_relabel(tmp_path):
    if not (V3/'eva'/'learning'/'meta.py').is_file():
        pytest.skip('set EVA_V3_BASELINE to the unchanged v3 source and tests')
    extra=os.environ.get('PYTHONPATH','').split(os.pathsep)
    old_env={**os.environ,'PYTHONPATH':os.pathsep.join([str(V3),str(V3/'tests'),*(p for p in extra if p)])}
    db=tmp_path/'versioned.db'
    captured=subprocess.check_output([sys.executable,'-B','-P',str(ROOT/'write_v3_history.py'),str(db)],
                                     cwd=V3,env=old_env,text=True,timeout=45)
    retained=json.loads(captured)
    async def run():
        app=EVA(db,tmp_path/'current-lab')
        app.resources.pressure=lambda *_:.10
        app.router.generate=app.router.embed=app.deliberation.infer=no_provider
        try:
            old,task,gate=map(retained.get,('historical','task','gate'))
            assert TRIAL_VERSION==4 and app.store.genome()['genome_id']==retained['genome']
            assert app.store.identity()['id']==retained['identity']
            assert app.store.genome()['learning_policy']['recipe_skill_id']==gate
            previous=app.store.get('operational',TRIAL_PREFIX+old)
            original_report=app.store.get('learning_results',retained['report'])
            assert digest(original_report)==retained['report_hash']
            raw=lambda table,key: app.store.db.execute(f'SELECT CAST(body AS BLOB) FROM {table} WHERE id=?',(key,)).fetchone()[0]
            protected_old={(table,key):raw(table,key) for table,key in (
                ('operational',TRIAL_PREFIX+old),('learning_results',retained['report']),
                ('skills',gate),('genomes',retained['genome']))}
            historical=_measure(app.store,old,task)
            assert historical and historical[0]=='nums>num'
            assert _measure(app.store,old,task,current_only=True) is None
            assert not harvest(app.store)

            # Negative only: change & rehash the v3 wrapper, while leaving the
            # otherwise genuine original isolated arm seals untouched.
            edited={**previous,'version':TRIAL_VERSION}; edited_id=digest(edited)
            app.store.put('operational',TRIAL_PREFIX+edited_id,edited)
            fake={'task':task,'acquisition_method_trial':{'local_receipt_id':edited_id}}
            app.store.put('learning_results','negative-relabel-fixture',fake)
            assert _measure(app.store,edited_id,task) is None and not harvest(app.store)

            vals=[[1700.1+i*.31,143.3-i,-82.3+i*.6,-27.4+i*i*.03] for i in range(21)]
            cases=[(xs,max(xs)+2.5) for xs in vals]
            fresh=Task('experience:heldout-latest-typed','unknown held-out samples','nums','num',cases[:16],cases[16:])
            normal=await app.evolution.improve(fresh)
            assert normal['status']=='adopted' and normal['recipe_policy']['status']=='evaluated'
            current=normal['acquisition_method_trial']['local_receipt_id']
            measured=_measure(app.store,current,fresh.key,current_only=True)
            assert measured and measured[0]=='nums>num'
            book=app.store.get('operational',TRIAL_PREFIX+current)
            assert book['version']==4
            for arm,trial in book['arms'].items():
                seal=app.store.get('operational','isolated-learning-check:'+trial['experiment'])
                assert seal['acquisition_trial']=={'version':4,'role':arm,
                    'pair_protocol':pair_protocol(book),'attempts':trial['attempts']}
            subset=harvest(app.store)
            assert set(subset)=={'nums>num'}
            keys={item for examples in subset['nums>num'].values() for _,_,ids in examples for item in ids}
            assert keys==set(measured[-2]) and not keys.intersection(historical[-2])
            assert proposal(app.store) is None
            assert app.store.identity()['id']==retained['identity']
            assert app.store.genome()['learning_policy']['recipe_skill_id']==gate
            assert digest(app.store.get('skills',gate))==retained['gate_hash']
            assert all(raw(*key)==blob for key,blob in protected_old.items())
            print({'old_version':previous['version'],'new_version':book['version'],'old_new_history_count':[
                   len(historical[-2]),len(measured[-2])],'training_pairs':len(keys)//2,
                   'identity_and_previous_policy_preserved':True,'no_policy_promotion':proposal(app.store) is None})
        finally:
            await app.close()
    asyncio.run(run())


def test_trial_version_invalid_admission_never_starts_lab_workers(tmp_path):
    async def run():
        app=EVA(tmp_path/'no-child.db',tmp_path/'child')
        try:
            program={'input_type':'num','output_type':'num','ast':node('input','num')}
            cases=[(i,i) for i in range(4)]
            with patch('eva.laboratory.evaluate_worker',no_provider):
                valid={'version':4,'pair_protocol':'a'*64,'role':'without_recipe','attempts':4}
                for context,extra in (
                    ({**valid,'version':3},{}),({**valid,'version':True},{}),
                    ({**valid,'pair_protocol':'garbage'},{}),({**valid,'attempts':True},{}),
                    ({**valid,'attempts':25},{}),({**valid,'role':'invented'},{}),
                    (valid,{'local_examples':False}),(valid,{'independent_replay':False}),
                    (valid,{'archive_task':'alias'}),
                ):
                    kwargs={**{'acquisition_trial':context,'local_examples':True,'independent_replay':True},**extra}
                    with pytest.raises(ValueError,match='比較版'):
                        await app.evolution.lab.evaluate(program,cases,{},**kwargs)
            assert not app.store.rows('experiments',1)
        finally:
            await app.close()
    asyncio.run(run())


def test_installed_feature_router_respects_identical_direct_call_and_recipe():
    from eva.learning import _native_features,features
    from eva.learning.feature_identity import duplicate_filtered
    original=node('input','nums')
    owned={'measured':{'input_type':'nums','output_type':'num','ast':node('max','num',original)}}
    direct=node('call','num',original,skill='measured')
    wrapped=node('call','num',node('reverse','nums',node('reverse','nums',original)),skill='measured')
    t=Task('local:comparison','metadata','nums','num',[],[])
    assert any(wrapped==item for item in _native_features(t,owned,'compose'))
    assert all(wrapped!=item for item in features(t,owned,'compose'))
    assert any(wrapped==item for item in features(t,owned,'compose',recipes=[wrapped]))
    assert list(features(t,owned,'novelty'))==list(_native_features(t,owned,'novelty'))
    assert list(duplicate_filtered([wrapped,direct],'num',owned,expected_direct=[direct]))==[wrapped,direct]


def test_exact_role_attempt_condition_and_pair_run_are_sealed_by_real_arms(tmp_path):
    async def run():
        app=EVA(tmp_path/'pair.db',tmp_path/'pair-lab')
        app.resources.pressure=lambda *_:.10
        app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
        app.router.generate=app.router.embed=app.deliberation.infer=no_provider
        try:
            seed,_=paired_fixture(1,3,prior=True)
            assert (await app.evolution.improve(seed))['status']=='adopted'
            task,_=paired_fixture(1,0)
            inherited=app.evolution.inherited()
            recipes=reusable_recipes(app.store,task,inherited)
            p,q=[await app.evolution.compare_acquisition_methods(task,inherited,recipes) for _ in range(2)]
            assert not p['gain_observed'] and not q['gain_observed']
            p,q=[app.store.get('operational',TRIAL_PREFIX+x['local_receipt_id']) for x in (p,q)]
            p_id=digest(p); q_id=digest(q)
            assert p['pair_run']!=q['pair_run'] and pair_protocol(p)!=pair_protocol(q)
            assert _measure(app.store,p_id,task.key) and _measure(app.store,q_id,task.key)
            first,second=map(p['arms'].get,('without_recipe','with_recipe'))
            assert [first['attempts'],second['attempts']]==[23,24]
            cases={
                'swapped_roles':{**p,'arms':{'without_recipe':second,'with_recipe':first}},
                'changed_actual_attempts':{**p,'arms':{'without_recipe':first,'with_recipe':{**second,'attempts':1}}},
                'spliced_duplicate_run_arm':{**p,'arms':{'without_recipe':first,'with_recipe':q['arms']['with_recipe']}},
                'changed_training_weight':{**p,'training_count':p['training_count']+1},
                'changed_training_hash':{**p,'training_hash':'a'*64},
                'changed_genus':{**p,'task':task.key+':renamed'},
                'changed_budget':{**p,'per_arm_budget':25},
                'false_reverted_version':{**p,'version':3},
                'no_run_binding':{k:v for k,v in p.items() if k!='pair_run'},
            }
            for name,record in cases.items():
                rid=digest(record)
                app.store.put('operational',TRIAL_PREFIX+rid,record)
                app.store.put('learning_results','negative:'+name,{'task':record['task'],
                    'acquisition_method_trial':{'local_receipt_id':rid}})
                assert _measure(app.store,rid,record['task']) is None, name
            assert harvest(app.store)=={}  # No fabricated gain qualifies.
            print({'verified_unaltered':2,'rejected_forged_new_records':sorted(cases)})
        finally:
            await app.close()
    asyncio.run(run())
