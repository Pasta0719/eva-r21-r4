"""Do not spend a genuine new review on an unauthorized same-text neighbor."""
from __future__ import annotations

import asyncio
from copy import deepcopy

import pytest

from test_cognition_session import import_file
from test_normal_review_handoff import close, expected_data, normal_observation, open_normal, reviewed


@pytest.mark.parametrize('kind',['question','hypothesis'])
@pytest.mark.parametrize('earlier',['active','consumed','scoped','stale','stale-direct-intact-review'])
def test_normal_overlap_requires_exact_current_old_proof_and_reopens_on_distinct_new_witness(tmp_path,kind,earlier):
    async def run():
        calls=[]
        app,net=await open_normal(tmp_path,calls)
        topic='放射冷却の測定値'
        try:
            olddoc=await normal_observation(app,tmp_path,calls,topic,'before.txt')
            app.configure(background_reasoning=False)
            await import_file(app,tmp_path,'after.txt',f'{topic}の測定では室温を固定し、荷重変更後に31 mmを記録した。')
            newdoc=next(row for _,row in app.store.rows('observed_documents') if row['filename']=='after.txt')
            app.configure(background_reasoning=True)
            for _ in range(3): await app.tick(wait=True)
            assert len(calls)==1
            calls.clear()
            assert olddoc['sha256']!=newdoc['sha256']
            oldreview=reviewed(app,olddoc,topic,kind)
            newreview=reviewed(app,newdoc,topic,kind)
            assert oldreview['artifacts'][kind]['text']==newreview['artifacts'][kind]['text']
            app.inquiry_threads.handoff(oldreview)
            old_key,old=app.store.rows('inquiry_threads')[0]
            receipt=None
            historical=None
            if earlier=='consumed':
                await app.tick(wait=True)
                assert len(calls)==1
                calls.clear()
                receipt=app.store.get('operational','center-seen:inquiry_threads:'+old_key)
                historical=deepcopy(app.store.get('operational',receipt['turn']))
                assert historical['state']=='waiting'
            if earlier=='scoped':
                app.store.put('observed_documents',olddoc['id'],{**olddoc,'cognition_reply_request':'different-request'})
            elif earlier.startswith('stale'):
                app.store.put('inquiry_threads',old_key,{**old,
                    'review_id':'legacy-missing' if earlier=='stale' else old['review_id'],
                    'refs':[{**r,'sha256':'a'*64} for r in old['refs']]})
            snapshot=expected_data(app.store)
            app.store.put('observation_reviews',newreview['id'],newreview)
        finally:
            await close(app,net)
        for _ in range(3):
            app,net=await open_normal(tmp_path,calls)
            try:
                for _ in range(4):
                    await app.tick(wait=True)
                # A separate ordinary question may legitimately restore its
                # old archived witness; it still cannot consume the new one.
                if earlier=='stale-direct-intact-review' and kind=='question':
                    assert len(calls)==2
                    assert any({r['file'] for r in packet['sources']}=={'before.txt'} for packet in calls)
                else:
                    assert len(calls)==1
                fresh=[packet for packet in calls if any(r['file']=='after.txt' for r in packet['sources'])]
                assert len(fresh)==1
                provider=fresh[0]
                hit=app.store.get('observation_reviews',newreview['id'],{})
                assert hit['inquiry_handoff'] is True
                current=provider['session']['origin_record_id']
                assert current==hit['inquiry_id']
                names={r['file'] for r in provider['sources']}
                assert provider['session']['origin_artifact_status']=='provisional_not_established'
                if earlier in {'active','consumed'}:
                    assert len(app.store.rows('inquiry_threads'))==1 and current==old_key
                    assert names=={'before.txt','after.txt'}
                    revised=app.store.get('operational',provider['session']['id'])
                    assert revised['seed']['review_proof']['revision'] is True
                    if historical:
                        assert revised['id']!=historical['id']
                        assert app.store.get('operational',historical['id'])==historical
                else:
                    assert len(app.store.rows('inquiry_threads'))==2 and current!=old_key
                    assert names=={'after.txt'}
                assert snapshot==expected_data(app.store)
            finally:
                await close(app,net)
    asyncio.run(run())


@pytest.mark.parametrize('prior',['missing','malformed','bad-state','stale','mislabel','closed','consumed','ready-question'])
def test_repeated_same_text_is_not_authority_and_a_consumed_exact_witness_is_not_replayed(tmp_path,prior):
    async def run():
        calls=[]
        app,net=await open_normal(tmp_path,calls)
        try:
            topic='薄膜の表面温度'
            doc=await normal_observation(app,tmp_path,calls,topic)
            review=reviewed(app,doc,topic)
            part=review['artifacts']['hypothesis']; ref=part['refs'][0]
            older={'id':'old-ledger','state':'candidate','review_id':'missing-old-review',
                   'question':'','hypothesis':part['text'],'refs':[]}
            if prior=='malformed': older['question']=['not actual japanese text']
            if prior=='bad-state': older['state']=['closed']; older['refs']=[ref]
            if prior=='stale': older['refs']=[{**ref,'sha256':'a'*64}]
            if prior=='mislabel':
                older['refs']=[{**ref,'id':'not-the-sealed-span'}]
                app.store.put('operational','center-seen:inquiry_threads:'+older['id'],
                              {'kind':'center_receipt','turn':'historic-completed'})
            if prior=='ready-question':
                older['question']=part['text']; older['hypothesis']=''; older['refs']=[ref]
            duplicate=prior in {'closed','consumed'}
            if duplicate:
                older['refs']=[ref]
                if prior=='closed': older['state']='closed'
                else: app.store.put('operational','center-seen:inquiry_threads:'+older['id'],
                                     {'kind':'center_receipt','turn':'historic-completed'})
            app.store.put('inquiry_threads',older['id'],older)
            app.store.put('observation_reviews',review['id'],review)
            for _ in range(9): await app.tick(wait=True)
            actual=app.store.get('observation_reviews',review['id'])
            assert actual['inquiry_handoff'] is True
            if duplicate:
                assert not calls and actual['inquiry_id']==older['id']
            elif prior=='ready-question':
                assert len(calls)==1 and actual['inquiry_id']==older['id']
                assert calls[0]['session']['origin_record_id']==older['id']
            else:
                assert len(calls)==1 and actual['inquiry_id']!=older['id']
                assert calls[0]['session']['origin_record_id']==actual['inquiry_id']
                assert {r['file'] for r in calls[0]['sources']}=={doc['filename']}
            assert app.store.get('inquiry_threads',older['id'])==older
        finally:
            await close(app,net)
    asyncio.run(run())
