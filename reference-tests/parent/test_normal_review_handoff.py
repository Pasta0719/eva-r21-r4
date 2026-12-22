"""Normal GUI scheduler seam; real read-only observations/SQLite, mock model only."""
from __future__ import annotations

import asyncio
import json

import pytest

from eva.cognition import inquiry_admission, review_handoff, session
from eva.cognition.observation_review import _source
from eva.kernel import digest
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


def handler(calls):
    def respond(req):
        p=json.loads(json.loads(req.content)['messages'][-1]['content'])
        calls.append(p)
        return server(assessment('wait',missing='独立した測定記録がまだありません。',question='',goal='',hypothesis=''))
    return respond


async def open_normal(tmp,calls):
    app,provider=await app_for(tmp,handler(calls))
    assert not app._legacy_regression
    app.configure(background_reasoning=True)  # test helper otherwise turns it off at every reopen.
    return app,provider


async def close(app,provider):
    await app.close(); await provider.close()


def reviewed(app,doc,topic,kind='hypothesis',*,with_inputs=True):
    ref=_source(app.store,doc)[0]
    value=(f'{topic}の結果は観察時刻によって変化する可能性があります。' if kind=='hypothesis'
           else f'{topic}の値は観察時刻を変えても一致しますか？')
    code='h' if kind=='hypothesis' else 'q'
    fields,reason=app.observation_review._validated({code:['A',value]}, {'A':ref})
    assert not reason and fields['artifacts'][kind]['status']=='provisional'
    ident=digest(['observation-review-v2',doc['sha256'],doc['ext']])
    return {'id':ident,'schema':2,'document_id':doc['id'],'sha256':doc['sha256'],
            'private':True,'state':'reviewed','at':'2026-12-01T00:00:00+00:00',**fields,
            **({'sources':{'A':{k:v for k,v in ref.items() if k!='text'}}} if with_inputs else {})}


async def normal_observation(app,tmp,calls,topic,file='true-source.txt'):
    app.configure(background_reasoning=False)
    text=f'{topic}を測るため、器具を校正した。朝の測定では{topic} 29 mmを記録した。'
    await import_file(app,tmp,file,text)
    app.configure(background_reasoning=True)
    for _ in range(3):
        await app.tick(wait=True)
    assert len(calls)==1  # ordinary document cognition already did its work
    calls.clear()
    return next(row for _,row in app.store.rows('observed_documents',8) if row['filename']==file)


def expected_data(store):
    return (store.identity(),store.genome(),store.rows('skills'),store.rows('permissions'),
            store.rows('knowledge_claims'),store.rows('research_sources'))


@pytest.mark.parametrize('mode', ('hypothesis','next_question','orphan_question','orphan_hypothesis_no_saved_input_map'))
def test_real_normal_path_reaches_same_review_once_across_reopen(tmp_path,mode):
    async def run():
        calls=[]
        app,net=await open_normal(tmp_path,calls)
        topic='風向計の記録'
        kind='question' if mode=='orphan_question' else 'hypothesis'
        orphan=mode.startswith('orphan')
        try:
            doc=await normal_observation(app,tmp_path,calls,topic)
            review=reviewed(app,doc,topic,kind,with_inputs=not mode.endswith('no_saved_input_map'))
            if orphan:
                app.store.put('observation_reviews',review['id'],review)
                assert not app.store.rows('inquiry_threads')
            else:
                app.inquiry_threads.handoff(review)
                key,thread=app.store.rows('inquiry_threads')[0]
                assert thread['hypothesis'] and not thread['question']
                if mode=='next_question':
                    app.store.put('inquiry_threads',key,{**thread,'next_question':f'{topic}の再現性を確認できますか？'})
            preserved=expected_data(app.store)
        finally:
            await close(app,net)
        for round in range(3):
            app,net=await open_normal(tmp_path,calls)
            try:
                for _ in range(5):
                    await app.tick(wait=True)
                assert len(calls)==1
                packet=calls[0]
                rec=app.store.get('observation_reviews',review['id'])
                assert rec['inquiry_handoff'] is True and rec['inquiry_id']
                assert (rec.get('inquiry_recovery')==review_handoff.RECOVERED) is orphan
                assert rec['artifacts']==review['artifacts']  # no historical rewrite/promotion
                iid=rec['inquiry_id']
                marker=app.store.get('operational','center-seen:inquiry_threads:'+iid)
                assert marker['turn']==packet['session']['id'] and marker['kind']=='center_receipt'
                focus=packet['session']['focus']
                assert packet['session']['origin_record_id']==iid
                assert packet['session']['origin_artifact_status']=='provisional_not_established'
                assert packet['session']['origin_artifact_kind']==kind
                assert focus==(f'{topic}の再現性を確認できますか？' if mode=='next_question' else review['artifacts'][kind]['text'])
                assert packet['sources'] and all(r['file']==doc['filename'] for r in packet['sources'])
                assert any('29 mm' in r['text'] for r in packet['sources'])
                assert expected_data(app.store)==preserved
            finally:
                await close(app,net)
    asyncio.run(run())


def test_missing_direct_refs_and_scoped_or_malformed_orphans_are_inert(tmp_path):
    async def run():
        calls=[]
        app,net=await open_normal(tmp_path,calls)
        try:
            topic='湿り管の変位'
            doc=await normal_observation(app,tmp_path,calls,topic)
            review=reviewed(app,doc,topic)
            app.inquiry_threads.handoff(review)
            key,thread=app.store.rows('inquiry_threads')[0]
            app.store.put('inquiry_threads',key,{**thread,'refs':[],'next_question':f'{topic}の再現性は確認できますか？'})
            # The review remains a genuine linked witness; it is not substitute
            # authority for an h-only thread whose direct refs were lost.
            app.configure(background_reasoning=False)
            file=tmp_path/'private-reply.txt'
            file.write_text('付録では秘匿座標PRIVATE-LUM-731の測定値を確認した。',encoding='utf-8')
            await app.perception.import_file(file,reply_request='unrelated-separate-request')
            await app.tick(wait=True)
            scoped=next(r for _,r in app.store.rows('observed_documents') if r['filename']==file.name)
            scoped_review=reviewed(app,scoped,'付録の測定値',kind='question')
            app.store.put('observation_reviews',scoped_review['id'],scoped_review)
            fake={**review,'id':'malformed-relabelled-review','inquiry_handoff':False}
            app.store.put('observation_reviews','malformed-other-id',fake)
            # Raw malformed UTF-8 and syntactically invalid JSON are inert
            # even beside reviewed and h-only rows.
            for x,body in enumerate((b'{"state":"reviewed","schema":2,"bad":"\xff"}',b'{"state":')):
                app.store.db.execute('INSERT INTO observation_reviews(id,body,updated) VALUES(?,CAST(? AS TEXT),?)',
                                     (f'malformed-{x}',body,'2025-11-01'))
            app.store.db.commit()
            app.configure(background_reasoning=True)
            for _ in range(6): await app.tick(wait=True)
            assert not calls
            assert not app.store.get('observation_reviews',scoped_review['id']).get('inquiry_handoff')
            assert not app.store.get('observation_reviews','malformed-other-id').get('inquiry_handoff')
            assert not app.store.get('operational','center-seen:inquiry_threads:'+key)
            assert len(app.store.rows('inquiry_threads'))==1
        finally:
            await close(app,net)
        app,net=await open_normal(tmp_path,calls)
        try:
            for _ in range(6): await app.tick(wait=True)
            assert not calls
            assert not app.store.get('operational','center-seen:inquiry_threads:'+key)
        finally:
            await close(app,net)
    asyncio.run(run())


def test_recovery_pages_invalid_stale_rows_and_pages_survive_restart(tmp_path):
    async def run():
        calls=[]
        app,net=await open_normal(tmp_path,calls)
        try:
            topic='乾板の変形'
            doc=await normal_observation(app,tmp_path,calls,topic)
            review=reviewed(app,doc,topic,'question')
            for i in range(review_handoff.PAGE*2+3):
                key=f'inert-{i:03d}'
                app.store.put('observation_reviews',key,{**review,'id':key,'document_id':'lost-doc'})
                app.store.db.execute('UPDATE observation_reviews SET updated=? WHERE id=?',('2025-12-01',key))
            app.store.db.commit()
            app.store.put('observation_reviews',review['id'],review)
            await app.tick(wait=True)
            assert not calls and app.store.get('operational',review_handoff.CURSOR)['after'][1]=='inert-011'
        finally:
            await close(app,net)
        app,net=await open_normal(tmp_path,calls)
        try:
            await app.tick(wait=True)
            assert not calls and app.store.get('operational',review_handoff.CURSOR)['after'][1]=='inert-023'
            await app.tick(wait=True)
            assert len(calls)==1
            assert not app.store.get('operational',review_handoff.CURSOR)
            assert app.store.get('observation_reviews',review['id'])['inquiry_handoff'] is True
            for _ in range(8): await app.tick(wait=True)
            assert len(calls)==1
        finally:
            await close(app,net)
    asyncio.run(run())


def test_source_changed_after_admission_refused_before_model(tmp_path):
    async def run():
        calls=[]
        app,net=await open_normal(tmp_path,calls)
        try:
            topic='荷重の測定値'
            doc=await normal_observation(app,tmp_path,calls,topic)
            review=reviewed(app,doc,topic)
            app.inquiry_threads.handoff(review)
            admitted=inquiry_admission.admit(app,session.resolve_ref,session.new)
            assert admitted and admitted['seed']['review_proof']['kind']=='hypothesis'
            chunk=review['artifacts']['hypothesis']['refs'][0]['chunk_id']
            app.store.put('document_chunks',chunk,{**app.store.get('document_chunks',chunk),'text':'異なる保存断片。'})
        finally:
            await close(app,net)
        app,net=await open_normal(tmp_path,calls)
        try:
            for _ in range(6): await app.tick(wait=True)
            rec=app.store.get('operational',admitted['id'])
            assert rec['state']=='paused' and rec['reason']=='saved_observation_grounding_unavailable'
            assert not calls and rec['reason_calls']==rec['action_calls']==0
        finally:
            await close(app,net)
    asyncio.run(run())
