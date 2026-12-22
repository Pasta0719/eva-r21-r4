from eva.cognition import Thompson
from eva.cognition.route_rank_probe import observation
from eva.cognition import route_rank_probe
from eva.observation_feed import attach, detach
from eva.memory import Store
import numpy as np


def projected(delta):
    return {"id":"fresh","epoch":1,"genome":"bound","active_skill":None,"delta":delta}


def test_same_sample_unchanged_determinism_and_no_db_writes(tmp_path,monkeypatch):
    monkeypatch.setattr(route_rank_probe,"_current",lambda *args:True)
    store=Store(tmp_path/"eva.db")
    feed=attach(store.path)
    try:
        features=np.ones(12)
        def pool():
            return [({"id":"a","proposed_activity":"same","priority":1.},features),
                    ({"id":"b","proposed_activity":"same","priority":.99},features)]
        before=store.db.total_changes
        baseline=Thompson(store,seed=73)
        candidate=Thompson(store,seed=73)
        first,_=baseline.choose(pool(),shared_draw=True)
        second,_=candidate.choose(pool(),shared_draw=True,
                                  route_probes={"a":projected(0.),"b":projected(.025)})
        assert first==second and second["id"]=="a"
        assert baseline.random.bit_generator.state==candidate.random.bit_generator.state
        assert store.db.total_changes==before
        report=[data for _,_,kind,data in feed.read()[0] if kind=="route_rank_comparison"]
        assert report==[{"thought_id":"a","activation_allowed":False,"scope":"sort_only_same_draw",
                         "utility":"unmeasured","status":"changed_winner","alternative_id":"b","review_id":"fresh"}]
    finally:
        detach(store.path,feed)
        store.close()


def test_partial_or_mixed_scope_is_not_a_comparison_and_ties_keep_order(monkeypatch):
    monkeypatch.setattr(route_rank_probe,"_current",lambda *args:True)
    scored=[((1.,1.),({"id":"a"},None)),((.99,.99),({"id":"b"},None))]
    assert observation(scored,"a",{"a":projected(0.)},store=None)["status"]=="incomparable_pool"
    mixed={"a":projected(0.),"b":{**projected(.025),"epoch":2}}
    assert observation(scored,"a",mixed,store=None)["status"]=="incomparable_pool"
    tied={"a":projected(0.),"b":projected(.01)}
    assert observation(scored,"a",tied,store=None)["status"]=="unchanged_winner"
