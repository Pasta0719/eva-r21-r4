import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.pc_operation import Broker, SearchWebRequest, FetchUrlRequest, ListDirRequest

def make(tmp_path, **kw):
    (tmp_path/"out").mkdir(exist_ok=True)
    return Broker(launcher=lambda a: None, output_dir=str(tmp_path/"out"),
                  allowed_roots=(str(tmp_path),),
                  dedicated_profile_dir=str(tmp_path/"profile"),
                  clock=kw.pop("clock", lambda: 1700000000.0), **kw)

def test_repeated_search_feedback(tmp_path):
    b=make(tmp_path, public_fetcher=lambda url:(200,url,"text/plain",b"result"))
    r1=b.search_web(SearchWebRequest("bankruptcy prediction model comparison"))
    assert "前にも調べた" not in r1.content
    r2=b.search_web(SearchWebRequest("bankruptcy prediction model"))
    assert r2.status=="done"  # not blocked
    assert "前にも調べた" in r2.content and "2回目" in r2.content
    assert "prepare_learning" in r2.content
    r3=b.search_web(SearchWebRequest("completely different topic xyz"))
    assert "前にも調べた" not in r3.content

def test_repeated_fetch_feedback(tmp_path):
    b=make(tmp_path, public_fetcher=lambda url:(200,url,"text/plain",b"body"))
    b.fetch_url(FetchUrlRequest("https://example.org/a?x=1"))
    r=b.fetch_url(FetchUrlRequest("https://example.org/a?x=2"))
    assert "前にも調べた" in r.content and "2回目" in r.content

def test_list_dir_no_path_lists_places(tmp_path):
    b=make(tmp_path)
    (tmp_path/"out"/"memo.txt").write_text("x")
    r=b.list_dir(ListDirRequest(""))
    assert r.status=="done"
    assert "よく使う場所" in r.content
    assert tmp_path.name in r.content  # roots included
    assert "memo.txt" not in r.content  # not a single-folder listing
    # explicit path unchanged
    r2=b.list_dir(ListDirRequest("."))
    assert "memo.txt" in r2.content
