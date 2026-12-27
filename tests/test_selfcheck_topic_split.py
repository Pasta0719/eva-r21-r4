"""Self-check split judging: FX reference vs current, news topic."""
from datetime import datetime, timedelta, timezone

from eva import selfcheck
from eva.cognition.dialogue_web import _filter_relevant


def _source(title, excerpt):
    published = datetime.now(timezone(timedelta(hours=9))) \
        - timedelta(hours=1)
    return {"title": title, "url": "https://e/x",
            "kind": "headline_feed", "publisher": "NHK",
            "source_name": "NHK",
            "published_at": published.isoformat(),
            "retrieved_at": published.isoformat(),
            "verified_quotes": [title],
            "context_excerpt": excerpt, "excerpt": excerpt}


def test_fx_reason_splits_reference_and_current():
    day = datetime.now(timezone(timedelta(hours=9))).date()
    ok, reason = selfcheck.judge(
        "fx", f"1ドルは161.95円です（{day.year}年{day.month}月"
        f"{day.day}日公表の基準レート）。",
        "public_lookup_fx_rate",
        [{"title": "ドル円相場 161.95", "url": "https://example.invalid/"}])
    # Reference rate alone, current value unconfirmed: not a pass.
    assert not ok
    assert "現在値未確認" in reason
    # The self-check question asks for the current value too, so the
    # route attempts the look the pass requires.
    fx_question = selfcheck.CHECKS[0]["question"]
    assert "現在値" in fx_question
    assert "基準レート" in fx_question
    # Both halves proved (fresh stated time, source carrying the
    # value) passes.
    ok, reason = selfcheck.judge(
        "fx", f"1ドルは161.95円です（{day.year}年{day.month}月"
        f"{day.day}日公表の基準レート）。"
        "公開ページでも現在値を確認しました。"
        f"{day.month}月{day.day}日0時0分時点で162.10円です。",
        "public_lookup_fx_rate",
        [{"title": "ドル円 現在値", "url": "https://example.invalid/fx",
          "kind": "web_page", "excerpt": "162.10円"}])
    assert ok and "現在値確認済み" in reason


def test_news_wrestling_headlines_do_not_pass_baseball_check():
    sources = [
        _source("レスリング日本代表が金メダル",
                "レスリングの世界選手権で日本代表が優勝した"),
        _source("プロレス興行が満員", "プロレスの大会が開催された"),
    ]
    ok, reason = selfcheck.judge(
        "news",
        "いまの見出しです。「レスリング日本代表が金メダル」"
        "「プロレス興行が満員」。",
        "public_lookup_news_feed", sources)
    assert not ok and "話題" in reason


def test_news_related_words_widen_from_seed_headlines():
    # 阪神 headline never says 野球; it survives through the seed
    # headline whose description names プロ野球 and shares 巨人…
    # here the shared piece is the seed's own related word set.
    sources = [
        _source("巨人が勝ちました", "プロ野球の巨人が勝ちました"),
        _source("巨人の主砲が本塁打", "主砲が本塁打を放った"),
    ]
    ok, _ = selfcheck.judge(
        "news", "いまの見出しです。「巨人の主砲が本塁打」。",
        "public_lookup_news_feed", sources)
    assert ok


def _page(title, body):
    return (f"https://example.invalid/{title}", title, body)


def test_category_pool_is_narrowed_to_topic():
    pages = [
        _page("菅野智之投手が巨人復帰へ",
              "菅野智之投手が巨人復帰へ。プロ野球の巨人は発表しました。"),
        _page("巨人の主砲が本塁打", "巨人の主砲が本塁打を放った。"),
        _page("レスリング日本代表が金メダル",
              "レスリングの世界選手権で優勝した。"),
        _page("競馬の重賞が開催", "競馬の重賞レースが開催された。"),
    ]
    items = [{"title": p[1], "url": p[0], "category": "sports",
              "description": p[2]} for p in pages]
    failures = []
    kept_pages, kept_items = _filter_relevant(
        pages, items, "野球 ニュース", failures)
    titles = [p[1] for p in kept_pages]
    assert "菅野智之投手が巨人復帰へ" in titles
    assert "巨人の主砲が本塁打" in titles
    assert "レスリング日本代表が金メダル" not in titles
    assert "競馬の重賞が開催" not in titles
    assert len(kept_pages) == len(kept_items)


def test_category_itself_keeps_the_pool():
    pages = [_page("レスリング日本代表が金メダル", "優勝した。"),
             _page("競馬の重賞が開催", "開催された。")]
    items = [{"title": p[1], "url": p[0], "category": "sports",
              "description": p[2]} for p in pages]
    kept, _items = _filter_relevant(pages, items, "スポーツ ニュース", [])
    assert len(kept) == 2


def test_no_seed_means_no_category_pass_through():
    pages = [_page("レスリング日本代表が金メダル", "優勝した。")]
    items = [{"title": pages[0][1], "url": pages[0][0],
              "category": "sports", "description": "優勝した。"}]
    failures = []
    kept, kept_items = _filter_relevant(
        pages, items, "野球 ニュース", failures)
    assert kept == [] and kept_items == []
