"""Misheard ドル円相場 is investigated, and rates come from data.

Regression for 2026-12-24 12:16 on the real machine: voice
recognition returned ドル円相場 as トルエンソーバ, EVA noticed the
mishearing, answered about toluene and ended by asking; the retry
(エンとドルのソーバー) was searched as heard and unrelated pages
(IBM, 秋元康, a film) were presented as the obtained sources, while
DuckDuckGo was stopped by its bot check on the home line too.
"""
import asyncio
from datetime import date, datetime, timezone

from eva.cognition import dialogue_web as lookup
from eva.research import fx_rate, news_feed

TODAY = date(2026, 12, 24)


def test_misheard_fx_phrase_is_interpreted_not_confirmed():
    interpreted, label = lookup.interpret_hearing(
        "今のトルエンソーバってどうですか。")
    assert interpreted == "今のドル円相場ってどうですか。"
    assert label == "ドル円相場"
    interpreted, label = lookup.interpret_hearing(
        "今時点のエンとドルのソーバーを教えて欲しい。")
    assert interpreted == "今時点の円とドルの相場を教えて欲しい。"
    assert label == "ドル円相場"
    # Search terms and the current-information judgement follow the
    # interpreted reading, in either spoken order.
    assert lookup.search_terms(
        "今のトルエンソーバってどうですか。", today=TODAY) == \
        "ドル円 為替 2026年12月24日"
    assert lookup.search_terms(
        "今時点のエンとドルのソーバーを教えて欲しい。", today=TODAY) == \
        "ドル円 為替 2026年12月24日"
    assert lookup.current_info_request("今のトルエンソーバってどうですか。")


def test_mishearing_interpretation_generalises_by_reading():
    cases = {
        "今のユーロエンソーバはどうですか": "ユーロ円相場",
        "カワセソーバを教えて": "為替相場",
        "今日のカブカはどうですか": "株価",
        "ニッケイヘイキンは今どうですか": "日経平均",
        "昨日のシアイケッカを教えて": "試合結果",
    }
    for heard, label in cases.items():
        interpreted, found = lookup.interpret_hearing(heard)
        assert label in interpreted, heard
        assert found == label, heard


def test_misheard_fx_mixed_kana_kanji_is_interpreted():
    # 2026-12-24 13:09 real machine: 「今時点でのトルエンの相場」
    # is ドル円 in kana plus 相場 in kanji.  It slipped past the
    # kana-only matching, yet the bare 相場 still defaulted the FX
    # route to ドル円, so the rate came back with no interpretation
    # note at all.
    interpreted, label = lookup.interpret_hearing(
        "今時点でのトルエンの相場教えてほしい")
    assert interpreted == "今時点でのドル円相場教えてほしい"
    assert label == "ドル円相場"
    interpreted, label = lookup.interpret_hearing(
        "今のユーロエンの相場はどうですか")
    assert "ユーロ円相場" in interpreted
    assert label == "ユーロ円相場"
    # A bare 相場 names its default reading so the reply can say so.
    interpreted, label = lookup.interpret_hearing("今の相場を教えて")
    assert interpreted == "今の相場を教えて"
    assert label == "ドル円相場"


def test_real_toluene_question_is_left_alone():
    # No current-state shape and no 相場 heard: toluene stays toluene.
    interpreted, label = lookup.interpret_hearing("トルエンの毒性は？")
    assert interpreted == "トルエンの毒性は？"
    assert label is None
    interpreted, label = lookup.interpret_hearing(
        "今のトルエン価格はどうですか")
    assert "ドル円" not in interpreted
    assert label is None


def test_currency_pair_conventions():
    assert fx_rate.currency_pair("円とドルの相場")[:2] == ("USD", "JPY")
    assert fx_rate.currency_pair("ドル円は今どう")[:2] == ("USD", "JPY")
    assert fx_rate.currency_pair("ユーロ円相場")[:2] == ("EUR", "JPY")
    assert fx_rate.currency_pair("ユーロドルの相場")[:2] == ("EUR", "USD")
    assert fx_rate.currency_pair("豪ドル円の相場")[:2] == ("AUD", "JPY")
    assert fx_rate.currency_pair("為替相場を教えて")[2] == "ドル円相場"
    assert fx_rate.currency_pair("今日の天気は") is None
    # A named non-currency topic is not an exchange rate, and a bare
    # 相場 still defaults to ドル円.
    assert fx_rate.currency_pair("原油の相場を教えて") is None
    assert fx_rate.currency_pair("トルエンの相場教えてほしい") is None
    assert fx_rate.currency_pair("今の相場を教えて")[2] == "ドル円相場"


def test_fx_answer_reads_reference_rate_with_date(monkeypatch):
    async def run():
        async def fake_rate(base, quote, permitted, **_kwargs):
            assert (base, quote) == ("USD", "JPY")
            return {"base": base, "quote": quote, "rate": 161.76,
                    "date": date(2026, 12, 23),
                    "source_name": "Frankfurter（ECBの基準レート）",
                    "url": "https://api.frankfurter.dev/", "daily": True}

        monkeypatch.setattr(lookup.fx_rate, "rate", fake_rate)

        class Trace:
            def stage(self, *args, **kwargs):
                pass

        provenance = {}
        answer, route = await lookup._fx_answer(
            None, "今のドル円相場ってどうですか", "turn", Trace(),
            lambda: True, provenance)
        assert "1ドルは161.76円" in answer
        assert "2026年12月23日公表" in answer
        assert "日次更新" in answer
        assert route == "public_lookup_fx_rate"
        source = provenance["dialogue_web_sources"][0]
        assert source["source_name"].startswith("Frankfurter")
        assert source["published_at"] == "2026-12-23"

    asyncio.run(run())


def test_fx_rate_falls_back_with_attribution():
    async def run():
        class Reader:
            def __init__(self, permitted):
                self.permitted = permitted
                self.http = self

            async def aclose(self):
                pass

            async def api(self, url):
                if "frankfurter" in url:
                    raise ValueError("web_access_restricted")
                stamp = int(datetime.now(timezone.utc).timestamp())
                return ('{"result":"success","time_last_update_unix":'
                        f'{stamp},"base_code":"USD",'
                        '"rates":{"JPY":161.9}}')

        failures = []
        found = await fx_rate.rate(
            "USD", "JPY", lambda: True, reader_factory=Reader,
            on_failure=lambda host, code: failures.append((host, code)))
        assert found["rate"] == 161.9
        assert found["source_name"] == "ExchangeRate-API"
        assert failures and failures[0][1] == "web_access_restricted"

    asyncio.run(run())


def test_irrelevant_pages_are_not_presented_as_sources(monkeypatch):
    async def run():
        async def no_headlines(terms, allowed, **kwargs):
            kwargs["on_failure"]("news.google.com", "news_feed_empty")
            return [], []

        async def discover(frontend, terms, allowed, **kwargs):
            kwargs["on_failure"]("html.duckduckgo.com",
                                 "web_search_challenge")
            return [
                ("https://ja.wikipedia.org/wiki/IBM", "IBM",
                 "IBMはアメリカの企業である。" * 10),
                ("https://ja.wikipedia.org/wiki/akimoto", "秋元康",
                 "秋元康は作詞家である。" * 10),
                ("https://ja.wikipedia.org/wiki/mib",
                 "メン・イン・ブラック (映画)",
                 "メン・イン・ブラックは映画である。" * 10),
            ]

        monkeypatch.setattr(lookup.news_feed, "headlines", no_headlines)
        monkeypatch.setattr(lookup.browser_web, "discover", discover)

        class Trace:
            def stage(self, *args, **kwargs):
                pass

        class Daily:
            web_frontend = "https://html.duckduckgo.com/html/"

        class App:
            daily = Daily()

        provenance = {}
        answer, route = await lookup._web(
            App(), "今時点の円とドルの相場を教えて欲しい",
            "ドル円 為替 2026年12月24日", "turn", Trace(),
            lambda: True, provenance, explicit=True, current=True)
        assert route == "public_lookup_unavailable"
        assert "関係する資料が見つかりませんでした" in answer
        assert "人間確認" in answer or "自動アクセスの確認" in answer
        for title in ("IBM", "秋元康", "メン・イン・ブラック"):
            assert title not in answer
        assert not provenance.get("dialogue_web_sources")

    asyncio.run(run())


def test_relevant_pages_survive_the_filter():
    pages = [
        ("https://example.org/toyota", "トヨタ自動車の株価",
         "トヨタ自動車の株価は上昇した。" * 5),
        ("https://example.org/other", "秋元康", "秋元康は作詞家である。" * 5),
    ]
    kept = lookup._relevant_pages(pages, "トヨタ 株価 2026年12月24日")
    assert [title for _url, title, _body in kept] == ["トヨタ自動車の株価"]
    # A broad headline request has no distinctive term to match.
    assert lookup._relevant_pages(pages, "ニュース 見出し 2026年12月24日") \
        == pages


def test_headline_sources_name_the_publisher_not_the_headline():
    assert news_feed.publisher_name(
        "https://www.nhk.or.jp/rss/news/cat0.xml") == "NHK"
    assert news_feed.publisher_name(
        "https://news.yahoo.co.jp/rss/topics/top-picks.xml") == \
        "Yahoo!ニュース"
    assert news_feed.publisher_name(
        "https://news.google.com/rss", "共同通信") == "共同通信"

    items = [{"title": "菅野智之が巨人復帰 みんなの反応",
              "url": "https://news.yahoo.co.jp/pickup/1",
              "source": "", "publisher": "Yahoo!ニュース",
              "description": "", "published": None}]
    provenance = {}
    answer, _route = lookup._headline_fallback(items, provenance)
    assert "（Yahoo!ニュース）" in answer
    source = provenance["dialogue_web_sources"][0]
    assert source["source_name"] == "Yahoo!ニュース"
    assert source["title"] != source["source_name"]


def test_respond_answers_misheard_fx_turns_end_to_end(monkeypatch):
    """The two real-machine turns, through respond() itself."""
    async def run():
        async def fake_rate(base, quote, permitted, **_kwargs):
            return {"base": base, "quote": quote, "rate": 161.76,
                    "date": date(2026, 12, 23),
                    "source_name": "Frankfurter（ECBの基準レート）",
                    "url": "https://api.frankfurter.dev/", "daily": True}

        monkeypatch.setattr(lookup.fx_rate, "rate", fake_rate)

        class Store:
            def get(self, *args, **kwargs):
                if args[:2] == ("permissions", "web"):
                    return {"enabled": True}
                return {}

            def put(self, *args, **kwargs):
                pass

            def rows(self, *args, **kwargs):
                return []

        class Daily:
            web_frontend = "https://html.duckduckgo.com/html/"
            protected_training = None

        class App:
            daily = Daily()
            closed = False
            store = Store()

        class Trace:
            def stage(self, *args, **kwargs):
                pass

        for heard in ("今のトルエンソーバってどうですか。",
                      "今時点のエンとドルのソーバーを教えて欲しい。",
                      "今時点でのトルエンの相場教えてほしい",
                      "今の相場を教えて"):
            class Bundle:
                scopes = []
                issues = []
                public_research_status = None
                query = heard
                rows = []
                provenance = {}

            answer, route = await lookup.respond(
                App(), Bundle(), "turn", Trace())
            assert answer.startswith("ドル円相場のこととして調べました。")
            assert "1ドルは161.76円" in answer
            assert route == "public_lookup_fx_rate"

    asyncio.run(run())


def test_investigate_instruction_is_not_a_goals_question():
    # 2026-12-24 14:44 real machine: 「現時点のドル円相場を調べて
    # 教えて」 was classified as a question about EVA's goals
    # （調べて + 現在）, the self scope vetoed the investigation route,
    # and the dialogue model refused from its own records.
    from eva.cognition.self_model import requested
    for query in ("現時点のドル円相場を調べて教えて。",
                  "今日のニュースを調べて教えて",
                  "練馬区の図書館の開館時間を調べて教えて"):
        assert "goals" not in requested(query)[0], query
    # Questions actually about EVA keep the goals facet.
    for query in ("あなたの目的を教えて", "今何を調べているの？",
                  "何を調べてるの", "あなたの関心を教えて"):
        assert "goals" in requested(query)[0], query


def test_respond_clear_fx_request_outranks_inferred_self_scope(monkeypatch):
    """The clear request, through respond(), with a self scope present.

    The daily reference rate is from an earlier day and the owner
    asked for the value now, so EVA also checks a public page itself
    instead of telling the owner to check a finance site.
    """
    async def run():
        async def fake_rate(base, quote, permitted, **_kwargs):
            return {"base": base, "quote": quote, "rate": 161.76,
                    "date": date(2020, 1, 1),
                    "source_name": "Frankfurter（ECBの基準レート）",
                    "url": "https://api.frankfurter.dev/", "daily": True}

        checked = {}

        async def fake_web(app, question, terms, turn, trace, allowed,
                           provenance, explicit=True, current=False):
            checked["terms"] = terms
            provenance["dialogue_web_sources"] = [{
                "url": "https://example.org/fx", "title": "ドル円 現在値",
                "source_name": "example.org",
                "published_at": "2026-12-24", "excerpt": "161.90円"}]
            return "14時40分時点で1ドル161.90円です。", "model"

        monkeypatch.setattr(lookup.fx_rate, "rate", fake_rate)
        monkeypatch.setattr(lookup, "_web", fake_web)

        class Store:
            def get(self, *args, **kwargs):
                if args[:2] == ("permissions", "web"):
                    return {"enabled": True}
                return {}

            def put(self, *args, **kwargs):
                pass

            def rows(self, *args, **kwargs):
                return []

        class Daily:
            web_frontend = "https://html.duckduckgo.com/html/"
            protected_training = None

        class App:
            daily = Daily()
            closed = False
            store = Store()

        class Trace:
            def stage(self, *args, **kwargs):
                pass

        class Bundle:
            scopes = {"self"}
            issues = []
            public_research_status = None
            query = "現時点のドル円相場を調べて教えて。"
            rows = [{"provider": "self", "text": "目的の記録"}]
            provenance = {}

        bundle = Bundle()
        answer, route = await lookup.respond(App(), bundle, "turn", Trace())
        assert route == "public_lookup_fx_rate"
        assert "1ドルは161.76円" in answer
        assert "2020年1月1日公表" in answer
        assert "公開ページでも現在値を確認しました" in answer
        assert "161.90円" in answer
        assert "確認してください" not in answer
        assert checked["terms"] == "ドル円 為替 リアルタイム"
        urls = [row["url"] for row in
                bundle.provenance["dialogue_web_sources"]]
        assert "https://api.frankfurter.dev/" in urls
        assert "https://example.org/fx" in urls

        # A question about EVA itself stays with the evidence route.
        class SelfBundle(Bundle):
            query = "あなたの目的を調べて教えて"
            provenance = {}

        assert await lookup.respond(
            App(), SelfBundle(), "turn", Trace()) is None

    asyncio.run(run())
