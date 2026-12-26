"""Current public information is investigated, whatever the phrasing.

Regression for the real-machine turn where "今日の朝の時点でちょっと
面白そうなニュースとかあります" was not judged an investigation request
and the dialogue model refused for lack of a news feed, even though
general Web search was available.
"""
import asyncio
from datetime import date

from eva.cognition import dialogue_web as lookup
from eva.cognition import session_prompt, spoken_final

TODAY = date(2026, 12, 24)


def test_broad_news_request_becomes_dated_headline_search():
    terms = lookup.search_terms(
        "あとそうだな。今日の朝の時点でちょっと面白そうなニュースとかあります。",
        today=TODAY)
    assert terms == "ニュース 見出し 2026年12月24日"
    assert lookup.search_terms("今日の面白いニュースとかありますか",
                               today=TODAY) == terms
    assert lookup.search_terms("今朝の見出しを教えて", today=TODAY) == terms
    # Conversational tails are not search terms.
    assert lookup.search_terms(
        "今日の朝の時点で面白そうなニュースとかってあるよ。",
        today=TODAY) == terms


def test_time_of_day_and_summary_phrasing_stay_broad_news():
    # 2026-12-24 14:54 real machine: 「今日、お昼のニュースについて
    # まとめて教えて」 kept について / まとめて as topic fragments
    # (ついてま / めて), so the top feeds were never read and the turn
    # ended in keyword-search failures.  Time-of-day and request
    # shape are not topics, whatever the phrasing.
    terms = "ニュース 見出し 2026年12月24日"
    for question in (
            "今日、お昼のニュースについてまとめて教えて",
            "今日のニュースをまとめて教えて",
            "お昼のニュース教えて",
            "夕方のニュースまとめて",
            "ニュースを要約して教えて",
            "今日の出来事をまとめて教えて",
            "今のニュース一覧を見せて"):
        assert lookup.search_terms(question, today=TODAY) == terms, question
        assert lookup._broad_news_terms(terms), question
    # A named topic stays topical, summary phrasing or not.
    assert lookup.search_terms(
        "野球のニュースをまとめて教えて", today=TODAY) == \
        "野球 ニュース 見出し 2026年12月24日"
    assert lookup.search_terms(
        "昼食のニュースを教えて", today=TODAY) == \
        "昼食 ニュース 見出し 2026年12月24日"


def test_failure_reasons_name_the_route_that_failed():
    reasons = lookup._failure_reason_texts([
        (None, "web_edge_no_results"),
        (None, "web_edge_search_pacing"),
        ("news.google.com", "web_robots_disallowed"),
    ])
    assert "ニュース配信元が自動取得を許可していませんでした" in reasons
    assert "候補のサイトが自動取得を許可していませんでした" not in reasons


def test_current_information_class_is_investigated_without_question_shape():
    cases = {
        "ドル円は今どうなってます": "ドル円 為替 2026年12月24日",
        "今日の株価あります": "株価 2026年12月24日",
        "トヨタの株価どうなってます": "トヨタ 株価 2026年12月24日",
        "昨日の試合結果とかあります": "試合結果 2026年12月23日",
        "何か新しい製品出ました": "新製品 発売 2026年12月24日",
        "NASAのニュースは？": "NASA ニュース 見出し 2026年12月24日",
    }
    for question, expected in cases.items():
        assert lookup.search_terms(question, today=TODAY) == expected, question
        assert lookup.current_info_request(question), question


def test_current_terms_keep_private_context_out():
    assert lookup.search_terms(
        "私の友達の田中さんの最新ニュースを調べて", today=TODAY) is None
    assert lookup.search_terms(
        "同僚の佐藤さんのニュースあります", today=TODAY) is None
    assert lookup.search_terms(
        "NASAのニュースは？ 私の電話番号は123456789", today=TODAY) is None
    # A bare public name stays searchable.
    assert "田中" in lookup.search_terms(
        "田中さんの最新ニュースを調べて", today=TODAY)


def test_how_to_about_news_is_not_a_headline_request():
    terms = lookup.search_terms("ニュースの作り方を教えて", today=TODAY)
    assert terms is None or "見出し" not in terms
    assert not lookup.current_info_request("ニュースの作り方を教えて")


def test_failed_current_lookup_reports_reason_instead_of_refusing(monkeypatch):
    async def run():
        seen = []

        async def discover(frontend, terms, allowed, **_kwargs):
            seen.append(terms)
            return []

        monkeypatch.setattr(lookup.browser_web, "discover", discover)

        async def no_headlines(terms, allowed, **kwargs):
            kwargs["on_failure"]("news.google.com", "news_feed_empty")
            return [], []

        monkeypatch.setattr(lookup.news_feed, "headlines", no_headlines)

        class Trace:
            def stage(self, *args, **kwargs):
                pass

        class Daily:
            web_frontend = "https://wiby.me/"

        class App:
            daily = Daily()

        answer, route = await lookup._web(
            App(), "今日のニュースとかあります",
            "ニュース 見出し 2026年12月24日", "turn", Trace(),
            lambda: True, {}, explicit=True, current=True)
        assert route == "public_lookup_unavailable"
        assert "フィード" not in answer
        # The failure carries its reason; never the bare sentence.
        assert answer != lookup.FAIL
        assert "見出しがありませんでした" in answer
        # Paraphrases drop the date / headline word, never ask for the
        # official page when hunting headlines.
        assert seen[0] == "ニュース 見出し 2026年12月24日"
        assert all("公式" not in variant for variant in seen)

    asyncio.run(run())


def test_dialogue_prompts_say_web_covers_current_information():
    assert "手元に資料がないことを理由に" in spoken_final.INSTRUCTION
    assert "Bing検索" in spoken_final.INSTRUCTION
    assert "Edge" in spoken_final.INSTRUCTION
    guide = session_prompt.input_channels_guide(["Web"])
    assert "DuckDuckGo" in guide and "ニュース配信" in guide


def test_obtained_headlines_are_answered_even_if_synthesis_fails(monkeypatch):
    async def run():
        items = [{"title": "新しい見出しです", "url": "https://example.org/new",
                  "source": "新聞社", "description": "", "published": None},
                 {"title": "次の見出しです", "url": "https://example.com/next",
                  "source": "通信社", "description": "", "published": None}]
        pages = [(item["url"], item["title"],
                  f"{item['title']}（{item['source']}）") for item in items]

        async def headlines(terms, allowed, **_kwargs):
            return pages, items

        monkeypatch.setattr(lookup.news_feed, "headlines", headlines)

        class Trace:
            def stage(self, *args, **kwargs):
                pass

        class Daily:
            web_frontend = "https://wiby.me/"

        class Router:
            async def generate(self, request):
                raise lookup.InferenceUnavailable("model down")

        class App:
            daily = Daily()
            router = Router()

        provenance = {}
        answer, route = await lookup._web(
            App(), "今日の朝の時点で面白そうなニュースとかってあるよ。",
            "ニュース 見出し 2026年12月24日", "turn", Trace(),
            lambda: True, provenance, explicit=True, current=True)
        assert "新しい見出しです" in answer
        assert "次の見出しです" in answer
        assert route == "public_lookup_news_feed"
        assert len(provenance["dialogue_web_sources"]) == 2

    asyncio.run(run())



class _Trace:
    def stage(self, *args, **kwargs):
        pass


class _Daily:
    web_frontend = "https://wiby.me/"


def test_broad_news_headlines_are_presented_without_model_synthesis(monkeypatch):
    """Obtained headlines reach the owner even if the model cannot run.

    Regression for 2026-12-24 11:57: a broad news request ended in
    「調べましたが、資料に答えの根拠が見つかりませんでした。」 The
    headlines themselves are the answer to "any interesting news?";
    no grounding check stands between them and the owner.
    """
    async def run():
        items = [{"title": "京成電鉄脱線事故 影響続く",
                  "url": "https://news.web.nhk/newsweb/na/nd-1",
                  "source": "", "description": "", "published": None},
                 {"title": "失効免許の流用 33道府県警で確認",
                  "url": "https://news.yahoo.co.jp/pickup/1",
                  "source": "", "description": "", "published": None}]
        pages = [(item["url"], item["title"], item["title"])
                 for item in items]

        async def headlines(terms, allowed, **_kwargs):
            return pages, items

        monkeypatch.setattr(lookup.news_feed, "headlines", headlines)

        class Router:
            async def generate(self, request):
                raise AssertionError("model must not gate headlines")

        class App:
            daily = _Daily()
            router = Router()

        provenance = {}
        answer, route = await lookup._web(
            App(), "今日の朝の時点で面白いニュースとかあります。",
            "ニュース 見出し 2026年12月24日", "turn", _Trace(),
            lambda: True, provenance, explicit=True, current=True)
        assert "京成電鉄脱線事故" in answer
        assert "失効免許の流用" in answer
        assert route == "public_lookup_news_feed"
        assert len(provenance["dialogue_web_sources"]) == 2

    asyncio.run(run())


def test_feed_failure_and_undated_page_is_not_news_material(monkeypatch):
    """Feeds fail and the Web fallback finds only an undated
    reference page (「ニュースとは…」).  That page is not today's
    news material: presenting it as obtained sources is how stale
    material passed as current.  The recorded failure reasons
    still reach the owner instead of a bare failure sentence."""
    async def run():
        async def no_headlines(terms, allowed, **kwargs):
            kwargs["on_failure"]("news.google.com", "web_robots_disallowed")
            kwargs["on_failure"]("www.nhk.or.jp", "TimeoutError")
            return [], []

        async def discover(frontend, terms, allowed, **kwargs):
            kwargs["on_failure"]("html.duckduckgo.com",
                                 "web_search_challenge")
            return [("https://ja.wikipedia.org/wiki/news", "ニュース",
                     "ニュースとは報道のことである。" * 10)]

        monkeypatch.setattr(lookup.news_feed, "headlines", no_headlines)
        monkeypatch.setattr(lookup.browser_web, "discover", discover)

        class Router:
            async def generate(self, request):
                return {"answer": "", "evidence": []}, "model"

        class App:
            daily = _Daily()
            router = Router()

        provenance = {}
        answer, route = await lookup._web(
            App(), "今日の朝の時点で面白いニュースとかあります。",
            "ニュース 見出し 2026年12月24日", "turn", _Trace(),
            lambda: True, provenance, explicit=True, current=True)
        assert answer != "調べましたが、資料に答えの根拠が見つかりませんでした。"
        # The undated reference page is not presented as material.
        assert "「ニュース」" not in answer
        assert provenance["dialogue_web_result"]["result_kind"] == \
            "unavailable"
        # Recorded failures are not discarded.
        assert "自動取得を許可していませんでした" in answer
        assert "自動アクセスの確認" in answer
        assert route == "public_lookup_unavailable"

    asyncio.run(run())


def test_general_question_unsupported_answer_delivers_obtained_sources(monkeypatch):
    async def run():
        async def discover(frontend, terms, allowed, **_kwargs):
            return [("https://example.org/fuji", "富士山",
                     "富士山は日本の山である。" * 10)]

        monkeypatch.setattr(lookup.browser_web, "discover", discover)

        class Router:
            async def generate(self, request):
                return {"answer": "3776メートルです。", "evidence": [
                    {"source": 1, "quote": "資料にない引用文ですこれは"}]}, \
                    "model"

        class App:
            daily = _Daily()
            router = Router()

        provenance = {}
        answer, route = await lookup._web(
            App(), "富士山の高さは？", "富士山 高さ", "turn", _Trace(),
            lambda: True, provenance, explicit=False, current=False)
        # The unverified number is not asserted; the material is named.
        assert "3776" not in answer
        assert "「富士山」" in answer
        assert route == "public_lookup_sources"

    asyncio.run(run())
