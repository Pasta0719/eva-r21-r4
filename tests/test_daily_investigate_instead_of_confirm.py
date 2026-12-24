import asyncio
from datetime import datetime, timedelta
import json

import httpx

from eva.app import EVA
from eva.cognition import dialogue_web as lookup
from eva.daily import Daily
from eva.research.browser_web import WIBY
from eva.research.jma_dialogue import AREAS_URL, JST

REGIONS = {"130010": {"name": "東京地方", "parent": "130000"}}
AREAS = {
    "class10s": REGIONS,
    "class15s": {"130011": {"parent": "130010"}},
    "class20s": {
        "1312000": {"name": "練馬区", "kana": "ねりまく", "parent": "130011"},
    },
    "offices": {},
}


def test_misheard_weather_is_investigated_not_confirmed(tmp_path, monkeypatch):
    async def run():
        daily = Daily(tmp_path, authorize_public=True,
                      public_providers=["Crossref", "Web"], web_frontend=WIBY)
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=daily)
        daily.configure(app)
        outbound = []
        forecast_areas = {row["parent"]: key for key, row in REGIONS.items()}
        now = datetime.now(JST)
        dates = [(now + timedelta(days=i)).isoformat() for i in range(3)]
        tomorrow = now.date() + timedelta(days=1)

        async def fetch(url, allowed):
            assert allowed()
            outbound.append(url)
            if url == AREAS_URL:
                return json.loads(json.dumps(AREAS))
            office = url.rsplit("/", 1)[-1].split(".")[0]
            district = forecast_areas[office]
            return [{"reportDatetime": now.isoformat(), "timeSeries": [{
                "timeDefines": dates, "areas": [{
                    "area": {"code": district, "name": REGIONS[district]["name"]},
                    "weathers": ["晴れ", "くもり 時々 雨", "雨"],
                }],
            }]}]

        async def should_not_infer(*args, **kwargs):
            raise AssertionError("misheard weather must be investigated, not confirmed")

        monkeypatch.setattr(daily.dialogue_forecast, "_json", fetch)
        monkeypatch.setattr(app, "_response", should_not_infer)

        def forecasts():
            return sum("/data/forecast/" in url for url in outbound)

        try:
            answer = await app.chat("東京都練馬区の明日の天気は？", turn_id="ask")
            assert f"明日（{tomorrow.month}月{tomorrow.day}日）" in answer
            assert "練馬区" in answer and forecasts() == 1
            # The real-machine hearing: the weather phrase itself came
            # back in kana with a misheard 明日.  EVA asked what it meant
            # and cited the stored forecast; it must fetch fresh instead.
            answer = await app.chat("アジスタンテンキを教えて", turn_id="misheard",
                                    from_microphone=True)
            assert "練馬区" in answer and "くもり 時々 雨" in answer
            assert f"明日（{tomorrow.month}月{tomorrow.day}日）" in answer
            assert forecasts() == 2
            # A precipitation question with a misheard word is a new
            # question: fresh forecast for tomorrow, not the stored one
            # behind another confirmation.
            answer = await app.chat("明日の東京は闇が降るか あるいは雪が降るかな",
                                    turn_id="snow", from_microphone=True)
            assert "東京地方" in answer and "くもり 時々 雨" in answer
            assert f"明日（{tomorrow.month}月{tomorrow.day}日）" in answer
            assert forecasts() == 3
            # An affirmation after a confirmation question adopts the
            # interpretation and re-investigates the original question.
            app.store.episode("assistant", "明日の天気という意味でしょうか？",
                              {"conversation_event": "snow", "private": True},
                              spontaneous=False)
            answer = await app.chat("ん", turn_id="affirm", from_microphone=True)
            assert "予報です" in answer and forecasts() == 4
        finally:
            await app.close()
    asyncio.run(run())


def test_general_question_is_investigated_and_falls_back(tmp_path, monkeypatch):
    async def run():
        daily = Daily(tmp_path, authorize_public=True,
                      public_providers=["Crossref", "Web"], web_frontend=WIBY)
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=daily)
        daily.configure(app)
        queries = []

        async def local_reply(req):
            return "会話で答えます。", "local-fixture"

        async def local_web(req):
            packet = json.loads(req.messages[-1]["content"])
            assert packet["jst_tomorrow"] > packet["jst_date"]
            return {"answer": "標高は3776メートルです。",
                    "evidence": [{"source": 1, "quote": "富士山の標高は3776メートルです。"}]}, \
                "local-fixture"

        async def discover(frontend, terms, allowed, **_kwargs):
            assert allowed()
            queries.append(terms)
            if "富士山" in terms:
                return [("https://example.jp/fuji", "富士山",
                         "富士山の標高は3776メートルです。")]
            raise httpx.ConnectError("fixture")

        monkeypatch.setattr(app, "_response", local_reply)
        monkeypatch.setattr(app.router, "generate", local_web)
        monkeypatch.setattr(lookup.browser_web, "discover", discover)
        try:
            # No narrow public shape matches, and nothing is at hand:
            # the question is investigated anyway.
            answer = await app.chat("富士山の高さは？", turn_id="fuji")
            assert "3776" in answer and queries == ["富士山 高さ"]
            # A referential follow-up re-investigates from the public
            # source already obtained, not from the excerpt at hand.
            answer = await app.chat("それはいつ登れる？", turn_id="follow")
            assert queries[-1].startswith("富士山")
            # An implicit investigation that fails falls back to the
            # conversation instead of abandoning the question; only an
            # explicit 調べて reports the failure.
            answer = await app.chat("火星の重力は？", turn_id="mars")
            assert answer == "会話で答えます。"
            # Explicit failure carries its reason and the search
            # terms, never a bare sentence.
            assert await app.chat("火星を調べて", turn_id="mars-explicit") == (
                "公開情報を確認できませんでした（候補のサイトに接続できませんでした）。"
                "検索語は「火星」でした。")
        finally:
            await app.close()
    asyncio.run(run())
