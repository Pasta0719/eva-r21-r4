import asyncio
from datetime import datetime, timedelta
import json

from eva.app import EVA
from eva.daily import Daily
from eva.intelligence.backends import InferenceUnavailable
from eva.research.browser_web import WIBY
from eva.research.jma_dialogue import AREAS_URL, JST, Place, forecast_on

REGIONS = {"130010": {"name": "東京地方", "parent": "130000"}}
AREAS = {
    "class10s": REGIONS,
    "class15s": {"130011": {"parent": "130010"}},
    "class20s": {
        "1312000": {"name": "練馬区", "kana": "ねりまく", "parent": "130011"},
    },
    "offices": {},
}


def _setup(tmp_path, monkeypatch):
    daily = Daily(tmp_path, authorize_public=True,
                  public_providers=["Crossref", "Web"], web_frontend=WIBY)
    app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=daily)
    daily.configure(app)
    outbound = []
    now = datetime.now(JST)
    dates = [(now + timedelta(days=i)).isoformat() for i in range(3)]
    pop_times = [(now.replace(hour=6, minute=0, second=0, microsecond=0)
                  + timedelta(days=1, hours=6 * i)).isoformat()
                 for i in range(2)]

    async def fetch(url, allowed):
        assert allowed()
        outbound.append(url)
        if url == AREAS_URL:
            return json.loads(json.dumps(AREAS))
        return [{"reportDatetime": now.isoformat(), "timeSeries": [
            {"timeDefines": dates, "areas": [{
                "area": {"code": "130010", "name": "東京地方"},
                "weathers": ["晴れ", "くもり 時々 雨", "雨"],
                "winds": ["北の風", "南の風 やや強く", "北の風"],
            }]},
            {"timeDefines": pop_times, "areas": [{
                "area": {"code": "130010", "name": "東京地方"},
                "pops": ["30", "60"],
            }]},
        ]}]

    monkeypatch.setattr(daily.dialogue_forecast, "_json", fetch)
    return app, outbound


def test_weather_answer_is_reasoned_from_forecast(tmp_path, monkeypatch):
    async def run():
        app, outbound = _setup(tmp_path, monkeypatch)
        packets = []

        async def reason(req):
            packet = json.loads(req.messages[-1]["content"])
            packets.append(packet)
            if "雪" in packet["質問"]:
                return "雪は降らない見込みです。明日はくもりで、時々雨が降る予報です。", \
                    "local-fixture"
            if "傘" in packet["質問"]:
                return "傘があった方がいいです。降水確率は60%まで上がります。", \
                    "local-fixture"
            return "明日はくもりがちで、雨の時間もありそうです。", "local-fixture"

        async def local_reply(req):
            return "聞き取れませんでした。もう一度お願いできますか。", "local-fixture"

        monkeypatch.setattr(app.router, "generate", reason)
        monkeypatch.setattr(app, "_response", local_reply)
        try:
            answer = await app.chat("明日の東京の天気を教えて", turn_id="ask")
            assert answer == "明日はくもりがちで、雨の時間もありそうです。"
            # The model receives the obtained forecast, including the
            # precipitation probabilities, not just a template to recite.
            assert packets[-1]["天気"] == "くもり 時々 雨"
            assert packets[-1]["降水確率"] == [
                {"時刻": "6時", "確率": "30%"}, {"時刻": "12時", "確率": "60%"}]
            # A snow question is answered about snow, with a fresh fetch.
            before = len(outbound)
            answer = await app.chat("雪が降らないですか", turn_id="snow")
            assert answer.startswith("雪は降らない見込みです")
            assert len(outbound) > before
            answer = await app.chat("傘は要りますか", turn_id="umbrella")
            assert answer.startswith("傘があった方がいいです")
            # Misheard conversation with no weather marker is not
            # answered by reciting the previous forecast.
            before = len(outbound)
            answer = await app.chat("ニューキーワッフェロナイン", turn_id="noise",
                                    from_microphone=True)
            assert "予報" not in answer
            assert len(outbound) == before
        finally:
            await app.close()
    asyncio.run(run())


def test_weather_fallback_still_answers_the_question(tmp_path, monkeypatch):
    async def run():
        app, _outbound = _setup(tmp_path, monkeypatch)

        async def unavailable(req):
            raise InferenceUnavailable("fixture")

        monkeypatch.setattr(app.router, "generate", unavailable)
        try:
            await app.chat("明日の東京の天気を教えて", turn_id="ask")
            answer = await app.chat("雪が降らないですか", turn_id="snow")
            assert "雪ではなく" in answer and "くもり 時々 雨" in answer
            answer = await app.chat("降水確率は？", turn_id="pops")
            assert "60%" in answer
        finally:
            await app.close()
    asyncio.run(run())


def test_forecast_on_carries_pops_and_winds():
    now = datetime.now(JST)
    tomorrow = now.date() + timedelta(days=1)
    records = [{"reportDatetime": now.isoformat(), "timeSeries": [
        {"timeDefines": [(now + timedelta(days=1)).isoformat()],
         "areas": [{"area": {"code": "130010", "name": "東京地方"},
                    "weathers": ["くもり 時々 雨"],
                    "winds": ["南の風 やや強く"]}]},
        {"timeDefines": [(now.replace(hour=12, minute=0, second=0,
                                      microsecond=0)
                          + timedelta(days=1)).isoformat()],
         "areas": [{"area": {"code": "130010", "name": "東京地方"},
                    "pops": ["60"]}]},
    ]}]
    place = Place("練馬区", "130000", "130010", "東京都")
    forecast = forecast_on(records, place, tomorrow, now)
    assert forecast["weather"] == "くもり 時々 雨"
    assert forecast["pops"] == [{"time": "12時", "value": "60"}]
    assert forecast["winds"] == "南の風 やや強く"
