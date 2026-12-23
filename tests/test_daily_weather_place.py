import asyncio
from datetime import datetime, timedelta
import json

from eva.app import EVA
from eva.daily import Daily
from eva.research.browser_web import WIBY
from eva.research.jma_dialogue import AREAS_URL, FORECAST_URL, JST


REGIONS = {
    "130010":{"name":"東京地方","parent":"130000"},
    "110010":{"name":"南部","parent":"110000"},
    "340010":{"name":"南部","parent":"340000"},
    "290010":{"name":"北部","parent":"290000"},
}
AREAS = {
    "class10s":REGIONS,
    "class15s":{code[:-1]+"1":{"parent":code} for code in REGIONS},
    "class20s":{
        "1312000":{"name":"練馬区","kana":"ねりまく","parent":"130011"},
        "1311900":{"name":"板橋区","kana":"いたばしく","parent":"130011"},
        "1320600":{"name":"府中市","kana":"ふちゅうし","parent":"130011"},
        "1120300":{"name":"川口市","kana":"かわぐちし","parent":"110011"},
        "3420800":{"name":"府中市","kana":"ふちゅうし","parent":"340011"},
        "2940200":{"name":"明日香村","kana":"あすかむら","parent":"290011"},
    },
    "offices":{},
}


def test_forecast_place_from_voice_through_normal_replies(tmp_path, monkeypatch):
    async def run():
        daily = Daily(tmp_path,authorize_public=True,public_providers=["Crossref","Web"],web_frontend=WIBY)
        app = EVA(tmp_path/"eva.db",tmp_path/"experiments",daily=daily)
        daily.configure(app)
        outbound = []
        forecast_areas = {row["parent"]:key for key,row in REGIONS.items()}
        now = datetime.now(JST)
        dates = [(now+timedelta(days=i)).isoformat() for i in range(3)]
        tomorrow = (now.date()+timedelta(days=1)).isoformat()
        day_after = (now.date()+timedelta(days=2)).isoformat()

        async def fetch(url, allowed):
            assert allowed()
            outbound.append(url)
            if url == AREAS_URL:
                return json.loads(json.dumps(AREAS))
            office = url.rsplit("/",1)[-1].split(".")[0]
            district = forecast_areas[office]
            return [{"reportDatetime":now.isoformat(),"timeSeries":[{
                "timeDefines":dates,"areas":[{
                    "area":{"code":district,"name":REGIONS[district]["name"]},
                    "weathers":["晴れ","くもり","雨"],
                }],
            }]}]

        async def should_not_infer(*args,**kwargs):
            raise AssertionError("Weather should use the matched forecast or ask for clarification")

        monkeypatch.setattr(daily.dialogue_forecast,"_json",fetch)
        monkeypatch.setattr(app,"_response",should_not_infer)

        async def say(text, turn):
            async def recognition(*, conversation):
                assert conversation
                return text
            monkeypatch.setattr(app.perception,"voice_input",recognition)
            answer = await app.voice_chat(turn_id=turn)
            incoming = app.store.get("episodes",turn)
            assert incoming["text"]==text and incoming["provenance"]["voice_transcribed"]
            records = [r for _,r in app.store.rows("episodes",80,kind="assistant")
                       if r["provenance"].get("conversation_event")==turn]
            assert len(records)==1
            return answer,records[0]["provenance"].get("dialogue_web_sources",[])

        async def check(text, turn, office, prefecture, name, date=tomorrow):
            answer,sources = await say(text,turn)
            assert "予報です" in answer and len(sources)==1
            [source] = sources
            assert (source["url"],source["prefecture"],source["location"],source["forecast_date"]) == (
                FORECAST_URL.format(office),prefecture,name,date)

        async def clarify(text, turn):
            before = len(outbound)
            answer,sources = await say(text,turn)
            assert "どこ" in answer or "どの地域" in answer or "分かりませんでした" in answer
            assert not sources
            assert not any("/data/forecast/" in url for url in outbound[before:])

        def clear_focus():
            app.store.put("operational","dialogue-weather",{})

        try:
            await check("明日の天気を教えて東京都練馬区で検索","suffix","130000","東京都","練馬区")
            await check("東京都練馬区の明日の天気は？","prefix","130000","東京都","練馬区")
            clear_focus()
            await clarify("明日の天気は？","ask")
            await check("東京都練馬区","answer","130000","東京都","練馬区")
            await check("じゃあ明後日は？","carry","130000","東京都","練馬区",day_after)
            await check("埼玉県の川口市の明日の天気を教えて","different","110000","埼玉県","川口市")
            await clarify("府中市の明日の天気は？","ambiguous")
            await check("広島県、府中市です。","disambiguated","340000","広島県","府中市")
            await check("明日の天気は東京都府中市で調べて","homonym","130000","東京都","府中市")
            await clarify("埼玉県練馬区の明日の天気は？","wrong-pair")
            await clarify("東京都練馬区と埼玉県川口市の明日の天気は？","different-cities")
            await clarify("東京都練馬区の明日の天気を教えて埼玉県川口市で検索","both-sides")
            await check("東京都練馬区の明日の天気を教えて練馬区で検索","same","130000","東京都","練馬区")
            await check("奈良県明日香村の明日の天気を教えて","relative-in-name","290000","奈良県","明日香村")
            # Voice recognition returned 練馬区 as ネリーマック on the real
            # machine and EVA kept asking for the region. The kana reading
            # must absorb the long-vowel mark and doubled consonant.
            clear_focus()
            await clarify("明日の天気を教えてほしい","ask-again")
            await check("東京都ネリーマックです","misheard-nerima","130000","東京都","練馬区")
            clear_focus()
            await clarify("明日の天気は？","ask-kana")
            await check("ねりまくです","hiragana-answer","130000","東京都","練馬区")
            # A prefecture heard in an unresolved reply narrows the next
            # one: フチュウシ alone is ambiguous, after 広島県 it is not.
            clear_focus()
            await clarify("明日の天気は？","ask-prefecture")
            await clarify("広島県ノックです","unresolved-prefecture")
            await check("フチュウシです","prefecture-carried","340000","広島県","府中市")
            await clarify("フチュウシの明日の天気は？","kana-ambiguous")
            # Text continuations keep the region and the obtained forecast:
            # a rain question with no place, referring back to the forecast,
            # an unrelated turn in between, then the same region another
            # day, and finally naming only a new region.
            clear_focus()
            answer = await app.chat("東京都練馬区の明日の天気は？",turn_id="text-ask")
            assert "練馬区" in answer and "予報です" in answer
            answer = await app.chat("明日は雨が降りますか？",turn_id="text-rain")
            assert "練馬区" in answer and "予報です" in answer
            before = len(outbound)
            answer = await app.chat("さっきの予報はどうだった？",turn_id="text-recall")
            assert "さっき確認した予報" in answer and "練馬区" in answer
            assert len(outbound) == before
            async def local_reply(*args,**kwargs):
                return "そうですね。", "local-fixture"
            monkeypatch.setattr(app,"_response",local_reply)
            assert await app.chat("こんにちは。",turn_id="text-unrelated") == "そうですね。"
            monkeypatch.setattr(app,"_response",should_not_infer)
            answer = await app.chat("その地域の明後日は？",turn_id="text-context")
            assert "練馬区" in answer and "予報です" in answer
            answer = await app.chat("板橋区は？",turn_id="text-place-only")
            assert "板橋区" in answer and "予報です" in answer
            assert outbound.count(AREAS_URL)==1
        finally:
            await app.close()
    asyncio.run(run())
