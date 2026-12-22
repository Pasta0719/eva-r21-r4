"""Read and match the public JMA forecast by forecast district and JST date."""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import re

from .browser_web import Reader

JST = timezone(timedelta(hours=9))
ROOT = "https://www.jma.go.jp/bosai"
AREAS_URL = ROOT + "/common/const/area.json"
FORECAST_URL = ROOT + "/forecast/data/forecast/{}.json"
# The first two digits of a JMA municipality code give its JIS prefecture.
# Forecast office names are not prefecture names in areas with several offices.
PREFECTURES = tuple("""
北海道 青森県 岩手県 宮城県 秋田県 山形県 福島県
茨城県 栃木県 群馬県 埼玉県 千葉県 東京都 神奈川県
新潟県 富山県 石川県 福井県 山梨県 長野県 岐阜県 静岡県 愛知県 三重県
滋賀県 京都府 大阪府 兵庫県 奈良県 和歌山県
鳥取県 島根県 岡山県 広島県 山口県 徳島県 香川県 愛媛県 高知県
福岡県 佐賀県 長崎県 熊本県 大分県 宮崎県 鹿児島県 沖縄県
""".split())


@dataclass(frozen=True)
class Place:
    name: str
    office: str
    district: str
    prefecture: str | None = None


class ForecastReader:
    def __init__(self):
        self._areas = None

    async def _json(self, url, permitted):
        reader = Reader(permitted)
        try:
            result = await reader.get(url, {"application/json"})
            return json.loads(result)
        finally:
            await reader.http.aclose()

    async def place(self, name, permitted):
        if self._areas is None:
            self._areas = area_index(await self._json(AREAS_URL, permitted))
        return self._areas.get(re.sub(r"[\s、,]+", "", name))

    async def forecast(self, place, day, instant, permitted):
        if not re.fullmatch(r"[0-9]{6}", place.office):
            raise ValueError("unknown_forecast_office")
        url = FORECAST_URL.format(place.office)
        data = await self._json(url, permitted)
        return forecast_on(data, place, day, instant), url


def area_index(data):
    choices = {}
    regions = data["class10s"]
    for district, row in regions.items():
        place = Place(row["name"], row["parent"], district)
        choices.setdefault(place.name, set()).add(place)
    for code, town in data["class20s"].items():
        subdivision = data["class15s"].get(town.get("parent"), {})
        district = subdivision.get("parent")
        region = regions.get(district)
        if not region or not town.get("name"):
            continue
        name = town["name"]
        number = int(code[:2]) if re.fullmatch(r"\d{7}", code) else 0
        prefecture = PREFECTURES[number-1] if 0 < number <= len(PREFECTURES) else None
        place = Place(name, region["parent"], district, prefecture)
        for label in {name, name[:-1] if name[-1] in "市町村区" else name}:
            if label:
                choices.setdefault(label, set()).add(place)
                if prefecture:
                    prefixes = {prefecture, prefecture[:-1]} if prefecture != "北海道" else {prefecture}
                    for prefix in prefixes:
                        for key in (prefix + label, prefix + "の" + label):
                            choices.setdefault(key, set()).add(place)
    # An ambiguous alias never chooses a municipality by order of appearance.
    index = {name: next(iter(places)) for name, places in choices.items() if len(places) == 1}
    for office, row in data["offices"].items():
        districts = [key for key in row.get("children", ()) if key in regions]
        if len(districts) == 1:
            index.setdefault(row["name"], Place(row["name"], office, districts[0]))
    # The JMA's Tokyo short-range publication separates the mainland and islands.
    if "130010" in regions:
        region = Place(regions["130010"]["name"], "130000", "130010")
        index.update({"東京": region, "東京都": region})
    return index


def forecast_on(data, place, day: date, instant: datetime):
    best = None
    for bulletin in data:
        issued = datetime.fromisoformat(bulletin["reportDatetime"]).astimezone(JST)
        if not -timedelta(hours=2) <= instant - issued <= timedelta(hours=36):
            continue
        for series in bulletin["timeSeries"]:
            for area in series["areas"]:
                if area["area"]["code"] != place.district:
                    continue
                values = area.get("weathers")
                if not isinstance(values, list) or len(values) != len(series["timeDefines"]):
                    continue
                for when, value in zip(series["timeDefines"], values):
                    target = datetime.fromisoformat(when).astimezone(JST).date()
                    if target != day or not isinstance(value, str) or not value.strip():
                        continue
                    if best is None or issued > best["issued"]:
                        best = {"weather": " ".join(value.split()), "issued": issued,
                                "region": area["area"]["name"].strip()}
    return best
