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
PREFECTURE_KANA = tuple("""
ほっかいどう あおもりけん いわてけん みやぎけん あきたけん やまがたけん ふくしまけん
いばらきけん とちぎけん ぐんまけん さいたまけん ちばけん とうきょうと かながわけん
にいがたけん とやまけん いしかわけん ふくいけん やまなしけん ながのけん ぎふけん しずおかけん あいちけん みえけん
しがけん きょうとふ おおさかふ ひょうごけん ならけん わかやまけん
とっとりけん しまねけん おかやまけん ひろしまけん やまぐちけん とくしまけん かがわけん えひめけん こうちけん
ふくおかけん さがけん ながさきけん くまもとけん おおいたけん みやざきけん かごしまけん おきなわけん
""".split())

# Voice recognition often returns a place name as kana with a long-vowel
# mark, a doubled consonant, or a voicing error (練馬区 -> ネリーマック).
# Normalising both the heard text and the JMA kana reading the same way
# absorbs those differences before any fuzzy comparison.
_KANA_FOLD = str.maketrans({
    **{chr(code): chr(code - 0x60) for code in range(0x30A1, 0x30F7)},
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "ゎ": "わ",
    "が": "か", "ぎ": "き", "ぐ": "く", "げ": "け", "ご": "こ",
    "ざ": "さ", "じ": "し", "ず": "す", "ぜ": "せ", "ぞ": "そ",
    "だ": "た", "ぢ": "ち", "づ": "つ", "で": "て", "ど": "と",
    "ば": "は", "び": "ひ", "ぶ": "ふ", "べ": "へ", "ぼ": "ほ",
    "ぱ": "は", "ぴ": "ひ", "ぷ": "ふ", "ぺ": "へ", "ぽ": "ほ",
    "を": "お", "ゐ": "い", "ゑ": "え",
})


def normalize_kana(text):
    folded = text.translate(_KANA_FOLD)
    return re.sub(r"[ーっ・\s、,]+", "", folded)


def split_prefecture(name):
    """Return (prefecture, rest) when a name starts with a prefecture."""
    text = re.sub(r"[\s、,]+", "", name)
    for prefecture in PREFECTURES:
        for prefix in (prefecture, prefecture[:-1] if prefecture != "北海道" else prefecture):
            if text.startswith(prefix) and len(text) > len(prefix):
                return prefecture, text[len(prefix):].lstrip("の")
    folded = normalize_kana(text)
    best = None
    for prefecture, kana in zip(PREFECTURES, PREFECTURE_KANA):
        short = re.sub(r"(けん|ふ|と)$", "", kana) if kana != "ほっかいどう" else kana
        for prefix in (kana, short):
            folded_prefix = normalize_kana(prefix)
            if folded.startswith(folded_prefix) and len(folded) > len(folded_prefix):
                if best is None or len(folded_prefix) > len(best[1]):
                    best = (prefecture, folded_prefix)
    if best:
        return best[0], folded[len(best[1]):].lstrip("の")
    return None, text


def _distance(left, right, limit):
    if abs(len(left) - len(right)) > limit:
        return limit + 1
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (a != b)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class Place:
    name: str
    office: str
    district: str
    prefecture: str | None = None


class ForecastReader:
    def __init__(self):
        self._areas = None
        self._kana = ()
        self._choices = {}
        self._reader = None

    async def _json(self, url, permitted):
        # Reuse one guarded client across the area table and the
        # forecast so a cold start pays one connection setup, not two.
        # The permission callable is refreshed on every call.
        if self._reader is None:
            self._reader = Reader(permitted)
        self._reader.permitted = permitted
        return json.loads(await self._reader.get(url, {"application/json"}))

    async def warm(self, permitted):
        """Prefetch the area table so the first question is not cold."""
        if self._areas is None:
            self._areas, self._kana, self._choices = _area_tables(
                await self._json(AREAS_URL, permitted))

    async def place(self, name, permitted):
        place, _ambiguous = await self.place_match(name, permitted)
        return place

    async def place_match(self, name, permitted):
        """Resolve a place, distinguishing ambiguity from no match.

        An ambiguous hearing (the same reading in two prefectures) needs
        the owner to narrow it; a fragment that matches nothing at all is
        more likely a misheard word around the question, and the caller
        may fall back to the region already under discussion instead of
        asking again.
        """
        if self._areas is None:
            await self.warm(permitted)
        exact = self._areas.get(re.sub(r"[\s、,]+", "", name))
        if exact is not None:
            return exact, False
        return _place_by_kana_match(self._kana, name)

    async def candidates(self, name, permitted):
        """Same-name places behind an ambiguous hearing, for clarification."""
        if self._areas is None:
            await self.warm(permitted)
        exact = self._choices.get(re.sub(r"[\s、,]+", "", name), set())
        if len(exact) > 1:
            return sorted(exact, key=lambda p: (p.prefecture or "", p.name))
        prefecture, rest = split_prefecture(name)
        heard = normalize_kana(rest)
        limit = 0 if len(heard) <= 3 else 1 if len(heard) <= 6 else 2
        best = {}
        for label, place in self._kana:
            if prefecture and place.prefecture != prefecture:
                continue
            distance = _distance(heard, label, limit)
            if distance <= limit and distance < best.get(place, limit + 1):
                best[place] = distance
        if not best:
            return []
        closest = min(best.values())
        found = {place for place, distance in best.items()
                 if distance == closest}
        return sorted(found, key=lambda p: (p.prefecture or "", p.name))

    async def forecast(self, place, day, instant, permitted):
        if not re.fullmatch(r"[0-9]{6}", place.office):
            raise ValueError("unknown_forecast_office")
        url = FORECAST_URL.format(place.office)
        data = await self._json(url, permitted)
        return forecast_on(data, place, day, instant), url


def _place_by_kana(candidates, name):
    return _place_by_kana_match(candidates, name)[0]


def _place_by_kana_match(candidates, name):
    """Match a kana hearing of a place name, tolerating recognition errors.

    Only a single closest municipality wins: a tie (the same reading in
    two prefectures, say) stays unresolved unless a prefecture was heard,
    and is reported as ambiguous rather than as no match.
    """
    prefecture, rest = split_prefecture(name)
    heard = normalize_kana(rest)
    if not heard or not re.fullmatch(r"[ぁ-ん]+", heard):
        return None, False
    limit = 0 if len(heard) <= 3 else 1 if len(heard) <= 6 else 2
    best = {}
    for label, place in candidates:
        if prefecture and place.prefecture != prefecture:
            continue
        distance = _distance(heard, label, limit)
        if distance <= limit and distance < best.get(place, limit + 1):
            best[place] = distance
    if not best:
        return None, False
    ranked = sorted(best.items(), key=lambda item: item[1])
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None, True
    return ranked[0][0], False


def area_index(data):
    return _area_tables(data)[0]


def _area_tables(data):
    choices = {}
    kana_candidates = []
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
        kana = town.get("kana")
        if isinstance(kana, str) and kana:
            readings = {kana, re.sub(r"(まち|むら|ちょう|そん|く|し)$", "", kana)}
            for reading in readings:
                folded = normalize_kana(reading)
                if folded:
                    kana_candidates.append((folded, place))
                    choices.setdefault(reading, set()).add(place)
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
    return index, tuple(kana_candidates), choices


def forecast_on(data, place, day: date, instant: datetime):
    best = None
    pops = None
    winds = None
    temps = None
    if not isinstance(data, list):
        return None
    # Temperature series are published per observation point, not
    # per forecast district, and the point name rarely equals the
    # municipality asked about: the measured Tokyo payload
    # (2026-12-24) carries districts 東京地方/伊豆諸島北部/
    # 伊豆諸島南部/小笠原諸島 and temperature points 東京/大島/
    # 八丈島/父島 in the same order.  Matching by name alone
    # dropped every temperature for 練馬区.  Pair district and
    # point by their order in the payload, falling back to a
    # name match when the orders cannot be paired.
    district_order = []
    temp_order = []
    for bulletin in data:
        if not isinstance(bulletin, dict):
            continue
        for series in bulletin.get("timeSeries") or []:
            if not isinstance(series, dict):
                continue
            for area in series.get("areas") or []:
                if not isinstance(area, dict) \
                        or not isinstance(area.get("area"), dict):
                    continue
                if "weathers" in area and not district_order:
                    district_order = [
                        row["area"].get("code")
                        for row in series["areas"]
                        if isinstance(row, dict)
                        and isinstance(row.get("area"), dict)]
                if ("temps" in area or "tempsMin" in area) \
                        and not temp_order:
                    temp_order = [
                        row["area"].get("name")
                        for row in series["areas"]
                        if isinstance(row, dict)
                        and isinstance(row.get("area"), dict)]
    temp_point = None
    if place.district in district_order:
        index = district_order.index(place.district)
        if index < len(temp_order):
            temp_point = temp_order[index]
    for bulletin_index, bulletin in enumerate(data):
        # One malformed bulletin/series/area must not kill the
        # whole forecast: skip the broken part, keep the rest.
        if not isinstance(bulletin, dict):
            continue
        try:
            issued = datetime.fromisoformat(
                bulletin["reportDatetime"]).astimezone(JST)
        except (KeyError, TypeError, ValueError):
            continue
        if not -timedelta(hours=2) <= instant - issued <= timedelta(hours=36):
            continue
        for series in bulletin.get("timeSeries") or []:
            if not isinstance(series, dict) \
                    or not isinstance(series.get("timeDefines"), list):
                continue
            for area in series.get("areas") or []:
                if not isinstance(area, dict) \
                        or not isinstance(area.get("area"), dict):
                    continue
                # Temperature series are published per observation point,
                # not per forecast district; accept the point whose name
                # matches the place or its district alongside the district.
                same_district = area["area"].get("code") == place.district
                if not same_district and area["area"].get("name") not in {
                        place.name, place.name.rstrip("市町村区"),
                        temp_point}:
                    continue
                for key in ("weathers", "pops", "winds",
                            "temps", "tempsMin", "tempsMax"):
                    values = area.get(key)
                    if not isinstance(values, list) \
                            or len(values) != len(series["timeDefines"]):
                        continue
                    for when, value in zip(series["timeDefines"], values):
                        try:
                            target = datetime.fromisoformat(
                                when).astimezone(JST)
                        except (TypeError, ValueError):
                            continue
                        if target.date() != day or not isinstance(value, str) \
                                or not value.strip():
                            continue
                        if key in ("temps", "tempsMin", "tempsMax"):
                            if temps is None or issued > temps[0]:
                                temps = (issued, [])
                            if issued == temps[0]:
                                label = {"temps": f"{target.hour}時",
                                         "tempsMin": "最低",
                                         "tempsMax": "最高"}[key]
                                entry = {"time": f"{target.hour}時",
                                         "label": label,
                                         "value": value.strip()}
                                if entry not in temps[1]:
                                    temps[1].append(entry)
                        elif key == "weathers" and same_district:
                            if best is None or issued > best["issued"]:
                                best = {"weather": " ".join(value.split()),
                                        "issued": issued,
                                        "region": str(area["area"].get(
                                            "name") or place.name).strip()}
                        elif key == "winds" and same_district:
                            if winds is None or issued > winds[0]:
                                winds = (issued, " ".join(value.split()))
                        elif same_district:
                            # A precipitation block that has already
                            # ended is not presented as upcoming.
                            if day == instant.astimezone(JST).date() \
                                    and target + timedelta(hours=6) <= instant:
                                continue
                            # As with temperatures: on an
                            # issued-time tie the weekly bulletin's
                            # daily probability must not be appended
                            # to the short-range 6-hour blocks (the
                            # same hour then carries two values).
                            if pops is None or issued > pops[0]:
                                pops = (issued, [], bulletin_index)
                            if issued == pops[0] \
                                    and bulletin_index == pops[2]:
                                entry = {"time": f"{target.hour}時",
                                         "value": value.strip()}
                                if entry not in pops[1]:
                                    pops[1].append(entry)
    if best is None:
        return None
    # The weather text alone cannot answer a question about rain
    # probability or wind; carry those series for the same district and
    # day so the answer can reason from the forecast actually obtained.
    best["pops"] = pops[1] if pops else []
    best["winds"] = winds[1] if winds else ""
    best["temps"] = temps[1] if temps else []
    return best
