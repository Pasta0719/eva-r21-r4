"""Exchange rates from public daily reference data, not from search.

"今のドル円相場は？" asks for a number that changes; a general search
index is the wrong shape for it, and on the real machine the search
step is stopped by a bot check anyway.  Rates therefore come from
public reference data, the same way headlines come from news feeds
and the forecast from the JMA.

Measured on 2026-12-24 from the measurement network:

- Frankfurter (api.frankfurter.dev): free, no key, robots.txt allows
  reading.  ``/v1/latest?base=USD&symbols=JPY`` answered
  ``{"date": "2026-12-23", "rates": {"JPY": 161.76}}``.  The rates are
  daily reference rates (ECB-based in v1), published once per working
  day; they are not intraday trading prices, and the answer says so.
- ExchangeRate-API open endpoint (open.er-api.com): free, no key,
  updated once a day (``time_last_update_utc`` was 2026-12-24
  00:02 UTC when measured), attribution required.  Kept as the
  fallback, with its name carried into the answer and the source.

Fetching goes through the same guarded reader as every other public
page (HTTPS only, DNS pinning, robots and pacing honoured).  Only the
currency pair leaves the machine; no conversation text is sent.
"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from urllib.parse import urlencode, urlsplit
import json
import math
import re

import httpx

from . import browser_web

FRANKFURTER = "https://api.frankfurter.dev/v1/latest"
ER_API = "https://open.er-api.com/v6/latest/"

# Japanese currency names as the owner says them.  豪ドル / カナダドル
# must be tried before ドル so the longer name wins.
CURRENCIES = (
    ("豪ドル", "AUD", "豪ドル"),
    ("カナダドル", "CAD", "カナダドル"),
    ("スイスフラン", "CHF", "スイスフラン"),
    ("ドル", "USD", "ドル"),
    ("ユーロ", "EUR", "ユーロ"),
    ("ポンド", "GBP", "ポンド"),
    ("ウォン", "KRW", "ウォン"),
    ("人民元", "CNY", "人民元"),
    ("元", "CNY", "人民元"),
    ("円", "JPY", "円"),
)
_NAMES = {code: name for _spoken, code, name in CURRENCIES}


def currency_pair(text):
    """(base, quote, label) named in the text, or None.

    Japanese convention names the foreign currency first against the
    yen (ドル円, ユーロ円) whichever order the owner said them in, so
    "円とドルの相場" is still ドル円: 1ドル = 何円.  EUR/USD is quoted
    the market way (1ユーロ = 何ドル).  A bare 為替相場 with no pair
    named is read as ドル円, the pair the owner almost always means,
    and the label says so.
    """
    found = []
    rest = text or ""
    # Words that merely contain a currency name are not a pair:
    # 元気 / 地元 / 円形 / 円満 must not become 人民元 / 円.
    _not_currency = {"元": ("気", "々", "来", "旦"),
                     "円": ("形", "満", "滑", "盤")}
    _not_before = {"元": ("地", "身", "手", "足")}
    for spoken, code, _name in CURRENCIES:
        start = 0
        while True:
            index = rest.find(spoken, start)
            if index < 0:
                break
            after = rest[index + len(spoken):index + len(spoken) + 1]
            before = rest[index - 1:index] if index else ""
            if after in _not_currency.get(spoken, ()) \
                    or before in _not_before.get(spoken, ()):
                start = index + len(spoken)
                continue
            found.append((index, code))
            start = index + len(spoken)
            # Blank the matched span so ドル inside 豪ドル is not
            # counted again as a second currency.
            rest = rest[:index] + "　" * len(spoken) + rest[index + len(spoken):]
            break
    codes = []
    for _index, code in sorted(found):
        if code not in codes:
            codes.append(code)
    if len(codes) >= 2:
        first, second = codes[0], codes[1]
        if "JPY" in (first, second):
            base = second if first == "JPY" else first
            return base, "JPY", f"{_NAMES[base]}円相場"
        if {first, second} == {"EUR", "USD"}:
            return "EUR", "USD", "ユーロドル相場"
        return first, second, f"{_NAMES[first]}{_NAMES[second]}相場"
    if len(codes) == 1 and codes[0] != "JPY":
        base = codes[0]
        return base, "JPY", f"{_NAMES[base]}円相場"
    if "為替" in (text or ""):
        return "USD", "JPY", "ドル円相場"
    if "相場" in (text or ""):
        # A bare 相場 defaults to ドル円 only when no other topic is
        # named: 原油の相場 or トルエンの相場 is not an exchange rate,
        # and answering it as one (silently, under the default) is
        # how the 2026-12-24 13:09 turn lost its interpretation note.
        before = (text or "").split("相場", 1)[0]
        before = re.sub(
            r"今時点|今|現在|今日|きょう|昨日|明日|時点|の|は|が|を|"
            r"について|って|どう|教えて|ほしい|知りたい|調べ|検索|"
            r"あります|ある|いくら|最新|[\s、。！？!?・:：]", "", before)
        if not before:
            return "USD", "JPY", "ドル円相場"
    return None


def _valid_rate(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _rates(data):
    if not isinstance(data, dict):
        raise ValueError("fx_rate_missing")
    rates = data.get("rates")
    if not isinstance(rates, dict):
        raise ValueError("fx_rate_missing")
    return rates


def _check_day(day):
    """A reference rate well past its publication cycle is not current.

    The ECB-based source publishes on working days, so a weekend
    plus back-to-back holidays (Easter, Christmas) legitimately
    leaves the last publication up to five days old.  Beyond that
    the source has stopped updating: the rate is refused as stale
    and the next source is tried.  When every source is stale the
    caller gets no rate at all, with fx_rate_stale recorded for
    each, rather than an old number presented as the latest.
    """
    from datetime import timedelta
    today = datetime.now(timezone(timedelta(hours=9))).date()
    if day > today + timedelta(days=1) \
            or day < today - timedelta(days=5):
        raise ValueError("fx_rate_stale")
    return day


def _check_base(data, field, base):
    """The response must be denominated in the currency asked for.

    A payload whose base is another currency (or that names no
    base at all, so the denomination cannot be verified) carries
    rates for a different pair: reading its JPY figure as
    1ドル = 何円 would state a wrong number with full confidence.
    Refuse it so the next source is tried.
    """
    if not isinstance(data, dict) \
            or str(data.get(field) or "").upper() != base:
        raise ValueError("fx_rate_base_mismatch")


async def _frankfurter(reader, base, quote):
    url = FRANKFURTER + "?" + urlencode({"base": base, "symbols": quote})
    body = await reader.api(url)
    data = json.loads(body)
    rate = _rates(data).get(quote)
    _check_base(data, "base", base)
    day = _check_day(date.fromisoformat(str(data.get("date"))))
    # The measured live payload is {"amount": 1.0, "base": "USD",
    # "date": ..., "rates": {...}}: the rate is per `amount` units
    # of base, so a payload denominated per 100 units must be
    # divided down, not read as the per-unit rate.
    amount = data.get("amount", 1.0) if isinstance(data, dict) else None
    if not _valid_rate(rate) or not _valid_rate(amount):
        raise ValueError("fx_rate_missing")
    rate = rate / amount
    return {
        "base": base, "quote": quote, "rate": float(rate), "date": day,
        "source_name": "Frankfurter（ECBの基準レート）",
        "url": "https://api.frankfurter.dev/",
        "daily": True,
    }


async def _er_api(reader, base, quote):
    body = await reader.api(ER_API + base)
    data = json.loads(body)
    # The measured live payload carries "result": "success"; an
    # error payload must not be read for rates it may still carry.
    if not isinstance(data, dict) or data.get("result") != "success":
        raise ValueError("fx_rate_missing")
    rate = _rates(data).get(quote)
    _check_base(data, "base_code", base)
    stamp = data.get("time_last_update_unix")
    if not _valid_rate(rate) or not isinstance(stamp, (int, float)) \
            or isinstance(stamp, bool):
        raise ValueError("fx_rate_missing")
    moment = datetime.fromtimestamp(stamp, tz=timezone.utc)
    from datetime import timedelta
    # The publication day is named in JST, the owner's day: a
    # 00:02 UTC update is already that morning in Japan, and the
    # UTC date made the rate look a day older than it is.
    day = _check_day(moment.astimezone(
        timezone(timedelta(hours=9))).date())
    return {
        "base": base, "quote": quote, "rate": float(rate),
        "date": day, "moment": moment,
        # Attribution is a condition of the open endpoint.
        "source_name": "ExchangeRate-API",
        "url": "https://www.exchangerate-api.com/",
        "daily": True,
    }


async def rate(base, quote, permitted, *, reader_factory=None,
               on_failure=None):
    """The latest published reference rate, or None with reasons kept.

    Both sources run concurrently and the preferred source
    (Frankfurter) wins when it answers; the fallback is already in
    flight when the preferred one times out, instead of starting
    only then and being killed by the caller's outer budget before
    it can answer (real machine 2026-12-28 self-check: Frankfurter
    timed out at 10s, the fallback never finished inside the 25s
    outer budget, and the FX check fell through to Web search).
    Each source keeps its own budget (robots gate + pacing + GET),
    and failures are reported in source order either way, so the
    caller can say why instead of ending in a bare failure sentence.
    Only the currency pair leaves the machine, to both hosts.
    """
    reader = (reader_factory or browser_web.Reader)(permitted)

    def report(url, code):
        if on_failure is not None:
            on_failure(urlsplit(url).hostname, code)

    async def attempt(fetch, url):
        browser_web.check(permitted)
        try:
            async with asyncio.timeout(12):
                found = await fetch(reader, base, quote)
            browser_web.check(permitted)
            return found, None
        except TimeoutError:
            return None, "TimeoutError"
        except PermissionError:
            raise
        except (httpx.HTTPError, OSError, ValueError, KeyError,
                TypeError, AttributeError, OverflowError) as error:
            # A malformed payload from one source (a list where
            # an object belongs, an absurd timestamp) moves to
            # the fallback instead of crashing the turn.
            return None, browser_web.failure_reason(error)

    sources = ((_frankfurter, FRANKFURTER), (_er_api, ER_API + base))
    tasks = [asyncio.ensure_future(attempt(fetch, url))
             for fetch, url in sources]
    try:
        # Preferred source gets a short grace period to win; a
        # fallback that already answered is not held hostage to a
        # hanging preferred source for its whole budget.
        try:
            results = [await asyncio.wait_for(
                asyncio.shield(tasks[0]), timeout=3)]
        except TimeoutError:
            fallback = await tasks[1]
            if fallback[0] is not None:
                report(sources[0][1], "superseded_by_fallback")
                return fallback[0]
            results = [await tasks[0], fallback]
        if results[0][0] is None and len(results) == 1:
            results.append(await tasks[1])
        for (_fetch, url), (_found, code) in zip(sources, results):
            if code is not None:
                report(url, code)
        for found, _code in results:
            if found is not None:
                return found
        return None
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await reader.http.aclose()
