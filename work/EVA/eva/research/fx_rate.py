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
    for spoken, code, _name in CURRENCIES:
        start = 0
        while True:
            index = rest.find(spoken, start)
            if index < 0:
                break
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


async def _frankfurter(reader, base, quote):
    url = FRANKFURTER + "?" + urlencode({"base": base, "symbols": quote})
    body = await reader.api(url)
    data = json.loads(body)
    rate = (data.get("rates") or {}).get(quote)
    day = date.fromisoformat(str(data.get("date")))
    if not _valid_rate(rate):
        raise ValueError("fx_rate_missing")
    return {
        "base": base, "quote": quote, "rate": float(rate), "date": day,
        "source_name": "Frankfurter（ECBの基準レート）",
        "url": "https://api.frankfurter.dev/",
        "daily": True,
    }


async def _er_api(reader, base, quote):
    body = await reader.api(ER_API + base)
    data = json.loads(body)
    rate = (data.get("rates") or {}).get(quote)
    stamp = data.get("time_last_update_unix")
    if not _valid_rate(rate) or not isinstance(stamp, (int, float)):
        raise ValueError("fx_rate_missing")
    moment = datetime.fromtimestamp(stamp, tz=timezone.utc)
    return {
        "base": base, "quote": quote, "rate": float(rate),
        "date": moment.date(), "moment": moment,
        # Attribution is a condition of the open endpoint.
        "source_name": "ExchangeRate-API",
        "url": "https://www.exchangerate-api.com/",
        "daily": True,
    }


async def rate(base, quote, permitted, *, reader_factory=None,
               on_failure=None):
    """The latest published reference rate, or None with reasons kept.

    Each source gets its own short budget and every failure is
    reported through on_failure(host, code), so the caller can say
    why instead of ending in a bare failure sentence.
    """
    reader = (reader_factory or browser_web.Reader)(permitted)

    def report(url, code):
        if on_failure is not None:
            on_failure(urlsplit(url).hostname, code)

    try:
        for fetch, url in ((_frankfurter, FRANKFURTER),
                           (_er_api, ER_API + base)):
            browser_web.check(permitted)
            try:
                async with asyncio.timeout(10):
                    found = await fetch(reader, base, quote)
                browser_web.check(permitted)
                return found
            except TimeoutError:
                report(url, "TimeoutError")
            except PermissionError:
                raise
            except (httpx.HTTPError, OSError, ValueError, KeyError,
                    TypeError) as error:
                report(url, browser_web.failure_reason(error))
        return None
    finally:
        await reader.http.aclose()
