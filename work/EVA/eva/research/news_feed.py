"""Current headlines from public news feeds.

Headlines, prices and results change by the hour and a general search
index is the wrong shape for them (the old Wiby-only frontend returned
no candidates at all for a Japanese headline request).  News
is therefore read from the feeds publishers provide for feed readers:
for a broad "any news?" request NHK's main feed, Yahoo! News topics
and Google News top (in that order; NHK and Yahoo! were measured on
2026-12-24 to serve real headlines and their robots.txt allows this
reader, while Google's was not measurable from the measurement
network), and Google News keyword search for a topical request.
Fetching goes
through the same guarded reader as every other public page (HTTPS only,
DNS pinning, robots and pacing honoured); only the search terms the
dialogue layer already vetted leave the machine.
"""
from __future__ import annotations

import asyncio
import html
import re
from datetime import timezone, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode, urlsplit
import xml.etree.ElementTree as ET

import httpx

from . import browser_web

GOOGLE_TOP = "https://news.google.com/rss?hl=ja&gl=JP&ceid=JP:ja"
GOOGLE_SEARCH = "https://news.google.com/rss/search?"
NHK_TOP = "https://www.nhk.or.jp/rss/news/cat0.xml"
YAHOO_TOP = "https://news.yahoo.co.jp/rss/topics/top-picks.xml"
JST = timezone(timedelta(hours=9))
_TAG = re.compile(r"<[^>]+>")
_DATE_WORD = re.compile(r"\d+年\d+月\d+日")
# The publisher behind each feed host, for source display.  Only the
# Google keyword feed names a per-item source; NHK and Yahoo! items
# carry no <source>, which is why the transcript showed the headline
# repeated as its own source.
_PUBLISHERS = {
    "www.nhk.or.jp": "NHK",
    "news.web.nhk": "NHK",
    "news.yahoo.co.jp": "Yahoo!ニュース",
    "news.google.com": "Googleニュース",
}


def publisher_name(url, item_source=""):
    """Who published a headline, from its feed/item, never its title."""
    if item_source:
        return item_source
    host = urlsplit(url).hostname or ""
    return _PUBLISHERS.get(host, host)


def _text(element, name):
    child = element.find(name)
    if child is None or child.text is None:
        return ""
    return " ".join(html.unescape(_TAG.sub(" ", child.text)).split())


def parse_feed(markup):
    """RSS 2.0 items as headline dicts; malformed input yields []."""
    try:
        root = ET.fromstring(markup)
    except ET.ParseError:
        return []
    items = []
    for element in root.iter("item"):
        title = _text(element, "title")
        link = _text(element, "link")
        if not title or browser_web.public_url(link) is None:
            continue
        published = None
        raw_date = _text(element, "pubDate")
        if raw_date:
            try:
                published = parsedate_to_datetime(raw_date)
            except (TypeError, ValueError):
                published = None
        if published is not None and published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        items.append({
            "title": title[:250],
            "url": link,
            "description": _text(element, "description")[:600],
            "source": _text(element, "source")[:80],
            "published": published,
        })
    # Newest first; undated items keep feed order after dated ones.
    items.sort(key=lambda row: row["published"] is not None, reverse=True)
    dated = [row for row in items if row["published"] is not None]
    dated.sort(key=lambda row: row["published"], reverse=True)
    return dated + [row for row in items if row["published"] is None]


def _page(item):
    when = ""
    if item["published"] is not None:
        local = item["published"].astimezone(JST)
        when = f"{local.year}年{local.month}月{local.day}日{local.hour}時{local.minute}分"
    detail = item["description"]
    if detail and detail not in item["title"]:
        body = f"{item['title']}。{detail}"
    else:
        body = item["title"]
    credit = "、".join(part for part in (
        item.get("publisher") or item["source"], when) if part)
    if credit:
        body = f"{body}（{credit}）"
    return item["url"], item["title"], body


# Time-of-day / request-shape words that can survive into the terms
# (「お昼のニュースについてまとめて」): they name when / how, never a
# topic, so they must not turn a broad request into a keyword search
# for fragments no headline contains.
_FILLER_WORDS = {
    "ニュース", "見出し", "最新", "情報", "今日", "今", "朝", "お昼",
    "昼", "正午", "午前", "午後", "夕方", "夜", "深夜", "今夜", "昨夜",
    "について", "ついて", "ついてま", "まとめて", "まとめ", "めて",
    "要約", "要約して", "一覧", "見せて", "聞かせて", "面白い",
    "面白そう", "気になる", "何か", "新しい", "出来事", "時点",
}
TOP_FEEDS = [NHK_TOP, YAHOO_TOP, GOOGLE_TOP]


def feed_urls(terms):
    """Feed URLs for vetted current-information search terms.

    A broad request (only ニュース / 見出し and the date) reads the top
    feeds; a topical one searches the news index by keyword, first
    within a recent window and then without it, so a result from
    yesterday or a release from last week is not filtered away.
    """
    words = [word for word in terms.split()
             if not _DATE_WORD.fullmatch(word) and word != "見出し"]
    topic = [word for word in words if word not in _FILLER_WORDS]
    if not topic:
        return list(TOP_FEEDS)
    query = " ".join(words)
    return [
        GOOGLE_SEARCH + urlencode(
            {"q": query + " when:2d", "hl": "ja", "gl": "JP",
             "ceid": "JP:ja"}),
        GOOGLE_SEARCH + urlencode(
            {"q": query, "hl": "ja", "gl": "JP", "ceid": "JP:ja"}),
    ]


async def headlines(terms, permitted, *, reader_factory=None,
                    on_failure=None, limit=6):
    """Headline pages for current-information terms, newest first.

    Returns (pages, items).  Every feed that cannot be read or holds
    nothing is reported through on_failure(host, code) so the caller can
    tell the owner why, instead of a bare failure sentence.
    """
    reader = (reader_factory or browser_web.Reader)(permitted)
    seen_titles = set()
    items = []

    def report(url, code):
        if on_failure is not None:
            on_failure(urlsplit(url).hostname, code)

    async def fetch(url):
        """(one feed's items, failure code or None), failure reported.

        Each feed gets its own time budget: a slow first feed must not
        eat the whole lookup and take the fallback feeds down with it
        (the caller's overall timeout used to cancel everything, so
        even a healthy second feed never answered).
        """
        browser_web.check(permitted)
        try:
            async with asyncio.timeout(10):
                markup = await reader.feed(url)
        except TimeoutError:
            report(url, "TimeoutError")
            return [], "TimeoutError"
        except (httpx.HTTPError, OSError, ValueError) as error:
            code = browser_web.failure_reason(error)
            report(url, code)
            return [], code
        browser_web.check(permitted)
        found = parse_feed(markup or "")
        for item in found:
            item["publisher"] = publisher_name(url, item.get("source", ""))
        if not found:
            report(url, "news_feed_empty")
            return [], "news_feed_empty"
        return found, None

    # A refusal by the publisher (robots, access restriction, human
    # check, timeout) will not be fixed by asking the same publisher
    # again with a wider window; only an empty window is worth the
    # second ask.  Skipping the repeat also leaves time budget for
    # the top-feed fallback below.
    hard_failure = {"web_robots_disallowed", "web_access_restricted",
                    "web_challenge", "web_login_required",
                    "web_robots_pacing", "web_robots_pacing_over_budget",
                    "TimeoutError"}

    async def collect(urls):
        hosts = [urlsplit(url).hostname for url in urls]
        if len(set(hosts)) == len(hosts):
            # Distinct publishers: race them and take the first feed
            # that actually holds headlines.  Sequential fallbacks
            # meant one slow or pacing-bound publisher could starve
            # the rest inside the caller's timeout.
            found_items = []
            pending = {asyncio.ensure_future(fetch(url)): url
                       for url in urls}
            try:
                while pending and not found_items:
                    done, _ = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        pending.pop(task)
                        found, _code = task.result()
                        if found and not found_items:
                            found_items = found
            finally:
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending,
                                         return_exceptions=True)
            return found_items
        # Same publisher (keyword search windows): sequential, so
        # its pacing is honoured between requests.
        for url in urls:
            found, code = await fetch(url)
            if found or code in hard_failure:
                return found
        return []

    try:
        urls = feed_urls(terms)
        items = await collect(urls)
        if not items and urls != TOP_FEEDS:
            # The keyword index refused or held nothing: that must
            # not end the headline route.  The top feeds may still
            # carry the topic (the caller filters by relevance), and
            # for a request whose topic words were only request
            # shape they are the answer outright.
            items = await collect(list(TOP_FEEDS))
    finally:
        await reader.http.aclose()
    deduped = []
    for item in items:
        key = re.sub(r"\W+", "", item["title"].casefold())
        if key in seen_titles:
            continue
        seen_titles.add(key)
        deduped.append(item)
    items = deduped[:limit]
    return [_page(item) for item in items], items
