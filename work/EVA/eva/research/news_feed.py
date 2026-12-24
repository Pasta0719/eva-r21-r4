"""Current headlines from public news feeds.

The general Web frontend (Wiby by default) indexes small personal sites;
Japanese news headlines, prices and results are simply not in that index,
so a headline request searched there returns no candidates at all.  News
is therefore read from the feeds publishers provide for feed readers:
Google News (top and keyword search, Japanese edition) and, for a broad
"any news?" request, NHK's main feed as a second source.  Fetching goes
through the same guarded reader as every other public page (HTTPS only,
DNS pinning, robots and pacing honoured); only the search terms the
dialogue layer already vetted leave the machine.
"""
from __future__ import annotations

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
JST = timezone(timedelta(hours=9))
_TAG = re.compile(r"<[^>]+>")
_DATE_WORD = re.compile(r"\d+年\d+月\d+日")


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
    credit = "、".join(part for part in (item["source"], when) if part)
    if credit:
        body = f"{body}（{credit}）"
    return item["url"], item["title"], body


def feed_urls(terms):
    """Feed URLs for vetted current-information search terms.

    A broad request (only ニュース / 見出し and the date) reads the top
    feeds; a topical one searches the news index by keyword, first
    within a recent window and then without it, so a result from
    yesterday or a release from last week is not filtered away.
    """
    words = [word for word in terms.split()
             if not _DATE_WORD.fullmatch(word) and word != "見出し"]
    if not words or words == ["ニュース"]:
        return [GOOGLE_TOP, NHK_TOP]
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
    try:
        for url in feed_urls(terms):
            browser_web.check(permitted)
            try:
                markup = await reader.feed(url)
            except (httpx.HTTPError, OSError, ValueError) as error:
                if on_failure is not None:
                    on_failure(urlsplit(url).hostname,
                               browser_web.failure_reason(error))
                continue
            browser_web.check(permitted)
            found = parse_feed(markup or "")
            if not found:
                if on_failure is not None:
                    on_failure(urlsplit(url).hostname, "news_feed_empty")
                continue
            for item in found:
                key = re.sub(r"\W+", "", item["title"].casefold())
                if key in seen_titles:
                    continue
                seen_titles.add(key)
                items.append(item)
            # One feed with headlines is enough; the next URL is a
            # fallback for an empty or unreadable first feed, not a
            # reason to keep fetching.
            break
    finally:
        await reader.http.aclose()
    items = items[:limit]
    return [_page(item) for item in items], items
