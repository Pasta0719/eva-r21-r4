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
from datetime import datetime, timezone, timedelta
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
# A top feed is read as "the headlines now", so its items must be
# datable and recent: a cached feed serving three-day-old items, an
# undated item, or one dated in the future is not current news and
# must not be presented as いまの見出し.  Two days still covers a
# quiet weekend feed; the one-hour future allowance absorbs clock
# skew between publisher and this machine.  A topical keyword
# search may legitimately surface an older article (its date
# travels with it), so only the future bound applies there.
BROAD_MAX_AGE = timedelta(hours=48)
FUTURE_TOLERANCE = timedelta(hours=1)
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


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _child(element, *names):
    for child in element:
        if _local(child.tag) in names:
            return child
    return None


def _text(element, *names):
    child = _child(element, *names)
    if child is None:
        return ""
    text = "".join(child.itertext())
    return " ".join(html.unescape(_TAG.sub(" ", text)).split())


def _item_link(element):
    """The article URL: link text, Atom href, or a permalink guid.

    Plain HTTP article links are kept (official/local publishers
    still use them); the host shape rules match the Edge candidate
    rules, so credentials, ports and private suffixes stay out.
    """
    candidates = []
    for child in element:
        name = _local(child.tag)
        if name == "link":
            href = (child.get("href") or "").strip()
            rel = (child.get("rel") or "alternate").strip()
            if href and rel in ("alternate", ""):
                candidates.append(href)
            elif child.text and child.text.strip():
                candidates.append(child.text.strip())
        elif name in ("guid", "id") and child.text:
            # isPermaLink="false" guids are identifiers, not links
            # (Yahoo!'s points at the comments page).
            if child.get("isPermaLink", "true").lower() != "false":
                candidates.append(child.text.strip())
    for link in candidates:
        if browser_web.public_url(link) is not None:
            return link
        parsed = urlsplit(link)
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "http" and parsed.netloc.lower() == host \
                and "." in host and host.rsplit(".", 1)[-1].isalpha() \
                and not host.endswith(browser_web.DENIED_SUFFIXES) \
                and link.isascii() and "\\" not in link:
            return link
    return ""


def _published(element):
    raw = _text(element, "pubDate", "published", "updated", "date")
    if not raw:
        return None
    try:
        moment = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        moment = None
    if moment is None:
        try:
            from datetime import datetime
            moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


def parse_feed(markup):
    """RSS 2.0 / Atom items as headline dicts; malformed yields [].

    Namespaced elements (Atom, Dublin Core dates) are matched by
    local name: a feed that answers in Atom instead of RSS used to
    parse as empty and the headline route reported no headlines.
    """
    try:
        root = ET.fromstring(markup)
    except (ET.ParseError, TypeError, ValueError):
        return []
    items = []
    for element in root.iter():
        if _local(element.tag) not in ("item", "entry"):
            continue
        title = _text(element, "title")
        link = _item_link(element)
        if not title or not link:
            continue
        source = _text(element, "source")
        if not source:
            source_el = _child(element, "source")
            if source_el is not None:
                source = _text(source_el, "title", "name")
        items.append({
            "title": title[:250],
            "url": link,
            "description": _text(
                element, "description", "summary", "content")[:600],
            "source": source[:80],
            "published": _published(element),
        })
    # Newest first; undated items keep feed order after dated ones.
    items.sort(key=lambda row: row["published"] is not None, reverse=True)
    dated = [row for row in items if row["published"] is not None]
    dated.sort(key=lambda row: row["published"], reverse=True)
    return dated + [row for row in items if row["published"] is None]


def fresh_items(items, now, *, broad):
    """Drop items that cannot honestly be called current headlines.

    Future-dated items are dropped on every route.  On the broad
    (top-feed) route undated and over-age items are dropped too;
    a topical search keeps older and undated items, whose dates
    (or lack of one) travel with them into the answer.
    """
    kept = []
    for item in items:
        published = item.get("published")
        if published is not None \
                and published > now + FUTURE_TOLERANCE:
            continue
        if broad and (published is None
                      or published < now - BROAD_MAX_AGE):
            continue
        kept.append(item)
    return kept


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

# Category feeds measured live on 2026-12-24 (NHK cat7 sports and
# Yahoo! topics/sports both answered with dated headlines in the
# same item shape as their top feeds).  A topical request whose
# topic is a category ("野球のニュース") used to depend entirely on
# the Google keyword feed; when that publisher refuses automated
# fetching, the top-feed fallback rarely contains the topic and
# the relevance filter then drops everything.  Category feeds are
# the publishers' own topical headline lists, so they are read
# alongside the keyword search, and items carry their category so
# the caller can tell a sports headline from an unrelated one
# even when the headline never says 野球.
_CATEGORY_FEEDS = {
    "sports": ("https://www.nhk.or.jp/rss/news/cat7.xml",
               "https://news.yahoo.co.jp/rss/topics/sports.xml"),
    "business": ("https://www.nhk.or.jp/rss/news/cat5.xml",
                 "https://news.yahoo.co.jp/rss/topics/business.xml"),
    "politics": ("https://www.nhk.or.jp/rss/news/cat4.xml",),
    "world": ("https://www.nhk.or.jp/rss/news/cat6.xml",
              "https://news.yahoo.co.jp/rss/topics/world.xml"),
    "domestic": ("https://www.nhk.or.jp/rss/news/cat1.xml",
                 "https://news.yahoo.co.jp/rss/topics/domestic.xml"),
    "science": ("https://www.nhk.or.jp/rss/news/cat3.xml",
                "https://news.yahoo.co.jp/rss/topics/science.xml"),
    "entertainment": (
        "https://www.nhk.or.jp/rss/news/cat2.xml",
        "https://news.yahoo.co.jp/rss/topics/entertainment.xml"),
    "it": ("https://news.yahoo.co.jp/rss/topics/it.xml",),
}
_CATEGORY_WORDS = {
    "sports": ("スポーツ", "野球", "サッカー", "プロ野球", "大相撲",
               "相撲", "ゴルフ", "テニス", "バスケ", "五輪",
               "オリンピック", "競馬", "ボクシング", "柔道",
               "フィギュア", "ラグビー", "バレー", "卓球", "水泳",
               "陸上", "マラソン", "駅伝", "高校野球"),
    "business": ("経済", "株価", "株式", "日経", "企業", "決算",
                 "市場", "景気", "物価", "賃金"),
    "politics": ("政治", "国会", "選挙", "内閣", "首相", "政党",
                 "法案", "大臣"),
    "world": ("国際", "海外", "世界", "外交", "戦争", "米国",
              "アメリカ", "中国", "韓国", "ロシア", "ウクライナ"),
    "domestic": ("社会", "事件", "事故", "裁判", "警察", "災害",
                 "地震", "火事"),
    "science": ("科学", "医療", "宇宙", "研究", "気候", "環境",
                "感染症", "ワクチン"),
    "entertainment": ("エンタメ", "芸能", "映画", "音楽", "ドラマ",
                      "アニメ", "文化", "テレビ"),
    "it": ("IT", "テクノロジー", "AI", "人工知能", "スマホ",
           "インターネット", "半導体"),
}
_FEED_CATEGORY = {url: category
                  for category, urls in _CATEGORY_FEEDS.items()
                  for url in urls}


# Words that name the category itself rather than a topic inside
# it: スポーツのニュース asks for the pool, 野球のニュース asks
# for a topic the pool must be narrowed to.
_CATEGORY_LABELS = {
    "sports": ("スポーツ",),
    "business": ("経済", "ビジネス"),
    "politics": ("政治",),
    "world": ("国際", "世界", "海外"),
    "domestic": ("社会", "国内"),
    "science": ("科学",),
    "entertainment": ("エンタメ", "芸能", "文化"),
    "it": ("IT", "テクノロジー"),
}


def is_category_label(word, category):
    """Whether *word* names *category* itself, not a topic in it."""
    return word in _CATEGORY_LABELS.get(category, ())


_TOPIC_GENERIC_BIGRAMS = {
    "今日", "明日", "昨日", "今年", "日本", "発表", "最新", "情報",
    "午前", "午後", "記者", "会見", "速報", "話題",
}
_TOPIC_CONTENT_RUN = re.compile(r"[一-龯々]{2,}|[ァ-ヶー]{2,}|[A-Za-z0-9]{2,}")


def topic_words(terms):
    """The asked topic inside news terms, or [] for a broad request.

    Request-shape words （ニュース / 見出し / the date) are not a
    topic, and neither is a word naming the category itself
    （スポーツのニュース asks for the sports pool).
    """
    words = [word for word in (terms or "").split()
             if not _DATE_WORD.fullmatch(word)
             and word not in _FILLER_WORDS and word != "見出し"]
    category = category_for_terms(terms)
    if category is not None and words and all(
            is_category_label(word, category) for word in words):
        return []
    return words


def topic_items(items, terms):
    """Items actually about the asked topic, with the basis recorded.

    A category feed is only a candidate pool: a wrestling headline
    from the sports pool is not baseball news.  An item is on-topic
    when its title or description names the topic （プロ野球の巨人は…
    -- the headline itself need not say 野球), or when it shares a
    distinctive piece with such a seed item, so related words
    （巨人, 阪神…) are widened from the headlines actually read
    instead of a fixed list.  With no seed there is no evidence any
    pool item is about the topic, so none is returned.  Each kept
    item carries ``topic_basis`` so the caller can record *why* it
    counted as on-topic instead of re-deriving it from wording.
    """
    words = topic_words(terms)
    rows = list(items or ())
    if not words:
        for row in rows:
            row.setdefault("topic_basis", "broad_request")
        return rows

    def haystack(row):
        return f"{row.get('title') or ''} {row.get('description') or ''}"

    seeds = [row for row in rows
             if any(word in haystack(row) for word in words)]
    if not seeds:
        return []
    related = set()
    for row in seeds:
        for run in _TOPIC_CONTENT_RUN.findall(str(row.get("title") or "")):
            for index in range(len(run) - 1):
                bigram = run[index:index + 2]
                if bigram not in _TOPIC_GENERIC_BIGRAMS and not any(
                        bigram in word for word in words):
                    related.add(bigram)
    kept = []
    for row in rows:
        if row in seeds:
            row["topic_basis"] = (
                "title_names_topic"
                if any(word in str(row.get("title") or "")
                       for word in words)
                else "description_names_topic")
            kept.append(row)
        elif any(bigram in haystack(row) for bigram in related):
            row["topic_basis"] = "related_to_seed_headline"
            kept.append(row)
    return kept


def category_for_terms(terms):
    """The news category a topical request names, or None."""
    words = [word for word in (terms or "").split()
             if not _DATE_WORD.fullmatch(word)
             and word not in _FILLER_WORDS and word != "見出し"]
    for word in words:
        for category, names in _CATEGORY_WORDS.items():
            if word in names:
                return category
    return None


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
    # The keyword query is the topic alone: ニュース / 見出し in it
    # only narrows the index to headlines containing those words.
    query = " ".join(topic)
    urls = []
    category = category_for_terms(terms)
    if category is not None:
        urls.extend(_CATEGORY_FEEDS[category])
    urls.extend([
        GOOGLE_SEARCH + urlencode(
            {"q": query + " when:2d", "hl": "ja", "gl": "JP",
             "ceid": "JP:ja"}),
        GOOGLE_SEARCH + urlencode(
            {"q": query, "hl": "ja", "gl": "JP", "ceid": "JP:ja"}),
    ])
    return urls


async def headlines(terms, permitted, *, reader_factory=None,
                    on_failure=None, limit=6, now=None):
    """Headline pages for current-information terms, newest first.

    Returns (pages, items).  Every feed that cannot be read or holds
    nothing is reported through on_failure(host, code) so the caller can
    tell the owner why, instead of a bare failure sentence.  A feed
    whose items are all too old, undated (broad route) or
    future-dated is reported as news_feed_stale, so a broad request
    that ends with nothing still says why.
    """
    now = now or datetime.now(timezone.utc)
    reader = (reader_factory or browser_web.Reader)(permitted)
    seen_titles = set()
    items = []
    # One overall budget inside the caller's: keyword windows plus
    # the top-feed fallback used to add up past it, so the caller
    # cancelled everything and even obtained headlines were lost.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 20

    def report(url, code):
        if on_failure is not None:
            on_failure(urlsplit(url).hostname, code)

    async def fetch(url, broad):
        """(one feed's items, failure code or None), failure reported.

        Each feed gets its own time budget: a slow first feed must not
        eat the whole lookup and take the fallback feeds down with it
        (the caller's overall timeout used to cancel everything, so
        even a healthy second feed never answered).
        """
        browser_web.check(permitted)
        remaining = deadline - loop.time()
        if remaining < 1:
            report(url, "TimeoutError")
            return [], "TimeoutError"
        try:
            async with asyncio.timeout(min(8, remaining)):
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
            if url in _FEED_CATEGORY:
                item["category"] = _FEED_CATEGORY[url]
        if not found:
            report(url, "news_feed_empty")
            return [], "news_feed_empty"
        # A category feed is a "headlines now" pool like a top feed,
        # even when it is read for a topical request: an undated or
        # days-old category item cannot be presented as current
        # news.  Only the keyword search may surface an older
        # article, whose date then travels with it.
        fresh = fresh_items(
            found, now,
            broad=broad or url in TOP_FEEDS or url in _FEED_CATEGORY)
        if not fresh:
            # Items arrived but none can be called current; saying
            # so (instead of presenting them, or a bare empty) is
            # what lets the caller name the reason and, on the
            # keyword route, widen the window.
            report(url, "news_feed_stale")
            return [], "news_feed_stale"
        return fresh, None

    # A refusal by the publisher (robots, access restriction, human
    # check, timeout) will not be fixed by asking the same publisher
    # again with a wider window; only an empty window is worth the
    # second ask.  Skipping the repeat also leaves time budget for
    # the top-feed fallback below.
    hard_failure = {"web_robots_disallowed", "web_access_restricted",
                    "web_rate_limited",
                    "web_challenge", "web_login_required",
                    "web_robots_pacing", "web_robots_pacing_over_budget",
                    "TimeoutError"}

    async def collect(urls, broad):
        # Group by publisher: distinct publishers race, while one
        # publisher's windows (keyword search when:2d, then without)
        # stay sequential so its pacing is honoured and a refusal
        # is not asked twice.  A topical request now mixes category
        # feeds with the keyword windows; treating the whole list
        # as one publisher's sequence made the first success end
        # the lookup and a slow first feed eat the budget.
        groups = {}
        for url in urls:
            groups.setdefault(urlsplit(url).hostname, []).append(url)

        async def fetch_group(group_urls):
            for url in group_urls:
                found, code = await fetch(url, broad)
                if found or code in hard_failure:
                    return found
            return []

        if len(groups) > 1:
            # Distinct publishers: race them, then merge whatever
            # else lands within a short grace.  Taking only the
            # first feed meant a fast-but-irrelevant publisher
            # discarded the relevant headlines another publisher
            # was about to return; waiting for every feed meant one
            # slow publisher starved the answer.
            found_items = []
            pending = {asyncio.ensure_future(fetch_group(group)): group
                       for group in groups.values()}
            grace_until = None
            try:
                while pending:
                    wait = None
                    if grace_until is not None:
                        wait = max(0.0, grace_until - loop.time())
                        if wait == 0:
                            break
                    done, _ = await asyncio.wait(
                        pending, timeout=wait,
                        return_when=asyncio.FIRST_COMPLETED)
                    if not done:
                        break
                    for task in done:
                        pending.pop(task)
                        found = task.result()
                        if found:
                            found_items.extend(found)
                            if grace_until is None:
                                grace_until = loop.time() + 2
            finally:
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending,
                                         return_exceptions=True)
            # Newest first across publishers; undated last.
            dated = [row for row in found_items
                     if row["published"] is not None]
            dated.sort(key=lambda row: row["published"], reverse=True)
            return dated + [row for row in found_items
                            if row["published"] is None]
        # Same publisher (keyword search windows): sequential, so
        # its pacing is honoured between requests.
        for url in urls:
            found, code = await fetch(url, broad)
            if found or code in hard_failure:
                return found
        return []

    try:
        urls = feed_urls(terms)
        # Top-feed items are presented as the headlines now, so the
        # broad freshness bound applies to them even when they are
        # the fallback for a topical request; keyword results may
        # be older articles with their dates attached.
        items = await collect(urls, broad=urls == TOP_FEEDS)
        if not items and urls != TOP_FEEDS:
            # The keyword index refused or held nothing: that must
            # not end the headline route.  The top feeds may still
            # carry the topic (the caller filters by relevance), and
            # for a request whose topic words were only request
            # shape they are the answer outright.
            items = await collect(list(TOP_FEEDS), broad=True)
    finally:
        await reader.http.aclose()
    # Narrow the category pool to the asked topic *before* the
    # count is cut: cutting first let off-topic pool headlines
    # （レスリング from the sports feed) fill the limit and push the
    # baseball headlines out, after which the caller could only
    # drop everything.  Keyword/top-feed items are kept for the
    # caller's own relevance judgement, but on-topic items lead so
    # the limit never cuts the topic for the pool.
    if topic_words(terms):
        category_items = [item for item in items if item.get("category")]
        if category_items:
            narrowed = topic_items(category_items, terms)
            items = narrowed + [item for item in items
                                if not item.get("category")]
        matched = topic_items(items, terms)
        if matched:
            matched_ids = {id(item) for item in matched}
            items = matched + [item for item in items
                               if id(item) not in matched_ids]
    deduped = []
    for item in items:
        key = re.sub(r"\W+", "", item["title"].casefold())
        if key in seen_titles:
            continue
        seen_titles.add(key)
        deduped.append(item)
    items = deduped[:limit]
    return [_page(item) for item in items], items
