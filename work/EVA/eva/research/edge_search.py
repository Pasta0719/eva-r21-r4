"""General Web search through the dedicated Edge profile.

This is the conversation lookup's main search route: the owner asked
for a search as broad as a person searching in a browser, without
paying for a search API and without an API key.  EVA therefore opens
Brave, then Mojeek, then Bing in its own dedicated Edge profile
(Bing measured on 2026-12-25 returning unrelated results to this
automated browser while answering a person normally, so it is no
longer first) (the same profile directory
``pc.present_search`` uses, never the owner's everyday browser),
reads the organic result list, then opens several candidate pages
and reads their body text.  Answers are never built from result
snippets alone.

Visible mode (``visible=True``): the dedicated profile opens as a
real window on the owner's screen, the way a person searching
would see it, because the engines measured on 2026-12-25 restrict
or mis-answer the hidden automated browser while answering a
person normally.  The owner decided on 2026-12-27 that every EVA
search takes this form -- conversation lookup, learning/public-lane
search, and the startup self-check alike -- and that the window is
minimized immediately after opening, so a search that nobody asked
for does not sit on top of the owner's work.  Minimizing is
best-effort (``--start-minimized`` plus a CDP window-state request);
a failure to minimize never stops the search.  It is still the
dedicated profile, never the owner's everyday signed-in browser,
so no login session or private history is touched, and the window
closes when the lookup ends so the profile is free for the next
search.  ``EVA_VISIBLE_SEARCH=0`` turns the window off again
(headless), as an owner opt-out.

Guard relaxation, stated plainly: The search engines' robots.txt disallow
automated reading of their search paths, and candidate pages are read
by a real browser instead of the guarded ``Reader``, so neither the
search page nor the candidate pages get a robots.txt check, the
``EVA-Public-Reader`` user agent, or DNS pinning.  That is a
deliberate relaxation of the previous fetching conditions, taken so
conversation search reaches the pages a person would reach (official
sites, facilities, product pages).  What is *not* relaxed:

- the query is the already-guarded public search terms; private
  context never enters it (that guard lives in dialogue_web);
- only public HTTP(S) pages are opened as candidates (many
  municipal and library sites still serve their official pages
  over plain HTTP, and a person searching reaches them; the
  guarded chain keeps its HTTPS-only rule), subresource requests
  to non-public hosts are aborted, and downloads and permissions
  stay off;
- a login screen, a human-check page, or a 429 stops this route
  with a reason code and the caller moves to the next engine, then the guarded
  chain (Japanese Wikipedia API, then Wiby), instead of pushing on;
- frequency is capped in-process: one Edge search at a time, a
  minimum interval between searches (so paraphrase variants of one
  investigation do not re-hit Bing), and a cooldown after Bing
  stops us.

No stealth measures are used: no user-agent spoofing, no
automation-flag hiding, no CAPTCHA solving.  If an engine presents a
human check, that engine stops and says so.
"""
from __future__ import annotations

import base64
import html
from html.parser import HTMLParser
import ipaddress
import os
import re
import threading
import time
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit

from .browser_web import (WebStopped, attribute_satisfied, check,
                          failure_reason, is_video_page, public_url)

# The shared attribute judgement (browser_web): playback
# positions on a video page do not count as opening hours there,
# so they do not end this route's reading either.
_attribute_satisfied = attribute_satisfied

BING_SEARCH = "https://www.bing.com/search"
BING_HOST = "www.bing.com"
BRAVE_SEARCH = "https://search.brave.com/search"
BRAVE_HOST = "search.brave.com"
MOJEEK_SEARCH = "https://www.mojeek.com/search"
MOJEEK_HOST = "www.mojeek.com"
# Trial order: Brave and Mojeek first because Bing returned
# unrelated results to this automated browser on 2026-12-25
# (くら寿司 営業時間 公式 -> Google/知乎, no official page) while
# answering a person normally.  Whether Brave/Mojeek do the same
# is exactly what this order measures on the real machine.
ENGINE_HOSTS = {"brave": BRAVE_HOST, "mojeek": MOJEEK_HOST,
                "bing": BING_HOST}
# Per-engine reading budget inside one discover() chain.  Widened
# 2026-12-25 in two steps (12/8/8 -> 20/14/14 -> 40/28/28): the
# official page kept reaching the candidate list but timing out
# unread, and the caller's whole lookup budget is now 120
# seconds, so each engine can afford to open and read several
# slow candidates.  The three budgets together still leave room
# inside the whole lookup for the guarded fallback, and each is
# bounded so one slow engine cannot eat the whole lookup.
ENGINE_BUDGET_SECONDS = {"brave": 40.0, "mojeek": 28.0, "bing": 28.0}
# One candidate page's display allowance.  Official operator
# pages are often slow first loads; 7 seconds cut them off, and
# 12 seconds still left nine or more candidates unread in one
# facility-hours lookup (2026-12-25).
CANDIDATE_GOTO_SECONDS = 25.0
# One investigation, one Bing query: variants tried seconds later by
# the caller hit this interval and fall through to the guarded chain
# instead of re-querying Bing with reworded terms.
MIN_INTERVAL_SECONDS = 12.0
# After Bing stops us (human check, 429, login), do not knock again
# for a while; the guarded chain carries the lookup meanwhile.
STOP_COOLDOWN_SECONDS = 300.0
MAX_CANDIDATES_TRIED = 10
MAX_RESULTS = 4

_STOP_REASONS = {"web_search_challenge", "web_edge_rate_limited",
                 "web_login_required", "web_access_restricted",
                 "web_edge_consent_wall"}


def _valid_query(query):
    if not isinstance(query, str) or not query.isprintable() \
            or not 1 <= len(query) <= 90:
        raise ValueError("web_search_frontend_or_query_invalid")
    return query


def brave_search_url(query):
    _valid_query(query)
    # country/search_lang ask for the Japanese result set a person
    # searching from Japan sees, as Bing's setlang/cc/mkt do below.
    return BRAVE_SEARCH + "?" + urlencode(
        {"q": query, "source": "web", "country": "jp",
         "search_lang": "ja"})


def mojeek_search_url(query):
    _valid_query(query)
    # lb boosts the named language's pages in Mojeek's ranking.
    return MOJEEK_SEARCH + "?" + urlencode({"q": query, "lb": "ja"})


def bing_search_url(query):
    _valid_query(query)
    # setlang/cc/mkt ask for the Japanese result set a person
    # searching from Japan sees; without them Bing ranks global
    # (English) pages first -- the library self-check's candidates
    # on 2026-12-24 were English quote sites for a Japanese
    # facility question.  mkt is the market a Japanese browser
    # sends; setlang/cc alone did not pin it.
    return BING_SEARCH + "?" + urlencode(
        {"q": query, "setlang": "ja", "cc": "JP", "mkt": "ja-JP",
         "count": "20"})


def candidate_url(value):
    """A public HTTP(S) candidate URL, or None.

    Same host shape rules as ``public_url`` (no credentials, no
    port, no private/local suffixes), but plain HTTP is allowed:
    official municipal/library pages are often HTTP-only, and
    refusing them silently removed exactly the pages a person
    searching would open first.
    """
    if not isinstance(value, str) or not 1 <= len(value) <= 2048 \
            or not value.isascii() \
            or any(ord(c) <= 32 or ord(c) == 127 for c in value) \
            or "\\" in value:
        return None
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"https", "http"} \
                or parsed.netloc.lower() != host or not host \
                or len(host) > 253:
            return None
    except ValueError:
        return None
    labels = host.split(".")
    if len(labels) < 2 or not labels[-1].isalpha() or any(
            not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?",
                             label) for label in labels):
        return None
    if host.endswith((".localhost", ".local", ".internal", ".test",
                      ".onion", ".arpa", ".invalid", ".example",
                      ".alt", ".lan", ".home")):
        return None
    return urlunsplit((parsed.scheme, host, parsed.path or "/",
                       parsed.query, ""))


def source_paragraph_html(source):
    """(paragraph HTML, openable link or None) for one web source.

    Candidate pages may be plain HTTP (official municipal/library
    pages often are), so the source line uses the same candidate
    URL rule that let the page be read, not the HTTPS-only rule:
    an HTTP source used to vanish from the transcript silently.
    A URL that cannot be linked at all still shows its title and
    host as text instead of disappearing.
    """
    from urllib.parse import urlsplit

    if not isinstance(source, dict):
        return "", None
    link = candidate_url(source.get("url"))
    host = ""
    raw = source.get("url")
    if isinstance(raw, str):
        try:
            host = urlsplit(raw).hostname or ""
        except ValueError:
            host = ""
    # The source is who published it, not the headline repeated:
    # publisher name when recorded, else the host.
    name = (source.get("source_name") or host
            or source.get("title") or "公開ページ")
    label = html.escape(str(name))
    day = html.escape(str(
        source.get("forecast_date")
        or str(source.get("published_at") or "")[:10] or ""))
    if link:
        href = html.escape(link, quote=True)
        return (f'<p><a href="{href}" style="color:#a7cbc0">'
                f"出典 · {label} {day}</a></p>"), link
    title = html.escape(str(source.get("title") or name))
    where = html.escape(host)
    text = " · ".join(part for part in (title, where) if part)
    return f'<p style="color:#a7cbc0">出典 · {text} {day}</p>', None


def _unwrap_bing_href(href):
    """The public target of a Bing result href, or None.

    Organic results link either directly or through
    ``bing.com/ck/a?...&u=a1<base64url target>``.  The wrapper is
    unwrapped here so only the target page itself is ever opened.
    """
    if not href:
        return None
    absolute = urljoin("https://www.bing.com/", html.unescape(href))
    parsed = urlsplit(absolute)
    if parsed.hostname in {"www.bing.com", "bing.com"}:
        if parsed.path.startswith("/ck/"):
            values = parse_qs(parsed.query).get("u") or []
            token = values[0] if values else ""
            if token.startswith("a1") and len(token) > 2:
                raw = token[2:]
                raw += "=" * (-len(raw) % 4)
                try:
                    target = base64.urlsafe_b64decode(raw).decode(
                        "utf-8", "replace")
                except ValueError:
                    return None
                return candidate_url(target)
        return None  # Bing-internal link (related searches etc.)
    return candidate_url(absolute)


class _BingResults(HTMLParser):
    """Organic results: ``li.b_algo`` items' ``h2`` anchors, in order.

    Ads (``li.b_ad``), related-search blocks and the answer modules
    are not ``b_algo`` and never become candidates.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results = []
        self._item_depth = 0
        self._in_heading = False
        self._href = None
        self._title = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "li" and "b_algo" in classes and not self._item_depth:
            self._item_depth = 1
            self._href = None
            self._title = []
            return
        if not self._item_depth:
            return
        if tag == "li":
            self._item_depth += 1
        elif tag == "h2":
            self._in_heading = True
        elif tag == "a" and self._in_heading and self._href is None:
            self._href = attrs.get("href")

    def handle_endtag(self, tag):
        if not self._item_depth:
            return
        if tag == "h2":
            self._in_heading = False
        elif tag == "li":
            self._item_depth -= 1
            if not self._item_depth:
                target = _unwrap_bing_href(self._href)
                title = " ".join("".join(self._title).split())[:250]
                if target:
                    self.results.append((target, title))
                self._href = None
                self._title = []

    def handle_data(self, data):
        if self._item_depth and self._in_heading:
            self._title.append(data)


class _HeadingLinks(HTMLParser):
    """Fallback: h2 anchors outside ad blocks.

    Bing changes the result markup from time to time (the real
    machine returned a page the b_algo parser could not read on
    2026-12-24, and the lookup fell back to Wikipedia).  Organic
    results have kept an h2 anchor through those changes, so when
    no b_algo item parses, heading anchors are the candidates.
    Ads and Bing-internal links stay excluded.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results = []
        self._ad_depth = 0
        self._in_heading = False
        self._href = None
        self._title = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if "b_ad" in classes or (self._ad_depth and tag in {
                "li", "div", "section", "article"}):
            self._ad_depth += 1
            return
        if self._ad_depth:
            return
        if tag == "h2":
            self._in_heading = True
            self._href = None
            self._title = []
        elif tag == "a" and self._in_heading and self._href is None:
            self._href = attrs.get("href")

    def handle_endtag(self, tag):
        if tag in {"li", "div", "section", "article"} \
                and self._ad_depth:
            self._ad_depth -= 1
            return
        if tag == "h2" and self._in_heading:
            self._in_heading = False
            target = _unwrap_bing_href(self._href)
            title = " ".join("".join(self._title).split())[:250]
            if target:
                self.results.append((target, title))

    def handle_data(self, data):
        if self._in_heading and not self._ad_depth:
            self._title.append(data)


def bing_result_links(markup):
    """[(url, title)] from a Bing results page, search order kept."""
    parser = _BingResults()
    parser.feed(markup or "")
    parser.close()
    rows = parser.results
    if not rows:
        fallback = _HeadingLinks()
        fallback.feed(markup or "")
        fallback.close()
        rows = fallback.results
    seen = set()
    results = []
    for url, title in rows:
        if url not in seen:
            seen.add(url)
            results.append((url, title))
    return results[:20]


class _EngineResults(HTMLParser):
    """Organic result anchors for Brave/Mojeek result markup.

    Brave wraps each result in a ``snippet`` container whose first
    anchor is the result (later anchors are sitelinks); Mojeek
    marks the result anchor ``a.title`` inside a list item.  Ads
    and engine-internal links never become candidates, and only
    the first anchor per result container is taken.
    """

    _VOID = {"area", "base", "br", "col", "embed", "hr", "img",
             "input", "link", "meta", "param", "source", "track",
             "wbr"}

    def __init__(self, engine):
        super().__init__(convert_charrefs=True)
        self.engine = engine
        self.results = []
        self._stack = []  # (tag, classes, element id)
        self._next_id = 0
        self._anchor = None  # [href, classes, container id, text]
        self._used_containers = set()

    def _container(self, anchor_classes):
        if self.engine == "mojeek":
            if "title" not in anchor_classes:
                return None
            for _tag, _classes, ident in reversed(self._stack):
                return ident
            return None
        for _tag, classes, ident in reversed(self._stack):
            if classes & {"ad", "ads", "sponsored"}:
                return None
            if classes & {"snippet", "result"}:
                return ident
        if anchor_classes & {"title", "result-title"}:
            return ("anchor", self._next_id)
        return None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set((attrs.get("class") or "").split())
        if tag == "a" and self._anchor is None:
            container = self._container(classes)
            if container is not None \
                    and container not in self._used_containers:
                self._anchor = [attrs.get("href"), container, []]
        if tag not in self._VOID:
            self._next_id += 1
            self._stack.append((tag, classes, self._next_id))

    def handle_startendtag(self, tag, attrs):
        if tag == "a":
            self.handle_starttag(tag, attrs)
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag == "a" and self._anchor is not None:
            href, container, text = self._anchor
            self._anchor = None
            self._used_containers.add(container)
            target = _engine_target(href, self.engine)
            title = " ".join("".join(text).split())[:250]
            if target:
                self.results.append((target, title))
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                del self._stack[index:]
                break

    def handle_data(self, data):
        if self._anchor is not None:
            self._anchor[2].append(data)


def _engine_target(href, engine):
    """A public candidate target from a Brave/Mojeek href, or None."""
    if not href:
        return None
    base = {"brave": "https://search.brave.com/",
            "mojeek": "https://www.mojeek.com/"}[engine]
    absolute = urljoin(base, html.unescape(href))
    host = (urlsplit(absolute).hostname or "").lower()
    if host in {ENGINE_HOSTS[engine], "brave.com", "mojeek.com"} \
            or host.endswith((".brave.com", ".mojeek.com")):
        return None  # engine-internal link
    return candidate_url(absolute)


def engine_result_links(engine, markup):
    """[(url, title)] from a Brave/Mojeek results page, order kept."""
    parser = _EngineResults(engine)
    parser.feed(markup or "")
    parser.close()
    seen = set()
    results = []
    for url, title in parser.results:
        if url not in seen:
            seen.add(url)
            results.append((url, title))
    return results[:20]


def brave_result_links(markup):
    return engine_result_links("brave", markup)


def mojeek_result_links(markup):
    return engine_result_links("mojeek", markup)


def bing_rss_links(markup):
    """[(url, title)] from Bing's RSS output for the same query.

    The RSS view is the alternative reading of the search when the
    HTML results page will not parse: same dedicated browser, same
    query, no extra service and no fee.  Only item links become
    candidates; bodies are still read from the pages themselves.
    """
    text_markup = markup or ""
    if "<item" not in text_markup.lower() \
            and "&lt;item" in text_markup.lower():
        # Edge renders an RSS response in its XML viewer, so
        # page.content() can carry the feed escaped inside viewer
        # markup instead of as XML.  Unescape once and read that.
        text_markup = html.unescape(text_markup)

    def _cdata(value):
        match = re.fullmatch(
            r"\s*<!\[CDATA\[(.*?)\]\]>\s*", value or "", re.S)
        return match.group(1) if match else (value or "")

    results = []
    for item in re.findall(r"<item\b.*?</item>", text_markup,
                           re.I | re.S):
        link = re.search(r"<link[^>]*>(.*?)</link>", item, re.I | re.S)
        title = re.search(r"<title[^>]*>(.*?)</title>", item, re.I | re.S)
        if not link:
            continue
        target = _unwrap_bing_href(
            html.unescape(_cdata(link.group(1)).strip()))
        if target:
            text = html.unescape(
                re.sub(r"<[^>]+>", "", _cdata(title.group(1)))) \
                if title else ""
            results.append((target, " ".join(text.split())[:250]))
    seen = set()
    unique = []
    for url, title in results:
        if url not in seen:
            seen.add(url)
            unique.append((url, title))
    return unique[:20]


# Japanese public-sector domains: municipalities (.lg.jp), government
# (.go.jp), universities/schools (.ac.jp/.ed.jp) and prefecture-scoped
# hosts (lib.nerima.tokyo.jp, city.*.osaka.jp ...).  A facility-hours
# question is answered by such a page when one is among the results;
# on 2026-12-24 the library self-check's Bing candidates were office-
# supply shopping sites (askul.co.jp login, soloel timeouts) tried in
# raw Bing order, the budget burned on them, and the official
# lib.nerima.tokyo.jp page was never reached.  Bing order alone is
# not a reading order: rank candidates by who publishes them and
# whether the title is about the query, then read in that order.
_PREFECTURE_JP = (
    "hokkaido|aomori|iwate|miyagi|akita|yamagata|fukushima|ibaraki|"
    "tochigi|gunma|saitama|chiba|tokyo|kanagawa|niigata|toyama|"
    "ishikawa|fukui|yamanashi|nagano|gifu|shizuoka|aichi|mie|shiga|"
    "kyoto|osaka|hyogo|nara|wakayama|tottori|shimane|okayama|"
    "hiroshima|yamaguchi|tokushima|kagawa|ehime|kochi|fukuoka|saga|"
    "nagasaki|kumamoto|oita|miyazaki|kagoshima|okinawa")
_OFFICIAL_HOST = re.compile(
    r"(?:\.(?:lg|go|ac|ed)\.jp|\.(?:"
    + _PREFECTURE_JP + r")\.jp)$")
_COMMERCE_TITLE = re.compile(
    r"通販|ショッピング|オンラインストア|オンラインショップ|"
    r"カタログ|商品一覧|購入|価格|在庫|セール|クーポン|"
    r"online\s*store|shopping|add\s*to\s*cart", re.I)
_GENERIC_TERMS = {
    "開館時間", "営業時間", "公式", "最新", "情報", "料金", "入場料",
    "場所", "住所", "時刻表", "運行状況", "開催日", "発売日",
    "公開日", "ニュース", "見出し",
}
# Operational attributes live on the operator's own page (hours, fees,
# timetables, address), not in an encyclopedia article about the
# operator: a person asking 営業時間 opens the official/store page
# first and the encyclopedia last, whatever order the index used.
_OPERATIONAL_TERMS = {
    "開館時間", "営業時間", "料金", "入場料", "時刻表", "運行状況",
    "開催日", "発売日", "公開日", "場所", "住所",
}
_SECONDARY_HOST = re.compile(
    r"(?:^|\.)(?:wikipedia\.org|kotobank\.jp|weblio\.jp|"
    r"dictionary\.goo\.ne\.jp)$")
_OPERATOR_PAGE = re.compile(
    r"店舗情報|店舗案内|店舗|アクセス|利用案内|ご利用案内|"
    r"営業時間|開館時間|休業日|定休日|料金案内|入場料|時刻表")
_OPERATOR_PATH = re.compile(
    r"/(?:shop|store|tenpo|access|hours|guide|info|facility|"
    r"location)(?:[/_.-]|$)", re.I)
_HOURS_TERMS = {"開館時間", "営業時間"}


def _candidate_score(target, title, terms):
    parsed = urlsplit(target)
    host = (parsed.hostname or "").lower()
    title = title or ""
    operational = bool(set(terms) & _OPERATIONAL_TERMS)
    score = 0
    if _OFFICIAL_HOST.search(host):
        score += 6
    if "公式" in title:
        score += 5 if operational else 2
    if operational and _OPERATOR_PAGE.search(title):
        score += 5
    if operational and _OPERATOR_PATH.search(parsed.path or ""):
        score += 3
    distinctive = [t for t in terms if t not in _GENERIC_TERMS]
    for term in terms:
        if term and term in title:
            score += 2 if term in _GENERIC_TERMS else 3
    if distinctive and all(t in title for t in distinctive):
        score += 3
    glued = "".join(distinctive)
    if len(glued) >= 4 and glued in title.replace(" ", ""):
        score += 4  # 練馬区立図書館: the official name itself
    # A shop/store host is a commerce page for a general query, but
    # for an operational question it is often the operator's own
    # store page carrying exactly the hours asked for; only a
    # commerce-shaped title still counts against it there.
    if _COMMERCE_TITLE.search(title) or (
            not operational and re.search(
                r"(?:^|[.-])(?:shop|store|mall|cart)(?:[.-]|$)", host)):
        score -= 6
    if _SECONDARY_HOST.search(host):
        # Secondary when a primary page is a candidate; for an
        # operational attribute the encyclopedia almost never
        # carries the answer, so it goes behind operator pages.
        score -= 8 if operational else 2
    if set(terms) & _HOURS_TERMS and is_video_page(target):
        # Opening hours live on the operator's page, not in a
        # video: a video whose title carries the facility's exact
        # name otherwise outranks the operator page on title
        # match alone and burns the reading budget first
        # (2026-12-25, a YouTube page read for a facility-hours
        # question while the official candidates timed out).
        # Behind the encyclopedia too, but still readable when
        # nothing else is: demoted, not refused.  Other
        # questions keep video pages where the index put them.
        score -= 24
    if _LOGIN_PATH.search(parsed.path or ""):
        score -= 10
    return score


def rank_candidates(links, query):
    """Candidates in reading order, not raw search order.

    Stable: equal scores keep Bing's order, so this only moves
    official/title-matching pages ahead of commerce/login pages
    that Bing happened to rank first for a facility query.
    """
    terms = [t for t in str(query).split() if len(t) >= 2]
    return [row for _i, row in sorted(
        enumerate(links),
        key=lambda pair: (-_candidate_score(pair[1][0], pair[1][1],
                                            terms), pair[0]))]


_CHALLENGE = re.compile(
    r"captcha|verify (?:that )?you are human|are you a robot|"
    r"unusual traffic|人間であることを確認|ロボットではない|"
    r"自動アクセス|最後のステップ|solve the challenge", re.I)
_LOGIN_PATH = re.compile(
    r"/(?:login|log-in|signin|sign-in|sign_in|auth|oauth|"
    r"account/login)(?:[/?#]|$)", re.I)
_PASSWORD_FIELD = re.compile(
    r"<input\b[^>]*\btype=[\"']?password\b", re.I)


_WALL_TITLE = re.compile(
    r"just a moment|attention required|checking your browser|"
    r"human verification|are you a robot|人間確認|ロボットではない|"
    r"セキュリティチェック|アクセス確認", re.I)
_STRONG_CHALLENGE = re.compile(
    r"verify (?:that )?you are human|are you a robot|"
    r"checking your browser|complete the security check|"
    r"enable javascript and cookies to continue|"
    r"人間であることを確認|ロボットではないことを確認|"
    r"人間確認を完了|セキュリティチェックを完了", re.I)


def stop_reason(url, markup, *, has_results=False, candidate=False):
    """Why this page must not be read further, or None.

    A page *about* CAPTCHAs or logins is not a stop: challenge words
    only stop the route when the page carries no readable results,
    the URL itself is a challenge/login endpoint, or a password
    field is presented.  The caller decides per page type.

    A candidate page is judged stricter than a results list: its
    body becomes source text, so a wall title (Just a moment...),
    a strong human-check phrase, or a password field on a page
    calling itself a member/login page stops it even though the
    page "loaded" -- otherwise the check screen's own wording was
    quoted as the obtained source.  The bare word captcha does
    not stop a candidate, so a page about CAPTCHAs stays readable.
    """
    parsed = urlsplit(url or "")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if host.startswith(("login.", "accounts.", "auth.")) \
            or _LOGIN_PATH.search(path):
        return "web_login_required"
    if "captcha" in path.lower() or "/challenge" in path.lower():
        return "web_search_challenge"
    body = markup or ""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", body[:50_000],
                            re.I | re.S)
    title = title_match.group(1) if title_match else ""
    if _WALL_TITLE.search(title):
        return "web_search_challenge"
    if candidate and _STRONG_CHALLENGE.search(body[:200_000]):
        return "web_search_challenge"
    # A password field alone is not a login wall (many public pages
    # carry a sign-in form in the header); a password field on a page
    # that calls itself a login or member page is.  会員ページ with
    # a password field was read as source text before.
    if _PASSWORD_FIELD.search(body[:200_000]) and (
            not has_results
            or re.search(r"ログイン|会員|マイページ|sign[ -]?in|"
                         r"log[ -]?in|members?\b", title, re.I)
            or (candidate and re.search(
                r"ログインして|サインインして|会員ログイン",
                body[:200_000]))):
        return "web_login_required"
    if not has_results and _CHALLENGE.search(body[:200_000]):
        return "web_search_challenge"
    if not has_results and re.search(
            r"cookie.{0,40}(?:consent|同意|許可)|クッキー.{0,20}同意|"
            r"同意して(?:続行|検索)|accept (?:all )?cookies",
            body[:200_000], re.I):
        # A consent wall with no results is a stop with its own
        # reason, not an empty index and not a human check: the
        # owner can tell the two apart in the reply.
        return "web_edge_consent_wall"
    return None


def _request_allowed(url):
    """Subresource guard for the real browser.

    The browser resolves DNS itself (no pinning on this route; see
    the module docstring), but requests to literal private/local
    hosts and non-HTTP(S) schemes are aborted so a candidate page
    cannot turn EVA's browser into a local-network client.
    """
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme in {"data", "blob", "about"}:
        return True
    if parsed.scheme not in {"https", "http"}:
        return False
    host = (parsed.hostname or "").lower()
    if not host or host == "localhost" or host.endswith(
            (".localhost", ".local", ".internal", ".lan", ".home")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True  # a public-looking hostname; browser resolves it
    return ip.is_global and not ip.is_multicast


class EdgeSearchGate:
    """In-process frequency cap: one at a time, spaced, with cooldown.

    Spacing and cooldown are per engine: Brave, Mojeek and Bing are
    different services, so one engine's interval must not block the
    next engine in the same chain, while re-querying the same
    engine inside its interval still falls through.  The dedicated
    profile itself is shared, so only one search runs at a time.
    """

    def __init__(self, *, min_interval=MIN_INTERVAL_SECONDS,
                 cooldown=STOP_COOLDOWN_SECONDS, clock=time.monotonic):
        self.min_interval = min_interval
        self.cooldown = cooldown
        self.clock = clock
        self._lock = threading.Lock()
        self._busy = False
        self._last_started = {}
        self._cooldown_until = {}

    def acquire(self, engine="bing"):
        """None when the search may run, else the pacing reason code."""
        with self._lock:
            now = self.clock()
            if self._busy:
                return "web_edge_search_busy"
            if now < self._cooldown_until.get(engine, 0):
                return "web_edge_search_cooldown"
            last = self._last_started.get(engine)
            if last is not None and now - last < self.min_interval:
                return "web_edge_search_pacing"
            self._busy = True
            self._last_started[engine] = now
            return None

    def release(self, stop=None, engine="bing"):
        with self._lock:
            self._busy = False
            if stop in _STOP_REASONS:
                self._cooldown_until[engine] = \
                    self.clock() + self.cooldown


_GATE = EdgeSearchGate()


def visible_search_enabled():
    """Owner opt-out for the on-screen (minimized) search window."""
    return os.environ.get("EVA_VISIBLE_SEARCH", "1") != "0"


async def _minimize_window(context, page):
    """Minimize the search window right after it opens.

    The owner asked for the visible form (the engines answer it)
    without the window sitting on top of their work: open, then
    minimize immediately.  Best-effort through CDP
    (``Browser.setWindowBounds``); any failure -- a fake context in
    tests, an engine build without the command -- leaves the window
    as it is and never stops the search.  Returns True when the
    minimize request was accepted.
    """
    session = None
    try:
        session = await context.new_cdp_session(page)
        window = await session.send("Browser.getWindowForTarget")
        await session.send("Browser.setWindowBounds", {
            "windowId": window["windowId"],
            "bounds": {"windowState": "minimized"}})
        return True
    except Exception:
        return False
    finally:
        if session is not None:
            try:
                await session.detach()
            except Exception:
                pass


async def _launch_context(playwright, profile_dir, *, visible=False):
    """Persistent context on the dedicated profile.

    ``visible`` opens a real window on the owner's screen,
    minimized from the start (``--start-minimized``, with a CDP
    minimize after launch as the reliable half); otherwise
    headless.  Every EVA search caller asks for visible since
    2026-12-27; headless remains only for the owner's
    ``EVA_VISIBLE_SEARCH=0`` opt-out.

    Edge (channel="msedge") on Windows, where it is part of the OS;
    bundled Chromium elsewhere, and as a fallback if Edge cannot
    start.  A profile already open in a visible Edge window (for
    example ``pc.present_search``) cannot be shared: that surfaces
    as ``web_edge_profile_busy`` and the caller falls back.
    """
    allowed = {"PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR",
               "TEMP", "TMP", "TMPDIR", "LANG", "LOCALAPPDATA",
               "APPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"}
    kwargs = dict(
        headless=not visible,
        chromium_sandbox=True,
        accept_downloads=False,
        service_workers="block",
        permissions=[],
        locale="ja-JP",
        viewport={"width": 1280, "height": 900},
        env={key: value for key, value in os.environ.items()
             if key.upper() in allowed},
        # A visible search window starts minimized so it does not
        # cover the owner's work; _minimize_window repeats the
        # request over CDP once the page exists, for builds that
        # ignore the switch.
        args=["--no-first-run"]
        + (["--start-minimized"] if visible else []))
    channels = ["msedge", None] if os.name == "nt" else [None]
    last_error = None
    for channel in channels:
        try:
            return await playwright.chromium.launch_persistent_context(
                str(profile_dir), channel=channel, **kwargs)
        except Exception as error:  # playwright errors are not typed here
            last_error = error
            text = str(error).lower()
            if "already in use" in text or "processsingleton" in text \
                    or "singletonlock" in text \
                    or "user data directory is already" in text:
                raise WebStopped("web_edge_profile_busy") from error
    raise ValueError("web_edge_start_failed") from last_error


def candidate_failure(error):
    """A specific reason code for a candidate page that would not read.

    Playwright errors are untyped, so the old code reported every
    navigation/render failure as one generic "could not display the
    page".  The owner then could not tell a slow site from a DNS
    failure from a download.  Classify by the error's own words;
    anything unrecognised keeps the generic code.
    """
    if isinstance(error, ValueError):
        return failure_reason(error)
    name = type(error).__name__.lower()
    text = str(error).lower()
    if "timeout" in name or "timeout" in text or "timed out" in text \
            or "err_timed_out" in text:
        return "web_candidate_timeout"
    if "err_name_not_resolved" in text or "name_not_resolved" in text:
        return "web_candidate_dns_failed"
    if "err_cert" in text or "ssl" in text or "certificate" in text:
        return "web_candidate_tls_failed"
    if "err_too_many_redirects" in text or "redirect" in text:
        return "web_redirect_not_followed"
    if "err_empty_response" in text or "err_http2" in text \
            or "err_invalid_response" in text:
        return "web_site_error"
    if "err_connection" in text or "connection refused" in text \
            or "connection reset" in text or "err_network" in text \
            or "err_address_unreachable" in text \
            or "err_internet_disconnected" in text:
        return "web_candidate_connection_failed"
    if "download" in text or "err_aborted" in text:
        return "web_media_refused"
    if "execution context was destroyed" in text \
            or "navigation" in text or "target closed" in text \
            or "page closed" in text or "browser has been closed" in text:
        return "web_candidate_navigation_failed"
    return "web_browser_render_failed"


_EXTRACT_SCRIPT = """() => {
    const roots = [...document.querySelectorAll(
        'main, article, [role=main]')];
    if (document.body) roots.push(document.body);
    let best = '';
    for (const root of roots) {
        const clone = root.cloneNode(true);
        for (const el of clone.querySelectorAll(
            'script,style,template,iframe,noscript,nav,form,svg,object,embed,[hidden],[aria-hidden=true]'
        )) el.remove();
        // A detached clone has no layout, so innerText may come
        // back empty in Chromium; textContent always carries the
        // words.  Take whichever actually has text, and keep the
        // richest root: a tiny <main> must not hide a full body,
        // and opening hours often live outside <main> on
        // municipal pages.
        const text = (clone.innerText || clone.textContent || '')
            .slice(0, 40000);
        if (text.length > best.length) best = text;
    }
    return [document.title.slice(0, 250), best.slice(0, 40000)];
}"""


async def _extract_text(page):
    title, excerpt = await page.evaluate(_EXTRACT_SCRIPT)
    # Downstream selects a passage around the question terms,
    # so carrying more body is safe and keeps hours tables
    # that sit below a long header/navigation in reach.
    excerpt = " ".join(str(excerpt or "").split())[:24000]
    # Municipal pages often render the body inside a frame: the
    # main document may hold only a header (already over the old
    # 80-char bar) while the hours live in the frame.  Merge frame
    # text that is not already present, instead of reading frames
    # only when the main text is nearly empty.
    for frame in getattr(page, "frames", None) or []:
        if frame is getattr(page, "main_frame", None):
            continue
        if len(excerpt) >= 24000:
            break
        try:
            frame_text = await frame.evaluate(
                "() => document.body ? "
                "(document.body.innerText || "
                "document.body.textContent || '') : ''")
        except Exception:
            continue
        frame_text = " ".join(str(frame_text or "").split())
        if len(frame_text) >= 40 and frame_text[:200] not in excerpt:
            excerpt = (excerpt + " " + frame_text)[:24000] \
                if excerpt else frame_text[:24000]
    return title, excerpt


async def _read_candidate(page, url, fallback_title, permitted,
                          on_failure, *, deadline=None):
    check(permitted)
    remaining = None if deadline is None \
        else max(0.0, deadline - time.monotonic())
    if remaining is not None and remaining < 1.0:
        if on_failure is not None:
            on_failure(urlsplit(url).hostname, "web_candidate_timeout")
        return None
    goto_timeout = int(CANDIDATE_GOTO_SECONDS * 1000) \
        if remaining is None \
        else int(min(CANDIDATE_GOTO_SECONDS, remaining) * 1000)
    response = await page.goto(url, wait_until="domcontentloaded",
                               timeout=goto_timeout)
    check(permitted)
    status = response.status if response is not None else 0
    host = urlsplit(url).hostname
    if status == 429:
        raise WebStopped("web_edge_rate_limited")
    if status in (401, 403):
        if on_failure is not None:
            on_failure(host, "web_access_restricted")
        return None
    if status in (404, 410):
        if on_failure is not None:
            on_failure(host, "web_page_not_found")
        return None
    if status >= 500:
        if on_failure is not None:
            on_failure(host, "web_site_error")
        return None
    if status >= 400:
        if on_failure is not None:
            on_failure(host, "web_access_restricted")
        return None
    headers = getattr(response, "headers", None) or {}
    content_type = str(headers.get("content-type") or "") \
        .partition(";")[0].strip().lower()
    if content_type and content_type not in {
            "text/html", "application/xhtml+xml", "text/plain"}:
        if on_failure is not None:
            # A PDF timetable/hours sheet is a real candidate a
            # person would open; name it as such instead of the
            # generic unreadable-format reason.
            on_failure(host, "web_pdf_unreadable"
                       if content_type == "application/pdf"
                       else "web_media_refused")
        return None
    final = candidate_url(page.url)
    if final is None:
        if on_failure is not None:
            on_failure(host, "web_url_refused")
        return None
    remaining = None if deadline is None \
        else max(0.0, deadline - time.monotonic())
    try:
        await page.wait_for_load_state(
            "networkidle",
            timeout=1500 if remaining is None
            else int(min(1.5, remaining) * 1000))
    except Exception:
        pass  # a page that keeps a connection open is still readable
    check(permitted)
    try:
        markup = await page.content()
    except Exception:
        # The markup snapshot is only for the stop check; a page
        # that is mid-navigation can still be read by extraction.
        markup = ""
    reason = stop_reason(page.url, markup, has_results=True,
                         candidate=True) if markup else None
    if reason is not None:
        if on_failure is not None:
            on_failure(urlsplit(final).hostname, reason)
        if reason == "web_search_challenge":
            raise WebStopped(reason)
        return None
    try:
        title, excerpt = await _extract_text(page)
    except Exception:
        # A meta-refresh or script redirect can destroy the
        # execution context between load and extraction; settle
        # once and read again instead of losing the candidate.
        try:
            await page.wait_for_load_state("domcontentloaded",
                                           timeout=3000)
        except Exception:
            pass
        final = candidate_url(page.url) or final
        title, excerpt = await _extract_text(page)
    check(permitted)
    if len(excerpt) < 40:
        # Late-rendering pages: one settle inside the remaining
        # budget, then judge.  The display allowance is 25s now;
        # a body that renders a few seconds after domcontentloaded
        # should not be judged empty at 1.5s.
        remaining = None if deadline is None \
            else max(0.0, deadline - time.monotonic())
        try:
            await page.wait_for_load_state(
                "networkidle",
                timeout=5000 if remaining is None
                else int(min(5.0, remaining) * 1000))
        except Exception:
            pass
        try:
            title2, excerpt2 = await _extract_text(page)
            if len(excerpt2) > len(excerpt):
                title, excerpt = title2, excerpt2
        except Exception:
            pass
    title = " ".join(str(title or "").split())[:250] \
        or fallback_title or urlsplit(final).hostname or final
    if len(excerpt) >= 40:
        return (final, title, excerpt)
    if on_failure is not None:
        on_failure(urlsplit(final).hostname, "web_page_too_short")
    return None

async def search(query, permitted, *, profile_dir, on_failure=None,
                 gate=None, context_factory=None, budget_seconds=None,
                 engine="bing", visible=False):
    """One engine via dedicated Edge; [(url, title, excerpt)] bodies.

    ``engine`` is "brave", "mojeek" or "bing" (the discover chain
    tries them in that order).  Raises WebStopped when the engine
    or a candidate stops the route
    (human check, 429, login on the search page itself); raises a
    plain ValueError pacing code when the frequency cap refuses, so
    the caller still tries its guarded fallback for this variant.
    ``context_factory`` is the test seam: an async callable taking
    the profile dir and returning a Playwright-like context.
    ``visible`` opens the browser as a window on the owner's
    screen and minimizes it immediately (every EVA search caller
    asks for this since 2026-12-27; see the module docstring).
    """
    if engine not in ENGINE_HOSTS:
        raise ValueError("web_search_frontend_or_query_invalid")
    url = {"brave": brave_search_url, "mojeek": mojeek_search_url,
           "bing": bing_search_url}[engine](query)
    engine_host = ENGINE_HOSTS[engine]
    if budget_seconds is None:
        budget_seconds = ENGINE_BUDGET_SECONDS[engine]
    gate = gate or _GATE
    pacing = gate.acquire(engine)
    if pacing is not None:
        # Raised, not reported here: discover() records the step's
        # failure reason through on_failure, like every other step.
        raise ValueError(pacing)
    stop = None
    driver = None
    context = None
    show_window = visible and visible_search_enabled()
    # The caller's whole lookup budget is finite; this route must
    # leave time for the guarded fallback instead of eating it all
    # on slow candidate pages.
    deadline = time.monotonic() + budget_seconds
    try:
        check(permitted)
        if context_factory is not None:
            context = await context_factory(profile_dir)
        else:
            try:
                from playwright.async_api import async_playwright
            except ImportError as error:
                raise ValueError(
                    "web_browser_dependency_missing") from error
            driver = await async_playwright().start()
            context = await _launch_context(
                driver, profile_dir, visible=show_window)

        async def guard(route):
            if _request_allowed(route.request.url):
                await route.continue_()
            else:
                await route.abort()

        await context.route("**/*", guard)
        if hasattr(context, "route_web_socket"):
            # HTTP routing does not cover WebSockets; a candidate
            # page must not open one to a local/private host either.
            async def guard_socket(ws_route):
                if _request_allowed(ws_route.url.replace("ws", "http", 1)):
                    ws_route.connect_to_server()
                else:
                    await ws_route.close()

            await context.route_web_socket("**/*", guard_socket)
        page = context.pages[0] if getattr(context, "pages", None) \
            else await context.new_page()
        if show_window:
            # Opened on screen because the engines answer the
            # visible form; minimized at once so it does not cover
            # the owner's work (owner decision 2026-12-27, for
            # conversation, learning, and self-check searches).
            await _minimize_window(context, page)
        check(permitted)
        response = await page.goto(
            url, wait_until="domcontentloaded",
            timeout=int(min(25.0, max(
                1.0, deadline - time.monotonic())) * 1000))
        check(permitted)
        status = response.status if response is not None else 0
        if status == 429:
            raise WebStopped("web_edge_rate_limited")
        if status in (401, 403):
            raise WebStopped("web_access_restricted")
        try:
            await page.wait_for_selector(
                {"brave": "div.snippet", "mojeek": "a.title",
                 "bing": "li.b_algo"}[engine], timeout=10000)
        except Exception:
            pass  # no results (or a stop page): judged from the markup
        check(permitted)
        markup = await page.content()
        links = bing_result_links(markup) if engine == "bing" \
            else engine_result_links(engine, markup)
        reason = stop_reason(page.url, markup, has_results=bool(links))
        if reason is not None:
            raise WebStopped(reason)
        rss_tried = engine != "bing"
        if not links and engine == "bing":
            rss_tried = True
            # The HTML results page would not parse (structure
            # change, late render).  Read the same query's RSS
            # view in the same browser before giving up: falling
            # straight to Wikipedia turned a library-hours
            # question into unrelated encyclopedia pages.
            try:
                rss_response = await page.goto(
                    url + "&format=rss",
                    wait_until="domcontentloaded",
                    timeout=int(min(20.0, max(
                        1.0, deadline - time.monotonic())) * 1000))
                check(permitted)
                rss_status = rss_response.status \
                    if rss_response is not None else 0
                if rss_status == 429:
                    raise WebStopped("web_edge_rate_limited")
                if rss_status in (401, 403):
                    raise WebStopped("web_access_restricted")
                # Edge shows an RSS response in its XML viewer;
                # page.content() then returns viewer markup, not
                # the feed.  The response body is the feed itself.
                rss_markup = ""
                if rss_response is not None and hasattr(
                        rss_response, "body"):
                    try:
                        rss_markup = (await rss_response.body()).decode(
                            "utf-8", "replace")
                    except Exception:
                        rss_markup = ""
                if not rss_markup:
                    rss_markup = await page.content()
                links = bing_rss_links(rss_markup)
                if not links:
                    reason = stop_reason(
                        page.url, rss_markup, has_results=False)
                    if reason is not None:
                        raise WebStopped(reason)
            except (PermissionError, WebStopped):
                raise
            except Exception:
                links = []
        if not links:
            if on_failure is not None:
                # "No results" and "results page unreadable" are
                # different facts; only the first means Bing had
                # nothing for the query.
                empty = bool(re.search(
                    r"no results|結果が見つかりません|"
                    r"該当する.*ありません", markup or "", re.I))
                on_failure(engine_host, "web_edge_no_results" if empty
                           else "web_edge_results_unparsed")
            return []
        results = []
        tried_targets = set()
        for _attempt in range(2):
            # First result per host first, then same-host extras, in
            # search order: a person opens the official site's other
            # page when the first one will not read, so a failed first
            # page must not discard the rest of that host.  Read one
            # at a time like a person opening tabs; a failed candidate
            # does not consume a result slot.
            first_per_host = []
            extras = []
            seen_hosts = {engine_host}
            for target, title in rank_candidates(links, query):
                host = urlsplit(target).hostname
                if host in seen_hosts:
                    extras.append((target, title))
                else:
                    seen_hosts.add(host)
                    first_per_host.append((target, title))
            candidates = first_per_host + extras
            for index, (target, title) in enumerate(
                    candidates[:MAX_CANDIDATES_TRIED]):
                tried_targets.add(target)
                # A person keeps opening candidates while none of
                # the pages read so far carries the asked-for
                # attribute: the result cap only stops the reading
                # once the answer's attribute is in hand (or was
                # never asked for).  The tried-candidate cap and
                # the time budget still bound the reading.
                answered = _attribute_satisfied(results, query)
                if len(results) >= MAX_RESULTS and answered:
                    break
                if index >= len(first_per_host) and len(results) >= 3 \
                        and answered:
                    break  # enough distinct pages; extras are recovery
                if time.monotonic() > deadline:
                    if on_failure is not None:
                        on_failure(urlsplit(target).hostname,
                                   "web_candidate_timeout")
                    break
                check(permitted)
                # A fresh tab per candidate: a crashed renderer, a
                # beforeunload prompt, or a redirect loop on one page
                # must not poison the next candidate or the results
                # page.
                candidate_page = page
                try:
                    candidate_page = await context.new_page()
                except Exception:
                    candidate_page = page
                try:
                    row = await _read_candidate(
                        candidate_page, target, title, permitted,
                        on_failure, deadline=deadline)
                except PermissionError:
                    raise
                except WebStopped as error:
                    # A stop on one candidate (human check, 429) ends
                    # further knocking, but pages already read stay
                    # read: discarding them turned a partial success
                    # into a bare failure.  With nothing read, the stop
                    # itself is the result, as before.
                    stop = str(error)
                    if results:
                        break
                    raise
                except Exception as error:  # navigation/render failure
                    if on_failure is not None:
                        on_failure(urlsplit(target).hostname,
                                   candidate_failure(error))
                    continue
                finally:
                    if candidate_page is not page:
                        try:
                            await candidate_page.close()
                        except Exception:
                            pass
                if row:
                    results.append(row)
            if stop or (results
                        and _attribute_satisfied(results, query)) \
                    or rss_tried or time.monotonic() > deadline:
                break
            # Readable pages without the asked-for attribute do not
            # end the search either: the RSS view may list the
            # operator page the HTML list buried, so its untried
            # candidates get read before falling back.
            # Every HTML candidate failed to read: the RSS view of
            # the same query may list pages the HTML list did not
            # (or the same pages under readable URLs).  Try its
            # untried candidates before falling back, instead of
            # reserving RSS for the zero-links case only.
            rss_tried = True
            try:
                rss_response = await page.goto(
                    url + "&format=rss",
                    wait_until="domcontentloaded",
                    timeout=int(min(20.0, max(
                        1.0, deadline - time.monotonic())) * 1000))
                check(permitted)
                rss_status = rss_response.status \
                    if rss_response is not None else 0
                if rss_status == 429:
                    raise WebStopped("web_edge_rate_limited")
                if rss_status in (401, 403):
                    raise WebStopped("web_access_restricted")
                rss_markup = ""
                if rss_response is not None and hasattr(
                        rss_response, "body"):
                    try:
                        rss_markup = (await rss_response.body()).decode(
                            "utf-8", "replace")
                    except Exception:
                        rss_markup = ""
                if not rss_markup:
                    rss_markup = await page.content()
                links = [(target, title)
                         for target, title in bing_rss_links(rss_markup)
                         if target not in tried_targets]
            except (PermissionError, WebStopped):
                raise
            except Exception:
                links = []
            if not links:
                break
        # Pages carrying the asked-for attribute lead, and the cap
        # applies after that ordering: reading past the cap to find
        # the operator page must not leave it outside the results.
        results = sorted(
            results,
            key=lambda row: not _attribute_satisfied([row], query))
        return results[:MAX_RESULTS]
    except WebStopped as error:
        stop = str(error)
        raise
    except (PermissionError, ValueError):
        raise
    except Exception as error:
        # Playwright timeouts and navigation errors are not typed as
        # ValueError/OSError; unconverted they escaped discover()'s
        # fallback entirely and the reply carried no Edge reason at
        # all.  Name the stop so the caller falls back and can say
        # why the broad route did not answer.
        classified = candidate_failure(error)
        code = {
            "web_candidate_timeout": "web_edge_timeout",
            "web_candidate_dns_failed": "web_edge_dns_failed",
            "web_candidate_tls_failed": "web_edge_tls_failed",
            "web_candidate_connection_failed":
                "web_edge_connection_failed",
            "web_candidate_navigation_failed":
                "web_edge_navigation_failed",
        }.get(classified, "web_edge_search_failed")
        raise ValueError(code) from error
    finally:
        try:
            if context is not None:
                await context.close()
        except Exception:
            pass
        try:
            if driver is not None:
                await driver.stop()
        except Exception:
            pass
        gate.release(stop, engine)
